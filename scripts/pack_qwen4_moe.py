"""Pack and verify the complete Qwen4-35B-A3B first MoE sublayer on CPU.

Use --cache PROBE_DIR --inputs inputs.safetensors --study real-v2.json --output DIR.
Add --fetch to retrieve missing expert ranges. Subsequent inference uses only
load_moe(DIR / "model", manifest_sha256) and FP32 pre-router activations.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from rotquant import checkpoint
from rotquant.auto_bank import VariantBank
from rotquant.linear import QuantLinear
from rotquant.rotate import RandomizedHadamard
from scripts import probe_qwen4_moe as probe

COUNT, WIDTH, INNER = probe.SIZES
TOP_K = 8
FORMAT = "rotquant-qwen4-first-moe-v1"
SOURCE = "6ad3ae7bf9f83567e7399f1f1d0a167732725bcc6e6a7cea7dc658ff96bee18b"
PAYLOAD = "branch.safetensors"


class PackedMoE(nn.Module):
    """CPU reference for the routed and gated-shared MLP only."""

    def __init__(self, router, shared, experts):
        super().__init__()
        self.register_buffer("router", router)
        self.register_buffer("shared", shared)
        self.experts = nn.ModuleList(experts)

    def route(self, x):
        p = F.linear(x, self.router.float()).softmax(-1)
        scores, ids = p.topk(TOP_K, dim=-1)
        return ids, scores / scores.sum(-1, keepdim=True)

    def _shared(self, x):
        matrix = WIDTH * INNER
        down, gate, up, switch = self.shared.float().split([matrix, matrix, matrix, WIDTH])
        hidden = F.silu(F.linear(x, gate.view(INNER, WIDTH))) * F.linear(x, up.view(INNER, WIDTH))
        return F.linear(x, switch.view(1, WIDTH)).sigmoid() * F.linear(
            hidden, down.view(WIDTH, INNER)
        )

    @torch.no_grad()
    def forward(self, hidden):
        if hidden.shape[-1:] != (WIDTH,) or hidden.dtype != torch.float32 or not hidden.numel():
            raise ValueError("expected nonempty FP32 pre-router activations")
        x = hidden.reshape(-1, WIDTH)
        ids, scores = self.route(x)
        out = torch.zeros_like(x)
        for e in ids.unique(sorted=True).tolist():
            pos, idx = torch.where(ids.T == e)
            gate_up, down = self.experts[e]
            gate, up = gate_up(x[idx]).chunk(2, -1)
            out.index_add_(0, idx, down(F.silu(gate) * up) * scores[idx, pos, None])
        return (out + self._shared(x)).reshape_as(hidden)


def _shape(role):
    return (2 * INNER, WIDTH) if role == "gate_up" else (WIDTH, INNER)


def _projection(files, bank, e, role, bits):
    name = probe.PREFIX + f"experts.{e}.{role}_proj"
    seed = probe._seed(name, 0, 0)
    options = {"seed": seed, "group_size": 128}
    entries = bank.lookup(name, (bits,), gptq=False, **options)
    if entries is None:
        rows, width = _shape(role)
        source = nn.Linear(width, rows, bias=False, device="meta")
        source.weight = nn.Parameter(
            files.weight(f"{e:03d}-{role}.bin", rows, width), requires_grad=False
        )
        x = torch.randn(16, width, generator=torch.Generator().manual_seed(seed))
        entries = bank.fit(name, source, (bits,), activations=x, **options)
    return bank.load(entries[0])


def _save(root, files, bank, upgrades, study_sha):
    from safetensors.torch import save_file

    root.mkdir()
    tensors = {
        "router": files.weight("router.bin", COUNT, WIDTH).bfloat16(),
        "shared": files.weight("shared.bin", 3 * INNER * WIDTH + WIDTH).bfloat16(),
    }
    specs = []
    for e in range(COUNT):
        bits = 4 if e in upgrades else 3
        for role in ("gate_up", "down"):
            layer = _projection(files, bank, e, role, bits)
            key = len(specs)
            tensors[f"signs_{key}"] = layer.act_rotation.signs
            specs.append(checkpoint._quantized_weight_spec(key, layer.qweight, tensors))
    save_file(tensors, root / PAYLOAD)
    manifest = {
        "format": FORMAT,
        "model": probe.MODEL,
        "revision": probe.REVISION,
        "site": probe.PREFIX.rstrip("."),
        "source_expert_sha256": SOURCE,
        "study_sha256": study_sha,
        "shape": [COUNT, WIDTH, INNER],
        "top_k": TOP_K,
        "w4": sorted(upgrades),
        "projections": specs,
        "weights_sha256": checkpoint._sha256(root / PAYLOAD),
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False))
    return checkpoint._sha256(path), sum(t.nbytes for t in tensors.values())


def _restore(handle, spec, key, bits):
    weight = checkpoint._read_quantized_weight(handle, spec)
    shape = _shape("down" if key % 2 else "gate_up")
    signs = handle.get_tensor(f"signs_{key}")
    if (
        (weight.out_features, weight.in_features) != shape
        or weight.packed.bits != bits
        or weight.group_size != 128
        or weight.scale_bits_main != 8
        or signs.dtype != torch.int8
        or signs.shape != (shape[1],)
        or not ((signs == 1) | (signs == -1)).all()
    ):
        raise ValueError(f"invalid packed projection {key}")
    weight.packed.validate()
    rotation = RandomizedHadamard(shape[1], block=128, seed=0)
    rotation.load_state_dict({"signs": signs})
    return QuantLinear(weight, rotation, fallback=False, fallback_dtype=torch.float32)


def load_moe(path, manifest_sha256):
    """Verify both hashes and load every expert without consulting the source or bank."""
    from safetensors import safe_open

    root = Path(path)
    meta = root / "manifest.json"
    if checkpoint._sha256(meta) != manifest_sha256:
        raise ValueError("MoE manifest checksum mismatch")
    m = json.loads(meta.read_bytes())
    if (
        m["format"] != FORMAT
        or m["revision"] != probe.REVISION
        or m["shape"] != [COUNT, WIDTH, INNER]
        or m["top_k"] != TOP_K
        or len(m["projections"]) != 2 * COUNT
        or m["w4"] != sorted(set(m["w4"]) & set(range(COUNT)))
    ):
        raise ValueError("invalid MoE layout")
    if checkpoint._sha256(root / PAYLOAD) != m["weights_sha256"]:
        raise ValueError("MoE payload checksum mismatch")
    with safe_open(root / PAYLOAD, framework="pt", device="cpu") as handle:
        router, shared = handle.get_tensor("router"), handle.get_tensor("shared")
        if (
            router.shape != (COUNT, WIDTH)
            or shared.shape != (3 * INNER * WIDTH + WIDTH,)
            or router.dtype != torch.bfloat16
            or shared.dtype != torch.bfloat16
        ):
            raise ValueError("invalid protected BF16 tensors")
        experts = []
        for e in range(COUNT):
            bits = 4 if e in m["w4"] else 3
            pair = [_restore(handle, m["projections"][k], k, bits) for k in (2 * e, 2 * e + 1)]
            experts.append(nn.ModuleList(pair))
    return PackedMoE(router, shared, experts).eval()


def _golden(files, bank, inputs, study):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    config, layout = probe._metadata(files)
    cfg = Qwen4MoeTextConfig(**config)
    x, split, source = probe._inputs(inputs)
    if study["inputs"] != source or study["revision"] != probe.REVISION:
        raise ValueError("study and activation identity mismatch")
    ids, scores, shared = probe._router_shared(files, layout, cfg, x)
    specs = probe._expert_specs(layout, range(COUNT))
    files.require(specs)
    if probe.fingerprint({n: files.receipts[n]["sha256"] for n, *_ in specs}) != SOURCE:
        raise ValueError("wrong complete expert range digest")
    totals, _, upgrades = probe._mix(files, bank, cfg, x, split, ids, scores)
    if upgrades != study["upgraded_to_w4"] or ids.tolist() != study["router_indices"]:
        raise ValueError("calibrated allocation or routing drifted")
    return x, split, ids, scores, upgrades, totals["mixed"] + shared, totals["bf16"] + shared


@torch.no_grad()
def build(cache, inputs, study_path, output, fetch=False):
    if output.exists():
        raise FileExistsError(output)
    files = probe._Cache(cache, fetch, 600_000_000)
    study = json.loads(study_path.read_bytes())
    bank = VariantBank(
        cache / "bank",
        probe.fingerprint([probe.MODEL, probe.REVISION, "routed-v1", torch.__version__]),
    )
    x, split, ids, scores, upgrades, direct, reference = _golden(files, bank, inputs, study)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        trial = Path(stage) / "trial"
        trial.mkdir()
        root = trial / "model"
        digest, tensor_bytes = _save(root, files, bank, upgrades, probe._sha(study_path))
        model = load_moe(root, digest)
        routed, probs = model.route(x)
        actual = model(x)
        if not torch.equal(routed, ids) or not torch.equal(probs, scores):
            raise RuntimeError("router changed on reload")
        if not torch.equal(actual.view(torch.uint8), direct.view(torch.uint8)):
            raise RuntimeError("offline replay changed the direct mixed output")
        size = sum(f.stat().st_size for f in root.iterdir())
        report = {
            "model": probe.MODEL,
            "revision": probe.REVISION,
            "scope": "first MoE sublayer only",
            "manifest_sha256": digest,
            "w3": COUNT - len(upgrades),
            "w4": len(upgrades),
            "activated_experts": int(ids.unique().numel()),
            "top_k": TOP_K,
            "tensor_bytes": tensor_bytes,
            "artifact_bytes": size,
            "metadata_bytes": size - tensor_bytes,
            "bf16_tensor_bytes": (
                COUNT * 3 * WIDTH * INNER + COUNT * WIDTH + 3 * WIDTH * INNER + WIDTH
            )
            * 2,
            "downloaded_bytes": files.downloaded,
            "exact_direct_mixed": True,
            "exact_router": True,
        }
        for label, s in (("calibration", slice(None, split)), ("held_out", slice(split, None))):
            report[label] = probe._metrics(actual[s], reference[s])
            if report[label] != study["results"]["mixed"][label]["with_shared"]:
                raise RuntimeError(f"reloaded {label} scores differ from the study")
        (trial / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        trial.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "inputs", "study", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(build(args.cache, args.inputs, args.study, args.output, args.fetch), indent=2))


if __name__ == "__main__":
    main()
