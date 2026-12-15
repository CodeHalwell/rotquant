"""Measure real Qwen4 layer-0 routed expert outputs, keeping router and shared MLP in BF16.

python -m scripts.probe_qwen4_moe --cache DIR --output FILE --fetch
Omit --fetch for offline replay. Optionally supply pre-router activations with --inputs.
This local mixture experiment does not measure language-model perplexity.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from torch import nn

from rotquant.auto_bank import VariantBank
from rotquant.auto_calibration import _seed
from rotquant.auto_search import fingerprint

MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
PREFIX = "model.language_model.layers.0.mlp."
SIZES = (256, 2048, 512)
MODES = ("w3", "w4", "ternary")
# File byte bounds are half-open. The four headers include the 8-byte length.
METADATA = {
    "config.json": (3831, "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"),
    "model.safetensors.index.json": (
        150088,
        "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    ),
    11: (2544, "e693c9d83cae23481fbf893ee2c31aa57750b93b6d2ed36737dd36c643fb25ef"),
    12: (704, "3a01542faafdb018741c23004a5bef45d096337c8c3df2af14d754c693db96d8"),
    32: (59192, "aed5e95aca181e3d9b674c3b35e407802131a1d600b6c8053abf366434d77a68"),
    33: (81472, "721c835acbb994608958f9fef6ba853090d12232b6893021d867ab59c1b70f7c"),
}
ROUTER_SHA = "5f15094df25c2d8d8cef4c7b15fe72ba92daf3b25c01bc1e97fea68f72453a9a"
SHARED_SHA = "5bd06a7bede0f10a6543309575802dd43ac9b51a242e54eec69fa4f83f4ef80e"
SYNTHETIC_SHA = "c494d5d2f370d999edc4a664471c62cb51965ad192b9fa315c454496de919045"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _shard(i):
    return f"model-{i:05d}-of-00033.safetensors"


def _fetch(path, source, start, stop, pin):
    span = f"{start}-{stop - 1}"
    args = ["--range", span] if source.endswith(".safetensors") else []
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{source}"
    if args:
        url += "?probe=" + span
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        status = subprocess.check_output(
            [
                "curl",
                "-q",
                "-LfsS",
                "--max-time",
                "75",
                "--max-filesize",
                str(stop - start),
                *args,
                "--write-out",
                "%{http_code} %header{content-range}",
                url,
                "--output",
                str(stage),
            ],
            text=True,
        )
        if args and not status.startswith(f"206 bytes {span}/"):
            raise ValueError(f"incorrect response range for {path.name}")
        if stage.stat().st_size != stop - start or (pin and _sha(stage) != pin):
            raise ValueError(f"invalid downloaded bytes for {path.name}")
        stage.rename(path)


class _Cache:
    def __init__(self, root, fetch, limit):
        root.mkdir(parents=True, exist_ok=True)
        self.root, self.fetch, self.limit = root, fetch, limit
        self.receipts = {}
        self.downloaded = 0

    def _check(self, spec):
        name, source, start, stop, pin = spec
        path = self.root / name
        if not path.exists() and self.fetch:
            _fetch(path, source, start, stop, pin)
        checksum = _sha(path)
        if path.stat().st_size != stop - start or (pin and checksum != pin):
            raise ValueError(f"wrong length or SHA256 for {name}")
        if pin is None:
            saved = path.with_suffix(".sha256")
            if saved.exists() and saved.read_text().strip() != checksum:
                raise ValueError(f"cached range checksum mismatch for {name}")
            if not saved.exists():
                saved.write_text(checksum)
        return name, {"source": source, "range": [start, stop], "sha256": checksum}

    def require(self, specs):
        missing = sum(b - a for n, _, a, b, _ in specs if not (self.root / n).exists())
        if missing and not self.fetch:
            raise FileNotFoundError(f"{missing} bytes absent from offline cache")
        if self.downloaded + missing > self.limit:
            raise ValueError(f"requested {self.downloaded + missing} bytes exceeds fetch limit")
        with ThreadPoolExecutor(max_workers=5) as pool:
            self.receipts.update(pool.map(self._check, specs))
        self.downloaded += missing

    def weight(self, name, *shape):
        return (
            torch.frombuffer(bytearray((self.root / name).read_bytes()), dtype=torch.bfloat16)
            .reshape(shape)
            .float()
        )


def _metadata(files):
    specs = []
    for src, (size, pin) in METADATA.items():
        name = _shard(src) if isinstance(src, int) else src
        specs.append((name + ".header" if isinstance(src, int) else name, name, 0, size, pin))
    files.require(specs)
    idx = json.loads((files.root / "model.safetensors.index.json").read_bytes())["weight_map"]
    config = json.loads((files.root / "config.json").read_bytes())["text_config"]
    return config, _layout(files.root, idx)


def _layout(root, idx):
    layout = {}
    for i in (11, 12, 32, 33):
        h = (root / (_shard(i) + ".header")).read_bytes()
        if int.from_bytes(h[:8], "little") + 8 != len(h):
            raise ValueError("invalid safetensors header")
        for k, v in json.loads(h[8:]).items():
            if k.startswith(PREFIX):
                if idx[k] != _shard(i) or v["dtype"] != "BF16":
                    raise ValueError("inconsistent BF16 tensor index")
                a, b = v["data_offsets"]
                layout[k.removeprefix(PREFIX)] = (
                    _shard(i),
                    len(h) + a,
                    len(h) + b,
                    tuple(v["shape"]),
                )
    return layout


def _expert_specs(layout, active):
    specs = []
    for role, shape in (("gate_up", (256, 1024, 2048)), ("down", (256, 2048, 512))):
        source, start, stop, stored = layout[f"experts.{role}_proj"]
        stride = 2 * math.prod(shape[1:])
        if shape != stored or stop - start != stride * shape[0]:
            raise ValueError("unexpected expert tensor shape or size")
        for e in active:
            if not 0 <= e < shape[0]:
                raise ValueError("expert out of range")
            specs.append(
                (f"{e:03d}-{role}.bin", source, start + stride * e, start + stride * (e + 1), None)
            )
    return specs


def _inputs(path):
    if path is None:
        centers = torch.randn(6, 2048, generator=torch.Generator().manual_seed(0))
        x = torch.cat(
            [
                centers.repeat(8, 1)
                + 0.15 * torch.randn(48, 2048, generator=torch.Generator().manual_seed(i))
                for i in (1, 2)
            ]
        )
        x = x / x.square().mean(-1, keepdim=True).sqrt()
        return (
            x,
            48,
            {
                "kind": "synthetic",
                "centers": 6,
                "noise_sd": 0.15,
                "seeds": [0, 1, 2],
                "shared_centers": True,
            },
        )
    from safetensors.torch import load_file

    meta = json.loads(path.with_suffix(".json").read_bytes())
    if meta.get("revision") != REVISION or meta.get("sha256") != _sha(path):
        raise ValueError("activation revision or checksum mismatch")
    data = load_file(path, device="cpu")
    parts = [data[k] for k in ("calibration", "held_out")]
    for x in parts:
        if (
            x.dtype != torch.float32
            or x.ndim != 2
            or x.shape[1] != 2048
            or not x.shape[0]
            or not torch.isfinite(x).all()
        ):
            raise ValueError("expected finite nonempty FP32 [tokens, 2048] inputs")
    return (
        torch.cat(parts),
        len(parts[0]),
        {
            "kind": "pre_router",
            "sha256": meta["sha256"],
            "metadata_sha256": _sha(path.with_suffix(".json")),
        },
    )


def _router_shared(files, layout, config, x):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextMLP,
        Qwen4MoeTextTopKRouter,
    )

    source, a, b, shape = layout["gate.weight"]
    shared_keys = ["shared_expert." + k + "_proj.weight" for k in ("down", "gate", "up")] + [
        "shared_expert_gate.weight"
    ]
    shared = [layout[k] for k in shared_keys]
    if shape != (256, 2048) or any(
        left[0] != right[0] or left[2] != right[1] for left, right in itertools.pairwise(shared)
    ):
        raise ValueError("unexpected router or shared expert layout")
    files.require(
        [
            ("router.bin", source, a, b, ROUTER_SHA),
            ("shared.bin", shared[0][0], shared[0][1], shared[-1][2], SHARED_SHA),
        ]
    )
    router = Qwen4MoeTextTopKRouter(config).eval()
    router.weight.copy_(files.weight("router.bin", *shape))
    _, scores, indices = router(x)
    mlp = Qwen4MoeTextMLP(config, config.shared_expert_intermediate_size).eval()
    weights = files.weight("shared.bin", -1).split([math.prod(item[3]) for item in shared])
    for module, weight in zip(
        [mlp.down_proj, mlp.gate_proj, mlp.up_proj], weights[:3], strict=True
    ):
        module.weight.copy_(weight.view_as(module.weight))
    gate = F.linear(x, weights[-1].view(1, -1)).sigmoid()
    return indices, scores, gate * mlp(x)


def _fits(bank, name, weight):
    # Weight-only fits are independent of the activation split. Keep their
    # bank diagnostics deterministic and score the live mixture separately.
    source = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
    source.weight = nn.Parameter(weight, requires_grad=False)
    seed = _seed(name, 0, 0)
    x = torch.randn(16, weight.shape[1], generator=torch.Generator().manual_seed(seed))
    scalar = bank.fit(name, source, (3, 4), seed=seed, group_size=128, activations=x)
    trit = bank.fit_ternary(name, source, seed=seed, block=128, activations=x)
    return dict(zip(MODES, [*scalar, trit], strict=True))


def _expert(bank, name, expert, x, scores):
    # Run Transformers' eager expert implementation with the active expert
    # temporarily numbered zero. The router weights still come from all 256.
    reference = expert(x, torch.zeros((len(x), 1), dtype=torch.long), scores)
    gu = _fits(bank, name + ".gate_up_proj", expert.gate_up_proj[0])
    down = _fits(bank, name + ".down_proj", expert.down_proj[0])
    outputs = {"bf16": reference}
    sizes = {}
    for label in MODES:
        gate, up = bank.load(gu[label])(x).chunk(2, -1)
        outputs[label] = bank.load(down[label])(F.silu(gate) * up) * scores
        sizes[label] = gu[label].nbytes + down[label].nbytes
    return outputs, sizes


def _metrics(actual, expected):
    delta = actual.double() - expected.double()
    error = delta.square().sum() / expected.double().square().sum()
    if not torch.isfinite(error):
        raise ValueError("nonfinite or zero-energy expert outputs")
    return {
        "relative_mse": error.item(),
        "relative_rmse": math.sqrt(error.item()),
        "mean_cosine": F.cosine_similarity(actual.float(), expected.float(), dim=1).mean().item(),
        "max_abs": delta.abs().max().item(),
    }


def _upgrades(rows):
    # Only the calibration traffic can set the upgrade budget and ranking.
    seen = [r for r in rows if r["calibration_hits"]]
    ranked = sorted(seen, key=lambda r: (-r["gain"], r["id"]))
    return sorted(r["id"] for r in ranked[: len(seen) // 2] if r["gain"] > 0)


def _mix(files, bank, config, x, split, ids, weights):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

    cfg = copy.deepcopy(config)
    cfg.num_experts = 1
    cfg._experts_implementation = "eager"
    expert = Qwen4MoeTextExperts(cfg).eval()
    totals = {k: torch.zeros_like(x) for k in ("bf16", *MODES)}
    records, candidates = [], {}
    active = ids.unique(sorted=True).tolist()
    for i, e in enumerate(active):
        pos, idx = torch.where(ids.T == e)
        expert.gate_up_proj.copy_(files.weight(f"{e:03d}-gate_up.bin", *expert.gate_up_proj.shape))
        expert.down_proj.copy_(files.weight(f"{e:03d}-down.bin", *expert.down_proj.shape))
        out, cost = _expert(bank, PREFIX + f"experts.{e}", expert, x[idx], weights[idx, pos, None])
        for key, values in out.items():
            totals[key].index_add_(0, idx, values)
        cal = idx < split
        errors = {
            key: (out[key][cal] - out["bf16"][cal]).double().square().sum().item()
            for key in ("w3", "w4")
        }
        candidates[e] = (idx, out["w3"], out["w4"])
        records.append(
            {
                "id": e,
                "calibration_hits": int(cal.sum()),
                "held_out_hits": int((~cal).sum()),
                "gain": errors["w3"] - errors["w4"],
                "bytes": cost,
            }
        )
        if not i % 8 or i + 1 == len(active):
            print("Expert", i + 1, "of", len(active), flush=True)
    upgrades = _upgrades(records)
    totals["mixed"] = torch.zeros_like(x)
    for e, (idx, w3, w4) in candidates.items():
        totals["mixed"].index_add_(0, idx, w4 if e in upgrades else w3)
    return totals, records, upgrades


def _summary(totals, records, upgrades, shared, split):
    fixed = (256 * 2048 + 3 * 2048 * 512 + 2048) * 2
    reference = totals["bf16"]
    results = {}
    for label, predicted in totals.items():
        if label == "bf16":
            continue
        cost = sum(
            r["bytes"][label if label != "mixed" else ("w4" if r["id"] in upgrades else "w3")]
            for r in records
        )
        results[label] = {
            "packed_expert_tensor_bytes": cost,
            "sampled_branch_tensor_bytes": cost + fixed,
            "bits_per_routed_weight": 8 * cost / (len(records) * 3 * 2048 * 512),
        }
        for key, s in (("calibration", slice(None, split)), ("held_out", slice(split, None))):
            results[label][key] = {
                "routed_only": _metrics(predicted[s], reference[s]),
                "with_shared": _metrics(predicted[s] + shared[s], reference[s] + shared[s]),
            }
    return {
        "protected_bf16_tensor_bytes": fixed,
        "source_expert_bf16_bytes": len(records) * 3 * 2048 * 512 * 2,
        "experts": records,
        "upgraded_to_w4": upgrades,
        "results": results,
    }


@torch.no_grad()
def run(cache, fetch=False, inputs=None, max_fetch_mb=500):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    start = time.monotonic()
    torch.manual_seed(0)
    files = _Cache(cache, fetch, max_fetch_mb * 1_000_000)
    raw, layout = _metadata(files)
    cfg = Qwen4MoeTextConfig(**raw)
    if (
        (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size) != SIZES
        or cfg.num_experts_per_tok != 8
        or not cfg.norm_topk_prob
    ):
        raise ValueError("incompatible Qwen4 MoE configuration")
    x, split, source = _inputs(inputs)
    ids, weights, shared = _router_shared(files, layout, cfg, x)
    active = ids.unique(sorted=True).tolist()
    print(
        "Active experts", len(active), "calibration", split, "held out", len(x) - split, flush=True
    )
    specs = _expert_specs(layout, active)
    files.require(specs)
    hashes = {name: files.receipts[name]["sha256"] for name, *_ in specs}
    if inputs is None and fingerprint(hashes) != SYNTHETIC_SHA:
        raise ValueError("synthetic expert range set differs from pinned study")
    bank = VariantBank(
        cache / "bank", fingerprint([MODEL, REVISION, "routed-v1", torch.__version__])
    )
    totals, rows, upgrades = _mix(files, bank, cfg, x, split, ids, weights)
    return {
        "model": MODEL,
        "revision": REVISION,
        "site": PREFIX.rstrip("."),
        "inputs": source,
        "calibration": split,
        "held_out": len(x) - split,
        "router_k": 8,
        "active_experts": len(active),
        "router_indices": ids.tolist(),
        "router_probabilities": weights.tolist(),
        "reference": "Official BF16 tensors promoted to CPU FP32. Protected router, shared expert and shared gate.",
        "mixed_rule": "Rank calibration-active experts by router-weighted squared-error reduction. Upgrade at most half to W4. Use W3 elsewhere.",
        "rotations": "seed 0, signed FWHT block 128",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "downloaded_bytes": files.downloaded,
        "source_bytes": sum(r["range"][1] - r["range"][0] for r in files.receipts.values()),
        "sources": files.receipts,
        "seconds": time.monotonic() - start,
        **_summary(totals, rows, upgrades, shared, split),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--max-fetch-mb", type=int, default=500)
    args = parser.parse_args()
    if args.output.exists() or args.max_fetch_mb < 0:
        parser.error("choose a fresh output path and a nonnegative download limit")
    torch.set_num_threads(4)
    result = run(args.cache, args.fetch, args.inputs, args.max_fetch_mb)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    for label, item in result["results"].items():
        print(label, item["packed_expert_tensor_bytes"], item["held_out"])


if __name__ == "__main__":
    main()
