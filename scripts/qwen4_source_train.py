"""Stream Qwen4 BF16 through the teacher and train a separate, packed text model.

A run only uses the eight source calibration windows. Within these, six feed
gradients and two select the best rounded state. Confirmation runs separately.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from rotquant import qwen4_qat as qat
from scripts import prepare_qwen4_prefix as prep
from scripts import qwen4_batched as batched
from scripts import qwen4_source_budget as budgeter
from scripts import qwen4_source_ple as ple
from scripts.optimise_qwen4_prefix import Original, Source, advance, protected, sha, write
from scripts.qwen4_layer_pack import SHARED
from scripts.qwen4_small_body import PAYLOAD

SOURCE = "5754d54108838c66e904365697f25be902e804ec4d08b5725efd4df336cfe4cc"
FORMAT = "rotquant-qwen4-source-v1"
PROTECTED = ("gate.weight", *SHARED)
EXPERTS = 256
ROLES = ("gate_up", "down")


def routed_examples(x, ids, scores, n):
    """Prioritise actual dispatches and use other calibration tokens for cold slots."""
    if (
        x.ndim != 2
        or ids.ndim != 2
        or ids.shape != scores.shape
        or len(ids) != len(x)
        or not 1 <= n <= len(x)
        or ids.dtype != torch.long
        or ids.shape[1] != 8
        or (ids < 0).any()
        or (ids >= EXPERTS).any()
        or (ids.sort(dim=1).values.diff(dim=1) == 0).any()
        or not torch.isfinite(scores).all()
        or (scores < 0).any()
    ):
        raise ValueError("Inconsistent teacher routing trace")
    rank = scores.new_zeros((len(x), EXPERTS))
    rank.scatter_(1, ids, scores + 1)
    # Stable ties keep the unselected fill reproducible. Never mix train/dev fills.
    order = rank.T.argsort(dim=1, descending=True, stable=True)[:, :n]
    return x[order], (rank > 0).sum(0)


def _stack(frames, size):
    if len(frames) != EXPERTS or any(len(f) != size for f in frames):
        raise ValueError("Incomplete packed expert batch")
    return torch.frombuffer(bytearray(b"".join(frames)), dtype=torch.uint8).view(EXPERTS, size)


def _summarise(metrics):
    if len(metrics) != EXPERTS:
        raise ValueError("Expected 256 expert measurements")
    return {
        "experts": len(metrics),
        "fixed_nmse": sum(m["fixed_nmse"] for m in metrics) / EXPERTS,
        "selected_nmse": sum(m["best_nmse"] for m in metrics) / EXPERTS,
        "fallbacks": sum(m["fallback"] for m in metrics),
        "nonzero_rotations": sum(m[k]["angle_rms"] > 0 for m in metrics for k in ("gate", "down")),
        "trained_projections": sum(
            m[k]["best_step"] > 0 for m in metrics for k in ("gate", "down")
        ),
    }


def _fit_pair(gate, down, train, *, compare_rotations, refinement=None, **options):
    """Keep whole expert pairs. The calibration score is not a test guarantee."""
    codec = qat
    if refinement:
        from rotquant import qwen4_refine as codec

        options.update(rounds=refinement["rounds"], moves=refinement["moves"])
    primary = codec.fit_pair(gate, down, train, **options)
    if not compare_rotations:
        return primary
    control = codec.fit_pair(gate, down, train, **{**options, "learn_rotation": False})
    gates, downs, measurements = [], [], []
    for i, (learned, fixed) in enumerate(zip(primary[2], control[2], strict=True)):
        if learned["bytes"] != fixed["bytes"]:
            raise ValueError("Mismatched expert comparison sizes")
        take_learned = learned["best_nmse"] < fixed["best_nmse"]
        choice = primary if take_learned else control
        gates.append(choice[0][i])
        downs.append(choice[1][i])
        measurements.append(
            {
                **choice[2][i],
                "fixed_qat_nmse": fixed["best_nmse"],
                "learned_qat_nmse": learned["best_nmse"],
                "selected_arm": "learned" if take_learned else "fixed",
            }
        )
    return gates, downs, measurements


def _roles(plan, allocation, index):
    return plan["roles"] if allocation is None else allocation["layers"][index]["roles"]


def _options(plan, allocation, allocation_sha256, refinement_rounds, refinement_moves):
    from scripts import qwen4_source_allocate as alloc

    if (allocation is None) != (allocation_sha256 is None):
        raise ValueError("Supply both allocation and allocation_sha256")
    if (
        type(refinement_rounds) is not int
        or not 0 <= refinement_rounds <= 64
        or type(refinement_moves) is not int
        or not 1 <= refinement_moves <= 128
        or (not refinement_rounds and refinement_moves != 8)
    ):
        raise ValueError("Invalid refinement settings")
    result = {}
    if allocation is not None:
        result["allocation"] = alloc.load(allocation, allocation_sha256, plan)
        encoded = (json.dumps(result["allocation"], indent=2, allow_nan=False) + "\n").encode()
        if prep._sha(encoded) != allocation_sha256:
            raise ValueError("Use the original allocation file from the allocator")
        result["allocation_sha256"] = allocation_sha256
    if refinement_rounds:
        from rotquant import qwen4_refine

        result["refinement"] = {
            "rounds": refinement_rounds,
            "moves": refinement_moves,
            "sha256": sha(Path(qwen4_refine.__file__)),
        }
    return result


def _save_layer(path, mlp, x, ids, scores, plan, cfg, index):
    split = cfg.get("fit_windows", 6) * 128
    if len(x) != split + 256:
        raise ValueError("Expected fitting windows followed by two selection windows")
    train, counts = routed_examples(
        x[:split], ids[:split], scores[:split], cfg.get("fit_slots", 32)
    )
    dev, dev_counts = routed_examples(x[split:], ids[split:], scores[split:], 16)
    gates, downs, metrics = [], [], []
    roles = _roles(plan, cfg.get("allocation"), index)
    for start in range(0, EXPERTS, cfg["batch_size"]):
        s = slice(start, min(start + cfg["batch_size"], EXPERTS))
        g, d, m = _fit_pair(
            mlp["experts.gate_up_proj"][s],
            mlp["experts.down_proj"][s],
            train[s],
            dev_x=dev[s],
            seed=cfg["seed"] + index * EXPERTS + start,
            steps=cfg["steps"],
            learn_rotation=cfg["learn_rotation"],
            compare_rotations=cfg["compare_rotations"],
            refinement=cfg.get("refinement"),
            group_size=plan["group_size"],
            gate_fraction=roles["gate_up"]["ternary_fraction"],
            down_fraction=roles["down"]["ternary_fraction"],
        )
        gates.extend(g)
        downs.extend(d)
        metrics.extend(m)
        if len(metrics) % 64 == 0:
            print("block", index, "trained", len(metrics), flush=True)
    tensors = {k: mlp[k].contiguous() for k in PROTECTED}
    for role, frames in zip(ROLES, (gates, downs), strict=True):
        tensors[role] = _stack(frames, roles[role]["frame_bytes"])
    save_file(tensors, path)
    return {
        **_summarise(metrics),
        "no_train_routes": int((counts == 0).sum()),
        "no_dev_routes": int((dev_counts == 0).sum()),
        "measurements": metrics,
    }


def _read(path):
    if path.is_symlink():
        raise ValueError("Unexpected symlink")
    return json.loads(path.read_bytes())


def _verified(path, receipt):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != receipt["bytes"]
        or sha(path) != receipt["sha256"]
    ):
        raise ValueError(f"Packed file mismatch: {path.name}")


def _bytes(model):
    files = list(model.rglob("*"))
    if any(p.is_symlink() for p in files):
        raise ValueError("Unexpected package link")
    return sum(p.stat().st_size for p in files if p.is_file())


def _block(source, docs, hidden, folder, index, plan, cfg):
    # A resumed block always recomputes the original trajectory, never student activations.
    layer, mlp = source.load(index)
    with torch.no_grad():
        hidden, (x, ids, scores, _) = advance(layer, docs, hidden, *protected(mlp), Original(mlp))
    del layer
    key = f"layer{index:02}"
    path = folder / "model" / (key + ".safetensors")
    receipt = folder / (key + ".json")
    if receipt.exists():
        saved = _read(receipt)
        if saved["index"] != index or saved["config"] != cfg:
            raise ValueError("Resume contract mismatch")
        _verified(path, saved)
        return hidden, saved
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    t = time.monotonic()
    temp = folder / (key + f"-{time.time_ns()}.tmp")
    metrics = _save_layer(temp, mlp, x, ids, scores, plan, cfg, index)
    result = {
        "index": index,
        "config": cfg,
        "sha256": sha(temp),
        "bytes": temp.stat().st_size,
        "train_seconds": time.monotonic() - t,
        **metrics,
    }
    temp.rename(path)
    write(receipt, result)
    return hidden, result


def _verify_component(sub, receipt):
    path = sub / "manifest.json"
    if (
        sub.is_symlink()
        or sha(path) != receipt["manifest_sha256"]
        or _bytes(sub) != receipt["artifact_bytes"]
    ):
        raise ValueError("Changed model component")
    m = _read(path)
    if sub.name == "body":
        if {p.name for p in sub.iterdir()} != {"manifest.json", PAYLOAD} or sha(sub / PAYLOAD) != m[
            "payload_sha256"
        ]:
            raise ValueError("Changed packed body")
    elif sub.name == "ple":
        parts = m["parts"]
        if len(parts) != ple.PARTS or len(list(sub.iterdir())) != ple.PARTS + 1:
            raise ValueError("Missing PLE shards")
        for i, part in enumerate(parts):
            _verified(sub / f"{i:03}.safetensors", part)
    else:
        raise ValueError("Unexpected model component")


def _component(folder, name, fn, model):
    target = folder / (name + ".json")
    if target.exists():
        info = _read(target)
        if (
            sha(model / name / "manifest.json") != info["manifest_sha256"]
            or _bytes(model / name) != info["artifact_bytes"]
        ):
            raise ValueError("Changed component on resume")
    else:
        info = fn(model / name)
        write(target, info)
    _verify_component(model / name, info)
    return info


class StagingSource(Source):
    """Overlap training with prepare_qwen4_full without trusting partial files.

    The previous full-cache receipt is an independent list of expected digests.
    The source capture remains the sole writer to the cache. A final independent
    completion and byte match is required before publishing a manifest.
    """

    def __init__(self, root, expected):
        if expected.is_symlink() or sha(expected) != SOURCE:
            raise ValueError("Unexpected source inventory pin")
        self.root = root
        self.metadata = _read(expected)
        self.config = self.metadata["config"]
        self.layers = self.metadata["layers"]
        self.records = self.metadata["records"]
        prep.validate(self.records)
        self.digest = SOURCE
        spec = self.metadata["inventory"][prep.EMBED]
        self.wait([spec])
        ids = torch.tensor([r["ids"] for r in self.records]).unique(sorted=True)
        self.rows = {"ids": ids, "embeddings": prep.tensor(root, spec)[ids]}

    def wait(self, specs):
        for spec in specs:
            path = prep._file(self.root, spec)
            self.wait_for(path.with_suffix(".sha256"))

    def wait_for(self, path):
        start = time.monotonic()
        if not path.is_file():
            print("Waiting for verified source", path.name, flush=True)
        while not path.is_file():
            if time.monotonic() - start > 3600:
                raise TimeoutError(f"No completed source file {path.name} after one hour")
            time.sleep(4)

    def load(self, index):
        prefix = f"{prep.PREFIX}{index}."
        inv = self.metadata["inventory"]
        self.wait([s for k, s in inv.items() if k.startswith(prefix)])
        if index + 1 in self.config["ple_layer_ids"]:
            buffers = {
                k.removeprefix(prefix): prep.tensor(self.root, s)
                for k, s in inv.items()
                if k.startswith(prefix + "ple.") and s["dtype"] == "I64"
            }
            ids = prep.ple_rows(self.config, index, buffers, [d["ids"] for d in self.records])
            # Only use verified PLE bytes, even for an early calibration pass.
            for part in (ids // ple.ROWS).unique().tolist():
                prep.tensor(self.root, inv[f"{prefix}{prep.TABLE}{part}.weight"])
            self.rows.update(ple_row_ids=ids, ple_row_weights=prep._rows(self.root, inv, ids))
        return super().load(index)


def train(
    cache,
    output,
    *,
    budget=11_000_000_000,
    steps=4,
    batch_size=8,
    seed=0,
    mode="sign",
    learn_rotation=True,
    compare_rotations=False,
    resume=False,
    staging_receipt=None,
    allocation=None,
    allocation_sha256=None,
    refinement_rounds=0,
    refinement_moves=8,
):
    cache, output = Path(cache).resolve(strict=True), Path(output).resolve()
    if output.is_relative_to(cache) or cache.is_relative_to(output):
        raise ValueError("Keep source and destination separate")
    if (
        type(steps) is not int
        or steps < 0
        or type(batch_size) is not int
        or not 1 <= batch_size <= 32
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or type(resume) is not bool
        or type(learn_rotation) is not bool
        or type(compare_rotations) is not bool
        or (compare_rotations and (not learn_rotation or not (steps or refinement_rounds)))
    ):
        raise ValueError("Invalid training options")
    if staging_receipt is None:
        specs = budgeter.inventory(cache=cache)
        source = Source(cache)
    else:
        source = StagingSource(cache, Path(staging_receipt))
        specs = source.metadata["inventory"]
    if source.digest != SOURCE or sha(cache / "tokenizer.json") != prep.TOKENIZER:
        raise ValueError("Expected pinned Qwen4 source and tokenizer")
    plan = budgeter.plan(specs, budget=budget, mode=mode)
    extra = _options(plan, allocation, allocation_sha256, refinement_rounds, refinement_moves)
    cfg = {
        **extra,
        "format": FORMAT,
        "source_sha256": SOURCE,
        "budget": budget,
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "mode": mode,
        "learn_rotation": learn_rotation,
        "compare_rotations": compare_rotations,
        "plan": plan,
        "qat_sha256": sha(Path(qat.__file__)),
        "trainer_sha256": sha(Path(__file__)),
    }
    model = output / "model"
    if resume:
        if _read(output / "config.json") != cfg or (model / "manifest.json").exists():
            raise ValueError("Only resume a matching, unfinished run")
    else:
        output.mkdir(parents=True)
        model.mkdir()
        write(output / "config.json", cfg)
        shutil.copyfile(cache / "tokenizer.json", model / "tokenizer.json")
    if sha(model / "tokenizer.json") != prep.TOKENIZER:
        raise ValueError("Tokenizer changed")
    docs, hidden = source.inputs("calibration")
    if len(docs) != 8 or any(len(d) != 128 for d in docs):
        raise ValueError("Expected eight fixed calibration windows")
    layers = []
    for i in range(40):
        hidden, record = _block(source, docs, hidden, output, i, plan, cfg)
        layer = {k: v for k, v in record.items() if k not in ("measurements", "config")}
        layers.append(layer)
        print("completed", json.dumps(layer), flush=True)
    if isinstance(source, StagingSource):
        source.wait_for(cache / "sources.json")
        if sha(cache / "sources.json") != SOURCE or budgeter.inventory(cache=cache) != specs:
            raise ValueError("Source capture changed during training")
    table = _component(output, "ple", lambda p: ple.compress(cache, p, mode=mode), model)
    body = _component(output, "body", lambda p: budgeter.compress_body(cache, p), model)
    manifest = {
        **extra,
        "format": FORMAT,
        "plan": plan,
        "revision": prep.REVISION,
        "budget": budget,
        "layers": layers,
        "body": body,
        "ple": table,
        "tokenizer_sha256": prep.TOKENIZER,
        "config": source.config,
        "source_sha256": SOURCE,
    }
    pin = write(model / "manifest.json", manifest)
    size = _bytes(model)
    report = {
        "format": "rotquant-qwen4-source-training-v1",
        "model": "model",
        "manifest_sha256": pin,
        "artifact_bytes": size,
        "budget": budget,
        "within_budget": size <= budget,
        "quality_passed": None,
        "layers": 40,
        "device": torch.cuda.get_device_name(),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "trained_projections": sum(l["trained_projections"] for l in layers),
        "nonzero_rotations": sum(l["nonzero_rotations"] for l in layers),
    }
    write(output / "training.json", report)
    return report


def _restore(frames, spec, group, device="cuda"):
    if frames.dtype != torch.uint8 or frames.shape != (EXPERTS, spec["frame_bytes"]):
        raise ValueError("Invalid expert frames")
    rows, width = spec["shape"]
    wanted = rows, width, group, spec["ternary_rows"]
    for row in frames.cpu().numpy():
        if qat._verify(row.tobytes()) != wanted:
            raise ValueError("Unexpected mixed-precision layout")
    out = torch.empty(EXPERTS, rows, width, dtype=torch.float32, device=device)
    for i in range(0, EXPERTS, 16):
        out[i : i + 16].copy_(
            qat.decode_stacked(
                frames[i : i + 16].to(device),
                rows,
                width,
                ternary_fraction=spec["ternary_fraction"],
                group_size=group,
            )
        )
    return out


def verify(model, manifest_sha256):
    """Recompute the package inventory, including protected and auxiliary bytes."""
    model = Path(model)
    path = model / "manifest.json"
    if sha(path) != manifest_sha256:
        raise ValueError("Unexpected source model digest")
    m = _read(path)
    plan = m["plan"]
    if (
        m["format"] != FORMAT
        or m["revision"] != prep.REVISION
        or m["source_sha256"] != SOURCE
        or budgeter._digest(m["config"]) != budgeter.CONFIG
        or plan["budget_bytes"] != m["budget"]
        or plan["experts"] != EXPERTS * 40
        or m["tokenizer_sha256"] != prep.TOKENIZER
        or sha(model / "tokenizer.json") != prep.TOKENIZER
        or len(m["layers"]) != 40
    ):
        raise ValueError("Invalid Qwen4 model contract")
    expected = {"manifest.json", "tokenizer.json", "body", "ple"}
    if "refinement" in m:
        item = m["refinement"]
        if (
            not isinstance(item, dict)
            or set(item) != {"rounds", "moves", "sha256"}
            or type(item["rounds"]) is not int
            or not 1 <= item["rounds"] <= 64
            or type(item["moves"]) is not int
            or not 1 <= item["moves"] <= 128
            or not isinstance(item["sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", item["sha256"])
        ):
            raise ValueError("Invalid refinement provenance")
    if "allocation" in m or "allocation_sha256" in m:
        from scripts import qwen4_source_allocate as alloc

        alloc.validate(m.get("allocation"), plan)
        encoded = (json.dumps(m["allocation"], indent=2, allow_nan=False) + "\n").encode()
        if prep._sha(encoded) != m.get("allocation_sha256"):
            raise ValueError("Inconsistent allocation digest")
    for i, receipt in enumerate(m["layers"]):
        if receipt["index"] != i or receipt["experts"] != EXPERTS:
            raise ValueError("Missing or misordered layer")
        name = f"layer{i:02}.safetensors"
        expected.add(name)
        _verified(model / name, receipt)
    if {p.name for p in model.iterdir()} != expected:
        raise ValueError("Unexpected model content")
    for key in ("body", "ple"):
        _verify_component(model / key, m[key])
    if _bytes(model) > m["budget"]:
        raise ValueError("Source candidate exceeds its byte budget")
    return m


class Student(Source):
    """Reload from the packed directory only, including PLE and untied vocabulary."""

    def __init__(self, model, manifest_sha256, rows):
        self.root = Path(model)
        manifest = verify(self.root, manifest_sha256)
        self.config = manifest["config"]
        self.plan = manifest["plan"]
        self.allocation = manifest.get("allocation")
        self.layers = 40
        self.digest = manifest_sha256
        self.records = rows
        self.body = budgeter.load_body(self.root / "body", manifest["body"]["manifest_sha256"])
        table = ple.load_table(self.root / "ple", manifest["ple"]["manifest_sha256"])
        documents = [r["ids"] for r in rows]
        prefix = "layers.1."
        buffers = {
            k.removeprefix(prefix): v
            for k, v in self.body.items()
            if k.startswith(prefix + "ple.") and v.dtype == torch.long
        }
        ple_ids = prep.ple_rows(self.config, 1, buffers, documents)
        ids = torch.tensor(documents, dtype=torch.long).unique(sorted=True)
        self.rows = {
            "ids": ids,
            "embeddings": self.body.pop("embed_tokens.weight")[ids],
            "ple_row_ids": ple_ids,
            "ple_row_weights": table(ple_ids),
        }

    def load(self, index):
        prefix = f"layers.{index}."
        state = {k.removeprefix(prefix): v for k, v in self.body.items() if k.startswith(prefix)}
        if index + 1 in self.config["ple_layer_ids"]:
            state.update({key: self.rows[key] for key in ("ple_row_ids", "ple_row_weights")})
        frames = load_file(self.root / f"layer{index:02}.safetensors")
        if set(frames) != set(PROTECTED + ROLES) or any(
            frames[k].dtype != torch.bfloat16 for k in PROTECTED
        ):
            raise ValueError("Incomplete router, shared branch or routed bank")
        mlp = {k: frames[k] for k in PROTECTED}
        roles = _roles(self.plan, self.allocation, index)
        for role in ROLES:
            mlp[f"experts.{role}_proj"] = _restore(
                frames[role], roles[role], self.plan["group_size"]
            )
        return batched.make_layer(self.config, index, state), mlp

    def final(self):
        return {
            k: v.to("cuda", torch.float32)
            for k, v in self.body.items()
            if k == "lm_head.weight" or k.startswith("hyper_connection_mixer.")
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--budget", type=int, default=11_000_000_000)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=budgeter.MODES, default="sign")
    p.add_argument(
        "--learn-rotation",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Set --no-learn-rotation to train codes and scales with fixed rotations.",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--compare-rotations",
        action="store_true",
        help="Also fit the same-step fixed QAT control. Keep the better pair on development.",
    )
    p.add_argument("--staging-receipt", type=Path)
    p.add_argument("--allocation", type=Path)
    p.add_argument("--allocation-sha256")
    p.add_argument("--refinement-rounds", type=int, default=0)
    p.add_argument("--refinement-moves", type=int, default=8)
    print(json.dumps(train(**vars(p.parse_args()))))
