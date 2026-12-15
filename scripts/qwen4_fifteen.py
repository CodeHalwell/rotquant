"""Fit a complete decimal 15 GB Qwen4 text model from the pinned calibration run.

Run qwen4_fifteen_table first. Only the original BF16 experts at selected widths
are fitted. The previous corrected checkpoint supplies the unchanged W6 body,
tokenizer and configuration. Each layer and its residual can resume independently.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import silu

from scripts import optimise_qwen4_small as small
from scripts import qwen4_route_fit as route
from scripts import qwen4_route_patch as patch
from scripts import qwen4_routed_plan as policy
from scripts import qwen4_small_allocate as allocator
from scripts import qwen4_small_fit as base
from scripts.optimise_qwen4_prefix import Source, sha, write
from scripts.qwen4_layer_pack import SHARED
from scripts.qwen4_route_fit import read
from scripts.qwen4_route_teacher import LAYERS, TRAIN, WIDTH
from scripts.qwen4_small_compare import SOURCE

LIMIT = 15_000_000_000
PARENT = "8d924388f166bcc2fc558e608039a32e634f66cf5db74531eac1516c7cce26af"
TRAINING = "057b47fdbb49cf2fa70d83a17eb2459c5961618b5945462cb3dbd1a5456cec04"
PRIOR = 0.42  # E15's shrinkage towards the mean loss within each layer and role.
RIDGE = route.RIDGE["shrink"]
COST = np.asarray([0, *base.COST.values()], dtype=np.int64)
# Both prior runs used exactly this many bytes per layer for router, shared,
# books, signs, int64 plan and safetensors header. Verify each new layer too.
OVERHEAD = 8_006_468
MANIFEST_ALLOWANCE = 16_384


def _reference(folder, pin):
    info = read(folder / "reference.json", pin)
    if info["source_sha256"] != SOURCE or info["training_sha256"] != TRAINING:
        raise ValueError("Unexpected teacher source or training windows")
    read(folder / "training.json", TRAINING)
    stats = read(folder / "routing.json", info["fit_sha256"])
    if len(stats) != LAYERS or any(
        r["split"] != "calibration" or sum(r["counts"]) != 8 * TRAIN * WIDTH for r in stats
    ):
        raise ValueError("Expected 40 layers of training-only routes")
    return stats


def _losses(receipts, stats):
    # _baseline checks the aggregate SHA of all 40 calibration loss files and
    # their provenance using the pinned under18 recipe. E15 used the same bank.
    policy._baseline(receipts)
    bank, losses = allocator.read_banks(receipts / "banks", SOURCE)
    return _weighted(losses, policy._values(bank, "mass"), stats)


def _weighted(losses, old_mass, stats):
    # The original eight windows already weighted squared errors by p². Adjust
    # by the *change* in squared traffic share on 20 windows. Regularise with
    # 16 typical calls and bound the change for sparsely observed experts.
    calls = TRAIN * WIDTH * 8
    old = policy._share(old_mass) * calls
    current = policy._share(policy._values(stats, "mass")) * calls
    traffic = np.clip((current + 16) / (old + 16), 0.5, 2.0)
    observed = losses * traffic[..., None, None]
    errors = (1 - PRIOR) * observed + PRIOR * losses.mean(axis=1, keepdims=True)
    influence = 1 + route.STRENGTH * policy._routing(stats)
    return errors * influence[..., None, None]


def _plan(losses, meta, tokenizer_bytes):
    budget = (
        LIMIT
        - meta["body"]["artifact_bytes"]
        - meta["table"]["artifact_bytes"]
        - tokenizer_bytes
        - meta["route_residual"]["bytes"]
        - LAYERS * OVERHEAD
        - MANIFEST_ALLOWANCE
    )
    bits = allocator.allocate(losses, budget, prior=0.0)
    counts = {
        name: np.bincount(bits[:, :, j].flatten(), minlength=5)[1:].tolist()
        for j, name in enumerate(base.ROLES)
    }
    return bits, counts, budget


def _input(model, table, cache):
    from scripts.qwen4_fifteen_table import metadata

    meta = small._check_model(model, PARENT)
    body = model / "body"
    desc = read(body / "manifest.json", meta["body"]["manifest_sha256"])
    if (
        meta["source_sha256"] != SOURCE
        or desc["source_sha256"] != SOURCE
        or sha(body / small.body.PAYLOAD) != desc["payload_sha256"]
    ):
        raise ValueError("Unexpected W6 body or source")
    meta["table"] = metadata(table)
    small.table.verify_sources(cache, table, meta["table"]["manifest_sha256"])
    meta["spec"] = {
        "name": "fifteen",
        "target": LIMIT,
        "table": "fifteen",
        "body": "body66",
        "prior": PRIOR,
    }
    return meta


def _batch(matrices, signs, books, bits, x, weight):
    # Preserve the previous shrink solver's ordering. Only the chosen precision
    # is fitted for each projection. Down sees the corrected gate and up.
    gate, up, down = matrices
    g, u = base.linear(x, gate), base.linear(x, up)
    targets = (g, u, base.linear(silu(g) * u, down))
    codes, outputs = [], []
    for role, w in enumerate(matrices):
        selected = bits[:, role]
        _, pages, dense = route._project(w, signs[int(role == 2)], books, selected, selected)
        inputs = x if role < 2 else silu(outputs[0]) * outputs[1]
        pages, fitted = route.recover(pages, dense, inputs, targets[role], weight, RIDGE)
        codes.append(pages)
        if role < 2:
            outputs.append(base.linear(inputs, fitted))
    return torch.cat([v for expert in zip(*codes, strict=True) for v in expert]).cpu()


def _layer(i, mlp, trace, books, bits):
    x, weights, _ = base.calibration_rows(trace["x"], trace["ids"], trace["scores"])
    signs = base._signs(i)
    device_signs = [s.cuda() for s in signs]
    pages = []
    for start in range(0, 256, route.BATCH):
        sl = slice(start, start + route.BATCH)
        gu = mlp["experts.gate_up_proj"][sl].to("cuda", torch.float32)
        matrices = [t.contiguous() for t in gu.chunk(2, dim=1)]
        matrices.append(mlp["experts.down_proj"][sl].to("cuda", torch.float32))
        pages.append(
            _batch(matrices, [s[sl] for s in device_signs], books, bits[sl], x[sl], weights[sl])
        )
    return {
        "router": mlp["gate.weight"].clone(),
        "shared": torch.cat([mlp[k].flatten() for k in SHARED]),
        "signs": signs[0],
        "down_signs": signs[1],
        **{f"book{b}": v.cpu() for b, v in books.items()},
        "bits": torch.from_numpy(bits.copy()),
        "codes": torch.cat(pages),
    }


def _atomic(path, data):
    """Commit without overwriting prior results, including after an interrupted step."""
    # Keep interrupted staging files outside the model's measured directory.
    parent = path.parent.parent if path.parent.name == "model" else path.parent
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        staged = Path(tmp) / path.name
        if path.suffix == ".json":
            digest = write(staged, data)
        else:
            save_file(data, staged)
            digest = sha(staged)
        try:
            os.link(staged, path)
        except FileExistsError:
            if path.is_symlink() or sha(path) != digest:
                raise ValueError(f"Conflicting partial result {path.name}") from None
    return {"name": path.name, "sha256": digest, "bytes": path.stat().st_size}


def _step(root, i, mlp, ref, row, books, bits, key):
    path = ref / f"fit{i:02}.safetensors"
    if sha(path) != row["trace_sha256"]:
        raise ValueError(f"Changed training trace for layer {i}")
    trace = load_file(path, device="cuda")
    if trace["x"].shape != (TRAIN * WIDTH, 2048) or trace["ids"].shape != (TRAIN * WIDTH, 8):
        raise ValueError("Incomplete training trace")
    payload = _layer(i, mlp, trace, books, bits)
    # Re-evaluate the exact exported scale words and symbols, including the
    # shared branch, before learning an independent response for this layer.
    c, b, errors = patch._response(small.SplitMoE(payload), trace)
    record = _atomic(root / "model" / f"layer{i:02}.safetensors", payload)
    response = _atomic(
        root / "fit" / f"response{i:02}.safetensors", {"coefficients": c, "basis": b}
    )
    if record["bytes"] != int(COST[bits].sum()) + OVERHEAD:
        raise ValueError("Unexpected layer container size")
    step = {"spec_sha256": key, "layer": record, "residual": response, "sse": errors}
    _atomic(root / "fit" / f"step{i:02}.json", step)
    return step


def _resume(root, i, key, bits):
    step = read(root / "fit" / f"step{i:02}.json")
    if step["spec_sha256"] != key or step["layer"]["bytes"] != int(COST[bits].sum()) + OVERHEAD:
        raise ValueError("Inconsistent saved step")
    for field, directory, prefix in (("layer", "model", "layer"), ("residual", "fit", "response")):
        name = f"{prefix}{i:02}.safetensors"
        path = root / directory / name
        if path.is_symlink() or step[field] != {
            "name": name,
            "bytes": path.stat().st_size,
            "sha256": sha(path),
        }:
            raise ValueError(f"Inconsistent saved {field} for layer {i}")
    return step


def _pending(source, indices):
    """Overlap verification of the next mmap'd 1.62 GB layer with GPU fitting."""
    todo = iter(indices)
    current = next(todo, None)
    if current is None:
        return
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(route._source_mlp, source, current)
        while current is not None:
            mlp = future.result()
            following = next(todo, None)
            if following is not None:
                future = pool.submit(route._source_mlp, source, following)
            yield current, mlp
            current = following


def _link(src, dst):
    if src.is_symlink() or not src.is_file():
        raise ValueError("Expected immutable file")
    try:
        os.link(src, dst)
    except FileExistsError:
        if dst.is_symlink() or not dst.samefile(src):
            raise ValueError(f"Unexpected existing {dst.name}") from None


def _auxiliary(root, model, table):
    _link(model / "tokenizer.json", root / "tokenizer.json")
    for folder, src in (("body", model / "body"), ("ngram", table)):
        dst = root / folder
        dst.mkdir(exist_ok=True)
        if dst.is_symlink() or src.is_symlink():
            raise ValueError("Unexpected auxiliary link")
        for f in src.iterdir():
            _link(f, dst / f.name)
        if {f.name for f in dst.iterdir()} != {f.name for f in src.iterdir()}:
            raise ValueError(f"Unexpected files in {folder}")


def _seal(output, model, table, meta, plan, steps, spec, key):
    root = output / "model"
    _auxiliary(root, model, table)
    pieces = [load_file(output / "fit" / step["residual"]["name"]) for step in steps]
    factors = {k: torch.stack([item[k] for item in pieces]) for k in ("coefficients", "basis")}
    summary = _atomic(root / patch.FILE, factors)
    if summary["bytes"] != meta["route_residual"]["bytes"]:
        raise ValueError("Unexpected correction size")
    meta["route_residual"] = {
        "parent_plan_sha256": key,
        "strength": spec["strength"],
        "rank": patch.RANK,
        "ridge": patch.RIDGE,
        "training_sha256": TRAINING,
        "sha256": summary["sha256"],
        "bytes": summary["bytes"],
    }
    meta["layers"] = [s["layer"] for s in steps]
    recipe = {
        **{
            k: meta[k]
            for k in ("spec", "body", "table", "counts", "source_sha256", "route_residual")
        },
        "format": base.FORMAT,
        "recovery": spec,
        "layers": [
            {**r, "plan": bits.tolist()} for r, bits in zip(meta["layers"], plan, strict=True)
        ],
    }
    manifest = _atomic(root / "manifest.json", meta)
    digest = manifest["sha256"]
    small._check_model(root, digest)
    size = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    expected = sum(r["bytes"] for r in meta["layers"]) + manifest["bytes"] + summary["bytes"]
    expected += meta["body"]["artifact_bytes"] + meta["table"]["artifact_bytes"]
    expected += (root / "tokenizer.json").stat().st_size
    if size != expected or size > LIMIT:
        raise ValueError("Incorrect complete model size or budget exceeded")
    lock = {
        "manifest_sha256": digest,
        "artifact_bytes": size,
        "recipe_sha256": _atomic(output / "recipe.json", recipe)["sha256"],
        "teacher_lock": small.LOCK,
    }
    result = _atomic(output / "lock.json", lock)
    print("sealed", result["sha256"], lock, flush=True)
    return lock


@torch.inference_mode()
def run(
    cache,
    model,
    reference,
    receipts,
    table,
    output,
    *,
    reference_sha256=None,
    limit=40,
    strength=1.0,
    plan_only=False,
):
    if not 1 <= limit <= LAYERS or strength not in (0.5, 1.0):
        raise ValueError("Expected 1–40 layers and strength 0.5 or 1")
    source = Source(cache)
    if source.digest != SOURCE:
        raise ValueError("Unexpected source inventory")
    stats = _reference(reference, reference_sha256)
    meta = _input(model, table, cache)
    bits, counts, budget = _plan(
        _losses(receipts, stats), meta, (model / "tokenizer.json").stat().st_size
    )
    meta["counts"] = counts
    spec = {
        "plan_sha256": hashlib.sha256(bits.astype("<i8").tobytes()).hexdigest(),
        "body_parent_sha256": PARENT,
        "table_sha256": meta["table"]["manifest_sha256"],
        "training_sha256": TRAINING,
        "reference_sha256": sha(reference / "reference.json"),
        "statistics_sha256": sha(reference / "routing.json"),
        "bank_sha256": policy._BANKS,
        "prior": PRIOR,
        "routing_strength": route.STRENGTH,
        "ridge": RIDGE,
        "strength": strength,
        "residual_ridge": patch.RIDGE,
        "expert_bytes": int(COST[bits].sum()),
        "budget": budget,
    }
    print("allocated", spec, counts, flush=True)
    if plan_only:
        return spec
    # Do not create a child inside a source checkpoint or reuse its trial root.
    if any(
        output.resolve().is_relative_to(folder.resolve())
        or (output / "model").resolve() == folder.resolve()
        for folder in (cache, model, reference, table)
    ):
        raise ValueError("Use a separate model output directory")
    for folder in (output, output / "fit", output / "model"):
        if folder.is_symlink():
            raise ValueError("Unexpected output link")
        folder.mkdir(parents=True, exist_ok=True)
    key = _atomic(output / "fit/spec.json", spec)["sha256"]
    steps = {}
    for i in range(limit):
        if (output / "fit" / f"step{i:02}.json").exists():
            steps[i] = _resume(output, i, key, bits[i])
    todo = sorted(set(range(limit)) - steps.keys())
    books = {b: v.cuda() for b, v in base.books().items()} if todo else {}
    start = time.monotonic()
    for i, mlp in _pending(source, todo):
        steps[i] = _step(output, i, mlp, reference, stats[i], books, bits[i], key)
        print(
            "layer", i, "seconds", round(time.monotonic() - start, 2), steps[i]["sse"], flush=True
        )
        start = time.monotonic()
    if limit == LAYERS:
        return _seal(output, model, table, meta, bits, [steps[i] for i in range(limit)], spec, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "model", "reference", "receipts", "table", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reference-sha256")
    parser.add_argument("--strength", type=float, choices=[0.5, 1.0], default=1.0)
    parser.add_argument("--limit", type=int, default=LAYERS)
    parser.add_argument("--plan-only", action="store_true")
    run(**vars(parser.parse_args()))
