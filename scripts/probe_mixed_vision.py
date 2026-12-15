"""Calibrate, lock and replay per-matrix vision widths in a 2.5 GB archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from rotquant.vision_mixed import (
    WIDTHS,
    allocate,
    decode_projection,
    pack_mixed_vision,
    unpack_mixed_vision,
)
from rotquant.vision_packing import _CENTROIDS, _LINEAR
from scripts.native_hashing import digest
from scripts.probe_vision_drift import PATTERNS, PREFIX, _errors, _forward, _inputs

TARGET = 2_500_000_000
HEADER_RESERVE = 16_384
SEED = 419
ROWS = 48
STUDY = Path("research/results/qwen35_vision_drift_2026_12_12.json")


def _calibration(cfg):
    """Distinct inputs from the ramp, checker and seeded uniform evaluation."""
    length = 4**2
    width = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size**2
    x = torch.linspace(0, 1, width)[None]
    t = torch.arange(length)[:, None].float()
    sine = torch.sin(17 * x + t * 0.48)
    stripes = (x * 7 + t / 13).frac() * 2 - 1
    generator = torch.Generator().manual_seed(SEED)
    noise = torch.randn(length, width, generator=generator).mul(0.4).clamp(-1, 1)
    return torch.cat((sine, stripes, noise)).half(), torch.tensor([[1, 4, 4]] * 3)


@torch.inference_mode()
def _teacher(original, cfg, inputs):
    """One frozen pass, with FP32 local reconstruction scoring and no gradients."""
    with torch.device("meta"):
        model = qwen.Qwen3_5VisionModel(cfg)
    model.rotary_emb = qwen.Qwen3_5VisionRotaryEmbedding(cfg)
    with safe_open(original, framework="pt", device="cpu") as source:
        names = source.keys()
        params = {k.removeprefix(PREFIX): source.get_tensor(k) for k in names}
        model.load_state_dict(params, strict=True, assign=True)
    model.eval().requires_grad_(False)
    captured = {}
    handles = []

    def record(name):
        def observe(module, args, output):
            captured[name] = (args[0].detach(), output)

        return observe

    for name, module in model.named_modules():
        path = PREFIX + name + ".weight"
        if _LINEAR.fullmatch(path):
            handles.append(module.register_forward_hook(record(path)))
    try:
        model(*inputs, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    if len(captured) != cfg.depth * 4 + 2:
        raise ValueError("incomplete calibration coverage")
    samples = {}
    for name, (x, y) in captured.items():
        channels = y.size(-1)
        n = min(ROWS, channels)
        rows = ((torch.arange(n) * 2 + 1) * channels) // (2 * n)
        importance = y.float().square().sum().clamp_min(1e-12).reciprocal()
        weight = params[name.removeprefix(PREFIX)]
        samples[name] = (
            rows,
            x.float(),
            importance,
            weight.index_select(0, rows).float(),
            channels,
        )
    return samples


@torch.inference_mode()
def _scores(samples, sources):
    table = {k: {} for k in samples}
    for bits, path in sorted(sources.items()):
        with safe_open(path, framework="pt", device="cpu") as source:
            grid = source.get_tensor(_CENTROIDS)
            for name, (rows, x, importance, weight, channels) in samples.items():
                candidate = decode_projection(source, name, bits, grid, rows)
                delta = F.linear(x, candidate.float() - weight)
                loss = (importance * delta.square()).sum().item() * channels / len(rows)
                table[name][bits] = (channels * weight.size(1) * (bits - 4) // 8, loss)
        print("Scored", bits, flush=True)
    return table


def _hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def _write(path, data):
    with path.open("x") as handle:
        handle.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(root, output, publish):
    base = root / "mixed-2750"
    variants = root / "hybrid-2500"
    archive = variants / "lossless"
    text = archive / "model.gguf.rqans"
    folder = archive / "mixed-payload"
    vision = archive / "vision-mixed.safetensors"
    original = base / "auxiliary.safetensors"
    config = base / "original/config.json"
    paths = {b: variants / f"vision-{b}.safetensors" for b in WIDTHS}
    paths[8] = base / "vision-w8.safetensors"
    uniform = json.loads(STUDY.read_text())
    reference = json.loads((archive / "receipt.json").read_text())
    lock = archive / "mixed-allocation.json"
    if any(os.path.lexists(p) for p in (output, lock, vision)) or (publish and folder.exists()):
        raise FileExistsError("expected fresh mixed study paths")
    for path, expected in [
        (config, uniform["config_sha256"]),
        (original, uniform["original"]["sha256"]),
        (text, reference["text"]["archive_sha256"]),
        *((path, uniform["results"][f"w{b}"]["sha256"]) for b, path in paths.items()),
    ]:
        if digest(path) != expected:
            raise ValueError(f"unexpected source {path.name}")
    cfg = qwen.Qwen3_5VisionConfig.from_dict(json.loads(config.read_text())["vision_config"])
    cfg._attn_implementation = "sdpa"
    allowance = TARGET - text.stat().st_size - paths[4].stat().st_size - HEADER_RESERVE
    calibration = _calibration(cfg)
    samples = _teacher(original, cfg, calibration)
    print("Measured teacher sensitivity", len(samples), flush=True)
    table = _scores(samples, paths)
    del samples
    plan, extra, loss = allocate(table, allowance)
    _write(
        lock,
        {
            "widths": plan,
            "scores": table,
            "allowance": allowance,
            "calibration_sha256": _hash(calibration[0]),
        },
    )
    print("Locked", dict(Counter(plan.values())), extra, flush=True)
    pack_mixed_vision(paths, plan, vision)
    total = text.stat().st_size + vision.stat().st_size
    if total > TARGET:
        raise ValueError("archive exceeds target size")
    with torch.inference_mode(), tempfile.TemporaryDirectory(prefix="rq-mixed-") as tmp:
        # The held-out projection tensors and scores are used only after lock.
        inputs = _inputs(cfg)
        if _hash(inputs[0]) != uniform["patches_sha256"]:
            raise ValueError("wrong replay patches")
        target, count = _forward(original, cfg, inputs)
        reconstructed = Path(tmp) / "restored.safetensors"
        unpack_mixed_vision(vision, reconstructed)
        result, loaded = _forward(reconstructed, cfg, inputs)
        if count != loaded:
            raise RuntimeError("incomplete vision restore")
        report = {
            "scope": "Qwen3.5-4B numerical vision drift on synthetic patch tensors only.",
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "device": "cpu",
            "dtype": "float16",
            "baseline_receipt_sha256": digest(STUDY),
            "calibration": {
                "patterns": ["sine", "sawtooth", "clipped_gaussian"],
                "seed": SEED,
                "patches_sha256": _hash(calibration[0]),
                "sampled_rows_per_matrix": ROWS,
                "proxy": "FP32 local output error over 48 rows per matrix, extrapolated "
                "to full width and divided by teacher projection output energy.",
                "grid_thw": calibration[1].tolist(),
                "locked_score": loss,
                "all_w4_score": sum(s[4][1] for s in table.values()),
            },
            "selection_sha256": digest(lock),
            "widths": plan,
            "counts": dict(Counter(plan.values())),
            "packed_matrices": len(plan),
            "tensors_loaded_strictly": loaded,
            "grid_thw": inputs[1].tolist(),
            "patches_sha256": _hash(inputs[0]),
            "archival_target_bytes": TARGET,
            "archive_bytes": total,
            "spare_bytes": TARGET - total,
            "text": {"bytes": text.stat().st_size, "sha256": reference["text"]["archive_sha256"]},
            "vision": {
                "bytes": vision.stat().st_size,
                "sha256": digest(vision),
                "restored_bytes": reconstructed.stat().st_size,
                "restored_sha256": digest(reconstructed),
                "extra_code_bytes": extra,
            },
        }
        for stage in target:
            report[stage] = {
                "aggregate": _errors(result[stage], target[stage]),
                "patterns": {
                    name: _errors(result[stage][i], target[stage][i])
                    for i, name in enumerate(PATTERNS)
                },
                "all_w4": uniform["results"]["w4"][stage]["aggregate"],
            }
    stage = report["merged"]
    gain = 1 - stage["aggregate"]["relative_mse"] / stage["all_w4"]["relative_mse"]
    report["merged_relative_mse_reduction"] = gain
    report["payload_published"] = publish and gain > 0
    if report["payload_published"]:
        with tempfile.TemporaryDirectory(dir=archive) as tmp:
            staging = Path(tmp) / "payload"
            staging.mkdir()
            for path in (text, vision):
                os.link(path, staging / path.name)
            staging.rename(folder)
    _write(output, report)
    print("Merged", stage["aggregate"], "relative MSE reduction", gain, "archive bytes", total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.output, args.publish)
