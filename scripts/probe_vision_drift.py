"""Compare Qwen3.5 vision sidecars on deterministic synthetic patch tensors."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from safetensors import safe_open
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from rotquant.vision_packing import unpack_vision
from scripts.native_hashing import digest
from scripts.qwen35_mixed_budget import AUX_HASH

PATTERNS = ("ramp", "checker", "seeded_noise")
GRID = 8
SEED = 718
PREFIX = "model.visual."


def _inputs(cfg):
    # Contiguous 2x2 spatial neighbours feed each merger token.
    block = cfg.spatial_merge_size
    if GRID % block:
        raise ValueError("grid does not tile into complete merger groups")
    order = torch.arange(GRID**2).view(GRID // block, block, GRID // block, block)
    positions = order.transpose(1, 2).reshape(-1, 1)
    width = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size**2
    channel = torch.linspace(-1, 1, width).unsqueeze(0)
    ramp = positions.float() / (GRID**2 - 1) - 0.5 + channel / 2
    checker = ((positions // GRID + positions % GRID) % 2 * 2 - 1).float().expand_as(ramp)
    noise = torch.rand(ramp.shape, generator=torch.Generator().manual_seed(SEED)) * 2 - 1
    grid = torch.tensor([[1, GRID, GRID]] * len(PATTERNS), dtype=torch.long)
    return torch.cat((ramp, checker, noise)).half(), grid


def _errors(actual, reference):
    if actual.shape != reference.shape:
        raise ValueError("vision output shape changed")
    actual, reference = actual.double(), reference.double()
    if not actual.isfinite().all() or not reference.isfinite().all():
        raise ValueError("nonfinite vision output")
    norm = reference.square().sum()
    if not norm > 0:
        raise ValueError("zero reference energy")
    error = actual - reference
    relative = error.square().sum() / norm
    cosine = F.cosine_similarity(actual, reference, dim=-1)
    return {
        "relative_mse": relative.item(),
        "relative_l2": relative.sqrt().item(),
        "mean_token_cosine": cosine.mean().item(),
        "min_token_cosine": cosine.min().item(),
        "max_abs": error.abs().max().item(),
    }


def _forward(path, cfg, inputs):
    # Assign mapped weights directly. Materialise only the nonpersistent
    # rotary buffer outside the meta-device context.
    with torch.device("meta"):
        model = qwen.Qwen3_5VisionModel(cfg)
    # Transformers 5.20 registers rotary_pos_emb and 5.27 uses rotary_emb.
    # Replace the actual child so forward() reads the new FP32 frequencies.
    rotary_name = "rotary_pos_emb" if hasattr(model, "rotary_pos_emb") else "rotary_emb"
    setattr(model, rotary_name, qwen.Qwen3_5VisionRotaryEmbedding(cfg))
    with safe_open(path, framework="pt", device="cpu") as source:
        names = source.keys()
        if not all(k.startswith(PREFIX) for k in names):
            raise ValueError("expected a standalone Qwen3.5 vision sidecar")
        weights = {k.removeprefix(PREFIX): source.get_tensor(k) for k in names}
        if any(t.dtype != torch.float16 for t in weights.values()):
            raise ValueError("expected FP16 vision parameters")
        model.load_state_dict(weights, strict=True, assign=True)
        if any(t.is_meta for t in model.buffers()):
            raise RuntimeError("uninitialised vision buffer")
        output = model.eval()(*inputs, return_dict=True)
        result = {"before_merger": output.last_hidden_state, "merged": output.pooler_output}
        n = len(PATTERNS)
        if result["before_merger"].shape != (n * GRID**2, cfg.hidden_size):
            raise RuntimeError("incomplete vision tower")
        if result["merged"].shape != (
            n * (GRID // cfg.spatial_merge_size) ** 2,
            cfg.out_hidden_size,
        ):
            raise RuntimeError("incomplete vision merger")
        return {k: v.reshape(n, -1, v.shape[-1]).clone() for k, v in result.items()}, len(weights)


@torch.inference_mode()
def probe(config, original, packed):
    cfg = qwen.Qwen3_5VisionConfig.from_dict(json.loads(config.read_text())["vision_config"])
    cfg._attn_implementation = "sdpa"
    inputs = _inputs(cfg)
    if digest(original) != AUX_HASH:
        raise ValueError("expected the retained FP16 sidecar")
    expected, count = _forward(original, cfg, inputs)
    report = {
        "scope": "Complete Qwen3.5-4B vision tower and merger on deterministic synthetic tensors. "
        "No source images, language model or task quality measurements.",
        "device": "cpu",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "threads": torch.get_num_threads(),
        "dtype": "float16",
        "config_sha256": digest(config),
        "original": {"sha256": AUX_HASH, "bytes": original.stat().st_size},
        "blocks": cfg.depth,
        "tensors_loaded_strictly": count,
        "patterns": PATTERNS,
        "noise_seed": SEED,
        "grid_thw": inputs[1].tolist(),
        "patches_shape": list(inputs[0].shape),
        "patches_sha256": hashlib.sha256(inputs[0].numpy().tobytes()).hexdigest(),
        "outputs": {name: list(value.shape) for name, value in expected.items()},
        "results": {},
    }
    for bits, path in packed.items():
        with safe_open(path, framework="pt", device="cpu") as sidecar:
            selected = json.loads(sidecar.metadata()["matrices"])
        if len(selected) != cfg.depth * 4 + 2:
            raise ValueError("incomplete set of packed vision projections")
        with tempfile.TemporaryDirectory(prefix="rq-vision-") as directory:
            restored = Path(directory) / "fp16.safetensors"
            unpack_vision(path, restored, expected_bits=bits)
            result, loaded = _forward(restored, cfg, inputs)
            if count != loaded:
                raise RuntimeError("vision parameter coverage changed")
            row = {
                "bytes": path.stat().st_size,
                "sha256": digest(path),
                "restored_bytes": restored.stat().st_size,
                "packed_matrices": len(selected),
                "retained_tensors": loaded - len(selected),
            }
            for stage, target in expected.items():
                row[stage] = {
                    "aggregate": _errors(result[stage], target),
                    "patterns": {
                        name: _errors(result[stage][i], target[i])
                        for i, name in enumerate(PATTERNS)
                    },
                }
            report["results"][f"w{bits}"] = row
            print(bits, row["merged"]["aggregate"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "original", "w4", "w5", "w6", "w8", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("please use a fresh output path")
    torch.set_num_threads(2)
    report = probe(args.config, args.original, {b: getattr(args, f"w{b}") for b in (8, 4, 5, 6)})
    with args.output.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
