"""Rotated, chunked expert overlays and per-application MoE routing diagnostics."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from contextlib import contextmanager

import torch

from . import checkpoint
from .quantize import QuantConfig, Quantizer
from .rotate import RandomizedHadamard
from .special_sources import digest

_FORMAT = "rotquant-fused-expert-overlay-v1"
_CHUNK = 2  # keep the largest FP32 fitting temporary below 43 MB


def _in_core(layout, index):
    return layout["core_start"] <= index < layout["core_end"]


def _experts(layers, layout):
    if len(layers) != layout["unique_layers"]:
        raise ValueError("Wrong number of decoder layers")
    count, width, hidden = (layout[k] for k in ("experts", "hidden_size", "intermediate_size"))
    seen = set()
    targets = []
    for i, layer in enumerate(layers):
        bank = layer.mlp.experts
        for role, shape in (
            ("gate_up_proj", (count, 2 * hidden, width)),
            ("down_proj", (count, width, hidden)),
        ):
            param = getattr(bank, role)
            if (
                tuple(param.shape) != shape
                or param.dtype not in {torch.float32, torch.float16, torch.bfloat16}
                or param.is_meta
                or param.data_ptr() in seen
                or not param.is_contiguous()
            ):
                raise ValueError(
                    f"Expected distinct, loaded floating fused expert bank at {i}.{role}"
                )
            seen.add(param.data_ptr())
            targets.append((i, role, param))
    if sum(t.numel() for _, _, t in targets) != layout["expert_parameters"]:
        raise ValueError("Expert coverage mismatch")
    return targets


def _chunks(layers, layout, recipe):
    for i, role, bank in _experts(layers, layout):
        bits = recipe["bits"]
        if _in_core(layout, i):
            bits = recipe.get("core_bits", bits)
        for j in range(0, len(bank), _CHUNK):
            name = f"{i:03d}-{role}-{j:04d}.safetensors"
            yield name, bank[j : j + _CHUNK].flatten(0, 1), bits


@torch.no_grad()
def pack_experts(layers, layout, recipe, destination, seed):
    """Write only the new experts. Vision, routers, heads and other weights stay upstream."""
    from safetensors.torch import save_file

    destination.mkdir()
    files, quantizers = {}, {}
    for name, matrix, bits in _chunks(layers, layout, recipe):
        if bits not in quantizers:
            quantizers[bits] = Quantizer(QuantConfig(bits=bits, group_size=128, scale_bits=8))
        rotation_seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little"
        )
        rotation = RandomizedHadamard(matrix.size(1), block=128, seed=rotation_seed)
        rotated = rotation.rotate_weight(matrix.float())
        quant = quantizers[bits].quantize_weight(rotated)
        tensors = {"signs": rotation.signs}
        spec = checkpoint._quantized_weight_spec(0, quant, tensors)
        path = destination / name
        save_file(tensors, path, metadata={"quant": json.dumps(spec)})
        files[name] = digest(path)
    manifest = destination / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "format": _FORMAT,
                "recipe": recipe,
                "layout": layout,
                "seed": seed,
                "files": files,
            },
            indent=2,
            sort_keys=True,
        )
    )
    size = sum(p.stat().st_size for p in destination.iterdir())
    return {
        "manifest_sha256": digest(manifest),
        "requires_source": True,
        "bytes": size,
        "bits_per_expert_weight": 8 * size / layout["expert_parameters"],
        "estimated_payload_bytes": layout["verified_inference_bytes"]
        - layout["expert_source_bytes"]
        + size,
    }


@torch.no_grad()
def restore_experts(layers, layout, recipe, directory, pin):
    """Restore the saved codes through dense reference arithmetic for paired evaluation."""
    from safetensors import safe_open

    path = directory / "manifest.json"
    if digest(path) != pin:
        raise ValueError("Overlay manifest digest mismatch")
    manifest = json.loads(path.read_bytes())
    if (manifest["format"], manifest["recipe"], manifest["layout"]) != (_FORMAT, recipe, layout):
        raise ValueError("Overlay source, layout or recipe changed")
    files = manifest["files"]
    # Check all bytes and destination shapes before overwriting any parameters.
    names = {name for name, _, _ in _chunks(layers, layout, recipe)}
    if names != files.keys() or any(digest(directory / name) != files[name] for name in names):
        raise ValueError("Missing or corrupted expert overlay")
    for name, matrix, bits in _chunks(layers, layout, recipe):
        with safe_open(directory / name, framework="pt", device=str(matrix.device)) as handle:
            spec = json.loads(handle.metadata()["quant"])
            q = checkpoint._read_quantized_weight(handle, spec, entropy_coded=False)
            signs = handle.get_tensor("signs")
            if (
                (q.out_features, q.in_features) != tuple(matrix.shape)
                or q.packed.bits != bits
                or q.group_size != 128
                or q.scale_bits_main != 8
                or signs.shape != matrix.shape[1:]
                or signs.dtype != torch.int8
                or not ((signs == 1) | (signs == -1)).all()
            ):
                raise ValueError("Invalid expert overlay metadata")
            q.packed.validate()
            rot = RandomizedHadamard(matrix.size(1), block=128, seed=0, device=matrix.device)
            rot.load_state_dict({"signs": signs})
            matrix.copy_(rot.inverse_activation(q.dequantize()))


@contextmanager
def trace_routes(layers, layout):
    """Capture only the teacher-forced pass. Never include sampled generation tokens."""
    trace = {}
    calls = Counter()

    def record(layer, output):
        _, _, ids = output
        if ids.ndim != 2 or ids.size(-1) != layout["top_k"] or ids.numel() == 0:
            raise ValueError("Missing routing decisions")
        calls[layer] += 1
        trace[layer, calls[layer]] = ids.detach().to(device="cpu", dtype=torch.int32)

    handles = []
    try:
        for i, layer in enumerate(layers):
            handles.append(layer.mlp.gate.register_forward_hook(lambda m, x, y, i=i: record(i, y)))
        yield trace
        if len(layers) != layout["unique_layers"] or any(
            calls[i] != (layout["passes"] if _in_core(layout, i) else 1) for i in range(len(layers))
        ):
            raise ValueError("Router execution does not match the loop schedule")
    finally:
        for hook in handles:
            hook.remove()


def routing_drift(references, candidates, layout):
    """Order-invariant top-k set overlap because Inkling routes with sorted=False."""
    hits = Counter()
    counts = Counter()
    for teacher, student in zip(references, candidates, strict=True):
        if not teacher or teacher.keys() != student.keys():
            raise ValueError("Incompatible router traces")
        for key, chosen in teacher.items():
            i, call = key
            actual = student[key]
            if actual.shape != chosen.shape:
                raise ValueError("Router input token coverage changed")
            matches = int((chosen[..., None] == actual[:, None, :]).any(-1).sum())
            name = f"core_pass_{call}" if _in_core(layout, i) else "single_pass"
            for group in ("all", name, f"layer_{i}_pass_{call}"):
                hits[group] += matches
                counts[group] += chosen.numel()
    return {key: {"assignments": n, "top_k_overlap": hits[key] / n} for key, n in counts.items()}
