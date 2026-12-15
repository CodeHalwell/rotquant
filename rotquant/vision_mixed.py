"""Combine compatible rotated vision projections at a per-matrix width."""

from __future__ import annotations

import json
import math
import os
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from .pack import PackedTensor, unpack_indices
from .vision_packing import _CENTROIDS, _GROUP, _LINEAR, _PREFIX, _decode, _write

FORMAT = "rotquant-vision-mixed-v1"
WIDTHS = (4, 5, 6, 8)
FIELDS = (".codes", ".scales", ".signs")


def allocate(scores, allowance):
    """Minimise total measured cost with a byte allowance above all W4.

    scores[name][width] = (extra code bytes above W4, finite distortion).
    The caller reserves file headers, grids and other fixed metadata.
    """
    if not scores or type(allowance) is not int or allowance < 0:
        raise ValueError("expected scores and a nonnegative byte allowance")
    states = {0: (0.0, ())}
    names = sorted(scores)
    for name in names:
        choices = scores[name]
        if not choices:
            raise ValueError("missing candidate widths")
        updated = {}
        for bits, (extra, error) in sorted(choices.items()):
            if (
                type(bits) is not int
                or bits not in WIDTHS
                or type(extra) is not int
                or extra < 0
                or not math.isfinite(error)
                or error < 0
            ):
                raise ValueError("invalid width, byte count or distortion")
            for size, (loss, plan) in states.items():
                if size + extra > allowance:
                    continue
                new = (loss + error, plan + (bits,))
                if size + extra not in updated or new < updated[size + extra]:
                    updated[size + extra] = new
        # A cheaper state of equal or lower error dominates all extensions.
        best = math.inf
        states = {}
        for size, item in sorted(updated.items()):
            if item[0] < best:
                states[size] = item
                best = item[0]
        if not states:
            raise ValueError("no allocation fits the byte allowance")
    size = min(states, key=lambda k: (states[k][0], k))
    loss, plan = states[size]
    return dict(zip(names, plan)), size, loss


def _codebook(tensor, bits):
    if (
        tensor.dtype != torch.float32
        or tensor.shape != (1 << bits,)
        or not tensor.isfinite().all()
        or not (tensor.diff() > 0).all()
    ):
        raise ValueError("invalid mixed vision codebook")
    return tensor


def decode_projection(source, name, bits, grid, rows=None):
    """Read full rows, optionally selecting a small calibration subset."""
    prefix = _PREFIX + name
    codes, scales, signs = (source.get_tensor(prefix + field) for field in FIELDS)
    if (
        codes.dtype != torch.uint8
        or codes.ndim != 2
        or not codes.numel()
        or codes.shape[1] % (bits * _GROUP // 8)
    ):
        raise ValueError("invalid mixed vision code shape")
    width = codes.shape[1] * 8 // bits
    if rows is not None:
        codes = codes.index_select(0, rows)
        scales = scales.index_select(0, rows)
    if bits != 8:
        shape = (codes.size(0), width)
        codes = unpack_indices(
            PackedTensor(codes.flatten().view(torch.int32), shape, bits, math.prod(shape))
        ).byte()
    return _decode(codes, scales, signs, grid)


def _matrix_keys(names):
    return {_PREFIX + name + field for name in names for field in FIELDS}


def _validate_plan(plan):
    if (
        not isinstance(plan, dict)
        or not plan
        or any(
            not isinstance(name, str)
            or not _LINEAR.fullmatch(name)
            or type(bits) is not int
            or bits not in WIDTHS
            for name, bits in plan.items()
        )
    ):
        raise ValueError("invalid mixed vision allocation")


def _validate_keys(source, expected):
    keys = set(source.keys())
    if {k for k in keys if k.startswith(_PREFIX)} != expected or any(
        _LINEAR.fullmatch(k) for k in keys
    ):
        raise ValueError("inconsistent mixed vision tensor set")
    return keys - expected


@torch.inference_mode()
def pack_mixed_vision(sources, plan, destination):
    """Copy code streams, scales, signs and one codebook per selected width."""
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    _validate_plan(plan)
    with ExitStack() as stack:
        tensors = {}
        common = None
        metadata = None
        signature = None
        for bits in sorted(set(plan.values())):
            source = stack.enter_context(safe_open(sources[bits], framework="pt", device="cpu"))
            spec = source.metadata() or {}
            names = json.loads(spec.get("matrices", "null"))
            if (
                spec.get("format") != f"rotquant-vision-w{bits}-v1"
                or not isinstance(names, list)
                or sorted(names) != sorted(plan)
            ):
                raise ValueError("incompatible vision donor")
            keys = _validate_keys(source, _matrix_keys(plan) | {_CENTROIDS})
            sizes = {k: source.get_slice(_PREFIX + k + ".scales").get_shape() for k in names}
            if common is None:
                common, signature = keys, sizes
                metadata = spec["source_metadata"]
                tensors.update({k: source.get_tensor(k) for k in keys})
            elif (
                keys != common
                or sizes != signature
                or spec["source_metadata"] != metadata
                or any(not torch.equal(tensors[k], source.get_tensor(k)) for k in keys)
            ):
                raise ValueError("vision donors have different topology or retained tensors")
            tensors[f"{_CENTROIDS}.{bits}"] = _codebook(source.get_tensor(_CENTROIDS), bits)
            for name, width in plan.items():
                if width == bits:
                    for field in FIELDS:
                        key = _PREFIX + name + field
                        tensors[key] = source.get_tensor(key)
        _write(
            tensors,
            {
                "format": FORMAT,
                "source_metadata": metadata,
                "widths": json.dumps(plan, sort_keys=True, separators=(",", ":")),
            },
            Path(destination),
        )


@torch.inference_mode()
def unpack_mixed_vision(source, destination):
    """Restore a standalone FP16 Qwen3.5 vision sidecar at a fresh path."""
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    with safe_open(source, framework="pt", device="cpu") as packed:
        spec = packed.metadata() or {}
        if spec.get("format") != FORMAT:
            raise ValueError("unsupported mixed vision format")
        plan = json.loads(spec.get("widths", "null"))
        _validate_plan(plan)
        widths = set(plan.values())
        keys = _validate_keys(packed, _matrix_keys(plan) | {f"{_CENTROIDS}.{b}" for b in widths})
        grids = {b: _codebook(packed.get_tensor(f"{_CENTROIDS}.{b}"), b) for b in widths}
        metadata = json.loads(spec["source_metadata"])
        if metadata is not None and (
            not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values())
        ):
            raise ValueError("invalid original vision metadata")
        tensors = {k: packed.get_tensor(k) for k in keys}
        for name, bits in plan.items():
            tensors[name] = decode_projection(packed, name, bits, grids[bits])
        _write(tensors, metadata, Path(destination))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=unpack_mixed_vision.__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    unpack_mixed_vision(args.source, args.destination)
