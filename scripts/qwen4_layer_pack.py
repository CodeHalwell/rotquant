"""Calibrate and pack a complete Qwen4 routed MLP with bounded CPU/CUDA batches.

Use optimise(layer_idx, state, x, output) with the BF16 state relative to
the decoder layer's mlp and the FP32 calibration inputs at its router.
The directory is directly readable by pack_qwen4_moe.load_moe.
"""

from __future__ import annotations

import json
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F

from rotquant import checkpoint
from rotquant.auto_calibration import _seed
from rotquant.pack import PackedTensor
from rotquant.quantize import (
    QuantConfig,
    QuantizedWeight,
    Quantizer,
    _encoded_storage_scales,
    _quantize_groups,
)
from rotquant.rotate import RandomizedHadamard, fwht
from scripts import pack_qwen4_moe as packed
from scripts.probe_qwen4_moe import MODEL, REVISION, _upgrades

load_moe = packed.load_moe
ROLES = ("gate_up", "down")
SHARED = (
    "shared_expert.down_proj.weight",
    "shared_expert.gate_proj.weight",
    "shared_expert.up_proj.weight",
    "shared_expert_gate.weight",
)


def _validate(layer_idx, state, x):
    n, d, h = packed.COUNT, packed.WIDTH, packed.INNER
    if type(layer_idx) is not int or not 0 <= layer_idx < 40:
        raise ValueError("expected a decoder layer index in [0, 40)")
    shapes = {
        "gate.weight": (n, d),
        "experts.gate_up_proj": (n, 2 * h, d),
        "experts.down_proj": (n, d, h),
        **dict(zip(SHARED, [(d, h), (h, d), (h, d), (1, d)], strict=True)),
    }
    for name, shape in shapes.items():
        value = state.get(name)
        if (
            not isinstance(value, torch.Tensor)
            or value.device.type != "cpu"
            or value.dtype != torch.bfloat16
            or value.shape != shape
        ):
            raise ValueError(f"expected BF16 CPU tensor {name} with shape {shape}")
    if (
        x.dtype != torch.float32
        or x.ndim != 2
        or x.shape[-1] != d
        or not x.numel()
        or not torch.isfinite(x).all()
    ):
        raise ValueError("expected nonempty finite FP32 calibration [tokens, hidden]")
    if d % 128 or h % 128 or d * h % (128 * 256):
        raise ValueError("expert matrices must end on a scale metadata boundary")


def _words(codes, bits):
    """Pack aligned rows LSB-first using fixed 8-code lanes without scatter."""
    lane = codes.reshape(-1, 8).int()
    shifts = torch.arange(8, dtype=torch.int32, device=lane.device) * bits
    chunks = (lane << shifts).sum(-1, dtype=torch.int32)
    if bits == 4:
        return chunks
    if bits != 3:
        raise ValueError("expected W3 or W4 codes")
    a, b, c, d = chunks.view(-1, 4).unbind(1)
    return torch.stack(
        (a | (b << 24), (b >> 8) | (c << 16), (c >> 16) | (d << 8)), dim=-1
    ).flatten()


def _rotate(values, signs):
    signed = values * signs.to(device=values.device, dtype=values.dtype)
    return fwht(signed.reshape(-1, 128), normalize=True).reshape_as(values)


def _quantize(rotated, q):
    # Expert boundaries are exact multiples of 256 primary scales. Fitting
    # stacked rows preserves the per-expert grid and all second-level offsets.
    batch, rows, width = rotated.shape
    matrix = rotated.reshape(-1, width)
    scales, stored, offsets, steps = _encoded_storage_scales(q.select_scales(matrix), 8, 256)
    decoded, codes = _quantize_groups(matrix, scales, q.codebook, 128)
    bits = q.cfg.bits
    words = _words(codes, bits).cpu().view(batch, -1)
    stored = stored.cpu().view(batch, rows, -1)
    offsets = offsets.cpu().view(batch, -1)
    steps = steps.cpu().view(batch, -1)
    count = rows * width
    weights = [
        QuantizedWeight(
            packed=PackedTensor(words[i], (count,), bits, count),
            scales=stored[i],
            codebook=q.codebook,
            group_size=128,
            out_features=rows,
            in_features=width,
            scale_offsets=offsets[i],
            scale_steps=steps[i],
            scale_quant_group_size=256,
            scale_bits_main=8.0,
        )
        for i in range(batch)
    ]
    return weights, decoded.reshape_as(rotated)


def _project(site, role, ids, state, device, quantizers):
    data = state[f"experts.{role}_proj"]
    source = torch.index_select(data, 0, torch.tensor(ids, device=data.device)).to(
        device=device, dtype=torch.float32
    )
    signs = torch.stack(
        [
            RandomizedHadamard(
                source.size(-1), block=128, seed=_seed(f"{site}.experts.{e}.{role}_proj", 0, 0)
            ).signs
            for e in ids
        ]
    )
    diagonal = signs.to(device).unsqueeze(1)
    rotated = _rotate(source, diagonal)
    fits = {bits: _quantize(rotated, q) for bits, q in quantizers.items()}
    return signs, diagonal, source, fits


def _forward(x, gu, down):
    gate, up = F.linear(x, gu).chunk(2, -1)
    return F.linear(F.silu(gate) * up, down)


def _gain(x, scores, i, gu, down):
    ref = _forward(x, gu[2][i], down[2][i]) * scores
    rotated = _rotate(x, gu[1][i])
    errors = []
    for bits in (3, 4):
        gate, up = F.linear(rotated, gu[3][bits][1][i]).chunk(2, -1)
        z = _rotate(F.silu(gate) * up, down[1][i])
        y = F.linear(z, down[3][bits][1][i]) * scores
        errors.append((y - ref).double().square().sum())
    return errors[0] - errors[1]


def _routes(x, router):
    p = F.linear(x, router.to(device=x.device, dtype=x.dtype)).softmax(-1)
    scores, ids = p.topk(packed.TOP_K, dim=-1)
    scores = scores / scores.sum(-1, keepdim=True)
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite routing weights")
    indices = ids.cpu().T
    traffic = {}
    for e in indices.unique().tolist():
        pos, idx = torch.where(indices == e)
        traffic[e] = (idx.to(x.device), pos.to(x.device))
    return traffic, scores


def _batches(traffic, quantizers, batch):
    cold = sorted(set(range(packed.COUNT)) - traffic.keys())
    for group, qs in ((list(traffic), quantizers), (cold, {3: quantizers[3]})):
        for start in range(0, len(group), batch):
            yield group[start : start + batch], qs


class CudaScaleQuantizer(Quantizer):
    """Opt-in fused 41-point Gaussian search for complete 128-wide expert groups."""

    def _mse_search_scales(self, w, rms):
        from rotquant.moe_scale_cuda import search

        if self.cfg.group_size != 128 or w.shape[1] % 128 or self.cfg.mse_search_grid != 41:
            raise ValueError("Expected complete groups and 41 scale candidates")
        grid = torch.linspace(*self.cfg.mse_search_bounds, 41, device=w.device)
        return search(w.contiguous().view(-1, 128), rms, grid, self.codebook.centroids.to(w.device))


def _fit(site, state, x, *, cuda_scale_search=False):
    traffic, scores = _routes(x, state["gate.weight"])
    quantizer = CudaScaleQuantizer if cuda_scale_search else Quantizer
    qs = {
        b: quantizer(QuantConfig(bits=b, group_size=128, scale="mse_search", scale_bits=8))
        for b in (3, 4)
    }
    variants = {}
    gains = {}
    # Cap the working set by the largest projection. Small fixtures also
    # exercise multi-expert scale grids and serialisation on CPU.
    max_elements = 2**23 if x.is_cuda else 2**21
    batch = min(4, max(1, max_elements // (2 * packed.INNER * packed.WIDTH)))
    for ids, quantizers in _batches(traffic, qs, batch):
        gu, down = (_project(site, role, ids, state, x.device, quantizers) for role in ROLES)
        for i, e in enumerate(ids):
            for bits in quantizers:
                variants[e, bits] = [(p[0][i], p[3][bits][0][i]) for p in (gu, down)]
            if e in traffic:
                idx, pos = traffic[e]
                gains[e] = _gain(x[idx], scores[idx, pos, None], i, gu, down)
        del gu, down
    values = torch.stack(list(gains.values()))
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite calibration gain")
    rows = [
        {"id": e, "gain": g, "calibration_hits": len(traffic[e][0])}
        for e, g in zip(gains, values.cpu().tolist(), strict=True)
    ]
    return variants, rows


def _save(path, site, state, variants, upgrades):
    from safetensors.torch import save_file

    tensors = {
        "router": state["gate.weight"].contiguous(),
        "shared": torch.cat([state[k].flatten() for k in SHARED]),
    }
    if not torch.isfinite(tensors["shared"]).all():
        raise ValueError("nonfinite protected shared branch")
    specs = []
    for e in range(packed.COUNT):
        for signs, weight in variants[e, 4 if e in upgrades else 3]:
            index = len(specs)
            tensors[f"signs_{index}"] = signs
            specs.append(checkpoint._quantized_weight_spec(index, weight, tensors))
    save_file(tensors, path / packed.PAYLOAD)
    manifest = {
        "format": packed.FORMAT,
        "model": MODEL,
        "revision": REVISION,
        "site": site,
        "shape": [packed.COUNT, packed.WIDTH, packed.INNER],
        "top_k": packed.TOP_K,
        "w4": upgrades,
        "projections": specs,
        "weights_sha256": checkpoint._sha256(path / packed.PAYLOAD),
    }
    meta = path / "manifest.json"
    meta.write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False))
    return {
        "manifest_sha256": checkpoint._sha256(meta),
        "artifact_bytes": sum(p.stat().st_size for p in path.iterdir()),
        "tensor_bytes": sum(t.nbytes for t in tensors.values()),
    }


def _destinations(output, traffic_output):
    paths = [Path(output)]
    if traffic_output is not None:
        paths.append(Path(traffic_output))
        a, b = (p.resolve() for p in paths)
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError("choose separate output directories")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    return paths


def _traffic_upgrades(rows, count):
    ranked = sorted(rows, key=lambda r: (-r["calibration_hits"], r["id"]))
    return sorted(r["id"] for r in ranked[:count])


def _publish(paths, site, state, variants, plans):
    # Stage all arms before publishing either. Reserve new directories with
    # exclusive mkdir and make each manifest visible only after its payload.
    staged, reports = [], []
    with ExitStack() as stack:
        for path, selected in zip(paths, plans, strict=True):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=path.parent)))
            staged.append(tmp)
            reports.append(_save(tmp, site, state, variants, selected))
        if len({r["tensor_bytes"] for r in reports}) != 1:
            raise RuntimeError("traffic comparison changed the tensor byte budget")
        for path, tmp in zip(paths, staged, strict=True):
            path.mkdir()
            for filename in (packed.PAYLOAD, "manifest.json"):
                (tmp / filename).rename(path / filename)
    return reports


@torch.no_grad()
def optimise(layer_idx, state, x, output, *, traffic_output=None, cuda_scale_search=False):
    """Select W4 by gain and optionally export the same number by traffic alone."""
    start = time.monotonic()
    paths = _destinations(output, traffic_output)
    _validate(layer_idx, state, x)
    site = f"model.language_model.layers.{layer_idx}.mlp"
    variants, rows = _fit(site, state, x, cuda_scale_search=cuda_scale_search)
    upgrades = _upgrades(rows)
    plans = [upgrades]
    if traffic_output is not None:
        plans.append(_traffic_upgrades(rows, len(upgrades)))
    reports = _publish(paths, site, state, variants, plans)
    report = reports[0]
    if traffic_output is not None:
        report["traffic"] = {**reports[1], "upgraded_to_w4": plans[1]}
    return {
        **report,
        "layer_idx": layer_idx,
        "device": str(x.device),
        "calibration_tokens": len(x),
        "calibration_experts": len(rows),
        "w3": packed.COUNT - len(upgrades),
        "w4": len(upgrades),
        "upgraded_to_w4": upgrades,
        "allocation": [4 if e in upgrades else 3 for e in range(packed.COUNT)],
        "gains": rows,
        "seconds": time.monotonic() - start,
    }
