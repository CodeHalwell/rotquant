"""Opt-in single-token shared expert and route correction for the W6 Qwen4 run.

The original router, score normalisation and packed expert kernels are unchanged.
Install before the resident MLP graph wrappers. Offloaded experts keep their
ordinary selective host transfer and must stay outside graph capture.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from rotquant import moe_cuda
from scripts.qwen4_route_patch import Corrected
from scripts.qwen4_small_runtime import SplitMoE

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _safe_products(Activation, Up, Ids, Scores, Coefficients, Middle, Products):
        col = tl.arange(0, 512)
        tl.store(Middle + col, tl.load(Activation + col) * tl.load(Up + col))
        slots = tl.arange(0, 8)
        rank = tl.arange(0, 16)
        ids = tl.minimum(tl.maximum(tl.load(Ids + slots), 0), 255)
        scores = tl.load(Scores + slots)
        offsets = ids[:, None] * 9 + rank[None, :]
        coeff = tl.load(Coefficients + offsets, rank[None, :] < 9, other=0.0)
        products = coeff * scores[:, None]
        tl.store(Products + slots[:, None] * 9 + rank[None, :], products, rank[None, :] < 9)

    @triton.jit
    def _safe_sum(Routed, Correction, Switch, Down, Output):
        col = tl.program_id(0) * 128 + tl.arange(0, 128)
        corrected = tl.load(Routed + col) + tl.load(Correction + col)
        shared = tl.load(Switch) * tl.load(Down + col)
        tl.store(Output + col, corrected + shared)

    @triton.jit
    def _prepare(Projection, Ids, Scores, Coefficients, State):
        # One block writes the shared activation, sigmoid and the rank-nine
        # correction input. The router's selected slots retain their exact order.
        col = tl.arange(0, 512)
        gate = tl.load(Projection + col)
        up = tl.load(Projection + 512 + col)
        tl.store(State + col, (gate / (1.0 + tl.exp(-gate))) * up)
        switch = tl.load(Projection + 1024)
        tl.store(State + 512, 1.0 / (1.0 + tl.exp(-switch)))
        slot = tl.arange(0, 8)
        rank = tl.arange(0, 16)
        expert = tl.load(Ids + slot)
        prob = tl.load(Scores + slot)
        coeff = tl.load(
            Coefficients + expert[:, None] * 9 + rank[None, :],
            (expert[:, None] >= 0) & (expert[:, None] < 256) & (rank[None, :] < 9),
            other=0.0,
        )
        mixed = tl.sum(coeff * prob[:, None], axis=0)
        tl.store(State + 513 + rank, mixed, rank < 9)

    @triton.jit
    def _combine(Routed, Shared, State, Basis, Output):
        # A warp owns 64 adjacent output columns. Do not materialise the
        # residual projection or either of the two intermediate sums.
        col = tl.program_id(0) * 64 + tl.arange(0, 64)
        correction = tl.full((64,), 0.0, tl.float32)
        for k in tl.static_range(9):
            correction += tl.load(State + 513 + k) * tl.load(Basis + k * 2048 + col)
        corrected = tl.load(Routed + col) + correction
        shared = tl.load(Shared + col) * tl.load(State + 512)
        tl.store(Output + col, corrected + shared)


def _projection(branch):
    """Use the loader's adjacent gate, up and switch weights as one GEMV."""
    down, gate, up, switch = branch.fixed
    factors = branch.experts
    if not isinstance(branch, SplitMoE) or not isinstance(factors, Corrected):
        raise TypeError("Expected a corrected split expert branch")
    n = branch.router.size(0)
    if not 8 <= n <= 256:
        raise ValueError("Unexpected expert count")
    for value, shape in (
        (branch.router, (n, 2048)),
        (down, (2048, 512)),
        (gate, (512, 2048)),
        (up, (512, 2048)),
        (switch, (1, 2048)),
        (factors.coefficients, (256, 9)),
        (factors.basis, (9, 2048)),
    ):
        if (
            value.shape != shape
            or not value.is_contiguous()
            or value.dtype != torch.float32
            or value.device != branch.device
        ):
            raise ValueError("Invalid corrected branch tensor layout")
    if (
        up.data_ptr() != gate.data_ptr() + gate.nbytes
        or switch.data_ptr() != up.data_ptr() + up.nbytes
        or any(
            x.untyped_storage().data_ptr() != gate.untyped_storage().data_ptr()
            for x in (up, switch)
        )
    ):
        raise ValueError("Expected adjacent shared projections")
    return gate.as_strided((1025, 2048), (2048, 1))


def _token(x, branch, projection):
    # Keep the cuBLAS router separate. Combining its rows with the shared
    # matrix can change the reduction and flip closely spaced top-eight logits.
    rows = x.float().reshape(1, 2048)
    ids, scores = moe_cuda.route(rows, branch.router)
    factors = branch.experts
    projected = F.linear(rows, projection)
    if rows.is_cuda:
        state = rows.new_empty(522)
        _prepare[(1,)](projected, ids, scores, factors.coefficients, state, num_warps=2)
        middle = state[:512].view(1, 512)
    else:
        gate, up, switch = projected.split((512, 512, 1), dim=1)
        middle = F.silu(gate) * up
        mixture = (factors.coefficients[ids] * scores.unsqueeze(-1)).sum(1)
    shared = F.linear(middle, branch.fixed[0])
    # The original target handles resident or selectively staged split banks.
    routed = factors.target(rows, ids, scores)
    if rows.is_cuda:
        output = torch.empty_like(routed)
        _combine[(32,)](routed, shared, state, factors.basis, output, num_warps=1)
    else:
        output = (routed + mixture @ factors.basis) + shared * switch.sigmoid()
    return output.reshape_as(x).to(x.dtype)


def _safe_token(x, branch, _projection):
    rows = x.float().reshape(1, 2048)
    ids, scores = moe_cuda.route(rows, branch.router)
    factors = branch.experts
    routed = factors.target(rows, ids, scores)
    down, gate, up, switch = branch.fixed
    activation = F.silu(F.linear(rows, gate))
    expanded = F.linear(rows, up)
    if rows.is_cuda:
        middle = torch.empty_like(activation)
        products = rows.new_empty((1, 8, 9))
        _safe_products[(1,)](
            activation,
            expanded,
            ids,
            scores,
            factors.coefficients,
            middle,
            products,
            num_warps=2,
            enable_fp_fusion=False,
        )
    else:
        middle = activation * expanded
        products = factors.coefficients[ids.clamp(0, 255)] * scores.unsqueeze(-1)
    # Keep both reductions and all nonlinear functions in their original forms.
    correction = products.sum(1) @ factors.basis
    switch_value = F.linear(rows, switch).sigmoid()
    shared = F.linear(middle, down)
    if rows.is_cuda:
        output = torch.empty_like(routed)
        _safe_sum[(16,)](
            routed,
            correction,
            switch_value,
            shared,
            output,
            num_warps=1,
            enable_fp_fusion=False,
        )
    else:
        output = (routed + correction) + switch_value * shared
    return output.reshape_as(x).to(x.dtype)


class _Fused(nn.Module):
    single_token = staticmethod(_token)

    def __init__(self, adapter):
        super().__init__()
        self.original = adapter
        self.projection = _projection(adapter.branch)
        self.training = adapter.training

    @property
    def branch(self):
        return self.original.branch

    def forward(self, x):
        if (
            x.shape[-1:] != (2048,)
            or x.numel() != 2048
            or self.training
            or torch.is_grad_enabled()
            or x.device != self.branch.device
            or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        ):
            return self.original(x)
        with torch.autocast(x.device.type, enabled=False):
            return self.single_token(x, self.branch, self.projection)


class _Safe(_Fused):
    single_token = staticmethod(_safe_token)


def install(model):
    """Wrap all corrected adapters atomically and report bank placement."""
    return _install(model, _Fused)


def install_safe(model):
    """Fuse only FP32 pointwise ops. Keep all projection shapes and reductions."""
    return _install(model, _Safe)


def _install(model, wrapper):
    layers = list(model.text.layers)
    replacements = []
    for layer in layers:
        adapter = layer.mlp
        # qwen4_speed can be run as __main__, so check the actual packed
        # branch type, not the identity of that script's local adapter class.
        if (
            not isinstance(adapter, nn.Module)
            or isinstance(adapter, _Fused)
            or not isinstance(getattr(adapter, "branch", None), SplitMoE)
        ):
            raise TypeError("Expected an unwrapped packed adapter")
        if adapter.branch.device.type == "cuda" and triton is None:
            raise RuntimeError("CUDA fused dispatch requires Triton")
        replacements.append(wrapper(adapter))
    offloaded = sum(bool(m.branch.host_nbytes) for m in replacements)
    for layer, module in zip(layers, replacements, strict=True):
        layer.mlp = module
    return {"installed": len(layers), "resident": len(layers) - offloaded, "offloaded": offloaded}


def _matches(probes, weights, merged):
    """Check the actual GEMV reduction on this device, including signed zeros."""
    checks = []
    for row in probes.split(1):
        separate = torch.cat([F.linear(row, w) for w in weights], dim=1)
        combined = F.linear(row, merged)
        checks.append((separate.view(torch.int32) == combined.view(torch.int32)).all())
    return bool(torch.stack(checks).all())


class _Exact(_Fused):
    """Combine only matched GEMVs. Keep switch, correction and FP32 arithmetic intact."""

    def __init__(self, adapter, probes):
        super().__init__(adapter)
        branch = self.branch
        down, gate, up, switch = branch.fixed
        # Preserve the contiguous shared layout, including switch, for prefill.
        # All original views will refer to the same allocation as the new GEMV.
        combined = torch.cat((branch.router, gate, up, switch, down.view(512, 2048)))
        n = len(branch.router)
        projection = combined[: n + 1024]
        self.mode = "unchanged"
        if _matches(probes, (branch.router, gate, up), projection):
            self.mode = "router_gate_up"
            self.projection = projection
        elif _matches(probes, (gate, up), self.projection[:1024]):
            self.mode = "gate_up"
            self.projection = self.projection[:1024]

    def bind(self):
        if self.mode == "router_gate_up":
            n = len(self.branch.router)
            full = self.projection.as_strided((n + 1025 + 512, 2048), (2048, 1))
            router, gate, up, switch, down = full.split((n, 512, 512, 1, 512))
            self.branch.router = router
            self.branch.fixed = (down.view(2048, 512), gate, up, switch)

    def forward(self, x):
        if (
            x.shape[-1:] != (2048,)
            or x.numel() != 2048
            or not x.is_contiguous()
            or self.training
            or torch.is_grad_enabled()
            or x.device != self.branch.device
            or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        ):
            return self.original(x)
        with torch.autocast(x.device.type, enabled=False):
            rows = x.float().reshape(1, 2048)
            branch = self.branch
            down, _, _, switch = branch.fixed
            if self.mode == "router_gate_up":
                logits, gate, up = F.linear(rows, self.projection).split(
                    (len(branch.router), 512, 512), dim=1
                )
                scores, ids = logits.softmax(-1).topk(moe_cuda._TOP_K, dim=-1)
                scores = scores / scores.sum(-1, keepdim=True)
            else:
                ids, scores = moe_cuda.route(rows, branch.router)
                gate, up = F.linear(rows, self.projection).chunk(2, dim=1)
            routed = branch.experts(rows, ids, scores)
            z = F.silu(gate) * up
            shared = F.linear(rows, switch).sigmoid() * F.linear(z, down)
            return (routed + shared).reshape_as(x).to(x.dtype)


@torch.inference_mode()
def install_exact(model):
    """Try merged GEMVs, with a per-layer bitwise check before graph capture.

    A matching probe is device-specific. Verify the target workload separately.
    There is no Triton dependency or per-token check in this path.
    """
    layers = list(model.text.layers)
    candidates = []
    generator = torch.Generator(device="cpu").manual_seed(71)
    probe = torch.randn(6, 2048, generator=generator, device="cpu", dtype=torch.float32)
    probe[1::2] = probe[1::2].half().float()
    probes = {}
    for layer in layers:
        adapter = layer.mlp
        if (
            not isinstance(adapter, nn.Module)
            or isinstance(adapter, _Fused)
            or not isinstance(getattr(adapter, "branch", None), SplitMoE)
        ):
            raise TypeError("Expected an unwrapped packed adapter")
        device = adapter.branch.device
        if device not in probes:
            probes[device] = probe.to(device)
        with torch.autocast(device.type, enabled=False):
            candidates.append(_Exact(adapter, probes[device]))
    counts = {mode: 0 for mode in ("router_gate_up", "gate_up", "unchanged")}
    offloaded = 0
    for layer, candidate in zip(layers, candidates, strict=True):
        counts[candidate.mode] += 1
        if candidate.mode != "unchanged":
            candidate.bind()
            layer.mlp = candidate
            offloaded += bool(candidate.branch.host_nbytes)
    installed = len(layers) - counts["unchanged"]
    return {
        "installed": installed,
        "resident": installed - offloaded,
        "offloaded": offloaded,
        **counts,
    }
