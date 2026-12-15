"""Qwen4 packed experts staged from CPU for devices with limited GPU memory."""

from __future__ import annotations

import sys

import torch

from . import moe_cuda
from .moe_cuda import _INNER, _TOP_K, _WIDTH, FusedExperts, FusedMoE


class _HostBank:
    """Immutable expert pairs in the same validated byte layout as FusedExperts."""

    def __init__(self, experts):
        self.data, self.descriptors = moe_cuda._pack(experts)
        self.starts = self.descriptors[::2, 0].tolist() + [self.data.numel()]

    @property
    def nbytes(self):
        return self.data.nbytes + self.descriptors.nbytes

    def select(self, ids, *, pin=False):
        """Gather eight expert pairs in slot order, preserving affine scale metadata."""
        if len(ids) != _TOP_K or any(e < 0 or e >= len(self.starts) - 1 for e in ids):
            raise IndexError("invalid routed expert IDs")
        chunks, deltas = [], []
        size = 0
        for e in ids:
            start, end = self.starts[e : e + 2]
            chunks.append(self.data[start:end])
            deltas.append(size - start)
            size += end - start
        # Only the transient decode slab is pinned. Pinning every layer would
        # lock several GB of host memory for the lifetime of the model.
        data = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=pin)
        torch.cat(chunks, out=data)
        slots = torch.tensor(ids, dtype=torch.long, device="cpu")
        desc = self.descriptors.view(-1, 2, 8).index_select(0, slots)
        desc[:, :, :6] += desc.new_tensor(deltas)[:, None, None]
        # FP16 scales have no affine arrays. Keep both null offsets at zero.
        desc[:, :, 2:4].masked_fill_(desc[:, :, 7:8] == 0, 0)
        return data, desc.view(-1, 8)


class _StagedExperts(FusedExperts):
    """One call's device buffers. Use the resident kernel's launch and stream handling."""

    def __init__(self, lib, device, data, descriptors):
        self._lib = lib
        self.device = device
        self._data = data.to(device, non_blocking=True)
        self._descriptors = descriptors.to(device, non_blocking=True)


class _OffloadedExperts:
    nbytes = 0  # No persistent device expert tensors.

    def __init__(self, packed_moe, device):
        device = torch.device(device)
        if device.type != "cuda" or not sys.platform.startswith("linux") or not torch.version.cuda:
            raise RuntimeError("OffloadedMoE requires Linux with NVIDIA CUDA")
        compiler = moe_cuda._nvcc()
        capability = torch.cuda.get_device_capability(device)
        if not compiler or capability < (7, 5):
            raise RuntimeError("OffloadedMoE requires SM75 or newer and nvcc")
        self.device = (
            device
            if device.index is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        self.bank = _HostBank(packed_moe.experts)
        self._lib = moe_cuda._compile(compiler, capability)

    @property
    def host_nbytes(self):
        return self.bank.nbytes

    @torch.no_grad()
    def __call__(self, x, ids, scores):
        moe_cuda._check_inputs(x, ids, scores, self.device)
        with torch.cuda.device(self.device):
            if len(x) == 1:
                # Only the eight IDs synchronize to CPU. Scores remain on GPU
                # in the original slot order, including repeated expert IDs.
                try:
                    data, desc = self.bank.select(ids[0].tolist(), pin=True)
                except IndexError:
                    return torch.full_like(x, float("nan"))
                ids = torch.arange(_TOP_K, device=self.device, dtype=torch.long)[None]
            else:
                data, desc = self.bank.data, self.bank.descriptors
            return _StagedExperts(self._lib, self.device, data, desc)(x, ids, scores)


class OffloadedMoE(FusedMoE):
    """FP32 CUDA router and shared path with CPU-resident packed W3/W4 experts.

    Single-token decoding stages the eight selected expert pairs. Prefill stages
    one full packed layer. Inherited nbytes measures persistent device storage
    only. host_nbytes measures the retained packed CPU tensors and descriptors.
    """

    def __init__(self, packed_moe, device="cuda"):
        router, fixed = packed_moe.router, packed_moe.shared
        size = _WIDTH * _INNER
        if (
            router.shape != (len(packed_moe.experts), _WIDTH)
            or fixed.shape != (3 * size + _WIDTH,)
            or any(
                t.device.type != "cpu"
                or t.dtype not in (torch.bfloat16, torch.float32)
                or t.layout != torch.strided
                or not torch.isfinite(t).all()
                for t in (router, fixed)
            )
        ):
            raise ValueError("expected finite CPU Qwen4 router and shared expert tensors")
        self.experts = _OffloadedExperts(packed_moe, device)
        self.device = self.experts.device
        self.router = router.detach().to(self.device, torch.float32).contiguous()
        weights = fixed.detach().to(self.device, torch.float32).contiguous()
        down, gate, up, switch = weights.split([size, size, size, _WIDTH])
        self.fixed = (
            down.view(_WIDTH, _INNER),
            gate.view(_INNER, _WIDTH),
            up.view(_INNER, _WIDTH),
            switch.view(1, _WIDTH),
        )

    @property
    def host_nbytes(self):
        return self.experts.host_nbytes
