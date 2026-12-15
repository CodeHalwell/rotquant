"""Direct CUDA inference from independent packed gate, up and down projections."""

from __future__ import annotations

import torch

from rotquant import moe_cuda, moe_offload
from scripts.qwen4_small_fit import COST, GROUPS

_BOOK_SIZES = (3, 4, 8, 16)


def _checked(data, key, dtype, shape):
    t = data[key]
    if t.device.type != "cpu" or t.dtype != dtype or t.shape != shape or not t.is_contiguous():
        raise ValueError(f"Unexpected {key} tensor")
    if dtype == torch.int8 and not (t.abs() == 1).all():
        raise ValueError("Invalid diagonal signs")
    if dtype.is_floating_point and not t.isfinite().all():
        raise ValueError(f"Non-finite {key} tensor")
    return t


def _book(data, b):
    v = _checked(data, f"book{b}", torch.float32, (_BOOK_SIZES[b - 1],))
    if not torch.all(v[1:] > v[:-1]):
        raise ValueError("Non-increasing book")
    return v


def _plan(bits):
    if (
        bits.ndim != 2
        or bits.size(1) != 3
        or not 8 <= len(bits) <= 256
        or bits.dtype != torch.long
        or bits.device.type != "cpu"
    ):
        raise ValueError("Expected one int64 gate/up/down precision triple per expert")
    plan = bits.flatten().tolist()
    if any(b not in COST for b in plan):
        raise ValueError("Unsupported projection precision")
    return plan


def build_arena(data, bits):
    plan = _plan(bits)
    n = len(bits)
    total = sum(COST[b] for b in plan)
    chunks = [
        _checked(data, "codes", torch.uint8, (total,)),
        _checked(data, "signs", torch.int8, (n, 2048)),
        _checked(data, "down_signs", torch.int8, (n, 512)),
    ]
    books = {}
    for b in COST:
        books[b] = sum(t.nbytes for t in chunks)
        chunks.append(_book(data, b))
    desc = []
    offset = 0
    for index, b in enumerate(plan):
        expert, role = divmod(index, 3)
        signs = total + (2048 * n + 512 * expert if role == 2 else 2048 * expert)
        desc.append([offset + 2 * GROUPS, offset, 0, 0, books[b], signs, b, 0])
        offset += COST[b]
    return torch.cat([t.view(torch.uint8).flatten() for t in chunks]), torch.tensor(
        desc, dtype=torch.int32, device="cpu"
    )


def _kernel(device):
    compiler = moe_cuda._nvcc()
    if not compiler or torch.device(device).type != "cuda":
        raise RuntimeError("Expected nvcc and CUDA")
    return moe_cuda._compile(compiler, torch.cuda.get_device_capability(device))


class SplitExperts(moe_cuda.FusedExperts):
    split_projections = True

    def __init__(self, data, bits, device="cuda"):
        arena, descriptors = build_arena(data, bits)
        self._lib = _kernel(device)
        self._data = arena.to(device)
        self._descriptors = descriptors.to(device)
        self.device = self._data.device


class _HostBank:
    """CPU arena with independent gate/up/down widths and one shared metadata tail."""

    def __init__(self, data, bits):
        self.data, self.descriptors = build_arena(data, bits)
        # Each triple starts with gate scales, before the gate payload.
        self.starts = self.descriptors[::3, 1].tolist() + [data["codes"].nbytes]

    @property
    def nbytes(self):
        return self.data.nbytes + self.descriptors.nbytes

    def select(self, ids, *, pin=False):
        if len(ids) != moe_cuda._TOP_K or any(e < 0 or e >= len(self.starts) - 1 for e in ids):
            raise IndexError("invalid routed expert IDs")
        chunks, deltas = [], []
        size = 0
        for expert in ids:
            start, end = self.starts[expert : expert + 2]
            chunks.append(self.data[start:end])
            deltas.append(size - start)
            size += end - start
        tail = self.data[self.starts[-1] :]
        data = torch.empty(size + tail.numel(), dtype=torch.uint8, device="cpu", pin_memory=pin)
        torch.cat([*chunks, tail], out=data)
        slots = torch.tensor(ids, dtype=torch.long, device="cpu")
        desc = self.descriptors.view(-1, 3, 8).index_select(0, slots)
        # Relocate scales and payloads per slot. All original signs and books
        # move by one common delta, including when a slot repeats an expert.
        desc[:, :, :2] += desc.new_tensor(deltas)[:, None, None]
        desc[:, :, 4:6] += size - self.starts[-1]
        return data, desc.view(-1, 8)


class _StagedSplit(moe_offload._StagedExperts):
    split_projections = True


class OffloadedSplitExperts:
    """Stage one mixed bank per prefill or just the routed triples per decode token."""

    nbytes = 0

    def __init__(self, data, bits, device="cuda"):
        self._lib = _kernel(device)
        device = torch.device(device)
        self.device = (
            device
            if device.index is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        self.bank = _HostBank(data, bits)

    @property
    def host_nbytes(self):
        return self.bank.nbytes

    @torch.no_grad()
    def __call__(self, x, ids, scores):
        moe_cuda._check_inputs(x, ids, scores, self.device)
        with torch.cuda.device(self.device):
            if len(x) == 1:
                try:
                    data, desc = self.bank.select(ids[0].tolist(), pin=True)
                except IndexError:
                    return torch.full_like(x, float("nan"))
                ids = torch.arange(moe_cuda._TOP_K, device=self.device)[None]
            else:
                data, desc = self.bank.data, self.bank.descriptors
            return _StagedSplit(self._lib, self.device, data, desc)(x, ids, scores)


class SplitMoE(moe_cuda.FusedMoE):
    def __init__(self, data, device="cuda", *, offload=False):
        n = data["bits"].size(0) if data["bits"].ndim else 0
        bits = _checked(data, "bits", torch.long, (n, 3))
        router = _checked(data, "router", torch.bfloat16, (n, 2048))
        shared = _checked(data, "shared", torch.bfloat16, (3 * 2048 * 512 + 2048,))
        implementation = OffloadedSplitExperts if offload else SplitExperts
        self.experts = implementation(data, bits, device)
        self.device = self.experts.device
        self.router = router.to(device, torch.float32)
        size = 2048 * 512
        down, gate, up, switch = shared.to(device, torch.float32).split([size, size, size, 2048])
        self.fixed = (
            down.view(2048, 512),
            gate.view(512, 2048),
            up.view(512, 2048),
            switch.view(1, 2048),
        )

    @property
    def host_nbytes(self):
        return getattr(self.experts, "host_nbytes", 0)


def _book_tail(experts):
    bank = getattr(experts, "bank", None)
    if bank is None:
        arena, desc = experts._data, experts._descriptors
    else:
        arena, desc = bank.data, bank.descriptors
    if arena.dtype != torch.uint8 or arena.ndim != 1 or not arena.is_contiguous():
        raise ValueError("Expected a contiguous split expert arena")
    if desc.dtype != torch.int32 or desc.ndim != 2 or desc.shape[1] != 8 or len(desc) % 3:
        raise ValueError("Expected split expert descriptors")
    plan = _plan(desc[:, 6].to(device="cpu", dtype=torch.long).reshape(-1, 3))
    start = sum(COST[b] for b in plan) + len(plan) // 3 * (2048 + 512)
    offsets = {b: start + 4 * sum(_BOOK_SIZES[: b - 1]) for b in COST}
    if arena.nbytes != start + 4 * sum(_BOOK_SIZES) or desc[:, 4].tolist() != [
        offsets[b] for b in plan
    ]:
        raise ValueError("Invalid split expert book offsets")
    return arena[start:].view(torch.float32)


@torch.inference_mode()
def set_book_gains(branches, gains):
    """Set absolute ternary, W2, W3, W4 factors between inference calls.

    Keep one pristine 124-byte CPU copy per branch on first use. Both placements
    get identical FP32 book bytes and a unit gain restores the original exactly.
    """
    if (
        not isinstance(gains, list)
        or len(gains) != 4
        or any(type(g) not in (int, float) or not 1 <= g <= 1.25 for g in gains)
    ):
        raise ValueError("Expected four finite expert gains in [1, 1.25]")
    factors = torch.tensor(
        [g for g, n in zip(gains, _BOOK_SIZES, strict=True) for _ in range(n)],
        dtype=torch.float32,
        device="cpu",
    )
    updates = []
    for branch in branches:
        experts = branch.experts
        tail = _book_tail(experts)
        if not hasattr(experts, "_original_books"):
            experts._original_books = tail.to("cpu", copy=True)
        original = experts._original_books
        values = torch.where(factors == 1, original, original * factors)
        if not values.isfinite().all():
            raise ValueError("Non-finite scaled expert book")
        updates.append((tail, values))
    # Check all layers before changing any of the live arenas.
    for tail, values in updates:
        tail.copy_(values)
