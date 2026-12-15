"""Stage eight split Qwen4 experts directly from registered host memory.

The caller owns the pinned bank and must retain it and Stage until all queued
work (including graph replays) has finished. A stage has one writer stream.
"""

from __future__ import annotations

import ctypes

import torch

from rotquant import moe_cuda
from scripts import qwen4_small_runtime as runtime

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_SLOTS = 8
_BLOCK_BYTES = 4096


if triton is not None:

    @triton.jit
    def _retain(Source, Starts, Offsets, Destination, WORDS: tl.constexpr):
        expert = tl.program_id(1)
        dest = tl.load(Offsets + expert)
        if dest >= 0:
            start = tl.load(Starts + expert)
            stop = tl.load(Starts + expert + 1)
            offset = tl.program_id(0) * WORDS
            if offset < stop - start:
                col = offset + tl.arange(0, WORDS)
                words = tl.load(Source + start + col)
                tl.store(Destination + dest // 8 + col, words)

    @triton.jit
    def _assign_slots(
        Ids,
        Offsets,
        Previous,
        Locations,
        COUNT: tl.constexpr,
        STRIDE: tl.constexpr,
        SLOTS: tl.constexpr,
    ):
        # A single warp owns the bank's replacement policy. First protect
        # every current hit, then allocate distinct free slots in FIFO order.
        lane = tl.arange(0, 8)
        slots = tl.arange(0, SLOTS)
        expert = tl.load(Ids + lane)
        valid = (expert >= 0) & (expert < COUNT)
        fixed = tl.load(Offsets + expert, valid, other=-1)
        cursor = tl.maximum(tl.load(Previous + SLOTS), 0)
        previous = tl.load(Previous + ((slots + cursor) % SLOTS))
        match = valid[:, None] & (expert[:, None] == previous[None, :])
        hit = tl.min(tl.where(match, slots[None, :], SLOTS), 1)
        miss = valid & (fixed < 0) & (hit == SLOTS)
        busy = tl.max((hit[:, None] == slots[None, :]).to(tl.int32), 0)
        rank = tl.cumsum(1 - busy, axis=0)
        request = tl.cumsum(miss.to(tl.int32), axis=0)
        pair = (busy[None, :] == 0) & (request[:, None] == rank[None, :])
        chosen = tl.min(tl.where(pair, slots[None, :], SLOTS), 1)
        physical = (cursor + tl.where(miss, chosen, hit)) % SLOTS
        tl.store(Previous + physical, expert.to(tl.int32), miss)
        advance = tl.max(tl.where(miss, chosen + 1, 0), 0)
        tl.store(Previous + SLOTS, (cursor + advance) % SLOTS)
        # Nonnegative locations already contain this expert. Complemented
        # byte offsets tell the copy grid where to write a cache miss.
        offset = physical * STRIDE
        location = tl.where(fixed >= 0, fixed, tl.where(miss, -1 - offset, offset))
        tl.store(Locations + lane, location)

    @triton.jit
    def _stage_selected(
        Address,
        Starts,
        Relative,
        Ids,
        Data,
        Descriptors,
        Mapped,
        Offsets,
        Counters,
        Locations,
        COUNT: tl.constexpr,
        STRIDE: tl.constexpr,
        WORDS: tl.constexpr,
    ):
        block = tl.program_id(0)
        slot = tl.program_id(1)
        expert = tl.load(Ids + slot)
        valid = (expert >= 0) & (expert < COUNT)
        cached = -1
        destination = slot * STRIDE
        if tl.constexpr(Locations is not None):
            cached = tl.load(Locations + slot)
            destination = -1 - cached
        elif tl.constexpr(Offsets is not None):
            cached = tl.load(Offsets + expert, valid, other=-1)
        if block == 0:
            # The original combine kernel recognizes -1 and emits NaNs. Never
            # index the host bank with an invalid ID, even for repeated slots.
            tl.store(Mapped + slot, tl.where(valid, slot, -1))
            col = tl.arange(0, 32)
            desc = tl.load(Relative + tl.where(valid, expert, 0) * 24 + col, col < 24, other=0)
            location = tl.where(cached >= 0, cached, destination)
            desc += tl.where(col % 8 < 2, location, 0)
            tl.store(Descriptors + slot * 24 + col, desc, col < 24)
            if tl.constexpr(Offsets is not None):
                first = tl.load(Starts + expert, valid, other=0)
                last = tl.load(Starts + expert + 1, valid, other=0)
                bucket = tl.where(cached >= 0, 1, 0)
                tl.atomic_add(Counters + bucket, valid.to(tl.int64), sem="relaxed")
                tl.atomic_add(
                    Counters + bucket + 2, ((last - first) * 8).to(tl.int64), sem="relaxed"
                )
        elif valid & (cached < 0):
            start = tl.load(Starts + expert)
            end = tl.load(Starts + expert + 1)
            offset = (block - 1) * WORDS
            if offset < end - start:
                # Every triple spans complete 4 KiB pages. The prevalidated
                # CUDA device alias may differ from the registered CPU pointer.
                host = tl.load(Address).to(tl.pointer_type(tl.int64))
                cols = offset + tl.arange(0, WORDS)
                src = tl.multiple_of(host + start, 2)
                words = tl.load(src + cols, cache_modifier=".cg")
                tl.store(Data + destination // 8 + cols, words)


def _address(data):
    # Ask the driver for the mapping in the current context. The CPU and GPU
    # aliases may differ, and a valid device address may fit into 32 bits.
    driver = ctypes.CDLL("libcuda.so.1")
    query = driver.cuMemHostGetDevicePointer_v2
    query.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
    query.restype = ctypes.c_int
    ptr = ctypes.c_uint64()
    status = query(ctypes.byref(ptr), data.data_ptr(), 0)
    if status or not ptr.value or ptr.value % 16:
        raise ValueError(f"Expected a mapped pinned host bank (CUDA driver status {status})")
    return ptr.value


def _placements(ids, starts, base, capacity):
    """Pack a prefix of the most-used experts, ordered by prompt frequency.

    Starts are in int64 words, placements are signed byte offsets, and -1
    means to stage this slot from the host. No decode ID enters the ranking.
    """
    n = len(starts) - 1
    flat = ids.reshape(-1)
    safe = flat.clamp(0, n - 1)
    counts = starts.new_zeros(n)
    counts.scatter_add_(0, safe, (safe == flat).int())
    order = torch.argsort(counts, descending=True, stable=True)
    sizes = starts.diff().index_select(0, order) * 8
    end = sizes.cumsum(0, dtype=torch.int32)
    use = (end <= capacity) & (counts.index_select(0, order) > 0)
    offsets = torch.where(use, base + end - sizes, -1)
    return torch.empty_like(offsets).scatter_(0, order, offsets)


def _layout(bank):
    """Validate all source offsets before any unmasked DMA reads."""
    arena, desc = bank.data, bank.descriptors
    if (
        arena.ndim != 1
        or arena.dtype != torch.uint8
        or not arena.is_contiguous()
        or arena.device.type != "cpu"
        or arena.data_ptr() % 16
        or desc.ndim != 2
        or desc.shape[1] != 8
        or desc.dtype != torch.int32
        or desc.device.type != "cpu"
        or len(desc) % 3
        or not 8 <= len(desc) // 3 <= 256
    ):
        raise ValueError("Invalid split host arena")
    count = len(desc) // 3
    bits = runtime._plan(desc[:, 6].long().view(count, 3))
    total = sum(runtime.COST[b] for b in bits)
    books = total + count * (2048 + 512)
    if arena.numel() != books + 4 * sum(runtime._BOOK_SIZES):
        raise ValueError("Invalid split host arena size")
    expected, starts = [], []
    offset = 0
    for i, b in enumerate(bits):
        expert, role = divmod(i, 3)
        if not role:
            starts.append(offset)
        sign = total + (2048 * count + 512 * expert if role == 2 else 2048 * expert)
        book = books + 4 * sum(runtime._BOOK_SIZES[: b - 1])
        expected.append([offset + 2 * runtime.GROUPS, offset, 0, 0, book, sign, b, 0])
        offset += runtime.COST[b]
    starts.append(offset)
    if starts != bank.starts or any(n % _BLOCK_BYTES for n in starts) or desc.tolist() != expected:
        raise ValueError("Invalid split expert offsets")
    starts = torch.tensor(starts, dtype=torch.int32, device="cpu")
    stride = int(starts.diff().max())
    relative = desc.contiguous().clone().view(count, 3, 8)
    relative[:, :, :2] -= starts[:-1, None, None]
    relative[:, :, 4:6] += _SLOTS * stride - total
    return starts, relative.view(-1, 8), stride


class Stage:
    """One immutable host bank with eight device slots, reusable in CUDA graphs."""

    def __init__(self, target, *, cache_bytes=0, recent=0):
        if not isinstance(target, runtime.OffloadedSplitExperts) or triton is None:
            raise TypeError("Expected offloaded Qwen4 split experts and Triton")
        self.target = target
        self.device = target.device
        data = target.bank.data
        starts, relative, self.stride = _layout(target.bank)
        self.count = len(starts) - 1
        end = int(starts[-1])
        if (
            type(cache_bytes) is not int
            or not 0 <= cache_bytes <= end
            or cache_bytes % _BLOCK_BYTES
        ):
            raise ValueError("Expected a page-aligned prompt cache within the bank size")
        if recent not in (0, 8, 16, 32) or type(recent) is not int:
            raise ValueError("Expected 0, 8, 16 or 32 recent slots")
        self.recent = recent
        # Charge extra staging slots to the same per-bank allocation.
        self.capacity = cache_bytes - max(0, recent - _SLOTS) * self.stride
        if recent and self.capacity <= 0:
            raise ValueError("Insufficient prompt cache for recent slots")
        self._previous = self._locations = None
        self._offsets = self._counters = None
        with torch.cuda.device(self.device):
            # Keep the address width stable regardless of scalar specialisation.
            self._address = torch.tensor([_address(data)], device=self.device, dtype=torch.int64)
            self._host = data
            self._starts = (starts // 8).to(self.device)
            slots = max(_SLOTS, recent) * self.stride
            if recent:
                self._previous = self._starts.new_full((recent + 1,), -1)
                self._locations = self._starts.new_empty(_SLOTS)
            if cache_bytes:
                self._offsets = self._starts.new_full((self.count,), -1)
                self._counters = self._starts.new_zeros(4, dtype=torch.long)
                relative[:, 4:6] += cache_bytes
            self._relative = relative.to(self.device)
            tail = slots + self.capacity
            arena = torch.empty(tail + data.numel() - end, device=self.device, dtype=torch.uint8)
            arena[tail:].copy_(data[end:])
            self._words = arena[:slots].view(torch.int64)
            desc = self._relative.new_empty((_SLOTS * 3, 8))
            self._ids = torch.empty((1, _SLOTS), device=self.device, dtype=torch.long)
            self._staged = runtime._StagedSplit(target._lib, self.device, arena, desc)
        self.scratch_nbytes = self._words.nbytes + desc.nbytes + self._ids.nbytes
        self.nbytes = (
            self._staged.nbytes
            + self._ids.nbytes
            + self._starts.nbytes
            + self._relative.nbytes
            + self._address.nbytes
        )
        if cache_bytes:
            self.nbytes += self._offsets.nbytes + self._counters.nbytes
        if recent:
            self.nbytes += self._previous.nbytes + self._locations.nbytes
        self.host_nbytes = target.host_nbytes

    def _prefill(self, x, ids, scores):
        # The complete temporary GPU bank already exists for standard prefill.
        # Refresh the persistent slice from that same copy on every request.
        bank = self.target.bank
        full = runtime._StagedSplit(self.target._lib, self.device, bank.data, bank.descriptors)
        self._counters.zero_()
        if self.recent:
            self._previous.fill_(-1)
        self._offsets.copy_(_placements(ids, self._starts, self._words.nbytes, self.capacity))
        _retain[(self.stride // _BLOCK_BYTES, self.count)](
            full._data[: self._host.numel() // 8 * 8].view(torch.int64),
            self._starts,
            self._offsets,
            self._staged._data[: self._words.nbytes + self.capacity].view(torch.int64),
            _BLOCK_BYTES // 8,
        )
        return full(x, ids, scores)

    def traffic(self):
        if not self.capacity:
            raise ValueError("Prompt cache disabled")
        return self._counters.tolist()

    @torch.no_grad()
    def __call__(self, x, ids, scores):
        moe_cuda._check_inputs(x, ids, scores, self.device)
        with torch.cuda.device(self.device):
            if len(x) != 1:
                return (
                    self._prefill(x, ids, scores) if self.capacity else self.target(x, ids, scores)
                )
            ids = ids.resolve_neg().contiguous()
            if self.recent:
                _assign_slots[(1,)](
                    ids,
                    self._offsets,
                    self._previous,
                    self._locations,
                    self.count,
                    self.stride,
                    self.recent,
                    num_warps=1,
                )
            _stage_selected[(1 + self.stride // _BLOCK_BYTES, _SLOTS)](
                self._address,
                self._starts,
                self._relative,
                ids,
                self._words,
                self._staged._descriptors,
                self._ids,
                self._offsets,
                self._counters,
                self._locations,
                self.count,
                self.stride,
                _BLOCK_BYTES // 8,
                num_warps=4,
            )
            return self._staged(x, self._ids, scores)
