"""Validate the fixed-slot layout and GPU-driven mapped-memory dispatch."""

import ctypes
from contextlib import contextmanager
from itertools import pairwise
from types import SimpleNamespace

import pytest
import torch

from rotquant import moe_cuda
from scripts import qwen4_small_runtime as runtime
from scripts import qwen4_speed_stage as stage
from scripts.qwen4_small_fit import GROUPS, books


@pytest.mark.parametrize("alias", [0, 3, 2**29, 2**46])
def test_accept_aligned_nonzero_aliases_even_when_they_fit_in_32_bits(monkeypatch, alias):
    def query(out, host, flags):
        assert host == 2**44 and flags == 0
        ctypes.cast(out, ctypes.POINTER(ctypes.c_uint64))[0] = alias
        return 0

    driver = SimpleNamespace(cuMemHostGetDevicePointer_v2=query)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: driver)
    data = SimpleNamespace(data_ptr=lambda: 2**44)
    if alias in (0, 3):
        with pytest.raises(ValueError, match="mapped pinned"):
            stage._address(data)
    else:
        assert stage._address(data) == alias


def _bank(repeats=2):
    bits = torch.tensor([[1, 2, 1], [4, 3, 4], [2, 2, 3], [4, 1, 3]] * repeats)
    pieces = []
    for i, b in enumerate(bits.flatten().tolist()):
        scale = torch.full((GROUPS,), (i + 1) * 0.0002, dtype=torch.float16)
        payload = torch.full((GROUPS * (26 if b == 1 else 16 * b),), i + 1, dtype=torch.uint8)
        pieces.extend((scale.view(torch.uint8), payload))
    data = {
        "codes": torch.cat(pieces),
        "signs": torch.ones(len(bits), 2048, dtype=torch.int8),
        "down_signs": torch.ones(len(bits), 512, dtype=torch.int8),
        **{f"book{n}": b for n, b in books().items()},
    }
    return data, bits


def test_slot_relocation_matches_original_packed_selection():
    bank = runtime._HostBank(*_bank())
    starts, relative, stride = stage._layout(bank)
    assert starts.tolist() == bank.starts
    assert stride == int(starts.diff().max()) and stride % stage._BLOCK_BYTES == 0
    tail = bank.data[bank.starts[-1] :]
    slots = torch.empty(8 * stride + len(tail), dtype=torch.uint8)
    slots[8 * stride :] = tail
    ids = [4, 0, 1, 7, 6, 4, 2, 2]
    expected, descriptors = bank.select(ids)
    for slot, expert in enumerate(ids):
        start, stop = bank.starts[expert : expert + 2]
        at = slot * stride
        slots[at : at + stop - start] = bank.data[start:stop]
        for role in range(3):
            source = descriptors[slot * 3 + role]
            dest = relative[expert * 3 + role].clone()
            dest[:2] += at
            assert torch.equal(dest[6:], source[6:])
            b = int(source[6])
            for field, length in (
                (1, runtime.COST[b]),
                (4, 4 * runtime._BOOK_SIZES[b - 1]),
                (5, 512 if role == 2 else 2048),
            ):
                x, y = int(source[field]), int(dest[field])
                assert torch.equal(expected[x : x + length], slots[y : y + length])


@pytest.mark.parametrize("bad", ["length", "descriptor", "starts"])
def test_broken_host_bank_rejected_before_mapping(bad):
    bank = runtime._HostBank(*_bank())
    if bad == "length":
        bank.data = bank.data[:-1]
    elif bad == "descriptor":
        bank.descriptors[1, 4] += 8
    else:
        bank.starts[2] += stage._BLOCK_BYTES
    with pytest.raises(ValueError, match="Invalid split"):
        stage._layout(bank)


@contextmanager
def _pinned(bank, registered):
    if registered:
        api = torch.cuda.cudart()
        torch.cuda.check_error(api.cudaHostRegister(bank.data.data_ptr(), bank.data.nbytes, 2))
    else:
        bank.data = bank.data.pin_memory()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        if registered:
            torch.cuda.check_error(api.cudaHostUnregister(bank.data.data_ptr()))


@pytest.mark.skipif(
    not torch.cuda.is_available() or stage.triton is None or not moe_cuda._nvcc(),
    reason="needs CUDA, nvcc and Triton",
)
@pytest.mark.parametrize("registered", [False, True])
@torch.inference_mode()
def test_gpu_staging_graph_tracks_changed_ids_and_repeats(registered):
    target = runtime.OffloadedSplitExperts(*_bank())
    ids = torch.arange(8, device="cuda")[None]
    x = torch.randn(1, 2048, device="cuda")
    scores = torch.randn(1, 8, device="cuda").softmax(-1)
    with _pinned(target.bank, registered):
        lookup = stage.Stage(target)
        assert lookup.nbytes > lookup.scratch_nbytes > 8 * lookup.stride
        assert lookup.host_nbytes == target.host_nbytes
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            assert torch.equal(lookup(x, ids, scores), target(x, ids, scores))
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = lookup(x, ids, scores)
            for selected in (
                [7, 2, 2, 6, 5, 3, 0, 2],
                [1] * 8,
                [-1, 0, 1, 2, 3, 4, 5, 6],
                [2**63 - 1] * 8,
                list(range(8)),
            ):
                ids.copy_(torch.tensor([selected], device="cuda"))
                x.normal_()
                graph.replay()
                expected = target(x, ids, scores)
                if max(selected) >= 8 or min(selected) < 0:
                    assert actual.isnan().all() and expected.isnan().all()
                else:
                    assert expected.isfinite().all()
                    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
            batch = x.repeat(2, 1), ids.repeat(2, 1), scores.repeat(2, 1)
            assert torch.equal(lookup(*batch), target(*batch))


def test_prompt_cache_selects_frequency_prefix_and_respects_byte_limit():
    starts = torch.tensor([0, 1024, 1536, 2560, 4096], dtype=torch.int32)
    ids = torch.tensor([[3, 3, 3, 1, 1, 2, 2, -5, 2000]])
    offsets = stage._placements(ids, starts, 4096, 16384)
    assert offsets.tolist() == [-1, 16384, -1, 4096]
    assert stage._placements(ids, starts, 0, 12287).tolist() == [-1] * 4


@pytest.mark.skipif(
    not torch.cuda.is_available() or stage.triton is None or not moe_cuda._nvcc(),
    reason="needs CUDA, nvcc and Triton",
)
@torch.inference_mode()
def test_graph_picks_up_new_prompt_and_tracks_actual_miss_bytes():
    target = runtime.OffloadedSplitExperts(*_bank())
    starts = target.bank.starts
    costs = [b - a for a, b in pairwise(starts)]
    ids = torch.arange(8, device="cuda")[None]
    x = torch.randn(1, 2048, device="cuda")
    scores = torch.randn(1, 8, device="cuda").softmax(-1)
    with _pinned(target.bank, True):
        lookup = stage.Stage(target, cache_bytes=max(costs))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            assert torch.equal(lookup(x, ids, scores), target(x, ids, scores))
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = lookup(x, ids, scores)
            for chosen in (0, 5, 1, 6):
                prompt = (
                    x.repeat(3, 1),
                    torch.full_like(ids.repeat(3, 1), chosen),
                    scores.repeat(3, 1),
                )
                assert torch.equal(lookup(*prompt), target(*prompt))
                graph.replay()
                assert torch.equal(
                    actual.view(torch.int32), target(x, ids, scores).view(torch.int32)
                )
                size = costs[chosen]
                assert lookup.traffic() == [7, 1, sum(costs) - size, size]


@pytest.mark.skipif(
    not torch.cuda.is_available() or stage.triton is None or not moe_cuda._nvcc(),
    reason="needs CUDA, nvcc and Triton",
)
@pytest.mark.parametrize("slots", [8, 16, 32])
@torch.inference_mode()
def test_fifo_replay_protects_hits_and_replaces_misses(slots):
    target = runtime.OffloadedSplitExperts(*_bank(12))
    costs = [b - a for a, b in pairwise(target.bank.starts)]
    ids = torch.arange(8, device="cuda")[None]
    x = torch.randn(1, 2048, device="cuda")
    scores = torch.randn(1, 8, device="cuda").softmax(-1)
    with _pinned(target.bank, True):
        budget = (slots - 7) * max(costs)
        lookup = stage.Stage(target, cache_bytes=budget, recent=slots)
        static = stage.Stage(target, cache_bytes=budget)
        assert lookup.nbytes - static.nbytes == 4 * (slots + 1 + 8)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            assert torch.equal(lookup(x, ids, scores), target(x, ids, scores))
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = lookup(x, ids, scores)
            for fixed in (0, 9):
                prompt = (
                    x.repeat(2, 1),
                    torch.full_like(ids.repeat(2, 1), fixed),
                    scores.repeat(2, 1),
                )
                assert torch.equal(lookup(*prompt), target(*prompt))
                assert lookup.traffic() == [0] * 4
                previous = [-1] * slots
                cursor = 0
                counts = [0] * 4
                for i in range(26):
                    chosen = [(i * 5 + k) % 48 for k in range(8)]
                    if i in (8, 9):
                        chosen = [24] * 8
                    if i == 15:
                        chosen = [-1, 2**63 - 1] + chosen[2:]
                    ids.copy_(torch.tensor([chosen], device="cuda"))
                    x.normal_()
                    graph.replay()
                    expected = target(x, ids, scores)
                    if min(chosen) < 0:
                        assert actual.isnan().all()
                    else:
                        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
                    queue = [(cursor + k) % slots for k in range(slots)]
                    used = set()
                    misses = []
                    for e in chosen:
                        if not 0 <= e < len(costs):
                            continue
                        hit = next((k for k in queue if previous[k] == e), None)
                        if hit is not None:
                            used.add(hit)
                        bucket = int(e == fixed or hit is not None)
                        counts[bucket] += 1
                        counts[2 + bucket] += costs[e]
                        if not bucket:
                            misses.append(e)
                    for e, k in zip(misses, [k for k in queue if k not in used], strict=False):
                        previous[k] = e
                        cursor = (k + 1) % slots
                    assert lookup.traffic() == counts
                    assert lookup._previous.tolist() == previous + [cursor]
