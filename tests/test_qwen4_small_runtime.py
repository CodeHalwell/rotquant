"""Independent projections in the packed Qwen4 expert arena and CUDA runtime."""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from rotquant import moe_cuda, moe_fit_cuda
from scripts.qwen4_small_fit import books
from scripts.qwen4_small_runtime import (
    OffloadedSplitExperts,
    SplitExperts,
    SplitMoE,
    _HostBank,
    build_arena,
    set_book_gains,
)

# Every precision occurs twice in every role. Gate and up always differ.
BITS = torch.tensor(
    [
        [1, 2, 3],
        [2, 3, 4],
        [3, 4, 1],
        [4, 1, 2],
        [1, 4, 2],
        [2, 1, 3],
        [3, 2, 4],
        [4, 3, 1],
    ]
)
SHAPES = ((512, 2048), (512, 2048), (2048, 512))
GROUPS = 512 * 2048 // 128


def _metadata():
    gen = torch.Generator().manual_seed(854)
    return {
        **{f"book{b}": book.clone() for b, book in books().items()},
        **{
            name: torch.randint(2, (8, width), generator=gen, dtype=torch.int8) * 2 - 1
            for name, width in (("signs", 2048), ("down_signs", 512))
        },
    }


@pytest.fixture(scope="module")
def data():
    tensors = _metadata()
    codes = []
    for i, b in enumerate(BITS.flatten().tolist()):
        scales = torch.full((GROUPS,), (i + 1) / 128, dtype=torch.float16)
        payload = torch.full((GROUPS, 26 if b == 1 else b * 16), i + 1, dtype=torch.uint8)
        codes.extend([scales.view(torch.uint8), payload.flatten()])
    tensors["codes"] = torch.cat(codes)
    return tensors


def test_arena_covers_each_scale_page_book_and_diagonal(data):
    arena, descriptors = build_arena(data, BITS)
    assert descriptors.shape == (24, 8) and descriptors.dtype == torch.int32
    assert arena.is_contiguous() and arena.dtype == torch.uint8 and arena.ndim == 1
    assert arena.nbytes == sum(t.nbytes for t in data.values())
    assert torch.equal(arena[: data["codes"].numel()], data["codes"])
    position = 0
    for i, desc in enumerate(descriptors.tolist()):
        expert, role = divmod(i, 3)
        b = int(BITS[expert, role])
        code, scale, _, _, book, signs, _, _ = desc
        assert desc == [position + 2 * GROUPS, position, 0, 0, book, signs, b, 0]
        assert code % 4 == scale % 2 == book % 4 == 0
        position = code + GROUPS * (26 if b == 1 else 16 * b)
        assert (arena[scale:code].view(torch.float16) == (i + 1) / 128).all()
        assert (arena[code:position] == i + 1).all()
        expected = data[f"book{b}"]
        assert torch.equal(arena[book : book + expected.nbytes].view(torch.float32), expected)
        diag = data["down_signs" if role == 2 else "signs"][expert]
        assert torch.equal(arena[signs : signs + diag.nbytes].view(torch.int8), diag)
    assert position == data["codes"].nbytes


def test_arena_rejects_wrong_plan_and_malformed_payloads(data):
    for invalid in (BITS.int(), BITS[:-1], BITS[:, :2], BITS + 1, BITS - 1):
        with pytest.raises(ValueError):
            build_arena(data, invalid)
    for key, bad in (
        ("codes", data["codes"][:-1]),
        ("book2", data["book2"].flip(0)),
        ("book1", torch.tensor([-1.0, 0.0, torch.nan])),
        ("signs", data["signs"] * 0),
        ("down_signs", data["signs"]),
    ):
        with pytest.raises(ValueError):
            build_arena({**data, key: bad}, BITS)
    with pytest.raises(RuntimeError, match="CUDA"):
        SplitExperts(data, BITS, device="cpu")
    with pytest.raises(RuntimeError, match="CUDA"):
        OffloadedSplitExperts(data, BITS, device="cpu")


@pytest.mark.parametrize("ids", [[4, 5, 6, 7, 0, 1, 2, 3], [0] * 8, [6] * 7 + [1]])
def test_host_bank_relocates_variable_length_triples_and_shared_tail(data, ids):
    bank = _HostBank(data, BITS)
    selected, desc = bank.select(ids)
    original, original_desc = build_arena(data, BITS)
    assert bank.nbytes == original.nbytes + original_desc.nbytes
    assert torch.equal(original, bank.data)
    assert torch.equal(original_desc, bank.descriptors)
    assert desc.shape == (24, 8) and desc.dtype == torch.int32 and desc.is_contiguous()
    pos = 0
    for index, (code, scale, a, b, book, sign, bits, group) in enumerate(desc.tolist()):
        slot, role = divmod(index, 3)
        source = ids[slot] * 3 + role
        assert (a, b, group) == (0, 0, 0)
        assert bits == BITS[ids[slot], role].item()
        assert scale == pos and code == pos + 2 * GROUPS
        pos = code + GROUPS * (26 if bits == 1 else 16 * bits)
        assert (selected[scale:code].view(torch.float16) == (source + 1) / 128).all()
        assert (selected[code:pos] == source + 1).all()
        expected = data[f"book{bits}"]
        assert torch.equal(selected[book : book + expected.nbytes].view(torch.float32), expected)
        diag = data["down_signs" if role == 2 else "signs"][ids[slot]]
        assert torch.equal(selected[sign : sign + len(diag)].view(torch.int8), diag)
    assert torch.equal(selected[pos:], original[data["codes"].nbytes :])


def test_host_bank_rejects_invalid_slot_ids(data):
    bank = _HostBank(data, BITS)
    for ids in ([0] * 7, [-1] * 8, [0] * 7 + [8], [2**32] * 8):
        with pytest.raises(IndexError):
            bank.select(ids)


def _cpu_branches(data):
    arena, desc = build_arena(data, BITS)
    resident = SimpleNamespace(_data=arena, _descriptors=desc)
    offloaded = SimpleNamespace(bank=_HostBank(data, BITS))
    return [SimpleNamespace(experts=e) for e in (resident, offloaded)]


def test_absolute_book_gains_reset_and_staging(data):
    branches = _cpu_branches(data)
    resident, offloaded = branches[0].experts, branches[1].experts.bank
    original = resident._data.clone()
    for gains in ([1.25] * 4, [1, 1.05, 1.1, 1.15], [1, 1.05, 1.1, 1.15], [1] * 4):
        set_book_gains(branches, gains)
        scaled = {f"book{i}": data[f"book{i}"] * g for i, g in enumerate(gains, 1)}
        expected, desc = build_arena({**data, **scaled}, BITS)
        assert torch.equal(resident._data, expected)
        assert torch.equal(offloaded.data, expected)
        assert torch.equal(resident._descriptors, desc)
        assert torch.equal(offloaded.descriptors, desc)
        selected, _ = offloaded.select([0] * 8)
        assert torch.equal(selected[-124:], expected[-124:])
    assert torch.equal(resident._data, original)


def test_book_gains_validate_before_patching(data):
    branches = _cpu_branches(data)
    for bad in (
        None,
        [1] * 3,
        [1] * 5,
        *([1, 1, 1, x] for x in (0.99, 1.26, True, "1", torch.nan, torch.inf)),
    ):
        with pytest.raises(ValueError, match="gains"):
            set_book_gains(branches, bad)
    bank = branches[1].experts.bank
    bank.descriptors[0, 4] += 4
    with pytest.raises(ValueError, match="offsets"):
        set_book_gains(branches, [1.15] * 4)
    assert torch.equal(branches[0].experts._data, bank.data)


@pytest.mark.parametrize("with_gains", [False, True])
def test_manifest_applies_only_explicit_book_gains(data, monkeypatch, tmp_path, with_gains):
    from scripts import optimise_qwen4_small as small

    branches = _cpu_branches(data)
    meta = {
        "body": {"manifest_sha256": "example"},
        "table": {"manifest_sha256": "example"},
        "config": {},
        "layers": [{"bytes": 1}],
    }
    if with_gains:
        meta["expert_gains"] = [1.05] * 4
    monkeypatch.setattr(small, "_check_model", lambda *args: meta)
    monkeypatch.setattr(small.body, "load_body", lambda *args: {})
    monkeypatch.setattr(small.table, "load_table", lambda *args: SimpleNamespace(host_nbytes=0))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1, 1))
    monkeypatch.setattr(small, "_load_layer", lambda *args: branches[0])
    monkeypatch.setattr(small, "build", lambda *args, **kwargs: None)
    _, loaded, _ = small.load_model(tmp_path, "example")
    expert = loaded[0].experts
    assert hasattr(expert, "_original_books") == with_gains
    original = branches[1].experts.bank.data[-124:].view(torch.float32)
    assert torch.equal(
        expert._data[-124:].view(torch.float32), original * (1.05 if with_gains else 1)
    )


def _fit_inputs():
    data = _metadata()
    gen = torch.Generator(device="cuda").manual_seed(765)
    packed, reconstructed = {}, []
    for role, (rows, width) in enumerate(SHAPES):
        w = torch.randn(8, rows, width, generator=gen, device="cuda") / width**0.5
        signs = data["down_signs" if role == 2 else "signs"].cuda()
        original_basis = torch.empty_like(w)
        for b in range(1, 5):
            experts = torch.where(BITS[:, role] == b)[0]
            indices = experts.cuda()
            payload, ref = moe_fit_cuda.fit(w[indices], signs[indices], b, data[f"book{b}"].cuda())
            original_basis[indices] = ref
            for expert, matrix in zip(experts.tolist(), payload.cpu(), strict=True):
                packed[expert, role] = matrix
        reconstructed.append(original_basis)
    data["codes"] = torch.cat([packed[e, r] for e in range(8) for r in range(3)])
    return data, reconstructed


def _reference(x, ids, scores, matrices):
    # Dense original-basis reference independently evaluates all eight experts
    # before gathering slots. FP64 accumulation avoids TF32 rounding in cuBLAS.
    rows = x.double()
    outputs = []
    for g, u, d in zip(*matrices, strict=True):
        z = F.silu(F.linear(rows, g.double())) * F.linear(rows, u.double())
        outputs.append(F.linear(z, d.double()))
    values = torch.stack(outputs, dim=1)[torch.arange(len(x), device=x.device)[:, None], ids]
    return (values * scores.double().unsqueeze(-1)).sum(1).float()


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.cuda
    or not sys.platform.startswith("linux")
    or torch.cuda.get_device_capability() < (7, 5)
    or not moe_cuda._nvcc(),
    reason="Requires Linux with SM75+ CUDA and nvcc",
)


@requires_cuda
@torch.inference_mode()
def test_cuda_mixed_gate_up_down_match_fit_with_repeated_and_invalid_routes(monkeypatch):
    monkeypatch.setattr(moe_cuda, "_TILE", 3)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        payload, matrices = _fit_inputs()
        fused = SplitExperts(payload, BITS)
        offloaded = OffloadedSplitExperts(payload, BITS)
        assert offloaded.host_nbytes == fused.nbytes and offloaded.nbytes == 0
        assert fused.nbytes == sum(t.nbytes for t in build_arena(payload, BITS))
        gen = torch.Generator(device="cuda").manual_seed(233)
        ids = torch.tensor(
            [[3, 1, 7, 2, 5, 4, 0, 6], [2, 2, 7, 7, 2, 4, 5, 7]] + [[i] * 8 for i in range(8)],
            device="cuda",
        )
        x = torch.randn(len(ids), 2048, generator=gen, device="cuda")
        scores = torch.randn(len(ids), 8, generator=gen, device="cuda").softmax(-1)
        expected = _reference(x, ids, scores, matrices)
        inputs = [t.repeat_interleave(2, dim=1)[:, ::2] for t in (x, ids, scores)]
        actual = fused(*inputs)
        assert torch.equal(offloaded(*inputs), actual)
        for i in (0, 1, 2, 8):
            assert torch.equal(offloaded(*(t[i : i + 1] for t in inputs)), actual[i : i + 1])
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
        assert torch.equal(fused(x[:1], ids[:1], scores[:1]), actual[:1])
        bad = ids.clone()
        bad[0, 0], bad[1, 3], bad[2, 7] = -1, 8, 2**32
        result = fused(x, bad, scores)
        assert torch.isnan(result[:3]).all()
        assert torch.equal(result[3:], actual[3:])
        torch.testing.assert_close(
            offloaded(x, bad, scores), result, rtol=0, atol=0, equal_nan=True
        )
        for i in range(3):
            row = slice(i, i + 1)
            assert torch.isnan(offloaded(x[row], bad[row], scores[row])).all()
    stream.synchronize()


@requires_cuda
@torch.inference_mode()
def test_cuda_offloaded_split_moe_matches_resident_router_and_shared(data):
    gen = torch.Generator().manual_seed(810)
    payload = {
        **data,
        "bits": BITS,
        "router": (torch.randn(8, 2048, generator=gen) / 64).bfloat16(),
        "shared": (torch.randn(3 * 2048 * 512 + 2048, generator=gen) / 64).bfloat16(),
    }
    resident = SplitMoE(payload)
    offloaded = SplitMoE(payload, offload=True)
    assert resident.host_nbytes == 0
    assert offloaded.host_nbytes == resident.experts.nbytes
    assert resident.nbytes == offloaded.host_nbytes + offloaded.nbytes
    x = torch.randn(5, 2048, generator=gen).cuda()
    for rows in (x, x[:1]):
        original = resident(rows)
        assert torch.equal(offloaded(rows), original)
        set_book_gains([resident, offloaded], [1.1, 1.15, 1.2, 1.25])
        adjusted = resident(rows)
        assert not torch.equal(adjusted, original)
        assert torch.equal(offloaded(rows), adjusted)
        set_book_gains([resident, offloaded], [1] * 4)
        assert torch.equal(resident(rows), original)
        assert torch.equal(offloaded(rows), original)
