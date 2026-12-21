"""Direct-from-source projection and routed expert tests. No model downloads."""

from __future__ import annotations

import hashlib
import json

import pytest
import torch
from torch.nn import functional as F

from rotquant import qwen4_qat as qat


def _example():
    rng = torch.Generator().manual_seed(2)
    weight = torch.randn(14, 32, generator=rng).bfloat16() * 0.02
    x = torch.randn(256, 32, generator=rng)
    return weight, x


def _ratio(predicted, target):
    return float((predicted - target).square().mean() / target.square().mean())


def test_rotation_is_orthogonal_and_folded_output_matches():
    gen = torch.Generator().manual_seed(721)
    w = torch.randn(2, 7, 2, 16, generator=gen)
    x = torch.randn(2, 5, 2, 16, generator=gen)
    theta = torch.randn(2, 8, generator=gen)
    rot_w = qat._givens(w, theta)
    rot_x = qat._givens(x, theta)
    torch.testing.assert_close(qat._givens(rot_w, -theta), w)
    torch.testing.assert_close(
        qat._linear(rot_x.flatten(-2), rot_w.flatten(-2)), qat._linear(x.flatten(-2), w.flatten(-2))
    )


@pytest.mark.parametrize("fraction", [0, 0.5, 1])
def test_projection_storage_round_trip(fraction):
    weight, x = _example()
    # Exercise partial ternary bytes, sign padding and absent code streams.
    weight = weight[:13, :28]
    x = x[:, :28]
    raw, metrics = qat.fit(weight, x, steps=2, group_size=4, ternary_fraction=fraction)
    assert metrics["sha256"] == hashlib.sha256(raw).hexdigest()
    assert (
        len(raw)
        == metrics["bytes"]
        == qat.packed_nbytes(13, 28, group_size=4, ternary_fraction=fraction)
    )
    assert metrics["ternary_rows"] == round(13 * fraction)
    assert metrics["train_tokens"] + metrics["dev_tokens"] == len(x)
    dev = x[-metrics["dev_tokens"] :]
    restored = qat.decode(raw)
    assert restored.shape == weight.shape and restored.dtype == torch.float32
    actual = _ratio(F.linear(dev, restored), F.linear(dev, weight.float()))
    assert actual == pytest.approx(metrics["best_nmse"], abs=1e-6)
    assert metrics["best_nmse"] <= metrics["fixed_nmse"]
    json.dumps(metrics, allow_nan=False)


def test_fixed_and_learned_equal_size_teacher_control():
    weight, x = _example()
    previous = weight.clone()
    train, dev = x[:-51], x[-51:]
    kwargs = {"group_size": 16, "dev_x": dev}
    state = torch.random.get_rng_state()
    zero, initial = qat.fit(weight, train, steps=0, **kwargs)
    no_angles, fixed = qat.fit(weight, train, learn_rotation=False, **kwargs)
    with torch.inference_mode():
        raw, metrics = qat.fit(weight, x, group_size=16)
    assert torch.equal(state, torch.random.get_rng_state())
    assert len(zero) == len(no_angles) == len(raw)
    assert metrics["fixed_nmse"] == initial["best_nmse"] == fixed["fixed_nmse"]
    assert metrics["best_nmse"] < metrics["fixed_nmse"]
    assert 0 < metrics["best_step"] < metrics["steps"]
    assert metrics["angle_rms"] > 0 and fixed["angle_rms"] == 0
    assert raw == qat.fit(weight, train, **kwargs)[0]
    assert torch.equal(weight, previous)
    # Changing only development samples cannot influence PTQ allocation.
    assert zero == qat.fit(weight, train, steps=0, dev_x=-dev * 2, group_size=16)[0]


def test_qwen4_byte_plan_includes_noncode_bytes():
    assert qat.packed_nbytes(1024, 2048) == 374120
    assert qat.packed_nbytes(2048, 512) == 187278
    for rows, width in ((1024, 2048), (2048, 512), (512, 2048)):
        assert 1.425 < 8 * qat.packed_nbytes(rows, width) / (rows * width) < 1.5


def test_zero_groups_are_zero_in_binary_representation():
    weight, x = _example()
    weight[:, 16:] = 0
    raw, _ = qat.fit(weight, x, steps=2, group_size=16, ternary_fraction=0)
    assert not qat.decode(raw)[:, 16:].count_nonzero()


@pytest.mark.parametrize(
    "setting",
    [
        {"seed": -1},
        {"ternary_fraction": float("nan")},
        {"group_size": 12},
        {"steps": True},
        {"steps": -2},
    ],
)
def test_invalid_training_arguments(setting):
    weight, x = _example()
    with pytest.raises(ValueError):
        qat.fit(weight, x, **{"group_size": 8, **setting})


def test_reject_bad_shapes_and_nonfinite_samples():
    weight, x = _example()
    for teacher, train in [
        (weight, x[:1]),
        (weight, x[:, :8]),
        (weight, x * float("inf")),
        (x[None], x),
    ]:
        with pytest.raises(ValueError):
            qat.fit(teacher, train, group_size=16)
    with pytest.raises(ValueError, match="teacher"):
        qat.fit_batch(weight[None], x[None], teacher_x=x[None, :10], group_size=16)


def test_reject_corrupt_bytes_including_resealed_bad_trits():
    weight, x = _example()
    raw, _ = qat.fit(weight, x, group_size=16, steps=0)
    for item in (b"", raw[:-1], raw + b"X", raw[:-1] + bytes([raw[-1] ^ 1])):
        with pytest.raises(ValueError):
            qat.decode(item)
    body = raw[:-33] + b"\xff"
    with pytest.raises(ValueError, match="trit"):
        qat.decode(body + hashlib.sha256(body).digest())
    with pytest.raises(ValueError, match="layout"):
        qat.decode_batch([raw, qat.fit(weight, x, steps=0, group_size=8)[0]])


def _expert(x, gate_up, down):
    gate, up = x.bmm(gate_up.transpose(-2, -1)).chunk(2, -1)
    return (F.silu(gate) * up).bmm(down.transpose(-2, -1))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
        ),
    ],
)
def test_batched_pair_replay_and_direct_stacked_decode(device):
    g = torch.Generator().manual_seed(182)
    gate_up = torch.randn(8, 32, 64, generator=g).bfloat16() * 0.05
    down = torch.randn(8, 64, 16, generator=g).bfloat16() * 0.05
    x = torch.randn(8, 37, 64, generator=g).to(device)
    kwargs = {
        "steps": 3,
        "group_size": 16,
        "gate_fraction": 0.25,
        "down_fraction": 0.75,
        "seed": list(range(17, 25)),
    }
    gates, downs, scores = qat.fit_pair(gate_up, down, x[:, :30], dev_x=x[:, 30:], **kwargs)
    assert len(gates) == len(downs) == len(scores) == 8
    restored = qat.decode_batch(gates, device=device)
    buffer = (
        torch.frombuffer(bytearray(b"".join(gates)), dtype=torch.uint8).reshape(8, -1).to(device)
    )
    assert torch.equal(qat.decode_batch(buffer), restored)
    direct = qat.decode_stacked(buffer, 32, 64, ternary_fraction=0.25, group_size=16)
    assert torch.equal(direct, restored)
    student = _expert(x[:, 30:], restored, qat.decode_batch(downs, device=device))
    teacher = _expert(x[:, 30:], gate_up.to(device).float(), down.to(device).float())
    for i, score in enumerate(scores):
        assert score["bytes"] == len(gates[i]) + len(downs[i])
        assert score["gate"]["seed"] == 17 + i
        assert score["gate"]["sha256"] == hashlib.sha256(gates[i]).hexdigest()
        assert score["down"]["sha256"] == hashlib.sha256(downs[i]).hexdigest()
        assert score["best_nmse"] <= score["fixed_nmse"]
        assert score["best_nmse"] == pytest.approx(_ratio(student[i], teacher[i]), rel=1e-5)
    json.dumps(scores, allow_nan=False)


def test_independent_wire_reference_with_mixed_rows_and_nonzero_angles():
    """Parse known little-endian bytes without calling the encoder or training."""
    import struct

    # Two ternary rows separated by a binary row. Trit symbols -1/0/1 are
    # digits 0/1/2. The byte boundary crosses from row zero into row two.
    digits = [0, 1, 2, 1, 1, 2, 2, 1]
    wire = (
        struct.pack("<4sIIII", b"RQQ1", 3, 4, 4, 2)
        + bytes([0b101, 0b1101])
        + struct.pack("<5e", 0.25, -0.125, 0.5, 1, 2)
        + bytes([0b0101])
        + bytes(sum(d * 3**i for i, d in enumerate(digits[start : start + 5])) for start in (0, 5))
    )
    raw = wire + hashlib.sha256(wire).digest()
    expected_encoded = torch.tensor(
        [[-1.0, 0, 1, 0], [1.0, -1, 1, -1], [0.0, 1, 1, 0]]
    ) * torch.tensor([[0.5], [1.0], [2.0]])
    turns = []
    for theta in torch.tensor([0.25, -0.125]):
        c, s = theta.cos(), theta.sin()
        turns.append(torch.tensor([[c, -s], [s, c]]))
    inverse = torch.block_diag(*turns)
    hadamard = torch.tensor([[1.0, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 2
    expected = expected_encoded @ inverse @ hadamard * torch.tensor([1.0, -1, 1, 1])
    # Fused matrix multiplication and the butterfly reduce in different orders.
    torch.testing.assert_close(qat.decode(raw), expected, rtol=2e-7, atol=2e-7)


def test_same_expert_grouped_or_singleton_with_stable_seeds():
    g = torch.Generator().manual_seed(105)
    w = torch.randn(3, 16, 32, generator=g).bfloat16()
    x = torch.randn(3, 48, 32, generator=g)
    kwargs = {"steps": 3, "group_size": 8, "ternary_fraction": 0.375}
    frames, reports = qat.fit_batch(w, x, seed=[13, 27, 65], **kwargs)
    for i, seed in enumerate([13, 27, 65]):
        single, score = qat.fit(w[i], x[i], seed=seed, **kwargs)
        assert single == frames[i]
        assert score["best_nmse"] == pytest.approx(reports[i]["best_nmse"])
    codes = qat.decode_batch(frames)
    assert torch.equal(codes, torch.stack([qat.decode(f) for f in frames]))


def test_paired_fixed_reference_matches_standalone_teacher_calibration():
    g = torch.Generator().manual_seed(17)
    gates = torch.randn(3, 32, 32, generator=g).bfloat16()
    down = torch.randn(3, 32, 16, generator=g).bfloat16()
    x = torch.randn(3, 48, 32, generator=g)
    kwargs = {"group_size": 16, "steps": 0}
    ga, do, stats = qat.fit_pair(gates, down, x, seed=4, **kwargs)
    hidden, values = x.bmm(gates.float().transpose(-2, -1)).chunk(2, -1)
    teacher_hidden = F.silu(hidden) * values
    assert ga == qat.fit_batch(gates, x, seed=4, **kwargs)[0]
    assert (
        do
        == qat.fit_batch(
            down, teacher_hidden, seed=[i ^ 0x5EED5EED for i in range(4, 7)], **kwargs
        )[0]
    )
    for row in stats:
        assert row["best_nmse"] == row["fixed_nmse"]
        assert not row["fallback"]
