"""Check native CPU projection reconstruction against the verified Torch loader."""

import pytest
import torch

from rotquant import qwen4_cpu as cpu
from rotquant import qwen4_qat as qat
from scripts import qwen4_source_train as train


def _fixture(*, rows=7, width=256, group=128, count=3):
    rng = torch.Generator().manual_seed(414)
    n = train.EXPERTS
    mask = torch.rand((n, rows), generator=rng).argsort(-1) < count
    signs = torch.randint(2, (n, width), generator=rng).float() * 2 - 1
    angles = torch.randn((n, group // 2), generator=rng)
    angles[0].zero_()
    shape = (n, rows, width // group, group)
    codes = torch.randint(2, shape, generator=rng) * 2 - 1
    codes[mask] = torch.randint(3, (n * count, width // group, group), generator=rng) - 1
    scales = torch.rand(shape[:-1], generator=rng)
    scales[0].zero_()
    packed = qat._pack_batch(mask, signs, angles, codes, scales)
    frames = torch.frombuffer(bytearray(b"".join(packed)), dtype=torch.uint8).view(n, -1)
    spec = {
        "shape": [rows, width],
        "frame_bytes": frames.shape[1],
        "ternary_rows": count,
        "ternary_fraction": count / rows,
    }
    return frames, spec, group


@pytest.mark.parametrize(("count", "width", "threads"), [(0, 128, 1), (3, 256, 4), (7, 128, 3)])
@torch.inference_mode()
def test_native_matches_torch_including_signed_zeros_and_trit_padding(count, width, threads):
    if not cpu.native_available():
        pytest.skip("Native C++17 decoder unavailable")
    frames, spec, group = _fixture(count=count, width=width)
    expected = train._restore(frames, spec, group, device="cpu")
    # Non-contiguous rows should be materialised before passing pointers to C++.
    frames = frames.T.contiguous().T
    got = cpu.restore(frames, spec, group, threads=threads)
    assert got.is_contiguous() and got.dtype == torch.float32 and got.device.type == "cpu"
    assert torch.equal(got.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("group", [64, 128])
@torch.inference_mode()
def test_torch_fallback(monkeypatch, group):
    frames, spec, group = _fixture(group=group)
    monkeypatch.setattr(
        cpu, "_native", lambda: None if group == 128 else pytest.fail("wrong group")
    )
    expected = train._restore(frames, spec, group, device="cpu")
    got = cpu.restore(frames, spec, group)
    assert torch.equal(got.view(torch.int32), expected.view(torch.int32))


def test_invalid_frames_are_rejected_before_native_call(monkeypatch):
    monkeypatch.setattr(cpu, "_native", lambda: pytest.fail("decoded before verification"))
    frames, spec, group = _fixture()
    for bad in (False, -1, 0, 65, 1.5):
        with pytest.raises(ValueError, match="threads"):
            cpu.restore(frames, spec, group, threads=bad)
    for bad in (frames[:1], frames.float(), frames[:, :-1]):
        with pytest.raises(ValueError, match="Invalid CPU expert frames"):
            cpu.restore(bad, spec, group)
    for change in ({"frame_bytes": 10}, {"ternary_rows": 4}, {"ternary_fraction": 0.0}):
        with pytest.raises(ValueError, match="Invalid CPU expert frames"):
            cpu.restore(frames, {**spec, **change}, group)
    frames[-1, -1] ^= 1
    with pytest.raises(ValueError, match="hash"):
        cpu.restore(frames, spec, group)


def test_native_error_is_not_treated_as_a_missing_compiler(monkeypatch):
    frames, spec, group = _fixture()
    monkeypatch.setattr(cpu, "_native", lambda: lambda *args: 3)
    with pytest.raises(RuntimeError, match="status 3"):
        cpu.restore(frames, spec, group)


@torch.inference_mode()
def test_screen_unpack_requires_opt_in_and_honours_layer_allocation(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from scripts import qwen4_source_screen as screen

    frames = {k: torch.ones(1, dtype=torch.bfloat16) for k in train.PROTECTED}
    roles = {}
    for i, role in enumerate(train.ROLES):
        frames[role], roles[role], group = _fixture(width=128, count=2 + i)
    manifest = {
        "plan": {"group_size": group, "roles": {}},
        "allocation": {"layers": [{}, {"roles": roles}]},
    }
    save_file(frames, tmp_path / "layer01.safetensors")
    native = cpu.restore
    calls = []

    def observe(data, spec, group, *, threads):
        calls.append((spec["ternary_rows"], threads))
        return native(data, spec, group, threads=threads)

    monkeypatch.setattr(cpu, "restore", observe)
    default = screen.unpack(tmp_path, manifest, 1)
    assert not calls
    monkeypatch.setattr(train, "_restore", lambda *a, **kw: pytest.fail("ignored native option"))
    accelerated = screen.unpack(tmp_path, manifest, 1, native_threads=3)
    assert calls == [(2, 3), (3, 3)]
    assert set(accelerated) == set(default)
    assert all(torch.equal(accelerated[k], default[k]) for k in default)
    with pytest.raises(ValueError, match="threads"):
        screen.unpack(tmp_path, manifest, 1, native_threads=0)


def test_screen_rejects_changed_protected_tensor_before_any_decode(tmp_path, monkeypatch):
    from scripts import qwen4_source_screen as screen

    frames = {k: torch.ones(1) for k in train.PROTECTED + train.ROLES}
    monkeypatch.setattr(screen, "load_file", lambda path: frames)
    monkeypatch.setattr(cpu, "restore", lambda *a, **kw: pytest.fail("decoded invalid layer"))
    with pytest.raises(ValueError, match="Missing Qwen4 weights"):
        screen.unpack(tmp_path, {}, 0, native_threads=4)
