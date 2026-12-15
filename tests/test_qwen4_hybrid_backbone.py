"""Checksums, unchanged quantized blocks, compact APFS placement and table pinning."""

import hashlib
from types import SimpleNamespace

import pytest

from scripts import qwen4_hybrid_backbone as hybrid


@pytest.mark.parametrize("key", hybrid.PIECES)
def test_split_is_at_exact_row_boundaries(key):
    width, rows, cut, first, second = hybrid.PIECES[key]
    row_bytes = width // 32 * 34
    source = hybrid._Tensor(f"blk.8.{key}.weight", (width, rows), 8, 128, row_bytes * rows)
    a, b = hybrid._split(source)
    assert a == hybrid._Tensor(f"blk.8.{first}.weight", (width, cut), 8, 128, row_bytes * cut)
    assert b.name == f"blk.8.{second}.weight"
    assert b.shape == (width, rows - cut)
    assert a.start + a.size == b.start
    assert b.start + b.size == source.start + source.size
    assert a.kind == b.kind == source.kind
    with pytest.raises(ValueError, match="layout"):
        hybrid._split(hybrid._Tensor(source.name, (width + 1, rows), 8, 128, source.size))


def _fields(pin):
    return {
        name: hybrid._metadata_string(name, value)
        for name, value in (("rotquant.qwen4.format", hybrid.MODE), (hybrid.PIN, pin))
    }


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_clone_and_relocate_retains_all_payloads_and_omits_mtp(tmp_path):
    source, output = tmp_path / "input", tmp_path / "output"
    head, first, moved, fixed, mtp, tail = (
        bytes([i]) * size for i, size in enumerate([512, 256, 8192, 128, 192, 64])
    )
    source.write_bytes(head + first + moved + fixed + mtp + tail)
    old = _digest(source)
    tensors = []
    start = len(head)
    for i, part in enumerate((first, moved, fixed, mtp, tail)):
        if part != mtp:
            tensors.append(hybrid._Tensor(f"w{i}", (len(part) // 4,), 0, start, len(part)))
        start += len(part)
    header, plan = hybrid._layout(tensors, _fields("1" * 64), len(head))
    assert len(header) == len(head) + len(moved)
    cloned, written = hybrid._write(source, output, header, plan)
    assert source.stat().st_ino != output.stat().st_ino
    assert _digest(source) == old
    assert output.read_bytes() == header + first + fixed + tail + moved
    assert written == output.stat().st_size - (len(fixed) if cloned else 0)
    assert hybrid._verify(source, output, header, plan) == _digest(output)
    with output.open("r+b") as stream:
        stream.seek(len(header) + len(first))
        stream.write(b"!")
    with pytest.raises(ValueError, match="w2"):
        hybrid._verify(source, output, header, plan)
    assert _digest(source) == old


def test_retarget_changes_only_pin_and_refuses_existing_output(tmp_path):
    t = hybrid._Tensor
    plan = [t("a", (32,), 0, 0, 128), t("b", (1024,), 0, 128, 4096)]
    header, _ = hybrid._layout(plan, _fields("a" * 64), 512)
    src = tmp_path / "first.gguf"
    dst = tmp_path / "second.gguf"
    # The table pin may coincidentally occur in tensor data. Preserve that data.
    src.write_bytes(header + b"a" * 64 + b"x" * 4160)
    old = _digest(src)
    report = hybrid.retarget(src, dst, "b" * 64, old)
    assert not src.samefile(dst)
    assert _digest(src) == old and _digest(dst) == report["sha256"]
    assert dst.read_bytes() == src.read_bytes().replace(b"a" * 64, b"b" * 64, 1)
    with pytest.raises(FileExistsError):
        hybrid.retarget(src, dst, "c" * 64, old)
    with pytest.raises(ValueError, match="digest"):
        hybrid.retarget(src, tmp_path / "third.gguf", "c" * 64, "0" * 64)
    with pytest.raises(ValueError, match="lowercase"):
        hybrid.retarget(src, tmp_path / "bad.gguf", "B" * 64, old)


def test_no_symlink_or_wrong_shard(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="first"):
        hybrid.extract(path, tmp_path / "out", "a" * 64)
    linked = tmp_path / "linked"
    linked.symlink_to(tmp_path / "absent")
    with pytest.raises(FileExistsError):
        hybrid.extract(path, linked, "a" * 64)
    with pytest.raises(ValueError, match="ambiguous"):
        hybrid._pin_offset(b"".join(_fields("a" * 64).values()) * 2)


def test_inventory_rejects_unexpected_padding():
    bad = SimpleNamespace(data_offset=20, tensors=[SimpleNamespace(n_bytes=129, data_offset=20)])
    with pytest.raises(ValueError, match="padding"):
        hybrid._inventory(bad)
