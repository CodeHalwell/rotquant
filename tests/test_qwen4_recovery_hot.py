"""Exercise the train-only hot row binary contract consumed by the Mac server."""

import hashlib
import struct
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("safetensors")
from test_qwen4_small_table import sample as sample  # noqa: PLC0414 - export the pytest fixture

from scripts import qwen4_recovery_hot as hot


def test_train_only_frequent_rows_match_original_bf16(sample, monkeypatch):
    cache, values, out = sample
    records = cache / "records.json"
    monkeypatch.setattr(hot, "SOURCE", hot.table._sha256(cache / "sources.json"))
    docs = [{"ids": [0, 22, 43, 12]}, {"ids": [43, 22, 43, 3]}]

    def load(path, split):
        assert path == records and split == "train"
        return docs

    def layer(ids, cache):
        assert cache is None and ids.shape == (1, 4)
        return ids

    monkeypatch.setattr(hot.data, "load", load)
    monkeypatch.setattr(hot.hot, "_hash", lambda p: (layer, SimpleNamespace(vocab_size=44)))
    receipt = hot.build(cache, records, out, rows=3)
    assert receipt["hits"] == 6 and receipt["accesses"] == 8
    assert receipt["rows"] == 3 and receipt["bytes"] == 792
    ids = struct.pack("<III", 0, 22, 43)
    assert receipt["ids_sha256"] == hashlib.sha256(ids).hexdigest()
    raw = out.read_bytes()
    assert raw[:24] == b"RQ4HOT01\x03\0\0\0" + ids
    original = values.flatten(0, 1)[[0, 22, 43]]
    assert struct.unpack_from("<384h", raw, 24) == tuple(
        original.view(torch.int16).flatten().tolist()
    )
    assert hot.verify(out, receipt["sha256"])["rows"] == 3
    with pytest.raises(FileExistsError):
        hot.build(cache, records, out, rows=3)


def test_reject_other_records_and_bad_limits(tmp_path):
    path = tmp_path / "records.json"
    path.write_bytes(b"[]")
    with pytest.raises(ValueError, match="train file digest"):
        hot.build(tmp_path, path, tmp_path / "output")
    for n in (0, 7001):
        with pytest.raises(ValueError, match="hot rows"):
            hot.build(tmp_path, path, tmp_path / "output", rows=n)


@pytest.mark.parametrize(
    "offset,change",
    [
        (0, b"RQ4HOT02"),
        (8, struct.pack("<I", 3)),
        (8, struct.pack("<I", 0)),
        (12, struct.pack("<I", 2)),
        (12, struct.pack("<I", 3)),
        (16, struct.pack("<I", hot.TOTAL)),
        (20, struct.pack("<H", 0x7F80)),
        (530, struct.pack("<H", 0xFFC1)),
        (532, b"x"),
    ],
)
def test_verify_rejects_mutation_with_recomputed_pin(tmp_path, offset, change):
    path = tmp_path / "rows"
    raw = bytearray(struct.pack("<8sIII", b"RQ4HOT01", 2, 1, 2) + bytes(512))
    pin = hashlib.sha256(raw).hexdigest()
    raw[offset : offset + len(change)] = change
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="checksum"):
        hot.verify(path, pin)
    with pytest.raises(ValueError):
        hot.verify(path, hashlib.sha256(raw).hexdigest())
