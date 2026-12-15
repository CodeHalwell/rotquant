"""Bounded Qwen4 n-gram sample extraction, lookup and accounting tests."""

import hashlib

import pytest
import torch

from rotquant import trit_vocab
from rotquant.quantize import QuantConfig, QuantizedWeight, Quantizer
from scripts import probe_qwen4_ngram as ngram


@pytest.mark.parametrize("bits,bytes_per_row", [(3, 50), (4, 66), (None, 28)])
@torch.inference_mode()
def test_only_selected_rows_are_unpacked(monkeypatch, bits, bytes_per_row):
    x = torch.randn(17, 128, generator=torch.Generator().manual_seed(88)).bfloat16()
    ids = torch.tensor([16, 0, 5, 16])
    observed = []
    if bits:
        quantizer = Quantizer(QuantConfig(bits=bits, group_size=128, codebook="gaussian"))
        original = QuantizedWeight.dequantize

        def observe(q):
            observed.append(q.out_features)
            return original(q)

        monkeypatch.setattr(QuantizedWeight, "dequantize", observe)
    else:
        quantizer = None
        original = trit_vocab.unpack_trits

        def observe(blocks, width):
            observed.append(len(blocks))
            return original(blocks, width)

        monkeypatch.setattr(trit_vocab, "unpack_trits", observe)
    restored, payload = ngram._fit(x, ids, 7, quantizer)
    # The separate full sample reference is used only for scoring and verification.
    assert observed == ([4, 17] if bits else [4])
    assert payload == len(x) * bytes_per_row + 128
    assert restored.dtype == x.dtype
    assert 0 < ngram._metrics(x, restored)["relative_squared_error"] < 0.3


def test_pinned_contiguous_sample_fetch_checks_cache(tmp_path, monkeypatch):
    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_17.weight"
    tables = {name: {"start": 1000, "shape": [2000, 128], "dtype": "BF16", "shard": "a"}}
    shards = {"a": {"file_bytes": 800000}}
    monkeypatch.setattr(ngram, "PARTS", {17: 55})
    data = bytes(ngram.ROWS * 256)
    monkeypatch.setattr(ngram, "DIGEST", hashlib.sha256(data).hexdigest())
    requested = []

    def read(shard, interval):
        requested.append((shard, interval))
        return data, 800000

    monkeypatch.setattr(ngram.audit, "_read", read)
    samples = ngram._samples(tmp_path, tables, shards, True)
    start = 1000 + 55 * 256
    assert requested == [("a", (start, start + len(data)))]
    assert ngram._samples(tmp_path, tables, shards, False) == samples
    (tmp_path / "part_17.bf16").write_bytes(b"!" + data[1:])
    with pytest.raises(ValueError, match="checksum"):
        ngram._samples(tmp_path, tables, shards, False)


def test_metrics_are_energy_weighted():
    x = torch.tensor([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    y = torch.tensor([[0.0, 0.0], [0.0, 1.0], [3.0, 0.0]])
    result = ngram._metrics(x, y)
    assert result["relative_squared_error"] == pytest.approx(2 / 10)
    assert result["mean_row_cosine"] == pytest.approx(0.5)
    assert result["zero_source_rows"] == 1
    with pytest.raises(ValueError, match="nonfinite"):
        ngram._metrics(x, y * float("nan"))
