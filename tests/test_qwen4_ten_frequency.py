"""Native PLE hash, document isolation, input pins and flat count serialization."""

import gzip
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import qwen4_ten_frequency as freq


def test_qwen4_native_vectors_distinguish_ple_eos_from_chat_eos():
    # Heads 0 and 8 from the compiled llama.cpp qwen4exp.cpp set_input loop
    # using plusfit's exact layer multipliers, head moduli and PLE EOS.
    hashes = freq.Hashes(
        248044, (23703573157769, 20109073645365, 8052911324071), (0, 10000019), (10000019, 10000223)
    )
    tokens = np.array([2, 448, 248044, 347, 2358, 248046, 92, 2431], dtype="<u4")
    two, three = freq.mixed_hashes(tokens, np.array([7, 1], dtype="<u4"), hashes)
    actual = np.column_stack((two % 10000019, three % 10000223 + 80000960))
    assert actual.tolist() == [
        [2292733, 81164627],
        [7206502, 82229297],
        [6431210, 81358479],
        [3650545, 87381003],
        [2028389, 86018095],
        [4340545, 89567693],
        [6519849, 86177203],
        [2320663, 88483312],
    ]


def test_histogram_counts_all_heads_repetitions_and_padding():
    hashes = freq.Hashes(5, (2**64 - 1, 3, 5), (0, 7, 18, 31), (7, 11, 13, 17))
    docs = [[3, 4, 5, 5, 4, 4], [], [3, 4], [3, 4], []]
    tokens = np.array([token for doc in docs for token in doc], dtype="<u4")
    lengths = np.array(list(map(len, docs)), dtype="<u4")
    actual = freq.frequencies(tokens, lengths, hashes, 50)
    ref = np.zeros(50, dtype="<u4")
    for doc in docs:
        older = previous = hashes.eos
        for token in doc:
            two = ((token * (2**64 - 1)) & (2**64 - 1)) ^ (previous * 3)
            for i, (offset, size) in enumerate(zip(hashes.offsets, hashes.sizes, strict=True)):
                value = two if i < 2 else two ^ (older * 5)
                ref[offset + value % size] += 1
            older, previous = (hashes.eos if token == hashes.eos else previous), token
    assert actual.dtype == "<u4"
    assert actual.sum() == 40
    np.testing.assert_array_equal(actual, ref)
    with pytest.raises(ValueError, match="ranges"):
        freq.frequencies(tokens, lengths, hashes, 47)
    with pytest.raises(ValueError, match="matching"):
        freq.frequencies(tokens, lengths + 1, hashes, 50)


def test_train_file_only_and_no_replacement(tmp_path, monkeypatch):
    tokenizers = pytest.importorskip("tokenizers")
    prefix = tmp_path / "train" / "shard-prefix.bin"
    prefix.parent.mkdir()
    prefix.write_bytes(gzip.compress(b'{"text":"A A"}\n{"text":"B"}\n{"text":')[:-6])
    vocab = {"A": 0, "B": 1, "<|endoftext|>": 2}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    gguf = tmp_path / "backbone.gguf"
    gguf.write_bytes(b"fixture")
    out = tmp_path / "output"
    with pytest.raises(ValueError, match="train/"):
        freq.build(tmp_path / "other" / prefix.name, path, gguf, out)
    with pytest.raises(ValueError, match="pinned"):
        freq.build(prefix, path, gguf, out)
    assert not out.exists()
    for name, source in (("TRAIN", prefix), ("TOKENIZER", path), ("BACKBONE", gguf)):
        monkeypatch.setattr(freq, name + "_SHA", freq.digest(source))
    metadata = {
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "eos_token_id": 2,
        "layer_multipliers": [1, 2, 3],
        "head_offsets": list(range(0, 80, 5)),
        "head_vocab_sizes": [5] * 16,
    }
    fields = {
        "qwen4exp.ple." + key: SimpleNamespace(contents=lambda val=val: val)
        for key, val in metadata.items()
    }
    monkeypatch.setattr(freq, "_reader", lambda _: SimpleNamespace(fields=fields))
    monkeypatch.setattr(freq, "ROWS", 82)
    freq.build(prefix, path, gguf, out)
    report = json.loads((out / "frequency.json").read_text())
    data = (out / "frequency.u32").read_bytes()
    assert report["documents"] == 2 and report["tokens"] == 3
    assert report["accesses"] == 48 and report["padding_rows"] == 2
    assert len(data) == 82 * 4 and report["sha256"] == hashlib.sha256(data).hexdigest()
    assert np.frombuffer(data, dtype="<u4").sum() == 48
    with pytest.raises(FileExistsError):
        freq.build(prefix, path, gguf, out)
