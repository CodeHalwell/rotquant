"""Offline PLE row frequencies for every complete document in the pinned C4 train prefix.

python -m scripts.qwen4_ten_frequency --train-prefix .../train/shard-prefix.bin \
    --tokenizer .../tokenizer.json --backbone .../plusfit/backbone.gguf --output DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from scripts.native_hashing import digest
from scripts.qwen4_hybrid_backbone import _reader

# Keep this CPU-only pass independent of torch and of the evaluation data loaders.
TRAIN_SHA = "899d4e483c6220ec8339ed7caf3daa29ac5723e3d46db2952fb04c527123bed3"
TOKENIZER_SHA = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
BACKBONE_SHA = "3d4bfebeeebd05042c999515bab3818efea0924640de0cda705955e52c08f2cc"
ROWS = 128 * 1_250_028


@dataclass(frozen=True)
class Hashes:
    eos: int
    multipliers: tuple[int, ...]
    offsets: tuple[int, ...]
    sizes: tuple[int, ...]

    def validate(self, rows):
        if len(self.multipliers) != 3 or not self.sizes or len(self.sizes) % 2:
            raise ValueError("Expected two n-gram orders with equal numbers of heads")
        end = 0
        for offset, size in zip(self.offsets, self.sizes, strict=True):
            if size <= 0 or offset != end or offset + size > rows:
                raise ValueError("Invalid PLE head ranges")
            end += size


def read_hashes(path):
    reader = _reader(path)

    def field(name):
        return reader.fields["qwen4exp.ple." + name].contents()

    if field("ngram_size") != 3 or field("heads_per_ngram") != 8:
        raise ValueError("Unexpected Qwen4 PLE layout")
    hashes = Hashes(
        int(field("eos_token_id")),
        tuple(map(int, field("layer_multipliers"))),
        tuple(map(int, field("head_offsets"))),
        tuple(map(int, field("head_vocab_sizes"))),
    )
    if len(hashes.sizes) != 16:
        raise ValueError("Expected 16 PLE heads")
    hashes.validate(ROWS)
    return hashes


def encode(raw, tokenizer):
    # The gzip byte range stops mid-record. Only newline-terminated JSON is usable.
    lines = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw).split(b"\n")
    tail = lines.pop()
    parts = []
    for i in range(0, len(lines), 128):
        texts = [json.loads(line)["text"] for line in lines[i : i + 128]]
        for encoded in tokenizer.encode_batch_fast(texts, add_special_tokens=False):
            parts.append(np.asarray(encoded.ids, dtype="<u4"))
    if not parts:
        raise ValueError("No complete training records")
    ids = np.concatenate(parts)
    lengths = np.asarray([len(p) for p in parts], dtype="<u4")
    return ids, lengths, len(tail)


def mixed_hashes(ids, lengths, hashes):
    """Mirror llama.cpp qwen4exp.cpp llm_graph_input_ple::set_input (uint64 XOR)."""
    if ids.ndim != 1 or not len(ids) or lengths.ndim != 1 or lengths.sum() != len(ids):
        raise ValueError("Expected nonempty tokens and matching document lengths")
    # The current token (including EOS) retains its own history. A predecessor
    # at or before the previous EOS or document boundary is replaced by EOS.
    previous = np.roll(ids, 1)
    starts = np.cumsum(lengths, dtype=np.int64) - lengths
    previous[starts[lengths > 0]] = hashes.eos
    older = np.roll(previous, 1)
    older[previous == hashes.eos] = hashes.eos
    a, b, c = hashes.multipliers
    two = np.multiply(ids, a, dtype=np.uint64) ^ np.multiply(previous, b, dtype=np.uint64)
    return two, two ^ np.multiply(older, c, dtype=np.uint64)


def frequencies(ids, lengths, hashes, rows):
    hashes.validate(rows)
    if len(ids) > np.iinfo(np.uint32).max:
        raise OverflowError("A single row count could overflow uint32")
    mixed = mixed_hashes(ids, lengths, hashes)
    counts = np.zeros(rows, dtype="<u4")
    for i, (offset, size) in enumerate(zip(hashes.offsets, hashes.sizes, strict=True)):
        local = mixed[i // (len(hashes.sizes) // 2)] % size
        # One histogram at a time, including repeated accesses to the same row.
        counts[offset : offset + size] = np.bincount(local.astype(np.int64), minlength=size)
    if int(counts.sum(dtype=np.uint64)) != len(hashes.sizes) * len(ids):
        raise ValueError("Lost PLE accesses")
    return counts


def build(train_prefix, tokenizer, backbone, output):
    import tokenizers

    binary, receipt = output / "frequency.u32", output / "frequency.json"
    if any(p.exists() or p.is_symlink() for p in (binary, receipt)):
        raise FileExistsError("Frequency output already exists")
    if train_prefix.parent.name != "train" or train_prefix.name != "shard-prefix.bin":
        raise ValueError("Expected train/shard-prefix.bin")
    for path, reference in (
        (train_prefix, TRAIN_SHA),
        (tokenizer, TOKENIZER_SHA),
        (backbone, BACKBONE_SHA),
    ):
        if path.is_symlink() or not path.is_file() or digest(path) != reference:
            raise ValueError(f"Wrong pinned input: {path}")
    hashes = read_hashes(backbone)
    tok = tokenizers.Tokenizer.from_file(str(tokenizer))
    if tok.id_to_token(hashes.eos) != "<|endoftext|>" or tok.truncation or tok.padding:
        raise ValueError("Unexpected PLE EOS, truncation or padding")
    ids, lengths, tail = encode(train_prefix.read_bytes(), tok)
    counts = frequencies(ids, lengths, hashes, ROWS)
    report = {
        "format": "qwen4-ple-frequency-v1",
        "dtype": "<u4",
        "rows": len(counts),
        "bytes": counts.nbytes,
        "padding_rows": len(counts) - sum(hashes.sizes),
        "sha256": hashlib.sha256(counts).hexdigest(),
        "split": "train",
        "shard": "en/c4-train.00514-of-01024.json.gz",
        "prefix_bytes": train_prefix.stat().st_size,
        "prefix_sha256": TRAIN_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "backbone_sha256": BACKBONE_SHA,
        "tokenizers_version": tokenizers.__version__,
        "add_special_tokens": False,
        "reset_per_document": True,
        "documents": len(lengths),
        "discarded_fragment_bytes": tail,
        "tokens": len(ids),
        "token_ids_u32_sha256": hashlib.sha256(ids).hexdigest(),
        "document_lengths_u32_sha256": hashlib.sha256(lengths).hexdigest(),
        "ple_eos_tokens": int((ids == hashes.eos).sum()),
        "hashes": asdict(hashes),
        "accesses": int(counts.sum(dtype=np.uint64)),
        "observed_rows": int(np.count_nonzero(counts)),
        "max_count": int(counts.max()),
        "max_row": int(counts.argmax()),
    }
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as staging:
        data = Path(staging) / binary.name
        counts.tofile(data)
        if data.stat().st_size != counts.nbytes or digest(data) != report["sha256"]:
            raise ValueError("Frequency write verification failed")
        meta = Path(staging) / receipt.name
        meta.write_text(json.dumps(report, indent=2) + "\n")
        os.link(data, binary)
        os.link(meta, receipt)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train-prefix", "tokenizer", "backbone", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
