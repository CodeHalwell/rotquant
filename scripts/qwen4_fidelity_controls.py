"""Optional controls from the original, checksum-pinned Unsloth UD-IQ1_S shards."""

from __future__ import annotations

import copy
import shutil

import numpy as np

from scripts import qwen4_dense17 as dense
from scripts import qwen4_hybrid as hybrid
from scripts import qwen4_hybrid_backbone as bb
from scripts import qwen4_unsloth as stock
from scripts import qwen4_windows as windows

VARIANT = "UD-IQ1_S"


def pins(root):
    """The first shard alone suffices to restore the original output projection."""
    if root is None:
        return None
    shards = []
    for part, (size, digest) in enumerate((stock.FIRST[VARIANT], stock.SECOND), 1):
        name = stock._name(VARIANT, part)
        path = root / name
        if part == 2 and not path.exists() and not path.is_symlink():
            break
        hybrid.serving._verify(path, digest, size)
        shards.append({"name": name, "sha256": digest, "bytes": size})
    return {"repo": stock.REPO, "revision": stock.REVISION, "variant": VARIANT, "shards": shards}


def _projection(reader):
    (head,) = (t for t in reader.tensors if t.name == "output.weight")
    if head.tensor_type.name != "Q4_K" or tuple(head.shape) != (2048, windows.VOCAB):
        raise ValueError("Expected Qwen4 Q4_K output projection")
    return head


def without_calibration(candidate, first):
    """Reuse the final hidden states but undo *all* output calibration.

    The fitted temperature was rounded into FP16 superblock scales. Dividing
    the logits by the fit would not restore the original Q4_K projection.
    """
    raw = copy.copy(candidate)
    raw.tensors = dict(candidate.tensors)
    raw.tensors["output.weight"] = _projection(first)
    raw.tensors.pop("output.bias", None)
    raw.mode = None
    return raw


def stock_source(candidate, first, second):
    """Rebuild the stock Torch input with zero-copy views of the original banks."""
    source = copy.copy(candidate)
    source.mode = None
    source.reader = first
    source.tensors = {}
    # Apply the existing GGUF extractor's lossless fused projection splits
    # and MTP exclusion without writing a 9 GB intermediate file.
    for item in bb._inventory(first):
        t = candidate.tensors[item.name]
        if (int(t.tensor_type), tuple(t.shape), t.n_bytes) != (item.kind, item.shape, item.size):
            raise ValueError(f"Unexpected stock tensor layout: {item.name}")
        data = first.data[item.start : item.start + item.size].view(t.data.dtype)
        source.tensors[item.name] = t._replace(
            data_offset=item.start, data=data.reshape(t.data.shape)
        )
    if set(source.tensors) != set(candidate.tensors) - {"output.bias"}:
        raise ValueError("Incomplete stock tensor coverage")
    for name, field in first.fields.items():
        if name.startswith("qwen4exp.ple.") and not np.array_equal(
            field.contents(), candidate.reader.fields[name].contents()
        ):
            raise ValueError("Stock and candidate PLE addressing differ")
    (table,) = bb._reader(second).tensors
    if table.tensor_type.name != "IQ4_NL" or table.data.shape != (dense.PARTS * dense.ROWS, 72):
        raise ValueError("Expected stock IQ4_NL PLE table")
    source.rows = dict(candidate.rows)
    for out, weight, key in (
        ("embeddings", source.tensors["token_embd.weight"], "ids"),
        ("ple_row_weights", table, "ple_row_ids"),
    ):
        source.rows[out] = source.decode(weight, source.rows[key].numpy())
    return source


def native_body(body, first, destination):
    """Patch only a temporary, independent copy of the verified candidate."""
    reader = bb._reader(body)
    original = _projection(first)
    target = _projection(reader)
    if target.n_bytes != original.n_bytes:
        raise ValueError("Mismatched output projection sizes")
    if not bb._clone(body, destination):
        shutil.copyfile(body, destination)
    with destination.open("r+b") as stream:
        stream.seek(int(target.data_offset))
        stream.write(original.data.tobytes())
        for t in reader.tensors:
            if t.name != "output.bias":
                continue
            # Retain the same native graph. All additive coefficients are zero
            # and the confidence-v1 multiplier is one for every vocabulary ID.
            if t.tensor_type.name != "F32" or tuple(t.shape) not in (
                (windows.VOCAB,),
                (windows.VOCAB, 8),
            ):
                raise ValueError("Invalid native calibration tensor")
            neutral = np.zeros(tuple(t.shape[::-1]), dtype="<f4")
            if neutral.ndim == 2:
                neutral[1] = 1
            stream.seek(int(t.data_offset))
            stream.write(neutral.tobytes())
