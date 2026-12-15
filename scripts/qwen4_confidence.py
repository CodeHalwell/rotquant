"""Export the English confidence calibration on top of the balanced Qwen4 model.

The frozen coefficients were fit on shard 00514. A position uses only its own
parent next-token distribution. No prompt text, scorer state or other positions
enter the correction. The new output.bias shape requires the matching runtime.
"""

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np
import torch

from scripts import qwen4_dense17 as dense
from scripts import qwen4_hybrid as hybrid
from scripts import qwen4_hybrid_backbone as bb
from scripts import qwen4_trellis_recover as rec

FIT = Path(__file__).resolve().parents[1] / "research/results/qwen4_confidence_fit_2026_12_14.json"
FIT_SHA = "dfeb4b4e7d2fb8f8ceb016714d0a3173fd3c0fb9ea9295501e3d8cbcbefb3cc2"
WIDTH = 8


def features(counts, tokens):
    """Columns used for both the training fit and final vocabulary projection."""
    if (
        counts.ndim != 1
        or counts.dtype.kind not in "iu"
        or np.any(counts < 0)
        or len(tokens) != len(counts)
    ):
        raise ValueError("Invalid frequency features")
    words = [t.lstrip("Ġ") for t in tokens]
    data = {
        "lf": np.log(0.3 + counts) - 3.0,
        "unseen": counts == 0,
        "rare": counts <= 2,
        "space": [t.startswith("Ġ") for t in tokens],
        "upper": [s[:1].isupper() for s in words],
        "ascii": [s.isascii() for s in words],
        "alpha": [s.isalpha() for s in words],
        "digit": [s[:1].isdigit() for s in words],
        "newline": ["Ċ" in t for t in tokens],
        "quotes": ['"' in t or "'" in t for t in tokens],
        "len": [min(15, len(s)) for s in words],
    }
    x = {k: np.asarray(a, dtype=np.float32) for k, a in data.items()}
    x["spaceupper"] = x["space"] * x["upper"]
    x["unseencap"] = x["unseen"] * x["upper"]
    x["nonasciiunseen"] = x["unseen"] * x["ascii"]
    for col in x.values():
        col[rec.FIRST_SPECIAL :] = 0
    return x


def project(counts, tokens, coeff):
    x = features(counts, tokens)
    head = np.zeros((WIDTH, rec.VOCAB), np.float64)
    head[0] = rec.english_bias(counts)
    head[1] = 1
    head[6] = x["newline"]
    groups = {"": 2, "L": 3, "P": 4, "C": 5, "newline": 7}
    for name, val in coeff.items():
        if not np.isfinite(val):
            raise ValueError("Nonfinite coefficient")
        if name == "t":
            head[1] += val
        else:
            group, _, term = name.rpartition("_")
            if group not in groups or term not in x:
                raise ValueError("Unknown calibration feature")
            head[groups[group]] += val * x[term].astype(np.float64)
    head[3] *= 0.1
    head[:, rec.FIRST_SPECIAL :] = 0
    head[1, rec.FIRST_SPECIAL :] = 1
    return head.astype("<f4")


def apply(logits, head):
    """FP32 reference for the compiled ggml output graph."""
    if head.shape != (WIDTH, logits.shape[-1]):
        raise ValueError("Invalid head shape")
    p = (logits + head[0]).softmax(-1)
    logp = p.clamp(min=np.exp(-10.0), max=1).log()
    out = logits * head[1] + head[2] + logp * head[3] + p * head[4]
    return (
        out
        + p.square().sum(-1, keepdim=True) * head[5]
        + (p * head[6]).sum(-1, keepdim=True) * head[7]
    )


def _header(reader):
    t = reader.tensors[-1]
    if (
        t.name != "output.bias"
        or t.data_offset != hybrid.BACKBONE_BYTES
        or tuple(t.shape) != (rec.VOCAB,)
    ):
        raise ValueError("Expected the single English bias")
    padding = reader.fields["rotquant.qwen4.padding"]
    tag = bb._metadata_string("rotquant.qwen4.output", "confidence-v1")
    start = int(reader.data_offset)
    first = reader.tensors[0].field.offset
    old = padding.contents()
    if old.strip() or len(old) < len(tag) + 8:
        raise ValueError("Insufficient GGUF padding")
    desc = bb._Tensor(t.name, (rec.VOCAB, WIDTH), 0, int(t.data_offset), 4 * WIDTH * rec.VOCAB)
    # The additional dimension takes eight bytes. Keep every tensor offset.
    pad = bb._metadata_string(padding.name, old[len(tag) + 8 :])
    header = bytearray(
        reader.data[: padding.offset].tobytes()
        + tag
        + pad
        + reader.data[first : t.field.offset].tobytes()
        + desc.descriptor(int(t.data_offset) - start)
    )
    if len(header) != start:
        raise ValueError("Unexpected header layout")
    struct.pack_into("<Q", header, 16, struct.unpack_from("<Q", header, 16)[0] + 1)
    return header


def _copy(src, dst):
    if not bb._clone(Path(src), Path(dst)):
        shutil.copyfile(src, dst)


def _rewrite(src, dst, head, gain):
    bb._fresh(dst)
    if head.shape != (WIDTH, rec.VOCAB) or head.dtype != np.float32 or not np.isfinite(head).all():
        raise ValueError("Invalid confidence matrix")
    reader = bb._reader(src)
    value = next(t for t in reader.tensors if t.name == "blk.1.ple_value.weight")
    if value.tensor_type.name != "BF16" or tuple(value.shape) != (2048, 2048):
        raise ValueError("Unexpected PLE value projection")
    if not np.array_equal(reader.tensors[-1].data, head[0]):
        raise ValueError("Parent English bias mismatch")
    x = torch.from_numpy(value.data.copy()).view(torch.bfloat16)
    adjusted = (x.float() * gain).bfloat16().view(torch.uint16).numpy()
    _copy(src, dst)
    with dst.open("r+b") as f:
        f.write(_header(reader))
        f.seek(int(value.data_offset))
        f.write(adjusted.tobytes())
        f.seek(hybrid.BACKBONE_BYTES)
        f.write(head.tobytes())
    check = bb._reader(dst)
    if check.fields["rotquant.qwen4.output"].contents() != "confidence-v1" or not np.array_equal(
        check.tensors[-1].data, head
    ):
        raise ValueError("Calibration readback failed")
    return dense.prior._digest(dst)


def build(source, prefix, tokenizer, output):
    from tokenizers import Tokenizer

    pin = output.with_name(output.name + ".lock.json")
    bb._fresh(output)
    bb._fresh(pin)
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Expected a separate output folder")
    raw = FIT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIT_SHA:
        raise ValueError("Fit checksum mismatch")
    fit = json.loads(raw)
    parent = fit["parent_manifest_sha256"]
    binding = hybrid.verify(source, parent)
    meta = json.loads((source / hybrid.MANIFEST).read_bytes())
    counts = rec.token_counts(prefix, tokenizer)
    tok = Tokenizer.from_file(str(tokenizer))
    tokens = [tok.id_to_token(i) or "" for i in range(rec.VOCAB)]
    coeff = dict(zip(fit["coefficient_names"], fit["coefficients"], strict=True))
    head = project(counts, tokens, coeff)
    if hashlib.sha256(head).hexdigest() != fit["head_sha256"]:
        raise ValueError("Unexpected vocabulary calibration")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        shutil.copytree(source / "ngram", stage / "ngram", copy_function=_copy)
        h = _rewrite(source / hybrid.GGUF, stage / hybrid.GGUF, head, fit["ple_gain"])
        top = dense._manifest(
            h, binding["RQ4_NGRAM_SHA256"], meta["table"]["artifact_bytes"], rec.CONFIDENCE
        )
        (stage / hybrid.MANIFEST).write_bytes(top)
        digest = hybrid._sha(top)
        hybrid.verify(stage, digest)
        result = {
            "profile": rec.CONFIDENCE,
            "manifest_sha256": digest,
            "parent_sha256": parent,
            "fit_sha256": FIT_SHA,
            "head_sha256": fit["head_sha256"],
            "artifact_bytes": sum(f.stat().st_size for f in stage.rglob("*") if f.is_file()),
        }
        bb._fresh(output)
        stage.rename(output)
    pin.open("xb").write(hybrid._encode(result))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "prefix", "tokenizer", "output"):
        cli.add_argument("--" + field, type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
