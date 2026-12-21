"""Package the selected Qwen4 router calibration, optionally with an English prior.

All profiles share the same complete trellis table. English calibration is
an explicit language adaptation. It leaves special and padding logits alone.
The first 64 calibration windows and the pinned C4 training prefix are the only
inputs to fitting. No development or confirmation labels are used for the bias.
"""

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np

from scripts import qwen4_dense17 as dense
from scripts import qwen4_hybrid as hybrid
from scripts import qwen4_hybrid_backbone as bb
from scripts import qwen4_ten_frequency as freq

VOCAB = 248320
FIRST_SPECIAL = 248044
ROUTER = "router85"
ENGLISH = "router85-en"
BALANCED = "router85-en-balanced"
CONFIDENCE = "router85-en-confidence-v1"
NEUTRAL = "router85-neutral-v1"
NEUTRAL_MANIFEST = "b381d2bb79144eebb22fb6683861124eb54c6de2c2e587f528612e59fabf58a3"
ROUTED_GAIN = 0.925
SHARED_GAIN = 1.025
# SHA-256 with the same table binding as the canonical UD-IQ1_S backbone.
PROFILES = {
    ROUTER: "ca2c8dfd20c794727c9c27fafaa65e9cc8918b785968b8d7cab16b138eac0688",
    ENGLISH: "f133280b2cc78567e54d494cc7998f266636d47c238ae110168ba410772c9536",
    BALANCED: "5bcfc041f31c4181b8eec29d234e6a892f49b032c5f1922349719386c6069b7e",
    CONFIDENCE: "0df99adbdb0b05a2f32a93035283ae39ca4812bf9b0df9d4294eb6a8149b0c9f",
    NEUTRAL: "8593205a39ff5d7843099b6655b134ebd47bdba21083413145e4bf884332592f",
}


def extra_bytes(profile):
    if profile not in PROFILES:
        raise ValueError("Unknown trellis recovery profile")
    if profile in (CONFIDENCE, NEUTRAL):
        return 8 * 4 * VOCAB
    return 0 if profile == ROUTER else 4 * VOCAB


def token_counts(prefix, tokenizer):
    from tokenizers import Tokenizer

    raw = prefix.read_bytes()
    if hashlib.sha256(raw).hexdigest() != freq.TRAIN_SHA:
        raise ValueError("Expected the C4 training prefix")
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != freq.TOKENIZER_SHA:
        raise ValueError("Expected the original tokenizer")
    ids, _, _ = freq.encode(raw, Tokenizer.from_file(str(tokenizer)))
    if len(ids) != 4_460_494 or int(ids.max()) >= VOCAB:
        raise ValueError("Unexpected training token stream")
    return np.bincount(ids, minlength=VOCAB)


def english_bias(counts):
    """Two coefficients from the train-only fit. Protect reserved vocabulary IDs."""
    if counts.shape != (VOCAB,) or counts.dtype.kind not in "iu" or np.any(counts < 0):
        raise ValueError("Invalid vocabulary counts")
    values = 0.0263 * (np.log(0.3 + counts) - 3.0) - 1.2887 * (counts == 0)
    values[FIRST_SPECIAL:] = 0
    return values.astype("<f4")


def _header(reader, size):
    """Fit the output bias descriptor into existing GGUF metadata padding."""
    start = int(reader.data_offset)
    pad = reader.fields["rotquant.qwen4.padding"]
    name = pad.name
    before = pad.contents()
    first = reader.tensors[0].field.offset
    desc = bb._Tensor("output.bias", (VOCAB,), 0, size, 4 * VOCAB).descriptor(size - start)
    if (
        len(before) < len(desc)
        or before.strip()
        or first != pad.offset + len(bb._metadata_string(name, before))
    ):
        raise ValueError("Insufficient or unexpected GGUF padding")
    meta = bb._metadata_string(name, before[len(desc) :])
    # No gap follows the final tensor descriptor in this extracted backbone.
    header = bytearray(
        reader.data[: pad.offset].tobytes() + meta + reader.data[first:start].tobytes() + desc
    )
    struct.pack_into("<Q", header, 8, len(reader.tensors) + 1)
    if len(header) != start:
        raise ValueError("GGUF offset shifted")
    return header


def _rescale(raw, fmt, gain):
    """Fold gains into GGML superblock scales, preserving all integer codes."""
    # Each superblock holds 256 weights. Q5_K stores d and dmin together.
    layout = {"IQ2_XXS": (66, 1), "IQ2_XS": (74, 1), "Q5_K": (176, 2)}
    if fmt not in layout or raw.dtype != np.uint8 or not np.isfinite(gain) or gain <= 0:
        raise ValueError("Invalid expert rescaling")
    width, count = layout[fmt]
    if not raw.size or raw.size % width:
        raise ValueError("Incomplete expert block")
    result = raw.copy().reshape(-1, width)
    scales = result[:, : 2 * count].view("<f2")
    scaled = scales.astype(np.float32) * np.float32(gain)
    if not np.all(np.isfinite(scaled)) or np.any(np.abs(scaled) > np.finfo(np.float16).max):
        raise ValueError("Unrepresentable expert scale")
    scales[:] = scaled
    return result


def _balanced_weights(tensors):
    for i in range(40):
        for suffix, gain, formats, shape in [
            ("exps", ROUTED_GAIN, {"IQ2_XXS", "IQ2_XS"}, (512, 2048, 256)),
            ("shexp", SHARED_GAIN, {"Q5_K"}, (512, 2048)),
        ]:
            t = tensors[f"blk.{i}.ffn_down_{suffix}.weight"]
            if t.tensor_type.name not in formats or tuple(t.shape) != shape:
                raise ValueError("Unexpected expert projection")
            yield int(t.data_offset), _rescale(t.data, t.tensor_type.name, gain)


def rewrite(source, dest, bias=None, *, balance_experts=False):
    if balance_experts and bias is None:
        raise ValueError("Expert balance requires English calibration")
    bb._fresh(dest)
    reader = bb._reader(source)
    if source.stat().st_size != hybrid.BACKBONE_BYTES:
        raise ValueError("Expected a complete 12 GB backbone")
    tensors = {t.name: t for t in reader.tensors}
    if bias is not None and (
        bias.dtype != np.float32 or bias.shape != (VOCAB,) or not np.isfinite(bias).all()
    ):
        raise ValueError("Invalid English bias")
    if not bb._clone(source, dest):
        shutil.copyfile(source, dest)
    with dest.open("r+b") as out:
        if bias is not None:
            out.write(_header(reader, hybrid.BACKBONE_BYTES))
            out.seek(0, 2)
            out.write(bias.tobytes())
        for i in range(40):
            r = tensors[f"blk.{i}.ffn_gate_inp.weight"]
            if r.tensor_type.name != "F32" or tuple(r.shape) != (2048, 256):
                raise ValueError("Unexpected router")
            out.seek(int(r.data_offset))
            out.write((r.data * np.float32(0.85)).tobytes())
        if balance_experts:
            for offset, data in _balanced_weights(tensors):
                out.seek(offset)
                out.write(data)
    if bias is not None:
        result = bb._reader(dest)
        last = result.tensors[-1]
        if last.name != "output.bias" or not np.array_equal(last.data, bias):
            raise ValueError("Output bias failed readback")
    return dense.prior._digest(dest)


def build(source, digest, output, *, prefix=None, tokenizer=None, balance_experts=False):
    if (prefix is None) != (tokenizer is None):
        raise ValueError("English recovery requires both training prefix and tokenizer")
    profile = ROUTER if prefix is None else ENGLISH
    if balance_experts:
        if prefix is None:
            raise ValueError("Expert balance requires English calibration")
        profile = BALANCED
    lock = output.with_name(output.name + ".lock.json")
    bb._fresh(output)
    bb._fresh(lock)
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Use a separate destination")
    binding = hybrid.verify(source, digest)
    meta = json.loads((source / hybrid.MANIFEST).read_bytes())
    if binding.get("RQ4_DENSE17") != "trellis10" or "profile" in meta:
        raise ValueError("Expected the unmodified 10-state-bit checkpoint")
    bias = None if prefix is None else english_bias(token_counts(prefix, tokenizer))
    with tempfile.TemporaryDirectory(dir=output.parent) as root:
        stage = Path(root) / "model"
        stage.mkdir()

        def copy(src, dst):
            if not bb._clone(Path(src), Path(dst)):
                shutil.copyfile(src, dst)

        shutil.copytree(source / "ngram", stage / "ngram", copy_function=copy)
        sha = rewrite(
            source / hybrid.GGUF, stage / hybrid.GGUF, bias, balance_experts=balance_experts
        )
        raw = dense._manifest(
            sha, binding["RQ4_NGRAM_SHA256"], meta["table"]["artifact_bytes"], profile
        )
        (stage / hybrid.MANIFEST).write_bytes(raw)
        pin = hybrid._sha(raw)
        hybrid.verify(stage, pin)
        receipt = {
            "profile": profile,
            "manifest_sha256": pin,
            "parent_sha256": digest,
            "artifact_bytes": sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()),
            "router_scale": 0.85,
        }
        if balance_experts:
            receipt.update(routed_gain=ROUTED_GAIN, shared_gain=SHARED_GAIN)
        if bias is not None:
            receipt.update(
                english_prefix_sha256=freq.TRAIN_SHA, bias_sha256=hashlib.sha256(bias).hexdigest()
            )
        bb._fresh(output)
        stage.rename(output)
    lock.open("xb").write(hybrid._encode(receipt))
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "output", "prefix", "tokenizer"):
        cli.add_argument("--" + field, type=Path, required=field in ("source", "output"))
    cli.add_argument("--digest", required=True)
    cli.add_argument("--balance-experts", action="store_true")
    print(json.dumps(build(**vars(cli.parse_args()))))
