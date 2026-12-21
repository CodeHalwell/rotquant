"""Evaluate a sealed trellis or mixed-precision hybrid with streamed teacher arithmetic.

Example: python -m scripts.qwen4_hybrid_teacher --cache SOURCE_CACHE --model MODEL
--digest MODEL_PIN --ggml /path/to/libggml-base.so --dataset blind --records HELD
--split dev --output NEW_DIR. Only sources.json is read from the source cache.
Include the pinned gguf-py on PYTHONPATH or in third_party/llama.cpp/gguf-py.
For an already frozen model, --split both --selection LOCK --selection-sha256 PIN
scores dev and final in the same pass, writing separate directories under NEW_DIR.

This is a weight-quality measurement. It does not emulate llama.cpp's quantized
activation kernels or replace the native deployment check.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file
from torch.nn import functional as F

from scripts import qwen4_dense17 as dense
from scripts import qwen4_hybrid as hybrid
from scripts import qwen4_hybrid_backbone as bb
from scripts import qwen4_recovery_teacher as teacher
from scripts import qwen4_small_table as mixed
from scripts import qwen4_trellis as trellis
from scripts import qwen4_unsloth as stock
from scripts.optimise_qwen4_prefix import Source, make_layer, prep, sha
from scripts.prepare_qwen4_full import HEAD, TEXT

_CONFIDENCE = "confidence-v1"
_REF = teacher.ref
_TO_FLOAT = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_void_p, ct.c_int64)


class _Traits(ct.Structure):
    """Prefix of ggml_type_traits from the pinned ggml/include/ggml.h."""

    _fields_ = [
        ("name", ct.c_char_p),
        ("block", ct.c_int64),
        ("interleave", ct.c_int64),
        ("size", ct.c_size_t),
        ("quantized", ct.c_bool),
        ("to_float", _TO_FLOAT),
    ]


class Decoder:
    def __init__(self, path):
        self.library = ct.CDLL(str(path.resolve(strict=True)))
        self.traits = self.library.ggml_get_type_traits
        self.traits.argtypes = [ct.c_int]
        self.traits.restype = ct.POINTER(_Traits)

    def __call__(self, tensor, rows=None, *, device="cpu"):
        """Bound host scratch to 64 MiB even for the stacked routed projections."""
        import gguf

        kind = tensor.tensor_type
        shape = tuple(map(int, tensor.shape[::-1]))
        raw = tensor.data
        if rows is not None:
            if len(shape) != 2 or raw.shape[0] != shape[0]:
                raise ValueError("Expected row-addressable token embeddings")
            raw = raw[rows]
            shape = (len(rows), shape[1])
        n = math.prod(shape)
        block, size = gguf.GGML_QUANT_SIZES[kind]
        if n % block or raw.nbytes != n // block * size or not raw.flags.c_contiguous:
            raise ValueError(f"Invalid packed length for {tensor.name}")
        if kind.name == "F32":
            return torch.from_numpy(raw.copy().reshape(shape)).to(device)
        traits = self.traits(int(kind)).contents
        if (
            traits.name.decode().upper() != kind.name
            or (traits.block, traits.size) != (block, size)
            or not traits.to_float
        ):
            raise ValueError(f"Incompatible ggml type traits for {kind.name}")
        out = torch.empty(n, dtype=torch.float32, device=device)
        for start in range(0, n, 1 << 24):
            dst = out[start : start + (1 << 24)]
            buf = dst if dst.device.type == "cpu" else torch.empty_like(dst, device="cpu")
            traits.to_float(raw.ctypes.data + start // block * size, buf.data_ptr(), len(buf))
            if dst.device.type != "cpu":
                dst.copy_(buf)
        return out.view(shape)


def _restore(name, value, shape, cfg):
    """Invert Qwen4ExpTextModel.modify_tensors and its Qwen3Next base class."""
    if name.startswith("linear_attn."):
        nk = cfg["linear_num_key_heads"]
        nv = cfg["linear_num_value_heads"]
        dv = cfg["linear_value_head_dim"]

        def grouped(x, axis=0, width=dv):
            tiled = x.unflatten(axis, (nv // nk, nk, width))
            return tiled.transpose(axis, axis + 1).reshape(x.shape)

        if name in ("linear_attn.in_proj_qkv.weight", "linear_attn.conv1d.weight"):
            qk = 2 * cfg["linear_key_head_dim"] * nk
            value = torch.cat((value[:qk], grouped(value[qk:])))
        elif name == "linear_attn.in_proj_z.weight":
            value = grouped(value)
        elif name == "linear_attn.out_proj.weight":
            value = grouped(value, axis=1)
        elif name in (
            "linear_attn.in_proj_a.weight",
            "linear_attn.in_proj_b.weight",
            "linear_attn.dt_bias",
            "linear_attn.A_log",
        ):
            value = grouped(value, width=1)
            if name == "linear_attn.A_log":
                if not torch.all(value < 0):
                    raise ValueError("Expected negative GGUF SSM decay")
                value = (-value).log()
    elif name.endswith("norm.weight") or name.startswith("ple.norm_"):
        # Qwen RMSNorm uses 1+weight except the gated linear-attention norm.
        value = value - 1
    if tuple(v for v in value.shape if v != 1) != tuple(v for v in shape if v != 1):
        raise ValueError(f"Unexpected GGUF dimensions for {name}: {value.shape} vs {shape}")
    return value.reshape(shape).contiguous()


def table_encoding(env):
    """Determine which lookup kernel represents the verified native bindings."""
    if "RQ4_HOT_FILE" in env or "RQ4_SPARSE_PLE" in env:
        raise ValueError("Hot and sparse hybrids require the native bridge")
    if env.get("RQ4_DENSE17") == "trellis10":
        return "trellis10"
    if "RQ4_DENSE17" not in env and {"RQ4_NGRAM_DIR", "RQ4_NGRAM_SHA256"} <= env.keys():
        return mixed.FORMAT
    raise ValueError("Unsupported streamed n-gram encoding")


def _lookup(folder, ids, encoding="trellis10"):
    """Gather only requested PLE rows, one verified shard at a time on CPU."""
    table = json.loads((folder / hybrid.MANIFEST).read_bytes())
    if encoding == mixed.FORMAT:
        config = table["config"]
        bits = config["layout"]["bits"]
        if config["layout"] != mixed._layout(bits):
            raise ValueError("Unexpected mixed PLE layout")
        books = {
            int(b): torch.tensor(book, dtype=torch.float32)
            for b, book in config["centroids"].items()
        }
    elif encoding != "trellis10":
        raise ValueError("Unsupported streamed n-gram encoding")
    if len(table["parts"]) != dense.PARTS:
        raise ValueError("Missing PLE shard")
    if ids.dtype != torch.long or ids.ndim != 1:
        raise ValueError("Expected a vector of int64 PLE addresses")
    index = ids.numpy()
    if (
        not len(index)
        or index[0] < 0
        or index[-1] >= dense.ROWS * dense.PARTS
        or np.any(index[1:] <= index[:-1])
    ):
        raise ValueError("Expected sorted distinct PLE addresses")
    offsets = np.searchsorted(index, np.arange(dense.PARTS + 1) * dense.ROWS)
    out = np.empty((len(index), 128), dtype=np.float32)
    for i, part in enumerate(table["parts"]):
        sl = slice(offsets[i], offsets[i + 1])
        if sl.start != sl.stop:
            path = folder / f"{i:03d}-{part['sha256']}.safetensors"
            local = index[sl] - i * dense.ROWS
            if encoding == mixed.FORMAT:
                # The native NGram::row rounds the inverse-rotated value to BF16
                # before exposing FP32. Use the same loader, including its sign
                # vector and the manifest's centroids, even for a single row.
                raw, signs = mixed._mapped(path, bits[i])
                packed = raw.index_select(0, torch.from_numpy(local))
                out[sl] = mixed._decode(packed, bits[i], signs, books.get(bits[i])).float().numpy()
            else:
                shard = load_file(path)
                out[sl] = trellis.decode(shard["rows"][local], shard["bias"], shard["book"])
    return torch.from_numpy(out)


def output_logits(z, head, mode=None):
    """Apply the GGUF output bias or the confidence-v1 postprocessing graph."""
    if mode is None:
        if head is None:
            return z
        if head.shape != (z.shape[-1],):
            raise ValueError("Invalid GGUF output bias")
        return z + head
    if mode != _CONFIDENCE or head is None or head.shape != (8, z.shape[-1]):
        raise ValueError("Invalid confidence head")
    h = head
    p = torch.softmax(z + h[0], dim=-1)
    logp = p.clamp(math.exp(-10), 1).log()
    return (
        z * h[1]
        + h[2]
        + logp * h[3]
        + p * h[4]
        + p.square().sum(-1, keepdim=True) * h[5]
        + (p * h[6]).sum(-1, keepdim=True) * h[7]
    )


class HybridSource(Source):
    """Use Source.inputs and the teacher layer factory without reading BF16 weights."""

    def __init__(self, cache, model, digest, ggml, rows):
        plan = cache / "sources.json"
        self.digest = sha(plan)
        if self.digest != _REF.speed.SOURCE:
            raise ValueError("Expected pinned Qwen4 source metadata")
        self.metadata = json.loads(plan.read_bytes())
        self.layers, self.config = self.metadata["layers"], self.metadata["config"]
        self.inventory = self.metadata["inventory"]
        self.records = [dict(row, split="test") for row in rows]
        env = hybrid.verify(model, digest)
        self.encoding = table_encoding(env)
        self.reader = reader = bb._reader(model / hybrid.GGUF)
        import gguf

        self.mapping = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN4EXP, self.layers)
        self.tensors = {t.name: t for t in reader.tensors}
        self.decode = Decoder(ggml)
        field = reader.fields.get("rotquant.qwen4.output")
        self.mode = None if field is None else field.contents()
        head = self.tensors.get("output.bias")
        if (self.mode == _CONFIDENCE) != ("RQ4_CONFIDENCE" in env):
            raise ValueError("Output calibration does not match the sealed profile")
        if self.mode not in (None, _CONFIDENCE) or (self.mode and head is None):
            raise ValueError("Unknown or missing GGUF output calibration")
        if head is not None:
            shape = (self.config["vocab_size"],) + ((8,) if self.mode else ())
            if head.tensor_type.name != "F32" or tuple(head.shape) != shape:
                raise ValueError("Invalid GGUF output calibration tensor")
        self.buffers = {
            "ple.ple_embedding." + name: torch.tensor(
                reader.fields["qwen4exp.ple." + field].contents(), dtype=torch.long
            )
            for name, field in (
                ("layer_multipliers", "layer_multipliers"),
                ("ngram_heads_offsets", "head_offsets"),
                ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
            )
        }
        docs = [r["ids"] for r in rows]
        ids = torch.tensor(docs, dtype=torch.long).unique(sorted=True)
        ple = prep.ple_rows(self.config, 1, self.buffers, docs)
        self.rows = {
            "ids": ids,
            "embeddings": self.decode(self.tensors["token_embd.weight"], ids.numpy()),
            "ple_row_ids": ple,
            "ple_row_weights": _lookup(model / "ngram", ple, self.encoding),
        }

    def _weight(self, key, name):
        # Follow the pinned converter's HF -> GGUF map, including dt_bias renaming.
        src = "model." + key.removeprefix(TEXT).replace(".dt_bias", ".dt_proj.bias")
        mapped = self.mapping.get_name(src, try_suffixes=(".weight", ".bias"))
        if mapped is None:
            raise ValueError(f"Missing GGUF mapping for {src}")
        return _restore(
            name, self.decode(self.tensors[mapped]), self.inventory[key]["shape"], self.config
        )

    def block(self, index, *, device):
        """Decode a single block for either the CUDA or batched CPU evaluator."""
        prefix, gg = f"{prep.PREFIX}{index}.", f"blk.{index}."
        state, mlp = {}, {}
        for key, spec in self.inventory.items():
            if not key.startswith(prefix):
                continue
            name = key.removeprefix(prefix)
            if name.startswith(("ple.ple_embedding.", "mlp.experts.")):
                continue
            if name == "self_attn.indexer.index_qk_proj.weight":
                value = torch.cat(
                    [self.decode(self.tensors[gg + f"indexer.{q}_proj.weight"]) for q in ("q", "k")]
                )
                state[name] = _restore(name, value, spec["shape"], self.config)
            elif name.startswith("mlp."):
                mlp[name[4:]] = self._weight(key, name)
            else:
                state[name] = self._weight(key, name)
        if index + 1 in self.config["ple_layer_ids"]:
            state.update(self.buffers)
            for key in ("ple_row_ids", "ple_row_weights"):
                state[key] = self.rows[key]

        def experts(role):
            return self.decode(self.tensors[gg + f"ffn_{role}_exps.weight"], device=device)

        mlp["experts.gate_up_proj"] = torch.cat([experts("gate"), experts("up")], dim=1)
        mlp["experts.down_proj"] = experts("down")
        for role in ("experts.gate_up_proj", "experts.down_proj"):
            if tuple(mlp[role].shape) != tuple(self.inventory[prefix + "mlp." + role]["shape"]):
                raise ValueError(f"Unexpected shape for {role}")
        return state, mlp

    def load(self, index):
        state, mlp = self.block(index, device="cuda")
        return make_layer(self.config, index, state), mlp

    def final(self, *, device="cuda"):
        state = {HEAD: self.decode(self.tensors["output.weight"], device=device)}
        for key in self.inventory:
            if key.startswith(TEXT + "hyper_connection_mixer."):
                name = key.removeprefix(TEXT)
                state[name] = self._weight(key, name).to(device)
        head = self.tensors.get("output.bias")
        return state, None if head is None else self.decode(head, device=device)


def losses(source, hidden, docs, correction=None, *, observe=None):
    state, head = source.final()
    all_losses = []
    for h, doc in zip(hidden, docs, strict=True):
        z = _REF.teacher.finish(source.config, state, h)
        logits = output_logits(z, head, source.mode)
        if correction is not None:
            logits = correction(logits)
        all_losses.append(F.cross_entropy(logits[:-1], doc[1:], reduction="none").cpu())
        if observe is not None:
            observe(logits[:-1])
        del logits, z
    return torch.stack(all_losses)


def _engine(dataset):
    if dataset == "original":
        return teacher
    if dataset == "blind":
        from scripts import qwen4_recovery_blind as protocol
    elif dataset == "extra":
        from scripts import qwen4_recovery_extra as protocol
    else:
        raise ValueError("Unknown Qwen4 dataset")
    return protocol._runtime("teacher")


def _selection(path, pin, data, digest, body_digest, size):
    """Pin the model selected by native dev. The Torch replay has its own runtime."""
    if path is None or pin is None:
        raise ValueError("Final scoring requires the native selection and its SHA-256")
    raw = path.read_bytes()
    if hybrid._sha(raw) != pin:
        raise ValueError("Wrong native selection checksum")
    lock = json.loads(raw)
    identity = lock["identity"]
    if (
        identity["role"] != "candidate"
        or identity["kind"] != "hybrid"
        or identity["manifest_sha256"] != digest
        or identity["body_sha256"] != body_digest
        or identity["artifact_bytes"] != size
        or identity["tokenizer_sha256"] != stock.TOKENIZER
        or identity["token_map_sha256"] != stock.VOCAB_MAP
        or type(lock["limit_bytes"]) is not int
        or not 0 < size <= lock["limit_bytes"] <= dense.LIMIT
        or lock["strict_limit_percent"] != 2.0
        or lock["records_sha256"] != data.RECORDS["final"]
        or lock["documents"] != data.DOCUMENTS["final"]
    ):
        raise ValueError("Wrong frozen checkpoint or final split")
    return bb._valid(lock["development_receipt"])


@torch.inference_mode()
def score(
    cache,
    model,
    digest,
    ggml,
    records,
    split,
    output,
    dataset="original",
    selection=None,
    selection_sha256=None,
):
    engine = _engine(dataset)
    splits = ("dev", "final") if split == "both" else (split,)
    raw = (model / hybrid.MANIFEST).read_bytes()
    if hybrid._sha(raw) != digest:
        raise ValueError("Wrong checkpoint digest")
    body_digest = json.loads(raw)["backbone"]["sha256"]
    size = sum(f.stat().st_size for f in model.rglob("*") if f.is_file())
    development = None
    if "final" in splits:
        development = _selection(
            selection, selection_sha256, engine.data, digest, body_digest, size
        )
    elif selection is not None or selection_sha256 is not None:
        raise ValueError("Use the selection only with --split both or final")
    sets = {s: engine.data.load(records / s / "records.json", s) for s in splits}
    rows = [row for s in splits for row in sets[s]]
    if len({tuple(r["ids"]) for r in rows}) != len(rows):
        raise ValueError("Overlapping evaluation windows")
    output.mkdir(parents=True)
    t = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    source = HybridSource(cache, model, digest, ggml, rows)
    docs, hidden = source.inputs("test")
    ids = _REF._inputs(rows)
    if not torch.equal(ids, torch.stack(docs).cpu()):
        raise ValueError("Hybrid input mismatch")
    for i in range(source.layers):
        hidden = _REF._advance(source, i, docs, hidden)
        print("layer", i + 1, "seconds", round(time.monotonic() - t, 1), flush=True)
    nll = losses(source, hidden, docs)
    details = {
        "role": "candidate",
        "kind": "hybrid-teacher",
        "manifest_sha256": digest,
        "source_sha256": source.digest,
        "artifact_bytes": size,
        "body_sha256": body_digest,
        "native_selection_sha256": selection_sha256,
        "native_development_receipt": development,
        "ggml_sha256": sha(ggml),
        "output_mode": source.mode or ("bias" if "output.bias" in source.tensors else "base"),
        "arithmetic": "GGUF weights decoded to FP32, streamed Torch teacher forward",
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "elapsed_seconds": time.monotonic() - t,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    receipts = {}
    start = 0
    for s in splits:
        dest = output
        if split == "both":
            dest = output / s
            dest.mkdir()
        block = slice(start, start + len(sets[s]))
        receipts[s] = engine.save_scores(dest, s, ids[block], nll[block], details)
        start = block.stop
    return receipts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "model", "ggml", "records", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--dataset", choices=("original", "blind", "extra"), default="original")
    parser.add_argument("--split", choices=("train", "dev", "final", "both"), required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    score(**vars(parser.parse_args()))
