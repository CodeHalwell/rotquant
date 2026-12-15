"""Safe, reloadable checkpoints for models patched with :class:`QuantLinear`.

The ordinary module state (embeddings, norms, unquantized projections, biases,
rotations, and optional adapters) is stored separately from packed quantizer
state.  The latter lives in dataclasses rather than registered buffers, so a
plain ``state_dict`` is incomplete.  A small JSON manifest describes how to
rebuild each ``QuantLinear`` before the ordinary state is loaded.

No pickle is used.  The artifact consists of Transformers configuration files,
``rotquant_model.safetensors``, ``rotquant_packed.safetensors``, and
``rotquant_config.json``.  Cached fallback weights are deliberately excluded.

``code_encoding="rans-rows-v1"`` optionally stores primary scalar code streams
entropy coded (format v4, see ``docs/packed_format_v2.md``). Loading decodes
them back to the identical fixed-rate :class:`PackedTensor`.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ._internal import get_parent
from .adapters import ModelAdapter, get_model_adapter, resolve_model_adapter
from .codebooks import ScalarCodebook, VectorCodebook
from .format import (
    CODE_ENCODINGS,
    CURRENT_PACKING,
    ENTROPY_CODED_FORMAT_VERSION,
    FORMAT_NAME,
    FORMAT_VERSION,
    RANS_ROWS_V1,
    packed_word_count,
    validate_checkpoint_manifest,
)
from .linear import QuantLinear
from .lossless import (
    RANS_PROBABILITY_BITS,
    RANS_RENORMALIZATION_BITS,
    RANS_STATE_BITS,
    RANS_STATE_LOWER_BOUND,
    RansRows,
    compress_codes,
    decompress_codes,
)
from .pack import PackedTensor
from .quantize import QuantizedWeight
from .rotate import (
    ButterflyRotation,
    DenseOrthogonal,
    Identity,
    LearnedRotation,
    RandomizedHadamard,
    Rotation,
    install_activation_cache_scope,
)

MANIFEST_NAME = "rotquant_config.json"
MODEL_STATE_NAME = "rotquant_model.safetensors"
PACKED_STATE_NAME = "rotquant_packed.safetensors"


def _require_safetensors():
    try:
        from safetensors import safe_open
        from safetensors.torch import load_model, save_file, save_model
    except ImportError as exc:  # pragma: no cover - exercised without eval extra
        raise RuntimeError(
            "packed checkpoint support requires safetensors; install "
            "rotquant[eval] or safetensors"
        ) from exc
    return safe_open, load_model, save_file, save_model


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _resolve_dtype(value: str | torch.dtype | None) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    name = value or "float16"
    if name.startswith("torch."):
        name = name.removeprefix("torch.")
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise TypeError(f"unknown torch dtype: {value!r}")
    return dtype


def _rotation_spec(rotation: Rotation) -> dict[str, Any]:
    spec: dict[str, Any] = {"dim": rotation.dim}
    if isinstance(rotation, Identity):
        spec["kind"] = "identity"
    elif isinstance(rotation, RandomizedHadamard):
        spec.update(kind="fwht", block=rotation.block)
    elif isinstance(rotation, ButterflyRotation):
        spec.update(
            kind="butterfly",
            block=rotation.block,
            storage_dtype=_dtype_name(rotation.theta.dtype),
        )
    elif isinstance(rotation, DenseOrthogonal):
        spec.update(kind="dense", storage_dtype=_dtype_name(rotation.R.dtype))
    elif isinstance(rotation, LearnedRotation):
        spec.update(kind="learned", storage_dtype=_dtype_name(rotation.theta.dtype))
    else:
        raise TypeError(
            f"unsupported activation rotation in checkpoint: {type(rotation).__name__}"
        )
    return spec


def _build_rotation(spec: dict[str, Any]) -> Rotation:
    kind = spec["kind"]
    dim = int(spec["dim"])
    if kind == "identity":
        return Identity(dim)
    if kind == "fwht":
        return RandomizedHadamard(dim, block=int(spec["block"]), seed=0)
    if kind == "butterfly":
        return ButterflyRotation(
            dim,
            block=int(spec["block"]),
            seed=0,
            dtype=_resolve_dtype(spec.get("storage_dtype", "float32")),
        )
    if kind == "dense":
        return DenseOrthogonal(dim, seed=0, dtype=_resolve_dtype(spec.get("storage_dtype", "float32")))
    if kind == "learned":
        rotation = LearnedRotation(dim, seed=0)
        rotation.theta.data = rotation.theta.detach().to(_resolve_dtype(spec.get("storage_dtype", "float32")))
        return rotation
    raise ValueError(f"unsupported checkpoint rotation kind: {kind!r}")


def _packed_spec(
    tensors: dict[str, torch.Tensor],
    key: str,
    packed: PackedTensor | None,
) -> dict[str, Any] | None:
    if packed is None:
        return None
    tensors[key] = packed.data.detach().to("cpu").contiguous()
    return {
        "tensor": key,
        "shape": list(packed.shape),
        "bits": packed.bits,
        "numel": packed.numel,
    }


_RANS_FIELDS = ("frequencies", "row_words", "words")
_RANS_TENSOR_DTYPES = {
    "frequencies": torch.int32,
    "row_words": torch.int32,
    "words": torch.int16,  # bit pattern of the coder's uint16 words
}


def _require_rans_coder() -> None:
    """Refuse to read or write ``rans-rows-v1`` with a coder that drifted from it."""
    coder = (RANS_PROBABILITY_BITS, RANS_STATE_BITS, RANS_STATE_LOWER_BOUND,
             RANS_RENORMALIZATION_BITS)
    contract = (RANS_ROWS_V1.probability_bits, RANS_ROWS_V1.state_bits,
                RANS_ROWS_V1.state_lower_bound, RANS_ROWS_V1.renormalization_bits)
    if coder != contract:
        raise RuntimeError(
            "rotquant.lossless no longer implements rans-rows-v1; a changed coder "
            "needs a new encoding name"
        )


def _words_sha256(data: torch.Tensor) -> str:
    """SHA-256 of a fixed-rate word buffer as little-endian int32 bytes."""
    words = data.detach().to("cpu").contiguous().numpy()
    return hashlib.sha256(words.astype("<i4", copy=False).tobytes()).hexdigest()


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _rans_ineligibility(qweight: QuantizedWeight) -> str | None:
    """Why a primary code stream stays fixed-rate, or ``None`` if it may be coded."""
    if isinstance(qweight.codebook, VectorCodebook):
        return "vector_codebook"
    if qweight.packed.bits > RANS_ROWS_V1.max_code_bits:
        return "code_bits_above_limit"
    if qweight.packed.numel != qweight.out_features * qweight.in_features:
        return "unexpected_code_layout"
    return None


def _decode_rans_stream(
    spec: dict[str, Any],
    frequencies: torch.Tensor,
    row_words: torch.Tensor,
    words: torch.Tensor,
) -> PackedTensor:
    """Decode one stored rANS stream and prove it is the recorded fixed-rate stream."""
    bits, rows, columns = int(spec["bits"]), int(spec["rows"]), int(spec["columns"])
    for name, tensor in zip(_RANS_FIELDS, (frequencies, row_words, words)):
        expected = _RANS_TENSOR_DTYPES[name]
        if tensor.dtype != expected or tensor.ndim != 1:
            raise ValueError(f"rANS {name} must be a one-dimensional {expected} tensor")
    if frequencies.numel() != 1 << bits:
        raise ValueError("rANS frequency table must hold one entry per code value")
    if row_words.numel() != rows:
        raise ValueError("rANS stream must hold one word count per output row")
    if words.numel() != int(spec["word_count"]):
        raise ValueError("rANS word stream is truncated or padded")
    if bool((row_words < 2).any()):
        raise ValueError("rANS row word counts must cover the two state words")
    coded = RansRows(
        frequencies.numpy().astype(np.int64),
        row_words.numpy().astype(np.uint32),
        words.numpy().view(np.uint16),
        (rows, columns),
    )
    # Raises on a bad table, a short row, trailing words or a wrong final state.
    packed = decompress_codes(coded, bits, tuple(int(dim) for dim in spec["shape"]))
    if (packed.numel != int(spec["numel"])
            or packed.data.numel() != packed_word_count(packed.numel, bits)):
        raise ValueError("decoded codes do not match the declared packed size")
    if _words_sha256(packed.data) != spec["decoded_sha256"]:
        raise ValueError("decoded code stream does not match its recorded SHA-256")
    return packed


def _rans_packed_spec(
    tensors: dict[str, torch.Tensor],
    key: str,
    qweight: QuantizedWeight,
) -> tuple[dict[str, Any], int] | None:
    """Store a primary code stream as one rANS stream per output row.

    Returns the manifest entry and the stored bytes, or ``None`` when the coded
    form (table, row lengths and words) is not smaller than the fixed-rate
    words; the caller then keeps the fixed-rate stream.
    """
    packed = qweight.packed
    rows, columns = qweight.out_features, qweight.in_features
    coded = compress_codes(packed, rows=rows)
    if coded.shape != (rows, columns) or int(coded.row_words.max()) >= 1 << 31:
        raise ValueError(f"cannot split {key} into {rows} rANS rows")
    stored = {
        "frequencies": torch.from_numpy(coded.frequencies.astype(np.int32)),
        "row_words": torch.from_numpy(coded.row_words.astype(np.int32)),
        "words": torch.from_numpy(coded.words.view(np.int16)),
    }
    stored_bytes = sum(_tensor_bytes(tensor) for tensor in stored.values())
    if stored_bytes >= _tensor_bytes(packed.data):
        return None
    spec = {
        "encoding": RANS_ROWS_V1.name,
        "shape": list(packed.shape),
        "bits": packed.bits,
        "numel": packed.numel,
        "rows": rows,
        "columns": columns,
        **{field: f"{key}.rans_{field}" for field in _RANS_FIELDS},
        "word_count": int(stored["words"].numel()),
        "decoded_sha256": _words_sha256(packed.data),
    }
    # Decode exactly as the loader will before anything is written, so a stream
    # that does not reproduce the deployed words can never be published.
    restored = _decode_rans_stream(spec, **stored)
    if not torch.equal(restored.data, packed.data.detach().to("cpu")):
        raise RuntimeError(f"rANS round trip of {key} is not bit exact")
    for field in _RANS_FIELDS:
        tensors[spec[field]] = stored[field]
    return spec, stored_bytes


def _tensor_spec(
    tensors: dict[str, torch.Tensor],
    key: str,
    tensor: torch.Tensor | None,
    *,
    clone: bool = False,
) -> str | None:
    if tensor is None:
        return None
    value = tensor.detach().to("cpu").contiguous()
    # Codebooks may be shared by every layer. Safetensors forbids shared
    # storage, and these vectors are tiny, so give each entry independent data.
    tensors[key] = value.clone() if clone else value
    return key


def _primary_code_spec(
    tensors: dict[str, torch.Tensor],
    key: str,
    qweight: QuantizedWeight,
    code_streams: dict[str, Any] | None,
) -> dict[str, Any]:
    """Store the primary code stream, entropy coded when requested and smaller.

    ``code_streams`` is ``None`` for the default fixed-rate format; otherwise it
    accumulates what was coded and the exact bytes stored for these streams.
    """
    if code_streams is None:
        return _packed_spec(tensors, key, qweight.packed)
    fixed_bytes = _tensor_bytes(qweight.packed.data)
    code_streams["streams"] += 1
    code_streams["fixed_rate_bytes"] += fixed_bytes
    reason = _rans_ineligibility(qweight)
    encoded = _rans_packed_spec(tensors, key, qweight) if reason is None else None
    if encoded is not None:
        spec, stored_bytes = encoded
        code_streams["encoded_streams"] += 1
        code_streams["stored_bytes"] += stored_bytes
        return spec
    reason = reason or "no_saving"
    code_streams["not_encoded"][reason] = code_streams["not_encoded"].get(reason, 0) + 1
    code_streams["stored_bytes"] += fixed_bytes
    return _packed_spec(tensors, key, qweight.packed)


def _quantized_weight_spec(
    index: int,
    qweight: QuantizedWeight,
    tensors: dict[str, torch.Tensor],
    codebook_keys: dict[int, str] | None = None,
    code_streams: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prefix = f"layer_{index:05d}"
    primary_codebook_key = None
    if codebook_keys is not None:
        primary_codebook_key = codebook_keys.get(id(qweight.codebook))
    if primary_codebook_key is None:
        primary_codebook_key = _tensor_spec(
            tensors,
            f"{prefix}.codebook",
            qweight.codebook.centroids,
            clone=True,
        )
        if codebook_keys is not None:
            codebook_keys[id(qweight.codebook)] = primary_codebook_key
    residual_codebook = None
    if qweight.residual_codebook is not None:
        residual_codebook = {
            "name": qweight.residual_codebook.name,
            "centroids": _tensor_spec(
                tensors,
                f"{prefix}.residual_codebook",
                qweight.residual_codebook.centroids,
                clone=True,
            ),
        }
    return {
        "packed": _primary_code_spec(tensors, f"{prefix}.packed", qweight, code_streams),
        "scales": _tensor_spec(tensors, f"{prefix}.scales", qweight.scales),
        "scale_offsets": _tensor_spec(
            tensors, f"{prefix}.scale_offsets", qweight.scale_offsets),
        "scale_steps": _tensor_spec(
            tensors, f"{prefix}.scale_steps", qweight.scale_steps),
        "codebook": {
            "kind": (
                "vector" if isinstance(qweight.codebook, VectorCodebook)
                else "scalar"
            ),
            "name": qweight.codebook.name,
            "centroids": primary_codebook_key,
            "dimension": (
                qweight.codebook.dim
                if isinstance(qweight.codebook, VectorCodebook)
                else 1
            ),
        },
        "group_size": qweight.group_size,
        "out_features": qweight.out_features,
        "in_features": qweight.in_features,
        "residual_packed": _packed_spec(
            tensors, f"{prefix}.residual_packed", qweight.residual_packed
        ),
        "residual_scales": _tensor_spec(
            tensors, f"{prefix}.residual_scales", qweight.residual_scales
        ),
        "residual_scale_offsets": _tensor_spec(
            tensors,
            f"{prefix}.residual_scale_offsets",
            qweight.residual_scale_offsets,
        ),
        "residual_scale_steps": _tensor_spec(
            tensors,
            f"{prefix}.residual_scale_steps",
            qweight.residual_scale_steps,
        ),
        "residual_codebook": residual_codebook,
        "sketch": _packed_spec(tensors, f"{prefix}.sketch", qweight.sketch),
        "sketch_row_norms": _tensor_spec(
            tensors, f"{prefix}.sketch_row_norms", qweight.sketch_row_norms
        ),
        "sketch_k": qweight.sketch_k,
        "sketch_seed": qweight.sketch_seed,
        "scale_group_size": qweight.scale_group_size,
        "scale_bits_main": qweight.scale_bits_main,
        "scale_bits_residual": qweight.scale_bits_residual,
        "scale_quant_group_size": qweight.scale_quant_group_size,
    }


def _read_packed(
    handle,
    spec: dict[str, Any] | None,
    *,
    primary: bool = False,
) -> PackedTensor | None:
    if spec is None:
        return None
    encoding = spec.get("encoding")
    if encoding is not None:
        # Only the primary stream of a backbone module may be entropy coded;
        # anything else is a producer this loader does not understand.
        if not primary or encoding not in CODE_ENCODINGS:
            raise ValueError(
                f"unsupported code encoding {encoding!r} for this stream; this "
                f"loader decodes {tuple(CODE_ENCODINGS)} primary streams only"
            )
        _require_rans_coder()
        try:
            return _decode_rans_stream(
                spec, **{field: handle.get_tensor(spec[field]) for field in _RANS_FIELDS}
            )
        except ValueError as exc:
            raise ValueError(f"corrupt entropy-coded stream {spec['words']}: {exc}") from exc
    return PackedTensor(
        data=handle.get_tensor(spec["tensor"]),
        shape=tuple(spec["shape"]),
        bits=int(spec["bits"]),
        numel=int(spec["numel"]),
    )


def _read_tensor(handle, key: str | None) -> torch.Tensor | None:
    return None if key is None else handle.get_tensor(key)


def _read_codebook(
    handle, spec: dict[str, Any] | None,
    cache: dict[tuple[str, str], ScalarCodebook | VectorCodebook] | None = None,
) -> ScalarCodebook | VectorCodebook | None:
    if spec is None:
        return None
    cache_key = (spec.get("kind", "scalar"), spec["centroids"])
    if cache is not None and cache_key in cache:
        return cache[cache_key]
    centroids = handle.get_tensor(spec["centroids"])
    if spec.get("kind", "scalar") == "vector":
        codebook = VectorCodebook(
            centroids, name=spec.get("name", "vector"))
    else:
        codebook = ScalarCodebook(centroids, name=spec.get("name", "scalar"))
    if cache is not None:
        cache[cache_key] = codebook
    return codebook


def _read_quantized_weight(
    handle,
    spec: dict[str, Any],
    codebook_cache: dict[tuple[str, str], ScalarCodebook | VectorCodebook] | None = None,
    *,
    entropy_coded: bool = True,
) -> QuantizedWeight:
    """Rebuild a weight; ``entropy_coded=False`` demands a fixed-rate primary stream."""
    packed = _read_packed(handle, spec["packed"], primary=entropy_coded)
    codebook = _read_codebook(handle, spec["codebook"], codebook_cache)
    if packed is None or codebook is None:
        raise ValueError("primary packed tensor and codebook are required")
    return QuantizedWeight(
        packed=packed,
        scales=_read_tensor(handle, spec.get("scales")),
        codebook=codebook,
        group_size=int(spec["group_size"]),
        out_features=int(spec["out_features"]),
        in_features=int(spec["in_features"]),
        residual_packed=_read_packed(handle, spec.get("residual_packed")),
        residual_scales=_read_tensor(handle, spec.get("residual_scales")),
        scale_offsets=_read_tensor(handle, spec.get("scale_offsets")),
        scale_steps=_read_tensor(handle, spec.get("scale_steps")),
        residual_scale_offsets=_read_tensor(
            handle, spec.get("residual_scale_offsets")),
        residual_scale_steps=_read_tensor(
            handle, spec.get("residual_scale_steps")),
        residual_codebook=_read_codebook(
            handle, spec.get("residual_codebook"), codebook_cache),
        sketch=_read_packed(handle, spec.get("sketch")),
        sketch_row_norms=_read_tensor(handle, spec.get("sketch_row_norms")),
        sketch_k=int(spec.get("sketch_k", 0)),
        sketch_seed=int(spec.get("sketch_seed", 0)),
        scale_group_size=spec.get("scale_group_size"),
        scale_bits_main=float(spec.get("scale_bits_main", 16.0)),
        scale_bits_residual=float(spec.get("scale_bits_residual", 16.0)),
        scale_quant_group_size=int(spec.get("scale_quant_group_size", 256)),
    )


def _first_float_dtype(model: nn.Module) -> torch.dtype:
    for tensor in model.state_dict().values():
        if tensor.is_floating_point():
            return tensor.dtype
    return torch.float32


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _previous_checkpoint(path: Path) -> Path:
    return path.with_name(f".{path.name}.rotquant-previous")


def resolve_checkpoint_directory(path: str | Path) -> Path:
    """Recover the last complete directory if a process died between renames."""
    path = Path(path)
    previous = _previous_checkpoint(path)
    if not path.exists() and (previous / MANIFEST_NAME).is_file():
        return previous
    return path


def verify_checkpoint(checkpoint_dir: str | Path, *, require_integrity: bool = True,
                      expected_manifest_sha256: str | None = None) -> dict[str, Any]:
    """Validate generation integrity without loading tensors or trusting pickle."""
    checkpoint = resolve_checkpoint_directory(checkpoint_dir)
    manifest = checkpoint_manifest(checkpoint)
    if expected_manifest_sha256 is not None and _sha256(
        checkpoint / MANIFEST_NAME
    ) != expected_manifest_sha256:
        raise ValueError("checkpoint manifest does not match the recorded trial")
    files = manifest.get("files_sha256")
    if not files:
        if require_integrity:
            raise ValueError("legacy checkpoint lacks generation integrity hashes")
        for name in (manifest["model_state"], manifest["packed_state"], "config.json"):
            if not (checkpoint / name).is_file():
                raise ValueError(f"checkpoint is missing {name}")
        return manifest
    if not isinstance(files, dict) or not {
        manifest["model_state"], manifest["packed_state"], "config.json"
    } <= files.keys():
        raise ValueError("checkpoint integrity table is incomplete")
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("invalid checkpoint integrity path")
        path = checkpoint / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"checkpoint integrity mismatch: {name}")
    return manifest


def save_packed_checkpoint(model: nn.Module, output_dir: str | Path, *,
                           overwrite: bool = False, code_encoding: str | None = None,
                           **kwargs) -> dict[str, Any]:
    """Stage a complete generation before replacing the previous checkpoint.

    The old directory is never modified in place. A process interruption in the
    two-rename publication window leaves it at a known recovery location. Hashes
    and the manifest digest bind resume decisions to the exact exported trial.
    Concurrent writers to the same destination are not supported.

    ``code_encoding=None`` (default) writes fixed-rate code words exactly as
    before. ``"rans-rows-v1"`` stores each primary scalar code stream of a
    ``QuantLinear`` as one rANS stream per output row when that is smaller,
    and marks the artifact format v4 if any stream was coded. It shrinks the
    file only: loading restores bit-identical fixed-rate codes. The result's
    ``code_streams`` entry reports the exact stored bytes.
    """
    output = Path(output_dir).absolute()
    if output.is_symlink():
        raise ValueError("checkpoint destination must not be a symlink")
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(f"checkpoint directory is not empty: {output}")
        # Replacing a directory must never erase unrelated user files. Only
        # an integrity-recorded artifact may be transactionally overwritten.
        try:
            old_manifest = verify_checkpoint(output)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(
                "overwrite requires an intact, integrity-recorded checkpoint; "
                "use a new path for legacy or incomplete artifacts"
            ) from exc
        recorded = {Path(name) for name in old_manifest["files_sha256"]} | {Path(MANIFEST_NAME)}
        allowed_dirs = {parent for name in recorded for parent in name.parents}
        unrelated = [path for path in output.rglob("*")
                     if path.relative_to(output) not in recorded
                     and not (path.is_dir() and path.relative_to(output) in allowed_dirs)]
        if unrelated:
            raise ValueError("checkpoint contains unrecorded user files; choose a new export path")
    previous = _previous_checkpoint(output)
    if previous.exists():
        # Do not overwrite a recovery copy from an interrupted earlier export.
        raise FileExistsError(
            f"checkpoint recovery copy exists at {previous}; verify it and "
            "choose a new export path (load_packed_model can read it directly)"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    moved_previous = False
    published = False
    try:
        result = _write_packed_checkpoint(
            model, staging, code_encoding=code_encoding, **kwargs)
        if output.exists():
            os.replace(output, previous)
            moved_previous = True
        try:
            os.replace(staging, output)
            published = True
        except BaseException:
            if moved_previous:
                os.replace(previous, output)
                moved_previous = False
            raise
        result["path"] = str(output)
        return result
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        if published and moved_previous:
            shutil.rmtree(previous)


def _write_packed_checkpoint(
    model: nn.Module,
    output_dir: str | Path,
    *,
    base_model: str | None = None,
    base_model_revision: str | None = None,
    model_loader: str = "auto",
    tokenizer=None,
    processor=None,
    deployment_metadata: dict[str, Any] | None = None,
    overwrite: bool = False,
    code_encoding: str | None = None,
) -> dict[str, Any]:
    """Save a self-contained, pickle-free packed model artifact.

    ``model`` must already contain packed projections or a ternary vocabulary. The cached
    dequantized fallback weights are ordinary Python attributes and are not
    written. Optional deployment metadata must be a plain JSON object and is
    embedded in the manifest. This helper writes only to a fresh staging directory.
    """
    if code_encoding is not None:
        if code_encoding not in CODE_ENCODINGS:
            raise ValueError(
                f"unsupported code_encoding {code_encoding!r}; use None or one of "
                f"{tuple(CODE_ENCODINGS)}"
            )
        _require_rans_coder()
    code_streams: dict[str, Any] | None = None if code_encoding is None else {
        "encoding": code_encoding,
        "scope": "primary scalar QuantLinear code streams",
        "streams": 0,
        "encoded_streams": 0,
        "fixed_rate_bytes": 0,
        "stored_bytes": 0,
        "not_encoded": {},
    }
    _, _, save_file, save_model = _require_safetensors()
    serialized_deployment = None
    if deployment_metadata is not None:
        if not isinstance(deployment_metadata, dict):
            raise TypeError("deployment_metadata must be a JSON object")
        # Reject tensors and other process-local values before writing files,
        # while detaching the artifact from a caller-owned mutable object.
        serialized_deployment = json.loads(json.dumps(deployment_metadata))
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(
            f"checkpoint directory is not empty: {output}; choose a new path "
            "or pass overwrite=True"
        )
    output.mkdir(parents=True, exist_ok=True)

    modules = []
    packed_tensors: dict[str, torch.Tensor] = {}
    rotation_ids: dict[int, str] = {}
    codebook_keys: dict[int, str] = {}
    for index, (name, module) in enumerate(
        item for item in model.named_modules() if isinstance(item[1], QuantLinear)
    ):
        if module._log_scale_multiplier is not None:
            raise ValueError(f"cannot export uncommitted scale training state: {name}")
        rotation_id = rotation_ids.setdefault(
            id(module.act_rotation), f"rotation_{len(rotation_ids):05d}")
        modules.append(
            {
                "name": name,
                "aliases": [alias for alias, child in model.named_modules(remove_duplicate=False)
                            if child is module and alias != name],
                "in_features": module.in_features,
                "out_features": module.out_features,
                "has_bias": module.bias is not None,
                "rotation": _rotation_spec(module.act_rotation),
                "rotation_id": rotation_id,
                "qweight": _quantized_weight_spec(
                    index, module.qweight, packed_tensors, codebook_keys, code_streams
                ),
                "lora_rank": module.lora_rank,
                "lora_alpha": module.lora_alpha,
                "lora_dtype": (
                    _dtype_name(module.lora_A.dtype)
                    if module.lora_A is not None
                    else None
                ),
                "activation_bits": module.activation_bits,
            }
        )
    from .trit_checkpoint import describe_trits
    trits = describe_trits(model)
    from .entropy_checkpoint import describe_entropy
    entropy = describe_entropy(model)
    if not modules and trits is None and not entropy:
        raise ValueError("model contains no QuantLinear modules to export")

    from .vocabulary import PackedEmbedding, PackedOutputHead
    vocabulary_spec = None
    embeddings = [(name, module) for name, module in model.named_modules()
                  if isinstance(module, PackedEmbedding)]
    heads = [(name, module) for name, module in model.named_modules()
             if isinstance(module, PackedOutputHead)]
    if embeddings or heads:
        from dataclasses import asdict
        if len(embeddings) != 1 or len(heads) != 1 or embeddings[0][1].owner is not heads[0][1].owner:
            raise ValueError("checkpoint requires one shared packed vocabulary owner")
        owner = embeddings[0][1].owner
        vocabulary_spec = {
            "embedding": embeddings[0][0], "head": heads[0][0],
            "config": asdict(owner.config), "shape": [owner.vocab_size, owner.hidden_size],
            "source_digest": owner.source_digest, "execution_dtype": _dtype_name(owner.execution_dtype),
            "projection_mode": owner.projection_mode,
            "chunks": [_quantized_weight_spec(len(modules) + i, chunk, packed_tensors, codebook_keys)
                       for i, chunk in enumerate(owner.chunks)],
        }
    entropy_coded = code_streams is not None and code_streams["encoded_streams"] > 0
    artifact_version = 3 if vocabulary_spec is not None else FORMAT_VERSION
    if entropy_coded or trits is not None:
        artifact_version = ENTROPY_CODED_FORMAT_VERSION
    if entropy:
        artifact_version = 5

    config = getattr(model, "config", None)
    if config is None or not hasattr(config, "save_pretrained"):
        raise TypeError(
            "packed checkpoint export requires model.config.save_pretrained"
        )
    config.save_pretrained(output)
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None and hasattr(generation_config, "save_pretrained"):
        generation_config.save_pretrained(output)
    if tokenizer is not None:
        tokenizer.save_pretrained(output)
    if processor is not None:
        processor.save_pretrained(output)

    save_model(
        model,
        str(output / MODEL_STATE_NAME),
        metadata={"format": "pt", "rotquant_format": str(artifact_version)},
    )
    save_file(
        packed_tensors,
        str(output / PACKED_STATE_NAME),
        metadata={"format": "pt", "rotquant_format": str(artifact_version)},
    )

    manifest: dict[str, Any] = {
        "format": FORMAT_NAME,
        "format_version": artifact_version,
        "packing": CURRENT_PACKING.to_manifest(),
    }
    if entropy_coded:
        manifest["code_encoding"] = CODE_ENCODINGS[code_encoding].to_manifest()
    manifest |= {
        "base_model": base_model,
        "base_model_revision": base_model_revision,
        "model_loader": model_loader,
        "torch_dtype": _dtype_name(_first_float_dtype(model)),
        "model_state": MODEL_STATE_NAME,
        "packed_state": PACKED_STATE_NAME,
        "quantized_modules": modules,
    }
    if vocabulary_spec is not None:
        manifest["tied_vocabulary"] = vocabulary_spec
    if entropy:
        manifest["entropy_modules"] = entropy
    if trits is not None:
        manifest["trits"] = trits
    adapter_name = getattr(model, "_rotquant_adapter_name", None)
    adapter = resolve_model_adapter(model, adapter_name)
    manifest["architecture"] = {
        "adapter": adapter.name,
        "model_type": adapter.model_type(model),
    }
    if serialized_deployment is not None:
        manifest["deployment"] = serialized_deployment
    manifest["generation_id"] = uuid.uuid4().hex
    manifest["files_sha256"] = {
        str(path.relative_to(output)): _sha256(path)
        for path in sorted(output.rglob("*")) if path.is_file()
    }
    validate_checkpoint_manifest(manifest)
    with (output / MANIFEST_NAME).open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())

    artifact_bytes = sum(
        path.stat().st_size for path in output.rglob("*") if path.is_file()
    )
    result = {
        "path": str(output),
        "format": FORMAT_NAME,
        "format_version": artifact_version,
        "quantized_modules": len(modules) + len(entropy) + (len(trits["modules"]) if trits else 0),
        "artifact_bytes": artifact_bytes,
        "manifest_sha256": _sha256(output / MANIFEST_NAME),
        "identity": (serialized_deployment or {}).get("experiment_identity"),
        "fallback_cache_serialized": False,
    }
    if code_streams is not None:
        code_streams["saved_bytes"] = (
            code_streams["fixed_rate_bytes"] - code_streams["stored_bytes"])
        result["code_streams"] = code_streams
    return result


def _resolve_model_class(
    config,
    model_loader: str,
    adapter: ModelAdapter | None = None,
):
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSeq2SeqLM

    if model_loader == "auto":
        model_loader = adapter.model_loader if adapter is not None else "auto"
        if model_loader == "auto":
            model_loader = (
                "multimodal_lm"
                if getattr(config, "vision_config", None) is not None
                else "causal_lm"
            )
    if model_loader == "causal_lm":
        return AutoModelForCausalLM
    if model_loader == "seq2seq_lm":
        return AutoModelForSeq2SeqLM
    if model_loader == "base_model":
        return AutoModel
    if model_loader == "multimodal_lm":
        try:
            from transformers import AutoModelForMultimodalLM
        except ImportError as exc:  # pragma: no cover - version dependent
            raise RuntimeError(
                "this checkpoint requires AutoModelForMultimodalLM; upgrade "
                "Transformers to a release that provides it"
            ) from exc
        return AutoModelForMultimodalLM
    raise ValueError(f"unsupported model_loader in checkpoint: {model_loader!r}")


def load_packed_model(
    checkpoint_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: str | torch.dtype | None = None,
    fallback: bool = False,
    trust_remote_code: bool = False,
) -> nn.Module:
    """Reconstruct a packed model as an ordinary Transformers model instance.

    The returned object supports the model's normal ``forward`` and ``generate``
    methods.  ``fallback=False`` preserves compressed persistent storage. Use
    ``rotquant.packed_inference`` for fused execution on supported GPUs.
    The portable path transiently dequantizes each weight matrix.
    ``fallback=True`` caches dequantized weights for faster quality checks and
    therefore forfeits the runtime-memory reduction.
    """
    safe_open, load_model, _, _ = _require_safetensors()
    checkpoint = resolve_checkpoint_directory(checkpoint_dir)
    manifest_path = checkpoint / MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"not a complete RotQuant checkpoint: {manifest_path}")
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    validate_checkpoint_manifest(manifest)
    verify_checkpoint(checkpoint, require_integrity=False)

    from transformers import AutoConfig

    resolved_dtype = _resolve_dtype(dtype or manifest.get("torch_dtype"))
    config = AutoConfig.from_pretrained(
        checkpoint, trust_remote_code=trust_remote_code
    )
    architecture = manifest.get("architecture") or {}
    adapter_name = architecture.get("adapter")
    adapter = get_model_adapter(adapter_name) if adapter_name else None
    model_cls = _resolve_model_class(
        config,
        manifest.get("model_loader", "auto"),
        adapter,
    )
    model = model_cls.from_config(
        config, trust_remote_code=trust_remote_code, dtype=resolved_dtype
    )
    if adapter is None:
        adapter = resolve_model_adapter(model)
    model.__dict__["_rotquant_adapter_name"] = adapter.name
    if isinstance(manifest.get("deployment"), dict) and manifest["deployment"].get("joint") is True:
        model.__dict__["_rotquant_cache_policy"] = manifest["deployment"]["kv_cache"]
    if manifest.get("trits") is not None:
        from .trit_checkpoint import restore_trits
        with safe_open(checkpoint / manifest["model_state"], framework="pt", device="cpu") as state:
            restore_trits(model, manifest["trits"], state, resolved_dtype)

    if manifest.get("entropy_modules"):
        from .entropy_checkpoint import restore_entropy
        with safe_open(checkpoint / manifest["model_state"], framework="pt", device="cpu") as state:
            restore_entropy(model, manifest["entropy_modules"], state)

    packed_path = checkpoint / manifest["packed_state"]
    with safe_open(packed_path, framework="pt", device="cpu") as packed_handle:
        rotations: dict[str, Rotation] = {}
        codebooks: dict[tuple[str, str], ScalarCodebook | VectorCodebook] = {}
        vocabulary = manifest.get("tied_vocabulary")
        if vocabulary is not None:
            from .vocabulary import PackedVocabulary, VocabularyConfig, install_packed_vocabulary
            owner = PackedVocabulary(
                [_read_quantized_weight(packed_handle, chunk, codebooks, entropy_coded=False)
                 for chunk in vocabulary["chunks"]],
                VocabularyConfig(**vocabulary["config"]), vocabulary["shape"],
                _resolve_dtype(vocabulary["execution_dtype"]), vocabulary["source_digest"],
                projection_mode=vocabulary.get("projection_mode", "rotated"),
            )
            aliases = install_packed_vocabulary(model, owner)
            if any(aliases[key] != vocabulary[key] for key in aliases):
                raise ValueError("packed vocabulary aliases differ from the model accessors")
        for module_spec in manifest["quantized_modules"]:
            name = module_spec["name"]
            parent, attr = get_parent(model, name)
            source = getattr(parent, attr)
            linear = adapter.to_linear(source)
            if not isinstance(linear, nn.Linear):
                raise TypeError(
                    f"adapter {adapter.name!r} returned "
                    f"{type(linear).__name__} from to_linear(); expected "
                    "nn.Linear"
                )
            if (
                linear.in_features != int(module_spec["in_features"])
                or linear.out_features != int(module_spec["out_features"])
            ):
                raise ValueError(f"linear shape mismatch while restoring {name}")
            qweight = _read_quantized_weight(
                packed_handle, module_spec["qweight"], codebooks
            )
            rotation_id = module_spec.get("rotation_id")
            if rotation_id is not None and rotation_id in rotations:
                rotation = rotations[rotation_id]
                rotation.enable_activation_cache(True)
                install_activation_cache_scope(parent)
            else:
                rotation = _build_rotation(module_spec["rotation"])
                if rotation_id is not None:
                    rotations[rotation_id] = rotation
            bias = (
                torch.empty(linear.out_features, dtype=resolved_dtype)
                if module_spec["has_bias"]
                else None
            )
            qlinear = QuantLinear(
                qweight,
                act_rotation=rotation,
                bias=bias,
                fallback=fallback,
                fallback_dtype=resolved_dtype,
                activation_bits=module_spec.get("activation_bits"),
            )
            rank = int(module_spec.get("lora_rank", 0))
            if rank:
                qlinear.enable_lora(rank, float(module_spec["lora_alpha"]))
                qlinear.commit_lora(
                    _resolve_dtype(module_spec.get("lora_dtype") or resolved_dtype)
                )
            adapter.replace_quantized_aliases(model, source, qlinear)
            for alias in module_spec.get("aliases", []):
                alias_parent, alias_attr = get_parent(model, alias)
                alias_source = getattr(alias_parent, alias_attr)
                if alias_source is qlinear:
                    continue
                alias_linear = adapter.to_linear(alias_source)
                if (alias_linear.in_features, alias_linear.out_features) != (
                        qlinear.in_features, qlinear.out_features):
                    raise ValueError(f"linear shape mismatch while restoring alias {alias}")
                adapter.replace_quantized_aliases(model, alias_source, qlinear)

    missing, unexpected = load_model(
        model, checkpoint / manifest["model_state"], strict=True, device="cpu"
    )
    if missing or unexpected:  # strict=True already raises; keeps type checkers honest.
        raise RuntimeError(
            f"checkpoint state mismatch: missing={missing}, unexpected={unexpected}"
        )
    generation_path = checkpoint / "generation_config.json"
    if generation_path.exists():
        from transformers import GenerationConfig

        model.generation_config = GenerationConfig.from_pretrained(checkpoint)
    # Transformers reconstructs nonpersistent buffers (notably RoPE inverse
    # frequencies) in their computation dtype, often FP32 even for FP16 weights.
    # They are absent from state_dict. A blanket dtype conversion rounds these
    # values permanently; converting the rounded tensor back to FP32 cannot fix
    # it. Keep the original tensors across the move, matching from_pretrained's
    # device-only move of these framework-owned buffers.
    reconstructed_buffers = [
        (module, name, buffer)
        for module in model.modules()
        for name, buffer in module.named_buffers(recurse=False)
        if name in module._non_persistent_buffers_set and buffer.is_floating_point()
    ]
    model.to(device=device, dtype=resolved_dtype).eval()
    if fallback:
        for spec in manifest.get("entropy_modules", ()):
            model.get_submodule(spec["name"]).enable_fallback()
    if fallback and "trits" in manifest:
        for spec in manifest["trits"]["modules"]:
            model.get_submodule(spec["name"]).enable_fallback()
    for module, name, buffer in reconstructed_buffers:
        module._buffers[name] = buffer.to(device=device)
    return model


def checkpoint_manifest(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Read and minimally validate checkpoint metadata without loading weights."""
    path = resolve_checkpoint_directory(checkpoint_dir) / MANIFEST_NAME
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    validate_checkpoint_manifest(manifest)
    return manifest
