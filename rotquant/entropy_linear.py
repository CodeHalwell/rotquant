"""Lossless, page-addressed projections for the automatic mixed optimiser."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import entropy_cuda, entropy_pages
from .codebooks import ScalarCodebook
from .linear import QuantLinear
from .pack import PackedTensor
from .quantize import QuantizedWeight
from .rotate import ButterflyRotation, RandomizedHadamard
from .trits import TritLinear

_REPLAY = ContextVar("rotquant_entropy_replay", default=False)
_FLOATS = {str(t).split(".")[-1]: t for t in (torch.float32, torch.float16, torch.bfloat16)}
_BUFFERS = (
    "payload",
    "offsets",
    "table",
    "scales",
    "centroids",
    "scale_offsets",
    "scale_steps",
    "bias",
)


@contextmanager
def entropy_replay():
    """Use transient expansion and the portable path's linear reduction for decode."""
    token = _REPLAY.set(True)
    try:
        yield
    finally:
        _REPLAY.reset(token)


def _indices(packed):
    """Unpack LSB-first words to bytes without a matrix-sized int64 temporary."""
    packed.validate()
    if packed.bits > 8:
        raise ValueError("expected scalar codes of at most eight bits")
    words = packed.data.detach().cpu().contiguous().numpy()
    tail = packed.numel * packed.bits % 32
    if tail and (int(words[-1]) & 0xFFFFFFFF) >> tail:
        raise ValueError("nonzero scalar word padding")
    raw = words.astype("<i4", copy=False).view(np.uint8)
    codes = np.empty(packed.numel, dtype=np.uint8)
    if entropy_pages.convert_scalar(raw, codes, packed.bits, pack=False):
        return codes
    raw = np.pad(raw, (0, 1))
    for start in range(0, packed.numel, 1 << 20):
        chunk = codes[start : start + (1 << 20)]
        bit = np.arange(len(chunk), dtype=np.uint32) * packed.bits
        byte = (bit >> 3) + (start * packed.bits // 8)
        window = raw[byte] | (raw[byte + 1].astype(np.uint16) << 8)
        chunk[:] = (window >> (bit & 7)) & ((1 << packed.bits) - 1)
    return codes


def _words(codes, bits, shape):
    if codes.dtype != np.uint8 or not 1 <= bits <= 8:
        raise ValueError("expected scalar codes of at most eight bits")
    codes = codes.ravel()
    raw = np.empty(4 * ((codes.size * bits + 31) // 32) + 1, dtype=np.uint8)
    if not entropy_pages.convert_scalar(codes, raw[:-1], bits, pack=True):
        raw.fill(0)
        for start in range(0, len(codes), 1 << 20):
            chunk = codes[start : start + (1 << 20)]
            bit = np.arange(len(chunk), dtype=np.uint32) * bits
            byte = (bit >> 3) + (start * bits // 8)
            value = chunk.astype(np.uint16) << (bit & 7)
            np.bitwise_or.at(raw, byte, value.astype(np.uint8))
            np.bitwise_or.at(raw, byte + 1, (value >> 8).astype(np.uint8))
    words = raw[:-1].view("<i4").astype(np.int32, copy=False)
    return PackedTensor(torch.from_numpy(words), shape, bits, codes.size)


def _scalar(source):
    q = source.qweight
    if (
        not isinstance(q.codebook, ScalarCodebook)
        or q.group_size != 128
        or q.scale_group_size not in (128, None)
        or q.scales is None
        or q.scale_bits_main not in (8, 16)
        or not 1 <= q.packed.bits <= 8
        or q.residual_packed is not None
        or q.sketch is not None
        or source.lora_A is not None
        or source.activation_bits is not None
        or source._log_scale_multiplier is not None
    ):
        raise ValueError(
            "Huffman scalar projections require plain g128 with FP16 or affine u8 scales"
        )
    rows, width = source.out_features, source.in_features
    if q.packed.numel != rows * width:
        raise ValueError("invalid scalar code dimensions")
    codes = _indices(q.packed).reshape(rows, width)
    if codes.max() >= q.codebook.centroids.numel():
        raise ValueError("scalar symbol exceeds codebook")
    if width % 128:
        codes = np.pad(codes, ((0, 0), (0, -width % 128)))
    tensors = {"scales": q.scales, "centroids": q.codebook.centroids}
    if q.scale_bits_main == 8:
        tensors.update(scale_offsets=q.scale_offsets, scale_steps=q.scale_steps)
    spec = {
        "kind": "scalar",
        "bits": q.packed.bits,
        "packed_shape": list(q.packed.shape),
        "scale_quant_group_size": q.scale_quant_group_size,
        "scale_group_size": q.scale_group_size,
        "affine": q.scale_bits_main == 8,
        "book": q.codebook.name,
    }
    return spec, tensors, codes.reshape(rows, -1, 128)


def _int(n):
    return type(n) is int and 0 < n < 2**31 - 128


class EntropyLinear(nn.Module):
    """Only compressed weights and decoder metadata persist outside screening."""

    def __init__(self, spec, rotation, tensors):
        super().__init__()
        self._spec = copy.deepcopy(spec)
        self.kind = spec["kind"]
        self.bits = spec["bits"]
        self.in_features = rotation.dim
        self.out_features = spec["rows"]
        self.act_rotation = rotation.requires_grad_(False)
        self._fallback_dtype = _FLOATS[spec["dtype"]]
        self.scale_quant_group_size = spec.get("scale_quant_group_size", 256)
        self._fp_cache = None
        self.fallback = False
        self.last_backend = None
        for name in _BUFFERS:
            value = tensors.get(name)
            self.register_buffer(name, None if value is None else value.detach().contiguous())
        self._check_layout(self.payload.device if self.payload is not None else None)

    @property
    def nbytes(self):
        """Persistent tensor bytes, including rotation, bias, LUT and page addresses."""
        return sum(t.nbytes for t in self.state_dict().values())

    @property
    def page_count(self):
        return entropy_pages.geometry(
            self.out_features, (self.in_features + 127) // 128, self.kind == "ptq1_0"
        )[2]

    @classmethod
    @torch.no_grad()
    def from_linear(cls, layer):
        from .checkpoint import _rotation_spec

        if not isinstance(layer, (QuantLinear, TritLinear)):
            raise TypeError("expected a QuantLinear or TritLinear")
        rotation = layer.act_rotation
        if (
            not isinstance(rotation, (ButterflyRotation, RandomizedHadamard))
            or getattr(rotation, "sign_logits", None) is not None
        ):
            raise ValueError("a frozen signed block rotation is required")
        trits = isinstance(layer, TritLinear)
        if trits:
            layer.validate()
            blocks = layer.blocks.detach().cpu().numpy()
            symbols = np.concatenate((blocks[:, :, :26], blocks[:, :, 27:]), axis=-1)
            tensors = {"scales": torch.from_numpy(blocks[:, :, 26].copy())}
            spec = {"kind": "ptq1_0", "bits": 2}
        else:
            spec, tensors, symbols = _scalar(layer)
        dtype = layer._fallback_dtype or (
            layer.bias.dtype if layer.bias is not None else torch.float32
        )
        spec.update(
            version=2,
            rows=layer.out_features,
            dtype=str(dtype).split(".")[-1],
            rotation=_rotation_spec(rotation),
            bias=layer.bias is not None,
        )
        if layer.bias is not None:
            tensors["bias"] = layer.bias
        encoded = {k: v.detach().cpu().clone() for k, v in tensors.items()}
        encoded.update(entropy_pages.encode(symbols, trits))
        result = cls(spec, copy.deepcopy(rotation).cpu(), encoded)
        result._validate_values()
        return result.to(rotation.signs.device).eval()

    def _check_layout(self, device):
        rows, width = self.out_features, self.in_features
        trits = self.kind == "ptq1_0"
        groups = (width + 127) // 128
        _, _, pages = entropy_pages.geometry(rows, groups, trits)
        if (
            not _int(rows)
            or not _int(width)
            or not _int(pages)
            or not _int(self.scale_quant_group_size)
            or self.kind not in ("ptq1_0", "scalar")
            or not _int(self.bits)
            or self.bits > 8
            or self.act_rotation.dim != width
            or (trits and self.bits != 2)
        ):
            raise ValueError("invalid compressed projection dimensions")

        def check(t, dtype, shape):
            if (
                t is None
                or t.dtype != dtype
                or t.shape != shape
                or t.device != device
                or not t.is_contiguous()
                or t.layout != torch.strided
                or t.is_neg()
                or t.is_conj()
            ):
                raise ValueError("invalid Huffman tensor layout")

        if (
            self.payload is None
            or self.table is None
            or not _int(self.payload.numel())
            or not (768 if trits else 256) <= self.table.numel() <= 6912
        ):
            raise ValueError("invalid Huffman payload or table")
        check(self.payload, torch.uint8, (self.payload.numel(),))
        check(self.table, torch.int16, (self.table.numel(),))
        check(self.offsets, torch.int16, (entropy_pages.offset_words(pages),))
        check(self.act_rotation.signs, torch.int8, (width,))
        if self._spec["bias"]:
            if self.bias is None or self.bias.dtype not in _FLOATS.values():
                raise ValueError("invalid Huffman bias")
            check(self.bias, self.bias.dtype, (rows,))
        elif self.bias is not None:
            raise ValueError("unexpected Huffman bias")
        affine = not trits and self._spec["affine"]
        check(self.scales, torch.uint8 if trits or affine else torch.float16, (rows, groups))
        if trits:
            if self.centroids is not None or not isinstance(self.act_rotation, RandomizedHadamard):
                raise ValueError("invalid PTQ1_0 rotation or centroids")
        else:
            if self.centroids is None or not 1 <= self.centroids.numel() <= 2**self.bits:
                raise ValueError("invalid Huffman scalar codebook")
            check(self.centroids, torch.float32, (self.centroids.numel(),))
        if affine:
            n = (rows * groups + self.scale_quant_group_size - 1) // self.scale_quant_group_size
            check(self.scale_offsets, torch.float16, (n,))
            check(self.scale_steps, torch.float16, (n,))
        elif self.scale_offsets is not None or self.scale_steps is not None:
            raise ValueError("unexpected affine scales")

    def _validate_values(self):
        if not (self.act_rotation.signs.abs() == 1).all():
            raise ValueError("invalid rotation signs")
        if any(
            not torch.isfinite(v).all() for v in self.state_dict().values() if v.is_floating_point()
        ):
            raise ValueError("nonfinite projection metadata")
        if self.centroids is not None and (self.centroids[1:] < self.centroids[:-1]).any():
            raise ValueError("unsorted scalar codebook")
        if self.kind == "scalar" and self._spec["affine"] and (self.scale_steps < 0).any():
            raise ValueError("negative affine step")

    def _apply(self, fn, recurse=True):
        probe = fn(torch.empty(0, dtype=self._fallback_dtype, device=self.payload.device))

        # Moving the layer must not narrow codebooks or scale metadata.
        def move(t):
            return t.to(device=probe.device)

        super()._apply(move, recurse)
        self._fallback_dtype = probe.dtype
        self._fp_cache = None
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._fp_cache = None

    def _symbols(self):
        self._check_layout(self.payload.device)
        return entropy_pages.decode(
            self.payload.cpu().numpy(),
            self.offsets.cpu().numpy(),
            self.table.cpu().numpy(),
            self.out_features,
            (self.in_features + 127) // 128,
            self.kind == "ptq1_0",
        )

    def restore(self):
        """Recover the original packed representation on the layer's device."""
        device = self.payload.device
        symbols = self._symbols()
        rotation = copy.deepcopy(self.act_rotation)
        bias = None if self.bias is None else self.bias.clone()
        if self.kind == "ptq1_0":
            raw = np.concatenate(
                (symbols[:, :, :26], self.scales.cpu().numpy()[:, :, None], symbols[:, :, 26:]),
                axis=-1,
            )
            return TritLinear(
                torch.from_numpy(raw).to(device), rotation, bias, dtype=self._fallback_dtype
            ).eval()
        codes = symbols.reshape(self.out_features, -1)
        if np.any(codes[:, self.in_features :]) or codes.max() >= self.centroids.numel():
            raise ValueError("invalid scalar symbols or tail padding")
        packed = _words(codes[:, : self.in_features], self.bits, tuple(self._spec["packed_shape"]))
        q = QuantizedWeight(
            packed,
            self.scales.clone(),
            ScalarCodebook(self.centroids.clone(), name=self._spec["book"]),
            128,
            self.out_features,
            self.in_features,
            scale_group_size=self._spec["scale_group_size"],
            scale_bits_main=8 if self._spec["affine"] else 16,
            scale_quant_group_size=self.scale_quant_group_size,
            scale_offsets=None if self.scale_offsets is None else self.scale_offsets.clone(),
            scale_steps=None if self.scale_steps is None else self.scale_steps.clone(),
        )
        return QuantLinear(q, rotation, bias, fallback_dtype=self._fallback_dtype).to(device).eval()

    def dequantize(self):
        return (
            self.restore().dequantize()
            if self.kind == "ptq1_0"
            else self.restore().qweight.dequantize()
        )

    @torch.no_grad()
    def enable_fallback(self):
        self._fp_cache = self.dequantize().to(self._fallback_dtype)
        self.fallback = True
        return self

    def _project(self, x, replay):
        if not x.ndim or x.shape[-1] != self.in_features:
            raise ValueError("input does not match Huffman projection")
        self.last_backend = None
        if not self.fallback and entropy_cuda.supported(x):
            fused = not replay and x.numel() == self.in_features
            out = entropy_cuda.project(self, x, fused)
            self.last_backend = "cuda_fused" if fused else "cuda_replay"
            return out
        rotated = self.act_rotation.cached_rotate_activation(x)
        if self.fallback and self._fp_cache is None:
            self.enable_fallback()
        weight = self._fp_cache if self.fallback else self.dequantize()
        bias = None if self.bias is None else self.bias.to(rotated.dtype)
        out = F.linear(rotated, weight.to(rotated.dtype), bias)
        self.last_backend = "screening" if self.fallback else "portable"
        return out

    def forward(self, x):
        return self._project(x, _REPLAY.get())

    def forward_replay(self, x):
        return self._project(x, True)


def dump_entropy(layer):
    """Return JSON metadata and the exact tensor mapping in the model state."""
    if not isinstance(layer, EntropyLinear):
        raise TypeError("expected EntropyLinear")
    layer._check_layout(layer.payload.device)
    spec = copy.deepcopy(layer._spec)
    spec["dtype"] = str(layer._fallback_dtype).split(".")[-1]
    return spec, layer.state_dict()


def load_entropy(spec, tensors):
    """Rebuild a concrete CPU projection, validating compressed bytes before dispatch."""
    from .checkpoint import _build_rotation

    try:
        rotation = spec["rotation"]
        width, block = rotation["dim"], rotation["block"]
        if (
            type(spec.get("version")) is not int
            or spec["version"] != 2
            or spec["dtype"] not in _FLOATS
            or type(spec["bias"]) is not bool
            or not _int(spec["rows"])
            or rotation["kind"] not in ("fwht", "butterfly")
            or not _int(width)
            or not _int(block)
            or width % block
            or block & (block - 1)
            or tensors["act_rotation.signs"].shape != (width,)
            or tensors["act_rotation.signs"].dtype != torch.int8
        ):
            raise ValueError("invalid Huffman metadata")
        if spec["kind"] == "scalar" and (
            type(spec["affine"]) is not bool
            or spec["scale_group_size"] not in (None, 128)
            or not isinstance(spec["book"], str)
            or spec["packed_shape"] not in ([spec["rows"], width], [spec["rows"] * width])
        ):
            raise ValueError("invalid scalar metadata")
        if rotation["kind"] == "butterfly":
            theta = tensors["act_rotation.theta"]
            if theta.dtype != _FLOATS[rotation["storage_dtype"]] or theta.shape != (
                width // block,
                block.bit_length() - 1,
                block // 2,
            ):
                raise ValueError("invalid Huffman butterfly metadata")
        rot = _build_rotation(rotation)
        state = {k: v.detach().cpu() for k, v in tensors.items()}
        rot.load_state_dict(
            {
                k.removeprefix("act_rotation."): v
                for k, v in state.items()
                if k.startswith("act_rotation.")
            }
        )
        result = EntropyLinear(spec, rot, state).eval()
        if set(result.state_dict()) != set(state):
            raise ValueError("unexpected Huffman tensors")
        result._validate_values()
        result.restore()
        return result
    except (TypeError, KeyError, AttributeError, RuntimeError) as exc:
        raise ValueError(f"invalid Huffman projection: {exc}") from exc
