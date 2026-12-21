"""CPU codec for bounded, complete-model expert compression studies."""

import ctypes as ct
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from scripts import shortlist_gguf as hub

LIBRARY = Path("/opt/homebrew/opt/ggml/lib/libggml-base.dylib")
SOURCE = hub.ROOT / "native/shortlist_scalar.cpp"
TYPES = ("Q8_0", "Q6_K", "Q5_K", "Q4_K", "NVFP4")


def build(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-ffast-math",
            "-fPIC",
            "-shared",
            str(SOURCE),
            "-o",
            str(path),
        ],
        check=True,
    )


def _signs(name, width):
    # The sign vector is regenerated from the versioned tensor identifier.
    buf = hashlib.shake_256(b"rq-signs-v1:" + name.encode()).digest(width // 8)
    return np.unpackbits(np.frombuffer(buf, np.uint8)).astype(np.float32) * 2 - 1


def _check(shape, bits):
    if (
        len(shape) != 2
        or min(shape) < 1
        or shape[1] % 128
        or bits not in (1, 2, 3)
        or shape[0] * shape[1] > 2**31 - 1
    ):
        raise ValueError("Invalid block shape or precision")
    return shape[0] * shape[1] // 128 * (2 + 16 * bits)


class Codec:
    def __init__(self, path, library=LIBRARY, *, refit=False):
        if sys.byteorder != "little":
            raise ValueError("Requires little-endian storage")
        self.lib = ct.CDLL(str(path.resolve(strict=True)))
        self.call = self.lib.rq_stream
        self.call.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3
        self.call.restype = ct.c_int
        self.refit = None
        if refit:
            self.refit = self.lib.rq_stream_refit
            self.refit.argtypes = self.call.argtypes
            self.refit.restype = ct.c_int
        ggml = ct.CDLL(str(library.resolve(strict=True)))
        self.ggml = ggml
        self.functions = {}
        for what in TYPES:
            symbol = "dequantize_row_" + what.replace("Q", "q").replace("NVFP4", "nvfp4")
            fn = getattr(ggml, symbol)
            fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
            fn.restype = None
            self.functions[what] = fn
        self.shapes = {
            t: hub.gguf().GGML_QUANT_SIZES[hub.gguf().GGMLQuantizationType[t]] for t in TYPES
        }

    def read(self, raw, kind, shape):
        n = int(np.prod(shape))
        if not 0 < n <= 1 << 29:
            raise ValueError("Unbounded projection")
        x = np.frombuffer(raw, np.uint8)
        if kind in ("F32", "BF16"):
            if len(x) != n * (4 if kind == "F32" else 2):
                raise ValueError("Wrong raw tensor size")
            if kind == "F32":
                return torch.from_numpy(x.view("<f4").reshape(shape).copy())
            return torch.from_numpy((x.view("<u2").astype("<u4") << 16).view("<f4").reshape(shape))
        q, b = self.shapes[kind]
        if shape[-1] % q or n // q * b != len(x):
            raise ValueError("Misaligned GGML block")
        if x.ctypes.data % 4:
            x = x.copy()
        y = torch.empty(shape, dtype=torch.float32)
        self.functions[kind](x.ctypes.data, y.data_ptr(), n)
        return y

    def transcode(self, value, bits, rotation, *, shape=None, decode=True):
        # Passing bytes exercises the standalone decode path.
        encoding = isinstance(value, torch.Tensor)
        if encoding:
            if (
                value.dtype != torch.float32
                or not value.is_contiguous()
                or value.device.type != "cpu"
            ):
                raise ValueError("Expected contiguous CPU float32")
            shape = tuple(value.shape)
        n = _check(shape, bits)
        frame = np.empty(n, np.uint8) if encoding else np.frombuffer(value, np.uint8)
        if len(frame) != n:
            raise ValueError("Wrong frame size")
        mask = _signs(rotation, shape[1]) if rotation else None
        y = torch.empty(shape, dtype=torch.float32) if decode else None
        encode = self.refit if encoding and self.refit and bits > 1 else self.call
        status = encode(
            value.data_ptr() if encoding else None,
            y.data_ptr() if decode else None,
            frame.ctypes.data,
            mask.ctypes.data if rotation else None,
            shape[1],
            shape[0] * shape[1],
            bits,
        )
        if status:
            raise ValueError("Invalid transformation")
        return y, frame
