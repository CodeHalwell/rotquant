"""Muse Glimmer QAT encoder and Metal byte-rANS decode / fused matrix-vector product."""

import ctypes as ct
import os
import struct
import subprocess

import numpy as np
import torch

from scripts import shortlist_gguf as hub

CPU = hub.ROOT / "native/glimmer_rans.cpp"
GPU = hub.ROOT / "native/glimmer_rans.metal"
BOOK = 64 + 32 * 17 * 2


def build(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            str(CPU),
            "-o",
            str(path),
        ],
        check=True,
    )


class Encoder:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path.resolve(strict=True)))
        self.pack = self.lib.gl_pack
        self.pack.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
            ct.c_int,
            ct.c_void_p,
        ]
        self.pack.restype = ct.c_int

    def encode(self, raw, width, bits, *, reference=False, stripe=None, pair=False, flags=None):
        buf = np.frombuffer(raw, dtype="u1")
        if (
            width <= 0
            or width % 256
            or not buf.size
            or buf.size % 144
            or buf.size // 144 > 6000000
            or buf.size // 144 % (width // 256)
        ):
            raise ValueError("Invalid Q4_K matrix")
        stripe = stripe or (26 if width % 6656 == 0 else min(16, width // 256))
        if not 1 <= stripe <= 128 or width // 256 % stripe or bits not in (16, 18, 19, 20, 24, 48):
            raise ValueError("Invalid packing")
        n = buf.size // 144
        if (flags is not None) != (bits == 19):
            raise ValueError("Expected flags only for 19-bit block metadata")
        fn, extra, mode = self.pack, (), int(bool(pair))
        if flags is not None:
            flags = np.asarray(flags)
            if pair or flags.dtype != bool or flags.size != n:
                raise ValueError("Invalid block flags")
            flags = np.ascontiguousarray(flags)
            fn = self.lib.gl_pack_blocks
            fn.argtypes = [*self.pack.argtypes, ct.c_void_p]
            fn.restype = ct.c_int
            extra = (flags.ctypes.data,)
            mode = 2
        out = np.empty(n * 168 + 32768, dtype="u1")
        ref = np.empty((n * 256 // width, width), dtype="f4") if reference else None
        size = fn(
            buf.ctypes.data,
            n,
            stripe,
            bits,
            mode,
            out.ctypes.data,
            out.size,
            None if ref is None else ref.ctypes.data,
            *extra,
        )
        if size <= 0:
            raise ValueError(f"Rejected QAT layout ({size})")
        return out[:size].copy(), ref


def inspect_packet(frame, width):
    if len(frame) < BOOK or len(frame) > 2**31 - 1:
        raise ValueError("Invalid packet size")
    magic, n, stripe, bits, book, meta, index, body, pair = struct.unpack_from("<9I", frame)
    if (
        pair > 2
        or (pair == 2) != (bits == 19)
        or (pair and bits == 48)
        or magic != 0x31475251
        or bits not in (16, 18, 19, 20, 24, 48)
        or not 1 <= n <= 6000000
        or not 1 <= stripe <= 128
        or width <= 0
        or width % (stripe * 256)
        or n * 256 % width
        or book != BOOK
        or meta != book + 4 * (1 if bits == 48 else 1 << (bits // 2))
        or index != meta + ((n * bits + 31) // 32) * 4
        or body != index + 4 * (n // stripe + 1)
        or body > len(frame)
    ):
        raise ValueError("Invalid packet header")
    cdf = np.frombuffer(frame, "<u2", 32 * 17, 64).reshape(32, 17)
    offsets = np.frombuffer(frame, "<u4", n // stripe + 1, index)
    if (
        not np.all(cdf[:, 0] == 0)
        or not np.all(cdf[:, -1] == 4096)
        or np.any(cdf[:, 1:] <= cdf[:, :-1])
        or offsets[0] != body
        or offsets[-1] != len(frame)
        or np.any(np.diff(offsets.astype("i8")) < 4)
    ):
        raise ValueError("Invalid stream index")
    return n, stripe, bits


class Metal:
    def __init__(self):
        if not torch.backends.mps.is_available():
            raise RuntimeError("Metal is required")
        self.lib = torch.mps.compile_shader(GPU.read_text())
        self.lut = torch.empty(32 * 4096, dtype=torch.int32, device="mps")

    def run(self, frame, width, x=None):
        n, stripe, _ = inspect_packet(frame, width)
        rows = n * 256 // width
        packet = torch.from_numpy(np.frombuffer(frame, "u1").copy()).to("mps")
        self.lib.gl_tables(packet, self.lut, threads=512, group_size=64)
        threads = n // stripe
        bad = torch.empty(threads, dtype=torch.int32, device="mps")
        # Each worker consumes one independent stripe. Dispatch only real stripes.
        if x is None:
            y = torch.empty((rows, width), device="mps", dtype=torch.float32)
            self.lib.gl_decode(
                packet, self.lut, y, bad, threads=threads, group_size=min(threads, 64)
            )
        else:
            if x.shape != (width,) or x.dtype != torch.float32:
                raise ValueError("Expected one FP32 vector")
            y = torch.empty(threads, device="mps", dtype=torch.float32)
            self.lib.gl_dot(
                packet,
                self.lut,
                y,
                bad,
                x.contiguous().to("mps"),
                width,
                threads=threads,
                group_size=min(threads, 64),
            )
            y = y.view(rows, -1).sum(1)
        if bad.any().item():
            raise ValueError("Invalid Metal rANS terminal state")
        return y
