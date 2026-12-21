"""Fixed-stride QAT blocks with direct native decoding and literal fallback."""

import ctypes as ct
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from scripts import shortlist_archive as base
from scripts import shortlist_gguf as hub
from scripts import shortlist_stream_codec as codec

MAGIC = b"RQGL135\0"


def compact(raw):
    a = np.frombuffer(raw, "u1").reshape(-1, 144)
    selectors = a[:, 4:16].reshape(-1, 3, 4)
    if not np.all(selectors == selectors[:, :, :1]):
        return raw
    return np.column_stack((a[:, :4], selectors[:, :, 0], a[:, 16:])).tobytes()


def expand(frame, kind, n):
    base._check(kind, n)
    if len(frame) == n:
        return frame
    if kind != "Q4_K" or len(frame) != n // 144 * 135:
        raise ValueError("Invalid fixed block count")
    a = np.frombuffer(frame, "u1").reshape(-1, 135)
    return np.column_stack((a[:, :4], a[:, 4:7].repeat(4, axis=1), a[:, 7:])).tobytes()


@contextmanager
def backend():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "fixed.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                "-ffp-contract=off",
                str(hub.ROOT / "native/glimmer_fixed.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        direct = ct.CDLL(str(lib)).rq_glimmer_unpack
        direct.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_size_t]
        direct.restype = None
        reference = ct.CDLL(str(codec.LIBRARY)).dequantize_row_q4_K
        reference.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_int64]
        reference.restype = None
        yield Fixed(direct, reference)


class Fixed:
    def __init__(self, direct, reference):
        self.direct, self.reference = direct, reference

    def unpack(self, frame):
        if (
            not isinstance(frame, bytes)
            or not frame
            or len(frame) % 135
            or len(frame) > base.MAX_CHUNK
        ):
            raise ValueError("Invalid direct frame")
        blocks = len(frame) // 135
        out = np.empty(blocks * 256, dtype="f4")
        self.direct(frame, out.ctypes.data, blocks)
        return out

    def encode(self, item):
        kind, raw = item
        base._check(kind, len(raw))
        if kind == "RAW":
            return raw, 0
        if kind != "Q4_K":
            raise ValueError("Expected Q4_K")
        frame = compact(raw)
        if frame is raw:
            return raw, 0
        if expand(frame, kind, len(raw)) != raw:
            raise ValueError("QAT metadata mismatch")
        got = self.unpack(frame)
        want = np.empty_like(got)
        self.reference(raw, want.ctypes.data, want.size)
        if not np.array_equal(got.view("u4"), want.view("u4")):
            raise ValueError("Native Q4_K mismatch")
        return frame, got.size
