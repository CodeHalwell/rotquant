"""Losslessly regroup successive rANS codes for two weights per table lookup."""

import ctypes as ct
import math
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts import glimmer_jump as jump
from scripts import glimmer_metal as gm
from scripts import glimmer_resident as resident

CPU = gm.CPU.with_name("glimmer_pairs.cpp")
EXTRA = 32 * (257 - 17) * 2


@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "pairs.dylib"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(CPU),
                "-o",
                str(output),
            ],
            check=True,
        )
        fn = ct.CDLL(str(output)).gl_pairs
        fn.argtypes = [ct.c_void_p, ct.c_uint, ct.c_void_p, ct.c_uint, ct.c_uint]
        fn.restype = ct.c_int
        return fn


def transcode(frame, width, workers=6):
    n, stripe, bits = gm.inspect_packet(frame, width)
    if bits not in (18, 19, 48) or not 1 <= workers <= 8:
        raise ValueError("Invalid pair conversion")
    src = np.frombuffer(frame, "u1")
    dst = np.empty(
        int(src.view("u1")[:32].view("<u4")[7]) + EXTRA + 256 * n + 4 * (n // stripe), dtype="u1"
    )
    length = library()(src.ctypes.data, src.size, dst.ctypes.data, dst.size, workers)
    if length <= 0:
        raise ValueError(f"Invalid rANS transcode ({length})")
    return dst[:length].copy(), n // stripe, width // (stripe * 256)


class Pairs(jump.Prefetch):
    pairs = True
    small_batches = False

    def indexed(self, frames, width, perm):
        parts = [(self.upload(raw), n, stripes) for raw, n, stripes in frames]
        order = None if perm is None else perm.to("mps", torch.int32)
        return self.index(resident.Resident(parts, order, width))

    def projection(self, frames, width, perm):
        data = [transcode(f, width) for f in frames]
        self.reserve(SimpleNamespace(packets={0: [(0, len(f), "") for f, _, _ in data]}))
        return self.indexed(data, width, perm)

    def load_cache(self, reader, monitor):
        # Transcode a bounded batch on the host before sizing its Metal slab.
        # No converted weights are written to disk.
        # Aim above 512 MiB so the driver need not retain many sparsely
        # occupied heaps. Balance the final slab using on-disk lengths.
        original = {k: sum(n for _, n, _ in v) for k, v in reader.packets.items()}
        remaining = sum(original.values())
        groups = max(1, math.ceil(remaining / (860 << 20)))
        batch = {}
        consumed = 0
        size = 0
        for total, key in enumerate(reader.packets, 1):
            name, row = key
            width = reader.index["tensors"][name]["shape"][0]
            data = [transcode(f, width) for f in reader.read(name, row)]
            batch[key] = (data, width, reader.perm.get(name))
            size += sum(len(f) for f, _, _ in data)
            consumed += original[key]
            ready = (
                size >= (240 << 20)
                if self.small_batches
                else groups > 1 and consumed * groups >= remaining
            )
            if not ready and total < len(reader.packets):
                continue
            self.reserve(
                SimpleNamespace(
                    packets={k: [(0, len(f), "") for f, _, _ in v[0]] for k, v in batch.items()}
                )
            )
            for k, v in batch.items():
                yield k, self.indexed(*v)
            if self.sizes or self.cursor != self.slab.numel():
                raise ValueError("Pair cache layout")
            batch.clear()
            remaining -= consumed
            groups -= 1
            consumed = 0
            size = 0
            torch.mps.empty_cache()
            if monitor:
                monitor()

    def embedding(self, p, row):
        if len(p.parts) != 1 or p.order is not None:
            raise ValueError("Invalid embedding layout")
        ((raw, n, stripes),) = p.parts
        if not 0 <= row < n // stripes:
            raise ValueError("Invalid embedding row")
        ((points, count),) = p.offsets
        bad = self.tables(raw, n)
        y = torch.empty(p.width, device="mps", dtype=torch.float32)
        self.lib.gj_tile(
            raw,
            self.lut,
            points,
            y,
            bad,
            self.span,
            row * stripes,
            threads=count * stripes,
            group_size=min(64, count * stripes),
        )
        self.check()
        return y

    def expand(self, p):
        parts = []
        for (raw, n, stripes), (points, count) in zip(p.parts, p.offsets, strict=True):
            bad = self.tables(raw, n)
            w = torch.empty((n // stripes, p.width), device="mps", dtype=torch.float32)
            self.lib.gj_tile(
                raw,
                self.lut,
                points,
                w,
                bad,
                self.span,
                0,
                threads=n * count,
                group_size=min(n * count, 64),
            )
            parts.append(w)
        self.check()
        out = parts[0] if len(parts) == 1 else torch.cat(parts)
        return out if p.order is None else out.index_select(0, p.order)
