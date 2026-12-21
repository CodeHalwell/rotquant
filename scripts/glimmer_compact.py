"""Exact Metal 3/4-bit Glimmer cache with compact scale tables and indexed output rows."""

import struct
from dataclasses import dataclass

import numpy as np
import torch

from scripts import glimmer_fast as fast
from scripts import glimmer_metal as gm

SHADER = gm.GPU.with_name("glimmer_compact.metal")


@dataclass
class CompactProjection:
    codes: torch.Tensor
    coeff: torch.Tensor
    width: int
    rows: int
    full: int
    identity: bool

    @property
    def nbytes(self):
        return self.codes.nbytes + self.coeff.nbytes


def labels(frame, n):
    meta = struct.unpack_from("<I", frame, 20)[0]
    idx = np.arange(n, dtype=np.uint32) * 18
    data = np.frombuffer(frame, "u1", offset=meta)
    start = idx >> 3
    word = sum(data[start + j].astype("u4") << (8 * j) for j in range(3))
    return ((word >> (idx & 7)) & 0x3FFFF).astype("<i4")


def block_layout(data, n, width):
    groups = width // 256
    if not 1 <= groups <= 128 or n % groups or len(data) < (n * 19 + 7) // 8 + 3:
        raise ValueError("Invalid mixed block metadata")
    buf = np.frombuffer(data, dtype="u1")
    bit = np.arange(n, dtype="u4") * 19
    idx = bit >> 3
    word = sum(buf[idx + j].astype("u4") << (8 * j) for j in range(4))
    tags = ((word >> (bit & 7)) & 0x7FFFF).astype("i4")
    lengths = 32 - 8 * (tags >> 18)
    offsets = lengths.cumsum(dtype="i4") - lengths
    starts = offsets[::groups].copy()
    tags.reshape(-1, groups)[:] |= (offsets.reshape(-1, groups) - starts[:, None]) << 19
    return starts, tags, int(lengths.sum())


def source(*, dot):
    kernels = SHADER.read_text()
    return "#define GC_DOT true\n" + kernels if dot else kernels


class Compact:
    group_rows = 2
    uniform = False
    defines = ""

    def __init__(self, *, dot=False):
        self.decode = fast.Fast()
        kernels = self.defines + source(dot=dot)
        self.source = kernels
        self.lib = torch.mps.compile_shader(gm.GPU.read_text() + "\n" + kernels)

    def projection(self, frames, width, perm):
        parts = []
        metadata = []
        books = np.zeros((2, 512), dtype="i4")
        full = rows = 0
        exact = False
        for index, frame in enumerate(frames):
            n, _, bits = gm.inspect_packet(frame, width)
            if self.uniform:
                # Preserve the encoded 3-bit values and coefficients, with
                # zero in the spare bit. The inner loop can use fixed shifts.
                if len(frames) != 1 or perm is not None:
                    raise ValueError("Uniform cache requires a single packet per projection")
                p = self.decode.load(frame, width)
                exact = True
                full = rows = n * 256 // width
                parts.append(p.codes.flatten())
                metadata.append(p.coeff.view(torch.int32).flatten())
                continue
            if bits == 19:
                if len(frames) != 1 or perm is not None:
                    raise ValueError("Unexpected permutation for mixed blocks")
                start = struct.unpack_from("<I", frame, 20)[0]
                offsets, tags, words = block_layout(memoryview(frame)[start:], n, width)
                rows = len(offsets)
                books[:] = np.frombuffer(frame, "<i4", count=512, offset=gm.BOOK)
                header = np.array([width // 256, rows, 0, 2], dtype="i4")
                coeff = torch.from_numpy(np.concatenate([header, offsets, books.ravel(), tags])).to(
                    "mps"
                )
                codes = torch.empty(words, device="mps", dtype=torch.int32)
                bad = torch.zeros(1, device="mps", dtype=torch.int32)
                p = self.decode.load(frame, width)
                self.lib.gc_repack(
                    p.codes, coeff, codes, bad, threads=n * 32, group_size=min(128, n * 32)
                )
                if bad.item():
                    raise ValueError("Invalid three-bit block")
                return CompactProjection(codes, coeff, width, rows, rows, True)
            pair = int(frame[32])
            if bits not in (18, 48) or (len(frames) > 1 and (pair != index or bits == 48)):
                raise ValueError("Unsupported compact stream")
            p = self.decode.load(frame, width)
            count = n * 256 // width
            rows += count
            if pair:
                c = torch.empty(n * 24, dtype=torch.int32, device="mps")
                bad = torch.zeros(1, dtype=torch.int32, device="mps")
                self.lib.gc_pack(p.codes, c, bad, threads=n * 32, group_size=128)
                if bad.item():
                    raise ValueError("Invalid three-bit code")
                parts.append(c)
            else:
                full += count
                parts.append(p.codes.flatten())
            exact = bits == 48
            if exact:
                metadata.append(p.coeff.view(torch.int32).flatten())
            else:
                books[pair] = np.frombuffer(frame, "<i4", count=512, offset=gm.BOOK)
                metadata.append(torch.from_numpy(labels(frame, n)).to("mps"))
        if not rows or len(frames) > 2:
            raise ValueError("Invalid matrix")
        order = torch.arange(rows, dtype=torch.int32)
        if perm is not None:
            if perm.shape != (rows,) or not torch.equal(perm.cpu().sort().values, order):
                raise ValueError("Invalid row permutation")
            order = perm.argsort().int().cpu()
        head = torch.tensor([width // 256, rows, full, int(exact)], dtype=torch.int32)
        prefix = torch.cat((head, order, torch.from_numpy(books.ravel()))).to("mps")
        coeff = torch.cat([prefix, *metadata])
        codes = parts[0] if len(parts) == 1 else torch.cat(parts)
        return CompactProjection(codes, coeff, width, rows, full, perm is None)

    def dot(self, p, x):
        if x.shape != (p.width,) or x.dtype != torch.float32:
            raise ValueError("Invalid input vector")
        out = torch.empty(p.rows, dtype=torch.float32, device="mps")
        double = p.rows % 2 == 0 and p.width % 512 == 0
        op = self.lib.gc_dot if double else self.lib.gc_single
        op(
            p.codes,
            p.coeff,
            x.contiguous().to("mps"),
            out,
            threads=p.rows * (16 if double else 32),
            group_size=min(p.rows * (16 if double else 32), 64),
        )
        return out

    def expand(self, p, row=None):
        if row is not None and (not p.identity or not 0 <= row < p.rows):
            raise ValueError("Invalid compact embedding")
        n = p.rows if row is None else 1
        w = torch.empty((n, p.width), device="mps", dtype=torch.float32)
        self.lib.gc_expand(
            p.codes, p.coeff, w, 0 if row is None else row, threads=n * p.width // 8, group_size=128
        )
        return w

    def embedding(self, p, row):
        return self.expand(p, row)[0]


class Arena(Compact):
    """Suballocate packed weights and scale tables in aligned, bounded MPS buffers."""

    paged_vocab = True

    def __init__(self):
        super().__init__(dot=True)

    @classmethod
    def layout(cls, reader):
        with reader.path.open("rb") as stream:
            for (name, _), packets in reader.packets.items():
                width = reader.index["tensors"][name]["shape"][0]
                rows = codes = metadata = 0
                for start, _, _ in packets:
                    stream.seek(start)
                    h = struct.unpack("<9I", stream.read(36))
                    n, bits, pair = h[1], h[3], h[8]
                    rows += n * 256 // width
                    if cls.uniform:
                        codes += n * 32
                    elif bits == 19:
                        stream.seek(start + h[5])
                        codes += block_layout(stream.read((n * 19 + 7) // 8 + 4), n, width)[2]
                    else:
                        codes += n * (24 if pair else 32)
                    metadata += n * (2 if cls.uniform or bits == 48 else 1)
                yield codes
                yield 4 + rows + 1024 + metadata

    def reserve(self, reader):
        from collections import deque

        self.remaining = deque(self.layout(reader))
        self.sizes = deque([0])
        for n in self.remaining:
            words = (n + 63) & ~63
            if not 0 < words <= 1 << 28:
                raise ValueError("Invalid tensor size")
            if self.sizes[-1] + words > 1 << 28:
                self.sizes.append(0)
            self.sizes[-1] += words
        self.pool = None
        self.cursor = 0

    def store(self, x):
        if not self.remaining or self.remaining.popleft() != x.numel():
            raise ValueError("Weight layout changed")
        if self.pool is None or self.cursor == self.pool.numel():
            self.pool = torch.empty(self.sizes.popleft(), dtype=torch.int32, device="mps")
            self.cursor = 0
        dst = self.pool.narrow(0, self.cursor, x.numel())
        dst.copy_(x.flatten())
        self.cursor += (x.numel() + 63) & ~63
        return dst

    def projection(self, frames, width, perm):
        p = super().projection(frames, width, perm)
        p.codes = self.store(p.codes)
        p.coeff = self.store(p.coeff)
        return p


class Split(Arena):
    """Use eight SIMD groups per attention head in the native command buffer."""


class Uniform(Arena):
    """Store fixed-width codes and FP32 coefficients for uniform native dot products."""

    uniform = True


class Adaptive(Arena):
    """Share input reads across adjacent mixed-precision rows."""

    defines = "#define GC_MIXED_TWO 1\n"


class AdaptiveDot(Adaptive):
    """Also apply the scale and bias to the two partial dot products."""

    defines = Adaptive.defines + "#define GC_MIXED_DOT 1\n"


class UniformTwo(Uniform):
    native_rows = 2
    unpack_bytes = True


class UniformFour(Uniform):
    native_rows = 4
    unpack_bytes = False


class UniformFourBytes(UniformFour):
    unpack_bytes = True


class PackedFour(UniformFour):
    """Keep mixed 3/4-bit streams and scale tables during multi-token verification."""

    uniform = False


class UniformSplit(Uniform, Split):
    """Parallelise attention over eight KV segments with a uniform weight cache."""


class UniformTwoSplit(UniformTwo, Split):
    """Pair byte unpacking with parallel attention."""


class UniformFourSplit(UniformFour, Split):
    """Combine four-row projections with parallel attention."""


class Masked(UniformFourSplit):
    prescale = True


class MaskedTwo(Masked):
    native_rows = 2


NATIVE = {
    "uniform": Uniform,
    "adaptive": Adaptive,
    "adaptive-dot": AdaptiveDot,
    "uniform-two": UniformTwo,
    "uniform-four": UniformFour,
    "packed-four": PackedFour,
    "uniform-four-bytes": UniformFourBytes,
    "uniform-split": UniformSplit,
    "uniform-two-split": UniformTwoSplit,
    "uniform-four-split": UniformFourSplit,
    "masked": Masked,
    "masked-two": MaskedTwo,
}
