"""Index compressed rows once, then decode subranges independently on Metal."""

from dataclasses import dataclass

import torch

from scripts import glimmer_metal as gm
from scripts import glimmer_resident as resident

SOURCE = gm.GPU.with_name("glimmer_jump.metal")


@dataclass
class Indexed(resident.Resident):
    offsets: list

    @property
    def nbytes(self):
        return super().nbytes + sum(points.nbytes for points, _ in self.offsets)


class Paged(resident.Slabs):
    paged_vocab = True


class Jump(Paged):
    shared = False
    prefetch = False
    by_part = False
    quad = False
    extract = False
    clz = False
    pairs = False
    dual = False
    by_stripe = False
    threads = 64

    def __init__(self, span=6):
        super().__init__()
        if not 1 <= span <= 128:
            raise ValueError("Bad jump interval")
        self.span = span
        define = "#define GJ_SHARED 1\n" if self.shared else ""
        if self.prefetch:
            define += "#define GJ_PREFETCH 1\n"
        if self.by_part:
            define += "#define GJ_BY_PART 1\n"
        if self.quad:
            define += "#define GJ_QUAD 1\n"
        if self.extract:
            define += "#define GJ_EXTRACT 1\n"
        if self.clz:
            define += "#define GJ_CLZ 1\n"
        if self.pairs:
            define += "#define GJ_PAIRS 1\n"
        code = gm.GPU.read_text() + "\n" + define + SOURCE.read_text()
        if self.dual:
            if self.by_stripe:
                code += "\n#define GD_STRIPE 1\n"
            code += "\n" + SOURCE.with_name("glimmer_dual.metal").read_text()
        self.lib = torch.mps.compile_shader(code)

    def tables(self, raw, n):
        self.lib.gj_tables(raw, self.lut, threads=512, group_size=64)
        bad = torch.empty(n, dtype=torch.int32, device="mps")
        self.errors.append(bad)
        return bad

    def projection(self, frames, width, perm):
        p = super().projection(frames, width, perm)
        return self.index(p)

    def index(self, p):
        width = p.width
        offsets = []
        for raw, n, stripes in p.parts:
            count = width // (stripes * 256)
            parts = (count + self.span - 1) // self.span
            points = torch.empty((max(1, n * (parts - 1)), 2), dtype=torch.int32, device="mps")
            bad = self.tables(raw, n)
            self.lib.gj_index(
                raw, self.lut, points, bad, self.span, threads=n, group_size=min(n, 64)
            )
            offsets.append((points, parts))
        self.check()
        return Indexed(p.parts, p.order, width, offsets)

    def dot(self, p, x):
        if x.shape != (p.width,) or x.dtype != torch.float32:
            raise ValueError("Invalid input vector")
        x = x.contiguous().to("mps")
        ys = []
        for (raw, n, stripes), (points, parts) in zip(p.parts, p.offsets, strict=True):
            size = n * parts
            bad = self.tables(raw, size)
            out = torch.empty(size, dtype=torch.float32, device="mps")
            workers = ((n + 1) // 2) * parts if self.dual else size
            kernel = self.lib.gd_dot if self.dual else self.lib.gj_dot
            kernel(
                raw,
                self.lut,
                points,
                x,
                out,
                bad,
                p.width,
                self.span,
                threads=workers,
                group_size=min(workers, self.threads),
            )
            ys.append(out.view(-1, stripes * parts).sum(1))
        y = ys[0] if len(ys) == 1 else torch.cat(ys)
        return y if p.order is None else y.index_select(0, p.order)


class Shared(Jump):
    """One sticky error flag for the entire token, checked after the head."""

    shared = True

    def __init__(self, span=6):
        super().__init__(span)
        self.bad = torch.zeros(1, dtype=torch.int32, device="mps")
        self.pending = False

    def tables(self, raw, n):
        self.lib.gj_tables(raw, self.lut, threads=8192 if self.pairs else 512, group_size=64)
        self.pending = True
        return self.bad

    def check(self):
        super().check()
        if self.pending:
            self.pending = False
            if self.bad.item():
                self.bad.zero_()
                raise ValueError("Invalid resident rANS terminal state")


class Prefetch(Shared):
    """Decode two symbols at a time from a bounded four-byte window."""

    prefetch = True


class Quad(Prefetch):
    quad = True


class Extract(Prefetch):
    extract = True


class QuadExtract(Quad):
    extract = True


class Leading(Extract):
    clz = True


class LeadingPart(Leading):
    by_part = True


class Leading128(Leading):
    threads = 128


class ByPart(Prefetch):
    """Group equal-length intervals together within each SIMD group."""

    by_part = True


class Dual(Prefetch):
    """Advance two independent stripes per thread at the same interval."""

    dual = True


class DualStripe(Dual):
    by_stripe = True


class Dual32(Dual):
    threads = 32


class Tiles:
    """Decode a bounded number of rows into one scratch buffer for prompt GEMMs."""

    def __init__(self, gpu, elements=1 << 22):
        if not isinstance(gpu, Shared):
            raise TypeError("Tiled prefill requires shared error checks")
        self.gpu = gpu
        self.scratch = torch.empty(elements, device="mps", dtype=torch.float32)
        self.maximum = 0

    def linear(self, p, x):
        if x.shape[-1] != p.width or x.device.type != "mps" or x.dtype != torch.float32:
            raise ValueError("Invalid prompt input")
        if not isinstance(p, Indexed):
            # The mixed cache only uses this path for the small K/V matrices.
            if p.rows * p.width > self.scratch.numel():
                raise ValueError("Compact prefill exceeds the tile budget")
            w = self.gpu.expand(p)
            y = torch.nn.functional.linear(x, w)
            self.maximum = max(self.maximum, torch.mps.driver_allocated_memory())
            return y
        capacity = self.scratch.numel() // p.width
        if capacity < 1:
            raise ValueError("Scratch buffer smaller than a single row")
        capacity = 1 << (capacity.bit_length() - 1)
        total = sum(n // stripes for _, n, stripes in p.parts)
        out = x.new_empty((*x.shape[:-1], total))
        gpu = self.gpu
        cursor = 0
        for (raw, n, stripes), (points, parts) in zip(p.parts, p.offsets, strict=True):
            bad = gpu.tables(raw, n)
            rows = n // stripes
            for start in range(0, rows, capacity):
                count = min(capacity, rows - start)
                threads = count * stripes * parts
                gpu.lib.gj_tile(
                    raw,
                    gpu.lut,
                    points,
                    self.scratch,
                    bad,
                    gpu.span,
                    start * stripes,
                    threads=threads,
                    group_size=min(64, threads),
                )
                w = self.scratch[: count * p.width].view(count, p.width)
                out[..., cursor : cursor + count].copy_(torch.nn.functional.linear(x, w))
                cursor += count
                self.maximum = max(self.maximum, torch.mps.driver_allocated_memory())
        return out if p.order is None else out.index_select(-1, p.order)
