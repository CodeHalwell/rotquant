"""Resident byte-rANS Metal decoding with one shared CDF table and deferred checks."""

from dataclasses import dataclass

import numpy as np
import torch

from scripts import glimmer_metal as gm


@dataclass
class Resident:
    parts: list
    order: torch.Tensor | None
    width: int

    @property
    def nbytes(self):
        return sum(raw.nbytes for raw, _, _ in self.parts) + (
            0 if self.order is None else self.order.nbytes
        )


class Entropy(gm.Metal):
    def __init__(self):
        super().__init__()
        self.errors = []

    def upload(self, frame):
        return torch.from_numpy(np.frombuffer(frame, "u1").copy()).to("mps")

    def projection(self, frames, width, perm):
        parts = []
        for frame in frames:
            n, stripe, _ = gm.inspect_packet(frame, width)
            raw = self.upload(frame)
            parts.append((raw, n // stripe, width // (stripe * 256)))
        return Resident(parts, None if perm is None else perm.to("mps", torch.int32), width)

    def start(self, raw, threads):
        self.lib.gl_tables(raw, self.lut, threads=512, group_size=64)
        bad = torch.empty(threads, dtype=torch.int32, device="mps")
        self.errors.append(bad)
        return bad

    def check(self):
        if self.errors:
            failed = torch.cat(self.errors).any().item()
            self.errors.clear()
            if failed:
                raise ValueError("Invalid resident rANS terminal state")

    def dot(self, p, x):
        if x.shape != (p.width,) or x.dtype != torch.float32:
            raise ValueError("Invalid input")
        parts = []
        for raw, n, stripes in p.parts:
            bad = self.start(raw, n)
            y = torch.empty(n, dtype=torch.float32, device="mps")
            self.lib.gl_dot(
                raw,
                self.lut,
                y,
                bad,
                x.contiguous().to("mps"),
                p.width,
                threads=n,
                group_size=min(64, n),
            )
            parts.append(y if stripes == 1 else y.view(-1, stripes).sum(1))
        out = parts[0] if len(parts) == 1 else torch.cat(parts)
        return out if p.order is None else out.index_select(0, p.order)

    def expand(self, p):
        parts = []
        for raw, n, stripes in p.parts:
            bad = self.start(raw, n)
            w = torch.empty((n // stripes, p.width), device="mps", dtype=torch.float32)
            self.lib.gl_decode(raw, self.lut, w, bad, threads=n, group_size=min(64, n))
            parts.append(w)
        self.check()
        out = parts[0] if len(parts) == 1 else torch.cat(parts)
        return out if p.order is None else out.index_select(0, p.order)

    def embedding(self, p, row):
        if len(p.parts) != 1 or p.order is not None:
            raise ValueError("Invalid embedding layout")
        ((raw, n, stripes),) = p.parts
        if not 0 <= row < n // stripes:
            raise ValueError("Invalid embedding row")
        bad = self.start(raw, stripes)
        y = torch.empty(p.width, device="mps", dtype=torch.float32)
        self.lib.gl_lookup(
            raw, self.lut, y, bad, row * stripes, threads=stripes, group_size=stripes
        )
        return y


class Slabs(Entropy):
    """Place streams in aligned slices of a few exact-sized Metal allocations."""

    def reserve(self, reader):
        self.sizes = []
        count = 0
        for packets in reader.packets.values():
            for _, length, _ in packets:
                padded = (length + 255) & ~255
                if count + padded > 1 << 30:
                    self.sizes.append(count)
                    count = 0
                count += padded
        self.sizes.append(count)
        self.slab = None
        self.cursor = 0

    def upload(self, frame):
        n = len(frame)
        if self.slab is None or self.cursor == self.slab.numel():
            self.slab = torch.empty(self.sizes.pop(0), device="mps", dtype=torch.uint8)
            self.cursor = 0
        if self.cursor + n > self.slab.numel():
            raise ValueError("Unexpected frame size")
        dst = self.slab[self.cursor : self.cursor + n]
        dst.copy_(torch.from_numpy(np.frombuffer(frame, "u1").copy()))
        self.cursor += (n + 255) & ~255
        return dst
