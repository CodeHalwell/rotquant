"""Load one independently coded embedding row at a time from the verified Glimmer file."""

import hashlib
import itertools
import struct
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from scripts import glimmer_metal as gm
from scripts import glimmer_metal_pack as pack


@dataclass
class Tile:
    start: int
    prefix: bytes
    meta: bytes
    offsets: np.ndarray
    checks: bytes
    width: int

    @property
    def nbytes(self):
        return len(self.prefix) + len(self.meta) + self.offsets.nbytes + len(self.checks)

    @classmethod
    def build(cls, frame, start, width):
        n, stripe, bits = gm.inspect_packet(frame, width)
        if stripe * 256 != width or bits != 18:
            raise ValueError("Need one 18-bit metadata stripe per embedding row")
        meta, index = struct.unpack_from("<II", frame, 20)
        offsets = np.frombuffer(frame, "<u4", n // stripe + 1, index).copy()
        buf = memoryview(frame)
        checks = b"".join(hashlib.sha256(buf[a:b]).digest() for a, b in itertools.pairwise(offsets))
        return cls(start, bytes(buf[:meta]), bytes(buf[meta:index]), offsets, checks, width)

    def row(self, source, i):
        if not 0 <= i < len(self.offsets) - 1:
            raise ValueError("Invalid embedding index")
        a, b = map(int, self.offsets[i : i + 2])
        source.seek(self.start + a)
        payload = source.read(b - a)
        if hashlib.sha256(payload).digest() != self.checks[i * 32 : i * 32 + 32]:
            raise ValueError("Changed embedding row")
        groups = self.width // 256
        bits = groups * 18
        begin, shift = divmod(i * bits, 8)
        part = self.meta[begin : begin + (bits + shift + 7) // 8]
        value = (int.from_bytes(part, "little") >> shift) & ((1 << bits) - 1)
        frame = bytearray(self.prefix)
        frame += value.to_bytes(4 * ((bits + 31) // 32), "little")
        index = len(frame)
        struct.pack_into("<I", frame, 4, groups)
        struct.pack_into("<II", frame, 24, index, index + 8)
        frame += struct.pack("<II", index + 8, index + 8 + len(payload))
        return frame + payload


class Lookup:
    def __init__(self, reader):
        self.path = reader.path
        self.width = reader.index["tensors"]["token_embd.weight"]["shape"][0]
        self.tiles = {}
        self.gpu = gm.Metal()
        self.hot = OrderedDict()
        for key, packets in reader.packets.items():
            name, row = key
            if name == "token_embd.weight":
                ((start, _, _),) = packets
                (raw,) = reader.read(name, row)
                self.tiles[row] = Tile.build(raw, start, self.width)

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.tiles.values())

    def __call__(self, token):
        if not 0 <= token < 202048:
            raise ValueError("Unknown embedding")
        if token not in self.hot:
            row = token // pack.TILE * pack.TILE
            with self.path.open("rb", buffering=0) as f:
                frame = self.tiles[row].row(f, token - row)
            self.hot[token] = self.gpu.run(frame, self.width).flatten()
            if len(self.hot) > 32:
                self.hot.popitem(last=False)
        self.hot.move_to_end(token)
        return self.hot[token]
