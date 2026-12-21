"""Cache Glimmer key/value projections and the vocabulary head at fixed width."""

from collections import deque
from copy import copy

from scripts import glimmer_compact as compact
from scripts import glimmer_jump as jump
from scripts import glimmer_pairs as pairs


def selected(name):
    return name == "output.weight" or name.endswith((".attn_k.weight", ".attn_v.weight"))


def partition(reader, fast):
    result = copy(reader)
    result.packets = {k: v for k, v in reader.packets.items() if selected(k[0]) == fast}
    return result


class Hybrid(jump.Prefetch):
    """Decode K/V and the head once. Keep the remaining matrices on the rANS path."""

    def __init__(self):
        super().__init__(6)
        self.fast = compact.Arena()

    def reserve(self, reader):
        self.plan = deque(selected(k[0]) for k in reader.packets)
        super().reserve(partition(reader, False))
        self.fast.reserve(partition(reader, True))

    def projection(self, frames, width, perm):
        if self.plan.popleft():
            return self.fast.projection(frames, width, perm)
        return super().projection(frames, width, perm)

    def dot(self, p, x):
        if isinstance(p, compact.CompactProjection):
            return self.fast.dot(p, x)
        return super().dot(p, x)

    def expand(self, p):
        if isinstance(p, compact.CompactProjection):
            return self.fast.expand(p)
        return super().expand(p)


class PairHybrid(pairs.Pairs):
    """Use the same fast cache with two-symbol rANS in the other projections."""

    def __init__(self):
        super().__init__(6)
        self.fast = compact.Arena()

    def load_cache(self, reader, monitor):
        layout = partition(reader, True)
        self.fast.reserve(layout)
        # Decode these first so temporary unpacking does not coincide with
        # the last large rANS allocation.
        for name, row in layout.packets:
            width = reader.index["tensors"][name]["shape"][0]
            frames = list(reader.read(name, row))
            yield (name, row), self.fast.projection(frames, width, reader.perm.get(name))
        if self.fast.sizes or self.fast.remaining:
            raise ValueError("Incomplete fast cache")
        yield from super().load_cache(partition(reader, False), monitor)

    def dot(self, p, x):
        if isinstance(p, compact.CompactProjection):
            return self.fast.dot(p, x)
        return super().dot(p, x)

    def expand(self, p):
        if isinstance(p, compact.CompactProjection):
            return self.fast.expand(p)
        return super().expand(p)
