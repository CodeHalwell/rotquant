"""Joint recovery with extra choices for gate, up and down projections."""

import math
from pathlib import Path

from scripts import shortlist_joint as joint

ARMS = joint.ARMS
PAIRS = joint.PAIRS
PANEL = joint.PANEL
TOTAL = joint.TOTAL
MINIMUM = 1000
evaluate = joint.evaluate
choose = joint.choose
merge = joint.merge


def policy(key):
    return {
        **joint.policy(key),
        "version": "joint-2",
        "minimum_bytes": MINIMUM,
        "protection_sha256": joint.ev.digest(Path(__file__)),
    }


class Recovery(joint.Recovery):
    def variants(self, layer):
        modes = super().variants(layer)
        if self.key == "lfm":
            modes.update(
                gate_low=(2, 3, 3), up_low=(3, 2, 3), gate_down_low=(2, 3, 2), up_down_low=(3, 2, 2)
            )
        else:
            modes.update(keep_down=(2, 0))
        return modes

    def plans(self, layer, records, nominal, facts):
        full = sum(t["bytes"] - math.prod(t["shape"]) // 128 * 50 for t in facts)
        if self.key == "lfm":
            pct = 79 if layer < 16 else 102
        else:
            pct = 101 if layer < 18 else 105
        target = joint.ex.allocate([r[0] for r in records], full * pct // 100)
        return [["original"] * len(records)] + [target.copy() for _ in ARMS[1:]]
