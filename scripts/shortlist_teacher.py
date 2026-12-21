"""Teacher-guided gate, up and down scale repair with iterative packed codes."""

import re
import sqlite3
import subprocess
import sysconfig
from pathlib import Path

import torch

from scripts import shortlist_multipass as mp
from scripts import shortlist_stream_codec as codec

PANEL, TOTAL, ARMS, PAIRS, LOOP = mp.PANEL, mp.TOTAL, mp.ARMS, mp.PAIRS, mp.LOOP
collect, choose, evaluate, merge = mp.collect, mp.choose, mp.evaluate, mp.merge
SOURCE = "CPython, CMake and rendered system manuals"


def policy(key):
    return {
        **mp.policy(key),
        "version": "teacher-1",
        "minimum_bytes": [3000, 1500, 4000],
        "teacher_sha256": mp.ev.digest(Path(__file__)),
        "scalar_sha256": mp.ev.digest(codec.SOURCE),
    }


def documents(key):
    with sqlite3.connect("file:runs/holdouts.sqlite3?mode=ro", uri=True) as db:
        used = {r[0] for r in db.execute("select digest from seen")}
    groups = []
    for root, ext, n, minimum in [
        (Path(sysconfig.get_path("stdlib")), "py", TOTAL // 2, 3000),
        (Path("/opt/homebrew/share/cmake/Help"), "rst", TOTAL // 4, 1500),
        (Path("/usr/share/man/man1"), "1", TOTAL // 4, 4000),
    ]:
        group = []
        for p in sorted(
            root.rglob("*." + ext),
            key=lambda p: mp.ex.sf.sha((key + "/teacher1/" + str(p.relative_to(root))).encode()),
        ):
            if (
                "site-packages" in p.parts
                or "encodings" in p.parts
                or not p.is_file()
                or p.stat().st_size <= minimum
            ):
                continue
            h = mp.ev.digest(p)
            if h not in used and (ext != "1" or len(render(p, p.read_bytes())) >= 2000):
                group.append(p)
                used.add(h)
            if len(group) == n:
                break
        if len(group) != n:
            raise ValueError(f"Exhausted {root}")
        groups.append(group)
    py, cm, manual = groups
    return [p for row in zip(cm, py[::2], manual, py[1::2], strict=True) for p in row]


def render(path, data):
    if path.suffix != ".1":
        return data
    result = subprocess.run(
        ["/usr/bin/mandoc", "-Tascii"], input=data, capture_output=True, check=True
    )
    return re.sub(rb".\x08", b"", result.stdout)


def improves(before, after, w, train):
    delta = ((before.square() - after.square()) * w.square()).sum(1)
    return bool(delta[:train].sum() > 0 and delta[train:].sum() > 0)


class Recovery(mp.Recovery):
    def refine(self, net, records, plans, variants, flat, routes, original, ident, coder, pool):
        # Establish the existing down-only result as a per-expert fallback.
        modes = dict(variants)
        super().refine(net, records, plans, variants, flat, routes, original, ident, coder, pool)

        @torch.inference_mode()
        def one(j):
            take, w = routes[j]
            train = int((take < len(flat) * 3 // 4).sum())
            label = plans[1][j]
            mode = modes[label]
            if not any(mode[:-1]) or train < 6 or len(take) - train < 2:
                return
            x = flat.index_select(0, take)
            mats = original(j)
            _, payload, gains = records[j]
            frames = payload[plans[2][j]].copy()

            def decode(i, frame):
                return coder.transcode(frame, mode[i], ident(i, j), shape=tuple(mats[i, 0].shape))[
                    0
                ]

            for i, frame in frames.items():
                mats[i, mode[i]] = decode(i, frame)
            y = mp.ex.activation(net, x, mats, [0] * len(mode))
            before = y - mp.ex.activation(net, x, mats, mode)
            down = len(mode) - 1
            changed = False

            def update(i, features, teacher):
                b = mode[i]
                frame = mp.distill.fit_down(
                    features, teacher, w, mats[i, b], frames[i], b, train, coder, ident(i, j)
                )
                if frame is None:
                    return False
                frames[i] = frame
                mats[i, b] = decode(i, frame)
                return True

            for i in range(down):
                if mode[i]:
                    changed |= update(i, x, x @ mats[i, 0].T)
            if not changed:
                return
            if mode[down]:
                if down == 1:
                    g, u = (x @ mats[0, mode[0]].T).chunk(2, -1)
                else:
                    g, u = (x @ mats[i, mode[i]].T for i in range(2))
                update(down, net.activation(g, u), y)
            if improves(before, y - mp.ex.activation(net, x, mats, mode), w, train):
                tag = "fit_" + label
                payload[tag] = frames
                gains.add(tag)
                for plan in plans[2:]:
                    plan[j] = tag
                return 1

        accepted = sum(v or 0 for v in pool.map(one, range(len(records))))
        print("upstream", self.layers[-1], accepted, flush=True)
