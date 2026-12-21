"""Stage the pinned Glimmer teacher in model-addressable shards."""

import argparse
import hashlib
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts import glimmer_study as gl


def stage(root):
    p = root / "cache"
    p.mkdir(parents=True)
    ix = gl.hub.load("glimmer15")
    h = hashlib.sha256()
    checks = {}
    t = time.time()
    parts = [("head", 0, ix["data_offset"])]
    for i, a, b, names in gl.fetch.intervals(ix):
        if i >= 0:
            parts.append((str(i), a, b))
        else:
            for name in names:
                info = ix["tensors"][name]
                a = info["offset"]
                parts.append((name, a, a + info["bytes"]))
    cursor = 0
    with ThreadPoolExecutor(5) as pool:
        for k, a, b in parts:
            if a != cursor:
                raise ValueError("Index gap")
            step = 32 << 20
            f = p / (k + ".tmp")
            with f.open("xb") as out:
                q = deque()
                pos = a
                hh = hashlib.sha256()
                while pos < b or q:
                    while len(q) < 6 and pos < b:
                        n = min(b - pos, step)
                        q.append(pool.submit(gl.hub.read, ix, pos, n))
                        pos += n
                    raw = q.popleft().result()
                    if shutil.disk_usage(p).free < len(raw) + (7 << 30):
                        raise OSError("disk")
                    h.update(raw)
                    hh.update(raw)
                    out.write(raw)
                    cursor += len(raw)
            if cursor != b:
                raise ValueError("Incomplete range")
            f.rename(p / k)
            checks[k] = hh.hexdigest()
            print(
                k,
                b,
                round(time.time() - t, 1),
                round(shutil.disk_usage(p).free / (1 << 30), 2),
                flush=True,
            )
    if cursor != ix["bytes"] or h.hexdigest() != ix["sha256"]:
        raise ValueError("Teacher identity mismatch")
    gl.write(p.parent / "cache.json", {"hashes": checks, "sha256": h.hexdigest()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    stage(parser.parse_args().root)
