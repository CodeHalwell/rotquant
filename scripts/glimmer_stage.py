"""Stage pinned Q4 auxiliary tensors and optionally the Glimmer layers."""

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts import glimmer_study as gl


def stage(root, receipt):
    ix = gl.hub.load(gl.KEY)
    meta = json.loads(receipt.read_bytes())
    if meta["sha256"] != ix["sha256"] or any(str(i) not in meta["hashes"] for i in range(52)):
        raise ValueError("Wrong teacher inventory")
    dest = root / "cache"
    dest.mkdir(parents=True)
    gl.write(root / "cache.json", meta)
    for name in ("head", "output_norm.weight", "token_embd.weight", "output.weight"):
        if name == "head":
            start, size = 0, ix["data_offset"]
        else:
            info = ix["tensors"][name]
            start, size = info["offset"], info["bytes"]
        if shutil.disk_usage(root).free < (9 << 30) + size:
            raise OSError("Disk reserve")
        data = gl.fetch.read_span(ix, start, start + size)
        if gl.sf.sha(data) != meta["hashes"][name]:
            raise ValueError("Wrong source shard")
        with (dest / name).open("xb") as stream:
            stream.write(data)
        del data


def stage_layers(root):
    """Verify existing layers and publish new ones only after a full digest check."""
    from scripts import glimmer_eleven as eleven

    with ThreadPoolExecutor(2) as pool:
        cache = eleven.Teacher(root, pool)
        for i in range(52):
            path = root / "cache" / str(i)
            digest = cache.meta["hashes"][str(i)]
            if path.is_symlink() or path.parent.is_symlink():
                raise ValueError("Linked staging path")
            if path.exists():
                if gl.ev.digest(path) != digest:
                    raise ValueError("Wrong staged layer")
                continue
            if shutil.disk_usage(root).free < 12 << 30:
                raise OSError("Disk reserve")
            for attempt in range(4):
                try:
                    data = cache(root, str(i))
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
                    cache = eleven.Teacher(root, pool)
            if gl.sf.sha(data) != digest:
                raise ValueError("Wrong source layer")
            temporary = path.with_suffix(".part")
            with temporary.open("xb") as f:
                f.write(data)
            os.link(temporary, path)
            temporary.unlink()
            print(i, len(data), shutil.disk_usage(root).free, flush=True)
            del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--layers", action="store_true")
    args = parser.parse_args()
    stage(args.root, args.receipt)
    if args.layers:
        stage_layers(args.root)
