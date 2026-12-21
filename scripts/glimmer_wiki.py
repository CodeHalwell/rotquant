"""Revision-pinned, article-disjoint Glimmer multilingual windows from Wikimedia."""

import argparse
import io
import json
import sqlite3
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from rotquant.eval.holdouts import record_development
from scripts import glimmer_languages as lang
from scripts import glimmer_study as gl

REV = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
WIKI = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/" + REV + "/"
SHARDS = dict(
    zip(
        ("en", "es", "fr", "hi", "ar", "ru", "zh", "ja"), (41, 13, 17, 2, 7, 21, 6, 15), strict=True
    )
)
CAL = 256
DEV = 64
PANEL = 256
LENGTH = 64


class Remote(io.RawIOBase):
    """Read only selected row groups, checking byte intervals and avoiding large local shards."""

    def __init__(self, name):
        self.name = name
        self.pos = 0
        self.length = None
        if self.read(4) != b"PAR1":
            raise ValueError("Invalid parquet header")
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.length)[whence] + offset
        if not 0 <= pos <= self.length:
            raise ValueError("Invalid offset")
        self.pos = pos
        return pos

    def read(self, n=-1):
        if self.length is not None:
            n = min(self.length - self.pos, n) if n >= 0 else self.length - self.pos
        if n == 0:
            return b""
        if not 0 < n <= 64 << 20:
            raise ValueError("Unexpected row group size")
        part = f"{self.pos}-{self.pos + n - 1}"
        req = urllib.request.Request(
            WIKI + self.name, headers={"Range": "bytes=" + part, "Accept-Encoding": "identity"}
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=65) as response:
                    interval = response.headers.get("Content-Range", "")
                    if response.status != 206 or not interval.startswith("bytes " + part + "/"):
                        raise ValueError("Wrong Wikimedia range")
                    total = int(interval.split("/")[-1])
                    if self.length is not None and self.length != total:
                        raise ValueError("Changed size")
                    self.length = total
                    data = response.read(n + 1)
                    if len(data) != n:
                        raise OSError("Incomplete response")
                    self.pos += n
                    return data
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)


def fetch(root, code, number, cycle=0):
    import pyarrow.parquet as pq

    n = SHARDS[code]
    name = f"20231101.{code}/train-{(n // 3 + number) % n:05}-of-{n:05}.parquet"
    path = root / f"{code}-{number}.json"
    if path.exists():
        if json.loads(path.read_bytes()).get("cycle", 0) != cycle:
            raise ValueError("Different Wikipedia cycle in this directory")
        return
    with Remote(name) as stream:
        pf = pq.ParquetFile(stream)
        if not 0 <= cycle < pf.num_row_groups:
            raise ValueError("No fresh row group")
        start = (pf.num_row_groups * (number * 2 + 1)) // 4
        # Some consecutive groups are dominated by stubs. After the local
        # search, sample spaced groups in the same shard before giving up.
        offsets = list(range(cycle, min(cycle + 12, pf.num_row_groups)))
        if cycle:
            offsets.extend(
                dict.fromkeys(
                    (cycle + j * pf.num_row_groups // 13) % pf.num_row_groups for j in range(1, 13)
                )
            )
        for offset in dict.fromkeys(offsets):
            i = (start + offset) % pf.num_row_groups
            table = pf.read_row_group(i, columns=["id", "title", "text"], use_threads=False)
            docs = []
            for row in table.to_pylist():
                text = row["text"].strip()
                if len(text) < 350:
                    continue
                docs.append([row["id"], row["title"], gl.sf.sha(text.encode()), text[:1000]])
            if cycle == 0 or len(docs) >= 128:
                break
        else:
            raise ValueError("Insufficient eligible articles")
        result = {"revision": REV, "path": name, "group": i, "records": docs}
        if cycle:
            result["cycle"] = cycle
        gl.write(path, result)
        print(code, number, len(docs), flush=True)


def title_key(title):
    text = " ".join(unicodedata.normalize("NFKC", title).casefold().split())
    return gl.sf.sha(("wiki/title/" + text).encode())


def prepare(folder, cycle=0):
    root = folder / "wiki"
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                lambda args: fetch(root, *args, cycle=cycle),
                [(c, i) for i in range(2) for c in SHARDS],
            )
        )
    with sqlite3.connect("file:" + gl.LEDGER + "?mode=ro", uri=True) as db:
        seen = {r[0] for r in db.execute("SELECT digest FROM seen")}
    header = (folder / "cache/head").read_bytes()
    rows = []
    pins = {}
    for code, language in zip(SHARDS, lang.LANGS, strict=True):
        for number in range(2):
            p = root / f"{code}-{number}.json"
            raw = json.loads(p.read_bytes())
            if raw["revision"] != REV:
                raise ValueError("Unpinned data")
            pins[p.name] = {"file": raw["path"], "group": raw["group"], "sha256": gl.ev.digest(p)}
            records = sorted(
                raw["records"], key=lambda r: gl.sf.sha(f"glimmer-wiki-1/{code}/{r[0]}".encode())
            )
            records = records[:256]
            tokens = lang.tokenize(header, [r[-1].encode() for r in records])
            pool = []
            for (article, title, digest, _), ids in zip(records, tokens, strict=True):
                if len(ids) < LENGTH:
                    continue
                seq = ids[:LENGTH]
                doc = {
                    "lang": language,
                    "article": article,
                    "file": p.name,
                    "source": digest,
                    "passage": gl.sf.sha(f"wiki/{code}/{article}".encode()),
                    "title": title_key(title),
                    "window": gl.sf.sha(np.asarray(seq, dtype="<i8").tobytes()),
                }
                if seen.intersection(keys([doc])):
                    continue
                seen.update(keys([doc]))
                pool.append((doc, seq))
            rows.append(pool)
    blocks = {}
    for split, n, parity in [
        ("calibration", CAL, None),
        ("selection", DEV, None),
        ("A", PANEL, 0),
        ("B", PANEL, 1),
    ]:
        docs = []
        ids = []
        for i in range(n):
            k = 2 * (i % 8) + (parity if parity is not None else (i // 8) % 2)
            if not rows[k]:
                raise ValueError(f"Insufficient fresh data in pool {k}")
            doc, row = rows[k].pop(0)
            docs.append(doc)
            ids.append(row)
        blocks[split] = {"documents": docs, "ids": ids}
    for split in ("calibration", "selection"):
        record_development(
            gl.LEDGER, development=keys(blocks[split]["documents"]), run_id=f"{folder}/{split}"
        )
    gl.write(folder / "wiki.json", {"revision": REV, "pins": pins, "blocks": blocks})


def keys(docs):
    return [d[k] for d in docs for k in ("source", "passage", "window", "title")]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cycle", type=int, default=0)
    args = p.parse_args()
    prepare(args.folder, args.cycle)
