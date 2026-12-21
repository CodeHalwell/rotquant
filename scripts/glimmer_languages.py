"""Disjoint, revision-pinned Belebele passage windows for Glimmer."""

import argparse
import json
import sqlite3
import struct
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from scripts import glimmer_study as gl

REVISION = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
LANGS = (
    "eng_Latn",
    "spa_Latn",
    "fra_Latn",
    "hin_Deva",
    "arb_Arab",
    "rus_Cyrl",
    "zho_Hans",
    "jpn_Jpan",
)
LENGTH = 64
LLAMA = Path("/opt/homebrew/opt/llama.cpp")
TOKEN = gl.hub.ROOT / "native/glimmer_tokens.cpp"


def tokenize(header, texts):
    ix = gl.hub.load(gl.KEY)
    gl.validate(header, ix)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "batch"
        model = Path(tmp) / "tokens.gguf"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-I",
                str(LLAMA / "include"),
                "-I",
                "/opt/homebrew/opt/ggml/include",
                str(TOKEN),
                "-L",
                str(LLAMA / "lib"),
                "-lllama",
                "-Wl,-rpath," + str(LLAMA / "lib"),
                "-o",
                str(exe),
            ],
            check=True,
        )
        with model.open("xb") as f:
            f.write(header)
            f.truncate(ix["bytes"])
        data = b"".join(struct.pack("<I", len(b)) + b for b in texts)
        result = subprocess.run(
            [str(exe), str(model)],
            input=data,
            capture_output=True,
            check=True,
        )
        buf = np.frombuffer(result.stdout, "<i4")
        pos = 0
        ids = []
        for _ in texts:
            n = int(buf[pos])
            pos += 1
            ids.append(buf[pos : pos + n].tolist())
            pos += n
        if pos != len(buf):
            raise ValueError("Invalid token stream")
        return ids


def passage_id(link):
    return gl.sf.sha(("facebook/belebele/" + link).encode())


def windows(root, header, count):
    if count % len(LANGS):
        raise ValueError("Unbalanced languages")
    with sqlite3.connect("file:" + gl.LEDGER + "?mode=ro", uri=True) as db:
        seen = {v[0] for v in db.execute("SELECT digest FROM seen")}
    records = []
    pins = {}
    for lang in LANGS:
        path = root / (lang + ".jsonl")
        if not path.exists():
            raw = urllib.request.urlopen(
                f"https://huggingface.co/datasets/facebook/belebele/resolve/{REVISION}/data/{lang}.jsonl",
                timeout=60,
            ).read()
            path.open("xb").write(raw)
        data = path.read_bytes()
        pins[lang] = gl.sf.sha(data)
        unique = {}
        for row in map(json.loads, data.splitlines()):
            if row["dialect"] != lang:
                raise ValueError("Language mismatch")
            link = row["link"]
            text = row["flores_passage"].strip().encode()
            if unique.setdefault(link, text) != text:
                raise ValueError("Nonunique passage ID")
        if len(unique) != 488:
            raise ValueError("Incomplete Belebele")
        records.extend((lang, link, text) for link, text in unique.items())
    tokens = tokenize(header, [r[2] for r in records])
    pools = {l: [] for l in LANGS}
    for (lang, link, text), ids in zip(records, tokens, strict=True):
        if len(ids) >= LENGTH:
            pools[lang].append(
                (
                    gl.sf.sha(("rq115/" + lang + link).encode()),
                    passage_id(link),
                    gl.sf.sha(text),
                    ids,
                )
            )
    print("available", {k: len(v) for k, v in pools.items()})
    for v in pools.values():
        v.sort(reverse=True)
    docs = []
    batch = []
    for j in range(count):
        lang = LANGS[j % len(LANGS)]
        while pools[lang]:
            _, key, src, ids = pools[lang].pop()
            if key in seen or src in seen:
                continue
            row = ids[:LENGTH]
            digest = gl.sf.sha(np.asarray(row, dtype="<i8").tobytes())
            if digest in seen:
                continue
            seen.update((src, key, digest))
            docs.append({"lang": lang, "source": src, "passage": key, "window": digest})
            batch.append(row)
            break
        else:
            raise ValueError("Insufficient fresh documents")
    return {"revision": REVISION, "pins": pins, "ids": batch, "documents": docs}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--count", type=int, default=224)
    args = p.parse_args()
    root = args.folder / "raw"
    root.mkdir(exist_ok=True)
    gl.write(
        args.folder / "windows.json",
        windows(root, (args.folder / "cache/head").read_bytes(), args.count),
    )
