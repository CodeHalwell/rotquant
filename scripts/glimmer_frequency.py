"""Rank common vocabulary rows with language-balanced, separate Wikipedia observations."""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

from rotquant.eval.holdouts import record_development
from scripts import glimmer_confidence as study
from scripts import glimmer_study as gl
from scripts import glimmer_vocab as vocab
from scripts import glimmer_wiki as wiki
from scripts.verify_shortlist_experts import require


def rank(freq, cut=65536):
    if freq.shape != (8, 202048) or not (freq >= 0).all() or not (freq.sum(1) > 0).all():
        raise ValueError("Bad multilingual histogram")
    # A token frequent in one language should still compete with shared words.
    rate = freq[:, : vocab.pack.END] / freq.sum(1, keepdims=True)
    prior = 1 / (1 + np.arange(vocab.pack.END) / 10000)
    score = rate.sum(0) + rate.max(0) + prior * 2e-5
    score[:8192] = np.inf
    keep = np.zeros(len(score), dtype=bool)
    keep[np.argsort(-score, kind="stable")[:cut]] = True
    return keep


def collect(root, prior, results):
    source = json.loads((prior / "wiki.json").read_bytes())
    current = json.loads((root / "wiki.json").read_bytes())
    train, test = study.validate(current)
    protected = set(wiki.keys(train + test))
    with sqlite3.connect("file:" + gl.LEDGER + "?mode=ro", uri=True) as db:
        seen = {r[0] for r in db.execute("SELECT digest FROM seen")} | protected
    header = (root / "cache/head").read_bytes()
    counts = []
    records = []
    for code in wiki.SHARDS:
        texts = []
        candidates = []
        for number in range(2):
            path = prior / "wiki" / f"{code}-{number}.json"
            require(gl.ev.digest(path) == source["pins"][path.name]["sha256"], "changed corpus")
            for article, title, digest, text in json.loads(path.read_bytes())["records"]:
                aliases = [
                    digest,
                    gl.sf.sha(f"wiki/{code}/{article}".encode()),
                    wiki.title_key(title),
                ]
                if seen.isdisjoint(aliases):
                    candidates.append(aliases)
                    texts.append(text.encode())
        tokens = wiki.lang.tokenize(header, texts)
        ids = []
        n = 0
        for keys, seq in zip(candidates, tokens, strict=True):
            if len(seq) < 64:
                continue
            aliases = [*keys, gl.sf.sha(np.asarray(seq[:64], "<i8").tobytes())]
            if seen.isdisjoint(aliases):
                ids.extend(seq)
                records.append(aliases)
                n += 1
                seen.update(aliases)
        require(n >= 128, "Insufficient independent development data")
        counts.append(np.bincount(ids, minlength=202048))
        print(code, n, len(ids), flush=True)
    freq = np.asarray(counts, dtype="<i4")
    keys = [key for doc in records for key in doc]
    require(protected.isdisjoint(keys) and len(set(keys)) == len(keys), "overlap")
    record_development(gl.LEDGER, development=keys, run_id=f"{root}/frequency")
    mask = rank(freq)
    old = np.unpackbits(
        np.frombuffer((results / "mapping.bin").read_bytes(), "u1"), bitorder="little"
    ).astype(bool)
    dev = source["blocks"]["selection"]["ids"]
    info = {
        "documents": len(records),
        "tokens": freq.sum(1).tolist(),
        "overlap": len(protected.intersection(keys)),
        "changed": int((old & ~mask).sum()),
        "old": vocab.coverage(old, dev),
        "new": vocab.coverage(mask, dev),
    }
    with (root / "frequency.npz").open("xb") as f:
        np.savez_compressed(f, freq=freq, records=np.array(records, dtype="S64"))
    info.update(proof=gl.ev.digest(root / "frequency.npz"))
    with (root / "mapping.bin").open("xb") as f:
        f.write(np.packbits(mask, bitorder="little").tobytes())
    info["mapping"] = gl.ev.digest(root / "mapping.bin")
    gl.write(root / "frequency.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "prior", "results"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    collect(a.root, a.prior, a.results)
