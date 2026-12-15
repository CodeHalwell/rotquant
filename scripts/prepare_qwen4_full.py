"""Fetch the complete pinned 40-block Qwen4 language model, without vision or MTP."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts import prepare_qwen4_prefix as prep
from scripts.audit_qwen4_moe import BASE, DIGEST, REVISION, _inventory, _sources
from scripts.qwen4_router_inputs import TOKENIZER, _get

TEXT = "model.language_model."
HEAD = "lm_head.weight"
TOTAL = 111_036_131_864


def select(inventory):
    tensors = {k: s for k, s in inventory.items() if k.startswith(TEXT) or k == HEAD}
    if sum(s["stop"] - s["start"] for s in tensors.values()) != TOTAL:
        raise ValueError("Expected complete text weights for the audited revision")
    if sum(prep.TABLE in k for k in tensors) != 128 or any(
        f"{prep.PREFIX}{i}.mlp.experts.{role}_proj" not in tensors
        for i in range(40)
        for role in ("gate_up", "down")
    ):
        raise ValueError("Incomplete expert or n-gram coverage")
    return tensors


def _publish(dst, data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    if dst.exists():
        if dst.read_bytes() != raw:
            raise ValueError("Input plan changed")
        return
    stage = dst.with_suffix(".tmp")
    stage.write_bytes(raw)
    stage.replace(dst)


def _fetch_chunk(cache, specs, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (name, spec) in enumerate(pool.map(lambda item: prep._fetch(cache, item), specs), 1):
            if not i % 32 or i == len(specs):
                print("read", i, "/", len(specs), name, flush=True)
            yield name, spec


def prepare(audit, records, cache, workers=8):
    docs = json.loads(records.read_bytes())
    prep.validate(docs)
    files, sizes = _sources(audit, False)
    config = json.loads(files["config.json"])["text_config"]
    specs = select(_inventory(files, sizes)[0])
    if not 1 <= workers <= 12:
        raise ValueError("Expected 1–12 download workers")
    cache.mkdir(exist_ok=True, parents=True)
    if (cache / "sources.json").exists():
        raise FileExistsError("A completed source cache already exists")
    tokenizer = cache / "tokenizer.json"
    if not tokenizer.exists():
        tok = _get(f"{BASE}/tokenizer-compat/tokenizer.json")
        if prep._sha(tok) != TOKENIZER:
            raise ValueError("Tokenizer failed verification")
        tokenizer.write_bytes(tok)
    if prep._sha(tokenizer.read_bytes()) != TOKENIZER:
        raise ValueError("Wrong tokenizer revision")
    common = {
        "revision": REVISION,
        "audit_sha256": DIGEST,
        "layers": 40,
        "config": config,
        "records": docs,
        "source_data": prep.DATA,
        "tokenizer": TOKENIZER,
    }
    items = sorted(specs.items(), key=lambda kv: (kv[1]["shard"], kv[1]["start"]))
    inventory = {}
    for table in (True, False):
        batch = [v for v in items if (prep.TABLE in v[0]) == table]
        print(
            "reading",
            len(batch),
            "tensors",
            sum(v[1]["stop"] - v[1]["start"] for v in batch),
            "bytes",
            flush=True,
        )
        inventory.update(_fetch_chunk(cache, batch, workers))
        if table:
            _publish(cache / "table.json", dict(**common, inventory=inventory))
    rows = prep._compact(cache, config, inventory, docs)
    _publish(cache / "sources.json", dict(**common, inventory=inventory, rows=rows))
    print("verified", len(inventory), TOTAL, rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("audit", "records", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    prepare(**vars(parser.parse_args()))
