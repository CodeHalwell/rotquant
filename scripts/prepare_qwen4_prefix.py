"""Stage a pinned Qwen4 decoder prefix for offline layer-wise replay on Colab."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import torch

from rotquant.checkpoint import _sha256
from scripts.audit_qwen4_moe import BASE, DIGEST, REVISION, _inventory, _sources
from scripts.qwen4_layer_context import ple_rows
from scripts.qwen4_router_inputs import EMBED, TOKENIZER

DATA = "c65a8d626c12b28dfac9116976effdc4e37b9b01ca64288690acd99e21751f2d"
SOURCE_TOKENIZER = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
PREFIX = "model.language_model.layers."
TABLE = "ple.ple_embedding.ngram_embedding.shard_"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def documents(inputs, tokenizer):
    """Decode the frozen C4 documents and re-tokenise with Qwen4's plain-text vocabulary."""
    from tokenizers import Tokenizer

    with zipfile.ZipFile(inputs) as z:
        data, source = z.read("data.json"), z.read("qwen/tokenizer.json")
    target = tokenizer.read_bytes()
    if (_sha(data), _sha(source), _sha(target)) != (DATA, SOURCE_TOKENIZER, TOKENIZER):
        raise ValueError("Unexpected C4 or tokenizer digest")
    before = Tokenizer.from_str(source.decode())
    after = Tokenizer.from_str(target.decode())
    records = []
    for split in ("calibration", "test"):
        for row in json.loads(data)["documents"][split][:8]:
            text = before.decode(row["input_ids"], skip_special_tokens=True)
            ids = after.encode(text, add_special_tokens=False).ids[:128]
            if row["domain"] != "c4" or len(ids) != 128:
                raise ValueError("Expected 128-token C4 windows")
            records.append({"split": split, "row": row["source_row"], "ids": ids})
    validate(records)
    return records


def validate(records):
    if len(records) != 16 or len({r["row"] for r in records}) != len(records):
        raise ValueError("Expected 16 disjoint C4 documents")
    if len({tuple(r["ids"]) for r in records}) != len(records):
        raise ValueError("Duplicate token windows")
    if [r["split"] for r in records] != ["calibration"] * 8 + ["test"] * 8:
        raise ValueError("Wrong calibration/test order")
    for r in records:
        if len(r["ids"]) != 128 or any(type(i) is not int or not 0 <= i < 248320 for i in r["ids"]):
            raise ValueError("Invalid token window")


def selected(inventory, layers):
    if not 1 <= layers < 40:
        raise ValueError("Need one router after the last optimised layer")
    for name, spec in inventory.items():
        if name == EMBED:
            yield name, spec
        elif name.startswith(PREFIX):
            layer, key = name.removeprefix(PREFIX).split(".", 1)
            if int(layer) < layers or (
                int(layer) == layers and (not key.startswith("mlp.") or key == "mlp.gate.weight")
            ):
                yield name, spec


def _download(path, spec):
    size = spec["stop"] - spec["start"]
    start = spec["start"]
    digest = hashlib.sha256()
    temp = path.with_suffix(".part")
    with temp.open("wb") as f:
        for a in range(start, start + size, 128 << 20):
            b = min(start + size, a + (128 << 20))
            span = f"{a}-{b - 1}"
            req = Request(
                f"{BASE}/{spec['shard']}?prefix={span}",
                headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"},
            )
            for attempt in range(6):
                try:
                    with urlopen(req, timeout=90) as r:
                        if (
                            r.status != 206
                            or r.headers.get("Content-Range", "").split("/")[0] != f"bytes {span}"
                        ):
                            raise ValueError("Wrong range response")
                        block = r.read(b - a + 1)
                        if len(block) != b - a:
                            raise ValueError("Truncated range")
                    break
                except (OSError, ValueError, EOFError):
                    if attempt == 5:
                        raise
                    time.sleep(2**attempt)
            digest.update(block)
            f.write(block)
    os.replace(temp, path)
    return digest.hexdigest()


def _file(cache, spec):
    return cache / f"{spec['shard']}.{spec['start']}.{spec['stop']}.bin"


def _check(path, spec, expected):
    if path.stat().st_size != spec["stop"] - spec["start"]:
        raise ValueError("Wrong tensor length")
    if _sha256(path) != expected:
        raise ValueError("Tensor checksum mismatch")


def _fetch(cache, item):
    name, spec = item
    path = _file(cache, spec)
    pin = path.with_suffix(".sha256")
    if pin.exists():
        digest = pin.read_text()
        _check(path, spec, digest)
    else:
        digest = _download(path, spec)
        pin.write_text(digest)
    return name, dict(**spec, sha256=digest)


def tensor(cache, spec, verify=True):
    path = _file(cache, spec)
    if spec["dtype"] == "BF16" and not path.exists() and path.with_suffix(".rqdf").exists():
        from scripts.qwen4_df11_cache import tensor as decode_tensor

        return decode_tensor(cache, spec)
    if verify:
        _check(path, spec, spec["sha256"])
    dtype = {"BF16": torch.bfloat16, "I64": torch.int64}[spec["dtype"]]
    size = (spec["stop"] - spec["start"]) // dtype.itemsize
    return torch.from_file(str(path), size=size, dtype=dtype).view(spec["shape"])


def _rows(cache, inventory, ids, *, verify=False):
    result = torch.empty((ids.numel(), 128), dtype=torch.bfloat16)
    shards = ids // 1250028
    for i in shards.unique().tolist():
        table = inventory[f"{PREFIX}1.{TABLE}{i}.weight"]
        if table["shape"] != [1250028, 128]:
            raise ValueError("Unexpected PLE shard")
        mask = shards == i
        # When verifying, consume the shard while its pages are still warm.
        result[mask] = tensor(cache, table, verify=verify)[ids[mask] % 1250028]
    return result


def _compact(cache, config, inventory, docs):
    from safetensors.torch import save_file

    rows = torch.tensor([i for r in docs for i in r["ids"]]).unique(sorted=True)
    state = {
        k.removeprefix(PREFIX + "1."): tensor(cache, s, False)
        for k, s in inventory.items()
        if k.startswith(PREFIX + "1.ple.") and s["dtype"] == "I64"
    }
    ids = ple_rows(config, 1, state, [r["ids"] for r in docs])
    subset = {
        "ple_row_ids": ids,
        "ple_row_weights": _rows(cache, inventory, ids),
        "ids": rows,
        "embeddings": tensor(cache, inventory[EMBED], False)[rows],
    }
    path = cache / "rows.safetensors"
    save_file(subset, path)
    return {"ple_rows": len(ids), "embedding_rows": len(rows), "sha256": _sha(path.read_bytes())}


def fetch(audit, records, cache, layers):
    validate(records)
    files, sizes = _sources(audit, False)
    config = json.loads(files["config.json"])["text_config"]
    specs = dict(selected(_inventory(files, sizes)[0], layers))
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "sources.json").exists():
        raise FileExistsError("Completed source cache")
    order = sorted(specs.items(), key=lambda kv: (TABLE in kv[0], kv[0]))
    print(
        f"fetching {len(order)} tensors, {sum(s['stop'] - s['start'] for _, s in order)} bytes",
        flush=True,
    )
    inventory = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, (name, spec) in enumerate(pool.map(lambda item: _fetch(cache, item), order), 1):
            inventory[name] = spec
            if i % 20 == 0:
                print(i, name, flush=True)
    rows = _compact(cache, config, inventory, records)
    output = {
        "revision": REVISION,
        "audit_sha256": DIGEST,
        "layers": layers,
        "config": config,
        "records": records,
        "inventory": inventory,
        "rows": rows,
        "source_data": DATA,
        "tokenizer": TOKENIZER,
    }
    with (cache / "sources.json").open("x") as f:
        json.dump(output, f, allow_nan=False)
    print("ready", rows, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--layers", type=int, default=8)
    args = parser.parse_args()
    if args.inputs:
        data = documents(args.inputs, args.tokenizer)
        with args.records.open("x") as f:
            json.dump(data, f)
    if args.cache:
        fetch(args.audit, json.loads(args.records.read_text()), args.cache, args.layers)


if __name__ == "__main__":
    main()
