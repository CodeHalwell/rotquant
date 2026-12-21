"""Independent BF16 MoE calibration on local, disjoint train and development passages."""

import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_recover as rec
from scripts import qwen4_source_train as tr

WIKI = "57947bc7b58df4b19662c0609cc30651bc84328dab5fd588860b752072911789"
CODE = (
    "ggml/src/ggml-quants.c",
    "src/llama-batch.cpp",
    "gguf-py/gguf/gguf_reader.py",
    "convert_hf_to_gguf.py",
    "src/llama-model.cpp",
    "src/llama-sampler.cpp",
)
FIT = 96
SELECT = 8
WIDTH = 128
ROWS = FIT * WIDTH
TOTAL = (FIT + SELECT) * WIDTH


def _add(rows, seen, tokens):
    if len(tokens) != WIDTH:
        return False
    grams = {tuple(tokens[i : i + 13]) for i in range(WIDTH - 12)}
    if not grams.isdisjoint(seen):
        return False
    rows.append(tokens)
    seen.update(grams)
    return True


def inputs(cache, records, wiki):
    import pyarrow as pa
    from tokenizers import Tokenizer

    if tr.sha(wiki) != WIKI or tr.sha(cache / "tokenizer.json") != tr.prep.TOKENIZER:
        raise ValueError("Expected WikiText-2 raw train and Qwen4 tokenizer")
    meta, docs, _ = mixed.stream._inputs(cache / "sources.json", records)
    tok = Tokenizer.from_file(str(cache / "tokenizer.json"))
    seen = {tuple(r[i : i + 13]) for r in docs for i in range(WIDTH - 12)}
    rng = random.Random(17)
    texts = pa.ipc.open_stream(str(wiki)).read_all()["text"].to_pylist()
    rng.shuffle(texts)
    prose = []
    for text in texts:
        if len(text) < 450:
            continue
        ids = tok.encode(text, add_special_tokens=False).ids
        _add(prose, seen, ids[:WIDTH])
        if len(prose) == 54:
            break
    code = []
    pins = {}
    for key in CODE:
        path = Path(__file__).resolve().parents[1] / "third_party/llama.cpp" / key
        pins[key] = tr.sha(path)
        ids = tok.encode(path.read_text(), add_special_tokens=False).ids
        starts = list(range(0, len(ids) - WIDTH, WIDTH))
        rng.shuffle(starts)
        count = 0
        for i in starts:
            count += int(_add(code, seen, ids[i : i + WIDTH]))
            if count == 6:
                break
    if len(prose) != 54 or len(code) < 26:
        raise ValueError("Insufficient distinct training passages")
    rng.shuffle(code)
    training = docs[:6] + docs[8:24] + prose[:50] + code[:24]
    selection = docs[6:8] + prose[50:] + code[24:26]
    tokens = torch.tensor(training + selection)
    if tokens.shape != (104, WIDTH) or len(tokens.unique(dim=0)) != 104:
        raise ValueError("Invalid calibration windows")
    contract = {
        "format": "qwen4-adaptive-trace-v1",
        "source": tr.SOURCE,
        "records": mixed.stream.RECORDS,
        "wiki_train_sha256": WIKI,
        "code": pins,
        "seed": 17,
        "tokens_sha256": tr.prep._sha(tokens.numpy().tobytes()),
        "fit": {"original": 6, "c4_dev": [0, 16], "wiki_train": 50, "code": 24},
        "select": {"original": 2, "wiki_train": 4, "code": 2},
        "width": WIDTH,
        "activation_storage": "bf16",
    }
    return meta, tokens, contract


class Source(rec.Originals):
    def __init__(self, cache, metadata, tokens, workers):
        self.cache = self.root = cache
        self.config = metadata["config"]
        self.inventory = metadata["inventory"]
        self.wait = False
        ids = mixed.stream._row_ids(cache, metadata, tokens.tolist())

        def decode(i):
            pick = ids[ids // tr.ple.ROWS == i]
            return tr.prep._rows(cache, self.inventory, pick, verify=True)

        with ThreadPoolExecutor(workers) as pool:
            rows = torch.cat(list(pool.map(decode, range(tr.ple.PARTS))))
        if rows.shape != (len(ids), tr.ple.WIDTH) or not torch.isfinite(rows).all():
            raise ValueError("Invalid BF16 table")
        self.table = {"ple_row_ids": ids, "ple_row_weights": rows}


@torch.inference_mode()
def layer(source, index, tokens, hidden):
    state, mlp = source.block(index)
    block = trace.screen.batched.make_layer(source.config, index, state, device="cpu")
    route = mlp["gate.weight"].float()
    fixed = [mlp[k].float() for k in tr.SHARED]
    bank = trace.screen.batched._DeviceOriginal(mlp, "cpu")
    del mlp
    parts = []

    def callback(x):
        ids, scores = rec.route(x, route)
        trace.check_routes(ids, len(x), scores)
        parts.append((x.bfloat16(), ids.byte(), scores))
        return bank(x, ids, scores) + rec.shared(x, fixed)

    h = torch.cat(
        [block(x, t, callback) for x, t in zip(hidden.split(16), tokens.split(16), strict=True)]
    )
    trace.check_hidden(h, len(tokens))
    data = {
        k: torch.cat(v)
        for k, v in zip(("x", "ids", "scores"), zip(*parts, strict=True), strict=True)
    }
    if data["x"].shape != (TOTAL, 2048) or not torch.isfinite(data["x"]).all():
        raise ValueError("Missing teacher inputs")
    return h, data


@torch.inference_mode()
def capture(cache, records, wiki, output, workers=4):
    start = time.monotonic()
    metadata, tokens, contract = inputs(cache, records, wiki)
    if output.resolve().is_relative_to(cache.resolve()) or output.is_symlink():
        raise ValueError("Use a separate new trace directory")
    output.mkdir(parents=True)
    pin = trace.write(output / "config.json", contract)
    print("Calibration", pin, flush=True)
    src = Source(cache, metadata, tokens, workers)
    hidden = src.tensor(tr.prep.EMBED)[tokens].float().repeat(1, 1, src.config["hc_count"])
    print("Table", round(time.monotonic() - start, 1), flush=True)
    layers = []
    for i in range(40):
        hidden, data = layer(src, i, tokens, hidden)
        key = f"layer{i:02}"
        counts = torch.bincount(data["ids"][:ROWS].long().flatten(), minlength=256)
        row = {
            "index": i,
            "config": pin,
            "sha256": trace.store(output, key, data),
            "fit_counts": counts.tolist(),
            "cold": int((counts == 0).sum()),
        }
        layers.append(trace.write(output / (key + ".json"), row))
        print("Teacher", i, row["cold"], round(time.monotonic() - start, 1), flush=True)
    return trace.write(output / "receipt.json", {"config": pin, "layers": layers})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "records", "wiki", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    print(capture(**vars(cli.parse_args())))
