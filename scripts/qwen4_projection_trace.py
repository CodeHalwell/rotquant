"""Capture a disjoint multilingual BF16 trajectory for direct expert allocation."""

import argparse
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts import qwen4_adaptive_check as check
from scripts import qwen4_adaptive_trace as source
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_recover as rec
from scripts import qwen4_source_train as tr

FIT = 48
SELECT = 16
WIDTH = 128
ROWS = (FIT + SELECT) * WIDTH
SAMPLES = 32


def sample_rows():
    rng = torch.Generator().manual_seed(23)
    return torch.cat(
        [
            i * WIDTH + torch.randperm(WIDTH, generator=rng)[:SAMPLES].sort().values
            for i in range(FIT + SELECT)
        ]
    )


def contract(cache, records):
    from scripts import qwen4_projection_corpus as corpus

    check._pin(cache / "sources.json", tr.SOURCE)
    check._pin(cache / "tokenizer.json", tr.prep.TOKENIZER)
    check._pin(records, source.mixed.stream.RECORDS)
    tokens, meta = corpus.inputs(cache, records)
    if tokens.dtype != torch.long or tokens.shape != (64, 128) or len(tokens.unique(dim=0)) != 64:
        raise ValueError("Incomplete calibration")
    if (
        len(meta["domains"]) != 64
        or len(set(meta["domains"])) != 4
        or any(
            meta["domains"][:FIT].count(d) != 12 or meta["domains"][FIT:].count(d) != 4
            for d in set(meta["domains"])
        )
    ):
        raise ValueError("Expected four balanced domains in each split")
    return tokens, {
        "format": "qwen4-multilingual-trace-v1",
        "source": tr.SOURCE,
        "metadata": meta,
        "tokens": tr.prep._sha(tokens.numpy().tobytes()),
        "fit": FIT,
        "select": SELECT,
        "width": WIDTH,
        "samples": SAMPLES,
        "seed": 23,
    }


@torch.inference_mode()
def capture(cache, records, output, threads=4):
    start = time.monotonic()
    tokens, config = contract(cache, records)
    if output.resolve().is_relative_to(cache.resolve()) or output.is_symlink():
        raise ValueError("Use a separate directory")
    output.mkdir(parents=True)
    pin = trace.write(output / "config.json", config)
    print("Corpus", pin, flush=True)
    src = source.Source(cache, tr._read(cache / "sources.json"), tokens, min(threads, 4))
    hidden = src.tensor(tr.prep.EMBED)[tokens].float().repeat(1, 1, src.config["hc_count"])
    print("Table", round(time.monotonic() - start, 2), flush=True)
    chosen = sample_rows()
    layers = []
    for i in range(40):
        state, mlp = src.block(i)
        block = trace.screen.batched.make_layer(src.config, i, state, device="cpu")
        route = mlp["gate.weight"].float()
        fixed = [mlp[k].float() for k in tr.SHARED]
        bank = trace.screen.batched._DeviceOriginal(mlp, "cpu")
        del mlp
        parts = []

        def callback(x, route=route, parts=parts, bank=bank, fixed=fixed):
            ids, scores = rec.route(x, route)
            trace.check_routes(ids, len(x), scores)
            parts.append((x.bfloat16(), ids.byte(), scores))
            return bank(x, ids, scores) + rec.shared(x, fixed)

        hidden = torch.cat(
            [block(x, t, callback) for x, t in zip(hidden.split(8), tokens.split(8), strict=True)]
        )
        del callback, bank, block, state
        trace.check_hidden(hidden, len(tokens))
        x, ids, scores = [torch.cat(v) for v in zip(*parts, strict=True)]
        if ids.shape != (ROWS, 8) or x.shape != (ROWS, 2048) or not torch.isfinite(x).all():
            raise ValueError("Incomplete calibration trajectory")
        key = f"layer{i:02}"
        digest = trace.store(output, key, {"x": x[chosen], "ids": ids, "scores": scores})
        count = torch.bincount(ids[: FIT * WIDTH].long().flatten(), minlength=256)
        layers.append(
            trace.write(
                output / (key + ".json"),
                {"index": i, "config": pin, "sha256": digest, "active": int((count > 0).sum())},
            )
        )
        print("Teacher", i, round(time.monotonic() - start, 2), flush=True)
    tail = trace.store(output, "reference", {"hidden": hidden[FIT:].clone()})
    return trace.write(
        output / "receipt.json", {"config": pin, "layers": layers, "reference": tail}
    )


def load(output, i, pin):
    key = f"layer{i:02}"
    row = tr._read(output / (key + ".json"))
    if row["index"] != i or row["config"] != pin:
        raise ValueError("Wrong layer or corpus")
    path = output / (key + ".safetensors")
    check._pin(path, row["sha256"])
    data = load_file(path)
    x, ids, scores = data["x"], data["ids"].long(), data["scores"]
    if x.shape != (64 * SAMPLES, 2048) or not torch.isfinite(x).all():
        raise ValueError("Wrong sampled activations")
    trace.check_routes(ids, ROWS, scores)
    return x.float(), ids, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "records", "output"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(capture(**vars(args)))
