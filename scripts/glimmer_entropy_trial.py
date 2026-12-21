"""Paired Glimmer rANS projection and whole-model trials on one checkpoint."""

import argparse
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts import glimmer_chat as chat
from scripts import glimmer_groups as groups
from scripts import glimmer_jump as jump
from scripts import glimmer_metal as gm
from scripts import glimmer_race as race
from scripts import glimmer_sustained as bench
from scripts import glimmer_tune as tune
from scripts.verify_shortlist_experts import require

MODES = {
    "shared6": (jump.Shared, 6),
    "prefetch6": (jump.Prefetch, 6),
    "shared4": (jump.Shared, 4),
    "prefetch4": (jump.Prefetch, 4),
}
CODES = dict(zip(groups.ORDERS[0], MODES, strict=True))
# The timing process reads an existing model and only writes JSON receipts.
# Reserve space for the model and working buffers in RAM before opening it.
READ_ONLY_RESERVE = 3 << 30
RAM_FLOOR = 7 << 30
SWAP_LIMIT = 256 << 20


def preflight(folder):
    import psutil

    ram = psutil.virtual_memory().available
    if ram < 20_000_000_000:
        raise OSError("Less than 20 GB of available RAM")
    info = {
        "available_ram": ram,
        "disk_reserve": READ_ONLY_RESERVE,
        "samples": 0,
        "min_ram": ram,
        "max_swap_growth": 0,
        "swap": psutil.swap_memory().used,
    }

    def monitor():
        free = psutil.disk_usage(folder).free
        info["min_free"] = min(info.get("min_free", free), free)
        info["min_ram"] = min(info["min_ram"], psutil.virtual_memory().available)
        info["max_swap_growth"] = max(
            info["max_swap_growth"], psutil.swap_memory().used - info["swap"]
        )
        info["samples"] += 1
        if (
            free < READ_ONLY_RESERVE
            or info["min_ram"] < RAM_FLOOR
            or info["max_swap_growth"] > SWAP_LIMIT
        ):
            raise OSError(f"Resource pressure during resident inference {info}")
        return free

    monitor()
    return info, monitor


def check_preflight(block):
    pre = block["preflight"]
    require(
        pre["min_free"] >= pre["disk_reserve"] == READ_ONLY_RESERVE
        and pre["available_ram"] >= 20_000_000_000
        and pre["available_ram"] >= pre["min_ram"] >= RAM_FLOOR
        and 0 <= pre["max_swap_growth"] <= SWAP_LIMIT
        and pre["samples"] >= 1,
        "inference resources",
    )


def order(i):
    return [CODES[j] for j in groups.ORDERS[i % 4]]


def instance(mode):
    cls, span = MODES[mode]
    return cls(span)


@torch.inference_mode()
def micro(root, out):
    race.gl.glimmer_archive.entropy._destination(out)
    width = 6656
    rows = 8192
    with (root / "cache/token_embd.weight").open("rb") as f:
        raw = f.read(rows * width // 256 * 144)
    flags = np.random.default_rng(0).random(rows * width // 256) < 0.60
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "encode.dylib"
        gm.build(lib)
        frame = gm.Encoder(lib).encode(raw, width, 19, flags=flags)[0]
    x = torch.linspace(-1, 1, width, device="mps")
    source = SimpleNamespace(packets={"matrix": [(0, len(frame), "")]})
    ref = gm.Metal().run(frame, width) @ x
    items = {}
    receipt = {
        "source": race.gl.sf.sha(raw),
        "rows": rows,
        "width": width,
        "packet": len(frame),
        "trials": [],
        "projection": {},
    }
    for mode in MODES:
        gpu = instance(mode)
        gpu.reserve(source)
        p = gpu.projection([frame], width, None)
        y = gpu.dot(p, x)
        gpu.check()
        err = float((y - ref).norm() / ref.norm())
        require(err < 0.0001, "micro parity")
        items[mode] = (gpu, p)
        receipt["projection"][mode] = {"bytes": p.nbytes, "relative_l2": err}
    for i in range(12):
        trial = {"order": order(i)}
        for name in trial["order"]:
            gpu, p = items[name]
            torch.mps.synchronize()
            t = time.perf_counter()
            for _ in range(7):
                gpu.dot(p, x)
            gpu.check()
            torch.mps.synchronize()
            trial[name] = (time.perf_counter() - t) / 7
        receipt["trials"].append(trial)
    race.gl.write(out, receipt)
    print(json.dumps(medians(receipt)))


def medians(row):
    require(
        len(row["trials"]) == 12
        and set(row["projection"]) == set(MODES)
        and all(0 <= v["relative_l2"] < 1e-4 for v in row["projection"].values()),
        "projection receipt",
    )
    for i, trial in enumerate(row["trials"]):
        require(
            trial["order"] == order(i) and all(0 < trial[k] < math.inf for k in MODES),
            "projection timing",
        )
    return {k: statistics.median(t[k] for t in row["trials"]) for k in MODES}


def run_token(session, decoder, kv, token, pos):
    session.gpu = decoder
    start = time.perf_counter()
    logits = session.next(token, [None] * 52, pos, kv)
    decoder.check()
    result = logits.cpu()
    require(bool(torch.isfinite(result).all()), "nonfinite scores")
    token = int(result.argmax())
    return token, time.perf_counter() - start, result


@torch.inference_mode()
def paired(folder, out, span):
    # Same interval, same checkpoint, separate KV states, no shared decoder workspace.
    race.gl.glimmer_archive.entropy._destination(out)
    resources, monitor = preflight(folder)
    reader = race.mix.Reader(folder)
    session, block = race.load(reader, lambda: jump.Shared(span), monitor=monitor)
    block["preflight"] = resources
    decoders = [session.gpu, jump.Prefetch(span)]
    measure_pair(session, block, decoders, [session.cache] * 2)
    race.gl.write(out, block)
    print(audit_pair(block, reader.receipt))


def measure_pair(session, block, decoders, caches):
    reader = session.reader
    monitor = session.monitor
    span = session.gpu.span
    prompt = race.dec.Packed.tokenize(reader, "Hello")
    kv = [race.fast.Incremental(len(prompt) + 64) for _ in decoders]
    ids = [[], []]
    times = [[], []]
    errors = []
    traces = [[], []]
    block.update(span=span, sha256=reader.receipt["sha256"], prompt=prompt)
    for j in range(len(prompt) + 64):
        logits = [None, None]
        n = j - len(prompt)
        for a in [0, 1] if n % 4 in (0, 3) else [1, 0]:
            session.cache = caches[a]
            token = prompt[j] if n < 0 else ids[a][-1]
            token, elapsed, logits[a] = run_token(session, decoders[a], kv[a], token, j)
            if "backends" in block:
                traces[a].append(race.gl.sf.sha(logits[a].numpy().tobytes()))
            if n >= 0:
                times[a].append(elapsed)
                ids[a].append(token)
            elif n == -1:
                ids[a].append(token)
        errors.append(float((logits[0] - logits[1]).norm() / logits[0].norm()))
        require(ids[0] == ids[1] and errors[-1] < 1e-5, f"decoder mismatch at {j}: {errors[-1]}")
        if n >= 0 and (n + 1) % 16 == 0:
            free = monitor()
            block["trials"].append(dict(step=n + 1, free=free, **race.memory()))
            print(n + 1, [len(t) / sum(t) for t in times], block["trials"][-1], flush=True)
    block.update(ids=ids, times=times, errors=errors)
    if "backends" in block:
        block["logits_sha256"] = traces


def audit_pair(block, model, *, keys=("shared", "prefetch")):
    check_preflight(block)
    pre = block["preflight"]
    require(
        block["span"] in (4, 6)
        and block["sha256"] == model["sha256"]
        and block["prompt"] == [200000, 19873]
        and len(block["errors"]) == 66
        and all(0 <= v < 1e-5 for v in block["errors"])
        and len(block["ids"]) == 2
        and len(block["ids"][0]) == 65
        and all(type(t) is int and 0 <= t < 202048 for t in block["ids"][0])
        and block["ids"][0] == block["ids"][1]
        and [t["step"] for t in block["trials"]] == [16, 32, 48, 64]
        and pre["samples"] >= 2 * len(block["errors"])
        and all(
            t["driver"] >= t["tensors"] >= block["cache_bytes"] > 0 and t["free"] >= pre["min_free"]
            for t in block["trials"]
        ),
        "paired entropy identity",
    )
    rates = {}
    for key, ts in zip(keys, block["times"], strict=True):
        require(len(ts) == 64 and all(0 < t < math.inf for t in ts), "paired timing")
        rates[key] = 64 / sum(ts)
    return rates


@torch.inference_mode()
def run(folder, out, mode, steps):
    race.gl.glimmer_archive.entropy._destination(out)
    tiled_path = out.with_name("tiles.json")
    race.gl.glimmer_archive.entropy._destination(tiled_path)
    resources, monitor = preflight(folder)
    require(mode in MODES and 1 <= steps <= 1024, "mode or steps")
    reader = race.mix.Reader(folder)
    vocab, template = chat.vocabulary(reader.header)
    prompt = race.dec.Packed.tokenize(reader, "Hello")
    ids = chat.prompt(reader, bench.QUESTION, vocab, template)
    session, block = race.load(reader, lambda: instance(mode), monitor=monitor)
    block["preflight"] = resources
    bench.run_steps(session, None, prompt, 1)
    block.update(
        sha256=reader.receipt["sha256"],
        mode="serial",
        decoder=mode,
        host_embedding_index_bytes=session.lookup.nbytes,
        step=bench.run_steps(session, None, prompt, steps),
    )
    answer = chat.generate(session, ids, 48, vocab, batch=False)
    block.update(chats=[dict(answer, prompt=bench.QUESTION)], after_run=race.memory())
    race.gl.write(out, block)
    print(
        json.dumps(bench.check(block, reader.receipt, disk_reserve=READ_ONLY_RESERVE)), flush=True
    )
    monitor()
    race.release()
    before = race.memory()
    answer = chat.generate(session, ids, 48, vocab, batch=True, tiled=True)
    tiled = {
        "sha256": reader.receipt["sha256"],
        "cache_bytes": session.bytes(),
        "decoder": mode,
        "before": before,
        "preflight": resources,
        "after_run": race.memory(),
        "chats": [dict(answer, prompt=bench.QUESTION)],
    }
    race.gl.write(tiled_path, tiled)
    print(json.dumps(audit_tiles(block, tiled)))


def audit_tiles(serial, tiled):
    check_preflight(tiled)
    rates = bench.verify.check_chat(serial, tiled, False)
    a, b = serial["chats"][0], tiled["chats"][0]
    required = (
        "prompt",
        "input_sha256",
        "output_sha256",
        "prompt_tokens",
        "generated_tokens",
        "answer",
        "stop",
    )
    samples = b["driver_bytes"]
    require(
        len(tiled["chats"]) == 1
        and b["batched"]
        and not a["batched"]
        and serial["decoder"] == tiled["decoder"]
        and all(a[k] == b[k] for k in required)
        and {"prompt_max_sample", "after_prefill", "before_decode", "first_token"}
        <= samples.keys(),
        "tiled prefill parity",
    )
    memory = [tiled["before"]["driver"], tiled["after_run"]["driver"], *samples.values()]
    if "after_load" in tiled:
        memory.append(tiled["after_load"]["driver"])
    require(all(type(x) is int and x >= tiled["cache_bytes"] for x in memory), "tiled memory")
    return {
        "serial_seconds": a["first_token_seconds"],
        "tiled_seconds": b["first_token_seconds"],
        "first_token_speedup": a["first_token_seconds"] / b["first_token_seconds"],
        "driver_max_sample": max(memory),
        "decode_rate": rates[0],
    }


@torch.inference_mode()
def small(folder, out):
    path = out / "small.json"
    race.gl.glimmer_archive.entropy._destination(path)
    serial = tune.read(out / "serial.json")
    resources, monitor = preflight(folder)
    reader = race.mix.Reader(folder)
    require(serial["sha256"] == reader.receipt["sha256"], "different serial checkpoint")
    vocab, template = chat.vocabulary(reader.header)
    ids = chat.prompt(reader, bench.QUESTION, vocab, template)
    mode = serial["decoder"]
    session, block = race.load(reader, lambda: instance(mode), monitor=monitor)
    bench.run_steps(session, None, race.dec.Packed.tokenize(reader, "Hello"), 1)
    race.release()
    before = race.memory()
    answer = chat.generate(session, ids, 48, vocab, batch=True, tiled="small")
    block.update(
        sha256=reader.receipt["sha256"],
        decoder=mode,
        preflight=resources,
        before_prompt=before,
        after_run=race.memory(),
        chats=[dict(answer, prompt=bench.QUESTION)],
    )
    # Load and warm-up have now completed. Include their memory samples too.
    block["before_load"] = block["before"]
    block["before"] = before
    race.gl.write(path, block)
    print(json.dumps(audit_tiles(serial, block)))


def audit(folder, out):
    model = tune.read(folder / "model.json")
    pair = tune.read(out / "paired.json")
    rates = audit_pair(pair, model)
    long = tune.read(out / "serial.json")
    check_preflight(long)
    summary = bench.check(long, model, disk_reserve=READ_ONLY_RESERVE)
    require(
        long["mode"] == "serial"
        and long["decoder"] == max(rates, key=rates.get) + str(pair["span"])
        and long["cache_bytes"] == pair["cache_bytes"]
        and summary["steps"] == 512
        and long["preflight"]["samples"] >= 512
        and all(s["free"] >= long["preflight"]["min_free"] for s in long["step"]["samples"])
        and long["step"]["ids"][:65] == pair["ids"][0],
        "sustained tokens",
    )
    result = {
        "paired": rates,
        "projection_seconds": medians(tune.read(out / "micro.json")),
        "decoder": long["decoder"],
        "serial": summary,
        "tiles": audit_tiles(long, tune.read(out / "tiles.json")),
    }
    if (out / "small.json").exists():
        result["small"] = audit_tiles(long, tune.read(out / "small.json"))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("micro", "paired", "serial", "small", "verify"))
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--span", type=int, choices=(4, 6), default=6)
    p.add_argument("--mode", choices=MODES, default="prefetch6")
    p.add_argument("--steps", type=int, default=512)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    if a.op == "micro":
        micro(a.folder, a.out / "micro.json")
    elif a.op == "paired":
        paired(a.folder, a.out / "paired.json", a.span)
    elif a.op == "serial":
        run(a.folder, a.out / "serial.json", a.mode, a.steps)
    elif a.op == "small":
        small(a.folder, a.out)
    else:
        print(json.dumps(audit(a.folder, a.out), indent=2))
