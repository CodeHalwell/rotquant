"""Run a matched decoder race, then benchmark the faster cache in isolation."""

import argparse
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts import glimmer_entropy_trial as trial
from scripts import glimmer_hybrid as hybrid
from scripts import glimmer_paired as paired
from scripts import glimmer_pairs as pairs
from scripts import glimmer_stream as stream
from scripts.glimmer_entropy_trial import bench, chat, jump, race
from scripts.verify_shortlist_experts import require

DECODERS = {"prefetch": jump.Prefetch, "hybrid": hybrid.Hybrid}
TWO_CODE = {"prefetch": ("pairs", pairs.Pairs), "hybrid": ("pairs-hybrid", hybrid.PairHybrid)}
EXAMPLES = (
    ("blk.0.attn_gate.weight", 0),
    ("blk.51.attn_v.weight", 0),
    ("blk.21.ffn_down.weight", 0),
    ("blk.0.ffn_gate.weight", 0),
    ("blk.39.ffn_up.weight", 0),
    ("output.weight", 0),
    ("output.weight", 131072),
)


def audit_weights(record, model):
    rows = record["projections"]
    require(
        record["sha256"] == model["sha256"] and set(rows) == {f"{k}.{r}" for k, r in EXAMPLES},
        "projection coverage",
    )
    for ref, trial_row in rows.values():
        require(
            min(ref["bytes"], trial_row["bytes"]) > 0
            and all(
                re.fullmatch("[0-9a-f]{64}", ref[k]) and ref[k] == trial_row[k]
                for k in ("decoded", "dot")
            ),
            "pair weight parity",
        )
    return len(rows)


@torch.inference_mode()
def parity(folder, out):
    path = out / "parity.json"
    race.gl.glimmer_archive.entropy._destination(path)
    reader = race.mix.Reader(folder)
    proof = {}
    for key in EXAMPLES:
        width = reader.index["tensors"][key[0]]["shape"][0]
        frames = list(reader.read(*key))
        results = []
        for cls in (jump.Prefetch, pairs.Pairs):
            gpu = cls()
            gpu.reserve(SimpleNamespace(packets={key: reader.packets[key]}))
            idx = gpu.projection(frames, width, None)
            weights = gpu.expand(idx).cpu()
            y = gpu.dot(idx, torch.linspace(-1, 1, width)).cpu()
            gpu.check()
            results.append(
                {
                    "decoded": race.gl.sf.sha(weights.numpy().tobytes()),
                    "dot": race.gl.sf.sha(y.numpy().tobytes()),
                    "bytes": idx.nbytes,
                }
            )
            del weights, y, idx, gpu
            torch.mps.empty_cache()
        proof[f"{key[0]}.{key[1]}"] = results
    record = {"sha256": reader.receipt["sha256"], "projections": proof}
    audit_weights(record, reader.receipt)
    race.gl.write(path, record)


def audit_pair(row, model):
    require(
        row["backends"] == list(DECODERS)
        and row["span"] == 6
        and row["sizes"]["prefetch"] == row["cache_bytes"]
        and row["sizes"]["prefetch"] < row["sizes"]["hybrid"] <= 11_000_000_000
        and row["repacked"] == 52 * 2 + 25,
        "cache comparison",
    )
    require(
        len(row["logits_sha256"]) == 2
        and all(
            len(v) == 66 and all(re.fullmatch("[0-9a-f]{64}", h) for h in v)
            for v in row["logits_sha256"]
        ),
        "reference logits",
    )
    return trial.audit_pair(row, model, keys=DECODERS)


@torch.inference_mode()
def compare(folder, out):
    race.gl.glimmer_archive.entropy._destination(out)
    resources, monitor = trial.preflight(folder)
    reader = race.mix.Reader(folder)
    session, block = race.load(reader, jump.Prefetch, monitor=monitor)
    plain = session.cache
    other = hybrid.Hybrid()
    # Both paths share every unmodified packet. This temporary second set of
    # projections is for timing only. Measure deployment memory in a fresh process.
    head = hybrid.partition(reader, True)
    other.fast.reserve(head)
    session.cache = dict(plain)
    for i, (key, row) in enumerate(head.packets):
        session.cache[key, row] = race.speed.cache(reader, other.fast, key, row)
        if i % 8 == 7:
            monitor()
            torch.mps.empty_cache()
    require(not other.fast.remaining and not other.fast.sizes, "compact cache")
    block.update(
        preflight=resources,
        backends=list(DECODERS),
        repacked=len(head.packets),
        sizes={"prefetch": block["cache_bytes"], "hybrid": session.bytes()},
    )
    race.release()
    trial.measure_pair(session, block, [session.gpu, other], [plain, session.cache])
    rates = audit_pair(block, reader.receipt)
    race.gl.write(out, block)
    print(rates, flush=True)


@torch.inference_mode()
def sustain(folder, root, *, balanced=False):
    path = root / ("balanced.json" if balanced else "sustain.json")
    race.gl.glimmer_archive.entropy._destination(path)
    resources, monitor = trial.preflight(folder)
    reader = race.mix.Reader(folder)
    pair = trial.tune.read(root / "race.json")
    rates = audit_pair(pair, reader.receipt)
    winner = max(rates, key=rates.get)
    decoder, cls = TWO_CODE[winner]
    vocab, template = chat.vocabulary(reader.header)
    ids = chat.prompt(reader, bench.QUESTION, vocab, template)

    def backend():
        gpu = cls()
        gpu.small_batches = not balanced
        return gpu

    session, block = race.load(reader, backend, monitor=monitor)
    require(0 < block["cache_bytes"] <= 11_000_000_000, "cache layout")
    prompt = race.dec.Packed.tokenize(reader, "Hello")
    bench.run_steps(session, None, prompt, 1)
    race.release()
    trace = []
    block.update(
        sha256=reader.receipt["sha256"],
        mode="shared",
        decoder=decoder,
        slab_policy="balanced" if balanced else "small",
        logits_sha256=trace,
        preflight=resources,
        prefill="small",
        step=bench.run_steps(session, None, prompt, 512, trace=trace),
    )
    race.release()
    answer = chat.generate(session, ids, 48, vocab, batch=True, tiled="small")
    block.update(chats=[dict(answer, prompt=bench.QUESTION)], after_run=race.memory())
    race.gl.write(path, block)
    print(json.dumps(audit(root, reader.receipt), indent=2))


def audit_run(root, model, name):
    pair = trial.tune.read(root / "race.json")
    rates = audit_pair(pair, model)
    long = trial.tune.read(root / (name + ".json"))
    trial.check_preflight(long)
    summary = bench.check(long, model, disk_reserve=trial.READ_ONLY_RESERVE)
    winner = max(rates, key=rates.get)
    require(
        long["decoder"] == TWO_CODE[winner][0]
        and long.get("slab_policy", "small") == ("balanced" if name == "balanced" else "small")
        and 0 < long["cache_bytes"] <= 11_000_000_000
        and long["logits_sha256"] == pair["logits_sha256"][list(DECODERS).index(winner)]
        and long["mode"] == "shared"
        and summary["steps"] == 512
        and long["step"]["ids"][:65] == pair["ids"][0]
        and long["preflight"]["samples"] >= 512
        and all(s["free"] >= long["preflight"]["min_free"] for s in long["step"]["samples"])
        and long["prefill"] == "small"
        and len(long["chats"]) == 1
        and "prompt_max_sample" in long["chats"][0]["driver_bytes"],
        "sustained decode",
    )
    return {
        "paired": rates,
        "relative_l2_max": max(pair["errors"]),
        "winner": winner,
        "decoder": long["decoder"],
        "logits_matched": len(long["logits_sha256"]),
        "first_64_rate": 64 / sum(long["step"]["decode_seconds"][:64]),
        "load_seconds": long["load_seconds"],
        "sustained": summary,
        "chat_first_token_s": long["chats"][0]["first_token_seconds"],
    }


def audit(root, model):
    results = {}
    for name in ("sustain", "balanced"):
        if (root / (name + ".json")).is_file():
            results[name] = audit_run(root, model, name)
    require(results, "missing decoder results")
    if len(results) == 2:
        small, big = [trial.tune.read(root / (name + ".json")) for name in results]
        require(
            small["cache_bytes"] == big["cache_bytes"]
            and small["step"]["ids"] == big["step"]["ids"]
            and all(
                small["chats"][0][k] == big["chats"][0][k]
                for k in ("input_sha256", "output_sha256")
            ),
            "slab layout changed output",
        )
    return results


def check_native(block, model, name, entropy, reference):
    result = bench.check(block, model)
    require(
        name == block["mode"]
        and result["steps"] == paired.STEPS
        and 0 < block["load_seconds"] < math.inf
        and len(block["chats"]) == 2
        and block["step"]["ids"] == entropy["step"]["ids"]
        and block["chats"][1]["prompt"] == bench.STORY
        and block["chats"][1]["generated_tokens"] == 512
        and block["chats"][1]["stop"] == "limit",
        "native decode parity",
    )
    for expected in (entropy, reference):
        require(
            block["sha256"] == expected["sha256"]
            and block["step"]["prompt"] == expected["step"]["prompt"]
            and all(
                block["chats"][i]["batched"] is True
                and all(
                    block["chats"][i][key] == chat_row[key]
                    for key in (
                        "prompt",
                        "prompt_tokens",
                        "generated_tokens",
                        "answer",
                        "stop",
                        "input_sha256",
                        "output_sha256",
                    )
                )
                for i, chat_row in enumerate(expected["chats"])
            ),
            "native chat parity",
        )
    story = block["chats"][1]
    return dict(
        result,
        load_seconds=block["load_seconds"],
        first_token_s=[c["first_token_seconds"] for c in block["chats"]],
        story_rate=story["tokens_per_second"],
        story_end_rate=128 / sum(story["decode_seconds"][-128:]),
    )


def check_default(receipt, reference):
    require(
        receipt["backend"] == reference["mode"]
        and receipt["prefill"] == "batch"
        and receipt["projection_threads"] == 64
        and len(receipt["chats"]) == 1
        and 0 < receipt["load_and_tokenize_seconds"] < math.inf,
        "default backend",
    )
    (rate,) = bench.verify.check_chat(reference, receipt, False)
    story = receipt["chats"][0]
    require(
        story["batched"] is True
        and all(
            story[k] == reference["chats"][1][k]
            for k in (
                "prompt",
                "prompt_tokens",
                "generated_tokens",
                "stop",
                "answer",
                "input_sha256",
                "output_sha256",
            )
        ),
        "default chat parity",
    )
    return {
        "backend": receipt["backend"],
        "rate": rate,
        "first_token_s": story["first_token_seconds"],
        "load_and_tokenize_s": receipt["load_and_tokenize_seconds"],
    }


def audit_native(root, model):
    directory = root / "native"
    entropy = trial.tune.read(root / "balanced.json")
    audit_run(root, model, "balanced")
    blocks = {
        name: trial.tune.read(directory / (name + ".json"))
        for name in ("arena", *bench.compact.NATIVE)
        if (directory / (name + ".json")).is_file()
    }
    require(
        {"arena", "uniform", "uniform-four", "uniform-four-split"} <= blocks.keys(),
        "missing native reference",
    )
    results = {
        name: check_native(block, model, name, entropy, blocks["arena"])
        for name, block in blocks.items()
    }
    studies = {}
    for study in ("adaptive", "uniform", "parallel", "masks"):
        ref = blocks[paired.STUDIES[study][0]]
        evidence = trial.tune.read(directory / paired.filename(study))
        studies[study] = paired.verify(evidence, ref, model, study=study)
    best = max(results, key=lambda k: results[k]["story_rate"])
    bandwidth = stream.check(trial.tune.read(directory / "stream.json"), results[best]["cache"])
    default = chat.resolve_backend(model, "batch", "auto")
    repeated = check_default(trial.tune.read(directory / "default-chat.json"), blocks[default])
    replay = check_default(trial.tune.read(directory / "recheck-chat.json"), blocks[default])
    second = stream.check(
        trial.tune.read(directory / "stream-recheck.json"), results[best]["cache"]
    )
    return {
        "runs": results,
        "paired": studies,
        "fastest_story": best,
        "stream": bandwidth,
        "repeat": repeated,
        "stream_recheck": second,
        "chat_recheck": replay,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("race", "sustain", "balanced", "audit", "parity"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.op == "parity":
        parity(args.folder, args.out)
    elif args.op == "race":
        compare(args.folder, args.out / "race.json")
    elif args.op in ("sustain", "balanced"):
        sustain(args.folder, args.out, balanced=args.op == "balanced")
    else:
        print(json.dumps(audit(args.out, trial.tune.read(args.folder / "model.json")), indent=2))
