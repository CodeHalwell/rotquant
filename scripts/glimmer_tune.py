"""Alternate two compact Glimmer Metal kernels, then chat with the faster one."""

import argparse
import json
from pathlib import Path

import torch

from scripts import glimmer_chat as chat
from scripts import glimmer_command as command
from scripts import glimmer_compact as compact
from scripts import glimmer_memory as memory
from scripts import glimmer_race as race
from scripts import glimmer_verify as verify
from scripts.verify_shortlist_experts import require

PROMPTS = (
    "What is the capital of France? Reply with just the city.",
    "Explica en dos frases por qué el cielo se ve azul.",
)
MODES = ("tile", "dot")


def read(path):
    return json.loads(path.read_bytes())


def order(i):
    return list(reversed(MODES) if i % 2 else MODES)


def paired(base, block, reference):
    require(
        block["sha256"] == base["sha256"]
        and 0 < block["cache_bytes"] == base["cache_bytes"]
        and block["cache_bytes"] <= block["after_run"]["tensors"] <= block["after_run"]["driver"]
        and len(block["trials"]) == 4
        and len(reference["ids"]) == 65,
        "paired benchmark identity",
    )
    times = {key: [] for key in MODES}
    for i, trial in enumerate(block["trials"]):
        require(trial["order"] == order(i), "paired benchmark order")
        for key in MODES:
            row = trial[key]
            verify.check_time(row)
            require(
                row["ids"] == reference["ids"]
                and row["prompt"] == reference["prompt"]
                and len(row["relative_l2"]) == len(row["prompt"]) + 64
                and all(0 <= error < 0.001 for error in row["relative_l2"]),
                "paired benchmark parity",
            )
            times[key].extend(row["decode_seconds"])
    return {key: len(v) / sum(v) for key, v in times.items()}


def audit(model, path, out):
    proof = race.audit(path, model)
    require(proof == read(path / "race.json"), "race summary")
    proof["slabs"] = memory.audit(path)
    base = read(path / "compact.json")
    reference = read(path / "control.json")["trials"][0]["grouped"]
    block = read(out / "dot.json")
    rates = paired(base, block, reference)
    result = read(out / "chat.json")
    winner = max(rates, key=rates.get)
    require(
        winner == result["backend"]
        and [r["prompt"] for r in result["chats"]] == list(PROMPTS)
        and all(r["batched"] and r["stop"] == "eos" and r["answer"] for r in result["chats"]),
        "chat coverage",
    )
    proof["tuned"] = {"winner": winner, "tokens_per_second": rates, "after_run": block["after_run"]}
    proof["chats"] = verify.check_chat(base, result, False)
    # Optional CLI retests include the end-to-end effect of prompt scratch memory.
    for name, backend in [
        ("cli", "tuned"),
        ("cli-slabs", "slabs"),
        ("slabs-trim", "slabs"),
        ("tuned-trim", "tuned"),
    ]:
        if not (out / f"{name}.json").exists():
            continue
        run = read(out / f"{name}.json")
        compact_run = backend == "tuned"
        baseline = base if compact_run else read(path / "slabs.json")
        rates = verify.check_chat(baseline, run, False)
        expected = result["chats"][: 2 if compact_run else 1]
        require(
            run["backend"] == backend
            and len(rates) == len(expected)
            and run["driver_bytes_after"] >= baseline["cache_bytes"],
            "chat mode",
        )
        for row, ref in zip(run["chats"], expected, strict=True):
            require(
                row["batched"]
                and all(
                    row[k] == ref[k]
                    for k in (
                        "prompt",
                        "answer",
                        "stop",
                        "prompt_tokens",
                        "generated_tokens",
                        "input_sha256",
                        "output_sha256",
                    )
                ),
                "chat token parity",
            )
            if name.endswith("-trim"):
                sizes = row["driver_bytes"]
                require(
                    all(
                        sizes[k] >= baseline["cache_bytes"]
                        for k in ("after_prefill", "before_decode", "first_token")
                    ),
                    "chat memory",
                )
        proof[name] = {"tokens_per_second": rates, "driver_after_run": run["driver_bytes_after"]}
    return proof


@torch.inference_mode()
def tune(folder, path, out):
    reader = race.mix.Reader(folder)
    race.audit(path, reader.receipt)
    base = read(path / "compact.json")
    reference = read(path / "control.json")["trials"][0]["grouped"]
    out.mkdir()
    session, block = race.load(reader, compact.Compact)
    bridge = command.commands()
    ids = race.dec.Packed.tokenize(reader, "Hello")
    _, refs = session.run(ids, 64, grouped=True, record=True)
    kernels = {"tile": session.gpu.source, "dot": compact.source(dot=True)}
    for i in range(4):
        trial = {"order": order(i)}
        for key in trial["order"]:
            session.gpu.source = kernels[key]
            row = race.native(session, bridge, ids, 64, refs)
            require(row["ids"] == reference["ids"], "different generated tokens")
            print(key, i, row["tokens_per_second"], flush=True)
            trial[key] = row
        block["trials"].append(trial)
    block.update(sha256=reader.receipt["sha256"], after_run=race.memory())
    race.gl.write(out / "dot.json", block)
    rates = paired(base, block, reference)
    winner = max(rates, key=rates.get)
    session.gpu.source = kernels[winner]
    vocab, template = chat.vocabulary(reader.header)
    results = []
    for text in PROMPTS:
        prompt = chat.prompt(reader, text, vocab, template)
        row = chat.generate(session, prompt, 144, vocab, batch=True, bridge=bridge)
        results.append(dict(row, prompt=text))
    race.gl.write(
        out / "chat.json",
        {
            "sha256": reader.receipt["sha256"],
            "backend": winner,
            "cache_bytes": session.bytes(),
            "chats": results,
            "after_run": race.memory(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run", "verify"))
    parser.add_argument("folder", type=Path, help="Folder containing model.json")
    parser.add_argument(
        "race", type=Path, help="Directory with glimmer_race and slabs measurements"
    )
    parser.add_argument("out", type=Path, help="Tuning result directory")
    args = parser.parse_args()
    if args.operation == "run":
        tune(args.folder, args.race, args.out)
    print(json.dumps(audit(read(args.folder / "model.json"), args.race, args.out), indent=2))
