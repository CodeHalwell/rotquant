"""Paired coding regressions against one local server. No generated code is executed."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from rotquant.repetition import CODING_PROMPTS, repeated_block, repeated_span
from scripts import qwen4_chat_bench as bench

DRY = {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 5, "dry_penalty_last_n": 256}


def cases():
    for name in CODING_PROMPTS:
        yield name, name, 1, 1024, {}
    for name, options in [
        ("extended", {}),
        ("dry", DRY),
        ("penalty", {"repeat_penalty": 1.12, "repeat_last_n": 256}),
        (
            "no_thinking",
            {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_budget_tokens": 0},
        ),
    ]:
        yield name, "imports", 1, 2048, options
    for seed in (17, 42):
        yield f"seed{seed}", "imports", seed, 2048, {}
        yield f"dry{seed}", "imports", seed, 2048, DRY


def request(prompt, seed, limit, options):
    body = bench.request_body(
        [{"role": "user", "content": CODING_PROMPTS[prompt]}], seed, limit, False
    )
    body.update(
        temperature=0.7,
        top_p=0.95,
        top_k=-1,
        min_p=0.0,
        repeat_penalty=1.0,
        presence_penalty=0.0,
        reasoning_budget_tokens=512,
    )
    return {**body, **options}


def post(url, path, payload):
    req = Request(
        url + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with build_opener(ProxyHandler({})).open(req, timeout=180) as res:
        return json.load(res)


def ids(url, text):
    if not text:
        return []
    return post(url, "/tokenize", {"content": text, "add_special": False, "parse_special": False})[
        "tokens"
    ]


def analyse(tokens):
    return {"tokens": len(tokens), "loop": repeated_span(tokens), "copy": repeated_block(tokens)}


def save(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def existing(folder, label, body):
    raw = (folder / (label + ".request.json")).read_bytes()
    if json.loads(raw) != body:
        raise ValueError("Refusing to reuse an unmatched request")
    events = [json.loads(line) for line in (folder / (label + ".jsonl")).read_text().splitlines()]
    if not events or events[-1][1] != "[DONE]" or any(data == "[DONE]" for _, data in events[:-1]):
        raise ValueError("Incomplete or duplicated chat stream")
    reply, stats = bench.parse_stream(events, events[-1][0], require_reasoning=False)
    stats.update(label=label, request_sha256=hashlib.sha256(raw).hexdigest())
    return reply, stats


def chat(url, folder, resume=False, selected=None):
    folder.mkdir(exist_ok=resume)
    rows = []
    for label, prompt, seed, limit, options in cases():
        if selected and label not in selected:
            continue
        body = request(prompt, seed, limit, options)
        if resume and (folder / (label + ".request.json")).exists():
            reply, stats = existing(folder, label, body)
        else:
            reply, stats = bench.run_chat(url, folder, label, body, require_reasoning=False)
        channels = {k: analyse(ids(url, reply[k])) for k in ("content", "reasoning_content")}
        stats.update(channels, completed=bench.completed(stats))
        dest = folder / (label + ".metrics.json")
        if not dest.exists():
            save(dest, stats)
        rows.append(stats)
        print(label, stats["finish"], channels["content"], flush=True)
    if not rows:
        raise ValueError("No coding probes selected")
    save(folder / "coding.json", rows)


# The source screenshot contains a partial output, not a complete conversation.
# Zero, one and two cycles are controlled interventions, not independent prompts.
PREAMBLE = (
    "\n\n</think>\n\nHere is the gateway implementation.\n```python\n"
    "# gateway.py\nimport time\nfrom fastapi import FastAPI, HTTPException, Depends, Security\n"
    "from fastapi.security import APIKeyHeader\nimport uvicorn\n"
    "from typing import Optional\nfrom pydantic import BaseModel, Field, validator\n"
    "import logging, os, asyncio, jwt, json, requests, redis, json, os, asyncio, jwt,"
)
CYCLE = " requests, json, os, asyncio, jwt,"


def probe(url, folder):
    folder.mkdir()
    source = request("gateway", 1, 1024, {})
    template = post(url, "/apply-template", source)["prompt"]
    if not template.endswith("<think>"):
        raise ValueError("Expected the Qwen4 chat template")
    prefix = template + PREAMBLE
    rows = []
    for n in (0, 1, 2):
        for dry in (False, True):
            label = f"prefix{n}" + ("-dry" if dry else "")
            prompt = prefix + n * CYCLE
            body = {
                key: source[key]
                for key in (
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_p",
                    "repeat_penalty",
                    "presence_penalty",
                    "seed",
                    "cache_prompt",
                )
            }
            body.update(
                prompt=prompt,
                n_predict=160,
                n_probs=5,
                post_sampling_probs=True,
                return_tokens=True,
                stream=False,
            )
            if dry:
                body.update(DRY)
            save(folder / (label + ".request.json"), body)
            sample = post(url, "/completion", body)
            save(folder / (label + ".json"), sample)
            generated = sample["tokens"]
            if not generated or sample["truncated"]:
                raise ValueError("Missing tokens or truncated prompt")
            row = {
                "label": label,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                **analyse(generated),
                "first": sample["completion_probabilities"][0],
                "finish": sample["stop_type"],
            }
            print(label, row["loop"], repr(sample["content"][:60]), flush=True)
            rows.append(row)
    save(folder / "summary.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cases", nargs="+", choices=[v[0] for v in cases()])
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.probe:
        return probe(f"http://127.0.0.1:{args.port}", args.output)
    chat(f"http://127.0.0.1:{args.port}", args.output, args.resume, args.cases)


if __name__ == "__main__":
    main()
