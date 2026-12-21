"""Measure single-user reasoning chat over localhost SSE, keeping every sample.

Use a fresh output directory. This records the generated text and reasoning
locally. Public summaries contain only digests, sizes and timings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path

MODEL = "rotquant-qwen4-35b-a3b-hybrid"
TOOLS = {
    "get_datetime": "Returns the current local date and time in ISO 8601 format, with the IANA time zone name",
    "get_info": "Get runtime info (OS name), may call when user asks about local files or shell commands",
}
PROMPTS = (
    (
        "Explain how a modern CPU and GPU work together when a language model generates text. "
        "Include concrete examples and write 650 words for a software developer."
    ),
    (
        "Can you give me a detailed 7 day itinerary for a family travelling around Scotland by train? "
        "Explain your reasoning, alternatives for wet weather and what to bring."
    ),
    (
        "Help me write and test a Python program that turns a CSV of orders into a monthly revenue report. "
        "Show a working example and explain edge cases in detail."
    ),
)


def request_body(messages, seed, limit, tools):
    body = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        # Control first-turn cache state. Reuse only this conversation.
        "cache_prompt": len(messages) > 1,
        "seed": seed,
        "max_tokens": limit,
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_format": "auto",
        "return_progress": True,
        "reasoning_control": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {"properties": {}, "required": [], "type": "object"},
                },
            }
            for name, description in TOOLS.items()
        ]
    return body


def parse_stream(events, wall, *, require_reasoning=True):
    message = {"role": "assistant", "content": "", "reasoning_content": ""}
    times = []
    first_answer = None
    usage = timing = finish = None
    ended = False
    for elapsed, data in events:
        if data == "[DONE]":
            ended = True
            break
        row = json.loads(data)
        if "error" in row or row.get("model") != MODEL:
            raise ValueError("Stream error or unexpected model")
        if "timings" in row:
            timing = row["timings"]
        if row.get("usage"):
            usage = row["usage"]
        for choice in row["choices"]:
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            delta = choice["delta"]
            if delta.get("tool_calls"):
                raise ValueError("Unexpected tool call")
            if delta.get("content") or delta.get("reasoning_content"):
                times.append(elapsed)
                if delta.get("content") and first_answer is None:
                    first_answer = elapsed
                for key in ("reasoning_content", "content"):
                    message[key] += delta.get(key) or ""
    if not ended or not usage or not timing or finish not in ("stop", "length"):
        raise ValueError("Incomplete chat stream")
    if require_reasoning and not message["reasoning_content"].strip():
        raise ValueError("Expected reasoning in the response")
    n = usage["completion_tokens"]
    sec = timing["predicted_ms"] / 1000
    if (
        not math.isfinite(wall)
        or wall <= 0
        or n < 2
        or n != timing["predicted_n"]
        or not math.isfinite(sec)
        or sec <= 0
        or timing["prompt_n"] + timing["cache_n"] != usage["prompt_tokens"]
    ):
        raise ValueError("Inconsistent timing or usage")
    digest = hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()
    return message, {
        "finish": finish,
        "response_sha256": digest,
        "reasoning_chars": len(message["reasoning_content"]),
        "answer_chars": len(message["content"].strip()),
        "prompt_n": timing["prompt_n"],
        "cache_n": timing["cache_n"],
        "prompt_ms": timing["prompt_ms"],
        "n": n,
        "decode_s": sec,
        "decode_tps": (n - 1) / sec,
        "ui_tps": n / sec,
        "first_delta_s": times[0],
        "first_answer_s": first_answer,
        "wall_s": wall,
        "end_to_end_tps": n / wall,
    }


def aggregate(rows):
    if not rows:
        raise ValueError("No samples")
    n = sum(row["n"] for row in rows)
    sec = sum(row["decode_s"] for row in rows)
    rates = [row["decode_tps"] for row in rows]
    return {
        "requests": len(rows),
        "tokens": n,
        "decode_s": sec,
        "decode_tps": (n - len(rows)) / sec,
        "median_tps": statistics.median(rates),
        "min_tps": min(rates),
        "max_tps": max(rates),
        "at_least_40": sum(value >= 40 for value in rates),
        "at_least_60": sum(value >= 60 for value in rates),
        "end_to_end_at_least_60": sum(row["end_to_end_tps"] >= 60 for row in rows),
        "ui_tps": n / sec,
        "end_to_end_tps": n / sum(row["wall_s"] for row in rows),
    }


def run_chat(url, output, label, body, *, require_reasoning=True):
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"}
    )
    with (output / f"{label}.request.json").open("xb") as request_file:
        request_file.write(data)
    events = []
    with (output / f"{label}.jsonl").open("x") as stream:
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=180) as res:
            for line in res:
                if line.startswith(b"data:"):
                    pair = time.monotonic() - start, line[5:].decode().strip()
                    events.append(pair)
                    stream.write(json.dumps(pair) + "\n")
                    if pair[1] == "[DONE]":
                        break
        wall = time.monotonic() - start
    reply, stats = parse_stream(events, wall, require_reasoning=require_reasoning)
    stats.update(label=label, request_sha256=hashlib.sha256(data).hexdigest())
    print(
        label,
        stats["finish"],
        stats["cache_n"],
        stats["prompt_n"],
        stats["n"],
        round(stats["decode_tps"], 2),
        stats["answer_chars"],
        flush=True,
    )
    return reply, stats


# Long, ordinary answers. Keep the completion limit close to the context size
# and record failures as well as successes so truncation cannot inflate coverage.
QUESTIONS = (
    "How does a rainbow form? Can you explain it to a curious ten-year-old?",
    "I'm visiting Edinburgh for two days by train. What would be a good itinerary if it rains?",
    "I have a Python function with a list as a default argument. Why does it keep old values? Show me how to fix it with an example.",
    "Can you compare a heat pump with a traditional boiler in plain English? What should I consider for an older house?",
    "Explain why the moon looks bigger near the horizon. Is it actually closer to us?",
)


def completed(row):
    return row["finish"] == "stop" and row["answer_chars"] > 0


def benchmark(port, output, rounds, tools, count, everyday=False, low=False):
    if low and not everyday:
        raise ValueError("Low effort is a separate everyday benchmark")
    url = f"http://127.0.0.1:{port}"
    output.mkdir(exist_ok=False, parents=True)
    with urllib.request.urlopen(url + "/v1/models", timeout=15) as response:
        if [m["id"] for m in json.load(response)["data"]] != [MODEL]:
            raise ValueError("Expected the local 35B hybrid")
    rows = []
    for run in range(rounds):
        if everyday:
            for i, text in enumerate(QUESTIONS):
                body = request_body([{"role": "user", "content": text}], run + 1, 1900, tools)
                if low:
                    body["thinking_budget_tokens"] = 512
                _, stats = run_chat(url, output, f"r{run}-question{i + 1}", body)
                if stats["cache_n"]:
                    raise ValueError("Unexpected prompt cache reuse on new chat")
                rows.append(stats | {"kind": "answer" if completed(stats) else "incomplete"})
            continue
        messages = []
        for turn, text in enumerate(("hello", "what is the meaning of life")):
            messages.append({"role": "user", "content": text})
            reply, stats = run_chat(
                url, output, f"r{run}-turn{turn + 1}", request_body(messages, run + 1, 1600, tools)
            )
            if stats["finish"] != "stop" or not reply["content"].strip():
                raise ValueError("Natural chat did not produce a completed answer")
            if turn and not stats["cache_n"]:
                raise ValueError("Expected prior conversation tokens in the prompt cache")
            if not turn and stats["cache_n"]:
                raise ValueError("Unexpected prompt cache reuse on new chat")
            messages.append(reply)
            rows.append(stats | {"kind": "turn" + str(turn + 1)})
        for i, prompt in enumerate(PROMPTS[:count]):
            body = request_body([{"role": "user", "content": prompt}], run, 512, tools)
            _, stats = run_chat(url, output, f"r{run}-long{i}", body)
            rows.append(stats | {"kind": "long"})
    summary = {
        k: aggregate([v for v in rows if v["kind"] == k]) for k in sorted({v["kind"] for v in rows})
    }
    result = {"model": MODEL, "tools": tools, "rounds": rounds, "results": rows, "summary": summary}
    result["reasoning_effort"] = "low" if low else "default"
    with (output / "summary.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8098)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--tools", action="store_true")
    parser.add_argument(
        "--everyday", action="store_true", help="Measure five ordinary questions through EOS"
    )
    parser.add_argument("--count", type=int, choices=range(4), default=3)
    parser.add_argument(
        "--low", action="store_true", help="Everyday suite with llama-ui Low (512 thinking tokens)"
    )
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Expected at least one round")
    benchmark(**vars(args))
