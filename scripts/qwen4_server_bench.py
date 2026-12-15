"""Benchmark 32 or 128 generated tokens after a fixed, uncached 128-token prompt."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen

from scripts.qwen35_half_speed import PROMPT_SHA, _prompt


def _request(port, route, body=None):
    req = Request(
        f"http://127.0.0.1:{port}/{route}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=600) as stream:
        return json.load(stream)


def _save(file, payload):
    with file.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)


def benchmark(port, alias, records, output, rounds=5, n_predict=32):
    if n_predict not in (32, 128):
        raise ValueError("Expected 32 or 128 generated tokens")
    if not 0 < port < 65536 or not alias.strip() or rounds < 1:
        raise ValueError("Expected a local server, model alias and timed rounds")
    settings = {
        "temperature": 0,
        "cache_prompt": False,
        "n_predict": n_predict,
        "ignore_eos": True,
        "seed": 0,
        "return_tokens": True,
    }
    params = {"prompt": _prompt(records).tolist(), **settings}
    if _request(port, "health")["status"] != "ok" or [
        m["id"] for m in _request(port, "v1/models")["data"]
    ] != [alias]:
        raise RuntimeError("Wrong model or unhealthy server")
    output.mkdir(parents=True)
    times = []
    for i in range(rounds + 1):
        start = time.monotonic()
        response = _request(port, "completion", params)
        row = response["timings"]
        row["wall_seconds"] = time.monotonic() - start
        _save(output / f"round{i}.json", response)
        if (
            row["prompt_n"] != 128
            or row["cache_n"] != 0
            or row["predicted_n"] != n_predict
            or len(response["tokens"]) != n_predict
            or response["truncated"]
            or any(
                not math.isfinite(row[key]) or row[key] <= 0
                for key in ("wall_seconds", "prompt_per_second", "predicted_per_second")
            )
        ):
            raise RuntimeError("Incomplete or cached benchmark request")
        if i > 0:
            times.append(row)
    summary = {
        "prompt_sha256": PROMPT_SHA,
        "alias": alias,
        "settings": settings,
        "rounds": times,
        "median_pp": statistics.median(t["prompt_per_second"] for t in times),
        "median_tg": statistics.median(t["predicted_per_second"] for t in times),
        "median_e2e": statistics.median(n_predict / t["wall_seconds"] for t in times),
    }
    _save(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alias", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--n-predict", type=int, choices=(32, 128), default=32)
    print(json.dumps(benchmark(**vars(parser.parse_args()))))
