"""Stream five direct IQ profiles on C4 development windows 16 through 31.

The encoder can still be running. Verify each published layer before replay,
then compare the consumed receipts with the sealed model before scoring.
All profiles share one decode per layer, with independent endogenous routes.
"""

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
from safetensors import safe_open

from rotquant import robust_search as robust
from scripts import qwen4_adaptive_build as build
from scripts import qwen4_adaptive_check as reference
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_check as check
from scripts import qwen4_matched_replay as replay
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_matched_search as search
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_train as tr

FIRST, STOP = 16, 32
N = STOP - FIRST
OPTIONS = {"split": "development", "group_size": 4, "window_tokens": 127}
PROFILES = {
    "identity": (1.0, 1.0, 1.0),
    "published": (0.85, 0.925, 1.025),
    "router": (0.85, 1.0, 1.0),
    "stronger": (0.85, 1.075, 1.025),
    "routed": (1.0, 1.05, 1.0),
}
SCALES = (1.0, 0.9, 0.92, 0.94, 0.97, 1.03, 1.06)
BASE = "identity@1.0"


def _inputs(parent, records):
    reference._pin(records, mixed.stream.RECORDS)
    # Authenticate the entire pinned file, but stop decoding JSON at row 31.
    raw = records.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    rows = []
    cursor = 0
    for i in range(STOP):
        separator = re.compile(r"\s*\[\s*" if i == 0 else r"\s*,\s*").match(raw, cursor)
        if separator is None:
            raise ValueError("Incomplete development records")
        row, cursor = decoder.raw_decode(raw, separator.end())
        if i >= FIRST:
            rows.append(row["ids"])
    tokens = torch.tensor(rows)
    if tokens.shape != (N, 128) or tokens.dtype != torch.long or len(tokens.unique(dim=0)) != N:
        raise ValueError("Expected 16 distinct C4 development windows")
    folder = parent / "traces"
    reference._pin(folder / "receipt.json", reference.C4_RECEIPT)
    receipt = tr._read(folder / "receipt.json")
    if receipt["config"] != trace.config() or receipt["files"]["reference"] != reference.C4_STATES:
        raise ValueError("Unexpected C4 teacher receipt")
    path = folder / "reference.safetensors"
    # Authenticate the file as opaque bytes. Map only the selection rows as tensors.
    reference._pin(path, reference.C4_STATES)
    with safe_open(path, framework="pt", device="cpu") as f:
        hidden = f.get_slice("hidden")[FIRST:STOP]
        routes = f.get_slice("routes")[:, FIRST * 128 : STOP * 128]
    trace.check_hidden(hidden, N)
    if routes.shape != (40, N * 128, 8):
        raise ValueError("Invalid teacher routes")
    for row in routes:
        trace.check_routes(row, N * 128)
    return tokens, hidden, routes


def _setup(run, cache, deadline):
    for name in ("plan", "body", "ple"):
        mixed.wait_for(run / (name + ".json"), deadline)
    for path, pin in (
        (cache / "sources.json", tr.SOURCE),
        (run / "traces/config.json", build.CONFIG),
        (run / "probe/report.json", build.PROBE),
        (run / "ple.json", build.PLE),
    ):
        reference._pin(path, pin)
    plan = tr._read(run / "plan.json")
    if plan != build.plan():
        raise ValueError("Changed adaptive search plan")
    m = {
        "format": build.FORMAT,
        "source": tr.SOURCE,
        "budget": mixed.CAP,
        "revision": tr.prep.REVISION,
        "config": tr._read(cache / "sources.json")["config"],
        "plan": plan,
        "body": tr._read(run / "body.json"),
        "ple": tr._read(run / "ple.json"),
    }
    build.validate_metadata(m)
    for name in ("body", "ple"):
        tr._verify_component(run / "model" / name, m[name])
    return m, tr.sha(run / "plan.json")


def _layer(run, i, plan_pin, deadline):
    key = f"layer{i:02}"
    receipt = run / (key + ".json")
    mixed.wait_for(receipt, deadline)
    info = tr._read(receipt)
    traced = run / "traces" / (key + ".json")
    src = tr._read(traced)
    if (
        info["plan"] != plan_pin
        or info["trace"] != src["sha256"]
        or src["index"] != i
        or src["config"] != build.CONFIG
        or info["counts"] != src["fit_counts"]
    ):
        raise ValueError("Inconsistent calibration or plan at layer " + str(i))
    reference._pin(traced.with_suffix(".safetensors"), src["sha256"])
    payload = run / "model" / (key + ".safetensors")
    mixed._validate(info["layer"], payload, i)
    return payload, info["layer"], tr.sha(receipt), tr.sha(traced)


def _seal(run, m, plan_pin, rows, packed, traced, deadline):
    """Match exactly what was consumed against the complete authenticated package."""
    mixed.wait_for(run / "model.json", deadline)
    mixed.wait_for(run / "traces/receipt.json", deadline)
    reference._pin(run / "plan.json", plan_pin)
    if tr._read(run / "traces/receipt.json") != {"config": build.CONFIG, "layers": traced}:
        raise ValueError("Changed calibration stream")
    for i, (a, b) in enumerate(zip(packed, traced, strict=True)):
        key = f"layer{i:02}.json"
        reference._pin(run / key, a)
        reference._pin(run / "traces" / key, b)
    report = tr._read(run / "model.json")
    model = run / "model"
    pin = report["manifest_sha256"]
    actual = mixed.verify(model, pin)
    if (
        len(rows) != 40
        or len(packed) != 40
        or actual != {**m, "layers": rows}
        or report["source"] != tr.SOURCE
        or report["quality_passed"] is not None
        or report["promoted"] is not False
        or report["artifact_bytes"] != tr._bytes(model)
        or not 0 < report["artifact_bytes"] <= mixed.CAP
    ):
        raise ValueError("Stream differs from completed adaptive package")
    return pin


def _router_probe(x, gate):
    """Compare positive router rescaling on exactly the same activation rows."""
    a, p = mixed.rec.route(x, gate)
    b, q = mixed.rec.route(x, gate * 0.85)
    trace.check_routes(a, len(x), p)
    trace.check_routes(b, len(x), q)

    def aligned(ids, weights):
        return x.new_zeros((len(x), len(gate))).scatter_(1, ids, weights)

    diff = (aligned(a, p) - aligned(b, q)).abs()
    return {
        "tokens": len(x),
        "top1_changed": int((a[:, 0] != b[:, 0]).sum()),
        "order_changed": int((a != b).any(1).sum()),
        "assignment_changed": int((a.sort(1).values != b.sort(1).values).any(1).sum()),
        "weight_changed": int((diff > 0).any(1).sum()),
        "absolute_weight_delta": float(diff.double().sum()),
    }


def _probe_layer(layer, gate, stats):
    def wrapped(hidden, tokens, callback):
        def measured(x):
            stats.append(_router_probe(x, gate))
            return callback(x)

        return layer(hidden, tokens, measured)

    return wrapped


def _stream(run, m, plan_pin, tokens, threads, deadline):
    start = time.monotonic()
    model = run / "model"
    body, table = screen.body_and_table(model, m, tokens)
    initial = body.pop("embed_tokens.weight")[tokens].float().repeat(1, 1, m["config"]["hc_count"])
    states = dict.fromkeys(PROFILES, initial)
    del initial
    routes = {k: [] for k in states}
    rows, packed, traced, stats = [], [], [], []
    gains = torch.ones(40, 256, dtype=torch.float32)
    for i in range(40):
        path, row, receipt, trace_pin = _layer(run, i, plan_pin, deadline)
        rows.append(row)
        packed.append(receipt)
        traced.append(trace_pin)
        layer = screen.batched.make_layer(
            m["config"], i, screen.layer_state(body, i, table), device="cpu"
        )
        bank = mixed.unpack(path, i, threads)
        for name, (router, routed, shared) in PROFILES.items():
            active = (
                _probe_layer(layer, bank["gate.weight"].float(), stats)
                if i == 0 and name == "identity"
                else layer
            )
            states[name], ids = replay.advance(
                active, bank, tokens, states[name], gains[i] * routed, router, shared
            )
            routes[name].append(ids)
        del active, layer, bank
        print("Profiles", i, round(time.monotonic() - start, 1), flush=True)
    pin = _seal(run, m, plan_pin, rows, packed, traced, deadline)
    if not stats or sum(row["tokens"] for row in stats) != tokens.numel():
        raise ValueError("Incomplete same-input router check")
    probe = {key: sum(row[key] for row in stats) for key in stats[0]}
    probe["mean_weight_l1"] = probe.pop("absolute_weight_delta") / probe["tokens"]
    probe.update(layer=0, router_scale=0.85)
    return (
        pin,
        states,
        {k: torch.stack(v) for k, v in routes.items()},
        screen.final_state(body),
        gains,
        probe,
    )


def _sweep(config, head, states, tokens):
    if len(states) != N or tokens.shape != (N, 128):
        raise ValueError("Incorrect selection window count")
    values = {str(scale): [] for scale in SCALES}
    for h, doc in zip(states, tokens, strict=True):
        z = screen.finish(config, head, h, device="cpu")[:-1]
        if z.shape != (127, config["vocab_size"]):
            raise ValueError("Incomplete full-vocabulary logits")
        for dst, loss in zip(values.values(), search.nll(z, doc[1:], SCALES), strict=True):
            dst.append(loss)
        del z
    return values


def select(sweeps):
    if set(sweeps) != set(PROFILES) or any(
        set(table) != {str(s) for s in SCALES} or any(len(row) != N for row in table.values())
        for table in sweeps.values()
    ):
        raise ValueError("Expected every trajectory and scale on the same 16 windows")
    losses = {
        f"{name}@{scale}": row for name, table in sweeps.items() for scale, row in table.items()
    }
    report = robust.review(losses, baseline=BASE, **OPTIONS)
    name, scale = report["selected"].split("@")
    # Full-trajectory controls use the same multipliers on the final block.
    return report, name, [*PROFILES[name], *PROFILES[name], float(scale)]


def _compare(
    config, cache, head, states, routes, teacher, teacher_ids, tokens, name, profile, sweeps
):
    scores = check._score(
        config,
        check.teacher_head(cache),
        head,
        {"bf16": teacher, "parent": states["identity"], "candidate": states[name]},
        tokens,
        profile[-1],
    )
    for key, loss in (
        ("parent", sweeps["identity"]["1.0"]),
        ("candidate", sweeps[name][str(profile[-1])]),
    ):
        if not all(
            math.isclose(obs[0], expected, abs_tol=1e-7, rel_tol=1e-6)
            for obs, expected in zip(scores[key], loss, strict=True)
        ):
            raise ValueError("Final scale sweep did not reproduce scoring")
    return reference._metrics(
        scores,
        {"bf16": teacher_ids, "parent": routes["identity"], "candidate": routes[name]},
        N,
        128,
    )


@torch.inference_mode()
def run(run, parent, cache, records, *, threads=4):
    run, parent, cache, records = map(Path, (run, parent, cache, records))
    output = run / "study"
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if (
        type(threads) is not int
        or not 1 <= threads <= 64
        or any(
            p.is_symlink()
            for p in (run, run / "model", run / "traces", parent, parent / "traces", cache)
        )
        or any(output.resolve().is_relative_to(p.resolve()) for p in (parent, cache))
    ):
        raise ValueError("Expected direct, separate local inputs and CPU threads")
    tokens, teacher, teacher_ids = _inputs(parent, records)
    deadline = time.monotonic() + 6 * 3600
    m, plan_pin = _setup(run, cache, deadline)
    output.mkdir()
    context = {
        "source": tr.SOURCE,
        "records": mixed.stream.RECORDS,
        "windows": [FIRST, STOP],
        "plan_sha256": plan_pin,
        "teacher_sha256": reference.C4_STATES,
        "threads": threads,
        "settings": {k: list(v) for k, v in PROFILES.items()},
        "scales": list(SCALES),
        **OPTIONS,
        "quality_passed": None,
        "promoted": False,
    }
    inputs_pin = trace.write(output / "inputs.json", context)
    pin, states, routes, head, gains, probe = _stream(run, m, plan_pin, tokens, threads, deadline)
    replay_pin = trace.write(
        output / "replay.json",
        {
            "inputs_sha256": inputs_pin,
            "manifest_sha256": pin,
            "router_probe": probe,
            "per_expert_gains": "identity",
        },
    )
    sweeps = {}
    for name in PROFILES:
        sweeps[name] = _sweep(m["config"], head, states[name], tokens)
        print(
            "Scored",
            name,
            {s: math.exp(math.fsum(v) / N) for s, v in sweeps[name].items()},
            flush=True,
        )
    report, branch, profile = select(sweeps)
    metrics = _compare(
        m["config"],
        cache,
        head,
        states,
        routes,
        teacher,
        teacher_ids,
        tokens,
        branch,
        profile,
        sweeps,
    )
    reference._pin(output / "inputs.json", inputs_pin)
    reference._pin(output / "replay.json", replay_pin)
    reference._pin(records, mixed.stream.RECORDS)
    reference._pin(parent / "traces/reference.safetensors", reference.C4_STATES)
    digest = trace.write(
        output / "search.json",
        {
            **context,
            "format": "qwen4-adaptive-search-v1",
            "manifest_sha256": pin,
            "replay_sha256": replay_pin,
            "overlay_sha256": None,
            "branch": branch,
            "profile": profile,
            "router_probe": probe,
            "search": {**report, "sweeps": sweeps},
            "baseline": "adaptive identity with unit logits",
            "vs_raw": metrics,
        },
    )
    print("Selection", branch, profile, metrics["candidate_vs_bf16"], flush=True)
    release = runtime.export(
        run / "model", pin, output / "frozen", profile, gains, search_pin=digest
    )
    frozen = output / "frozen"
    if (
        release["search_sha256"] != digest
        or release["budget_bytes"] != mixed.CAP
        or release["quality_passed"] is not None
        or release["promoted"] is not False
        or release["artifact_bytes"] != tr._bytes(frozen)
        or not 0 < release["artifact_bytes"] <= mixed.CAP
    ):
        raise ValueError("Frozen package differs from search receipt")
    reference._pin(output / "search.json", digest)
    reference._pin(frozen / "manifest.json", release["manifest_sha256"])
    print("Frozen", release["manifest_sha256"], release["artifact_bytes"], flush=True)
    return trace.write(output / "export.json", release)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "parent", "cache", "records"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(run(**vars(args)))
