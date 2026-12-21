"""Select a direct Qwen4 export on three development groups, keeping the last 16 closed.

Full-model prefixes are identical within a search arm. Reuse the exact
pre-final block states, recompute the final layer and score the entire
vocabulary. Search calibrated logits inside each forward. No scoring
function in this module receives the final comparison rows.
"""

import argparse
import itertools
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open

from rotquant import robust_search as bo
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_replay as replay
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_train as tr

OPTIONS = {"split": "development", "group_size": 16, "window_tokens": 127}
N = 48
SEED = 17
SCALES = (1.0, 0.94, 0.97, 1.03, 1.06)
INITIAL = (
    (1.0, 1.0, 1.0),
    (0.85, 0.925, 1.025),
    (1.1, 1.075, 0.975),
    (0.9, 1.05, 1.05),
    (1.1, 0.95, 0.95),
)


def grid():
    points = itertools.product(
        (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2),
        (0.9, 0.925, 0.95, 0.975, 1.0, 1.025, 1.05, 1.075, 1.1),
        (0.95, 0.975, 1.0, 1.025, 1.05),
    )
    return {f"p{i:03d}": v for i, v in enumerate(dict.fromkeys([*INITIAL, *points]))}


def nll(logits, ids, scales):
    if (
        logits.ndim != 2
        or ids.shape != (logits.shape[0],)
        or not torch.isfinite(logits).all()
        or not scales
        or any(not 0.5 <= v <= 1.5 for v in scales)
    ):
        raise ValueError("Invalid logit sweep")
    return [
        float(-(logits * v).log_softmax(-1).gather(1, ids[:, None]).double().mean()) for v in scales
    ]


def score(config, head, states, tokens, scales=SCALES):
    if len(states) != N or tokens.shape != (N, 128):
        raise ValueError("Use exactly 48 development windows")
    out = {str(v): [] for v in scales}
    for s, doc in zip(states, tokens, strict=True):
        z = screen.finish(config, head, s, device="cpu")[:-1]
        if z.shape != (127, config["vocab_size"]):
            raise ValueError("Unexpected logits")
        for values, x in zip(out.values(), nll(z, doc[1:], scales), strict=True):
            values.append(x)
        del z
    return out


def select_scale(sweep, control):
    if set(sweep) != {str(s) for s in SCALES} or any(len(row) != N for row in sweep.values()):
        raise ValueError("Incomplete inner sweep")
    # Leave the logit multiplier alone if the robust scores tie.
    report = bo.review({"control": control, **sweep}, baseline="control", **OPTIONS)
    return min(sweep, key=lambda k: (report["scores"][k]["robust_delta"], k != "1.0", k))


def search(evaluate, control, *, queries=3, verbose=True):
    """Compare equally many fresh proposals from common development anchors."""
    if type(queries) is not int or not 1 <= queries <= 8 or len(control) != N:
        raise ValueError("Invalid search controls")
    pool = grid()
    initial = list(pool)[: len(INITIAL)]
    measured = {}
    scales = {}
    sweeps = {}

    def batch(keys):
        for k in keys:
            table = evaluate(k, pool[k])
            choice = select_scale(table, control)
            sweeps[k] = table
            scales[k] = float(choice)
            measured[k] = table[choice]
            if verbose:
                print(
                    k, pool[k], choice, round(math.exp(math.fsum(measured[k]) / N), 5), flush=True
                )

    batch(initial)
    if sweeps["p000"]["1.0"] != control:
        raise ValueError("Baseline input changed")
    groups = bo.propose_batch(
        pool, measured, baseline="p000", initial=len(initial), seed=SEED, count=queries, **OPTIONS
    )
    batch(dict.fromkeys(itertools.chain.from_iterable(groups.values())))
    report = bo.review(measured, groups=groups, baseline="p000", **OPTIONS)
    next_groups = bo.propose_batch(
        pool, measured, baseline="p000", initial=len(initial), seed=SEED, count=queries, **OPTIONS
    )
    selected = report["selected"]
    return {
        **report,
        "scales": scales,
        "sweeps": sweeps,
        "initial": initial,
        "profile": [*pool[selected], scales[selected]],
        "seed": SEED,
        "queries_per_arm": queries,
        "pool_size": len(pool),
        "settings": {k: list(pool[k]) for k in measured},
        "next_experiments": {k: list(pool[k]) for k in next_groups["bayes"]},
    }


def choose_prefix(raw):
    if any(len(row) != N for row in raw.values()) or not set(replay.LABELS) <= set(raw):
        raise ValueError("Expected both IQ controls on exactly 48 development documents")
    return bo.review(raw, baseline=replay.BASE, **OPTIONS)


def _calibration(data, branch):
    gains = data["gains"]
    return gains if branch == replay.FIT else torch.ones_like(gains)


def _control_data(output):
    with safe_open(output / "student.safetensors", framework="pt") as f:
        return {
            "gains": f.get_tensor("gains"),
            **{k: f.get_slice(k)[:N] for name in replay.LABELS for k in (name, name + "_before")},
        }


@torch.inference_mode()
def run(root, records, replay_pin, output, *, overlay_pin=None, queries=3, threads=5):
    start = time.monotonic()
    model = root / "model"
    cached = root / "replay"
    if any(output.resolve().is_relative_to(p.resolve()) for p in (model, cached, root / "overlay")):
        raise ValueError("Use a separate search folder")
    output.mkdir(parents=True)
    receipt = replay.validate_payloads(root, cached, replay_pin)
    pin = receipt["manifest_sha256"]
    m = mixed.verify(model, pin)
    cfg = m["config"]
    docs = replay.documents(records)[:N]
    data = _control_data(cached)
    replacements = {}
    if overlay_pin is not None:
        from scripts import qwen4_matched_overlay as sparse

        replacements = sparse.load(root / "overlay", overlay_pin, pin)
    if replacements:
        # QAT replacements compete as their own full-model trajectory,
        # without gains that were fitted for different experts.
        print("Checking overlay", sum(map(len, replacements.values())), flush=True)
        before = {}

        def capture(i, h):
            if i == 39:
                before["state"] = h

        hidden, _, head = runtime.forward(
            model,
            m,
            docs,
            torch.ones_like(data["gains"]),
            overlay=replacements,
            threads=threads,
            capture=capture,
        )
        data["qat"] = hidden
        data["qat_before"] = before["state"]
        del head
    body = mixed.budget.load_body(model / "body", m["body"]["manifest_sha256"], device="cpu")
    state = screen.layer_state(body, 39, {})
    head = screen.final_state(body)
    del body
    baseline = {}
    for name in (*replay.LABELS, *(["qat"] if replacements else [])):
        baseline[name] = score(cfg, head, data[name], docs, scales=(1.0,))["1.0"]
        print("Prefix", name, math.exp(math.fsum(baseline[name]) / N), flush=True)
    prefix = choose_prefix(baseline)
    branch = prefix["selected"]
    tr.write(output / "prefix.json", {"report": prefix, "losses": baseline})
    bank = mixed.unpack(model / "layer39.safetensors", 39, threads)
    if branch == "qat" and 39 in replacements:
        runtime.patch(bank, replacements[39])
    gains = _calibration(data, branch)
    layer = screen.batched.make_layer(cfg, 39, state, device="cpu")

    def evaluate(name, settings):
        router, routed, shared = settings
        hidden, _ = replay.advance(
            layer, bank, docs, data[branch + "_before"], gains[39] * routed, router, shared
        )
        if name == "p000" and not torch.equal(hidden, data[branch]):
            raise ValueError("Cached final layer did not reproduce the control")
        rows = score(cfg, head, hidden, docs)
        tr.write(output / (name + ".json"), {"settings": list(settings), "nll": rows})
        return rows

    result = search(evaluate, baseline[branch], queries=queries)
    # Compare with the original control even if we changed the prefix.
    scores = result["sweeps"][result["selected"]][str(result["profile"][-1])]
    final = bo.review({"raw": baseline[replay.BASE], "selected": scores}, baseline="raw", **OPTIONS)
    chosen = final["selected"] == "selected"
    if not chosen:
        branch = replay.BASE
        gains = torch.ones_like(gains)
    profile = result["profile"] if chosen else [1.0, 1.0, 1.0, 1.0]
    report = {
        "format": "qwen4-matched-search-v1",
        "source": tr.SOURCE,
        "records": mixed.stream.RECORDS,
        "windows": [0, N],
        "manifest_sha256": pin,
        "replay_sha256": replay_pin,
        "overlay_sha256": overlay_pin,
        "prefix": prefix,
        "control_nll": baseline,
        "search": result,
        "vs_raw": final,
        "branch": branch,
        "profile": profile,
        "promoted": False,
        "quality_passed": None,
    }
    digest = tr.write(output / "search.json", report)
    print("Selection", branch, profile, digest, round(time.monotonic() - start, 2), flush=True)
    release = runtime.export(
        model,
        pin,
        output / "frozen",
        profile,
        gains,
        search_pin=digest,
        overlay=root / "overlay" if branch == "qat" else None,
        overlay_pin=overlay_pin if branch == "qat" else None,
    )
    return tr.write(output / "export.json", release)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "records", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--replay-pin", required=True)
    p.add_argument("--overlay-pin")
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--queries", type=int, default=3)
    print(run(**vars(p.parse_args())))
