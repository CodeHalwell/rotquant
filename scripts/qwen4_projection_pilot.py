"""Measure profile sensitivity on the direct 12 GB build using C4 development only."""

import argparse
import math
import time
from pathlib import Path

import torch

from rotquant import robust_search
from scripts import qwen4_adaptive_search as dev
from scripts import qwen4_matched as iq
from scripts import qwen4_matched_replay as replay
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_screen as screen
from scripts import qwen4_tier as tier

VALUE = "layers.1.ple.value_proj.weight"
PROFILES = {
    "base": (1.0, 0.85, 0.925, 1.025),
    "value94": (0.94, 0.85, 0.925, 1.025),
    "value80": (0.80, 0.85, 0.925, 1.025),
    "value110": (1.10, 0.85, 0.925, 1.025),
    "soft": (0.94, 0.7, 0.925, 1.025),
    "neutral": (0.94, 0.95, 0.975, 1.0),
}


def scale_value(data, scale):
    if type(scale) not in (int, float) or not 0.5 <= scale <= 1.5:
        raise ValueError("Invalid n-gram gain")
    if scale != 1.0:
        w = data[VALUE]
        data[VALUE] = (w.float() * scale).to(w.dtype)


@torch.inference_mode()
def run(base, parent, records, output, threads):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    start = time.monotonic()
    model, m, profile, gains, overlay = tier.runtime.load(base / "refined/study/frozen", tier.BASE)
    if overlay or not (gains == 1).all() or profile != list(PROFILES["base"][1:]) * 2 + [0.97]:
        raise ValueError("Unexpected independent baseline")
    tokens, _, _ = dev._inputs(parent, records)
    cfg = m["config"]
    body, table = screen.body_and_table(model, m, tokens)
    h = body.pop("embed_tokens.weight")[tokens].float().repeat(1, 1, cfg["hc_count"])
    states = dict.fromkeys(PROFILES, h)
    del h
    for i in range(40):
        bank = iq.unpack(model / f"layer{i:02}.safetensors", i, threads)
        for k, (value, gate, routed, shared) in PROFILES.items():
            b = body.copy()
            if i == 1:
                scale_value(b, value)
            layer = screen.batched.make_layer(cfg, i, screen.layer_state(b, i, table), device="cpu")
            states[k], _ = replay.advance(
                layer, bank, tokens, states[k], gains[i] * routed, gate, shared
            )
            del layer, b
        del bank
        print(i, round(time.monotonic() - start, 1), flush=True)
    head = screen.final_state(body)
    sweeps = {k: dev._sweep(cfg, head, v, tokens) for k, v in states.items()}
    ref = base / "refined/study/search.json"
    tier.check._pin(ref, "bb3d8e0ec5f3f420bce19b2b993f3d4e6118fb2afd52732e0204cdcc162be0c2")
    delta = max(
        abs(a - b)
        for a, b in zip(sweeps["base"]["0.97"], tier.tr._read(ref)["reference"], strict=True)
    )
    selection = robust_search.review(
        {k + "@" + s: v for k, d in sweeps.items() for s, v in d.items()},
        baseline="base@0.97",
        **dev.OPTIONS,
    )
    print(
        selection["selected"],
        {k: min((math.exp(sum(v) / len(v)), s) for s, v in d.items()) for k, d in sweeps.items()},
        delta,
        flush=True,
    )
    return trace.write(
        output,
        {
            "format": "qwen4-projection-pilot-v1",
            "split": "development",
            "base": tier.BASE,
            "windows": [16, 32],
            "records": iq.stream.RECORDS,
            "profiles": PROFILES,
            "sweeps": sweeps,
            "selection": selection,
            "max_reference_nll_delta": delta,
            "promoted": False,
            "quality_passed": None,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "parent", "records", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(run(**vars(args)))
