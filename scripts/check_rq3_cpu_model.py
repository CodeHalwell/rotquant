"""Run the patched CPU graph after building and loading its real binding."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_rq3_model import runtime_identity
from scripts.rq3_test_runtime import NativeTests


def check_output_modes(model, prompt):
    # Exercise the largest output on a prompt longer than the output limit.
    full = model.evaluate(prompt, reset=True, selected=16)
    if full.shape != (16, model.vocab) or not np.isfinite(full).all():
        raise ValueError("invalid maximum-size native logit selection")

    # Compare the same two batches with and without an attached sampler.
    prefix, last = prompt[:-1], prompt[-1:]
    model.evaluate(prefix, reset=True)
    expected = model.evaluate(last)
    model.evaluate(prefix, reset=True, selected=0)
    token = model.greedy(last)
    if token != int(expected.argmax()):
        raise ValueError("compact decode differs after no-logits prefill")
    before = model.inference_diagnostics
    empty = model.evaluate(prefix, reset=True, selected=0)
    after = model.inference_diagnostics
    if (empty.shape != (0, model.vocab) or after["no_logits_batches"] != before["no_logits_batches"] + 1
            or any(after[key] != before[key] for key in ("head_ops", "full_logit_rows", "compact_tokens"))):
        raise ValueError("zero-output prefill ran the head, returned logits or sampled a token")
    if model.greedy(last) != token:
        raise ValueError("compact sampler changed across a zero-output reset")
    np.testing.assert_array_equal(model.evaluate(prompt, reset=True, selected=16), full)


def check(library, fixture):
    runtime = NativeTests(library)
    with runtime.model(fixture, "CPU", 128) as model:
        prompt = np.arange(3, 20, dtype=np.int32)
        first = model.evaluate(prompt, reset=True)
        repeated = model.evaluate(prompt, reset=True)
        if not np.isfinite(first).all():
            raise ValueError("CPU prefill produced non-finite logits")
        np.testing.assert_array_equal(first, repeated)
        for _ in range(4):
            first = model.evaluate([int(first.argmax())])
            if not np.isfinite(first).all():
                raise ValueError("CPU graph produced non-finite logits")
        if not model.custom_ops:
            raise ValueError("CPU graph did not execute packed operators")
        check_output_modes(model, prompt)
        return {"passed": True, "runtime_files": runtime_identity(library),
                "custom_ops": model.custom_ops, "model": str(fixture),
                "boundary": "Tiny synthetic CPU graph; no GPU or model-quality claim"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.library, args.model), indent=2))
