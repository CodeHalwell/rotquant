"""Validate the full rank-nine model with seven-bit n-gram recovery under 18 GB."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from rotquant.pack import _unpack_words
from scripts import qwen4_ple_recover as recover
from scripts import qwen4_ple_screen as screen
from scripts.optimise_qwen4_prefix import sha, write
from scripts.optimise_qwen4_small import load_model
from scripts.qwen4_route_fit import read
from scripts.qwen4_route_teacher import TRAIN, records
from scripts.qwen4_small_body import _words

SHAPE = (16, 128, 128)


def encode(matrices):
    if matrices.shape != SHAPE or matrices.dtype != torch.float16 or not matrices.isfinite().all():
        raise ValueError("Expected 16 finite half-precision maps")
    x = matrices.float()
    scales = (x.abs().amax(-1, keepdim=True) / 63).clamp_min(2**-24).half()
    codes = (x / scales.float()).round().clamp(-63, 63).int() + 63
    return {"scales": scales, "words": _words(codes.contiguous(), 7)}


def decode(payload):
    if set(payload) != {"scales", "words"}:
        raise ValueError("Unexpected seven-bit map keys")
    scales, words = payload["scales"], payload["words"]
    if words.shape != (57344,) or words.dtype != torch.int32:
        raise ValueError("Unexpected seven-bit map shape")
    if (
        scales.shape != (16, 128, 1)
        or scales.dtype != torch.float16
        or (scales <= 0).any()
        or not scales.isfinite().all()
    ):
        raise ValueError("Invalid seven-bit map scales")
    values = _unpack_words(words, 7).view(*SHAPE) - 63
    if values.max() > 63:
        raise ValueError("Reserved seven-bit map code")
    result = (values * scales.float()).half()
    if not result.isfinite().all():
        raise ValueError("Nonfinite seven-bit table maps")
    return result


def _parent(work, inputs):
    decision = screen.validation.select(work, inputs)
    if decision != read(work / "selection.json"):
        raise ValueError("Parent selection changed")
    response = read(work / "residual/screen.json")
    ple = read(work / "table_screen/screen.json")
    if not response["lock_sha256"] or ple["lock_sha256"] or ple["spec"]["method"] != "heads":
        raise ValueError("Expected rank-nine incumbent and per-head map winner")
    pin = response["lock_sha256"]
    if (
        response["spec"]["parent"] != decision["selected"]
        or ple["spec"]["parent_lock"] != response["spec"]["parent_lock"]
    ):
        raise ValueError("Different validation parents")
    lock = read(work / "corrected/lock.json", pin)
    val = read(work / "measured/corrected/validation.json")
    if not math.isclose(screen.validation._ppl(val["nll"]), ple["incumbent_ppl"], rel_tol=1e-5):
        raise ValueError("Previous validation result changed")
    return pin, lock, val


@torch.inference_mode()
def run(work, inputs):
    pin, lock, val = _parent(work, inputs)
    dest = work / "joint_screen"
    dest.mkdir()
    model, branches, table = load_model(work / "corrected/model", lock["manifest_sha256"])
    fitting, _ = records(inputs)
    rows, teacher = screen._rows(work, fitting[:TRAIN])
    packed = table(rows.cuda()).cpu()
    matrices = recover.fit(rows, packed, teacher, groups=16)
    path = dest / screen.FILE
    save_file(encode(matrices), path)
    restored = decode(load_file(path))
    docs = [torch.tensor(r["ids"], device="cuda") for r in fitting[TRAIN:]]
    trials = screen._validate(model, branches, docs, {"heads": {"matrices": restored}}, val)
    spec = {
        "parent": "corrected",
        "parent_lock": pin,
        "training_sha256": sha(work / "reference/training.json"),
        "method": "heads",
        "bits": 7,
        "sha256": sha(path),
        "bytes": path.stat().st_size,
    }
    digest = None
    if trials[1]["ppl"] < min(trials[0]["ppl"], val["ppl"]):
        digest = screen.seal(work / "corrected", pin, work / "joint", path, spec, ple=True)
    result = {"spec": spec, "validation": trials, "lock_sha256": digest}
    print("joint", write(dest / "screen.json", result), digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "inputs"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
