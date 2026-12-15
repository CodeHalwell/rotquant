"""Fit a rank-nine response to router probabilities within the remaining 18 GB budget."""

from __future__ import annotations

import argparse
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from rotquant import moe_cuda
from scripts import qwen4_route_residual as residual
from scripts import qwen4_route_select as validation
from scripts.optimise_qwen4_prefix import sha, write
from scripts.optimise_qwen4_small import JOINT_FORMAT, PLE_FORMAT, RESIDUAL_FORMAT, load_model
from scripts.qwen4_full_metrics import _score
from scripts.qwen4_route_fit import read
from scripts.qwen4_route_teacher import LAYERS, TRAIN, WIDTH, records

FILE = "route_residual.safetensors"
RANK = 9
RIDGE = 0.5


class Corrected:
    """Apply the correction to the routed path, preserving taps and offload accounting."""

    def __init__(self, target, coefficients, basis):
        self.target = target
        self.coefficients = coefficients
        self.basis = basis

    @property
    def nbytes(self):
        return self.target.nbytes + self.coefficients.nbytes + self.basis.nbytes

    @property
    def host_nbytes(self):
        return getattr(self.target, "host_nbytes", 0)

    def __call__(self, x, ids, scores):
        y = self.target(x, ids, scores)
        # Preserve the CUDA expert interface for invalid routes, which returns NaNs.
        return y + residual.apply(ids.clamp(0, 255), scores, self.coefficients, self.basis)


def _bind(branches, data, strength):
    shapes = {"coefficients": (LAYERS, 256, RANK), "basis": (LAYERS, RANK, 2048)}
    if len(branches) != LAYERS or set(data) != shapes.keys() or strength not in (0.5, 1.0):
        raise ValueError("Invalid correction parameters")
    for key, shape in shapes.items():
        v = data[key]
        if v.dtype != torch.float16 or v.shape != shape or not v.isfinite().all():
            raise ValueError("Invalid response factors")
    for i, branch in enumerate(branches):
        c, b = [data[k][i].to(branch.device, torch.float32) for k in shapes]
        branch.experts = Corrected(branch.experts, c, b * strength)


def install(root, branches, spec):
    path = root / FILE
    if path.is_symlink() or path.stat().st_size != spec["bytes"] or sha(path) != spec["sha256"]:
        raise ValueError("Invalid correction checksum or size")
    if spec["rank"] != RANK:
        raise ValueError("Invalid correction rank")
    _bind(branches, load_file(path), spec["strength"])


@contextmanager
def _patched(branches, data, strength):
    originals = [b.experts for b in branches]
    try:
        _bind(branches, data, strength)
        yield
    finally:
        for branch, original in zip(branches, originals, strict=True):
            branch.experts = original


def _response(branch, trace):
    x, ids, scores, teacher = (trace[k] for k in ("x", "ids", "scores", "output"))
    if x.shape != (TRAIN * WIDTH, 2048) or teacher.shape != x.shape:
        raise ValueError("Expected only the training windows")
    # Use the exact original routing probabilities and inputs. Keep temporary
    # allocations within the same bounds as a single uncached document.
    parts = []
    for sl in range(0, len(x), WIDTH):
        s = slice(sl, sl + WIDTH)
        routed = branch.experts(x[s], ids[s], scores[s])
        parts.append(routed + moe_cuda.shared(x[s], branch.fixed))
    err = teacher - torch.cat(parts)
    c, b = residual.fit(ids, scores, err, rank=RANK, ridge=RIDGE)
    pred = residual.apply(ids, scores, c.float(), b.float())
    return c.cpu(), b.cpu(), [float(err.square().sum()), float((err - pred).square().sum())]


def _fit(ref, branches):
    stats = read(ref / "routing.json", read(ref / "reference.json")["fit_sha256"])
    coefficients, bases, diagnostics = [], [], []
    for i, (branch, row) in enumerate(zip(branches, stats, strict=True)):
        path = ref / f"fit{i:02}.safetensors"
        if row["layer"] != i or row["split"] != "calibration" or sha(path) != row["trace_sha256"]:
            raise ValueError("Invalid calibration trace")
        c, b, losses = _response(branch, load_file(path, device=str(branch.device)))
        coefficients.append(c)
        bases.append(b)
        diagnostics.append(losses)
        print("residual", i + 1, losses, flush=True)
    data = {"coefficients": torch.stack(coefficients), "basis": torch.stack(bases)}
    return data, diagnostics


def _link_immutable(parent, out):
    out.mkdir(parents=True)
    for path in (parent / "model").rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected model link")
        if path.is_file() and path != parent / "model/manifest.json":
            dst = out / path.relative_to(parent / "model")
            dst.parent.mkdir(exist_ok=True, parents=True)
            os.link(path, dst)


def _layout(ple, manifest, spec):
    if "ple_recovery" in manifest:
        raise ValueError("N-gram correction already present")
    if "route_residual" in manifest:
        if not ple or spec.get("bits") != 7 or manifest["format"] != RESIDUAL_FORMAT:
            raise ValueError("Invalid joint recovery")
        return "joint", JOINT_FORMAT
    if ple:
        return "recovered_table", PLE_FORMAT
    return "corrected", RESIDUAL_FORMAT


def seal(parent, pin, dest, factors, spec, *, ple=False):
    """Create a self-contained checkpoint, reusing only the parent's immutable files."""
    lock = read(parent / "lock.json", pin)
    manifest = read(parent / "model/manifest.json", lock["manifest_sha256"])
    recipe = read(parent / "recipe.json", lock["recipe_sha256"])
    label, fmt = _layout(ple, manifest, spec)
    if dest.exists() or dest.is_symlink():
        raise ValueError("Need a fresh output")
    if (
        spec["parent_lock"] != pin
        or sha(factors) != spec["sha256"]
        or factors.stat().st_size != spec["bytes"]
    ):
        raise ValueError("Mismatched correction files")
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "corrected"
        out = stage / "model"
        _link_immutable(parent, out)
        os.link(factors, out / ("ple_recovery.safetensors" if ple else FILE))
        for doc in (manifest, recipe):
            doc["spec"]["name"] = label
            doc["ple_recovery" if ple else "route_residual"] = spec
        manifest["format"] = fmt
        lock["manifest_sha256"] = write(out / "manifest.json", manifest)
        lock["recipe_sha256"] = write(stage / "recipe.json", recipe)
        lock["artifact_bytes"] = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        if lock["artifact_bytes"] > validation.LIMIT:
            raise ValueError("Complete corrected checkpoint exceeds budget")
        digest = write(stage / "lock.json", lock)
        stage.rename(dest)
    return digest


def _screen(model, branches, docs, data, original):
    trials = []
    for strength in (0.0, 0.5, 1.0):
        if strength:
            with _patched(branches, data, strength):
                score, _ = _score(model, docs, branches)
        else:
            score, _ = _score(model, docs, branches)
            if not torch.allclose(
                score["nll"], torch.tensor(original["nll"]), atol=5e-5, rtol=1e-5
            ):
                raise ValueError("Parent validation scores changed")
        values = score["nll"]
        ppl = validation._ppl(values)
        trials.append(
            {"strength": strength, "ppl": ppl, "document_nll": values.double().mean(1).tolist()}
        )
        print("validation", strength, ppl, flush=True)
    return trials


@torch.inference_mode()
def run(work, inputs):
    decision = validation.select(work, inputs)
    if decision != read(work / "selection.json"):
        raise ValueError("Validation selection changed")
    name = decision["selected"]
    evidence = decision["trials"][name]
    parent = work / name
    pin = evidence["lock_sha256"]
    lock = read(parent / "lock.json", pin)
    original = read(work / "measured" / name / "validation.json", evidence["validation_sha256"])
    dest = work / "residual"
    dest.mkdir()
    model, branches, _ = load_model(parent / "model", lock["manifest_sha256"])
    ref = work / "reference"
    data, diagnostics = _fit(ref, branches)
    factors = dest / FILE
    save_file(data, factors)
    docs = [torch.tensor(r["ids"], device="cuda") for r in records(inputs)[0][TRAIN:]]
    trials = _screen(model, branches, docs, data, original)
    best = min(trials, key=lambda r: r["ppl"])
    spec = {
        "parent_lock": pin,
        "parent": name,
        "strength": best["strength"],
        "rank": RANK,
        "ridge": RIDGE,
        "training_sha256": sha(ref / "training.json"),
        "sha256": sha(factors),
        "bytes": factors.stat().st_size,
    }
    digest = None
    if best["strength"] and best["ppl"] < original["ppl"]:
        digest = seal(parent, pin, work / "corrected", factors, spec)
    summary = {"spec": spec, "layer_sse": diagnostics, "validation": trials, "lock_sha256": digest}
    print("screen", write(dest / "screen.json", summary), digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "inputs"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
