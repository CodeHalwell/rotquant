"""Recover a direct Qwen4 package on CPU using only the original BF16 streams.

Fit per-expert gains jointly on real teacher dispatches. Re-encode FP16 scales
in place within each *new* frame. Keep the correction only when the entire
decoded mixture improves on the two selection windows. Can first refit codes
from BF16. Neither operation reads a confirmation window or another quantiser.
"""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from rotquant import qwen4_gain as gain
from rotquant.moe_cuda import route, shared
from scripts import qwen4_source_stream as stream
from scripts import qwen4_source_train as tr

GATE = "experts.gate_up_proj"
DOWN = "experts.down_proj"


def _select(docs, fit_windows):
    # Original six fitting docs, optional development expansion, then selection.
    if len(docs) != 72 or fit_windows not in (6, 22):
        raise ValueError("Expected pinned 6/2 or expanded 22/2 windows")
    items = docs[:6] + docs[8 : 8 + fit_windows - 6] + docs[6:8]
    tokens = torch.tensor(items)
    if tokens.shape != (fit_windows + 2, 128) or len(tokens.unique(dim=0)) != len(tokens):
        raise ValueError("Invalid fit or selection windows")
    return tokens


class Originals:
    """A read-only view of the streamed contents. Authenticate each tensor on use."""

    def __init__(self, cache, metadata, records, ple_sha256, wait=False):
        self.cache = Path(cache)
        self.root = self.cache / "source"
        self.metadata, self.docs, self.contract = stream._inputs(metadata, records)
        self.config = self.metadata["config"]
        self.inventory = self.metadata["inventory"]
        self.wait = wait
        path = self.cache / "ple72.safetensors"
        if path.is_symlink() or tr.sha(path) != ple_sha256:
            raise ValueError("Mismatched BF16 PLE slice")
        data = load_file(path)
        if wait:
            for k, spec in self.inventory.items():
                if k.startswith(tr.prep.PREFIX + "1.") and spec["dtype"] == "I64":
                    self.tensor(k)
        ids = stream._row_ids(self.root, self.metadata, self.docs)
        if (
            not torch.equal(data["ids"], ids)
            or data["rows"].shape != (len(ids), 128)
            or data["rows"].dtype != torch.bfloat16
            or not torch.isfinite(data["rows"]).all()
        ):
            raise ValueError("Invalid BF16 PLE addresses or values")
        self.table = {"ple_row_ids": ids, "ple_row_weights": data["rows"]}

    def tensor(self, name):
        spec = self.inventory[name]
        path = tr.prep._file(self.root, spec)
        if self.wait:
            tr.StagingSource.wait_for(self, path.with_suffix(".sha256"))
        if path.is_symlink():
            raise ValueError("Unexpected tensor link")
        return tr.prep.tensor(self.root, spec)

    def block(self, index):
        prefix = f"{tr.prep.PREFIX}{index}."
        state, mlp = {}, {}
        for name in self.inventory:
            if name.startswith(prefix):
                key = name.removeprefix(prefix)
                if key.startswith(tr.prep.TABLE):
                    continue
                if key.startswith("mlp."):
                    mlp[key[4:]] = self.tensor(name)
                else:
                    state[key] = self.tensor(name)
        if index == 1:
            state.update(self.table)
        return state, mlp

    def final(self):
        return {
            k.removeprefix("model.language_model."): self.tensor(k).float()
            for k in self.inventory
            if k == "lm_head.weight" or k.startswith("model.language_model.hyper_connection_mixer.")
        }


@torch.inference_mode()
def trace(layer, mlp, tokens, hidden):
    router = mlp["gate.weight"].float()
    fixed = [mlp[k].float() for k in tr.SHARED]
    signals = []

    def callback(x):
        ids, scores = route(x, router)
        y = gain.dispatch(x, ids, scores, mlp[GATE], mlp[DOWN]).sum(1)
        signals.append((x, ids, scores, y))
        return y + shared(x, fixed)

    out = torch.cat(
        [layer(h, t, callback) for h, t in zip(hidden.split(8), tokens.split(8), strict=True)]
    )
    if out.shape != hidden.shape or not torch.isfinite(out).all():
        raise ValueError("Invalid teacher trace")
    return out, tuple(torch.cat(v) for v in zip(*signals, strict=True))


def _error(predicted, target):
    d = target.double().square().sum()
    err = (predicted - target).double().square().sum()
    if not torch.isfinite(d + err) or d <= 0:
        raise ValueError("Invalid teacher or student mixture energy")
    return float(err / d)


@torch.no_grad()
def correct(frames, signals, roles, group):
    """Choose only on selection rows. Preserve the exact original frame lengths."""
    x, ids, scores, teacher = signals
    if len(x) <= 256 or len(x) % 128 or len(x) != len(teacher):
        raise ValueError("Expected fitting rows followed by two selection documents")
    split = len(x) - 256
    gates = tr._restore(frames["gate_up"], roles["gate_up"], group, device="cpu")
    down = tr._restore(frames["down"], roles["down"], group, device="cpu")
    values = gain.dispatch(x, ids, scores, gates, down)
    del down
    weights = gain.fit(ids[:split], values[:split], teacher[:split], len(gates))
    counts = torch.bincount(ids[:split].reshape(-1), minlength=len(gates))
    prior = values.sum(1)
    del values
    new = tr._stack(
        [
            gain.fold(row.tobytes(), float(g))
            for row, g in zip(frames["down"].numpy(), weights, strict=True)
        ],
        roles["down"]["frame_bytes"],
    )
    down = tr._restore(new, roles["down"], group, device="cpu")
    prediction = gain.dispatch(x, ids, scores, gates, down).sum(1)
    before = _error(prior[split:], teacher[split:])
    after = _error(prediction[split:], teacher[split:])
    accepted = after < before
    result = {
        "fit_before": _error(prior[:split], teacher[:split]),
        "fit_after": _error(prediction[:split], teacher[:split]),
        "selection_before": before,
        "selection_after": after,
        "accepted": accepted,
        "gain_mean": float(weights.mean()),
        "gain_std": float(weights.std()),
        "gain_clipped": int(((weights == 0.5) | (weights == 2)).sum()),
        "fit_route_counts": counts.tolist(),
        "unseen_experts": int((counts == 0).sum()),
    }
    return ({**frames, "down": new} if accepted else frames), result, weights.tolist()


def _fit(source, base, output, previous, options, tokens, hidden, i):
    start = time.monotonic()
    name = f"layer{i:02}"
    dst = output / "model" / (name + ".safetensors")
    receipt = output / (name + ".json")
    state, mlp = source.block(i)
    layer = tr.batched.make_layer(source.config, i, state, device="cpu")
    hidden, signals = trace(layer, mlp, tokens, hidden)
    del layer, state
    if receipt.exists():
        info = tr._read(receipt)
        if info["index"] != i or info["config"] != options:
            raise ValueError("Inconsistent recovery resume point")
        tr._verified(dst, info)
        return hidden, info
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    plan = previous["plan"]
    roles = tr._roles(plan, options.get("allocation"), i)
    with tempfile.TemporaryDirectory(dir=output) as folder:
        stage = Path(folder) / "bank.safetensors"
        if options["refit"]:
            summary = tr._save_layer(stage, mlp, *signals[:3], plan, options, i)
            frames = load_file(stage)
        else:
            summary = previous["layers"][i].copy()
            frames = load_file(base / dst.name)
        if any(not torch.equal(mlp[k], frames[k]) for k in tr.PROTECTED):
            raise ValueError("Protected branch differs from original")
        del mlp
        packed, stats, factors = correct(frames, signals, roles, plan["group_size"])
        counts = stats.pop("fit_route_counts")
        stats["fit_routes_sha256"] = tr.budgeter._digest(counts)
        file = Path(folder) / "corrected.safetensors"
        save_file(packed, file)
        # Original expert NMSE describes the pre-correction training selection.
        # Record the final mixture independently, with its own unit and split.
        info = {
            **summary,
            "index": i,
            "config": options,
            "sha256": tr.sha(file),
            "bytes": file.stat().st_size,
            "gain_calibration": stats,
            "proposed_gains": factors,
            "gain_route_counts": counts,
            "train_seconds": time.monotonic() - start,
        }
        expected = stage.stat().st_size if options["refit"] else previous["layers"][i]["bytes"]
        if info["bytes"] != expected:
            raise ValueError("Unexpected change in layer length")
        file.rename(dst)
        tr.write(receipt, info)
    return hidden, info


def recover(
    cache,
    metadata,
    records,
    ple_sha256,
    base,
    manifest_sha256,
    output,
    *,
    fit_windows=22,
    fit_slots=32,
    steps=None,
    batch_size=4,
    refinement_rounds=0,
    refinement_moves=8,
    allocation=None,
    allocation_sha256=None,
    resume=False,
    wait=False,
):
    base = Path(base).resolve(strict=True)
    output = Path(output).resolve()
    if (
        output.is_relative_to(base)
        or base.is_relative_to(output)
        or output.is_relative_to(Path(cache).resolve() / "source")
    ):
        raise ValueError("Choose a separate recovery directory")
    if (
        type(batch_size) is not int
        or not 1 <= batch_size <= 32
        or fit_slots not in (32, 64)
        or (steps is not None and (type(steps) is not int or steps < 0))
        or (steps is None and (allocation or refinement_rounds))
    ):
        raise ValueError("Invalid recovery recipe")
    src = Originals(cache, metadata, records, ple_sha256, wait)
    tokens = _select(src.docs, fit_windows)
    previous = tr.verify(base, manifest_sha256)
    if previous.get("recovery") or "gain_profile" in previous:
        raise ValueError("Use a direct baseline for gain calibration")
    if steps is None and previous.get("allocation"):
        raise ValueError("Use a uniform baseline for gain-only recovery")
    extra = tr._options(
        previous["plan"], allocation, allocation_sha256, refinement_rounds, refinement_moves
    )
    config = {
        "format": "qwen4-source-recovery-v1",
        "manifest_sha256": manifest_sha256,
        "source_sha256": tr.SOURCE,
        "ple_sha256": ple_sha256,
        "records_sha256": stream.RECORDS,
        "fit_windows": fit_windows,
        "fit_slots": fit_slots,
        "steps": steps,
        "batch_size": batch_size,
        "refit": steps is not None,
        "learn_rotation": False,
        "compare_rotations": False,
        "seed": 0,
        "code": {
            p.name: tr.sha(p)
            for p in map(Path, (__file__, gain.__file__, tr.__file__, tr.qat.__file__))
        },
        **extra,
    }
    model = output / "model"
    if resume:
        if tr._read(output / "config.json") != config or (model / "manifest.json").exists():
            raise ValueError("Only resume the identical unfinished recovery")
    else:
        output.mkdir(parents=True)
        model.mkdir()
        tr.write(output / "config.json", config)
    hidden = src.tensor(tr.prep.EMBED)[tokens].float().repeat(1, 1, src.config["hc_count"])
    layers = []
    for i in range(40):
        hidden, info = _fit(src, base, output, previous, config, tokens, hidden, i)
        layers.append(
            {
                k: v
                for k, v in info.items()
                if k not in ("measurements", "proposed_gains", "gain_route_counts", "config")
            }
        )
        print(i, info["gain_calibration"], round(info["train_seconds"], 2), flush=True)
    for key in ("body", "ple"):
        if not (model / key).exists():
            shutil.copytree(base / key, model / key)
        tr._verify_component(model / key, previous[key])
    if not (model / "tokenizer.json").exists():
        shutil.copyfile(base / "tokenizer.json", model / "tokenizer.json")
    manifest = {
        k: v
        for k, v in previous.items()
        if k not in ("refinement", "allocation", "allocation_sha256")
    }
    manifest.update(
        layers=layers, recovery={k: v for k, v in config.items() if k not in extra}, **extra
    )
    pin = tr.write(model / "manifest.json", manifest)
    tr.verify(model, pin)
    result = {
        "format": "qwen4-source-recovered-v1",
        "manifest_sha256": pin,
        "parent": manifest_sha256,
        "model": "model",
        "layers": 40,
        "artifact_bytes": tr._bytes(model),
        "budget": previous["budget"],
        "quality_passed": None,
        "promoted": False,
        "accepted_layers": sum(l["gain_calibration"]["accepted"] for l in layers),
    }
    tr.write(output / "recovery.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "metadata", "records", "base", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    for k in ("manifest-sha256", "ple-sha256"):
        parser.add_argument("--" + k, required=True)
    parser.add_argument("--allocation", type=Path)
    parser.add_argument("--allocation-sha256")
    parser.add_argument(
        "--steps", type=int, help="Refit from original experts before correcting scales"
    )
    parser.add_argument("--fit-windows", type=int, default=22, choices=(6, 22))
    parser.add_argument("--fit-slots", type=int, default=32, choices=(32, 64))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--refinement-rounds", type=int, default=0)
    parser.add_argument("--refinement-moves", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--wait", action="store_true", help="Wait for each tensor during a concurrent capture"
    )
    print(json.dumps(recover(**vars(parser.parse_args()))))
