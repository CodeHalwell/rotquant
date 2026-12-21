"""Build nested 13/14 GB Qwen4 packages with binary residuals on routed IQ experts."""

import argparse
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from rotquant import qwen4_residual_bits as bits
from scripts import qwen4_adaptive_build as build
from scripts import qwen4_adaptive_check as check
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_train as tr

FORMAT = "qwen4-adaptive-routed-binary-v1"
BASE = "a875035dbc2a835fb4a86f9ff510cc1aec8d9bae8f1997d9b496ded43314bab0"
MODELS = {13: 2280, 14: 4540}
ROLES = {"gate_up": mixed.rec.GATE, "down": mixed.rec.DOWN}
N = build.N


def allocate(scores, total, previous=None, floor=8):
    if (
        scores.ndim != 2
        or not torch.isfinite(scores).all()
        or (scores < 0).any()
        or type(total) != int
        or not 0 < total <= scores.numel()
        or floor < 1
    ):
        raise ValueError("Invalid allocation inputs")
    used = torch.zeros_like(scores, dtype=torch.bool)
    order = scores.argsort(dim=1, descending=True, stable=True)
    if previous is not None:
        if len(previous) != len(scores):
            raise ValueError("Invalid previous allocation")
        for i, idx in enumerate(previous):
            if order[i, : len(idx)].tolist() != idx:
                raise ValueError("Non-prefix allocation")
            used[i, idx] = True
    for i in range(len(used)):
        used[i, order[i, : int(used[i].sum()) + floor]] = True
    left = total - int(used.sum())
    if left < 0:
        raise ValueError("Insufficient incremental capacity")
    idx = scores.masked_fill(used, -1.0).flatten().argsort(descending=True, stable=True)
    used.flatten()[idx[:left]] = True
    return [row[mask[row]].tolist() for row, mask in zip(order, used, strict=True)]


def plan(run):
    """Rank traffic by squared teacher dispatch weight and measured layer distortion."""
    check._pin(run / "traces/config.json", build.CONFIG)
    if tr._read(run / "traces/receipt.json") != {
        "config": build.CONFIG,
        "layers": [tr.sha(run / "traces" / f"layer{i:02}.json") for i in range(40)],
    }:
        raise ValueError("Invalid teacher receipts")
    scores = []
    for i in range(40):
        _, ids, p, pin = build.load_trace(run, i)
        info = tr._read(run / f"layer{i:02}.json")
        if info["trace"] != pin:
            raise ValueError("Wrong teacher dispatches")
        mass = torch.zeros(256, dtype=torch.float64).scatter_add_(
            0, ids[:N].flatten(), p[:N].double().square().flatten()
        )
        scores.append(mass / mass.sum() * min(info["nmse"].values()))
    scores = torch.stack(scores)
    a = allocate(scores, MODELS[13])
    b = allocate(scores, MODELS[14], a)

    def coverage(indices):
        return [float(scores[i, ids].sum() / scores[i].sum()) for i, ids in enumerate(indices)]

    return {
        "format": FORMAT,
        "base": BASE,
        "calibration": build.CONFIG,
        "fit_rows": N,
        "source": tr.SOURCE,
        "ranking": "teacher squared routing mass normalised per layer times selected layer NMSE",
        "small": a,
        "large": b,
        "small_coverage": coverage(a),
        "large_coverage": coverage(b),
    }


def _layout(data):
    ids = data["ids"]
    if (
        ids.dtype != torch.long
        or ids.ndim != 1
        or not 0 < len(ids) <= 256
        or int(ids.min()) < 0
        or int(ids.max()) >= 256
        or len(ids.unique()) != len(ids)
        or set(data) != {"ids", "gate_up_bits", "gate_up_scale", "down_bits", "down_scale"}
    ):
        raise ValueError("Invalid residual expert IDs or keys")
    for k in ROLES:
        _, r, c = mixed.DIMS[k]
        raw, sc = data[k + "_bits"], data[k + "_scale"]
        if (
            raw.dtype != torch.uint8
            or raw.shape != (len(ids), r, c // 8)
            or sc.dtype != torch.float16
            or sc.shape != (len(ids), r, c // 128)
            or (sc < 0).any()
            or not torch.isfinite(sc).all()
        ):
            raise ValueError("Invalid residual layout")
    return ids, {k: v for k, v in data.items() if k != "ids"}


def patch(bank, adapter):
    ids, data = adapter
    for role, key in ROLES.items():
        weight = bank[key]
        for start in range(0, len(ids), 16):
            part = slice(start, start + 16)
            update = bits.decode(data[role + "_bits"][part], data[role + "_scale"][part])
            weight.index_add_(0, ids[part], update)


def encode(cache, inventory, model, i, chosen, threads):
    idx = torch.tensor(chosen, dtype=torch.long)
    raw = load_file(model / f"layer{i:02}.safetensors")
    mixed._layout(raw, i)
    out = {"ids": idx}
    for k, key in ROLES.items():
        name = f"{tr.prep.PREFIX}{i}.mlp.{key}"
        teacher = tr.prep.tensor(cache, inventory[name])
        codes, scales = [], []
        for part in idx.split(16):
            decoded = mixed.iq.dequantize(raw[k][part], mixed.kinds(i)[k], threads=threads)
            signs, s = bits.encode(teacher[part].float() - decoded)
            codes.append(signs)
            scales.append(s)
        out[k + "_bits"] = torch.cat(codes)
        out[k + "_scale"] = torch.cat(scales)
        del teacher, codes, scales
    _layout(out)
    return out


@torch.inference_mode()
def build_bank(cache, run, output, threads=4):
    check._pin(cache / "sources.json", tr.SOURCE)
    base = run / "refined/study/frozen"
    model, m, _, gains, extra = runtime.load(base, BASE)
    if m["format"] != build.FORMAT or extra or not (gains == 1).all():
        raise ValueError("Unexpected IQ base")
    inventory = tr._read(cache / "sources.json")["inventory"]
    p = plan(run)
    output.mkdir(parents=True, exist_ok=True)
    cfg = output / "allocation.json"
    if cfg.exists():
        if tr._read(cfg) != p:
            raise ValueError("Changed allocation")
        pin = tr.sha(cfg)
    else:
        pin = trace.write(cfg, p)
    print("Allocation", pin, flush=True)
    receipts = []
    for i, chosen in enumerate(p["large"]):
        key = f"layer{i:02}"
        target = output / (key + ".safetensors")
        row = output / (key + ".json")
        if not row.exists():
            start = time.monotonic()
            mixed._validate(m["layers"][i], model / (key + ".safetensors"), i)
            data = encode(cache, inventory, model, i, chosen, threads)
            digest = trace.store(output, key, data)
            del data
            trace.write(
                row,
                {"index": i, "bytes": target.stat().st_size, "sha256": digest, "allocation": pin},
            )
            print(
                "Layer",
                i,
                len(p["small"][i]),
                len(chosen),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        info = tr._read(row)
        tr._verified(target, info)
        if (
            info["allocation"] != pin
            or info["index"] != i
            or _layout(load_file(target))[0].tolist() != chosen
        ):
            raise ValueError("Invalid stored layer")
        receipts.append(tr.sha(row))
    return trace.write(output / "bank.json", {"allocation": pin, "layers": receipts})


def load(root, pin):
    root = Path(root)
    check._pin(root / "tier.json", pin)
    m = tr._read(root / "tier.json")
    tier = m["tier"]
    keys = {"base", "tier.json", *(f"layer{i:02}.safetensors" for i in range(40))}
    if (
        root.is_symlink()
        or m["format"] != FORMAT
        or m["base"] != BASE
        or type(tier) != int
        or tier not in MODELS
        or len(m["profile"]) != 7
        or {p.name for p in root.iterdir()} != keys
        or len(m["layers"]) != 40
        or tr._bytes(root) > tier * 10**9
    ):
        raise ValueError("Wrong tier inventory, base or size")
    model, manifest, _, gains, overlay = runtime.load(root / "base", BASE)
    if overlay or not (gains == 1).all():
        raise ValueError("Unexpected base overlay")
    runtime._verify_profile(m["profile"], gains)
    adapters = {}
    for i, receipt in enumerate(m["layers"]):
        path = root / f"layer{i:02}.safetensors"
        tr._verified(path, receipt)
        adapters[i] = _layout(load_file(path))
    if sum(len(v[0]) for v in adapters.values()) != MODELS[tier]:
        raise ValueError("Incomplete tier coverage")
    return model, manifest, m["profile"], gains, adapters


def export(run, bank, output, tier, profile, study_pin):
    if tier not in MODELS:
        raise ValueError("Unknown tier")
    plan = tr._read(bank / "allocation.json")
    seal = tr._read(bank / "bank.json")
    check._pin(bank / "allocation.json", seal["allocation"])
    with runtime.transport._stage(output) as stage:
        shutil.copytree(
            run / "refined/study/frozen", stage / "base", copy_function=runtime._clone_file
        )
        rows = []
        for i in range(40):
            key = f"layer{i:02}"
            path = bank / (key + ".safetensors")
            check._pin(bank / (key + ".json"), seal["layers"][i])
            tr._verified(path, tr._read(bank / (key + ".json")))
            dst = stage / path.name
            if tier == 14:
                runtime._clone_file(path, dst)
                sha = tr.sha(dst)
            else:
                n = len(plan["small"][i])
                sha = trace.store(
                    stage, key, {k: v[:n].clone() for k, v in load_file(path).items()}
                )
            rows.append({"sha256": sha, "bytes": dst.stat().st_size})
        pin = trace.write(
            stage / "tier.json",
            {
                "format": FORMAT,
                "tier": tier,
                "base": BASE,
                "allocation": seal["allocation"],
                "profile": profile,
                "study": study_pin,
                "layers": rows,
            },
        )
        load(stage, pin)
    return {
        "manifest_sha256": pin,
        "artifact_bytes": tr._bytes(output),
        "budget": tier * 10**9,
        "quality_passed": None,
        "promoted": False,
    }


@torch.inference_mode()
def predict(root, manifest_pin, tokens, threads=3):
    """Return one next-token logit vector per unpadded document, using only the package."""
    model, manifest, profile, gains, adapters = load(root, manifest_pin)

    def decode(path, i, workers):
        bank = mixed.unpack(path, i, workers)
        patch(bank, adapters[i])
        return bank

    hidden, _, head = runtime.forward(
        model, manifest, tokens, gains, profile=profile, threads=threads, unpack=decode
    )
    return torch.stack(
        [runtime.logits(manifest["config"], head, h, profile[-1])[-1].clone() for h in hidden]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "run", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=4)
    print(build_bank(**vars(cli.parse_args())))
