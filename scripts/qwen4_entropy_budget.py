"""Reinvest measured lossless transport savings in a nested subset of 13 GB residuals.

This is a transport budget. The verified expanded model is larger. The optional
stream writer checks the byte count independently before it can be published.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts import qwen4_adaptive_entropy as audit
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_tier as tier

tr = tier.tr
FORMAT = "qwen4-entropy-budget-v1"
COST = 442368 + 8
FILES = 41
RESERVE = 100_000
ALLOCATION = "87ae751f5d6f04c3a25333fb8ec024b9d2183f265e3cf20cf7aef38d28da5b44"


def capacity(stream_bytes):
    """Leave room for all file headers, IDs, the budget manifest and the residual layouts."""
    if type(stream_bytes) is not int or not 0 < stream_bytes < tier.mixed.CAP:
        raise ValueError("Invalid base stream length")
    count = (tier.mixed.CAP - stream_bytes - RESERVE) // COST
    if not 320 <= count <= tier.MODELS[13]:
        raise ValueError("Budget outside nested tier range")
    return count


def choose(run, plan, total):
    rows = []
    for i in range(40):
        _, ids, p, pin = tier.build.load_trace(run, i)
        info = tr._read(run / f"layer{i:02}.json")
        if info["trace"] != pin:
            raise ValueError("Unexpected calibration trace")
        mass = torch.zeros(256, dtype=torch.float64)
        mass.scatter_add_(0, ids[: tier.N].flatten(), p[: tier.N].double().square().flatten())
        rows.append(mass / mass.sum() * min(info["nmse"].values()))
    selection = tier.allocate(torch.stack(rows), total)
    if any(part != prev[: len(part)] for part, prev in zip(selection, plan["small"], strict=True)):
        raise ValueError("Residuals must be a prefix of the larger control")
    return selection


def total_bytes(root, base_bytes):
    paths = [root / "budget.json", *(root / f"layer{i:02}.safetensors" for i in range(40))]
    return base_bytes + sum(path.stat().st_size + audit.archive.FILE.size for path in paths)


def load(root, pin):
    root = Path(root)
    tier.check._pin(root / "budget.json", pin)
    m = tr._read(root / "budget.json")
    if (
        root.is_symlink()
        or m["format"] != FORMAT
        or m["base"] != tier.BASE
        or m["allocation"] != ALLOCATION
        or m["count"] != capacity(m["base_stream_bytes"])
        or len(m["layers"]) != 40
        or {p.name for p in root.iterdir()}
        != {"budget.json", "base", *(f"layer{i:02}.safetensors" for i in range(40))}
        or m["stream_bytes"] != total_bytes(root, m["base_stream_bytes"])
        or m["stream_bytes"] > tier.mixed.CAP
        or m["promoted"] is not False
        or m["quality_passed"] is not None
    ):
        raise ValueError("Invalid transport budget or package")
    model, manifest, profile, gains, overlay = tier.runtime.load(root / "base", tier.BASE)
    if overlay or not (gains == 1).all() or tr._bytes(root / "base") != m["base_bytes"]:
        raise ValueError("Invalid adaptive base")
    adapters = {}
    for i, receipt in enumerate(m["layers"]):
        path = root / f"layer{i:02}.safetensors"
        tr._verified(path, receipt)
        adapters[i] = tier._layout(load_file(path))
        if adapters[i][0].tolist() != receipt["ids"]:
            raise ValueError("Unexpected residual assignment")
    if sum(len(a[0]) for a in adapters.values()) != m["count"]:
        raise ValueError("Wrong residual count")
    return model, manifest, profile, gains, adapters


def build(run, audit_pin, output):
    run, output = Path(run), Path(output)
    path = run / "entropy-audit.json"
    tier.check._pin(path, audit_pin)
    record = tr._read(path)
    base = run / "refined/study/frozen"
    bank = run / "tiers/bank"
    tier.check._pin(bank / "allocation.json", ALLOCATION)
    seal = tr._read(bank / "bank.json")
    if (
        record["format"] != "qwen4-adaptive-entropy-audit-v1"
        or record["manifest_sha256"] != tier.BASE
        or record["round_trip"] is not True
        or record["package_bytes"] != tr._bytes(base)
        or record["package_bytes"] - record["framed_bytes"] != record["net_savings"]
        or seal["allocation"] != ALLOCATION
        or any(output.resolve().is_relative_to(p.resolve()) for p in (base, bank))
    ):
        raise ValueError("Unverified lossless audit or source")
    total = capacity(record["framed_bytes"])
    select = choose(run, tr._read(bank / "allocation.json"), total)
    with tier.runtime.transport._stage(output) as stage:
        shutil.copytree(base, stage / "base", copy_function=tier.runtime._clone_file)
        layers = []
        for i, part in enumerate(select):
            name = f"layer{i:02}"
            receipt = bank / (name + ".json")
            tier.check._pin(receipt, seal["layers"][i])
            src = bank / (name + ".safetensors")
            tr._verified(src, tr._read(receipt))
            data = load_file(src)
            if data["ids"][: len(part)].tolist() != part:
                raise ValueError("Different residual order")
            digest = trace.store(stage, name, {k: v[: len(part)].clone() for k, v in data.items()})
            layers.append(
                {"ids": part, "bytes": (stage / src.name).stat().st_size, "sha256": digest}
            )
        m = {
            "format": FORMAT,
            "base": tier.BASE,
            "base_bytes": record["package_bytes"],
            "base_stream_bytes": record["framed_bytes"],
            "audit": audit_pin,
            "allocation": ALLOCATION,
            "count": total,
            "layers": layers,
            "stream_bytes": tier.mixed.CAP,
            "promoted": False,
            "quality_passed": None,
        }
        first = stage / "budget.json"
        # Initial length includes the fixed-width decimal size field.
        size = len((json.dumps(m, indent=2, allow_nan=False) + "\n").encode())
        m["stream_bytes"] = (
            size
            + record["framed_bytes"]
            + FILES * audit.archive.FILE.size
            + sum(layer["bytes"] for layer in layers)
        )
        pin = tr.write(first, m)
        load(stage, pin)
    return pin


@torch.inference_mode()
def predict(root, pin, tokens, threads=3):
    model, manifest, profile, gains, adapters = load(root, pin)

    def unpack(path, i, n):
        bank = tier.mixed.unpack(path, i, n)
        tier.patch(bank, adapters[i])
        return bank

    states, _, head = tier.runtime.forward(
        model, manifest, tokens, gains, profile=profile, threads=threads, unpack=unpack
    )
    return torch.stack(
        [tier.runtime.logits(manifest["config"], head, h, profile[-1])[-1].clone() for h in states]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--audit-pin", required=True)
    cli.add_argument("--output", type=Path, required=True)
    print(build(**vars(cli.parse_args())))
