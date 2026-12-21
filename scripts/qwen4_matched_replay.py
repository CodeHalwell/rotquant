"""Stream the pinned IQ model, retaining two pre-final-layer states for search.

The early replay can run alongside packing. Verify every layer, the full
table's addressed rows and the source trajectory before publishing a receipt.
Omit --probe for a completed direct package. No verification losses are
computed during this pass.
"""

import argparse
import math
import re
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_train as tr

PROBE = "b203c81893cf1cc4d87cfa3a9ddd012a173c848ba747e30b6f267d98c265911d"
BASE = "identity"
FIT = "fitted"
LABELS = (BASE, FIT)


def documents(records):
    if tr.sha(records) != mixed.stream.RECORDS:
        raise ValueError("Unexpected development file")
    data = tr._read(records)
    screen.blind._data()._validate(data, "dev")
    tokens = torch.tensor([v["ids"] for v in data])
    if tokens.shape != (64, 128) or len(tokens.unique(dim=0)) != 64:
        raise ValueError("Invalid development windows")
    return tokens


def _addresses(config, body, tokens):
    prefix = "layers.1."
    buffers = {
        k.removeprefix(prefix): w
        for k, w in body.items()
        if k.startswith(prefix + "ple.") and w.dtype == torch.long
    }
    ids = tr.prep.ple_rows(config, 1, buffers, tokens.tolist())
    if (
        ids.dtype != torch.long
        or ids.ndim != 1
        or not ids.numel()
        or ids[0] < 0
        or ids[-1] >= tr.ple.ROWS * tr.ple.PARTS
        or (ids.diff() <= 0).any()
    ):
        raise ValueError("Invalid replay table addresses")
    return ids


def _completed(root, config):
    """Read the sealed table pin before replay. Full model verification follows replay."""
    model = root / "model"
    receipt = tr._read(root / "model.json")
    manifest = model / "manifest.json"
    pin = receipt["manifest_sha256"]
    if (
        model.is_symlink()
        or manifest.is_symlink()
        or tr.sha(manifest) != pin
        or receipt["source"] != tr.SOURCE
    ):
        raise ValueError("Expected a completed direct package")
    m = tr._read(manifest)
    if (
        m["source"] != tr.SOURCE
        or m["format"] != mixed.FORMAT
        or m["config"] != config
        or m["ple"]["mode"] != "trellis10"
    ):
        raise ValueError("Unexpected direct package or PLE codec")
    return pin, m


def _direct_table(model, m, body, tokens):
    ids = _addresses(m["config"], body, tokens)
    full = tr.ple.load_table(model / "ple", m["ple"]["manifest_sha256"])
    rows = full(ids)
    if (
        rows.dtype != torch.float32
        or rows.shape != (len(ids), tr.ple.WIDTH)
        or not torch.isfinite(rows).all()
    ):
        raise ValueError("Invalid decoded PLE rows")
    return {"ple_row_ids": ids, "ple_row_weights": rows}


def lookup(probe, config, body, tokens):
    if probe.is_symlink() or tr.sha(probe) != PROBE:
        raise ValueError("Expected the pinned BF16 trellis replay")
    p = load_file(probe)
    if (
        p["ids"].dtype != torch.long
        or p["ids"].ndim != 1
        or not p["ids"].numel()
        or (p["ids"].diff() <= 0).any()
        or p["ids"].min() < 0
        or p["ids"].max() >= tr.ple.ROWS * tr.ple.PARTS
        or p["trellis"].shape != (len(p["ids"]), tr.ple.WIDTH)
        or p["trellis"].dtype != torch.float32
    ):
        raise ValueError("Invalid trellis probe")
    ids = _addresses(config, body, tokens)
    locations = torch.searchsorted(p["ids"], ids)
    if (locations >= len(p["ids"])).any() or not torch.equal(p["ids"][locations], ids):
        raise ValueError("Missing precomputed addresses")
    rows = p["trellis"][locations]
    if not torch.isfinite(rows).all():
        raise ValueError("Non-finite trellis probe")
    return {"ple_row_ids": ids, "ple_row_weights": rows}


def gains(info):
    for key in ("identity_nmse", "fitted_nmse"):
        losses = info[key]
        if (
            not isinstance(losses, list)
            or len(losses) != 2
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in losses)
        ):
            raise ValueError("Invalid calibration loss")
    if (
        not isinstance(info["counts"], list)
        or len(info["counts"]) != 256
        or any(type(x) is not int or not 0 <= x <= 768 for x in info["counts"])
        or sum(info["counts"]) != 768 * 8
        or not isinstance(info["gains"], list)
        or len(info["gains"]) != 256
        or any(type(x) not in (int, float) or not 0.5 <= x <= 2 for x in info["gains"])
    ):
        raise ValueError("Invalid calibration")
    weights = torch.tensor(info["gains"], dtype=torch.float32)
    counts = torch.tensor(info["counts"])
    if info["fitted_nmse"][1] >= info["identity_nmse"][1]:
        return torch.ones_like(weights)
    return torch.where(counts > 0, weights, 1.0)


def advance(
    layer,
    bank,
    tokens,
    hidden,
    coeff,
    router=1.0,
    shared_gain=1.0,
    *,
    correction=None,
    batch=8,
    activation=None,
):
    """Apply gains to routed contributions. The original weight frames stay fixed."""
    if type(batch) is not int or batch < 1:
        raise ValueError("Expected positive document batch size")
    if coeff.shape != (256,) or not torch.isfinite(coeff).all():
        raise ValueError("Invalid coefficients")
    gate = bank["gate.weight"].float() * router
    fixed = [bank[k].float() for k in tr.SHARED]
    experts = screen.batched._DeviceOriginal(bank, "cpu")
    routes = []

    def mlp(x):
        routing_x, expert_x, shared_x = (
            activation.branches(x) if activation is not None else (x, x, x)
        )
        ids, scores = mixed.rec.route(routing_x, gate)
        trace.check_routes(ids, len(x), scores)
        routes.append(ids)
        routed = experts(expert_x, ids, scores * coeff[ids])
        if correction is not None:
            routed = routed + correction(x, routed)
        return routed + mixed.rec.shared(shared_x, fixed) * shared_gain

    out = torch.cat(
        [layer(x, t, mlp) for x, t in zip(hidden.split(batch), tokens.split(batch), strict=True)]
    )
    ids = torch.cat(routes)
    if (
        out.shape != hidden.shape
        or not all(torch.isfinite(v) for v in torch.aminmax(out))
        or ids.shape != (tokens.numel(), 8)
        or len(routes) != (len(tokens) + batch - 1) // batch
    ):
        raise ValueError("Invalid IQ trajectory")
    return out, ids


def check_table(table, model, m):
    original = tr.ple.load_table(model / "ple", m["ple"]["manifest_sha256"])
    ids = table["ple_row_ids"]
    if not torch.equal(original(ids), table["ple_row_weights"]):
        raise ValueError("Trellis replay differs from full table")
    return ids.numel()


def _check_payloads(root, output, receipt):
    """Authenticate cached trajectories without decoding the model a second time."""
    pin = receipt["manifest_sha256"]
    files = tr._read(root / "traces/receipt.json")
    cache = root / "model"
    manifest = cache / "manifest.json"
    model = tr._read(root / "model.json")
    if (
        receipt["format"] != "qwen4-matched-replay-v1"
        or receipt["records"] != mixed.stream.RECORDS
        or receipt["source"] != tr.SOURCE
        or "probe_sha256" not in receipt
        or receipt["probe_sha256"] not in (None, PROBE)
        or (receipt["probe_sha256"] == PROBE and "table_manifest_sha256" in receipt)
        or receipt["promoted"] is not False
        or receipt["quality_passed"] is not None
        or type(receipt["verified_table_rows"]) is not int
        or not 0 < receipt["verified_table_rows"] <= tr.ple.PARTS * tr.ple.ROWS
        or cache.is_symlink()
        or manifest.is_symlink()
        or tr.sha(manifest) != pin
        or model["manifest_sha256"] != pin
        or model["source"] != tr.SOURCE
        or model["promoted"] is not False
        or model["quality_passed"] is not None
        or model["artifact_bytes"] != tr._bytes(cache)
        or model["artifact_bytes"] > mixed.CAP
    ):
        raise ValueError("Replay and model receipts differ")
    m = tr._read(manifest)
    if (
        m["format"] != mixed.FORMAT
        or m["source"] != tr.SOURCE
        or m["budget"] != mixed.CAP
        or len(m["layers"]) != 40
        or m["plan"] != mixed._plan(m["plan"]["fixed_bytes"])
        or (
            receipt["probe_sha256"] is None
            and (
                m["ple"]["mode"] != "trellis10"
                or receipt.get("table_manifest_sha256") != m["ple"]["manifest_sha256"]
            )
        )
    ):
        raise ValueError("Unexpected replay model")
    keys = [f"layer{i:02}" for i in range(40)]
    if (
        files["config"] != trace.config()
        or set(files["files"]) != {*keys, "reference"}
        or files["files"]["reference"] != receipt["reference_sha256"]
    ):
        raise ValueError("Changed reference receipt or split")
    scales = []
    for i, key in enumerate(keys):
        src = tr._read(root / "traces" / (key + ".json"))
        info = tr._read(root / (key + ".json"))
        digest = files["files"][key]
        if (
            not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or src != {"index": i, "sha256": digest, "config": files["config"]}
            or info["trace"] != digest
            or info["layer"] != m["layers"][i]
        ):
            raise ValueError("Layer and calibration receipts differ")
        scales.append(gains(info))
    trace.load_reference(root / "traces", receipt["reference_sha256"])
    student = output / "student.safetensors"
    if student.is_symlink() or tr.sha(student) != receipt["student_sha256"]:
        raise ValueError("Changed student trajectory")
    data = load_file(student)
    expected = {label + s for label in LABELS for s in ("", "_before", "_routes")}
    if (
        set(data) != expected | {"gains"}
        or data["gains"].dtype != torch.float32
        or not torch.equal(data["gains"], torch.stack(scales))
        or type(receipt["fit_layers"]) is not int
        or int((data["gains"] != 1).any(1).sum()) != receipt["fit_layers"]
    ):
        raise ValueError("Changed student layout or gains")
    for label in LABELS:
        trace.check_trajectory(data[label], data[label + "_routes"])
        trace.check_hidden(data[label + "_before"])


def validate_payloads(root, output, replay_pin):
    """Check replay receipt, source and student states. Use mixed.verify for model bytes."""
    root, output = Path(root), Path(output)
    path = output / "replay.json"
    if root.is_symlink() or output.is_symlink() or path.is_symlink() or tr.sha(path) != replay_pin:
        raise ValueError("Unexpected replay digest")
    receipt = tr._read(path)
    _check_payloads(root, output, receipt)
    return receipt


@torch.inference_mode()
def run(root, cache, records, probe, output, threads=4):
    """Pass probe=None to resolve all addressed rows from a completed direct model."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if any(
        output.resolve().is_relative_to(p.resolve())
        for p in (cache, root / "model", root / "traces")
    ):
        raise ValueError("Choose a replay directory outside the source, model and teacher traces")
    tokens = documents(records)
    source = tr._read(cache / "sources.json")
    if tr.sha(cache / "sources.json") != tr.SOURCE:
        raise ValueError("Changed source")
    cfg = source["config"]
    model = root / "model"
    deadline = time.monotonic() + 6 * 3600
    if probe is None:
        completed_pin, completed = _completed(root, cfg)
    else:
        mixed.wait_for(root / "body.json", deadline)
    report = tr._read(root / "body.json")
    if probe is None and report != completed["body"]:
        raise ValueError("Changed body receipt")
    tr._verify_component(model / "body", report)
    body = mixed.budget.load_body(model / "body", report["manifest_sha256"], device="cpu")
    body.pop("lm_head.weight")
    table = (
        _direct_table(model, completed, body, tokens)
        if probe is None
        else lookup(probe, cfg, body, tokens)
    )
    output.mkdir(parents=True)
    first = body.pop("embed_tokens.weight")[tokens].float().repeat(1, 1, cfg["hc_count"])
    hidden = dict.fromkeys(LABELS, first)
    del first
    routes = {k: [] for k in hidden}
    rows, scales, trace_pins = [], [], {}
    begin = time.monotonic()
    for i in range(40):
        key = f"layer{i:02}"
        src = root / (key + ".json")
        if probe is not None:
            mixed.wait_for(src, deadline)
        info = tr._read(src)
        path = model / (key + ".safetensors")
        mixed._validate(info["layer"], path, i)
        trace_pins[key] = info["trace"]
        rows.append(info["layer"])
        scales.append(gains(info))
        bank = mixed.unpack(path, i, threads)
        layer = screen.batched.make_layer(cfg, i, screen.layer_state(body, i, table), device="cpu")
        if i == 39:
            before = {name: h for name, h in hidden.items()}
        for name in LABELS:
            w = scales[i] if name == FIT else torch.ones_like(scales[i])
            hidden[name], idx = advance(layer, bank, tokens, hidden[name], w)
            routes[name].append(idx)
        del bank, layer
        print("Replayed", i, round(time.monotonic() - begin, 1), flush=True)
    payload = {"gains": torch.stack(scales)}
    for name in LABELS:
        payload[name] = hidden[name]
        payload[name + "_before"] = before[name]
        payload[name + "_routes"] = torch.stack(routes[name])
    pin = trace.store(output, "student", payload)
    fit_layers = int((payload["gains"] != 1).any(1).sum())
    del payload, hidden, before, routes, body
    if probe is not None:
        mixed.wait_for(root / "model.json", deadline)
        mixed.wait_for(root / "traces/receipt.json", deadline)
    ref = tr._read(root / "traces/receipt.json")
    manifest_pin = tr._read(root / "model.json")["manifest_sha256"]
    if probe is None and manifest_pin != completed_pin:
        raise ValueError("Direct model changed during replay")
    m = mixed.verify(model, manifest_pin)
    if (
        m["body"] != report
        or m["layers"] != rows
        or any(ref["files"][k] != v for k, v in trace_pins.items())
        or ref["config"]["records"] != mixed.stream.RECORDS
        or ref["config"]["source"] != tr.SOURCE
    ):
        raise ValueError("Changed inputs during streaming")
    matched = check_table(table, model, m)
    receipt = {
        "format": "qwen4-matched-replay-v1",
        "manifest_sha256": manifest_pin,
        "records": mixed.stream.RECORDS,
        "source": tr.SOURCE,
        "probe_sha256": None if probe is None else PROBE,
        "verified_table_rows": matched,
        "student_sha256": pin,
        "reference_sha256": ref["files"]["reference"],
        "fit_layers": fit_layers,
        "promoted": False,
        "quality_passed": None,
    }
    if probe is None:
        receipt["table_manifest_sha256"] = m["ple"]["manifest_sha256"]
    _check_payloads(root, output, receipt)
    return trace.write(output / "replay.json", receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "records", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--probe", type=Path, help="Pinned early trellis probe for streaming replay")
    p.add_argument("--threads", type=int, default=4)
    print(run(**vars(p.parse_args())))
