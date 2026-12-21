"""Build Qwen4 IQ experts directly from pinned BF16 weights and calibration routes.

The model has no GGUF parent. The separate training receipts retain route
coverage and fitted gains, so changing a calibration cannot change the export
silently. The first six windows fit, two select, and development never fits.
"""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from rotquant import qwen4_gain as gain
from rotquant import qwen4_iq as iq
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_budget as budget
from scripts import qwen4_source_recover as rec
from scripts import qwen4_source_stream as stream
from scripts import qwen4_source_train as tr

CAP = 11_994_454_509
EXPERT_BYTES = 7_398_752_256
FORMAT = "qwen4-direct-iq-v1"
DIMS = {"gate_up": (256, 1024, 2048), "down": (256, 2048, 512)}
PROTECTED = dict(
    zip(tr.PROTECTED, ((256, 2048), (2048, 512), (512, 2048), (512, 2048), (1, 2048)), strict=True)
)


def kinds(i):
    if type(i) is not int or not 0 <= i < 40:
        raise ValueError("Expected Qwen4 layer 0 to 39")
    return {
        "gate_up": "IQ1_S" if i < 24 else "IQ1_M" if i < 32 else "IQ2_XXS",
        "down": "IQ2_XXS" if i < 32 else "IQ2_XS",
    }


def shapes(i):
    return {k: (n, r, c // 256 * iq.BLOCK_BYTES[kinds(i)[k]]) for k, (n, r, c) in DIMS.items()}


def plan(cache):
    base = budget.plan(
        budget.inventory(cache=cache), budget=CAP, bits=4, vocab_bits=5, mode="trellis10"
    )
    return _plan(base["fixed_bytes"])


def _plan(fixed):
    expert_bytes = sum(math.prod(v) for i in range(40) for v in shapes(i).values())
    if expert_bytes != EXPERT_BYTES or sum(fixed.values()) + expert_bytes > CAP:
        raise ValueError("Invalid direct IQ budget")
    return {
        "format": FORMAT,
        "source": tr.SOURCE,
        "records": stream.RECORDS,
        "fixed_bytes": fixed,
        "budget_bytes": CAP,
        "expert_bytes": expert_bytes,
        "projected_bytes": sum(fixed.values()) + expert_bytes,
        "body_bits": 4,
        "vocab_bits": 5,
        "mode": "trellis10",
        "group_size": 256,
        "layer_types": [kinds(i) for i in range(40)],
        "importance": "mean-square-routed-v1",
        "fit_windows": 6,
        "selection_windows": 2,
    }


def importance(x, ids, gate_up):
    """Collect routed input second moments for both projections, following GGML imatrix."""
    if (
        gate_up.ndim != 3
        or not gate_up.numel()
        or not gate_up.is_floating_point()
        or not x.is_floating_point()
    ):
        raise ValueError("Invalid calibration data")
    n, r, c = gate_up.shape
    if (
        r % 2
        or x.ndim != 2
        or len(x) == 0
        or x.shape[1] != c
        or ids.ndim != 2
        or len(ids) != len(x)
        or not ids.shape[1]
        or ids.dtype != torch.long
        or (ids < 0).any()
        or (ids >= n).any()
        or (ids.sort(1).values.diff(dim=1) == 0).any()
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Invalid calibration data")
    counts = torch.bincount(ids.flatten(), minlength=n)
    gx = torch.zeros(n, c)
    dx = torch.zeros(n, r // 2)
    order = ids.flatten().argsort(stable=True)
    for i, slots in enumerate(order.split(counts.tolist())):
        if slots.numel():
            inp = x[slots // ids.shape[1]].float()
            gate, up = F.linear(inp, gate_up[i].float()).chunk(2, -1)
            gx[i] = inp.square().mean(0)
            dx[i] = (F.silu(gate) * up).square().mean(0)
    # Keep unvisited experts neutral. A positive floor avoids degenerate IQ blocks.
    for values in (gx, dx):
        values[counts == 0] = 1
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite importance")
        values.clamp_(min=1e-20)
    return {"gate_up": gx, "down": dx}, counts


def _layout(data, i):
    if set(data) != set(tr.PROTECTED + tr.ROLES) or any(
        data[k].dtype != torch.bfloat16 or data[k].shape != shape for k, shape in PROTECTED.items()
    ):
        raise ValueError("Invalid IQ layer tensors")
    for k, shape in shapes(i).items():
        if data[k].shape != shape or data[k].dtype != torch.uint8:
            raise ValueError("Invalid IQ projection shape")


def unpack(path, i, threads):
    data = load_file(path)
    _layout(data, i)
    bank = {k: data[k] for k in tr.PROTECTED}
    for k in tr.ROLES:
        bank[f"experts.{k}_proj"] = iq.dequantize(data[k], kinds(i)[k], threads=threads)
    return bank


def load_trace(root, i):
    kinds(i)
    key = f"layer{i:02}"
    receipt = tr._read(root / (key + ".json"))
    payload = root / (key + ".safetensors")
    if (
        receipt["index"] != i
        or receipt["config"] != trace.config()
        or payload.is_symlink()
        or tr.sha(payload) != receipt["sha256"]
    ):
        raise ValueError("Mismatched trace")
    n = (72 if i in trace.EXTENDED else 8) * 128
    keys = ("x", "ids", "scores", "y")
    with safe_open(payload, framework="pt", device="cpu") as reader:
        if set(reader.keys()) != set(keys) or any(
            reader.get_slice(k).get_shape() != [n, w]
            for k, w in zip(keys, (trace.HIDDEN, 8, 8, trace.HIDDEN), strict=True)
        ):
            raise ValueError("Unexpected trace layout")
        # The ablation layers contain more data. Only map calibration for fitting.
        signals = {k: reader.get_slice(k)[:1024] for k in keys}
    trace.check_signals(signals, 1024)
    return tuple(signals.values()), receipt["sha256"]


def fit_gains(bank, signals):
    x, ids, scores, y = signals
    if any(len(t) != 1024 for t in signals):
        raise ValueError("Expected exactly six fit and two selection windows")
    split = 6 * 128
    parts = gain.dispatch(x, ids, scores, bank[rec.GATE], bank[rec.DOWN])
    g = gain.fit(ids[:split], parts[:split], y[:split], len(bank[rec.DOWN]))
    if not torch.isfinite(g).all():
        raise ValueError("Non-finite gains")
    before = parts.sum(1)
    after = (parts * g[ids][..., None]).sum(1)

    def losses(a):
        return [rec._error(a[s], y[s]) for s in (slice(None, split), slice(split, None))]

    return {"gains": g.tolist(), "identity_nmse": losses(before), "fitted_nmse": losses(after)}


def _validate(row, path, i):
    if (
        row["index"] != i
        or row["kinds"] != kinds(i)
        or row["experts"] != 256
        or row["payload"] != sum(math.prod(v) for v in shapes(i).values())
    ):
        raise ValueError("Inconsistent IQ receipt")
    tr._verified(path, row)


@torch.inference_mode()
def pack_one(cache, specs, i, traces, run, threads):
    start = time.monotonic()
    key = f"layer{i:02}"
    dst = run / "model" / (key + ".safetensors")
    receipt = run / (key + ".json")
    signals, trace_pin = load_trace(traces, i)
    if receipt.exists():
        previous = tr._read(receipt)
        _validate(previous["layer"], dst, i)
        if previous["trace"] != trace_pin:
            raise ValueError("Calibration trace changed")
        return previous["layer"]
    if dst.exists():
        raise FileExistsError(dst)
    prefix = f"{tr.prep.PREFIX}{i}.mlp."

    def original(k):
        return tr.prep.tensor(cache, specs[prefix + k])

    gate = original(rec.GATE)
    imp, counts = importance(signals[0][:768], signals[1][:768], gate)
    tensors = {k: original(k) for k in tr.PROTECTED}
    for k in tr.ROLES:
        w = gate if k == "gate_up" else original(rec.DOWN)
        tensors[k] = iq.quantize(w, kinds(i)[k], imp[k], threads=threads)
        if tensors[k].shape != shapes(i)[k]:
            raise ValueError("Mismatched encoding shape")
        print("Encoded", i, k, round(time.monotonic() - start, 2), flush=True)
        del w
        if k == "gate_up":
            del gate
    with trace.publish(dst) as temp:
        save_file(tensors, temp)
        del tensors
        bank = unpack(temp, i, threads)
        info = fit_gains(bank, signals)
        row = {
            "index": i,
            "kinds": kinds(i),
            "bytes": temp.stat().st_size,
            "experts": 256,
            "payload": sum(math.prod(v) for v in shapes(i).values()),
            "sha256": tr.sha(temp),
        }
    trace.write(receipt, {"layer": row, "trace": trace_pin, "counts": counts.tolist(), **info})
    print(
        "Packed",
        i,
        round(time.monotonic() - start, 2),
        int((counts == 0).sum()),
        info["identity_nmse"],
        info["fitted_nmse"],
        flush=True,
    )
    return row


def wait_for(path, deadline):
    while not path.is_file():
        if time.monotonic() > deadline:
            raise TimeoutError(str(path))
        time.sleep(2)
    # Legacy writers of body/PLE reports open the destination before writing.
    if path.suffix == ".json":
        try:
            tr._read(path)
        except json.JSONDecodeError:
            time.sleep(0.1)
            tr._read(path)


def verify(model, pin):
    file = model / "manifest.json"
    if tr.sha(file) != pin or model.is_symlink():
        raise ValueError("Incorrect IQ manifest")
    m = tr._read(file)
    if m["format"] == "qwen4-adaptive-iq-v1":
        from scripts import qwen4_adaptive_build as adaptive

        adaptive.validate_metadata(m)
    elif m["format"] != FORMAT or m["plan"] != _plan(m["plan"]["fixed_bytes"]):
        raise ValueError("Wrong mixed precision package")
    if (
        m["source"] != tr.SOURCE
        or m["budget"] != CAP
        or m["revision"] != tr.prep.REVISION
        or len(m["layers"]) != 40
        or budget._digest(m["config"]) != budget.CONFIG
        or tr.sha(model / "tokenizer.json") != tr.prep.TOKENIZER
        or m["body"]["bits"] != 4
        or m["body"]["vocab_bits"] != 5
        or m["ple"]["mode"] != "trellis10"
    ):
        raise ValueError("Wrong mixed precision package")
    expected = {"body", "ple", "manifest.json", "tokenizer.json"}
    for i, row in enumerate(m["layers"]):
        name = f"layer{i:02}.safetensors"
        _validate(row, model / name, i)
        _layout(load_file(model / name), i)
        expected.add(name)
    for k in ("body", "ple"):
        tr._verify_component(model / k, m[k])
    if (
        expected != {p.name for p in model.iterdir()}
        or tr._bytes(model) > CAP
        or sum(r["payload"] for r in m["layers"]) != EXPERT_BYTES
    ):
        raise ValueError("Wrong complete model size or inventory")
    return m


def build(cache, run, threads=8):
    deadline = time.monotonic() + 6 * 3600
    p = plan(cache)
    model = run / "model"
    model.mkdir(parents=True, exist_ok=True)
    if (model / "manifest.json").exists():
        raise FileExistsError(model)
    cfg = run / "plan.json"
    if not cfg.exists():
        trace.write(cfg, p)
    elif tr._read(cfg) != p:
        raise ValueError("Refusing to resume a changed experiment")
    meta = tr._read(cache / "sources.json")
    if (
        tr.sha(cache / "sources.json") != tr.SOURCE
        or tr.sha(cache / "tokenizer.json") != tr.prep.TOKENIZER
    ):
        raise ValueError("Expected the pinned original BF16 cache")
    layers = []
    for i in range(40):
        wait_for(run / "traces" / f"layer{i:02}.json", deadline)
        layers.append(pack_one(cache, meta["inventory"], i, run / "traces", run, threads))
    for k in ("body", "ple"):
        wait_for(run / (k + ".json"), deadline)
    tokenizer = model / "tokenizer.json"
    if not tokenizer.exists():
        with trace.publish(tokenizer) as tmp:
            shutil.copyfile(cache / "tokenizer.json", tmp)
    elif tokenizer.is_symlink() or tr.sha(tokenizer) != tr.prep.TOKENIZER:
        raise ValueError("Unexpected tokenizer")
    m = {
        "format": FORMAT,
        "revision": tr.prep.REVISION,
        "source": tr.SOURCE,
        "config": meta["config"],
        "budget": CAP,
        "plan": p,
        "layers": layers,
        "body": tr._read(run / "body.json"),
        "ple": tr._read(run / "ple.json"),
    }
    pin = trace.write(model / "manifest.json", m)
    verify(model, pin)
    return trace.write(
        run / "model.json",
        {
            "manifest_sha256": pin,
            "artifact_bytes": tr._bytes(model),
            "source": tr.SOURCE,
            "quality_passed": None,
            "promoted": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    print(build(**vars(parser.parse_args())))
