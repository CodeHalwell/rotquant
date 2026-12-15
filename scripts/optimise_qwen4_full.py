"""Fit, export and evaluate Qwen4-35B-A3B text weights with the complete n-gram table."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from rotquant.moe_cuda import FusedMoE
from scripts import prepare_qwen4_prefix as prep
from scripts.audit_qwen4_moe import MODEL, REVISION
from scripts.optimise_qwen4_prefix import Original, Source, advance, protected, sha, write
from scripts.prepare_qwen4_full import HEAD, TEXT, TOTAL
from scripts.qwen4_full_context import build, finish
from scripts.qwen4_full_metrics import compare_ngram, evaluate
from scripts.qwen4_layer_pack import load_moe, optimise
from scripts.qwen4_ngram_table import compress, load_table, verify_sources

FORMAT = "rotquant-qwen4-text-v1"
N = 40


def _state(cache, inventory, *, final=False):
    for name, spec in inventory.items():
        key = name.removeprefix(TEXT)
        if ".mlp." in key or prep.TABLE in key:
            continue
        if final and not (key == HEAD or key.startswith("hyper_connection_mixer.")):
            continue
        yield key, prep.tensor(cache, spec)


def _fit_block(source, i, docs, hidden, work, cuda_scale_search):
    layer, mlp = source.load(i)
    router, fixed = protected(mlp)
    teacher = Original(mlp)
    calibrated, trace = advance(layer, docs[0], hidden[0], router, fixed, teacher)
    out = work / "model" / f"layer{i:02}"
    record = work / f"fit{i:02}.json"
    if record.exists():
        report = json.loads(record.read_bytes())
        if (
            report["source"] != source.digest
            or report["layer_idx"] != i
            or report["cuda_scale_search"] != cuda_scale_search
            or sha(out / "manifest.json") != report["manifest_sha256"]
            or sha(out / "branch.safetensors")
            != json.loads((out / "manifest.json").read_bytes())["weights_sha256"]
        ):
            raise ValueError("Existing fitted layer is inconsistent")
    else:
        report = optimise(i, mlp, trace[0], out, cuda_scale_search=cuda_scale_search)
        report["cuda_scale_search"] = cuda_scale_search
        report["source"] = source.digest
        report["bf16_bytes"] = sum(t.nbytes for t in mlp.values())
        write(record, report)
    # The original reference stream never consults the mixed expert fits.
    after, (_, ids, scores, _) = advance(layer, docs[1], hidden[1], router, fixed, teacher)
    return (calibrated, after), ids.cpu(), scores.cpu(), report


def _teacher(source, docs, hidden, ids, scores, work):
    state = dict(_state(source.root, source.metadata["inventory"], final=True))
    losses = []
    for h, x in zip(hidden, docs, strict=True):
        logits = finish(source.config, state, h)
        losses.append(F.cross_entropy(logits[:-1], x[1:], reduction="none").cpu())
        del logits
    nll = torch.stack(losses)
    if not torch.isfinite(nll).all() or nll.shape != (8, 127):
        raise ValueError("Bad next-token losses")
    target = work / "teacher.safetensors"
    save_file(
        {
            "ids": torch.stack(ids),
            "scores": torch.stack(scores),
            "nll": nll,
            "input_ids": torch.stack(docs).cpu(),
        },
        target,
    )
    return {
        "sha256": sha(target),
        "ppl": math.exp(nll.double().mean().item()),
        "targets": nll.numel(),
    }


def _export_body(source, root):
    """Separate unquantised attention, mixer and vocabulary data from the packed branches."""
    out = root / "body.safetensors"
    state = dict(_state(source.root, source.metadata["inventory"]))
    if len(state) != 694:
        raise ValueError("Incomplete protected text weights")
    save_file(state, out)
    return {
        "sha256": sha(out),
        "tensor_bytes": sum(v.nbytes for v in state.values()),
        "bytes": out.stat().st_size,
    }


def _check_accounting(reports, body, ngram):
    if len(reports) != N or [r["layer_idx"] for r in reports] != list(range(N)):
        raise ValueError("Need exactly 40 consecutive MoE layers")
    if any(r["w3"] + r["w4"] != 256 or r["calibration_tokens"] != 1024 for r in reports):
        raise ValueError("Missing experts or calibration tokens")
    total = sum(r["bf16_bytes"] for r in reports) + body["tensor_bytes"] + ngram["source_bytes"]
    if total != TOTAL:
        raise ValueError("Source text coverage mismatch")


def _seal(source, work, reports, teacher):
    root = work / "model"
    ngram = json.loads((work / "ngram.json").read_bytes())
    verify_sources(source.root, root / "ngram", ngram["manifest_sha256"])
    body = _export_body(source, root)
    _check_accounting(reports, body, ngram)
    if sha(source.root / "tokenizer.json") != prep.TOKENIZER:
        raise ValueError("Tokenizer changed")
    shutil.copyfile(source.root / "tokenizer.json", root / "tokenizer.json")
    layers = [
        {
            k: r[k]
            for k in ("layer_idx", "manifest_sha256", "artifact_bytes", "w3", "w4", "tensor_bytes")
        }
        for r in reports
    ]
    meta = {
        "format": FORMAT,
        "model": MODEL,
        "revision": REVISION,
        "config": source.config,
        "layers": layers,
        "body": body,
        "ngram": ngram,
        "tokenizer_sha256": prep.TOKENIZER,
    }
    lock = {
        "manifest_sha256": write(root / "manifest.json", meta),
        "teacher": teacher,
        "source_sha256": source.digest,
        "fit_sha256": [sha(work / f"fit{i:02}.json") for i in range(N)],
        "records": source.records,
        "artifact_bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
        "w3": sum(r["w3"] for r in reports),
        "w4": sum(r["w4"] for r in reports),
        "source_bytes": TOTAL,
    }
    digest = write(work / "lock.json", lock)
    print("sealed", digest, lock["artifact_bytes"], teacher, flush=True)


@torch.inference_mode()
def fit(cache, work, cuda_scale_search=False):
    source = Source(cache)
    if source.layers != N or (work / "lock.json").exists():
        raise ValueError("Expected an unsealed full Qwen4 fit")
    (work / "model").mkdir(parents=True, exist_ok=True)
    docs, hidden = zip(*(source.inputs(s) for s in ("calibration", "test")), strict=True)
    refs, scores, reports = [], [], []
    for i in range(N):
        t = time.monotonic()
        print("starting", i, flush=True)
        hidden, chosen, weights, report = _fit_block(
            source, i, docs, hidden, work, cuda_scale_search
        )
        refs.append(chosen)
        scores.append(weights)
        reports.append(report)
        print(
            "fit",
            i,
            report["w4"],
            report["artifact_bytes"],
            round(time.monotonic() - t, 2),
            flush=True,
        )
    teacher = _teacher(source, docs[1], hidden[1], refs, scores, work)
    _seal(source, work, reports, teacher)


class _Adapter(nn.Module):
    def __init__(self, branch):
        super().__init__()
        self.branch = branch

    def forward(self, x):
        return self.branch(x)


def placement(free_bytes):
    """Reserve room for FP32 backbone, logits, caches and layer staging."""
    if free_bytes >= 36_000_000_000:
        return N, True
    return max(0, min(N, (free_bytes - 12_700_000_000) // 365_000_000)), False


@torch.inference_mode()
def load_model(root, manifest_sha256, device="cuda", *, layout=None):
    """Reload the self-contained text checkpoint without calibration or source weights."""
    root = Path(root)
    if sha(root / "manifest.json") != manifest_sha256:
        raise ValueError("Wrong full checkpoint digest")
    meta = json.loads((root / "manifest.json").read_bytes())
    if (
        meta["format"] != FORMAT
        or meta["revision"] != REVISION
        or meta["model"] != MODEL
        or [r["layer_idx"] for r in meta["layers"]] != list(range(N))
        or sha(root / "tokenizer.json") != prep.TOKENIZER
        or sha(root / "body.safetensors") != meta["body"]["sha256"]
    ):
        raise ValueError("Inconsistent text checkpoint")
    count, resident_table = (
        layout if layout is not None else placement(torch.cuda.mem_get_info(device)[0])
    )
    if not 0 <= count <= N:
        raise ValueError("Invalid resident layer count")
    print("resident branches", count, "GPU table", resident_table, flush=True)
    from rotquant.moe_offload import OffloadedMoE

    branches = []
    for i, fit_record in enumerate(meta["layers"]):
        cpu = load_moe(root / f"layer{i:02}", fit_record["manifest_sha256"])
        impl = FusedMoE if i < count else OffloadedMoE
        branches.append(impl(cpu, device=device))
        del cpu
        if (i + 1) % 8 == 0:
            print("reloaded", i + 1, flush=True)
    table = load_table(
        root / "ngram", meta["ngram"]["manifest_sha256"], device=device if resident_table else "cpu"
    )
    state = load_file(root / "body.safetensors")
    model = build(meta["config"], state, [_Adapter(b) for b in branches], table, device=device)
    return model, branches, table


@torch.inference_mode()
def measure(work, output, lock_sha256, reference_cache=None):
    if sha(work / "lock.json") != lock_sha256:
        raise ValueError("Selection lock changed")
    lock = json.loads((work / "lock.json").read_bytes())
    if sha(work / "teacher.safetensors") != lock["teacher"]["sha256"]:
        raise ValueError("Teacher changed")
    prep.validate(lock["records"])
    docs = [torch.tensor(r["ids"], device="cuda") for r in lock["records"]]
    before = torch.cuda.memory_allocated()
    model, branches, table = load_model(work / "model", lock["manifest_sha256"])
    resident = torch.cuda.memory_allocated() - before
    print("resident", resident, table.nbytes, flush=True)
    baseline = load_file(work / "teacher.safetensors")
    report = evaluate(model, docs[8:], baseline, branches, output, docs[0])
    print("results", report["quality"], report["timing"], flush=True)
    print(
        "receipt",
        write(
            output / "receipt.json",
            {
                "lock_sha256": lock_sha256,
                "report_sha256": sha(output / "report.json"),
                "resident_bytes": resident,
                "table_bytes": table.nbytes,
                "table_device": str(table.weight.device),
                "offloaded_layers": sum(bool(getattr(b, "host_nbytes", 0)) for b in branches),
                "offloaded_expert_bytes": sum(getattr(b, "host_nbytes", 0) for b in branches),
                "branches_bytes": sum(b.nbytes for b in branches),
            },
        ),
        flush=True,
    )
    if reference_cache is not None:
        source = Source(reference_cache)
        if source.digest != lock["source_sha256"]:
            raise ValueError("N-gram control cache differs from the teacher")
        ngram = json.loads((work / "model/manifest.json").read_bytes())["ngram"]
        verify_sources(source.root, work / "model/ngram", ngram["manifest_sha256"])
        control = compare_ngram(model, docs[8:], branches, output, source.rows, baseline)
        print("ngram control", control, flush=True)


def pack_table(cache, work, bits):
    receipt = work / "ngram.json"
    if receipt.exists():
        raise FileExistsError("The n-gram table has already been packed")
    info = compress(cache / "table.json", work / "model" / "ngram", bits=bits)
    print(write(receipt, info), info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    table = commands.add_parser("table")
    table.add_argument("--cache", type=Path, required=True)
    table.add_argument("--work", type=Path, required=True)
    table.add_argument("--bits", type=int, choices=(3, 4), default=3)
    cal = commands.add_parser("fit")
    cal.add_argument("--cache", type=Path, required=True)
    cal.add_argument("--work", type=Path, required=True)
    cal.add_argument("--cuda-scale-search", action="store_true")
    score = commands.add_parser("measure")
    score.add_argument("--work", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--lock-sha256", required=True)
    score.add_argument("--reference-cache", type=Path, help="Also isolate n-gram table error")
    args = vars(parser.parse_args())
    {"table": pack_table, "fit": fit, "measure": measure}[args.pop("command")](**args)
