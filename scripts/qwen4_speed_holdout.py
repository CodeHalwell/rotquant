"""Score the frozen Qwen4 holdout in two CUDA processes, then compare on CPU.

Use original --cache DIR or candidate --model DIR, each with --records FILE
and a new --output DIR. Then compare --records FILE --original DIR
--candidate DIR --output FILE. All stages require the same frozen record list.
For a 15 GB run add --holdout15 and pin the candidate with --manifest-sha256
and --artifact-bytes when scoring or comparing. To stream the original weights
once for both holdouts, use --also-records FILE --also-output DIR alongside
the original 18 GB records. The two holdouts always have separate receipts.
Optional --training-inputs and --training-output collect separate calibration
traces and validation losses after the test documents at each layer.
After sealing both primary comparisons, --holdout15 --control18 can score
the pinned 18 GB model on the same documents for a paired size comparison.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from scripts import qwen4_route_teacher as teacher
from scripts import qwen4_speed as speed
from scripts import qwen4_speed_mapped as mapped
from scripts import qwen4_unseen as holdout
from scripts import qwen4_unseen15 as second
from scripts.optimise_qwen4_prefix import Original, advance, protected, sha, write

_FORMAT = "qwen4-128doc-holdout-v1"
_BYTES = 17_999_759_952
_CHUNK = 16
_TRAIN = "057b47fdbb49cf2fa70d83a17eb2459c5961618b5945462cb3dbd1a5456cec04"
_VALID = "e08a2018741201fee87a200bd53f46a7e73e9db14be3a694dd979239e7900a39"
# L4 routing.json SHA ce70711fdeb8494819afc2252b335787ee47b4dfbde87cd19682c2527d4e09f0.
# Different GPUs can legitimately produce different activation hashes.
_TRACES = (
    "9d6b14c58094c1c0dd5fe899ae349baf30f161f554f916f213180bee3f1eb233",
    "ce5dde40e7a600d32c50c98c7c3dafea2ae06b8a2f22618cfde01d9881794df7",
    "0510a5673e6d37c2a7736b303aa8f19f0b59c32d0b9f818321d5d5a3c55a6257",
    "6c425fd4aab45c811e5a7196f7af8d881f530e05fd18eaada34b01b5ac72a9fa",
    "9ca67476279451742fec4f0ae16fdbc3397221ef8100aa2e5bbaeb26ba004092",
    "a1938768eff9f2c7c4ffc66fe2c4242cd933e2d12cce656be7325c8554fabb5b",
    "d7c18f8996b3c6f03dbff3ca4a30d260fac43bd0cf0f8d31e9c1fd50842c680a",
    "70ebf74b2b09097a04ebdb026acdc3abbfe1b9c59014e40ecfa9176a2f4fc298",
    "cb211ca934c1ee1ffa1a9b486e2b687af66da2056068926115b48fc2883b759e",
    "31d8609b9bc8aac75d69f5420002e4b341c5b7a6e9af1b1ab72cfc35c1fce9b4",
    "e1128adddb53457b7ab2d0c275861f2b18ffdea669009777fa6ced6448515298",
    "538398073009f31075f06f484e2a22519faa5062235324da61a855f8615b4f6c",
    "391d418ebaef545eac35ab162405ffb0efdb7241cbce9ffe4588b7cb65a32227",
    "4f4153dfae2d6e06332eb28d65927f2d34fa1bb65bd4498bf56a542c432d1508",
    "7ad12c2601f7282124f3f8f741e8503bb23a19f261667e823172cf2c9d1f24c6",
    "78d1b527db7272a17063b3d6072fafa68c1f8f79763b5aed03f27cd6832a0bca",
    "b0fe0c60a592102da353f4db093c93956da231aed83ee7d88d9a77f3968e0de9",
    "b7642912647b9020ef8dbc4556ba8dd2a5978e48dc6f9f1a289a5085ea28adb1",
    "3571da2124194bf21c98fa0ce3224ffc1aa7f1dbb7a4ee1131c64f0c3c4c0fc2",
    "e0f5d9693481544f969a8e36bec1831c4090921a0222ec26f828aff1ef4fc5be",
    "71a881f328552ef84566e30d16ae916ab03bd03f6bf22313829873f5213cc16c",
    "5befd9d4a7a2286b54ebf96f4192228f5269edd8b3175b8e7c131b89234b6244",
    "75fbbb515648304710096fe111b7f8ab11f93aaa99b97ef074793fdc19f47270",
    "99347a84281e06cc627bb60500b43a9397d477b5bf6c803d3593d716544e71ec",
    "e79bd3062d2b67c53d785c02fec35da58c8a50493e9c4307ee5a0bb71436d94a",
    "edf260e0a1aad55a09f5a08b5c6fa0f5c2af35d00b8d1a7eb77a786c39ab0392",
    "c98a95bd990631375e870ae1ab63c109ddb3739b0b7f77c43171bbe9e2484311",
    "9d444f71becf6d8c91fde4f116b9c33f7244f02c46166b5c3718aa55b702a9e9",
    "220c33828467f9f3bb6c396d0368cb1f7984bf06d050ede5ad152e8d3e5425fc",
    "117c3064098c8be5785922f2104aabc9cdc220c7fbfb20c24e40a2e376b74a56",
    "f0f4dec6ea4cd129c273beb8be7d1cd3f224092221b700bce6801274d5c4aa98",
    "f361e3ba813435940efda2369901ffc1d71cd141629bf3c90fa531589ba68058",
    "9f53789138ac5661d7987455d375d4c0b88d82b836d1a947b84876ea7ed21d7b",
    "2269e1333ffdb1a3c4faa1d743326f3104b5d848480e9a37b6db4279cd7fe34f",
    "5786c96dcef791e80a539014e65515eb53f543a2add18cefc94e7db85024fa6b",
    "911242a059a2f7fbee2afa9948a153af6133728d7b38081bc565fa880be817e7",
    "df9c2409a4be4847831e39f77ef02f254b5f94f53d2d4a6bdcc68e35a8086e5e",
    "d70fce21085ef9d3a375c064fe30dfd9fb72ebab7ddf7063a3bb061751625146",
    "5b153b9e10d7a2b60fb1eac43136f417c1e9148f71a2253c388f6d1b11d3aef5",
    "d00fd98c85e9036ad7a51c4921d7606ce8579edc99fb138960ffc6254bc9d399",
)


# The historical uncorrected trial has its own exact byte count. Other 15 GB
# trials require an explicit manifest pin and measured size from their seal.
_HISTORICAL = "c1434b7d179f1ce0c552ca1016391b76fbc4447454239b11bc1ec359ff86e580"
_HISTORICAL_BYTES = 14_999_356_542


def _pins(dataset, digest, size, *, control18=False):
    if control18:
        if dataset is not second or digest is not None or size is not None:
            raise ValueError("The fixed 18 GB control requires --holdout15 without custom pins")
        return speed.CHECKPOINT, _BYTES
    if dataset is holdout:
        if digest is not None or size is not None:
            raise ValueError("Custom model pins require --holdout15")
        return speed.CHECKPOINT, _BYTES
    if (
        not isinstance(digest, str)
        or not re.fullmatch("[a-f0-9]{64}", digest)
        or digest in (speed.CHECKPOINT, speed.SOURCE)
        or type(size) is not int
        or not 0 < size <= 15_000_000_000
        or (digest == _HISTORICAL and size != _HISTORICAL_BYTES)
    ):
        raise ValueError("Expected the 15 GB model's manifest SHA-256 and exact artifact bytes")
    return digest, size


def _identity(role, dataset=holdout, digest=speed.CHECKPOINT):
    if role not in ("original", "candidate"):
        raise ValueError("Unknown model role")
    return {
        "format": _FORMAT,
        "role": role,
        "model": holdout.MODEL,
        "revision": holdout.REVISION,
        "records_sha256": dataset.RECORDS,
        "source_sha256": speed.SOURCE,
        "manifest_sha256": digest if role == "candidate" else speed.SOURCE,
        "body_dtype": "fp16" if role == "candidate" else "fp32",
        "logits_dtype": "fp32",
        "nll_dtype": "fp32",
        "documents": holdout.DOCUMENTS,
        "tokens_per_document": holdout.WIDTH,
        "targets": holdout.DOCUMENTS * (holdout.WIDTH - 1),
    }


def _training(inputs, output, evaluation):
    if inputs is None and output is None:
        return []
    if inputs is None or output is None:
        raise ValueError("Provide both training inputs and a fresh output")
    rows = teacher.records(inputs)[0]
    all_rows = evaluation + rows
    if (
        len(rows) != teacher.TRAIN + 4
        or any(r["split"] != "calibration" for r in rows)
        or len({r["row"] for r in all_rows}) != len(all_rows)
        or len({tuple(r["ids"]) for r in all_rows}) != len(all_rows)
    ):
        raise ValueError("Expected disjoint training, validation and test rows")
    output.mkdir(parents=True)
    if (
        write(output / "training.json", rows[: teacher.TRAIN]) != _TRAIN
        or write(output / "validation.json", rows[teacher.TRAIN :]) != _VALID
    ):
        raise ValueError("Historical training or validation rows changed")
    return rows


def _traced(source, index, mlp):
    downstream = None
    if index + 1 < teacher.LAYERS:
        name = f"{teacher.prep.PREFIX}{index + 1}.mlp.gate.weight"
        spec = source.metadata["inventory"][name]
        downstream = teacher.prep.tensor(source.root, spec).to("cuda", torch.float32)
    return teacher.TracedOriginal(mlp, downstream)


def _save_trace(dest, index, trace, effects):
    x, ids, scores, y = trace
    if len(effects) != teacher.TRAIN or len(x) != teacher.TRAIN * teacher.WIDTH:
        raise ValueError("Invalid training-only teacher trace")
    row = teacher.stats(index, ids, scores, torch.cat(effects))
    data = {"x": x, "ids": ids, "scores": scores, "output": y}
    path = dest / f"fit{index:02}.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in data.items()}, path)
    row["trace_sha256"] = sha(path)
    write(dest / f"fit{index:02}.json", row)
    print(
        "fit",
        index,
        row["trace_sha256"],
        "matches L4",
        row["trace_sha256"] == _TRACES[index],
        flush=True,
    )
    return row


def _advance(source, index, docs, hidden, *, training=None):
    # Hold one copy of the layer. Use the plain original implementation for
    # every non-fitting document, so the tracer sees only the 20 fitting rows.
    layer, mlp = source.load(index)
    router, fixed = protected(mlp)
    if training is None:
        experts = Original(mlp)
    else:
        tracer = _traced(source, index, mlp)
        experts = partial(Original.__call__, tracer)
    result = []
    for i in range(0, len(docs), _CHUNK):
        group = slice(i, i + _CHUNK)
        result.extend(advance(layer, docs[group], hidden[group], router, fixed, experts)[0])
    if training is not None:
        train_docs, train_hidden, dest, routing = training
        n = teacher.TRAIN
        train_hidden[:n], trace = advance(
            layer, train_docs[:n], train_hidden[:n], router, fixed, tracer
        )
        routing.append(_save_trace(dest, index, trace, tracer.effects))
        train_hidden[n:] = advance(layer, train_docs[n:], train_hidden[n:], router, fixed, experts)[
            0
        ]
    return result


def _finish_training(source, rows, training):
    docs, hidden, dest, routing = training
    n = teacher.TRAIN
    if len(routing) != teacher.LAYERS:
        raise RuntimeError("Incomplete training traces")
    validation, _ = teacher._losses(source, hidden[n:], docs[n:], rows[n:])
    if (
        validation.dtype != torch.float32
        or validation.shape != (4, teacher.WIDTH - 1)
        or not validation.isfinite().all()
        or (validation < 0).any()
    ):
        raise ValueError("Invalid validation losses")
    path = dest / "validation.safetensors"
    save_file({"nll": validation.contiguous()}, path)
    receipt = {
        "source_sha256": source.digest,
        "fit_sha256": write(dest / "routing.json", routing),
        "training_sha256": _TRAIN,
        "validation_records_sha256": _VALID,
        "validation_sha256": sha(path),
        "validation_ppl": math.exp(validation.double().mean().item()),
        "trace_matches": [r["trace_sha256"] == _TRACES[i] for i, r in enumerate(routing)],
    }
    print("training reference", write(dest / "reference.json", receipt), flush=True)


def _test_losses(source, hidden, docs, rows):
    if len(rows) == holdout.DOCUMENTS:
        return teacher._losses(source, hidden, docs, rows)[0]
    pieces = []
    for offset in range(0, len(rows), holdout.DOCUMENTS):
        group = slice(offset, offset + holdout.DOCUMENTS)
        losses, _ = teacher._losses(source, hidden[group], docs[group], rows[group])
        _summary(losses)
        pieces.append(losses)
    return torch.cat(pieces)


def _original(cache, rows, training_inputs=None, training_output=None):
    started = time.monotonic()
    extra = _training(training_inputs, training_output, rows)
    source = teacher.expanded_source(cache, rows + extra)
    if source.digest != speed.SOURCE or source.layers != teacher.LAYERS:
        raise ValueError("Expected the pinned 40-layer teacher")
    docs, hidden = source.inputs("test")
    if not torch.equal(torch.stack(docs).cpu(), _inputs(rows)):
        raise ValueError("Teacher input rows differ")
    training = None
    if extra:
        fit_docs, fit_hidden = source.inputs("calibration")
        if not torch.equal(torch.stack(fit_docs).cpu(), _inputs(extra)):
            raise ValueError("Calibration input rows differ")
        training = (fit_docs, fit_hidden, training_output, [])
    for i in range(teacher.LAYERS):
        hidden = _advance(source, i, docs, hidden, training=training)
        print("teacher layer", i + 1, "elapsed", round(time.monotonic() - started, 1), flush=True)
    nll = _test_losses(source, hidden, docs, rows)
    if training is not None:
        _finish_training(source, extra, training)
    return nll, {"execution": "Original BF16 weights streamed layer by layer in FP32"}


def _inputs(rows):
    return torch.tensor([r["ids"] for r in rows], dtype=torch.long, device="cpu")


def _eager(model, ids):
    if model.training or model.lm_head.weight.dtype != torch.float16:
        raise ValueError("Expected the FP16 evaluation path")
    start = time.monotonic()
    losses = []
    for i, doc in enumerate(ids.to(model.lm_head.weight.device), 1):
        logits, _ = speed.metrics._forward(model, doc)
        losses.append(F.cross_entropy(logits[:-1], doc[1:], reduction="none").cpu())
        del logits
        if i % 8 == 0:
            print("candidate windows", i, "elapsed", round(time.monotonic() - start, 1), flush=True)
    return torch.stack(losses)


def _custom_body(root, meta):
    table = speed.small.table.load_table(root / "ngram", meta["table"]["manifest_sha256"])
    if "ple_recovery" in meta:
        from scripts.qwen4_ple_screen import install as recover

        table = recover(root, table, meta["ple_recovery"])
    state = speed.small.body.load_body(root / "body", meta["body"]["manifest_sha256"])
    adapters = [torch.nn.Identity() for _ in range(teacher.LAYERS)]
    return speed.build(meta["config"], state, adapters, table, dtype=torch.float16), table


def _custom_load(args, digest):
    # Keep the ordinary 18 GB speed loader and its fixed checkpoint pin intact.
    meta = speed.small._check_model(args.model, digest)
    if (
        meta["source_sha256"] != speed.SOURCE
        or meta["config"]["num_hidden_layers"] != teacher.LAYERS
    ):
        raise ValueError("Expected the same 40-layer text source")
    model, table = _custom_body(args.model, meta)
    gc.collect()
    torch.cuda.empty_cache()
    sizes = [layer["bytes"] for layer in meta["layers"]]
    count = speed._capacity(sizes, torch.cuda.mem_get_info()[0], args.resident)
    print("GPU expert banks", count, "of", len(sizes), flush=True)
    branches = []
    for branch in speed._branches(args, meta, torch.float16, count):
        branches.append(branch)
        if len(branches) % 5 == 0:
            print("loaded", len(branches), flush=True)
    if "expert_gains" in meta:
        speed.small.set_book_gains(branches, meta["expert_gains"])
    if "route_residual" in meta:
        from scripts.qwen4_route_patch import install

        install(args.model, branches, meta["route_residual"])
    for layer, branch in zip(model.text.layers, branches, strict=True):
        layer.mlp = speed._PackedAdapter(branch).eval()
    torch.cuda.synchronize()
    return (
        model,
        table,
        {
            "resident_expert_banks": count,
            "offloaded_expert_banks": len(sizes) - count,
            "host_expert_bytes": sum(b.host_nbytes for b in branches),
            "host_table_bytes": table.host_nbytes,
            "allocated_bytes_after_loading": torch.cuda.memory_allocated(),
            "route_residual": "route_residual" in meta,
        },
    )


def _verify_size(model, expected):
    size = sum(p.stat().st_size for p in model.rglob("*") if p.is_file())
    if size != expected or any(p.is_symlink() for p in model.rglob("*")):
        raise ValueError("Expected the exact sealed checkpoint size and ordinary files")
    return size


def _candidate(model, rows, resident, register, digest=speed.CHECKPOINT, expected=_BYTES):
    size = _verify_size(model, expected)
    args = argparse.Namespace(
        model=model, cache=None, prepared=False, dtype="fp16", resident=resident, head=None
    )
    if digest == speed.CHECKPOINT:
        loaded, table, placement = speed._load(args)
    else:
        loaded, table, placement = _custom_load(args, digest)
    mode = "mapped" if register and placement["offloaded_expert_banks"] else "eager"
    if mode == "mapped" and not placement.get("route_residual", True):
        raise ValueError("Mapped staging requires the rank-nine correction")
    with mapped.active(loaded, placement["resident_expert_banks"], mode) as staging:
        nll = _eager(loaded, _inputs(rows))
    return nll, {
        "execution": "Eager FP16 forward, one uncached document at a time, FP32 packed experts",
        "artifact_bytes": size,
        "placement": placement,
        "staging": staging,
        "table": table.counters,
    }


def _summary(nll):
    if (
        nll.device.type != "cpu"
        or nll.dtype != torch.float32
        or nll.shape != (holdout.DOCUMENTS, holdout.WIDTH - 1)
        or not nll.isfinite().all()
        or (nll < 0).any()
    ):
        raise ValueError("Invalid per-token FP32 losses")
    loss = nll.double().mean().item()
    return {"mean_nll": loss, "ppl": math.exp(loss)}


def _save(output, role, rows, nll, details, dataset=holdout, pin=speed.CHECKPOINT):
    summary = _summary(nll)
    payload = output / "scores.safetensors"
    save_file({"input_ids": _inputs(rows), "nll": nll.contiguous()}, payload)
    manifest = {
        **details,
        **_identity(role, dataset, pin),
        **summary,
        "rows": [r["row"] for r in rows],
        "scores_sha256": sha(payload),
    }
    digest = write(output / "manifest.json", manifest)
    with (output / "manifest.sha256").open("x") as f:
        f.write(digest + "\n")
    print(role, "manifest", digest, "ppl", summary["ppl"], flush=True)
    return digest


def _jobs(args, dataset):
    jobs = [(dataset, dataset.load(args.records), args.output)]
    if args.role == "original" and (args.also_records or args.also_output):
        if dataset is second or not (args.also_records and args.also_output):
            raise ValueError("Pair first holdout with --also-records and --also-output")
        jobs.append((second, second.load(args.also_records), args.also_output))
    paths = [dest.resolve() for _, _, dest in jobs]
    if len(set(paths)) != len(paths) or any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("Use distinct fresh output directories")
    return jobs


@torch.inference_mode()
def score(args):
    dataset = second if args.holdout15 else holdout
    jobs = _jobs(args, dataset)
    pin = speed.SOURCE
    if args.role == "candidate":
        pin, size = _pins(
            dataset, args.manifest_sha256, args.artifact_bytes, control18=args.control18
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for scoring")
    rows = []
    for data, records, dest in jobs:
        dest.mkdir(parents=True)
        print("starting", args.role, "records", data.RECORDS, flush=True)
        rows.extend(records)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", enabled=False):
        if args.role == "original":
            nll, details = _original(args.cache, rows, args.training_inputs, args.training_output)
        else:
            nll, details = _candidate(args.model, rows, args.resident, args.mapped, pin, size)
    details.update(
        elapsed_seconds=time.monotonic() - start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        transformers=version("transformers"),
    )
    if len(jobs) > 1:
        details["shared_teacher_windows"] = len(rows)
    receipts = [
        _save(dest, args.role, records, losses, details, data, pin)
        for (data, records, dest), losses in zip(jobs, nll.split(holdout.DOCUMENTS), strict=True)
    ]
    return receipts[0] if len(receipts) == 1 else receipts


def _read(root, role, rows, pin, dataset=holdout, candidate_pin=speed.CHECKPOINT, expected=_BYTES):
    digest = (root / "manifest.sha256").read_text().strip()
    path = root / "manifest.json"
    if sha(path) != digest or (pin is not None and digest != pin):
        raise ValueError(f"Wrong {role} manifest hash")
    manifest = json.loads(path.read_bytes())
    if any(manifest.get(k) != v for k, v in _identity(role, dataset, candidate_pin).items()):
        raise ValueError(f"Wrong {role} identity, dtype or dimensions")
    if role == "candidate" and manifest.get("artifact_bytes") != expected:
        raise ValueError("Wrong candidate artifact size")
    payload = root / "scores.safetensors"
    if sha(payload) != manifest["scores_sha256"]:
        raise ValueError(f"Wrong {role} scores hash")
    data = load_file(payload, device="cpu")
    if (
        set(data) != {"input_ids", "nll"}
        or data["input_ids"].dtype != torch.long
        or not torch.equal(data["input_ids"], _inputs(rows))
        or manifest["rows"] != [r["row"] for r in rows]
    ):
        raise ValueError(f"Wrong {role} rows or token IDs")
    stats = _summary(data["nll"])
    if any(not math.isclose(manifest[k], v, rel_tol=1e-10) for k, v in stats.items()):
        raise ValueError(f"Wrong {role} loss summary")
    return data["nll"], {"receipt_sha256": digest, **manifest}


def compare(
    records,
    original,
    candidate,
    *,
    original_sha256=None,
    candidate_sha256=None,
    holdout15=False,
    manifest_sha256=None,
    artifact_bytes=None,
    control18=False,
):
    dataset = second if holdout15 else holdout
    pin, size = _pins(dataset, manifest_sha256, artifact_bytes, control18=control18)
    rows = dataset.load(records)
    before, source = _read(original, "original", rows, original_sha256, dataset)
    after, trial = _read(candidate, "candidate", rows, candidate_sha256, dataset, pin, size)
    return {
        "original": source,
        "candidate": trial,
        "scope": "Frozen C4 holdout, all 128 independent contexts. "
        "Perplexity change uses original weights in FP32 as the denominator.",
        "quality": dataset.paired(before, after),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roles = parser.add_subparsers(dest="role", required=True)
    original, candidate, cpu = (roles.add_parser(k) for k in ("original", "candidate", "compare"))
    for p in (original, candidate, cpu):
        p.add_argument("--records", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--holdout15", action="store_true")
    for p in (candidate, cpu):
        p.add_argument("--manifest-sha256")
        p.add_argument("--artifact-bytes", type=int)
        p.add_argument(
            "--control18",
            action="store_true",
            help="Secondary 18 GB control on the 15 GB documents",
        )
    original.add_argument("--cache", type=Path, required=True)
    original.add_argument("--also-records", type=Path)
    original.add_argument("--also-output", type=Path)
    original.add_argument("--training-inputs", type=Path)
    original.add_argument("--training-output", type=Path)
    candidate.add_argument("--model", type=Path, required=True)
    candidate.add_argument("--resident", type=int, choices=range(41))
    candidate.add_argument("--mapped", action="store_true")
    for name in ("original", "candidate"):
        cpu.add_argument("--" + name, type=Path, required=True)
        cpu.add_argument("--" + name + "-sha256")
    args = parser.parse_args()
    if args.role == "compare":
        output = args.output
        del args.output, args.role
        result = compare(**vars(args))
        print("comparison", write(output, result), flush=True)
        print("PPL change (%)", result["quality"]["ppl_change_percent"], flush=True)
    else:
        score(args)


if __name__ == "__main__":
    main()
