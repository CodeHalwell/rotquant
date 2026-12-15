"""Post-score Qwen4 body ablations. Run in a separate process with a disposable model."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

from scripts import qwen4_route_measure as measure
from scripts import qwen4_route_probe as probe
from scripts import qwen4_small_body as body
from scripts.optimise_qwen4_prefix import sha, write


def _scores(work, name, metadata, reference, lock):
    folder = work / "measured" / name
    receipt = measure.read(folder / "report.json")
    checks = {
        **lock,
        "lock_sha256": sha(work / name / "lock.json"),
        "records_sha256": metadata["records_sha256"],
        "source_sha256": metadata["source_sha256"],
        "teacher_sha256": metadata["scores_sha256"],
    }
    if any(receipt.get(k) != v for k, v in checks.items()):
        raise ValueError("Saved predictions belong to a different trial or teacher")
    digest = receipt["scores_sha256"]
    scores = measure.report._scores(folder / "scores.safetensors", digest, reference["input_ids"])
    return scores["nll"], {**checks, "scores_sha256": digest}


@contextmanager
def _embedding(model, rows):
    """Change only input rows addressed by these four fixed documents."""
    weight = model.text.embed_tokens.weight
    index = rows["ids"].to(weight.device)
    original = weight.index_select(0, index)
    try:
        weight.index_copy_(0, index, rows["embeddings"].to(weight))
        yield
    finally:
        weight.index_copy_(0, index, original)


def _copy(name, target, source):
    # The body and the final head are already expanded to FP32 by load_model.
    # Use their existing allocations. Keep integer PLE hash buffers exact.
    expected = torch.long if source.dtype == torch.long else torch.float32
    if target.shape != source.shape or target.dtype != expected:
        raise ValueError(f"Incompatible destination for {name}")
    step = max(1, body.CHUNK // source[0].numel())
    for start in range(0, len(source), step):
        part = slice(start, start + step)
        target[part].copy_(source[part].to(target))


def _restore_body(model, source):
    inventory, digest = body._inventory(source.root)
    if (
        digest != source.digest
        or len(inventory) != body.COUNT
        or not set(body.VOCAB) <= inventory.keys()
    ):
        raise ValueError("Unexpected body inventory")
    state = model.text.state_dict()
    for name, spec in inventory.items():
        if name not in body.VOCAB:
            _copy(name, state[name], body.prep.tensor(source.root, spec))
    return inventory[body.HEAD]


def _normal(model, docs, reference, expected):
    rows = {}
    for row, (index, doc) in docs.items():
        normal = probe._run(model, doc)
        if not torch.allclose(torch.tensor(normal["nll"]), expected[index], atol=5e-5, rtol=1e-5):
            raise ValueError(f"Normal replay differs from saved predictions for row {row}")
        baseline = reference["nll"][index].double()
        rows[row] = {
            "index": index,
            "target_ids": doc[1:].tolist(),
            "teacher_nll": baseline.tolist(),
            "teacher_mean_nll": baseline.mean().item(),
            "controls": {"normal": normal},
        }
    return rows


def _score(rows, docs, model, name, forced=None):
    for row, (index, doc) in docs.items():
        scope = nullcontext()
        if forced is not None:
            branches, reference = forced
            routes = probe._routes(reference, index, doc.device)
            scope = probe._force(model, branches, routes, range(probe.LAYERS))
        with scope:
            rows[row]["controls"][name] = probe._run(model, doc)


def _intervene(model, branches, source, docs, reference, expected):
    """Consume a private model. Dense weights and the head stay restored until exit."""
    rows = _normal(model, docs, reference, expected)
    with _embedding(model, source.rows):
        _score(rows, docs, model, "source_embedding")
    head = _restore_body(model, source)
    _score(rows, docs, model, "source_body")
    _copy(body.HEAD, model.lm_head.weight, body.prep.tensor(source.root, head))
    with _embedding(model, source.rows), probe._source_ple(model, source.rows):
        _score(rows, docs, model, "source_except_experts")
        _score(rows, docs, model, "source_except_experts_forced", (branches, reference))
    for row in rows.values():
        normal = row["controls"]["normal"]["mean_nll"]
        for control in row["controls"].values():
            control["delta_vs_normal"] = control["mean_nll"] - normal
            control["delta_vs_teacher"] = control["mean_nll"] - row["teacher_mean_nll"]
    return rows


@torch.inference_mode()
def run(work, inputs, name, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    metadata, reference, _, records, lock = measure.inputs_for_trial(inputs, work, name)
    expected, pins = _scores(work, name, metadata, reference, lock)
    chosen = probe._selected(records, reference)
    source = probe.teacher.expanded_source(work / "cache", [records[i] for i in chosen])
    model, branches, _ = measure.load_model(work / name / "model", lock["manifest_sha256"])
    device = model.lm_head.weight.device
    docs = {str(records[i]["row"]): (i, reference["input_ids"][i].to(device)) for i in chosen}
    with torch.autocast(device.type, enabled=False):
        rows = _intervene(model, branches, source, docs, reference, expected)
    result = {**pins, "diagnostic_only": True, "name": name, "layers": probe.LAYERS, "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    print("body", name, write(output, result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--name", choices=measure.NAMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
