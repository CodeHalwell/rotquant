"""Holdout scoring order, fresh contexts, receipt checksums and paired losses."""

import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from scripts import qwen4_speed_holdout as check


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    rows = [{"row": 1200 + i, "split": "test", "ids": list(range(i, i + 128))} for i in range(128)]
    raw = check.holdout.confirm._canonical(rows)
    monkeypatch.setattr(check.holdout, "RECORDS", check.holdout.fresh._sha(raw))
    path = tmp_path / "records.json"
    path.write_bytes(raw)
    return path, rows


@pytest.fixture
def run(inputs, tmp_path):
    records, rows = inputs
    original, candidate = tmp_path / "original", tmp_path / "candidate"
    original.mkdir()
    candidate.mkdir()
    nll = torch.full((128, 127), 2.0)
    check._save(original, "original", rows, nll, {})
    check._save(candidate, "candidate", rows, nll + 0.01, {"artifact_bytes": check._BYTES})
    return records, original, candidate


def test_score_eager_one_document_at_a_time(inputs, monkeypatch):
    _, rows = inputs
    monkeypatch.setattr(check.speed.metrics, "_VOCAB", 256)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(4, 256, dtype=torch.float16)
            self.calls = 0

        def forward(self, ids, cache, use_cache):
            assert ids.shape == (1, 128) and not use_cache and cache is None
            assert ids[0, 0] == self.calls
            self.calls += 1
            return F.one_hot((ids + 1) % 256, 256).float(), None

    model = Tiny().eval()
    actual = check._eager(model, check._inputs(rows))
    assert model.calls == 128 and actual.shape == (128, 127)
    torch.testing.assert_close(actual, torch.full_like(actual, math.log(255 + math.e) - 1))
    with pytest.raises(ValueError, match="FP16"):
        check._eager(model.float(), check._inputs(rows))


def test_teacher_streams_weights_once_per_layer_and_uses_all_records(inputs, monkeypatch):
    path, rows = inputs
    calls = []
    docs = list(check._inputs(rows))
    weights = object()

    def load(index):
        calls.append(index)
        return index, weights

    def advance(index, tokens, hidden, router, fixed, experts):
        assert len(tokens) <= check._CHUNK and experts is weights
        assert (router, fixed) == (2, 3)
        for doc, value in zip(tokens, hidden, strict=True):
            assert torch.equal(doc + index, value)
        return [value + 1 for value in hidden], ()

    def losses(source, hidden, docs, records):
        assert records is rows
        assert torch.equal(torch.stack(hidden), torch.stack(docs) + 40)
        return torch.ones(128, 127), {}

    source = SimpleNamespace(
        load=load, inputs=lambda split: (docs, docs), layers=40, digest=check.speed.SOURCE
    )
    monkeypatch.setattr(check.teacher, "expanded_source", lambda cache, rows: source)
    monkeypatch.setattr(check, "Original", lambda mlp: mlp)
    monkeypatch.setattr(check, "protected", lambda mlp: (2, 3))
    monkeypatch.setattr(check, "advance", advance)
    monkeypatch.setattr(check.teacher, "_losses", losses)
    nll, _ = check._original(path.parent, rows)
    assert nll.shape == (128, 127)
    assert calls == list(range(40))


def test_receipt_comparison_and_no_overwrite(run, monkeypatch):
    path, original, candidate = run
    output = path.parent / "report.json"
    args = [
        "holdout",
        "compare",
        "--records",
        str(path),
        "--output",
        str(output),
        "--original",
        str(original),
        "--candidate",
        str(candidate),
        "--original-sha256",
        check.sha(original / "manifest.json"),
        "--candidate-sha256",
        check.sha(candidate / "manifest.json"),
    ]
    monkeypatch.setattr(sys, "argv", args)
    check.main()
    result = json.loads(output.read_bytes())
    assert result["quality"]["targets"] == 16256
    assert result["quality"]["ppl_change_percent"] == pytest.approx(100 * math.expm1(0.01))
    assert result["quality"]["upper_95_below_2_percent"]
    assert result["original"]["body_dtype"] == "fp32"
    assert result["candidate"]["body_dtype"] == "fp16"
    with pytest.raises(FileExistsError):
        check.main()


@pytest.mark.parametrize("change", ["pin", "payload", "dtype", "rows", "tokens", "nll", "ppl"])
def test_reject_mismatched_evidence(run, change):
    records, original, candidate = run
    path = candidate / "manifest.json"
    manifest = json.loads(path.read_bytes())
    payload = candidate / "scores.safetensors"
    pin = None
    if change == "pin":
        pin = "0" * 64
    elif change == "payload":
        payload.write_bytes(b"altered")
    elif change == "dtype":
        manifest["body_dtype"] = "fp32"
    elif change == "rows":
        manifest["rows"].reverse()
    elif change == "ppl":
        manifest["ppl"] += 0.1
    else:
        tensors = {k: v.clone() for k, v in load_file(payload).items()}
        if change == "tokens":
            tensors["input_ids"][0, 0] += 1
        else:
            tensors["nll"] = tensors["nll"].half()
        save_file(tensors, payload)
        manifest["scores_sha256"] = check.sha(payload)
    path.write_text(json.dumps(manifest))
    (candidate / "manifest.sha256").write_text(check.sha(path))
    with pytest.raises(ValueError):
        check.compare(records, original, candidate, candidate_sha256=pin)


def test_second_holdout_prunes_prior_urls_and_text(monkeypatch):
    base = check.holdout
    monkeypatch.setattr(base, "DOCUMENTS", 1)
    prior = {1200: list(range(1000, 1512))}
    urls = {"existing"}
    lines = [
        json.dumps({"text": i, "url": url}) for i, url in enumerate(("existing", "copy", "ok"))
    ]
    monkeypatch.setattr(
        base,
        "_eligible",
        lambda item, *unused: list(range(1024, 1536)) if item["text"] == 1 else list(range(512)),
    )
    rows, rejected = base._select(lines, None, None, prior, set(prior), prior_urls=urls, first=0)
    assert rows[0]["row"] == 2 and rejected == {"duplicate_url": 1, "shared_span": 1}
    assert urls == {"existing"}


def test_15_gb_receipt_requires_second_holdout_and_exact_artifact(inputs, tmp_path, monkeypatch):
    first, original_rows = inputs
    rows = [
        {**r, "row": r["row"] + 2000, "ids": [k + 500 for k in r["ids"]]} for r in original_rows
    ]
    raw = check.holdout.confirm._canonical(rows)
    monkeypatch.setattr(check.second, "RECORDS", check.holdout.fresh._sha(raw))
    records = tmp_path / "records15.json"
    records.write_bytes(raw)
    original, candidate = tmp_path / "orig", tmp_path / "test"
    original.mkdir()
    candidate.mkdir()
    nll = torch.ones(128, 127)
    check._save(original, "original", rows, nll, {}, check.second)
    check._save(
        candidate,
        "candidate",
        rows,
        nll,
        {"artifact_bytes": check._HISTORICAL_BYTES},
        check.second,
        check._HISTORICAL,
    )
    spec = {
        "holdout15": True,
        "manifest_sha256": check._HISTORICAL,
        "artifact_bytes": check._HISTORICAL_BYTES,
    }
    result = check.compare(records, original, candidate, **spec)
    assert result["quality"]["records_sha256"] == check.second.RECORDS
    assert result["candidate"]["manifest_sha256"] == check._HISTORICAL
    control = tmp_path / "control"
    control.mkdir()
    check._save(control, "candidate", rows, nll, {"artifact_bytes": check._BYTES}, check.second)
    args = {"holdout15": True, "control18": True}
    assert check.compare(records, original, control, **args)["quality"]["ppl_change_percent"] == 0
    with pytest.raises(ValueError, match="identity"):
        check.compare(records, original, candidate, **args)
    with pytest.raises(ValueError, match="without custom pins"):
        check.compare(records, original, candidate, **spec, control18=True)
    with pytest.raises(ValueError, match="18 GB control"):
        check.compare(first, original, control, control18=True)
    with pytest.raises(ValueError, match="digest"):
        check.compare(first, original, candidate, **spec)
    with pytest.raises(ValueError, match="identity"):
        check.compare(records, original, candidate, **{**spec, "manifest_sha256": "d" * 64})
    with pytest.raises(ValueError, match="15 GB"):
        check.compare(
            records, original, candidate, **{**spec, "artifact_bytes": check._HISTORICAL_BYTES - 1}
        )
    with pytest.raises(ValueError, match="holdout15"):
        check.compare(first, original, candidate, **{**spec, "holdout15": False})
    with pytest.raises(ValueError, match="15 GB"):
        check._pins(check.second, "b" * 64, 15_000_000_001)


def test_independent_dual_losses(inputs, monkeypatch):
    _, first = inputs
    second = [{**r, "row": r["row"] + 1200, "ids": [k + 512 for k in r["ids"]]} for r in first]
    rows = first + second
    docs = list(check._inputs(rows))
    groups = []

    def losses(source, hidden, docs, records):
        assert len(records) == len(docs) == len(hidden) == 128
        assert torch.equal(check._inputs(records), torch.stack(docs))
        groups.append(records)
        return torch.stack(hidden)[:, :127].float(), {}

    monkeypatch.setattr(check.teacher, "_losses", losses)
    nll = check._test_losses(None, docs, docs, rows)
    assert groups == [first, second]
    assert torch.equal(nll, check._inputs(rows)[:, :127].float())


def test_fitting_trace_independent_of_test_and_validation(tmp_path, monkeypatch):
    # Run the real CPU reference expert, routing, trace and stats code with
    # 8 experts of width 2. All 20 x 128 fitting tokens must retain their IDs.
    def traced(*_):
        tracer = check.teacher.TracedOriginal.__new__(check.teacher.TracedOriginal)
        tracer.gate_up = torch.ones(8, 4, 2) * 0.1
        tracer.down = torch.ones(8, 2, 2) * 0.1
        tracer.effects = []
        tracer.downstream = None
        return tracer

    def layer(h, doc, callback):
        return callback(h)

    source = SimpleNamespace(load=lambda index: (layer, None))
    monkeypatch.setattr(check, "_traced", traced)
    monkeypatch.setattr(
        check,
        "protected",
        lambda _: (torch.ones(8, 2), [torch.ones(2, 2)] * 3 + [torch.ones(1, 2)]),
    )
    seen = []
    for variant in (1, 2):
        output = tmp_path / str(variant)
        output.mkdir()
        docs = [torch.full((128, 2), float(variant))] * 2
        fitting = [torch.full((128, 2), float(i)) for i in range(20)]
        training = fitting + [torch.full((128, 2), float(20 + variant))] * 4
        routing = []
        check._advance(source, 0, docs, docs, training=(training.copy(), training, output, routing))
        receipt = routing[0]
        assert sum(receipt["counts"]) == 20 * 128 * 8
        trace = load_file(output / "fit00.safetensors")
        assert torch.equal(trace["x"], torch.cat(fitting))
        assert trace["scores"].shape == (2560, 8)
        seen.append(receipt["trace_sha256"])
    assert seen[0] == seen[1]


def test_reject_training_overlap_before_writing(inputs, tmp_path, monkeypatch):
    _, rows = inputs
    training = [{**r, "split": "calibration", "row": r["row"] + 200} for r in rows[:24]]
    monkeypatch.setattr(check.teacher, "records", lambda directory: (training, []))
    output = tmp_path / "forbidden"
    with pytest.raises(ValueError, match="disjoint"):
        check._training(tmp_path, output, rows)
    assert not output.exists()


@pytest.mark.parametrize("corrected", [False, True])
def test_custom_loader_preserves_default_and_optional_correction(monkeypatch, tmp_path, corrected):
    from scripts import qwen4_route_patch as patch

    default = check.speed.CHECKPOINT
    digest = "3" * 64 if corrected else check._HISTORICAL
    layers = [SimpleNamespace() for _ in range(40)]
    meta = {
        "source_sha256": check.speed.SOURCE,
        "config": {"num_hidden_layers": 40},
        "layers": [{"bytes": 100}] * 40,
    }
    if corrected:
        meta["route_residual"] = {"rank": 9}
    calls = []

    def validate(path, pin):
        assert path == tmp_path and pin == digest
        return meta

    def branches(args, source, dtype, count):
        assert dtype == torch.float16 and source is meta and count == 30
        return [SimpleNamespace(host_nbytes=int(i >= count) * 100) for i in range(40)]

    monkeypatch.setattr(check.speed.small, "_check_model", validate)
    model = SimpleNamespace(text=SimpleNamespace(layers=layers))
    monkeypatch.setattr(check, "_custom_body", lambda *_: (model, SimpleNamespace(host_nbytes=50)))
    monkeypatch.setattr(check.speed, "_branches", branches)
    monkeypatch.setattr(patch, "install", lambda path, bank, spec: calls.append(spec))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (16000, 16000))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    loaded, _, placement = check._custom_load(SimpleNamespace(model=tmp_path, resident=30), digest)
    assert loaded is model and placement["offloaded_expert_banks"] == 10
    assert placement["host_expert_bytes"] == 1000 and placement["route_residual"] is corrected
    assert all(isinstance(layer.mlp, check.speed._PackedAdapter) for layer in layers)
    assert calls == ([{"rank": 9}] if corrected else [])
    assert check.speed.CHECKPOINT == default
