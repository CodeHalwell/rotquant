"""Offline C4 confirmation checks using tiny source and runtime substitutes."""

import json
import zipfile
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from scripts import qwen4_confirm as confirm
from scripts import qwen4_full_metrics as metrics


@pytest.fixture
def windows(monkeypatch):
    def record(i):
        return {"row": i, "split": "calibration" if i < 8 else "test", "ids": [i] * 128}

    prior = [record(i) for i in range(16)]
    extra = [record(i) for i in range(16, 32)]
    monkeypatch.setattr(confirm, "ORIGINAL", confirm._digest(prior))
    monkeypatch.setattr(confirm, "EXTRA", confirm._digest(extra))
    return prior, extra


def test_prepare_reuses_conversion_and_excludes_previous_documents(tmp_path, windows, monkeypatch):
    tokenizers = pytest.importorskip("tokenizers")
    original, extra = windows
    vocab = {str(i): i for i in range(40)}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    target = tmp_path / "tokenizer.json"
    tok.save(str(target))
    rows = {"calibration": [], "test": []}
    for record in original + extra:
        rows[record["split"]].append(
            {"domain": "c4", "source_row": record["row"], "input_ids": record["ids"] + [38, 39]}
        )
    data = json.dumps({"documents": rows}).encode()
    inputs = tmp_path / "inputs.zip"
    with zipfile.ZipFile(inputs, "w") as z:
        z.writestr("data.json", data)
        z.writestr("qwen/tokenizer.json", target.read_bytes())
    monkeypatch.setattr(confirm.prep, "DATA", confirm.prep._sha(data))
    for name in ("SOURCE_TOKENIZER", "TOKENIZER"):
        monkeypatch.setattr(confirm.prep, name, confirm.sha(target))
    dest = tmp_path / "extra.json"
    assert confirm.prepare(inputs, target, dest) == extra
    assert confirm.sha(dest) == confirm.EXTRA
    with pytest.raises(FileExistsError):
        confirm.prepare(inputs, target, dest)
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match="tokenizer digest"):
        confirm.prepare(inputs, target, tmp_path / "other")


def test_disjointness_and_pinned_order(windows):
    original, extra = windows
    confirm._validate(original, extra)
    for field in ("row", "ids"):
        changed = deepcopy(extra)
        changed[1][field] = original[2][field]
        with pytest.raises(ValueError, match="Overlapping"):
            confirm._validate(original, changed)
    with pytest.raises(ValueError, match="digest"):
        confirm._validate(original, extra[::-1])
    with pytest.raises(ValueError, match="16 additional"):
        confirm._validate(original, extra[:-1])


def test_extra_ple_rows_leave_old_source_intact(tmp_path, windows, monkeypatch):
    original, extra = windows
    prep = confirm.prep
    table = torch.arange(64).view(-1, 2)
    inventory = {
        prep.EMBED: {"dtype": "BF16", "value": table},
        prep.PREFIX + "1.ple.hash": {"dtype": "I64", "value": torch.tensor([3])},
    }
    source = SimpleNamespace(
        metadata={"source_data": prep.DATA, "tokenizer": prep.TOKENIZER, "inventory": inventory},
        root=tmp_path,
        layers=40,
        records=original,
        config={},
        rows={"old": True},
    )
    monkeypatch.setattr(confirm, "Source", lambda _: source)
    monkeypatch.setattr(prep, "tensor", lambda root, spec: spec["value"])

    def indices(config, index, buffers, docs):
        assert index == 1 and buffers["ple.hash"].item() == 3
        assert docs == [r["ids"] for r in extra]
        return torch.tensor([5, 12])

    monkeypatch.setattr(prep, "ple_rows", indices)
    monkeypatch.setattr(prep, "_rows", lambda root, inventory, ids: table[ids])
    result = confirm._source(tmp_path, extra)
    assert result.records == extra
    assert torch.equal(result.rows["embeddings"], table[16:])
    assert torch.equal(result.rows["ple_row_weights"], table[[5, 12]])
    assert source.records == original and source.rows == {"old": True}
    assert not list(tmp_path.iterdir())


def _routes(count):
    ids = torch.arange(8).expand(count, -1)
    return ids, torch.full((count, 8), 1 / 8)


def _tiny_source(tmp_path, extra, monkeypatch):
    docs = [torch.tensor(r["ids"]) for r in extra]
    source = SimpleNamespace(
        root=tmp_path,
        config={},
        metadata={"inventory": {}},
        digest="ab" * 32,
        rows={"ple_row_ids": torch.empty(0, dtype=torch.long)},
        inputs=lambda split: (docs, [torch.zeros(128, 1) for _ in docs]),
        load=lambda index: (index, {}),
    )

    def step(index, tokens, hidden, router, fixed, teacher):
        assert all(torch.equal(x, y) for x, y in zip(tokens, docs, strict=True))
        assert all((v == index).all() for v in hidden)
        return [v + 1 for v in hidden], (None, *_routes(16 * 128))

    def finish(config, state, hidden, device):
        assert (hidden == 2).all()
        return torch.zeros(128, 40)

    monkeypatch.setattr(confirm, "LAYERS", 2)
    monkeypatch.setattr(metrics, "_LAYERS", 2)
    monkeypatch.setattr(metrics, "_VOCAB", 40)
    monkeypatch.setattr(confirm, "_source", lambda *_: source)
    monkeypatch.setattr(confirm, "protected", lambda _: (None, None))
    monkeypatch.setattr(confirm, "Original", lambda _: None)
    monkeypatch.setattr(confirm, "advance", step)
    monkeypatch.setattr(confirm, "_state", lambda *a, **k: [])
    monkeypatch.setattr(confirm, "finish", finish)


def test_stream_and_score_same_shifted_targets(tmp_path, windows, monkeypatch):
    _, extra = windows
    _tiny_source(tmp_path, extra, monkeypatch)
    records = tmp_path / "extra.json"
    records.write_bytes(confirm._canonical(extra))
    path = tmp_path / "teacher.safetensors"
    receipt = confirm.teacher(tmp_path, records, path)
    assert receipt["targets"] == 2032
    assert receipt["ppl"] == pytest.approx(40)
    branches = [SimpleNamespace(experts=lambda *args: None, device="cpu") for _ in range(2)]

    def model(ids, **kw):
        for branch in branches:
            branch.experts(None, *_routes(128))
        return torch.zeros(1, 128, 40), None

    output = tmp_path / "results"
    report = confirm.score(model, branches, path, output)
    assert report["teacher_sha256"] == receipt["sha256"]
    assert report["quality"]["ppl_change_percent"] == 0
    assert report["routing"]["retained"] == 2 * 2048 * 8
    assert report == json.loads((output / "quality.json").read_bytes())
    routes = load_file(output / "routes.safetensors")
    assert torch.equal(routes["nll"], routes["teacher_nll"])
    assert torch.equal(routes["input_ids"], torch.tensor([r["ids"] for r in extra]))
    with pytest.raises(FileExistsError):
        confirm.teacher(tmp_path, records, path)
    with pytest.raises(FileExistsError):
        confirm.score(model, branches, path, output)
    with pytest.raises(RuntimeError, match="Incomplete routing"):
        confirm.score(
            lambda *a, **k: (torch.zeros(1, 128, 40), None), branches, path, tmp_path / "bad"
        )
    baseline = load_file(path)
    baseline["input_ids"] = baseline["input_ids"].flip(0)
    with pytest.raises(ValueError, match="windows differ"):
        confirm._check_tensors(baseline, extra)


def test_teacher_aborts_on_changed_ple_shard(tmp_path, windows, monkeypatch):
    _, extra = windows
    _tiny_source(tmp_path, extra, monkeypatch)
    records = tmp_path / "extra.json"
    records.write_bytes(confirm._canonical(extra))
    path = tmp_path / "teacher.safetensors"

    def fail(source):
        raise ValueError("Tensor checksum mismatch")

    monkeypatch.setattr(confirm, "_verify_table", fail)
    with pytest.raises(ValueError, match="checksum"):
        confirm.teacher(tmp_path, records, path)
    assert not path.exists()
