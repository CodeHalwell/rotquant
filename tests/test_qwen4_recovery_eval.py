"""Final quality comparisons must use the selected deployment and the same targets."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts import qwen4_recovery_eval as ev
from scripts import qwen4_recovery_teacher as teacher


@pytest.fixture()
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(ev.data, "DOCUMENTS", {"dev": 2, "final": 3})
    monkeypatch.setattr(ev.data, "WIDTH", 4)
    ids = torch.arange(12).reshape(3, 4)
    monkeypatch.setattr(ev, "_inputs", lambda root, split: ids[: ev.data.DOCUMENTS[split]])
    details = {
        "kind": "hybrid",
        "role": "candidate",
        "artifact_bytes": ev.LIMIT,
        "manifest_sha256": "1" * 64,
        "body_sha256": "2" * 64,
        "bridge_sha256": "3" * 64,
        "tokenizer_sha256": ev.stock.TOKENIZER,
        "token_map_sha256": ev.stock.VOCAB_MAP,
        "threads": 8,
        "gpu_layers": 99,
        "metal_graph": False,
        "libraries": {name: "4" * 64 for name in ev.LIBRARIES},
    }
    dev, original, candidate = (tmp_path / name for name in ("dev", "original", "candidate"))
    for path in (dev, original, candidate):
        path.mkdir()
    nll = torch.ones(3, 3)
    receipt = teacher.save_scores(
        dev, "dev", ids[:2], nll[:2], dict(details, selection_sha256=None)
    )
    lock = tmp_path / "selection.json"
    pin = ev.lock(tmp_path, dev, receipt, lock)
    a = teacher.save_scores(
        original, "final", ids, nll, {"role": "original", "source_sha256": ev.ref.speed.SOURCE}
    )
    b = teacher.save_scores(
        candidate, "final", ids, nll + 0.019, dict(details, selection_sha256=pin)
    )
    return SimpleNamespace(
        original=original,
        candidate=candidate,
        selection=lock,
        original_sha256=a,
        candidate_sha256=b,
        selection_sha256=pin,
        split="final",
        records=tmp_path,
        output=tmp_path / "out.json",
    )


def rewrite(run, fields, role="candidate"):
    path = getattr(run, role) / "manifest.json"
    record = json.loads(path.read_bytes())
    path.write_text(json.dumps({**record, **fields}))
    setattr(run, role + "_sha256", ev.sha(path))


def test_streamed_comparison_retains_native_lock(run, monkeypatch):
    from scripts import qwen4_recovery_blind as blind

    monkeypatch.setattr(blind, "_runtime", lambda _: ev)
    lock = json.loads(run.selection.read_bytes())
    lock["identity"]["artifact_bytes"] = lock["limit_bytes"] = 12_000_000_000
    run.selection.write_text(json.dumps(lock))
    run.selection_sha256 = ev.sha(run.selection)
    runtime = {"source_sha256": ev.ref.speed.SOURCE, "torch": "2.14", "device": "Tesla T4"}
    rewrite(
        run,
        dict(**runtime, arithmetic="BF16 source, FP32 streamed forward and cross entropy"),
        "original",
    )
    rewrite(
        run,
        dict(
            **runtime,
            arithmetic="GGUF weights decoded to FP32, streamed Torch teacher forward",
            kind="hybrid-teacher",
            artifact_bytes=lock["limit_bytes"],
            ggml_sha256="d" * 64,
            native_selection_sha256=run.selection_sha256,
            native_development_receipt=lock["development_receipt"],
        ),
    )
    with pytest.raises(ValueError, match="identity"):
        ev.compare(run)
    assert blind.compare_replay(**vars(run)) == ev.sha(run.output)
    with pytest.raises(FileExistsError):
        blind.compare_replay(**vars(run))
    run.output = run.output.with_name("rejected.json")
    for key, value in (
        ("device", "another GPU"),
        ("native_development_receipt", "b" * 64),
        ("body_sha256", "c" * 64),
    ):
        old = json.loads((run.candidate / "manifest.json").read_bytes())[key]
        rewrite(run, {key: value})
        with pytest.raises(ValueError):
            blind.compare_replay(**vars(run))
        rewrite(run, {key: old})
    assert not run.output.exists()


def test_quality_and_immutable_receipts(run):
    assert ev.compare(run) == ev.sha(run.output)
    q = json.loads(run.output.read_bytes())["quality"]
    assert q["point_below_2_percent"] and q["upper_95_below_2_percent"]
    assert (q["documents"], q["targets"]) == (3, 9)
    with pytest.raises(FileExistsError):
        ev.compare(run)
    path = run.records / "dev"
    with pytest.raises(FileExistsError):
        ev.lock(run.records, path, ev.sha(path / "manifest.json"), run.selection)


@pytest.mark.parametrize(
    "fields",
    [
        {"manifest_sha256": "8" * 64},
        {"libraries": {}},
        {"metal_graph": True},
        {"body_sha256": "6" * 64},
        {"threads": 1},
        {"artifact_bytes": ev.LIMIT + 1},
        {"targets": 8},
        {"token_map_sha256": "f" * 64},
        {"selection_sha256": None},
    ],
)
def test_changed_model_or_runtime_is_ineligible(run, fields):
    rewrite(run, fields)
    with pytest.raises(ValueError):
        ev.compare(run)
    assert not run.output.exists()


@pytest.mark.parametrize("change", ["missing", "tamper", "empty", "limit"])
def test_cannot_weaken_selection(run, change):
    if change == "missing":
        run.selection = None
    elif change == "tamper":
        run.selection.write_text("{}")
    else:
        data = json.loads(run.selection.read_bytes())
        if change == "empty":
            data["identity"] = {}
        else:
            data["strict_limit_percent"] = 5
        run.selection.write_text(json.dumps(data))
        run.selection_sha256 = ev.sha(run.selection)
    with pytest.raises(ValueError):
        ev.compare(run)


@pytest.mark.parametrize("change", ["id", "dtype", "nll", "shape", "original"])
def test_even_rehashed_teacher_must_match(run, change):
    path = run.original / "scores.safetensors"
    data = load_file(path)
    if change == "id":
        data["input_ids"] = data["input_ids"].flip(0)
    if change == "dtype":
        data["nll"] = data["nll"].half()
    if change == "nll":
        data["nll"] = data["nll"] * float("nan")
    if change == "shape":
        data["nll"] = data["nll"][:, :2].contiguous()
    temp = path.with_suffix(".new")
    save_file(data, temp)
    temp.replace(path)
    fields = {"scores_sha256": ev.sha(path)}
    if change == "original":
        fields["source_sha256"] = "0" * 64
    rewrite(run, fields, "original")
    with pytest.raises(ValueError):
        ev.compare(run)


def test_lock_enforces_tighter_byte_limit(run):
    dev = run.records / "dev"
    path = dev / "manifest.json"
    target = 10_000_000_000
    out = run.records / "tighter.json"
    for limit in [target, ev.LIMIT + 1]:
        with pytest.raises(ValueError, match="budget"):
            ev.lock(run.records, dev, ev.sha(path), out, limit)
    info = json.loads(path.read_bytes())
    info["artifact_bytes"] = target
    path.write_text(json.dumps(info))
    pin = ev.lock(run.records, dev, ev.sha(path), out, target)
    selection = json.loads(out.read_bytes())
    assert selection["limit_bytes"] == target
    assert ev._decision("final", out, pin, selection["identity"]) == pin
    selection["limit_bytes"] -= 1
    out.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="selection"):
        ev._decision("final", out, ev.sha(out), selection["identity"])
