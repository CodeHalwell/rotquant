"""Exercise the streamed measurements and evidence using small CPU Qwen4 layers."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors")
pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
from safetensors.torch import load_file
from test_qwen4_batched import CONFIG8, _weights
from test_qwen4_batched import example as example  # noqa: PLC0414 - export the pytest fixture

from scripts import qwen4_source_eval as ev


def test_direct_compression_graph_has_no_third_party_checkpoint_dependency():
    # A fresh interpreter catches transitive imports regardless of what
    # other tests have already loaded in the current pytest process.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib
import sys
from pathlib import Path
for path in sorted(Path("scripts").glob("qwen4_source*.py")):
    importlib.import_module("scripts." + path.stem)
assert "scripts.qwen4_unsloth" not in sys.modules
assert "scripts.qwen4_small_compare" not in sys.modules
""",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


class Tiny:
    def __init__(self, example, *, disturb=False):
        self.model, self.docs, self.hidden = example
        self.config = CONFIG8
        self.disturb = disturb
        self.final_calls = 0

    def inputs(self, split):
        assert split == "test"
        return self.docs, self.hidden

    def load(self, index):
        state, mlp = _weights(self.model, self.docs, index)
        if self.disturb:
            mlp["gate.weight"] = -mlp["gate.weight"]
        return ev.batched.make_layer(self.config, index, state, "cpu"), mlp

    def final(self):
        self.final_calls += 1
        state = {
            k: v
            for k, v in self.model.state_dict().items()
            if k.startswith("hyper_connection_mixer.")
        }
        sign = -1 if self.disturb else 1
        return {**state, "lm_head.weight": sign * self.model.embed_tokens.weight}


@pytest.fixture
def pair(example, monkeypatch):
    monkeypatch.setattr(ev.fidelity.stock, "VOCAB", CONFIG8["vocab_size"])
    monkeypatch.setattr(ev.fidelity, "K", 8)
    monkeypatch.setattr(ev.original, "LAYERS", CONFIG8["num_hidden_layers"])
    monkeypatch.setattr(ev.metrics, "_LAYERS", CONFIG8["num_hidden_layers"])
    rows = [{"ids": doc.tolist(), "split": "selection"} for doc in example[1]]
    return rows, Tiny(example), Tiny(example, disturb=True)


@pytest.mark.parametrize("disturb", [False, True])
def test_paired_quality_routing_and_serialised_evidence(pair, tmp_path, monkeypatch, disturb):
    rows, teacher, changed = pair
    student = changed if disturb else teacher
    monkeypatch.setattr(ev, "Teacher", lambda cache, documents: teacher)
    monkeypatch.setattr(ev, "_student", lambda directory, pin, documents: student)
    model, output = tmp_path / "model", tmp_path / "scores"
    model.mkdir()
    (model / "manifest.json").write_text("{}")
    pin = ev.sha(model / "manifest.json")
    report = ev.evaluate(tmp_path / "cache", model, pin, rows, output, batch_size=2)
    assert json.loads((output / "report.json").read_bytes()) == report
    assert "confirmed_below_2_percent" not in report["quality"]
    assert teacher.final_calls == (1 if disturb else 2)
    if disturb:
        assert student.final_calls == 1
    assert report["quality"]["targets"] == 3 * 127
    assert report["routing"]["decisions"] == 3 * 128 * 8 * 4
    assert len(report["routing"]["layers"]) == 4
    assert report["quality"]["paired_bootstrap"]["unit"] == "document"
    measurements = []
    for role in ("teacher", "student"):
        path = output / f"{role}.safetensors"
        assert ev.sha(path) == report[f"{role}_scores_sha256"]
        saved = load_file(path)
        assert saved["nll"].shape == (3, 127)
        assert saved["route_ids"].shape == saved["route_scores"].shape == (4, 3 * 128, 8)
        measurements.append(saved)
    baseline, result = measurements
    path = output / "teacher.safetensors"
    with pytest.raises(ValueError, match="measurements digest"):
        ev.load_reference(path, "0" * 64, rows)
    with pytest.raises(ValueError, match="teacher input"):
        ev.load_reference(path, report["teacher_scores_sha256"], rows[::-1])
    sketch, routing = ev.load_reference(path, report["teacher_scores_sha256"], rows)
    assert torch.equal(baseline["route_ids"].long(), routing["ids"])
    assert torch.equal(baseline["route_scores"], routing["scores"])
    assert torch.equal(sketch["nll"], baseline["nll"])
    if disturb:
        assert not torch.equal(baseline["nll"], result["nll"])
        assert report["quality"]["teacher_topk_tail_kl"] > 0
        assert report["quality"]["top1_agreement"] < 1
        assert report["routing"]["top8_overlap"] < 1
        assert report["routing"]["mean_total_variation"] > 0
    else:
        assert torch.equal(baseline["nll"], result["nll"])
        assert report["quality"]["teacher_topk_tail_kl"] < 1e-6
        assert report["quality"]["ppl_change_percent"] == 0
        assert report["quality"]["top1_agreement"] == report["routing"]["top8_overlap"] == 1
        assert report["quality"]["one_sided_upper_95_percent"] == 0
    assert rows[0]["split"] == "selection"
    with pytest.raises(FileExistsError):
        ev.evaluate(tmp_path / "cache", model, pin, rows, output)


def test_single_document_reuse_and_order_check(pair):
    rows, teacher, student = pair
    for source in (teacher, student):
        source.docs, source.hidden = source.docs[:1], source.hidden[:1]
    _, _, sketch = ev.score(teacher, rows[:1])
    _, _, report = ev.score(student, rows[:1], teacher=sketch)
    assert report["documents"] == 1
    assert report["paired_bootstrap"]["delta_nll_ci95"] == [report["delta_nll"]] * 2
    with pytest.raises(ValueError, match="input|order"):
        ev.score(teacher, rows[1:2], teacher=sketch)
    with pytest.raises(ValueError, match="order"):
        ev.score(student, rows[1:2])
    with pytest.raises(ValueError, match="batch size"):
        ev.score(student, rows[:1], batch_size=0)


def test_source_pins_and_validation(pair, tmp_path):
    rows, _, _ = pair
    (tmp_path / "sources.json").write_text("{}")
    with pytest.raises(ValueError, match="source digest"):
        ev.Teacher(tmp_path, rows)
    for invalid in ([], [rows[0]] * 513, [{"ids": [0] * 127}], [{"ids": [-1] * 128}]):
        with pytest.raises(ValueError):
            ev._tokens(invalid)
    ids = ev._tokens([rows[0]] * 512)
    assert ids.shape == (512, 128)
    assert ev._records(rows)[0]["split"] == "test" and rows[0]["split"] == "selection"


def test_verify_used_shards_before_gathering_rows(tmp_path, monkeypatch):
    prep = ev.prep
    calls = []
    inventory = {
        f"{prep.PREFIX}1.{prep.TABLE}{i}.weight": {"shape": [1250028, 128], "shard": i}
        for i in range(3)
    }

    def load(root, spec, *, verify):
        assert root == tmp_path and verify is True
        calls.append(spec["shard"])
        return torch.full((3, 128), spec["shard"], dtype=torch.bfloat16)

    monkeypatch.setattr(prep, "tensor", load)
    ids = torch.tensor([2500057, 0, 2500056])
    gathered = prep._rows(tmp_path, inventory, ids, verify=True)
    assert calls == [0, 2]
    assert gathered[:, 0].tolist() == [2, 0, 2]
