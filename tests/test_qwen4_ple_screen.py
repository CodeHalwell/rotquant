"""Checkpoint and runtime checks for table-only recovery."""

from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from scripts import qwen4_ple_screen as screen
from scripts.optimise_qwen4_prefix import sha, write
from scripts.optimise_qwen4_small import PLE_FORMAT


class Table(nn.Module):
    num_embeddings = 160003584
    embedding_dim = 128
    weight = torch.empty(0)
    counters: ClassVar = {"calls": 2}
    nbytes = 100
    host_nbytes = 4096

    def forward(self, ids):
        return torch.ones(*ids.shape, 128)


def _data():
    return {
        "ids": torch.tensor([9]),
        "weights": torch.full((1, 128), 3.0, dtype=torch.bfloat16),
        "matrices": torch.eye(128, dtype=torch.float16).expand(16, -1, -1).contiguous(),
    }


def test_table_recovery_restores_exact_rows_after_the_map(tmp_path):
    path = tmp_path / screen.FILE
    save_file(_data(), path)
    info = {"bytes": path.stat().st_size, "sha256": sha(path), "method": "hybrid"}
    layer = screen.install(tmp_path, Table(), info)
    values = layer(torch.tensor([[9, 6, 9]]))
    assert values[0, :, 0].tolist() == [3.0, 2.0, 3.0]
    assert layer.counters == Table.counters
    assert layer.nbytes == Table.nbytes + 16 * 128 * 128 * 4 + 8 + 256
    with pytest.raises(ValueError, match="Wrong"):
        screen.install(tmp_path, Table(), dict(info, sha256="0" * 64))
    with pytest.raises(ValueError, match="unordered"):
        screen.RecoveredTable(Table(), dict(_data(), ids=torch.tensor([-1])), "hybrid")


def test_trial_failure_restores_original_lookup(monkeypatch):
    embedding = SimpleNamespace(lookup=Table())
    module = SimpleNamespace(
        ple=SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=embedding))
    )
    model = SimpleNamespace(text=SimpleNamespace(layers=[None, module]))
    original = embedding.lookup
    losses = torch.ones(4, 127)

    def evaluate(*args):
        if embedding.lookup is not original:
            raise RuntimeError("failed trial")
        return {"nll": losses}, None

    monkeypatch.setattr(screen, "_score", evaluate)
    with pytest.raises(RuntimeError, match="failed trial"):
        screen._validate(model, [], [], {"hybrid": _data()}, {"nll": losses.tolist()})
    assert embedding.lookup is original


def test_ple_file_is_counted_and_pinned_in_a_new_format(tmp_path):
    parent = tmp_path / "parent"
    model = parent / "model"
    model.mkdir(parents=True)
    info = {"spec": {"name": "routed"}}
    pin = write(
        parent / "lock.json",
        {
            "manifest_sha256": write(model / "manifest.json", info),
            "recipe_sha256": write(parent / "recipe.json", info),
        },
    )
    path = tmp_path / screen.FILE
    save_file(_data(), path)
    spec = {
        "bytes": path.stat().st_size,
        "sha256": sha(path),
        "method": "hybrid",
        "parent_lock": pin,
    }
    out = tmp_path / "corrected"
    digest = screen.seal(parent, pin, out, path, spec, ple=True)
    lock = screen.read(out / "lock.json", digest)
    meta = screen.read(out / "model/manifest.json", lock["manifest_sha256"])
    assert meta["format"] == PLE_FORMAT and meta["ple_recovery"] == spec
    assert lock["artifact_bytes"] == spec["bytes"] + (out / "model/manifest.json").stat().st_size
    assert sha(out / "model" / screen.FILE) == spec["sha256"] and sha(parent / "lock.json") == pin


def test_offline_receipt_rejects_weaker_followup(tmp_path):
    from scripts.qwen4_route_evidence import _ple_followup

    decision = {
        "selected": "routed",
        "final": "corrected",
        "trials": {
            "routed": {"lock_sha256": "r", "ppl": 7.0},
            "corrected": {"ppl": 6.0},
        },
    }
    doc = {
        "validation": [
            {"method": k, "ppl": 6.5 if k == "heads" else 7.0} for k in ("unchanged", *screen.GRID)
        ],
        "spec": {"parent": "routed", "parent_lock": "r", "method": "heads"},
        "incumbent_ppl": 6.0,
        "lock_sha256": None,
    }
    write(tmp_path / "screen.json", doc)
    assert _ple_followup(tmp_path, decision, tmp_path / "screen.json", ("corrected",)) == (
        "corrected",
    )
    assert decision["final"] == "corrected"
    doc["lock_sha256"] = "unexpected"
    write(tmp_path / "invalid.json", doc)
    with pytest.raises(ValueError, match="selection mismatch"):
        _ple_followup(tmp_path, decision, tmp_path / "invalid.json", ("corrected",))
