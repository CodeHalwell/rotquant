"""Round trips for the optional rank-nine correction, including unmodified parent checks."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from scripts import qwen4_route_patch as patch
from scripts.optimise_qwen4_prefix import sha, write
from scripts.optimise_qwen4_small import FORMAT, RESIDUAL_FORMAT


def _fixture(tmp_path):
    parent = tmp_path / "parent"
    model = parent / "model"
    (model / "body").mkdir(parents=True)
    (model / "body/state").write_bytes(b"immutable")
    doc = {"spec": {"name": "baseline"}, "format": FORMAT}
    pin = write(
        parent / "lock.json",
        {
            "manifest_sha256": write(model / "manifest.json", doc),
            "recipe_sha256": write(parent / "recipe.json", doc),
        },
    )
    factors = tmp_path / patch.FILE
    tensors = {
        "coefficients": torch.ones(40, 256, 9, dtype=torch.float16),
        "basis": torch.ones(40, 9, 2048, dtype=torch.float16),
    }
    save_file(tensors, factors)
    spec = {
        "parent_lock": pin,
        "bytes": factors.stat().st_size,
        "sha256": sha(factors),
        "rank": 9,
        "strength": 0.5,
    }
    return parent, pin, factors, spec


class Constant:
    host_nbytes = 10
    nbytes = 25

    def __call__(self, x, ids, scores):
        return torch.ones_like(x)


def _branches():
    return [SimpleNamespace(experts=Constant(), device="cpu") for _ in range(40)]


def test_patch_attaches_to_current_routes_and_preserves_offload_accounting(tmp_path):
    parent, pin, factors, spec = _fixture(tmp_path)
    dest = tmp_path / "new"
    digest = patch.seal(parent, pin, dest, factors, spec)
    lock = patch.read(dest / "lock.json", digest)
    model = dest / "model"
    meta = patch.read(model / "manifest.json", lock["manifest_sha256"])
    assert meta["format"] == RESIDUAL_FORMAT and meta["route_residual"] == spec
    assert sha(parent / "lock.json") == pin
    assert (model / "body/state").read_bytes() == b"immutable"
    assert lock["artifact_bytes"] == sum(p.stat().st_size for p in model.rglob("*") if p.is_file())
    branches = _branches()
    patch.install(model, branches, spec)
    wrapper = branches[0].experts
    assert wrapper.host_nbytes == 10 and wrapper.nbytes == 25 + (256 + 2048) * 9 * 4
    x = torch.zeros(1, 2048)
    ids = torch.arange(8).unsqueeze(0)
    assert torch.equal(wrapper(x, ids, torch.ones(1, 8) / 8), torch.full_like(x, 5.5))
    with pytest.raises(ValueError, match="checksum"):
        patch.install(model, branches, dict(spec, sha256="0" * 64))


def test_budget_failure_and_invalid_parent_leave_no_checkpoint(tmp_path, monkeypatch):
    parent, pin, factors, spec = _fixture(tmp_path)
    dest = tmp_path / "new"
    monkeypatch.setattr(patch.validation, "LIMIT", 100)
    with pytest.raises(ValueError, match="budget"):
        patch.seal(parent, pin, dest, factors, spec)
    with pytest.raises(ValueError, match="Checksum"):
        patch.seal(parent, "0" * 64, dest, factors, spec)
    assert not dest.exists() and sha(parent / "lock.json") == pin


def test_screen_restores_branches_on_failure(tmp_path):
    _, _, factors, _ = _fixture(tmp_path)
    branches = _branches()
    original = [b.experts for b in branches]
    data = patch.load_file(factors)
    with pytest.raises(RuntimeError, match="aborted"), patch._patched(branches, data, 1.0):
        assert isinstance(branches[1].experts, patch.Corrected)
        raise RuntimeError("aborted")
    assert [b.experts for b in branches] == original
    data["basis"][1, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="factors"):
        patch._bind(branches, data, 1.0)
    assert [b.experts for b in branches] == original


def test_followup_requires_validation_improvement_before_scoring(tmp_path):
    import math

    from scripts.qwen4_route_evidence import _followup
    from scripts.qwen4_route_fit import NAMES

    parent, pin, factors, spec = _fixture(tmp_path)
    spec.update(parent="baseline")
    decision = {"trials": {"baseline": {"lock_sha256": pin, "ppl": 4.0}}, "selected": "baseline"}
    result = {
        "spec": spec,
        "lock_sha256": None,
        "layer_sse": [[2.0, 1.0]] * 40,
        "validation": [
            {"strength": 0, "ppl": 4.0},
            {"strength": 0.5, "ppl": math.e},
            {"strength": 1, "ppl": 5.0},
        ],
    }
    write(tmp_path / "missing.json", result)
    with pytest.raises(ValueError, match="selection changed"):
        _followup(tmp_path, decision, tmp_path / "missing.json")
    missing = dict(
        result,
        spec=dict(spec, strength=0),
        validation=[dict(v, ppl=4.0) for v in result["validation"]],
    )
    write(tmp_path / "no.json", missing)
    assert _followup(tmp_path, decision, tmp_path / "no.json") == NAMES
    assert decision["final"] == "baseline"
    dest = tmp_path / "corrected"
    result["lock_sha256"] = patch.seal(parent, pin, dest, factors, spec)
    write(dest / "validation.json", {"nll": torch.ones(4, 127).tolist()})
    write(tmp_path / "screen.json", result)
    assert _followup(tmp_path, decision, tmp_path / "screen.json") == (*NAMES, "corrected")
    assert decision["final"] == "corrected"
