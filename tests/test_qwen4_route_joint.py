"""Joint map storage, error bound and strict checkpoint format."""

import pytest
import torch

from scripts import qwen4_route_joint as joint
from scripts import qwen4_route_patch as patch


def test_seven_bit_map_budget_and_roundtrip():
    rng = torch.Generator().manual_seed(716)
    x = (torch.randn(*joint.SHAPE, generator=rng) * 0.02).half()
    x[0, 0] = 0
    payload = joint.encode(x)
    assert sum(t.nbytes for t in payload.values()) == 233472
    y = joint.decode(payload)
    assert not y[0, 0].any()
    assert y.dtype == torch.float16
    assert (x.float() - y.float()).norm() / x.float().norm() < 0.02
    payload["words"][0] = -1
    with pytest.raises(ValueError, match="Reserved"):
        joint.decode(payload)


def test_joint_format_requires_route_parent_and_seven_bit_recovery():
    meta = {"format": patch.RESIDUAL_FORMAT, "route_residual": {"rank": 9}}
    assert patch._layout(True, meta, {"bits": 7}) == ("joint", patch.JOINT_FORMAT)
    with pytest.raises(ValueError, match="Invalid"):
        patch._layout(True, meta, {"bits": 6})
    with pytest.raises(ValueError, match="already"):
        patch._layout(True, dict(meta, ple_recovery={}), {"bits": 7})


def test_joint_gate_rejects_reversal_on_validation(tmp_path):
    from scripts.qwen4_route_evidence import _joint
    from scripts.qwen4_route_fit import sha, write

    path = tmp_path / joint.screen.FILE
    path.write_bytes(b"map")
    decision = {
        "final": "corrected",
        "trials": {"corrected": {"ppl": 2.5, "lock_sha256": "parent"}},
    }
    trials = [{"method": "unchanged", "ppl": 2.5}, {"method": "heads", "ppl": 2.7}]
    data = {
        "spec": {"parent_lock": "parent", "bits": 7, "sha256": sha(path)},
        "validation": trials,
        "lock_sha256": None,
    }
    write(tmp_path / "base.json", data)
    assert _joint(tmp_path, decision, tmp_path / "base.json", ("corrected",)) == ("corrected",)
    data["lock_sha256"] = "invalid"
    write(tmp_path / "invalid.json", data)
    with pytest.raises(ValueError, match="selection"):
        _joint(tmp_path, decision, tmp_path / "invalid.json", ("corrected",))
