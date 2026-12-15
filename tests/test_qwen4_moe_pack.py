"""A complete expert bank must reload independently of the calibration cache."""

from __future__ import annotations

import json
import shutil

import pytest
import torch
import torch.nn.functional as F

from scripts import pack_qwen4_moe as pack


@pytest.fixture
def branch(tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    for key, v in {"COUNT": 4, "WIDTH": 128, "INNER": 128, "TOP_K": 2}.items():
        monkeypatch.setattr(pack, key, v)
    files = pack.probe._Cache(tmp_path / "cache", False, 0)
    bank = pack.VariantBank(files.root / "bank", "tiny")
    gen = torch.Generator().manual_seed(7)

    def write(name, values):
        (files.root / name).write_bytes(values.bfloat16().view(torch.uint8).numpy().tobytes())

    write("router.bin", torch.eye(pack.COUNT, pack.WIDTH))
    write("shared.bin", 0.05 * torch.randn(3 * pack.INNER * pack.WIDTH + pack.WIDTH, generator=gen))
    for e in range(pack.COUNT):
        for role in ("gate_up", "down"):
            write(f"{e:03d}-{role}.bin", 0.05 * torch.randn(*pack._shape(role), generator=gen))
    root = tmp_path / "packed"
    digest, size = pack._save(root, files, bank, [1], "0" * 64)
    assert 0 < size < (root / pack.PAYLOAD).stat().st_size
    return root, digest, files, bank


def test_offline_all_experts_preserve_mixed_route_and_outputs(branch):
    root, digest, files, bank = branch
    # Two tokens cover every expert including the W3 defaults for unseen experts.
    x = torch.zeros(2, pack.WIDTH)
    x[:, :4] = torch.tensor([[3.0, 2.0, -1.0, -1.0], [-1.0, -1.0, 2.0, 3.0]])
    pair = x[:, :4].softmax(-1).topk(2, dim=1)
    weights = pair.values / pair.values.sum(-1, keepdim=True)
    expected = torch.zeros_like(x)
    for e in range(4):
        pos, idx = torch.where(pair.indices.T == e)
        gu, down = (
            pack._projection(files, bank, e, role, 4 if e == 1 else 3)
            for role in ("gate_up", "down")
        )
        gate, up = gu(x[idx]).chunk(2, -1)
        expected.index_add_(0, idx, down(F.silu(gate) * up) * weights[idx, pos, None])
    protected = files.weight("shared.bin", -1)
    down, gate, up = protected[:-128].view(3, 128, 128)
    shared = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
    expected += shared * F.linear(x, protected[-128:][None]).sigmoid()
    shutil.rmtree(files.root)
    model = pack.load_moe(root, digest)
    assert len(model.experts) == 4
    assert model.router.dtype == model.shared.dtype == torch.bfloat16
    assert torch.equal(model(x[None])[0], expected)
    assert all(q._fp_cache is None and not q.fallback for pair in model.experts for q in pair)
    with pytest.raises(ValueError, match="FP32"):
        model(x.half())


def test_rejects_changed_payload_and_unpinned_manifest(branch):
    root, digest, _, _ = branch
    with pytest.raises(ValueError, match="manifest checksum"):
        pack.load_moe(root, "0" * 64)
    with (root / pack.PAYLOAD).open("ab") as out:
        out.write(b"x")
    with pytest.raises(ValueError, match="payload checksum"):
        pack.load_moe(root, digest)


def test_rejects_missing_expert_and_mismatched_width(branch):
    root, _, _, _ = branch
    path = root / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["w4"] = [0]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="invalid packed projection"):
        pack.load_moe(root, pack.checkpoint._sha256(path))
    manifest["projections"].pop()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="invalid MoE layout"):
        pack.load_moe(root, pack.checkpoint._sha256(path))
