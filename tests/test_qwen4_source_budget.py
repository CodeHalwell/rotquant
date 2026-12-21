"""Direct BF16 planning and source-to-packed replay on offline fixtures."""

import json
import shutil
from pathlib import Path

import pytest
import torch

from scripts import qwen4_source_budget as b
from scripts import qwen4_source_ple as ple


def test_studio_skill_uses_current_pinned_projection_costs():
    root = Path(__file__).resolve().parents[1]
    estimates = json.loads((root / "app/skills/qwen4-source/plans.json").read_bytes())
    assert [row["budget_bytes"] for row in estimates] == [
        11_000_000_000,
        10_500_000_000,
        10_000_000_000,
    ]
    for row in estimates:
        assert row["revision"] == b.prep.REVISION and row["audit_sha256"] == b.prep.DIGEST
        assert row["source"]["source_bytes"] == b.full.TOTAL
        assert row["body_overrides"] == b.OVERRIDES
        assert row["ple_mode"] == "sign"
        fixed = row["fixed_bytes"]
        assert fixed["ple"] == ple.PARTS * (ple.ROWS * 17 + (ple.WIDTH + 1) * 4)
        assert fixed["framing_reserve"] == b.RESERVE
        assert fixed["tokenizer"] == b.TOKENIZER_BYTES
        n, roles = b._allocation(row["budget_bytes"] - sum(fixed.values()), row["group_size"], 0.25)
        assert roles == row["roles"] and n == row["routed_bytes"]


def test_complete_frame_budget():
    assert b.ROUTED == 32_212_254_720
    expected = 5_748_715_520
    cost, roles = b._allocation(expected, 128, 0)
    assert cost == expected
    assert [v["ternary_fraction"] for v in roles.values()] == [0.5, 0.5]
    assert b._allocation(expected - 1, 128, 0)[0] < expected
    cost, roles = b._allocation(expected, 128, 0.25)
    assert cost <= expected
    assert roles["down"]["ternary_fraction"] - roles["gate_up"]["ternary_fraction"] == 0.25
    floor = 4_540_743_680
    assert b._allocation(floor, 128, 1)[0] == floor
    with pytest.raises(ValueError, match="floor"):
        b._allocation(floor - 1, 128, 0)
    with pytest.raises(ValueError, match="priority"):
        b._allocation(expected, 128, float("nan"))
    with pytest.raises(ValueError, match="source"):
        b.plan({})


def _source(cache, i, value):
    spec = {
        "shape": list(value.shape),
        "dtype": "BF16",
        "start": 8,
        "stop": value.nbytes + 8,
        "shard": f"source{i}",
    }
    path = b.prep._file(cache, spec)
    path.write_bytes(value.view(torch.uint8).numpy().tobytes())
    return {**spec, "sha256": ple._sha256(path)}


@pytest.fixture
def example(monkeypatch, tmp_path):
    cache = tmp_path / "original"
    cache.mkdir()
    random = torch.Generator().manual_seed(78)
    monkeypatch.setattr(ple, "PARTS", 2)
    monkeypatch.setattr(ple, "ROWS", 307)
    monkeypatch.setattr(ple, "CHUNK", 127)
    state = {
        name: (torch.randn(128, 128, generator=random) * 0.1).bfloat16()
        for name in (
            *b.body.VOCAB,
            "layers.3.self_attn.indexer.index_qk_proj.weight",
            "layers.3.self_attn.q_proj.weight",
        )
    }
    monkeypatch.setattr(b.body, "COUNT", len(state))
    monkeypatch.setattr(b.body, "SOURCE_BYTES", sum(v.nbytes for v in state.values()))
    values = {(k if k == b.full.HEAD else b.full.TEXT + k): v for k, v in state.items()}
    for i in range(ple.PARTS):
        values[f"{ple.PREFIX}{i}.weight"] = (
            torch.randn(ple.ROWS, 128, generator=random) * 0.1 + i
        ).bfloat16()
    specs = {k: _source(cache, i, x) for i, (k, x) in enumerate(values.items())}
    for k, spec in specs.items():
        spec["component"] = b.audit_model._component(k)
    record = {
        "revision": b.prep.REVISION,
        "layers": 40,
        "inventory": specs,
        "config": {},
        "tokenizer": b.TOKENIZER,
        "audit_sha256": b.prep.DIGEST,
    }
    monkeypatch.setattr(b, "CONFIG", b._digest({}))
    monkeypatch.setattr(b, "RANGES", b._digest(specs))
    (cache / "sources.json").write_text(json.dumps(record))
    return cache, values


def test_cache_pins_and_body_payload(example, tmp_path):
    root, state = example
    specs = b.inventory(cache=root)
    dense = {
        name.removeprefix(b.full.TEXT): spec
        for name, spec in specs.items()
        if not name.startswith(ple.PREFIX)
    }
    estimate = b._body_bytes(dense, 4, 5)
    path = tmp_path / "body"
    with pytest.raises(ValueError, match="outside"):
        b.compress_body(root, root / "nested")
    result = b.compress_body(root, path, bits=4, vocab_bits=5, device="cpu")
    assert sum(estimate.values()) == result["tensor_bytes"] < result["artifact_bytes"]
    assert estimate["books"] == (16 + 32) * 4
    assert result["artifact_bytes"] == sum(p.stat().st_size for p in path.iterdir())
    restored = b.load_body(path, result["manifest_sha256"], device="cpu")
    index = "layers.3.self_attn.indexer.index_qk_proj.weight"
    assert torch.equal(restored[index], state[b.full.TEXT + index])
    assert set(restored) == set(dense)
    with pytest.raises(ValueError, match="manifest"):
        b.load_body(path, "0" * 64)
    source = root / "sources.json"
    record = json.loads(source.read_bytes())
    record["inventory"][b.full.HEAD]["sha256"] = "0" * 64
    source.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="inventory"):
        b.compress_body(root, tmp_path / "reject")


def test_plan_accounts_for_each_component(example, monkeypatch):
    cache, _ = example
    specs = {k: v for k, v in b.inventory(cache=cache).items() if not k.startswith(ple.PREFIX)}
    # The fixture keeps a tiny dense body but accounts for the real expert,
    # router, shared projection and PLE shapes without allocating their weights.
    for kind, shape in {
        "routed_experts": [40, 256, 3, 512, 2048],
        "ngram_embeddings": [128, 1250028, 128],
        "routers": [40, 257, 2048],
        "shared_experts": [40, 3, 512, 2048],
    }.items():
        specs[kind] = {"component": kind, "shape": shape, "dtype": "BF16"}
    monkeypatch.setattr(b, "LAYOUT", b._digest(specs))
    probe = b.plan(specs, budget=9_000_000_000, mode="sign")
    fixed = probe["fixed_bytes"]
    assert fixed["ple"] == 2_720_126_976
    assert fixed["shared_bf16"] + fixed["routers_bf16"] == 293_765_120
    assert fixed["body"] == sum(probe["body_payload_bytes"].values())
    assert fixed["tokenizer"] == 13_305_274 and fixed["framing_reserve"] > 0
    assert probe["routed_bpw"] <= probe["max_routed_bpw"]
    assert probe["projected_bytes"] == sum(fixed.values()) + probe["routed_bytes"]
    assert probe["slack_bytes"] == probe["budget_bytes"] - probe["projected_bytes"] >= 0
    assert probe["quality_passed"] is None and probe["artifact_bytes"] is None
    tc = b.plan(specs, budget=9_000_000_000, mode="trellis10")
    assert tc["fixed_bytes"]["ple"] - fixed["ple"] == 128 * (2048 - 1) * 4
    refined = b.plan(specs, budget=9_000_000_000, mode="trellis10_refined")
    assert refined == {**tc, "ple_mode": "trellis10_refined"}
    with pytest.raises(ValueError, match="PLE mode"):
        b.plan(specs, budget=9_000_000_000, mode="trellis6_refined")
    specs["routed_experts"]["shape"] = [40, 255, 3, 512, 2048]
    with pytest.raises(ValueError, match="changed"):
        b.plan(specs)


@pytest.mark.parametrize(
    "mode", ["sign"] + (["trellis4", "trellis10_refined"] if shutil.which("c++") else [])
)
def test_verified_ple_from_bf16(example, mode, tmp_path):
    cache, values = example
    output = tmp_path / "table"
    source_sha = {p: ple._sha256(p) for p in cache.iterdir()}
    receipt = ple.compress(cache, output, mode=mode, device="cpu", workers=1)
    assert {p: ple._sha256(p) for p in cache.iterdir()} == source_sha
    assert receipt["artifact_bytes"] == sum(p.stat().st_size for p in output.iterdir())
    digest = receipt["manifest_sha256"]
    table = ple.load_table(output, digest)
    assert receipt["mode"] == table.mode == mode
    x = torch.cat([values[f"{ple.PREFIX}{i}.weight"] for i in range(ple.PARTS)]).float()
    ids = torch.arange(len(x))
    y = table(ids)
    assert y.shape == x.shape and y.dtype == torch.float32
    assert (x - y).square().mean() < 0.01
    if mode == "sign":
        for src, out in zip(x.chunk(2), y.chunk(2), strict=True):
            bias = src[::153].double().mean(0).float()
            mags = (src - bias).abs().mean(1, keepdim=True)
            step = mags.max() / 255
            levels = (mags / step).round().clamp(0, 255) * step
            expected = torch.where(src >= bias, levels, -levels) + bias
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
    mixed = torch.tensor([[400, 307, 1], [306, 1, 0]], dtype=torch.int32)
    assert torch.equal(table(mixed), y[mixed])
    assert not table(torch.tensor([-1, len(x)])).any()
    assert table(ids[:0]).shape == (0, 128)
    assert table(ids[0]).shape == (128,)
    with pytest.raises(ValueError, match="integer"):
        table(ids.float())
    with pytest.raises(FileExistsError):
        ple.compress(cache, output)
    with pytest.raises(ValueError, match="manifest"):
        ple.load_table(output, "0" * 64)
    with (output / "000.safetensors").open("r+b") as f:
        f.seek(-1, 2)
        last = f.read(1)[0]
        f.seek(-1, 2)
        f.write(bytes([last ^ 1]))
    with pytest.raises(ValueError, match="shard"):
        ple.load_table(output, digest)


def test_ple_rejects_changed_original_and_never_writes_inside_cache(example, tmp_path):
    cache, _ = example
    with pytest.raises(ValueError, match="outside"):
        ple.compress(cache, cache / "nested")
    spec = b.inventory(cache=cache)[f"{ple.PREFIX}0.weight"]
    path = b.prep._file(cache, spec)
    path.write_bytes(bytes(path.stat().st_size))
    output = tmp_path / "corrupt"
    with pytest.raises(ValueError, match="checksum"):
        ple.compress(cache, output)
    assert not output.exists()
