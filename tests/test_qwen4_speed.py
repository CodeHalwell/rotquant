"""Guard matched placement, speed dispatch accounting and pinned source loading."""

import hashlib
from types import SimpleNamespace

import pytest
import torch

from scripts import qwen4_speed as speed


def test_resident_prefix_respects_reserve_and_explicit_limit():
    assert speed._capacity([30, 20], 2_600_000_049, None) == 1
    assert speed._capacity([30, 20], 2_600_000_050, None) == 2
    assert speed._capacity([30, 20], 0, None) == 0
    assert speed._capacity([30, 20], 0, 0) == 0
    for count in (-1, True, 3):
        with pytest.raises(ValueError, match="resident"):
            speed._capacity([30, 20], 100, count)


def test_packed_casts_around_the_branch():
    def branch(x):
        assert x.dtype == torch.float32
        return x + 1

    x = torch.zeros(1, 1, 2048, dtype=torch.float16)
    y = speed._PackedAdapter(branch)(x)
    assert y.dtype == x.dtype and torch.equal(y, x + 1)


def test_select_original_and_verify_weights(tmp_path):
    inventory = {}
    prefix = speed.prep.PREFIX
    for i, name in enumerate(
        (
            f"{speed.TEXT}embed_tokens.weight",
            "lm_head.weight",
            f"{prefix}0.mlp.gate.weight",
            f"{prefix}1.mlp.gate.weight",
            f"{prefix}1.{speed.prep.TABLE}0.weight",
        )
    ):
        raw = bytes([i, 0])
        spec = {
            "shard": str(i),
            "start": 0,
            "stop": 2,
            "shape": [1],
            "dtype": "BF16",
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        speed.prep._file(tmp_path, spec).write_bytes(raw)
        inventory[name] = spec
    source = SimpleNamespace(root=tmp_path, metadata={"inventory": inventory})
    assert set(dict(speed._tensors(source, False))) == {"embed_tokens.weight", "lm_head.weight"}
    for fresh in [False, True]:
        layer = dict(speed._tensors(source, fresh, 1))
        assert list(layer) == ["gate.weight"]
        assert layer["gate.weight"].view(torch.int16).item() == 3
    path = speed.prep._file(tmp_path, inventory[f"{prefix}1.mlp.gate.weight"])
    path.write_bytes(b"xx")
    with pytest.raises(ValueError, match="checksum"):
        list(speed._tensors(source, False, 1))
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="length"):
        list(speed._tensors(source, True, 1))


def test_dispatch_counters_and_reproducibility(monkeypatch):
    timing = {
        "identical_tokens": True,
        "warmup_requests": 1,
        "rounds": [{}, {}, {}],
        "updates": 32,
        "median_decode_tokens_per_second": 10,
    }
    monkeypatch.setattr(speed.metrics, "_timing", lambda *_: timing)
    rec = {"fused": 3840, "fallback": 0}
    graph = {"installed": 2, "captures": 2, "replays": 256, "fallbacks": 0}
    receipt = speed._measure(None, None, rec, graph)
    graph["replays"] += 1
    assert receipt["graphs"]["replays"] == 256
    with pytest.raises(RuntimeError, match="graph dispatch"):
        speed._measure(None, None, rec, graph)
    rec["fallback"] = 1
    with pytest.raises(RuntimeError, match="recurrence"):
        speed._measure(None, None, rec, None)
    timing["identical_tokens"] = False
    with pytest.raises(RuntimeError, match="Greedy"):
        speed._measure(None, None, None, None)


def test_cannot_overwrite_or_mislabel_a_run(tmp_path):
    args = SimpleNamespace(
        output=tmp_path / "result.json",
        profile=None,
        cache=None,
        dtype="fp16",
        head=None,
        prepared=False,
        replay=False,
    )
    speed._validate(args)
    args.head = "w6"
    with pytest.raises(ValueError, match="head"):
        speed._validate(args)
    args.head = None
    args.replay = True
    with pytest.raises(ValueError, match="resident"):
        speed._validate(args)
    args.replay = False
    args.output.write_text("previous")
    with pytest.raises(FileExistsError):
        speed._validate(args)
    assert args.output.read_text() == "previous"
