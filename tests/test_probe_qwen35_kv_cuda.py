"""Offline checks for the CUDA stress protocol. No model or accelerator needed."""

import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5")
pytest.importorskip("safetensors")

from scripts import probe_qwen35_kv_cuda as probe


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    config = source / "config.json"
    config.write_text(json.dumps({"text_config": {}}))
    teacher = source / "model.safetensors"
    teacher.write_bytes(b"pinned")
    cases = tmp_path / "diagnostics.json"
    cases.write_text(json.dumps({"cases": [{"prompt_ids": [n, n + 1]} for n in range(8)]}))
    for name, path in (("CONFIG_HASH", config), ("CASE_HASH", cases), ("SOURCE_HASH", teacher)):
        monkeypatch.setattr(probe, name, probe.digest(path))
    return source, cases, tmp_path / "output"


@pytest.mark.parametrize("filename", ["config.json", "diagnostics.json", "model.safetensors"])
def test_check_all_inputs_before_cuda_or_output(frozen, filename, monkeypatch):
    source, cases, output = frozen
    path = cases if filename == cases.name else source / filename
    path.write_bytes(b"changed")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected device check"))
    with pytest.raises(ValueError, match=filename):
        probe.replay(source, cases, output)
    assert not output.exists()


def test_no_fallback_and_fresh_directory_only(frozen, monkeypatch):
    source, cases, output = frozen
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        probe.replay(source, cases, output)
    assert not output.exists()
    output.mkdir()
    (output / "kv-4096.json").write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        probe.replay(source, cases, output)
    assert (output / "kv-4096.json").read_bytes() == b"previous"


def test_cli_preserves_prompt_order_and_exact_probe_boundary(frozen, monkeypatch):
    source, cases, output = frozen
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "offline")
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(probe, "Qwen3_5TextConfig", SimpleNamespace)
    calls = []

    def prefix(weights, cfg, ids):
        assert weights == source / "model.safetensors"
        assert cfg._attn_implementation == "sdpa" and not torch.is_grad_enabled()
        assert ids.shape == (1, 32772)
        assert ids[0, :16].tolist() == [n for j in range(8) for n in (j, j + 1)]
        assert torch.equal(ids[:, 16:], ids[:, :-16])
        return SimpleNamespace(self_attn=SimpleNamespace(o_proj=lambda x: x + 1)), None, ids

    def project(layer, rotary, hidden, tail):
        assert tail == probe.PROBES + 4
        q = torch.arange(tail).view(1, 1, tail, 1)
        return q, hidden, hidden, q[:, 0]

    def benchmark(inputs, device, repeats):
        (query, keys, values, pilot), meta, gate = inputs
        assert device == torch.device("cuda") and repeats == 2
        assert meta["teacher"] == probe.SOURCE_HASH and meta["diagnostics"] == probe.CASE_HASH
        assert meta["period"] == 16 and meta["layer_index"] == 3
        assert keys is values
        assert pilot.flatten().tolist() == list(range(probe.PROBES))
        assert query.flatten().tolist() == list(range(probe.PROBES, probe.PROBES + 4))
        assert torch.equal(gate(torch.ones_like(query[:, 0])), query[:, 0] + 1)
        calls.append(keys.shape[1])
        return {"source": meta, "results": {}}

    monkeypatch.setattr(probe, "_prefix", prefix)
    monkeypatch.setattr(probe, "_project", project)
    monkeypatch.setattr(probe, "benchmark", benchmark)
    probe.main(["--source", str(source), "--diagnostics", str(cases), "--output", str(output)])
    assert calls == [4100, 32772]
    assert sorted(p.name for p in output.iterdir()) == ["kv-32768.json", "kv-4096.json"]
    for path in output.iterdir():
        assert json.loads(path.read_text())["source"]["device"] == "offline"
