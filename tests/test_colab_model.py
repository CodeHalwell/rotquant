"""Mounted model staging on a local fixture. No Colab runtime or GPU required."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rotquant import cli
from rotquant import colab_model as model
from rotquant import colab_worker as worker

JOB = "rq-2222222222222222"
VOLUME = "/mnt/session/project"
NAME = "Qwen.Test_1-0"
RECEIPT = Path("results/staged-model.json")


@pytest.fixture
def mounted(tmp_path, monkeypatch):
    scratch = tmp_path / "content" / JOB
    scratch.mkdir(parents=True)
    monkeypatch.chdir(scratch)
    volume = tmp_path / "drive"
    source = volume / "models" / NAME
    source.mkdir(parents=True)
    (source / "config.json").write_text('{"model_type": "llama"}')
    (source / "tokenizer.json").write_text("{}")
    (source / "special_tokens_map.json").write_text("{}")
    header = b'{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'.ljust(64)
    (source / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"1")
    for item in (".env", "private.json", "modeling.py", "pytorch_model.bin", "unused.safetensors"):
        (source / item).write_text("never stage this")
    resolve = Mock(return_value=volume / JOB)
    monkeypatch.setattr(model, "volume_path", resolve)
    job = {
        "volume": VOLUME,
        "volume_model": NAME,
        "argv": ["study", "recipe.json"],
        "weights": True,
    }
    return SimpleNamespace(source=source, job=job, resolve=resolve)


def index_shard(source):
    shard = "model-00001-of-00001.safetensors"
    (source / "model.safetensors").rename(source / shard)
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": shard}})
    )
    return shard


@pytest.mark.parametrize("plan", [True, False])
@pytest.mark.parametrize("sharded", [True, False])
def test_stage_verified_allowed_files_only(mounted, plan, sharded):
    if not plan:
        pytest.importorskip("safetensors")
    source = mounted.source
    weight = index_shard(source) if sharded else "model.safetensors"
    expected = {"config.json"}
    if sharded:
        expected.add("model.safetensors.index.json")
    if plan:
        mounted.job["argv"] = ["recipe", "recipe.json", "--plan-only"]
        (source / weight).unlink()
        (source / "tokenizer.json").unlink()
    else:
        expected.update({weight, "tokenizer.json", "special_tokens_map.json"})
    updates = []
    record = model.stage_volume_model(mounted.job, progress=lambda *args: updates.append(args))
    assert all(c.args == (VOLUME, JOB) for c in mounted.resolve.call_args_list)
    assert mounted.resolve.call_count == 2
    assert record == json.loads(RECEIPT.read_bytes())
    assert record["format"] == "rotquant-staged-model-v1"
    assert record["volume_model"] == NAME and record["plan_only"] is plan
    assert (
        {p.name for p in Path("model").iterdir()}
        == {f["name"] for f in record["files"]}
        == expected
    )
    total = sum((source / path).stat().st_size for path in expected)
    assert record["bytes"] == total and updates[0] == (0, total) and updates[-1] == (total, total)
    for entry in record["files"]:
        data = (source / entry["name"]).read_bytes()
        assert data == (Path("model") / entry["name"]).read_bytes()
        assert entry["bytes"] == len(data) and entry["sha256"] == hashlib.sha256(data).hexdigest()
    assert not (source / RECEIPT).exists()
    worker.package(mounted.job, 1)
    with zipfile.ZipFile("output.zip") as archive:
        assert archive.namelist() == [str(RECEIPT)]


@pytest.mark.parametrize(
    "name", [None, 123, "", ".", "..", "/etc", "a/b", "a\\b", ".bad", "a\n", "b" * 97]
)
def test_mounted_model_requires_single_name(mounted, name):
    with pytest.raises(ValueError, match="model folder"):
        model.stage_volume_model({**mounted.job, "volume_model": name})
    mounted.resolve.assert_not_called()


def test_mount_required_before_any_copy(mounted):
    with pytest.raises(ValueError, match="volume"):
        model.stage_volume_model({**mounted.job, "volume": None})
    mounted.resolve.side_effect = ValueError("unmounted")
    with pytest.raises(ValueError, match="unmounted"):
        model.stage_volume_model(mounted.job)
    assert not Path("model").exists()


@pytest.mark.parametrize(
    "component", ["models", "name", "tokenizer.json", "model.safetensors", "missing"]
)
def test_reject_links_including_dangling(mounted, tmp_path, component):
    source = mounted.source
    target = {"models": source.parent, "name": source}.get(component, source / component)
    elsewhere = tmp_path / "other"
    if component != "missing":
        target.rename(elsewhere)
    target.symlink_to(elsewhere)
    with pytest.raises((ValueError, OSError)):
        model.stage_volume_model(mounted.job)
    assert not Path("model").exists()


@pytest.mark.parametrize(
    "item", ["pytorch_model.bin", "../evil.safetensors", "/mnt/evil.safetensors"]
)
def test_reject_untrusted_index_entries(mounted, item):
    index_shard(mounted.source)
    (mounted.source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": item}})
    )
    with pytest.raises(ValueError, match="index"):
        model.stage_volume_model(mounted.job)
    assert not Path("model").exists()


@pytest.mark.parametrize("path", [Path("model"), Path("results"), RECEIPT])
def test_no_existing_files_or_destinations_are_overwritten(mounted, path, tmp_path):
    external = tmp_path / "existing"
    external.write_text("keep")
    path.parent.mkdir(exist_ok=True)
    path.symlink_to(external)
    with pytest.raises(FileExistsError):
        model.stage_volume_model(mounted.job)
    assert path.is_symlink() and external.read_text() == "keep"


def test_insufficient_local_space_stops_before_writing(mounted, monkeypatch):
    usage = Mock(return_value=SimpleNamespace(free=1))
    monkeypatch.setattr(shutil, "disk_usage", usage)
    with pytest.raises(OSError, match="runtime disk"):
        model.stage_volume_model(mounted.job)
    usage.assert_called_once_with(Path.cwd())
    assert not Path("model").exists() and not RECEIPT.exists()


@pytest.mark.parametrize("failure", ["mutation", "tampering", "unmounted", "fake_weights"])
def test_unverified_model_never_reaches_compute(mounted, failure):
    bad = pytest.importorskip("safetensors").SafetensorError
    if failure == "unmounted":
        mounted.resolve.side_effect = [mounted.resolve.return_value, ValueError("mount lost")]
    if failure == "fake_weights":
        (mounted.source / "model.safetensors").write_bytes(b"not safetensors")

    def interrupt(done, total):
        if done != total:
            return
        if failure == "mutation":
            (mounted.source / "config.json").write_text("changed")
        if failure == "tampering":
            Path("model/config.json").write_text("changed")

    with pytest.raises((ValueError, bad)):
        model.stage_volume_model(mounted.job, progress=interrupt)
    assert not Path("model").exists() and not RECEIPT.exists()


def test_worker_launches_cli_only_after_success(mounted, monkeypatch, capsys):
    import torch

    pytest.importorskip("safetensors")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "simulated")
    writes = []
    monkeypatch.setattr(worker, "set_status", lambda state, **kw: writes.append((state, kw)))

    def offline(args):
        assert args == mounted.job["argv"] and RECEIPT.exists()
        assert writes[-1] == ("running", {})
        return 0

    monkeypatch.setattr(cli, "main", offline)
    assert worker.study(mounted.job) == 0
    assert writes[0][0] == "preparing" and writes[0][1]["phase"] == "staging_model"
    assert writes[0][1]["staged_bytes"] == 0
    assert writes[-2][1]["staged_bytes"] == json.loads(RECEIPT.read_bytes())["bytes"]
    assert "Verified" in capsys.readouterr().err
    with pytest.raises(FileExistsError):
        worker.study(mounted.job)
