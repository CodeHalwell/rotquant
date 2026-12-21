"""Exercise the dense Colab ZIP boundary without connecting to a runtime."""

import hashlib
import json
import stat
import zipfile
from pathlib import Path

import pytest

from rotquant.colab_bundle import build_bundle, restore_bundle

RECIPES = Path(__file__).resolve().parents[1] / "recipes"


@pytest.fixture
def local(tmp_path):
    model = tmp_path / "test-model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"llama"}')
    (model / "tokenizer.json").write_text("{}")
    header = b'{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'.ljust(64)
    (model / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"1")
    (model / ".cache").mkdir()
    for name in (
        ".env",
        ".cache/state.json",
        "private.json",
        "modeling.py",
        "pytorch_model.bin",
        "training_args.bin",
        "adapter_model.safetensors",
        "token.txt",
    ):
        (model / name).write_text("private")
    data = tmp_path / "dev.jsonl"
    data.write_text(
        '{"split":"calibration","text":"calibration example","id":"a","api_key":"private"}\n'
        '{"split":"selection","text":"selection example"}\n'
        '{"split":"test","text":"secret holdout"}\n'
        '{"split":"long_test","text":"another secret holdout"}\n'
    )
    return {"model": model, "data": data, "upload_model": True}


def test_isolated_study_transfers_only_required_files(tmp_path, local):
    output = tmp_path / "one.zip"
    template = RECIPES / "local-dense.json"
    info = build_bundle(output, template, **local, holdout_data=tmp_path / "unused")
    assert info["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert info["bytes"] == output.stat().st_size and info["model"] == "./model"
    assert info["offline"] and not info["confirm"] and not info["holdout_data"]
    with zipfile.ZipFile(output) as z:
        files = set(z.namelist())
        assert info["files"] == len(files)
        assert {
            "rotquant/__main__.py",
            "rotquant/study.py",
            "rotquant/auto_repetition.py",
            "rotquant/repetition.py",
            "rotquant/eval/holdouts.py",
            "rotquant/scalar_kernel.cu",
            "rotquant/entropy.cpp",
        } <= files
        assert not any("__pycache__" in path or path.endswith(".pyc") for path in files)
        assert {p for p in files if not p.startswith("rotquant/")} == {
            "recipe.json",
            "data/development.jsonl",
            "model/config.json",
            "model/tokenizer.json",
            "model/model.safetensors",
        }
        config = json.loads(z.read("recipe.json"))
        assert config["settings"]["target_device"] == "cuda"
        assert config["data"] == "./data/development.jsonl"
        assert (config["cache_dir"], config["output_root"], config["holdout_ledger"]) == (
            "./cache",
            "./results",
            "./ledger.sqlite3",
        )
        assert "holdout_data" not in config and str(tmp_path) not in json.dumps(config)
        rows = [json.loads(line) for line in z.read("data/development.jsonl").splitlines()]
        assert rows == [
            {"split": "calibration", "text": "calibration example", "id": "a"},
            {"split": "selection", "text": "selection example"},
        ]
    assert build_bundle(tmp_path / "two.zip", template, **local)["sha256"] == info["sha256"]
    with pytest.raises(FileExistsError):
        build_bundle(output, template, **local)


def test_coding_limit_reaches_the_worker_and_invalid_limits_fail_preflight(tmp_path, local):
    recipe = tmp_path / "recipe.json"
    template = json.loads((RECIPES / "local-dense.json").read_bytes())
    template["settings"]["repetition_tokens"] = 512
    recipe.write_text(json.dumps(template))
    path = tmp_path / "coding.zip"
    build_bundle(path, recipe, **local)
    with zipfile.ZipFile(path) as archive:
        assert json.loads(archive.read("recipe.json"))["settings"]["repetition_tokens"] == 512
    template["settings"]["repetition_tokens"] = 63
    recipe.write_text(json.dumps(template))
    with pytest.raises(ValueError, match="repetition_tokens"):
        build_bundle(tmp_path / "invalid.zip", recipe, **local)


def test_plan_omits_tokenizer_weights_and_corpora(tmp_path, local):
    path = tmp_path / "plan.zip"
    (local["model"] / "model.safetensors").unlink()
    local["data"].unlink()
    info = build_bundle(path, RECIPES / "local-dense.json", plan_only=True, **local)
    with zipfile.ZipFile(path) as z:
        assert {n for n in z.namelist() if n.startswith(("model/", "data/"))} == {
            "model/config.json"
        }
        assert info["data"] is None and json.loads(z.read("recipe.json"))["plan_only"]


@pytest.mark.parametrize("plan", [False, True])
def test_volume_model_is_explicit_and_never_uploaded(tmp_path, local, plan):
    template = RECIPES / "qwen35-4b.json"
    path = tmp_path / "mounted.zip"
    opts = {"data": local["data"], "plan_only": plan}
    info = build_bundle(path, template, volume_model="demo-1.2", **opts)
    assert info["model_bytes"] == 0 and info["offline"] and not info["upload_model"]
    with zipfile.ZipFile(path) as archive:
        assert not any(name.startswith("model/") for name in archive.namelist())
        assert json.loads(archive.read("volume-model.json")) == {
            "name": "demo-1.2",
            "plan_only": plan,
        }
        spec = json.loads(archive.read("recipe.json"))
        assert spec["model"] == "./model" and spec["offline"] and "revision" not in spec
        assert ("data" in spec) == (not plan)
    other = build_bundle(tmp_path / "other.zip", template, volume_model="different", **opts)
    assert other["sha256"] != info["sha256"]


def test_volume_model_never_implicitly_reads_local_recipe_data(tmp_path, local):
    template = tmp_path / "recipe.json"
    template.write_text(
        json.dumps(
            {"format": "rotquant-recipe-v1", "model": "./test-model", "data": str(local["data"])}
        )
    )
    with pytest.raises(ValueError, match="development data"):
        build_bundle(tmp_path / "nothing.zip", template, volume_model="another")


def test_hub_overrides_resolve_online_and_preserve_only_matching_pins(tmp_path):
    pytest.importorskip("huggingface_hub")
    output = tmp_path / "hub.zip"
    result = build_bundle(output, RECIPES / "local-dense.json", model="org/remote")
    assert not result["offline"] and result["model_bytes"] == 0 and not result["data"]
    original = RECIPES / "qwen35-4b.json"
    pinned = build_bundle(tmp_path / "pinned.zip", original, plan_only=True, offline=True)
    assert pinned["offline"] and pinned["revision"] == json.loads(original.read_text())["revision"]
    new = build_bundle(tmp_path / "new.zip", original, model="org/other", plan_only=True)
    assert new["revision"] is None and new["model"] == "org/other"


def test_holdouts_need_explicit_consent_and_keep_filename_order(tmp_path, local):
    batches = tmp_path / "fresh"
    batches.mkdir()
    (batches / "b.txt").write_text("next batch\n")
    (batches / "a.jsonl").write_text('{"split":"test","text":"first batch"}\n')
    (batches / ".secret.txt").write_text("private")
    (batches / "ledger.sqlite3").write_bytes(b"not shared")
    path = tmp_path / "with-batches.zip"
    template = RECIPES / "local-dense.json"
    with pytest.raises(ValueError, match="explicit"):
        build_bundle(path, template, confirm=True, **local)
    info = build_bundle(path, template, confirm=True, holdout_data=batches, **local)
    with zipfile.ZipFile(path) as z:
        assert info["holdout_data"] == "./data/confirmation"
        assert [p for p in z.namelist() if p.startswith("data/confirmation/")] == [
            "data/confirmation/000000.jsonl",
            "data/confirmation/000001.txt",
        ]
        assert z.read("data/confirmation/000001.txt") == b"next batch\n"
    single = build_bundle(
        tmp_path / "single.zip", template, confirm=True, holdout_data=batches / "a.jsonl", **local
    )
    assert single["holdout_data"] == "./data/confirmation/000000.jsonl"


def test_model_opt_in_shard_allowlist_and_links(tmp_path, local):
    path = tmp_path / "new.zip"
    template = RECIPES / "local-dense.json"
    model = local["model"]
    with pytest.raises(ValueError, match="upload_model"):
        build_bundle(path, template, model=model)
    shard = model / "model-00001-of-00001.safetensors"
    (model / "model.safetensors").rename(shard)
    with pytest.raises(ValueError, match="safetensors"):
        build_bundle(path, template, **local)
    index = model / "model.safetensors.index.json"
    for name in ["../external.safetensors", "pytorch_model.bin", str(shard)]:
        index.write_text(json.dumps({"weight_map": {"weight": name}}))
        with pytest.raises(ValueError, match="index"):
            build_bundle(path, template, **local)
    index.write_text(json.dumps({"weight_map": {"weight": shard.name}}))
    build_bundle(path, template, **local)
    with zipfile.ZipFile(path) as z:
        assert "model/" + shard.name in z.namelist()
    shard.unlink()
    shard.symlink_to(model / "token.txt")
    with pytest.raises(ValueError, match="links"):
        build_bundle(tmp_path / "link.zip", template, **local)


def test_restore_preserves_history_and_does_not_interpret_ledger(tmp_path):
    archive = tmp_path / "results.zip"
    files = {
        "run.log": b"running",
        "result.json": b"{}",
        "status.json": b"done",
        "ledger.sqlite3": b"opaque bytes",
        "results/one/model/model.safetensors": b"weights",
        "results/one/study.json": b"{}",
        "results/one/plan/report.json": b"{}",
    }
    with zipfile.ZipFile(archive, "x") as z:
        z.writestr("results/", "")
        for name, data in files.items():
            z.writestr(name, data)
    dest = tmp_path / "restore"
    assert restore_bundle(archive, dest) == dest
    assert {name: (dest / name).read_bytes() for name in files} == files
    (dest / "run.log").write_text("kept")
    with pytest.raises(FileExistsError):
        restore_bundle(archive, dest)
    assert (dest / "run.log").read_text() == "kept"


@pytest.mark.parametrize(
    "name,mode",
    [
        ("../outside", 0),
        ("results/../../outside", 0),
        ("/absolute", 0),
        ("cache/file", 0),
        ("results/sub/../x", 0),
        (r"results/..\outside", 0),
        ("results/C:/log", 0),
        ("results/sub//file", 0),
        ("Run.log", 0),
        ("results/file", stat.S_IFLNK),
        ("results/pipe", stat.S_IFIFO),
        ("results/REPORT.json", 0),
        ("ledger.sqlite3/tmp", 0),
    ],
)
def test_bad_result_archive_leaves_no_output(tmp_path, name, mode):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "x") as z:
        z.writestr("results/report.json", "partial")
        info = zipfile.ZipInfo(name)
        info.external_attr = mode << 16
        z.writestr(info, "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        restore_bundle(archive, tmp_path / "restore")
    assert list(tmp_path.iterdir()) == [archive]
