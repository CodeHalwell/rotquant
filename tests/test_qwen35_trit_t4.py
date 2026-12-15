"""Offline checks for the upload bundle, FP16 staging and fresh measurement gates."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import sys
import zipfile

import pytest

nbformat = pytest.importorskip("nbformat")
torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")

from scripts import build_qwen35_trit_t4_notebook as notebook
from scripts import prepare_qwen35_trit_t4 as prep


def _source_zip(path, *, corrupt=False, seed=0, probes=False, extra=()):
    payload = {name: b"synthetic input" for name in notebook.REQUIRED}
    payload.update({name: b"synthetic input" for name in extra})
    if probes:
        payload["scripts/probe_qwen35_kv_cuda.py"] = b"pass"
        payload["scripts/probe_qwen38_stream_cuda.py"] = b"pass"
    payload["rotquant/trit_kernel.cu"] = b"x" * 6500
    manifest = {
        "protocol": "rotquant-source-bundle-v1",
        "study": "trit-t4",
        "seed": seed,
        "files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()},
    }
    if corrupt:
        payload["inputs/t4-diagnostics.json"] = b"altered"
    with zipfile.ZipFile(path, "x") as archive:
        for name, data in payload.items():
            archive.writestr(name, data)
        archive.writestr("SOURCE_BUNDLE.json", json.dumps(manifest))
    return path


def test_inference_notebook_requires_both_kernels_and_fresh_receipts(tmp_path):
    from scripts.build_packed_inference_notebook import INFERENCE_FILES, build_inference

    with pytest.raises(ValueError, match="incomplete inference bundle"):
        build_inference(_source_zip(tmp_path / "old.zip"))
    book = build_inference(_source_zip(tmp_path / "fresh.zip", extra=INFERENCE_FILES))
    assert book.metadata.colab.gpuType == "T4"
    assert "ternary_research_v2/inference-t4" in book.cells[2].source
    assert "uuid.uuid4()" in book.cells[5].source
    execution = book.cells[-1].source
    assert "if teacher_ok and kv_ok and scalar_ok:" in execution
    assert "if teacher_ok and kv_ok:" in execution
    assert "files.download(str(target))" in execution
    assert 'with (RUN_DIR/"result.json").open("x")' in execution
    assert 'if not receipt["passed"]:' in execution


def test_standalone_embeds_exact_source_with_bounded_execution_and_download(tmp_path, monkeypatch):
    bundle = _source_zip(tmp_path / "standalone.zip")
    output = tmp_path / "seed0.ipynb"
    args = ["builder", "--standalone", "--bundle", str(bundle), "--notebook", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    notebook.main()
    result = nbformat.read(output, as_version=4)
    nbformat.validate(result)
    assert result.metadata.colab.gpuType == "T4"
    source = "\n".join(c.source for c in result.cells if c.cell_type == "code")
    assert all(term not in source for term in ("files.upload", "drive.mount", "/content/drive/"))
    assert 'TEACHER_MODE = "hub"' in source
    assert 'RESULT_BASE = Path("/content/rotquant/ternary_research_v2/trit-t4")' in source
    assert "DEADLINE = time.monotonic() + 1680" in source
    assert "timeout_seconds=remaining(timeout_seconds)" in source
    assert "files.download(archive_path)" in source
    assert (
        source.index("check_native(tests,")
        < source.index('result.read("complete.json")')
        < source.index("files.download")
    )
    setup = result.cells[5].source
    decode = next(
        node
        for node in ast.walk(ast.parse(setup))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "base64.b64decode"
    )
    assert base64.b64decode(ast.literal_eval(decode.args[0]), validate=True) == bundle.read_bytes()
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() in setup
    assert "verify_source_bundle(REPO_DIR) == SOURCE_ID" in source
    with pytest.raises(FileExistsError):
        notebook.main()
    assert nbformat.read(output, as_version=4) == result


@pytest.mark.parametrize("corrupt,seed", [(True, 0), (False, 1)])
def test_standalone_rejects_changed_source_or_other_study(tmp_path, corrupt, seed):
    archive = _source_zip(tmp_path / "bad.zip", corrupt=corrupt, seed=seed)
    with pytest.raises(ValueError, match="checksum mismatch|seed-0 T4 source"):
        notebook.build_notebook(standalone=archive)


def test_standalone_probes_are_explicit_and_use_fresh_run_dir(tmp_path):
    with pytest.raises(ValueError, match="require --standalone"):
        notebook.build_notebook(probes=True)
    old = _source_zip(tmp_path / "incomplete.zip")
    with pytest.raises(ValueError, match="lacks"):
        notebook.build_notebook(standalone=old, probes=True)
    bundle = _source_zip(tmp_path / "probes.zip", probes=True)
    run = notebook.build_notebook(standalone=bundle, probes=True).cells[-1].source
    assert "8_000_000_000, 6_800_000_000, 6_000_000_000" in run
    assert 'RUN_DIR / "kv"' in run and 'RUN_DIR / f"qwen38-block0-' in run
    assert run.index("scripts.probe_qwen38_stream_cuda") < run.index("scripts.probe_qwen35_kv_cuda")
    assert run.index("scripts.probe_qwen35_kv_cuda") < run.index("files.download")


def test_pristine_generated_notebook_and_replay_before_timing():
    expected = notebook.build_notebook()
    actual = nbformat.read(notebook.OUTPUT, as_version=4)
    assert actual == expected
    assert all(
        not cell.outputs and cell.execution_count is None
        for cell in actual.cells
        if cell.cell_type == "code"
    )
    source = "\n".join(c.source for c in actual.cells)
    assert "PYTHONPATH" in source and "trit_kernel.cu" in source
    assert "SEEDS = [0]" in source and '"parity"' in source
    assert "uuid.uuid4().hex" in source and "exist_ok=False" in source
    assert "uv" in source and "--excludes" in source and "--expected-torch-file" in source
    assert "git clone" not in source and "runtime.unassign" not in source
    run = actual.cells[-1].source
    steps = [
        "scripts.prepare_qwen35_trit_t4",
        "scripts.replay_qwen35_fp16",
        "check_replay(",
        "pytest",
        "require_tests(",
        "scripts.benchmark_trit_cuda",
        "check_native(",
        "complete.json",
    ]
    assert [run.index(step) for step in steps] == sorted(run.index(step) for step in steps)
    assert repr(notebook.DEFAULT_TEACHER) in actual.cells[2].source
    assert 'TEACHER_MODE = "auto"' in actual.cells[2].source
    for cell in actual.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")


def test_sharded_teacher_rebuilt_byte_exact_and_partial_input_rejected(tmp_path):
    shards = [tmp_path / "a.safetensors", tmp_path / "b.safetensors"]
    items = {"mid": torch.tensor([1, -3, 5]), "large": torch.randn(42, 33)}
    items = {key: value.bfloat16() for key, value in items.items()}
    safetensors.save_file({"mid": items["mid"], "mtp.skip": torch.ones(4)}, shards[0])
    safetensors.save_file({"large": items["large"]}, shards[1])
    expected = tmp_path / "original.safetensors"
    safetensors.save_file(
        {key: v.half() for key, v in items.items()}, expected, metadata={"format": "pt"}
    )
    raw = expected.read_bytes()
    header = raw[8 : 8 + int.from_bytes(raw[:8], "little")]
    rebuilt = tmp_path / "rebuilt.safetensors"
    prep.reconstruct(rebuilt, header, shards)
    assert rebuilt.read_bytes() == expected.read_bytes()
    with pytest.raises(FileExistsError):
        prep.reconstruct(rebuilt, header, shards)
    with pytest.raises(ValueError, match="incomplete"):
        prep.reconstruct(tmp_path / "missing", header, shards[:1])


def test_bundle_excludes_weights_validates_inputs_and_preserves_prior_files(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from scripts import replay_qwen35_fp16 as replay

    root = tmp_path / "inputs"
    original = root / "original"
    original.mkdir(parents=True)
    config, cases = b'{"config":{}}', b'{"cases":[]}'
    (original / "config.json").write_bytes(config)
    (root / "t4-diagnostics.json").write_bytes(cases)
    monkeypatch.setattr(replay, "CASE_HASH", hashlib.sha256(cases).hexdigest())
    monkeypatch.setattr(replay, "CONFIG_HASH", hashlib.sha256(config).hexdigest())
    weights = original / "model.safetensors"
    header = b'{"__metadata__":{"format":"pt"}}'
    weights.write_bytes(len(header).to_bytes(8, "little") + header + b"unshared_weights")
    monkeypatch.setattr(prep, "HEADER_HASH", hashlib.sha256(header).hexdigest())
    monkeypatch.setattr(prep, "HEADER_BYTES", len(header))
    monkeypatch.setattr(prep, "SOURCE_BYTES", weights.stat().st_size)
    monkeypatch.setattr(replay, "SOURCE_HASH", prep.digest(weights))
    output = tmp_path / "trial.zip"
    info = notebook.build_bundle(root, output)
    checkout, identity = notebook.w4.unpack_source_bundle(output, tmp_path / "verify")
    assert identity == info["source_id"]
    assert all((checkout / name).is_file() for name in notebook.REQUIRED)
    assert not list(checkout.rglob("*.safetensors"))
    assert (checkout / "inputs/teacher-header.json").read_bytes() == header
    target = tmp_path / "teacher"
    assert prep.prepare(checkout / "inputs", weights, target, "drive") == "drive"
    assert prep.prepare(checkout / "inputs", weights, target, "auto") == "verified-local-copy"
    (target / "model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="teacher hash"):
        prep.prepare(checkout / "inputs", weights, target, "auto")
    with pytest.raises(FileExistsError):
        notebook.build_bundle(root, output)
    assert prep.digest(output) == info["sha256"]
    (root / "t4-diagnostics.json").write_bytes(b"mismatch")
    with pytest.raises(ValueError, match="frozen T4 input"):
        notebook.build_bundle(root, tmp_path / "other.zip")


def test_stale_cpu_report_and_skipped_cuda_are_rejected(tmp_path):
    binding = {"device": "mps"}
    summary = {
        "binding": binding,
        "failures": 0,
        "passed": True,
        "decisions": 112,
        "post_continuation_outside_threshold": 1,
    }
    history = {"hf_checks": [{"rows": [{"passed": True}] * 7}] * 2}
    refs = {"binding": binding, "passed": True, "cases": [{"histories": {"teacher": history}}] * 8}
    with pytest.raises(ValueError, match="CUDA FP16"):
        notebook.check_replay(summary, refs)
    binding["device"] = "cuda"
    assert notebook.check_replay(summary, refs)["diagnostic_transition_mismatches"] == 1
    summary["decisions"] = 0
    with pytest.raises(ValueError, match="decisions"):
        notebook.check_replay(summary, refs)
    xml = tmp_path / "tests.xml"
    cases = "".join(f'<testcase name="case-{i}"/>' for i in range(8))
    xml.write_text("<testsuite>" + cases + "</testsuite>")
    report = {
        "kernel_sha256": "hash",
        "capability": [7, 5],
        "seed": 0,
        "results": [{"tokens": 1}, {"tokens": 32}],
    }
    assert notebook.check_native(xml, report, "hash") == 8
    with pytest.raises(ValueError, match="benchmark"):
        notebook.check_native(xml, report, "other")
    xml.write_text(xml.read_text().replace("/>", "><skipped/></testcase>", 1))
    with pytest.raises(ValueError, match="eight"):
        notebook.require_tests(xml)
