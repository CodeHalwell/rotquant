"""Build a seed-0 T4 replay notebook with uploaded or embedded source."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_qwen35_ternary_research_v2_notebook as v2
from scripts import build_qwen35_w4_research_notebook as w4
from scripts.build_qwen35_packed_validation_notebook import code, md
from scripts.build_w4_research_bundle import source_paths
from scripts.prepare_qwen35_trit_t4 import teacher_header

OUTPUT = ROOT / "notebooks/qwen35_4b_trit_t4_colab.ipynb"
DEFAULT_TEACHER = (
    "/content/drive/MyDrive/rotquant/ternary_research_v1/"
    "fdebcb3d309c34fb-s0/stages/teacher/attempt-001/source/model.safetensors"
)
REQUIRED = (
    "rotquant/trit_kernel.cu",
    "rotquant/trit_cuda.py",
    "scripts/benchmark_trit_cuda.py",
    "scripts/replay_qwen35_fp16.py",
    "scripts/prepare_qwen35_trit_t4.py",
    "tests/test_trit_cuda.py",
    "inputs/t4-diagnostics.json",
    "inputs/original/config.json",
    "inputs/teacher-header.json",
)


def build_bundle(inputs, output, *, inference=False):
    """Use the v1 source manifest with a narrow set of seed-0 inputs and tests."""
    from scripts.replay_qwen35_fp16 import CASE_HASH, CONFIG_HASH

    inputs, output = Path(inputs), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(ROOT):
        raise ValueError("write the source ZIP outside the project checkout")
    payload = {}
    for path in source_paths(ROOT):
        name = path.relative_to(ROOT).as_posix()
        if (
            name.startswith(("rotquant/", "scripts/")) and path.suffix in (".py", ".cu", ".typed")
        ) or name in ("requirements/native-gpu.txt", "LICENSE", "pyproject.toml"):
            payload[name] = path.read_bytes()
    payload["tests/test_trit_cuda.py"] = (ROOT / "tests/test_trit_cuda.py").read_bytes()
    payload["tests/trit_kernel_host.cpp"] = (ROOT / "tests/trit_kernel_host.cpp").read_bytes()
    if inference:
        for name in (
            "tests/test_scalar_cuda.py",
            "tests/test_kv_cuda.py",
            "tests/test_triton_inference.py",
            "research/results/qwen35_mixed_2750_2026_12_12.json",
        ):
            payload[name] = (ROOT / name).read_bytes()
    for name, expected in (
        ("t4-diagnostics.json", CASE_HASH),
        ("original/config.json", CONFIG_HASH),
    ):
        content = (inputs / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"incorrect frozen T4 input {name}")
        payload["inputs/" + name] = content
    payload["inputs/teacher-header.json"] = teacher_header(inputs / "original/model.safetensors")
    if set(REQUIRED) - payload.keys():
        raise ValueError("missing T4 source files")
    manifest = {
        "protocol": "rotquant-source-bundle-v1",
        "study": "trit-t4",
        "seed": 0,
        "files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        path = Path(folder, "source.zip")
        with zipfile.ZipFile(path, "x") as archive:
            for name, data in sorted(payload.items()):
                archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
            archive.writestr(zipfile.ZipInfo("SOURCE_BUNDLE.json"), json.dumps(manifest, indent=2))
        _, source_id = w4.unpack_source_bundle(path, Path(folder, "validation"))
        os.link(path, output)  # Atomic publication with exclusive creation.
    return {
        "path": str(output),
        "bytes": output.stat().st_size,
        "sha256": w4.file_sha256(output),
        "files": len(payload),
        "source_id": source_id,
    }


def check_replay(summary, references):
    binding = summary["binding"]
    if (
        summary["passed"] is not True
        or summary["failures"] != 0
        or references["passed"] is not True
        or binding["device"] != "cuda"
        or references["binding"] != binding
        or len(references["cases"]) != 8
    ):
        raise ValueError("incomplete CUDA FP16 replay")
    checks = [
        check
        for case in references["cases"]
        for history in case["histories"].values()
        if "reused_from" not in history
        for check in history["hf_checks"]
    ]
    decisions = [row for check in checks for row in check["rows"]]
    if (
        len(checks) < 16
        or len(decisions) < 98
        or summary["decisions"] != len(decisions)
        or any(row["passed"] is not True for row in decisions)
    ):
        raise ValueError("missing or failed seed-0 decisions")
    return {
        "decisions": len(decisions),
        "transitions": len(checks),
        "diagnostic_transition_mismatches": summary["post_continuation_outside_threshold"],
    }


def require_tests(xml):
    from xml.etree import ElementTree

    cases = ElementTree.parse(xml).findall(".//testcase")
    if (
        len(cases) != 8
        or len({item.attrib["name"] for item in cases}) != 8
        or any(
            any(item.find(tag) is not None for tag in ("skipped", "failure", "error"))
            for item in cases
        )
    ):
        raise ValueError("expected all eight CUDA conformance tests to run and pass")
    return len(cases)


def check_native(xml, benchmark, source_hash):
    if (
        benchmark["kernel_sha256"] != source_hash
        or benchmark["capability"] != [7, 5]
        or benchmark["seed"] != 0
        or [r["tokens"] for r in benchmark["results"]] != [1, 32]
    ):
        raise ValueError("incomplete T4 projection benchmark")
    return require_tests(xml)


def setup_cells():
    cells = v2.setup_cells()
    cells[0] = md("""
        # Qwen3.5-4B · seed 0 T4 replay and ternary CUDA checks

        Choose a **T4** and run all cells. Upload the matching small source ZIP.
        The first test replays eight saved prompt histories from the previous run.
        A passing FP16 check unlocks the fused PTQ1_0 projection tests and timing.
        This notebook runs no training. It does not measure whole-model ternary quality.
    """)
    cells[1] = md("""
        ## Source and read-only inputs
        Every run gets a new directory under `ternary_research_v2/trit-t4`.
        Keep `auto` to use the verified local teacher, then the original Drive teacher.
        If both are absent, this downloads the two pinned public shards (9.32 GB)
        and rebuilds the exact FP16 file (9.08 GB) on local disk.
        Use `drive` to disallow downloads or `hub` to bypass a stalled Drive copy.
    """)
    cells[2] = code(f"""
        from pathlib import Path, PurePosixPath
        import hashlib, json, os, shutil, stat, subprocess, sys, tempfile, uuid, zipfile
        STAGE = "parity"
        SEEDS = [0]
        SOURCE_MODE = "upload"
        SOURCE_ARCHIVE = ""  # Or reuse a previously saved source ZIP on Drive.
        TEACHER = Path({DEFAULT_TEACHER!r})
        TEACHER_MODE = "auto"
        RESULT_BASE = Path("/content/drive/MyDrive/rotquant/ternary_research_v2/trit-t4")
        LOCAL_BASE = Path("/content/rotquant-trit-t4")
        UV_VERSION = "0.13.15"
        assert TEACHER_MODE in ("auto", "drive", "hub")
        assert STAGE == "parity" and SEEDS == [0]
    """)
    cells[4].source += "\n\n" + w4.embedded([check_replay, require_tests, check_native])
    # Keep the original upload, extraction, Drive and T4 checks. This notebook
    # requires the two frozen inputs and therefore has no Git checkout mode.
    setup = cells[5].source.split("\nelse:\n    assert re.fullmatch")[0]
    if "unpack_source_bundle" not in setup or "GIT_COMMIT" in setup:
        raise ValueError("v2 upload setup changed")
    setup = setup.replace(
        "archive.write_bytes(content)",
        'with archive.open("xb") as handle:\n                handle.write(content)',
    )
    cells[5] = code(
        setup
        + "\n"
        + f"REQUIRED = {REQUIRED!r}\n"
        + code("""
        assert DEVICE["capability"] == [7, 5] and "T4" in DEVICE["name"], "Choose a Tesla T4."
        assert SOURCE_MODE == "upload" and all((REPO_DIR / p).is_file() for p in REQUIRED)
        RUN_DIR = RESULT_BASE / (SOURCE_ID[:12] + "-s0-" + uuid.uuid4().hex)
        RUN_DIR.mkdir(parents=False, exist_ok=False)
        SETUP_LOGS = RUN_DIR / "logs"
        os.environ["PYTHONPATH"] = str(REPO_DIR)
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        os.environ["ROTQUANT_DISABLE_FAST_HADAMARD"] = "1"
        os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        sys.path.insert(0, str(REPO_DIR))
        from scripts.colab_runtime import run_live as _run_live
        def run_live(command, label, timeout_seconds=None):
            return _run_live(command, label, repo_dir=REPO_DIR, log_root=SETUP_LOGS,
                             timeout_seconds=timeout_seconds)
        print("Results", RUN_DIR)
    """).source
    )
    return cells


def environment_cells():
    setup = w4.environment_cells()[1].source.split("packages = [")[0].rstrip()
    setup = setup.replace(
        "if uv is None:",
        'if uv is None or "--excludes" not in subprocess.check_output([uv, "pip", "install", "--help"], text=True):',
    )
    setup = setup.replace(" / SOURCE_ID[:16]", " / RUN_DIR.name")
    if "torch-before.json" not in setup or "fast-hadamard" in setup:
        raise ValueError("v1 environment setup changed")
    return [
        md("""
            ## Prepare the runtime
            Use a dedicated uv environment inheriting Colab's CUDA Torch.
            The fused kernel builds from the uploaded source. The portable comparison
            uses PyTorch's FWHT, with no separate Hadamard extension build.
        """),
        code(
            setup
            + "\n"
            + code("""
            packages = ["pytest==9.2.0", "accelerate==1.16.0" if sys.version_info >= (3,11) else "accelerate==1.15.0"]
            excludes = VENV / "inherited.txt"
            excludes.write_text("torch\\n")
            run_live([uv, "pip", "install", "--python", str(PYTHON),
                      "--excludes", str(excludes), "-r", str(REPO_DIR / "requirements/native-gpu.txt"),
                      *packages], "dependencies", 1200)
            run_live([*check, "--verify-packages", *packages,
                      "--output", str(SETUP_LOGS / "torch-after.json")], "torch-after", 60)
            run_live(["nvcc", "--version"], "cuda-toolkit", 60)
        """).source
        ),
    ]


def experiment_cells():
    return [
        md("""
            ## Verify the FP16 teacher, then run the CUDA checks
            The first process replays the original seed-0 histories and stops on any failed
            generation decision. Post-continuation checks and default Transformers drift
            are separate diagnostics. The next processes require all eight native CUDA
            cases to pass before timing the projection. Re-run setup for a fresh attempt.
        """),
        code("""
            assert stage_device(STAGE, torch.cuda.get_device_properties(0)) == DEVICE
            assert verify_source_bundle(REPO_DIR) == SOURCE_ID
            assert SEEDS == [0] and STAGE == "parity"
            with (RUN_DIR / "started.json").open("x") as stream:
                json.dump({"seed":0, "device":DEVICE, "source":SOURCE_ID,
                           "source_zip_sha256":file_sha256(SOURCE_ARCHIVE),
                           "torch":TORCH_VERSION, "teacher_mode":TEACHER_MODE}, stream, indent=2)
            INPUTS = REPO_DIR / "inputs"
            TEACHER_DIR = LOCAL_BASE / "frozen-fp16"
            PY = [str(PYTHON), "-B", "-m"]
            run_live([*PY, "scripts.prepare_qwen35_trit_t4", "--inputs", str(INPUTS),
                      "--teacher", str(TEACHER), "--destination", str(TEACHER_DIR),
                      "--mode", TEACHER_MODE, "--receipt", str(RUN_DIR / "teacher.json")],
                     "prepare-teacher", 1800)
            parity = RUN_DIR / "fp16"
            run_live([*PY, "scripts.replay_qwen35_fp16", "--source", str(TEACHER_DIR),
                      "--diagnostics", str(INPUTS / "t4-diagnostics.json"),
                      "--device", "cuda", "--output", str(parity)], "seed0-fp16", 2700)
            summary = json.loads((parity / "summary.json").read_text())
            replay = check_replay(summary, json.loads((parity / "references.json").read_text()))
            tests = RUN_DIR / "cuda-tests.xml"
            run_live([*PY, "pytest", "-q", "-p", "no:cacheprovider",
                      "tests/test_trit_cuda.py::test_cuda_matches_cpu_on_nondefault_stream",
                      "--junitxml", str(tests)], "cuda-conformance", 600)
            require_tests(tests)
            report = RUN_DIR / "trit-cuda.json"
            run_live([*PY, "scripts.benchmark_trit_cuda", "--seed", "0", "--output", str(report)],
                     "cuda-projection", 600)
            benchmark = json.loads(report.read_text())
            passed = check_native(tests, benchmark, file_sha256(REPO_DIR / "rotquant/trit_kernel.cu"))
            complete = {"scope":"T4 FP16 replay and a synthetic PTQ1_0 projection",
                        "seed":0, "source":SOURCE_ID, "fp16":summary, "coverage":replay,
                        "cuda_tests_passed":passed, "benchmark":benchmark}
            with (RUN_DIR / "complete.json").open("x") as stream:
                json.dump(complete, stream, indent=2, allow_nan=False)
            print("Fresh CUDA measurements saved in", RUN_DIR)
            print(json.dumps(complete, indent=2))
        """),
    ]


def _embed(cells, bundle, *, probes=False):
    """Port the self-contained T4 run. Verify the exact bytes that will be embedded."""
    raw = Path(bundle).read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder, "source.zip")
        archive.write_bytes(raw)
        root, source_id = w4.unpack_source_bundle(archive, Path(folder, "verified"))
        manifest = json.loads((root / "SOURCE_BUNDLE.json").read_text())
        if probes and not {
            "scripts/probe_qwen35_kv_cuda.py",
            "scripts/probe_qwen38_stream_cuda.py",
        }.issubset(manifest["files_sha256"]):
            raise ValueError("the source ZIP lacks the KV or 27B probe")
        if (
            manifest.get("study") != "trit-t4"
            or manifest.get("seed") != 0
            or set(REQUIRED) - manifest["files_sha256"].keys()
            or any(root.rglob("*.safetensors"))
        ):
            raise ValueError("expected the seed-0 T4 source ZIP without model weights")

    cells[0] = md("""
        # RotQuant · Qwen3.5-4B · T4 · seed 0
        Run all cells on a fresh T4. The source bundle is included. Results appear
        below and download as a new ZIP.
    """)
    cells[1] = md("""
        ## Pinned inputs
        Rebuild the FP16 teacher from the two public shards. The runtime creates a
        fresh local directory and leaves Drive unmounted. The run has a 28-minute budget.
    """)
    settings = cells[2].source.split("SOURCE_MODE =")[0]
    cells[2] = code(
        settings
        + code("""
        import time, base64
        DEADLINE = time.monotonic() + 1680
        def remaining(timeout=None):
            left = int(DEADLINE - time.monotonic())
            if left < 1:
                raise TimeoutError("Session budget exceeded")
            return min(left, timeout or left)
        TEACHER_MODE = "hub"
        RESULT_BASE = Path("/content/rotquant/ternary_research_v2/trit-t4")
        LOCAL_BASE = Path("/content/rotquant-trit-t4")
        TEACHER = LOCAL_BASE / "frozen-fp16/model.safetensors"
        UV_VERSION = "0.13.15"
    """).source
    )
    cells[3] = md("""
        ## Verify the included source and T4 runtime
        The embedded archive contains source, test cases and the pinned teacher header.
    """)
    setup, tail = cells[5].source.split('if SOURCE_MODE == "upload":', 1)
    setup = setup.replace("from google.colab import drive, files", "from google.colab import files")
    setup = setup.replace(
        'if not Path("/content/drive/MyDrive").exists():\n    drive.mount("/content/drive")\n', ""
    )
    encoded = base64.b64encode(raw).decode("ascii")
    chunks = "\n".join("    " + repr(encoded[i : i + 1800]) for i in range(0, len(encoded), 1800))
    embedded = code(f"""
        if hashlib.sha256(raw).hexdigest() != {checksum!r}:
            raise ValueError("embedded ZIP checksum mismatch")
        archive = LOCAL_BASE / "{checksum}.zip"
        if not archive.exists():
            with archive.open("xb") as stream:
                stream.write(raw)
        del raw
        if file_sha256(archive) != {checksum!r}:
            raise ValueError("cached ZIP checksum mismatch")
        SOURCE_ARCHIVE = str(archive)
        REPO_DIR, SOURCE_ID = unpack_source_bundle(SOURCE_ARCHIVE, LOCAL_BASE / "sources")
        if SOURCE_ID != {source_id!r}:
            raise ValueError("source manifest changed")
    """).source
    tail = tail[tail.index("REQUIRED = ") :].replace('SOURCE_MODE == "upload" and ', "")
    tail = tail.replace(
        "timeout_seconds=timeout_seconds)", "timeout_seconds=remaining(timeout_seconds))"
    )
    cells[5].source = (
        setup + f"raw = base64.b64decode(\n{chunks}\n, validate=True)\n" + embedded + "\n" + tail
    )
    if (
        "drive.mount" in cells[5].source
        or "files.upload" in cells[5].source
        or "remaining(" not in tail
    ):
        raise ValueError("unexpected T4 setup cells")
    cells[6].source = cells[6].source.replace("uploaded source", "embedded source")
    cells[7].source = (
        cells[7]
        .source.replace("timeout=60)", "timeout=remaining(60))")
        .replace("timeout=180)", "timeout=remaining(180))")
        .replace("text=True)", "text=True, timeout=remaining(60))")
    )
    if probes:
        cells.extend(
            [
                md("""
                ## 27B block 0 and 4B long-context cache
                Fetch the pinned ranges for a single Qwen3.8 block, then fit three budgets.
                Reuse the verified 4B teacher to compare eight cache policies on one layer.
                These are block and memory measurements. They do not measure model perplexity.
                The result ZIP also contains the earlier FP16 and projection checks.
            """),
                code("""
                assert verify_source_bundle(REPO_DIR) == SOURCE_ID
                for budget in (8_000_000_000, 6_800_000_000, 6_000_000_000):
                    block = RUN_DIR / f"qwen38-block0-{budget}.json"
                    run_live([*PY, "scripts.probe_qwen38_stream_cuda", "--fetch",
                              "--cache", str(LOCAL_BASE / "qwen38-pinned"),
                              "--budget", str(budget), "--output", str(block)],
                             f"block0-{budget}", 550)
                    print(block.read_text())
                run_live([*PY, "scripts.probe_qwen35_kv_cuda", "--source", str(TEACHER_DIR),
                          "--diagnostics", str(INPUTS / "t4-diagnostics.json"),
                          "--output", str(RUN_DIR / "kv")], "kv", 300)
            """),
            ]
        )
    cells[-1].source += (
        "\n"
        + code("""
        archive_path = shutil.make_archive(str(RUN_DIR), "zip", RUN_DIR)
        with zipfile.ZipFile(archive_path) as result:
            if result.read("complete.json") != (RUN_DIR / "complete.json").read_bytes():
                raise ValueError("incomplete result archive")
        print("Result ZIP", archive_path, file_sha256(archive_path))
        files.download(archive_path)
    """).source
    )
    return checksum


def build_notebook(*, standalone=None, probes=False):
    if probes and standalone is None:
        raise ValueError("additional probes require --standalone")
    cells = setup_cells() + environment_cells() + experiment_cells()
    colab = {"name": OUTPUT.name, "provenance": []}
    if standalone is not None:
        checksum = _embed(cells, standalone, probes=probes)
        colab.update(name=f"RotQuant-T4-Seed0-{checksum[:10]}.ipynb", gpuType="T4")
    for index, cell in enumerate(cells):
        cell["id"] = f"trit-t4-{index:02d}"
        if cell.cell_type == "code":
            compile(cell.source, cell["id"], "exec")
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
            "colab": colab,
            "rotquant": {"study": "trit-t4", "seed": 0},
        },
    )
    nbformat.validate(notebook)
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, help="Generate a fresh notebook file")
    parser.add_argument("--inputs", type=Path, help="Local mixed-2750 folder")
    parser.add_argument(
        "--bundle", type=Path, help="Source ZIP to create, or existing ZIP for --standalone"
    )
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Embed the verified ZIP and use local scratch on T4",
    )
    parser.add_argument(
        "--probes", action="store_true", help="Also fit 27B block 0 and measure the 4B KV cache"
    )
    args = parser.parse_args()
    if args.probes and not args.standalone:
        parser.error("--probes requires --standalone")
    if args.standalone:
        if not args.bundle or not args.notebook:
            parser.error("--standalone requires --bundle and --notebook")
    elif (args.bundle is None) != (args.inputs is None) or not (args.notebook or args.bundle):
        parser.error("supply --notebook or both --bundle and --inputs")
    if args.notebook and args.notebook.exists():
        raise FileExistsError(args.notebook)
    if args.inputs:
        print(json.dumps(build_bundle(args.inputs, args.bundle), indent=2))
    if args.notebook:
        notebook = build_notebook(
            standalone=args.bundle if args.standalone else None, probes=args.probes
        )
        with args.notebook.open("x") as handle:
            nbformat.write(notebook, handle)
        print(args.notebook)


if __name__ == "__main__":
    main()
