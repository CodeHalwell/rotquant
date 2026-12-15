"""Create a private, self-contained and time-bounded T4 inference benchmark."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import nbformat

from scripts.build_qwen35_trit_t4_notebook import build_bundle, build_notebook, code, md

INFERENCE_FILES = (
    "rotquant/scalar_kernel.cu",
    "rotquant/kv_kernel.cu",
    "rotquant/inference.py",
    "scripts/benchmark_packed_inference.py",
    "scripts/benchmark_packed_kv.py",
    "scripts/qwen35_inference_model.py",
    "tests/test_scalar_cuda.py",
    "tests/test_kv_cuda.py",
    "research/results/qwen35_mixed_2750_2026_12_12.json",
)


def build_inference(bundle):
    with zipfile.ZipFile(bundle) as archive:
        missing = set(INFERENCE_FILES).difference(archive.namelist())
        if missing:
            raise ValueError(f"incomplete inference bundle: {sorted(missing)}")
    book = build_notebook(standalone=bundle)
    book.metadata.rotquant.study = "packed-inference-t4"
    book.metadata.colab.name = "RotQuant-Inference-T4.ipynb"
    book.cells[0] = md("""
        # RotQuant · 4B inference on T4
        Run all on a fresh T4. The source is embedded and checked. No Drive mount.
        The 28-minute budget includes the public teacher download. The script
        matches the archived W3/W4/W5 allocation with a fresh RMS fit and W6 head.
        Throughput measurements cover this fit. They cannot establish GPTQ quality.
    """)
    book.cells[2].source = book.cells[2].source.replace(
        "/ternary_research_v2/trit-t4", "/ternary_research_v2/inference-t4"
    )
    book.cells[-2:] = [
        md("""
            ## CUDA parity, 4B generation, and long-context attention
            Conformance checks run on the current GPU. Full decoder timings require both
            kernels. The decoder uses CUDA unpacking with PyTorch reductions.
            The long-context test compares this path with fused attention on layer 3.
            Check each result and the downloaded ZIP for failed tests or parity checks.
        """),
        code("""
            from xml.etree import ElementTree
            assert verify_source_bundle(REPO_DIR) == SOURCE_ID
            assert stage_device(STAGE,torch.cuda.get_device_properties(0)) == DEVICE
            PY=[str(PYTHON),"-B","-m"]
            INPUTS=REPO_DIR/"inputs"
            TEACHER_DIR=LOCAL_BASE/"frozen-fp16"
            receipt={"source":SOURCE_ID,"source_zip":file_sha256(SOURCE_ARCHIVE),
                     "device":DEVICE,"seed":0,"torch":TORCH_VERSION,"checks":{}}
            with (RUN_DIR/"started.json").open("x") as f:
                json.dump(receipt,f,indent=2)
            def execute(label,command,timeout):
                try:
                    run_live(command,label,timeout)
                except Exception as exc:
                    receipt["checks"][label]=False
                    print("FAILED",label,exc,flush=True)
                    return False
                receipt["checks"][label]=True
                return True
            def suite(label,path,count,selection="test_cuda_"):
                xml=RUN_DIR/(label+".xml")
                if not execute(label,[*PY,"pytest","-q","-p","no:cacheprovider",
                          "--tb=short",path,"-k",selection,"--junitxml",str(xml)],240):
                    return False
                rows=ElementTree.parse(xml).findall(".//testcase")
                passed=(len({row.attrib["name"] for row in rows})==len(rows)==count and
                        all(all(row.find(key) is None for key in ("skipped","error","failure")) for row in rows))
                receipt["checks"][label]=passed
                print("GPU checks",label,len(rows),passed,flush=True)
                return passed
            def archive_run():
                target=Path(shutil.make_archive(str(RUN_DIR)+"-"+uuid.uuid4().hex[:8],"zip",RUN_DIR))
                print("RESULT ZIP",target.name,target.stat().st_size,file_sha256(target))
                files.download(str(target))
            print("RUN",RUN_DIR,flush=True)
            scalar_ok=suite("scalar","tests/test_scalar_cuda.py",18,"test_cuda_ or test_replay_")
            kv_ok=suite("kv","tests/test_kv_cuda.py",9)
            teacher_ok=execute("teacher",[*PY,"scripts.prepare_qwen35_trit_t4",
                         "--inputs",str(INPUTS),"--teacher",str(TEACHER),
                         "--destination",str(TEACHER_DIR),"--mode",TEACHER_MODE,
                         "--receipt",str(RUN_DIR/"teacher.json")],900)
            common=["--source",str(TEACHER_DIR),"--diagnostics",str(INPUTS/"t4-diagnostics.json")]
            def measure(root, runner=execute, python=PY):
                if teacher_ok and kv_ok and scalar_ok:
                    runner("replay",[*python,"scripts.benchmark_packed_inference",*common,
                           "--replay","--output",str(root/"replay")],780)
                if teacher_ok and kv_ok:
                    runner("long-kv",[*python,"scripts.benchmark_packed_kv",*common,
                           "--output",str(root/"long-kv")],420)
            try:
                measure(RUN_DIR)
            finally:
                receipt["passed"]=all(receipt["checks"].get(k) is True for k in
                         ("scalar","kv","teacher","replay","long-kv"))
                with (RUN_DIR/"result.json").open("x") as f:
                    json.dump(receipt,f,indent=2)
                print("INFERENCE RESULT",receipt,flush=True)
                archive_run()
            if not receipt["passed"]:
                raise RuntimeError("One or more stages failed. See result.json and stage logs.")
        """),
    ]
    for i, cell in enumerate(book.cells):
        cell["id"] = f"inference-{i:02d}"
        if cell.cell_type == "code":
            compile(cell.source, cell["id"], "exec")
    nbformat.validate(book)
    return book


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = args.output / "inference.zip"
    print(json.dumps(build_bundle(args.inputs, bundle, inference=True), indent=2))
    with (args.output / "RotQuant-Inference-T4.ipynb").open("x") as f:
        nbformat.write(build_inference(bundle), f)


if __name__ == "__main__":
    main()
