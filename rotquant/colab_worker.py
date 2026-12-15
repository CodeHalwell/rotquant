"""Isolated Colab entry point. Only a controller-pinned input digest selects the job."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    out = Path(path)
    tmp = out.with_suffix(".part")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(out)


def set_status(state, **fields):
    write("status.json", {"state": state, **fields})


def launch(job):
    # The notebook process and its CUDA context are never reconfigured.
    venv = Path("env")
    subprocess.run(
        ["uv", "venv", "--system-site-packages", "--python", sys.executable, str(venv)],
        check=True,
    )
    python = str(venv / "bin/python")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            python,
            "--no-deps",
            "transformers==5.27.1",
            "huggingface-hub==2.7.0",
            "kernels==0.19.1",
        ],
        check=True,
    )
    set_status("running")
    env = dict(
        os.environ,
        PYTHONPATH=str(Path.cwd()),
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        PYTHONUNBUFFERED="1",
    )
    with open("result.json", "xb") as f:
        return subprocess.run(
            [python, "-u", "-m", "rotquant.colab_worker", "study"], stdout=f, env=env, check=False
        ).returncode


def study(job):
    import torch

    from .cli import main
    from .eval.holdouts import ledger_controller

    if not torch.cuda.is_available():
        raise RuntimeError("Connect a Colab GPU runtime")
    print(f"GPU  {torch.cuda.get_device_name()}  /  PyTorch {torch.__version__}", file=sys.stderr)
    development = set()

    def register(dev, confirm, run_id, skip):
        new = set(dev) - development
        if new:
            development.update(new)
            write("results/development.json", sorted(development))
        if not confirm and not new:
            return {}
        if confirm and not job["confirm"]:
            raise ValueError("Unexpected confirmation request")
        request = {
            "run": run_id,
            "development": sorted(development),
            "confirmation": confirm,
            "skip": skip,
        }
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        write(f"{key}.claim", request)
        set_status("reserving", key=key)
        response = Path(f"{key}.reply")
        deadline = time.monotonic() + 3600
        while not response.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Reconnect the local holdout controller before scoring")
            time.sleep(1)
        result = json.loads(response.read_bytes())
        set_status("running")
        return result["overlaps"]

    token = ledger_controller.set(register)
    try:
        return main(job["argv"])
    finally:
        ledger_controller.reset(token)


def package(job, code):
    files = [Path("result.json"), Path("run.log")]
    files.extend(sorted(Path("results").rglob("*")))
    archive = Path("output.zip")
    with zipfile.ZipFile(archive, "x", allowZip64=True) as output:
        for entry in files:
            if not entry.is_file() or entry.is_symlink():
                continue
            if not job["weights"] and entry.suffix not in {".json", ".log", ".jsonl"}:
                continue
            output.write(entry)
    set_status(
        "complete" if code in (0, 2) and Path("result.json").stat().st_size else "failed",
        exit_code=code,
        sha256=digest(archive),
        bytes=archive.stat().st_size,
    )


def worker():
    job = json.loads(Path("job.json").read_bytes())
    if len(sys.argv) == 2 and sys.argv[1] == "study":
        return study(job)
    code = 1
    try:
        set_status("preparing")
        code = launch(job)
    except Exception:
        traceback.print_exc()
    try:
        package(job, code)
    except Exception:
        traceback.print_exc()
        set_status("failed", exit_code=1)
        return 1
    return code


if __name__ == "__main__":
    raise SystemExit(worker())
