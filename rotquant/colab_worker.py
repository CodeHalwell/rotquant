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
from contextlib import nullcontext
from pathlib import Path

if __package__:
    from .colab_storage import MountedRun
else:
    # The Colab kernel starts this file before the study environment exists.
    from colab_storage import MountedRun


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
    if job.get("volume_model") is not None:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    else:
        set_status("running")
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
    if job.get("volume_model") is not None:
        from .colab_model import stage_volume_model

        previous = 0

        def progress(done, total):
            nonlocal previous
            if done in (0, total) or done - previous >= 256 << 20:
                previous = done
                set_status("preparing", phase="staging_model", staged_bytes=done, model_bytes=total)
                print(f"Staging model  {done:,} / {total:,} bytes", file=sys.stderr, flush=True)

        record = stage_volume_model(job, progress=progress)
        print(f"Verified {len(record['files'])} staged model files", file=sys.stderr, flush=True)
        set_status("running")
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
    return {
        "state": "complete" if code in (0, 2) and Path("result.json").stat().st_size else "failed",
        "exit_code": code,
        "sha256": digest(archive),
        "bytes": archive.stat().st_size,
    }


def worker():
    job = json.loads(Path("job.json").read_bytes())
    if len(sys.argv) == 2 and sys.argv[1] == "study":
        return study(job)
    set_status("preparing")
    mounted = None
    error = None
    if job.get("volume") is not None:
        key_path = Path(".volume-key")
        try:
            if key_path.is_symlink() or not key_path.is_file() or key_path.stat().st_size != 32:
                raise ValueError("Invalid key")
            key = key_path.read_bytes()
            if len(key) != 32:
                raise ValueError("Invalid key")
        except (OSError, ValueError):
            set_status(
                "failed", exit_code=1, volume_synced=False, volume_error="Invalid storage key"
            )
            return 1
        try:
            mounted = MountedRun(Path.cwd(), job)
        except Exception:
            error = "Mounted storage unavailable. Collect the runtime archive before disconnecting."
    code = 1
    try:
        with mounted.watch() if mounted else nullcontext():
            code = launch(job)
    except Exception:
        traceback.print_exc()
    try:
        detail = package(job, code)
    except Exception:
        traceback.print_exc()
        set_status("failed", exit_code=1)
        return 1
    if mounted:
        set_status("syncing")
        try:
            mounted.finish(detail, key, digest)
        except Exception:
            error = "Storage sync failed. Collect the runtime archive before disconnecting."
    if job.get("volume") is not None:
        detail["volume_synced"] = error is None
        if error:
            detail["volume_error"] = error
            print(error, file=sys.stderr, flush=True)
    write("status.json", detail)
    return code


if __name__ == "__main__":
    raise SystemExit(worker())
