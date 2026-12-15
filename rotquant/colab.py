"""Run a RotQuant study on an isolated Google Colab worker using the official CLI."""

from __future__ import annotations

import argparse
import inspect
import json
import re
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import sdk
from .colab_bundle import _plain, build_bundle, restore_bundle
from .colab_transfer import remote_transfer, transfer
from .colab_worker import digest, write
from .eval import holdouts
from .study import TIERS

CLI = ("uvx", "--from", "google-colab-cli==0.8.1", "colab", "--auth=oauth2")
FORMAT = "rotquant-colab-v1"
GPUS = ("T4", "L4", "A100", "G4", "H100")
SESSION = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}")
JOB = re.compile(r"rq-[0-9a-f]{16}")
SHA = re.compile(r"[a-f0-9]{64}")


def _safe(value):
    value = re.sub(r"https?://\S+|(?:hf_|ya29\.)[a-zA-Z0-9_-]+", "[redacted]", value)
    return re.sub(r"(?i)(bearer\s+|token[=: ]+)\S+", r"\1[redacted]", value)


def _call(*args, timeout=240):
    cmd = [*CLI, *map(str, args)]
    proc = subprocess.run(
        cmd, check=False, capture_output=True, timeout=timeout, text=True, errors="replace"
    )
    if proc.returncode:
        msg = _safe(proc.stderr or proc.stdout)[-1100:]
        raise RuntimeError(f"Colab {args[0]} failed. {msg}")
    return proc.stdout


def _remote(action, job, values):
    """Self-contained function evaluated in its own namespace in the Colab kernel."""
    import hashlib
    import json
    import os
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    root = Path("/content") / job
    state = root / "status.json"
    if action == "start":
        source = root.with_suffix(".zip")
        h = hashlib.sha256()
        with source.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                h.update(block)
        if h.hexdigest() != values["sha256"]:
            raise ValueError("Input archive digest mismatch")
        root.mkdir(mode=0o700)
        with zipfile.ZipFile(source) as archive:
            archive.extractall(root)
        (root / "job.json").write_text(json.dumps(values))
        state.write_text(json.dumps({"state": "submitted"}))
        with (root / "run.log").open("xb") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", "rotquant/colab_worker.py"],
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        (root / "pid").write_text(str(process.pid))
        return {"state": "submitted"}
    if not state.exists():
        raise ValueError("This runtime has no receipt for the requested job")
    receipt = json.loads((root / "job.json").read_bytes())
    if receipt["sha256"] != values["sha256"]:
        raise ValueError("Job digest mismatch")
    detail = json.loads(state.read_bytes())
    if action == "reply":
        key = values["key"]
        if detail.get("key") == key:
            tmp = root / (key + ".tmp")
            tmp.write_text(json.dumps({"overlaps": values["overlaps"]}))
            tmp.replace(root / (key + ".reply"))
        return {"state": "acknowledged"}
    if detail["state"] == "reserving":
        detail["claim"] = json.loads((root / (detail["key"] + ".claim")).read_bytes())
    with (root / "run.log").open("rb") as log:
        log.seek(max(0, os.fstat(log.fileno()).st_size - 2048))
        detail["log"] = log.read().decode(errors="replace")
    if detail["state"] not in ("complete", "failed"):
        pid = (root / "pid").read_text()
        proc = Path("/proc") / pid / "stat"
        if not proc.exists() or proc.read_text().split()[2] == "Z":
            detail = json.loads(state.read_bytes())
            if detail["state"] not in ("complete", "failed"):
                raise RuntimeError("Colab worker exited before writing a final receipt")
    return detail


def _exec(receipt, action, **opts):
    opts["sha256"] = receipt["sha256"]
    handler = remote_transfer if action in {"push_parts", "pull_parts", "clean_parts"} else _remote
    code = "import json\n" + inspect.getsource(handler)
    call = f"{handler.__name__}({action!r},{receipt['job_id']!r},{opts!r})"
    code += f"\nprint('RQJSON '+json.dumps({call}))"
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "controller.py"
        path.write_text(f"exec({code!r}, {{}})\n")
        text = _call("exec", "-s", receipt["session"], "--timeout", "180", "-f", path)
    for row in reversed(text.splitlines()):
        if row.startswith("RQJSON "):
            return json.loads(row[7:])
    raise RuntimeError("No Colab job response. " + _safe(text[-550:]))


def _progress(s):
    print(s, file=sys.stderr, flush=True)


def _receipt(path):
    path = Path(path).resolve()
    r = json.loads(path.read_bytes())
    if not (
        isinstance(r, dict)
        and r.get("format") == FORMAT
        and all(
            isinstance(r.get(k), str) for k in ("job_id", "sha256", "session", "receipt", "ledger")
        )
        and JOB.fullmatch(r["job_id"])
        and SESSION.fullmatch(r["session"])
        and SHA.fullmatch(r["sha256"])
        and r["receipt"] == str(path)
        and path.name == "receipt.json"
        and path.parent.name == r["job_id"]
        and Path(r["ledger"]).is_absolute()
        and all(type(r.get(k)) is bool for k in ("owned", "weights", "confirm"))
        and (not r["owned"] or r["session"] == r["job_id"])
    ):
        raise ValueError("Invalid Colab receipt")
    return r


def submit(
    recipe,
    *,
    session=None,
    new_gpu=None,
    model=None,
    data=None,
    holdout_data=None,
    output_root=None,
    holdout_ledger=None,
    offline=False,
    upload_model=False,
    plan_only=False,
    confirm=False,
    weights=False,
    tiers=tuple(TIERS),
    rounds=3,
    progress=_progress,
):
    """Start a single immutable job. Supplied sessions are never released by RotQuant."""
    if any(type(x) is not bool for x in (weights, offline, confirm, plan_only, upload_model)):
        raise ValueError("Expected boolean Colab flags")
    if bool(session) == bool(new_gpu) or (new_gpu and new_gpu not in GPUS):
        raise ValueError("Choose an existing session or one new GPU")
    if session and not SESSION.fullmatch(session):
        raise ValueError("Invalid Colab session name")
    if (
        not tiers
        or not set(tiers) <= TIERS.keys()
        or len(set(tiers)) != len(tiers)
        or type(rounds) is not int
        or not 1 <= rounds <= 32
    ):
        raise ValueError("Select distinct RQ tiers and 1 to 32 rounds")
    job = "rq-" + secrets.token_hex(8)
    # Resolve host paths exactly as a local study would, before the bundle
    # redirects all worker I/O into its private Colab directory.
    recipe = Path(recipe).expanduser().absolute()
    spec = json.loads(_plain(recipe).read_bytes(), object_pairs_hook=sdk._object)
    if not isinstance(spec, dict) or spec.get("format") != sdk.FORMAT:
        raise ValueError("Expected a dense RotQuant recipe")
    base = recipe.parent
    home = (
        sdk._path(Path.cwd(), output_root)
        if output_root is not None
        else sdk._path(base, spec.get("output_root", "runs"))
    )
    if holdout_ledger is not None:
        ledger = sdk._path(Path.cwd(), holdout_ledger)
    elif spec.get("holdout_ledger") is not None:
        ledger = sdk._path(base, spec["holdout_ledger"])
    else:
        cache = sdk._path(base, spec.get("cache_dir", "~/.cache/rotquant"))
        ledger = str(Path(cache) / "holdouts.sqlite3")
    root = Path(home) / job
    root.mkdir(parents=True, mode=0o700)
    session = session or job
    path = root / "receipt.json"
    progress(f"Preparing {job} for {session}")
    argv = (
        ["recipe", "recipe.json", "--plan-only"]
        if plan_only
        else [
            "study",
            "recipe.json",
            "--tiers",
            ",".join(tiers),
            "--rounds",
            str(rounds),
        ]
    )
    if confirm:
        argv.append("--confirm")
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        source = Path(scratch) / "input.zip"
        info = build_bundle(
            source,
            Path(recipe),
            model=model,
            data=data,
            holdout_data=holdout_data,
            confirm=confirm,
            offline=offline,
            plan_only=plan_only,
            upload_model=upload_model,
        )
        r = {
            "format": FORMAT,
            "job_id": job,
            "session": session,
            "owned": bool(new_gpu),
            "weights": weights,
            "sha256": info["sha256"],
            "state": "submitted",
            "receipt": str(path),
            "ledger": str(ledger),
            "confirm": confirm,
        }
        if new_gpu:
            progress(f"Requesting {new_gpu} for {session}")
            _call("new", "-s", session, "--gpu", new_gpu, timeout=600)
        try:
            progress(f"Uploading {info['bytes']:,} bytes to {session} for {info['model']}")
            transfer(r, source, info["bytes"], progress, call=_call, execute=_exec)
            path.write_text(json.dumps(r, indent=2))
            progress(f"Preparing remote worker. Receipt {path}")
            _exec(r, "start", argv=argv, weights=weights, confirm=confirm)
            progress(f"Submitted to Colab. Reconnect with {path}")
        except Exception:
            if new_gpu and not path.exists():
                _call("stop", "-s", session)
            raise
    return r


def _claim(r, detail):
    import hashlib

    claim = detail["claim"]
    key = hashlib.sha256(json.dumps(claim, sort_keys=True).encode()).hexdigest()
    if key != detail["key"]:
        raise ValueError("Unexpected holdout claim")
    dev, confirm, ident = claim["development"], claim["confirmation"], claim["run"]
    if not (
        isinstance(ident, str)
        and ident.startswith(f"/content/{r['job_id']}/results/")
        and isinstance(dev, list)
        and isinstance(confirm, list)
        and (dev or confirm)
        and (not confirm or r["confirm"])
        and all(isinstance(t, str) and SHA.fullmatch(t) for t in dev + confirm)
        and type(claim["skip"]) is bool
    ):
        raise ValueError("Invalid holdout request")
    ledger = Path(r["ledger"])
    if not confirm:
        # A disconnected worker waits here, before using any development row.
        holdouts.record_development(ledger, development=dev, run_id=ident)
        _exec(r, "reply", key=key, overlaps={})
        return
    # An interrupted acknowledgement can be retried only for this exact reservation.
    try:
        holdouts.require_reservation(ledger, confirmation=confirm, run_id=ident)
        overlaps = {}
    except ValueError:
        overlaps = holdouts._record(ledger, dev, confirm, ident, skip_reused=claim["skip"])
    _exec(r, "reply", key=key, overlaps=overlaps)


def status(path):
    r = _receipt(path)
    root = Path(r["receipt"]).parent
    local = root / "collected.json"
    if not local.is_file() and (root / "output").exists():
        local = root / "collecting.json"
    if local.is_file():
        saved = json.loads(local.read_bytes())
        if (
            not isinstance(saved, dict)
            or any(saved.get(k) != r[k] for k in ("job_id", "session", "receipt"))
            or saved.get("receipt_sha256") != digest(Path(r["receipt"]))
            or saved.get("state") not in ("complete", "failed")
            or saved.get("files") != _inventory(local.parent / "output")
        ):
            raise ValueError("Collected files or job identity changed")
        return saved
    detail = _exec(r, "status")
    if detail["state"] == "reserving":
        _claim(r, detail)
        detail.pop("claim")
    detail["log"] = _safe(detail.get("log", ""))
    return {**detail, **{k: r[k] for k in ("job_id", "session", "receipt")}}


def _inventory(folder):
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("Missing or unexpected result directory")
    hashes = {}
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected symlink in Colab results")
        if path.is_file():
            hashes[str(path.relative_to(folder))] = digest(path)
    return hashes


def _collect(r, detail, progress):
    root = Path(r["receipt"]).parent
    dest = root / "output"
    marker = root / "collected.json"
    pending = root / "collecting.json"
    if not marker.exists() and pending.is_file() and dest.exists():
        # status() verified the staged receipt and its inventory on resume.
        if detail.get("files") != _inventory(dest):
            raise ValueError("Interrupted collection changed")
        pending.rename(marker)
    sha = detail.get("sha256", "")
    if not SHA.fullmatch(sha):
        raise RuntimeError("Missing result archive. " + detail.get("log", ""))
    if not marker.exists():
        if dest.exists():
            raise ValueError("Existing output has no collection receipt")
        progress(f"Retrieving {detail['bytes']:,} bytes")
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            path = Path(scratch) / "output.zip"
            transfer(r, path, detail["bytes"], progress, call=_call, execute=_exec, archive=sha)
            if path.stat().st_size != detail["bytes"] or digest(path) != sha:
                raise ValueError("Colab output digest mismatch")
            staged = restore_bundle(path, Path(scratch) / "output")
            if detail["state"] == "complete" and not isinstance(
                json.loads((staged / "result.json").read_bytes()), dict
            ):
                raise ValueError("Invalid Colab result")
            detail.update(
                receipt_sha256=digest(Path(r["receipt"])),
                files=_inventory(staged),
                released=False,
                finalized=False,
            )
            write(pending, detail)
            staged.rename(dest)
            pending.rename(marker)
    dev = dest / "results/development.json"
    if dev.is_file():
        hashes = json.loads(dev.read_bytes())
        if not isinstance(hashes, list) or not all(SHA.fullmatch(h) for h in hashes):
            raise ValueError("Invalid document fingerprints")
        holdouts.record_development(r["ledger"], development=hashes, run_id=r["job_id"])
    if r["owned"] and not detail["released"]:
        progress(f"Releasing {r['session']}")
        _call("stop", "-s", r["session"])
        detail["released"] = True
        write(marker, detail)
    if not detail.get("finalized"):
        detail["finalized"] = True
        write(marker, detail)
    if detail["state"] != "complete":
        raise RuntimeError(f"Colab worker failed. See {dest / 'run.log'}\n" + detail.get("log", ""))
    result = json.loads((dest / "result.json").read_bytes())
    result["colab"] = {**detail, "directory": str(dest), "weights": r["weights"]}
    result["colab"].pop("log", None)
    result["colab"].pop("files", None)
    return result


def resume(path, *, once=False, weights=False, progress=_progress, interval=12):
    r = _receipt(path)
    if weights and not r["weights"]:
        progress("This job was submitted for reports only. Weights were not archived.")
    previous = ""
    failures = 0
    while True:
        try:
            detail = status(path)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            failures += 1
            if failures > 3 or once:
                raise
            progress(f"Retrying status check {failures}/3. {exc}")
            time.sleep(interval)
            continue
        failures = 0
        log = detail.get("log", "")
        if log != previous:
            progress(f"{detail['state']}  " + "\n".join(log.splitlines()[-4:]))
            previous = log
        if detail["state"] in {"failed", "complete"}:
            return _collect(r, detail, progress)
        if once:
            return detail
        time.sleep(interval)


def run(recipe, **kwargs):
    """Submit and monitor a study using the same API as the desktop app."""
    r = submit(recipe, **kwargs)
    return resume(r["receipt"], progress=kwargs.get("progress", _progress))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rotquant.colab", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    launch = commands.add_parser("run")
    launch.add_argument("recipe", type=Path)
    target = launch.add_mutually_exclusive_group(required=True)
    target.add_argument("--session")
    target.add_argument("--new-gpu", choices=GPUS)
    for name in ("model", "data", "output-root", "holdout-data", "holdout-ledger"):
        launch.add_argument("--" + name)
    launch.add_argument("--tiers", type=lambda s: s.split(","), default=tuple(TIERS))
    launch.add_argument("--rounds", type=int, default=3)
    for flag in ("plan-only", "confirm", "offline", "upload-model", "weights", "detach"):
        launch.add_argument("--" + flag, action="store_true")
    for name in ("status", "resume"):
        cmd = commands.add_parser(name)
        cmd.add_argument("path", type=Path)
        if name == "resume":
            cmd.add_argument("--once", action="store_true")
            cmd.add_argument("--weights", action="store_true")
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    try:
        if action == "run":
            result = (submit if args.pop("detach") else run)(**args)
        else:
            result = (status if action == "status" else resume)(**args)
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        KeyError,
        TypeError,
    ) as exc:
        print(_safe(str(exc)), file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 2 if result.get("status") == "incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
