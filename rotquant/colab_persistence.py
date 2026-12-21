"""Colab volume receipts. Never import code, keys or SQLite files from a volume."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import time
import zipfile
from pathlib import Path


def bind_archive(folder, archive):
    """Give only the original host and the selected worker a per-job signing key."""
    key = secrets.token_bytes(32)
    with os.fdopen(
        os.open(folder / ".volume-key", os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "wb"
    ) as f:
        f.write(key)
    with zipfile.ZipFile(archive, "a") as bundle:
        bundle.writestr(".volume-key", key)


def mounted_job(action, job, values, resolve, probe):
    """Self-contained kernel entry point. Only read receipts from a checked mount."""
    import json

    volume = values["volume"]
    if action == "storage":
        report = probe(volume)
        if job and volume and report["mounted"]:
            folder = resolve(volume, job)
            if folder.exists() or folder.is_symlink():
                raise ValueError("This volume already has a folder for the requested job")
        return report
    if action != "archive":
        raise ValueError("Unknown storage action")
    folder = resolve(volume, job)

    def read(name):
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
            raise ValueError("Missing or invalid storage receipt")
        with path.open("rb") as stream:
            return json.loads(stream.read(65537))

    identity = read("job.json")
    if identity.get("job_id") != job or identity.get("sha256") != values["sha256"]:
        raise ValueError("Wrong archived job identity")
    if not (folder / "status.json").is_file():
        return {"progress": read("progress.json")}
    return {"marker": read("status.json")}


def archived_status(receipt, response):
    """Check the terminal signature before trusting any archive details."""
    job = receipt["job_id"]
    if "marker" not in response:
        progress = response["progress"]
        if progress.get("job_id") != job or progress.get("sha256") != receipt["sha256"]:
            raise ValueError("Wrong progress receipt")
        timestamp = progress.get("timestamp")
        if type(timestamp) not in (float, int) or not 0 < timestamp < time.time() + 300:
            raise ValueError("Invalid volume progress timestamp")
        age = max(0, int(time.time() - timestamp))
        # These are non-authoritative heartbeat fields, never a score or launch request.
        state = progress.get("state")
        if state not in {
            "submitted",
            "preparing",
            "running",
            "reserving",
            "syncing",
            "complete",
            "failed",
        }:
            state = "unknown"
        metrics = progress.get("metrics")
        summary = {}
        if isinstance(metrics, dict):
            for field in ("trials", "confirmations", "tokens", "bytes"):
                value = metrics.get(field)
                if type(value) is int and 0 <= value < 2**63:
                    summary[field] = value
            tier = metrics.get("tier")
            if tier in ("RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6", "RQ8"):
                summary["tier"] = tier
            delta = metrics.get("increase")
            if (type(delta) is float and math.isfinite(delta)) or (
                type(delta) is int and abs(delta) < 2**63
            ):
                summary["increase"] = delta
        free = progress.get("free_bytes")
        return {
            "state": "snapshot",
            "last_state": state,
            "metrics": summary,
            "free_bytes": free if type(free) is int and 0 <= free < 2**63 else None,
            "age_seconds": age,
            "stale": age > 120,
            "log": f"Last volume update {age}s ago ({state}). No verified final archive.",
        }

    marker = response["marker"].copy()
    signature = marker.pop("signature", None)
    path = Path(receipt["receipt"]).parent / ".volume-key"
    if path.is_symlink() or not path.is_file() or path.stat().st_size != 32:
        raise ValueError(
            "Keep the original .volume-key alongside receipt.json to verify restored results"
        )
    raw = json.dumps(marker, sort_keys=True, separators=(",", ":")).encode()
    signed = hmac.new(path.read_bytes(), raw, hashlib.sha256).hexdigest()
    if not isinstance(signature, str) or not hmac.compare_digest(signed, signature):
        raise ValueError("Invalid volume receipt signature")
    if (
        marker.get("job_id") != job
        or marker.get("input_sha256") != receipt["sha256"]
        or marker.get("state") not in ("complete", "failed")
        or type(marker.get("bytes")) is not int
        or marker["bytes"] <= 0
    ):
        raise ValueError("Inconsistent volume receipt")
    return {k: marker[k] for k in ("state", "exit_code", "bytes", "sha256")} | {
        "volume_synced": True
    }
