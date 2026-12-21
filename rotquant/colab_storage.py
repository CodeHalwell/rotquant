"""Optional Colab persistence. The mounted volume never serves as compute scratch."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path


def volume_path(volume, job_id, *, create=False):
    """Validate in the kernel before upload, then exclusively create in the worker."""
    import os
    import re
    import stat
    from pathlib import Path

    if not isinstance(job_id, str) or not re.fullmatch(r"rq-[0-9a-f]{16}", job_id):
        raise ValueError("Invalid Colab job ID")
    raw = os.fspath(volume) if isinstance(volume, os.PathLike) else volume
    if not isinstance(raw, str) or len(raw) > 512 or not raw.isprintable() or "\\" in raw:
        raise ValueError("Invalid storage path")
    parts = raw.split("/")
    if (
        len(parts) < 4
        or parts[0] != ""
        or parts[1] not in ("content", "mnt")
        or any(part in ("", ".", "..") or part.strip() != part for part in parts[2:])
    ):
        raise ValueError("Choose a subfolder of a mounted volume under /content or /mnt")
    # Linux bind mounts can share their parent's device number and evade ismount().
    mounts = set()
    try:
        with open("/proc/self/mountinfo") as info:
            for line in info:
                fields = line.split()
                if len(fields) < 5:
                    raise ValueError("Invalid mount table")
                name = fields[4]
                mounts.add(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), name))
    except FileNotFoundError:
        pass

    current = Path("/" + parts[1])
    mounted = None
    existing = 0
    for i, part in enumerate(parts[1:], start=1):
        if i > 1:
            current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            break
        if not stat.S_ISDIR(mode):
            raise ValueError("Storage must use directories without symlinks")
        existing = i
        if i > 1 and (os.path.ismount(current) or str(current) in mounts):
            mounted = i
    if mounted is None or mounted == len(parts) - 1:
        raise ValueError("Select a subfolder on a mounted volume. Mount storage in Colab first.")
    if parts[1:3] == ["content", "drive"] and mounted == 2:
        # Do not create a folder that only looks like an existing Drive or shared drive.
        depth = 5 if parts[3] in ("Shareddrives", "Shared drives") else 4
        if (
            parts[3] not in ("MyDrive", "Shareddrives", "Shared drives")
            or len(parts) <= depth
            or existing < depth - 1
        ):
            raise ValueError("Choose a subfolder of MyDrive or an existing shared drive")

    folder = Path("/" + parts[1]).joinpath(*parts[2:])
    target = folder / job_id
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError("Storage job path must be a directory without symlinks")
    if create:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        target.mkdir(mode=0o700)
    return target


def _metrics(root):
    """Only share counts and numerical measurements, never the worker's log or args."""
    for path in (root / "result.json", *(root / "results").glob("study-*/study.json")):
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 << 20:
                continue
            report = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if not isinstance(report, dict) or not isinstance(report.get("trials"), list):
            continue
        trials = report["trials"]
        metrics = {"trials": len(trials)}
        if isinstance(report.get("confirmations"), list):
            metrics["confirmations"] = len(report["confirmations"])
        if trials and isinstance(last := trials[-1], dict):
            if last.get("tier") in ("RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6", "RQ8"):
                metrics["tier"] = last["tier"]
            for key in ("bytes", "tokens", "increase"):
                value = last.get(key)
                if type(value) in (int, float) and math.isfinite(value):
                    metrics[key] = value
        return metrics
    return {}


class MountedRun:
    """Keep an independent, signed copy of a completed worker bundle on a mount."""

    def __init__(self, root, job):
        self.root = root
        self.volume = job["volume"]
        if not re.fullmatch(r"[a-f0-9]{64}", job["sha256"]):
            raise ValueError("Invalid job digest")
        self.metadata = {
            "job_id": root.name,
            "sha256": job["sha256"],
            "confirm": job.get("confirm") is True,
            "weights": job.get("weights") is True,
        }
        self.folder = volume_path(self.volume, root.name, create=True)
        self.identity = self.folder.stat()
        self._write("job.json", self.metadata)
        self.progress("preparing")

    def _check(self):
        # A disconnected mount can expose an ordinary directory at the same path.
        target = volume_path(self.volume, self.root.name)
        if not os.path.samestat(self.identity, target.stat()):
            raise OSError("Storage job directory changed")

    @contextmanager
    def _staging(self, name):
        self._check()
        dest = self.folder / name
        if dest.is_symlink() or (dest.exists() and name != "progress.json"):
            raise FileExistsError("Unexpected storage target")
        with tempfile.NamedTemporaryFile(dir=self.folder, delete=False) as tmp:
            path = Path(tmp.name)
            try:
                yield tmp
                tmp.close()
                self._check()
                if (
                    path.is_symlink()
                    or dest.is_symlink()
                    or (dest.exists() and name != "progress.json")
                ):
                    raise FileExistsError("Unexpected storage target")
                path.replace(dest)
            except BaseException:
                self._check()
                path.unlink(missing_ok=True)
                raise

    def _write(self, name, obj):
        with self._staging(name) as tmp:
            tmp.write(json.dumps(obj, allow_nan=False).encode())

    def progress(self, state):
        if state not in ("preparing", "running", "reserving", "syncing", "complete", "failed"):
            raise ValueError("Unknown progress state")
        self._write(
            "progress.json",
            {
                "state": state,
                "status": state,
                "job_id": self.root.name,
                "sha256": self.metadata["sha256"],
                "timestamp": int(time.time()),
                "free_bytes": shutil.disk_usage(self.folder).free,
                "metrics": _metrics(self.root),
            },
        )

    @contextmanager
    def watch(self):
        """The worker may spend hours in a subprocess. Mirror transitions and a heartbeat."""
        done = threading.Event()

        def update():
            previous = "preparing"
            last = time.monotonic()
            while not done.wait(1):
                try:
                    state = json.loads((self.root / "status.json").read_bytes())["state"]
                    if state != previous or time.monotonic() - last >= 30:
                        self.progress(state)
                        previous, last = state, time.monotonic()
                except (OSError, ValueError, KeyError):
                    # The local controller must still be able to reserve windows and collect.
                    continue

        thread = threading.Thread(target=update, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()

    def finish(self, detail, key, digest):
        self.progress("syncing")
        with self._staging("output.zip") as tmp:
            with (self.root / "output.zip").open("rb") as src:
                shutil.copyfileobj(src, tmp, length=4 << 20)
            # DriveFS publishes buffered writes on close. Verify the persisted file.
            tmp.close()
            path = Path(tmp.name)
            if (
                path.is_symlink()
                or path.stat().st_size != detail["bytes"]
                or digest(path) != detail["sha256"]
            ):
                raise OSError("Stored archive failed verification")
        self.progress(detail["state"])
        marker = {**detail, "job_id": self.root.name, "input_sha256": self.metadata["sha256"]}
        payload = json.dumps(marker, sort_keys=True, separators=(",", ":")).encode()
        marker["signature"] = hmac.new(key, payload, hashlib.sha256).hexdigest()
        self._write("status.json", marker)
