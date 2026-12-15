"""Bounded transfers for the Colab CLI, which buffers each file as base64 JSON."""

from __future__ import annotations

import hashlib
import secrets
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .colab_worker import digest

# 16 MiB becomes about 21.3 MiB before Jupyter's JSON envelope. A batch reuses
# the same eight slots, including on a retry, so the VM never stages a second
# multi-GB set of parts alongside the ZIP.
CHUNK = 16 << 20
SLOTS = 8


def remote_transfer(action, job, values, base="/content", *, archive_root=None):
    """Sent verbatim to the kernel. No client-supplied filesystem paths."""
    import hashlib
    import json
    import os
    import re
    from pathlib import Path

    token = values["token"]
    if not re.fullmatch(r"rq-[0-9a-f]{16}", job) or not re.fullmatch("[0-9a-f]{16}", token):
        raise ValueError("Invalid transfer identity")
    prefix = Path(base) / f"{job}-{token}"
    temp = prefix.with_suffix(".partial")
    pieces = [prefix.with_suffix(f".{i}.bin") for i in range(8)]
    if action == "clean_parts":
        for path in [*pieces, temp]:
            path.unlink(missing_ok=True)
        return {"cleaned": True}

    total, offset, chunk = values["total"], values["offset"], values["chunk"]
    if (
        not all(type(n) is int for n in (total, offset, chunk))
        or not 0 < chunk <= 16 << 20
        or not 0 <= offset < total
        or offset % chunk
    ):
        raise ValueError("Invalid ZIP range")
    lengths = [
        min(chunk, total - pos) for pos in range(offset, min(offset + 8 * chunk, total), chunk)
    ]
    root = Path(base) / job
    if action == "push_parts":
        hashes = values["hashes"]
        if root.exists() or len(hashes) != len(lengths) or temp.is_symlink():
            raise ValueError("Invalid input transfer")
        # Rewriting an unacknowledged batch at its original offset is safe
        # even if its last reply was lost after the final hard link.
        with temp.open("r+b" if temp.exists() else "xb") as stream:
            if stream.seek(0, os.SEEK_END) < offset:
                raise ValueError("Missing earlier ZIP parts")
            stream.seek(offset)
            for i, length in enumerate(lengths):
                path = pieces[i]
                if path.is_symlink() or not path.is_file() or path.stat().st_size != length:
                    raise ValueError("Invalid input ZIP part")
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != hashes[i]:
                    raise ValueError("Input ZIP part digest mismatch")
                stream.write(data)
            stream.truncate()
            end = stream.tell()
        if end == total:
            target = root.with_suffix(".zip")
            if not target.exists() or not target.samefile(temp):
                os.link(temp, target)  # Never replace another job's input.
        return {"end": end}

    if action != "pull_parts":
        raise ValueError("Unknown transfer operation")
    if archive_root is not None:
        root = Path(archive_root)
        for name in ("job.json", "status.json"):
            file = root / name
            if file.is_symlink() or not file.is_file() or file.stat().st_size > 65536:
                raise ValueError("Invalid storage receipt")
    receipt = json.loads((root / "job.json").read_bytes())
    state = json.loads((root / "status.json").read_bytes())
    path = root / "output.zip"
    if (
        receipt.get("sha256") != values["sha256"]
        or state.get("state") not in ("complete", "failed")
        or state.get("sha256") != values["archive"]
        or state.get("bytes") != total
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != total
    ):
        raise ValueError("Result ZIP does not match this job")
    hashes = []
    with path.open("rb") as stream:
        stream.seek(offset)
        for i, length in enumerate(lengths):
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("Short result ZIP part")
            pieces[i].unlink(missing_ok=True)
            with pieces[i].open("xb") as part:
                part.write(data)
            hashes.append(hashlib.sha256(data).hexdigest())
    return {"hashes": hashes}


def transfer(receipt, path, total, progress, *, call, execute, archive=None):
    """Upload input or retrieve the named result digest into a private staging directory."""
    if type(total) is not int or total <= 0:
        raise ValueError("Invalid ZIP size")
    job = receipt["job_id"]
    session = receipt["session"]
    upload = archive is None
    # Restored archives may live outside Jupyter's /content namespace.
    # Always stage their verified chunks on the replacement runtime.
    if total <= CHUNK and not receipt.get("restore_volume"):
        if upload:
            call("upload", "-s", session, path, f"/content/{job}.zip", timeout=7200)
        else:
            call("download", "-s", session, f"/content/{job}/output.zip", path, timeout=7200)
        return

    token = secrets.token_hex(8)
    verb = "Uploading" if upload else "Retrieving"
    try:
        with (
            tempfile.TemporaryDirectory(dir=path.parent) as folder,
            path.open("rb" if upload else "xb") as stream,
        ):
            for offset in range(0, total, SLOTS * CHUNK):
                end = min(total, offset + SLOTS * CHUNK)
                sizes = [min(CHUNK, total - pos) for pos in range(offset, end, CHUNK)]
                local = [Path(folder) / f"{i}.bin" for i in range(len(sizes))]
                remote = [f"/content/{job}-{token}.{i}.bin" for i in range(len(sizes))]
                meta = {"token": token, "total": total, "chunk": CHUNK, "offset": offset}
                if upload:
                    hashes = []
                    for part, length in zip(local, sizes):
                        data = stream.read(length)
                        if len(data) != length:
                            raise ValueError("Short input archive")
                        part.write_bytes(data)
                        hashes.append(hashlib.sha256(data).hexdigest())

                for attempt in range(3):
                    try:
                        if not upload:
                            reply = execute(receipt, "pull_parts", archive=archive, **meta)
                            hashes = reply["hashes"]
                            if len(hashes) != len(sizes):
                                raise ValueError("Missing output ZIP part")
                        with ThreadPoolExecutor(max_workers=3) as pool:
                            requests = [
                                pool.submit(
                                    call,
                                    "upload" if upload else "download",
                                    "-s",
                                    session,
                                    *((part, name) if upload else (name, part)),
                                    timeout=420,
                                )
                                for part, name in zip(local, remote)
                            ]
                            for request in requests:
                                request.result()
                        if upload:
                            reply = execute(receipt, "push_parts", hashes=hashes, **meta)
                            if reply.get("end") != end:
                                raise ValueError("Unacknowledged input ZIP parts")
                        elif any(
                            part.stat().st_size != length or digest(part) != sha
                            for part, length, sha in zip(local, sizes, hashes)
                        ):
                            raise ValueError("Output ZIP part digest mismatch")
                        break
                    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                        if attempt == 2:
                            raise
                        progress(f"Retrying ZIP parts at byte {offset:,} ({exc})")
                if not upload:
                    for part in local:
                        with part.open("rb") as src:
                            shutil.copyfileobj(src, stream, 1 << 20)
                progress(f"{verb} {end:,} / {total:,} bytes")
    finally:
        try:
            execute(receipt, "clean_parts", token=token)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
            progress("Could not clear temporary ZIP parts on the runtime.")
