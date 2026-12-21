"""Optional stdio tools for development studies in one existing Colab session."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal, get_args

from . import sdk
from .colab import _volume

Tier = Literal["RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6", "RQ8"]
_JOB = re.compile(r"rq-[a-f0-9]{16}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_DEVICE = re.compile(
    r"(?:(?:NVIDIA|Tesla) )?(?:T4|L4|L40S?|P100|V100|K80|A100|H100|H200|B200|"
    r"RTX (?:PRO )?6000(?: Blackwell(?: Server Edition)?)?)"
    r"(?:[- ](?:PCIe|SXM[0-9]?|NVL|HBM[0-9]|[0-9]{1,3}GB))*",
    re.ASCII | re.IGNORECASE,
)
_SECRET = re.compile(
    r"(?i)-----BEGIN [\w ]*PRIVATE KEY|(?:hf_|gh[pousr]_|github_pat_|sk-)[\w-]{12,}"
    r"|\b(?:api[_-]?key|access[_-]?token|password|authorization)\s*[:=]\s*\S+"
)


def _file(path: Path, limit: int) -> bytes:
    """Read one bounded regular file. Never follow aliases or block on FIFOs."""
    if path.parent.resolve(strict=True) != path.parent or path.is_symlink():
        raise ValueError("Linked inputs are prohibited")
    with open(
        path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    ) as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError("Expected a small, unlinked regular file")
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Input exceeds the size limit")
    return data


def _hub(model):
    if not isinstance(model, str) or model.count("/") != 1 or _SECRET.search(model):
        raise ValueError("Expected a public owner/model ID")
    for part in model.split("/"):
        if not _NAME.fullmatch(part) or ".." in part or "--" in part or part.endswith((".", "-")):
            raise ValueError("Invalid Hub model ID")
    return model


def _recipe(raw, model):
    obj = json.loads(raw, object_pairs_hook=sdk._object)
    if (
        not isinstance(obj, dict)
        or obj.keys() - {"format", "model", "settings", "revision"}
        or obj.get("format") != sdk.FORMAT
    ):
        raise ValueError("Use a standalone dense recipe without paths or holdouts")
    original = _hub(obj["model"])
    if "revision" in obj and not re.fullmatch("[0-9a-f]{40}", obj["revision"]):
        raise ValueError("Expected an immutable revision")
    if model is not None and _hub(model) != original:
        obj["model"] = model
        obj.pop("revision", None)
    settings = obj.get("settings", {})
    if not isinstance(settings, dict) or settings.keys() & {
        "prior_checkpoint",
        "prior_sha256",
        "reuse_text",
    }:
        raise ValueError("External recipe references are prohibited")
    sdk._settings(settings.copy(), Path.cwd())
    return obj


def _development(raw):
    parts, seen = [], set()
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line, object_pairs_hook=sdk._object)
        if (
            not isinstance(row, dict)
            or row.keys() - {"id", "source_row", "split", "text"}
            or row.get("split") not in ("calibration", "selection")
            or not isinstance(row.get("text"), str)
            or not row["text"].strip()
            or _SECRET.search(row["text"])
        ):
            raise ValueError("Expected labelled public development text")
        seen.add(row["split"])
        parts.append(json.dumps({"text": row["text"], "split": row["split"]}))
    if len(seen) != 2:
        raise ValueError("Supply both calibration and selection documents")
    return "\n".join(parts) + "\n"


def _cli(*args):
    # No MCP stdin, shell, credential environment, backend logs or raw exception text.
    env = {
        key: os.environ[key]
        for key in ("HOME", "PATH", "TMPDIR", "LANG", "USER")
        if key in os.environ
    }
    try:
        result = subprocess.run(
            [sys.executable, "-m", "rotquant.colab", *map(str, args)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=300,
            env=env,
            check=False,
        )
        obj = json.loads(result.stdout, object_pairs_hook=sdk._object)
        if not isinstance(obj, dict) or result.returncode not in (0, 2):
            raise ValueError
        return obj
    except (ValueError, OSError, subprocess.SubprocessError):
        raise RuntimeError("Colab CLI failed. Inspect the local job before retrying.") from None


class ColabTools:
    def __init__(
        self, root: Path, session: str, volume: str | None = None, volume_model: str | None = None
    ):
        self.root = Path(root).absolute()
        if self.root.resolve(strict=True) != self.root or not self.root.is_dir():
            raise ValueError("Use a trusted directory without symlinks")
        if not _NAME.fullmatch(session) or _SECRET.search(session):
            raise ValueError("Invalid existing session name")
        self.session = session
        if volume is not None and _SECRET.search(_volume(volume)):
            raise ValueError("Invalid storage folder")
        self.volume = volume
        if volume_model is not None and (
            volume is None
            or not isinstance(volume_model, str)
            or not _NAME.fullmatch(volume_model)
            or _SECRET.search(volume_model)
        ):
            raise ValueError("A volume model requires --volume and a single model folder name")
        self.volume_model = volume_model
        self.output = self.root / ".rotquant-colab"
        self.output.mkdir(mode=0o700, exist_ok=True)
        self._check_output()

    def _check_output(self):
        ledger = self.output / "holdouts.sqlite3"
        if self.output.resolve(strict=True) != self.output or any(
            p.is_symlink() or (p.is_file() and p.stat().st_nlink != 1)
            for p in self.output.glob(ledger.name + "*")
        ):
            raise ValueError("Invalid output directory or ledger")

    def _receipt(self, job_id, *, register=False):
        if not _JOB.fullmatch(job_id):
            raise ValueError("Invalid job ID")
        self._check_output()
        pin = self.output / f".issued-{job_id}"
        path = self.output / job_id / "receipt.json"
        try:
            expected = None if register else _file(pin, 64)
            raw = _file(path, 16_384)
            digest = hashlib.sha256(raw).hexdigest().encode()
            if expected is not None and expected != digest:
                raise ValueError
            receipt = json.loads(raw, object_pairs_hook=sdk._object)
            if (
                receipt["format"] != "rotquant-colab-v1"
                or receipt["job_id"] != job_id
                or receipt["session"] != self.session
                or receipt.get("volume") != self.volume
                or ("volume" in receipt) != (self.volume is not None)
                or receipt.get("volume_model") != self.volume_model
                or ("volume_model" in receipt) != (self.volume_model is not None)
                or "restore_volume" in receipt
                or receipt["receipt"] != str(path)
                or receipt["ledger"] != str(self.output / "holdouts.sqlite3")
                or receipt["owned"] is not False
                or receipt["weights"] is not False
                or receipt["confirm"] is not False
                or not re.fullmatch("[0-9a-f]{64}", receipt["sha256"])
                or any(
                    p.is_symlink() or (p.is_file() and p.stat().st_nlink != 1)
                    for p in path.parent.rglob("*")
                )
            ):
                raise ValueError
            if register:
                with pin.open("xb") as f:
                    f.write(digest)
            return path
        except (OSError, ValueError, TypeError, KeyError):
            raise ValueError("Unknown, modified or out-of-scope job receipt") from None

    def _identity(self, info, job_id):
        if (
            not isinstance(info, dict)
            or not isinstance(job_id, str)
            or not _JOB.fullmatch(job_id)
            or info.get("job_id") != job_id
            or info.get("session") != self.session
            or ("volume" in info and info["volume"] != self.volume)
            or ("volume_model" in info and info["volume_model"] != self.volume_model)
            or info.get("receipt") != str(self.output / job_id / "receipt.json")
        ):
            raise ValueError("Colab job identity mismatch")
        state = info.get("state")
        if state not in (
            "submitted",
            "preparing",
            "reserving",
            "running",
            "syncing",
            "complete",
            "failed",
        ):
            raise ValueError("Unknown job state")
        summary = {"job_id": job_id, "session": self.session, "state": state}
        if self.volume and type(info.get("volume_synced")) is bool:
            summary["volume_synced"] = info["volume_synced"]
        return summary

    def storage(self) -> dict:
        """Read runtime disk, GPU and operator-selected volume capacity in bytes. Never mount."""
        args = ["storage", "--session", self.session]
        if self.volume is not None:
            args.extend(["--volume", self.volume])
        info = _cli(*args)
        if (
            info.get("session") != self.session
            or info.get("volume") != self.volume
            or type(info.get("mounted")) is not bool
            or (info["mounted"] and self.volume is None)
        ):
            raise ValueError("Colab storage identity mismatch")
        device = info.get("device")
        summary = {
            "session": self.session,
            "mounted": info["mounted"],
            "device": device if isinstance(device, str) and _DEVICE.fullmatch(device) else None,
        }
        for prefix in ("local_", "gpu_", ""):
            fk, tk = prefix + "free_bytes", prefix + "total_bytes"
            free, total = info.get(fk), info.get(tk)
            if (
                (not prefix and not info["mounted"])
                or type(free) is not int
                or type(total) is not int
                or not 0 <= free <= total < 2**64
            ):
                free = total = None
            summary[fk], summary[tk] = free, total
        return summary

    def start(
        self,
        recipe: str,
        model: str | None = None,
        data: str | None = None,
        tiers: list[Tier] | None = None,
        rounds: int = 3,
        plan_only: bool = False,
    ) -> dict:
        """Submit a plan or study using plain .json and .jsonl filenames and 1–32 rounds. A pinned volume model requires study data and forbids model overrides. This consumes compute."""
        if self.volume_model is not None:
            if model is not None:
                raise ValueError("The operator pinned a volume model. Omit the model override.")
            if not plan_only and data is None:
                raise ValueError("A volume model study requires explicit development JSONL")
        if tiers is None:
            tiers = ["RQ4"]
        if (
            not isinstance(tiers, list)
            or not tiers
            or not all(t in get_args(Tier) for t in tiers)
            or len(set(tiers)) != len(tiers)
            or type(rounds) is not int
            or not 1 <= rounds <= 32
            or type(plan_only) is not bool
            or (plan_only and data is not None)
        ):
            raise ValueError("Invalid tiers, rounds or plan inputs")
        self._check_output()
        try:
            if not _NAME.fullmatch(recipe) or not recipe.endswith(".json"):
                raise ValueError
            spec = _recipe(_file(self.root / recipe, 65_536), model)
            if self.volume_model is not None:
                # A Hub revision cannot identify weights supplied on the mount.
                spec.pop("revision", None)
            corpus = None
            if data is not None:
                if not _NAME.fullmatch(data) or not data.endswith(".jsonl"):
                    raise ValueError
                corpus = _development(_file(self.root / data, 16 << 20))
        except (ValueError, KeyError, OSError, TypeError, OverflowError):
            raise ValueError(
                "Expected a standalone Hub recipe and optional public development JSONL in the trusted directory"
            ) from None
        with tempfile.TemporaryDirectory(dir=self.output) as scratch:
            # The backend only receives canonical copies, never user-supplied paths.
            source = Path(scratch) / "recipe.json"
            source.write_text(json.dumps(spec, allow_nan=False))
            args = [
                "run",
                source,
                "--session",
                self.session,
                "--output-root",
                self.output,
                "--holdout-ledger",
                self.output / "holdouts.sqlite3",
                "--detach",
            ]
            if self.volume is not None:
                args.extend(["--volume", self.volume])
            if self.volume_model is not None:
                args.extend(["--volume-model", self.volume_model, "--offline"])
            else:
                args.extend(["--model", spec["model"]])
            if plan_only:
                args.append("--plan-only")
            else:
                args.extend(["--tiers", ",".join(tiers), "--rounds", str(rounds)])
                if corpus is not None:
                    dev = Path(scratch) / "development.jsonl"
                    dev.write_text(corpus)
                    args.extend(["--data", dev])
            result = _cli(*args)
        job_id = result.get("job_id")
        summary = self._identity(result, job_id)
        self._receipt(job_id, register=True)
        return summary

    def status(self, job_id: str) -> dict:
        """Check one job started by this server without downloading results."""
        return self._identity(_cli("status", self._receipt(job_id)), job_id)

    def _poll(self, job_id, details):
        report = _cli("resume", self._receipt(job_id), "--once")
        if "colab" not in report:
            return self._identity(report, job_id)
        summary = self._identity(report["colab"], job_id)
        if report.get("status") in (
            "planned",
            "development_only",
            "budget_exhausted",
            "failed",
            "incomplete",
            "no_qualified_model",
        ):
            summary["status"] = report["status"]
        summary["result_dir"] = str((self.output / job_id / "output").relative_to(self.root))
        if details:
            # Remote reports can contain paths, logs and arbitrary strings. Project
            # only typed measurements into the MCP conversation.
            for key in ("minimum_tensor_bytes", "minimum_serving_bytes"):
                if type(report.get(key)) is int:
                    summary[key] = report[key]
            summary["trials"] = []
            for item in report.get("trials", []):
                if isinstance(item, dict) and item.get("tier") in get_args(Tier):
                    fields = {
                        key: item[key]
                        for key in ("number", "bytes", "increase", "tokens")
                        if type(item.get(key)) in (int, float) and math.isfinite(item[key])
                    }
                    check = item.get("repetition")
                    if isinstance(check, dict) and type(check.get("passed")) is bool:
                        rates = {
                            key: check[key]
                            for key in (
                                "repetition_rate",
                                "reference_repetition_rate",
                                "completion_rate",
                                "reference_completion_rate",
                                "duplicate_block_rate",
                                "reference_duplicate_block_rate",
                            )
                            if type(check.get(key)) in (int, float) and 0 <= check[key] <= 1
                        }
                        if isinstance(check.get("new_capped_copies"), list):
                            rates["new_capped_copy_count"] = len(check["new_capped_copies"])
                        fields["repetition"] = {"passed": check["passed"], **rates}
                    summary["trials"].append({"tier": item["tier"], **fields})
        return summary

    def resume(self, job_id: str) -> dict:
        """Poll once and recover a completed report locally. Never rerun the experiment."""
        return self._poll(job_id, False)

    def collect(self, job_id: str) -> dict:
        """Poll once and return completed development measurements. PPL increases are fractions."""
        return self._poll(job_id, True)


def create_server(
    root: Path, session: str, volume: str | None = None, volume_model: str | None = None
):
    try:
        from mcp.server import MCPServer
        from mcp_types import ToolAnnotations
    except ImportError:
        raise SystemExit(
            "Install the optional official mcp>=2.3,<3 SDK with uv run --with"
        ) from None
    tools = ColabTools(root, session, volume, volume_model)
    server = MCPServer("RotQuant Colab")
    server.tool(name="colab_storage", annotations=ToolAnnotations(read_only_hint=True))(
        tools.storage
    )
    for tool in (tools.start, tools.status, tools.resume, tools.collect):
        server.tool(name="colab_" + tool.__name__)(tool)
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Dedicated trusted inputs directory"
    )
    parser.add_argument("--session", required=True, help="Existing Colab session name")
    parser.add_argument("--volume", help="Fixed remote folder on an already mounted volume")
    parser.add_argument(
        "--volume-model", metavar="NAME", help="Use the snapshot at VOLUME/models/NAME"
    )
    args = parser.parse_args(argv)
    if args.volume_model is not None and args.volume is None:
        parser.error("--volume-model requires --volume")
    create_server(args.root, args.session, args.volume, args.volume_model).run(transport="stdio")


if __name__ == "__main__":
    main()
