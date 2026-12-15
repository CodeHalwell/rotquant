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

Tier = Literal["RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6", "RQ8"]
_JOB = re.compile(r"rq-[a-f0-9]{16}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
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
    def __init__(self, root: Path, session: str):
        self.root = Path(root).absolute()
        if self.root.resolve(strict=True) != self.root or not self.root.is_dir():
            raise ValueError("Use a trusted directory without symlinks")
        if not _NAME.fullmatch(session) or _SECRET.search(session):
            raise ValueError("Invalid existing session name")
        self.session = session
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
            or info.get("receipt") != str(self.output / job_id / "receipt.json")
        ):
            raise ValueError("Colab job identity mismatch")
        state = info.get("state")
        if state not in ("submitted", "preparing", "running", "complete", "failed"):
            raise ValueError("Unknown job state")
        return {"job_id": job_id, "session": self.session, "state": state}

    def start(
        self,
        recipe: str,
        model: str | None = None,
        data: str | None = None,
        tiers: list[Tier] | None = None,
        rounds: int = 3,
        plan_only: bool = False,
    ) -> dict:
        """Submit to the configured existing session. Use plain .json and optional .jsonl filenames, a public Hub ID and 1–32 rounds. This consumes compute."""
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
                "--model",
                spec["model"],
                "--detach",
            ]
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
                    summary["trials"].append({"tier": item["tier"], **fields})
        return summary

    def resume(self, job_id: str) -> dict:
        """Poll once and recover a completed report locally. Never rerun the experiment."""
        return self._poll(job_id, False)

    def collect(self, job_id: str) -> dict:
        """Poll once and return completed development measurements. PPL increases are fractions."""
        return self._poll(job_id, True)


def create_server(root: Path, session: str):
    try:
        from mcp.server import MCPServer
    except ImportError:
        raise SystemExit(
            "Install the optional official mcp>=2.3,<3 SDK with uv run --with"
        ) from None
    tools = ColabTools(root, session)
    server = MCPServer("RotQuant Colab")
    for tool in (tools.start, tools.status, tools.resume, tools.collect):
        server.tool(name="colab_" + tool.__name__)(tool)
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Dedicated trusted inputs directory"
    )
    parser.add_argument("--session", required=True, help="Existing Colab session name")
    args = parser.parse_args(argv)
    create_server(args.root, args.session).run(transport="stdio")


if __name__ == "__main__":
    main()
