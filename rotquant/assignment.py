"""Private stdio tool server for one native assignment, launched via uv."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


def start(root: Path, tiers: list[str] | None = None) -> dict:
    scope = json.loads((root / "scope.json").read_bytes())
    tiers = scope["tiers"] if tiers is None else tiers
    if not tiers or not set(tiers) <= set(scope["tiers"]) or len(tiers) != len(set(tiers)):
        raise ValueError("Choose a nonempty subset of the assigned tiers")
    # The app keeps its own copy of the assignment and validates it again.
    tmp = root / f"request-{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps({"tiers": tiers}))
        os.link(tmp, root / "requested.json")
    except FileExistsError:
        return {"state": "already_requested"}
    finally:
        tmp.unlink(missing_ok=True)
    return {"state": "requested", "tiers": tiers}


def status(root: Path, wait_seconds: int = 0) -> dict:
    if not 0 <= wait_seconds <= 30:
        raise ValueError("Wait for at most 30 seconds")
    path = root / "state.json"
    until = time.monotonic() + wait_seconds
    while True:
        state = json.loads(path.read_bytes())
        if state.get("state") not in {"assigned", "running"} or time.monotonic() >= until:
            return state
        time.sleep(0.25)


def serve(root: Path):
    from mcp.server import MCPServer

    server = MCPServer("RotQuant")

    @server.tool()
    def start_study(tiers: list[str] | None = None) -> dict:
        """Begin the assigned study once. Omit tiers to use the entire assigned set."""
        return start(root, tiers)

    @server.tool()
    def study_status(wait_seconds: int = 0) -> dict:
        """Poll while assigned or running. Detached means the remote outcome is unknown.

        Other terminal states are completed, failed, cancelled and budget_exhausted.
        Only development measurements are returned. Selection increases are fractions.
        """
        return status(root, wait_seconds)

    server.run(transport="stdio")


if __name__ == "__main__":
    import sys

    serve(Path(sys.argv[1]).resolve(strict=True))
