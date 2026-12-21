"""One-shot native study delegation and the optional ACP to MCP tool bridge."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from rotquant import assignment


def test_assignment_cannot_widen_or_repeat(tmp_path):
    (tmp_path / "scope.json").write_text('{"tiers":["RQ1","RQ4"]}')
    for invalid in [[], ["RQ8"], ["RQ1", "RQ1"]]:
        with pytest.raises(ValueError):
            assignment.start(tmp_path, invalid)
    assert assignment.start(tmp_path, ["RQ4"])["state"] == "requested"
    assert assignment.start(tmp_path)["state"] == "already_requested"
    assert json.loads((tmp_path / "requested.json").read_text()) == {"tiers": ["RQ4"]}
    with pytest.raises(ValueError):
        assignment.status(tmp_path, 31)


def test_stdio_assignment_tools(tmp_path):
    if not hasattr(pytest.importorskip("mcp.server"), "MCPServer"):
        pytest.skip("Optional MCP SDK")
    from mcp import Client, StdioServerParameters

    (tmp_path / "scope.json").write_text('{"tiers":["RQ1"]}')
    (tmp_path / "state.json").write_text('{"state":"assigned"}')

    async def check():
        params = StdioServerParameters(
            command=sys.executable, args=[str(Path(assignment.__file__).resolve()), str(tmp_path)]
        )
        async with Client(params) as client:
            tools = (await client.list_tools()).tools
            assert {tool.name for tool in tools} == {"study_status", "start_study"}
            denied = await client.call_tool("start_study", {"tiers": ["RQ2"]})
            assert denied.is_error
            reply = await client.call_tool("start_study", {"tiers": ["RQ1"]})
            assert not reply.is_error
            assert json.loads((tmp_path / "requested.json").read_text())["tiers"] == ["RQ1"]
            (tmp_path / "state.json").write_text('{"state":"completed","development":[]}')
            answer = await client.call_tool("study_status", {"wait_seconds": 1})
            assert not answer.is_error
            assert "completed" in str(answer.content)

    asyncio.run(check())
