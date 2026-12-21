"""Offline fixture and fake ACP provider for the opt-in Studio test."""

import asyncio
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


def fixture(root):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(3)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    LlamaForCausalLM(config).save_pretrained(root / "model")
    tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(64)}, unk_token="0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0").save_pretrained(
        root / "model"
    )
    (root / "dev.jsonl").write_text(
        "".join(
            json.dumps({"split": split, "text": " ".join([str(i)] * 16)}) + "\n"
            for i, split in enumerate(("calibration", "selection"), 3)
        )
    )
    recipe = {
        "format": "rotquant-recipe-v1",
        "model": "./model",
        "data": "dev.jsonl",
        "holdout_data": "private-confirmation.jsonl",
        "output_root": "results",
        "cache_dir": "cache",
        "offline": True,
        "settings": {
            "target_device": "cpu",
            "dtype": "float32",
            "group_size": 16,
            "objective": "quality",
            "max_bytes": 1000000,
            "max_vram": 1073741824,
            "max_ppl_increase": 1,
            "compute_budget": 120,
            "rotation_trials": 1,
            "refine_sites": 0,
            "context_length": 32,
            "eval_length": 16,
            "calibration_tokens": 16,
            "teacher_top_k": 8,
            "kv_cache": "fp16",
            "history": False,
        },
    }
    (root / "recipe.json").write_text(json.dumps(recipe))
    (root / "rotquant").mkdir()
    shutil.copyfile(
        Path(__file__).resolve().parents[2] / "rotquant/assignment.py",
        root / "rotquant/assignment.py",
    )


async def tools(server):
    from mcp import Client, StdioServerParameters

    def data(result):
        # The SDK sends unparameterised dict return types as JSON text.
        assert not result.is_error, result.content
        (content,) = result.content
        value = json.loads(content.text)
        assert result.structured_content in (None, value)
        return value

    assert server["name"] == "rotquant" and not server["env"]
    env = {k: os.environ[k] for k in ("UV_OFFLINE", "UV_CACHE_DIR") if k in os.environ}
    params = StdioServerParameters(command=server["command"], args=server["args"], env=env)
    async with Client(params) as client:
        assert {t.name for t in (await client.list_tools()).tools} == {
            "start_study",
            "study_status",
        }
        assert (await client.call_tool("start_study", {"tiers": ["RQ8"]})).is_error
        started = await client.call_tool("start_study", {"tiers": ["RQ1"]})
        assert data(started) == {"state": "requested", "tiers": ["RQ1"]}
        duplicate = await client.call_tool("start_study", {"tiers": ["RQ4"]})
        assert data(duplicate) == {"state": "already_requested"}
        while True:
            result = await client.call_tool("study_status", {"wait_seconds": 10})
            state = data(result)
            if state["state"] not in {"assigned", "running"}:
                return state


def send(**fields):
    print(json.dumps({"jsonrpc": "2.0", **fields}), flush=True)


def peer():
    init = json.loads(input())
    assert init["method"] == "initialize" and init["params"]["protocolVersion"] == 1
    send(id=init["id"], result={"protocolVersion": 1, "agentCapabilities": {}})
    session = json.loads(input())
    assert session["method"] == "session/new"
    (server,) = session["params"]["mcpServers"]
    send(id=session["id"], result={"sessionId": "offline"})
    prompt = json.loads(input())
    assert prompt["method"] == "session/prompt" and prompt["params"]["sessionId"] == "offline"
    (block,) = prompt["params"]["prompt"]
    text = block["text"]
    scope = json.loads(text.split("\nStudy scope\n", 1)[1].splitlines()[0])
    assert scope == {
        "tiers": ["RQ1", "RQ4"],
        "rounds": 2,
        "backend": "Local",
        "objective": "quality",
        "max_bytes": 1000000,
        "max_vram": 1073741824,
        "max_ppl_increase": 1,
        "compute_budget": 120,
    }
    assert not any(s in text for s in ("/", "dev.jsonl", "confirmation", "3 3 3 3", "4 4 4 4"))
    try:
        result = asyncio.run(tools(server))
    except Exception as exc:
        result = {"error": repr(exc)}
    update = {
        "sessionUpdate": "agent_message_chunk",
        "content": {"type": "text", "text": json.dumps(result)},
    }
    send(method="session/update", params={"sessionId": "offline", "update": update})
    send(id=prompt["id"], result={"stopReason": "end_turn"})


if __name__ == "__main__":
    if len(sys.argv) == 1:
        peer()
    else:
        with tempfile.TemporaryDirectory(prefix="rq-assignment-") as tmp:
            root = Path(tmp).resolve()
            fixture(root)
            env = dict(os.environ, ROTQUANT_ROOT=str(root), RQ_TEST_MCP_UV=shutil.which("uv"))
            subprocess.run(
                [*sys.argv[1:], "--exact", "--ignored", "--nocapture"], env=env, check=True
            )
            # Require a single study with one development observation and
            # agent proposal per round, even if the test filter changes.
            (study,) = root.glob("results/study-*/study.json")
            for trial in json.loads(study.read_text())["trials"]:
                path = study.parent / trial["report"]
                assert set(json.loads(path.read_text())["dataset"]["splits"]) == {
                    "calibration",
                    "selection",
                }
                assert (path.parent / "observation.json").is_file()
                assert (path.parent / "proposal.json").is_file()
            status = runpy.run_path(str(root / "rotquant/assignment.py"))["status"]
            with patch("time.sleep", side_effect=AssertionError("terminal state polled again")):
                for state in ("detached", "cancelled", "budget_exhausted", "failed"):
                    (root / "state.json").write_text(json.dumps({"state": state}))
                    assert status(root, wait_seconds=1) == {"state": state}
