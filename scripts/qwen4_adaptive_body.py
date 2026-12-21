"""Build a direct W4/W5 Qwen4 body with higher precision in residual mixers."""

import argparse
import tempfile
from pathlib import Path

from scripts import qwen4_matched_trace as trace
from scripts import qwen4_small_body as body
from scripts import qwen4_source_budget as budget
from scripts import qwen4_source_train as tr

LIMIT = 1_565_000_000


def overrides():
    """Suffix matches apply to the attention and MLP input mixers in every layer."""
    return {
        **budget.OVERRIDES,
        "attn_hyper_connection.input_mix_weight_down.weight": 5,
        "mlp_hyper_connection.input_mix_weight_down.weight": 5,
        "hyper_connection_mixer.input_mix_weight_down.weight": 6,
        "hyper_connection_mixer.input_mix_weight_up.weight": 6,
    }


def run(cache, run):
    """Verify and publish just model/body and body.json without replacing previous outputs."""
    cache, root = Path(cache), Path(run)
    target, receipt = root / "model/body", root / "body.json"
    if (
        root.is_symlink()
        or target.parent.is_symlink()
        or root.resolve().is_relative_to(cache.resolve())
    ):
        raise ValueError("Use a study directory outside the original cache")
    for path in (target, receipt):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    if tr.sha(cache / "sources.json") != tr.SOURCE:
        raise ValueError("Expected the pinned original Qwen4 cache")
    budget.inventory(cache=cache)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        stage = Path(folder) / "body"
        report = body.compress(
            cache, stage, bits=4, vocab_bits=5, device="cpu", overrides=overrides()
        )
        tr._verify_component(stage, report)
        if report["source_sha256"] != tr.SOURCE or not 0 < report["artifact_bytes"] <= LIMIT:
            raise ValueError("Wrong source or body exceeds the complete byte budget")
        target.parent.mkdir(exist_ok=True)
        if target.exists() or target.is_symlink() or receipt.exists() or receipt.is_symlink():
            raise FileExistsError(target)
        stage.rename(target)
    return trace.write(receipt, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    print(run(**vars(cli.parse_args())))
