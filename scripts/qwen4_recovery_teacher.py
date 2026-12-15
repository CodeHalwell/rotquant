"""Stream the pinned Qwen4 source once to score disjoint development and test sets."""

import argparse
import math
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from scripts import qwen4_recovery_data as data
from scripts import qwen4_speed_holdout as ref
from scripts.optimise_qwen4_prefix import sha, write

SPLITS = ("dev", "final")


def save_scores(dest, split, tokens, losses, details):
    """Pin scores to the exact ordered token matrix and source for later comparison."""
    expected = data.DOCUMENTS[split], data.WIDTH
    if tokens.dtype != torch.int64 or tokens.shape != expected:
        raise ValueError("Incomplete input tokens")
    if (
        losses.shape != (expected[0], expected[1] - 1)
        or losses.dtype != torch.float32
        or not losses.isfinite().all()
        or (losses < 0).any()
    ):
        raise ValueError("Incomplete next-token losses")
    path = dest / "scores.safetensors"
    if path.exists() or (dest / "manifest.json").exists():
        raise FileExistsError(dest)
    save_file({"nll": losses.contiguous(), "input_ids": tokens.contiguous()}, path)
    metrics = {
        **details,
        "split": split,
        "records_sha256": data.RECORDS[split],
        "scores_sha256": sha(path),
        "documents": len(tokens),
        "targets": losses.numel(),
        "ppl": math.exp(losses.double().mean().item()),
    }
    digest = write(dest / "manifest.json", metrics)
    (dest / "manifest.sha256").open("x").write(digest + "\n")
    print(split, "manifest", digest, flush=True)
    return digest


@torch.inference_mode()
def score(cache, records, output):
    sets = {s: data.load(records / s / "records.json", s) for s in SPLITS}
    # Source.inputs groups by label. This pass never fits anything.
    rows = [dict(r, split="test") for s in SPLITS for r in sets[s]]
    if len({tuple(r["ids"]) for r in rows}) != len(rows):
        raise ValueError("Overlapping evaluation windows")
    output.mkdir(parents=True)
    t = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    source = ref.teacher.expanded_source(cache, rows)
    if source.digest != ref.speed.SOURCE or source.layers != 40:
        raise ValueError("Expected the original Qwen4-35B-A3B")
    docs, hidden = source.inputs("test")
    ids = ref._inputs(rows)
    if not torch.equal(ids, torch.stack(docs).cpu()):
        raise ValueError("Teacher input mismatch")
    for i in range(source.layers):
        hidden = ref._advance(source, i, docs, hidden)
        print("layer", i + 1, "seconds", round(time.monotonic() - t, 1), flush=True)
    start = 0
    for split in SPLITS:
        block = slice(start, start + len(sets[split]))
        nll, _ = ref.teacher._losses(source, hidden[block], docs[block], rows[block])
        dest = output / split
        dest.mkdir()
        save_scores(
            dest,
            split,
            ids[block],
            nll,
            {
                "role": "original",
                "source_sha256": source.digest,
                "arithmetic": "BF16 source, FP32 streamed forward and cross entropy",
                "device": torch.cuda.get_device_name(),
                "torch": str(torch.__version__),
                "elapsed_seconds": time.monotonic() - t,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            },
        )
        start = block.stop


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "records", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    score(**vars(parser.parse_args()))
