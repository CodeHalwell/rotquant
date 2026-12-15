"""T4 one-block fit from pinned Qwen3.8-27B public weights. No model-level PPL."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

import torch

from rotquant import stream_qwen as sq
from rotquant.trit_cuda import fused_trits
from scripts.probe_qwen38_block import FILES, _load
from scripts.probe_qwen38_projection import MODEL, REVISION, SHA256, SHARD


def fetch(cache):
    cache.mkdir(parents=True, exist_ok=True)
    sources = {
        "config.json": ("config.json", 0, None, SHA256["config.json"]),
        "model.safetensors.index.json": (
            "model.safetensors.index.json",
            0,
            None,
            SHA256["model.safetensors.index.json"],
        ),
        "header.bin": (SHARD, 0, 65536, SHA256["header.bin"]),
        **FILES,
    }
    for file, (shard, start, stop, checksum) in sources.items():
        path = cache / file
        if path.exists():
            if sq._sha256(path) != checksum:
                raise ValueError(f"damaged cache file {file}")
            continue
        headers = {"Accept-Encoding": "identity"}
        if file not in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
            headers["Range"] = f"bytes={start}-{stop - 1}"
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{shard}"
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            dest = Path(tmp) / file
            with (
                urlopen(Request(url, headers=headers), timeout=90) as resp,
                dest.open("xb") as handle,
            ):
                if "Range" in headers and (
                    resp.status != 206
                    or not resp.headers.get("Content-Range", "").startswith(
                        f"bytes {start}-{stop - 1}/"
                    )
                ):
                    raise ValueError(f"server did not honour range for {file}")
                limit = (stop - start) if stop else 2_000_000
                while chunk := resp.read(1 << 20):
                    if handle.tell() + len(chunk) > limit:
                        raise ValueError("unexpected download size")
                    handle.write(chunk)
            if sq._sha256(dest) != checksum:
                raise ValueError(f"checksum mismatch for {file}")
            dest.rename(path)
        print("Verified", file, flush=True)


@torch.inference_mode()
def run(cache, output, download=False, *, budget=8_000_000_000):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if output.exists():
        raise FileExistsError(output)
    if download:
        fetch(cache)
    cfg = sq._config_text(cache)
    cfg._attn_implementation = "sdpa"
    opts = sq.StreamConfig(target_device="cuda", max_tensor_bytes=budget)
    base, ranges, plan = sq._layout(cfg, opts)
    cap = sq._next_cap(ranges, plan["budget"] - base)
    layer, cal, held = _load(cache, False)

    def split(batch):
        x, mask, _ = batch
        return [row[m].unsqueeze(0).to("cuda", torch.float16) for row, m in zip(x, mask)]

    torch.cuda.reset_peak_memory_stats()
    layer = layer.to("cuda", torch.float16)
    rotary = sq.qwen.Qwen3_5TextRotaryEmbedding(cfg).cuda()
    fit, test = split(cal), split(held)
    targets, acts = sq._teacher_step(layer, rotary, fit, True)
    truth = torch.cat([sq._forward(layer, rotary, x) for x in test], 1).float()
    identity = sq.fingerprint([REVISION, cal[2], opts.seed, cap])
    print("Fitting first decoder block, byte limit", cap, flush=True)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        block = Path(temp) / "block"
        sq._fit_layer(layer, rotary, acts, fit, targets, block, identity, 0, cap, opts)
        del layer, targets, acts
        torch.cuda.synchronize()
        fit_seconds = time.perf_counter() - start
        restored, entry = sq._packed_layer(cfg, 0, block, identity, "cuda")
        if entry["tensor_bytes"] > cap:
            raise ValueError("budget exceeded")
        print("Reloaded", entry["tensor_bytes"], "bytes", flush=True)

        def forward():
            return torch.cat([sq._forward(restored, rotary, x) for x in test], 1).float()

        portable = forward()
        with fused_trits(strict=True):
            native = forward()

        def measure(y):
            return ((y - truth).square().sum() / truth.square().sum()).item()

        result = {
            "model": MODEL,
            "revision": REVISION,
            "scope": "FP16 block 0 only, no whole-model PPL",
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "seed": opts.seed,
            "cap": cap,
            "tensor_bytes": entry["tensor_bytes"],
            "budget": plan["budget"],
            "trit_projections": sum(v["format"] == "ptq1_0" for v in entry["selected"]),
            "fit_seconds": fit_seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "calibration_tokens": sum(map(len, cal[2])),
            "test_tokens": sum(map(len, held[2])),
            "relative_mse": measure(portable),
            "fused_relative_mse": measure(native),
            "max_path_difference": (portable - native).abs().max().item(),
            "kernel_sha256": sq._sha256(Path(sq.__file__).with_name("trit_kernel.cu")),
            "selection": [
                (v["name"], v["format"], v["bits"], v["rotation_block"]) for v in entry["selected"]
            ],
        }
        text = json.dumps(result, allow_nan=False)
        with output.open("x") as handle:
            handle.write(text + "\n")
        print("BLOCK_RESULT", text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--budget",
        type=int,
        default=8_000_000_000,
        help="Whole text tensor budget in bytes for calculating the block cap",
    )
    args = parser.parse_args()
    run(args.cache, args.output, args.fetch, budget=args.budget)
