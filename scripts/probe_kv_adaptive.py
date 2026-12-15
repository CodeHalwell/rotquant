"""Replay identical Qwen attention projections under dense and mixed KV policies.

The optional real input reads the pinned local mixed 4B checkpoint. Without
it the synthetic probe uses the 4B geometry with deterministic random data.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import transformers
from transformers.cache_utils import DynamicLayer

from rotquant.kv_adaptive import AdaptiveKVConfig
from rotquant.kv_cache import KVQuantConfig
from rotquant.kv_runtime import RotatedKVLayer, cache_precision, cache_storage_bytes

PAGE_SIZE = 256
PROBES = 16


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if device.type == "mps":
        torch.mps.synchronize()


def _real_inputs(root, checkpoint):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from scripts.probe_kv_mixed import MANIFEST, TOKEN_DIGEST
    from scripts.probe_kv_qwen35 import DECODE, _calibration, _layer, _prefix, _project
    from scripts.qwen35_mixed_budget import Bank

    tokens, source = _calibration(root)
    if source["token_ids_sha256"] != TOKEN_DIGEST:
        raise ValueError("expected the frozen 4,096+4 calibration tokens")
    with Bank({"w4": checkpoint}, expected={"w4": MANIFEST}) as bank:
        config = qwen.Qwen3_5TextConfig.from_dict(
            json.loads((checkpoint / "config.json").read_text())["text_config"]
        )
        config._attn_implementation = "sdpa"
        rotary = qwen.Qwen3_5TextRotaryEmbedding(config)
        hidden, recurrent = _prefix(bank, config, rotary, tokens)
        layer = _layer(bank, config, 3)
        q, k, v, gate = _project(layer, rotary, hidden, PROBES + DECODE)
        pilot, q = q[:, :, :PROBES], q[:, :, PROBES:]
        gate = gate[:, PROBES:]
        source.update(
            model=bank.manifests["w4"]["base_model"],
            checkpoint="w8mixed_1_step0",
            manifest_sha256=MANIFEST,
            layer_index=3,
            prefix_recurrent_bytes=recurrent,
        )
    return (q, k, v, pilot), source, lambda x: layer.self_attn.o_proj(x * gate)


def _synthetic(prompt, decode):
    generator = torch.Generator().manual_seed(11)
    keys, values = torch.randn(2, 1, 4, prompt + decode, 256, generator=generator)
    queries = torch.randn(1, 16, decode, 256, generator=generator)
    pilot = torch.randn(1, 16, PROBES, 256, generator=generator)
    # Different page energies exercise allocation as well as bit unpacking.
    amp = torch.linspace(0.2, 1.8, prompt + decode)
    values *= amp[:, None]
    return (
        (queries.half(), keys.half(), values.half(), pilot.half()),
        {
            "model": "synthetic",
            "seed": 11,
            "layer_index": 3,
            "value_amplitude": "linear from 0.2 to 1.8",
        },
        None,
    )


def _run(projections, config, page_size):
    query, keys, values, pilot = projections
    prompt = keys.size(2) - query.size(2)
    layer = DynamicLayer() if config is None else RotatedKVLayer(config, page_size)
    cache = SimpleNamespace(layers=[layer])
    device = query.device
    groups = query.size(1) // keys.size(1)
    outputs = []
    _sync(device)
    start = time.perf_counter()
    extra = {"prefill_queries": pilot} if isinstance(config, AdaptiveKVConfig) else {}
    layer.update(keys[:, :, :prompt], values[:, :, :prompt], **extra)
    _sync(device)
    packed_at = time.perf_counter()
    for step, q in enumerate(query.split(1, 2), prompt):
        k, v = layer.update(keys[:, :, step : step + 1], values[:, :, step : step + 1])
        if config is None:
            y = F.scaled_dot_product_attention(
                q, k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
            )
        else:
            y = layer.attend(q, q.size(-1) ** -0.5)
        outputs.append(y.transpose(1, 2).flatten(2))
    _sync(device)
    elapsed = time.perf_counter() - packed_at
    size = cache_storage_bytes(cache, require_device=device.type)
    precision = cache_precision(cache)
    if layer.get_seq_length() != keys.size(2) or size["codes"] != precision["code_bytes"]:
        raise RuntimeError("retained token count or code storage mismatch")
    if isinstance(config, AdaptiveKVConfig):
        bits = precision["code_bits_per_element"]
        if bits is None or bits > config.target_bits:
            raise RuntimeError("adaptive code budget violated")
    return torch.cat(outputs, dim=1).cpu(), {
        "cache_write_seconds": packed_at - start,
        "decode_seconds": elapsed,
        "storage_bytes": size,
        "precision": precision,
    }


def _relative_error(x, y):
    err = ((x.float() - y.float()).square().sum() / y.float().square().sum()).item()
    if not math.isfinite(err):
        raise RuntimeError("invalid attention error")
    return err


@torch.inference_mode()
def benchmark(inputs, device, repeats, page_size=PAGE_SIZE):
    raw, source, project = inputs
    projections = tuple(x.to(device) for x in raw)
    query, keys, _, _ = projections
    options = {
        "group_size": 64,
        "sink_tokens": 4,
        "recent_window": 32,
        "seed": 2 * source["layer_index"],
    }
    policies = {
        "dense": None,
        **{f"k{b}v{b}": KVQuantConfig(bits=b, **options) for b in (4, 3, 2)},
        "content_3.0": AdaptiveKVConfig(target_bits=3, probe_queries=0, **options),
        **{f"adaptive_{b}": AdaptiveKVConfig(target_bits=b, **options) for b in (3.5, 3.0, 2.75)},
    }
    results = {
        name: {"config": asdict(cfg) if cfg else None, "samples": []}
        for name, cfg in policies.items()
    }
    reference = None
    for i in range(repeats + 1):
        order = list(policies)
        if i % 2:
            order.reverse()
        for name in order:
            actual, details = _run(projections, policies[name], page_size)
            row = results[name]
            if i == 0:
                if name == "dense":
                    reference = actual
                row.update(
                    storage_bytes=details["storage_bytes"],
                    precision=details["precision"],
                    attention_relative_mse=_relative_error(actual, reference),
                )
                if project is not None:
                    row["projected_relative_mse"] = _relative_error(
                        project(actual), project(reference)
                    )
            else:
                if (
                    row["storage_bytes"] != details["storage_bytes"]
                    or row["precision"] != details["precision"]
                ):
                    raise RuntimeError("nondeterministic retained cache")
                row["samples"].append(
                    {key: value for key, value in details.items() if key.endswith("_seconds")}
                )
    for row in results.values():
        row["median_cache_write_seconds"] = statistics.median(
            s["cache_write_seconds"] for s in row["samples"]
        )
        row["decode_queries_per_second"] = query.size(2) / statistics.median(
            s["decode_seconds"] for s in row["samples"]
        )
    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(query.device),
        "threads": torch.get_num_threads(),
        "prompt_tokens": keys.size(2) - query.size(2),
        "decode_tokens": query.size(2),
        "dtype": str(query.dtype),
        "page_size": page_size,
        "source": source,
        "scope": "One attention layer. Precomputed FP16 Q/K/V. Dense uses explicit GQA expansion "
        "and SDPA. Timed decode includes appends and attention, excludes projections, "
        "prefill attention and model layers. Retained cache tensor storage only.",
        "timing": "One warm-up per policy, then alternating order and median wall time",
        "results": results,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--synthetic-prompt", type=int, default=8192)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path")
    if bool(args.root) != bool(args.checkpoint):
        parser.error("supply both --root and --checkpoint for the real projection replay")
    if args.repeats <= 0 or args.synthetic_prompt < 64:
        parser.error("need at least one repetition and 64 synthetic prompt tokens")
    torch.set_num_threads(2)
    inputs = (
        _real_inputs(args.root, args.checkpoint)
        if args.root
        else _synthetic(args.synthetic_prompt, 4)
    )
    report = benchmark(inputs, args.device, args.repeats)
    with args.output.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, row in report["results"].items():
        print(
            name,
            row["storage_bytes"]["kv"],
            row["attention_relative_mse"],
            row.get("projected_relative_mse"),
            row["decode_queries_per_second"],
            row["precision"]["key_layer_tokens"],
            row["precision"]["value_layer_tokens"],
        )


if __name__ == "__main__":
    main()
