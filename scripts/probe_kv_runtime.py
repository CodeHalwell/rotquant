"""Offline cache storage and numeric probes. Run as python -m scripts.probe_kv_runtime."""
from __future__ import annotations

import argparse
import inspect
import json
from dataclasses import asdict
from types import SimpleNamespace

import torch
import transformers
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache, DynamicLayer

from rotquant.kv_cache import KVQuantConfig
from rotquant.kv_runtime import RotatedKVLayer, cache_storage_bytes, packed_qwen_cache
from scripts.preflight_packed_validation import tiny_model


def _storage(dense, packed):
    source, candidate = cache_storage_bytes(dense), cache_storage_bytes(packed)
    if source["non_kv"] != candidate["non_kv"]:
        raise RuntimeError("recurrent-state storage changed")
    return {"dense": source, "packed": candidate, "ratio": source["total"] / candidate["total"]}


def _hybrid(model, length, args, config):
    tokens = torch.randint(1, 120, (1, length + args.decode), device=args.device)
    keyword = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"

    def run(cache):
        result = []
        for ids in (tokens[:, :length], *tokens[:, length:].split(1, dim=1)):
            out = model(input_ids=ids, use_cache=True, logits_to_keep=1, **{keyword: cache})
            result.append(out.logits[:, -1].float())
        if int(cache.get_seq_length()) != length + args.decode:
            raise RuntimeError("model did not use the supplied cache")
        return torch.cat(result)

    source = DynamicCache(config=model.config)
    teacher = run(source)
    with packed_qwen_cache(model, config, page_size=args.page_size) as cache:
        candidate = run(cache)
        storage = _storage(source, cache)
    if not torch.isfinite(candidate).all() or not torch.equal(teacher[0], candidate[0]):
        raise RuntimeError("nonfinite decode or prefill drift")
    kl = F.kl_div(candidate[1:].cpu().double().log_softmax(-1),
                  teacher[1:].cpu().double().softmax(-1), reduction="batchmean")
    return {"prompt_tokens": length, "stored_tokens": length + args.decode,
            "prefill_identical": True, "mean_decode_kl": float(kl), "storage_bytes": storage}


def _geometry(length, args, config):
    # Qwen3.5-4B text config: 4 KV heads, 16 query heads and 256 channels.
    # Exercise one full-attention layer, with synthetic post-RoPE projections.
    device = args.device
    keys, values = torch.randn(2, 1, 4, length, 256, device=device, dtype=torch.float16)
    query = torch.randn(1, 16, 1, 256, device=device, dtype=torch.float16)
    source = DynamicLayer()
    source.update(keys, values)
    layer = RotatedKVLayer(config, args.page_size)
    layer.update(keys, values)
    storage = _storage(SimpleNamespace(layers=[source]), SimpleNamespace(layers=[layer]))
    # Dense GQA oracle, without expanding the K/V heads four times.
    scores = query.float().view(1, 4, 4, 256) @ keys.float().transpose(-1, -2)
    expected = ((scores / 16).softmax(-1) @ values.float()).reshape_as(query)
    actual = layer.attend(query, 1 / 16).float()
    error = (expected - actual).square().sum() / expected.square().sum().clamp_min(1e-12)
    if not torch.isfinite(error):
        raise RuntimeError("nonfinite attention error")
    return {"stored_tokens": length, "pages": len(layer.pages),
            "relative_attention_mse": float(error), "storage_bytes": storage}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--geometry-lengths", type=int, nargs="+", default=[512, 2048, 8192])
    parser.add_argument("--page-size", type=int, default=256)
    parser.add_argument("--bits", type=int, choices=range(2, 9), default=4)
    parser.add_argument("--decode", type=int, default=4)
    parser.add_argument("--real-root", help="Use only the verified local W4/V6 layer-3 CPU probe")
    args = parser.parse_args()
    if min(*args.lengths, *args.geometry_lengths, args.page_size, args.decode) <= 0:
        parser.error("all lengths, page size and decode count must be positive")
    torch.manual_seed(0)
    if args.real_root:
        from pathlib import Path

        from scripts.probe_kv_qwen35 import real_layer

        if args.device != "cpu":
            parser.error("the local checkpoint probe requires CPU")
        report = {"device": "cpu", "threads": 2, "torch": torch.__version__,
                  "transformers": transformers.__version__,
                  "measurement": "retained cache tensor storage bytes by layer, excluding temporaries",
                  "real_layer": real_layer(Path(args.real_root).expanduser(), args.page_size)}
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    cfg = KVQuantConfig(bits=args.bits, sink_tokens=4, recent_window=32)
    model = tiny_model(device=args.device, dtype=torch.float16)
    report = {
        "measurement": "retained tensor storage bytes, excluding allocator and temporary memory",
        "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
        "seed": 0, "dtype": "float16", "page_size": args.page_size, "config": asdict(cfg),
        "random_two_layer_hybrid": [_hybrid(model, n, args, cfg) for n in args.lengths],
        "synthetic_one_full_attention_layer_4b_shape": [
            _geometry(n, args, cfg) for n in args.geometry_lengths],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
