"""Resident, unquantised Qwen3.5-4B text control for Qwen4's short CUDA speed test.

Stage the public snapshot outside the offline benchmark process:

    from huggingface_hub import snapshot_download
    from scripts.qwen35_half_speed import MODEL, REVISION, SHARDS
    snapshot_download(MODEL, revision=REVISION, allow_patterns=["config.json", *SHARDS],
                      local_dir="/content/rq40/q35", token=False)

    python -m scripts.qwen35_half_speed --model /content/rq40/q35 \
        --records /content/rq40/r5/records.json --dtype bf16 --output /content/rq40/q35.json

Use --paired to time standard, fused, fused, standard on the same loaded model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import torch

from scripts.native_hashing import digest
from scripts.prepare_qwen35_trit_t4 import SHARDS

MODEL = "unsloth/Qwen3.5-4B"
REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"
PARAMETERS = 4_205_751_296
PREFIX = "model.language_model."
PROMPT, UPDATES = 128, 32
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
# SHA256 of the compact JSON ID list from the original Qwen3.5 seed-zero C4
# data.json, calibration document 0. Qwen4's row 15 has the same first 128 IDs.
PROMPT_SHA = "80b502aa301ab81cf3cc9424a7dab05f20458d74b47ed4e11a0100789f2dfb46"


def _prompt(path):
    first = json.loads(path.read_bytes())[0]
    ids = first["ids"]
    checksum = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    if (first["split"], first["row"], len(ids), checksum) != (
        "calibration",
        15,
        PROMPT,
        PROMPT_SHA,
    ):
        raise ValueError("Expected the frozen Qwen3.5 and Qwen4 calibration prompt")
    return torch.tensor(ids, dtype=torch.long)


def _weights(root, device, dtype):
    from safetensors import safe_open

    state, formats = {}, Counter()
    for name, expected in SHARDS.items():
        path = root / name
        if digest(path) != expected:
            raise ValueError(f"Unexpected public shard digest for {name}")
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():  # noqa: SIM118 - safe_open exposes keys, not iteration
                if not key.startswith(PREFIX):
                    continue
                relative = key.removeprefix(PREFIX)
                source = handle.get_tensor(key)
                if relative in state or not source.is_floating_point():
                    raise ValueError(f"Unexpected decoder tensor {key}")
                formats[str(source.dtype)] += source.numel()
                state[relative] = source.to(device=device, dtype=dtype)
    return state, dict(formats)


def _load(root, device, dtype):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    cfg = Qwen3_5TextConfig(**json.loads((root / "config.json").read_bytes())["text_config"])
    cfg.dtype = dtype
    cfg._attn_implementation = "sdpa"
    if not cfg.tie_word_embeddings:
        raise ValueError("Expected the tied Qwen3.5 vocabulary")
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    weights, formats = _weights(root, device, dtype)
    model.model.load_state_dict(weights, strict=True, assign=True)
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg).to(device)
    model.lm_head.weight = model.model.embed_tokens.weight
    if sum(t.numel() for t in model.parameters()) != PARAMETERS:
        raise ValueError("Wrong text parameter count")
    if any(t.device != device for t in (*model.parameters(), *model.buffers())):
        raise ValueError("Expected all text weights and buffers on the requested device")
    return model.eval(), formats


def _cache(cache, config, length, device):
    if len(cache.layers) != config.num_hidden_layers or int(cache.get_seq_length()) != length:
        raise ValueError("Wrong final cache length or layer count")
    kv, recurrent = [], []
    for layer, kind in zip(cache.layers, config.layer_types, strict=True):
        if kind == "linear_attention" and not hasattr(layer, "get_seq_length"):
            # Older Transformers tracks recurrent state without a token counter.
            # The full-attention KV layers below still verify the exact length.
            if not layer.has_previous_state[0]:
                raise ValueError("Missing recurrent cache state")
        elif int(layer.get_seq_length()) != length:
            raise ValueError("Cache failed to advance")
        if kind == "linear_attention":
            recurrent.extend((layer.conv_states[0], layer.recurrent_states[0]))
        else:
            if layer.keys.size(-2) != length or layer.values.size(-2) != length:
                raise ValueError("Wrong cached KV length")
            kv.extend((layer.keys, layer.values))
    if any(t.device != device or not t.numel() for t in kv + recurrent):
        raise ValueError("Missing or offloaded cache state")
    return {
        "length": length,
        "kv_layers": len(kv) // 2,
        "recurrent_layers": len(recurrent) // 2,
        "kv_tensor_bytes": sum(t.nbytes for t in kv),
        "recurrent_tensor_bytes": sum(t.nbytes for t in recurrent),
    }


def _forward(model, ids, cache=None, *, cache_argument="cache"):
    out = model(input_ids=ids[None], use_cache=True, logits_to_keep=0, **{cache_argument: cache})
    updated = getattr(out, cache_argument, None)
    if updated is None or (cache is not None and updated is not cache):
        raise RuntimeError("Missing or replaced decoder cache")
    if (
        out.logits.shape != (1, len(ids), model.config.vocab_size)
        or out.logits.device != ids.device
    ):
        raise RuntimeError("Expected resident full-vocabulary logits")
    return out.logits[0].float(), updated


def _generate(model, prompt):
    from rotquant.eval.kv_cache import _decode_parameters

    # Resolve Transformers' cache keyword outside both timed regions.
    cache_argument, _ = _decode_parameters(model)
    # Same timed boundaries as qwen4_full_metrics._generate. Keep predictions
    # for finite checks after timing, without a host sync on every token.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    logits, cache = _forward(model, prompt, cache_argument=cache_argument)
    torch.cuda.synchronize()
    split = time.perf_counter()
    tokens, predictions = [], [logits]
    for _ in range(UPDATES):
        token = logits[-1].argmax().reshape(1)
        tokens.append(token)
        logits, cache = _forward(model, token, cache, cache_argument=cache_argument)
        predictions.append(logits)
    torch.cuda.synchronize()
    end = time.perf_counter()
    peak = torch.cuda.max_memory_allocated()
    if not torch.stack([torch.isfinite(t).all() for t in predictions]).all():
        raise RuntimeError("Nonfinite generation logits")
    generated = torch.cat(tokens)
    if generated.min() < 0 or generated.max() >= model.config.vocab_size:
        raise RuntimeError("Invalid generated token ID")
    return {
        "prefill_seconds": split - start,
        "decode_seconds": end - split,
        "prefill_tokens_per_second": len(prompt) / (split - start),
        "decode_tokens_per_second": UPDATES / (end - split),
        "peak_allocated_bytes": peak,
        "generated_ids": generated.tolist(),
        "cache": _cache(cache, model.config, len(prompt) + UPDATES, prompt.device),
    }


def _timing(model, prompt):
    warm = _generate(model, prompt)
    rounds = [_generate(model, prompt) for _ in range(3)]
    return {
        "scope": "Batch one, fresh cache, all prompt logits, greedy argmax plus "
        "one cached forward per update, ignoring EOS. Logits retained for finite checks.",
        "prompt_tokens": len(prompt),
        "updates": UPDATES,
        "warmup_requests": 1,
        "identical_tokens": all(r["generated_ids"] == warm["generated_ids"] for r in rounds),
        "rounds": rounds,
        **{
            f"median_{phase}_tokens_per_second": statistics.median(
                run[f"{phase}_tokens_per_second"] for run in rounds
            )
            for phase in ("prefill", "decode")
        },
    }


@contextmanager
def _accelerated():
    """Scope the step to Qwen3.5's module-level dispatch in Transformers 5.27.1."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from scripts import qwen4_speed_recurrent as step

    original = qwen.torch_recurrent_gated_delta_rule
    counts = {"fused": 0, "fallback": 0}

    @wraps(original)
    def dispatch(
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        args = query, key, value, g, beta, initial_state
        if (
            kwargs.get("cu_seqlens") is None
            and kwargs.get("seq_idx") is None
            and step._supported(*args)
        ):
            result = step._launch(*args, output_final_state, use_qk_l2norm_in_kernel)
            counts["fused"] += 1
            return result
        counts["fallback"] += 1
        return original(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    qwen.torch_recurrent_gated_delta_rule = dispatch
    try:
        yield counts
    finally:
        qwen.torch_recurrent_gated_delta_rule = original


def _fast_timing(model, prompt):
    with _accelerated() as counts:
        timing = _timing(model, prompt)
    per_request = model.config.layer_types.count("linear_attention") * UPDATES
    expected = per_request * (timing["warmup_requests"] + len(timing["rounds"]))
    if not expected or counts["fused"] != expected or counts["fallback"]:
        raise RuntimeError(
            f"Expected {expected} Triton recurrence calls without fallback: {counts}"
        )
    timing["recurrent_dispatch"] = {
        "backend": "scripts.qwen4_speed_recurrent",
        "includes_warmup": True,
        "expected_per_request": per_request,
        **counts,
    }
    return timing


def _paired(model, prompt):
    """Counterbalance order without a second weight load or a shared generation cache."""
    order = ("reference", "triton", "triton", "reference")
    batches = []
    for label in order:
        timing = (_timing if label == "reference" else _fast_timing)(model, prompt)
        if not timing["identical_tokens"]:
            raise RuntimeError("Greedy tokens changed within a timing batch")
        print(label, timing["median_decode_tokens_per_second"], flush=True)
        batches.append(timing)
    summary = {}
    for name in ("reference", "triton"):
        runs = [b for label, b in zip(order, batches, strict=True) if label == name]
        summary[name] = {
            phase: statistics.median(
                row[f"{phase}_tokens_per_second"] for batch in runs for row in batch["rounds"]
            )
            for phase in ("prefill", "decode")
        }
    ids = [tuple(r["generated_ids"]) for b in batches for r in b["rounds"]]
    return {
        "order": order,
        "batches": batches,
        "median_tokens_per_second": summary,
        "all_tokens_equal": len(set(ids)) == 1,
    }


@torch.inference_mode()
def run(model, records, dtype, output, *, fast_recurrent=False, paired=False):
    import transformers

    if fast_recurrent and paired:
        raise ValueError("Choose paired comparison or a single run")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not torch.cuda.is_available() or (dtype == "bf16" and not torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA with the requested precision is required")
    device = torch.device("cuda", torch.cuda.current_device())
    prompt = _prompt(records).to(device)
    before = torch.cuda.memory_allocated()
    resident, formats = _load(model, device, DTYPES[dtype])
    report = {
        "model": MODEL,
        "revision": REVISION,
        "scope": "Official Transformers Qwen3_5ForCausalLM, text only, tied head, no offload",
        "dtype": dtype,
        "attention": resident.config._attn_implementation,
        "shards": SHARDS,
        "config_sha256": digest(model / "config.json"),
        "source_parameter_counts": formats,
        "parameters": PARAMETERS,
        "parameter_bytes": sum(t.nbytes for t in resident.parameters()),
        "resident_bytes": torch.cuda.memory_allocated() - before,
        "prompt_ids_sha256": PROMPT_SHA,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "transformers": transformers.__version__,
    }
    if paired:
        report["paired"] = _paired(resident, prompt)
    else:
        report["timing"] = (_fast_timing if fast_recurrent else _timing)(resident, prompt)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print("saved", output, digest(output), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "records", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--paired", action="store_true")
    modes.add_argument(
        "--fast-recurrent", action="store_true", help="Use the Triton one-token DeltaNet recurrence"
    )
    run(**vars(parser.parse_args()))
