"""Exercise the joint optimiser on a seeded, offline two-block Qwen3.5 fixture.

This is an integration check. The synthetic model includes deliberately sparse
groups to exercise entropy coding, and its permissive gate has no relevance to
the language quality of a trained model.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from rotquant.auto import CompressionConfig, compress
from rotquant.checkpoint import load_packed_model, verify_checkpoint
from rotquant.entropy_linear import EntropyLinear, entropy_replay

_LENGTHS = {"calibration": 64, "selection": 64, "test": 64, "long_test": 128}


def _fixture(root):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=257,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=256,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=256,
        pad_token_id=0,
    )
    source = root / "source"
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(104)
        model = Qwen3_5ForCausalLM(config).eval()
        # At these small dimensions the code tables can exceed random trit savings.
        # Leave the other projections dense to exercise the competing raw format.
        model.model.layers[0].mlp.down_proj.weight.view(256, 4, 128)[:, 1::2].zero_()
        model.save_pretrained(source)
    backend = Tokenizer(models.WordLevel({f"t{i:03d}": i for i in range(257)}, unk_token="t000"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="t000",
        pad_token="t000",
        bos_token="t001",
        eos_token="t256",
    )
    tokenizer.save_pretrained(source)
    generator = torch.Generator().manual_seed(71)
    ids = {name: torch.randint(2, 256, (1, n), generator=generator) for name, n in _LENGTHS.items()}
    data = root / "documents.jsonl"
    with data.open("x", encoding="utf-8") as stream:
        for name, tokens in ids.items():
            text = " ".join(f"t{i:03d}" for i in tokens[0].tolist())
            if tokenizer.encode(text, add_special_tokens=False) != tokens[0].tolist():
                raise RuntimeError("fixture token IDs failed to round trip")
            stream.write(json.dumps({"split": name, "text": text}) + "\n")
    return source, data, ids


def _settings(device):
    return CompressionConfig(
        joint=True,
        bits=("ternary", 4, 5),
        group_size=128,
        ternary_blocks=(128,),
        refine_sites=2,
        rotation_trials=1,
        qat_steps=2,
        rate_steps=1,
        kv_cache="auto",
        vocabulary="keep",
        target_device=device,
        dtype="float16",
        seed=0,
        history=False,
        block_trials=3,
        max_trials=4,
        compute_budget=600,
        calibration_tokens=64,
        context_length=128,
        eval_length=128,
        max_ppl_increase=1.0,  # Synthetic integration fixture only.
        max_bytes=16_000_000,
    )


def _cached_logits(model, ids, layers):
    from rotquant.eval.kv_cache import _decode_parameters, _output_cache
    from rotquant.kv_adaptive import AdaptiveKVConfig
    from rotquant.kv_runtime import packed_qwen_cache

    policy = AdaptiveKVConfig(target_bits=3.0, group_size=64, sink_tokens=4, recent_window=32)
    cache_argument, _ = _decode_parameters(model)
    mask = torch.ones_like(ids)
    with packed_qwen_cache(model, policy) as cache:
        rows = []
        dispatch = {}
        start = 0
        for phase, stop in (("prefill", ids.size(1) - 1), ("decode", ids.size(1))):
            output = model(
                input_ids=ids[:, start:stop],
                attention_mask=mask[:, :stop],
                use_cache=True,
                **{cache_argument: cache},
            )
            if _output_cache(output) is not cache:
                raise RuntimeError("model did not preserve adaptive cache")
            rows.append(output.logits[0, -1].float())
            dispatch[phase] = {name: layer.last_backend for name, layer in layers.items()}
            start = stop
    return torch.stack(rows), dispatch


@torch.no_grad()
def _reload(path, lock, report, ids, device):
    directory = path / report.get("diagnostic_artifact", "model")
    manifest = verify_checkpoint(directory, expected_manifest_sha256=lock["manifest_sha256"])
    actual = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())
    if actual != report["export"]["artifact_bytes"]:
        raise RuntimeError("checkpoint size mismatch")
    model = load_packed_model(directory, device=device, dtype="float16", fallback=False).eval()
    layers = {n: m for n, m in model.named_modules() if isinstance(m, EntropyLinear)}
    if manifest["format_version"] != 5 or not layers:
        raise RuntimeError("synthetic sparse fixture did not select a v5 entropy projection")
    if {m["name"] for m in manifest["entropy_modules"]} != set(layers):
        raise RuntimeError("entropy projection set changed on reload")
    if any(layer.fallback or layer._fp_cache is not None for layer in layers.values()):
        raise RuntimeError("reloaded entropy projections retained a dense screening cache")
    ids = ids.to(device)
    logits = model(input_ids=ids, use_cache=False).logits
    nll = F.cross_entropy(logits[0, :-1].float(), ids[0, 1:], reduction="none")
    ppl = math.exp(nll.double().mean().item())
    if not math.isclose(ppl, report["held_out"]["test"]["ppl"], rel_tol=1e-5):
        raise RuntimeError("reloaded test perplexity differs from held-out report")
    with entropy_replay():
        replay, replay_dispatch = _cached_logits(model, ids, layers)
    native, native_dispatch = _cached_logits(model, ids, layers)
    if device == "cuda":
        for phase, expected in (("prefill", "cuda_replay"), ("decode", "cuda_fused")):
            if set(native_dispatch[phase].values()) != {expected}:
                raise RuntimeError(f"expected native {phase} dispatch through {expected}")
        if set(replay_dispatch["decode"].values()) != {"cuda_replay"}:
            raise RuntimeError("CUDA replay was not exercised")
    for name, layer in layers.items():
        model.set_submodule(name, layer.restore())
    portable, _ = _cached_logits(model, ids, {})
    if not torch.isfinite(native).all() or not torch.equal(replay, portable):
        raise RuntimeError(
            "entropy replay differs from restored packed weights or nonfinite decode"
        )
    delta = (native - portable).abs()
    return {
        "format_version": manifest["format_version"],
        "artifact_bytes": actual,
        "test_ppl": ppl,
        "entropy_tensor_bytes": {n: m.nbytes for n, m in layers.items()},
        "replay_dispatch": replay_dispatch,
        "native_dispatch": native_dispatch,
        "replay_exact": True,
        "native_max_abs": delta.max().item(),
        "native_decode_mae": delta[1].mean().item(),
        "native_decode_top1_match": bool(native[1].argmax() == portable[1].argmax()),
    }


def _run_one(root, name, source, data, ids, settings, progress):
    path = root / name
    report = compress(
        source,
        data=data,
        settings=settings,
        output_dir=path,
        cache_dir=root / "bank",
        local_files_only=True,
        keep_rejected=name == "warm",
        progress=progress,
    )
    expected = ("regression_only", False) if name == "warm" else ("passed", True)
    if (report["status"], report["qualified"]) != expected:
        raise RuntimeError(f"synthetic integration failed, see {path / 'report.json'}")
    runtime = report["runtime"]
    if (
        runtime["policy"] != "adaptive"
        or not runtime["passes_cache"]
        or runtime["packed_tokens"] != _LENGTHS["long_test"] - 36
    ):
        raise RuntimeError("missing paired adaptive KV measurement")
    lock = json.loads((path / "selection-lock.json").read_text())
    result = {
        k: report[k]
        for k in (
            "status",
            "environment",
            "settings",
            "source_hash",
            "calibration_key",
            "dataset",
            "calibration",
            "projections",
            "costs",
            "scores",
            "block_search",
            "trials",
            "export",
            "held_out",
            "holdout",
            "fidelity",
            "paired_quality",
            "cache_fidelity",
            "cache_plan",
            "cache_trials",
            "estimated_serving_bytes",
            "baseline",
            "runtime",
            "seconds",
        )
    }
    result["locked_recipe"] = lock["recipe"]
    result["reload"] = _reload(path, lock, report, ids["test"], settings.target_device)
    return result


def run(output_dir: Path, *, device: str, warm: bool = False, progress=print):
    if device not in ("cpu", "cuda"):
        raise ValueError("choose cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    source, data, ids = _fixture(root)
    settings = _settings(device)
    summary = {
        "scope": "Seeded two-block synthetic Qwen3.5 with alternate 128-wide groups zeroed "
        "in layer 0 MLP down. Integration only. The deliberately loose 100% PPL threshold "
        "does not qualify a trained model.",
        "status": "running",
    }
    try:
        cold = summary["cold"] = _run_one(root, "cold", source, data, ids, settings, progress)
        if warm:
            cached = summary["warm"] = _run_one(root, "warm", source, data, ids, settings, progress)
            if (
                cold["locked_recipe"] != cached["locked_recipe"]
                or not cached["calibration"]["sample_reused"]
                or cached["calibration"]["fitted"] != 0
                or not cached["calibration"]["reused"]
                or cached["scores"]["computed"] != 0
            ):
                raise RuntimeError("warm run missed reuse or changed its selection")
        summary["status"] = "passed"
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--warm", action="store_true", help="repeat and verify fit reuse")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    summary = run(
        args.output_dir, device=args.device, warm=args.warm, progress=lambda s: print(s, flush=True)
    )
    print(json.dumps(summary["cold"]["reload"], indent=2))
    print("Saved", args.output_dir / "summary.json")
