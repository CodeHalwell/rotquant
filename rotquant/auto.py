"""Fit rotated projections once, reallocate within a budget, verify a locked export."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .auto_calibration import fit_table, model_digest
from .auto_eval import PrefixReplay, evaluate, make_splits
from .auto_runtime import probe_runtime
from .auto_search import fingerprint, initial_plan, rank_trials, recipe_id, search, shortlist, size
from .checkpoint import (
    _resolve_model_class,
    load_packed_model,
    save_packed_checkpoint,
    verify_checkpoint,
)

_PROTOCOL = "rotquant-compress-v1"
_EVALUATION = "rotquant-confirmation-v1"


@dataclass(frozen=True)
class CompressionConfig:
    """PPL increases are fractions. Sizes are bytes and durations are seconds."""

    max_ppl_increase: float = 0.02
    teacher_top_k: int = 64
    max_teacher_kl: float | None = None
    min_top1_agreement: float | None = None
    max_cache_kl: float = 0.02
    min_cache_top1: float | None = None
    max_bytes: int | None = None
    max_vram: int | None = None
    workspace_bytes: int = 256 * 1024**2
    target_device: str = "auto"
    dtype: str = "float16"
    context_length: int = 2048
    kv_cache: str = "auto"
    compute_budget: float = 3600.0
    bits: tuple[int | str, ...] = (3, 4, 5, 6)
    ternary_blocks: tuple[int, ...] = (1024,)
    method: str = "rtn"
    vocabulary: str = "auto"
    seed: int = 0
    group_size: int = 128
    calibration_tokens: int = 128
    eval_length: int = 512
    max_trials: int = 8
    block_trials: int = 0
    rotation_trials: int = 2
    refine_sites: int = 4
    refit: bool = False
    joint: bool = False
    qat_steps: int = 4
    entropy_beta: float = 0.01
    rate_steps: int = 2
    rate_lambda: float = 1.0
    history: bool = True
    prefix_cache_bytes: int = 256 * 1024**2
    objective: str = "smallest"
    vision_bits: int | None = None
    prior_checkpoint: str | None = None
    prior_sha256: str | None = None
    vision_w3_mlps: int = 0
    reuse_text: str | None = None
    repetition_tokens: int | None = None

    def __post_init__(self):
        for field in ("max_teacher_kl", "min_top1_agreement", "max_cache_kl", "min_cache_top1"):
            value = getattr(self, field)
            if value is None and field != "max_cache_kl":
                continue
            if (type(value) not in (float, int) or not math.isfinite(value) or value < 0
                    or (field.startswith("min_") and value > 1)):
                raise ValueError(f"invalid {field}")
        if type(self.teacher_top_k) is not int or self.teacher_top_k < 1:
            raise ValueError("invalid teacher_top_k")
        if type(self.joint) is not bool:
            raise ValueError("joint must be boolean")
        if (
            type(self.vision_w3_mlps) is not int
            or self.vision_w3_mlps < 0
            or (self.vision_w3_mlps and self.vision_bits != 4)
        ):
            raise ValueError("vision_w3_mlps requires W4 vision and a nonnegative integer")
        if self.reuse_text is not None and (
            not self.joint or self.max_bytes is None or self.max_trials != 1
        ):
            raise ValueError("reuse_text requires a capped joint run with max_trials=1")
        if self.vision_bits is not None and (
            not self.joint
            or type(self.vision_bits) is not int
            or self.vision_bits not in (4, 5, 6, 8)
        ):
            raise ValueError("vision_bits requires joint compression and W4, W5, W6 or W8")
        if self.prior_checkpoint is not None or self.prior_sha256 is not None:
            import re

            if not (
                self.joint
                and self.prior_checkpoint
                and re.fullmatch("[a-f0-9]{64}", self.prior_sha256 or "")
            ):
                raise ValueError(
                    "a prior requires joint compression, a checkpoint and its manifest SHA-256"
                )
            object.__setattr__(self, "prior_checkpoint", str(self.prior_checkpoint))
        if self.objective == "quality" and self.max_bytes is None:
            raise ValueError("quality search requires max_bytes")
        for field in ("qat_steps", "rate_steps"):
            if type(getattr(self, field)) is not int or getattr(self, field) < 0:
                raise ValueError(f"invalid {field}")
        for field in ("entropy_beta", "rate_lambda"):
            value = getattr(self, field)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {field}")
        if self.joint:
            if self.group_size != 128:
                raise ValueError("joint compression requires group_size=128")
            if "ternary" not in self.bits:
                object.__setattr__(self, "bits", ("ternary", *self.bits))
        for field, choices in {
            "objective": ("smallest", "quality"),
            "target_device": ("auto", "cpu", "cuda", "mps"),
            "kv_cache": ("auto", "fp16", "k4v4", "adaptive"),
            "method": ("rtn", "gptq"),
            "vocabulary": ("auto", "keep", "4", "5", "6", "8", "ternary"),
            "dtype": ("float16", "bfloat16", "float32"),
        }.items():
            if getattr(self, field) not in choices:
                raise ValueError(f"invalid {field}, expected one of {choices}")
        for field in (
            "context_length",
            "eval_length",
            "max_trials",
            "rotation_trials",
            "group_size",
            "calibration_tokens",
            "seed",
            "refine_sites",
            "workspace_bytes",
            "prefix_cache_bytes",
            "max_bytes",
            "max_vram",
        ):
            value = getattr(self, field)
            if field in {"max_bytes", "max_vram"} and value is None:
                continue
            min_value = int(
                field not in {"seed", "refine_sites", "workspace_bytes", "prefix_cache_bytes"}
            )
            if type(value) is not int or value < min_value:
                raise ValueError(f"invalid {field}")
        if min(self.eval_length, self.context_length) < 8:
            raise ValueError("context_length and eval_length must be >= 8")
        if self.repetition_tokens is not None and (
            type(self.repetition_tokens) is not int
            or (self.repetition_tokens != 0 and not 64 <= self.repetition_tokens < self.context_length)
        ):
            raise ValueError("repetition_tokens must be 0 or at least 64 and below context_length")
        if type(self.block_trials) is not int or self.block_trials < 0 or self.block_trials == 1:
            raise ValueError("block_trials must be zero or at least two")
        for value in (self.max_ppl_increase, self.compute_budget):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("quality and compute budgets must be finite and positive")
        if (
            not self.bits
            or any(b != "ternary" and (type(b) is not int or not 1 <= b <= 8) for b in self.bits)
            or len(set(self.bits)) != len(self.bits)
        ):
            raise ValueError("bits must be distinct integers from 1 to 8 or ternary")
        if (
            not self.ternary_blocks
            or any(type(b) is not int or b <= 0 or b & (b - 1) for b in self.ternary_blocks)
            or len(set(self.ternary_blocks)) != len(self.ternary_blocks)
        ):
            raise ValueError("ternary_blocks must be distinct powers of two")
        if not self.scalar_bits and (self.refit or self.method == "gptq"):
            raise ValueError("GPTQ and Hessian refit require scalar alternatives")

    @property
    def scalar_bits(self):
        return tuple(b for b in self.bits if b != "ternary")

    @property
    def ternary_vocab(self):
        return self.vocabulary == "ternary" or (
            self.vocabulary == "auto" and "ternary" in self.bits and not self.joint
        )


class _Expired(Exception):
    pass


def _write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "value"
        staged.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        os.replace(staged, path)


def _device(target):
    if target == "auto":
        if torch.cuda.is_available():
            target = "cuda"
        else:
            target = "mps" if torch.backends.mps.is_available() else "cpu"
    if target == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if target == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable")
    return torch.device(target)


def _source_sizes(model_id, revision, local_files_only):
    """Read published source totals without fetching model shards."""
    from huggingface_hub import model_info

    if Path(model_id).is_dir():
        index = Path(model_id) / "model.safetensors.index.json"
        if index.is_file():
            total = json.loads(index.read_text()).get("metadata", {}).get("total_size")
            if type(total) in (int, float) and total > 0 and total == int(total):
                return {"source_bytes": int(total)}
        return {}
    if local_files_only:
        return {}

    try:
        published = model_info(
            str(model_id), revision=revision, timeout=10, expand=["safetensors"]
        ).safetensors
    except OSError:
        return {}
    if not published or not published.parameters:
        return {}
    widths = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}
    counts = published.parameters
    if not counts.keys() <= widths.keys():
        return {}
    return {
        "source_parameters": sum(counts.values()),
        "source_bytes": sum(widths[k] * n for k, n in counts.items()),
    }


def _load(source, revision, local_files_only, settings, device):
    from transformers import AutoConfig, AutoTokenizer

    opts = {"revision": revision, "local_files_only": local_files_only, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(source, **opts)
    if getattr(config, "quantization_config", None) or config.is_encoder_decoder:
        raise ValueError("expected a dense decoder checkpoint")
    opts["revision"] = getattr(config, "_commit_hash", None) or revision
    loader = "multimodal_lm" if getattr(config, "vision_config", None) else "causal_lm"
    processor = None
    if loader == "multimodal_lm":
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(source, **opts)
        tokenizer = processor.tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(source, **opts)
    model = _resolve_model_class(config, loader).from_pretrained(
        source, config=config, dtype=getattr(torch, settings.dtype), use_safetensors=True, **opts
    )
    model.eval().to(device=device)
    save_options = {
        "base_model": str(source),
        "base_model_revision": opts["revision"],
        "tokenizer": tokenizer,
        "processor": processor,
        "model_loader": loader,
    }
    return model, save_options


def _split_metadata(rows, documents):
    from .auto_eval import _digest

    return {
        name: {
            "lengths": [x.numel() for x in items],
            "documents": documents[name],
            "windows": [_digest(x).hex() for x in items],
            "digest": fingerprint([x.tolist() for x in items]),
        }
        for name, items in rows.items()
    }


def _data(tokenizer, data, smoke, settings, check, holdout_data=None, *, development_only=False):
    from .auto_eval import _digest, confirmation_windows, token_splits

    documents = {}
    length = min(settings.eval_length, settings.context_length)
    separate = development_only or holdout_data is not None
    if isinstance(data, dict):
        rows = token_splits(data, length, len(tokenizer), development_only=separate)
        documents = {name: [_digest(x).hex() for x in split] for name, split in rows.items()}
        dataset = "pretokenized"
    elif data is None and not smoke:
        from .auto_eval import WIKITEXT_REVISION, wikitext_splits

        rows = wikitext_splits(
            tokenizer, context_length=length, seed=settings.seed, check_budget=check,
            document_ids=documents, development_only=separate,
        )
        dataset = "Salesforce/wikitext:wikitext-2-raw-v1@" + WIKITEXT_REVISION
    else:
        rows = make_splits(
            tokenizer, data=Path(data) if data else None, context_length=length, seed=settings.seed,
            document_ids=documents, development_only=separate,
        )
        dataset = "smoke" if smoke else "user"
    if holdout_data is not None and not development_only and not Path(holdout_data).is_dir():
        holdouts, identities = confirmation_windows(
            tokenizer, holdout_data, context_length=length, seed=settings.seed, check_budget=check
        )
        rows = token_splits({**rows, **holdouts}, length, len(tokenizer))
        documents.update(identities)
    return rows, {
        "source": dataset,
        "holdout_source": str(holdout_data) if holdout_data is not None else dataset,
        "splits": _split_metadata(rows, documents),
    }


def _reserve_confirmation(tokenizer, rows, dataset, settings, check, ledger, run_id, development):
    """Choose exactly one unused batch in filename order, before any teacher scoring."""
    from .auto_eval import confirmation_windows, token_splits
    from .eval.holdouts import claim_holdout

    splits = dataset["splits"]
    pending = Path(dataset["holdout_source"]) if "test" not in splits else None
    queued = pending is not None and pending.is_dir()
    if queued:
        paths = sorted(
            p for p in pending.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".txt", ".jsonl"}
        )
    else:
        paths = [pending]
    for index, path in enumerate(paths):
        if path is not None:
            check()
            length = min(settings.eval_length, settings.context_length)
            batch, ids = confirmation_windows(
                tokenizer, path, context_length=length, seed=settings.seed, check_budget=check
            )
            info = _split_metadata(batch, ids)
            if queued and any(
                development.intersection(split[field])
                for split in info.values() for field in ("documents", "windows")
            ):
                continue
            token_splits({**rows, **batch}, length, len(tokenizer))
        else:
            info = splits
        receipt = claim_holdout(
            ledger, development=development, run_id=run_id, skip_reused=queued,
            confirmation=info["test"]["documents"] + info["long_test"]["documents"],
            windows=info["test"]["windows"] + info["long_test"]["windows"],
        )
        if queued and not receipt["fresh"]:
            continue
        if path is not None:
            rows.update(batch)
            splits.update(info)
        if queued:
            receipt.update(batch=str(path.resolve()), skipped_batches=index)
        return receipt
    return {"status": "exhausted", "fresh": False, "skipped_batches": len(paths)}


def _replay_digest(path, lock, selection_digest, artifact_bytes, check):
    """Bind an independent export to exactly the same weights and inference metadata."""
    manifest = verify_checkpoint(path, expected_manifest_sha256=lock["manifest_sha256"])
    # Every valid export has a fresh UUID. Safetensors also serializes its metadata
    # map in arbitrary key order. Normalize only these differences for replay.
    manifest.pop("generation_id", None)
    for name in (manifest["model_state"], manifest["packed_state"]):
        with (path / name).open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= 100_000_000:
                raise ValueError("invalid safetensors header length")
            header = json.loads(stream.read(length))
            digest = hashlib.sha256(fingerprint(header).encode("ascii"))
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                check()
                digest.update(block)
        manifest["files_sha256"][name] = digest.hexdigest()
    payload = [
        "rotquant-selection-v1", lock["source_hash"], lock["calibration_key"],
        selection_digest, lock["recipe"], lock["cache_policy"], artifact_bytes, manifest,
    ]
    if "repetition_digest" in lock:
        payload.append(lock["repetition_digest"])
    return fingerprint(payload)


def _identity(model, settings, source_hash, dataset):
    import transformers

    device = next(model.parameters()).device
    environment = {
        "device": str(device),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "dtype": settings.dtype,
        "attention": getattr(model.config, "_attn_implementation", None),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    if device.type == "cuda":
        environment.update(
            gpu=torch.cuda.get_device_name(device),
            cuda=torch.version.cuda,
        )
        for flag in (
            "fp16_reduced_precision_reduction",
            "bf16_reduced_precision_reduction",
            "fp16_reduced_precision_reduction_split_k",
            "bf16_reduced_precision_reduction_split_k",
            "fp16_accumulation",
        ):
            environment[flag] = getattr(torch.backends.cuda.matmul, "allow_" + flag, None)
    # Only biased projections need fresh scores. Keep the old identity for
    # bias-free models so their existing calibration banks remain reusable.
    if any(isinstance(m, torch.nn.Linear) and m.bias is not None for m in model.modules()):
        environment["projection_metric"] = "bias-free-energy-v1"
    base = fingerprint([_PROTOCOL, environment, source_hash])
    key = fingerprint(
        [
            base,
            settings.seed,
            settings.calibration_tokens,
            dataset["splits"]["calibration"]["digest"],
        ]
    )
    return environment, base, key


def _vocabulary(model, settings, cache, check, *, base=None, progress=lambda _: None):
    from .vocabulary import (
        VocabularyConfig,
        install_packed_vocabulary,
        quantize_vocabulary,
        tied_modules,
    )

    if settings.prior_checkpoint:
        from .auto_prior import prior_vocabulary

        check()
        return prior_vocabulary(settings.prior_checkpoint, settings.prior_sha256, model, settings)
    if settings.vocabulary == "keep":
        return {"mode": "keep", "packed_bytes": 0}
    if settings.ternary_vocab:
        from .trit_vocab import eligible_vocabulary, pack_vocabulary

        _, reason = eligible_vocabulary(model, required=settings.vocabulary == "ternary")
        if reason:
            return {"mode": "keep", "reason": reason, "packed_bytes": 0}
        return pack_vocabulary(
            model,
            block=settings.ternary_blocks[0],
            seed=settings.seed,
            cache_dir=cache / "vocabulary-trits",
            check_budget=check,
        )
    bits = 6 if settings.vocabulary == "auto" else int(settings.vocabulary)
    try:
        embedding, _ = tied_modules(model)
        width = embedding.weight.shape[1]
        if width * bits % 32:
            raise ValueError("unaligned rows")
    except (ValueError, TypeError) as exc:
        if settings.vocabulary != "auto":
            raise
        return {"mode": "keep", "reason": str(exc), "packed_bytes": 0}
    check()
    cfg = VocabularyConfig(
        bits=bits,
        seed=settings.seed,
        block=math.gcd(128, width),
        group_size=math.gcd(width, settings.group_size),
    )
    weight = embedding.weight.detach()
    vocabulary_cache = cache / "vocabulary"
    if settings.joint and weight.is_cuda:
        # Keep the source on device. The fitter already works in bounded
        # chunks. CUDA and CPU scale searches can break near ties differently.
        vocabulary_cache = vocabulary_cache / base if base is not None else None
    else:
        weight = weight.cpu()

    def advance(row):
        check()
        if row["rows"] % (32 * cfg.chunk_rows) == 0 or row["rows"] == row["total_rows"]:
            progress(
                f"Vocabulary W{bits} on {weight.device} · {row['rows']}/{row['total_rows']} rows"
            )

    owner = quantize_vocabulary(weight, cfg, cache_dir=vocabulary_cache, progress=advance)
    owner.to(device=embedding.weight.device)
    install_packed_vocabulary(model, owner)
    return {"mode": bits, "packed_bytes": owner.packed_bytes(), "fingerprint": owner.fingerprint}


class _Patcher:
    """Install only changed projections, preserving aliases and reusable prefixes."""

    def __init__(self, model, table, bank, check):
        from ._internal import get_parent
        from .trit_vocab import TritEmbedding, TritHead
        from .vocabulary import PackedEmbedding

        self.device = next(model.parameters()).device
        self.bank, self.check = bank, check
        modules = {id(model.get_submodule(name)): name for name in table}
        self.slots = {name: [] for name in table}
        replaced = set()
        for path, layer in model.named_modules(remove_duplicate=False):
            if isinstance(layer, (TritEmbedding, TritHead)):
                replaced.update(id(t) for t in layer.owner.buffers())
            if isinstance(layer, PackedEmbedding):
                # PackedVocabulary.packed_bytes includes this persistent buffer.
                replaced.add(id(layer.owner.rotation.signs))
            if id(layer) in modules:
                self.slots[modules[id(layer)]].append(get_parent(model, path))
                replaced.update(id(p) for p in layer.parameters())
        persistent = {id(t): t for t in model.state_dict(keep_vars=True).values()}
        self.dense = sum(t.nbytes for key, t in persistent.items() if key not in replaced)
        self.current = {}

    def apply(self, plan, *, export=False):
        if plan.keys() != self.slots.keys():
            raise ValueError("incomplete projection recipe")
        for name, variant in plan.items():
            if self.current.get(name) == (variant, export and variant.encoded):
                continue
            self.check()
            fit = variant if export else self.bank.screening_variant(variant)
            layer = self.bank.load(fit, self.device)
            if not export:
                if fit.ternary:
                    layer.enable_fallback()
                else:
                    layer._fp_cache = layer.qweight.dequantize().to(layer._fallback_dtype)
                    layer.fallback = True
            for parent, attr in self.slots[name]:
                setattr(parent, attr, layer)
            self.current[name] = (variant, export and variant.encoded)


def _score(cache, key, compute, stats):
    path = cache / "scores" / (key + ".json")
    if path.is_file():
        value = json.loads(path.read_text())
        if value["digest"] != fingerprint([key, value["metrics"]]):
            raise ValueError("score failed integrity check")
        stats["reused"] += 1
        return value["metrics"]
    metrics = compute()
    _write(path, {"metrics": metrics, "digest": fingerprint([key, metrics])})
    stats["computed"] += 1
    return metrics


def _locked_text(path, source, table, available):
    """Resolve the original fitted variants from the current bank without reading test scores."""
    lock = json.loads(Path(path).read_bytes())
    chosen = lock["projections"]
    if lock["source_hash"] != source or set(table) != set(chosen):
        raise ValueError("incompatible text recipe")
    plan = {}
    for name, choices in table.items():
        matches = [v for v in choices if v.key == chosen[name]["key"]]
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous locked variant for {name}")
        plan[name] = matches[0]
    if recipe_id(plan) != lock["recipe"] or size(plan) > available:
        raise ValueError("locked recipe exceeds the budget or changed")
    return plan


def _screen(
    model,
    rows,
    dataset,
    source,
    base,
    identity,
    cache,
    settings,
    opts,
    report,
    staging,
    check,
    progress,
    probe,
):
    from .auto_search import below_limit

    report["scores"] = {"reused": 0, "computed": 0}
    report["baseline"] = {
        "selection": _score(
            cache,
            fingerprint([base, "dense", dataset["splits"]["selection"]]),
            lambda: evaluate(model, rows["selection"], check_budget=check),
            report["scores"],
        )
    }
    if probe:
        progress("Generating matched coding responses from the original model")
        baseline = report["repetition"]["reference"] = probe.measure(model, check)
        report["baseline"]["selection"]["repetition"] = {
            "repetition_rate": baseline["repetition_rate"]
        }
        if baseline["invalid_answers"]:
            report["repetition"].update(status="inconclusive", passed=False)
            report["reason"] = "Coding reference did not produce a visible answer for every prompt"
            return None
        report["repetition"]["status"] = "awaiting_candidate"
    progress("Calibrating rotated projections")
    bank, table, stats = fit_table(
        model, rows["calibration"], settings, cache, source, identity, check, progress
    )
    report["calibration"] = stats
    report["projections"] = len(table)
    pool = shortlist(table)
    proposals = []
    if settings.block_trials:
        from .auto_block import block_options

        progress("Comparing mixed precision on a complete decoder block")
        block_stats = report["block_search"] = {"reused": 0, "computed": 0}
        proposals = block_options(
            model,
            table,
            bank,
            rows["calibration"],
            settings,
            check,
            lambda key, fn: _score(cache, key, fn, block_stats),
            block_stats,
        )
    vocab = report["vocabulary"] = _vocabulary(
        model, settings, cache, check, base=base, progress=progress
    )
    if settings.vision_bits:
        from .auto_vision import fit_vision

        report["vision"] = fit_vision(
            model,
            settings.vision_bits,
            settings.seed,
            check,
            progress,
            w3_mlps=settings.vision_w3_mlps,
        )
    patcher = _Patcher(model, table, bank, check)
    fixed = patcher.dense + vocab["packed_bytes"] + report.get("vision", {}).get("qweight_bytes", 0)
    minimum = {name: items[0] for name, items in pool.items()}
    plan = report["cache_plan"]
    cap = None
    if settings.max_vram is not None:
        cap = settings.max_vram - plan["cache_bytes"] - settings.workspace_bytes
    costs = report["costs"] = {
        "dense_bytes": patcher.dense,
        "minimum_tensor_bytes": fixed + size(minimum),
        "vram_tensor_cap": cap,
    }
    measurement = None
    if settings.joint:
        opts["deployment_metadata"] = {
            "joint": True,
            "kv_cache": plan["policy"],
            "context_length": settings.context_length,
        }
    if settings.max_bytes is not None:
        # Measure the actual tokenizer, configuration, manifests, tensor headers
        # and shared codebook savings. Recheck the final artefact independently.
        patcher.apply(minimum, export=True)
        check()
        measurement = save_packed_checkpoint(model, staging / "minimum", **opts)
        actual = measurement["artifact_bytes"]
        overhead = actual - costs["minimum_tensor_bytes"]
        costs.update(minimum_artifact_bytes=actual, framing_bytes=overhead)
        if settings.joint and settings.objective == "quality":
            # Huffman manifests and their tensor headers vary by allocation.
            costs["framing_reserve"] = min(4096 * len(table), max(0, settings.max_bytes - actual))
            overhead += costs["framing_reserve"]
        cap = (
            min(settings.max_bytes - overhead, cap)
            if cap is not None
            else settings.max_bytes - overhead
        )
    costs["search_tensor_cap"] = cap
    replay = PrefixReplay(max_bytes=settings.prefix_cache_bytes)
    report["trials"] = []

    def measure(recipe):
        check()
        key = fingerprint(
            [
                base,
                vocab,
                settings.prior_sha256,
                settings.joint,
                dataset["splits"]["selection"],
                recipe_id(recipe),
            ]
        )

        def compute():
            patcher.apply(recipe)
            if settings.joint:
                from .inference import joint_replay

                with joint_replay(model, attention=False):
                    return evaluate(model, rows["selection"], check_budget=check, replay=replay)
            return evaluate(model, rows["selection"], check_budget=check, replay=replay)

        scores = _score(cache, key, compute, report["scores"])
        if probe and below_limit(
            scores["ppl"], report["baseline"]["selection"]["ppl"], settings.max_ppl_increase
        ):
            # A cached PPL score does not install its weights or prove free-generation behaviour.
            patcher.apply(recipe)
            report["repetition"].update(status="screening", passed=None)
            progress("Checking coding responses for repeated token sequences")
            behaviour = probe.measure(model, check, joint=settings.joint, reference=baseline)
            scores = {**scores, "repetition": behaviour}
            report["repetition"].update(status="screened", passed=behaviour["passed"])
        return scores

    def record(trial):
        report["trials"].append(trial.record())
        report["prefix_replay"] = replay.stats()
        progress(
            f"Trial {len(report['trials'])} · {trial.stage} · "
            f"{trial.total_bytes:,} tensor bytes · selection PPL {trial.delta:+.2%}"
        )

    trials = search(
        pool,
        fixed=fixed,
        cap=cap,
        baseline=report["baseline"]["selection"],
        tolerance=settings.max_ppl_increase,
        max_trials=settings.max_trials,
        measure=measure,
        block_plans=proposals,
        time_left=check,
        record=record,
        objective=settings.objective,
        initial=(
            initial_plan(table, stats)
            if settings.reuse_text is None
            else _locked_text(settings.reuse_text, source, table, cap - fixed)
        ),
    )
    ranked = rank_trials(trials, settings.objective)
    if not ranked and trials and report.get("development_only"):
        # Measure the true export cost even when a tier misses the PPL target.
        # These trials can guide an experiment but can never qualify.
        ranked = sorted(trials, key=lambda t: (t.delta, t.total_bytes))
    if not ranked:
        if probe and report["repetition"]["passed"] is False:
            report["reason"] = "No candidate passed both PPL and coding repetition checks"
            return None
        report["reason"] = (
            "No trial met the selection quality limit"
            if trials
            else "Minimum estimated payload exceeds the budget"
        )
        return None
    # Freeze ONE candidate. Held-out measurements cannot feed back into selection.
    winner = ranked[0]
    if settings.joint or (settings.kv_cache == "auto" and plan["policy"] != "fp16"):
        from .auto_runtime import select_cache_documents

        report["cache_trials"] = {}
        for choice in ranked:
            check()
            patcher.apply(choice.plan)
            selected, attempts = select_cache_documents(
                model, rows["selection"], settings, choice.total_bytes, check
            )
            report["cache_trials"][choice.key] = attempts
            if selected is not None:
                winner = choice
                report["cache_plan"] = selected
                break
        else:
            report["reason"] = "No weight and cache pair met the selection budget"
            return None
        if settings.joint:
            opts["deployment_metadata"]["kv_cache"] = selected["policy"]
    check()
    progress("Exporting the locked selection")
    if measurement and winner.plan == minimum and report["cache_plan"]["policy"] == plan["policy"]:
        (staging / "minimum").rename(staging / "packed")
        receipt = measurement
    else:
        if measurement:
            import shutil

            shutil.rmtree(staging / "minimum")
        patcher.apply(winner.plan, export=True)
        receipt = save_packed_checkpoint(model, staging / "packed", **opts)
    receipt.pop("path")
    report["export"] = receipt
    report["selection"] = winner.record()
    behaviour = winner.metrics.get("repetition")
    if probe and behaviour is not None:
        report["repetition"].update(selection=behaviour, passed=behaviour["passed"])
    return {
        **({"repetition_digest": report["repetition"]["digest"]} if probe else {}),
        "recipe": winner.key,
        "cache_policy": report["cache_plan"]["policy"],
        "selection": winner.record(),
        "vocabulary": vocab,
        "source_hash": source,
        "calibration_key": identity,
        "manifest_sha256": receipt["manifest_sha256"],
        "projections": {k: asdict(v) for k, v in winner.plan.items()},
    }


def _capture_teacher(model, rows, report, settings, check):
    from .auto_eval import evaluate as score_teacher
    from .eval.confirmation import TeacherReference

    references = {}
    for split in ("test", "long_test"):
        reference = TeacherReference(rows[split], settings.teacher_top_k)
        report["baseline"][split] = score_teacher(
            model, rows[split], check_budget=check, observe=reference.capture
        )
        references[split] = reference
    # Timing and historical replay diagnostics only. This sample never promotes
    # or rejects a recipe. The source quality gate covers both complete splits.
    ids = max(rows["long_test"], key=lambda x: x.numel())
    if ids.numel() >= 8 and (settings.joint or report["cache_plan"]["policy"] != "fp16"):
        report["reference_probe"] = probe_runtime(
            model, ids, "fp16", check_budget=check,
            decode_limit=16 if report["cache_plan"]["policy"] == "fp16" else 128,
        )
    return references


def _verify_cache(model, rows, report, settings, check, progress):
    from .auto_runtime import cache_fidelity

    policy = report["cache_plan"]["policy"]
    windows = [*rows["long_test"], *rows["test"]]
    # The display and throughput record remains a single long document. Every
    # window that actually exercises packed KV contributes to the drift gate.
    longest = max(rows["long_test"], key=lambda x: x.numel())
    if longest.numel() < 8:
        report["rejected"].append("runtime probe requires at least eight tokens")
        return
    progress(f"Checking {policy} cache on the locked export")
    if policy == "fp16":
        windows = [longest]
    else:
        from .auto_runtime import packed_window

        windows = [x for x in windows if packed_window(x, settings.context_length)]
        windows.sort(key=lambda x: x is not longest)
    measurements = []
    for ids in windows:
        check()
        if settings.joint:
            from .auto_joint import verify_serving

            measured = verify_serving(model, ids, policy, check)
        else:
            measured = probe_runtime(
                model, ids, policy, check_budget=check,
                decode_limit=16 if policy == "fp16" else 128,
            )
        measurements.append(measured)

    if measurements:
        runtime = measurements[0]
        if "reference_probe" in report and windows[0] is longest:
            reference = report["reference_probe"]["perplexity"]
            runtime["increase_vs_source"] = runtime["perplexity"] / reference - 1
        if any(r["scored_tokens"] <= 0 for r in measurements):
            fidelity = {"passed": False, "reason": "no scored token sees packed KV"}
        else:
            fidelity = cache_fidelity(measurements, settings)
        report["cache_fidelity"] = fidelity
        report["runtime"] = runtime
        runtime["passes_cache"] = fidelity["passed"]
        if len(measurements) > 1:
            report["cache_windows"] = [
                {key: row[key] for key in ("prompt_tokens", "decode_tokens", "packed_tokens",
                                           "scored_tokens", "cache_bytes", "mean_teacher_kl",
                                           "top1_agreement", "peak_vram_bytes")}
                for row in measurements
            ]
        if fidelity["passed"]:
            return
    report["rejected"].append("cache probe did not demonstrate packed tokens within the quality limit")


def _verify(staged, lock, rows, report, settings, device, check, progress, references, probe):
    from .auto_search import below_limit

    progress("Verifying checkpoint integrity and reloading packed weights")
    check()
    verify_checkpoint(staged, expected_manifest_sha256=lock["manifest_sha256"])
    actual = sum(p.stat().st_size for p in staged.rglob("*") if p.is_file())
    if actual != report["export"]["artifact_bytes"]:
        raise ValueError("export byte count changed")
    reasons = report["rejected"] = []
    if settings.max_bytes is not None and actual > settings.max_bytes:
        reasons.append("artifact_bytes")
        return False
    model = load_packed_model(staged, device=device, dtype=settings.dtype, fallback=False)
    if probe:
        progress("Repeating the coding checks on reloaded packed weights")
        info = report["repetition"]
        info.update(status="checking_reload", passed=None)
        measured = probe.measure(model, check, joint=settings.joint, reference=info["reference"])
        info.update(status="reloaded", reload=measured, passed=measured["passed"])
        if not measured["passed"]:
            reasons.append("coding_repetition")
    report["held_out"] = {}
    for split in ("test", "long_test"):
        baseline = report["baseline"][split]
        if settings.joint:
            from .inference import joint_replay

            with joint_replay(model, attention=False):
                measured = evaluate(model, rows[split], check_budget=check, observe=references[split].compare)
        else:
            measured = evaluate(model, rows[split], check_budget=check, observe=references[split].compare)
        if measured["tokens"] != baseline["tokens"]:
            raise ValueError("token count changed on reload")
        measured["fidelity"] = references[split].metrics(rows[split])
        measured.update(
            increase=measured["ppl"] / baseline["ppl"] - 1,
            passed=below_limit(measured["ppl"], baseline["ppl"], settings.max_ppl_increase),
        )
        report["held_out"][split] = measured
        if not measured["passed"]:
            reasons.append(split)
        progress(f"{split} · {measured['tokens']} targets · PPL {measured['increase']:+.2%}")
    from .eval.confirmation import paired_quality

    report["paired_quality"] = paired_quality(
        rows, report["baseline"], report["held_out"], settings.max_ppl_increase
    )
    scores = [row["fidelity"] for row in report["held_out"].values()]
    tokens = sum(s["tokens"] for s in scores)
    fidelity = report["fidelity"] = {
        "tokens": tokens, "top_k": scores[0]["top_k"], "distribution": scores[0]["distribution"],
        **{key: math.fsum(s[key] * s["tokens"] for s in scores) / tokens
           for key in ("mean_teacher_kl", "top1_agreement")},
    }
    if not report["paired_quality"]["passed"]:
        reasons.append("paired_ppl_upper_95")
    if settings.max_teacher_kl is not None and fidelity["mean_teacher_kl"] > settings.max_teacher_kl:
        reasons.append("teacher_kl")
    if settings.min_top1_agreement is not None and fidelity["top1_agreement"] < settings.min_top1_agreement:
        reasons.append("top1_agreement")
    if reasons:
        return False
    _verify_cache(model, rows, report, settings, check, progress)
    if reasons:
        return False
    _check_serving_memory(lock, report, settings)
    return not reasons


def _check_serving_memory(lock, report, settings):
    reasons = report["rejected"]
    windows = report.get("cache_windows", [report["runtime"]])
    measured = [row for row in windows if row["peak_vram_bytes"] is not None]
    plan = report["cache_plan"]
    if plan["cache_bytes"] is not None:
        working = (
            lock["selection"]["estimated_bytes"] + plan["cache_bytes"] + settings.workspace_bytes
        )
        if measured:
            projected = max(
                row["peak_vram_bytes"] + max(0, plan["cache_bytes"] - row["cache_bytes"])
                for row in measured
            )
            report["projected_decode_peak_bytes"] = projected
            working = max(working, projected)
        report["estimated_serving_bytes"] = working
        if settings.max_vram is not None and working > settings.max_vram:
            reasons.append("estimated_serving_bytes")
    peak = max((row["peak_vram_bytes"] for row in measured), default=None)
    if settings.max_vram is not None and peak is not None and peak > settings.max_vram:
        reasons.append("peak_vram_bytes")


@torch.no_grad()
def compress(
    model_id,
    *,
    output_dir,
    cache_dir=None,
    data=None,
    holdout_data=None,
    holdout_ledger=None,
    regression_only=False,
    development_only=False,
    expected_selection=None,
    revision=None,
    settings=CompressionConfig(),
    local_files_only=False,
    smoke=False,
    plan_only=False,
    keep_rejected=False,
    progress=lambda message: None,
):
    """Create a new run, leaving every previous output and completed cache entry intact.

    Deadlines are cooperative between loads, projections, solver calls, documents
    and decode steps. The cache is private to this user and may contain activations.
    """
    started = time.monotonic()
    if development_only and (holdout_data is not None or smoke or regression_only):
        raise ValueError("development runs require development data only")
    if expected_selection is not None and holdout_data is None:
        raise ValueError("selection replay requires separate confirmation data")
    if (data is not None or holdout_data is not None) and smoke:
        raise ValueError("smoke uses its own built-in data")
    if regression_only and holdout_data is not None and Path(holdout_data).is_dir():
        raise ValueError("regression_only requires a specific holdout file, not a fresh batch directory")
    if local_files_only and not (data or smoke or plan_only):
        raise ValueError("offline mode requires --data or --smoke")
    output = Path(output_dir).expanduser()
    cache = Path(cache_dir or "~/.cache/rotquant").expanduser()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "protocol": _PROTOCOL,
        "evaluation_protocol": _EVALUATION,
        "model": str(model_id),
        "requested_revision": revision,
        "settings": asdict(settings),
        "objective": settings.objective,
        "smoke": smoke,
        "status": "running",
        "qualified": False,
    }

    def check():
        remaining = settings.compute_budget - (time.monotonic() - started)
        if remaining <= 0:
            raise _Expired
        return remaining

    def update(message):
        report.update(last_step=message, seconds=time.monotonic() - started)
        _write(output / "report.json", report)
        progress(message)

    try:
        check()
        if plan_only or settings.max_vram is not None or settings.max_bytes is not None:
            from transformers import AutoConfig

            from .auto_plan import plan_model

            update("Reading model configuration")
            config = AutoConfig.from_pretrained(
                str(model_id),
                revision=revision,
                trust_remote_code=False,
                local_files_only=local_files_only,
            )
            report["revision"] = getattr(config, "_commit_hash", None) or revision
            sizes = _source_sizes(model_id, report["revision"], local_files_only)
            report["plan"] = plan_model(config, settings, **sizes)
            check()
            if plan_only:
                report.update(status="planned")
                return report
            if report["plan"]["budget_conflicts"]:
                report.update(
                    status="no_qualified_model",
                    reason=". ".join(report["plan"]["budget_conflicts"]),
                )
                return report
            revision = report["revision"]

        device = _device(settings.target_device)
        update(f"Loading {model_id} on {device}")
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        model, opts = _load(str(model_id), revision, local_files_only, settings, device)
        check()
        from .auto_runtime import choose_cache_plan

        plan = choose_cache_plan(model.config, settings)
        report.update(
            revision=opts["base_model_revision"],
            cache_plan=plan,
            architecture=model.config.model_type,
            parameters=sum(p.numel() for p in model.parameters()),
        )
        if not plan["capacity_known"] and (
            settings.max_vram is not None or plan["reason"].startswith("context_length exceeds")
        ):
            raise ValueError(plan["reason"])
        source = model_digest(model, check)
        # Read separate confirmation files only after the selection has been locked.
        rows, dataset = _data(opts["tokenizer"], data, smoke, settings, check, holdout_data,
                              development_only=development_only or holdout_data is not None)
        from .auto_repetition import prepare
        from .eval.holdouts import record_development

        ledger = Path(holdout_ledger).expanduser() if holdout_ledger else cache / "holdouts.sqlite3"
        run_id = str(output.resolve())
        splits = dataset["splits"]
        development = {key for name in ("calibration", "selection")
                       for field in ("documents", "windows") for key in splits[name][field]}
        probe = prepare(model, opts["tokenizer"], settings, report, development)
        if not smoke:
            record_development(ledger, development=development, run_id=run_id)
        environment, base, identity = _identity(model, settings, source, dataset)
        report.update(
            environment=environment, dataset=dataset, source_hash=source, calibration_key=identity,
            development_only=development_only,
        )
        update("Scoring the dense reference")
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            staging = Path(tmp)
            lock = _screen(
                model,
                rows,
                dataset,
                source,
                base,
                identity,
                cache,
                settings,
                opts,
                report,
                staging,
                check,
                update,
                probe,
            )
            check()
            if lock is None:
                report.update(status="no_qualified_model")
                return report
            if development_only or expected_selection is not None:
                report["selection_id"] = lock["selection_id"] = _replay_digest(
                    staging / "packed", lock, splits["selection"]["digest"],
                    report["export"]["artifact_bytes"], check,
                )
            if expected_selection is not None and report["selection_id"] != expected_selection:
                raise ValueError("selected export changed before confirmation")
            if development_only:
                _write(output / "selection-lock.json", lock)
                report.update(status="development_only")
                return report
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if not smoke:
                report["holdout"] = _reserve_confirmation(
                    opts["tokenizer"], rows, dataset, settings, check, ledger, run_id, development
                )
                report["holdout"]["ledger"] = str(ledger.resolve())
                if regression_only:
                    report["holdout"].update(fresh=False, status="declared_regression")
            else:
                report["holdout"] = {"status": "smoke", "fresh": False}
            lock["evaluation"] = {
                "protocol": _EVALUATION, "splits": splits, "settings": asdict(settings),
                "holdout": report["holdout"],
            }
            _write(output / "selection-lock.json", lock)
            if report["holdout"]["status"] == "exhausted":
                report.update(status="no_qualified_model", reason="No unused confirmation batch")
                return report
            update("Scoring the locked confirmation windows against the original teacher")
            # Screening replaces the source projections in place. Reload sequentially
            # to avoid retaining a second full model, or using the patched teacher.
            teacher, _ = _load(str(model_id), report["revision"], local_files_only, settings, device)
            if model_digest(teacher, check) != source:
                raise ValueError("teacher changed after selection")
            references = _capture_teacher(teacher, rows, report, settings, check)
            del teacher
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            passed = _verify(
                staging / "packed", lock, rows, report, settings, device, check, update, references, probe
            )
            check()
            if passed and not smoke and not report["holdout"]["fresh"]:
                report.update(status="regression_only", reason="These documents cannot confirm a new release")
                if keep_rejected:
                    (staging / "packed").rename(output / "regression_model")
                    report["diagnostic_artifact"] = "regression_model"
            elif passed and not smoke:
                (staging / "packed").rename(output / "model")
                report.update(status="passed", qualified=True, artifact="model")
            elif smoke:
                report.update(status="smoke_only")
            else:
                if keep_rejected:
                    (staging / "packed").rename(output / "rejected_model")
                    report["diagnostic_artifact"] = "rejected_model"
                report.update(
                    status="no_qualified_model", reason="Locked export failed verification"
                )
    except _Expired:
        report.update(status="budget_exhausted", reason="Time budget reached at a safe boundary")
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report.update(seconds=time.monotonic() - started)
        if not plan_only:
            from .adviser import advise, observe

            report["agent"] = advise(observe(report))
        _write(output / "report.json", report)
    return report
