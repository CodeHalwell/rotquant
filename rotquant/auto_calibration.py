"""One bounded activation sample per source model and tokenized calibration set."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from torch import nn

from .adapters import projection_coverage, resolve_model_adapter
from .auto_bank import VariantBank
from .auto_search import fingerprint, prior_profile, refinement_sites, sensitivity_profile
from .calibrate import HessianAccumulator, collect_activations
from .checkpoint import _sha256
from .patch import shared_rotation_key


def model_digest(model, check):
    """Hash actual source values. A mutable Hub tag or local path is insufficient."""
    h = hashlib.sha256()
    config = json.loads(model.config.to_json_string(use_diff=False))
    config.pop("_name_or_path", None)
    h.update(fingerprint(config).encode())
    seen = {}
    for name, tensor in model.state_dict(keep_vars=True).items():
        check()
        alias = seen.setdefault(id(tensor), name)
        h.update(fingerprint([name, alias, str(tensor.dtype), list(tensor.shape)]).encode())
        if alias == name:
            for block in tensor.detach().reshape(-1).split(1 << 22):
                h.update(block.cpu().contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def discover(model, *, coverage_out=None):
    adapter = resolve_model_adapter(model)
    head = model.get_output_embeddings()
    embeddings = model.get_input_embeddings()
    if head is None or embeddings is None:
        raise ValueError("expected a causal language model with input and output embeddings")
    protected = {id(head), id(embeddings)}
    owners = {}
    for module in model.modules():
        for param in module.parameters(recurse=False):
            owners.setdefault(id(param), set()).add(id(module))
    selected, excluded = {}, {}
    seen = set()
    for name, module in adapter.iter_quantizable_modules(model):
        if id(module) in seen:
            continue
        seen.add(id(module))
        if id(module) in protected:
            excluded[name] = "vocabulary"
        elif type(module) is not nn.Linear or not name:
            excluded[name] = "requires custom projection"
        elif any(len(owners[id(param)]) > 1 for param in module.parameters(recurse=False)):
            excluded[name] = "shared parameter"
        elif set(name.split(".")) & {
            "visual",
            "vision_tower",
            "vision_model",
            "vision_adapter",
            "vision_projection",
            "embed_vision",
            "audio_tower",
            "embed_audio",
            "router",
            "gate",
            "in_proj_a",
            "in_proj_b",
        }:
            excluded[name] = "non-text or routing/state control"
        else:
            selected[name] = module
    coverage = projection_coverage(model, selected.values())
    if coverage.dense_experts or selected:
        coverage.check()
    if coverage_out is not None:
        coverage_out.update(coverage.to_dict())
    if not selected:
        raise ValueError("no supported text projections found")
    return selected, excluded


def _sample(model, rows, names, device, settings, directory, identity, check):
    from safetensors.torch import save_file

    path = directory / identity
    weights = path / "sample.safetensors"
    receipt = path / "sample.json"
    if path.exists():
        record = json.loads(receipt.read_text())
        if record != {"sha256": _sha256(weights), "identity": identity}:
            raise ValueError("calibration sample failed integrity check")
        return weights, True

    def batches():
        for row in rows:
            check()
            args = {"input_ids": row, "use_cache": False}
            if "logits_to_keep" in inspect.signature(model.forward).parameters:
                args["logits_to_keep"] = 1
            yield args

    sample = collect_activations(
        model,
        batches(),
        device,
        include=tuple(names),
        seed=settings.seed,
        max_tokens=settings.calibration_tokens,
        storage_dtype=next(model.parameters()).dtype,
    )
    # Sibling projections can see the very same input storage for short samples.
    data = {}
    storage = set()
    for name, values in sample.activations.items():
        if name not in names:
            continue
        tensor = values.contiguous()
        address = tensor.untyped_storage().data_ptr()
        data[name] = tensor.clone() if address in storage else tensor
        storage.add(address)
    if not data:
        raise ValueError("calibration did not exercise any supported projections")
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / "new"
        staged.mkdir()
        save_file(data, staged / weights.name)
        record = {"sha256": _sha256(staged / weights.name), "identity": identity}
        (staged / receipt.name).write_text(json.dumps(record))
        staged.rename(path)
    return weights, False


def _seed(name, base, attempt):
    site = shared_rotation_key(name) or name
    return int(fingerprint([base, site, attempt])[:15], 16)


def fit_table(model, samples, settings, cache, source, identity, check, progress):
    """At most one projection Hessian and one quantized alternative in working memory."""
    from safetensors import safe_open

    device = next(model.parameters()).device
    coverage = {}
    selected, excluded = discover(model, coverage_out=coverage)
    path, reused = _sample(
        model, samples, selected, device, settings, cache / "activation", identity, check
    )
    bank = VariantBank(cache / "packs", identity)
    directory = cache / "profiles"
    architecture = model.config.model_type
    prior, models = prior_profile(directory, architecture, source) if settings.history else ({}, 0)
    stats = {
        "sample_reused": reused,
        "fitted": 0,
        "reused": 0,
        "prior_models": models,
        "extra_rotations": 0,
        "refitted": 0,
        "excluded": excluded,
        "coverage": coverage,
    }
    table = {}

    with safe_open(path, framework="pt") as sample:
        exercised = set(sample.keys())
        for name in set(selected) - exercised:
            excluded[name] = "not exercised by calibration"
        if not exercised or not exercised <= selected.keys():
            raise ValueError("activation sample coverage mismatch")
        if exercised != selected.keys():
            actual = projection_coverage(model, (selected[k] for k in exercised))
            actual.check()
            stats["coverage"] = actual.to_dict()

        def fit(name, attempt=0, refit=False):
            check()
            opts = {"group_size": settings.group_size, "seed": _seed(name, settings.seed, attempt)}
            if refit:
                opts["refit"] = True
            use_hessian = settings.method == "gptq" or refit
            missing, result = [], []
            for width in settings.scalar_bits:
                packed = bank.lookup(name, (width,), gptq=use_hessian, **opts)
                if packed is not None:
                    result.extend(packed)
                    stats["reused"] += 1
                else:
                    missing.append(width)
            if missing:
                x = sample.get_tensor(name)
                hessian = None
                if use_hessian:
                    h = HessianAccumulator(x.shape[-1], device="cpu")
                    h.update(x)
                    hessian = h.finalize()
                    del h
                result.extend(
                    bank.fit(
                        name,
                        selected[name],
                        tuple(missing),
                        activations=x,
                        hessian=hessian,
                        check_budget=check,
                        **opts,
                    )
                )
                stats["fitted"] += len(missing)
            if "ternary" in settings.bits and not refit:
                # Different requested blocks can collapse to one effective width.
                blocks = dict.fromkeys(
                    math.gcd(selected[name].in_features, b) for b in settings.ternary_blocks
                )
                for block in blocks:
                    check()
                    trit = bank.lookup_ternary(name, seed=opts["seed"], block=block)
                    if trit is None:
                        trit = bank.fit_ternary(
                            name,
                            selected[name],
                            seed=opts["seed"],
                            block=block,
                            activations=sample.get_tensor(name),
                            check_budget=check,
                        )
                        stats["fitted"] += 1
                    else:
                        stats["reused"] += 1
                    result.append(trit)
            return sorted(result, key=lambda v: (v.nbytes, v.score, v.key))

        for i, name in enumerate(selected):
            if name in exercised:
                table[name] = fit(name)
            if i % 16 == 0 or i == len(selected) - 1:
                progress(
                    f"Projections {i + 1}/{len(selected)}, {stats['fitted']} fitted, "
                    f"{stats['reused']} reused"
                )
        if settings.prior_checkpoint:
            from .auto_prior import import_prior

            warm = import_prior(
                settings.prior_checkpoint,
                settings.prior_sha256,
                model,
                bank,
                sample,
                selected,
                check,
                progress,
            )
            stats["initial"] = {name: v.key for name, v in warm.items()}
            for name, v in warm.items():
                table[name].append(v)
        profile = {
            "model": source,
            "architecture": architecture,
            "scores": sensitivity_profile(table),
        }
        if settings.history:
            directory.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp) / "calibration.json"
                staged.write_text(json.dumps(profile, allow_nan=False))
                os.replace(staged, directory / (fingerprint(profile) + ".json"))

        hard = refinement_sites(table, prior, settings.refine_sites)
        for name in hard:
            for attempt in range(1, settings.rotation_trials):
                table[name].extend(fit(name, attempt))
                stats["extra_rotations"] += 1
            if settings.refit:
                table[name].extend(fit(name, refit=True))
                stats["refitted"] += 1
        if settings.joint:
            from .auto_joint import expand_table

            expand_table(bank, table, hard, selected, sample, settings, stats, check, progress)
    return bank, table, stats
