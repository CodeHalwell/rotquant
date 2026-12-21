"""Calibrate new weight representations and charge their real resident tensors."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import checkpoint
from ._internal import cpu_staging_linear
from .auto_bank import _reference, _score
from .entropy_linear import EntropyLinear, dump_entropy
from .entropy_qat import fit_entropy_qat
from .rate_gptq import fit_rate_gptq
from .rotate import RandomizedHadamard


def _learn(bank, request, source, x, check):
    work = cpu_staging_linear(source) if source.weight.device.type == "mps" else source
    seed = request["seed"]
    if request["fit"] == "entropy_qat":
        layer = fit_entropy_qat(
            work,
            x,
            seed=seed,
            block=request["block"],
            steps=request["steps"],
            beta=request["beta"],
            check_budget=check,
        )
        diagnostic = layer.qat_report
        weight = layer.blocks
        # Optimisation may subsample the teacher. Rank candidates on the
        # same activation rows even when more than 128 were collected.
        inputs = x.reshape(-1, work.in_features).to(device=work.weight.device, dtype=torch.float32)
        bias = work.bias.float() if work.bias is not None else None
        reference, energy = _reference(inputs, work.weight.float(), bias)
        score = _score(layer(inputs), reference, energy)
    else:
        layer = fit_rate_gptq(
            work,
            x,
            seed=seed,
            bits=request["target_bits"],
            steps=request["steps"],
            rate_lambda=request["rate_lambda"],
            check_budget=check,
        )
        rotation = layer.act_rotation
        inputs = x.reshape(-1, work.in_features).to(device=work.weight.device, dtype=torch.float32)
        bias = work.bias.float() if work.bias is not None else None
        reference, energy = _reference(inputs, work.weight.float(), bias)
        weight = layer.qweight
        predicted = F.linear(rotation.rotate_activation(inputs), weight.dequantize().float(), bias)
        score = _score(predicted, reference, energy)
        initial = RandomizedHadamard(work.in_features, block=rotation.block, seed=seed)
        diagnostic = {"sign_changes": int((initial.signs != rotation.signs.cpu()).sum())}
    return bank._publish(request, source, layer.act_rotation, weight, score, diagnostic)


def _requests(name, seed, settings, blocks):
    base = {"name": name, "seed": seed, "joint_version": 1}
    for block in sorted(blocks):
        yield dict(
            base,
            bits=2,
            format="ptq1_0",
            fit="entropy_qat",
            score_version=2,
            block=block,
            steps=settings.qat_steps,
            beta=settings.entropy_beta,
        )
    for bits in settings.scalar_bits:
        if bits in (3, 4, 5):
            yield dict(
                base,
                bits=bits + 1,
                format="scalar",
                fit="rate_gptq",
                group_size=128,
                gptq=True,
                target_bits=bits,
                steps=settings.rate_steps,
                rate_lambda=settings.rate_lambda,
            )


def _encode(bank, parent, request):
    layer = bank.load(parent)
    coded = EntropyLinear.from_linear(layer)
    spec, tensors = dump_entropy(coded)
    return bank._store(
        request,
        tensors,
        spec,
        checkpoint._rotation_spec(coded.act_rotation),
        spec["dtype"],
        spec["bias"],
        parent.score,
        {
            "payload_bytes": coded.payload.nbytes,
            "offset_bytes": coded.offsets.nbytes,
            "lut_bytes": coded.table.nbytes,
            "raw_bytes": parent.nbytes,
        },
    )


@torch.no_grad()
def expand_table(bank, table, hard, sources, sample, settings, stats, check, progress):
    """Learn only at sensitive sites. Let every eligible matrix compete for actual bytes."""
    from .auto_calibration import _seed

    joint = stats["joint"] = {"refinement_sites": list(hard), "fits": {}, "encodings": {}}

    def cached(request, compute):
        check()
        stored = bank._read(bank._key(request))
        if stored is None:
            v = compute()
            stored = bank._read(v.key)
            stats["fitted"] += 1
        else:
            stats["reused"] += 1
        v, meta = stored
        return v, {"key": v.key, "bytes": v.nbytes, "score": v.score, **meta["diagnostics"]}

    for i, (name, choices) in enumerate(table.items()):
        if name in hard:
            blocks = {v.rotation_block for v in choices if v.ternary}
            x = sample.get_tensor(name)
            for req in _requests(name, _seed(name, settings.seed, 0), settings, blocks):
                v, row = cached(
                    req, lambda req=req, name=name, x=x: _learn(bank, req, sources[name], x, check)
                )
                joint["fits"][v.key] = {**row, "request": req}
                choices.append(v)
        for parent in list(choices):
            req = {
                "name": name,
                "bits": parent.bits,
                "format": "huffman_" + parent.format,
                "parent": parent.key,
                "codec": "paged-huffman-v2",
            }
            v, row = cached(req, lambda req=req, parent=parent: _encode(bank, parent, req))
            joint["encodings"][v.key] = {**row, "request": req}
            # Exact alternative, identical quality. The raw candidate remains available.
            if v.nbytes < parent.nbytes:
                choices.append(v)
        if (i + 1) % 16 == 0 or i + 1 == len(table):
            progress(f"Measured entropy payloads for {i + 1}/{len(table)} projections")


def verify_serving(model, ids, policy, check):
    """Measure packed replay without retaining any screening cache on the GPU."""
    from collections import Counter

    from .auto_runtime import probe_runtime
    from .inference import joint_replay

    if getattr(model, "_rotquant_cache_policy", None) != policy:
        raise ValueError("exported KV policy differs from selection")
    layers = [m for m in model.modules() if isinstance(m, EntropyLinear)]
    if any(m.fallback or m._fp_cache is not None for m in layers):
        raise ValueError("unwanted dense entropy fallback during serving probe")
    with joint_replay(model) as (scalar, kv):
        measured = probe_runtime(model, ids, policy, check_budget=check, decode_limit=16 if policy == "fp16" else 128)
        measured["dispatch"] = {
            "entropy_last_call": dict(Counter(m.last_backend for m in layers)),
            "entropy_resident_bytes": sum(m.nbytes for m in layers),
            "scalar": scalar,
            "kv": kv,
        }
    return measured
