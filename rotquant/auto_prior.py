"""Warm-start the optimiser from a pinned scalar checkpoint, without a second model."""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F
from torch import nn

from . import checkpoint
from .auto_bank import Variant, VariantBank, _reference, _score
from .linear import QuantLinear
from .vocabulary import (
    PackedVocabulary,
    VocabularyConfig,
    install_packed_vocabulary,
    tensor_digest,
    tied_modules,
)


def _verified(path, digest, model):
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("a pinned prior manifest SHA256 is required")
    root = checkpoint.resolve_checkpoint_directory(path)
    manifest = checkpoint.verify_checkpoint(root, expected_manifest_sha256=digest)
    if manifest["format_version"] != 3:
        raise ValueError("expected a v3 scalar prior")
    architecture = manifest.get("architecture", {}).get("model_type")
    if architecture and architecture != model.config.model_type:
        raise ValueError("prior architecture differs from the source")
    revision = getattr(model.config, "_commit_hash", None)
    if revision and manifest.get("base_model_revision") not in (None, revision):
        raise ValueError("prior revision differs from the source")
    vocab = manifest.get("tied_vocabulary")
    if vocab:
        embedding, head = tied_modules(model)
        weight = embedding.weight.detach()
        if (
            model.get_submodule(vocab["embedding"]) is not embedding
            or model.get_submodule(vocab["head"]) is not head
            or tuple(vocab["shape"]) != tuple(weight.shape)
            or checkpoint._resolve_dtype(vocab["execution_dtype"]) != weight.dtype
            or tensor_digest(weight) != vocab["source_digest"]
        ):
            raise ValueError("prior vocabulary does not match the source")
    return root, manifest


def _request(spec, source, digest):
    name = spec["name"]
    q = spec["qweight"]
    rotation = spec["rotation"]
    if (
        type(source) is not nn.Linear
        or spec["in_features"] != q["in_features"]
        or spec["out_features"] != q["out_features"]
        or (source.out_features, source.in_features) != (q["out_features"], q["in_features"])
        or spec["has_bias"] != (source.bias is not None)
        or spec.get("aliases")
        or spec.get("lora_rank")
        or spec.get("activation_bits")
        or rotation["kind"] != "fwht"
        or rotation["dim"] != source.in_features
        or source.in_features % rotation["block"]
        or q["codebook"]["kind"] != "scalar"
        or q["codebook"]["name"] != "gaussian"
        or q["scale_bits_main"] != 8
        or q.get("residual_packed")
        or q.get("sketch")
    ):
        raise ValueError(f"unsupported or incompatible prior projection {name}")
    return {
        "name": name,
        "bits": q["packed"]["bits"],
        "group_size": q["group_size"],
        "seed": 0,  # The actual diagonal is restored from the checkpoint.
        "gptq": True,
        "fit": "prior",
        "prior_manifest_sha256": digest,
    }


def _rotation_keys(state, specs):
    # save_model writes only one diagonal for projections sharing a rotation.
    stored = set(state.keys())
    owners = {}
    keys = {}
    for name, spec in specs.items():
        alias = spec.get("rotation_id")
        key = name + ".act_rotation.signs"
        if alias is not None and key in stored:
            if alias in owners:
                raise ValueError(f"ambiguous prior rotation for {name}")
            owners[alias] = (key, spec["rotation"])
    for name, spec in specs.items():
        key, rotation = owners.get(
            spec.get("rotation_id"), (name + ".act_rotation.signs", spec["rotation"])
        )
        if key not in stored or rotation != spec["rotation"]:
            raise ValueError(f"missing or inconsistent prior rotation for {name}")
        keys[name] = key
    return keys


def _score_prior(bank, request, source, spec, sample, state, packed, signs_key):
    name = spec["name"]
    signs = state.get_tensor(signs_key)
    if (
        signs.shape != (source.in_features,)
        or signs.dtype != torch.int8
        or not ((signs == 1) | (signs == -1)).all()
    ):
        raise ValueError(f"invalid prior rotation for {name}")
    if source.bias is not None and not torch.equal(
        state.get_tensor(name + ".bias"), source.bias.detach().cpu()
    ):
        raise ValueError(f"prior bias differs from source for {name}")
    x = sample.get_tensor(name)
    if not x.numel() or x.shape[-1:] != (source.in_features,):
        raise ValueError(f"invalid calibration activations for {name}")
    rotation = checkpoint._build_rotation(spec["rotation"])
    rotation.load_state_dict({"signs": signs})
    qweight = checkpoint._read_quantized_weight(packed, spec["qweight"])
    # Read and publish on CPU. Stage just one layer on the source accelerator to
    # use the same FP32 projection metric and execution device as VariantBank.fit.
    device = source.weight.device if source.weight.is_cuda else torch.device("cpu")
    if device.type == "cuda":
        QuantLinear(qweight, rotation).to(device)
    inputs = rotation.rotate_activation(x.reshape(-1, source.in_features).to(device, torch.float32))
    bias = source.bias.to(device, torch.float32) if source.bias is not None else None
    reference, energy = _reference(
        inputs, rotation.rotate_weight(source.weight.to(device, torch.float32)), bias
    )
    predicted = F.linear(inputs, qweight.dequantize().float())
    if bias is not None:
        predicted = predicted + bias
    score = _score(predicted, reference, energy)
    return bank._publish(request, source, rotation, qweight, score)


@torch.no_grad()
def import_prior(
    path, digest, model, bank: VariantBank, sample, selected, check, progress
) -> dict[str, Variant]:
    """Require exact calibration coverage and rescore each frozen fit once per bank."""
    from safetensors import safe_open

    check()
    root, manifest = _verified(path, digest, model)
    specs = {s["name"]: s for s in manifest["quantized_modules"]}
    if (
        not specs
        or len(specs) != len(manifest["quantized_modules"])
        or set(specs) != set(selected)
        or set(sample.keys()) != set(selected)
    ):
        raise ValueError("prior, source and activation coverage must match exactly")
    requests = {}
    for name, source in selected.items():
        if (
            model.get_submodule(name) is not source
            or checkpoint._dtype_name(source.weight.dtype) != manifest["torch_dtype"]
        ):
            raise ValueError(f"invalid prior source or dtype for {name}")
        requests[name] = _request(specs[name], source, digest)

    variants = {}
    with (
        safe_open(root / manifest["model_state"], framework="pt", device="cpu") as state,
        safe_open(root / manifest["packed_state"], framework="pt", device="cpu") as packed,
    ):
        signs = _rotation_keys(state, specs)
        for i, (name, request) in enumerate(requests.items(), 1):
            check()
            record = bank._read(bank._key(request))
            variants[name] = (
                record[0]
                if record
                else _score_prior(
                    bank, request, selected[name], specs[name], sample, state, packed, signs[name]
                )
            )
            if i == 1 or i % 16 == 0 or i == len(requests):
                progress(f"Prior projections {i}/{len(requests)}")
    return variants


@torch.no_grad()
def prior_vocabulary(path, digest, model, settings):
    """Restore the exact W6 projection mode, chunks and shared rotation."""
    from safetensors import safe_open

    root, manifest = _verified(path, digest, model)
    vocab = manifest.get("tied_vocabulary")
    if not vocab or settings.vocabulary not in ("auto", "6", 6):
        raise ValueError("a packed W6 tied vocabulary is required")
    config = VocabularyConfig(**vocab["config"])
    if config.bits != 6:
        raise ValueError("prior vocabulary must use W6")
    weight = model.get_input_embeddings().weight
    with safe_open(root / manifest["packed_state"], framework="pt", device="cpu") as packed:
        books = {}
        owner = PackedVocabulary(
            [checkpoint._read_quantized_weight(packed, chunk, books) for chunk in vocab["chunks"]],
            config,
            weight.shape,
            weight.dtype,
            vocab["source_digest"],
            projection_mode=vocab.get("projection_mode", "rotated"),
        )
    with safe_open(root / manifest["model_state"], framework="pt", device="cpu") as state:
        aliases = [vocab[key] + ".owner.rotation.signs" for key in ("embedding", "head")]
        names = set(state.keys()).intersection(aliases)
        if not names or not all(
            torch.equal(state.get_tensor(k), owner.rotation.signs) for k in names
        ):
            raise ValueError("prior vocabulary rotation differs from its declared configuration")
    install_packed_vocabulary(model, owner.to(device=weight.device))
    return {
        "mode": config.bits,
        "packed_bytes": owner.packed_bytes(),
        "fingerprint": owner.fingerprint,
    }
