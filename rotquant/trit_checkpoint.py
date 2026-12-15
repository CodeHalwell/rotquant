"""RotQuant v4 stores PTQ1_0 blocks verbatim as registered uint8 buffers."""

from __future__ import annotations

from collections import defaultdict

import torch
from torch import nn

from ._internal import get_parent
from .linear import QuantLinear
from .rotate import RandomizedHadamard
from .trit_vocab import TritEmbedding, TritHead, install_vocab
from .trits import TritLinear


def _spec(name, layer, aliases=()):
    layer.validate()
    return {
        "name": name,
        "aliases": list(aliases),
        "in_features": layer.in_features,
        "out_features": layer.out_features,
        "has_bias": layer.bias is not None,
        "block": layer.act_rotation.block,
    }


def describe_trits(model):
    """Keep vocabulary owners separate so a tied head is stored exactly once."""
    vocabulary = None
    owners = set()
    paths = defaultdict(list)
    for path, layer in model.named_modules(remove_duplicate=False):
        if isinstance(layer, (TritLinear, TritHead, TritEmbedding)):
            paths[layer].append(path)
    embeddings = [layer for layer in paths if isinstance(layer, TritEmbedding)]
    heads = [layer for layer in paths if isinstance(layer, TritHead)]
    if embeddings or heads:
        if len(embeddings) != 1 or len(heads) != 1:
            raise ValueError("expected one ternary embedding and one output head")
        embedding, head = embeddings[0], heads[0]
        if len(paths[embedding]) != 1 or len(paths[head]) != 1:
            raise ValueError("unexpected aliases on ternary vocabulary")
        owners.update((embedding.owner, head.owner))
        vocabulary = {
            "tied": embedding.owner is head.owner,
            "embedding": _spec(paths[embedding][0], embedding.owner),
            "head": _spec(paths[head][0], head.owner),
        }
    modules = [
        _spec(names[0], layer, names[1:])
        for layer, names in paths.items()
        if isinstance(layer, TritLinear) and layer not in owners
    ]
    if not modules and vocabulary is None:
        return None
    # safetensors deduplicates registered buffers. Preserve sharing even
    # when the lexicographically first alias is not visited first by HF.
    scalar_rotations = {m.act_rotation for m in model.modules() if isinstance(m, QuantLinear)}
    rotation_ids = {}
    for layer, aliases in paths.items():
        if isinstance(layer, TritLinear):
            if layer.act_rotation in scalar_rotations:
                raise ValueError("cannot share a rotation across scalar and PTQ1_0 modules")
            rotation_ids.setdefault(layer.act_rotation, []).extend(aliases)
    shared = [names for names in rotation_ids.values() if len(names) > 1]
    return {
        "encoding": "ptq1_0",
        "group_size": 128,
        "bytes_per_group": 28,
        "modules": modules,
        "vocabulary": vocabulary,
        "shared_rotations": shared,
    }


def restore_trits(model, info, state, dtype):
    """Read actual packed buffers before constructing each layer, including shared aliases."""
    keys = set(state.keys())
    shared = {name: tuple(group) for group in info.get("shared_rotations", []) for name in group}
    rotations = {}

    def restore(spec, paths, source):
        width, rows = spec["in_features"], spec["out_features"]
        if tuple(source.weight.shape) != (rows, width) or spec["has_bias"] != (
            getattr(source, "bias", None) is not None
        ):
            raise ValueError(f"ternary source mismatch for {spec['name']}")

        def read(suffix, owners):
            matches = [f"{p}.{suffix}" for p in owners if f"{p}.{suffix}" in keys]
            if len(matches) != 1:
                raise ValueError(f"missing or duplicated ternary {suffix} for {paths}")
            return state.get_tensor(matches[0])

        group = shared.get(paths[0], tuple(paths))
        if group not in rotations:
            rotation = RandomizedHadamard(width, block=spec["block"], seed=0)
            signs = read("act_rotation.signs", group)
            if (
                signs.dtype != torch.int8
                or signs.shape != (width,)
                or not ((signs == -1) | (signs == 1)).all()
            ):
                raise ValueError("invalid ternary rotation signs")
            rotation.signs.copy_(signs)
            rotations[group] = rotation
        rotation = rotations[group]
        if (rotation.dim, rotation.block) != (width, spec["block"]):
            raise ValueError("incompatible shared ternary rotation")
        blocks = read("blocks", paths)
        if blocks.dtype != torch.uint8 or blocks.shape != (rows, (width + 127) // 128, 28):
            raise ValueError("invalid ternary block shape or dtype")
        bias = read("bias", paths).to(dtype=dtype) if spec["has_bias"] else None
        return TritLinear(blocks, rotation, bias=bias, dtype=dtype)

    vocab = info["vocabulary"]
    if vocab is not None:
        embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
        if not isinstance(embedding, nn.Embedding) or not isinstance(head, nn.Linear):
            raise ValueError("incompatible ternary vocabulary source")
        if (embedding.weight is head.weight) != vocab["tied"]:
            raise ValueError("ternary vocabulary tying differs from source")
        names = {key: vocab[key]["name"] for key in ("embedding", "head")}
        prefixes = [names[key] + ".owner" for key in ("embedding", "head")]
        emb = restore(vocab["embedding"], prefixes if vocab["tied"] else prefixes[:1], embedding)
        out = emb if vocab["tied"] else restore(vocab["head"], prefixes[1:], head)
        installed = install_vocab(model, emb, out)
        if names != installed:
            raise ValueError("ternary vocabulary aliases differ from source")
    for module in info["modules"]:
        paths = [module["name"], *module["aliases"]]
        source = model.get_submodule(paths[0])
        if type(source) is not nn.Linear:
            raise TypeError("expected an ordinary linear source for ternary projection")
        layer = restore(module, paths, source)
        for path in paths:
            parent, attr = get_parent(model, path)
            current = getattr(parent, attr)
            if current is layer:
                continue
            if (
                type(current) is not nn.Linear
                or current.weight.shape != source.weight.shape
                or (current.bias is None) != (source.bias is None)
            ):
                raise ValueError(f"incompatible ternary projection alias {path}")
            setattr(parent, attr, layer)
