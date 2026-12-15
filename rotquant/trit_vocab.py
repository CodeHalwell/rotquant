"""Bounded PTQ1_0 vocabulary packing and inference for tied and untied models."""

from __future__ import annotations

import hashlib
import math
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ._internal import get_parent
from .rotate import RandomizedHadamard
from .trit_cuda import project_if_enabled
from .trits import BLOCK_BYTES, GROUP_SIZE, TritLinear, unpack_trits
from .vocabulary import tensor_digest

_ROWS = 1024


def _decode(blocks, width):
    codes, scales = unpack_trits(blocks, width)
    return codes.float() * scales.float().repeat_interleave(GROUP_SIZE, dim=1)[:, :width]


class TritEmbedding(nn.Module):
    def __init__(self, owner: TritLinear):
        super().__init__()
        self.owner = owner
        self.num_embeddings = owner.out_features
        self.embedding_dim = owner.in_features

    def forward(self, input_ids):
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("vocabulary IDs must be int32 or int64")
        ids = input_ids.reshape(-1)
        if ids.numel() and (ids.min() < 0 or ids.max() >= self.num_embeddings):
            raise IndexError("vocabulary index out of range")
        output = torch.empty(
            (ids.numel(), self.embedding_dim), device=ids.device, dtype=self.owner._fallback_dtype
        )
        for start in range(0, len(ids), _ROWS):
            selected = ids[start : start + _ROWS].to(self.owner.blocks.device)
            rows = self.owner.blocks.index_select(0, selected)
            dense = _decode(rows.to(ids.device), self.embedding_dim)
            output[start : start + len(selected)] = self.owner.act_rotation.inverse_activation(
                dense
            )
        return output.view(*input_ids.shape, self.embedding_dim)


class TritHead(nn.Module):
    def __init__(self, owner: TritLinear):
        super().__init__()
        self.owner = owner
        self.in_features = owner.in_features
        self.out_features = owner.out_features

    def forward(self, hidden):
        if self.owner.bias is None:
            fused = project_if_enabled(self.owner, hidden)
            if fused is not None:
                return fused
        rotated = self.owner.act_rotation.rotate_activation(hidden)
        output = hidden.new_empty((*hidden.shape[:-1], self.out_features))
        for start in range(0, self.out_features, _ROWS):
            blocks = self.owner.blocks[start : start + _ROWS]
            rows = _decode(blocks.to(hidden.device), self.in_features)
            output[..., start : start + len(rows)] = F.linear(rotated, rows.to(rotated.dtype))
        return output


def _sources(model):
    try:
        embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    except AttributeError as exc:
        raise TypeError("model must expose input/output embedding accessors") from exc
    if type(embedding) is not nn.Embedding or type(head) is not nn.Linear:
        raise TypeError("PTQ1_0 requires plain nn.Embedding and nn.Linear vocabulary modules")
    if embedding.max_norm is not None or head.bias is not None:
        raise ValueError("max_norm embeddings and biased heads are unsupported")
    shape = (embedding.num_embeddings, embedding.embedding_dim)
    if min(shape) < 1 or (head.out_features, head.in_features) != shape:
        raise ValueError("embedding and head dimensions disagree")
    for source in (embedding, head):
        weight = source.weight
        if weight.shape != shape or not weight.is_contiguous() or not weight.is_floating_point():
            raise ValueError("expected a contiguous floating-point vocabulary matrix")
    paths = {embedding: [], head: []}
    for name, module in model.named_modules(remove_duplicate=False):
        if name and module in paths:
            paths[module].append(name)
    if any(len(names) != 1 for names in paths.values()):
        raise ValueError(
            "expected a single named module for each vocabulary accessor, without extra aliases"
        )
    allowed = {names[0] + ".weight" for names in paths.values()}
    for name, param in model.named_parameters(remove_duplicate=False):
        if name not in allowed and (param is embedding.weight or param is head.weight):
            raise ValueError(f"vocabulary weight is also used by {name}")
    return embedding, head, {"embedding": paths[embedding][0], "head": paths[head][0]}


def eligible_vocabulary(model, *, required):
    """Use matching eligibility rules when planning and packing a checkpoint."""
    try:
        return _sources(model), None
    except (ValueError, TypeError) as exc:
        if required:
            raise
        return None, str(exc)


def install_vocab(model, embedding_owner: TritLinear, head_owner: TritLinear):
    """Replace the two named vocabulary modules while preserving their original tying."""
    embedding, head, names = _sources(model)
    if (embedding.weight is head.weight) != (embedding_owner is head_owner):
        raise ValueError("packed vocabulary tying differs from source")
    for source, owner in ((embedding, embedding_owner), (head, head_owner)):
        if (
            not isinstance(owner, TritLinear)
            or owner.bias is not None
            or owner._fp_cache is not None
            or (owner.out_features, owner.in_features) != tuple(source.weight.shape)
        ):
            raise ValueError("incompatible packed vocabulary owner")
    parent, attr = get_parent(model, names["embedding"])
    setattr(parent, attr, TritEmbedding(embedding_owner).train(embedding.training))
    parent, attr = get_parent(model, names["head"])
    setattr(parent, attr, TritHead(head_owner).train(head.training))
    return names


def _read_tile(path, key, shape):
    from safetensors import SafetensorError, safe_open

    if path.is_symlink():
        raise ValueError("unexpected vocabulary cache symlink")
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            if handle.keys() != ["blocks"] or handle.get_slice("blocks").get_shape() != list(shape):
                raise ValueError("invalid vocabulary cache shape")
            blocks = handle.get_tensor("blocks")
            metadata = handle.metadata()
    except (OSError, SafetensorError) as exc:
        raise ValueError(f"invalid vocabulary cache file: {path}") from exc
    if blocks.dtype != torch.uint8 or metadata != {"key": key, "sha256": tensor_digest(blocks)}:
        raise ValueError(f"vocabulary cache checksum or identity mismatch: {path}")
    return blocks


def _pack_owner(weight, block, seed, directory, check_budget, digest):
    check_budget()
    rows, width = weight.shape
    rotation = RandomizedHadamard(width, block=math.gcd(width, block), seed=seed, device="cpu")
    groups = (width + GROUP_SIZE - 1) // GROUP_SIZE
    blocks = torch.empty(rows, groups, BLOCK_BYTES, dtype=torch.uint8, device="cpu")
    for start in range(0, rows, _ROWS):
        check_budget()
        source = weight[start : start + _ROWS].detach().cpu()
        key = hashlib.sha256(
            f"trit-vocab-v1:{block}:{seed}:{tensor_digest(source)}".encode()
        ).hexdigest()
        path = directory / f"{key}.safetensors" if directory is not None else None
        target = blocks[start : start + len(source)]
        if path is not None and (path.exists() or path.is_symlink()):
            target.copy_(_read_tile(path, key, target.shape))
        else:
            # Avoid initializing a random tile or changing the caller's RNG.
            linear = nn.Linear(width, len(source), bias=False, device="meta")
            linear.weight = nn.Parameter(source, requires_grad=False)
            packed = TritLinear.from_linear(
                linear, block=block, seed=seed, check_budget=check_budget
            )
            target.copy_(packed.blocks)
            if path is not None:
                from safetensors.torch import save_file

                with tempfile.TemporaryDirectory(dir=directory) as staging:
                    tile = Path(staging) / path.name
                    save_file(
                        {"blocks": target},
                        tile,
                        metadata={"key": key, "sha256": tensor_digest(target)},
                    )
                    tile.replace(path)
        digest.update(key.encode())
        digest.update(tensor_digest(target).encode())
    return TritLinear(blocks, rotation, dtype=weight.dtype).to(weight.device)


@torch.no_grad()
def pack_vocabulary(model, *, block, seed, cache_dir, check_budget=lambda: None):
    """Pack in bounded CPU tiles and only install after both owners are complete."""
    embedding, head, _ = _sources(model)
    if embedding.weight.is_meta or head.weight.is_meta:
        raise ValueError("materialized vocabulary weights required for packing")
    if type(block) is not int or block <= 0 or block & (block - 1) or type(seed) is not int:
        raise ValueError("expected a positive power-of-two block and integer seed")
    directory = Path(cache_dir) if cache_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    tied = embedding.weight is head.weight
    digest = hashlib.sha256(f"ptq1_0:{tied}".encode())
    first = _pack_owner(embedding.weight, block, seed, directory, check_budget, digest)
    last = first if tied else _pack_owner(head.weight, block, seed, directory, check_budget, digest)
    check_budget()
    install_vocab(model, first, last)
    packed_bytes = sum(t.nbytes for owner in {first, last} for t in owner.buffers())
    return {
        "mode": "ptq1_0",
        "fingerprint": digest.hexdigest(),
        "packed_bytes": packed_bytes,
        "tied": tied,
    }
