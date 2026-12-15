"""Scoped mapped-host BF16 input embeddings for frozen Qwen4 text inference."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch
from torch import nn

from scripts.qwen4_speed_mapped import _pin
from scripts.qwen4_speed_stage import _address

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_WIDTH = 2048
_WORDS = _WIDTH // 4
_CHUNK = 4096


if triton is not None:

    @triton.jit
    def _read_rows(Address, Ids, Output, Invalid, ROWS: tl.constexpr, WORDS: tl.constexpr):
        # Each 4 KiB row is split into four independent 1 KiB reads. Only
        # integer words cross PCIe, preserving every BF16 bit on SM75.
        pid = tl.program_id(0)
        slot, block = pid // 4, pid % 4
        token = tl.load(Ids + slot).to(tl.int64)
        valid = (token >= 0) & (token < ROWS)
        if block == 0:
            tl.store(Invalid + slot, tl.where(valid, 0, 1))
        if valid:
            host = tl.load(Address).to(tl.pointer_type(tl.int64))
            source = tl.multiple_of(host + token * WORDS, 2)
            cols = block * (WORDS // 4) + tl.arange(0, WORDS // 4)
            words = tl.load(source + cols, cache_modifier=".cg")
            tl.store(Output + slot.to(tl.int64) * WORDS + cols, words)


def _gather(ids, address, rows):
    count = ids.numel()
    if count == 0:
        return torch.empty((*ids.shape, _WIDTH), dtype=torch.bfloat16, device=ids.device)
    if count >= 2**29:
        raise ValueError("Too many token IDs for a one-dimensional launch")
    with torch.cuda.device(ids.device):
        # A captured embedding would retain the raw pointer after unregister.
        # The speed runner captures only the decoder layers that follow it.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Run mapped input embedding outside graph capture")
        output = torch.empty((count, _WORDS), device=ids.device, dtype=torch.int64)
        invalid = torch.empty(count, device=ids.device, dtype=torch.uint8)
        _read_rows[(count * 4,)](
            address, ids.resolve_neg().contiguous(), output, invalid, rows, _WORDS, num_warps=2
        )
        # Reject invalid indices without issuing an unsafe host read or a
        # device-side assert, which would poison the context during cleanup.
        if bool(invalid if count == 1 else invalid.any()):
            raise IndexError("Input token outside the embedding vocabulary")
        return output.view(torch.bfloat16).view(*ids.shape, _WIDTH)


class _Hosted(nn.Module):
    def __init__(self, host, device, stats):
        super().__init__()
        self.num_embeddings, self.embedding_dim = host.shape
        # _TextLM uses .weight.device to place token IDs before calling us.
        self.register_buffer(
            "weight", torch.empty(0, device=device, dtype=host.dtype), persistent=False
        )
        self.address = torch.tensor([_address(host)], device=device, dtype=torch.int64)
        self.stats = stats
        self.eval()

    def forward(self, ids):
        if self.address is None:
            raise RuntimeError("Host embedding is no longer registered")
        if ids.device != self.weight.device or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer token IDs on the embedding device")
        output = _gather(ids, self.address, self.num_embeddings)
        self.stats["calls"] += 1
        self.stats["requested_rows"] += ids.numel()
        return output


def _validate(model, embedding):
    if model.training or not isinstance(embedding, nn.Embedding) or embedding.training:
        raise ValueError("Expected the original Qwen4 embedding in evaluation mode")
    weight = embedding.weight
    if (
        weight.dtype != torch.bfloat16
        or weight.shape != (embedding.num_embeddings, _WIDTH)
        or not weight.numel()
        or not weight.is_contiguous()
        or weight.is_neg()
        or weight.grad is not None
        or embedding.max_norm is not None
        or weight.untyped_storage().nbytes() != weight.nbytes
    ):
        raise ValueError("Expected a frozen contiguous BF16 embedding with 2048 columns")
    pointer = weight.untyped_storage().data_ptr()
    aliases = [
        key
        for key, p in model.named_parameters(remove_duplicate=False)
        if p.device == weight.device and p.untyped_storage().data_ptr() == pointer
    ]
    if aliases != ["text.embed_tokens.weight"]:
        raise ValueError("Expected a separate untied input embedding")
    if not weight.is_cuda or triton is None or not torch.version.cuda:
        raise RuntimeError("Host embedding requires NVIDIA CUDA and Triton")


@torch.no_grad()
def _verify(weight, replacement):
    # Read through the actual device alias while the complete GPU reference
    # still exists. Check signed zeros and NaN payloads as integer bits.
    for start in range(0, len(weight), _CHUNK):
        end = min(start + _CHUNK, len(weight))
        ids = torch.arange(start, end, device=weight.device)
        rows = _gather(ids, replacement.address, len(weight))
        if not torch.equal(rows.view(torch.int16), weight[start:end].view(torch.int16)):
            raise RuntimeError(f"Mapped input embedding failed verification at rows {start}:{end}")
        del rows


@contextmanager
def hosted(model):
    """Move one untied BF16 table to registered host memory for this scope.

    Keep all additional GPU caches inside this scope so the original embedding
    fits again on exit. The original module and Parameter retain their identity.
    """
    embedding = model.text.embed_tokens
    _validate(model, embedding)
    weight = embedding.weight
    device = weight.device
    with torch.cuda.device(device), ExitStack() as stack:
        before = torch.cuda.memory_allocated(device)
        host = weight.detach().cpu()
        stats = {
            "host_bytes": host.nbytes,
            "newly_registered_bytes": _pin(host, stack),
            "calls": 0,
            "requested_rows": 0,
        }
        stack.callback(torch.cuda.synchronize, device)
        replacement = _Hosted(host, device, stats)
        _verify(weight, replacement)
        stats.update(
            verified_rows=len(host),
            verified_bytes=host.nbytes,
            device_bytes=replacement.address.nbytes,
        )
        # Keep no detached CUDA view in this frame. Release the source storage
        # only after every mapped row matches and preserve external Parameter refs.
        weight.data = host
        try:
            model.text.embed_tokens = replacement
            torch.cuda.empty_cache()
            stats["released_device_bytes"] = before - torch.cuda.memory_allocated(device)
            yield stats
        finally:
            model.text.embed_tokens = embedding
            replacement.address = None
            torch.cuda.empty_cache()
            weight.data = host.to(device)
