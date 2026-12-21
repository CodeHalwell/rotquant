"""Qwen4 text dimensions and streamed logit scoring shared by native and BF16 runs."""

import torch
from torch.nn import functional as F

WIDTH, VOCAB = 128, 248320
SOURCE = "5754d54108838c66e904365697f25be902e804ec4d08b5725efd4df336cfe4cc"


class NoNativeLogits(RuntimeError):
    """The bridge closed its output before returning any logits."""


def _losses(stream, ids, *, observe=None, width=None, vocab=None):
    """Read only a single document of raw logits at a time, then score in FP32."""
    width = WIDTH if width is None else width
    vocab = VOCAB if vocab is None else vocab
    logits = torch.empty((width - 1, vocab), dtype=torch.float32)
    buf = memoryview(logits.numpy()).cast("B")
    losses = []
    for i, row in enumerate(ids):
        received = stream.readinto(buf)
        if i == 0 and received == 0:
            raise NoNativeLogits("Missing native logits for document 0. See native.log")
        if received != len(buf):
            raise RuntimeError(f"Missing native logits for document {i}. See native.log")
        nll = F.cross_entropy(logits, row[1:], reduction="none")
        if not torch.isfinite(nll).all():
            raise RuntimeError("Non-finite candidate NLL")
        losses.append(nll)
        if observe is not None:
            observe(logits)
        print(f"Document {i + 1}/{len(ids)} NLL {nll.mean().item():.6f}", flush=True)
    if stream.read(1):
        raise RuntimeError("Extra native logits")
    return torch.stack(losses)
