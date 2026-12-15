"""Opt-in single-token CUDA graphs for the fixed, resident Qwen4 MLPs."""

from __future__ import annotations

import torch
from torch import nn


def _capture(mlp, x, streams):
    # Reuse one side stream per device so 40 captures do not require 40
    # cuBLAS workspaces. Each graph has its own private allocator pool.
    with torch.cuda.device(x.device):
        caller = torch.cuda.current_stream()
        if x.device not in streams:
            streams[x.device] = torch.cuda.Stream()
        side = streams[x.device]
        graph = torch.cuda.CUDAGraph()
        # A normal tensor also supports a later replay under no_grad.
        with torch.inference_mode(False):
            static = torch.empty_like(x, memory_format=torch.contiguous_format)
        static.copy_(x)
        side.wait_stream(caller)
        with torch.cuda.stream(side):
            mlp(static)
            side.synchronize()
            # Avoid a device-wide synchronization and allocator flush per layer.
            graph.capture_begin()
            try:
                output = mlp(static)
            finally:
                graph.capture_end()
        caller.wait_stream(side)
        output.record_stream(caller)
        return graph, static, output, caller


class _Replay(nn.Module):
    def __init__(self, mlp, counts, streams):
        super().__init__()
        self.mlp = mlp
        self.training = mlp.training
        self.counts = counts
        self.streams = streams
        self.captured = None

    def _eligible(self, x):
        return (
            x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not self.training
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled()
            and not torch.cuda.is_current_stream_capturing()
        )

    def forward(self, x):
        if x.shape != (1, 1, 2048):
            self.counts["prefill"] += 1
            return self.mlp(x)
        if self._eligible(x):
            if self.captured is None:
                self.captured = _capture(self.mlp, x, self.streams)
                self.counts["captures"] += 1
            graph, static, output, caller = self.captured
            # One owner stream serializes access to the static input and output.
            if x.dtype == static.dtype and torch.cuda.current_stream(x.device) == caller:
                static.copy_(x)
                graph.replay()
                self.counts["replays"] += 1
                return output.clone()
        self.counts["fallbacks"] += 1
        return self.mlp(x)


def install(model, resident_count):
    """Wrap the resident prefix after loading final weights and return live counters.

    Capture the adapter itself, including its casts, router, shared expert and any
    route correction. Keep the model on its device with these same weights.
    """
    layers = model.text.layers
    if type(resident_count) is not int or not 0 <= resident_count <= len(layers):
        raise ValueError("Invalid resident count")
    prefix = list(layers)[:resident_count]
    for layer in prefix:
        mlp = layer.mlp
        if not isinstance(mlp, nn.Module) or isinstance(mlp, _Replay):
            raise TypeError("Expected an unwrapped MLP module")
        if getattr(getattr(mlp, "branch", mlp), "host_nbytes", 0):
            raise ValueError("Cannot capture an offloaded branch")
    counts = {
        "installed": resident_count,
        "captures": 0,
        "replays": 0,
        "prefill": 0,
        "fallbacks": 0,
    }
    streams = {}
    for layer in prefix:
        layer.mlp = _Replay(layer.mlp, counts, streams)
    return counts
