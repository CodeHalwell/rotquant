"""Single-token Qwen4 decoder graphs for frozen expert banks.

The PLE lookup uses host data and indexed attention grows its KV cache. Keep
these calls separate. Optionally stop each graph before an offloaded MLP.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from scripts.qwen4_speed_graph import _Replay
from scripts.qwen4_speed_indexed import _capture_static
from scripts.qwen4_speed_joint import bind
from scripts.qwen4_speed_mapped import permits_capture

_KEYS = {"position_embeddings", "attention_mask", "conv_mask", "cache", "ple_input_ids"}


def _state(layer):
    return layer.conv_states[0], layer.recurrent_states[0], layer.cumulative_length_linear


def _shadow(cache, index):
    # Copy just this layer. Other layers contain the live, growing KV cache.
    local = copy.copy(cache)
    local.layers = list(cache.layers)
    local.layers[index] = copy.deepcopy(cache.layers[index])
    return local


def _prepare(layer, x, kwargs, prefix=None):
    """Run the request-dependent prefix exactly once on the real cache."""
    cache = kwargs["cache"]
    if layer.ple is not None:
        x = x + layer.ple(x, kwargs["ple_input_ids"], cache, conv_mask=None)
    if layer.layer_type == "linear_attention":
        return (x,)
    mix = layer.attn_hyper_connection if prefix is None else prefix
    hidden, hyper, weights = mix(x)
    attention, _ = layer.self_attn(
        hidden,
        kwargs["position_embeddings"],
        attention_mask=kwargs.get("attention_mask"),
        cache=cache,
    )
    return attention, hyper, weights


def _inject(hidden, hyper, weights):
    injection = hidden.unsqueeze(-2) * weights.unsqueeze(-1)
    return hyper + injection.flatten(-2)


def _suffix(layer, inputs, cache, partial):
    """Fixed-shape portion of Qwen4MoeTextDecoderLayer.forward in Transformers 5.27."""
    if layer.layer_type == "linear_attention":
        hidden, hyper, weights = layer.attn_hyper_connection(inputs[0])
        attention = layer.linear_attn(hidden, cache=cache, attention_mask=None)
    else:
        attention, hyper, weights = inputs
    hidden, hyper, weights = layer.mlp_hyper_connection(_inject(attention, hyper, weights))
    if partial:
        return hidden, hyper, weights
    return (_inject(layer.mlp(hidden), hyper, weights),)


def _copy(dst, src):
    for target, value in zip(dst, src, strict=True):
        target.copy_(value)


@dataclass
class _Captured:
    graph: torch.cuda.CUDAGraph
    caller: torch.cuda.Stream
    inputs: tuple
    output: tuple
    state: tuple
    live: object = None

    def run(self, inputs, state):
        # Never replace or retain a request's cache. Interleaved requests may
        # reuse one graph even if another request's cache is still in use.
        _copy(self.inputs, inputs)
        if self.live is not None:
            self.live.select(state[1])
            self.state[0].copy_(state[0])
            self.state[2].copy_(state[2])
            self.graph.replay()
            state[0].copy_(self.state[0])
            state[2].copy_(self.state[2])
            return self.output
        _copy(self.state, state)
        self.graph.replay()
        _copy(state, self.state)
        return self.output


def _capture(layer, index, inputs, cache, pools, partial):
    device = inputs[0].device
    with torch.cuda.device(device):
        caller = torch.cuda.current_stream()
        # Private intermediates can share a pool across these serial graph
        # replays. Only copies of graph outputs escape the owning stream.
        if caller not in pools:
            pools[caller] = torch.cuda.Stream(), torch.cuda.graph_pool_handle()
        side, pool = pools[caller]
        graph = torch.cuda.CUDAGraph()
        static = tuple(t.clone() for t in inputs)
        local = _shadow(cache, index) if layer.layer_type == "linear_attention" else None
        state = _state(local.layers[index]) if local is not None else ()
        side.wait_stream(caller)
        with torch.cuda.stream(side):
            # This warm-up mutates only the shadow cache. The first replay
            # restores all three tensors from the original pre-decode state.
            _suffix(layer, static, local, partial)
            side.synchronize()
            with bind(state) as live:
                graph.capture_begin(pool=pool)
                try:
                    output = _suffix(layer, static, local, partial)
                finally:
                    graph.capture_end()
        caller.wait_stream(side)
        for tensor in output:
            tensor.record_stream(caller)
        if local is not None and tuple(map(id, state)) != tuple(
            map(id, _state(local.layers[index]))
        ):
            raise RuntimeError("Captured recurrent state was rebound")
        return _Captured(graph, caller, static, output, state, live)


def _ready(layer, device):
    if getattr(layer, "record_past", False):
        return False
    if not hasattr(layer, "conv_states"):
        return layer.is_initialized
    return layer.has_previous_state[0] and all(
        isinstance(t, torch.Tensor) and t.device == device for t in _state(layer)
    )


class _Block:
    def __init__(self, layer, index, counts, pools, partial):
        self.layer = layer
        self.index = index
        self.eager = layer.forward
        self.linear = layer.layer_type == "linear_attention"
        self.partial = partial
        self.captured = None
        self.prefix = None
        self.counts = counts
        self.pools = pools

    def _eligible(self, x, kwargs):
        cache = kwargs.get("cache")
        return (
            x.is_cuda
            and not self.layer.training
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled()
            and not torch.cuda.is_current_stream_capturing()
            and _KEYS.issuperset(kwargs)
            and kwargs.get("conv_mask") is None
            and cache is not None
            and not cache.offloading
            and _ready(cache.layers[self.index], x.device)
        )

    def _compatible(self, x):
        if self.captured is None:
            return True
        hyper = self.captured.output[1 if self.partial else 0]
        return (
            self.captured.caller == torch.cuda.current_stream(x.device)
            and hyper.dtype == x.dtype
            and hyper.shape == x.shape
        )

    def __call__(self, hidden_states, *args, **kwargs):
        if hidden_states.shape[:2] != (1, 1):
            self.counts["prefill"] += 1
        elif not args and self._eligible(hidden_states, kwargs) and self._compatible(hidden_states):
            return self._run(hidden_states, kwargs)
        else:
            self.counts["fallbacks"] += 1
        return self.eager(hidden_states, *args, **kwargs)

    @torch.inference_mode()
    def _run(self, x, kwargs):
        cache = kwargs["cache"]
        inputs = _prepare(self.layer, x, kwargs, self.prefix)
        state = _state(cache.layers[self.index]) if self.linear else ()
        if self.captured is None:
            self.captured = _capture(
                self.layer, self.index, inputs, cache, self.pools, self.partial
            )
            self.counts["captures"] += 1
        result = self.captured.run(inputs, state)
        self.counts["replays"] += 1
        if self.partial:
            # Consume the graph outputs immediately on the owning stream. The
            # MLP stages the selected CPU weights and injection creates fresh storage.
            hidden, hyper, weights = result
            return _inject(self.layer.mlp(hidden), hyper, weights)
        return result[0].clone()


class _Prefix:
    """Replay only the fixed hyper-connection before the indexed attention.

    The enclosing block checks the request and stream. The indexer consumes
    hidden immediately and the suffix copies the two residuals before reuse.
    The growing KV history and optional PLE lookup remain outside this graph.
    """

    def __init__(self, operation, counts):
        self.operation = operation
        self.counts = counts
        self.graph = None

    def __call__(self, x):
        if self.graph is None:
            self.graph = _capture_static(self.operation, (x,))
            self.counts["captures"] += 1
        else:
            static = self.graph.inputs[0]
            if (
                x.shape != static.shape
                or x.dtype != static.dtype
                or x.device != static.device
                or torch.cuda.current_stream(x.device) != self.graph.caller
            ):
                self.counts["fallbacks"] += 1
                return self.operation(x)
        self.counts["replays"] += 1
        return self.graph.replay((x,))


def capture_prefixes(model):
    """Opt in after block installation, before the first graph capture."""
    blocks = [layer.forward for layer in model.text.layers if hasattr(layer, "self_attn")]
    if not blocks or any(
        not isinstance(b, _Block) or b.prefix is not None or b.captured is not None for b in blocks
    ):
        raise ValueError("Expected fresh indexed block wrappers")
    counts = {"installed": len(blocks), "captures": 0, "replays": 0, "fallbacks": 0}
    for block in blocks:
        block.prefix = _Prefix(block.layer.attn_hyper_connection, counts)
    return counts


def install(model, resident_count, *, partial=False):
    """Capture resident blocks and optionally the pre-MLP portion of all others."""
    layers = model.text.layers
    if type(resident_count) is not int or not 0 <= resident_count <= len(layers):
        raise ValueError("Invalid resident count")
    if type(partial) is not bool:
        raise TypeError("Expected boolean partial mode")
    prefix = list(layers) if partial else list(layers)[:resident_count]
    for index, layer in enumerate(prefix):
        if isinstance(layer.forward, _Block) or isinstance(layer.mlp, _Replay):
            raise TypeError("Nested CUDA graph wrappers are unsupported")
        branch = getattr(layer.mlp, "branch", layer.mlp)
        if index < resident_count and getattr(branch, "host_nbytes", 0):
            raise ValueError("Cannot capture an offloaded MLP")
    stop = [
        i >= resident_count and not permits_capture(getattr(layer.mlp, "branch", layer.mlp))
        for i, layer in enumerate(prefix)
    ]
    linear = sum(layer.layer_type == "linear_attention" for layer in prefix)
    counts = {
        "installed": len(prefix),
        "partial": sum(stop),
        "linear": linear,
        "indexed": len(prefix) - linear,
        "ple": sum(layer.ple is not None for layer in prefix),
        "captures": 0,
        "replays": 0,
        "prefill": 0,
        "fallbacks": 0,
    }
    pools = {}
    for index, layer in enumerate(prefix):
        layer.forward = _Block(layer, index, counts, pools, stop[index])
    return counts
