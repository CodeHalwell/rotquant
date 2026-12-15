"""Temporarily make the offloaded Qwen4 bank selection graph-compatible.

The CPU arenas must remain immutable. Register their existing storage only
for the duration of this opt-in experiment. The model owns the tensors and
the stage owns the device buffers. Both must outlive the last CUDA replay.
"""

from contextlib import ExitStack, contextmanager

import torch

from scripts.qwen4_small_runtime import OffloadedSplitExperts


class _Mapped:
    """A drop-in expert target with the same storage identity as eager mode."""

    def __init__(self, target, cache_bytes=0, recent=0):
        from scripts.qwen4_speed_stage import Stage

        self.bank = target.bank
        self.device = target.device
        self.host_nbytes = target.host_nbytes
        self.stage = (
            Stage(target, cache_bytes=cache_bytes, recent=recent) if cache_bytes else Stage(target)
        )
        self.nbytes = self.stage.nbytes

    def __call__(self, x, ids, scores):
        return self.stage(x, ids, scores)


def permits_capture(branch):
    return isinstance(getattr(getattr(branch, "experts", None), "target", None), _Mapped)


def _pin(data, stack):
    if data.is_pinned():
        return 0
    # cudaHostRegisterMapped. Avoid a second multi-GB copy and release the
    # registration even if a later layer or the first graph capture fails.
    runtime = torch.cuda.cudart()
    address = data.data_ptr()
    torch.cuda.check_error(runtime.cudaHostRegister(address, data.nbytes, 2))

    def release():
        torch.cuda.check_error(runtime.cudaHostUnregister(address))

    stack.callback(release)
    return data.nbytes


def _restore_forward(layer, original):
    if original is None:
        vars(layer).pop("forward", None)
    else:
        layer.forward = original


def _attach(layers, stack, cache_bytes, recent):
    pinned, total, gpu, scratch = 0, 0, 0, 0
    for layer in layers:
        factors = layer.mlp.branch.experts
        target = getattr(factors, "target", None)
        if not isinstance(target, OffloadedSplitExperts):
            raise TypeError("Expected a corrected offloaded split bank")
        data = target.bank.data
        total += data.nbytes
        with torch.cuda.device(target.device):
            pinned += _pin(data, stack)
            stage = _Mapped(target, cache_bytes, recent)
        stack.callback(setattr, factors, "target", target)
        # A graph containing a mapped pointer must not outlive registration,
        # even if the caller installs the decoder wrappers directly.
        stack.callback(_restore_forward, layer, vars(layer).get("forward"))
        factors.target = stage
        gpu += stage.nbytes
        scratch += stage.stage.scratch_nbytes
    return {
        "host_banks": len(layers),
        "host_mapped_bytes": total,
        "newly_registered_bytes": pinned,
        "device_bytes": gpu,
        "device_scratch_bytes": scratch,
        "prompt_cache_bytes": len(layers) * cache_bytes,
        "recent_slots_per_bank": recent,
    }


@contextmanager
def active(model, resident, mode, *, cache_bytes=0, recent=0):
    if recent and not cache_bytes:
        raise ValueError("Recent slots require a prompt cache")
    if mode not in ("mapped", "mapped_combined"):
        if cache_bytes:
            raise ValueError("Prompt cache needs mapped staging")
        yield None
        return
    layers = model.text.layers
    if type(resident) is not int or not 0 <= resident < len(layers):
        raise ValueError("Mapped staging requires offloaded experts")
    tail = list(layers)[resident:]
    devices = {layer.mlp.branch.device for layer in tail}
    if len(devices) != 1:
        raise ValueError("Use a single GPU for mapped staging")
    device = next(iter(devices))
    with ExitStack() as stack:
        try:
            yield _attach(tail, stack, cache_bytes, recent)
        finally:
            torch.cuda.synchronize(device)
