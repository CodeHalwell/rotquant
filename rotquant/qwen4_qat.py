"""Direct mixed binary/ternary QAT of a single routed Qwen4 projection.

Each self-contained frame has a header, digest, row and sign bitsets, FP16
Givens angles and group scales, then binary signs and five trits per byte.
The linear teacher is the original floating-point projection on its routed
inputs. Development error here measures projection outputs, not perplexity.
"""

from __future__ import annotations

import hashlib
import math
import struct

import numpy as np
import torch
from torch.nn import functional as F

from .rotate import fwht
from .ternary import _initial_scales

_HEADER = struct.Struct("<4sIIII")
_MAGIC = b"RQQ1"
_DIGEST = 32


def _size(rows, width, group_size, ternary):
    if (
        any(type(v) is not int or not 0 < v < 2**32 for v in (rows, width, group_size))
        or group_size < 2
        or group_size & (group_size - 1)
        or width % group_size
        or not 0 <= ternary <= rows
    ):
        raise ValueError(
            "expected positive dimensions, aligned power-of-two groups and valid row counts"
        )
    return (
        _HEADER.size
        + _DIGEST
        + (rows + 7) // 8
        + (width + 7) // 8
        + group_size
        + 2 * rows * (width // group_size)
        + ((rows - ternary) * width + 7) // 8
        + (ternary * width + 4) // 5
    )


def _count(rows, fraction):
    if type(rows) is not int or not 0 < rows < 2**32:
        raise ValueError("expected a positive row count")
    if type(fraction) not in (float, int) or not 0 <= fraction <= 1:
        raise ValueError("ternary_fraction must be in [0, 1]")
    return round(rows * fraction)


def packed_nbytes(rows, width, *, ternary_fraction=0.5, group_size=128):
    """Exact frame size including metadata, masks, stream padding and SHA-256."""
    return _size(rows, width, group_size, _count(rows, ternary_fraction))


def _givens(grouped, angles):
    # A shared orthogonal 2x2 transform for each adjacent pair in a block.
    a, b = grouped[..., ::2], grouped[..., 1::2]
    angles = angles.reshape(-1, 1, 1, angles.shape[-1])
    s, c = angles.sin(), angles.cos()
    return torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2)


def _inverse(codes, scales, angles, signs):
    z = codes * scales.unsqueeze(-1)
    return fwht(_givens(z, -angles)).flatten(-2) * signs[:, None, :]


def _pack_batch(mask, signs, angles, hard, scales):
    """Vectorised host encoding with independent per-frame SHA-256."""
    batch, rows, groups, group_size = hard.shape
    width = groups * group_size
    # All frames in a batch use the same count, but different mixed rows.
    selected = mask.detach().cpu().numpy()
    ternary = int(selected[0].sum())
    symbols = hard.detach().to(device="cpu", dtype=torch.int8).numpy()
    trits = symbols[selected].reshape(batch, ternary * width) + 1
    trits = np.pad(trits, ((0, 0), (0, -trits.shape[1] % 5))).reshape(batch, -1, 5)
    digits = trits.astype(np.uint8) @ np.array([1, 3, 9, 27, 81], dtype=np.uint8)
    binary = symbols[~selected].reshape(batch, (rows - ternary) * width) > 0

    def bits(values):
        return np.packbits(values, axis=-1, bitorder="little")

    def half(values):
        return values.detach().cpu().numpy().astype("<f2").reshape(batch, -1).view(np.uint8)

    header = _HEADER.pack(_MAGIC, rows, width, group_size, ternary)
    records = np.concatenate(
        (
            bits(selected),
            bits(signs.cpu().numpy() > 0),
            half(angles),
            half(scales),
            bits(binary),
            digits,
        ),
        axis=-1,
    )
    data = [header + row.tobytes() for row in records]
    return [f + hashlib.sha256(f).digest() for f in data]


def _verify(packed):
    if type(packed) is not bytes or len(packed) < _HEADER.size + _DIGEST:
        raise ValueError("invalid or truncated projection")
    magic, rows, width, group, count = _HEADER.unpack_from(packed)
    if magic != _MAGIC or len(packed) != _size(rows, width, group, count):
        raise ValueError("unexpected projection format or size")
    if hashlib.sha256(packed[:-_DIGEST]).digest() != packed[-_DIGEST:]:
        raise ValueError("projection hash mismatch")
    offset = _HEADER.size

    def take(n, dtype=np.uint8):
        nonlocal offset
        data = np.frombuffer(packed, dtype, count=n, offset=offset)
        offset += data.nbytes
        return data

    def bits(n):
        values = np.unpackbits(take((n + 7) // 8), bitorder="little")
        if values[n:].any():
            raise ValueError("nonzero bit padding")
        return values[:n]

    if bits(rows).sum() != count:
        raise ValueError("inconsistent ternary row mask")
    bits(width)
    angles = take(group // 2, "<f2")
    scales = take(rows * (width // group), "<f2")
    if not np.isfinite(angles).all() or not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("invalid projection parameters")
    bits((rows - count) * width)
    n = count * width
    raw = take((n + 4) // 5)
    if (raw >= 243).any() or (n % 5 and raw[-1] >= 3 ** (n % 5)):
        raise ValueError("invalid or padded trit code")
    return rows, width, group, count


def decode_stacked(frames, rows, width, *, ternary_fraction=0.5, group_size=128):
    """Decode trusted, preverified, uniformly shaped uint8 frames entirely on device.

    Use decode_batch for validation at load. This path is for repeated decoding
    of a subset of a verified layer. There is no device-to-host copy.
    """
    count = _count(rows, ternary_fraction)
    size = _size(rows, width, group_size, count)
    if (
        frames.dtype != torch.uint8
        or frames.ndim != 2
        or not len(frames)
        or frames.shape[1] != size
    ):
        raise ValueError("expected stacked uint8 projection frames of the planned size")
    batch = len(frames)
    offset = _HEADER.size

    def take(n):
        nonlocal offset
        raw = frames[:, offset : offset + n]
        offset += n
        return raw

    shifts = torch.arange(8, dtype=torch.uint8, device=frames.device)

    def bits(n):
        raw = take((n + 7) // 8)
        return ((raw.unsqueeze(-1) >> shifts) & 1).flatten(1)[:, :n]

    def half(n):
        # Reinterpret bytes at a fresh, aligned offset even for singleton batches.
        return take(2 * n).clone(memory_format=torch.contiguous_format).view(torch.float16).float()

    mask = bits(rows)
    signs = bits(width).float() * 2 - 1
    angles = half(group_size // 2)
    scales = half(rows * (width // group_size)).reshape(batch, rows, -1)
    binary = bits((rows - count) * width).reshape(batch, rows - count, width).to(torch.int8) * 2 - 1
    raw = take((count * width + 4) // 5)
    # Build the five base-three divisors without an integer power kernel or
    # a synchronous upload of a constant CPU tensor in the CUDA decode path.
    powers = torch.stack([shifts[0] + p for p in (1, 3, 9, 27, 81)])
    trits = ((raw.unsqueeze(-1) // powers) % 3).flatten(1)[:, : count * width]
    ternary = trits.reshape(batch, count, width).to(torch.int8) - 1
    # Each packed region is in sorted row order. Avoid boolean indexing, which
    # would synchronise the device on every routed call to discover the shape.
    order = mask.cumsum(-1)
    row = torch.arange(rows, device=frames.device)
    index = torch.where(mask.bool(), rows - count + order - 1, row - order)
    codes = torch.cat((binary, ternary), 1).gather(1, index[:, :, None].expand(-1, -1, width))
    return _inverse(codes.reshape(batch, rows, -1, group_size), scales, angles, signs)


def decode_batch(packed, *, device=None):
    """Validate and decode equally shaped frames. For repeated use see decode_stacked."""
    if isinstance(packed, torch.Tensor):
        if packed.dtype != torch.uint8 or packed.ndim != 2:
            raise ValueError("expected uint8 projection frames")
        if device is None:
            device = packed.device
        packed = [row.tobytes() for row in packed.cpu().numpy()]
    if not isinstance(packed, (list, tuple)) or not packed:
        raise ValueError("expected nonempty list of projection frames")
    shapes = {_verify(p) for p in packed}
    if len(shapes) != 1:
        raise ValueError("inconsistent packed layouts")
    rows, width, group, count = shapes.pop()
    frames = torch.frombuffer(bytearray(b"".join(packed)), dtype=torch.uint8).reshape(
        len(packed), -1
    )
    return decode_stacked(
        frames.to(device or "cpu"), rows, width, ternary_fraction=count / rows, group_size=group
    )


def decode(packed: bytes, *, device="cpu") -> torch.Tensor:
    """Verify a frame, unpack the integer codes and restore FP32 linear weights."""
    return decode_batch([packed], device=device)[0]


def _linear(x, w):
    return x.bmm(w.transpose(1, 2))


def _hard(latent, mask):
    signs = latent.ge(0).float().mul_(2).sub_(1)
    return signs.masked_fill_(mask[:, :, None, None] & (latent.abs() <= 0.5), 0)


def _initial(z, x_rot, target, count):
    batch, rows, _, group_size = z.shape
    binary = z.abs().mean(-1).clamp(2**-24, 65504)
    if not count:
        return binary, torch.zeros(batch, rows, dtype=torch.bool, device=z.device)
    ternary = _initial_scales(z.reshape(batch * rows, -1), group_size).view_as(binary)
    if count == rows:
        return ternary, torch.ones(batch, rows, dtype=torch.bool, device=z.device)

    def errors(code, scale):
        projected = _linear(x_rot, (code * scale.unsqueeze(-1)).flatten(-2))
        return (projected - target).square().mean(1)

    binary_error = errors(z.ge(0).float().mul_(2).sub_(1), binary)
    trits = torch.where(z.abs() > ternary.unsqueeze(-1) / 2, z.sign(), 0.0)
    benefit = binary_error - errors(trits, ternary)
    idx = benefit.argsort(descending=True, stable=True)[:, :count]
    mask = torch.zeros(batch, rows, dtype=torch.bool, device=z.device)
    mask.scatter_(1, idx, True)
    return torch.where(mask[:, :, None], ternary, binary), mask


def _fp16_ste(parameter):
    return parameter.detach().half().float() + (parameter - parameter.detach())


def _nmse(actual, target):
    return (actual - target).square().flatten(1).mean(-1) / target.square().flatten(1).mean(
        -1
    ).clamp_min(1e-24)


def _check(value, name):
    if (
        not isinstance(value, torch.Tensor)
        or not value.is_floating_point()
        or value.ndim != 3
        or not value.numel()
        or not torch.isfinite(value).all()
    ):
        raise ValueError(f"{name} must be a nonempty finite batch of matrices")


def _split(x, dev_x):
    _check(x, "x")
    if dev_x is None:
        if x.shape[1] < 2:
            raise ValueError("provide a development split or at least two input rows")
        split = max(1, x.shape[1] // 5)
        return x[:, :-split], x[:, -split:]
    _check(dev_x, "dev_x")
    if x.shape[::2] != dev_x.shape[::2]:
        raise ValueError("development layout mismatch")
    return x, dev_x


def _seeds(seed, batch):
    seeds = [seed + i for i in range(batch)] if type(seed) is int else seed
    if (
        not isinstance(seeds, (tuple, list))
        or len(seeds) != batch
        or any(type(v) is not int or not 0 <= v < 2**64 for v in seeds)
    ):
        raise ValueError("expected one unsigned 64-bit seed per projection")
    return seeds


def _train(weight, train, dev, teacher_x, teacher_dev, seeds, steps, fraction, group_size, learn):
    """All selection, including early fallback to PTQ, stays on device."""
    batch, rows, width = weight.shape
    train_y, dev_y = _linear(teacher_x, weight), _linear(teacher_dev, weight)
    signs = (
        torch.stack(
            [
                torch.randint(
                    2,
                    (width,),
                    generator=torch.Generator(device="cpu").manual_seed(s),
                    device="cpu",
                )
                for s in seeds
            ]
        ).to(device=train.device, dtype=torch.float32)
        * 2
        - 1
    )

    def rotate(values):
        return fwht((values * signs[:, None, :]).reshape(batch, values.shape[1], -1, group_size))

    z, train_rot, dev_rot = rotate(weight), rotate(train), rotate(dev)
    # Use only the original teacher calibration activations for the PTQ control.
    allocation_x = train_rot if teacher_x is train else rotate(teacher_x)
    scales, mask = _initial(z, allocation_x.flatten(-2), train_y, _count(rows, fraction))
    latent = (z / scales.unsqueeze(-1)).requires_grad_(True)
    log_scale = scales.log().requires_grad_(True)
    theta = torch.zeros(
        batch, group_size // 2, device=train.device, dtype=torch.float32, requires_grad=learn
    )
    active = z.ne(0).any(-1)
    optimizer = None
    if steps:
        optimizer = torch.optim.Adam(
            [
                {"params": [latent], "lr": 0.006},
                {"params": [log_scale], "lr": 0.012},
                {"params": [theta], "lr": 0.025},
            ]
        )
    history = []
    for step in range(steps + 1):
        angles = _fp16_ste(theta)
        scale = _fp16_ste(log_scale.exp().clamp(2**-24, 65504)) * active
        hard = _hard(latent, mask)
        with torch.no_grad():
            student = (hard * scale.unsqueeze(-1)).flatten(-2)
            out = _linear(_givens(dev_rot, angles).flatten(-2), student)
            score = _nmse(out, dev_y)
            history.append(score)
            if step == 0:
                baseline = (angles.detach(), hard.to(torch.int8), scale.detach())
                best, selected = score, baseline
            else:
                improve = score < best
                best = torch.minimum(score, best)
                selected = (
                    torch.where(improve[:, None], angles, selected[0]),
                    torch.where(improve[:, None, None, None], hard.to(torch.int8), selected[1]),
                    torch.where(improve[:, None, None], scale, selected[2]),
                )
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        clipped = latent.clamp(-1, 1)
        fake = hard + (clipped - clipped.detach())
        student = fake * scale.unsqueeze(-1)
        predicted = _linear(_givens(train_rot, angles).flatten(-2), student.flatten(-2))
        # Independent per-projection loss. A weight penalty protects directions
        # missing from the small set of tokens routed to this expert.
        loss = _nmse(predicted, train_y) + 0.1 * _nmse(_givens(student, -angles), z)
        loss.sum().backward()
        optimizer.step()
    return mask, signs, baseline, selected, torch.stack(history, dim=1)


def _reconstruct(state, signs):
    angles, hard, scale = state
    return _inverse(hard, scale, angles, signs)


def _finalise(result, dev, target, seeds, steps, train_tokens, learn):
    mask, signs, baseline, selected, scores = result
    angles, hard, scale = selected
    records = _pack_batch(mask, signs, angles, hard, scale)
    # Reload the actual frames. Check that no symbol, parameter or padding
    # error can enter the measured scores.
    restored = decode_batch(records, device=dev.device)
    if not torch.equal(restored, _reconstruct(selected, signs)):
        raise RuntimeError("packed projection changed on reload")
    best_nmse = _nmse(_linear(dev, restored), target)
    first_nmse = _nmse(_linear(dev, _reconstruct(baseline, signs)), target)
    # FP32 operation order differs for rotating the input and undoing the
    # rotation on decoded weights. Keep the measured decoded control on ties.
    fallback = (best_nmse >= first_nmse) & (scores.argmin(1) > 0)
    if fallback.any():
        fixed = _pack_batch(mask, signs, *baseline)
        records = [fixed[i] if flag else records[i] for i, flag in enumerate(fallback.tolist())]
        restored = decode_batch(records, device=dev.device)
        best_nmse = _nmse(_linear(dev, restored), target)
    angles = torch.where(fallback[:, None], baseline[0], angles)
    details = torch.stack(
        [
            first_nmse,
            best_nmse,
            angles.square().mean(-1).sqrt(),
            mask.sum(-1),
            torch.where(fallback, 0, scores.argmin(1)),
        ],
        1,
    )
    if not torch.isfinite(details).all() or not torch.isfinite(scores).all():
        raise FloatingPointError("nonfinite projection training errors")
    _, rows, width = restored.shape
    group_size = hard.shape[-1]
    metrics = []
    for b, (packed, values, history) in enumerate(
        zip(records, details.tolist(), scores.tolist(), strict=True)
    ):
        fixed, best, rms, ternary_rows, step = values
        if len(packed) != _size(rows, width, group_size, int(ternary_rows)):
            raise RuntimeError("projection size differs from byte plan")
        metrics.append(
            {
                "bytes": len(packed),
                "bpw": 8 * len(packed) / (rows * width),
                "rows": rows,
                "width": width,
                "group_size": group_size,
                "ternary_rows": int(ternary_rows),
                "seed": seeds[b],
                "steps": steps,
                "best_step": int(step),
                "fixed_nmse": fixed,
                "best_nmse": best,
                "dev_nmse": history,
                "train_tokens": train_tokens,
                "dev_tokens": dev.shape[1],
                "learn_rotation": learn,
                "angle_rms": rms,
                "sha256": hashlib.sha256(packed).hexdigest(),
            }
        )
    return records, metrics, restored


def _validate(weight, x, dev_x, seed, steps, ternary_fraction, group_size, learn_rotation):
    _check(weight, "weight")
    x, dev_x = _split(x, dev_x)
    batch, rows, width = weight.shape
    if (batch, width) != x.shape[::2]:
        raise ValueError("activation batch and width must match the weight")
    packed_nbytes(rows, width, ternary_fraction=ternary_fraction, group_size=group_size)
    if type(steps) is not int or steps < 0 or type(learn_rotation) is not bool:
        raise ValueError("expected nonnegative integer steps and a boolean learn_rotation")
    return (
        weight.detach().to(x.device, torch.float32),
        x.detach().float(),
        dev_x.detach().to(x.device, torch.float32),
        _seeds(seed, batch),
    )


@torch.inference_mode(False)
@torch.enable_grad()
def fit_batch(
    weight,
    x,
    *,
    steps=8,
    seed=0,
    ternary_fraction=0.5,
    group_size=128,
    dev_x=None,
    learn_rotation=True,
    teacher_x=None,
    teacher_dev_x=None,
):
    """Fit [experts, out, in] weights with [experts, tokens, in] activations.

    An integer seed increments once per expert. Alternatively pass a list for
    reproducibility across batch layouts. For asymmetric reconstruction supply
    the paired original activations in teacher_x and teacher_dev_x.
    """
    if teacher_x is not None or teacher_dev_x is not None:
        if teacher_x is None or (dev_x is None) != (teacher_dev_x is None):
            raise ValueError("expected matching train/development teacher inputs")
        teacher_x, teacher_dev_x = _split(teacher_x, teacher_dev_x)
    weight, x, dev_x, seeds = _validate(
        weight, x, dev_x, seed, steps, ternary_fraction, group_size, learn_rotation
    )
    if teacher_x is None:
        teacher_x, teacher_dev_x = x, dev_x
    elif teacher_x.shape != x.shape or teacher_dev_x.shape != dev_x.shape:
        raise ValueError("teacher and student inputs must align")
    else:
        teacher_x = teacher_x.detach().to(x.device, torch.float32)
        teacher_dev_x = teacher_dev_x.detach().to(x.device, torch.float32)
    with torch.autocast(device_type=x.device.type, enabled=False):
        result = _train(
            weight,
            x,
            dev_x,
            teacher_x,
            teacher_dev_x,
            seeds,
            steps,
            ternary_fraction,
            group_size,
            learn_rotation,
        )
        frames, metrics, _ = _finalise(
            result, dev_x, _linear(teacher_dev_x, weight), seeds, steps, x.shape[1], learn_rotation
        )
    return frames, metrics


def fit(
    weight: torch.Tensor,
    x: torch.Tensor,
    *,
    steps: int = 8,
    seed: int = 0,
    ternary_fraction: float = 0.5,
    group_size: int = 128,
    dev_x: torch.Tensor | None = None,
    learn_rotation: bool = True,
) -> tuple[bytes, dict]:
    """Fit one [out,in] source projection on [tokens,in] routed activations.

    Supply separate development inputs or reserve the final fifth of the rows.
    Step zero is fixed signed Hadamard PTQ. Set learn_rotation=False for a
    control with trainable codes and scales at the same byte cost.
    """

    def batch(t):
        if not isinstance(t, torch.Tensor) or t.ndim != 2:
            raise ValueError("expected a projection or activation matrix")
        return t.unsqueeze(0)

    frames, metrics = fit_batch(
        batch(weight),
        batch(x),
        steps=steps,
        seed=seed,
        ternary_fraction=ternary_fraction,
        group_size=group_size,
        dev_x=None if dev_x is None else batch(dev_x),
        learn_rotation=learn_rotation,
    )
    return frames[0], metrics[0]


def _hidden(x, gate_up):
    g, u = _linear(x, gate_up).chunk(2, dim=-1)
    return F.silu(g) * u


@torch.inference_mode(False)
@torch.enable_grad()
def fit_pair(
    gate_up,
    down,
    x,
    *,
    steps=8,
    seed=0,
    gate_fraction=0.5,
    down_fraction=0.5,
    dev_x=None,
    group_size=128,
    learn_rotation=True,
):
    """Fit batches of fused gate/up and down projections with teacher supervision.

    Score the full gated expert on development tokens, training down projections
    from the selected packed hidden states to the original expert outputs. Fall
    back to the pair of fixed PTQ frames if the learned pair performs worse.
    """
    gate_up, x, dev_x, seeds = _validate(
        gate_up, x, dev_x, seed, steps, gate_fraction, group_size, learn_rotation
    )
    _check(down, "down")
    batch, features, width = gate_up.shape
    if features % 2 or down.shape != (batch, width, features // 2):
        raise ValueError("expected [E,2H,W] gate_up and [E,W,H] down")
    packed_nbytes(width, features // 2, group_size=group_size, ternary_fraction=down_fraction)
    down = down.detach().to(x.device, torch.float32)
    down_seeds = [s ^ 0x5EED5EED for s in seeds]
    with torch.autocast(device_type=x.device.type, enabled=False):
        gate_fit = _train(
            gate_up, x, dev_x, x, dev_x, seeds, steps, gate_fraction, group_size, learn_rotation
        )
        gates, gate_metrics, student = _finalise(
            gate_fit, dev_x, _linear(dev_x, gate_up), seeds, steps, x.shape[1], learn_rotation
        )
        hidden, dev_hidden = _hidden(x, student), _hidden(dev_x, student)
        teacher_hidden, teacher_dev = _hidden(x, gate_up), _hidden(dev_x, gate_up)
        target = _linear(teacher_dev, down)
        down_fit = _train(
            down,
            hidden,
            dev_hidden,
            teacher_hidden,
            teacher_dev,
            down_seeds,
            steps,
            down_fraction,
            group_size,
            learn_rotation,
        )
        downs, down_metrics, _ = _finalise(
            down_fit, dev_hidden, target, down_seeds, steps, x.shape[1], learn_rotation
        )
        fixed_hidden = _hidden(dev_x, _reconstruct(gate_fit[2], gate_fit[1]))
        fixed = _linear(fixed_hidden, _reconstruct(down_fit[2], down_fit[1]))
        fixed_nmse = _nmse(fixed, target).tolist()
    if not all(math.isfinite(v) for v in fixed_nmse):
        raise FloatingPointError("nonfinite expert development error")
    fallback = [m["best_nmse"] > v for m, v in zip(down_metrics, fixed_nmse, strict=True)]
    if any(fallback):
        for fit_result, frames, metrics in (
            (gate_fit, gates, gate_metrics),
            (down_fit, downs, down_metrics),
        ):
            base = _pack_batch(fit_result[0], fit_result[1], *fit_result[2])
            for i, use_base in enumerate(fallback):
                if use_base:
                    frames[i] = base[i]
                    old = metrics[i]
                    error = old["fixed_nmse"] if frames is gates else fixed_nmse[i]
                    metrics[i] = {
                        **old,
                        "best_nmse": error,
                        "best_step": 0,
                        "angle_rms": 0.0,
                        "sha256": hashlib.sha256(base[i]).hexdigest(),
                    }
    results = []
    for i, (g, d) in enumerate(zip(gate_metrics, down_metrics, strict=True)):
        size = g["bytes"] + d["bytes"]
        results.append(
            {
                "gate": g,
                "down": d,
                "bytes": size,
                "bpw": 8 * size / (3 * width * (features // 2)),
                "fixed_nmse": fixed_nmse[i],
                "best_nmse": d["best_nmse"],
                "fallback": fallback[i],
            }
        )
    return gates, downs, results
