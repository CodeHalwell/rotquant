"""Optional discrete refinement for the existing mixed binary/ternary RQQ1 frame.

Start from an equal-step fixed-rotation QAT pair. Fit the original projection
and its teacher outputs together, then compare complete decoded experts. This
uses the ternary scale objective of Li et al. (arXiv:1605.04711), asymmetric
reconstruction (arXiv:2004.10568) and the activation Gram matrix underlying
GPTQ (arXiv:2210.17323). The discrete prefix search is local to this encoder.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

from . import qwen4_qat as qat


def _warm(frames, device):
    """Recover exact symbols from the fixed QAT frames just returned by fit_pair."""
    _, rows, width, group, count = qat._HEADER.unpack_from(frames[0])
    b = len(frames)
    data = np.frombuffer(b"".join(frames), dtype=np.uint8).reshape(b, -1)
    offset = qat._HEADER.size

    def take(size):
        nonlocal offset
        value = data[:, offset : offset + size]
        offset += size
        return value

    def bits(size):
        return np.unpackbits(take((size + 7) // 8), axis=1, count=size, bitorder="little")

    mask = bits(rows).astype(bool)
    signs = bits(width).astype(np.float32) * 2 - 1
    if take(group).any():
        raise ValueError("Expected a fixed-angle QAT warm start")
    scales = take(2 * rows * (width // group)).view("<f2").astype(np.float32)
    codes = np.empty((b, rows, width), dtype=np.int8)
    codes[~mask] = bits((rows - count) * width).reshape(-1, width).astype(np.int8) * 2 - 1
    digits = take((count * width + 4) // 5)
    powers = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
    trits = (digits[..., None] // powers % 3).reshape(b, -1)[:, : count * width]
    codes[mask] = trits.reshape(-1, width).astype(np.int8) - 1
    return (
        torch.from_numpy(mask).to(device),
        torch.from_numpy(signs).to(device),
        torch.from_numpy(codes).to(device, torch.float32).view(b, rows, -1, group),
        torch.from_numpy(scales).to(device).view(b, rows, -1),
    )


def _gradient(w, z, x, target, ridge):
    # Minimise ||x @ w.T - target||² + ridge * ||w - z||² per output row.
    # z and x are already in the same rotated basis. Use half the gradient.
    residual = qat._linear(x.flatten(-2), w.flatten(-2)) - target
    gradient = residual.transpose(1, 2).bmm(x.flatten(-2)).view_as(w)
    gradient.addcmul_(w - z, ridge)
    return gradient


def _angles(w, z, x, target, ridge):
    """One damped diagonal Gauss-Newton step on shared adjacent pairs."""
    grad = _gradient(w, z, x, target, ridge)
    even, odd = w[..., ::2], w[..., 1::2]
    # Rotating x by theta is equivalent to turning w by -theta.
    tangent = (grad[..., ::2] * odd - grad[..., 1::2] * even).sum((1, 2))
    curvature = x.square().sum(1, keepdim=True) + ridge
    diag = curvature[..., ::2] * odd.square() + curvature[..., 1::2] * even.square()
    cross = (x[..., ::2] * x[..., 1::2]).sum(1, keepdim=True)
    diagonal = (diag - 2 * cross * even * odd).sum((1, 2)).clamp_min(1e-20)
    return (-0.5 * tangent / diagonal).clamp(-0.1, 0.1).half().float()


def _moves(codes, scales, mask, z, x, target, ridge, limit):
    """Take the best prefix of individually ranked edits for every output row.

    The prefix cost includes all cross terms from correlated input channels.
    Work per row is O(width + limit * tokens), without forming a dense Hessian.
    """
    b, rows, groups, group = codes.shape
    n = min(limit, groups * group)
    scale = scales.unsqueeze(-1)
    w = codes * scale
    grad = _gradient(w, z, x, target, ridge)
    h = x.square().sum(1, keepdim=True) + ridge
    # Exact discrete minimiser along a single coordinate at the current scale.
    centre = w * h - grad
    proposal = centre.ge(0).float().mul_(2).sub_(1)
    proposal.masked_fill_(mask[:, :, None, None] & (centre.abs() <= 0.5 * scale * h), 0)
    delta = (proposal - codes) * scale
    gain = -delta * (2 * grad + h * delta)
    values, indices = gain.flatten(-2).topk(n, sorted=True)
    changes = delta.flatten(-2).gather(2, indices)
    # Candidate i contributes changes[i]*x[:,i] to this output's residual.
    cols = x.flatten(-2).gather(2, indices.reshape(b, 1, -1).expand(-1, x.size(1), -1))
    effects = cols.view(b, x.size(1), rows, n) * changes[:, None]
    exact = (values + effects.square().sum(1)).cumsum(2) - effects.cumsum(3).square().sum(1)
    best, end = exact.max(-1, keepdim=True)
    take = (best > 0) & (torch.arange(n, device=x.device) <= end)
    flat = codes.flatten(-2)
    chosen = torch.where(take, proposal.flatten(-2).gather(2, indices), flat.gather(2, indices))
    return flat.scatter(2, indices, chosen).view_as(codes)


def _rescale(codes, scales, z, x, target, ridge):
    """Refit all scales jointly via a diagonally preconditioned line search."""
    b, rows = codes.shape[:2]
    # One design column per code group. Avoid one factorisation per output.
    design = torch.matmul(codes.transpose(1, 2), x.transpose(1, 2).transpose(2, 3))
    design = design.transpose(1, 2)
    residual = (design * scales[..., None]).sum(2) - target.transpose(1, 2)
    penalty = ridge.squeeze(-1)
    curvature = penalty * codes.square().sum(-1)
    grad = (design * residual.unsqueeze(2)).sum(-1)
    grad += curvature * scales - penalty * (codes * z).sum(-1)
    direction = grad / (design.square().sum(-1) + curvature).clamp_min(1e-20)
    change = (design * direction[..., None]).sum(2)
    denom = change.square().sum(-1) + (curvature * direction.square()).sum(-1)
    step = (grad * direction).sum(-1) / denom.clamp_min(1e-20)
    proposed = (scales - step[..., None] * direction).clamp(0, 65504).half().float()
    # Clipping and FP16 rounding can move us off the minimising line.
    delta = proposed - scales
    diff = (2 * grad * delta + curvature * delta.square()).sum(-1)
    diff += (design * delta[..., None]).sum(2).square().sum(-1)
    return torch.where((diff < 0).view(b, rows, 1), proposed, scales)


def _refine(frames, weight, train, teacher, rounds, damping, moves, learn):
    mask, signs, codes, scales = _warm(frames, train.device)
    b, _, _, group = codes.shape

    def rotate(t):
        return qat.fwht((t * signs[:, None]).reshape(b, t.shape[1], -1, group))

    z, x = rotate(weight), rotate(train)
    target = qat._linear(teacher, weight)
    ridge = damping * x.square().sum(1, keepdim=True).mean((2, 3), keepdim=True)
    if learn:
        angles = _angles(codes * scales[..., None], z, x, target, ridge)
        z, x = qat._givens(z, angles), qat._givens(x, angles)
    else:
        angles = x.new_zeros(b, group // 2)
    for _ in range(rounds):
        codes = _moves(codes, scales, mask, z, x, target, ridge, moves)
        scales = _rescale(codes, scales, z, x, target, ridge)
    packed = qat._pack_batch(mask, signs, angles, codes, scales)
    return packed, qat.decode_batch(packed, device=train.device), angles.square().mean(1).sqrt()


@torch.no_grad()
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
    rounds=2,
    damping=4.0,
    moves=8,
):
    """Return RQQ1 gate/down frames and development measurements per expert.

    `steps` counts fixed-angle QAT updates. `rounds` controls additional
    hard-code and group-scale updates. Zero rounds returns the exact control.
    `learn_rotation` enables an angular correction before discrete refinement.
    """
    if (
        type(rounds) is not int
        or rounds < 0
        or type(moves) is not int
        or moves < 1
        or type(damping) not in (int, float)
        or not math.isfinite(damping)
        or damping <= 0
        or type(learn_rotation) is not bool
    ):
        raise ValueError("Invalid refinement options")
    original_gates, original_downs, metrics = qat.fit_pair(
        gate_up,
        down,
        x,
        steps=steps,
        seed=seed,
        gate_fraction=gate_fraction,
        down_fraction=down_fraction,
        dev_x=dev_x,
        group_size=group_size,
        learn_rotation=False,
    )
    if not rounds:
        return original_gates, original_downs, metrics
    return _from_control(
        gate_up,
        down,
        x,
        dev_x,
        original_gates,
        original_downs,
        metrics,
        steps=steps,
        rounds=rounds,
        damping=damping,
        moves=moves,
        learn_rotation=learn_rotation,
    )


@torch.no_grad()
def _from_control(
    gate_up,
    down,
    x,
    dev_x,
    original_gates,
    original_downs,
    metrics,
    *,
    steps,
    rounds,
    damping,
    moves,
    learn_rotation,
):
    """Reuse one trusted, fixed QAT control in matched ablations. Mutates metrics."""
    train, dev = qat._split(x, dev_x)
    with torch.autocast(device_type=x.device.type, enabled=False):
        train, dev = train.float(), dev.to(x.device, torch.float32)
        gate_up = gate_up.to(x.device, torch.float32)
        down = down.to(x.device, torch.float32)
        args = rounds, damping, moves, learn_rotation
        gates, gate, ga = _refine(original_gates, gate_up, train, train, *args)
        downs, proj, da = _refine(
            original_downs, down, qat._hidden(train, gate), qat._hidden(train, gate_up), *args
        )
        predicted = qat._linear(qat._hidden(dev, gate), proj)
        target = qat._linear(qat._hidden(dev, gate_up), down)
        pair_loss = qat._nmse(predicted, target)
        gate_loss = qat._nmse(qat._linear(dev, gate), qat._linear(dev, gate_up))
        measured = torch.stack((pair_loss, gate_loss, ga, da), 1).tolist()
    for i, (item, (loss, g_loss, g_angle, d_angle)) in enumerate(
        zip(metrics, measured, strict=True)
    ):
        if not all(map(math.isfinite, (loss, g_loss, g_angle, d_angle))):
            raise FloatingPointError("Nonfinite expert refinement")
        item["warm_nmse"] = item["best_nmse"]
        item["refined_nmse"] = loss
        item["refined"] = loss < item["warm_nmse"]
        item["refinement_rounds"] = rounds
        item["refinement_damping"] = damping
        item["refinement_moves"] = moves
        item["refinement_angles"] = learn_rotation
        if not item["refined"]:
            gates[i], downs[i] = original_gates[i], original_downs[i]
            continue
        item.update(best_nmse=loss, fallback=False)
        for key, frame, nmse, angle in (
            ("gate", gates[i], g_loss, g_angle),
            ("down", downs[i], loss, d_angle),
        ):
            m = item[key]
            m["warm_step"] = m["best_step"]
            m["qat_steps"] = steps
            m["dev_nmse"].append(nmse)
            m.update(
                sha256=hashlib.sha256(frame).hexdigest(),
                best_step=steps + 1,
                steps=steps + 1,
                best_nmse=nmse,
                angle_rms=angle,
                learn_rotation=learn_rotation,
            )
    return gates, downs, metrics
