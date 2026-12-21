"""Teacher top-64 + residual mass and full-vocabulary top-1 for Qwen4.

Every row is a next-token distribution, including the first prediction and
excluding the last, unscored, logit. Retain only a small CPU sketch per row.
"""

from __future__ import annotations

import math

import torch

from rotquant.eval.statistics import bootstrap_mean_interval
from rotquant.teacher_targets import SparseTeacherTarget, capture_union_targets, sparse_teacher_kl
from scripts import qwen4_full_metrics as metrics
from scripts import qwen4_windows as stock

K = 64


def _check_logits(z):
    if z.shape != (stock.WIDTH - 1, stock.VOCAB) or z.dtype != torch.float32:
        raise ValueError("Expected one complete FP32 Qwen4 logit window")


class Reference:
    """Observe a single streamed BF16 teacher pass before discarding each logit buffer."""

    def __init__(self):
        self.indices = []
        self.logp = []
        self.top1 = []

    def observe(self, logits):
        _check_logits(logits)
        # topk's ordering of ties is unspecified. Retain the exact argmax separately.
        target = capture_union_targets(logits[None], K, 1.0)
        self.top1.append(logits.argmax(1).int().cpu())
        self.indices.append(target.indices[0])
        self.logp.append(torch.cat((target.log_probs[0], target.tail_log_prob[0, :, None]), 1))

    def finish(self, tokens, nll):
        if len(self.indices) != len(tokens):
            raise ValueError("Incomplete teacher windows")
        tensors = {
            "input_ids": tokens,
            "nll": nll,
            "ids": torch.stack(self.indices),
            "logp": torch.stack(self.logp),
            "top1": torch.stack(self.top1),
        }
        validate(tensors, tokens)
        return tensors


def validate(tensors, tokens):
    shape = (len(tokens), stock.WIDTH - 1)
    if (
        set(tensors) != {"input_ids", "nll", "ids", "logp", "top1"}
        or tokens.shape != (len(tokens), stock.WIDTH)
        or tensors["input_ids"].dtype != torch.int64
        or not torch.equal(tensors["input_ids"], tokens)
    ):
        raise ValueError("Wrong teacher input or score fields")
    ids, logp, nll, top1 = (tensors[k] for k in ("ids", "logp", "nll", "top1"))
    if (
        ids.shape != (*shape, K)
        or ids.dtype != torch.int32
        or not ((0 <= ids) & (ids < stock.VOCAB)).all()
        or not (ids.diff() > 0).all()
        or top1.shape != shape
        or top1.dtype != torch.int32
        or not ((0 <= top1) & (top1 < stock.VOCAB)).all()
        or logp.shape != (*shape, K + 1)
        or logp.dtype != torch.float32
        or not logp.isfinite().all()
        or (logp > 0).any()
        or (logp.double().logsumexp(-1).abs() > 2e-6).any()
        or nll.shape != shape
        or nll.dtype != torch.float32
        or not nll.isfinite().all()
        or (nll < 0).any()
    ):
        raise ValueError("Invalid teacher top-k support, mass or NLL")
    selected = logp[..., :K]
    maximum = selected.amax(-1, keepdim=True)
    best = (ids == top1[..., None]) & (selected == maximum)
    if (~best.any(-1) & (selected != maximum).any(-1)).any():
        raise ValueError("Inconsistent teacher argmax")
    hit = ids == tokens[:, 1:, None]
    projected = -(logp[..., :K] * hit).sum(-1)
    retained = hit.any(-1)
    if (
        not torch.allclose(projected[retained], nll[retained], atol=1e-5)
        or ((nll + logp[..., -1] < -1e-5) & ~retained).any()
    ):
        raise ValueError("Teacher partition disagrees with target losses")


class Comparison:
    def __init__(self, tensors, tokens):
        validate(tensors, tokens)
        self.teacher = tensors
        self.kl = []
        self.agreement = []

    def observe(self, logits):
        _check_logits(logits)
        i = len(self.kl)
        if i >= len(self.teacher["ids"]):
            raise ValueError("Extra candidate window")
        ids, logp = self.teacher["ids"][i], self.teacher["logp"][i]
        target = SparseTeacherTarget(
            ids,
            logp[:, :K],
            torch.ones_like(ids, dtype=torch.bool),
            logp[:, -1],
            1.0,
            stock.VOCAB,
        )
        kl = sparse_teacher_kl(logits - logits.amax(-1, keepdim=True), target)
        if not logits.isfinite().all() or not kl.isfinite().all():
            raise ValueError("Non-finite candidate logits or KL")
        self.kl.append(max(0.0, kl.double().mean().item()))
        matches = logits.argmax(1).cpu() == self.teacher["top1"][i]
        self.agreement.append(matches.double().mean().item())

    def finish(self, nll):
        if len(self.kl) != len(self.teacher["ids"]) or nll.dtype != torch.float32:
            raise ValueError("Incomplete candidate windows")
        report = metrics._paired(self.teacher["nll"], nll)
        delta = (nll.double() - self.teacher["nll"].double()).mean(1)
        # The upper endpoint of a central 90% interval is the 95th percentile.
        upper = 100 * math.expm1(bootstrap_mean_interval(delta, confidence=0.90)[1])
        report.update(
            point_below_2_percent=report["ppl_change_percent"] < 2,
            upper_95_below_2_percent=report["paired_bootstrap"]["ppl_change_percent_ci95"][1] < 2,
            one_sided_upper_95_percent=upper,
            confirmed_below_2_percent=max(report["ppl_change_percent"], upper) < 2,
            teacher_top_k=K,
            teacher_top_k_mass=1 - self.teacher["logp"][..., -1].double().exp().mean().item(),
            teacher_kl_definition="KL(teacher || candidate), nats, top-k teacher IDs and one "
            "tail bucket. Lower bound on full-vocabulary KL.",
        )
        for name, values in (
            ("teacher_topk_tail_kl", self.kl),
            ("top1_agreement", self.agreement),
        ):
            report[name] = sum(values) / len(values)
            report[name + "_by_document"] = values
            report["paired_bootstrap"][name + "_ci95"] = list(bootstrap_mean_interval(values))
        return report
