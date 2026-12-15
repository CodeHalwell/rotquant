"""Paired next-token fidelity and document-level uncertainty for a locked export."""

from __future__ import annotations

import math

import torch

from ..teacher_targets import capture_union_targets, sparse_teacher_kl


class TeacherReference:
    """Retain only CPU top-k + tail and the actual argmax, indexed by document and offset."""

    def __init__(self, rows, top_k):
        self.rows = [row.detach().cpu().clone() for row in rows]
        self.top_k = top_k
        self.chunks = {}
        self.vocab = None
        self.kl = [0.0] * len(rows)
        self.matches = [0] * len(rows)
        self.positions = [0] * len(rows)

    def capture(self, document, start, logits):
        if (document, start) in self.chunks:
            raise ValueError("duplicate teacher chunk")
        if self.vocab is not None and self.vocab != logits.size(-1):
            raise ValueError("teacher vocabulary changed")
        self.vocab = logits.size(-1)
        self.chunks[document, start] = (
            capture_union_targets(logits, self.top_k, 1.0),
            logits.argmax(-1).cpu(),
        )

    def compare(self, document, start, logits):
        if self.positions[document] != start or (document, start) not in self.chunks:
            raise ValueError("missing or out-of-order teacher chunk")
        target, top1 = self.chunks.pop((document, start))
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite candidate logits")
        # sparse_teacher_kl normalises the selected classes and the residual bucket together.
        scores = logits.float()
        divergence = sparse_teacher_kl(scores - scores.amax(-1, keepdim=True), target)
        if not torch.isfinite(divergence).all():
            raise ValueError("non-finite teacher KL")
        self.kl[document] += divergence.cpu().double().sum().item()
        self.matches[document] += (logits.argmax(-1).cpu() == top1).sum().item()
        self.positions[document] += top1.numel()

    def metrics(self, rows):
        if (
            self.chunks
            or len(rows) != len(self.rows)
            or any(
                not torch.equal(a.cpu(), b) or n != b.numel() - 1
                for a, b, n in zip(rows, self.rows, self.positions)
            )
        ):
            raise ValueError("teacher and candidate windows or target coverage differ")
        size = sum(self.positions)
        return {
            "comparison": "source_to_export",
            "distribution": "full" if self.vocab <= self.top_k else "teacher_top_k_plus_tail",
            "top_k": min(self.top_k, self.vocab),
            "tokens": size,
            "mean_teacher_kl": max(0.0, math.fsum(self.kl) / size),
            "top1_agreement": sum(self.matches) / size,
            "document_kl": [max(0.0, k / n) for k, n in zip(self.kl, self.positions)],
            "document_top1": [m / n for m, n in zip(self.matches, self.positions)],
        }


def paired_quality(rows, baseline, measured, limit):
    """One-sided 95% upper bound on the pooled, target-weighted PPL increase.

    Resample paired documents, never individual tokens. Use a cluster-robust
    ratio standard error with a t critical value for small samples.
    """
    differences, counts = [], []
    for name in ("test", "long_test"):
        counts.extend(ids.numel() - 1 for ids in rows[name])
        differences.extend(
            b - a
            for _, a, b in zip(
                rows[name],
                baseline[name]["document_nll"],
                measured[name]["document_nll"],
                strict=True,
            )
        )
    n, tokens = len(counts), sum(counts)
    if n < 2 or min(counts) <= 0 or not all(map(math.isfinite, differences)):
        raise ValueError("need at least two finite paired documents")
    weights = torch.tensor(counts, dtype=torch.float64)
    weighted = weights * torch.tensor(differences, dtype=torch.float64)
    delta = weighted.sum().item() / tokens
    if n < 30:
        from scipy.stats import t

        residuals = weighted - weights * delta
        se = math.sqrt(n / (n - 1) * residuals.square().sum().item()) / tokens
        upper = delta + float(t.ppf(0.95, n - 1)) * se
        method = "paired_document_t"
    else:
        generator = torch.Generator().manual_seed(17)
        draws = []
        for _ in range(20):
            indices = torch.randint(n, (100, n), generator=generator)
            draws.append(weighted[indices].sum(1) / weights[indices].sum(1))
        upper = torch.quantile(torch.cat(draws), 0.95).item()
        method = "paired_document_bootstrap_2000_seed17"
    return {
        "tokens": tokens,
        "documents": n,
        "increase": math.expm1(delta),
        "upper_95": math.expm1(upper),
        "method": method,
        "passed": max(delta, upper) < math.log1p(limit),
    }
