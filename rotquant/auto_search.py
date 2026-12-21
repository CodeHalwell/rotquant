"""Budgeted allocation over reusable fitted projections, independent of architecture."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

from .auto_bank import Variant
from .dynamic import _repair_exact_byte_selection


def fingerprint(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def recipe_id(plan):
    return fingerprint({name: v.key for name, v in plan.items()})


def shortlist(table: dict[str, list[Variant]]) -> dict[str, list[Variant]]:
    """Reject dominated choices. Never substitute a different matrix for this one."""
    if not table:
        raise ValueError("no calibrated projections")
    result = {}
    for name, choices in table.items():
        kept = []
        for item in sorted(choices, key=lambda v: (v.nbytes, v.score, v.key)):
            if (
                item.name != name
                or not math.isfinite(item.score)
                or item.score < 0
                or item.nbytes <= 0
            ):
                raise ValueError("invalid per-projection cost")
            if not kept or item.score < kept[-1].score:
                kept.append(item)
        if not kept:
            raise ValueError(f"no packed variants for {name}")
        result[name] = kept
    return result


def _label(item):
    return "ternary" if item.ternary else item.bits


def sensitivity_profile(table):
    """Compare relative errors at the same nominal width across projection roles."""
    by_role = defaultdict(list)
    for name, entries in table.items():
        for item in entries:
            by_role[f"{name.split('.')[-1]}:{_label(item)}"].append(item.score)
    return {k: statistics.median(values) for k, values in sorted(by_role.items())}


def prior_profile(directory: Path, architecture: str, model_hash: str):
    """One vote per *other* model. Never load old weights, test results or prompts."""
    sources = defaultdict(lambda: defaultdict(list))
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text())
        if path.stem != fingerprint(record):
            raise ValueError("invalid calibration profile checksum")
        if record["architecture"] != architecture or record["model"] == model_hash:
            continue
        for role, score in record["scores"].items():
            if not math.isfinite(score) or score < 0:
                raise ValueError("invalid historical sensitivity")
            sources[record["model"]][role].append(score)
    # Repeated calibration sets may have different width and role coverage.
    # Collapse each role within a model before combining across models.
    values = defaultdict(list)
    for profile in sources.values():
        for role, scores in profile.items():
            values[role].append(statistics.median(scores))
    return {k: statistics.median(v) for k, v in values.items()}, len(sources)


def refinement_sites(table, prior, count):
    """Spend extra fitting on hard projections. A family prior can only influence priority."""

    def difficulty(name):
        entry = min(table[name], key=lambda v: (abs(v.bits - 4), v.score))
        role = f"{name.split('.')[-1]}:{_label(entry)}"
        return 0.8 * entry.score + 0.2 * prior.get(role, entry.score)

    return sorted(table, key=lambda name: (-difficulty(name), name))[:count]


def size(plan):
    return sum(v.nbytes for v in plan.values())


def _swaps(plan, pool):
    """Try equal-cost precision exchanges in order of additive proxy penalty."""
    down = defaultdict(list)
    up = []
    for name, current in plan.items():
        for option in pool[name]:
            delta = option.nbytes - current.nbytes
            if delta < 0:
                down[-delta].append((option.score - current.score, name, option))
            elif delta > 0:
                up.append((delta, option.score - current.score, name, option))
    # Bound the number of considered partners per upgrade on wide/MoE graphs.
    for cost in down:
        down[cost].sort(key=lambda row: row[:2])
    choices = []
    for cost, penalty, name, upgrade in up:
        for loss, other, downgrade in down[cost][:4]:
            if name != other:
                choices.append((penalty + loss, name, other, upgrade, downgrade))
    for _, a, b, x, y in sorted(choices, key=lambda row: row[:3]):
        yield {**plan, a: x, b: y}


@dataclass
class Trial:
    plan: dict[str, Variant]
    metrics: dict
    total_bytes: int
    delta: float
    passes: bool
    stage: str

    @property
    def key(self):
        return recipe_id(self.plan)

    def record(self):
        return {
            "recipe": self.key,
            "stage": self.stage,
            "formats": dict(Counter(v.format for v in self.plan.values())),
            "widths": dict(Counter(_label(v) for v in self.plan.values())),
            "ternary_blocks": dict(
                Counter(v.rotation_block for v in self.plan.values() if v.ternary)
            ),
            "estimated_bytes": self.total_bytes,
            "selection": self.metrics,
            "increase": self.delta,
            "passes_selection": self.passes,
        }


def initial_plan(table, stats):
    """Find the smaller lossless representation of each imported projection."""
    if "initial" not in stats:
        return None
    parents = {k: v["request"]["parent"] for k, v in stats["joint"]["encodings"].items()}
    return {
        name: min(
            (v for v in choices if parents.get(v.key, v.key) == stats["initial"][name]),
            key=lambda v: v.nbytes,
        )
        for name, choices in table.items()
    }


def upgrade_options(initial, pool):
    options = []
    for name, old in initial.items():
        for v in pool[name]:
            if v.bits > old.bits and v.score < old.score and not v.ternary:
                extra = v.nbytes - old.nbytes
                options.append(((old.score - v.score) / max(1, extra), name, v))
    return sorted(options, key=lambda item: (-item[0], item[1], item[2].key))


def improvements(initial, pool, cap):
    """Spend spare bytes on higher precision while keeping all other prior fits."""
    remaining = cap - size(initial)
    options = upgrade_options(initial, pool)
    for fraction in (1.0, 0.5):
        plan = initial.copy()
        budget = int(remaining * fraction)
        for _, name, v in options:
            cost = v.nbytes - plan[name].nbytes
            if cost <= budget and v.score < plan[name].score:
                plan[name] = v
                budget -= cost
        if size(plan) <= cap:
            yield plan


def rank_trials(trials, objective="smallest"):
    if objective == "quality":
        return sorted(
            (t for t in trials if t.passes), key=lambda t: (t.delta, t.total_bytes, t.key)
        )
    return sorted((t for t in trials if t.passes), key=lambda t: (t.total_bytes, t.delta, t.key))


def below_limit(ppl: float, baseline: float, tolerance: float) -> bool:
    """Compare the reported decimal PPLs at a strict fractional increase limit."""
    if (
        not math.isfinite(baseline)
        or baseline < 1
        or not math.isfinite(ppl)
        or ppl < 1
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("invalid perplexity or tolerance")
    # Multiplying floats can round the boundary up. For example, 1.111 is
    # exactly 1% over 1.1, but 1.111 < 1.1 * 1.01 evaluates to True.
    return Fraction(str(ppl)) < Fraction(str(baseline)) * (1 + Fraction(str(tolerance)))


def search(
    table,
    *,
    fixed,
    cap,
    baseline,
    tolerance,
    max_trials,
    measure,
    initial=None,
    objective="smallest",
    block_plans=(),
    time_left=lambda: 30.0,
    record=lambda trial: None,
):
    """Explore both endpoints and refine the measured size/quality boundary.

    Only selection rows enter this stage. An additive optimum is a proposal,
    never evidence that the full model meets the quality target.
    """
    if (
        type(baseline["tokens"]) is not int
        or baseline["tokens"] <= 0
        or not math.isfinite(baseline["ppl"])
        or baseline["ppl"] < 1
    ):
        raise ValueError("invalid selection baseline")
    pool = shortlist(table)
    minimum = {name: row[0] for name, row in pool.items()}
    largest = {name: row[-1] for name, row in pool.items()}
    low = fixed + size(minimum)
    ceiling = fixed + size(largest)
    high = ceiling if cap is None else min(cap, ceiling)
    if low > high:
        return []
    state = AllocationSearch(
        pool, fixed, baseline, tolerance, max_trials, measure, time_left, record
    )
    if initial is not None and (cap is None or fixed + size(initial) <= cap):
        state.run(initial, "prior")
    if objective == "quality":
        state.quality(low, high, initial, block_plans)
        return state.trials
    first = state.run(minimum, "minimum")
    if first is None or first.passes:
        return state.trials
    if high > low and not state.full:
        state.run(state.at_budget(high), "quality")
    subdivide(state.trials, state.run, state.at_budget, low, high, block_plans, max_trials)
    seeds = exchange_seeds(state.trials, state.run, low, high, block_plans, max_trials)
    for seed in seeds:
        state.exchange(seed)
    return state.trials


@dataclass
class AllocationSearch:
    pool: dict
    fixed: int
    baseline: dict
    tolerance: float
    max_trials: int
    measure: Callable
    time_left: Callable
    record: Callable
    trials: list[Trial] = field(default_factory=list, init=False)

    @property
    def full(self):
        return len(self.trials) >= self.max_trials

    def remaining(self):
        seconds = self.time_left()
        if not seconds > 0:
            raise TimeoutError("allocation search exhausted its time budget")
        return seconds

    def at_budget(self, target):
        minimum = {name: row[0] for name, row in self.pool.items()}
        largest = {name: row[-1] for name, row in self.pool.items()}
        low = self.fixed + size(minimum)
        if target == low:
            return minimum
        if target == self.fixed + size(largest):
            return largest
        result, stats = _repair_exact_byte_selection(
            self.pool,
            size_attr="nbytes",
            fixed_bytes=self.fixed,
            lower=low,
            upper=target,
            time_limit=min(30.0, self.remaining()),
        )
        if result is None:
            self.remaining()
            raise RuntimeError(f"allocation unresolved within solver budget: {stats}")
        return result

    def run(self, plan, stage):
        if self.full or recipe_id(plan) in {t.key for t in self.trials}:
            return None
        self.remaining()
        metrics = self.measure(plan)
        if type(metrics["tokens"]) is not int or metrics["tokens"] != self.baseline["tokens"]:
            raise ValueError("invalid or incomparable selection scores")
        ppl = self.baseline["ppl"]
        passed = below_limit(metrics["ppl"], ppl, self.tolerance)
        if "repetition" in self.baseline or "repetition" in metrics:
            passed = passed and metrics.get("repetition", {}).get("passed") is True
        trial = Trial(
            plan, metrics, self.fixed + size(plan), metrics["ppl"] / ppl - 1, passed, stage
        )
        self.trials.append(trial)
        self.record(trial)
        return trial

    def quality(self, low, high, initial, blocks):
        if self.full:
            return
        self.run(self.at_budget(high), "quality")
        if initial is not None:
            for plan in improvements(initial, self.pool, high - self.fixed):
                self.run(plan, "upgrade")
        if blocks and not self.full:
            self.test_blocks(blocks, high)
        for ratio in (0.99, 0.97, 0.94):
            if self.full:
                break
            self.run(self.at_budget(max(low, int(high * ratio))), "allocation")

    def test_blocks(self, blocks, high):
        best_plan = min(self.trials, key=lambda t: t.delta).plan
        for proposal in blocks:
            plan = best_plan | proposal
            if self.fixed + size(plan) <= high and self.run(plan, "block"):
                break

    def exchange(self, current):
        while not self.full:
            for plan in _swaps(current.plan, self.pool):
                candidate = self.run(plan, "exchange")
                if self.full:
                    return
                if candidate and candidate.delta < current.delta:
                    current = candidate
                    break
            else:
                return


def subdivide(trials, run, at_budget, low, high, block_plans, max_trials):
    # Use a central operating point and successively subdivide. Keep searching
    # beyond a failed endpoint, since real PPL need not be monotone in bit width.
    margin = 2 if max_trials >= 6 else int(bool(block_plans) and max_trials >= 4)
    boundaries = {low, high}
    while len(trials) < max_trials - margin:
        ordered = sorted(boundaries)
        intervals = [(a, b) for a, b in pairwise(ordered) if b - a > 1]
        if not intervals or len(boundaries) > 3 * max_trials:
            break
        passed = rank_trials(trials)
        best = passed[0].total_bytes if passed else high + 1

        def priority(pair, best=best):
            a, b = pair
            return (a < best <= b, b - a, b)

        left, right = max(intervals, key=priority)
        middle = (left + right) // 2
        boundaries.add(middle)
        run(at_budget(middle), "allocation")


def exchange_seeds(trials, run, low, high, block_plans, max_trials):
    # First try near misses smaller than the best passing recipe. The minimum
    # has no downgrade partner, so also try other measured starting points.
    passed = rank_trials(trials)
    best = passed[0].total_bytes if passed else high + 1
    seeds = sorted(
        (t for t in trials if low < t.total_bytes <= best),
        key=lambda t: (t.passes, t.delta, t.total_bytes, t.key),
    )
    # Try the strongest joint reconstruction that fits without adding bytes.
    # Keep the original whole-model scores as independent controls.
    if block_plans and len(trials) < max_trials:
        for seed in seeds:
            proposal = next(
                (
                    seed.plan | p
                    for p in block_plans
                    if size(p) <= sum(seed.plan[n].nbytes for n in p)
                ),
                None,
            )
            if proposal and run(proposal, "block"):
                break
    return seeds
