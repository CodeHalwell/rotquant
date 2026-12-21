"""Greedy verification for a conversation-local lookup or a learned CPU draft."""

import math
import time

import numpy as np


def greedy(scores):
    # Read the CPU float32 logits without another copy or launching a
    # thread pool. Both reductions choose the first index on a tie.
    values = scores.detach().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Invalid logits")
    return values.reshape(-1, values.shape[-1]).argmax(-1).tolist()


def propose(history, width, remaining, minimum):
    """Copy the most recent continuation of the longest matching suffix.

    A block contains the current token and up to width-1 drafts. Overlap
    permits repeated text, but the draft has no access to future tokens.
    """
    if minimum < 1 or width not in (2, 4, 8):
        raise ValueError("Invalid speculative policy")
    limit = min(width, remaining)
    if limit < 2:
        return []
    for n in range(min(12, len(history) - 1), minimum - 1, -1):
        suffix = history[-n:]
        for j in range(len(history) - n - 1, -1, -1):
            if history[j] != suffix[0] or history[j : j + n] != suffix:
                continue
            period = history[j + n :]
            # A short suffix is a weak prediction. Only spend a wider
            # verification pass after a longer match.
            count = min(limit - 1, 1 if n < 3 else 3 if n < 5 else 7)
            return (period * math.ceil(count / len(period)))[:count]
    return []


def accept(draft, predictions, eos):
    """Emit the longest matching draft prefix and one target prediction."""
    if len(draft) + 1 != len(predictions):
        raise ValueError("Wrong number of target predictions")
    hits = 0
    for i, token in enumerate(predictions):
        match = i < len(draft) and token == draft[i]
        hits += int(match)
        if not match or token in eos:
            return predictions[: i + 1], hits
    raise AssertionError("Missing bonus token")


def decode(
    steps,
    ids,
    limit,
    eos,
    minimum,
    first_start,
    first_sample,
    *,
    proposer=None,
    observe=None,
    on_tokens=None,
):
    if observe is not None and proposer is None:
        raise ValueError("Hidden state requires a proposer")
    history = list(ids)
    width = max(steps)
    output = []
    rounds = []
    start = first_start
    previous = None
    while len(output) < limit:
        # Always measure time to the first token separately. The verifier
        # writes only positions at or after the last confirmed token.
        remaining = limit - len(output)
        draft = []
        draft_time = 0.0
        observed = 0
        transfer = 0.0
        if output and remaining > 1:
            if proposer is None:
                draft = propose(history, width, remaining, minimum)
            else:
                tick = time.perf_counter()
                if observe is not None:
                    # Row i predicts output i, including the correction at
                    # the first mismatch. Never consume a rejected suffix.
                    source, observed = previous
                    observe(source, observed)
                    transfer = time.perf_counter() - tick
                draft = proposer(history, len(ids), width, remaining)
                draft_time = time.perf_counter() - tick
                if len(draft) >= min(width, remaining):
                    raise ValueError("Draft exceeds available positions")
        batch = max(b for b in steps if b <= len(draft) + 1)
        draft = draft[: batch - 1]
        tokens = [history[-1], *draft]
        scores = (
            steps[batch](tokens if batch > 1 else tokens[0], len(history) - 1)
            .cpu()
            .reshape(batch, -1)
        )
        emitted, hits = accept(draft, greedy(scores), eos)
        previous = steps[batch], len(emitted)
        now = time.perf_counter()
        rounds.append(
            {"seconds": now - start, "batch": batch, "accepted": hits, "emitted": len(emitted)}
        )
        if proposer is not None:
            rounds[-1]["draft_seconds"] = draft_time
        if observe is not None:
            rounds[-1].update(hidden_seconds=transfer, hidden_rows=observed)
        start = now
        if not output:
            first_sample()
        # Rejected positions are beyond the new visible prefix. A subsequent
        # invocation overwrites them before the causal attention reads them.
        history.extend(emitted)
        output.extend(emitted)
        if on_tokens is not None:
            # Only the verified prefix (including the target correction) is public.
            on_tokens(emitted)
        if emitted[-1] in eos:
            break
    return output, rounds
