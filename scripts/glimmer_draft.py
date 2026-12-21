"""A small CPU next-token model distilled from Glimmer's eight-bit KV traces."""

import hashlib
import json
import math
from collections import Counter
from functools import lru_cache

import numpy as np

FORMAT = "glimmer-draft-v1"
HIDDEN = 32
FEATURES = 38


def profile_for(profile, draft, variants):
    if draft is None or profile["draft_sha256"] != draft.digest:
        raise ValueError("Draft profile checksum mismatch")
    selected = {}
    for r in profile["kernels"]:
        width, key, threads = r["width"], r["variant"], r["threads"]
        if (
            key not in variants
            or type(threads) is not int
            or threads not in (32, 64, 128)
            or type(width) is not int
            or width in selected
        ):
            raise ValueError("Invalid profile kernel")
        selected[width] = {"variant": key, "projection_threads": threads}
    if set(selected) != {1, 2, 4} or not all(0 <= profile[k] <= 1 for k in ("threshold", "wide")):
        raise ValueError("Invalid draft profile")
    return selected


@lru_cache(maxsize=16384)
def shape(piece):
    # Glimmer uses the byte-level alphabet. Spaces and newlines are Ġ and Ċ.
    word = piece.lstrip("Ġ")
    return (
        piece.startswith("Ġ"),
        "Ċ" in piece,
        word.isalpha(),
        word.isdigit(),
        word[:1].isupper(),
        not word,
        min(len(word), 12) / 12,
    )


def context(ids, n):
    return ",".join(map(str, ids[-n:])) if n else ""


def features(table, ids, start, vocab, *, extra=()):
    """Score possible successors using only the already visible prefix."""
    # Keys are lexical histories, values are sparse distributions from
    # independent teacher runs. Include an unconditional fallback for OOVs.
    priors = [table.get(context(ids, n), {}) for n in range(min(2, len(ids)) + 1)]
    if len(priors) == 2:
        priors.append({})
    candidates = dict.fromkeys(t for p in priors for t in p)
    candidates.update(dict.fromkeys(extra))
    last = ids[-1]
    positions = {}
    frequency = Counter(ids)
    best = total = 0
    for j in range(len(ids) - 2, -1, -1):
        if ids[j] != last:
            continue
        n = 1
        while n <= j and n < 12 and ids[j - n] == ids[-n - 1]:
            n += 1
        token = ids[j + 1]
        candidates[token] = None
        total += 1
        best = max(best, n)
        v = positions.setdefault(token, [0, 0, 0, 0, 0])
        v[0] += 1
        v[1] += n >= 2
        if n > v[2]:
            v[2:] = n, len(ids) - j - 1, int(j + 1 < start)
    tokens = list(candidates)
    if not tokens:
        raise ValueError("Empty draft support")
    common = (*shape(vocab[last]), best / 12, math.log1p(total), len(ids) == start + 1)
    rows = []
    for t in tokens:
        count, bigram, length, distance, prompt = positions.get(t, (0, 0, 0, 0, 0))
        row = [
            *common,
            *shape(vocab[t]),
            last == t,
            math.log1p(frequency[t]),
            math.log1p(count),
            math.log1p(bigram),
            count / max(total, 1),
            length / 12,
            length == best and best > 0,
            math.log1p(distance),
            prompt,
        ]
        for prior in priors:
            row.extend(prior.get(t, (0, 0, 0, 0)))
        rows.append(row)
    return tokens, np.asarray(rows, dtype=np.float32)


def unpack(raw):
    table = {}
    for key, entries in raw.items():
        if key and (
            len(key.split(",")) > 2
            or any(not t.isdecimal() or int(t) >= 202048 for t in key.split(","))
        ):
            raise ValueError("Invalid draft context")
        if not 1 <= len(entries) <= 32:
            raise ValueError("Invalid draft support")
        col = {}
        for t, *values in entries:
            if (
                type(t) is not int
                or not 0 <= t < 202048
                or t in col
                or len(values) != 4
                or not all(0 <= x <= 32 for x in values)
            ):
                raise ValueError("Invalid draft transition")
            col[t] = values
        table[key] = col
    if "" not in table:
        raise ValueError("No fallback distribution")
    return table


class Draft:
    """A shared MLP predicts the probability each token will pass greedy verification."""

    def __init__(self, data, target, vocab, digest=None):
        if data["format"] != FORMAT or data["sha256"] != target or data["kv_bits"] != 8:
            raise ValueError("Incompatible Glimmer draft")
        self.digest = digest
        self.target = target
        self.table = unpack(data["table"])
        self.vocab = vocab
        self.weights = [np.asarray(w, dtype=np.float32) for w in data["weights"]]
        shapes = [(HIDDEN, FEATURES), (HIDDEN,), (1, HIDDEN), (1,)]
        if [w.shape for w in self.weights] != shapes or not all(
            np.isfinite(w).all() and np.abs(w).max() < 100 for w in self.weights
        ):
            raise ValueError("Invalid draft weights")

    @classmethod
    def load(cls, path, target, vocab):
        raw = path.read_bytes()
        return cls(json.loads(raw), target, vocab, hashlib.sha256(raw).hexdigest())

    def predict(self, ids, start):
        tokens, x = features(self.table, ids, start, self.vocab)
        a, b, c, d = self.weights
        scores = np.tanh(x @ a.T + b) @ c.T + d
        i = int(scores.argmax())
        return tokens[i], 1 / (1 + math.exp(-max(-80, float(scores[i, 0]))))

    def propose(self, history, start, width, remaining, threshold, wide):
        room = min(width, remaining)
        if room < 2:
            return []
        token, p = self.predict(history, start)
        if p < threshold:
            return []
        if room < 4 or p < wide:
            return [token]
        second, p2 = self.predict([*history, token], start)
        if p * p2 < wide:
            return [token]
        third, _ = self.predict([*history, token, second], start)
        return [token, second, third]
