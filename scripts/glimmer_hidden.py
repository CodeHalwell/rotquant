"""CPU draft head conditioned on the last verified Glimmer activations."""

import hashlib
import json
import math

import numpy as np

from scripts import glimmer_draft as draft

FORMAT = "glimmer-hidden-v1"
DIM = 6656
CLASSES = 256
STRIDE = 16
EXTRA = 8
LAYERS = {"middle": (36,), "final": (52,), "both": (36, 52)}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def normalize(raw, mean, scale):
    return unit((raw - mean) * scale)


def vectors(step, count, layers, *, shared=True):
    """Read only rows which predicted confirmed output, including the correction."""
    if not 1 <= count <= step.batch:
        raise ValueError("Invalid verified prefix length")
    if shared and hasattr(step, "read_hidden"):
        return step.read_hidden(count, layers)
    rows = []
    for layer in layers:
        y = step.mid if layer == 36 else step.y
        rows.append(y.reshape(step.batch, DIM)[:count].detach().cpu().numpy())
    return np.stack(rows, axis=1)


def neighbors(keys, ids, start):
    # Key i predicts token i. Its known successor i+1 becomes a candidate
    # only after i+1 has actually been emitted by the verifier.
    n = len(ids) - start
    if len(keys) != n or n < 1:
        raise ValueError("Hidden history out of sync")
    if n == 1:
        return {}
    cosine = np.einsum("ij,j->i", keys[:-1], keys[-1])
    k = min(len(cosine), 12)
    idx = np.argpartition(-cosine, k - 1)[:k]
    memory = {}
    for i in idx:
        t = ids[start + int(i) + 1]
        row = memory.setdefault(t, [0.0, 0.0, 0.0])
        row[0] = max(row[0], float(cosine[i]))
        if ids[start + int(i)] == ids[-1]:
            row[1] = max(row[1], float(cosine[i]))
        row[2] += 1 / 12
    return memory


def candidates(table, vocab, ids, start, keys, classes, scores):
    memory = neighbors(keys, ids, start)
    top = np.argpartition(-scores, 7)[:8]
    ranked = {int(classes[i]): float(scores[i]) for i in top}
    high = float(scores[top].max())
    near = max((a[0] for a in memory.values()), default=0)
    tokens, base = draft.features(table, ids, start, vocab, extra=(*ranked, *memory))
    extras = []
    for t in tokens:
        score = ranked.get(t, 0)
        extras.append(
            (
                score,
                high,
                score == high and t in ranked,
                t in ranked,
                *memory.get(t, (0, 0, 0)),
                near,
            )
        )
    return tokens, np.concatenate([base, np.asarray(extras, dtype=np.float32)], axis=1)


def continuation(fallback, history, start, token, p, room, threshold, wide):
    if room < 2 or p < threshold:
        return []
    if room < 4 or p < wide:
        return [token]
    # No hidden state exists for an unverified token. Roll forward using
    # the independent token model until Glimmer validates the prefix.
    second, p2 = fallback.predict([*history, token], start)
    if p * p2 < wide:
        return [token]
    third, _ = fallback.predict([*history, token, second], start)
    return [token, second, third]


class Hidden:
    def __init__(self, model, arrays, meta, digest):
        self.target = model.target
        self.digest = digest
        self.fallback = model
        self.shared = True
        self.layers = LAYERS[meta["layers"]]
        n = len(self.layers)
        self.mean, self.scale, self.head, self.classes = (
            arrays[k] for k in ("mean", "scale", "head", "classes")
        )
        self.weights = [arrays[f"w{i}"] for i in range(4)]
        shapes = [
            (n, DIM),
            (n, DIM),
            (CLASSES, n * DIM),
            (draft.HIDDEN, draft.FEATURES + EXTRA),
            (draft.HIDDEN,),
            (1, draft.HIDDEN),
            (1,),
        ]
        for x, shape in zip([self.mean, self.scale, self.head, *self.weights], shapes, strict=True):
            if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError("Invalid hidden weights")
        if (
            self.classes.shape != (CLASSES,)
            or self.classes.dtype != np.int32
            or len(np.unique(self.classes)) != CLASSES
            or self.classes.min() < 0
            or self.classes.max() >= 202048
            or np.any(self.scale <= 0)
        ):
            raise ValueError("Invalid hidden vocabulary or scale")

    @classmethod
    def load(cls, path, target, vocab):
        raw = path.read_bytes()
        meta = json.loads(raw)
        if (
            meta["format"] != FORMAT
            or meta["sha256"] != target
            or meta["kv_bits"] != 8
            or meta["layers"] not in LAYERS
        ):
            raise ValueError("Incompatible Glimmer hidden draft")
        model = draft.Draft.load(path.with_name("fallback.json"), target, vocab)
        data = path.with_suffix(".npz")
        if (
            meta["fallback_sha256"] != model.digest
            or meta["weights_sha256"] != hashlib.sha256(data.read_bytes()).hexdigest()
        ):
            raise ValueError("Hidden draft checksum mismatch")
        with np.load(data, allow_pickle=False) as arrays:
            return cls(model, arrays, meta, hashlib.sha256(raw).hexdigest())

    def session(self):
        return Session(self)


class Session:
    """A chat-local memory of verified hidden keys. Never shared between prompts."""

    def __init__(self, model):
        self.model = model
        self.used = 0
        self.keys = np.empty((2048, len(model.layers) * (DIM // STRIDE)), dtype=np.float32)
        self.state = None

    def observe(self, step, count):
        self.append(vectors(step, count, self.model.layers, shared=self.model.shared))

    def append(self, raw):
        m = self.model
        if (
            raw.ndim != 3
            or raw.shape[1:] != m.mean.shape
            or not 0 < len(raw) <= 2048 - self.used
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Invalid hidden rows")
        z = normalize(raw.astype(np.float32, copy=False), m.mean, m.scale)
        self.keys[self.used : self.used + len(z)] = unit(z[:, :, ::STRIDE].reshape(len(z), -1))
        self.used += len(z)
        self.state = z[-1].reshape(-1)

    def predict(self, ids, start):
        m = self.model
        if self.used != len(ids) - start or self.state is None:
            raise ValueError("Missing verified hidden state")
        scores = m.head @ self.state
        tokens, x = candidates(
            m.fallback.table,
            m.fallback.vocab,
            ids,
            start,
            self.keys[: self.used],
            m.classes,
            scores,
        )
        a, b, c, d = m.weights
        logits = np.tanh(x @ a.T + b) @ c.T + d
        i = int(logits.argmax())
        return tokens[i], 1 / (1 + math.exp(-max(-80, float(logits[i, 0]))))

    def propose(self, history, start, width, remaining, threshold, wide):
        token, p = self.predict(history, start)
        return continuation(
            self.model.fallback, history, start, token, p, min(width, remaining), threshold, wide
        )
