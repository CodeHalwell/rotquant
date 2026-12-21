"""Small, deterministic document screens for the automatic compressor.

The built-in smoke sample exercises the pipeline only. Use the pinned WikiText
screen or representative user documents for comparisons of language quality.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import weakref
from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .entropy_linear import EntropyLinear
from .linear import QuantLinear
from .trits import TritLinear
from .vocabulary import PackedVocabulary

WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
_LIMITS = {"calibration": 8, "selection": 6, "test": 8, "long_test": 2}
_SMOKE = (
    (
        "calibration",
        "The parcel arrived on Tuesday. Inside were three brass keys and a folded map.",
    ),
    (
        "calibration",
        "To sum the first n integers, pair the first and last terms and multiply by n/2.",
    ),
    (
        "calibration",
        (
            "def running_total(items):\n    total = 0\n    for x in items:\n"
            "        total += x\n        yield total"
        ),
    ),
    ("calibration", "Después de la lluvia, los vecinos salieron a recoger las sillas del jardín."),
    (
        "selection",
        (
            "A glass prism separates visible light because the refractive index varies "
            "with wavelength. Violet bends more than red."
        ),
    ),
    (
        "selection",
        (
            "Which station is closest to the library? Take the train to North Road, "
            "then walk east for two blocks."
        ),
    ),
    (
        "test",
        (
            "Mix the flour and butter until the mixture looks like breadcrumbs. "
            "Add cold water one spoonful at a time."
        ),
    ),
    (
        "test",
        (
            "The audit counted 84 valid invoices out of 90. Of the remaining six invoices, "
            "four were duplicates and two lacked dates."
        ),
    ),
    (
        "long_test",
        (
            "At first light, the harbour master checked the tide tables against the "
            "marks on the stone wall. Overnight rain had pushed the river well above its "
            "usual level. A fishing boat waited at the mouth of the channel while the "
            "crew on shore moved a buoy away from the shallow bank. By nine the current "
            "had slowed enough to bring the boat in. The harbour master recorded the "
            "time, wind direction and depth in a ledger, then called the next crew "
            "to tell them that the channel was open."
        ),
    ),
)


def _documents(data: Path | None) -> Iterator[tuple[str | None, str]]:
    if data is None:
        yield from _SMOKE
        return
    with data.open(encoding="utf-8-sig") as stream:
        if data.suffix.lower() == ".jsonl":
            identifiers = set()
            for i, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                doc = json.loads(line)
                if not isinstance(doc, dict) or not isinstance(doc.get("text"), str):
                    raise TypeError(f"JSONL line {i} requires a text string")
                if "split" in doc and doc["split"] not in tuple(_LIMITS):
                    raise ValueError(f"invalid split at JSONL line {i}")
                for field in ("id", "source_row"):
                    if doc.get(field) is None:
                        continue
                    key = (field, str(doc[field]))
                    if key in identifiers:
                        raise ValueError(f"duplicate {field} at JSONL line {i}")
                    identifiers.add(key)
                yield doc.get("split"), doc["text"]
        else:
            paragraph = []
            for line in stream:
                if line.strip():
                    paragraph.append(line)
                elif paragraph:
                    yield None, "".join(paragraph)
                    paragraph.clear()
            if paragraph:
                yield None, "".join(paragraph)


def _tokens(tokenizer, text: str) -> torch.Tensor:
    if hasattr(tokenizer, "encode"):
        ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        result = tokenizer(text, add_special_tokens=False)
        ids = result.input_ids if hasattr(result, "input_ids") else result["input_ids"]
    ids = torch.as_tensor(ids, device="cpu")
    if ids.ndim == 2 and ids.shape[0] == 1:
        ids = ids[0]
    if (
        ids.ndim != 1
        or ids.numel() < 2
        or ids.dtype not in (torch.int32, torch.int64)
        or ids.min() < 0
    ):
        raise ValueError("each document must encode to at least two valid token IDs")
    return ids.long()


def _digest(ids: torch.Tensor) -> bytes:
    return hashlib.sha256(ids.cpu().contiguous().numpy().tobytes()).digest()


def token_splits(data, length, vocab_size, *, development_only=False):
    """Accept frozen token windows without re-tokenising or reshuffling them."""
    if development_only:
        if data.keys() not in (_LIMITS.keys(), {"calibration", "selection"}):
            raise ValueError("expected frozen calibration and selection splits")
        data = {name: data[name] for name in ("calibration", "selection")}
    elif data.keys() != _LIMITS.keys():
        raise ValueError("expected four nonempty frozen splits")
    if not all(data.values()):
        raise ValueError("expected nonempty frozen splits")
    seen = set()
    for items in data.values():
        for x in items:
            if (
                not isinstance(x, torch.Tensor)
                or x.dtype != torch.long
                or x.ndim != 2
                or x.size(0) != 1
                or not 2 <= x.size(1) <= length
                or x.min() < 0
                or x.max() >= vocab_size
            ):
                raise ValueError("invalid frozen token window")
            key = _digest(x)
            if key in seen:
                raise ValueError("duplicate frozen token window")
            seen.add(key)
    return data


def _check_length(context_length):
    if not isinstance(context_length, int) or context_length < 4:
        raise ValueError("context_length must be an integer >= 4")


def make_splits(
    tokenizer, *, data: Path | None, context_length: int, seed: int = 0, document_ids=None,
    development_only=False,
) -> dict[str, list[torch.Tensor]]:
    """Select at most 8/6/8/2 source documents, one seeded contiguous window per doc.

    Plain text uses blank lines as document boundaries. JSONL accepts 'text'
    with optional 'split'. Unlabelled rows fill gaps, reserving the longest
    eligible documents for the longer screen. The supplied length is a ceiling,
    not a claim that any particular length was tested. Inspect the actual rows.
    """
    _check_length(context_length)
    rng = random.Random(seed)
    # Reservoir sample across the whole file before tokenization, not just its prefix.
    limits = {k: _LIMITS[k] for k in ("calibration", "selection")} if development_only else _LIMITS
    caps = {**limits, None: sum(limits.values())}
    pools = {key: [] for key in caps}
    counts = dict.fromkeys(caps, 0)
    seen = set()
    for key, text in _documents(data):
        if key not in caps:
            continue  # A separate confirmation file supersedes labelled test documents.
        text = text.strip()
        if not text:
            raise ValueError("empty source document")
        digest = hashlib.sha256(" ".join(text.split()).encode()).digest()
        if digest in seen:
            raise ValueError("duplicate source document")
        seen.add(digest)
        counts[key] += 1
        if len(pools[key]) < caps[key]:
            pools[key].append(text)
        elif (i := rng.randrange(counts[key])) < caps[key]:
            pools[key][i] = text

    groups = {k: [_tokens(tokenizer, t) for t in pool] for k, pool in pools.items()}
    free = groups.pop(None)
    rng.shuffle(free)
    normal = ("calibration", "selection") if development_only else ("calibration", "selection", "test")
    missing = sum(not groups[k] for k in normal)
    if not development_only and not groups["long_test"]:
        # Stable sort after shuffling breaks ties randomly, including all documents
        # at least as long as the requested ceiling.
        free.sort(key=lambda x: min(len(x), context_length))
        if len(free) <= missing:
            raise ValueError(
                "need distinct documents for calibration, selection, test and long_test"
            )
        groups["long_test"].append(free.pop())
        if (
            len(free) > missing
            and len(free[-1]) > min(context_length, len(groups["long_test"][0])) // 2
        ):
            groups["long_test"].append(free.pop())
    rng.shuffle(free)
    # Fill empty splits first, then distribute the remaining budget evenly.
    while free:
        eligible = [k for k in normal if len(groups[k]) < _LIMITS[k]]
        if not eligible:
            break
        groups[min(eligible, key=lambda k: len(groups[k]) / _LIMITS[k])].append(free.pop())
    return _window_splits(groups, context_length, rng, document_ids)


def _window_splits(groups, context_length, rng, document_ids=None):
    if any(not rows for rows in groups.values()):
        raise ValueError("each split needs a distinct source document")

    ceiling = min(context_length, max(len(ids) for rows in groups.values() for ids in rows))
    short = ceiling // 2
    if "long_test" not in groups:
        short = max(2, short)
    elif short < 2 or any(len(ids) <= short for ids in groups["long_test"]):
        raise ValueError("long_test requires a document longer than the short window")
    result = {}
    seen_tokens, seen_windows = set(), set()
    for key, rows in groups.items():
        limit = ceiling if key == "long_test" else short
        result[key] = []
        for ids in rows:
            start = rng.randrange(max(1, len(ids) - limit + 1))
            window = ids[start : start + limit]
            source_id, window_id = _digest(ids), _digest(window)
            if source_id in seen_tokens or window_id in seen_windows:
                raise ValueError("duplicate tokenized document or window")
            if document_ids is not None:
                document_ids.setdefault(key, []).append(source_id.hex())
            seen_tokens.add(source_id)
            seen_windows.add(window_id)
            result[key].append(window.clone().unsqueeze(0))
    return result


def _wiki_articles(rows, check_budget):
    """Group raw lines on single-equals titles. Keep '= = section = =' inside its article."""
    article = []
    for index, row in enumerate(rows):
        if index % 256 == 0:
            check_budget()
        line = row["text"].rstrip("\r\n")
        heading = line.strip()
        title = heading[1:-1].strip()
        if (
            heading.startswith("=")
            and heading.endswith("=")
            and title
            and not title.startswith("=")
            and not title.endswith("=")
        ):
            if article and any(x.strip() for x in article[1:]):
                yield "\n".join(article).strip()
            article = [line]
        elif article:
            article.append(line)
    if article and any(x.strip() for x in article[1:]):
        yield "\n".join(article).strip()


def wikitext_splits(
    tokenizer, *, context_length: int, seed: int = 0, check_budget=lambda: None, document_ids=None,
    development_only=False,
) -> dict[str, list[torch.Tensor]]:
    """Sample 24 distinct WikiText-2 articles, then take one seeded window each.

    Use the official train/validation/test partitioning. The two long test
    windows are exactly context_length tokens, all others context_length // 2.
    This is a short paired quality screen, not full-corpus WikiText perplexity.
    """
    _check_length(context_length)
    check_budget()
    from datasets import load_dataset

    rng = random.Random(seed)
    groups = {name: [] for name in _LIMITS}
    titles = set()
    for split, roles in (
        ("train", ("calibration",)),
        ("validation", ("selection",)),
        ("test", ("long_test", "test")),
    ):
        if development_only and split == "test":
            for role in roles:
                del groups[role]
            break
        check_budget()
        rows = load_dataset(
            "Salesforce/wikitext", "wikitext-2-raw-v1", split=split, revision=WIKITEXT_REVISION
        )
        articles = list(_wiki_articles(rows, check_budget))
        rng.shuffle(articles)
        for article in articles:
            check_budget()
            title = " ".join(article.split("\n", 1)[0].split()).casefold()
            if title in titles:
                continue
            ids = _tokens(tokenizer, article)
            for role in roles:
                limit = context_length if role == "long_test" else context_length // 2
                if len(groups[role]) < _LIMITS[role] and len(ids) >= limit:
                    groups[role].append(ids)
                    titles.add(title)
                    break
            if all(len(groups[role]) == _LIMITS[role] for role in roles):
                break
        else:
            raise ValueError(
                f"WikiText {split} has too few distinct articles for context_length={context_length}. "
                "Reduce the evaluation length."
            )
    check_budget()
    return _window_splits(groups, context_length, rng, document_ids)


# These HF heads project the final hidden states directly. Other models may
# transform logits (softcapping, scaling, etc.), so run their actual forward.
_DIRECT = {
    "transformers.models.llama.modeling_llama.LlamaForCausalLM",
    "transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM",
    "transformers.models.qwen3.modeling_qwen3.Qwen3ForCausalLM",
    "transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5ForCausalLM",
    "transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5ForConditionalGeneration",
}
_CHUNK = 128


def _snapshot(root):
    """Weak references let the compressor release replaced modules immediately."""
    state = []
    for module in root.modules():
        if module._forward_hooks or module._forward_pre_hooks:
            return None
        state.append((weakref.ref(module), None))
        tensors = list(module.parameters(recurse=False)) + list(module.buffers(recurse=False))
        # RotQuant packed state lives outside nn.Module's registered buffers.
        weights = module.chunks if isinstance(module, PackedVocabulary) else ()
        if isinstance(module, (TritLinear, EntropyLinear)):
            state.append((weakref.ref(module), module.fallback))
            tensors.append(module._fp_cache)
        elif isinstance(module, QuantLinear):
            state.append((weakref.ref(module), (module.activation_bits, module.fallback)))
            weights = (module.qweight,)
            tensors.append(module._fp_cache)
        elif hasattr(module, "qweight"):
            return None  # Unknown packed state cannot be tracked safely.
        for weight in weights:
            for obj in vars(weight).values():
                if isinstance(obj, torch.Tensor):
                    tensors.append(obj)
                elif hasattr(obj, "__dict__"):
                    tensors.extend(vars(obj).values())
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor):
                if tensor.is_inference():
                    return None  # Cannot detect in-place mutations.
                state.append((weakref.ref(tensor), (tensor._version, tensor.device, tensor.dtype)))
    return state


def _unchanged(previous, current):
    return (
        previous is not None
        and current is not None
        and len(previous) == len(current)
        and all(a() is b() and av == bv for (a, av), (b, bv) in zip(previous, current))
    )


class _Skip(nn.Module):
    def forward(self, hidden_states, **kwargs):
        return hidden_states


class _Record(nn.Module):
    def __init__(self, layer, replay, key):
        super().__init__()
        self.layer, self.replay, self.key = layer, replay, key

    def forward(self, *args, **kwargs):
        hidden = self.layer(*args, **kwargs)
        size = hidden.numel() * hidden.element_size()
        if self.replay._bytes + size <= self.replay.max_bytes:
            self.replay._cache[self.key] = hidden.detach().to("cpu", copy=True)
            self.replay._bytes += size
        return hidden


class PrefixReplay:
    """CPU block outputs for repeat screens on one eval model with module swaps.

    Use only during a fixed inference protocol (no hook, precision or backend
    changes). The next screen can reuse blocks up to the first changed module.
    The final norm and head are always run. Neither KV nor logits are cached.
    """

    def __init__(self, max_bytes: int = 256 * 1024**2):
        if not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        self.max_bytes = max_bytes
        self._state = []
        self._identity = None
        self._cache = {}
        self._bytes = self._hits = self._misses = self._skipped = 0
        self._boundaries = set()

    def stats(self) -> dict[str, int]:
        return {
            "hits": self._hits,
            "misses": self._misses,
            "skipped_layers": self._skipped,
            "cached_bytes": self._bytes,
            "max_bytes": self.max_bytes,
        }

    def _prepare(self, body, rows, sample):
        identity = (
            weakref.ref(body),
            body.config.to_json_string(use_diff=False),
            tuple(_digest(ids) for ids in rows),
        )
        state = [_snapshot(module) for module in (body.embed_tokens, body.rotary_emb, *body.layers)]
        common = 0
        if identity == self._identity:
            for previous, current in zip(self._state, state):
                if not _unchanged(previous, current):
                    break
                common += 1
        self._identity, self._state = identity, state
        self._cache = {k: v for k, v in self._cache.items() if k[1] <= common - 2}
        self._bytes = sum(x.numel() * x.element_size() for x in self._cache.values())
        size = sum(row.numel() for row in rows) * body.config.hidden_size * sample.element_size()
        n = min(self.max_bytes // size, len(body.layers))
        # With a tight cap, prefer intermediate checkpoints. Keeping only
        # the final output would miss every recipe with a changed projection.
        self._boundaries = {i * (len(body.layers) + 1) // (n + 1) for i in range(1, n + 1)}

    def _hidden(self, body, row, ids):
        depth = max((d for index, d in self._cache if index == row), default=0)
        if depth:
            self._hits += 1
            self._skipped += depth
            inputs = {"inputs_embeds": self._cache[row, depth].to(ids.device)}
        else:
            self._misses += 1
            inputs = {"input_ids": ids}

        # Let HF construct the native causal, sliding or recurrent masks and
        # rotary positions. Keep the layer indices intact on a private view.
        view = copy.copy(body)
        view._modules = body._modules.copy()
        layers = []
        for i, layer in enumerate(body.layers, 1):
            if i <= depth:
                layers.append(_Skip())
            elif i in self._boundaries:
                layers.append(_Record(layer, self, (row, i)))
            else:
                layers.append(layer)
        view.layers = nn.ModuleList(layers)
        return view(**inputs, use_cache=False, return_dict=True).last_hidden_state


def _loss(logits, targets):
    if logits.ndim != 3 or logits.shape[:2] != targets.shape:
        raise ValueError("expected one vocabulary prediction for each input token")
    values = F.cross_entropy(logits[0].float(), targets[0].to(logits.device), reduction="none")
    return values.cpu().double().sum().item()


@torch.no_grad()
def evaluate(
    model,
    rows: list[torch.Tensor],
    *,
    check_budget=lambda: None,
    replay: PrefixReplay | None = None,
    observe=None,
) -> dict:
    """Score every next-token target within each unpadded document, with no KV."""
    if not rows or any(
        not isinstance(x, torch.Tensor)
        or x.dtype != torch.long
        or x.ndim != 2
        or x.shape[0] != 1
        or x.shape[1] < 2
        or x.min() < 0
        for x in rows
    ):
        raise ValueError("expected nonempty rows of [1,T] integer token IDs with T >= 2")
    check_budget()
    sample = next(model.parameters(), None)
    if sample is None:
        sample = next(model.buffers(), torch.empty(0))
    name = f"{type(model).__module__}.{type(model).__name__}"
    direct = name in _DIRECT
    if replay is not None and (
        not direct or not replay.max_bytes or torch.is_autocast_enabled(sample.device.type)
    ):
        replay = None
    training = [(module, module.training) for module in model.modules()]
    model.eval()
    totals, means = [], []
    try:
        if replay is not None:
            # Qwen3.5's multimodal wrapper delegates text-only inputs without
            # image/video data or a KV cache to the unmodified text decoder.
            body = getattr(model.model, "language_model", model.model)
            replay._prepare(body, rows, sample)
        for i, row in enumerate(rows):
            check_budget()
            ids = row.to(sample.device)
            targets = ids[:, 1:]
            if direct:
                if replay is not None:
                    hidden = replay._hidden(body, i, ids)
                else:
                    hidden = model.model(
                        input_ids=ids, use_cache=False, return_dict=True
                    ).last_hidden_state
                pieces = []
                for start in range(0, targets.shape[1], _CHUNK):
                    check_budget()
                    stop = min(start + _CHUNK, targets.shape[1])
                    logits = model.lm_head(hidden[:, start:stop])
                    pieces.append(_loss(logits, targets[:, start:stop]))
                    if observe is not None:
                        observe(i, start, logits)
                    del logits
                total = math.fsum(pieces)
                del hidden
            else:
                output = model(input_ids=ids, use_cache=False)
                logits = output["logits"] if isinstance(output, dict) else output.logits
                total = _loss(logits[:, :-1], targets)
                if observe is not None:
                    for start in range(0, targets.shape[1], _CHUNK):
                        check_budget()
                        observe(i, start, logits[:, start:min(start + _CHUNK, targets.shape[1])])
                del logits, output
            if not math.isfinite(total) or total < 0:
                raise ValueError("non-finite or negative document NLL")
            totals.append(total)
            means.append(total / targets.numel())
        check_budget()
    finally:
        for module, was_training in training:
            module.training = was_training
    tokens = sum(x.numel() - 1 for x in rows)
    nll = math.fsum(totals) / tokens
    return {"ppl": math.exp(nll), "tokens": tokens, "nll": nll, "document_nll": means}


def confirmation_windows(tokenizer, path, *, context_length, seed, check_budget):
    """Use every supplied confirmation document. Unlabelled text reserves the longest fifth."""
    groups = {"test": [], "long_test": []}
    free = []
    for role, text in _documents(Path(path)):
        check_budget()
        if role is not None and role not in groups:
            raise ValueError("confirmation file accepts only test and long_test labels")
        ids = _tokens(tokenizer, text.strip())
        (free if role is None else groups[role]).append(ids)
    rng = random.Random(seed)
    rng.shuffle(free)
    if free:
        free.sort(key=len)
        if not groups["long_test"]:
            count = max(1, len(free) // 5)
            groups["long_test"] = free[-count:]
            free = free[:-count]
        groups["test"].extend(free)
    documents = {}
    windows = _window_splits(groups, context_length, rng, documents)
    return windows, documents
