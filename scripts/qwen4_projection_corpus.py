"""Build disjoint Qwen4 projection inputs from the local multilingual corpus.

The first 48 windows fit parameters. The remaining 16 select candidates.
Neither partition measures final quality. Check entire passages for overlap
before taking a single unpadded prefix of each, with no cross-document joins.
"""

import hashlib
import json
import os
from pathlib import Path

import torch

from scripts import qwen4_adaptive_trace as prior
from scripts import qwen4_matched_domains as authored
from scripts import qwen4_source_train as tr

CORPUS = Path(__file__).resolve().parents[1] / "research/calibration/qwen4_multilingual_v1.json"
CORPUS_PIN = "c39cbdb4aea372e210ae12af397e964c22388dea0585800b5566df2387ad8efa"
PRIOR_PIN = "1bddf0f6391afeef864905a2f67a604149bc542a0a7adff24bbcbefe3714727d"
WIKI_TRAIN = (
    "Salesforce___wikitext/wikitext-2-raw-v1/0.0.0/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-train.arrow"
)
DOMAINS = ("multilingual", "math", "code", "agentic")
LANGUAGES = {"es", "fr", "ja", "ar", "hi"}
FIT, SELECT, WIDTH, SPAN = 48, 16, 128, 13


def _read(path, pin):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing local corpus input: {path}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"Unexpected input digest: {path}")
    return json.loads(raw)


def _grams(ids):
    for i in range(len(ids) - SPAN + 1):
        yield tuple(ids[i : i + SPAN])


def _windows(passages, encode, blocked):
    if len(passages) != FIT + SELECT:
        raise ValueError("Expected 64 authored passages")
    seen = {gram for ids in blocked for gram in _grams(ids)}
    rows = []
    for i, passage in enumerate(passages):
        if (
            passage["split"] != ("fit" if i < FIT else "selection")
            or passage["domain"] != DOMAINS[i % len(DOMAINS)]
            or not passage["language"]
        ):
            raise ValueError("Expected balanced interleaved calibration and selection domains")
        ids = encode(passage["text"])
        if len(ids) < WIDTH:
            raise ValueError(f"Passage {i} requires padding")
        for gram in _grams(ids):
            if gram in seen:
                raise ValueError(f"Shared {SPAN}-token span in passage {i}")
            seen.add(gram)
        rows.append(ids[:WIDTH])
    for split in (passages[:FIT], passages[FIT:]):
        if not LANGUAGES.issubset(p["language"] for p in split):
            raise ValueError("Missing a development-suite language")
    return torch.tensor(rows, dtype=torch.long)


def inputs(cache: Path, records: Path, *, wiki: Path | None = None):
    """Return [64, 128] token IDs and the evidence for the local overlap check."""
    from tokenizers import Tokenizer

    if wiki is None:
        home = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
        wiki = Path(os.getenv("HF_DATASETS_CACHE", home / "datasets")) / WIKI_TRAIN
    corpus = _read(CORPUS, CORPUS_PIN)
    passages = corpus["passages"]
    # Reconstruct the previous 96 fitting and 8 selection windows, including
    # original calibration, WikiText train, code and 16 C4 development rows.
    _, previous, contract = prior.inputs(cache, records, wiki)
    if contract["tokens_sha256"] != PRIOR_PIN:
        raise ValueError("Unexpected prior calibration windows")
    docs = _read(records, prior.mixed.stream.RECORDS)
    suite = _read(authored.SUITE, authored.SUITE_PIN)["prompts"]
    tok = Tokenizer.from_file(str(cache / "tokenizer.json"))

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    blocked = previous.tolist() + [doc["ids"] for doc in docs]
    blocked.extend(encode(item[key]) for item in suite for key in ("prompt", "text"))
    tokens = _windows(passages, encode, blocked)
    return tokens, {
        "format": corpus["format"],
        "source": tr.SOURCE,
        "records": prior.mixed.stream.RECORDS,
        "tokenizer_sha256": tr.prep.TOKENIZER,
        "corpus_sha256": CORPUS_PIN,
        "prior_tokens_sha256": PRIOR_PIN,
        "wiki_train_sha256": contract["wiki_train_sha256"],
        "code": contract["code"],
        "excluded_suite_sha256": authored.SUITE_PIN,
        "excluded_span": SPAN,
        "tokens_sha256": hashlib.sha256(tokens.numpy().astype("<i8").tobytes()).hexdigest(),
        "domains": [p["domain"] for p in passages],
        "languages": [p["language"] for p in passages],
        "fit": FIT,
        "select": SELECT,
        "width": WIDTH,
    }
