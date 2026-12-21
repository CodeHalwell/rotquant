"""Selection-only, paired free generation to detect repeated coding output."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass

import torch

from .auto_eval import _digest, _tokens
from .auto_search import fingerprint
from .repetition import CODING_PROMPTS, repeated_block, repeated_span

_PROTOCOL = "coding-repetition-v1"
_NAMES = ("gateway", "imports", "csv")
_MIN_SPAN = 64


def summary(result):
    """Only these development measurements may leave the local trial report."""
    return {
        key: result[key]
        for key in (
            "examples",
            "passed",
            "reference_repetition_rate",
            "repetition_rate",
            "completion_rate",
            "reference_completion_rate",
            "new_loops",
            "new_capped_copies",
            "invalid_answers",
            "duplicate_block_rate",
            "reference_duplicate_block_rate",
        )
        if key in result
    }


def _capped_copy(row):
    return (
        row["repeated_block"] is not None
        and not row["completed"]
        and row["generated_tokens"] == row["cap"]
    )


@dataclass(frozen=True)
class _Prompt:
    name: str
    ids: list[int]
    cap: int
    thinking: bool


def _freeze(tokenizer, name, context, limit):
    text = CODING_PROMPTS[name]
    if getattr(tokenizer, "chat_template", None):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
    else:
        ids = tokenizer.encode(text, add_special_tokens=True)
    if torch.is_tensor(ids):
        ids = ids.reshape(-1).tolist()
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("invalid coding prompt IDs")
    cap = min(limit, context - len(ids))
    if cap < _MIN_SPAN:
        raise ValueError(f"{name} needs at least {_MIN_SPAN} positions after the coding prompt")
    prefix = tokenizer.decode(ids, skip_special_tokens=False)
    return _Prompt(name, ids, cap, prefix.rfind("<think>") > prefix.rfind("</think>"))


def _visible(tokenizer, prompt, ids):
    # A template may force thinking even when requested off. A capped reasoning
    # trace without an answer is not evidence of a non-repeating answer.
    raw = tokenizer.decode(ids, skip_special_tokens=False)
    if prompt.thinking or "<think>" in raw or "</think>" in raw:
        if "</think>" not in raw or raw.rfind("<think>") > raw.rfind("</think>"):
            return [], False
        text = raw.rsplit("</think>", 1)[-1]
        for token in tokenizer.all_special_tokens:
            text = text.replace(token, "")
        # Match native chat replay even when the closing tag spans several tokens.
        return tokenizer.encode(text, add_special_tokens=False), bool(text.strip())
    return ids, bool(tokenizer.decode(ids, skip_special_tokens=True).strip())


@dataclass(frozen=True)
class Probe:
    tokenizer: object
    prompts: tuple[_Prompt, ...]
    stops: tuple[int, ...]
    pad: int | None
    info: dict
    generation_config: object

    def _generate(self, model, prompt, check):
        def budget(input_ids, scores, **kwargs):
            try:
                check()
            except Exception:
                # Save evidence even when the cooperative deadline fires mid-response.
                row = self._row(prompt, input_ids[0].tolist())
                row["valid"] = False
                self.info.update(status="interrupted", passed=None, partial=row)
                raise
            return False

        check()
        inputs = torch.tensor(
            [prompt.ids], dtype=torch.long, device=next(model.parameters()).device
        )
        # Override generation defaults inherited from a source generation_config.json.
        # The packed reload may not carry it. Never let a sampler mask loops.
        output = model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            generation_config=self.generation_config,
            do_sample=False,
            num_beams=1,
            num_return_sequences=1,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            use_cache=True,
            eos_token_id=list(self.stops) or None,
            pad_token_id=self.pad,
            stopping_criteria=[budget],
            max_new_tokens=prompt.cap,
        )
        return self._row(prompt, getattr(output, "sequences", output)[0].tolist())

    def _row(self, prompt, seq):
        n = len(prompt.ids)
        if seq[:n] != prompt.ids:
            raise ValueError("generation changed the frozen coding prompt")
        ids = seq[n:]
        if len(ids) > prompt.cap or any(i in self.stops for i in ids[:-1]):
            raise ValueError("generation exceeded a coding stop or token limit")
        complete = bool(ids and ids[-1] in self.stops)
        visible, valid = _visible(self.tokenizer, prompt, ids)
        return {
            "id": prompt.name,
            "generated_tokens": len(ids),
            "cap": prompt.cap,
            "completed": complete,
            "output_sha256": fingerprint(ids),
            "repetition": repeated_span(visible, minimum_span=_MIN_SPAN),
            "repeated_block": repeated_block(visible, minimum_span=_MIN_SPAN),
            "valid": (complete or len(ids) == prompt.cap) and valid,
        }

    @torch.no_grad()
    def measure(self, model, check, *, joint=False, reference=None):
        from .inference import joint_replay

        # Isolate weight changes. The packed KV policy has its own drift gate.
        with joint_replay(model, attention=False) if joint else nullcontext():
            rows = [self._generate(model, prompt, check) for prompt in self.prompts]
        return score_rows(rows, reference)


def score_rows(rows, reference=None):
    """Apply one development rule to native chat replays and SDK generation."""
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("expected unique matched coding prompts")
    loops = [r["id"] for r in rows if r["repetition"] is not None]
    result = {
        "rows": rows,
        "examples": len(rows),
        "repetition_rate": len(loops) / len(rows),
        "duplicate_block_rate": sum(r["repeated_block"] is not None for r in rows) / len(rows),
        "completion_rate": sum(r["completed"] for r in rows) / len(rows),
        "invalid_answers": [r["id"] for r in rows if not r["valid"]],
    }
    if reference is not None:
        paired = [(r["id"], r["cap"]) for r in reference["rows"]]
        if paired != [(r["id"], r["cap"]) for r in rows]:
            raise ValueError("coding prompts or limits differ from the reference")
        prior = {r["id"] for r in reference["rows"] if r["repetition"] is not None}
        new_copies = [
            row["id"]
            for row, original in zip(rows, reference["rows"], strict=True)
            if _capped_copy(row) and not _capped_copy(original)
        ]
        result.update(
            reference_repetition_rate=reference["repetition_rate"],
            reference_completion_rate=reference["completion_rate"],
            reference_duplicate_block_rate=reference["duplicate_block_rate"],
            new_loops=[name for name in loops if name not in prior],
            new_capped_copies=new_copies,
            passed=not loops
            and not new_copies
            and not result["invalid_answers"]
            and not reference["invalid_answers"],
        )
    return result


def prepare(model, tokenizer, settings, report, development):
    """Freeze prompt IDs and termination rules once, before any in-place changes."""
    limit = settings.repetition_tokens
    info = report["repetition"] = {"protocol": _PROTOCOL, "split": "selection", "passed": None}
    if limit == 0 or (limit is None and (report["smoke"] or settings.context_length < 256)):
        info.update(status="skipped", reason="disabled" if limit == 0 else "smoke or short context")
        return None
    info["status"] = "pending"
    prompts = tuple(
        _freeze(tokenizer, name, settings.context_length, limit or 256) for name in _NAMES
    )
    if len({tuple(p.ids) for p in prompts}) != len(prompts):
        raise ValueError("tokenizer collapsed distinct coding prompts")
    for prompt in prompts:
        development.add(_digest(_tokens(tokenizer, CODING_PROMPTS[prompt.name])).hex())
        development.add(_digest(torch.tensor(prompt.ids, dtype=torch.long)).hex())
    config = deepcopy(getattr(model, "generation_config", None))
    eos = getattr(config, "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    stops = tuple(eos) if isinstance(eos, (list, tuple)) else (() if eos is None else (eos,))
    pad = tokenizer.pad_token_id
    if pad is None and stops:
        pad = stops[0]
    info.update(
        prompts=[{"id": p.name, "input_sha256": fingerprint(p.ids), "cap": p.cap} for p in prompts],
        eos_token_ids=list(stops),
        pad_token_id=pad,
        decoding="greedy",
        cache="dense",
        minimum_span=_MIN_SPAN,
    )
    if config is not None:
        info["generation_config_sha256"] = fingerprint(config.to_json_string(ignore_metadata=True))
    info["digest"] = fingerprint({k: v for k, v in info.items() if k not in ("status", "passed")})
    return Probe(tokenizer, prompts, stops, pad, info, config)
