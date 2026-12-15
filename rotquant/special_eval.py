"""Paired development scoring for typed Clef decisions or Inkling chat inputs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

from .eval.confirmation import TeacherReference
from .special_experts import trace_routes
from .special_sources import CLEF, digest


def image_paths(root, names):
    if not isinstance(names, list) or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Expected image paths as a list of relative names")
    for name in names:
        path = (root / name).resolve(strict=True)
        if (
            not path.is_relative_to(root.resolve())
            or Path(name).is_absolute()
            or not path.is_file()
        ):
            raise ValueError("Images must be local to the prompt directory")
        yield path


def _images(root, names):
    images, hashes = [], []
    for path in image_paths(root, names):
        from PIL import Image

        hashes.append(digest(path))
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images, hashes


def _question(row):
    if "question" in row:
        q = row["question"]
        if "options" in row or q["type"] not in {"choice", "score", "noul"}:
            raise ValueError("Expected a single Clef typed question")
        return q
    options = row.get("options")
    if (
        not isinstance(options, list)
        or len(options) < 2
        or not all(isinstance(s, str) for s in options)
    ):
        raise ValueError("Clef expects at least two options")
    # Clef sorts choice identifiers lexicographically. Keep 10+ choices in original order.
    return {
        "type": "choice",
        "instructions": "Select the best option for the state.",
        "criteria": {f"{i:06d}": value for i, value in enumerate(options)},
    }


def _clef_forward(runtime, row, images, limit):
    model, processor, api = runtime
    question = _question(row)
    request = {"state": row["prompt"], "questions": {"decision": question}, "images": images}
    # The upstream encoder silently truncates the state at max_length.
    # Tokenise first without truncation and refuse overlong examples.
    record = api.encode_record(
        processor.tokenizer, request, max_length=2**31 - 1, processor=processor
    )
    if len(record.input_ids) > limit:
        raise ValueError("Clef input exceeds maximum_input_tokens")
    device = next(model.head.parameters()).device
    batch = api.collate_records([record], processor.tokenizer.pad_token_id, device)
    output = model(batch)[0]
    option_ids = record.questions[0].option_ids
    if len(output) != 1 or len(option_ids) < 2 or output[0].shape != (len(option_ids),):
        raise ValueError("Clef option coverage mismatch")
    logits = output[0].float().cpu()
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid decision logits")
    return record.input_ids, logits.double().log_softmax(-1), option_ids


def _inkling_inputs(runtime, row, images, limit):
    model, processor, _ = runtime
    prompt = row["prompt"]
    if "question" in row or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Inkling needs a nonempty text prompt")
    if "options" in row:
        _question(row)  # enforce at least two string options
        prompt += "\n" + "\n".join(f"{i}: {s}" for i, s in enumerate(row["options"], 1))
        prompt += "\nReturn the integer option index."
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt})
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    if not 2 <= inputs["input_ids"].size(1) <= limit:
        raise ValueError("Inkling input length outside limits")
    return inputs


def _inkling_score(model, inputs, reference=None):
    # Score actual next text tokens. Mask image placeholders, whose number is
    # a property of the processor and can otherwise dominate the aggregate.
    ids = inputs["input_ids"]
    valid = (ids[0, 1:] != model.config.image_token_id).nonzero().flatten()
    if not valid.numel():
        raise ValueError("No valid next-token targets")
    row = torch.cat([ids[:, :1], ids[:, 1:][:, valid]], dim=1).cpu()
    ref = TeacherReference([row], 64) if reference is None else reference
    logits = model(**inputs, use_cache=False).logits
    nll = 0.0
    for start in range(0, valid.numel(), 64):
        positions = valid[start : start + 64]
        block = logits[:, positions].float()
        nll += torch.nn.functional.cross_entropy(
            block[0], ids[0, positions + 1], reduction="sum"
        ).item()
        if reference is None:
            ref.capture(0, start, block)
        else:
            ref.compare(0, start, block)
    if not math.isfinite(nll):
        raise ValueError("Invalid next-token loss")
    return nll, ref if reference is None else ref.metrics([row])


def _inkling_prediction(model, processor, inputs, limit):
    generated = model.generate(**inputs, do_sample=False, max_new_tokens=limit)
    suffix = generated[0, inputs["input_ids"].size(1) :]
    # Check token IDs before decoding strips the EOS. A natural stop is valid
    # even when it lands on the last permitted token.
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = getattr(model.config, "eos_token_id", None)
    if eos is None:
        eos = getattr(getattr(model.config, "text_config", None), "eos_token_id", None)
    if isinstance(eos, torch.Tensor):
        eos = eos.flatten().tolist()
    stops = (eos,) if isinstance(eos, int) else eos or ()
    return {
        "text": processor.decode(suffix, skip_special_tokens=True),
        "truncated": suffix.numel() >= limit and suffix[-1].item() not in stops,
    }


def _fingerprint(ids, media):
    return hashlib.sha256(json.dumps([ids, media]).encode()).hexdigest()


def evaluate(runtime, layers, recipe, layout, rows, media_root, prior=None):
    """Keep model calls, prompt preparation and teacher coverage identical in both arms."""
    model, processor, _ = runtime
    clef = recipe["model"] == CLEF
    limit = recipe["maximum_input_tokens"]
    traces, measurements, predictions = [], [], []
    comparisons = []
    nll = 0.0
    for i, row in enumerate(rows):
        images, hashes = _images(media_root, row.get("images", []))
        previous = prior["measurements"][i] if prior is not None else None
        with trace_routes(layers, layout) as trace:
            if clef:
                ids, logp, options = _clef_forward(runtime, row, images, limit)
                key = _fingerprint([ids, options], hashes)
                value = logp
            else:
                inputs = _inkling_inputs(runtime, row, images, limit)
                key = _fingerprint(inputs["input_ids"].tolist(), hashes)
                loss, value = _inkling_score(model, inputs, previous[1] if previous else None)
                nll += loss
        if previous and previous[0] != key:
            raise ValueError("Paired inputs changed")
        if clef:
            prediction = {"probabilities": logp.exp().tolist()}
            if previous:
                teacher = previous[1]
                comparisons.append(
                    {
                        "mean_teacher_kl": max(
                            0.0, (teacher.exp() * (teacher - logp)).sum().item()
                        ),
                        "top1_agreement": int(teacher.argmax() == logp.argmax()),
                        "tokens": 1,
                    }
                )
        else:
            if previous:
                comparisons.append(value)
            prediction = _inkling_prediction(model, processor, inputs, recipe["max_new_tokens"])
        predictions.append({"id": row["id"], **prediction})
        traces.append(trace)
        measurements.append((key, value))
    result = {
        "predictions": predictions,
        "traces": traces,
        "measurements": measurements,
        "nll": nll,
    }
    if prior is not None:
        n = sum(m["tokens"] for m in comparisons)
        quality = result["quality"] = {
            "top1_agreement": math.fsum(m["top1_agreement"] * m["tokens"] for m in comparisons) / n,
            "decision_kl" if clef else "teacher_top64_tail_kl": math.fsum(
                m["mean_teacher_kl"] * m["tokens"] for m in comparisons
            )
            / n,
        }
        if clef:
            quality["decisions"] = n
        else:
            quality.update(
                tokens=n,
                prompt_ppl=math.exp(nll / n),
                teacher_prompt_ppl=math.exp(prior["nll"] / n),
                ppl_increase=math.expm1((nll - prior["nll"]) / n),
            )
    return result
