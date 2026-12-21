"""Re-evaluate one frozen direct package on reserved development windows 48–63.

The BF16 and raw IQ references have been independently routed and cached.
Rebuild the selected trajectory from the self-contained export alone.
"""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import qwen4_gain_compare as paired
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_replay as replay
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_matched_search as search
from scripts import qwen4_source_train as tr


def _slice(file, key, route):
    with safe_open(file, framework="pt") as f:
        return f.get_slice(key)[:, search.N * 128 :] if route else f.get_slice(key)[search.N :]


def _score(
    config, teacher_head, head, states, tokens, scale, *, parent_transform=None, parent_head=None
):
    if tokens.ndim != 2 or not 2 <= tokens.shape[1] <= 128:
        raise ValueError("Invalid development window")
    heads = {
        "bf16": teacher_head,
        "parent": head if parent_head is None else parent_head,
        "candidate": head,
    }
    scores = {name: [] for name in ("bf16", "parent", "candidate")}
    for i, doc in enumerate(tokens):
        for name, values in scores.items():
            z = runtime.logits(
                config,
                heads[name],
                states[name][i],
                scale if name == "candidate" else 1.0,
            )[:-1]
            if name == "parent" and parent_transform is not None:
                z = parent_transform(z)
            if (
                z.shape != (tokens.shape[1] - 1, config["vocab_size"])
                or not torch.isfinite(z).all()
            ):
                raise ValueError("Invalid full-vocabulary logits")
            logp = z.log_softmax(-1)
            top = z.argmax(-1)
            del z
            if name == "bf16":
                teacher, probs, teacher_top = logp, logp.exp(), top
                kl = 0.0
            else:
                kl = float((teacher - logp).mul_(probs).sum(dtype=torch.float64)) / len(top)
                if not -1e-5 <= kl < float("inf"):
                    raise ValueError("Invalid teacher KL")
            loss = -logp.gather(1, doc[1:, None]).double().mean()
            values.append((float(loss), max(0.0, kl), float((top == teacher_top).double().mean())))
            del logp
        del teacher, probs, teacher_top
    return scores


def teacher_head(cache):
    inventory = mixed.budget.inventory(cache=cache)
    return {
        k.removeprefix("model.language_model."): tr.prep.tensor(cache, v).float()
        for k, v in inventory.items()
        if k == "lm_head.weight" or k.startswith("model.language_model.hyper_connection_mixer.")
    }


def check_export(folder, pin):
    path = folder / "export.json"
    if tr.sha(path) != pin:
        raise ValueError("Wrong frozen export pin")
    sealed = tr._read(path)
    frozen = folder / "frozen"
    if (
        tr.sha(folder / "search.json") != sealed["search_sha256"]
        or tr._bytes(frozen) != sealed["artifact_bytes"]
        or sealed["artifact_bytes"] > mixed.CAP
        or sealed["quality_passed"] is not None
        or sealed["promoted"] is not False
    ):
        raise ValueError("Inconsistent export receipt")
    study = tr._read(folder / "search.json")
    raw = tr._read(frozen / "manifest.json")
    if (
        study["source"] != tr.SOURCE
        or study["records"] != mixed.stream.RECORDS
        or study["windows"] != [0, search.N]
        or study["profile"] != raw["last_layer"]
        or raw["search_sha256"] != sealed["search_sha256"]
        or raw["base_manifest_sha256"] != study["manifest_sha256"]
        or raw["overlay_sha256"] != (study["overlay_sha256"] if study["branch"] == "qat" else None)
    ):
        raise ValueError("Search protocol differs from frozen package")
    return sealed, study


@torch.inference_mode()
def compare(root, cache, records, folder, export_pin, output, *, threads=4):
    sealed, study = check_export(folder, export_pin)
    receipt = replay.validate_payloads(root, root / "replay", study["replay_sha256"])
    if (
        receipt["manifest_sha256"] != study["manifest_sha256"]
        or tr.sha(cache / "sources.json") != tr.SOURCE
    ):
        raise ValueError("Mismatched teacher or reference package")
    model, m, profile, gains, overlay = runtime.load(folder / "frozen", sealed["manifest_sha256"])
    teacher = root / "traces/reference.safetensors"
    student = root / "replay/student.safetensors"
    tokens = replay.documents(records)[search.N :]
    expected_gains = search._calibration(search._control_data(root / "replay"), study["branch"])
    if not torch.equal(gains, expected_gains):
        raise ValueError("Unexpected gains for selected branch")
    output.mkdir(parents=True)
    context = {
        "format": "qwen4-direct-iq-comparison-v1",
        "source": tr.SOURCE,
        "split": "development",
        "records": mixed.stream.RECORDS,
        "start": search.N,
        "documents": len(tokens),
        "scored_tokens": tokens.shape[0] * (tokens.shape[1] - 1),
        "baseline": "raw direct IQ",
        "frozen_sha256": sealed["manifest_sha256"],
        "export_sha256": export_pin,
        "search_sha256": sealed["search_sha256"],
        "artifact_bytes": sealed["artifact_bytes"],
        "quality_passed": None,
        "promoted": False,
    }
    tr.write(output / "frozen.json", context)
    candidate, ids, head = runtime.forward(
        model, m, tokens, gains, profile=profile, overlay=overlay, threads=threads
    )
    states = {
        "bf16": _slice(teacher, "hidden", False),
        "parent": _slice(student, replay.BASE, False),
        "candidate": candidate,
    }
    routes = {
        "bf16": _slice(teacher, "routes", True),
        "parent": _slice(student, replay.BASE + "_routes", True),
        "candidate": ids,
    }
    if (
        study["branch"] == replay.BASE
        and profile == [1.0, 1.0, 1.0, 1.0]
        and (not torch.equal(candidate, states["parent"]) or not torch.equal(ids, routes["parent"]))
    ):
        raise ValueError("Neutral export failed exact replay")
    reference = teacher_head(cache)
    scores = _score(m["config"], reference, head, states, tokens, profile[-1])
    aggregate = paired._metrics(scores, routes, documents=len(tokens))
    return tr.write(output / "comparison.json", {**context, **aggregate})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "records", "folder", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--export-pin", required=True)
    p.add_argument("--threads", type=int, default=4)
    print(compare(**vars(p.parse_args())))
