"""Verify a frozen, folded expert-gain recipe against its parent and BF16.

The final 32 development windows never enter the Bayesian fit or its scoring.
Keep diagnostic reference tensors private. Only export the scalar comparisons.
"""

import argparse
import math
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from scripts import qwen4_source_interventions as study
from scripts import qwen4_source_recover as recovery
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_stream as stream
from scripts import qwen4_source_train as tr

START = 32
COUNT = 32
FORMAT = "qwen4-gain-comparison-v1"


def _tokens(records):
    if tr.sha(records) != stream.RECORDS:
        raise ValueError("Unexpected development records")
    return screen.windows(records, START, COUNT)


def _settings(ple_pin, parent_pin):
    return {
        "format": FORMAT,
        "source_sha256": tr.SOURCE,
        "dev_sha256": stream.RECORDS,
        "ple_sha256": ple_pin,
        "parent_sha256": parent_pin,
        "split": "development",
        "start": START,
        "documents": COUNT,
        "scored_tokens": COUNT * 127,
        "quality_passed": None,
        "promoted": False,
    }


def _run(tokens, config, first, block, label):
    start = time.monotonic()
    hidden = first.float().repeat(1, 1, config["hc_count"])
    routes = []
    for i in range(40):
        state, mlp = block(i)
        layer = screen.batched.make_layer(config, i, state, device="cpu")
        hidden, (ids, _) = screen.advance(layer, mlp, tokens, hidden)
        if (ids.sort(1).values.diff(dim=1) == 0).any():
            raise ValueError("Duplicated dispatch")
        routes.append(ids)
        del layer, mlp, state
        if i < 2 or (i + 1) % 4 == 0:
            print(label, i + 1, round(time.monotonic() - start, 2), flush=True)
    return hidden, torch.stack(routes)


def _student(model, manifest, tokens, label, *, with_head=False, native_threads=None):
    body, table = screen.body_and_table(model, manifest, tokens)

    def block(i):
        return screen.layer_state(body, i, table), screen.unpack(
            model, manifest, i, native_threads=native_threads
        )

    hidden, routes = _run(
        tokens, manifest["config"], body.pop("embed_tokens.weight")[tokens], block, label
    )
    return hidden, routes, screen.final_state(body) if with_head else None


@torch.inference_mode()
def prepare(cache, metadata, records, ple_pin, parent, parent_pin, output, *, native_threads=None):
    if any(output.resolve().is_relative_to(p.resolve()) for p in (cache, parent)):
        raise ValueError("Use a separate reference directory")
    tokens = _tokens(records)
    manifest = tr.verify(parent, parent_pin)
    recipe = manifest.get("recovery", {})
    if (
        recipe.get("records_sha256") != stream.RECORDS
        or recipe.get("ple_sha256") != ple_pin
        or recipe.get("fit_windows") != 22
        or recipe.get("refit") is not False
    ):
        raise ValueError("Expected the gain-only parent")
    source = recovery.Originals(cache, metadata, records, ple_pin)
    output.mkdir(parents=True)
    context = _settings(ple_pin, parent_pin)
    tr.write(output / "settings.json", context)
    hidden, routes = _run(
        tokens, source.config, source.tensor(tr.prep.EMBED)[tokens], source.block, "bf16"
    )
    payload = {"bf16": hidden, "bf16_routes": routes}
    hidden, routes, _ = _student(parent, manifest, tokens, "parent", native_threads=native_threads)
    payload.update(parent=hidden, parent_routes=routes)
    dst = output / "states.safetensors"
    save_file(payload, dst)
    return tr.write(output / "reference.json", {**context, "payload_sha256": tr.sha(dst)})


def _metrics(scores, routes, *, documents=None, window_length=128):
    """Paired whole-document estimates with no promotion logic."""
    count = COUNT if documents is None else documents
    if type(count) is not int or count < 2:
        raise ValueError("Expected two or more paired documents")
    if type(window_length) is not int or not 2 <= window_length <= 128:
        raise ValueError("Invalid paired development window")
    if tuple(scores) != ("bf16", "parent", "candidate") or scores.keys() != routes.keys():
        raise ValueError("Expected the teacher, incumbent and candidate in order")
    losses, result = {}, {}
    for label, values in scores.items():
        v = torch.tensor(values, dtype=torch.float64)
        ids = routes[label]
        if (
            v.shape != (count, 3)
            or not torch.isfinite(v).all()
            or (v < 0).any()
            or (v[:, 2] > 1).any()
            or ids.shape != (40, count * window_length, 8)
            or ids.dtype != torch.long
            or (ids < 0).any()
            or (ids >= 256).any()
            or (ids.sort(dim=-1).values.diff(dim=-1) == 0).any()
        ):
            raise ValueError("Invalid scores or routing trace")
        loss, kl, top1 = v.T
        if label == "bf16" and (kl.any() or (top1 != 1).any()):
            raise ValueError("Invalid teacher self scores")
        losses[label] = loss
        overlap = (
            (ids[:, :, :, None] == routes["bf16"][:, :, None, :]).any(-1).double().mean((1, 2))
        )
        result[label] = {
            "nll": float(loss.mean()),
            "ppl": math.exp(float(loss.mean())),
            "teacher_kl": float(kl.mean()),
            "top1_agreement": float(top1.mean()),
            "top8_overlap": float(overlap.mean()),
            "top8_by_layer": overlap.tolist(),
            "per_document_nll": loss.tolist(),
            "per_document_teacher_kl": kl.tolist(),
            "per_document_top1_agreement": top1.tolist(),
        }

    def paired(key, baseline):
        delta = losses[key] - losses[baseline]
        stats = study._effect(delta)
        return {
            "change_percent": 100 * math.expm1(stats["mean"]),
            "ci95": [100 * math.expm1(x) for x in stats["ci95"]],
            "wins": int((delta < 0).sum()),
            "ties": int((delta == 0).sum()),
        }

    return {
        "arms": result,
        "paired_document_bootstrap": study.BOOTSTRAP,
        "parent_vs_bf16": paired("parent", "bf16"),
        "candidate_vs_bf16": paired("candidate", "bf16"),
        "candidate_vs_parent": paired("candidate", "parent"),
    }


def _reference(folder, pin, settings):
    path, data = folder / "reference.json", folder / "states.safetensors"
    if path.is_symlink() or data.is_symlink() or tr.sha(path) != pin:
        raise ValueError("Wrong reference receipt")
    report = tr._read(path)
    if report != {**settings, "payload_sha256": tr.sha(data)}:
        raise ValueError("Changed reference data or comparison protocol")
    return load_file(data)


@torch.inference_mode()
def compare(
    cache,
    metadata,
    records,
    ple_pin,
    parent,
    parent_pin,
    output,
    *,
    reference,
    reference_pin,
    candidate,
    candidate_pin,
    native_threads=None,
    search=None,
):
    """Score only the frozen, reloaded model, with fresh routing through every block."""
    if any(
        output.resolve().is_relative_to(p.resolve()) for p in (cache, parent, reference, candidate)
    ):
        raise ValueError("Use a separate comparison directory")
    tokens = _tokens(records)
    settings = _settings(ple_pin, parent_pin)
    original = tr.verify(parent, parent_pin)
    m = tr.verify(candidate, candidate_pin)
    profile = m.get("gain_profile", {})
    if (
        profile.get("format") != "qwen4-gain-profile-v1"
        or profile.get("recovery_manifest_sha256") != parent_pin
        or profile.get("parent") != original.get("recovery", {}).get("manifest_sha256")
        or any(m[k] != original[k] for k in ("config", "ple", "body", "plan", "budget"))
    ):
        raise ValueError("Candidate is not a matched gain-only export")
    if "search_sha256" in profile or search is not None:
        from scripts import qwen4_gain_search

        if search is None:
            raise ValueError("Expected the pinned search summary for this selection")
        selected = qwen4_gain_search.read_selection(search, profile.get("search_sha256"))
        if (
            selected["base"] != profile["parent"]
            or selected["recovery"] != parent_pin
            or selected["selected"] != profile.get("selected")
            or selected["scores"][selected["selected"]]["profile"] != profile["profile"]
        ):
            raise ValueError("Wrong selected profile for this search")
    saved = _reference(reference, reference_pin, settings)
    source = recovery.Originals(cache, metadata, records, ple_pin)
    output.mkdir(parents=True)
    measured = {
        **settings,
        "reference_sha256": reference_pin,
        "candidate_sha256": candidate_pin,
        "profile": profile["profile"],
        "search_sha256": profile.get("search_sha256"),
        "selected": profile.get("selected"),
        "artifact_bytes": tr._bytes(candidate),
    }
    tr.write(output / "frozen.json", measured)
    fresh, ids, head = _student(
        candidate, m, tokens, "candidate", with_head=True, native_threads=native_threads
    )
    states = {"bf16": saved["bf16"], "parent": saved["parent"], "candidate": fresh}
    routes = {"bf16": saved["bf16_routes"], "parent": saved["parent_routes"], "candidate": ids}
    arms = {name: (name != "bf16", None, None) for name in states}
    scores = study._score(source.config, (source.final(), head), arms, tokens, states)
    return tr.write(output / "comparison.json", {**measured, **_metrics(scores, routes)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "metadata", "records", "parent", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    for k in ("ple-pin", "parent-pin"):
        cli.add_argument("--" + k, required=True)
    for k in ("reference", "candidate"):
        cli.add_argument("--" + k, type=Path)
        cli.add_argument("--" + k + "-pin")
    cli.add_argument("--native-threads", type=int, choices=range(1, 65))
    cli.add_argument("--search", type=Path)
    args = vars(cli.parse_args())
    search = args.pop("search")
    extra = {k: args.pop(k) for k in ("reference", "reference_pin", "candidate", "candidate_pin")}
    if all(extra.values()):
        print(compare(**args, **extra, search=search))
    elif all(v is None for v in extra.values()) and search is None:
        print(prepare(**args))
    else:
        cli.error("To compare, supply both a reference and a candidate with their pins.")
