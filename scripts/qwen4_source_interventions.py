"""Paired CPU attribution of Qwen4 body, routed experts and PLE quantisation.

All arms recompute their own routing on identical development windows. The
first 16 development windows are excluded because recovery can fit on them.
Only per-document scores, layer overlaps and derived statistics are saved.
"""

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from rotquant.eval.statistics import bootstrap_mean_interval
from scripts import qwen4_source_recover as recovery
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_stream as stream
from scripts import qwen4_source_train as tr

# Index with a three-bit mask. A set bit selects the compressed component.
FACTORS = {1: "body", 2: "experts", 4: "table"}
ARMS = ("bf16", "body", "experts", "body_experts", "table", "body_table", "experts_table", "direct")
PROBES = ("trellis", "trellis_refined")
BOOTSTRAP = {"seed": 17, "draws": 2000, "confidence": 0.95}


def _arms(probe, recovered):
    # body includes embeddings and head. The original shared expert and
    # router are invariant and verified independently at every layer.
    arms = {
        name: (bool(i & 1), "direct" if i & 2 else "bf16", "sign" if i & 4 else "bf16")
        for i, name in enumerate(ARMS)
    }
    if probe:
        arms.update({f"direct_{k}": (True, "direct", k) for k in PROBES})
    if recovered:
        arms["recovered"] = (True, "recovered", "sign")
        if probe:
            arms["recovered_trellis_refined"] = (True, "recovered", "trellis_refined")
    return arms


def _effect(delta):
    return {
        "mean": float(delta.mean()),
        "ci95": list(bootstrap_mean_interval(delta, **BOOTSTRAP)),
        "per_document": delta.tolist(),
    }


def _attribution(nll):
    """Marginal contributions over all permutations and paired second differences."""
    v = [nll[k] for k in ARMS]
    contributions = {key: torch.zeros_like(v[0]) for key in FACTORS.values()}
    for order in itertools.permutations(FACTORS):
        mask = 0
        for bit in order:
            contributions[FACTORS[bit]] += (v[mask | bit] - v[mask]) / 6
            mask |= bit
    if not torch.allclose(sum(contributions.values()), v[7] - v[0], atol=1e-12, rtol=1e-12):
        raise ValueError("Shapley contributions do not add up")
    pairs = {}
    for a, b in itertools.combinations(FACTORS, 2):
        third = 7 ^ a ^ b
        pairs[f"{FACTORS[a]}_x_{FACTORS[b]}"] = _effect(
            sum((v[c | a | b] - v[c | a] - v[c | b] + v[c]) for c in (0, third)) / 2
        )
    if "recovered_trellis_refined" in nll:
        pairs["recovery_x_trellis_refined"] = _effect(
            nll["recovered_trellis_refined"]
            - nll["recovered"]
            - nll["direct_trellis_refined"]
            + nll["direct"]
        )
    return {
        "paired_document_bootstrap": BOOTSTRAP,
        "shapley_nll": {k: _effect(v) for k, v in contributions.items()},
        "pairwise_nll": pairs,
        "interaction_sign": "Negative is synergistic loss reduction. Positive is excess loss.",
    }


def _summarise(scores, routes):
    result = {}
    nll = {}
    for name, rows in scores.items():
        loss, kl, agreement = torch.tensor(rows, dtype=torch.float64).T
        nll[name] = loss
        paired = _effect(loss - nll["bf16"])
        result[name] = {
            "nll": float(loss.mean()),
            "per_document_nll": loss.tolist(),
            "delta_nll": paired["mean"],
            "ppl": math.exp(float(loss.mean())),
            "ppl_change_percent": 100 * math.expm1(paired["mean"]),
            "ppl_change_percent_ci95": [100 * math.expm1(x) for x in paired["ci95"]],
            "teacher_kl": float(kl.mean()),
            "per_document_teacher_kl": kl.tolist(),
            "top1_agreement": float(agreement.mean()),
            "per_document_top1_agreement": agreement.tolist(),
            "top8_overlap": math.fsum(routes[name]) / len(routes[name]),
            "top8_by_layer": routes[name],
        }
    return {"arms": result, **_attribution(nll)}


def _tables(source, sign, probe, probe_sha256, ple_sha256, sign_sha256):
    ids = source["ple_row_ids"]
    selected = sign["ple_row_ids"]
    positions = torch.searchsorted(ids, selected)
    if (positions >= len(ids)).any() or not torch.equal(ids[positions], selected):
        raise ValueError("Missing BF16 rows for the packed PLE addresses")
    tables = {
        "bf16": {"ple_row_ids": selected, "ple_row_weights": source["ple_row_weights"][positions]},
        "sign": sign,
    }
    if probe is None:
        return tables
    if probe.is_symlink() or tr.sha(probe) != probe_sha256:
        raise ValueError("Unexpected probe digest")
    with safe_open(probe, framework="pt", device="cpu") as handle:
        info = json.loads((handle.metadata() or {}).get("probe", "{}"))
        if (
            info.get("format") != "qwen4-source-ple-probe-v1"
            or info.get("source_sha256") != ple_sha256
            or info.get("sign_manifest_sha256") != sign_sha256
            or set(handle.keys()) != {"ids", *PROBES}
            or handle.get_tensor("ids").dtype != torch.long
            or not torch.equal(handle.get_tensor("ids"), ids)
        ):
            raise ValueError("Probe source, sign table or addresses changed")
        for name in PROBES:
            rows = handle.get_tensor(name)
            if (
                rows.dtype != torch.float32
                or rows.shape != source["ple_row_weights"].shape
                or not torch.isfinite(rows).all()
            ):
                raise ValueError("Invalid decoded probe rows")
            tables[name] = {"ple_row_ids": selected, "ple_row_weights": rows[positions]}
    return tables


def _check_recipe(recipe, pin, ple_pin):
    if (
        not isinstance(recipe, dict)
        or recipe.get("format") != "qwen4-source-recovery-v1"
        or recipe.get("manifest_sha256") != pin
        or recipe.get("ple_sha256") != ple_pin
        or recipe.get("records_sha256") != stream.RECORDS
        or recipe.get("refit") is not False
        or recipe.get("fit_windows") not in (6, 22)
    ):
        raise ValueError("Expected a gains-only recovery of the supplied direct package")


def _check_recovery(m, previous, pin, ple_pin):
    _check_recipe(m.get("recovery"), pin, ple_pin)
    if any(m.get(k) != previous.get(k) for k in ("body", "ple", "plan", "allocation")):
        raise ValueError("Recovery changed a component outside the routed experts")


def _published(path):
    """A concurrent writer creates JSON receipts with exclusive open then write."""
    tr.StagingSource.wait_for(None, path)
    for attempt in range(20):
        try:
            return tr._read(path)
        except json.JSONDecodeError:
            if attempt == 19:
                raise
            time.sleep(0.1)


class _Staging:
    """Only release metrics after the sealed package confirms all consumed hashes."""

    def __init__(self, root, pin, parent_pin, ple_pin):
        self.root, self.pin = Path(root), pin
        self.model = self.root / "model"
        self.parent, self.ple = parent_pin, ple_pin
        self.consumed = []
        path = self.root / "config.json"
        if self.root.is_symlink() or self.model.is_symlink() or path.is_symlink():
            raise ValueError("Unexpected recovery staging link")
        raw = path.read_bytes()
        if tr.prep._sha(raw) != pin:
            raise ValueError("Invalid recovery staging pin")
        config = json.loads(raw, object_pairs_hook=tr.budgeter.audit_model._unique)
        _check_recipe(config, parent_pin, ple_pin)
        if config.get("source_sha256") != tr.SOURCE or config.get("steps") is not None:
            raise ValueError("Unexpected recovery source or steps")
        self.config = tr.budgeter._digest(config)

    def consume(self, index):
        key = f"layer{index:02}"
        info = _published(self.root / f"{key}.json")
        if (
            type(info.get("index")) is not int
            or info["index"] != index
            or index != len(self.consumed)
            or info.get("experts") != tr.EXPERTS
            or tr.budgeter._digest(info.get("config")) != self.config
        ):
            raise ValueError("Inconsistent staged recovery layer")
        tr._verified(self.model / f"{key}.safetensors", info)
        self.consumed.append((info["sha256"], info["bytes"]))

    def finish(self, previous):
        receipt = _published(self.root / "recovery.json")
        if (
            receipt.get("format") != "qwen4-source-recovered-v1"
            or receipt.get("parent") != self.parent
            or receipt.get("model") != "model"
            or receipt.get("layers") != 40
            or tr.sha(self.root / "config.json") != self.pin
        ):
            raise ValueError("Unexpected recovery receipt or configuration")
        pin = receipt["manifest_sha256"]
        manifest = tr.verify(self.model, pin)
        _check_recovery(manifest, previous, self.parent, self.ple)
        if (
            tr.budgeter._digest(manifest["recovery"]) != self.config
            or len(self.consumed) != 40
            or self.consumed != [(layer["sha256"], layer["bytes"]) for layer in manifest["layers"]]
        ):
            raise ValueError("Final model differs from consumed recovery layers")
        return pin


def _replace_down(model, recovered, m, i, bank):
    """Reuse the verified gate/up matrix. Only FP16 down scales and digests may differ."""
    name = f"layer{i:02}.safetensors"
    original, corrected = (load_file(path / name) for path in (model, recovered))
    if set(original) != set(corrected) or any(
        original[k].dtype != corrected[k].dtype or not torch.equal(original[k], corrected[k])
        for k in (*tr.PROTECTED, "gate_up")
    ):
        raise ValueError("Recovery changed the gate or protected weights")
    a, b = original["down"], corrected["down"]
    spec = tr._roles(m["plan"], m.get("allocation"), i)["down"]
    rows, width = spec["shape"]
    group = m["plan"]["group_size"]
    start = tr.qat._HEADER.size + (rows + 7) // 8 + (width + 7) // 8 + group
    end = start + 2 * rows * (width // group)
    if (
        b.dtype != torch.uint8
        or a.shape != b.shape
        or not torch.equal(a[:, :start], b[:, :start])
        or not torch.equal(a[:, end : -tr.qat._DIGEST], b[:, end : -tr.qat._DIGEST])
    ):
        raise ValueError("Recovery changed down codes or rotations")
    if not torch.equal(a, b):
        del bank[recovery.DOWN]
        bank[recovery.DOWN] = tr._restore(b, spec, group, device="cpu")


def _run_layer(source, model, m, recovered, i, body, tables, arms, tokens, states, overlaps):
    raw, bank = source.block(i)
    protected = {k: bank[k] for k in tr.PROTECTED}
    # Convert once for all four original-expert arms and release the mapped
    # tensors before unpacking the quantised experts.
    for key in (recovery.GATE, recovery.DOWN):
        bank[key] = bank[key].float()
    reference = None
    for family in ("bf16", "direct", "recovered"):
        if family == "direct":
            del bank
            bank = screen.unpack(model, m, i)
            if any(not torch.equal(bank[k], protected[k]) for k in tr.PROTECTED):
                raise ValueError("Protected router or shared branch differs from BF16")
        if family == "recovered":
            if recovered is None:
                break
            _replace_down(model, recovered, m, i, bank)
        layers = {}
        for name, (compressed, experts, table) in arms.items():
            if experts != family:
                continue
            key = (compressed, table if i == 1 else None)
            if key not in layers:
                state = screen.layer_state(body, i, tables[table]) if compressed else dict(raw)
                if i == 1:
                    state.update(tables[table])
                layers[key] = screen.batched.make_layer(source.config, i, state, device="cpu")
            states[name], (ids, _) = screen.advance(layers[key], bank, tokens, states[name])
            if name == "bf16":
                reference = ids
            if (ids.sort(1).values.diff(dim=1) == 0).any():
                raise ValueError("Duplicate expert in routing trace")
            matched = (ids[:, :, None] == reference[:, None, :]).any(-1)
            overlaps[name].append(float(matched.double().mean()))
        del layers


def _score(config, tails, arms, tokens, states):
    # Retain a single document's teacher distribution. Reduce the entire
    # vocabulary, including tokens outside any top-k sketch.
    result = {name: [] for name in arms}
    for d, doc in enumerate(tokens):
        for name, (compressed, _, _) in arms.items():
            logits = screen.finish(config, tails[compressed], states[name][d], device="cpu")[:-1]
            if (
                logits.shape != (len(doc) - 1, config["vocab_size"])
                or not torch.isfinite(logits).all()
            ):
                raise ValueError("Invalid final logits")
            logp = logits.log_softmax(-1)
            top = logits.argmax(-1)
            del logits
            if name == "bf16":
                teacher, teacher_top, probs = logp, top, logp.exp()
                kl = 0.0
            else:
                kl = float((teacher - logp).mul_(probs).sum(dtype=torch.float64)) / len(top)
                if kl < -1e-5 or not math.isfinite(kl):
                    raise ValueError("Invalid full-vocabulary KL")
            loss = -logp.gather(1, doc[1:, None]).double().mean()
            result[name].append(
                (float(loss), max(0.0, kl), float((top == teacher_top).double().mean()))
            )
            del logp
        del teacher, teacher_top, probs
    return result


@torch.inference_mode()
def evaluate(
    cache,
    metadata,
    records,
    ple_sha256,
    model,
    manifest_sha256,
    output,
    *,
    probe=None,
    probe_sha256=None,
    recovered=None,
    recovered_sha256=None,
    staging=None,
    staging_pin=None,
    start=16,
    count=16,
    wait=False,
):
    """Run a paired diagnostic and return the SHA-256 of the new summary.json."""
    cache, model, output = map(Path, (cache, model, output))
    if (probe is None) != (probe_sha256 is None) or (recovered is None) != (
        recovered_sha256 is None
    ):
        raise ValueError("Supply each optional input together with its digest")
    if (staging is None) != (staging_pin is None) or (
        staging is not None and (wait is not True or recovered is not None)
    ):
        raise ValueError("Use --staging with --staging-pin and --wait, without --recovered")
    probe = None if probe is None else Path(probe)
    recovered = None if recovered is None else Path(recovered)
    staging = None if staging is None else Path(staging)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if any(
        output.resolve().is_relative_to(p.resolve())
        for p in (cache / "source", model, recovered, staging)
        if p
    ):
        raise ValueError("Keep diagnostic output outside the inputs")
    tokens = screen.windows(records, start, count)
    active = _Staging(staging, staging_pin, manifest_sha256, ple_sha256) if staging else None
    source = recovery.Originals(cache, metadata, records, ple_sha256, wait)
    m = tr.verify(model, manifest_sha256)
    if (
        m.get("recovery")
        or m["plan"]["ple_mode"] != "sign"
        or source.config["ple_layer_ids"] != [2]
    ):
        raise ValueError("Expected direct Qwen4 sign-table control")
    if active:
        recovered = active.model
    elif recovered:
        _check_recovery(tr.verify(recovered, recovered_sha256), m, manifest_sha256, ple_sha256)
    output.mkdir(parents=True)
    t = time.monotonic()
    arms = _arms(probe, recovered)
    body, sign = screen.body_and_table(model, m, tokens)
    tables = _tables(
        source.table, sign, probe, probe_sha256, ple_sha256, m["ple"]["manifest_sha256"]
    )
    first = (source.tensor(tr.prep.EMBED)[tokens], body.pop("embed_tokens.weight")[tokens])
    first = [x.float().repeat(1, 1, source.config["hc_count"]) for x in first]
    states = {name: first[spec[0]] for name, spec in arms.items()}
    del first
    overlaps = {k: [] for k in arms}
    for i in range(40):
        if active:
            active.consume(i)
        _run_layer(source, model, m, recovered, i, body, tables, arms, tokens, states, overlaps)
        for name in [k for k in body if k.startswith(f"layers.{i}.")]:
            del body[name]
        print("Layer", i, "elapsed", round(time.monotonic() - t, 1), flush=True)
    tails = (source.final(), screen.final_state(body))
    del body
    scores = _score(source.config, tails, arms, tokens, states)
    if active:
        recovered_sha256 = active.finish(m)
    return tr.write(
        output / "summary.json",
        {
            "format": "qwen4-source-interventions-v1",
            "split": "development",
            "source_sha256": tr.SOURCE,
            "dev_sha256": stream.RECORDS,
            "ple_sha256": ple_sha256,
            "manifest_sha256": manifest_sha256,
            "probe_sha256": probe_sha256,
            "recovered_sha256": recovered_sha256,
            **({"staging_pin": staging_pin} if active else {}),
            "start": start,
            "documents": count,
            "scored_tokens": count * (tokens.shape[1] - 1),
            "elapsed_seconds": time.monotonic() - t,
            "quality_passed": None,
            "promoted": False,
            **_summarise(scores, overlaps),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "metadata", "records", "model", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    for key in ("ple-sha256", "manifest-sha256"):
        p.add_argument("--" + key, required=True)
    for key in ("probe", "recovered"):
        p.add_argument("--" + key, type=Path)
        p.add_argument("--" + key + "-sha256")
    p.add_argument(
        "--staging", type=Path, help="Active gain recovery run directory. Requires --wait"
    )
    p.add_argument("--staging-pin", help="SHA-256 of the active recovery config.json")
    p.add_argument("--start", type=int, default=16)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--wait", action="store_true")
    print(evaluate(**vars(p.parse_args())))
