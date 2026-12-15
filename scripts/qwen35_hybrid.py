"""Full 4B precision search. Reuses the frozen data, projections and decoder from the 2.75 GB study."""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from transformers import Qwen3_5TextConfig

from rotquant.vocabulary import (
    PackedVocabulary,
    VocabularyConfig,
    quantize_vocabulary,
    tensor_digest,
)
from scripts.qwen35_mixed_budget import (
    BASE_AUX,
    SCORES_HASH,
    Bank,
    Choice,
    allocate,
    checkpoint_paths,
    digest,
    neighbours,
    options,
    read,
)
from scripts.qwen35_mixed_eval import RotatedLinear, evaluate
from scripts.run_qwen35_mixed import DATA, DATA_HASH, PARENTS, SOURCE_HASH, write

# Estimate W4 text weights, tokenizer, configuration, manifest and alignment.
# Only a verified, reloaded export can qualify.
BASE_FILES = 2_330_000_000
TARGET = 2_500_000_000
VOCAB_ELEMENTS = 248320 * 2560
EMBED = "model.language_model.embed_tokens.weight"


def require(path, expected):
    if digest(path) != expected:
        raise ValueError(f"invalid input digest: {path}")


def provenance(source):
    return {
        "source": SOURCE_HASH,
        "config": digest(source.parent / "config.json"),
        "data": DATA_HASH,
        "parents": PARENTS,
        "sensitivity": SCORES_HASH,
    }


def runtime(device):
    return {
        "device": device,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
    }


def vision_receipt(cache, bits):
    path = cache / f"vision-{bits}.safetensors"
    receipt = json.loads(read(cache / f"vision-{bits}.json"))
    if (
        receipt["format"] != f"rotquant-vision-w{bits}-v1"
        or receipt["seed"] != 0
        or receipt["source_bytes"] != BASE_AUX
        or receipt["packed_bytes"] != path.stat().st_size
    ):
        raise ValueError("vision layout or byte count changed")
    require(path, receipt["sha256"])
    return receipt


def vocab_identity(owner):
    return {"weights": owner.fingerprint, "signs": tensor_digest(owner.rotation.signs)}


def fitted_vocab(bank, source, cache, bits):
    if bits == 6:
        spec = bank.manifests["w4"]["tied_vocabulary"]
        owner = PackedVocabulary(
            list(bank.vocabulary()),
            VocabularyConfig(**spec["config"]),
            spec["shape"],
            torch.float16,
            spec["source_digest"],
        )
        owner.rotation.signs = bank.dense(spec["head"] + ".owner.rotation.signs")
    else:
        owner = quantize_vocabulary(
            source.get_tensor(EMBED), VocabularyConfig(bits=bits), cache_dir=cache
        )
    owner.projection_mode = "dense_equivalent"
    return owner


class StudyBank:
    def __init__(self, bank, owner, extras=None):
        self.bank = bank
        self.specs = bank.specs
        self.owner = owner
        self.table = None
        self.extras = extras or {}

    def vocabulary_table(self):
        if self.table is None:
            self.table = torch.cat([rows for _, rows in self.owner.reconstructed_chunks()]).half()
        return self.table

    def dense(self, key):
        return self.bank.dense(key)

    def operator(self, donor, name, device):
        if (name, donor) in self.extras:
            import copy

            return copy.deepcopy(self.extras[name, donor]).to(device).enable_fallback()
        return RotatedLinear(*self.bank.matrix(donor, name), device)


def fixed_bytes(vocab, vision_bytes):
    return BASE_FILES + vision_bytes + VOCAB_ELEMENTS * (vocab - 6) // 8


def candidates(bank, vocab, vision_bits, size, target):
    result = {}
    for i, weight in enumerate((0.0, 0.25, 1.0)):
        pool = options(bank.manifests, weight)
        plan = allocate(pool, fixed=fixed_bytes(vocab, size), target=target)
        if any(row["sources"] == plan["sources"] for row in result.values()):
            continue
        result[f"v{vocab}_img{vision_bits}_{i}"] = dict(
            plan, local_weight=weight, vocab=vocab, vision_bits=vision_bits
        )
    return result


def rank(scores, plans, selection=None):
    if set(scores) != set(plans) or not scores:
        raise ValueError("incomplete selection scores")
    if selection is not None:
        rows = [d["source_row"] for d in selection]
        counts = [len(d["input_ids"]) - 1 for d in selection]
        tokens = sum(counts)
    else:
        ref = next(iter(scores.values())).get("selection", {})
        rows, tokens = ref.get("source_rows"), ref.get("tokens")
    if (
        type(tokens) is not int
        or tokens <= 0
        or not isinstance(rows, list)
        or not rows
        or len(rows) != len(set(rows))
    ):
        raise ValueError("invalid selection sample")
    for key, groups in scores.items():
        if set(groups) != {"selection"}:
            raise ValueError("only selection documents may determine rank")
        row = groups["selection"]
        if (
            not math.isfinite(row["nll"])
            or row["nll"] < 0
            or row["source_rows"] != rows
            or type(row["tokens"]) is not int
            or row["tokens"] != tokens
            or type(plans[key]["estimated_bytes"]) is not int
            or plans[key]["estimated_bytes"] <= 0
        ):
            raise ValueError("invalid or mismatched selection scores")
        if selection is not None:
            losses = row.get("document_nll", [])
            if (
                len(losses) != len(rows)
                or any(not math.isfinite(v) or v < 0 for v in losses)
                or not math.isclose(
                    row["nll"],
                    math.fsum(n * v for n, v in zip(counts, losses)) / tokens,
                    rel_tol=1e-12,
                )
                or not math.isfinite(row["ppl"])
                or row["ppl"] < 1
                or not math.isclose(row["nll"], math.log(row["ppl"]), rel_tol=1e-12, abs_tol=1e-14)
            ):
                raise ValueError("inconsistent selection metrics")
    return sorted(
        plans, key=lambda key: (scores[key]["selection"]["nll"], plans[key]["estimated_bytes"], key)
    )


def measure(config, docs, bank, plans, device):
    if device == "mps":
        torch.mps.empty_cache()
    return evaluate(
        config,
        {"selection": docs["selection"]},
        device=device,
        bank=bank,
        recipes={k: v["sources"] for k, v in plans.items()},
    )


def screen(args, config, docs, bank, source):
    result = args.output
    screens = {}
    inputs = provenance(args.source)
    for vocab, vision in args.combinations:
        receipt = vision_receipt(args.cache, vision)
        suite = candidates(bank, vocab, vision, receipt["packed_bytes"], args.target)
        path = result / f"v{vocab}_img{vision}.json"
        print("Running", path.name, [r["counts"] for r in suite.values()], flush=True)
        owner = fitted_vocab(bank, source, args.cache / "vocab", vocab)
        view = StudyBank(bank, owner)
        scores = measure(config, docs, view, suite, args.device)
        best = rank(scores, suite, docs["selection"])[0]
        write(
            path,
            {
                "plans": suite,
                "scores": scores,
                "winner": best,
                "target": args.target,
                "vision": receipt,
                "inputs": inputs,
                "runtime": runtime(args.device),
                "vocabulary": vocab_identity(owner),
            },
        )
        screens[path.name] = digest(path)
        del owner, view
    write(result / "screen-index.json", screens)


def read_screens(search, target, inputs, selection):
    screens = json.loads(read(search / "screen-index.json"))
    if not screens or set(screens) != {p.name for p in search.glob("v*_img*.json")}:
        raise ValueError("incomplete or unexpected screen files")
    plans, scores, vision, vocab = {}, {}, {}, {}
    for name, sha in sorted(screens.items()):
        path = search / name
        require(path, sha)
        row = json.loads(read(path))
        if row["inputs"] != inputs or row["target"] != target:
            raise ValueError("screen inputs or target changed")
        order = rank(row["scores"], row["plans"], selection)
        if row["winner"] != order[0] or plans.keys() & row["plans"].keys():
            raise ValueError("wrong screen winner or duplicate recipe")
        for key, plan in row["plans"].items():
            v, b = str(plan["vocab"]), str(plan["vision_bits"])
            if (
                name != f"v{v}_img{b}.json"
                or not key.startswith(path.stem + "_")
                or plan["estimated_bytes"] > target
                or vision.setdefault(b, row["vision"]) != row["vision"]
                or vocab.setdefault(v, row["vocabulary"]) != row["vocabulary"]
            ):
                raise ValueError("inconsistent screen recipe or artifact")
        plans.update(row["plans"])
        scores.update(row["scores"])
    return plans, scores, {"screens": screens, "vision": vision, "vocabulary": vocab}


def load_recovery(root, screens, inputs):
    from safetensors.torch import load_file

    from rotquant.rotate import RandomizedHadamard
    from rotquant.trits import TritLinear

    info = json.loads(read(root / "recovery.json"))
    if (
        info["inputs"] != inputs
        or info["source"] != SOURCE_HASH
        or info["data"] != DATA_HASH
        or info["selection"] not in screens.values()
    ):
        raise ValueError("wrong teacher or recovery data")
    extras = {}
    for name, row in info["layers"].items():
        if not name.startswith("model.language_model.layers.") or "/" in name:
            raise ValueError("invalid projection name")
        path = root / (name + ".safetensors")
        require(path, row["sha256"])
        data = load_file(path)
        rot = RandomizedHadamard(row["width"], block=row["block"], seed=row["seed"])
        if not torch.equal(rot.signs, data["act_rotation.signs"]):
            raise ValueError("ternary signs differ from rotation recipe")
        extras[name, "ternary"] = TritLinear(data["blocks"], rot)
    return extras, info


def force_trits(bank, pool, extras, names, fixed, target):
    restricted = dict(pool)
    for name in names:
        t = extras[name, "ternary"]
        spec = bank.specs["w4"][name]
        count = spec["in_features"] * spec["out_features"]
        if (t.in_features, t.out_features) != (
            spec["in_features"],
            spec["out_features"],
        ) or t.in_features % 128:
            raise ValueError("projection layout mismatch")
        # Existing signs cancel. Remove W4 packed codes, u8 scales, and affine metadata.
        # Leave a conservative allowance for the W4 codebook.
        delta = t.blocks.nbytes - count // 2 - count // 128 - 4 * ((count // 128 + 255) // 256)
        restricted[name] = [Choice("ternary", "ternary", delta, 0.0)]
    plan = allocate(restricted, fixed=fixed, target=target)
    plan["forced"] = list(names)
    return plan


def refine(args, config, docs, bank, source):
    inputs = provenance(args.source)
    plans, scores, artifacts = read_screens(args.search, args.target, inputs, docs["selection"])
    parent = rank(scores, plans, docs["selection"])[0]
    plan = plans[parent]
    print("Initial winner", parent, flush=True)
    extras, info = load_recovery(args.recovery, artifacts["screens"], inputs)
    names = sorted(info["layers"], key=lambda name: info["layers"][name]["selected"])
    owner = fitted_vocab(bank, source, args.cache / "vocab", plan["vocab"])
    if vocab_identity(owner) != artifacts["vocabulary"][str(plan["vocab"])]:
        raise ValueError("vocabulary changed after screen")
    view = StudyBank(bank, owner, extras)
    pool = options(bank.manifests, plan["local_weight"])
    vision = vision_receipt(args.cache, plan["vision_bits"])
    if vision != artifacts["vision"][str(plan["vision_bits"])]:
        raise ValueError("vision changed after screen")
    fixed = fixed_bytes(plan["vocab"], vision["packed_bytes"])
    children = {f"{parent}_swap{i}": v for i, v in enumerate(neighbours(plan, pool, limit=3))}
    for k in (1, 2, len(names)):
        child = force_trits(bank, pool, extras, names[:k], fixed, args.target)
        children[f"{parent}_trits{k}"] = dict(
            child,
            local_weight=plan["local_weight"],
            vocab=plan["vocab"],
            vision_bits=plan["vision_bits"],
        )
    for i in range(0, len(children), 3):
        batch = dict(list(children.items())[i : i + 3])
        results = measure(config, docs, view, batch, args.device)
        scores.update(results)
        plans.update(batch)
        write(args.output / f"batch-{i}.json", {"plans": batch, "scores": results})
    order = rank(scores, plans, docs["selection"])
    winners = {"best": order[0], "hybrid": next(k for k in order if plans[k].get("forced"))}
    print("Locked", winners, flush=True)
    write(
        args.output / "lock.json",
        {
            "plans": plans,
            "scores": scores,
            "winners": winners,
            "target": args.target,
            "recovery": digest(args.recovery / "recovery.json"),
            "data": DATA_HASH,
            "source": SOURCE_HASH,
            "inputs": inputs,
            "artifacts": artifacts,
            "runtime": runtime(args.device),
        },
    )
    lock_hash = digest(args.output / "lock.json")
    write(args.output / "lock-sha256.json", {"sha256": lock_hash})
    print("Selection lock SHA-256", lock_hash, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--combinations", default="5/4,6/4,4/5")
    parser.add_argument("--search", type=Path)
    parser.add_argument("--recovery", type=Path)
    args = parser.parse_args()
    args.combinations = [tuple(map(int, x.split("/"))) for x in args.combinations.split(",")]
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    require(args.source, SOURCE_HASH)
    require(args.root / DATA, DATA_HASH)
    docs = json.loads(read(args.root / DATA))["documents"]
    with (
        Bank(checkpoint_paths(args.root), expected=PARENTS) as bank,
        safe_open(args.source, framework="pt") as source,
    ):
        config = Qwen3_5TextConfig(
            **json.loads(read(bank.paths["w4"] / "config.json"))["text_config"]
        )
        config._attn_implementation = "sdpa"
        if args.search:
            if not args.recovery:
                raise ValueError("provide a recovery directory")
            refine(args, config, docs, bank, source)
        else:
            screen(args, config, docs, bank, source)


if __name__ == "__main__":
    main()
