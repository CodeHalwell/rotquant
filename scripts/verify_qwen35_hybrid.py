"""Package a locked 4B recipe and evaluate its reloaded weights once on frozen held-out text."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

from rotquant.checkpoint import load_packed_model, save_packed_checkpoint, verify_checkpoint
from rotquant.linear import QuantLinear
from rotquant.rotate import RandomizedHadamard
from rotquant.trits import TritLinear
from rotquant.vocabulary import PackedEmbedding, PackedOutputHead
from scripts.qwen35_hybrid import (
    fitted_vocab,
    load_recovery,
    provenance,
    rank,
    read_screens,
    require,
    runtime,
    vision_receipt,
    vocab_identity,
)
from scripts.qwen35_mixed_budget import REVISION, Bank, checkpoint_paths, digest, read
from scripts.qwen35_mixed_eval import RotatedLinear, evaluate, prepare_layer
from scripts.run_qwen35_mixed import DATA, DATA_HASH, PARENTS, SOURCE_HASH, compare, write

PREFIX = "model.language_model."


class TokenFiles:
    def __init__(self, base):
        self.base = base

    def save_pretrained(self, dest):
        for filename in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            shutil.copyfile(self.base / filename, Path(dest) / filename)


def assemble(config, bank, owner, extras, plan):
    if plan["sources"].keys() != bank.specs["w4"].keys():
        raise ValueError("incomplete decoder allocation")
    cfg = copy.deepcopy(config)
    cfg.architectures = ["Qwen3_5ForCausalLM"]
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg).eval()
    model.model.embed_tokens = PackedEmbedding(owner)
    model.lm_head = PackedOutputHead(owner)
    model.model.norm.weight = nn.Parameter(bank.dense(PREFIX + "norm.weight"), requires_grad=False)
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg)
    for idx in range(cfg.num_hidden_layers):
        prefix = f"{PREFIX}layers.{idx}."
        operators = {}
        for name, donor in plan["sources"].items():
            if not name.startswith(prefix):
                continue
            if donor == "ternary":
                layer = extras[name, donor]
            else:
                weight, signs = bank.matrix(donor, name)
                rotation = RandomizedHadamard(weight.in_features, block=128)
                rotation.signs = signs
                layer = QuantLinear(weight, rotation, fallback_dtype=torch.float16)
            operators[name[len(prefix) :]] = layer
        model.model.layers[idx] = prepare_layer(cfg, idx, bank.dense, operators, "cpu")
    if any(t.is_meta for t in model.state_dict().values()):
        raise ValueError("unpopulated model tensor")
    return model.eval()


class Reloaded:
    """Use the reloaded decoder in the same bounded FP16 protocol as the frozen study."""

    def __init__(self, model):
        self.model = model
        self.specs = {
            "w4": {
                k.replace("model.", PREFIX, 1)
                for k, m in model.named_modules()
                if isinstance(m, (QuantLinear, TritLinear))
            }
        }
        self.state = model.state_dict()

    def operator(self, donor, name, device):
        m = self.model.get_submodule(name.replace(PREFIX, "model.", 1))
        if isinstance(m, TritLinear):
            if donor != "ternary":
                raise ValueError("unexpected ternary operator")
            return copy.deepcopy(m).to(device).enable_fallback()
        if donor == "ternary":
            raise ValueError("missing ternary operator")
        return RotatedLinear(m.qweight, m.act_rotation.signs, device)

    def vocabulary_table(self):
        owner = self.model.model.embed_tokens.owner
        if owner is not self.model.lm_head.owner or owner.projection_mode != "dense_equivalent":
            raise ValueError("expected dense-equivalent tied vocabulary")
        return torch.cat([x for _, x in owner.reconstructed_chunks()])

    def dense(self, key):
        return self.state[key.replace(PREFIX, "model.", 1)]


def check_lock(locked, selection=None):
    if (locked["source"], locked["data"]) != (SOURCE_HASH, DATA_HASH):
        raise ValueError("unrecognised lock inputs")
    order = rank(locked["scores"], locked["plans"], selection)
    hybrid = next((k for k in order if locked["plans"][k].get("forced")), None)
    if hybrid is None:
        raise ValueError("missing hybrid control")
    if locked["winners"] != {
        "best": order[0],
        "hybrid": hybrid,
    }:
        raise ValueError("selection winner changed")
    return list(dict.fromkeys(locked["winners"].values()))


def checked_inputs(args, selection):
    expected = (
        args.expected_lock_sha256
        or json.loads(read(args.lock.with_name("lock-sha256.json")))["sha256"]
    )
    require(args.lock, expected)
    locked = json.loads(read(args.lock))
    inputs = provenance(args.source)
    if inputs != locked["inputs"]:
        raise ValueError("selection source or configuration changed")
    winners = check_lock(locked, selection)
    plans, scores, artifacts = read_screens(args.search, locked["target"], inputs, selection)
    if artifacts != locked["artifacts"] or any(
        plans[k] != locked["plans"].get(k) or scores[k] != locked["scores"].get(k) for k in plans
    ):
        raise ValueError("screens differ from selection lock")
    for bits, receipt in artifacts["vision"].items():
        if vision_receipt(args.cache, int(bits)) != receipt:
            raise ValueError("vision differs from selection lock")
    require(args.recovery / "recovery.json", locked["recovery"])
    return locked, winners, expected


def run(args):
    torch.set_num_threads(4)
    require(args.source, SOURCE_HASH)
    require(args.root / DATA, DATA_HASH)
    docs = json.loads(read(args.root / DATA))["documents"]
    locked, winners, lock_hash = checked_inputs(args, docs["selection"])
    extras, info = load_recovery(args.recovery, locked["artifacts"]["screens"], locked["inputs"])
    args.output.mkdir(exist_ok=False, parents=True)
    parts = {k: docs[k] for k in ("test", "long_test")}
    packages = {}
    with (
        Bank(checkpoint_paths(args.root), expected=PARENTS) as bank,
        safe_open(args.source, framework="pt") as source,
    ):
        config = Qwen3_5TextConfig(
            **json.loads(read(bank.paths["w4"] / "config.json"))["text_config"]
        )
        config._attn_implementation = "sdpa"
        for key in winners:
            plan = locked["plans"][key]
            owner = fitted_vocab(bank, source, args.cache / "vocab", plan["vocab"])
            if vocab_identity(owner) != locked["artifacts"]["vocabulary"][str(plan["vocab"])]:
                raise ValueError("vocabulary differs from selection lock")
            model = assemble(config, bank, owner, extras, plan)
            folder = args.output / key
            bits = plan["vision_bits"]
            vision = args.cache / f"vision-{bits}.safetensors"
            receipt = locked["artifacts"]["vision"][str(bits)]
            require(vision, receipt["sha256"])
            manifest = save_packed_checkpoint(
                model,
                folder / "text",
                tokenizer=TokenFiles(bank.paths["w4"]),
                base_model="unsloth/Qwen3.5-4B",
                base_model_revision=REVISION,
                model_loader="causal_lm",
                deployment_metadata={"lock": lock_hash, "recipe": key, "vision": receipt},
            )
            del model, owner
            shutil.copyfile(vision, folder / vision.name)
            require(folder / vision.name, receipt["sha256"])
            shutil.copyfile(args.source.parent / "config.json", folder / "multimodal-config.json")
            require(folder / "multimodal-config.json", locked["inputs"]["config"])
            shutil.copyfile(
                bank.paths["w4"] / "processor_config.json", folder / "processor_config.json"
            )
            files = {
                str(p.relative_to(folder)): {"bytes": p.stat().st_size, "sha256": digest(p)}
                for p in sorted(folder.rglob("*"))
                if p.is_file()
            }
            total = sum(item["bytes"] for item in files.values())
            packages[key] = {
                "bytes": total,
                "files": files,
                "format_version": manifest["format_version"],
            }
            print(key, "exported", total, flush=True)
            verify_checkpoint(folder / "text", expected_manifest_sha256=manifest["manifest_sha256"])
            write(args.output / f"{key}-package.json", packages[key])
        baseline = evaluate(config, parts, device=args.device, source=source)["fp16"]
        write(args.output / "fp16.json", baseline)
    scores = {"fp16": baseline}
    for key in winners:
        if args.device == "mps":
            torch.mps.empty_cache()
        reloaded = load_packed_model(args.output / key / "text")
        view = Reloaded(reloaded)
        row = evaluate(
            config,
            parts,
            device=args.device,
            bank=view,
            recipes={key: locked["plans"][key]["sources"]},
        )[key]
        delta = compare(row, baseline)
        packages[key].update(delta)
        packages[key]["passed"] = (
            delta["both_below_two_percent"] and packages[key]["bytes"] <= locked["target"]
        )
        scores[key] = row
        write(args.output / f"{key}-evaluation.json", row)
        print(key, delta, flush=True)
        del reloaded, view
    write(
        args.output / "report.json",
        {
            "protocol": "qwen35-hybrid-v1",
            "lock_sha256": lock_hash,
            "inputs": locked["inputs"],
            "artifacts": locked["artifacts"],
            "selection_runtime": locked["runtime"],
            "runtime": runtime(args.device),
            "scope": "Frozen seed 0, text perplexity from reloaded FP16 weights, all serialized files including vision and tokenizer",
            "device": args.device,
            "revision": REVISION,
            "source_sha256": SOURCE_HASH,
            "data_sha256": DATA_HASH,
            "target": locked["target"],
            "winners": locked["winners"],
            "packages": packages,
            "scores": scores,
            "recovery": info,
            "choices": {k: locked["plans"][k] for k in winners},
            "trials": {
                k: {
                    "selection_ppl": v["selection"]["ppl"],
                    "counts": locked["plans"][k]["counts"],
                    "estimated_bytes": locked["plans"][k]["estimated_bytes"],
                }
                for k, v in locked["scores"].items()
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "root", "cache", "recovery", "search", "lock", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    p.add_argument(
        "--expected-lock-sha256", help="optional independently recorded selection lock hash"
    )
    run(p.parse_args())
