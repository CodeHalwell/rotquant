"""Selection-only 2.25 GB sweep using the verified local 2.75 GB exports as a variant cache."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import Qwen3_5TextConfig

from scripts.qwen35_hybrid import (
    StudyBank,
    fitted_vocab,
    fixed_bytes,
    measure,
    rank,
    require,
    runtime,
    vision_receipt,
)
from scripts.qwen35_mixed_budget import (
    MANIFEST_NAME,
    Bank,
    allocate,
    checkpoint_paths,
    digest,
    options,
    read,
)
from scripts.run_qwen35_mixed import DATA, DATA_HASH, PARENTS, SOURCE_HASH, write


def run(base, cache, root, result):
    if result.exists():
        raise FileExistsError(result)
    torch.set_num_threads(4)
    teacher = base / "original/model.safetensors"
    require(teacher, SOURCE_HASH)
    require(root / DATA, DATA_HASH)
    docs = json.loads(read(root / DATA))["documents"]
    parents = {}
    for donor, path in checkpoint_paths(root).items():
        require(path / MANIFEST_NAME, PARENTS[donor])
        parents[donor] = json.loads(read(path / MANIFEST_NAME))
    exports = ["native34_2", "lossless34_0", "lossless345_1_step1", "w8mixed_1_step0"]
    local = {
        ("w4" if i == 0 else name): base / name / "checkpoint" for i, name in enumerate(exports)
    }
    identities = {k: digest(v / MANIFEST_NAME) for k, v in local.items()}
    with Bank(local, expected=identities) as bank, safe_open(teacher, framework="pt") as source:
        locations = {}
        for k, manifest in bank.manifests.items():
            if manifest["deployment"]["parents"] != PARENTS:
                raise ValueError("mismatched parents")
            for name, donor in manifest["deployment"]["sources"].items():
                locations.setdefault((name, donor), k)
        config = Qwen3_5TextConfig(
            **json.loads(read(bank.paths["w4"] / "config.json"))["text_config"]
        )
        config._attn_implementation = "sdpa"
        vision = vision_receipt(cache, 4)
        fixed = fixed_bytes(4, vision["packed_bytes"])
        plans, physical = {}, {}
        for i, weight in enumerate((0.0, 0.25, 1.0)):
            pool = options(parents, weight)
            available = {
                n: [c for c in choices if (n, c.donor) in locations] for n, choices in pool.items()
            }
            plan = allocate(available, fixed=fixed, target=2_250_000_000)
            full = allocate(pool, fixed=fixed, target=2_250_000_000)
            key = f"v4_img4_cached_{i}"
            plans[key] = dict(
                plan,
                local_weight=weight,
                omitted_from_full_plan=sum(
                    (n, donor) not in locations for n, donor in full["sources"].items()
                ),
            )
            physical[key] = {"sources": {n: locations[n, c] for n, c in plan["sources"].items()}}
            print(key, plans[key]["counts"], flush=True)
        minimum = fixed + sum(min(c.delta for c in vs) for vs in pool.values())
        owner = fitted_vocab(bank, source, cache / "vocab", 4)
        scores = measure(config, docs, StudyBank(bank, owner), physical, "mps")
        best = rank(scores, plans, docs["selection"])[0]
        write(
            result,
            {
                "scope": "Selection only. 16 C4 documents. Four locally retained exports supply the available projection variants. Estimated bytes only.",
                "target": 2250000000,
                "data": DATA_HASH,
                "source": SOURCE_HASH,
                "vision": vision,
                "vocabulary_bits": 4,
                "parents": PARENTS,
                "checkpoints": dict(zip(exports, identities.values(), strict=True)),
                "runtime": runtime("mps"),
                "minimum_scalar_estimate_full_pool": minimum,
                "plans": plans,
                "scores": scores,
                "winner": best,
            },
        )
        print(best, scores[best]["selection"]["ppl"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("base", "cache", "root", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    run(args.base, args.cache, args.root, args.output)
