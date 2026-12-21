"""Strict input and runtime contracts for the original Clef-2 and Inkling releases."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

CLEF = "Cloudflare/clef-2"
INKLING = "thinkingmachines/Inkling-2-Mini"
INKLING_BASE = "thinkingmachines/Inkling-2-Mini-Base"

_INKLING_FILES = (
    "hf_quant_config.json",
    "special_tokens_map.json",
    "tiktoken/tokenizer.model",
    "tokenizer.json",
)
# The releases have byte-identical indices, but different model weights and configs.
_INKLING_INDEX = "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838"


@dataclass(frozen=True)
class Source:
    revision: str
    config_sha: str
    index_sha: str
    tree_sha: str
    extras: tuple[str, ...]


# The tree digest commits to the sorted Hub inventory of the inference snapshot.
# Auxiliary speculative decoding weights are intentionally outside this experiment.
SOURCES = {
    CLEF: Source(
        "0fe0dd34811ce7402715d7f37ea48ae3147394df",
        "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
        "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
        "6ea326606cbf0c9c5daefdd36a07db7f440fe06bc763049c43534e12a31299eb",
        (
            "joint_head.safetensors",
            "joint_head_config.json",
            "joint_schema_model.py",
            "encoding_qwen4.py",
            "tokenization_qwen4.py",
            "processing_qwen4.py",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
            "tiktoken.model",
        ),
    ),
    INKLING: Source(
        "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
        "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
        _INKLING_INDEX,
        "2553fdf7b06688ae5a14d93b2f487bea559b1706485a1674d48a3d49a6014171",
        ("chat_template.jinja", *_INKLING_FILES),
    ),
    INKLING_BASE: Source(
        "b733a3f3232b24bf3f8015d80ca16705d972d40a",
        "cd497f62c2e3f94a5a4ae325f6bb2bce538e5649b868301a75d803693644a17a",
        _INKLING_INDEX,
        "78185327e5913294e12c2940f5c78ec87a9040dca422cc46acef00bd0825cc71",
        _INKLING_FILES,
    ),
}


def digest(path: Path, git_blob=False):
    h = hashlib.sha256()
    if git_blob:
        h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_source(root, spec, index):
    """Match upstream Git blob IDs or LFS SHA256s before importing snapshot code."""
    names = {
        *spec.extras,
        *index["weight_map"].values(),
        "config.json",
        "generation_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    }
    for path in root.iterdir():
        if (
            path.suffix in {".bin", ".json", ".safetensors", ".py", ".model", ".jinja"}
            and path.name not in names
            and not (path.name == "mtp.safetensors" and spec == SOURCES[INKLING])
        ):
            raise ValueError(f"Unexpected source file in snapshot: {path.name}")
    entries = []
    for name in sorted(names):
        path = root / name
        size = path.stat().st_size
        lfs = name.endswith((".safetensors", ".model")) or name == "tokenizer.json"
        entries.append((name, size, digest(path, git_blob=not lfs)))
    encoded = json.dumps(entries, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != spec.tree_sha:
        raise ValueError("Source revision, weights, processor or head checksum mismatch")
    return sum(size for _, size, _ in entries)


def _describe(model, cfg, index):
    text = cfg["text_config"]
    count = text["num_hidden_layers"]
    width = text["hidden_size"]
    n = text["num_experts_per_tok"]
    keys = {k for k in index["weight_map"] if ".mlp.experts." in k and not k.startswith("mtp.")}
    expected = set()
    formats = []
    if model == CLEF:
        if cfg["model_type"] != "qwen4_moe":
            raise ValueError("Expected Qwen4 MoE")
        experts, intermediate = text["num_experts"], text["moe_intermediate_size"]
        for i in range(count):
            for role in ("gate_up_proj", "down_proj"):
                expected.add(f"model.language_model.layers.{i}.mlp.experts.{role}")
            formats.append("BF16")
        start = end = 0
        passes = 1
    else:
        if (
            cfg["model_type"] != "inkling2_loop"
            or cfg["quantization_config"]["quant_algo"] != "NVFP4"
        ):
            raise ValueError("Expected the original mixed-format Inkling release")
        loop = text["loop_config"]
        start, end, passes = loop["core_start"], loop["core_end"], loop["num_passes"]
        if not (0 <= start < end <= count and passes > 1):
            raise ValueError("Invalid loop schedule")
        experts, intermediate = text["n_routed_experts"], text["intermediate_size"]
        for i in range(count):
            prefix = f"model.llm.layers.{i}.mlp.experts."
            nvfp4 = prefix + "w13_weight_amax" in keys
            formats.append("NVFP4" if nvfp4 else "MXFP8")
            for role in ("w13_weight", "w2_weight"):
                expected.update([prefix + role, prefix + role + "_scale"])
                if nvfp4:
                    expected.update(
                        [prefix + role + "_amax", prefix + role + "_outer_scale_denominator"]
                    )
    if keys != expected:
        raise ValueError("Incomplete or unhandled expert tensor coverage")
    parameters = 3 * width * intermediate * experts
    # Include per-block scales plus the NVFP4 per-expert amax and two denominators.
    sizes = {
        "NVFP4": parameters * 9 // 16 + 8 * (experts + 1),
        "MXFP8": parameters * 33 // 32,
        "BF16": 2 * parameters,
    }
    source_bytes = sum(sizes[f] for f in formats)
    total = int(index["metadata"]["total_size"])
    if total <= source_bytes:
        raise ValueError("Invalid source tensor budget")
    return {
        "architecture": cfg["model_type"],
        "source_tensor_bytes": total,
        "expert_source_bytes": source_bytes,
        "expert_source_byte_fraction": source_bytes / total,
        "expert_parameters": parameters * count,
        "expert_source_formats": formats,
        "hidden_size": width,
        "intermediate_size": intermediate,
        "experts": experts,
        "top_k": n,
        "unique_layers": count,
        "applications": count + (end - start) * (passes - 1),
        "core_start": start,
        "core_end": end,
        "passes": passes,
    }


def inspect_source(recipe, root, *, verify=False):
    spec = SOURCES[recipe["model"]]
    if recipe["revision"] != spec.revision:
        raise ValueError("Unsupported revision")
    paths = [root / f for f in ("config.json", "model.safetensors.index.json")]
    if [digest(p) for p in paths] != [spec.config_sha, spec.index_sha]:
        raise ValueError("Source metadata differs from the pinned revision")
    config, index = [json.loads(p.read_bytes()) for p in paths]
    layout = _describe(recipe["model"], config, index)
    if verify:
        layout["verified_inference_bytes"] = verify_source(root, spec, index)
    return layout
