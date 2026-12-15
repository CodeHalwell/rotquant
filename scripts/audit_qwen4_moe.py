"""Audit pinned Qwen4-35B-A3B storage using only config, index and shard headers.

Run `python -m scripts.audit_qwen4_moe DIRECTORY --fetch` once, then omit
--fetch for offline verification. No model code, tensor data or GPU is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
INDEX = "model.safetensors.index.json"
SHARDS = tuple(f"model-{i:05d}-of-00033.safetensors" for i in range(1, 34))
# SHA256 over the sorted length-delimited receipt files, including the 8-byte prefixes.
DIGEST = "d61401ae3df9381180536a0eb85be413abdb0dedbeaec4fe41faadbba6e76131"
LIMIT = 512 * 1024
SIZES = {"BF16": 2, "I64": 8}


def _read(name, interval=None):
    headers = {"Accept-Encoding": "identity"}
    url = f"{BASE}/{name}"
    limit = LIMIT
    if interval:
        start, stop = interval
        limit = stop - start
        if not 0 < limit <= LIMIT:
            raise ValueError("header size outside audit limit")
        headers["Range"] = f"bytes={start}-{stop - 1}"
        url += f"?header={start}-{stop - 1}"
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        size = None
        if response.headers.get("Content-Encoding", "identity") != "identity":
            raise ValueError("unexpected content encoding")
        if interval:
            match = re.fullmatch(
                rf"bytes {start}-{stop - 1}/([0-9]+)", response.headers.get("Content-Range", "")
            )
            if response.status != 206 or not match or int(match[1]) < stop:
                raise ValueError(f"invalid range for {name}")
            size = int(match[1])
        elif response.status != 200:
            raise ValueError(f"unexpected status for {name}")
        data = response.read(limit + 1)
        if len(data) > limit or (interval and len(data) != limit):
            raise ValueError(f"incorrect response length for {name}")
    return data, size


def _header(name):
    prefix, total = _read(name, (0, 8))
    stop = 8 + int.from_bytes(prefix, "little")
    if stop > total:
        raise ValueError("header extends beyond file")
    data, size = _read(name, (8, stop))
    if total != size:
        raise ValueError("shard size changed")
    return prefix + data, size


def _sources(folder, fetch):
    sizes = {}
    if fetch:
        files = {name: _read(name)[0] for name in ("config.json", INDEX)}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for name, (data, size) in zip(SHARDS, pool.map(_header, SHARDS), strict=True):
                files[name + ".header"] = data
                sizes[name] = size
    else:
        files = {}
        for name in ["config.json", INDEX, *(s + ".header" for s in SHARDS)]:
            with (folder / name).open("rb") as stream:
                files[name] = stream.read(LIMIT + 9)
    digest = hashlib.sha256()
    for name, data in sorted(files.items()):
        digest.update(name.encode() + b"\0" + len(data).to_bytes(8, "little") + data)
    if digest.hexdigest() != DIGEST:
        raise ValueError("pinned metadata checksum mismatch")
    if fetch:
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (folder / name).write_bytes(data)
    return files, sizes


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _parse(blob, shard, expected_size=None):
    """Validate physical coverage and convert to absolute half-open file ranges."""
    if len(blob) <= 8 or int.from_bytes(blob[:8], "little") != len(blob) - 8:
        raise ValueError("invalid header prefix")
    header = json.loads(blob[8:], object_pairs_hook=_unique)
    header.pop("__metadata__", None)
    cursor = 0
    ranges = {}
    for name, spec in sorted(header.items(), key=lambda row: row[1]["data_offsets"][0]):
        shape, dtype = spec["shape"], spec["dtype"]
        start, stop = spec["data_offsets"]
        if (
            dtype not in SIZES
            or not isinstance(shape, list)
            or any(type(n) is not int or n <= 0 for n in shape)
            or type(start) is not int
            or type(stop) is not int
            or start != cursor
            or stop - start != math.prod(shape) * SIZES[dtype]
        ):
            raise ValueError(f"invalid tensor layout for {name}")
        ranges[name] = {
            "shard": shard,
            "start": len(blob) + start,
            "stop": len(blob) + stop,
            "dtype": dtype,
            "shape": shape,
            "component": _component(name),
        }
        cursor = stop
    if expected_size is not None and len(blob) + cursor != expected_size:
        raise ValueError(f"unaccounted shard bytes in {shard}")
    return ranges


def _component(name):
    if name.startswith("mtp."):
        if ".mlp.experts." in name:
            return "mtp_routed_experts"
        if name.endswith((".mlp.gate.weight", ".mlp.shared_expert_gate.weight")):
            return "mtp_routers"
        return "mtp_other"
    if name.startswith("model.visual."):
        return "vision"
    if name == "lm_head.weight":
        return "output_head"
    if name.endswith(".embed_tokens.weight"):
        return "input_embeddings"
    if ".ngram_embedding." in name:
        return "ngram_embeddings"
    if ".ple." in name:
        return "ple_auxiliary"
    if ".mlp.experts." in name:
        return "routed_experts"
    if ".mlp.shared_expert." in name:
        return "shared_experts"
    if name.endswith((".mlp.gate.weight", ".mlp.shared_expert_gate.weight")):
        return "routers"
    if "hyper_connection" in name:
        return "hyper_connections"
    if ".linear_attn." in name:
        return "linear_attention"
    if ".self_attn." in name:
        return "attention_indexer" if ".indexer." in name else "self_attention"
    raise ValueError(f"unclassified tensor {name}")


def _inventory(files, sizes):
    index = json.loads(files[INDEX], object_pairs_hook=_unique)
    tensors, shards = {}, {}
    for name in SHARDS:
        blob = files[name + ".header"]
        ranges = _parse(blob, name, sizes.get(name))
        if tensors.keys() & ranges.keys():
            raise ValueError("duplicate tensor in multiple shards")
        tensors.update(ranges)
        shards[name] = {
            "header_sha256": hashlib.sha256(blob).hexdigest(),
            "header_bytes": len(blob),
            "file_bytes": max(t["stop"] for t in ranges.values()),
            "tensors": len(ranges),
        }
    if {k: t["shard"] for k, t in tensors.items()} != index["weight_map"]:
        raise ValueError("shard mapping differs from the index")
    if sum(t["stop"] - t["start"] for t in tensors.values()) != index["metadata"]["total_size"]:
        raise ValueError("tensor bytes differ from the index")
    return tensors, shards


def _counts(tensors):
    counts = Counter()
    for t in tensors:
        counts[t["dtype"]] += math.prod(t["shape"])
    return {
        "tensors": len(tensors),
        "parameters": counts["BF16"],
        "i64_elements": counts["I64"],
        "source_bytes": sum(counts[k] * SIZES[k] for k in counts),
    }


def _eligible(name, t):
    # Protect routing and recurrent controls, norms, convolution, hyper-connections,
    # attention indexers, biases, positional embeddings and integer lookup metadata.
    if t["dtype"] != "BF16":
        return False
    if ".mlp.experts." in name:
        return len(t["shape"]) == 3
    if len(t["shape"]) != 2:
        return False
    return (
        t["component"] in {"input_embeddings", "output_head", "ngram_embeddings"}
        or ".mlp.shared_expert." in name
        or (".self_attn." in name and ".indexer." not in name)
        or (
            ".linear_attn." in name
            and name.endswith((".in_proj_qkv.weight", ".in_proj_z.weight", ".out_proj.weight"))
        )
        or (t["component"] == "vision" and ".pos_embed." not in name)
        or name.endswith((".ple.key_proj.weight", ".ple.value_proj.weight"))
        or name in {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight"}
    )


def _estimate(tensors, selected):
    protected = Counter()
    params = signs = groups = 0
    words = {3: 0, 4: 0}
    for name, t in tensors.items():
        n = math.prod(t["shape"])
        if name not in selected:
            protected[t["component"]] += n * SIZES[t["dtype"]]
            continue
        # A [experts, rows, width] tensor has one matrix per expert.
        *batch, rows, width = t["shape"]
        matrices = math.prod(batch)
        params += n
        signs += matrices * width
        groups += matrices * rows * ((width + 127) // 128)
        for bits in words:
            words[bits] += matrices * ((rows * width * bits + 31) // 32)
    modes = {}
    for kind, codes, book in [
        ("W4", words[4] * 4, 64),
        ("W3", words[3] * 4, 32),
        ("PTQ1_0", 26 * groups, 0),
    ]:
        table = book if params else 0
        modes[kind] = {
            "code_bytes": codes,
            "codebook_bytes": table,
            "total_bytes": codes + table + signs + 2 * groups + protected.total(),
        }
    return {
        "quantized_parameters": params,
        "protected_bytes": protected.total(),
        "protected_by_component": dict(protected),
        "scale_bytes": 2 * groups,
        "rotation_sign_bytes": signs,
        "modes": modes,
    }


def _bounds(tensors):
    matrices = {k for k, t in tensors.items() if _eligible(k, t)}
    experts = {k for k in matrices if ".mlp.experts." in k}
    ngram = {k for k in matrices if tensors[k]["component"] == "ngram_embeddings"}
    return {
        "routed_only": _estimate(tensors, experts),
        "routed_and_ngram": _estimate(tensors, experts | ngram),
        "matrices_except_ngram": _estimate(tensors, matrices - ngram),
        "all_eligible_matrices": _estimate(tensors, matrices),
    }


def run(folder: Path, fetch=False):
    files, sizes = _sources(folder, fetch)
    config = json.loads(files["config.json"])["text_config"]
    tensors, shards = _inventory(files, sizes)
    groups = defaultdict(list)
    for t in tensors.values():
        groups[t["component"]].append(t)
    total = _counts(tensors.values())
    report = {
        "model": MODEL,
        "revision": REVISION,
        "source": BASE,
        "metadata_sha256": DIGEST,
        "metadata_bytes": sum(map(len, files.values())),
        "shards": shards,
        "safetensors_bytes": sum(x["file_bytes"] for x in shards.values()),
        "totals": total,
        "components": {k: _counts(v) for k, v in groups.items()},
        "text_config": {
            k: config[k]
            for k in (
                "num_hidden_layers",
                "num_experts",
                "num_experts_per_tok",
                "hidden_size",
                "moe_intermediate_size",
                "mtp_num_hidden_layers",
                "tie_word_embeddings",
                "split_ngram_parts",
                "ple_layer_ids",
            )
        },
        "assumptions": [
            "Parameters count unique stored BF16 elements. I64 lookup metadata is separate.",
            "All scenarios retain every tensor, including vision, MTP and all experts.",
            "Projections are optimistic payload estimates, excluding container, runtime and KV.",
            "Each matrix has one int8 sign per input and one FP16 scale per 128-column group.",
            "W3/W4 use word-packed codes and one shared FP32 table. PTQ1_0 uses 26 code bytes per group.",
            "No entropy discount, accuracy or executable Qwen4 backend is assumed.",
        ],
        "projections": _bounds(tensors),
    }
    for name, obj in (("tensor_ranges.json", tensors), ("audit.json", report)):
        (folder / name).write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch pinned metadata from Hugging Face"
    )
    args = parser.parse_args()
    audit = run(args.folder, args.fetch)
    print(audit["totals"])
    for scope, plan in audit["projections"].items():
        print(scope, {name: m["total_bytes"] for name, m in plan["modes"].items()})
