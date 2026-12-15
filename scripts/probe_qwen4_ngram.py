"""CPU reconstruction pilot for pinned Qwen4 n-gram rows.

Run scripts.audit_qwen4_moe first. Pass AUDIT_DIR OUTPUT_DIR --fetch once.
Subsequent runs verify the cached samples without using the network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from rotquant.pack import PackedTensor
from rotquant.quantize import QuantConfig, Quantizer
from rotquant.rotate import RandomizedHadamard
from rotquant.trit_vocab import TritEmbedding
from rotquant.trits import TritLinear
from scripts import audit_qwen4_moe as audit

# One contiguous 256 KiB span per physical safetensors shard containing n-grams.
# Include both ends of the table, with seeded interior offsets (seed = part).
PARTS = {
    0: 0,
    17: 1094679,
    29: 1149488,
    41: 799058,
    53: 453096,
    65: 869781,
    77: 530010,
    89: 170059,
    101: 1218764,
    113: 64079,
    127: 1249004,
}
ROWS, WIDTH = 1024, 128
DIGEST = "7d27f9882eeb05d01ed1e3feee3579f1cc53633d9e97c700d4d4b2578a5fd58a"


def _samples(folder, tables, shards, fetch):
    digest = hashlib.sha256()
    samples = []
    for part, row in PARTS.items():
        name = (
            f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{part}.weight"
        )
        t = tables[name]
        if t["dtype"] != "BF16" or t["shape"][1:] != [WIDTH] or row + ROWS > t["shape"][0]:
            raise ValueError("unexpected n-gram layout")
        start = t["start"] + row * WIDTH * 2
        stop = start + ROWS * WIDTH * 2
        path = folder / f"part_{part}.bf16"
        if fetch and not path.exists():
            data, size = audit._read(t["shard"], (start, stop))
            if size != shards[t["shard"]]["file_bytes"]:
                raise ValueError("unexpected file size")
            path.write_bytes(data)
        else:
            with path.open("rb") as stream:
                data = stream.read(stop - start + 1)
        if len(data) != stop - start:
            raise ValueError("truncated or oversized sample")
        digest.update(data)
        receipt = {
            "part": part,
            "tensor": name,
            "shard": t["shard"],
            "row_start": row,
            "start": start,
            "stop": stop,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        samples.append((receipt, data))
    if digest.hexdigest() != DIGEST:
        raise ValueError("pinned sample checksum mismatch")
    return samples


def _scalar_lookup(q, rotation, ids):
    # Each 128-wide row is word-aligned for both W3 and W4. Gather before unpacking.
    words = q.packed.data.view(q.out_features, -1).index_select(0, ids)
    shape = (ids.numel(), WIDTH)
    selected = replace(
        q,
        out_features=len(ids),
        packed=PackedTensor(words.flatten(), shape, q.packed.bits, len(ids) * WIDTH),
        scales=q.scales.index_select(0, ids),
    )
    return rotation.inverse_activation(selected.dequantize()).bfloat16()


def _fit(source, ids, seed, quantizer):
    if quantizer is None:
        layer = nn.Linear(WIDTH, len(source), bias=False, device="meta")
        layer.weight = nn.Parameter(source, requires_grad=False)
        owner = TritLinear.from_linear(layer, block=WIDTH, seed=seed)
        selected = TritEmbedding(owner)(ids)
        restored = owner.act_rotation.inverse_activation(owner.dequantize()).bfloat16()
        payload = owner.blocks.nbytes + owner.act_rotation.signs.nbytes
    else:
        rotation = RandomizedHadamard(WIDTH, block=WIDTH, seed=seed)
        q = quantizer.quantize_weight(rotation.rotate_weight(source.float()))
        selected = _scalar_lookup(q, rotation, ids)
        restored = rotation.inverse_activation(q.dequantize()).bfloat16()
        payload = q.packed.data.nbytes + q.scales.nbytes + rotation.signs.nbytes
    if not torch.equal(restored.index_select(0, ids).view(torch.int16), selected.view(torch.int16)):
        raise ValueError("selective lookups differ from the packed sample reconstruction")
    return restored, payload


def _metrics(source, reconstructed):
    x, y = source.float(), reconstructed.float()
    sq = (x - y).square().double()
    power = x.square().double().sum()
    if not torch.isfinite(sq).all() or not torch.isfinite(power) or power <= 0:
        raise ValueError("nonfinite or degenerate sample")
    valid = x.norm(dim=1) > 0
    cos = nn.functional.cosine_similarity(x[valid], y[valid])
    return {
        "mse": sq.mean().item(),
        "relative_squared_error": (sq.sum() / power).item(),
        "mean_row_cosine": cos.mean().item(),
        "p05_row_cosine": cos.quantile(0.05).item(),
        "zero_source_rows": int((~valid).sum()),
    }


@torch.inference_mode()
def run(audit_dir: Path, folder: Path, fetch=False):
    files, sizes = audit._sources(audit_dir, False)
    tensors, shards = audit._inventory(files, sizes)
    tables = {k: t for k, t in tensors.items() if t["component"] == "ngram_embeddings"}
    folder.mkdir(parents=True, exist_ok=True)
    samples = _samples(folder, tables, shards, fetch)
    if {r["shard"] for r, _ in samples} != {t["shard"] for t in tables.values()}:
        raise ValueError("incomplete physical shard coverage")
    rows = [
        torch.frombuffer(bytearray(b), dtype=torch.bfloat16).view(ROWS, WIDTH) for _, b in samples
    ]
    source = torch.cat(rows)
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(ROWS, (61,), generator=generator)
    ids = torch.cat([torch.tensor([ROWS - 1, 0, ROWS - 1]), ids])
    projection = audit._estimate(tables, set(tables))
    results = {}
    for bits in (3, 4, None):
        mode = f"W{bits}" if bits else "PTQ1_0"
        quantizer = (
            Quantizer(
                QuantConfig(
                    bits=bits,
                    group_size=WIDTH,
                    codebook="gaussian",
                    scale="mse_search",
                    scale_bits=16,
                )
            )
            if bits
            else None
        )
        reference = []
        book = quantizer.codebook.centroids.nbytes if bits else 0
        sample_bytes = book
        for (receipt, _), block in zip(samples, rows, strict=True):
            restored, payload = _fit(block, ids, receipt["part"], quantizer)
            receipt.setdefault("errors", {})[mode] = _metrics(block, restored)
            sample_bytes += payload
            reference.append(restored)
        estimate = projection["modes"][mode]
        actual = audit._estimate(
            {str(p): {"shape": [ROWS, WIDTH]} for p in PARTS}, {str(p) for p in PARTS}
        )["modes"][mode]
        if sample_bytes != actual["total_bytes"]:
            raise ValueError("sample storage does not match projection")
        results[mode] = {
            **_metrics(source, torch.cat(reference)),
            "sample_packed_bytes": sample_bytes,
            "lookup_bitwise_equal": True,
            "full_table_bytes": estimate["total_bytes"],
            "full_table_bits_per_weight": estimate["total_bytes"]
            * 8
            / projection["quantized_parameters"],
        }
    report = {
        "model": audit.MODEL,
        "revision": audit.REVISION,
        "metadata_sha256": audit.DIGEST,
        "samples_sha256": DIGEST,
        "torch": torch.__version__,
        "device": "cpu",
        "sample_bytes": source.nbytes,
        "sample_rows": len(source),
        "rows_per_part": ROWS,
        "row_width": WIDTH,
        "lookup_ids_per_sample": ids.tolist(),
        "samples": [r for r, _ in samples],
        "full_table_bf16_bytes": audit._counts(tables.values())["source_bytes"],
        "full_table_parts": len(tables),
        "full_table_projection": projection,
        "results": results,
        "protocol": [
            "Each part uses its numeric ID as the seed for a signed 128-wide Hadamard.",
            "Gaussian W3/W4 with MSE scale search and PTQ1_0 initialization. FP16 scales.",
            "Compare BF16 outputs to BF16 source. Relative squared error is sum(error²)/sum(source²).",
            "Selective lookups verified against each 1024-row reconstruction, including repeated IDs.",
            "Physical sample, unweighted by token use. No model quality or speed estimate.",
            "Projections exclude file headers and auxiliary PLE tensors outside the n-gram table.",
        ],
    }
    (folder / "ngram.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    print(run(args.audit_dir, args.folder, args.fetch)["results"])
