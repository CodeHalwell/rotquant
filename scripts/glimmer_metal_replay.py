"""Rebuild Glimmer from pinned GGUF ranges, checking a fused next-token pass in flight."""

import argparse
import json
import math
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts import glimmer_metal as gm
from scripts import glimmer_metal_decode as dec
from scripts import glimmer_metal_eval as ev
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_study as gl


def segments(index):
    tables = index["tensors"]

    def vocabulary(name):
        info = tables[name]
        width, rows = info["shape"]
        stride = width // 256 * 144
        for row in range(0, rows, pack.TILE):
            start = info["offset"] + row * stride
            yield [(name, row, start, min(pack.TILE, rows - row) * stride)]

    yield from vocabulary("token_embd.weight")
    for _, names in ev.layers(index):
        yield [(name, 0, tables[name]["offset"], tables[name]["bytes"]) for name in names]
    norm = tables["output_norm.weight"]
    yield [("output_norm.weight", 0, norm["offset"], norm["bytes"])]
    yield from vocabulary("output.weight")


def rebuild(index, writer, encoder, cache=None):
    # Keep downloads bounded even for a wide layer. Each read_span has its own pool.
    def group(items):
        start = items[0][2]
        stop = items[-1][2] + items[-1][3]
        data = gl.fetch.read_span(index, start, stop)

        def encode(entry):
            name, row, off, n = entry
            raw = memoryview(data)[off - start : off - start + n]
            info = index["tensors"][name]
            if info["type"] == "F32":
                return bytes(raw)
            return encoder.encode(
                raw, info["shape"][0], pack.metadata(name), pair=ev.paired(name, row, writer.cutoff)
            )[0]

        return list(cpu.map(encode, items))

    with ThreadPoolExecutor(3) as cpu:
        for items in segments(index):
            cached = cache(items) if cache else None
            yield items, group(items) if cached is None else cached


def check(index, writer, gpu, blocks, token):
    """One position with every fused GEMV compared against an expanded Metal projection."""
    if type(token) is not int or not 0 <= token < 202048:
        raise ValueError("Invalid token")
    start = time.monotonic()
    x = None
    errors = []
    tiles = []

    def linear(frame, v):
        out = gpu.run(frame, v.numel(), v).cpu()
        baseline = (gpu.run(frame, v.numel()) @ v.to("mps")).cpu()
        err = float((baseline - out).norm() / baseline.norm().clamp_min(1.0e-12))
        if not math.isfinite(err) or err > 1.0e-4:
            raise ValueError("Fused dot mismatch")
        errors.append(err)
        return out

    for items, buffers in blocks:
        w = {}
        for (name, row, _, _), buf in zip(items, buffers, strict=True):
            writer.put(name, row, buf)
            if name == "token_embd.weight":
                if row <= token < row + pack.TILE:
                    x = gl.norm(gpu.run(buf, 6656)[token - row].cpu())
            elif name == "output_norm.weight":
                x = gl.norm(x, torch.from_numpy(np.frombuffer(buf, "<f4").copy()))
            elif name == "output.weight":
                tiles.append(linear(buf, x))
            else:
                w[name.split(".")[2]] = (
                    torch.from_numpy(np.frombuffer(buf, "<f4").copy())
                    if index["tensors"][name]["type"] == "F32"
                    else buf
                )
        if w:
            i = int(items[0][0].split(".")[1])
            x = dec.step(x, i, [], w.get, lambda key, v, w=w: linear(w[key], v))
            print(i, len(errors), max(errors), round(time.monotonic() - start, 1), flush=True)
            torch.mps.empty_cache()
    logits = gl.Glimmer.logits(torch.cat(tiles))
    if logits.numel() != 202048 or not torch.isfinite(logits).all() or len(errors) != 441:
        raise ValueError("Incomplete next-token check")
    model = writer.finish()
    return {
        "sha256": model["sha256"],
        "bytes": model["bytes"],
        "input_id": token,
        "next_id": int(logits.argmax()),
        "checked_calls": len(errors),
        "max_relative_l2": max(errors),
        "retained": model["retained"],
        "seconds": time.monotonic() - start,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--token", type=int, required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    gl.glimmer_archive.entropy._destination(args.report)
    receipt = json.loads((args.folder / "model.json").read_bytes())
    scan = json.loads((args.folder / "scan.json").read_bytes())
    index = gl.hub.load(gl.KEY)
    header = gl.hub.read(index, 0, index["data_offset"])
    gl.validate(header, index)
    with (
        torch.inference_mode(),
        tempfile.TemporaryDirectory() as d,
        ev.destination(args.output) as f,
    ):
        path = Path(d) / "encoder.dylib"
        gm.build(path)
        writer = ev.Writer(index, scan, header, f)
        blocks = rebuild(index, writer, gm.Encoder(path))
        result = check(index, writer, gm.Metal(), blocks, args.token)
        if result["sha256"] != receipt["sha256"] or result["bytes"] != receipt["bytes"]:
            raise ValueError("Replayed checkpoint mismatch")
        if writer.file is not None:
            f.flush()
            if gl.ev.digest(Path(f.name)) != result["sha256"]:
                raise ValueError("Write mismatch")
    print(result)
    gl.write(args.report, result)


if __name__ == "__main__":
    main()
