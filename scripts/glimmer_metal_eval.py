"""Stream a pinned Q4 teacher and score a byte-selected Metal model on fresh text."""

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

from scripts import glimmer_metal as gm
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_study as gl

PANEL = 64
ARMS = ("input", "metal")


def select(index, scan):
    rows = scan["rates"]
    if scan["source"] != index["sha256"] or scan["ladder"] != pack.choose(rows):
        raise ValueError("Mismatched size scan")
    for (name, row, n), (key, offset, full, half) in zip(pack.layout(index), rows, strict=True):
        if (
            (name, row) != (key, offset)
            or (name is None and n != full)
            or (half is not None) != (name in pack.VOCAB and row < pack.END)
        ):
            raise ValueError("Unexpected scan entry")
    for cutoff, size in scan["ladder"]:
        if size <= pack.BUDGET:
            return cutoff, size
    raise ValueError("No split met the target")


def paired(name, row, cutoff):
    return name in pack.VOCAB and cutoff <= row < pack.END


def order(index):
    yield "token_embd.weight"
    for _, names in layers(index):
        yield from names
    yield "output_norm.weight"
    yield "output.weight"


def layers(index):
    spans = {i: (lo, hi, names) for i, lo, hi, names in gl.fetch.intervals(index) if i >= 0}
    for i in range(52):
        lo, hi, names = spans[i]
        yield (lo, hi), names


@contextmanager
def destination(path):
    """Publish only a complete verified model. Keep metrics if disk space shrinks."""
    if path is None:
        yield None
        return
    gl.glimmer_archive.entropy._destination(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        temp = Path(d) / "model"
        with temp.open("xb") as f:
            yield f
            if not f.closed:
                os.link(temp, path)


class Writer:
    """A stream in inference order. The pinned directory defines shapes and raw lengths."""

    def __init__(self, index, scan, header, file):
        self.cutoff, self.expected = select(index, scan)
        self.lengths = {
            (name, row): b if paired(name, row, self.cutoff) else a
            for name, row, a, b in scan["rates"]
            if name
        }
        self.file = file
        self.sha = hashlib.sha256()
        self.count = 0
        self.frames = []
        self.names = iter(order(index))
        self.append(pack.MAGIC + bytes.fromhex(index["sha256"]) + header)

    def append(self, buf):
        self.sha.update(buf)
        self.count += len(buf)
        if self.file is not None:
            if shutil.disk_usage(Path(self.file.name).parent).free < len(buf) + (6 << 30):
                self.file.close()
                Path(self.file.name).unlink()
                self.file = None
                print("Below disk reserve. Continuing measurement without export.", flush=True)
            else:
                self.file.write(buf)

    def put(self, name, row, buf):
        if row == 0 and next(self.names, None) != name:
            raise ValueError("Out of order tensor")
        if (name, row) in self.lengths:
            n = self.lengths.pop((name, row))
            if n != len(buf) + 4:
                raise ValueError((name, row, n, len(buf) + 4))
            self.append(struct.pack("<I", len(buf)))
            self.frames.append([name, row, len(buf), gl.sf.sha(buf)])
        self.append(buf)

    def finish(self):
        if next(self.names, None) or self.lengths or self.count != self.expected:
            raise ValueError("Incomplete model")
        return {
            "sha256": self.sha.hexdigest(),
            "bytes": self.count,
            "frames": self.frames,
            "retained": self.file is not None,
        }


def forward(x, w, i):
    # Bound the MPS working set independently of the number of documents.
    for batch in x.split(4):
        y = gl.layer(batch.to("mps").unsqueeze(0), w, [w["attn_gate"]], i % 4 != 3)
        batch.copy_(y[0].cpu())
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite activations")


def score(ids, tiles):
    """Online full-vocabulary NLL, top-1 and forward KL with arm-specific logits."""
    target = ids[:, ids.shape[1] // 2 :].flatten()
    total = torch.full((2, len(target)), -torch.inf, dtype=torch.float64)
    truth = total.clone()
    top = total.clone()
    best = torch.zeros_like(top, dtype=torch.long)
    expectation = torch.zeros_like(total)
    start = 0
    for logits in tiles:
        take = (target >= start) & (target < start + logits.shape[-1])
        truth[:, take] = logits[:, take, target[take] - start].double()
        high, loc = logits.max(-1)
        best = torch.where(high > top, loc + start, best)
        top = torch.maximum(top, high.double())
        part = logits.logsumexp(-1).double()
        updated = torch.logaddexp(total, part)
        gap = (logits[0].softmax(-1) * (logits[0] - logits[1])).sum(-1).double()
        expectation[1] = (
            expectation[1] * (total[0] - updated[0]).exp() + gap * (part[0] - updated[0]).exp()
        )
        total = updated
        start += logits.shape[-1]
    nll = total - truth
    kl = expectation + total - total[0]
    if not torch.isfinite(nll).all() or not torch.isfinite(kl).all():
        raise ValueError("Invalid vocabulary scores")
    return {"nll": nll, "kl": kl, "matches": best == best[0]}


def panel(stats, start, end):
    out = {}
    for i, arm in enumerate(ARMS):
        nll = stats["nll"][i, start:end].view(-1, gl.LENGTH // 2).mean(1)
        count = int(stats["matches"][i, start:end].sum())
        out[arm] = {
            "per_chunk_nll": nll.tolist(),
            "ppl": math.exp(nll.mean().item()),
            "matches": count,
            "top1": count / (end - start),
            "kl": stats["kl"][i, start:end].mean().item(),
        }
    out["metal"]["paired"] = gl.ev.paired(out["input"], out["metal"])
    return out


def stream(index, get_range, ids, header, writer, coder, enc, gpu):
    t = time.monotonic()
    tables = index["tensors"]
    source = gl.OrderedHash(header)

    def read(name):
        info = tables[name]
        start = info["offset"]
        data = gl.fetch.read_span(index, start, start + info["bytes"], read=get_range)
        source.add(start, data)
        return data

    def encode(name, row, raw):
        width = tables[name]["shape"][0]
        return enc.encode(raw, width, pack.metadata(name), pair=paired(name, row, writer.cutoff))[0]

    def vocab(name, data):
        width, rows = tables[name]["shape"]
        stride = width // 256 * 144
        for row in range(0, rows, pack.TILE):
            raw = memoryview(data)[row * stride : (row + pack.TILE) * stride]
            frame = encode(name, row, raw)
            writer.put(name, row, frame)
            yield row, coder.read(raw, "Q4_K", (len(raw) // stride, width)), gpu.run(frame, width)

    head = read("output.weight")
    x = torch.empty((2, *ids.shape, 6656))
    changed = 0
    for row, wt, ws in vocab("token_embd.weight", read("token_embd.weight")):
        take = (ids >= row) & (ids < row + len(wt))
        idx = ids[take] - row
        if paired("token_embd.weight", row, writer.cutoff):
            changed += len(idx)
        if len(idx):
            x[0, take] = wt[idx]
            x[1, take] = ws.index_select(0, idx.to("mps")).cpu()
    del wt, ws
    print("embedded", changed, ids.numel(), round(time.monotonic() - t, 1), flush=True)
    x = gl.norm(x)
    deltas = []
    spec = list(layers(index))

    def download(i):
        (lo, hi), _ = spec[i]
        return gl.fetch.read_span(index, lo, hi, read=get_range)

    def process(i, data, workers):
        (lo, _), names = spec[i]
        source.add(lo, data)
        raws = {}
        futures = {}
        for name in names:
            info = tables[name]
            off = info["offset"] - lo
            raw = raws[name] = memoryview(data)[off : off + info["bytes"]]
            if info["type"] == "Q4_K":
                futures[name] = workers.submit(encode, name, 0, raw)
        w = {
            name.split(".")[2]: gl.tensor(coder, tables[name], raw).to("mps")
            for name, raw in raws.items()
        }
        forward(x[0], w, i)
        gate = w["attn_gate"].cpu()
        del w
        w = {}
        for name, raw in raws.items():
            info = tables[name]
            role = name.split(".")[2]
            if name in futures:
                frame = futures.pop(name).result()
                writer.put(name, 0, frame)
                w[role] = gpu.run(frame, info["shape"][0])
            else:
                writer.put(name, 0, raw)
                w[role] = gl.tensor(coder, info, raw).to("mps")
        if not torch.equal(gate.view(torch.int32), w["attn_gate"].cpu().view(torch.int32)):
            raise ValueError("Changed attention gate")
        forward(x[1], w, i)
        deltas.append(float((x[1] - x[0]).norm() / x[0].norm()))

    with ThreadPoolExecutor(1) as net, ThreadPoolExecutor(3) as cpu:
        f = net.submit(download, 0)
        for i in range(52):
            data = f.result()
            if i < 51:
                f = net.submit(download, i + 1)
            process(i, data, cpu)
            del data
            torch.mps.empty_cache()
            print(
                "layer",
                i,
                "relative_error",
                round(deltas[-1], 6),
                "bytes",
                writer.count,
                "elapsed",
                round(time.monotonic() - t, 1),
                flush=True,
            )
    norm = read("output_norm.weight")
    source.check(index)
    writer.put("output_norm.weight", 0, norm)
    h = (
        gl.norm(
            x[:, :, gl.LENGTH // 2 - 1 : -1], gl.tensor(coder, tables["output_norm.weight"], norm)
        )
        .flatten(1, 2)
        .to("mps")
    )
    x = None  # Release the CPU states before traversing the vocabulary.

    def logits():
        for row, wt, ws in vocab("output.weight", head):
            wt = wt.to("mps")
            for a, b in zip(wt.split(2048), ws.split(2048), strict=True):
                yield torch.stack(
                    [
                        gl.Glimmer.logits(torch.nn.functional.linear(v, w)).cpu()
                        for v, w in zip(h, (a, b), strict=True)
                    ]
                )
            if row % (4 * pack.TILE) == 0:
                print("vocabulary", row, round(time.monotonic() - t, 1), flush=True)

    stats = score(ids, logits())
    return stats, {
        "exact_gates": len(deltas),
        "relative_errors": deltas,
        "paired_input_tokens": changed,
        "input_tokens": ids.numel(),
        "seconds": time.monotonic() - t,
    }


def prepare(index, header, folder, scratch, scan, windows=None):
    cutoff, size = select(index, scan)
    if windows:
        record = json.loads(windows.read_bytes())
        ids = torch.tensor(record["ids"])
        docs = record["documents"]
    else:
        ids, docs = gl.tokenize(index, header, scratch, PANEL * 2)
    if (
        ids.shape != (2 * PANEL, gl.LENGTH)
        or ids.dtype != torch.long
        or ids.min() < 0
        or ids.max() >= 202048
    ):
        raise ValueError("Invalid token batch")
    for row, doc in zip(ids, docs, strict=True):
        if gl.sf.sha(row.numpy().astype("<i8").tobytes()) != doc["window"]:
            raise ValueError("Window mismatch")
    policy = {
        "version": "glimmer-metal-v1",
        "source": index["sha256"],
        "arms": ARMS,
        "panels": [PANEL, PANEL],
        "length": gl.LENGTH,
        "selection": "Largest symmetric vocabulary cutoff within decimal budget, before evaluation",
        "cutoff": cutoff,
        "end": pack.END,
        "bytes": size,
        "budget": pack.BUDGET,
        "gate_metadata": 48,
        "other_metadata": 18,
        "code": {
            p.name: gl.ev.digest(p)
            for p in (
                Path(__file__),
                Path(gl.__file__),
                Path(gm.__file__),
                Path(pack.__file__),
                gm.CPU,
                gm.GPU,
                gl.codec.LIBRARY,
                gl.fetch.TOK,
            )
        },
        "scan": gl.write(folder / "scan.json", scan),
    }
    protocol = gl.sf.reserve(gl.KEY, folder, docs, policy, split=0, calibration=0)
    protocol["source"] = "Rendered macOS manuals and Homebrew C headers"
    gl.require_reservation(
        gl.LEDGER,
        confirmation=[d[k] for d in docs for k in ("source", "window")],
        run_id=protocol["run_id"],
    )
    print("locked", cutoff, size, protocol["documents"], flush=True)
    return ids, protocol


def run(folder, scan, archive=None, output=None, windows=None):
    index = gl.hub.load(gl.KEY)
    folder.mkdir()
    if output and shutil.disk_usage(output.parent).free < pack.BUDGET + (6 << 30):
        raise OSError("Need space for model and 6 GiB reserve")
    with (
        tempfile.TemporaryDirectory(dir=folder) as tmp,
        torch.inference_mode(),
        (
            gl.glimmer_archive.reader(index, archive) if archive else nullcontext(gl.hub.read)
        ) as get_range,
    ):
        header = get_range(index, 0, index["data_offset"])
        gl.validate(header, index)
        scratch = Path(tmp)
        gl.codec.build(scratch / "ggml_ref.dylib")
        gm.build(scratch / "encoder.dylib")
        enc = gm.Encoder(scratch / "encoder.dylib")
        coder = gl.codec.Codec(scratch / "ggml_ref.dylib")
        gpu = gm.Metal()
        with destination(output) as f:
            writer = Writer(index, scan, header, f)
            ids, protocol = prepare(index, header, folder, scratch, scan, windows)
            stats, proof = stream(index, get_range, ids, header, writer, coder, enc, gpu)
            artifact = writer.finish()
            if writer.file is not None:
                f.flush()
                if gl.ev.digest(Path(f.name)) != artifact["sha256"]:
                    raise ValueError("Artifact digest mismatch")
        n = PANEL * gl.LENGTH // 2
        panels = [panel(stats, 0, n), panel(stats, n, 2 * n)]
        pooled = panel(stats, 0, 2 * n)
        passed = all(
            p["metal"]["paired"]["one_sided_upper_95_percent"] < 2
            and p["metal"]["paired"]["change_percent"] < 2
            for p in panels
        )
        result = {
            "protocol": protocol,
            "model": gl.write(folder / "model.json", artifact),
            "proof": proof,
            "panels": panels,
            "pooled": pooled,
            "passes_ppl": passed,
        }
        gl.write(folder / "scores.json", result)
        for p in panels + [pooled]:
            print(
                p["input"]["ppl"],
                p["metal"]["ppl"],
                p["metal"]["paired"],
                p["metal"]["top1"],
                p["metal"]["kl"],
            )
        print("passed", passed, artifact["bytes"], artifact["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("scan", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--windows", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run(args.folder, json.loads(args.scan.read_bytes()), args.archive, args.output, args.windows)
