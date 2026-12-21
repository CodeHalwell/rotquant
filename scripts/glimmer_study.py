"""Stream the Muse Glimmer 1.5 text model and test attention gate compression.

Matches third_party/llama.cpp/src/models/muse-glimmer.cpp at short contexts.
All candidates share the same Q4 projections apart from attn_gate.
"""

import argparse
import ctypes as ct
import hashlib
import json
import math
import sqlite3
import struct
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rotquant.eval.holdouts import require_reservation
from scripts import glimmer_archive
from scripts import shortlist_eval as ev
from scripts import shortlist_fidelity as sf
from scripts import shortlist_gguf as hub
from scripts import shortlist_joint as joint
from scripts import shortlist_stream as study
from scripts import shortlist_stream_codec as codec
from scripts import shortlist_stream_input as fetch
from scripts import shortlist_teacher as teacher

ARMS = ("input", "q3_k", "rot3", "rot2")
DEV, PANEL, LENGTH = 16, 32, 96
KEY = "glimmer15"
LEDGER = "runs/holdouts.sqlite3"


def write(path, obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, indent=2).encode() + b"\n"
    with path.open("xb") as f:
        f.write(data)
    return sf.sha(data)


def sources(count):
    with sqlite3.connect("file:" + LEDGER + "?mode=ro", uri=True) as db:
        seen = {row[0] for row in db.execute("SELECT digest FROM seen")}
    groups = []
    for root, glob in [
        (Path("/usr/share/man/man1"), "*.1"),
        (Path("/opt/homebrew/include"), "*.h"),
    ]:
        group = []
        for f in sorted(
            root.rglob(glob),
            key=lambda p: sf.sha(("glimmer15-v1/" + str(p.relative_to(root))).encode()),
        ):
            if not f.is_file() or not 5000 < f.stat().st_size < 100000:
                continue
            raw = f.read_bytes()
            text = teacher.render(f, raw)
            key = sf.sha(raw)
            if key in seen or sf.sha(text) in seen or len(text) < 2400 or b"\0" in text:
                continue
            seen.update((key, sf.sha(text)))
            group.append((f.name, text, key))
            if len(group) == count // 2:
                break
        if len(group) != count // 2:
            raise ValueError("Not enough unused documents")
        groups.append(group)
    return [item for row in zip(*groups, strict=True) for item in row], seen


def tokenize(index, header, scratch, count):
    if sf.sha(header) != index["header_sha256"]:
        raise ValueError("Changed GGUF header")
    source, seen = sources(count)
    vocab = scratch / "tokens.gguf"
    prompt = scratch / "prompt"
    with vocab.open("xb") as f:
        f.write(header)
        f.truncate(index["bytes"])
    rows, meta = [], []
    for name, text, digest in source:
        prompt.write_bytes(text)
        values = json.loads(
            subprocess.check_output(
                [str(fetch.TOK), "-m", str(vocab), "-f", str(prompt), "--no-escape", "--ids"],
                stderr=subprocess.PIPE,
            )
        )
        start = joint.fresh_start(values, LENGTH, seen)
        row = values[start : start + LENGTH]
        if any(type(x) is not int or not 0 <= x < 202048 for x in row):
            raise ValueError("Token out of range")
        rows.append(row)
        meta.append(
            {
                "name": name,
                "source": digest,
                "window": sf.sha(np.array(row, "<i8").tobytes()),
                "start": start,
            }
        )
        if len(rows) % 16 == 0:
            print("tokenized", len(rows), flush=True)
    vocab.unlink()
    return torch.tensor(rows), meta


def prepare(index, header, folder, scratch, arms):
    ids, meta = tokenize(index, header, scratch, DEV + 2 * PANEL)
    policy = {
        "version": "glimmer-gates-v1",
        "arms": arms,
        "source": index["sha256"],
        "script": ev.digest(Path(__file__)),
        "codec": ev.digest(codec.SOURCE),
        "tokenizer": ev.digest(fetch.TOK),
        "ggml": ev.digest(codec.LIBRARY),
        "dev": DEV,
        "cal": 0,
        "panels": [PANEL] * 2,
        "length": LENGTH,
        "selection": "smallest under 2% on development, then highest top1, otherwise input",
    }
    protocol = sf.reserve(KEY, folder, meta, policy, split=DEV, calibration=0)
    protocol["source"] = "Rendered macOS manuals and Homebrew C headers"
    return ids, protocol


def validate(header, index):
    prefix = b"muse-glimmer.attention.sliding_window_pattern"
    pattern = struct.pack("<IIQ", 9, 7, 52) + bytes([1, 1, 1, 0]) * 13
    if (
        sf.sha(header) != index["header_sha256"]
        or prefix + pattern not in header
        or index["architecture"] != "muse-glimmer"
        or index["metadata"]["muse-glimmer.block_count"] != 52
    ):
        raise ValueError("Unsupported Glimmer header")


class OrderedHash:
    """Model order differs from lexical GGUF order. Hold at most eight deferred layers."""

    def __init__(self, header):
        self.cursor = len(header)
        self.hash = hashlib.sha256(header)
        self.pending = {}

    def add(self, offset, data):
        if offset < self.cursor or offset in self.pending or not data:
            raise ValueError("Duplicate or empty range")
        self.pending[offset] = data
        while self.cursor in self.pending:
            part = self.pending.pop(self.cursor)
            self.hash.update(part)
            self.cursor += len(part)
        if len(self.pending) > 8:
            raise ValueError("Unexpected tensor order")

    def check(self, index):
        if (
            self.pending
            or self.cursor != index["bytes"]
            or self.hash.hexdigest() != index["sha256"]
        ):
            raise ValueError("Incomplete or mismatched source")


def tensor(coder, info, raw):
    shape = tuple(reversed(info["shape"]))
    return coder.read(raw, info["type"], shape)


def norm(x, weight=None, eps=1e-5):
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def rope(x):
    t = torch.arange(x.size(1), dtype=torch.float32)
    angle = t[:, None] * (500000.0 ** (-torch.arange(0, x.size(-1), 2) / x.size(-1)))
    c, s = angle[:, None].cos().to(x.device), angle[:, None].sin().to(x.device)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


def attention(x, w, local):
    if x.shape[1] > 2048:
        raise ValueError("Short contexts only")

    def project(role):
        y = F.linear(x, w["attn_" + role]).unflatten(-1, (-1, 128))
        if role != "v":
            y = norm(y, w["attn_" + role + "_norm"])
            if local:
                y = rope(y)
        return y.transpose(1, 2)

    q, k, v = map(project, ("q", "k", "v"))
    y = F.scaled_dot_product_attention(
        q, k.repeat_interleave(16, 1), v.repeat_interleave(16, 1), is_causal=True
    )
    return y.transpose(1, 2).flatten(-2)


class Glimmer:
    @staticmethod
    def logits(y):
        return torch.tanh(y * (0.1961161345243454 / 20)) * 20


def q3_k(coder, w):
    rows, width = w.shape
    if width % 256 or not w.is_contiguous() or w.dtype != torch.float32 or w.device.type != "cpu":
        raise ValueError("Bad Q3_K input")
    packed = np.empty(rows * width // 256 * 110, dtype="u1")
    y = torch.empty_like(w)
    for name, a, b in (
        ("quantize_row_q3_K_ref", w.data_ptr(), packed.ctypes.data),
        ("dequantize_row_q3_K", packed.ctypes.data, y.data_ptr()),
    ):
        fn = getattr(coder.ggml, name)
        fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
        fn.restype = None
        fn(a, b, w.numel())
    return y, packed


def gates(coder, w, name, arms, proof):
    result = []
    for arm in arms:
        if arm == "input":
            result.append(w)
            continue
        if arm == "q3_k":
            y, frame = q3_k(coder, w)
        else:
            bits = int(arm[-1])
            frame = coder.transcode(w, bits, name, decode=False)[1]
            y = coder.transcode(frame, bits, name, shape=tuple(w.shape))[0]
        proof[arm][name] = [frame.nbytes, sf.sha(frame)]
        result.append(y)
    return result


def layer(x, w, gate, local):
    # Collapse arms only into the document axis. No cross-document attention.
    y = norm(x, w["attn_norm"])
    att = attention(y.flatten(0, 1), w, local).unflatten(0, x.shape[:2])
    g = torch.stack([F.linear(v, m).sigmoid() for v, m in zip(y, gate, strict=True)])
    x = x + norm(F.linear(att * g, w["attn_output"]), w["post_attention_norm"], 1e-8)
    y = norm(x, w["ffn_norm"])
    h = F.silu(F.linear(y, w["ffn_gate"])) * F.linear(y, w["ffn_up"])
    return x + norm(F.linear(h, w["ffn_down"]), w["post_ffw_norm"], 1e-8)


def size(index, arm, proof):
    if arm == "input":
        return index["bytes"]
    names = {f"blk.{i}.attn_gate.weight" for i in range(52)}
    if set(proof) != names:
        raise ValueError("Missing attention gates")
    n = index["bytes"]
    for name, (stored, _) in proof.items():
        info = index["tensors"][name]
        count = math.prod(info["shape"])
        expected = count // 256 * 110 if arm == "q3_k" else count // 128 * (2 + 16 * int(arm[-1]))
        if stored != expected or stored % index["alignment"]:
            raise ValueError("Unexpected gate size")
        n += stored - info["bytes"]
    if arm != "q3_k":
        n += len(directory(index, arm))
    return n


def directory(index, arm):
    return (
        json.dumps(
            {
                "format": "rq-glimmer-gates-v1",
                "source": index["sha256"],
                "group": 128,
                "rotation": "rq-signs-v1:GGUF-name",
                "bits": int(arm[-1]),
                "replace": [f"blk.{i}.attn_gate.weight" for i in range(52)],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        + b"\n"
    )


def stream(index, header, ids, coder, arms, proof, get_range=hub.read):
    t = time.monotonic()
    order = OrderedHash(header)
    tables = index["tensors"]

    def read(name):
        info = tables[name]
        start = info["offset"]
        data = fetch.read_span(index, start, start + info["bytes"], read=get_range)
        order.add(start, data)
        return data

    head = read("output.weight")
    emb = read("token_embd.weight")
    stride = len(emb) // 202048
    unique, inv = torch.unique(ids, return_inverse=True)
    selected = b"".join(memoryview(emb)[j * stride : (j + 1) * stride] for j in unique.tolist())
    x = (
        norm(coder.read(selected, "Q4_K", (len(unique), 6656))[inv])
        .unsqueeze(0)
        .expand(len(arms), -1, -1, -1)
    )
    del emb
    spans = {i: (lo, hi, names) for i, lo, hi, names in fetch.intervals(index) if i >= 0}

    def get(i):
        lo, hi, _ = spans[i]
        return fetch.read_span(index, lo, hi, read=get_range)

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(get, 0)
        for i in range(52):
            lo, _, names = spans[i]
            data = future.result()
            order.add(lo, data)
            if i < 51:
                future = pool.submit(get, i + 1)
            w = {}
            for name in names:
                info = tables[name]
                offset = info["offset"] - lo
                w[name.split(".")[2]] = tensor(
                    coder, info, memoryview(data)[offset : offset + info["bytes"]]
                )
            gate = gates(coder, w["attn_gate"], f"blk.{i}.attn_gate.weight", arms, proof)
            x = torch.cat([layer(part, w, gate, i % 4 != 3) for part in x.split(8, dim=1)], dim=1)
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite activations")
            del w, gate, data
            print("layer", i, round(time.monotonic() - t, 1), flush=True)
    weight = tensor(coder, tables["output_norm.weight"], read("output_norm.weight"))
    order.check(index)
    return norm(x, weight), head


def choose(dev):
    valid = [a for a in dev if dev[a]["paired"]["change_percent"] < 2]
    return min(valid, key=lambda a: (dev[a]["bytes"], -dev[a]["top1"], dev[a]["kl"]))


def run(folder, archive=None):
    index = hub.load(KEY)
    folder.mkdir()
    with glimmer_archive.reader(index, archive) if archive else nullcontext(hub.read) as get_range:
        evaluate(folder, index, get_range)


def evaluate(folder, index, get_range):
    header = get_range(index, 0, index["data_offset"])
    validate(header, index)
    arms = ARMS
    proof = {a: {} for a in arms}
    with tempfile.TemporaryDirectory(dir=folder) as temp, torch.inference_mode():
        scratch = Path(temp)
        path = scratch / "codec.dylib"
        codec.build(path)
        coder = codec.Codec(path, refit=True)
        ids, protocol = prepare(index, header, folder, scratch, arms)
        state, head = stream(index, header, ids, coder, arms, proof, get_range)
        sizes = {a: size(index, a, proof[a]) for a in arms}

        def measure(start, n, active):
            hidden = state[[arms.index(a) for a in active], start : start + n].contiguous()
            rows = study.score(
                Glimmer,
                hidden,
                ids[start : start + n],
                head,
                index["tensors"]["output.weight"],
                coder,
                active,
                True,
            )
            for a, r in rows.items():
                r["bytes"] = sizes[a]
                r["paired"] = ev.paired(rows["input"], r)
                print(
                    start,
                    a,
                    sizes[a],
                    round(r["ppl"], 4),
                    round(r["paired"]["change_percent"], 3),
                    round(r["paired"]["one_sided_upper_95_percent"], 3),
                    round(r["top1"], 5),
                    flush=True,
                )
            return rows

        dev = measure(0, DEV, arms)
        winner = choose(dev)
        lock = {
            "dev": dev,
            "winner": winner,
            "frames": proof,
            "reservation": protocol["lock_sha256"],
        }
        selection = write(folder / "selection.json", lock)
        print("locked", winner, flush=True)
        docs = json.loads((folder / "lock.json").read_bytes())["documents"]
        require_reservation(
            LEDGER,
            confirmation=[r[k] for r in docs[DEV:] for k in ("source", "window")],
            run_id=protocol["run_id"],
        )
        active = tuple(dict.fromkeys(("input", winner)))
        panels = [measure(start, PANEL, active) for start in (DEV, DEV + PANEL)]
        write(
            folder / "scores.json",
            {
                "protocol": protocol,
                "selection_sha256": selection,
                "winner": winner,
                "source_sha256": index["sha256"],
                "panels": panels,
                "retained": False,
                "passes_ppl": winner != "input"
                and all(
                    p[winner]["paired"]["one_sided_upper_95_percent"] < 2
                    and p[winner]["paired"]["change_percent"] < 2
                    for p in panels
                ),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    run(args.folder, args.archive)
