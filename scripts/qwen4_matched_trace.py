"""BF16 source replay for direct mixed-precision Qwen4 experiments.

Keep the final 16 development documents out of fitting and search. Only
the first six calibration documents are available to the importance fitter.
Use either a diagnostic cache with source/ and ple72.safetensors or the full
local source cache with sources.json and the original BF16 or DF11 ranges.
"""

import argparse
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save, save_file

from scripts import qwen4_source_recover as rec
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_train as tr

PLE = "7507a9ccb46ceab15023aa7d46a2dd4b313fa4124f3da0baffbbc01ecd70f337"
EXTENDED = (0, 24, 39)
HIDDEN = 2048
STREAMS = 4


def config():
    return {
        "format": "qwen4-matched-trace-v1",
        "source": tr.SOURCE,
        "records": rec.stream.RECORDS,
        "ple": PLE,
        "fit": [0, 6],
        "selection": [6, 8],
        "development": [8, 56],
        "check": [56, 72],
    }


@contextmanager
def publish(path):
    """Expose a complete file at once, without replacing a concurrent writer."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        yield tmp
        os.link(tmp, path)


def write(path, value):
    with publish(path) as tmp:
        return tr.write(tmp, value)


def store(root, key, tensors):
    path = root / (key + ".safetensors")
    with publish(path) as tmp:
        save_file({k: v.contiguous() for k, v in tensors.items()}, tmp)
        return tr.sha(tmp)


def check_routes(ids, rows, scores=None):
    if (
        ids.dtype != torch.long
        or ids.shape != (rows, 8)
        or (ids < 0).any()
        or (ids >= 256).any()
        or (ids.sort(1).values.diff(dim=1) == 0).any()
    ):
        raise ValueError("Invalid expert routes")
    if scores is not None and (
        scores.shape != ids.shape
        or scores.dtype != torch.float32
        or (scores < 0).any()
        or not torch.allclose(scores.sum(1), torch.ones(rows, dtype=torch.float32))
    ):
        raise ValueError("Invalid routing scores")


def check_hidden(hidden, docs=64):
    if (
        hidden.dtype != torch.float32
        or hidden.shape != (docs, 128, HIDDEN * STREAMS)
        or not all(torch.isfinite(v) for v in torch.aminmax(hidden))
    ):
        raise ValueError("Invalid hidden state")


def check_signals(data, rows):
    if set(data) != {"x", "ids", "scores", "y"} or any(
        v.shape != (rows, HIDDEN) or v.dtype != torch.float32 or not torch.isfinite(v).all()
        for v in (data["x"], data["y"])
    ):
        raise ValueError("Invalid teacher activations")
    check_routes(data["ids"], rows, data["scores"])


def check_trajectory(hidden, routes):
    check_hidden(hidden)
    if routes.shape != (40, 64 * 128, 8):
        raise ValueError("Invalid route trajectory")
    for layer in routes:
        check_routes(layer, 64 * 128)


def load_reference(root, pin):
    """Verify the cached BF16 development trajectory against a supplied digest."""
    path = root / "reference.safetensors"
    if path.is_symlink() or tr.sha(path) != pin:
        raise ValueError("Changed BF16 reference")
    data = load_file(path)
    if set(data) != {"hidden", "routes"}:
        raise ValueError("Invalid BF16 reference")
    check_trajectory(data["hidden"], data["routes"])
    return data


def _full_table(cache, metadata, docs, ple_pin):
    """Reproduce the diagnostic PLE file in memory, reading each shard only once."""
    ids = rec.stream._row_ids(cache, metadata, docs)
    rows = torch.empty((len(ids), tr.ple.WIDTH), dtype=torch.bfloat16)
    bias = torch.empty((tr.ple.PARTS, tr.ple.WIDTH), dtype=torch.float32)
    shards = ids // tr.ple.ROWS
    sample = torch.arange(0, tr.ple.ROWS, rec.stream.STRIDE)
    for i in range(tr.ple.PARTS):
        # The diagnostic file includes a sampled bias even for unaddressed shards.
        selected = shards == i
        addresses = torch.cat((ids[selected], sample + i * tr.ple.ROWS))
        values = tr.prep._rows(cache, metadata["inventory"], addresses, verify=True)
        rows[selected] = values[: -len(sample)]
        bias[i] = values[-len(sample) :].double().mean(0).float()
    if not torch.isfinite(rows).all() or not torch.isfinite(bias).all():
        raise ValueError("Non-finite original PLE values")
    if tr.prep._sha(save({"ids": ids, "rows": rows, "bias": bias})) != ple_pin:
        raise ValueError("Reconstructed BF16 PLE slice differs from pinned diagnostic data")
    return {"ple_row_ids": ids, "ple_row_weights": rows}


class _FullOriginals(rec.Originals):
    """Use the existing verified block reader with ranges directly under cache/."""

    def __init__(self, cache, metadata, records, ple_pin):
        path = cache / "sources.json"
        if path.is_symlink() or not path.is_file() or tr.sha(path) != tr.SOURCE:
            raise ValueError("Expected the pinned full source cache")
        self.cache = self.root = cache
        self.wait = False
        self.metadata, self.docs, self.contract = rec.stream._inputs(metadata, records)
        self.inventory = self.metadata["inventory"]
        self.config = self.metadata["config"]
        self.table = _full_table(cache, self.metadata, self.docs, ple_pin)


@torch.inference_mode()
def capture(cache, metadata, records, ple_pin, output):
    if ple_pin != PLE:
        raise ValueError("Unexpected BF16 PLE pin")
    cache, output = Path(cache), Path(output)
    if cache.is_symlink() or output.resolve().is_relative_to(cache.resolve()):
        raise ValueError("Expected a direct source directory and separate trace output")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    source = cache / "sources.json"
    reader = _FullOriginals if source.exists() or source.is_symlink() else rec.Originals
    src = reader(cache, metadata, records, ple_pin)
    tokens = torch.tensor(src.docs)
    if tokens.shape != (72, 128) or len(tokens.unique(dim=0)) != 72:
        raise ValueError("Expected the calibration and development windows")
    output.mkdir(parents=True)
    cfg = config()
    write(output / "config.json", cfg)
    start = time.monotonic()
    hidden = src.tensor(tr.prep.EMBED)[tokens].float().repeat(1, 1, src.config["hc_count"])
    routes = []
    pins = {}
    for i in range(40):
        state, mlp = src.block(i)
        layer = screen.batched.make_layer(src.config, i, state, device="cpu")
        router = mlp["gate.weight"].float()
        fixed = [mlp[k].float() for k in tr.SHARED]
        experts = screen.batched._DeviceOriginal(mlp, "cpu")
        del mlp
        parts = []
        batches = []

        def callback(
            x, router=router, fixed=fixed, experts=experts, parts=parts, batches=batches, idx=i
        ):
            ids, scores = rec.route(x, router)
            check_routes(ids, 8 * 128, scores)
            y = experts(x, ids, scores)
            if idx in EXTENDED or not batches:
                parts.append((x, ids, scores, y))
            batches.append(ids)
            return y + rec.shared(x, fixed)

        hidden = torch.cat(
            [layer(h, t, callback) for h, t in zip(hidden.split(8), tokens.split(8), strict=True)]
        )
        check_hidden(hidden, 72)
        del experts, layer, callback, state
        signals = {
            k: torch.cat(v)
            for k, v in zip(("x", "ids", "scores", "y"), zip(*parts, strict=True), strict=True)
        }
        if len(batches) != 9:
            raise ValueError("Invalid trace shape")
        routes.append(torch.cat(batches[1:]))
        check_signals(signals, (72 if i in EXTENDED else 8) * 128)
        key = f"layer{i:02d}"
        pins[key] = store(output, key, signals)
        write(output / (key + ".json"), {"index": i, "sha256": pins[key], "config": cfg})
        print("Teacher", i, round(time.monotonic() - start, 1), pins[key], flush=True)
        del parts, signals
    pins["reference"] = store(
        output, "reference", {"hidden": hidden[8:], "routes": torch.stack(routes)}
    )
    return write(output / "receipt.json", {"config": cfg, "files": pins})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "metadata", "records", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--ple-pin", required=True)
    print(capture(**vars(p.parse_args())))
