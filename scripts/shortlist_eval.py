"""Run a paired WikiText-2 development screen with the local llama-perplexity.

python -m scripts.shortlist_eval --model original.gguf --output runs/original
python -m scripts.shortlist_eval --model candidate.gguf --output runs/candidate \
    --baseline runs/original/receipt.json

The binary prints cumulative mean NLL to six decimals in output mode 1.
The chunk estimates below undo that accumulation, with no saved logits.
The comparison is against the supplied GGUF, never a fresh confirmation.
"""

import argparse
import hashlib
import json
import math
import mmap
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from scripts.shortlist_gguf import ROOT, Directory, More

BINARY = ROOT / "third_party/llama.cpp/build-rotquant/bin/llama-perplexity"
WIKI = (
    Path.home()
    / ".cache/huggingface/datasets/Salesforce___wikitext/wikitext-2-raw-v1/0.0.0"
    / "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-validation.arrow"
)
WIKI_SHA = "8e136ab7130c5fca602eb406ce2557967a974d901b53c4f2992f87b873e0fe5b"
TEST_SHA = "2b8a3efac7b468cbe6432edba5f55c21e435d93873acc6727431f08d5ed328ea"
FORMAT = "rotquant-shortlist-perplexity-v1"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tokenizer(model):
    """Hash raw typed tokenizer fields including all vocab, merge and special-token arrays."""
    fields = {}
    with model.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        reader = Directory(raw)
        try:
            if reader.number("I") != 0x46554747 or reader.number("I") != 3:
                raise ValueError("Expected little-endian GGUF v3")
            tensors, count = reader.number("Q"), reader.number("Q")
            if not tensors or not 0 < count <= 100_000:
                raise ValueError("Invalid GGUF counts")
            for _ in range(count):
                key = reader.string()
                start = reader.pos
                reader.field(reader.number("I"))
                if key.startswith("tokenizer.") or key == "general.architecture":
                    if key in fields:
                        raise ValueError("Repeated tokenizer key")
                    fields[key] = hashlib.sha256(raw[start : reader.pos]).hexdigest()
        except More as exc:
            raise ValueError("Truncated GGUF metadata") from exc
    if (
        not {"general.architecture", "tokenizer.ggml.model", "tokenizer.ggml.tokens"}
        <= fields.keys()
    ):
        raise ValueError("Missing tokenizer metadata")
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def validation(wiki, *, test=False):
    import pyarrow as pa

    if digest(wiki) != (TEST_SHA if test else WIKI_SHA):
        raise ValueError("Expected pinned WikiText-2 raw validation or test Arrow")
    with pa.ipc.open_stream(str(wiki)) as stream:
        rows = stream.read_all()["text"].to_pylist()
    # Preserve blank lines and the corpus's own line endings. -f drops a trailing LF.
    text = "".join(row or "\n" for row in rows).rstrip("\n")
    if not text.strip() or "\0" in text:
        raise ValueError("Invalid validation text")
    return text.encode()


def parse(log, chunks, context):
    """Require the requested run length, one sequence per batch and a complete final row."""
    headers = re.findall(
        r"calculating perplexity over (\d+) chunks, n_ctx=(\d+), batch_size=(\d+), n_seq=(\d+)",
        log,
    )
    expected = tuple(map(str, (chunks, context, context, 1)))
    if headers != [expected]:
        raise ValueError("Missing or mismatched chunk configuration")
    end = re.findall(r"Final estimate: PPL = (\d+\.\d+) \+/- (\d+\.\d+)", log)
    if len(end) != 1 or not math.isfinite(float(end[0][1])):
        raise ValueError("Missing or invalid final perplexity")
    section = log.split("calculating perplexity over ", 1)[1].split("Final estimate:", 1)[0]
    rows = re.findall(
        r"^[ \t]*(\d+)[ \t]+(\d+\.\d+)[ \t]+(\d+\.\d+)[ \t]+(\d+\.\d+)[ \t]*$",
        section,
        re.MULTILINE,
    )
    if [int(r[0]) for r in rows] != [i * context for i in range(chunks)]:
        raise ValueError("Missing or out-of-order chunk")
    cumulative = []
    losses = []
    total = 0.0
    for i, (_, ppl, mean, error) in enumerate(rows, start=1):
        p, nll = float(ppl), float(mean)
        # Four decimals of PPL and six of mean NLL in tools/perplexity/perplexity.cpp.
        if (
            not all(map(math.isfinite, (p, nll, float(error))))
            or p < 1
            or abs(math.log(p) - nll) > 5.1e-7 + 5.1e-5 / p
        ):
            raise ValueError("Inconsistent cumulative perplexity")
        losses.append(i * nll - total)
        total = i * nll
        cumulative.append(nll)
    if float(rows[-1][1]) != float(end[0][0]) or min(losses) < 0:
        raise ValueError("Inconsistent final perplexity or negative chunk loss")
    return {
        "targets": chunks * (context - context // 2 - 1),
        "cumulative_nll": cumulative,
        "per_chunk_nll": losses,
        "per_chunk_ppl": [math.exp(v) for v in losses],
        "nll": cumulative[-1],
        "ppl": float(end[0][0]),
    }


def paired(base, trial):
    """Resample paired differences, keeping both sides of each chunk together."""
    delta = np.subtract(trial["per_chunk_nll"], base["per_chunk_nll"])
    seed, draws = 17, 2000
    rng = np.random.default_rng(seed)
    n = len(delta)
    samples = []
    for _ in range(draws):
        samples.append(delta[rng.integers(n, size=n)].mean())
    lo, upper, hi = np.quantile(100 * np.expm1(samples), [0.025, 0.95, 0.975])
    return {
        "unit": "chunk",
        "seed": seed,
        "draws": draws,
        "change_percent": 100 * math.expm1(float(delta.mean())),
        "ci95": [float(lo), float(hi)] if n > 1 else None,
        "one_sided_upper_95_percent": float(upper) if n > 1 else None,
        "wins": int((delta < 0).sum()),
        "ties": int((delta == 0).sum()),
    }


def _baseline(path, protocol):
    receipt = json.loads(path.read_bytes())
    if any(receipt.get(k) != value for k, value in protocol.items()):
        raise ValueError("Baseline does not match tokenizer, input, runtime or evaluation protocol")
    log = path.parent / "llama.log"
    if digest(log) != receipt["log_sha256"]:
        raise ValueError("Baseline log changed")
    scores = parse(log.read_text(errors="replace"), receipt["chunks"], receipt["context"])
    if any(receipt.get(k) != value for k, value in scores.items()):
        raise ValueError("Baseline scores differ from native log")
    return receipt


def compare(receipts, references):
    """Recheck native logs before comparing several students to shared controls."""
    if not receipts or not references or set(references) - receipts.keys():
        raise ValueError("Provide named reference receipts")
    first = json.loads(next(iter(receipts.values())).read_bytes())
    keys = (
        "format",
        "split",
        "dataset",
        "arrow_sha256",
        "input_sha256",
        "binary_sha256",
        "libraries",
        "tokenizer_sha256",
        "context",
        "chunks",
    )
    protocol = {key: first[key] for key in keys}
    if protocol["format"] != FORMAT:
        raise ValueError("Unknown receipt format")
    runs = {}
    for label, path in receipts.items():
        receipt = _baseline(path, protocol)
        if digest(path.parent / "validation.txt") != protocol["input_sha256"]:
            raise ValueError("Input changed since evaluation")
        runs[label] = {
            key: receipt[key]
            for key in ("model_sha256", "model_bytes", "log_sha256", "ppl", "nll", "per_chunk_nll")
        }
        runs[label]["receipt_sha256"] = digest(path)
    return {
        **protocol,
        "targets": first["targets"],
        "runs": runs,
        "versus": {
            ref: {k: paired(runs[ref], v) for k, v in runs.items() if k != ref}
            for ref in references
        },
        "fresh": False,
        "promoted": False,
        "quality_passed": None,
    }


def run(model, output, chunks=8, context=256, baseline=None, binary=BINARY, wiki=WIKI, test=False):
    if chunks < 1 or context < 4:
        raise ValueError("Expected positive chunks and at least four context tokens")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    model, binary = model.resolve(strict=True), binary.resolve(strict=True)
    if test and wiki == WIKI:
        wiki = WIKI.with_name("wikitext-test.arrow")
    content = validation(wiki, test=True) if test else validation(wiki)
    lib_dir = binary.parent
    if lib_dir.name == "bin" and (lib_dir.parent / "lib/libllama.dylib").is_file():
        lib_dir = lib_dir.parent / "lib"
    libraries = {
        p.name: digest(p)
        for p in sorted(lib_dir.glob("lib*.dylib"))
        if not p.is_symlink()
        and p.name.startswith(
            ("libggml", "libllama.", "libllama-common.", "libllama-perplexity-impl.")
        )
    }
    protocol = {
        "format": FORMAT,
        "split": "test" if test else "development",
        "dataset": "Salesforce/wikitext:wikitext-2-raw-v1:" + ("test" if test else "validation"),
        "arrow_sha256": TEST_SHA if test else WIKI_SHA,
        "input_sha256": hashlib.sha256(content).hexdigest(),
        "binary_sha256": digest(binary),
        "libraries": libraries,
        "tokenizer_sha256": tokenizer(model),
        "context": context,
        "chunks": chunks,
    }
    previous = _baseline(baseline, protocol) if baseline is not None else None
    prior_pin = digest(baseline) if previous else None
    before = model.stat()
    model_sha = digest(model)
    output.mkdir(parents=True)
    prompt, log = output / "validation.txt", output / "llama.log"
    with prompt.open("xb") as f:
        f.write(content)
    args = [
        str(binary),
        "-m",
        str(model),
        "-f",
        str(prompt.resolve()),
        "-c",
        str(context),
        "-b",
        str(context),
        "-ub",
        str(context),
        "--chunks",
        str(chunks),
        "--no-escape",
        "--log-colors",
        "off",
        "--ppl-output-type",
        "1",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    with log.open("xb") as stream:
        subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=True, env=env)
    result = parse(log.read_text(errors="replace"), chunks, context)
    after = model.stat()
    if (before.st_ino, before.st_mtime_ns, before.st_size) != (
        after.st_ino,
        after.st_mtime_ns,
        after.st_size,
    ):
        raise ValueError("Model changed during evaluation")
    if (
        digest(prompt) != protocol["input_sha256"]
        or digest(binary) != protocol["binary_sha256"]
        or (previous and digest(baseline) != prior_pin)
    ):
        raise ValueError("Inputs changed during evaluation")
    receipt = {
        **protocol,
        **result,
        "command": args,
        "model_sha256": model_sha,
        "model_bytes": before.st_size,
        "log_sha256": digest(log),
        "baseline_sha256": prior_pin,
        "baseline_model_sha256": previous["model_sha256"] if previous else None,
        "paired": paired(previous, result) if previous else None,
        "fresh": False,
        "promoted": False,
        "quality_passed": None,
    }
    raw = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    with (output / "receipt.json").open("x") as f:
        f.write(raw)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--wiki", type=Path, default=WIKI)
    parser.add_argument("--test", action="store_true", help="Use the separate WikiText test split")
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--context", type=int, default=256)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
