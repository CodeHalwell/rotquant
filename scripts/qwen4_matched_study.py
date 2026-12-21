"""Run the matched Qwen4 study sequentially on CPU from pinned local inputs.

Start from scratch with python -m scripts.qwen4_matched_study
--cache CACHE --records RECORDS --output NEW_DIR. Earlier diagnostic streams,
the trellis probe and the trial11 comparison are independently optional.
For an already prepared experiment with a replay and ablation recipe, call
finish(root, cache, records, replay_pin, recipe_pin) once. Both entry points
return the SHA-256 of summary.json. All measurements are development only.

For the original CPU settings, set OMP_NUM_THREADS=3 before starting Python.
Keep that value identical across all processes when running individual steps.
Search requires exact CPU replay of the final layer. The --threads argument
controls native codecs and leaves PyTorch thread settings unchanged.
"""

import argparse
from pathlib import Path

from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_ablation as ablation
from scripts import qwen4_matched_check as check
from scripts import qwen4_matched_overlay as overlay
from scripts import qwen4_matched_qat as qat
from scripts import qwen4_matched_replay as replay
from scripts import qwen4_matched_search as search
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_train as tr


def _pin(path, expected):
    if path.is_symlink() or not path.is_file() or tr.sha(path) != expected:
        raise ValueError(f"Expected pinned local file {path}")


def _inputs(root, cache, records, threads, queries):
    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("Expected 1 to 64 threads")
    if type(queries) is not int or not 1 <= queries <= 8:
        raise ValueError("Expected 1 to 8 queries per arm")
    if root.is_symlink() or root.resolve().is_relative_to(cache.resolve()):
        raise ValueError("Use a separate study directory outside the source cache")
    _pin(cache / "sources.json", tr.SOURCE)
    _pin(records, mixed.stream.RECORDS)


def finish(root, cache, records, replay_pin, recipe_pin, threads=4, queries=3):
    """Pack the sampled overlay, search 48 windows, then check the frozen export on 16."""
    root, cache, records = map(Path, (root, cache, records))
    _inputs(root, cache, records, threads, queries)
    for name in ("overlay", "overlay.json", "study", "check", "summary.json"):
        path = root / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    _pin(root / "replay/replay.json", replay_pin)
    _pin(root / "ablation/recipe.json", recipe_pin)
    folder = root / "study"
    packed = overlay.pack(root, recipe_pin, root / "overlay")
    overlay_pin = packed["manifest_sha256"]
    _pin(root / "overlay/manifest.json", overlay_pin)
    receipt_pin = trace.write(root / "overlay.json", packed)
    export_pin = search.run(
        root,
        records,
        replay_pin,
        folder,
        overlay_pin=overlay_pin,
        threads=threads,
        queries=queries,
    )
    export, study = check.check_export(folder, export_pin)
    if (
        study["replay_sha256"] != replay_pin
        or study["overlay_sha256"] != overlay_pin
        or study["manifest_sha256"] != packed["base_manifest_sha256"]
        or packed["recipe_sha256"] != recipe_pin
    ):
        raise ValueError("Search and overlay inputs do not match the study")
    result_pin = check.compare(
        root, cache, records, folder, export_pin, root / "check", threads=threads
    )
    _pin(root / "check/comparison.json", result_pin)
    return trace.write(
        root / "summary.json",
        {
            "format": "qwen4-matched-study-v1",
            "source": tr.SOURCE,
            "records": mixed.stream.RECORDS,
            "split": "development",
            "threads": threads,
            "queries_per_arm": queries,
            "manifest_sha256": study["manifest_sha256"],
            "recipe_sha256": recipe_pin,
            "replay_sha256": replay_pin,
            "overlay_sha256": overlay_pin,
            "overlay_receipt_sha256": receipt_pin,
            "search_sha256": export["search_sha256"],
            "export_sha256": export_pin,
            "frozen_sha256": export["manifest_sha256"],
            "comparison_sha256": result_pin,
            "artifact_bytes": export["artifact_bytes"],
            "branch": study["branch"],
            "profile": study["profile"],
            "quality_passed": None,
            "promoted": False,
        },
    )


def run(
    cache,
    diagnostic_cache=None,
    records=None,
    probe=None,
    base=None,
    output=None,
    threads=4,
    queries=3,
):
    """Build a new direct IQ package. Trial11 is only a sampled QAT comparison."""
    if records is None or output is None:
        raise ValueError("Both records and output are required")
    cache, records, root = map(Path, (cache, records, output))
    _inputs(root, cache, records, threads, queries)
    if root.exists():
        raise FileExistsError(root)
    if any(
        root.resolve().is_relative_to(Path(p).resolve())
        for p in (diagnostic_cache, base)
        if p is not None
    ):
        raise ValueError("Choose a study directory outside the diagnostic cache and trial11")
    _pin(cache / "tokenizer.json", tr.prep.TOKENIZER)
    teacher_cache = cache if diagnostic_cache is None else Path(diagnostic_cache)
    if diagnostic_cache is not None:
        source = teacher_cache / "source"
        if not source.is_dir() or source.is_symlink():
            raise ValueError("Expected a local diagnostic source directory")
        _pin(teacher_cache / "ple72.safetensors", trace.PLE)
    if probe is not None:
        probe = Path(probe)
        _pin(probe, replay.PROBE)
    if base is not None:
        base = Path(base)
        _pin(base / "manifest.json", qat.allocation.MANIFEST)
    plan = mixed.plan(cache)
    if plan["projected_bytes"] != 11_979_997_842:
        raise ValueError("Unexpected matched IQ byte allocation")

    root.mkdir(parents=True)
    model = root / "model"
    model.mkdir()
    trace.write(root / "plan.json", plan)
    metadata = cache / "sources.json"
    traces = root / "traces"
    body = mixed.budget.compress_body(
        cache, model / "body", bits=plan["body_bits"], vocab_bits=plan["vocab_bits"], device="cpu"
    )
    trace.write(root / "body.json", body)
    table = tr.ple.compress(cache, model / "ple", mode=plan["mode"], device="cpu", workers=threads)
    trace.write(root / "ple.json", table)
    trace.capture(teacher_cache, metadata, records, trace.PLE, traces)
    mixed.build(cache, root, threads=threads)
    for layer in qat.LAYERS:
        qat.run(teacher_cache, metadata, traces, base, root / "qat", layer)
    recipe_pin = ablation.compare(cache, root, root / "ablation", threads=threads)
    replay_pin = replay.run(root, cache, records, probe, root / "replay", threads=threads)
    return finish(root, cache, records, replay_pin, recipe_pin, threads=threads, queries=queries)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name, help_text in (
        ("cache", "Full local BF16/DF11 cache with sources.json and tokenizer.json"),
        ("diagnostic-cache", "Local source/ streams and ple72.safetensors"),
        ("records", "Pinned 64-document development JSON"),
        ("probe", "Earlier trellis probe safetensors file"),
        ("base", "Old direct trial11 model directory for sampled comparison only"),
        ("output", "New study directory, which must not already exist"),
    ):
        cli.add_argument(
            "--" + name, type=Path, required=name in {"cache", "records", "output"}, help=help_text
        )
    cli.add_argument("--threads", type=int, default=4, help="Native codec threads, 1 to 64")
    cli.add_argument("--queries", type=int, default=3, help="Additional queries per arm, 1 to 8")
    print(run(**vars(cli.parse_args(argv))))


if __name__ == "__main__":
    main()
