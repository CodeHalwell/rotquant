"""A second frozen Qwen4 development and test pair from the cached C4 prefixes.

Use "prepare --inputs ZIP --tokenizer JSON --previous HOLDOUT_ROOT
--held RECOVERY_ROOT --output NEW_ROOT". Then "teacher --cache DIR --records
NEW_ROOT --output DIR" or the same score, lock and compare commands as
scripts.qwen4_recovery_eval. The original split pins and receipts stay intact.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

from scripts import qwen4_recovery_data as original

FIRST = {"dev": 4608, "final": 6144}
RECORDS = {
    "dev": "8aa079c66b16d5e849110fd912e17ad8d32741cfbf2f4d9b635b01ae411dc718",
    "final": "d5f592a275157a8b408d6427b3b02cffd801a106ea58ad80ee7be94c0918cd71",
}


def _private(name):
    """Use a private module namespace for the legacy split-dependent globals."""
    spec = importlib.util.find_spec("scripts.qwen4_recovery_" + name)
    if spec is None or spec.loader is None:
        raise ImportError(name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _data():
    data = _private("data")
    data.FIRST = FIRST.copy()
    data.DOCUMENTS = {s: original.DOCUMENTS[s] for s in FIRST}
    data.RECORDS = RECORDS.copy()
    return data


def _history(inputs, tokenizer, previous, held):
    # Do not trigger the legacy prefix download path when local data is missing.
    for root, names in ((previous, ("holdout", "holdout15")), (held, original.SHARDS)):
        for name in names:
            path = root / name / "shard-prefix.bin"
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(path)
    state = original._history(inputs, tokenizer, previous, held)
    # Reconstruct full-length exclusions, including each earlier URL and every
    # 13-token span beyond the truncated records used for scoring.
    for split in original.DOCUMENTS:
        rows, _ = original._select(split, original._prefix(held, split), *state)
        original._validate(rows, split)
    return state


def prepare(inputs, tokenizer, previous, held, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    data = _data()
    state = _history(inputs, tokenizer, previous, held)
    _, _, history, excluded, urls = state
    reports = {}
    for split in data.DOCUMENTS:
        prior = history.copy()
        counts = len(history), len(excluded), len(urls)
        rows, rejected = data._select(split, data._prefix(held, split), *state)
        data._validate(rows, split)
        longest = data.base._shared(prior, rows)
        if longest >= data.base.SPAN:
            raise ValueError("Overlap with earlier windows")
        report = data._report(split, rows, rejected, counts, longest)
        report["previous_recovery_sha256"] = original.RECORDS
        report["method"] += " Exclusions also include the original recovery train, dev and final."
        folder = output / split
        folder.mkdir(parents=True)
        data.base.fresh._write(folder / "records.json", data.base.confirm._canonical(rows))
        reports[split] = data._freeze(folder / "provenance.json", report)
        print(split, len(rows), RECORDS[split], "longest shared span", longest, flush=True)
    return data._freeze(
        output / "seal.json",
        {
            "records_sha256": RECORDS,
            "previous_recovery_sha256": original.RECORDS,
            "provenance_sha256": reports,
            "documents": data.DOCUMENTS,
            "final_targets": data.DOCUMENTS["final"] * (data.WIDTH - 1),
            "protocol": "Select on development only. Lock one checkpoint before final scoring. "
            "Compare all paired targets against BF16 with a 2,000-draw document bootstrap, seed 17.",
        },
    )


def _runtime(action):
    teacher = _private("teacher")
    teacher.data = _data()
    if action == "teacher":
        return teacher
    engine = _private("eval")
    engine.data = teacher.data
    engine.save_scores = teacher.save_scores
    return engine


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] and sys.argv[1] in ("score", "lock", "compare"):
        _runtime(sys.argv[1]).main()
        return
    modes = cli.add_subparsers(dest="action", required=True)
    for action, names in (
        ("prepare", ("inputs", "tokenizer", "previous", "held", "output")),
        ("teacher", ("cache", "records", "output")),
    ):
        sub = modes.add_parser(action)
        for name in names:
            sub.add_argument("--" + name, type=Path, required=True)
    args = vars(cli.parse_args())
    if args.pop("action") == "prepare":
        print("seal.json", prepare(**args))
    else:
        _runtime("teacher").score(**args)


if __name__ == "__main__":
    main()
