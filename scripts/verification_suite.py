"""Freeze public verification inputs and compare paired predictions."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from rotquant.eval import suite


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("list", help="Pinned datasets, splits, licences and metrics")
    corpora = [name for name, source in suite.SOURCES.items() if source.metric == "corpus"]
    corpus = sub.add_parser("corpus", help="Development and holdout files for RotQuant recipes")
    corpus.add_argument("task", choices=corpora)
    corpus.add_argument("--min-chars", type=int, default=512)
    tasks = sub.add_parser("prepare", help="Stage a task suite and reserve confirmation cases")
    tasks.add_argument("tasks", nargs="+", choices=sorted(set(suite.SOURCES) - set(corpora)))
    tasks.add_argument("--role", choices=["selection", "confirmation"], required=True)
    tasks.add_argument("--teacher-sha256")
    tasks.add_argument("--candidate-sha256")
    score = sub.add_parser("score", help="Pair complete teacher and candidate predictions")
    score.add_argument("--suite", type=Path, required=True)
    score.add_argument("--pin", required=True)
    score.add_argument("--teacher", type=Path, required=True)
    score.add_argument("--candidate", type=Path, required=True)
    for command in (tasks, corpus):
        command.add_argument("--count", type=int, required=True)
        command.add_argument("--batch", type=int, default=0)
    for command in (tasks, score):
        command.add_argument("--ledger", type=Path, required=True)
    for command in (tasks, score, corpus):
        command.add_argument("--output", type=Path, required=True)
    options = vars(parser.parse_args(argv))
    mode = options.pop("mode")
    if mode == "list":
        report = {name: asdict(source) for name, source in suite.SOURCES.items()}
    else:
        report = getattr(suite, mode)(**options)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
