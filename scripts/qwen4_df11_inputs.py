"""Recreate the pinned Qwen4 DF11 inputs from the original 16-window records.

Only model headers and the tokenizer are fetched. Supply both --audit and
--tokenizer to run offline. The output contains private records, so keep it
outside version control.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import audit_qwen4_moe as headers
from scripts import prepare_qwen4_full as full
from scripts import prepare_qwen4_prefix as prep
from scripts.qwen4_windows import SOURCE

PINS = Path(__file__).resolve().parents[1] / "research/inputs/qwen4_source_pins.json"


def build(records, output, *, audit=None, tokenizer=None):
    """Publish verified sources.json and tokenizer.json in a fresh directory."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    docs = json.loads(Path(records).read_bytes(), object_pairs_hook=headers._unique)
    prep.validate(docs)
    pins = json.loads(PINS.read_bytes(), object_pairs_hook=headers._unique)
    if pins["revision"] != headers.REVISION:
        raise ValueError("Wrong tensor digest revision")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(audit) if audit is not None else Path(temp) / "audit"
        files, sizes = headers._sources(folder, fetch=audit is None)
        specs = full.select(headers._inventory(files, sizes)[0])
        hashes = pins["inventory_sha256"]
        if hashes.keys() != specs.keys():
            raise ValueError("Tensor digests do not cover the audited text model")
        metadata = {
            "revision": headers.REVISION,
            "audit_sha256": headers.DIGEST,
            "layers": 40,
            "config": json.loads(files["config.json"])["text_config"],
            "records": docs,
            "source_data": prep.DATA,
            "tokenizer": full.TOKENIZER,
            "inventory": {k: dict(v, sha256=hashes[k]) for k, v in specs.items()},
            "rows": pins["rows"],
        }
        stage = Path(temp) / "inputs"
        stage.mkdir(mode=0o700)
        full._publish(stage / "sources.json", metadata)
        if prep._sha((stage / "sources.json").read_bytes()) != SOURCE:
            raise ValueError("Records or tensor pins do not reproduce the original sources.json")
        tok = (
            Path(tokenizer).read_bytes()
            if tokenizer is not None
            else full._get(f"{headers.BASE}/tokenizer-compat/tokenizer.json")
        )
        if prep._sha(tok) != full.TOKENIZER:
            raise ValueError("Wrong tokenizer revision")
        (stage / "tokenizer.json").write_bytes(tok)
        stage.rename(output)
    return {"source_sha256": SOURCE, "tokenizer_sha256": full.TOKENIZER, "tensors": len(specs)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--records", type=Path, required=True, help="Original Qwen4 records JSON array"
    )
    cli.add_argument("--output", type=Path, required=True, help="Fresh private input directory")
    cli.add_argument("--audit", type=Path, help="Local pinned model header directory")
    cli.add_argument("--tokenizer", type=Path, help="Local pinned tokenizer.json")
    print(json.dumps(build(**vars(cli.parse_args())), sort_keys=True))
