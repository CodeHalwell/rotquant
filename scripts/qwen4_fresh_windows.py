"""Build held-out C4 windows with all historical Qwen4 exclusions."""

import json
import re
import zlib

from scripts import qwen4_recovery_blind as blind
from scripts.optimise_qwen4_prefix import sha
from scripts.qwen4_confirm import _digest


def windows(args):
    """Rebuild the earlier blind split using full, pre-truncation spans as exclusions."""
    shard = re.fullmatch(r"c4-train\.(\d{5})-of-01024.json.gz", args.prefix.name)
    if not shard or not 517 <= int(shard[1]) < 1024:
        raise ValueError("Expected a new English C4 shard after 00516")
    if args.prefix.stat().st_size != 8 << 20 or sha(args.prefix) != args.prefix_sha256:
        raise ValueError("Wrong C4 prefix length or digest")
    state = blind._history(args.inputs, args.tokenizer, args.previous, args.held, None)
    _, train_urls, train_spans = blind._training(args.held, state[1])
    data = blind._data()
    for split in blind.DOCUMENTS:
        rows, _ = blind._select(
            split, data._prefix(args.held, split), state, train_urls, train_spans
        )
        data._validate(rows, split)
    prior = [_digest(ids[: data.WIDTH]) for ids in state[2].values()]
    # Include previously reserved prefixes in the shared-span test without
    # reclassifying confirmation documents as development data in the ledger.
    exclusions = {}
    reserved_urls = set()
    for path in getattr(args, "exclude_locks", ()):
        lock = json.loads(path.read_bytes())
        run = lock["reservation"]["run_id"]
        if (
            run in exclusions
            or run != _digest({k: v for k, v in lock.items() if k != "reservation"})
            or len(lock["records"]) != blind.DOCUMENTS["final"]
        ):
            raise ValueError("Invalid or repeated prior holdout lock")
        for i, record in enumerate(lock["records"]):
            state[2][(run, i)] = record["ids"]
        if getattr(args, "exclude_reserved_urls", False):
            reserved_urls.update(lock["history"]["document_keys"])
        exclusions[run] = sha(path)
    # Rebuild historical splits first. Apply newer exclusions only to the new shard.
    for i, ids in enumerate(getattr(args, "exclude_sequences", ())):
        state[2][("development", i)] = ids
    text = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(args.prefix.read_bytes())
    lines = text.split(b"\n")[:-1]
    if reserved_urls:
        for line in lines:
            url = json.loads(line)["url"]
            if _digest(url) in reserved_urls:
                state[4].add(url)
    rows, rejected = blind._select("final", lines, state, train_urls, train_spans, first=0)
    return rows, {
        "dataset": "allenai/c4",
        "revision": data.base.fresh.C4_REVISION,
        "shard": "en/" + args.prefix.name,
        "prefix_sha256": args.prefix_sha256,
        "previous_blind_sha256": blind.RECORDS,
        "frequency_training": blind.TRAIN,
        "rejected": rejected,
        "prior_windows": prior,
        **({"excluded_locks": exclusions} if exclusions else {}),
        "document_keys": [_digest(json.loads(lines[r["row"]])["url"]) for r in rows],
    }
