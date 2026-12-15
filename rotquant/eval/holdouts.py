"""Atomic, persistent document provenance for one-shot confirmation runs."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from contextvars import ContextVar
from pathlib import Path

# A Colab worker uses the controller's shared ledger for confirmation.
# No remote path is allowed to choose the controller's database.
ledger_controller = ContextVar("ledger_controller", default=None)


def _keys(values):
    if isinstance(values, (str, bytes)):
        raise TypeError("supply document fingerprints, not a single string")
    result = list(values)
    if any(not isinstance(key, str) or not key.strip() for key in result):
        raise ValueError("empty or invalid document fingerprint")
    return result


def _open(path):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path, timeout=30)


def _record(path, development, confirmation, run_id, *, skip_reused=False):
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("expected a run identity")
    if len(set(confirmation)) != len(confirmation):
        raise ValueError("duplicate confirmation document")
    if set(development).intersection(confirmation):
        raise ValueError("development and confirmation documents overlap")
    controller = ledger_controller.get()
    if controller is not None:
        return controller(development, confirmation, run_id, skip_reused)
    # A concurrent process must observe our reservation before reading any scores.
    # A failed or interrupted attempt never releases its documents.
    with closing(_open(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS seen (digest TEXT PRIMARY KEY, "
            "first_run TEXT NOT NULL, role TEXT NOT NULL)"
        )
        overlaps = {}
        for key in confirmation:
            row = db.execute("SELECT first_run FROM seen WHERE digest=?", (key,)).fetchone()
            if row:
                overlaps[key] = row[0]
        if overlaps and skip_reused:
            return overlaps  # No labels or teacher scores will be read for this batch.
        for role, keys in (("development", development), ("confirmation", confirmation)):
            db.executemany(
                "INSERT OR IGNORE INTO seen VALUES (?,?,?)", ((key, run_id, role) for key in keys)
            )
    return overlaps


def record_development(path, *, development, run_id):
    """Also cover searches which terminate without locking a candidate."""
    _record(path, _keys(development), [], run_id)


def require_reservation(path, *, confirmation, run_id):
    """Read the original ledger without creating one if a scoring host lost it."""
    keys = _keys(confirmation)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("expected a nonempty distinct reservation")
    uri = Path(path).expanduser().resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
            rows = db.execute(
                "SELECT digest FROM seen WHERE first_run=? AND role='confirmation'", (run_id,)
            )
            if {row[0] for row in rows} != set(keys):
                raise ValueError("holdout ledger does not match the frozen reservation")
    except sqlite3.Error as err:
        raise ValueError("cannot read the original holdout ledger") from err


def claim_holdout(path, *, development, confirmation, run_id, windows=None, skip_reused=False):
    """Reserve source IDs and their optional exact window aliases atomically."""
    keys = _keys(confirmation)
    if not keys:
        raise ValueError("empty confirmation set")
    aliases = keys if windows is None else _keys(windows)
    if len(aliases) != len(keys):
        raise ValueError("expected one window per document")
    groups = [{source, window} for source, window in zip(keys, aliases)]
    overlaps = _record(
        path,
        _keys(development),
        [key for group in groups for key in group],
        run_id,
        skip_reused=skip_reused,
    )
    return {
        "run_id": run_id,
        "documents": len(keys),
        "fresh": not overlaps,
        "status": "reused" if overlaps else "fresh",
        "overlap_count": sum(not group.isdisjoint(overlaps) for group in groups),
        "previous_runs": sorted(set(overlaps.values())),
        "digest": hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest(),
    }
