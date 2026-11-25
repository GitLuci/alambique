"""Collector for an external Alambique store: another `alambique.db` file.

Use case: the store on a laptop (or a backup) has interactions this store does
not. This module opens that file **read-only** and inserts the interactions
through the *same* write path as everything else (`Store.add_interaction`),
which already dedups by `content_hash`.

Two decisions worth recording:

1. **It is not `INSERT ... SELECT`.** The set of columns can match while their
   *order* does not: in an older store the `tools` column was added by
   `ALTER TABLE` and ended up last, while in the current schema it is the 8th.
   A positional copy would silently write `tools` into the wrong column. Here
   each row is read **by name** and rebuilt as an `Interaction`.

2. **The `content_hash` stored at the source is ignored.** `add_interaction`
   recomputes it from the content. This protects against sources whose stored
   hash went stale (e.g. rows the scrub rewrote without recomputing it).

`project_path` and `raw_ref` are copied **verbatim**: they point to the source
machine and are provenance, not paths to open here.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alambique.core.model import Interaction
from alambique.core.store import Store

#: Columns a row must have to become an `Interaction`.
REQUIRED_COLUMNS: tuple[str, ...] = (
    "id",
    "session_id",
    "source_tool",
    "timestamp",
    "project_path",
    "model_used",
    "messages",
    "tools",
    "artifacts",
    "signals",
    "quality_score",
    "tags",
    "golden",
    "golden_note",
    "rating",
    "rating_reason",
    "status",
    "scrub_status",
    "raw_ref",
)

#: Fields stored as JSON, with the fallback value if they come null or unreadable.
_JSON_FIELDS: dict[str, Any] = {
    "messages": list,
    "tools": list,
    "artifacts": list,
    "signals": dict,
    "tags": list,
}


class SourceSchemaError(RuntimeError):
    """The source is unusable. Raised **before** any write."""


@dataclass
class ImportResult:
    source_path: str
    rows_read: int = 0
    interactions_created: int = 0
    rows_skipped: int = 0
    #: JSON fields that were unusable and came in empty: `"<id>.<field>: why"`.
    json_losses: list[str] = field(default_factory=list)

    @property
    def duplicates(self) -> int:
        return self.rows_read - self.interactions_created - self.rows_skipped


def open_readonly(db_path: Path) -> sqlite3.Connection:
    """Open the source in read-only mode. Not a single byte is written to it."""
    if not db_path.exists():
        raise SourceSchemaError(f"source not found: {db_path}")
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def validate_schema(conn: sqlite3.Connection) -> list[str]:
    """Check the columns up front. Fails early, listing what is missing."""
    try:
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(interactions)")]
    except sqlite3.DatabaseError as exc:  # a file that is not SQLite
        raise SourceSchemaError(f"could not read the source as SQLite: {exc}") from exc
    if not cols:
        raise SourceSchemaError("the source has no 'interactions' table.")
    missing = [c for c in REQUIRED_COLUMNS if c not in cols]
    if missing:
        raise SourceSchemaError(
            "the source has an incompatible schema; missing columns: "
            + ", ".join(missing)
            + f" (found: {', '.join(cols)})"
        )
    return cols


def _loads(
    raw: Any, fallback: Any, *, field_name: str = "", losses: list[str] | None = None
) -> Any:
    """Read a JSON field from the source; if unusable, return the empty value and **record it**.

    Silently swapping an unreadable value (or one of the wrong type) for an empty one is
    worse than crashing: the run passes, nobody notices, and the number comes out wrong.
    Hence `losses`: every swap is recorded and the final report says how many there were.

    Empty at the source (`NULL` or `""`) is not a loss: it is a field that was never filled.
    """
    if raw is None or raw == "":
        return fallback()
    empty = fallback()
    try:
        value = raw if isinstance(raw, (list, dict)) else json.loads(raw)
    except (TypeError, ValueError):
        if losses is not None:
            losses.append(f"{field_name}: unreadable JSON")
        return empty
    if not isinstance(value, type(empty)):
        if losses is not None:
            losses.append(
                f"{field_name}: expected {type(empty).__name__}, got {type(value).__name__}"
            )
        return empty
    return value


def row_to_interaction(row: sqlite3.Row, *, losses: list[str] | None = None) -> Interaction:
    """Rebuild an `Interaction` **by column name**, never by position.

    `losses`, if given, receives the JSON fields that were unusable (see `_loads`).
    """
    data = {k: _loads(row[k], v, field_name=k, losses=losses) for k, v in _JSON_FIELDS.items()}
    if not data["messages"]:
        # `messages` is the one field without which a row has nothing to teach.
        # Degrading it to `[]` like `tags` would create an empty row whose
        # `content_hash` is the hash of nothing, and two such rows from the same
        # session and tool would collapse into each other as a false duplicate.
        # The row is dropped instead and counted in `rows_skipped`.
        raise ValueError("messages empty or unreadable: the row has nothing to teach")
    return Interaction(
        id=row["id"],
        session_id=row["session_id"],
        source_tool=row["source_tool"],
        messages=data["messages"],
        timestamp=row["timestamp"],
        project_path=row["project_path"],
        model_used=row["model_used"],
        tools=data["tools"],
        artifacts=data["artifacts"],
        signals=data["signals"],
        quality_score=row["quality_score"],
        tags=data["tags"],
        golden=bool(row["golden"]),
        golden_note=row["golden_note"],
        rating=row["rating"],
        rating_reason=row["rating_reason"],
        status=row["status"],
        scrub_status=row["scrub_status"],
        raw_ref=row["raw_ref"],
    )


def iter_interactions(
    conn: sqlite3.Connection, *, losses: list[str] | None = None
) -> Iterator[tuple[Interaction | None, str]]:
    """Stream over the source; the file can be gigabytes.

    **No `ORDER BY`**, on purpose: there is no index on `timestamp`, so ordering would
    force SQLite to materialize every row (about 1 GB of `messages` on a real store)
    into a temporary file before returning the first one, the opposite of streaming.
    Insertion order does not matter: dedup is by `content_hash`, row by row.
    """
    cols = ", ".join(REQUIRED_COLUMNS)
    cursor = conn.execute(f"SELECT {cols} FROM interactions")
    for row in cursor:
        try:
            local: list[str] = []
            interaction = row_to_interaction(row, losses=local)
            if losses is not None:
                losses.extend(f"{row['id']}.{loss}" for loss in local)
            yield interaction, row["id"]
        except (KeyError, TypeError, ValueError) as exc:
            yield None, f"{row['id']}: {exc}"


def import_from_db(
    store: Store,
    db_path: Path,
    *,
    on_skip: Any = None,
) -> ImportResult:
    """Import every interaction from `db_path` into `store`.

    Idempotent: a second pass creates nothing (dedup by `content_hash` inside
    `add_interaction`).
    """
    result = ImportResult(source_path=str(db_path))
    conn = open_readonly(db_path)
    try:
        validate_schema(conn)
        for interaction, ref in iter_interactions(conn, losses=result.json_losses):
            result.rows_read += 1
            if interaction is None:
                result.rows_skipped += 1
                if on_skip:
                    on_skip(ref)
                continue
            try:
                _id, created = store.add_interaction(interaction)
            except sqlite3.IntegrityError as exc:
                # The expected case is `id`: `add_interaction` dedups by `content_hash`
                # but inserts with the source's `id`, and two independent stores may
                # have collided on it. It is not the only one: `IntegrityError` also
                # covers `content_hash UNIQUE` and the schema's `NOT NULL`s. So the
                # reason comes from the **exception**, which names the constraint,
                # instead of claiming a cause that was not measured here. Skipping and
                # counting the row beats stopping the import half way: the rest goes in
                # and the report says what was left out.
                store.conn.rollback()
                result.rows_skipped += 1
                if on_skip:
                    on_skip(f"{ref}: the destination refused the row: {exc}")
                continue
            if created:
                result.interactions_created += 1
    finally:
        conn.close()
    return result
