"""SQLite store: one file, WAL, zero configuration.

The MCP process and the CLI access the store directly; an optional HTTP front end
(`alambique serve`) may later sit on top of this same module. Every write is
idempotent by `content_hash`.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alambique import paths
from alambique.core.model import Interaction

_SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id            TEXT PRIMARY KEY,
    session_id    TEXT NOT NULL,
    source_tool   TEXT NOT NULL,
    timestamp     TEXT,
    project_path  TEXT,
    model_used    TEXT,
    messages      TEXT NOT NULL,           -- JSON
    tools         TEXT NOT NULL DEFAULT '[]',
    artifacts     TEXT NOT NULL DEFAULT '[]',
    signals       TEXT NOT NULL DEFAULT '{}',
    quality_score REAL,
    tags          TEXT NOT NULL DEFAULT '[]',
    golden        INTEGER NOT NULL DEFAULT 0,
    golden_note   TEXT,
    rating        INTEGER,
    rating_reason TEXT,
    status        TEXT NOT NULL DEFAULT 'ingested',
    scrub_status  TEXT NOT NULL DEFAULT 'pending',
    content_hash  TEXT NOT NULL UNIQUE,
    raw_ref       TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_interactions_session ON interactions(session_id);
CREATE INDEX IF NOT EXISTS idx_interactions_source  ON interactions(source_tool);

CREATE VIRTUAL TABLE IF NOT EXISTS interactions_fts USING fts5(
    interaction_id UNINDEXED,
    content
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path: Path | None = None):
        self.path = path or paths.db_path()
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        # Switching journal mode does not go through the busy handler: with another
        # active connection (e.g. the proxy writing while the CLI queries) it can fail
        # immediately. WAL is persistent in the file (whoever created the database
        # already set it), so carrying on without the PRAGMA is safe.
        with contextlib.suppress(sqlite3.OperationalError):
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(_SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Additive migrations for databases created before a column existed.

        `CREATE TABLE IF NOT EXISTS` does not alter existing tables; new columns need an
        idempotent ALTER. Only columns with a DEFAULT (never removals or renames), so
        running against a new or an old database converges to the same schema.
        """
        have = {r["name"] for r in self.conn.execute("PRAGMA table_info(interactions)")}
        if "tools" not in have:
            self.conn.execute(
                "ALTER TABLE interactions ADD COLUMN tools TEXT NOT NULL DEFAULT '[]'"
            )
            self.conn.commit()

    def backup_to(self, dest: Path) -> Path:
        """Consistent snapshot of the store at `dest`. Returns the path.

        A file copy will not do: the proxy writes live and the WAL may be ahead of the
        `.db`. SQLite's backup API takes a coherent snapshot even while another process
        is writing.
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        target = sqlite3.connect(dest)
        try:
            with target:
                self.conn.backup(target)
        finally:
            target.close()
        return dest

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ── writes ───────────────────────────────────────────────────────────

    def add_interaction(self, it: Interaction) -> tuple[str, bool]:
        """Insert an Interaction. Returns (id, created).

        Idempotent: if the content_hash already exists, returns the existing id and
        does not duplicate (re-ingesting the same session is not a new interaction).
        """
        chash = it.content_hash()
        row = self.conn.execute(
            "SELECT id FROM interactions WHERE content_hash = ?", (chash,)
        ).fetchone()
        if row:
            return row["id"], False

        now = _now()
        self.conn.execute(
            """INSERT INTO interactions
               (id, session_id, source_tool, timestamp, project_path,
                model_used, messages, tools, artifacts, signals, quality_score,
                tags, golden, golden_note, rating, rating_reason,
                status, scrub_status, content_hash, raw_ref,
                created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                it.id,
                it.session_id,
                it.source_tool,
                it.timestamp,
                it.project_path,
                it.model_used,
                json.dumps(it.messages, ensure_ascii=False),
                json.dumps(it.tools, ensure_ascii=False),
                json.dumps(it.artifacts, ensure_ascii=False),
                json.dumps(it.signals, ensure_ascii=False),
                it.quality_score,
                json.dumps(it.tags, ensure_ascii=False),
                int(it.golden),
                it.golden_note,
                it.rating,
                it.rating_reason,
                it.status,
                it.scrub_status,
                chash,
                it.raw_ref,
                now,
                now,
            ),
        )
        self.conn.execute(
            "INSERT INTO interactions_fts (interaction_id, content) VALUES (?, ?)",
            (it.id, it.searchable_text()),
        )
        self.conn.commit()
        return it.id, True

    def tag_golden(self, interaction_id: str | None = None, note: str | None = None) -> str | None:
        """Mark as golden. Without an id, marks the most recent interaction."""
        iid = interaction_id or self._latest_id()
        if iid is None:
            return None
        cur = self.conn.execute(
            "UPDATE interactions SET golden = 1, golden_note = ?, updated_at = ? WHERE id = ?",
            (note, _now(), iid),
        )
        self.conn.commit()
        return iid if cur.rowcount else None

    def rate_interaction(
        self, score: int, reason: str | None = None, interaction_id: str | None = None
    ) -> str | None:
        if not 1 <= score <= 5:
            raise ValueError("score must be between 1 and 5")
        iid = interaction_id or self._latest_id()
        if iid is None:
            return None
        cur = self.conn.execute(
            "UPDATE interactions SET rating = ?, rating_reason = ?, updated_at = ? WHERE id = ?",
            (score, reason, _now(), iid),
        )
        self.conn.commit()
        return iid if cur.rowcount else None

    def update_curation(
        self,
        interaction_id: str,
        *,
        messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        signals: dict[str, Any] | None = None,
        quality_score: float | None = None,
        status: str | None = None,
        scrub_status: str | None = None,
    ) -> None:
        """Idempotent update for one curation step.

        When the messages change (scrub), the FTS index is rebuilt for the interaction:
        search must never return pre-scrub content.
        """
        sets: list[str] = ["updated_at = ?"]
        params: list[Any] = [_now()]
        if messages is not None:
            sets.append("messages = ?")
            params.append(json.dumps(messages, ensure_ascii=False))
        if tools is not None:
            sets.append("tools = ?")
            params.append(json.dumps(tools, ensure_ascii=False))
        if signals is not None:
            sets.append("signals = ?")
            params.append(json.dumps(signals, ensure_ascii=False))
        if quality_score is not None:
            sets.append("quality_score = ?")
            params.append(quality_score)
        if status is not None:
            sets.append("status = ?")
            params.append(status)
        if scrub_status is not None:
            sets.append("scrub_status = ?")
            params.append(scrub_status)
        params.append(interaction_id)
        self.conn.execute(f"UPDATE interactions SET {', '.join(sets)} WHERE id = ?", params)
        if messages is not None:
            it = Interaction(session_id="", source_tool="", messages=messages)
            self.conn.execute(
                "UPDATE interactions_fts SET content = ? WHERE interaction_id = ?",
                (it.searchable_text(), interaction_id),
            )
        self.conn.commit()

    def replace_messages(
        self,
        interaction_id: str,
        messages: list[dict[str, Any]],
        *,
        model_used: str | None = None,
        timestamp: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Replace an interaction's messages with the more complete version.

        The basis of the proxy's prefix dedup: the final version of a conversation
        supersedes the already captured prefix. The interaction goes back to the start of
        curation (the new content has not been scrubbed yet) and the FTS index is
        rewritten. Returns False if the interaction does not exist or if the new content
        already lives in another interaction.
        """
        row = self.conn.execute(
            "SELECT session_id, source_tool FROM interactions WHERE id = ?", (interaction_id,)
        ).fetchone()
        if row is None:
            return False
        it = Interaction(
            session_id=row["session_id"], source_tool=row["source_tool"], messages=messages
        )
        chash = it.content_hash()
        clash = self.conn.execute(
            "SELECT id FROM interactions WHERE content_hash = ? AND id != ?",
            (chash, interaction_id),
        ).fetchone()
        if clash:
            return False

        sets = [
            "messages = ?",
            "content_hash = ?",
            "status = 'ingested'",
            "scrub_status = 'pending'",
            "quality_score = NULL",
            "updated_at = ?",
        ]
        params: list[Any] = [json.dumps(messages, ensure_ascii=False), chash, _now()]
        if model_used is not None:
            sets.append("model_used = ?")
            params.append(model_used)
        if timestamp is not None:
            sets.append("timestamp = ?")
            params.append(timestamp)
        if tools is not None:
            sets.append("tools = ?")
            params.append(json.dumps(tools, ensure_ascii=False))
        params.append(interaction_id)
        self.conn.execute(f"UPDATE interactions SET {', '.join(sets)} WHERE id = ?", params)
        self.conn.execute(
            "UPDATE interactions_fts SET content = ? WHERE interaction_id = ?",
            (it.searchable_text(), interaction_id),
        )
        self.conn.commit()
        return True

    def delete_interaction(self, interaction_id: str) -> bool:
        """Remove an interaction and its FTS entry. Used by the collapse of fragmented
        sessions (`proxy.collapse`) to discard snapshots superseded by a more complete
        version of the same conversation."""
        cur = self.conn.execute("DELETE FROM interactions WHERE id = ?", (interaction_id,))
        self.conn.execute(
            "DELETE FROM interactions_fts WHERE interaction_id = ?", (interaction_id,)
        )
        self.conn.commit()
        return bool(cur.rowcount)

    def _latest_id(self) -> str | None:
        row = self.conn.execute(
            "SELECT id FROM interactions ORDER BY created_at DESC, rowid DESC LIMIT 1"
        ).fetchone()
        return row["id"] if row else None

    # ── queries ──────────────────────────────────────────────────────────

    def get(self, interaction_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM interactions WHERE id = ?", (interaction_id,)
        ).fetchone()
        return self._hydrate(row) if row else None

    def search(
        self,
        query: str,
        limit: int = 10,
        source_tool: str | None = None,
        project_path: str | None = None,
        golden: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Full-text search; returns summaries (id + snippet), never raw content."""
        sql = """
            SELECT i.id, i.session_id, i.source_tool, i.timestamp,
                   i.project_path, i.golden, i.tags, i.quality_score,
                   snippet(interactions_fts, 1, '[', ']', ' … ', 24) AS snippet
            FROM interactions_fts f
            JOIN interactions i ON i.id = f.interaction_id
            WHERE interactions_fts MATCH ?
        """
        params: list[Any] = [_fts_escape(query)]
        if source_tool:
            sql += " AND i.source_tool = ?"
            params.append(source_tool)
        if project_path:
            sql += " AND i.project_path = ?"
            params.append(project_path)
        if golden is not None:
            sql += " AND i.golden = ?"
            params.append(int(golden))
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def _curation_filter(
        self,
        scrub_status: str | None,
        status: str | None,
        session_id: str | None,
        source_tool: str | None,
    ) -> tuple[str, list[Any]]:
        # INDEXED BY when filtering by session: without statistics the planner picked
        # idx_interactions_source, and source_tool='proxy' is nearly the whole table.
        sql = (" INDEXED BY idx_interactions_session" if session_id else "") + " WHERE 1=1"
        params: list[Any] = []
        if scrub_status:
            sql += " AND scrub_status = ?"
            params.append(scrub_status)
        if status:
            sql += " AND status = ?"
            params.append(status)
        if session_id:
            sql += " AND session_id = ?"
            params.append(session_id)
        if source_tool:
            sql += " AND source_tool = ?"
            params.append(source_tool)
        return sql + " ORDER BY session_id, timestamp, rowid", params

    def iter_interactions(
        self,
        scrub_status: str | None = None,
        status: str | None = None,
        session_id: str | None = None,
        source_tool: str | None = None,
        batch: int = 200,
    ) -> Iterator[dict[str, Any]]:
        """Same as `list_interactions`, without holding the whole store in memory.

        `list_interactions` hydrates everything at once: measured on a real store, one
        row costs 3.33x its raw text (183 KB -> 609 KB), which comes to **16.45 GB** for
        ~26k rows, and curation makes four passes against 7.4 GB of free RAM: collapse
        (the proxy's 86%, ~14 GB), scrub, dedup and score. CPU was never the problem:
        the whole dedup is ~3.4 h of one core.

        It first reads only the `id`s in final order (a list of strings, ~1 MB) and then
        hydrates in batches. The order is exactly the query's, and since the set is fixed
        at the start, writing to rows during iteration (which is what scrub does) neither
        skips nor repeats any.
        """
        where, params = self._curation_filter(scrub_status, status, session_id, source_tool)
        ids = [r[0] for r in self.conn.execute("SELECT id FROM interactions" + where, params)]
        for start in range(0, len(ids), batch):
            chunk = ids[start : start + batch]
            marks = ",".join("?" * len(chunk))
            rows = {
                r["id"]: r
                for r in self.conn.execute(
                    f"SELECT * FROM interactions WHERE id IN ({marks})", chunk
                )
            }
            for interaction_id in chunk:
                row = rows.get(interaction_id)
                if row is not None:  # deleted between listing and hydration
                    yield self._hydrate(row)

    def list_interactions(
        self,
        scrub_status: str | None = None,
        status: str | None = None,
        session_id: str | None = None,
        source_tool: str | None = None,
    ) -> list[dict[str, Any]]:
        """Hydrated interactions, in session + time order (for curation).

        Loads everything; for the whole store prefer `iter_interactions`.
        """
        where, params = self._curation_filter(scrub_status, status, session_id, source_tool)
        sql = "SELECT * FROM interactions" + where
        return [self._hydrate(r) for r in self.conn.execute(sql, params).fetchall()]

    _EXPORTABLE = """ FROM interactions
               WHERE scrub_status IN ('clean', 'redacted')
                 AND (golden = 1 OR quality_score >= ?)"""

    def exportable_duplicates(self, min_score: float) -> dict[str, str]:
        """`id` -> `duplicate_of` for candidates marked as near-duplicates, without hydrating
        anything: `export` only needs the reason, and they can be most of the store (27k out
        of 32k on a real one)."""
        rows = self.conn.execute(
            "SELECT id, json_extract(signals, '$.duplicate_of')"
            + self._EXPORTABLE
            + " AND json_extract(signals, '$.duplicate_of') IS NOT NULL",
            (min_score,),
        ).fetchall()
        return {r[0]: r[1] for r in rows}

    def iter_exportable(self, min_score: float, batch: int = 200) -> Iterator[dict[str, Any]]:
        """The **non-duplicate** candidates, hydrated in batches, in `exportable` order.

        `exportable` hydrates everything at once, duplicates included: on a real store that
        was ~32k rows, 5.8 GB of raw JSON and ~19 GB in memory, and an export had to be
        stopped with the machine at 0.5 GB free. The non-duplicates were ~4.9k rows, 0.6 GB.
        The `id` list is read first (and stays fixed) and rows are hydrated in batches, as in
        `iter_interactions`.
        """
        ids = [
            r[0]
            for r in self.conn.execute(
                "SELECT id"
                + self._EXPORTABLE
                + " AND json_extract(signals, '$.duplicate_of') IS NULL"
                " ORDER BY session_id, timestamp, rowid",
                (min_score,),
            )
        ]
        for start in range(0, len(ids), batch):
            chunk = ids[start : start + batch]
            marks = ",".join("?" * len(chunk))
            rows = {
                r["id"]: r
                for r in self.conn.execute(
                    f"SELECT * FROM interactions WHERE id IN ({marks})", chunk
                )
            }
            for interaction_id in chunk:
                row = rows.get(interaction_id)
                if row is not None:
                    yield self._hydrate(row)

    def exportable(self, min_score: float) -> list[dict[str, Any]]:
        """Export candidates: scrub done + (score >= cut-off or golden).

        Near-duplicates (signals.duplicate_of) are filtered by the caller, which knows the
        signals format.
        """
        rows = self.conn.execute(
            """SELECT * FROM interactions
               WHERE scrub_status IN ('clean', 'redacted')
                 AND (golden = 1 OR quality_score >= ?)
               ORDER BY session_id, timestamp, rowid""",
            (min_score,),
        ).fetchall()
        return [self._hydrate(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        def _counts(col: str) -> dict[str, int]:
            rows = self.conn.execute(
                f"SELECT {col} AS k, COUNT(*) AS n FROM interactions GROUP BY {col}"
            ).fetchall()
            return {str(r["k"]): r["n"] for r in rows}

        total = self.conn.execute("SELECT COUNT(*) AS n FROM interactions").fetchone()["n"]
        golden = self.conn.execute(
            "SELECT COUNT(*) AS n FROM interactions WHERE golden = 1"
        ).fetchone()["n"]
        sessions = self.conn.execute(
            "SELECT COUNT(DISTINCT session_id) AS n FROM interactions"
        ).fetchone()["n"]
        return {
            "total_interactions": total,
            "sessions": sessions,
            "golden": golden,
            "by_source_tool": _counts("source_tool"),
            "by_status": _counts("status"),
            "by_scrub_status": _counts("scrub_status"),
        }

    @staticmethod
    def _hydrate(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for key in ("messages", "tools", "artifacts", "signals", "tags"):
            d[key] = json.loads(d[key])
        d["golden"] = bool(d["golden"])
        return d


def _fts_escape(query: str) -> str:
    """Treat the query as literal terms (avoids FTS5 syntax errors)."""
    terms = [t.replace('"', '""') for t in query.split()]
    return " ".join(f'"{t}"' for t in terms if t)
