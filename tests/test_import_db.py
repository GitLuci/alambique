"""Importing from another store (`ingest --from`).

What these tests pin, point by point:

- the source is opened read-only and does not change (it is an archive, not a scratch file);
- an old schema fails **up front**, with the missing column in the error text;
- the physical column order at the source does **not** matter: there is never a positional
  copy (the case of `tools` last, coming from an `ALTER TABLE`);
- the `content_hash` stored at the source is ignored and recomputed (rows the scrub rewrote
  without recomputing the hash land consistent);
- `project_path` and `raw_ref` from the other machine stay verbatim (provenance).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
from click.testing import CliRunner

from alambique.cli import main
from alambique.collectors.store_db import (
    SourceSchemaError,
    import_from_db,
    iter_interactions,
    open_readonly,
)
from alambique.core.model import Interaction
from alambique.core.store import Store

# ── fixtures ────────────────────────────────────────────────────────────────


def _interaction(text: str, *, session: str = "s-july", **kw) -> Interaction:
    return Interaction(
        session_id=session,
        source_tool=kw.pop("source_tool", "proxy"),
        messages=[
            {"role": "user", "content": text},
            {"role": "assistant", "content": [{"type": "text", "text": f"re: {text}"}]},
        ],
        **kw,
    )


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """An external store with three interactions from July."""
    path = tmp_path / "laptop" / "alambique.db"
    path.parent.mkdir(parents=True)
    with Store(path) as s:
        s.add_interaction(
            _interaction(
                "first",
                timestamp="2026-07-01T10:00:00+00:00",
                project_path="/home/user/projects/alambique",
                raw_ref="/home/user/.claude/projects/x/abc.jsonl",
                source_tool="claude_code",
                tools=[{"name": "Bash", "description": "runs commands"}],
            )
        )
        s.add_interaction(_interaction("second", timestamp="2026-07-02T10:00:00+00:00"))
        s.add_interaction(_interaction("third", timestamp="2026-07-03T10:00:00Z"))
    return path


# ── opening and validation ──────────────────────────────────────────────────


def test_source_opens_read_only_and_does_not_change(source, store):
    before = source.stat().st_size, source.read_bytes()[:64]
    conn = open_readonly(source)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM interactions")
    conn.close()

    import_from_db(store, source)

    assert (source.stat().st_size, source.read_bytes()[:64]) == before


def test_missing_source_fails_with_the_path(tmp_path, store):
    with pytest.raises(SourceSchemaError, match="not found"):
        import_from_db(store, tmp_path / "does-not-exist.db")


def test_a_file_that_is_not_sqlite_fails_up_front(tmp_path, store):
    fake = tmp_path / "this-is-not-a-db.db"
    fake.write_text("good morning")
    with pytest.raises(SourceSchemaError):
        import_from_db(store, fake)


def test_old_schema_fails_naming_the_missing_column(tmp_path, store):
    """Fails **before** writing, and says which column is missing."""
    old = tmp_path / "old.db"
    conn = sqlite3.connect(old)
    conn.execute(
        """CREATE TABLE interactions (
               id TEXT PRIMARY KEY, session_id TEXT, source_tool TEXT,
               timestamp TEXT, messages TEXT, content_hash TEXT)"""
    )
    conn.execute(
        "INSERT INTO interactions VALUES ('i1','s1','proxy','2026-07-01T00:00:00+00:00','[]','h')"
    )
    conn.commit()
    conn.close()

    with pytest.raises(SourceSchemaError) as exc:
        import_from_db(store, old)

    assert "project_path" in str(exc.value)
    assert store.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 0


def test_no_interactions_table_fails(tmp_path, store):
    empty = tmp_path / "empty.db"
    conn = sqlite3.connect(empty)
    conn.execute("CREATE TABLE other (a TEXT)")
    conn.commit()
    conn.close()

    with pytest.raises(SourceSchemaError, match="interactions"):
        import_from_db(store, empty)


# ── the import itself ───────────────────────────────────────────────────────


def test_imports_everything_and_keeps_the_fields(source, store):
    result = import_from_db(store, source)

    assert (result.rows_read, result.interactions_created, result.duplicates) == (3, 3, 0)

    row = store.conn.execute(
        "SELECT * FROM interactions WHERE timestamp = '2026-07-01T10:00:00+00:00'"
    ).fetchone()
    assert row["source_tool"] == "claude_code"
    # paths from the other machine stay verbatim: they are provenance
    assert row["project_path"] == "/home/user/projects/alambique"
    assert row["raw_ref"] == "/home/user/.claude/projects/x/abc.jsonl"
    assert json.loads(row["tools"])[0]["name"] == "Bash"
    assert json.loads(row["messages"])[0]["content"] == "first"


def test_timestamps_with_time_zones_are_copied_as_they_are(source, store):
    import_from_db(store, source)
    tss = [
        r[0] for r in store.conn.execute("SELECT timestamp FROM interactions ORDER BY timestamp")
    ]
    assert tss == [
        "2026-07-01T10:00:00+00:00",
        "2026-07-02T10:00:00+00:00",
        "2026-07-03T10:00:00Z",
    ]


def test_a_second_pass_does_not_duplicate(source, store):
    import_from_db(store, source)
    second = import_from_db(store, source)

    assert (second.rows_read, second.interactions_created, second.duplicates) == (3, 0, 3)
    assert store.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 3


def test_what_the_destination_already_has_counts_as_a_duplicate(source, store):
    """Same content, different `id`: dedup is by content, not by key."""
    store.add_interaction(_interaction("second", timestamp="2026-08-30T00:00:00+00:00"))

    result = import_from_db(store, source)

    assert (result.interactions_created, result.duplicates) == (2, 1)
    assert store.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 3


def test_the_oldest_date_moves_back(source, store):
    store.add_interaction(_interaction("from august", timestamp="2026-08-16T00:00:00+00:00"))
    before = store.conn.execute("SELECT MIN(timestamp) FROM interactions").fetchone()[0]

    import_from_db(store, source)

    after = store.conn.execute("SELECT MIN(timestamp) FROM interactions").fetchone()[0]
    assert before.startswith("2026-08")
    assert after.startswith("2026-07")


def test_reading_the_source_does_not_sort(source, store):
    """No `ORDER BY`: sorting materializes the whole table before the first row.

    There is no index on `timestamp`; with `ORDER BY`, SQLite writes the full rows
    (gigabytes of `messages`) to a temporary file before returning anything, and the walk
    is no longer streamed.
    """
    conn = open_readonly(source)
    executed: list[str] = []

    class Spy:
        def execute(self, sql, *a):
            executed.append(sql)
            return conn.execute(sql, *a)

    list(iter_interactions(Spy()))
    assert len(executed) == 1
    sql = executed[0]

    plan = " ".join(str(r[3]) for r in conn.execute("EXPLAIN QUERY PLAN " + sql)).upper()
    conn.close()
    assert "ORDER BY" not in sql.upper(), sql
    assert "TEMP B-TREE" not in plan and "SORT" not in plan, plan


def test_fts_receives_the_imported_rows(source, store):
    """They came in through the same write path, so they went into the index too."""
    import_from_db(store, source)
    hits = store.conn.execute(
        "SELECT COUNT(*) FROM interactions_fts WHERE content MATCH 'third'"
    ).fetchone()[0]
    assert hits == 1


# ── the two findings behind this module ─────────────────────────────────────


def test_physical_column_order_at_the_source_does_not_matter(tmp_path, store):
    """`tools` last at the source (it came from an `ALTER TABLE`) and 8th at the destination.

    A positional copy (`INSERT ... SELECT *`) would silently write `tools` into the wrong
    column. Since rows are read by name, the value lands in the right place.
    """
    misaligned = tmp_path / "misaligned.db"
    with Store(misaligned) as s:
        cols = [r["name"] for r in s.conn.execute("PRAGMA table_info(interactions)")]
        assert cols.index("tools") < len(cols) - 1, "the current schema has tools in the middle"
        # drop the column and recreate it at the end, as an old database's ALTER would
        s.conn.execute("ALTER TABLE interactions DROP COLUMN tools")
        s.conn.execute("ALTER TABLE interactions ADD COLUMN tools TEXT NOT NULL DEFAULT '[]'")
        s.conn.commit()
        after = [r["name"] for r in s.conn.execute("PRAGMA table_info(interactions)")]
        assert after[-1] == "tools"

        it = _interaction("with tools")
        s.add_interaction(it)
        s.conn.execute(
            "UPDATE interactions SET tools = ? WHERE id = ?",
            (json.dumps([{"name": "Read"}]), it.id),
        )
        s.conn.commit()

    import_from_db(store, misaligned)

    row = store.conn.execute("SELECT tools, model_used, status FROM interactions").fetchone()
    assert json.loads(row["tools"]) == [{"name": "Read"}]
    assert row["model_used"] is None  # did not receive its neighbour's value
    assert row["status"] == "ingested"


def test_a_stale_stored_hash_is_ignored(source, store):
    """Rows the scrub rewrote without recomputing the stored hash.

    `add_interaction` recomputes it from the content, so they land with a hash that matches
    what they actually hold, and a second pass still does not duplicate.
    """
    conn = sqlite3.connect(source)
    conn.execute(
        "UPDATE interactions SET content_hash = 'stale-hash-from-scrub', "
        "scrub_status = 'redacted' WHERE timestamp = '2026-07-02T10:00:00+00:00'"
    )
    conn.commit()
    conn.close()

    result = import_from_db(store, source)
    assert result.interactions_created == 3

    row = store.conn.execute(
        "SELECT content_hash, messages, scrub_status FROM interactions "
        "WHERE timestamp = '2026-07-02T10:00:00+00:00'"
    ).fetchone()
    assert row["content_hash"] != "stale-hash-from-scrub"
    assert row["scrub_status"] == "redacted"

    expected = hashlib.sha256(
        json.dumps(
            {
                "source_tool": "proxy",
                "session_id": "s-july",
                "messages": json.loads(row["messages"]),
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert row["content_hash"] == expected

    assert import_from_db(store, source).interactions_created == 0


# ── id collision between stores ─────────────────────────────────────────────


def test_a_repeated_id_with_other_content_skips_the_row_and_the_import_finishes(source, store):
    """Same `id`, different content: that row is skipped, the rest goes in.

    `add_interaction` dedups by `content_hash` but inserts with the source's `id`. Two
    independent stores may have collided on the `id`, and then the primary key refuses.
    It used to raise `IntegrityError` and kill the import half way; now it is counted in
    `rows_skipped` and the run finishes.
    """
    conn = sqlite3.connect(source)
    repeated = conn.execute("SELECT id FROM interactions ORDER BY timestamp LIMIT 1").fetchone()[0]
    conn.close()

    # the destination already has that id, with other content, hence another content_hash
    store.add_interaction(_interaction("completely different content", id=repeated))

    skipped: list[str] = []
    result = import_from_db(store, source, on_skip=skipped.append)

    assert result.rows_read == 3
    assert result.rows_skipped == 1
    assert result.interactions_created == 2  # the other two went in anyway
    assert len(skipped) == 1
    assert repeated in skipped[0]
    # the reason comes from the exception and names the constraint; it does not claim a cause
    assert "interactions.id" in skipped[0]

    # the row that was already there was not touched, and the destination stayed consistent
    row = store.conn.execute(
        "SELECT messages FROM interactions WHERE id = ?", (repeated,)
    ).fetchone()
    assert "completely different content" in row["messages"]
    assert store.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 3
    assert store.conn.execute("SELECT COUNT(*) FROM interactions_fts").fetchone()[0] == 3


# ── broken JSON at the source ───────────────────────────────────────────────


def test_unreadable_json_in_an_optional_field_does_not_drop_the_row(source, store):
    conn = sqlite3.connect(source)
    conn.execute("UPDATE interactions SET tags = '{not json', signals = ''")
    conn.commit()
    conn.close()

    result = import_from_db(store, source)

    assert result.interactions_created == 3
    row = store.conn.execute("SELECT tags, signals FROM interactions").fetchone()
    assert json.loads(row["tags"]) == []
    assert json.loads(row["signals"]) == {}
    # unreadable counts as a loss; empty at the source (signals = '') does not
    assert len(result.json_losses) == 3
    assert all("tags: unreadable JSON" in loss for loss in result.json_losses)


def test_json_of_the_wrong_type_is_counted_instead_of_passing_silently(source, store):
    """A JSON field of the wrong type comes in empty, but **counted**, never silenced.

    This is the more dangerous of the two defects: nothing breaks, the run looks
    successful, and the number comes out wrong without anyone noticing. `tags` holding an
    object where a list was expected is exactly that case.
    """
    conn = sqlite3.connect(source)
    conn.execute("""UPDATE interactions
                       SET tags = '{"a": 1}', artifacts = '"not a list"', signals = ''""")
    conn.commit()
    conn.close()

    result = import_from_db(store, source)

    assert result.interactions_created == 3
    assert len(result.json_losses) == 6  # 3 rows x 2 fields; empty `signals` does not count
    assert any("tags: expected list, got dict" in loss for loss in result.json_losses)
    assert any("artifacts: expected list, got str" in loss for loss in result.json_losses)
    assert all(loss.split(".")[0] for loss in result.json_losses)  # every loss names its row

    # and what was stored is the empty value, not the source's garbage
    row = store.conn.execute("SELECT tags, artifacts FROM interactions").fetchone()
    assert json.loads(row["tags"]) == []
    assert json.loads(row["artifacts"]) == []


def test_unreadable_messages_drops_the_row_but_unreadable_tags_does_not(source, store):
    """The asymmetry, pinned: only `messages` drops a row.

    `messages` is the row's substance: degrading it to `[]` would create a hollow
    interaction whose `content_hash` is the hash of nothing, and two of those would
    collapse into each other as a false duplicate. `tags` is metadata: it degrades, it is
    counted, and the row goes in.
    """
    conn = sqlite3.connect(source)
    ids = [r[0] for r in conn.execute("SELECT id FROM interactions ORDER BY timestamp")]
    conn.execute("UPDATE interactions SET messages = '{not json' WHERE id = ?", (ids[0],))
    conn.execute("UPDATE interactions SET tags = '{not json' WHERE id = ?", (ids[1],))
    conn.commit()
    conn.close()

    skipped: list[str] = []
    result = import_from_db(store, source, on_skip=skipped.append)

    assert result.rows_read == 3
    assert result.rows_skipped == 1  # only the `messages` one
    assert result.interactions_created == 2
    assert len(skipped) == 1
    assert ids[0] in skipped[0]
    assert "messages" in skipped[0]

    def exists(iid: str) -> int:
        return store.conn.execute(
            "SELECT COUNT(*) FROM interactions WHERE id = ?", (iid,)
        ).fetchone()[0]

    assert exists(ids[0]) == 0  # the `messages` one did not go in hollow
    assert exists(ids[1]) == 1  # the `tags` one went in, degraded
    assert any("tags" in loss for loss in result.json_losses)
    assert not any("messages" in loss for loss in result.json_losses)


def test_empty_messages_at_the_source_also_drops_the_row(source, store):
    """Without messages it is not a poor row, it is no row at all, wherever it comes from."""
    conn = sqlite3.connect(source)
    target = conn.execute("SELECT id FROM interactions ORDER BY timestamp").fetchone()[0]
    conn.execute("UPDATE interactions SET messages = '[]' WHERE id = ?", (target,))
    conn.commit()
    conn.close()

    result = import_from_db(store, source)

    assert result.rows_skipped == 1
    assert result.interactions_created == 2


# ── backup and CLI ──────────────────────────────────────────────────────────


def test_backup_is_a_queryable_snapshot(tmp_path, store):
    store.add_interaction(_interaction("before the backup"))
    target = tmp_path / "backups" / "snapshot.db"

    store.backup_to(target)

    assert target.exists()
    with Store(target) as copy:
        assert copy.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 1

    # writing afterwards does not touch the snapshot
    store.add_interaction(_interaction("after the backup"))
    with Store(target) as copy:
        assert copy.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 1


def test_cli_from_imports_takes_a_backup_and_reports(source, tmp_path, monkeypatch):
    home = tmp_path / "home-alambique"
    home.mkdir()
    monkeypatch.setenv("ALAMBIQUE_HOME", str(home))

    out = CliRunner().invoke(main, ["ingest", "--from", str(source)])

    assert out.exit_code == 0, out.output
    assert "3 new, 0 already known" in out.output
    assert "2026-07-01" in out.output  # the oldest date moved back to July
    backups = list(home.glob("alambique-*.backup.db"))
    assert len(backups) == 1, out.output
    with Store(home / "alambique.db") as s:
        assert s.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 3


def test_cli_from_with_an_old_schema_exits_with_an_error_and_writes_nothing(tmp_path, monkeypatch):
    home = tmp_path / "home2"
    home.mkdir()
    monkeypatch.setenv("ALAMBIQUE_HOME", str(home))
    old = tmp_path / "old.db"
    conn = sqlite3.connect(old)
    conn.execute("CREATE TABLE interactions (id TEXT PRIMARY KEY, messages TEXT)")
    conn.commit()
    conn.close()

    out = CliRunner().invoke(main, ["ingest", "--from", str(old), "--no-backup"])

    assert out.exit_code != 0
    assert "session_id" in out.output
    with Store(home / "alambique.db") as s:
        assert s.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 0


def test_cli_without_any_option_mentions_from():
    out = CliRunner().invoke(main, ["ingest"])
    assert out.exit_code != 0
    assert "--from" in out.output
