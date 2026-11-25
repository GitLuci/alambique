import sqlite3

import pytest

from alambique.core.model import Interaction
from alambique.core.store import Store


def _interaction(text="hello", session="s1"):
    return Interaction(
        session_id=session,
        source_tool="claude_code",
        messages=[
            {"role": "user", "content": text},
            {"role": "assistant", "content": [{"type": "text", "text": f"re: {text}"}]},
        ],
    )


def test_add_is_idempotent_by_content(store):
    id1, created1 = store.add_interaction(_interaction())
    id2, created2 = store.add_interaction(_interaction())
    assert created1 and not created2
    assert id1 == id2
    assert store.stats()["total_interactions"] == 1


def test_golden_defaults_to_latest(store):
    store.add_interaction(_interaction("first"))
    id2, _ = store.add_interaction(_interaction("second"))
    assert store.tag_golden(note="good") == id2
    assert store.get(id2)["golden"] is True
    assert store.get(id2)["golden_note"] == "good"


def test_rate_validates_range(store):
    store.add_interaction(_interaction())
    with pytest.raises(ValueError):
        store.rate_interaction(6)
    iid = store.rate_interaction(4, reason="useful")
    assert store.get(iid)["rating"] == 4


def test_search_returns_snippets_not_raw(store):
    store.add_interaction(_interaction("refactor the ingestion pipeline"))
    store.add_interaction(_interaction("a completely different subject"))
    hits = store.search("ingestion")
    assert len(hits) == 1
    assert "ingestion" in hits[0]["snippet"]
    assert "messages" not in hits[0]


def test_search_golden_filter(store):
    iid, _ = store.add_interaction(_interaction("golden case"))
    store.add_interaction(_interaction("ordinary golden case, another session", "s2"))
    store.tag_golden(iid)
    hits = store.search("golden", golden=True)
    assert [h["id"] for h in hits] == [iid]


def test_ops_on_empty_store(store):
    assert store.tag_golden() is None
    assert store.rate_interaction(3) is None
    assert store.search("nothing") == []


def test_delete_interaction_removes_row_and_fts_entry(store):
    iid, _ = store.add_interaction(_interaction("delete this"))
    assert store.delete_interaction(iid) is True
    assert store.get(iid) is None
    assert store.search("delete") == []
    assert store.stats()["total_interactions"] == 0


def test_delete_interaction_missing_id_returns_false(store):
    assert store.delete_interaction("does-not-exist") is False


def test_captures_tool_definitions(store):
    it = _interaction()
    it.tools = [
        {"type": "function", "function": {"name": "Read", "description": "", "parameters": {}}}
    ]
    iid, _ = store.add_interaction(it)
    assert store.get(iid)["tools"] == it.tools


# Schema from before the `tools` column (a database created by an old version): everything
# except the new column, to exercise Store._migrate's additive migration.
_OLD_SCHEMA = """
CREATE TABLE interactions (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL, source_tool TEXT NOT NULL,
    timestamp TEXT, project_path TEXT, model_used TEXT, messages TEXT NOT NULL,
    artifacts TEXT NOT NULL DEFAULT '[]', signals TEXT NOT NULL DEFAULT '{}',
    quality_score REAL, tags TEXT NOT NULL DEFAULT '[]',
    golden INTEGER NOT NULL DEFAULT 0, golden_note TEXT, rating INTEGER,
    rating_reason TEXT, status TEXT NOT NULL DEFAULT 'ingested',
    scrub_status TEXT NOT NULL DEFAULT 'pending', content_hash TEXT NOT NULL UNIQUE,
    raw_ref TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
"""


def test_migration_adds_tools_column_to_old_db(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(_OLD_SCHEMA)
    conn.execute(
        "INSERT INTO interactions (id, session_id, source_tool, messages, content_hash, "
        "created_at, updated_at) VALUES ('old-1','s','claude_code','[]','h','t','t')"
    )
    conn.commit()
    conn.close()

    # opening it with the current Store must migrate without deleting the existing row
    with Store(path) as store:
        cols = {r["name"] for r in store.conn.execute("PRAGMA table_info(interactions)")}
        assert "tools" in cols
        assert store.get("old-1")["tools"] == []  # DEFAULT '[]' fills the old row
        # and the Store keeps working after the migration
        store.add_interaction(_interaction("after the migration"))
        assert store.stats()["total_interactions"] == 2


def test_session_filter_uses_the_session_index(store):
    """Without statistics (ANALYZE never ran), a filter by session and source_tool led the
    planner to idx_interactions_source, and source_tool='proxy' is nearly the whole table
    (8 GB on a real store): the query scanned every row and, in list_interactions, sorted the
    bucket's SELECT * in a temporary B-tree (several GB of transient disk)."""
    where, params = store._curation_filter(None, None, "proxy-x", "proxy")
    for sql in ("SELECT * FROM interactions" + where, "SELECT id FROM interactions" + where):
        plan = " | ".join(r[3] for r in store.conn.execute("EXPLAIN QUERY PLAN " + sql, params))
        assert "idx_interactions_session" in plan, plan


def test_filter_without_session_does_not_force_an_index(store):
    where, params = store._curation_filter("pending", None, None, "proxy")
    assert "INDEXED BY" not in where
    store.conn.execute("SELECT id FROM interactions" + where, params).fetchall()
