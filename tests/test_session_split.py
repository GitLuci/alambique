"""No session ever crosses the train/eval boundary.

An earlier exam shared all its 21 sessions with training: the draw was by `id`, and a
session breaks into several turns and snapshots. These tests pin the **property**, not
the implementation: if someone changes the draw, the first test catches it.
"""

import json

import pytest

from alambique.core.model import Interaction
from alambique.core.store import Store
from alambique.curation.pipeline import curate
from alambique.dataset.builder import export
from alambique.dataset.held_out import (
    HeldOut,
    draw_sessions,
    freeze_sessions,
    load_sessions,
)

TOPICS = [
    "date parser",
    "session cache",
    "csv exporter",
    "tax id validator",
    "task queue",
    "http client",
    "schema migration",
    "monthly report",
    "oauth login",
    "search engine",
]


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.db") as s:
        yield s


def _populate(store, sessions=10, turns=3):
    """Each session with several distinct turns: the case that broke the draw by id."""
    by_session = {}
    for s in range(sessions):
        for t in range(turns):
            text = (
                f"session {s}, turn {t}: working on the {TOPICS[s]} step {t} "
                f"with its own detail {s * 31 + t}"
            )
            it = Interaction(
                session_id=f"sess-{s}",
                source_tool="claude_code",
                messages=[
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": f"done: {text}"},
                ],
            )
            store.add_interaction(it)
            by_session.setdefault(f"sess-{s}", []).append(it.id)
    curate(store)
    return by_session


def _sides(store, directory):
    def session_of(i):
        return store.conn.execute(
            "SELECT session_id FROM interactions WHERE id=?", (i,)
        ).fetchone()[0]

    sides = {}
    for name in ("train", "eval"):
        lines = (directory / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        sides[name] = {
            json.loads(ln)["id"]: session_of(json.loads(ln)["id"]) for ln in lines if ln.strip()
        }
    return sides


def _no_shared_session(sides):
    return not (set(sides["train"].values()) & set(sides["eval"].values()))


def test_by_default_no_session_crosses_the_boundary(store, tmp_path):
    _populate(store)
    r = export(store, out_dir=tmp_path, eval_pct=50)
    sides = _sides(store, r.directory)
    assert sides["eval"] and sides["train"], "the test needs rows on both sides"
    assert _no_shared_session(sides)


def test_a_list_frozen_by_id_removes_its_sibling_rows_from_training(store, tmp_path):
    by_session = _populate(store)
    target = by_session["sess-3"][1]
    r = export(store, out_dir=tmp_path, held_out=HeldOut({target}, "test"))
    sides = _sides(store, r.directory)
    assert set(sides["eval"]) == {target}  # the eval is still exactly the list
    assert "sess-3" not in sides["train"].values()
    assert _no_shared_session(sides)
    manifest = (r.directory / "manifest.yaml").read_text(encoding="utf-8")
    assert "excluded_same_session: 2" in manifest


def test_a_session_list_sends_all_its_rows_to_the_eval(store, tmp_path):
    by_session = _populate(store)
    r = export(store, out_dir=tmp_path, held_out_sessions={"sess-5", "sess-7"})
    sides = _sides(store, r.directory)
    assert set(sides["eval"]) == set(by_session["sess-5"] + by_session["sess-7"])
    assert _no_shared_session(sides)


def test_both_lists_together_keep_the_property(store, tmp_path):
    by_session = _populate(store)
    r = export(
        store,
        out_dir=tmp_path,
        held_out=HeldOut({by_session["sess-1"][0]}, "t"),
        held_out_sessions={"sess-8"},
    )
    assert _no_shared_session(_sides(store, r.directory))


def test_the_draw_is_deterministic_and_freezing_refuses_to_overwrite(store, tmp_path):
    _populate(store)
    a = draw_sessions(store, "2000-01-01T00:00:00", 50)
    assert a == draw_sessions(store, "2000-01-01T00:00:00", 50) and a == sorted(a)
    assert draw_sessions(store, "2999-01-01T00:00:00", 50) == []  # nothing started later
    path = tmp_path / "exam2.txt"
    freeze_sessions(a, path)
    assert load_sessions(path) == set(a)
    with pytest.raises(FileExistsError):
        freeze_sessions(a, path)  # drawing is freezing: it is not drawn again


def test_export_does_not_hydrate_duplicates(store, tmp_path, monkeypatch):
    """On a real store the export hydrated ~32k candidates (27k duplicates included) and
    went past 23 GB of memory. Only non-duplicates may be hydrated."""
    by_session = _populate(store)
    duplicates = [i for ids in by_session.values() for i in ids[1:]]
    for i in duplicates:
        store.conn.execute(
            "UPDATE interactions SET signals = json_set(signals, '$.duplicate_of', 'x') "
            "WHERE id = ?",
            (i,),
        )
    store.conn.commit()
    hydrated = []
    original = Store._hydrate
    monkeypatch.setattr(
        Store, "_hydrate", staticmethod(lambda row: hydrated.append(row["id"]) or original(row))
    )
    r = export(store, out_dir=tmp_path, eval_pct=50)
    assert set(duplicates).isdisjoint(hydrated)
    assert len(hydrated) == len(by_session)  # one non-duplicate per session
    assert r.train + r.eval == len(by_session)
    assert r.excluded_duplicates == len(duplicates)
