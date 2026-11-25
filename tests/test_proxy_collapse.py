from alambique.core.model import Interaction
from alambique.proxy.collapse import collapse_proxy_sessions


def _snapshot(session: str, n_turns: int, with_cache_control: bool = False):
    """Simulate a snapshot of a growing conversation, as the proxy captured before the
    fix: each turn re-sends the whole history, and the cache breakpoint (when present)
    always sits on the last block, so it moves as the conversation grows, exactly like
    the real drift."""
    messages = []
    for i in range(n_turns):
        block = {"type": "text", "text": f"turn {i}"}
        if with_cache_control and i == n_turns - 1:
            block = {**block, "cache_control": {"type": "ephemeral"}}
        messages.append({"role": "user" if i % 2 == 0 else "assistant", "content": [block]})
    return Interaction(session_id=session, source_tool="proxy", messages=messages)


def test_collapses_fragmented_session_to_most_complete(store):
    ids = []
    for n in (2, 4, 6):
        it = _snapshot("proxy-s1", n, with_cache_control=True)
        iid, _ = store.add_interaction(it)
        ids.append(iid)

    report = collapse_proxy_sessions(store)

    assert report.sessions_scanned == 1
    assert report.groups_collapsed == 1
    assert report.rows_deleted == 2
    assert report.forked_sessions == []
    remaining = store.list_interactions(source_tool="proxy")
    assert len(remaining) == 1
    assert remaining[0]["id"] == ids[-1]  # the 6-turn one, the most complete
    assert len(remaining[0]["messages"]) == 6


def test_single_row_session_is_untouched(store):
    it = _snapshot("proxy-s1", 2)
    store.add_interaction(it)

    report = collapse_proxy_sessions(store)

    assert report.groups_collapsed == 0
    assert report.rows_deleted == 0
    assert len(store.list_interactions(source_tool="proxy")) == 1


def test_genuinely_diverging_content_is_not_merged(store):
    # same session_id (e.g. a head hash collision), different content
    a = Interaction(
        session_id="proxy-s1",
        source_tool="proxy",
        messages=[{"role": "user", "content": "question A"}],
    )
    b = Interaction(
        session_id="proxy-s1",
        source_tool="proxy",
        messages=[{"role": "user", "content": "question B, unrelated"}],
    )
    store.add_interaction(a)
    store.add_interaction(b)

    report = collapse_proxy_sessions(store)

    assert report.forked_sessions == ["proxy-s1"]
    assert report.rows_deleted == 0
    assert len(store.list_interactions(source_tool="proxy")) == 2


def test_other_source_tools_are_left_alone(store):
    it = Interaction(
        session_id="s1", source_tool="claude_code", messages=[{"role": "user", "content": "hi"}]
    )
    store.add_interaction(it)

    report = collapse_proxy_sessions(store)

    assert report.sessions_scanned == 0
    assert len(store.list_interactions(source_tool="claude_code")) == 1


def test_interleaved_sessions_each_collapse_on_their_own(store):
    """The collapse groups by iteration order, so the session boundary is what must be
    right. Here the rows arrive **interleaved**, as they do in a real store where several
    sessions write at the same time, and each session must collapse into its most
    complete row without contaminating its neighbour."""
    for n in (1, 2, 3):  # interleaved: s1 t1, s2 t1, s3 t1, s1 t2, ...
        for s in ("proxy-a", "proxy-b", "proxy-c"):
            store.add_interaction(_snapshot(s, n))

    report = collapse_proxy_sessions(store)

    assert report.sessions_scanned == 3
    assert report.forked_sessions == []
    assert report.groups_collapsed == 3  # one chain per session
    assert report.rows_deleted == 6  # the first two of each
    remaining = store.list_interactions(source_tool="proxy")
    assert len(remaining) == 3
    assert sorted(r["session_id"] for r in remaining) == ["proxy-a", "proxy-b", "proxy-c"]
    for r in remaining:  # the most complete one is left, not just any
        assert len(r["messages"]) == 3
