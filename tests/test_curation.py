from alambique.core.model import Interaction
from alambique.curation import dedup, score
from alambique.curation.pipeline import curate


def _interaction(user_text, assistant_text, session="s1", blocks=None):
    assistant_content = [{"type": "text", "text": assistant_text}]
    if blocks:
        assistant_content = blocks + assistant_content
    return Interaction(
        session_id=session,
        source_tool="claude_code",
        messages=[
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_content},
        ],
    )


# ── batched reads ───────────────────────────────────────────────
# Curation used to make four full `list_interactions()` passes: collapse, scrub, dedup and
# score. Measured on a real store: 609 KB per hydrated row times ~26k rows = 16.45 GB per
# pass (the collapse reads only the proxy, 86%: ~14 GB), against 7.4 GB of free RAM. These
# tests pin the properties the fix depends on: the order is the same, and writing during
# iteration skips no rows.


def _populate(store, n, session="s1"):
    made = []
    for i in range(n):
        it = _interaction(f"question {i}", f"answer {i}", session=session)
        store.add_interaction(it)
        made.append(it.id)
    return made


def test_iter_interactions_yields_the_same_sequence_as_the_list(store):
    _populate(store, 7)
    expected = [it["id"] for it in store.list_interactions()]
    for batch in (1, 2, 3, 100):  # batch smaller than, equal to and larger than the store
        assert [it["id"] for it in store.iter_interactions(batch=batch)] == expected, batch


def test_iter_interactions_skips_no_rows_when_the_filter_changes_underneath(store):
    """This is the scrub's case: it iterates over `pending` and stamps each row clean.

    With OFFSET pagination this would skip rows on every batch, because the set shrinks
    under the query. Here it is fixed at the start.
    """
    ids = set(_populate(store, 10))
    seen = []
    for it in store.iter_interactions(scrub_status="pending", batch=3):
        seen.append(it["id"])
        store.update_curation(it["id"], scrub_status="clean")
    assert set(seen) == ids and len(seen) == len(ids)
    assert list(store.iter_interactions(scrub_status="pending")) == []


def test_sketch_based_dedup_agrees_with_the_load_everything_version(store):
    _populate(store, 4)
    store.add_interaction(_interaction("question 0", "answer 0", session="s2"))
    interactions = store.list_interactions()

    entries = [e for it in interactions if (e := dedup.sketch_entry(it)) is not None]
    assert dedup.find_duplicates_from_entries(entries) == dedup.find_duplicates(interactions)


def test_curation_does_not_load_the_whole_store(store, monkeypatch):
    """The fix is about memory: if `list_interactions` comes back, this test fails."""
    _populate(store, 5)

    def forbidden(*args, **kwargs):
        raise AssertionError("curate went back to loading the whole store at once")

    monkeypatch.setattr(type(store), "list_interactions", forbidden)
    report = curate(store)
    assert report.scored == 5


# ── rescrub ──────────────────────────────────────────────────────────────


def test_rescrub_catches_secrets_missed_by_old_patterns(store):
    it = _interaction("set up the database", "used DB_PASSWORD='Fake_pass_1234!' in compose")
    store.add_interaction(it)
    # simulate a store stamped by an older scrub version that missed it
    store.update_curation(it.id, scrub_status="clean", status="scored", quality_score=0.8)

    report = curate(store)  # normal curation ignores rows already stamped
    assert "Fake_pass_1234" in str(store.get(it.id)["messages"])

    report = curate(store, rescrub=True)
    assert report.secrets_found.get("assignment") == 1
    hydrated = store.get(it.id)
    assert "Fake_pass_1234" not in str(hydrated["messages"])
    assert hydrated["scrub_status"] == "redacted"
    # search must not return the secret any more either
    assert store.search("Fake_pass_1234") == []


def test_rescrub_is_idempotent_and_keeps_redacted_status(store):
    it = _interaction("deploy", "token: ghp_" + "a" * 36)
    store.add_interaction(it)
    curate(store)
    assert store.get(it.id)["scrub_status"] == "redacted"

    report = curate(store, rescrub=True)  # nothing new to find
    assert report.redacted == 0
    assert store.get(it.id)["scrub_status"] == "redacted"  # does not regress to clean


# ── score ────────────────────────────────────────────────────────────────


def test_score_rewards_tools_and_clean_ending():
    signals = score.compute_signals(
        _interaction(
            "do X",
            "done",
            blocks=[
                {"type": "tool_use", "id": "t", "name": "Edit", "input": {}},
            ],
        ).messages
    )
    assert signals["n_tool_uses"] == 1
    assert signals["ends_with_text"] is True
    assert score.compute_score(signals) == 0.75


def test_score_penalizes_error_loop_and_correction():
    messages = [
        {"role": "user", "content": "run the tests"},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "1", "content": "boom", "is_error": True},
                {"type": "tool_result", "tool_use_id": "2", "content": "boom", "is_error": True},
                {"type": "tool_result", "tool_use_id": "3", "content": "boom", "is_error": True},
            ],
        },
    ]
    signals = score.compute_signals(messages, next_user_text="didn't work, still broken")
    assert signals["max_error_streak"] == 3
    assert signals["corrected_by_next"] is True
    assert score.compute_score(signals) < 0.2


def test_correction_patterns_also_cover_portuguese():
    # The correction detector ships with Portuguese and English patterns.
    signals = score.compute_signals(
        _interaction("a", "b").messages, next_user_text="não funcionou, continua o erro"
    )
    assert signals["corrected_by_next"] is True


def test_correction_regex_ignores_normal_prompts():
    signals = score.compute_signals(
        _interaction("a", "b").messages,
        next_user_text="now add a test for it",
    )
    assert signals["corrected_by_next"] is False


# ── dedup ────────────────────────────────────────────────────────────────

BOILERPLATE = (
    "bump the package version in pyproject and regenerate the lockfile "
    "then run the tests and confirm nothing broke please"
)


def test_sketch_similarity_behaves():
    a = dedup.sketch(BOILERPLATE)
    b = dedup.sketch(BOILERPLATE + " thanks")  # small variation
    c = dedup.sketch("explain the design of the universal proxy in detail")
    assert dedup.similarity(a, a) == 1.0
    assert dedup.similarity(a, b) >= dedup.DEFAULT_THRESHOLD
    assert dedup.similarity(a, c) < 0.1


def test_near_duplicate_prefers_more_complete_as_original(store):
    """A short fragment of a growing conversation (e.g. proxy rows the structural collapse
    could not merge) must not become the "original" just for being older: the more complete
    version is the one that should survive into the export."""
    short = _interaction(BOILERPLATE, "ok", session="s1")
    long_ = _interaction(BOILERPLATE + " thanks", "ok", session="s2")
    store.add_interaction(short)
    store.add_interaction(long_)

    dups = dedup.find_duplicates(store.list_interactions())
    assert dups == {short.id: long_.id}


def test_near_duplicates_detected_and_golden_wins(store):
    a = _interaction(BOILERPLATE, "done, version bumped and tests green ok")
    b = _interaction(
        BOILERPLATE + " thanks", "done, version bumped and tests green ok", session="s2"
    )
    c = _interaction(
        "explain the proxy design", "the proxy intercepts the protocol...", session="s3"
    )
    for it in (a, b, c):
        store.add_interaction(it)
    store.tag_golden(b.id)

    dups = dedup.find_duplicates(store.list_interactions())
    assert dups == {a.id: b.id}  # golden is the original, even though it is newer


# ── collapse (inside curate) ────────────────────────────────────────────


def test_curate_collapses_fragmented_proxy_sessions_first(store):
    short = Interaction(
        session_id="proxy-s1",
        source_tool="proxy",
        messages=[{"role": "user", "content": [{"type": "text", "text": "turn 0"}]}],
    )
    long_ = Interaction(
        session_id="proxy-s1",
        source_tool="proxy",
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "turn 0"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "turn 1"}]},
        ],
    )
    store.add_interaction(short)
    long_id, _ = store.add_interaction(long_)

    report = curate(store)

    assert report.collapsed == 1
    remaining = store.list_interactions(source_tool="proxy")
    assert [r["id"] for r in remaining] == [long_id]


# ── pipeline ─────────────────────────────────────────────────────────────


def test_curate_is_idempotent_and_stamps_states(store):
    it = _interaction("set up the deploy with AKIAIOSFODNN7EXAMPLE", "configured")
    store.add_interaction(it)

    r1 = curate(store)
    assert r1.scrubbed == 1 and r1.redacted == 1
    row = store.get(it.id)
    assert row["scrub_status"] == "redacted"
    assert row["status"] == "scored"
    assert "AKIA" not in row["messages"][0]["content"]
    assert 0 <= row["quality_score"] <= 1

    r2 = curate(store)  # re-running converges and does not re-scrub
    assert r2.scrubbed == 0
    assert store.get(it.id)["messages"] == row["messages"]


def test_scrub_covers_captured_tool_definitions(store):
    """Tools captured by the proxy go into the export, so the scrub's hard rule must
    apply to them too, not only to messages."""
    it = _interaction("use the tool", "done")
    it.tools = [
        {
            "type": "function",
            "function": {
                "name": "deploy",
                "description": "uses the token ghp_" + "b" * 36 + " by default",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    store.add_interaction(it)

    report = curate(store)
    assert report.secrets_found.get("github_token") == 1
    hydrated = store.get(it.id)
    assert "ghp_" not in str(hydrated["tools"])
    assert "<REDACTED:github_token>" in str(hydrated["tools"])
    assert hydrated["scrub_status"] == "redacted"


def test_search_never_returns_prescrub_content(store):
    it = _interaction("my key is AKIAIOSFODNN7EXAMPLE feel free to use it", "ok")
    store.add_interaction(it)
    curate(store)
    assert store.search("AKIAIOSFODNN7EXAMPLE") == []
    assert store.search("REDACTED")  # the index was rebuilt after the scrub
