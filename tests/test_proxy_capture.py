import json

from alambique.proxy.capture import capture, conversation_key


def _pair(user_turns: list[str], reply: str):
    """Build an Anthropic request/response pair with N previous turns."""
    messages = []
    for i, text in enumerate(user_turns):
        messages.append({"role": "user", "content": text})
        if i < len(user_turns) - 1:
            reply_blocks = [{"type": "text", "text": f"re: {text}"}]
            messages.append({"role": "assistant", "content": reply_blocks})
    request = {"model": "claude-sonnet-5", "system": "be brief", "messages": messages}
    response = {
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": [{"type": "text", "text": reply}],
    }
    return request, response


def test_capture_creates_proxy_interaction(store):
    request, response = _pair(["hi"], "hello!")
    result = capture(store, "anthropic", request, response, stream=False)
    assert result.outcome == "created"
    it = store.get(result.interaction_id)
    assert it["source_tool"] == "proxy"
    assert it["model_used"] == "claude-sonnet-5"
    assert it["signals"] == {"dialect": "anthropic", "stream": False}
    assert it["messages"][0]["role"] == "system"
    assert it["messages"][-1]["content"] == [{"type": "text", "text": "hello!"}]


def _tools(*names):
    return [
        {
            "name": name,
            "description": f"tool {name}",
            "input_schema": {"type": "object", "properties": {}},
        }
        for name in names
    ]


def test_capture_stores_tool_definitions(store):
    request, response = _pair(["hi"], "hello!")
    request["tools"] = _tools("read_file", "run")
    result = capture(store, "anthropic", request, response, stream=False)
    it = store.get(result.interaction_id)
    assert [t["function"]["name"] for t in it["tools"]] == ["read_file", "run"]
    # normalized to the OpenAI function format, ready for the eval suite
    assert it["tools"][0]["type"] == "function"


def test_capture_without_tools_defaults_to_empty(store):
    request, response = _pair(["hi"], "hello!")
    result = capture(store, "anthropic", request, response, stream=False)
    assert store.get(result.interaction_id)["tools"] == []


def test_replace_updates_tool_definitions(store):
    r1, resp1 = _pair(["hi"], "re: hi")
    r1["tools"] = _tools("read_file")
    first = capture(store, "anthropic", r1, resp1, stream=False)

    # the next turn of the conversation exposes a larger tool menu
    r2, resp2 = _pair(["hi", "and now?"], "now yes")
    r2["tools"] = _tools("read_file", "run")
    second = capture(store, "anthropic", r2, resp2, stream=False)

    assert second.outcome == "replaced"
    it = store.get(first.interaction_id)
    assert [t["function"]["name"] for t in it["tools"]] == ["read_file", "run"]


def test_replace_without_tools_keeps_previous_menu(store):
    r1, resp1 = _pair(["hi"], "re: hi")
    r1["tools"] = _tools("read_file", "run")
    first = capture(store, "anthropic", r1, resp1, stream=False)

    # the next request does not re-send `tools`: it must not erase the captured menu
    r2, resp2 = _pair(["hi", "and now?"], "now yes")
    capture(store, "anthropic", r2, resp2, stream=False)

    it = store.get(first.interaction_id)
    assert [t["function"]["name"] for t in it["tools"]] == ["read_file", "run"]


def test_prefix_supersedes_previous_capture(store):
    r1, resp1 = _pair(["hi"], "re: hi")
    first = capture(store, "anthropic", r1, resp1, stream=False)

    # the next request of the same session: a superset (history + a new turn)
    r2, resp2 = _pair(["hi", "and now?"], "now yes")
    second = capture(store, "anthropic", r2, resp2, stream=False)

    assert second.outcome == "replaced"
    assert second.interaction_id == first.interaction_id
    assert store.stats()["total_interactions"] == 1
    it = store.get(first.interaction_id)
    assert it["messages"][-1]["content"] == [{"type": "text", "text": "now yes"}]
    assert len(it["messages"]) == 5  # system, u1, a1, u2, a2


def test_replace_resets_curation_state(store):
    r1, resp1 = _pair(["hi"], "re: hi")
    first = capture(store, "anthropic", r1, resp1, stream=False)
    store.update_curation(
        first.interaction_id, status="scored", scrub_status="clean", quality_score=0.9
    )

    r2, resp2 = _pair(["hi", "and now?"], "now yes")
    capture(store, "anthropic", r2, resp2, stream=False)

    it = store.get(first.interaction_id)
    assert it["status"] == "ingested"
    assert it["scrub_status"] == "pending"
    assert it["quality_score"] is None


def test_exact_repeat_is_duplicate(store):
    request, response = _pair(["hi"], "hello!")
    capture(store, "anthropic", request, response, stream=False)
    again = capture(store, "anthropic", request, response, stream=False)
    assert again.outcome == "duplicate"
    assert store.stats()["total_interactions"] == 1


def test_out_of_order_prefix_is_duplicate(store):
    r2, resp2 = _pair(["hi", "and now?"], "now yes")
    superset = capture(store, "anthropic", r2, resp2, stream=False)

    # a late retry of an earlier state of the same conversation
    r1, resp1 = _pair(["hi"], "re: hi")
    late = capture(store, "anthropic", r1, resp1, stream=False)

    assert late.outcome == "duplicate"
    assert late.interaction_id == superset.interaction_id
    assert store.stats()["total_interactions"] == 1


def test_same_head_diverging_content_stays_separate(store):
    r1, resp1 = _pair(["hi"], "answer A")
    r2, resp2 = _pair(["hi"], "answer B")
    a = capture(store, "anthropic", r1, resp1, stream=False)
    b = capture(store, "anthropic", r2, resp2, stream=False)
    assert a.interaction_id != b.interaction_id
    assert store.stats()["total_interactions"] == 2


def test_conversation_key_differs_by_dialect():
    messages = [{"role": "user", "content": "hi"}]
    assert conversation_key("anthropic", messages) != conversation_key("openai", messages)


def test_prefix_ignores_cache_control_drift(store):
    """Claude Code's cache breakpoint moves every turn: a block that has cache_control in
    one capture no longer has it in the next request. That must not break prefix detection,
    otherwise every turn creates a new interaction instead of replacing the previous one (a
    real finding when inspecting captured data on 2026-07-05)."""
    r1, resp1 = _pair(["hi"], "re: hi")
    r1["messages"][0]["content"] = [
        {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    ]
    first = capture(store, "anthropic", r1, resp1, stream=False)

    r2, resp2 = _pair(["hi", "and now?"], "now yes")
    r2["messages"][0]["content"] = [{"type": "text", "text": "hi"}]
    r2["messages"][2]["content"] = [
        {"type": "text", "text": "and now?", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    ]
    second = capture(store, "anthropic", r2, resp2, stream=False)

    assert second.outcome == "replaced"
    assert second.interaction_id == first.interaction_id
    assert store.stats()["total_interactions"] == 1


def _count_hydrated(store):
    hydrated = []
    original = store._hydrate

    def count(row):
        hydrated.append(row["id"])
        return original(row)

    store._hydrate = count
    return hydrated


def _reply(text):
    return {"role": "assistant", "model": "claude-sonnet-5", "content": [_block(text)]}


def _block(text):
    return {"type": "text", "text": text}


def test_a_full_bucket_hydrates_one_row_at_a_time(store):
    """Claude Code sessions share the head and land in the same bucket (up to 435
    interactions and ~2 GB on a real store). Continuing the latest conversation must not
    hydrate the whole bucket: only the row that matches."""
    for i in range(6):
        # the same head, diverging content: 6 interactions in the bucket
        r, resp = _pair(["hi"], f"answer {i}")
        capture(store, "anthropic", r, resp, stream=False)
    assert store.stats()["total_interactions"] == 6

    hydrated = _count_hydrated(store)
    request, _ = _pair(["hi"], "answer 5")
    request["messages"].append({"role": "assistant", "content": [_block("answer 5")]})
    request["messages"].append({"role": "user", "content": "and now?"})
    result = capture(store, "anthropic", request, _reply("now yes"), stream=False)

    assert result.outcome == "replaced"
    # the most recent one matched first; the other 5 were never loaded
    assert len(hydrated) == 1
    assert store.stats()["total_interactions"] == 6


def test_a_new_conversation_in_a_full_bucket_hydrates_none(store):
    """The worst case: a NEW conversation on the shared head matches none of the rows and
    used to hydrate the whole bucket, row by row (~2 GB read into Python on every first
    request of a session). The pre-filter compares only the first message after the head,
    inside SQLite, and does not hydrate the rows that diverge there."""
    for i in range(6):
        r, resp = _pair(["hi"], f"answer {i}")
        capture(store, "anthropic", r, resp, stream=False)
    hydrated = _count_hydrated(store)
    request, response = _pair(["hi"], "an answer none of them has")
    result = capture(store, "anthropic", request, response, stream=False)
    assert result.outcome == "created"
    assert hydrated == []


def test_canonicalizes_only_where_messages_differ(store, monkeypatch):
    """Canonicalization (json.dumps with sort_keys, without cache_control) is the bulk of the
    cost of comparing a long conversation (measured: ~0.9 s for 1,170 messages). Messages that
    are equal as they are, are not canonicalized; new ones are canonicalized at most once each.
    Here: 6 candidates that pass the pre-filter and diverge on the second turn. Per candidate,
    1 canonicalization in the pre-filter and 1 on the differing message; for the new ones, the
    pre-filter's and the differing one: 6 * 2 + 2 = 14 (it used to be 34)."""
    import alambique.proxy.capture as capture_mod

    for i in range(6):  # the same first answer (passes the pre-filter); diverge on turn 2
        r, resp = _pair(["hi", f"question {i}"], "end")
        capture(store, "anthropic", r, resp, stream=False)
    calls = []
    original = capture_mod._canon

    def spy(m):
        calls.append(m)
        return original(m)

    monkeypatch.setattr(capture_mod, "_canon", spy)
    request, response = _pair(["hi", "another question"], "end")
    assert capture(store, "anthropic", request, response, stream=False).outcome == "created"
    assert len(calls) <= 14


def test_two_matching_candidates_replace_the_longest(store):
    """With two prefixes of the new conversation in the bucket (old fragments, e.g. from
    cache_control drift), the longest one is replaced, here also the most recent. The case
    where both criteria disagree is in the next test (the longest is the oldest)."""
    from alambique.core.model import Interaction

    r, resp = _pair(["hi"], "r1")
    old = capture(store, "anthropic", r, resp, stream=False)
    base = store.get(old.interaction_id)
    more = base["messages"] + [
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": [_block("r2")]},
    ]
    recent, created = store.add_interaction(
        Interaction(session_id=base["session_id"], source_tool="proxy", messages=more)
    )
    assert created

    request, response = _pair(["hi", "u2", "u3"], "r3")
    # the intermediate answers equal to the stored ones
    request["messages"][1]["content"] = [_block("r1")]
    request["messages"][3]["content"] = [_block("r2")]
    result = capture(store, "anthropic", request, response, stream=False)
    assert result.outcome == "replaced"
    assert result.interaction_id == recent
    assert len(store.get(old.interaction_id)["messages"]) == 3  # the old one stays as it was


def test_candidates_use_the_session_index(store):
    """Without statistics (ANALYZE never ran), SQLite picked idx_interactions_source
    (source_tool='proxy' is nearly the whole table) and every request scanned all proxy rows
    and sorted them in a temporary B-tree. On a real 8 GB store that is most of the cost."""
    import alambique.proxy.capture as capture_mod

    plan = " | ".join(
        r[3]
        for r in store.conn.execute(
            "EXPLAIN QUERY PLAN " + capture_mod._SQL_CANDIDATES, ("proxy-x",)
        )
    )
    assert "idx_interactions_session" in plan


def test_two_prefixes_extend_the_longest_even_if_it_is_the_oldest(store):
    """With two prefixes in the bucket, if the most recently updated one is the SHORTER one
    (e.g. a resumed session that re-captured from an earlier turn), extending it would leave
    the long one duplicated. The longest is extended; the short one stays as it was (a smaller
    fragment)."""
    from alambique.core.model import Interaction

    r, resp = _pair(["hi", "u2"], "r2")
    long_ = capture(store, "anthropic", r, resp, stream=False)
    base = store.get(long_.interaction_id)
    short, created = store.add_interaction(
        Interaction(
            session_id=base["session_id"], source_tool="proxy", messages=base["messages"][:3]
        )
    )
    assert created  # more recent and shorter

    request, response = _pair(["hi", "u2", "u3"], "r3")
    request["messages"][3]["content"] = [_block("r2")]  # the answer to u2 equal to the stored one
    result = capture(store, "anthropic", request, response, stream=False)
    assert result.outcome == "replaced"
    assert result.interaction_id == long_.interaction_id
    assert len(store.get(short)["messages"]) == 3


def test_the_common_case_does_not_read_rows_below_the_floor(store):
    """The common case (continuing a conversation) must not read the whole bucket's JSON: an
    earlier version ran the pre-filter's json_extract on EVERY row on every request (~2 GB on
    the largest bucket). Here a small row that is unreadable as JSON sits below the byte floor:
    if it were read, json_extract would fail ("malformed JSON")."""
    r, resp = _pair(["hi"], "a long answer " * 20)
    current = capture(store, "anthropic", r, resp, stream=False)
    key = store.get(current.interaction_id)["session_id"]
    store.conn.execute(
        "INSERT INTO interactions (id, session_id, source_tool, messages, content_hash,"
        " created_at, updated_at) VALUES ('unreadable', ?, 'proxy', '[', 'h-unreadable', 'x', 'x')",
        (key,),
    )
    store.conn.commit()

    request, _ = _pair(["hi"], "a long answer " * 20)
    request["messages"].append({"role": "assistant", "content": [_block("a long answer " * 20)]})
    request["messages"].append({"role": "user", "content": "and now?"})
    result = capture(store, "anthropic", request, _reply("now yes"), stream=False)
    assert result.outcome == "replaced"
    assert result.interaction_id == current.interaction_id


def test_the_longest_wins_even_with_fewer_bytes_than_a_prefix_full_of_cache_control(store):
    """The cheap ordering is by bytes, and cache_control counts bytes: a short prefix full of
    cache_control can have more bytes than a longer prefix. The floor (the best one's bytes
    WITHOUT cache_control) guarantees the longest one is still seen."""
    from alambique.core.model import Interaction

    r, resp = _pair(["hi"], "r1")
    short = capture(store, "anthropic", r, resp, stream=False)
    base = store.get(short.interaction_id)
    padded = [dict(m) for m in base["messages"]]
    padded[2] = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "r1", "cache_control": {"type": "ephemeral", "pad": "x" * 400}}
        ],
    }
    store.conn.execute(
        "UPDATE interactions SET messages = ? WHERE id = ?",
        (json.dumps(padded, ensure_ascii=False), short.interaction_id),
    )
    store.conn.commit()
    long_msgs = [*base["messages"], {"role": "user", "content": "u"}]
    long_, _ = store.add_interaction(
        Interaction(session_id=base["session_id"], source_tool="proxy", messages=long_msgs)
    )
    from alambique.proxy.capture import _size_expr

    size_of = dict(store.conn.execute(f"SELECT id, {_size_expr()} FROM interactions"))
    assert size_of[short.interaction_id] > size_of[long_]  # the cheap order sees the short first

    request, response = _pair(["hi", "u"], "r2")
    request["messages"][1]["content"] = [_block("r1")]
    result = capture(store, "anthropic", request, response, stream=False)
    assert result.outcome == "replaced"
    assert result.interaction_id == long_


def test_candidates_work_on_sqlite_without_octet_length(store):
    """octet_length() exists only from SQLite 3.43; CI runners and older Pythons ship less.
    Below that version the query measures the size with length(CAST(... AS BLOB)) (bytes)."""
    import alambique.proxy.capture as capture_mod

    old = capture_mod._sql_candidates((3, 40, 1))
    assert "octet_length" not in old
    new = capture_mod._sql_candidates((3, 43, 0))
    assert "octet_length" in new

    request, response = _pair(["hi", "u"], "r1")
    result = capture(store, "anthropic", request, response, stream=False)
    session = store.conn.execute(
        "SELECT session_id FROM interactions WHERE id = ?", (result.interaction_id,)
    ).fetchone()[0]
    rows_old = store.conn.execute(old, (session,)).fetchall()
    assert [r[0] for r in rows_old] == [result.interaction_id]
    assert rows_old[0][1] == len(
        store.conn.execute(
            "SELECT messages FROM interactions WHERE id = ?", (result.interaction_id,)
        )
        .fetchone()[0]
        .encode("utf-8")
    )


def test_the_candidate_order_only_reads_columns_stored_before_messages(store):
    """Measured on a real store (a 469-row bucket, ~2 GB): ordering by updated_at cost ~690 ms
    per request, because updated_at comes AFTER messages in the record and reading it forces
    SQLite through the JSON overflow pages; by timestamp (stored before messages) it costs
    0.3 ms. octet_length reads only the record header. The ordering query must not refer to
    columns stored after messages."""
    import re

    import alambique.proxy.capture as capture_mod

    columns = [r[1] for r in store.conn.execute("PRAGMA table_info(interactions)")]
    after = columns[columns.index("messages") + 1 :]
    used = set(re.findall(r"[a-z_]+", capture_mod._SQL_CANDIDATES))
    assert not used & set(after), used & set(after)
