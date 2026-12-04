"""Proxy ingestion with prefix dedup.

LLM APIs are stateless: every request re-sends the whole history, so successive
requests of the same conversation are supersets of each other. The store keeps
the final version of a conversation, not N copies of its history: when the
messages of an already captured interaction are a prefix of the new ones, the
interaction is replaced (and goes back to the start of curation).

Headers never reach this module: the proxy handler forwards them and forgets them.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from alambique.core.model import Interaction
from alambique.core.store import Store
from alambique.proxy import dialects


@dataclass
class CaptureResult:
    interaction_id: str
    outcome: str  # created | replaced | duplicate
    n_messages: int


def conversation_key(dialect: str, messages: list[dict[str, Any]]) -> str:
    """Stable identity of a conversation: dialect + head up to the first user turn.

    It is only an index to find replacement candidates; the real guard is the
    prefix check in `capture` (two conversations can start the same way).
    """
    head: list[dict[str, Any]] = []
    for msg in messages:
        head.append(msg)
        if msg.get("role") == "user":
            break
    canonical = json.dumps(
        {"dialect": dialect, "head": _strip_cache_control(head)},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "proxy-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def capture(
    store: Store,
    dialect: str,
    request_body: dict[str, Any],
    response_body: dict[str, Any],
    *,
    stream: bool,
) -> CaptureResult:
    """Normalize a request/response pair and ingest it into the store."""
    if dialect == "anthropic":
        messages, model = dialects.normalize_anthropic(request_body, response_body)
    else:
        messages, model = dialects.normalize_openai(request_body, response_body)
    tools = dialects.normalize_tools(dialect, request_body)

    key = conversation_key(dialect, messages)
    timestamp = datetime.now(timezone.utc).isoformat()

    new = _NewMessages(messages)  # canonicalized only where needed, at most once each
    best: dict[str, Any] | None = None  # the LONGEST prefix, not just the first one found
    floor = -1  # best's bytes without cache_control: a longer prefix has more than this
    k = _head_length(messages)
    target = new.canon(k) if k < len(new) else None
    for interaction_id, size in _candidates(store, key):
        if size <= floor:
            break  # sorted by decreasing size, none of the remaining ones can be longer
        existing = _load(store, interaction_id, k, target)
        if existing is None:
            continue
        relation = _relation(existing["messages"], new)
        if relation == "superset":
            # Out-of-order arrival: the store already has a superset of this conversation.
            return CaptureResult(existing["id"], "duplicate", len(messages))
        if relation == "prefix":
            if len(existing["messages"]) == len(messages):
                return CaptureResult(existing["id"], "duplicate", len(messages))
            if best is None or len(existing["messages"]) > len(best["messages"]):
                best = existing
                floor = size - _cache_control_bytes(existing["messages"])
    if best is not None:
        # `tools or None`: a later request that omits `tools` must not erase the menu
        # already captured; it is only updated when new tools arrive.
        replaced = store.replace_messages(
            best["id"],
            messages,
            model_used=model,
            timestamp=timestamp,
            tools=tools or None,
        )
        if replaced:
            return CaptureResult(best["id"], "replaced", len(messages))

    it = Interaction(
        session_id=key,
        source_tool="proxy",
        messages=messages,
        tools=tools,
        timestamp=timestamp,
        model_used=model,
        signals={"dialect": dialect, "stream": stream},
    )
    iid, created = store.add_interaction(it)
    return CaptureResult(iid, "created" if created else "duplicate", len(messages))


# INDEXED BY: without statistics (ANALYZE never ran) the planner picked idx_interactions_source,
# and source_tool='proxy' is nearly the whole table (8 GB on a real store), so every request
# scanned all proxy rows. The session index always exists (Store's _SCHEMA).
# Cheap ordering: octet_length reads the record size without parsing the JSON (json_array_length
# and json_extract in the SELECT list read the bucket's ~2 GB on every request). Tie-break: the
# most recent `timestamp` (capture writes it on create and on replace). NOT updated_at: it comes
# after `messages` in the record, and reading it walks the JSON overflow pages (690 ms against
# 0.3 ms on the largest bucket); this query may only use columns stored before `messages`.
def _size_expr(version: tuple[int, ...] = sqlite3.sqlite_version_info) -> str:
    """Byte size of `messages`. octet_length() exists only from SQLite 3.43 (CI runners and
    older Pythons ship less); below that, length() of a BLOB cast is the byte size."""
    if tuple(version) >= (3, 43, 0):
        return "octet_length(messages)"
    return "length(CAST(messages AS BLOB))"


def _sql_candidates(version: tuple[int, ...] = sqlite3.sqlite_version_info) -> str:
    size = _size_expr(version)
    return (
        f"SELECT id, {size} FROM interactions INDEXED BY idx_interactions_session"
        " WHERE session_id = ? AND source_tool = 'proxy'"
        f" ORDER BY {size} DESC, timestamp DESC, rowid DESC"
    )


_SQL_CANDIDATES = _sql_candidates()


def _candidates(store: Store, key: str) -> list[tuple[str, int]]:
    """(id, size of messages) for bucket `key`, by decreasing size (see _SQL_CANDIDATES).
    Ids and sizes only: small, and no row's JSON is read.

    Claude Code sessions share the head up to the first user turn, so they land in the same
    bucket: on a real store the largest buckets held 332-435 interactions and ~2 GB of raw
    messages. Hydrating them all at once (`list_interactions`, ~3.3x the raw text) pushed the
    proxy to ~9 GB per request and ran the machine out of RAM; json_extract on every row read
    those ~2 GB on every request, even in the common case."""
    return store.conn.execute(_SQL_CANDIDATES, (key,)).fetchall()


def _load(store: Store, interaction_id: str, k: int, target: str | None) -> dict[str, Any] | None:
    """The hydrated interaction, or None if it diverges from the new conversation right
    after the head.

    Pre-filter: every row in the bucket shares the head, so the first message AFTER it
    almost always decides. SQLite extracts only that message from the row (`json_extract`),
    and a row that diverges there is never hydrated. A row without that message (head
    only) goes on to the full comparison.
    """
    if target is not None:
        row = store.conn.execute(
            "SELECT json_extract(messages, ?) FROM interactions WHERE id = ?",
            (f"$[{k}]", interaction_id),
        ).fetchone()
        if row is None:  # deleted between listing and reading
            return None
        if row[0] is not None and _canon(json.loads(row[0])) != target:
            return None
    row = store.conn.execute(
        "SELECT * FROM interactions WHERE id = ?", (interaction_id,)
    ).fetchone()
    return store._hydrate(row) if row is not None else None


def _cache_control_bytes(messages: list[dict[str, Any]]) -> int:
    """How many bytes cache_control takes in the messages, in the Store's format
    (json.dumps(..., ensure_ascii=False)). A prefix longer than `messages` contains all of
    them (minus cache_control) plus one more, so it has more bytes than the total without it."""
    with_cc = len(json.dumps(messages, ensure_ascii=False).encode("utf-8"))
    without = len(json.dumps(_strip_cache_control(messages), ensure_ascii=False).encode("utf-8"))
    return with_cc - without


def _head_length(messages: list[dict[str, Any]]) -> int:
    """How many messages make up the `conversation_key` head (up to the first user turn)."""
    for i, msg in enumerate(messages):
        if msg.get("role") == "user":
            return i + 1
    return len(messages)


def _canon(m: dict[str, Any]) -> str:
    return json.dumps(
        _strip_cache_control(m), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


class _NewMessages:
    """The new messages, canonicalized only when needed and at most once each."""

    def __init__(self, messages: list[dict[str, Any]]):
        self.raw = messages
        self._canon: list[str | None] = [None] * len(messages)

    def __len__(self) -> int:
        return len(self.raw)

    def canon(self, i: int) -> str:
        if self._canon[i] is None:
            self._canon[i] = _canon(self.raw[i])
        return self._canon[i]


def _relation(existing: list[dict[str, Any]], new: _NewMessages) -> str | None:
    """ "prefix" if the existing messages are a prefix of the new ones, "superset" if the new
    ones are a shorter prefix of the existing ones, None if they diverge. The capture-side
    counterpart of `is_prefix`.

    Messages that are equal as they are, are equal when canonicalized (dict equality runs in
    C); only where they differ (a moved cache_control, or different content) do we canonicalize."""
    for i, m in enumerate(existing[: len(new)]):
        if m != new.raw[i] and _canon(m) != new.canon(i):
            return None
    return "prefix" if len(existing) <= len(new) else "superset"


def is_prefix(shorter: list[dict[str, Any]], longer: list[dict[str, Any]]) -> bool:
    """Prefix check ignoring `cache_control`. Reused by `proxy.collapse` to retroactively
    collapse sessions fragmented by that same drift."""
    if len(shorter) > len(longer):
        return False
    return all(_same_message(a, b) for a, b in zip(shorter, longer, strict=False))


def _same_message(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Compare messages ignoring `cache_control`.

    Claude Code's cache breakpoint moves every turn: a block that had `cache_control` in an
    old message no longer has it in the next request (the breakpoint moves to the newest
    blocks). Comparing literal bytes means the "old" history never matches the new one, and
    every turn ends up creating a new interaction instead of replacing the previous one.
    `cache_control` is a transport hint, not conversation content.
    """

    return _canon(a) == _canon(b)


def _strip_cache_control(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_cache_control(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_strip_cache_control(v) for v in value]
    return value
