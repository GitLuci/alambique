"""Retroactive collapse of proxy sessions fragmented by `cache_control` drift.

Before the fix in `capture.py`, Claude Code's cache breakpoint (which moves every
turn) broke the prefix check, so each turn of a conversation became a new
interaction instead of replacing the previous one. The fix prevents this for
future captures but does not migrate what was already captured in fragments;
that is what this module does.

Within each `session_id`, interactions form one or more prefix chains (ignoring
`cache_control`, via `capture.is_prefix`); each chain collapses into its most
complete interaction and the rest are removed. Sessions with more than one chain
(genuinely divergent content under the same `session_id`) are not merged: they
stay as they are, and the report's `forked_sessions` flags them for manual review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from alambique.core.store import Store
from alambique.proxy.capture import is_prefix


@dataclass
class CollapseReport:
    sessions_scanned: int = 0
    groups_collapsed: int = 0
    rows_deleted: int = 0
    forked_sessions: list[str] = field(default_factory=list)


def _chains(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group the rows of one session into prefix chains.

    Sort by message count (ascending) and fit each row onto the chain whose
    current top is a prefix of it; if none fits, open a new chain. Deterministic
    and O(n^2), enough for the real size of a proxy session.
    """
    ordered = sorted(rows, key=lambda r: len(r["messages"]))
    chains: list[list[dict[str, Any]]] = []
    for row in ordered:
        for chain in chains:
            if is_prefix(chain[-1]["messages"], row["messages"]):
                chain.append(row)
                break
        else:
            chains.append([row])
    return chains


def collapse_proxy_sessions(store: Store, source_tool: str = "proxy") -> CollapseReport:
    """Collapse each fragmented session into its most complete interaction."""
    report = CollapseReport()

    def close_session(session_id: str, session_rows: list[dict[str, Any]]) -> None:
        report.sessions_scanned += 1
        if len(session_rows) < 2:
            return
        chains = _chains(session_rows)
        if len(chains) > 1:
            report.forked_sessions.append(session_id)
        for chain in chains:
            if len(chain) < 2:
                continue
            report.groups_collapsed += 1
            for row in chain[:-1]:  # all but the most complete one (the last, the longest)
                store.delete_interaction(row["id"])
                report.rows_deleted += 1

    # One session at a time. The collapse only compares rows within a session, and
    # loading ~23k proxy rows at once cost ~14 GB of Python objects on a real store.
    # A single pass, not one query per session: `iter_interactions` is already
    # ordered by `session_id, timestamp, rowid`, so a session closes when the id
    # changes. Querying session by session gave the same result but was slow:
    # SQLite picks the `source_tool` index (~23k rows) over the `session_id` one
    # (dozens), so each of ~700 queries scanned the whole proxy store.
    current: str | None = None
    session_rows: list[dict[str, Any]] = []
    for row in store.iter_interactions(source_tool=source_tool):
        if row["session_id"] != current:
            if current is not None:
                close_session(current, session_rows)
            current, session_rows = row["session_id"], []
        session_rows.append(row)
    if current is not None:
        close_session(current, session_rows)
    return report
