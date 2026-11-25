"""Curation orchestration: collapse -> scrub -> dedup -> score.

Every step is idempotent and stamps its result on the record itself; running
`alambique curate` repeatedly converges to the same state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from alambique.core.store import Store
from alambique.curation import dedup, score, scrub
from alambique.dataset import harness
from alambique.proxy.collapse import collapse_proxy_sessions


@dataclass
class CurationReport:
    collapsed: int = 0
    forked_sessions: list[str] = field(default_factory=list)
    scrubbed: int = 0
    redacted: int = 0
    secrets_found: dict[str, int] = field(default_factory=dict)
    duplicates: int = 0
    scored: int = 0
    #: Proxy rows marked as the client's permission classifier (see dataset/harness.py).
    harness_calls: int = 0
    #: Rows with only one of the two anchors: did the classifier prompt change? Not marked.
    harness_single_anchor: int = 0


def run_collapse(store: Store, report: CurationReport) -> None:
    """Collapse proxy sessions fragmented by `cache_control` drift (see
    `proxy.collapse`) before any other step: scrub, dedup and score should only
    see the final version of each conversation, never the fragments."""
    collapse_report = collapse_proxy_sessions(store)
    report.collapsed = collapse_report.rows_deleted
    report.forked_sessions = collapse_report.forked_sessions


def run_scrub(store: Store, report: CurationReport, rescrub: bool = False) -> None:
    """Scrub pending interactions; with `rescrub`, re-apply to the whole store.

    Rescrub exists for when detection patterns evolve: interactions already
    stamped clean or redacted are reprocessed. It is idempotent, because the
    `<REDACTED:...>` placeholders match no pattern.
    """
    targets = (
        store.iter_interactions() if rescrub else store.iter_interactions(scrub_status="pending")
    )
    for it in targets:
        clean_messages, found_msg = scrub.scrub_messages(it["messages"])
        # Tools go through the gate too: the definitions captured by the proxy
        # (descriptions, schemas with defaults) end up in the export and must not
        # bypass the scrub. The hard rule covers all content, not just messages.
        # The JSONL collector carries no tools, so this is just an empty list.
        clean_tools, found_tools = scrub.scrub_value(it["tools"])
        found = {k: found_msg.get(k, 0) + found_tools.get(k, 0) for k in {*found_msg, *found_tools}}
        was_pending = it["scrub_status"] == "pending"
        if not found and not was_pending:
            continue  # rescrub with no new finding: nothing to rewrite
        signals = it["signals"]
        previous = signals.get("scrub", {})
        signals["scrub"] = {k: previous.get(k, 0) + found.get(k, 0) for k in {*previous, *found}}
        redacted = bool(found) or it["scrub_status"] == "redacted"
        store.update_curation(
            it["id"],
            messages=clean_messages if found_msg else None,
            tools=clean_tools if found_tools else None,
            signals=signals,
            scrub_status="redacted" if redacted else "clean",
            status="scrubbed" if was_pending else None,
        )
        report.scrubbed += 1
        if found:
            report.redacted += 1
            for kind, count in found.items():
                report.secrets_found[kind] = report.secrets_found.get(kind, 0) + count


def run_dedup(store: Store, report: CurationReport) -> None:
    # Two passes instead of a hydrated list: the first keeps only the sketches
    # (~24 KB per row against ~600 KB for a full interaction), the second rewrites
    # `signals`. The CPU cost is the same (dedup is O(n^2) either way); what
    # changes is that it fits in memory.
    entries = [e for it in store.iter_interactions() if (e := dedup.sketch_entry(it)) is not None]
    duplicates = dedup.find_duplicates_from_entries(entries)
    del entries
    for it in store.iter_interactions():
        already = it["signals"].get("duplicate_of")
        now = duplicates.get(it["id"])
        if already == now:
            continue
        signals = it["signals"]
        if now:
            signals["duplicate_of"] = now
        else:
            signals.pop("duplicate_of", None)
        store.update_curation(it["id"], signals=signals)
    report.duplicates = len(duplicates)


def _score_one(store: Store, report: CurationReport, it: dict, nxt: dict | None) -> None:
    next_text = (
        score.first_user_text(nxt["messages"])
        if nxt and nxt["session_id"] == it["session_id"]
        else None
    )
    quality_signals = score.compute_signals(it["messages"], next_text)
    signals = it["signals"]
    signals["quality"] = quality_signals
    if it["source_tool"] == "proxy":
        if harness.is_permission_classifier(it["messages"]):
            signals["harness_call"] = "permission_classifier"
            report.harness_calls += 1
        elif harness.has_single_anchor(it["messages"]):
            report.harness_single_anchor += 1
    store.update_curation(
        it["id"],
        signals=signals,
        quality_score=score.compute_score(quality_signals),
        status="scored",
    )
    report.scored += 1


def run_score(store: Store, report: CurationReport) -> None:
    # iter_interactions orders by (session, time): the "next prompt in the
    # session", the immediate-correction signal, is the next neighbour. One row
    # of look-ahead is enough, so the pass streams and holds two rows at a time.
    previous: dict | None = None
    for it in store.iter_interactions():
        if previous is not None:
            _score_one(store, report, previous, it)
        previous = it
    if previous is not None:
        _score_one(store, report, previous, None)


def curate(store: Store, rescrub: bool = False) -> CurationReport:
    report = CurationReport()
    run_collapse(store, report)
    run_scrub(store, report, rescrub=rescrub)
    run_dedup(store, report)
    run_score(store, report)
    return report
