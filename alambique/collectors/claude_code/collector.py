"""Claude Code collector: session discovery, segmentation and ingestion.

Segmentation: one session becomes N Interactions, cut per task, from a user
prompt to the last reply before the next prompt. Idempotent: re-reading the same
session creates no new interactions (dedup by content_hash in the store).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from alambique import paths
from alambique.collectors.claude_code import parser
from alambique.core.model import Interaction
from alambique.core.store import Store


@dataclass
class IngestResult:
    session_path: str
    interactions_created: int = 0
    interactions_seen: int = 0
    skipped_lines: int = 0

    @property
    def duplicates(self) -> int:
        return self.interactions_seen - self.interactions_created


def segment_session(session: parser.ParsedSession) -> list[Interaction]:
    """Cut the main chain into Interactions, one per user prompt."""
    segments: list[list[dict]] = []
    current: list[dict] = []
    for event in session.events:
        if parser.is_user_prompt(event) and current:
            segments.append(current)
            current = []
        current.append(event)
    if current:
        segments.append(current)

    interactions: list[Interaction] = []
    for events in segments:
        messages = [m for m in (parser.normalize_message(e) for e in events) if m]
        # An Interaction needs at least one prompt and one reply.
        roles = {m["role"] for m in messages}
        if not {"user", "assistant"} <= roles:
            continue
        interactions.append(
            Interaction(
                session_id=session.session_id,
                source_tool="claude_code",
                messages=messages,
                timestamp=parser.first_timestamp(events),
                project_path=session.project_path,
                model_used=parser.model_used(events),
                raw_ref=session.source_path,
            )
        )
    return interactions


def ingest_session(store: Store, path: Path) -> IngestResult:
    session = parser.parse_session_file(path)
    result = IngestResult(session_path=str(path), skipped_lines=session.skipped_lines)
    for interaction in segment_session(session):
        _, created = store.add_interaction(interaction)
        result.interactions_seen += 1
        if created:
            result.interactions_created += 1
    return result


def discover_sessions(projects_dir: Path | None = None) -> list[Path]:
    """All JSONL sessions written by Claude Code."""
    root = projects_dir or paths.claude_projects_dir()
    if not root.is_dir():
        return []
    return sorted(root.glob("*/*.jsonl"))


def ingest_all(store: Store, projects_dir: Path | None = None) -> list[IngestResult]:
    """Full idempotent scan, the safety net behind the session hook."""
    return [ingest_session(store, p) for p in discover_sessions(projects_dir)]
