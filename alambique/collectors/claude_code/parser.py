"""Parser for Claude Code JSONL transcripts.

The format is NOT a public API. Tolerance rules:
- a line that is not valid JSON is dropped and counted in `skipped`;
- an event of unknown type is kept raw and ignored by normalization;
- missing fields never break the parse.

When the format changes, a fixture test breaks, not the ingestion.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Event types that take part in the main conversation.
_CONVERSATION_TYPES = {"user", "assistant"}


@dataclass
class ParsedSession:
    session_id: str
    source_path: str
    project_path: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)  # conversation only
    raw_unknown: list[dict[str, Any]] = field(default_factory=list)
    skipped_lines: int = 0


def parse_session_file(path: Path) -> ParsedSession:
    session = ParsedSession(session_id=path.stem, source_path=str(path))
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                session.skipped_lines += 1
                continue
            if not isinstance(event, dict):
                session.skipped_lines += 1
                continue

            if session.project_path is None and event.get("cwd"):
                session.project_path = event["cwd"]
            if event.get("sessionId"):
                session.session_id = event["sessionId"]

            etype = event.get("type")
            if etype in _CONVERSATION_TYPES:
                # Sidechains (subagents) are left out of the main chain for now;
                # they may later be attached as context of the parent session.
                if event.get("isSidechain"):
                    continue
                session.events.append(event)
            else:
                session.raw_unknown.append(event)
    return session


def is_user_prompt(event: dict[str, Any]) -> bool:
    """True if the event is a real human prompt (not a tool_result hand-back).

    This is the segmentation cut: an Interaction runs from a user prompt to the
    last reply before the next prompt.
    """
    if event.get("type") != "user":
        return False
    content = (event.get("message") or {}).get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        # Any tool_result means this is the continuation of an agentic turn.
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                return False
        return any(
            isinstance(b, dict) and b.get("type") == "text" and b.get("text", "").strip()
            for b in content
        )
    return False


def normalize_message(event: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a conversation event into the model message format.

    Keeps `text`, `thinking`, `tool_use` and `tool_result` blocks and drops the
    rest (UI metadata). `thinking` is kept, the same choice as the proxy
    (`proxy/dialects.py`): the bet is to replicate the frontier model's reasoning
    pattern, not only its final answer; how training uses it is decided in
    `dataset/templates.py`. Returns None if no useful content is left.
    """
    message = event.get("message") or {}
    role = message.get("role") or event.get("type")
    content = message.get("content")

    if isinstance(content, str):
        return {"role": role, "content": content} if content.strip() else None

    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                if block.get("text", "").strip():
                    blocks.append({"type": "text", "text": block["text"]})
            elif btype == "thinking":
                if block.get("thinking", "").strip():
                    blocks.append(
                        {
                            "type": "thinking",
                            "thinking": block["thinking"],
                            "signature": block.get("signature"),
                        }
                    )
            elif btype == "tool_use":
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": block.get("id"),
                        "name": block.get("name"),
                        "input": block.get("input"),
                    }
                )
            elif btype == "tool_result":
                blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.get("tool_use_id"),
                        "content": _flatten_result(block.get("content")),
                        "is_error": bool(block.get("is_error")),
                    }
                )
        return {"role": role, "content": blocks} if blocks else None

    return None


def _flatten_result(content: Any) -> str:
    """tool_result.content may be a string or a list of blocks; it becomes text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return "" if content is None else str(content)


def model_used(events: list[dict[str, Any]]) -> str | None:
    for event in events:
        model = (event.get("message") or {}).get("model")
        if model:
            return model
    return None


def first_timestamp(events: list[dict[str, Any]]) -> str | None:
    for event in events:
        if event.get("timestamp"):
            return event["timestamp"]
    return None
