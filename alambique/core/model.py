"""Core data model.

Unit: Interaction, one coherent exchange (possibly multi-turn) inside a session.
Messages use a simplified Anthropic block format: `{role, content}` where content
is a string or a list of blocks (`text`, `tool_use`, `tool_result`). Translation
to the target model's chat template happens only at export time, never here.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

# Lifecycle states. `golden` and `tags` are orthogonal to the state.
STATUSES = ("ingested", "normalized", "scrubbed", "scored", "exportable")
SCRUB_STATUSES = ("pending", "clean", "redacted")
SOURCE_TOOLS = ("claude_code", "mcp", "cursor", "proxy")


@dataclass
class Interaction:
    session_id: str
    source_tool: str
    messages: list[dict[str, Any]]
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str | None = None
    project_path: str | None = None
    model_used: str | None = None
    # Tool definitions available in the conversation, in OpenAI function format
    # (`{type: function, function: {name, description, parameters}}`). This is the
    # key asset of a capture: without it, training and eval only see the calls,
    # never the tool menu the model had. Only the proxy captures them today;
    # Claude Code transcripts do not store the schemas.
    tools: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    signals: dict[str, Any] = field(default_factory=dict)
    quality_score: float | None = None
    tags: list[str] = field(default_factory=list)
    golden: bool = False
    golden_note: str | None = None
    rating: int | None = None
    rating_reason: str | None = None
    status: str = "ingested"
    scrub_status: str = "pending"
    raw_ref: str | None = None  # path of the source file, when there is one

    def content_hash(self) -> str:
        """Canonical content hash, the basis of re-ingestion dedup.

        Only what identifies the exchange itself: source, session and messages.
        Mutable metadata (tags, score, golden) is left out so that annotating an
        interaction never turns it into a "different" interaction.
        """
        canonical = json.dumps(
            {
                "source_tool": self.source_tool,
                "session_id": self.session_id,
                "messages": self.messages,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def searchable_text(self) -> str:
        """Plain text of the messages, for the FTS index."""
        parts: list[str] = []
        for msg in self.messages:
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text":
                        parts.append(block.get("text", ""))
                    elif block.get("type") == "tool_use":
                        parts.append(block.get("name", ""))
        return "\n".join(p for p in parts if p)
