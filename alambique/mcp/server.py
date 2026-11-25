"""Alambique MCP server.

A light, stateless stdio front end: all state lives in the SQLite store (WAL).
Design rules: write tools return one-line confirmations; no tool returns long
raw content (`search_dataset` returns summaries).
"""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP

from alambique.core.model import Interaction
from alambique.core.store import Store

mcp = FastMCP(
    "alambique",
    instructions=(
        "Alambique captures interactions with AI models to distill a local "
        "assistant. Call capture_interaction when you finish a relevant task and "
        "tag_golden when the user asks to save an exchange."
    ),
)


def _store() -> Store:
    # One connection per call: sqlite3 connections cannot cross threads, and
    # opening a local WAL file costs nothing next to an MCP call.
    return Store()


@mcp.tool()
def capture_interaction(
    messages: list[dict[str, Any]],
    source_tool: str,
    project_path: str | None = None,
    tags: list[str] | None = None,
) -> dict[str, str]:
    """Capture an exchange (a list of {role, content}) into the Alambique dataset.

    Idempotent by content hash: repeating the call does not duplicate it.
    """
    with _store() as store:
        interaction = Interaction(
            session_id=f"mcp-{source_tool}",
            source_tool="mcp",
            messages=messages,
            project_path=project_path,
            tags=list(tags or []),
            signals={"declared_source": source_tool},
        )
        iid, created = store.add_interaction(interaction)
    return {"interaction_id": iid, "created": str(created).lower()}


@mcp.tool()
def tag_golden(interaction_id: str | None = None, note: str | None = None) -> str:
    """Mark an interaction as a golden example (default: the most recent one)."""
    with _store() as store:
        iid = store.tag_golden(interaction_id, note)
    return f"golden: {iid}" if iid else "nothing to mark (empty store or unknown id)"


@mcp.tool()
def rate_interaction(
    score: int, reason: str | None = None, interaction_id: str | None = None
) -> str:
    """Rate an interaction from 1 to 5 (default: the most recent one)."""
    with _store() as store:
        iid = store.rate_interaction(score, reason, interaction_id)
    return f"rated {score}/5: {iid}" if iid else "nothing to rate (empty store or unknown id)"


@mcp.tool()
def search_dataset(
    query: str,
    source_tool: str | None = None,
    project_path: str | None = None,
    golden: bool | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Search the captured history; returns summaries (id, source, snippet)."""
    with _store() as store:
        return store.search(
            query,
            limit=min(limit, 25),
            source_tool=source_tool,
            project_path=project_path,
            golden=golden,
        )


@mcp.tool()
def dataset_stats() -> str:
    """Store counts by source, status and curation state."""
    with _store() as store:
        return json.dumps(store.stats(), ensure_ascii=False)


def run() -> None:
    mcp.run(transport="stdio")
