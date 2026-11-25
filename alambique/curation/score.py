"""Heuristic quality score, step 3 of curation.

The enemy is noise, not lack of volume. Signals implemented (strongest to
weakest available without git):

- execution outcome: share of tool_results that are errors;
- no immediate correction: the next prompt in the same session is not a
  complaint or correction (Portuguese and English patterns);
- negative heuristics: consecutive error loops, interaction without a final
  text reply.

A "code survival" signal (from git) is planned as a separate job. Golden
interactions skip scoring: they always go into the export.
"""

from __future__ import annotations

import re
from typing import Any

CORRECTION_PATTERNS = re.compile(
    r"(?i)^\s*("
    r"n[ãa]o(,| era| é isso| foi isso| funcionou| deu certo| rola)"
    r"|isso (está|ta|tá) errado"
    r"|(está|ta|tá) errado"
    r"|quebrou|piorou|voltou o erro|mesmo erro|continua (o erro|quebrado|igual)"
    r"|desfaz|reverte|volta (como estava|atr[áa]s)"
    r"|wrong|that'?s not|didn'?t work|still (broken|failing)|revert|undo"
    r")"
)

BASE_SCORE = 0.5


def message_blocks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        block
        for msg in messages
        if isinstance(msg.get("content"), list)
        for block in msg["content"]
        if isinstance(block, dict)
    ]


def first_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    return block.get("text", "")
    return ""


def compute_signals(
    messages: list[dict[str, Any]], next_user_text: str | None = None
) -> dict[str, Any]:
    blocks = message_blocks(messages)
    tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
    results = [b for b in blocks if b.get("type") == "tool_result"]
    errors = [b for b in results if b.get("is_error")]

    max_error_streak = streak = 0
    for block in (b for b in blocks if b.get("type") == "tool_result"):
        streak = streak + 1 if block.get("is_error") else 0
        max_error_streak = max(max_error_streak, streak)

    last = messages[-1] if messages else {}
    ends_with_text = last.get("role") == "assistant" and (
        isinstance(last.get("content"), str)
        or any(isinstance(b, dict) and b.get("type") == "text" for b in (last.get("content") or []))
    )

    return {
        "n_tool_uses": len(tool_uses),
        "n_tool_errors": len(errors),
        "error_rate": len(errors) / len(results) if results else 0.0,
        "max_error_streak": max_error_streak,
        "ends_with_text": ends_with_text,
        "corrected_by_next": bool(next_user_text and CORRECTION_PATTERNS.search(next_user_text)),
    }


def compute_score(signals: dict[str, Any]) -> float:
    score = BASE_SCORE
    if signals["n_tool_uses"]:
        score += 0.15  # agentic trace: the behaviour we want most
    if signals["ends_with_text"]:
        score += 0.10  # task finished with a reply, not abandoned
    score -= 0.30 * signals["error_rate"]
    if signals["max_error_streak"] >= 3:
        score -= 0.15  # trial-and-error loop (negative heuristic)
    if signals["corrected_by_next"]:
        score -= 0.25
    return round(min(1.0, max(0.0, score)), 3)
