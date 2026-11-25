"""What the Claude Code harness puts into a conversation that is not teaching material.

Proxy rows carry the request exactly as Claude Code sends it: the whole system
prompt (~12.5 KB), notices in the middle of the conversation (the date, token
counters, file-read echoes after a compaction, auto-mode rules) and
`<system-reminder>` blocks inside user messages (CLAUDE.md, commit attribution).
Together they are ~13k tokens per row at the median: no 4,096-token window had
any conversation before the target. And 28% of the rows are not the agent at all:
they are auto mode's permission classifier.

A single entry point, `prepare`, serves both `distill` and the eval suite, so
what the model sees in training and in eval comes out of the same function.
Rows that do not come from the proxy pass through untouched.
"""

from __future__ import annotations

import json
import re
from typing import Any

#: The two anchors of the classifier prompt. With only one, the row is **not** marked:
#: a new version of the prompt shows up as `has_single_anchor` instead of passing silently.
CLASSIFIER_ANCHORS = ("## Classification Process", "## Threat Model")

#: How a harness notice starts. An explicit list (from an inventory of ~1.4k proxy
#: agent rows). Anything not listed here **stays**: cross-session messages, task
#: notifications and "The user sent a new message" stay on purpose, since they are the
#: inter-agent record and the last one carries the user's real message.
HARNESS_NOTICES = (
    "<total_tokens>",
    "While auto mode is active",
    "## Auto Mode Active",
    "Called the ",
    "Note: ",
    "Today's date is",
    "The date has changed",
    "The task tools haven't been used",
    "The following skills are available",
    "The user hasn't heard from you",
    "# Environment update",
    "# MCP Server Instructions",
    "You are powered by the model",
    "Instruction files were re-read",
    "As you answer the user's questions",
    "Attribution for git commits",
    "Codebase and user instructions",
    "This memory is ",
)

_REMINDER = re.compile(r"<system-reminder>(.*?)</system-reminder>\s*", re.S)
_ENVIRONMENT = (
    ("cwd", re.compile(r"Primary working directory:\s*(\S+)")),
    ("platform", re.compile(r"Platform:\s*(\S+)")),
    ("shell", re.compile(r"Shell:\s*([^\n]+)")),
)

#: A tool menu larger than this (~1,024 tokens, a quarter of a 4,096 window) is reduced to
#: names. The captured menu is ~47k tokens; the signature form (name + parameters) is still
#: ~5.4k; names only, ~1.4k (SmolLM3 tokenizer). No tool is dropped.
MENU_MAX_CHARS = 1024 * 3


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return json.dumps(content, ensure_ascii=False)


def _is_notice(text: str) -> bool:
    t = text.lstrip()
    inner = _REMINDER.fullmatch(t)
    if inner:
        t = inner.group(1).lstrip()
    return t.startswith(HARNESS_NOTICES)


def is_permission_classifier(messages: list[dict[str, Any]]) -> bool:
    """The row is a call to the permission classifier (both anchors in the system prompt)."""
    first = next((m for m in messages if m.get("role") == "system"), None)
    if first is None:
        return False
    text = _text(first.get("content"))
    return all(a in text for a in CLASSIFIER_ANCHORS)


def has_single_anchor(messages: list[dict[str, Any]]) -> bool:
    """Only one of the two anchors: did the classifier prompt change? Counted, not marked."""
    first = next((m for m in messages if m.get("role") == "system"), None)
    if first is None:
        return False
    text = _text(first.get("content"))
    return sum(a in text for a in CLASSIFIER_ANCHORS) == 1


def canonical_system(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Claude Code's prefix replaced by one line with the environment it declared."""
    text = "".join(_text(m.get("content")) for m in messages if m.get("role") == "system")
    fields = [
        f"{name}: {m.group(1).strip()}" for name, rx in _ENVIRONMENT if (m := rx.search(text))
    ]
    if not fields:
        return None
    return {"role": "system", "content": "Coding agent. " + "; ".join(fields) + "."}


def _strip_reminders(text: str) -> str:
    return _REMINDER.sub(lambda m: "" if _is_notice(m.group(0)) else m.group(0), text)


def _clean_content(content: Any) -> Any:
    if isinstance(content, str):
        return _strip_reminders(content)
    if not isinstance(content, list):
        return content
    out = []
    for b in content:
        if not isinstance(b, dict):
            out.append(b)
        elif b.get("type") == "text":
            t = _strip_reminders(b.get("text", ""))
            if t.strip():
                out.append({**b, "text": t})
        elif b.get("type") == "tool_result":
            out.append({**b, "content": _clean_content(b.get("content"))})
        else:
            out.append(b)
    return out


def clean_proxy(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove what belongs to the harness: the system prefix becomes `canonical_system`,
    mid-conversation notices go, and harness `<system-reminder>` blocks are removed from
    inside messages."""
    start = 0
    while start < len(messages) and messages[start].get("role") == "system":
        start += 1
    canon = canonical_system(messages[:start])
    out: list[dict[str, Any]] = [canon] if canon else []
    for m in messages[start:]:
        if m.get("role") == "system":
            if isinstance(m.get("content"), list):
                blocks = [
                    b
                    for b in m["content"]
                    if not (
                        isinstance(b, dict)
                        and b.get("type") == "text"
                        and _is_notice(b.get("text", ""))
                    )
                ]
                if blocks:
                    out.append({**m, "content": blocks})
            elif not _is_notice(_text(m.get("content"))):
                out.append(m)
            continue
        content = _clean_content(m.get("content"))
        if content == "" or content == []:
            continue
        out.append({**m, "content": content})
    return out


def compact_menu(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Up to `MENU_MAX_CHARS` the menu goes as is; above that, names only, all of them."""
    if not tools or len(json.dumps(tools, ensure_ascii=False)) <= MENU_MAX_CHARS:
        return tools
    return [
        {"type": "function", "function": {"name": (t.get("function") or t).get("name", "")}}
        for t in tools
    ]


def prepare(
    row: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None] | None:
    """(messages, captured menu) as the model sees them, or `None` if the row is not the agent.

    Only proxy rows are touched; the others come back as they are (the same object)."""
    if row.get("source_tool") != "proxy":
        return row["messages"], row.get("tools")
    if is_permission_classifier(row["messages"]):
        return None
    return clean_proxy(row["messages"]), compact_menu(row.get("tools"))
