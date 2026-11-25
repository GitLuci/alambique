"""Secret scrubbing, step 1 of curation. It CANNOT be disabled.

Patterns inspired by well-known detectors (gitleaks, trufflehog), tuned for
recall: a false negative is a leak, a false positive is just one more
placeholder in the dataset. Findings become `<REDACTED:kind>`.

Hard design rule: no interaction leaves the store with `scrub_status = pending`.
This step is the gate.
"""

from __future__ import annotations

import re
from typing import Any

# Order matters: more specific patterns first (sk-ant before sk-).
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "private_key",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    ),
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "github_token",
        re.compile(
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b"
        ),
    ),
    ("gitlab_token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("figma_token", re.compile(r"\bfigd_[A-Za-z0-9_-]{20,}\b")),
    # `apikey_<id>_<hex secret>`: a key in this format reached a transcript and
    # slipped through every pattern above. Without the literal prefix there is no
    # pattern: a long bare hex string is almost always a sha or commit id, and
    # redacting it would erase provenance from the dataset.
    ("apikey_prefixed", re.compile(r"\bapikey_[A-Za-z0-9]+_[A-Fa-f0-9]{32,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    # user:password@ inside URLs (database connection strings, etc.)
    ("url_credentials", re.compile(r"(?<=://)[^\s/:@]{1,64}:[^\s/@]{1,128}(?=@)")),
    # generic `Authorization: Bearer <token>`: keep "Bearer", redact the token
    ("bearer_token", re.compile(r"(?i)\b(bearer\s+)([A-Za-z0-9_.=+/-]{16,})")),
    # assignments such as `password = "..."` or `DB_API_KEY: '...'`: keep the name,
    # redact the value. The optional prefix covers compound names (DB_PASSWORD,
    # POSTGRES_PASSWORD); 8-character floor on the value (real passwords are short:
    # "postgres" has 8). "senha" is Portuguese for password.
    (
        "assignment",
        re.compile(
            r"(?i)\b((?:[A-Za-z0-9-]+[_-])?(?:api[_-]?key|secret[_-]?key|secret|token"
            r"|passwd|password|senha))"
            r"(\s*[:=]\s*[\"']?)([A-Za-z0-9_./+!@#$%^&*-]{8,})"
        ),
    ),
]


def scrub_text(text: str) -> tuple[str, dict[str, int]]:
    """Replace secrets with placeholders. Returns (text, count per kind)."""
    found: dict[str, int] = {}
    for kind, pattern in PATTERNS:

        def _replace(match: re.Match[str], kind: str = kind) -> str:
            found[kind] = found.get(kind, 0) + 1
            # Patterns with groups keep the context (name or `Bearer`) and
            # redact only the last group, the sensitive value.
            if match.groups():
                prefix = "".join(g for g in match.groups()[:-1] if g)
                return f"{prefix}<REDACTED:{kind}>"
            return f"<REDACTED:{kind}>"

        text = pattern.sub(_replace, text)
    return text, found


def scrub_value(value: Any) -> tuple[Any, dict[str, int]]:
    """Recursive scrub over any JSON structure (strings at any depth).

    Covers `tool_use.input` and `tool_result.content`: secrets show up in
    commands and tool output more often than in prose.
    """
    totals: dict[str, int] = {}

    def _merge(counts: dict[str, int]) -> None:
        for k, v in counts.items():
            totals[k] = totals.get(k, 0) + v

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            clean, counts = scrub_text(node)
            _merge(counts)
            return clean
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, dict):
            return {key: _walk(val) for key, val in node.items()}
        return node

    return _walk(value), totals


def scrub_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    return scrub_value(messages)
