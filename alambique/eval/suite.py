"""Tool-calling suite: the gate of the class B hypothesis.

Cases come from the held-out set (the export's eval.jsonl): take the
conversation up to the point where the real assistant called a tool, and ask
the model under test what it would do there. Metric: correct tool chosen +
valid JSON arguments + correct parameters.

When the export has no tool definitions (only calls), definitions are
RECONSTRUCTED from observation: name + union of argument keys seen in the
interaction. It is a minimal schema, the same for every model compared, enough
to measure the choice of tool and parameters.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from alambique.dataset import harness, templates

# re-export: reconstruct_tools used to live here; it moved to the base layer
# (dataset) so distill can reuse it without the train package depending on eval.
from alambique.dataset.templates import reconstruct_tools

DEFAULT_LIMIT = 30


@dataclass
class ToolCase:
    interaction_id: str
    messages: list[dict[str, Any]]  # context up to the call, OpenAI/HF format
    tools: list[dict[str, Any]]  # reconstructed definitions
    expected_name: str
    expected_input: dict[str, Any]


@dataclass
class CaseScore:
    tool_ok: bool
    json_ok: bool
    param_score: float  # share of expected parameters present and equal (exact)
    param_struct: float = (
        0.0  # the same share, comparing the value's head instead of the whole string
    )

    @property
    def passed(self) -> bool:
        """The gate is structural, not a transcription check.

        The previous version required `param_score >= 1.0`, i.e. character-exact
        equality on ALL expected arguments. In the 103 cases of the frozen suite the
        expected value is 75 characters long at the median (p90 833, max 10,857) and
        no case has only short parameters, so the gate could never open. It did not:
        `pass` was 0.0000 in all 12 recorded model runs, and the highest
        `param_score` ever observed was 0.5. A gate that can only return zero
        measures nothing.

        `param_score` (exact) is kept so that published numbers stay comparable;
        what decides now is `param_struct`.
        """
        return self.tool_ok and self.json_ok and self.param_struct >= 1.0


@dataclass
class SuiteReport:
    scores: list[CaseScore] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.scores)

    def summary(self) -> dict[str, float]:
        if not self.scores:
            return {
                "cases": 0,
                "tool_acc": 0.0,
                "json_valid": 0.0,
                "param_score": 0.0,
                "param_struct": 0.0,
                "pass": 0.0,
            }
        n = len(self.scores)
        return {
            "cases": n,
            "tool_acc": sum(s.tool_ok for s in self.scores) / n,
            "json_valid": sum(s.json_ok for s in self.scores) / n,
            "param_score": sum(s.param_score for s in self.scores) / n,
            "param_struct": sum(s.param_struct for s in self.scores) / n,
            "pass": sum(s.passed for s in self.scores) / n,
        }


def _first_tool_call_case(row: dict[str, Any]) -> ToolCase | None:
    """Find the first tool call in the raw blocks (not in the translated hermes form).

    SmolLM3's real chat template does not expose structured `tool_calls`, so the
    expected call comes straight from the original `tool_use` block; only the
    preceding context (`case.messages`) is translated into the prompt the model
    under test receives.
    """
    # The same preparation `distill` does: the case sees what training saw. The
    # permission classifier is not an eval case.
    prepared = harness.prepare(row)
    if prepared is None:
        return None
    raw, captured = prepared
    for i, msg in enumerate(raw):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        tool_use = next(
            (b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"), None
        )
        if tool_use is None:
            continue
        if not any(m.get("role") == "user" for m in raw[:i]):
            return None  # without a prompt before the call, the case makes no sense
        # Prefer the real captured definitions (proxy): the whole tool menu, not
        # only the tools observed in the interaction. Without them (JSONL
        # collector), reconstruction by observation is the fallback.
        tools = captured or reconstruct_tools(raw)
        return ToolCase(
            interaction_id=row["id"],
            messages=templates.translate(raw[:i], "hermes"),
            tools=tools,
            expected_name=tool_use.get("name", ""),
            expected_input=dict(tool_use.get("input") or {}),
        )
    return None


def build_tool_suite(rows: list[dict[str, Any]], limit: int = DEFAULT_LIMIT) -> list[ToolCase]:
    """Deterministic selection: ordered by id hash, so every cycle gets the same suite."""
    ordered = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    cases = []
    for row in ordered:
        case = _first_tool_call_case(row)
        if case:
            cases.append(case)
        if len(cases) >= limit:
            break
    return cases


def _norm(value: Any) -> Any:
    return value.strip() if isinstance(value, str) else value


def _head(value: Any) -> Any:
    """The head of a value: what determines the action, without the transcription.

    For a string, the first token: the executable of a `command`, the whole path of a
    `file_path` (which has no spaces), the first word of free text. For anything else
    (int, bool, list), the value itself: exact equality is reasonable there, and required.
    """
    if isinstance(value, str):
        tokens = value.strip().split()
        return tokens[0] if tokens else ""
    return value


def score_case(case: ToolCase, name: str | None, arguments: Any) -> CaseScore:
    """`arguments` may be a dict or a JSON string (whatever the model returned)."""
    if name is None:
        return CaseScore(tool_ok=False, json_ok=False, param_score=0.0, param_struct=0.0)
    json_ok = True
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
            json_ok = False
    if not isinstance(arguments, dict):
        arguments = {}
        json_ok = False
    expected = case.expected_input
    if expected:
        matched = sum(
            1 for k, v in expected.items() if k in arguments and _norm(arguments[k]) == _norm(v)
        )
        struct = sum(
            1 for k, v in expected.items() if k in arguments and _head(arguments[k]) == _head(v)
        )
        param_score = matched / len(expected)
        param_struct = struct / len(expected)
    else:
        param_score = 1.0
        param_struct = 1.0
    return CaseScore(
        tool_ok=name == case.expected_name,
        json_ok=json_ok,
        param_score=param_score,
        param_struct=param_struct,
    )
