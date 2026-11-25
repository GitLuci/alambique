"""Eval runner: talks to a local OpenAI-compatible endpoint (Ollama, LM Studio, llama.cpp).

Eval layers:
  1. held-out loss -> comes from training itself (eval_loss.json in the run directory)
  2. canonical tasks -> ~20 fixed prompts of your own (~/.alambique/eval/tasks.yaml),
     side-by-side base vs. distilled, human judgement
  3. tool-calling suite -> eval/suite.py; objective metric, the cycle's gate

Small models do not always return structured `tool_calls`, so the extractor also
accepts `<tool_call>{...}</tool_call>` (Hermes format) or a bare JSON object in the
text, to avoid penalizing the format when the decision is right.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from alambique import paths
from alambique.eval import render
from alambique.eval.suite import CaseScore, SuiteReport, ToolCase, score_case

DEFAULT_ENDPOINT = "http://127.0.0.1:11434/v1"
# End of turn in the template (ChatML/Hermes): in completions mode the server does the
# cutting, and without this the model goes on writing the next turn.
STOP = ("<|im_end|>",)


def base_stop_strings(gguf_paths) -> tuple[str, ...]:
    """The completions-mode STOP: `<|im_end|>` (so older numbers do not change) plus the
    end-of-turn each GGUF declares (eos/eot from its vocabulary). A base model without
    ChatML stops on its own token."""
    from alambique.eval import gguf_template

    extra = [s for p in gguf_paths for s in gguf_template.read_stop_strings(p)]
    return tuple(dict.fromkeys((*STOP, *extra)))


# Generation budget in `completions` mode, **measured**, not chosen: the `<tool_call>`
# is the last thing the model emits, after `<think>`, and with the real SmolLM3-3B
# tokenizer 41.9% of the `eval.jsonl` targets (n=117, p95 917, max 1157) exceed 512
# tokens. Cutting there scores a truncated answer as a wrong decision, and hits the
# base model harder because it thinks more. No case is left above 1536; 2048 is
# headroom without inventing a number. `chat` mode has **no** such budget: the server
# decides there, which is why a `chat` number is not comparable with a `completions` one.
MAX_TOKENS = 2048
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass
class CaseResult:
    case: ToolCase
    got_name: str | None
    got_arguments: Any
    score: CaseScore
    error: str | None = None
    # `length` = the server cut the answer at the token limit: the decision may simply
    # not have come out yet. Kept per case because a truncated zero and a wrong zero
    # are the same score and different things.
    finish_reason: str | None = None
    # The raw text the model returned (`<think>` included). Without it the answer cannot
    # be judged later, by a human or an external judge, and the only way out is to
    # generate again.
    got_text: str | None = None


@dataclass
class ModelSuiteResult:
    model: str
    results: list[CaseResult] = field(default_factory=list)

    def report(self) -> SuiteReport:
        return SuiteReport(scores=[r.score for r in self.results])

    # Per tool class: the aggregate neither lets you decide per class nor shows where the
    # model goes wrong; n per class is always reported, and classes with n=1 appear
    # instead of vanishing ("no silent caps"). Statistics stay outside the package.
    def by_tool(self) -> dict[str, SuiteReport]:
        """`expected_name -> SuiteReport`, ordered by decreasing n, ties by name."""
        groups: dict[str, list[CaseScore]] = {}
        for r in self.results:
            groups.setdefault(r.case.expected_name, []).append(r.score)
        ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        return {name: SuiteReport(scores=scores) for name, scores in ordered}

    def confusion(self) -> dict[str, dict[str, int]]:
        """`expected -> {got: count}`; an answer without a tool call counts as "(none)"."""
        matrix: dict[str, dict[str, int]] = {}
        for r in self.results:
            row = matrix.setdefault(r.case.expected_name, {})
            got = r.got_name or "(none)"
            row[got] = row.get(got, 0) + 1
        return matrix

    def truncated(self) -> int:
        """Cases cut at the token limit; any one of them invalidates the number."""
        return sum(1 for r in self.results if r.finish_reason == "length")

    def per_case(self) -> list[dict[str, Any]]:
        """One entry per case: the basis of the paired test, computed outside the package."""
        return [
            {
                "interaction_id": r.case.interaction_id,
                "expected_name": r.case.expected_name,
                "got_name": r.got_name,
                "got_arguments": r.got_arguments,
                "tool_ok": r.score.tool_ok,
                "json_ok": r.score.json_ok,
                "param_score": r.score.param_score,
                "param_struct": r.score.param_struct,
                "passed": r.score.passed,
                "error": r.error,
                "finish_reason": r.finish_reason,
                "menu_size": len(r.case.tools),
                "got_text": r.got_text,
            }
            for r in self.results
        ]


def _wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI requires function.arguments as a JSON string; internally we use a dict."""
    wired = []
    for msg in messages:
        msg = dict(msg)
        if msg.get("tool_calls"):
            msg["tool_calls"] = [
                {
                    **call,
                    "function": {
                        "name": call["function"]["name"],
                        "arguments": json.dumps(call["function"]["arguments"], ensure_ascii=False)
                        if not isinstance(call["function"]["arguments"], str)
                        else call["function"]["arguments"],
                    },
                }
                for call in msg["tool_calls"]
            ]
        wired.append(msg)
    return wired


def complete(
    client: httpx.Client,
    endpoint: str,
    model: str,
    prompt: str,
    max_tokens: int = MAX_TOKENS,
    stop: tuple[str, ...] = STOP,
) -> dict[str, Any]:
    """`/v1/completions` with the already rendered prompt; returns a message-shaped dict.

    The raw text goes through the same `extract_tool_call` (it accepts `<tool_call>` and
    bare JSON), so scoring does not change between modes.

    `finish_reason` comes along: without it, a case cut at the token limit cannot be told
    apart from a case where the model decided wrong.
    """
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stop": list(stop),
    }
    response = client.post(f"{endpoint.rstrip('/')}/completions", json=payload, timeout=300)
    response.raise_for_status()
    choice = response.json()["choices"][0]
    return {"content": choice["text"], "finish_reason": choice.get("finish_reason")}


def chat(
    client: httpx.Client,
    endpoint: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    mode: str = "chat",
    template: str | None = None,
    now: datetime | None = None,
    stop: tuple[str, ...] = STOP,
) -> dict[str, Any]:
    """One model decision. `mode="completions"` renders the prompt here.

    In `chat` mode the server builds the prompt: convenient, but it injects its own
    tool-call protocol and swaps the template engine (see `render.py`). In
    `completions` mode the prompt comes from the GGUF's `template` through the same
    engine as training, identical for every model compared.

    `now` pins the date the template prints (`Today Date:`); the caller resolves it
    **once per run** (see `run_tool_suite`).
    """
    if mode == "completions":
        if not template:
            raise ValueError("completions mode requires the GGUF template")
        prompt = render.render_prompt(template, messages, tools, now=now)
        return complete(client, endpoint, model, prompt, stop=stop)
    if mode != "chat":
        raise ValueError(f"unknown mode: {mode}")
    payload: dict[str, Any] = {
        "model": model,
        "messages": _wire_messages(messages),
        "temperature": 0.0,
    }
    if tools:
        payload["tools"] = tools
    response = client.post(f"{endpoint.rstrip('/')}/chat/completions", json=payload, timeout=300)
    response.raise_for_status()
    choice = response.json()["choices"][0]
    # The budget here is the server's and does not go through us, but truncation still
    # happens, so the finish reason is recorded in this mode too.
    return {**choice["message"], "finish_reason": choice.get("finish_reason")}


def extract_tool_call(message: dict[str, Any]) -> tuple[str | None, Any]:
    """(name, arguments) from the answer: structured, Hermes in text, or bare JSON."""
    calls = message.get("tool_calls")
    if calls:
        function = calls[0].get("function", {})
        return function.get("name"), function.get("arguments")
    content = message.get("content") or ""
    match = _TOOL_CALL_RE.search(content)
    if not match:
        stripped = content.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            match = re.match(r"(\{.*\})", stripped, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            return None, None
        if isinstance(data, dict) and "name" in data:
            return data.get("name"), data.get("arguments", data.get("parameters", {}))
    return None, None


def run_tool_suite(
    cases: list[ToolCase],
    model: str,
    endpoint: str = DEFAULT_ENDPOINT,
    client: httpx.Client | None = None,
    mode: str = "chat",
    template: str | None = None,
    now: datetime | None = None,
    stop: tuple[str, ...] = STOP,
) -> ModelSuiteResult:
    """Run the suite on one model. `now` is the date the template prints.

    Resolved **once** per run: rendering per case would read the clock on every call,
    and a run crossing midnight would give the second model a different `Today Date:`,
    so the prompt would no longer be the same and the paired comparison would be gone.
    Whoever compares two models passes the **same** instant to both calls (the CLI does).
    """
    now = now or datetime.now(timezone.utc)
    own_client = client is None
    client = client or httpx.Client()
    result = ModelSuiteResult(model=model)
    try:
        for case in cases:
            try:
                message = chat(
                    client,
                    endpoint,
                    model,
                    case.messages,
                    tools=case.tools,
                    mode=mode,
                    template=template,
                    now=now,
                    stop=stop,
                )
                name, arguments = extract_tool_call(message)
                result.results.append(
                    CaseResult(
                        case,
                        name,
                        arguments,
                        score_case(case, name, arguments),
                        finish_reason=message.get("finish_reason"),
                        got_text=message.get("content"),
                    )
                )
            except httpx.HTTPError as exc:
                result.results.append(
                    CaseResult(case, None, None, score_case(case, None, None), error=str(exc))
                )
    finally:
        if own_client:
            client.close()
    return result


# ── Layer 2: canonical tasks ───────────────────────────────────────────────

TASKS_SKELETON = """\
# Canonical tasks (eval layer 2): edit this with ~20 tasks of YOUR OWN.
# They are fixed prompts, compared side by side (base vs. distilled) every cycle.
# Judgement is human: the report goes to ~/.alambique/evals/.
tasks:
  - id: example-1
    prompt: |
      Write a Python function that validates an IBAN (including the check digits).
  - id: example-2
    prompt: |
      Explain when to use QLoRA instead of full fine-tuning.
"""


def tasks_path() -> Path:
    return paths.alambique_home() / "eval" / "tasks.yaml"


def load_tasks(path: Path | None = None) -> list[dict[str, str]]:
    """Load the canonical tasks; creates the skeleton the first time."""
    path = path or tasks_path()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(TASKS_SKELETON, encoding="utf-8")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return list(data.get("tasks") or [])


def run_tasks(
    tasks: list[dict[str, str]],
    models: list[str],
    endpoint: str = DEFAULT_ENDPOINT,
    client: httpx.Client | None = None,
) -> str:
    """Run every task on every model and return a side-by-side markdown."""
    own_client = client is None
    client = client or httpx.Client()
    lines = [f"# Canonical tasks: {datetime.now(timezone.utc).isoformat()[:19]}Z", ""]
    try:
        for task in tasks:
            lines.append(f"## {task.get('id', '?')}")
            lines.append("")
            lines.append("**Prompt:**")
            lines.append("")
            lines.append(str(task.get("prompt", "")).strip())
            lines.append("")
            for model in models:
                try:
                    message = chat(
                        client, endpoint, model, [{"role": "user", "content": task["prompt"]}]
                    )
                    answer = (message.get("content") or "").strip()
                except httpx.HTTPError as exc:
                    answer = f"(error: {exc})"
                lines.append(f"### {model}")
                lines.append("")
                lines.append(answer)
                lines.append("")
    finally:
        if own_client:
            client.close()
    return "\n".join(lines)
