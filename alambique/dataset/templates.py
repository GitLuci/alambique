"""Tool-call translation per target-model template.

The export keeps the neutral `alambique-blocks-v1` format (simplified Anthropic
blocks). Training needs messages in the format the target tokenizer's chat
template actually understands, and SmolLM3's `chat_template.jinja` (tested live
with the real tokenizer, 2026-07-06) only reads `message.content` as a string: a
structured `tool_calls` field next to it is simply ignored, and the turn becomes
`<|im_start|>assistant\\n<|im_end|>\\n`, so the whole tool call vanishes from the
training text. That finding explained a tool-calling gate stuck at 0%: the model
had never seen a real tool call, despite 891 examples and 77% of them "with tool
calls".

Supported families (the `template` field in catalog.yaml):

    hermes   Qwen / SmolLM3 (ChatML): everything (thinking, text, tool calls)
             becomes ONE STRING in `content`, in the format the model's own system
             prompt instructs: `<think>...</think>` followed by the text and one
             `<tool_call>{...}</tool_call>` per call. Without this, the chat
             template drops everything that is not the content string.
    mistral  Mistral family; structured `tool_calls` (standard HF format).
             **Not verified** against the real chat_template of any Ministral 3
             (no training cycle has used this family yet): check it against the
             real tokenizer before the first training run, as was done here for
             hermes/SmolLM3.

`arguments` comes out as a dict; for hermes it is turned into JSON on the spot (the
chat template does not apply `| tojson` to plain text); mistral keeps the dict for
the model's own chat template to serialize. Whatever talks to OpenAI-compatible APIs
(eval/runner.py) serializes at send time.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

TEMPLATES = ("hermes", "mistral")

MISTRAL_ID_LEN = 9

# Fixed framing characters SmolLM3's chat_template (hermes) puts around the tool
# definitions. Measured from the real chat_template.jinja (2026-07-07). Override with
# the ALAMBIQUE_TOOL_FRAMING_CHARS environment variable for sensitivity tests.
TOOL_MENU_FRAMING_CHARS = int(os.environ.get("ALAMBIQUE_TOOL_FRAMING_CHARS", "390"))


def _call_id(original: str, template: str, ordinal: int) -> str:
    original = original or f"call_{ordinal}"
    if template == "mistral":
        return hashlib.sha256(original.encode("utf-8")).hexdigest()[:MISTRAL_ID_LEN]
    return original


def _image_placeholder(block: dict[str, Any]) -> str:
    """`image` blocks (MCP screenshots, pasted images) become a marker.

    Base64 is not training text: on a real store a design-tool screenshot has a median
    of ~107k chars of json.dumps, which would enter the window whole as noise (or, via
    the segmentation budget, push out all useful context). The marker keeps the fact
    that there was an image, which is what a small model without vision can learn to
    take into account."""
    source = block.get("source")
    media = source.get("media_type", "") if isinstance(source, dict) else ""
    return f"[image: {media}]" if media else "[image]"


def _result_text(content: Any) -> str:
    """tool_result.content may be a string or a list of blocks; flattened to text."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
        elif block.get("type") == "image":
            parts.append(_image_placeholder(block))
        else:
            parts.append(json.dumps(block, ensure_ascii=False))
    return "\n".join(parts)


def _assistant(content: list[dict[str, Any]], template: str, id_map: dict[str, str]) -> dict:
    thinking: list[str] = []
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for block in content:
        kind = block.get("type")
        if kind == "thinking":
            thinking.append(block.get("thinking", ""))
        elif kind == "text":
            texts.append(block.get("text", ""))
        elif kind == "tool_use":
            call_id = _call_id(block.get("id", ""), template, len(id_map))
            id_map[block.get("id", "")] = call_id
            calls.append(
                {
                    "id": call_id,
                    "name": block.get("name", ""),
                    "arguments": block.get("input") or {},
                }
            )

    if template == "hermes":
        return _assistant_hermes(thinking, texts, calls)

    message: dict[str, Any] = {"role": "assistant", "content": "\n\n".join(t for t in texts if t)}
    if calls:
        message["tool_calls"] = [
            {
                "id": c["id"],
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for c in calls
        ]
    return message


def _assistant_hermes(thinking: list[str], texts: list[str], calls: list[dict[str, Any]]) -> dict:
    """Real ChatML/hermes format: everything inside `content`, as a string.

    reasoning_mode `/think` is the default of SmolLM3's chat_template when
    `enable_thinking=False` is not passed, so every turn gets a `<think>` block (empty
    if no thinking was captured), the same as the template inserts on its own in
    `/no_think`. One `<tool_call>` per call, in order: the format the model's system
    prompt instructs.
    """
    parts = ["<think>\n" + "\n".join(t for t in thinking if t) + "\n</think>"]
    body = "\n\n".join(t for t in texts if t)
    if body:
        parts.append(body)
    for call in calls:
        call_obj = {"name": call["name"], "arguments": call["arguments"]}
        call_json = json.dumps(call_obj, ensure_ascii=False)
        parts.append(f"<tool_call>\n{call_json}\n</tool_call>")
    return {"role": "assistant", "content": "\n".join(parts)}


def translate(messages: list[dict[str, Any]], template: str) -> list[dict[str, Any]]:
    """Convert alambique-blocks-v1 messages into the target model's HF format.

    `thinking` becomes `<think>...</think>` in `content` (hermes); see
    `_assistant_hermes`. In `mistral` it is still dropped: we have not verified whether
    that family's chat template has an equivalent convention. Blocks of any other
    unknown type are dropped. An orphan tool_result (no preceding tool_use, e.g. an
    interaction cut in the middle) gets an id derived from its own tool_use_id, keeping
    the pair consistent.
    """
    if template not in TEMPLATES:
        raise ValueError(f"template {template!r} is not one of {TEMPLATES}")
    id_map: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if not isinstance(content, list):
            out.append({"role": role, "content": content if isinstance(content, str) else ""})
            continue
        if role == "assistant":
            out.append(_assistant(content, template, id_map))
            continue
        # user/system as blocks: tool_results become `tool` messages; the remaining text
        # stays a message of the original role, in block order.
        texts: list[str] = []
        for block in content:
            kind = block.get("type")
            if kind == "text":
                texts.append(block.get("text", ""))
            elif kind == "image":
                texts.append(_image_placeholder(block))
            elif kind == "tool_result":
                original = block.get("tool_use_id", "")
                call_id = id_map.get(original) or _call_id(original, template, len(id_map))
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": _result_text(block.get("content")),
                    }
                )
        if texts:
            out.append({"role": role, "content": "\n\n".join(t for t in texts if t)})
    return out


def window_target_tool(window: list[dict[str, Any]]) -> str | None:
    """Target tool name of a segmented window (alambique-blocks-v1 format).

    The target of `segment_tool_windows` is always the LAST message (the assistant turn
    with a tool_use). Returns the name of its first call, or None for windows without a
    tool target (chat interactions, which come back whole). Feeds the per-class
    telemetry in the run's provenance: whether to rebalance should come from the
    measured distribution, not from assumptions (measured on 2026-07-09, the real mix
    was Edit 26% / Bash 22% / Read 21%).
    """
    if not window:
        return None
    last = window[-1]
    content = last.get("content")
    if last.get("role") != "assistant" or not isinstance(content, list):
        return None
    for block in content:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            return block.get("name") or None
    return None


def has_tool_calls(messages: list[dict[str, Any]]) -> bool:
    """True if any translated message contains tool calls (the basis of oversampling).

    Covers both formats: structured `tool_calls` (mistral) and `<tool_call>` embedded in
    `content` (hermes; see `_assistant_hermes`).
    """
    for m in messages:
        if m.get("tool_calls"):
            return True
        content = m.get("content")
        if isinstance(content, str) and "<tool_call>" in content:
            return True
    return False


_JSON_TYPES = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def reconstruct_tools(blocks_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Minimal tool definitions from the calls observed in the interaction.

    Fallback when the real menu was not captured (JSONL collector interactions, which
    store no schemas). Name + union of the argument keys seen, in OpenAI function
    format, the same the proxy captures and the model's chat template consumes. Used by
    both the eval suite and distill, so training and eval condition the model on the
    same menu.
    """
    seen: dict[str, dict[str, str]] = {}
    for msg in blocks_messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                props = seen.setdefault(block.get("name", ""), {})
                for key, value in (block.get("input") or {}).items():
                    props.setdefault(key, _JSON_TYPES.get(type(value), "string"))
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Tool observed in real use: {name}",
                "parameters": {
                    "type": "object",
                    "properties": {k: {"type": t} for k, t in props.items()},
                },
            },
        }
        for name, props in sorted(seen.items())
        if name
    ]


# Segmentation for tool calling. Real agentic tasks go far beyond the training budget
# (median ~7k tokens; `cuda-6gb` trains at 2048), and the target, the tool call, sits
# at the end and is truncated out of the training text: the model learns whatever is
# at token ~2048, not the call. Instead of ONE example per interaction we emit ONE per
# DECISION POINT: every assistant turn with a tool call becomes a target, with the
# system/menu plus the recent turns that fit in a window. A task with N calls becomes
# N examples, each with its target intact.
#
# The budget is in characters because the real tokenizer only exists in
# train_qlora.py (preparation is dependency-light and testable without the training
# libraries). It is a rough guard against absurd windows; the EXACT guarantee that the
# target survives is left truncation in the trainer (train_qlora.py), which cuts the
# oldest context, never the end.
CHARS_PER_TOKEN = 3  # conservative (real ~3.5-4): underestimating => smaller window => headroom


def _content_chars(content: Any) -> int:
    """Size of the content AS IT BECOMES training text: `image` blocks count as their
    placeholder (not the base64) and a tool_result counts its inside; otherwise a
    screenshot (~107k chars) blows the budget and pushes useful context out of the
    window, even though the translation never includes the base64.

    `thinking` blocks count the reasoning text, which is what `translate` puts inside
    `<think>`. The encrypted `signature` (~1.6k characters) never reaches training;
    counting it removed the context from 24% of proxy windows, whose thinking is empty."""
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for block in content:
            if not isinstance(block, dict):
                total += len(json.dumps(block, ensure_ascii=False))
            elif block.get("type") == "image":
                total += len(_image_placeholder(block))
            elif block.get("type") == "tool_result":
                total += _content_chars(block.get("content"))
            elif block.get("type") == "thinking":
                total += len(block.get("thinking") or "")
            else:
                total += len(json.dumps(block, ensure_ascii=False))
        return total
    return len(json.dumps(content, ensure_ascii=False)) if content else 0


def _turn_is_tool_call(msg: dict[str, Any]) -> bool:
    if msg.get("role") != "assistant":
        return False
    content = msg.get("content")
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") == "tool_use" for b in content
    )


def segment_tool_windows(
    messages: list[dict[str, Any]],
    seq_len: int,
    tools: list[dict] | None = None,
) -> list[list[dict[str, Any]]]:
    """One window per tool-call decision point (alambique-blocks-v1 format).

    For every assistant turn containing a `tool_use`, returns a window = the leading
    `system` messages (the tool menu lives there) + the most recent turns that fit in
    the budget, ending AT the tool-call turn (the target). The target always goes in,
    even if it alone exceeds the budget: left truncation in the trainer guarantees it
    survives.

    The budget also accounts for the tool menu (`tools`), which the chat template
    injects into the system message at training time. If it is not passed, it is
    assumed to be 0 (a bigger window, at the risk of the menu being cut by left
    truncation).

    Interactions without any `tool_use` come back whole (a single window):
    segmentation is only for tool calling; plain chat follows the normal path.

    Deliberate trade-off (2026-07-07): the FINAL text turn of a tool interaction (the
    "done, here is the answer" after the last tool_result) does not become an example
    of its own; only turns that emit a tool call are targets. Finishing behaviour is
    still covered by interactions without tools and by oversampling.
    """
    tool_turns = [i for i, m in enumerate(messages) if _turn_is_tool_call(m)]
    if not tool_turns:
        return [messages]

    lead = 0
    while lead < len(messages) and messages[lead].get("role") == "system":
        lead += 1
    system_msgs = messages[:lead]
    system_chars = sum(_content_chars(m.get("content")) for m in system_msgs)

    tool_chars = 0
    if tools:
        per_tool = sum(len(json.dumps(t, ensure_ascii=False)) + 1 for t in tools)
        tool_chars = TOOL_MENU_FRAMING_CHARS + per_tool

    budget_total = seq_len * CHARS_PER_TOKEN

    windows: list[list[dict[str, Any]]] = []
    for target in tool_turns:
        budget = budget_total - system_chars - tool_chars
        picked: list[dict[str, Any]] = []
        for j in range(target, lead - 1, -1):  # from the target backwards
            chars = _content_chars(messages[j].get("content"))
            if picked and chars > budget:  # the target (first iteration) always goes in
                break
            budget -= chars
            picked.append(messages[j])
        picked.reverse()
        windows.append(system_msgs + picked)
    return windows
