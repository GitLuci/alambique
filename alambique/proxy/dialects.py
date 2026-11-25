"""The two de facto dialects of the market.

Translates Anthropic Messages API and OpenAI Chat Completions requests and
responses (JSON or SSE) into the internal message format: `{role, content}` with
content as a string or a list of `text` / `tool_use` / `tool_result` blocks. The
request carries the full history (stateless APIs); the response becomes the last
assistant message.

Thinking/reasoning blocks are kept as they came. Nothing is filtered from the new
response that is not also filtered from the history: the request already re-sends
the previous turn with thinking intact when Anthropic requires it (extended
thinking + tool use), so filtering only the fresh response produced two different
captures of the same turn, one without thinking and one with it, which broke the
proxy's prefix comparison. How captured thinking is used in training is decided
in `dataset/templates.py`.
"""

from __future__ import annotations

import json
from typing import Any

DIALECTS = ("anthropic", "openai")


def with_thinking_display(request_bytes: bytes) -> bytes:
    """Inject `thinking.display: "summarized"` when the request already asks for thinking.

    By default the Anthropic API returns `display: "omitted"` (empty text, signature
    only): thinking still happens and is billed the same, only its text is missing from
    the response. `summarized` returns a readable summary (never the raw chain of
    thought, which no model exposes). It only acts when the client already asked for
    thinking and did not choose an explicit `display`: it never forces thinking on
    requests that did not ask for it, nor overrides a client choice. It never fails: an
    unreadable body or one without `thinking` comes back unchanged.
    """
    try:
        body = json.loads(request_bytes)
    except json.JSONDecodeError:
        return request_bytes
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and "display" not in thinking:
        thinking["display"] = "summarized"
        return json.dumps(body).encode("utf-8")
    return request_bytes


# ── SSE ──────────────────────────────────────────────────────────────────


def sse_json_events(raw: str) -> list[dict[str, Any]]:
    """Extract the JSON of every `data:` line of an SSE body.

    Tolerant: lines that are not JSON (e.g. OpenAI's `[DONE]`, pings) are ignored;
    the proxy must never break because of a new event type.
    """
    events: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if not payload:
            continue
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            events.append(parsed)
    return events


def assemble_anthropic_stream(raw: str) -> dict[str, Any]:
    """Reassemble a Messages API stream into the shape of a non-streamed response."""
    model: str | None = None
    stop_reason: str | None = None
    blocks: dict[int, dict[str, Any]] = {}
    partial_json: dict[int, str] = {}

    for ev in sse_json_events(raw):
        etype = ev.get("type")
        if etype == "message_start":
            model = ev.get("message", {}).get("model")
        elif etype == "content_block_start":
            idx = ev.get("index", 0)
            blocks[idx] = dict(ev.get("content_block", {}))
            partial_json[idx] = ""
        elif etype == "content_block_delta":
            idx = ev.get("index", 0)
            delta = ev.get("delta", {})
            block = blocks.setdefault(idx, {"type": "text", "text": ""})
            if delta.get("type") == "text_delta":
                block["text"] = block.get("text", "") + delta.get("text", "")
            elif delta.get("type") == "input_json_delta":
                partial_json[idx] = partial_json.get(idx, "") + delta.get("partial_json", "")
            elif delta.get("type") == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
            elif delta.get("type") == "signature_delta":
                block["signature"] = block.get("signature", "") + delta.get("signature", "")
        elif etype == "message_delta":
            stop_reason = ev.get("delta", {}).get("stop_reason") or stop_reason

    content: list[dict[str, Any]] = []
    for idx in sorted(blocks):
        block = blocks[idx]
        if block.get("type") == "tool_use" and partial_json.get(idx):
            try:
                block["input"] = json.loads(partial_json[idx])
            except json.JSONDecodeError:
                block["input"] = {"_raw": partial_json[idx]}
        content.append(block)
    return {"role": "assistant", "content": content, "model": model, "stop_reason": stop_reason}


def assemble_openai_stream(raw: str) -> dict[str, Any]:
    """Reassemble a Chat Completions stream into the shape of a non-streamed response."""
    model: str | None = None
    finish_reason: str | None = None
    text = ""
    tool_calls: dict[int, dict[str, Any]] = {}

    for ev in sse_json_events(raw):
        model = ev.get("model") or model
        for choice in ev.get("choices", []):
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta", {})
            if delta.get("content"):
                text += delta["content"]
            for tc in delta.get("tool_calls") or []:
                slot = tool_calls.setdefault(
                    tc.get("index", 0), {"id": None, "name": "", "arguments": ""}
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function", {})
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]
            finish_reason = choice.get("finish_reason") or finish_reason

    message: dict[str, Any] = {"role": "assistant", "content": text or None}
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": slot["id"],
                "type": "function",
                "function": {"name": slot["name"], "arguments": slot["arguments"]},
            }
            for _, slot in sorted(tool_calls.items())
        ]
    return {"model": model, "choices": [{"message": message, "finish_reason": finish_reason}]}


# ── Normalization to the internal model ─────────────────────────────────


def normalize_anthropic(
    request: dict[str, Any], response: dict[str, Any]
) -> tuple[list[dict[str, Any]], str | None]:
    """Messages API (request, response) -> (internal messages, model)."""
    messages: list[dict[str, Any]] = []
    system = request.get("system")
    if system:
        messages.append({"role": "system", "content": _anthropic_text(system)})
    messages.extend(request.get("messages", []))

    content = [b for b in response.get("content", []) if isinstance(b, dict)]
    messages.append({"role": "assistant", "content": content})
    return messages, response.get("model") or request.get("model")


def normalize_openai(
    request: dict[str, Any], response: dict[str, Any]
) -> tuple[list[dict[str, Any]], str | None]:
    """Chat Completions (request, response) -> (internal messages, model)."""
    messages = [_openai_message(m) for m in request.get("messages", [])]
    choices = response.get("choices") or [{}]
    messages.append(_openai_message(choices[0].get("message", {})))
    return messages, response.get("model") or request.get("model")


_EMPTY_SCHEMA = {"type": "object", "properties": {}}


def normalize_tools(dialect: str, request: dict[str, Any]) -> list[dict[str, Any]]:
    """Tool definitions from the request -> OpenAI function format.

    Each dialect's request lists the available tools; capturing them is what lets
    training and eval see the tool *menu*, not only the calls. The target is the same
    shape the eval sends and `suite.reconstruct_tools` produces,
    `{type: function, function: {name, description, parameters}}`, so the suite can use
    real definitions without branching per dialect. Anthropic exposes `input_schema`;
    OpenAI, `function.parameters`. Entries without a name (server-side tools without a
    schema, malformed items) are ignored.
    """
    raw = request.get("tools")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for tool in raw:
        if not isinstance(tool, dict):
            continue
        if dialect == "anthropic":
            name = tool.get("name")
            schema = tool.get("input_schema")
            description = tool.get("description", "")
        else:
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            name = fn.get("name")
            schema = fn.get("parameters")
            description = fn.get("description", "")
        if not name:
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description or "",
                    "parameters": schema if isinstance(schema, dict) else dict(_EMPTY_SCHEMA),
                },
            }
        )
    return out


def _anthropic_text(content: Any) -> str:
    """Anthropic system prompt: a string or a list of text blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return "" if content is None else str(content)


def _openai_message(msg: dict[str, Any]) -> dict[str, Any]:
    """An OpenAI message -> internal format (Anthropic-style blocks)."""
    role = msg.get("role", "user")
    if role in ("system", "developer"):
        return {"role": "system", "content": _openai_text(msg.get("content"))}
    if role == "tool":
        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": msg.get("tool_call_id"),
                    "content": _openai_text(msg.get("content")),
                }
            ],
        }
    if role == "assistant" and msg.get("tool_calls"):
        blocks: list[dict[str, Any]] = []
        text = _openai_text(msg.get("content"))
        if text:
            blocks.append({"type": "text", "text": text})
        for tc in msg["tool_calls"]:
            fn = tc.get("function", {})
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            blocks.append(
                {"type": "tool_use", "id": tc.get("id"), "name": fn.get("name"), "input": args}
            )
        return {"role": "assistant", "content": blocks}
    return {"role": role, "content": _openai_text(msg.get("content"))}


def _openai_text(content: Any) -> str:
    """OpenAI content: a string or a list of parts; only text parts count."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    return "" if content is None else str(content)
