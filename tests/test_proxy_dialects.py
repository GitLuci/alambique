import json

from alambique.proxy import dialects


def test_sse_events_tolerant_to_garbage():
    raw = (
        "event: ping\n"
        'data: {"type": "ping"}\n\n'
        "data: not json\n\n"
        "data: [DONE]\n\n"
        'data: {"type": "ok"}\n\n'
    )
    events = dialects.sse_json_events(raw)
    assert [e["type"] for e in events] == ["ping", "ok"]


def test_with_thinking_display_injects_when_absent():
    body = {"model": "claude-opus-5", "thinking": {"type": "adaptive"}, "messages": []}
    out = json.loads(dialects.with_thinking_display(json.dumps(body).encode("utf-8")))
    assert out["thinking"] == {"type": "adaptive", "display": "summarized"}


def test_with_thinking_display_respects_explicit_choice():
    thinking = {"type": "adaptive", "display": "omitted"}
    body = {"model": "claude-opus-5", "thinking": thinking, "messages": []}
    raw = json.dumps(body).encode("utf-8")
    assert dialects.with_thinking_display(raw) == raw


def test_with_thinking_display_noop_without_thinking():
    body = {"model": "claude-opus-5", "messages": []}
    raw = json.dumps(body).encode("utf-8")
    assert dialects.with_thinking_display(raw) == raw


def test_with_thinking_display_tolerant_to_garbage():
    assert dialects.with_thinking_display(b"not json") == b"not json"


def test_normalize_anthropic_includes_system_and_response():
    request = {
        "model": "claude-sonnet-5",
        "system": "be brief",
        "messages": [{"role": "user", "content": "hi"}],
    }
    response = {
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": [
            {"type": "thinking", "thinking": "hmm", "signature": "xyz"},
            {"type": "text", "text": "hello!"},
        ],
    }
    messages, model = dialects.normalize_anthropic(request, response)
    assert model == "claude-sonnet-5"
    assert messages[0] == {"role": "system", "content": "be brief"}
    assert messages[1] == {"role": "user", "content": "hi"}
    # thinking is kept: the same treatment for the new turn and the history
    assert messages[2] == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "hmm", "signature": "xyz"},
            {"type": "text", "text": "hello!"},
        ],
    }


def test_normalize_anthropic_system_blocks():
    request = {
        "system": [{"type": "text", "text": "line 1"}, {"type": "text", "text": "line 2"}],
        "messages": [],
    }
    messages, _ = dialects.normalize_anthropic(request, {"content": []})
    assert messages[0]["content"] == "line 1\nline 2"


def test_assemble_anthropic_stream_text_and_tool_use():
    def _text_delta(text):
        delta = {"type": "text_delta", "text": text}
        return {"type": "content_block_delta", "index": 0, "delta": delta}

    def _json_delta(partial):
        delta = {"type": "input_json_delta", "partial_json": partial}
        return {"type": "content_block_delta", "index": 1, "delta": delta}

    events = [
        {"type": "message_start", "message": {"model": "claude-sonnet-5", "role": "assistant"}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        _text_delta("vou ler "),
        _text_delta("o arquivo"),
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {}},
        },
        _json_delta('{"path": '),
        _json_delta('"a.py"}'),
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
    ]
    raw = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    response = dialects.assemble_anthropic_stream(raw)
    assert response["model"] == "claude-sonnet-5"
    assert response["stop_reason"] == "tool_use"
    assert response["content"][0] == {"type": "text", "text": "vou ler o arquivo"}
    assert response["content"][1]["type"] == "tool_use"
    assert response["content"][1]["input"] == {"path": "a.py"}


def test_assemble_anthropic_stream_accumulates_thinking_and_signature():
    def _thinking_delta(text):
        delta = {"type": "thinking_delta", "thinking": text}
        return {"type": "content_block_delta", "index": 0, "delta": delta}

    def _signature_delta(sig):
        delta = {"type": "signature_delta", "signature": sig}
        return {"type": "content_block_delta", "index": 0, "delta": delta}

    events = [
        {"type": "message_start", "message": {"model": "claude-sonnet-5", "role": "assistant"}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        _thinking_delta("deixa eu pensar "),
        _thinking_delta("nisso"),
        _signature_delta("abc"),
        _signature_delta("123"),
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
    ]
    raw = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    response = dialects.assemble_anthropic_stream(raw)
    assert response["content"][0] == {
        "type": "thinking",
        "thinking": "deixa eu pensar nisso",
        "signature": "abc123",
    }


def test_normalize_openai_roles_and_tool_calls():
    request = {
        "model": "gpt-x",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "leia a.py"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "print('oi')"},
        ],
    }
    response = {
        "model": "gpt-x",
        "choices": [{"message": {"role": "assistant", "content": "o arquivo imprime oi"}}],
    }
    messages, model = dialects.normalize_openai(request, response)
    assert model == "gpt-x"
    assert messages[0] == {"role": "system", "content": "be brief"}
    tool_use = messages[2]["content"][0]
    assert tool_use == {
        "type": "tool_use",
        "id": "call_1",
        "name": "read_file",
        "input": {"path": "a.py"},
    }
    tool_result = messages[3]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == "call_1"
    assert messages[4] == {"role": "assistant", "content": "o arquivo imprime oi"}


def test_normalize_tools_anthropic_to_openai_function_shape():
    request = {
        "tools": [
            {
                "name": "read_file",
                "description": "reads a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            },
            {"type": "web_search_20250305", "name": "web_search"},  # server tool, no schema
            "garbage",  # malformed entry, ignored
            {"description": "no name"},  # no name, ignored
        ]
    }
    tools = dialects.normalize_tools("anthropic", request)
    assert [t["function"]["name"] for t in tools] == ["read_file", "web_search"]
    assert tools[0] == {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "reads a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
    # a tool without a schema gets an empty object schema, not None
    assert tools[1]["function"]["parameters"] == {"type": "object", "properties": {}}


def test_normalize_tools_openai_passthrough_and_missing():
    request = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "run",
                    "description": "runs something",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                },
            }
        ]
    }
    tools = dialects.normalize_tools("openai", request)
    assert tools[0]["function"]["name"] == "run"
    assert tools[0]["function"]["parameters"]["properties"] == {"cmd": {"type": "string"}}
    # a request without tools -> empty list (never None)
    assert dialects.normalize_tools("openai", {"messages": []}) == []


def test_assemble_openai_stream_accumulates_tool_call_arguments():
    def _chunk(delta, finish=None):
        return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    def _tc(function, call_id=None):
        tc = {"index": 0, "function": function}
        if call_id:
            tc["id"] = call_id
        return {"tool_calls": [tc]}

    events = [
        {"model": "gpt-x", **_chunk({"role": "assistant", "content": ""})},
        _chunk(_tc({"name": "read_file", "arguments": ""}, call_id="call_1")),
        _chunk(_tc({"arguments": '{"path": '})),
        _chunk(_tc({"arguments": '"a.py"}'})),
        _chunk({}, finish="tool_calls"),
    ]
    raw = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    response = dialects.assemble_openai_stream(raw)
    message = response["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["arguments"] == '{"path": "a.py"}'
    assert response["choices"][0]["finish_reason"] == "tool_calls"
    # and the reassembled shape is accepted by normalization
    messages, _ = dialects.normalize_openai({"messages": []}, response)
    assert messages[-1]["content"][0]["type"] == "tool_use"
