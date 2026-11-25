from alambique.collectors.claude_code import parser


def test_parse_is_tolerant(fixture_session):
    session = parser.parse_session_file(fixture_session)
    assert session.session_id == "sess-0001"
    assert session.project_path == "C:\\dev\\example"
    assert session.skipped_lines == 1  # non-JSON line
    types = {e.get("type") for e in session.raw_unknown}
    assert "future_event_type" in types  # kept raw
    assert "summary" in types
    # sidechain kept out of the main chain
    assert all(not e.get("isSidechain") for e in session.events)


def test_user_prompt_detection(fixture_session):
    session = parser.parse_session_file(fixture_session)
    prompts = [e for e in session.events if parser.is_user_prompt(e)]
    assert len(prompts) == 2  # tool_results do not count


def test_normalize_tool_blocks(fixture_session):
    session = parser.parse_session_file(fixture_session)
    tool_use_event = session.events[1]
    msg = parser.normalize_message(tool_use_event)
    assert msg["role"] == "assistant"
    kinds = [b["type"] for b in msg["content"]]
    assert kinds == ["text", "tool_use"]
    assert msg["content"][1]["name"] == "Read"


def test_normalize_flattens_tool_result(fixture_session):
    session = parser.parse_session_file(fixture_session)
    result_event = session.events[2]
    msg = parser.normalize_message(result_event)
    block = msg["content"][0]
    assert block["type"] == "tool_result"
    assert "strptime" in block["content"]


def test_normalize_preserves_thinking_block():
    event = {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "let me think", "signature": "opaque-sig"},
                {"type": "text", "text": "answer"},
            ],
        },
    }
    msg = parser.normalize_message(event)
    assert msg["content"][0] == {
        "type": "thinking",
        "thinking": "let me think",
        "signature": "opaque-sig",
    }


def test_normalize_drops_empty_thinking_block():
    event = {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "   "},
                {"type": "text", "text": "answer"},
            ],
        },
    }
    msg = parser.normalize_message(event)
    assert [b["type"] for b in msg["content"]] == ["text"]
