import pytest

from alambique.dataset.templates import (
    MISTRAL_ID_LEN,
    has_tool_calls,
    segment_tool_windows,
    translate,
)


def _is_tool_turn(msg):
    return (
        msg.get("role") == "assistant"
        and isinstance(msg.get("content"), list)
        and any(b.get("type") == "tool_use" for b in msg["content"])
    )


BLOCKS = [
    {"role": "system", "content": "you are an assistant"},
    {"role": "user", "content": "list the files and explain"},
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "listing them"},
            {"type": "tool_use", "id": "toolu_01ABC", "name": "Bash", "input": {"command": "ls"}},
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_01ABC", "content": "a.py\nb.py"},
            {"type": "text", "text": "only the .py files matter"},
        ],
    },
    {"role": "assistant", "content": [{"type": "text", "text": "they are a.py and b.py"}]},
]


def test_hermes_translation_shape():
    # real hermes (tested against SmolLM3's chat_template, 2026-07-06): structured
    # tool_calls do not survive the chat template, so they become a <tool_call> embedded
    # in content, together with <think> (empty here: no thinking was captured).
    out = translate(BLOCKS, "hermes")
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool", "user", "assistant"]
    assert "tool_calls" not in out[2]
    assert out[2]["content"] == (
        "<think>\n\n</think>\n"
        "listing them\n"
        '<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>'
    )
    assert out[3] == {"role": "tool", "tool_call_id": "toolu_01ABC", "content": "a.py\nb.py"}
    assert out[4] == {"role": "user", "content": "only the .py files matter"}
    assert out[5] == {"role": "assistant", "content": "<think>\n\n</think>\nthey are a.py and b.py"}


def test_mistral_ids_are_9_alnum_and_consistent():
    out = translate(BLOCKS, "mistral")
    call_id = out[2]["tool_calls"][0]["id"]
    assert len(call_id) == MISTRAL_ID_LEN
    assert call_id.isalnum()
    assert out[3]["tool_call_id"] == call_id  # the result points to the same id


def test_orphan_tool_result_gets_consistent_derived_id():
    msgs = [
        {"role": "user", "content": "carry on"},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_orphan", "content": "ok"}],
        },
    ]
    out = translate(msgs, "mistral")
    assert out[1]["role"] == "tool"
    assert len(out[1]["tool_call_id"]) == MISTRAL_ID_LEN


def test_tool_result_with_block_list_content_is_flattened():
    msgs = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [{"type": "text", "text": "output"}],
                }
            ],
        }
    ]
    out = translate(msgs, "hermes")
    assert out[0]["content"] == "output"


def test_tool_result_image_becomes_placeholder_not_base64():
    """A screenshot coming from a tool (an MCP design tool, etc.) arrives as an image block
    with base64, a median of ~107k chars of json.dumps on a real store. That must not
    become training text; the placeholder keeps only the fact that there was an image."""
    big = "A" * 100_000
    msgs = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [
                        {"type": "text", "text": "screenshot captured"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": big,
                            },
                        },
                    ],
                }
            ],
        }
    ]
    out = translate(msgs, "hermes")
    assert big not in out[0]["content"]
    assert "[image: image/png]" in out[0]["content"]
    assert "screenshot captured" in out[0]["content"]


def test_user_image_block_becomes_placeholder():
    """An image pasted directly by the user (an image block in the user turn) also becomes
    a marker instead of vanishing: the turn must not end up empty nor lose the fact that
    there was an image."""
    msgs = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": "zzz"},
                },
                {"type": "text", "text": "what is this?"},
            ],
        }
    ]
    out = translate(msgs, "hermes")
    assert out == [{"role": "user", "content": "[image: image/jpeg]\n\nwhat is this?"}]


def test_unknown_blocks_are_dropped():
    msgs = [
        {
            "role": "assistant",
            "content": [
                {"type": "made_up_block_type", "data": "x"},
                {"type": "text", "text": "answer"},
            ],
        }
    ]
    out = translate(msgs, "hermes")
    assert out == [{"role": "assistant", "content": "<think>\n\n</think>\nanswer"}]


def test_hermes_embeds_captured_thinking():
    msgs = [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "let me think", "signature": "opaque-sig"},
                {"type": "text", "text": "answer"},
            ],
        }
    ]
    out = translate(msgs, "hermes")
    # the opaque signature never becomes training text, only the thinking itself
    assert out == [{"role": "assistant", "content": "<think>\nlet me think\n</think>\nanswer"}]


def test_mistral_still_drops_thinking():
    """We have not verified the real chat_template of any Ministral 3 yet, so thinking is
    still dropped for that family until that check is done."""
    msgs = [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "let me think"},
                {"type": "text", "text": "answer"},
            ],
        }
    ]
    out = translate(msgs, "mistral")
    assert out == [{"role": "assistant", "content": "answer"}]


def test_string_content_passes_through():
    out = translate([{"role": "user", "content": "hi"}], "hermes")
    assert out == [{"role": "user", "content": "hi"}]


def test_unknown_template_raises():
    with pytest.raises(ValueError):
        translate(BLOCKS, "alpaca")


def test_has_tool_calls():
    assert has_tool_calls(translate(BLOCKS, "hermes"))
    assert not has_tool_calls(translate([{"role": "user", "content": "hi"}], "hermes"))


MULTI_TOOL = [
    {"role": "system", "content": "you are an assistant"},
    {"role": "user", "content": "read a.py and run the tests"},
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "a.py"}}],
    },
    {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "contents of a"}],
    },
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "t2", "name": "Bash", "input": {"cmd": "pytest"}}],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "ok"}]},
    {"role": "assistant", "content": [{"type": "text", "text": "ready"}]},
]


def test_segment_one_window_per_tool_call_decision():
    windows = segment_tool_windows(MULTI_TOOL, seq_len=4096)
    # two tool-call turns -> two windows; the final text is not a target
    assert len(windows) == 2
    assert all(_is_tool_turn(w[-1]) for w in windows)  # every window ends on its target
    # the leading system message (where the menu lives) is in every window
    assert all(w[0]["role"] == "system" for w in windows)
    # the 1st decision is Read; the 2nd is Bash, and it carries Read's result as context
    assert windows[0][-1]["content"][0]["name"] == "Read"
    assert windows[1][-1]["content"][0]["name"] == "Bash"
    assert any("contents of a" in str(m.get("content")) for m in windows[1])


def test_segment_non_tool_interaction_stays_single():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
    ]
    assert segment_tool_windows(msgs, seq_len=4096) == [msgs]


def test_segment_slides_window_dropping_old_context_but_keeps_target_and_system():
    big = "x" * 500  # old context too big for the budget
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": big},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}],
        },
    ]
    (window,) = segment_tool_windows(msgs, seq_len=1)  # tiny budget
    assert window[0]["content"] == "sys"  # system always kept
    assert _is_tool_turn(window[-1])  # the target goes in even if it exceeds the budget
    assert all(m.get("content") != big for m in window)  # old context was dropped


def test_segment_budget_counts_image_as_placeholder():
    """The window budget must see the image at the size of its placeholder, not of its
    base64; otherwise a single screenshot (~35k "tokens") pushes all useful context out
    of the next window."""
    big_image = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "A" * 100_000},
    }
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "open the design"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "mcp__design__get_screenshot", "input": {}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [big_image]}],
        },
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t2", "name": "Edit", "input": {"path": "a"}}],
        },
    ]
    windows = segment_tool_windows(msgs, seq_len=256)
    assert len(windows) == 2
    # the Edit window keeps the screenshot turn AND the context before it
    last = windows[-1]
    assert any(
        isinstance(m.get("content"), list)
        and any(b.get("type") == "tool_result" for b in m["content"])
        for m in last
    )
    assert any(m.get("content") == "open the design" for m in last)


def test_segment_reserves_tool_menu_chars():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                },
            },
        },
    ]
    with_tools = segment_tool_windows(MULTI_TOOL, seq_len=128, tools=tools)
    without = segment_tool_windows(MULTI_TOOL, seq_len=128)

    for w in with_tools:
        assert w[0]["role"] == "system"
        assert _is_tool_turn(w[-1])

    assert any(len(w) < len(w2) for w, w2 in zip(with_tools, without, strict=True))
