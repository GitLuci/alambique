"""Prompt parity between eval and training.

What these tests pin, measured on 2026-09-15: **the same chat template produces two
different prompts depending on the engine**. The `| string` filter over each tool in the
menu yields the dict's `repr` in Jinja2 (single quotes) and JSON in minja, the llama.cpp
engine LM Studio uses, and training saw single quotes because `transformers` renders with
Jinja2. It is not server configuration: it is the engine. Hence the eval renders here and
talks to `/v1/completions`.

The template versioned in `fixtures/smollm3_chat_template.jinja` is a byte-for-byte copy of
`chat_template.jinja` from snapshot `a07cc9a04f16550a088caea529712d1d335b0ac1` of
`HuggingFaceTB/SmolLM3-3B` (apache-2.0 license, per the model card),
sha256 `3e0e275a527f249670056e0078e474eadbdd007c134b4fdfae5a7b3089702814`.

To regenerate the golden file after a **deliberate** change to the render:

    python -c "from tests.test_prompt_parity import regenerate_golden; regenerate_golden()"
"""

from __future__ import annotations

import re
import struct
from datetime import datetime, timezone
from pathlib import Path

import pytest

from alambique.eval import render
from alambique.eval.gguf_template import (
    GGUFError,
    read_chat_template,
    read_metadata_string,
    template_sha256,
)

FIXTURES = Path(__file__).parent / "fixtures"
TEMPLATE_FIXTURE = FIXTURES / "smollm3_chat_template.jinja"
GOLDEN = FIXTURES / "tools_prompt.golden.prompt"

# The instant is fixed because the template calls `strftime_now`: otherwise the golden
# file would break at midnight.
NOW = datetime(2026, 9, 15, 20, 30, tzinfo=timezone.utc)

MESSAGES = [
    {"role": "user", "content": "run the test suite and tell me what broke"},
    {"role": "assistant", "content": "I will run pytest."},
    {"role": "user", "content": "now read the file alambique/eval/render.py"},
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Runs a shell command.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Reads a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        },
    },
]


def _render() -> str:
    return render.render_prompt(
        TEMPLATE_FIXTURE.read_text(encoding="utf-8"), MESSAGES, TOOLS, now=NOW
    )


def regenerate_golden() -> None:  # pragma: no cover - maintenance tool
    GOLDEN.write_text(_render(), encoding="utf-8", newline="")


# ── (a) the rendered prompt, byte for byte ──────────────────────────────────


def test_the_rendered_prompt_is_byte_for_byte_the_golden():
    """Did a single byte of the prompt change? The test fails, and the change becomes a
    decision, not an accident."""
    assert _render().encode("utf-8") == GOLDEN.read_bytes()


def test_the_tools_menu_carries_python_repr_like_training_not_json():
    """The divergence that motivated this module, pinned by a test."""
    prompt = _render()
    assert "{'type': 'function', 'function': {'name': 'Bash'" in prompt
    # what minja would produce instead, and what training never saw
    assert '"type": "function"' not in prompt


def test_the_prompt_ends_ready_for_the_model_to_answer():
    prompt = _render()
    assert prompt.endswith("<|im_start|>assistant\n")
    # `{% generation %}` (which marks the loss region in training) renders its body
    assert "I will run pytest.<|im_end|>" in prompt


def test_the_date_comes_from_the_given_instant_not_from_the_clock():
    assert "Today Date: 15 September 2026" in _render()
    other = render.render_prompt(
        TEMPLATE_FIXTURE.read_text(encoding="utf-8"),
        MESSAGES,
        TOOLS,
        now=datetime(2025, 1, 2, tzinfo=timezone.utc),
    )
    assert "Today Date: 02 January 2025" in other


def test_a_template_that_calls_raise_exception_fails_loudly():
    """Without `raise_exception` in the environment, the model's template does not even compile."""
    with pytest.raises(Exception, match="model does not support this"):
        render.render_prompt("{{ raise_exception('model does not support this') }}", MESSAGES)


def test_tojson_is_available_like_in_transformers():
    out = render.render_prompt("{{ tools[0].function.name | tojson }}", MESSAGES, TOOLS)
    assert out == '"Bash"'


# ── the template read from the GGUF itself ──────────────────────────────────

_U32, _STRING, _ARRAY = 4, 8, 9


def test_read_chat_template_walks_past_the_big_tokenizer_arrays(write_gguf):
    """The reader skips the vocabulary and scalars without materializing anything."""
    path = write_gguf(
        "model.gguf",
        chat_template="{{ 'hi' }}",
        extra=[
            ("general.architecture", _STRING, "smollm3"),
            ("general.file_type", _U32, 15),
            ("tokenizer.ggml.tokens", _ARRAY, (_STRING, [f"tok{i}" for i in range(2000)])),
            ("tokenizer.ggml.token_type", _ARRAY, (_U32, list(range(2000)))),
        ],
    )
    assert read_chat_template(path) == "{{ 'hi' }}"
    assert read_metadata_string(path, "general.architecture") == "smollm3"
    assert read_metadata_string(path, "does.not.exist") is None


def test_read_chat_template_says_which_file_has_no_template(write_gguf):
    path = write_gguf("no-template.gguf", chat_template=None)
    with pytest.raises(GGUFError, match=re.escape("no-template.gguf")):
        read_chat_template(path)


def test_a_file_that_is_not_a_gguf_is_refused(tmp_path):
    path = tmp_path / "whatever.bin"
    path.write_bytes(b"NOTGGUF" + b"\x00" * 64)
    with pytest.raises(GGUFError, match="GGUF magic"):
        read_chat_template(path)


def test_a_truncated_header_is_refused(tmp_path):
    path = tmp_path / "truncated.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<I", 3) + b"\x00\x00")
    with pytest.raises(GGUFError, match="truncated"):
        read_chat_template(path)


def test_template_sha256_is_what_tells_two_models_apart(write_gguf):
    """(b) This sha is what decides whether the comparison is paired."""
    a = write_gguf("a.gguf", chat_template="SAME")
    b = write_gguf("b.gguf", chat_template="SAME")
    c = write_gguf("c.gguf", chat_template="SAME ")  # one extra space
    assert template_sha256(read_chat_template(a)) == template_sha256(read_chat_template(b))
    assert template_sha256(read_chat_template(a)) != template_sha256(read_chat_template(c))


def test_the_real_template_fixture_is_the_one_the_docstring_names():
    """If the fixture is swapped without updating its provenance, this test says so."""
    expected = "3e0e275a527f249670056e0078e474eadbdd007c134b4fdfae5a7b3089702814"
    assert template_sha256(TEMPLATE_FIXTURE.read_text(encoding="utf-8")) == expected


def test_a_template_with_an_invalid_byte_is_refused_instead_of_becoming_a_pretty_sha(tmp_path):
    """This module produces a byte-exact sha256: patching is not acceptable.

    Decoding with `errors="replace"` would silently swap the invalid byte for U+FFFD, and
    criterion (b) would compare the sha of a text no server ever loaded: a pretty sha of a
    swapped template. An invalid byte is a bug in the file and must surface as an error.
    """
    invalid = b"{% if x %}\xff{% endif %}"  # \xff starts no UTF-8 sequence
    key = b"tokenizer.chat_template"
    body = b"GGUF" + struct.pack("<I", 3)
    body += struct.pack("<Q", 0)  # tensor_count
    body += struct.pack("<Q", 1)  # kv_count
    body += struct.pack("<Q", len(key)) + key
    body += struct.pack("<I", 8)  # STRING
    body += struct.pack("<Q", len(invalid)) + invalid
    path = tmp_path / "bad-bytes.gguf"
    path.write_bytes(body)
    # the silent patch would give a plausible, different text: that is what this guards against
    patched = invalid.decode("utf-8", errors="replace")
    assert patched.encode("utf-8") != invalid
    with pytest.raises(GGUFError, match="UTF-8"):
        read_chat_template(path)
