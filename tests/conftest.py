import struct
from pathlib import Path

import pytest

from alambique.core.model import Interaction
from alambique.core.store import Store
from alambique.curation.pipeline import curate
from alambique.dataset.builder import export
from alambique.train.recipes import load_catalog

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_session() -> Path:
    return FIXTURES / "session_basic.jsonl"


@pytest.fixture
def store(tmp_path: Path) -> Store:
    with Store(tmp_path / "test.db") as s:
        yield s


# ── Synthetic GGUF ───────────────────────────────────────────────────────────
# Real GGUFs have gigabytes of tensors; the reader only touches the header, so the
# test writes a real header and no tensors.

_U32, _STRING, _ARRAY = 4, 8, 9


def _gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_value(kind: int, value) -> bytes:
    if kind == _STRING:
        return _gguf_string(value)
    if kind == _U32:
        return struct.pack("<I", value)
    if kind == _ARRAY:
        elem, items = value
        head = struct.pack("<I", elem) + struct.pack("<Q", len(items))
        return head + b"".join(_gguf_value(elem, item) for item in items)
    raise ValueError(f"type not covered by the fixture: {kind}")


@pytest.fixture
def write_gguf(tmp_path: Path):
    """`write_gguf(name, chat_template=..., extra=[...])` -> path of the file.

    `extra` are `(key, type, value)` pairs written BEFORE the template, so the reader
    really has to skip them (vocabulary string arrays, scalars).
    """

    def _write(name: str, *, chat_template: str | None = "{{ 'hi' }}", extra=(), version: int = 3):
        kvs = list(extra)
        if chat_template is not None:
            kvs.append(("tokenizer.chat_template", _STRING, chat_template))
        body = b"GGUF" + struct.pack("<I", version)
        body += struct.pack("<Q", 0)  # tensor_count
        body += struct.pack("<Q", len(kvs))
        for key, kind, value in kvs:
            body += _gguf_string(key) + struct.pack("<I", kind) + _gguf_value(kind, value)
        path = tmp_path / name
        path.write_bytes(body)
        return path

    return _write


# Shared by test_distill and test_accelerator.
@pytest.fixture
def recipe():
    return load_catalog()["qwen3-8b"]


@pytest.fixture
def dataset_dir(store, tmp_path):
    """A real export (full pipeline) with one example with tools and several without."""
    with_tools = Interaction(
        session_id="s-tools",
        source_tool="claude_code",
        messages=[
            {"role": "user", "content": "run the project tests"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"cmd": "pytest"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "58 passed"}],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "all green"}]},
        ],
    )
    store.add_interaction(with_tools)
    for i in range(6):
        store.add_interaction(
            Interaction(
                session_id=f"s{i}",
                source_tool="claude_code",
                messages=[
                    {"role": "user", "content": f"assorted question number {i} with context"},
                    {"role": "assistant", "content": f"detailed answer {i}"},
                ],
            )
        )
    curate(store)
    # eval_pct=0: ids are random uuids and the split is by hash; with an active eval,
    # the example with tools could land in the held-out set and make tests flaky.
    result = export(store, out_dir=tmp_path / "exports", eval_pct=0)
    return result.directory
