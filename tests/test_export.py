import json

from alambique.core.model import Interaction
from alambique.curation.pipeline import curate
from alambique.dataset.builder import export


def _interaction(text, session="s1", golden=False):
    it = Interaction(
        session_id=session,
        source_tool="claude_code",
        messages=[
            {"role": "user", "content": text},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t", "name": "Edit", "input": {"x": 1}},
                    {"type": "text", "text": f"solved: {text}"},
                ],
            },
        ],
    )
    it.golden = golden
    return it


def _rows(directory):
    out = []
    for name in ("train.jsonl", "eval.jsonl"):
        with open(directory / name, encoding="utf-8") as fh:
            out += [json.loads(line) for line in fh]
    return out


def test_export_selects_only_curated_quality(store, tmp_path):
    good = _interaction("a good task with enough context here")
    store.add_interaction(good)
    golden = _interaction("save this one", session="s2", golden=True)
    store.add_interaction(golden)
    store.tag_golden(golden.id)
    pending = _interaction("never went through curation", session="s3")

    curate(store)
    store.add_interaction(pending)  # added AFTER curation -> scrub pending

    result = export(store, out_dir=tmp_path, min_score=0.5)
    ids = {r["id"] for r in _rows(result.directory)}
    assert good.id in ids
    assert golden.id in ids  # golden goes in regardless of the cut-off
    assert pending.id not in ids  # hard rule: scrub pending never leaves

    manifest = (result.directory / "manifest.yaml").read_text(encoding="utf-8")
    assert "scrub_required: true" in manifest
    assert "golden: 1" in manifest


def test_split_is_deterministic(store, tmp_path):
    for i in range(20):
        store.add_interaction(
            _interaction(f"task number {i} with assorted details {i}", session=f"s{i}")
        )
    curate(store)
    r1 = export(store, out_dir=tmp_path / "a")
    r2 = export(store, out_dir=tmp_path / "b")
    ids1 = {r["id"] for r in _rows(r1.directory) if _in(r1.directory / "eval.jsonl", r)}
    ids2 = {r["id"] for r in _rows(r2.directory) if _in(r2.directory / "eval.jsonl", r)}
    assert ids1 == ids2  # same example, always the same side
    assert r1.train + r1.eval == 20


def _in(path, row):
    with open(path, encoding="utf-8") as fh:
        return any(json.loads(line)["id"] == row["id"] for line in fh)


def test_trailing_messages_without_reply_are_trimmed(store, tmp_path):
    it = _interaction("a task whose ending the user abandoned")
    it.messages.append({"role": "user", "content": "and one more thing..."})  # no reply
    store.add_interaction(it)
    curate(store)
    result = export(store, out_dir=tmp_path)
    (row,) = _rows(result.directory)
    assert row["messages"][-1]["role"] == "assistant"  # the example ends on its target
    assert len(row["messages"]) == 2


def test_interaction_without_any_reply_is_excluded(store, tmp_path):
    no_reply = Interaction(
        session_id="s9",
        source_tool="claude_code",
        messages=[{"role": "user", "content": "a prompt that never got any reply"}],
    )
    no_reply.golden = True  # not even golden saves an example without a target
    store.add_interaction(no_reply)
    store.tag_golden(no_reply.id)
    curate(store)
    result = export(store, out_dir=tmp_path)
    assert result.train + result.eval == 0
    manifest = (result.directory / "manifest.yaml").read_text(encoding="utf-8")
    assert "excluded_without_reply: 1" in manifest


def test_export_carries_captured_tool_definitions(store, tmp_path):
    with_tools = _interaction("a proxy interaction with a captured tool menu")
    with_tools.tools = [
        {"type": "function", "function": {"name": "Edit", "description": "", "parameters": {}}}
    ]
    store.add_interaction(with_tools)
    without_tools = _interaction("a collector interaction, no tool schemas", session="s2")
    store.add_interaction(without_tools)
    curate(store)
    result = export(store, out_dir=tmp_path)
    by_id = {r["id"]: r for r in _rows(result.directory)}
    assert by_id[with_tools.id]["tools"][0]["function"]["name"] == "Edit"
    # without captured tools, the field does not appear at all (no [] in the JSONL)
    assert "tools" not in by_id[without_tools.id]


def test_exported_get_exportable_status(store, tmp_path):
    it = _interaction("an exportable interaction with reasonable content")
    store.add_interaction(it)
    curate(store)
    export(store, out_dir=tmp_path)
    assert store.get(it.id)["status"] == "exportable"
