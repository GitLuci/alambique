"""Proxy cleanup: what the Claude Code harness injects is not teaching material."""

import json

import yaml

from alambique.core.model import Interaction
from alambique.curation.pipeline import curate
from alambique.dataset import harness, templates
from alambique.dataset.builder import export
from alambique.eval.suite import _first_tool_call_case
from alambique.train.distill import prepare_run
from alambique.train.recipes import load_catalog

PREFIX = (
    "You are Claude Code...\n" + "rules " * 3000 + "\nPrimary working directory: C:/p/alambique\n"
    "Platform: win32\nShell: PowerShell (primary)\n"
)
CLASSIFIER = "## Threat Model\n...\n## Classification Process\n" + "x" * 5000


def _agent():
    return [
        {"role": "system", "content": PREFIX},
        {"role": "system", "content": "Today's date is 2026-09-25."},
        {
            "role": "user",
            "content": "<system-reminder>\nCodebase and user instructions are shown below.\n"
            + "CLAUDE " * 500
            + "\n</system-reminder>\nfix the parser",
        },
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "let me look"},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": "a.py\n<system-reminder>\nNote: C:/x changed\n</system-reminder>",
                }
            ],
        },
        {"role": "system", "content": "<total_tokens>999 tokens left</total_tokens>"},
        {"role": "system", "content": "Another Claude session sent a message: review the PR"},
        {
            "role": "user",
            "content": "<system-reminder>\n[SYSTEM NOTIFICATION - NOT USER INPUT] task x finished\n"
            "</system-reminder>\ncarry on",
        },
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t2", "name": "Read", "input": {"file_path": "a.py"}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "ok"}],
        },
        {"role": "assistant", "content": "done"},
    ]


def _big_menu():
    return [
        {
            "type": "function",
            "function": {"name": f"t{i}", "description": "d " * 400, "parameters": {}},
        }
        for i in range(57)
    ]


def test_classifier_needs_both_anchors_and_a_single_one_is_counted_apart():
    single = [{"role": "system", "content": "## Classification Process\n"}]
    assert harness.is_permission_classifier([{"role": "system", "content": CLASSIFIER}])
    assert not harness.is_permission_classifier(single) and harness.has_single_anchor(single)
    assert not harness.is_permission_classifier(_agent())


def test_cleaning_swaps_the_prefix_drops_the_harness_and_keeps_the_inter_agent_record():
    clean = harness.clean_proxy(_agent())
    text = json.dumps(clean, ensure_ascii=False)
    assert clean[0] == {
        "role": "system",
        "content": "Coding agent. cwd: C:/p/alambique; platform: win32; "
        "shell: PowerShell (primary).",
    }
    for gone in ("rules", "Today's date", "CLAUDE", "Note: C:", "total_tokens"):
        assert gone not in text, gone
    for kept in (
        "Another Claude session",
        "[SYSTEM NOTIFICATION",
        "fix the parser",
        "carry on",
        "let me look",
    ):
        assert kept in text, kept
    # every decision (tool_use) stays, in the same order
    calls = [
        b["name"]
        for m in clean
        if isinstance(m["content"], list)
        for b in m["content"]
        if b.get("type") == "tool_use"
    ]
    assert calls == ["Bash", "Read"]


def test_a_big_menu_keeps_only_the_names_and_all_of_them():
    menu = _big_menu()
    assert [t["function"] for t in harness.compact_menu(menu)] == [
        {"name": f"t{i}"} for i in range(57)
    ]
    small = [{"type": "function", "function": {"name": "Bash"}}]
    assert harness.compact_menu(small) is small


def test_rows_that_are_not_proxy_pass_through_untouched():
    row = {"source_tool": "claude_code", "messages": _agent(), "tools": _big_menu()}
    msgs, tools = harness.prepare(row)
    assert msgs is row["messages"] and tools is row["tools"]
    assert (
        harness.prepare(
            {"source_tool": "proxy", "messages": [{"role": "system", "content": CLASSIFIER}]}
        )
        is None
    )


def test_the_thinking_signature_does_not_count_against_the_window_budget():
    """The proxy receives redacted thinking: empty text and an encrypted signature that
    `translate` never puts into training. Counting it removed the context from windows."""

    def turn(k, thought=""):
        return {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": thought, "signature": "s" * 1600},
                {"type": "tool_use", "id": f"t{k}", "name": "Bash", "input": {"command": "ls"}},
            ],
        }

    assert templates._content_chars(turn(0)["content"]) == templates._content_chars(
        [turn(0)["content"][1]]
    )
    assert templates._content_chars(turn(0, "think")["content"]) == 5 + templates._content_chars(
        [turn(0)["content"][1]]
    )
    msgs = [{"role": "user", "content": "fix it"}]
    for k in range(4):
        msgs += [
            turn(k),
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"t{k}", "content": "ok"}],
            },
        ]
    # 1,024 tokens x 3 = 3,072 characters: with the signature counted (4 x 1,600), the last
    # window did not carry the whole conversation; without it, it does.
    last = templates.segment_tool_windows(msgs, 1024)[-1]
    assert last[0] == {"role": "user", "content": "fix it"}


def _export(store, tmp_path):
    store.add_interaction(
        Interaction(session_id="p1", source_tool="proxy", messages=_agent(), tools=_big_menu())
    )
    store.add_interaction(
        Interaction(
            session_id="p2",
            source_tool="proxy",
            messages=[
                {"role": "system", "content": CLASSIFIER},
                {"role": "user", "content": "classify"},
                {"role": "assistant", "content": "ALLOW"},
            ],
        )
    )
    report = curate(store)
    return report, export(store, out_dir=tmp_path / "exports", eval_pct=0).directory


def test_curation_marks_and_export_excludes_the_classifier(store, tmp_path):
    report, d = _export(store, tmp_path)
    assert report.harness_calls == 1
    signals = [
        json.loads(r[0])
        for r in store.conn.execute("SELECT signals FROM interactions WHERE session_id='p2'")
    ]
    assert signals and all(s.get("harness_call") == "permission_classifier" for s in signals)
    manifest = yaml.safe_load((d / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["counts"]["excluded_permission_classifier"] == 1
    lines = (d / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and "classify" not in lines[0]


def test_training_and_eval_see_the_same_conversation_and_the_same_menu(store, tmp_path):
    _, d = _export(store, tmp_path)
    row = json.loads((d / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    case = _first_tool_call_case(row)
    prep = prepare_run(d, load_catalog()["smollm3-3b"], "cuda-12gb", runs_dir=tmp_path / "runs")
    window = json.loads(
        (prep.directory / "data" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert window["tools"] == case.tools == harness.compact_menu(row["tools"])
    assert "rules" not in json.dumps(window) and "rules" not in json.dumps(case.messages)
