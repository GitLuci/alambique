import json
import re
import subprocess
from pathlib import Path

import httpx

from alambique.eval import provenance, runner
from alambique.eval.suite import (
    SuiteReport,
    build_tool_suite,
    reconstruct_tools,
    score_case,
)
from alambique.train.recipes import load_catalog


def _row(rid, with_tool=True):
    messages = [{"role": "user", "content": f"task {rid}"}]
    if with_tool:
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "running it"},
                    {
                        "type": "tool_use",
                        "id": f"t-{rid}",
                        "name": "Bash",
                        "input": {"command": "pytest", "timeout": 60},
                    },
                ],
            }
        )
    else:
        messages.append({"role": "assistant", "content": "direct answer"})
    return {"id": rid, "messages": messages}


# ── suite ────────────────────────────────────────────────────────────────────


def test_build_tool_suite_selects_only_tool_cases_deterministically():
    rows = [_row("a"), _row("b", with_tool=False), _row("c")]
    suite1 = build_tool_suite(rows)
    suite2 = build_tool_suite(list(reversed(rows)))
    assert {c.interaction_id for c in suite1} == {"a", "c"}
    assert [c.interaction_id for c in suite1] == [c.interaction_id for c in suite2]
    case = suite1[0]
    assert case.expected_name == "Bash"
    assert case.expected_input == {"command": "pytest", "timeout": 60}
    assert case.messages[-1]["role"] == "user"  # context stops right before the call


def test_case_without_prior_user_prompt_is_skipped():
    row = {
        "id": "x",
        "messages": [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t", "name": "Bash", "input": {}}],
            }
        ],
    }
    assert build_tool_suite([row]) == []


def test_build_tool_suite_respects_limit():
    rows = [_row(f"r{i}") for i in range(10)]
    assert len(build_tool_suite(rows, limit=4)) == 4


def test_reconstruct_tools_unions_observed_args():
    row = _row("a")
    row["messages"].append(
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"cwd": "/tmp"}},
                {"type": "tool_use", "id": "t3", "name": "Read", "input": {"path": "a.py"}},
            ],
        }
    )
    tools = reconstruct_tools(row["messages"])
    by_name = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in tools}
    assert set(by_name) == {"Bash", "Read"}
    assert by_name["Bash"] == {
        "command": {"type": "string"},
        "timeout": {"type": "integer"},
        "cwd": {"type": "string"},
    }


def test_suite_prefers_captured_tools_over_reconstruction():
    row = _row("a")
    # real captured menu: includes a tool that was NOT called in the interaction, which
    # reconstruction by observation would never see.
    row["tools"] = [
        {"type": "function", "function": {"name": "Bash", "description": "", "parameters": {}}},
        {"type": "function", "function": {"name": "Grep", "description": "", "parameters": {}}},
    ]
    (case,) = build_tool_suite([row])
    assert {t["function"]["name"] for t in case.tools} == {"Bash", "Grep"}


def test_suite_reconstructs_tools_when_none_captured():
    (case,) = build_tool_suite([_row("a")])  # no row["tools"]
    assert [t["function"]["name"] for t in case.tools] == ["Bash"]


def test_score_case_full_match_and_variants():
    case = build_tool_suite([_row("a")])[0]
    perfect = score_case(case, "Bash", '{"command": "pytest", "timeout": 60}')
    assert perfect.passed
    wrong_tool = score_case(case, "Read", {"command": "pytest", "timeout": 60})
    assert not wrong_tool.tool_ok and wrong_tool.param_score == 1.0
    partial = score_case(case, "Bash", {"command": "pytest"})
    assert partial.tool_ok and partial.param_score == 0.5
    broken_json = score_case(case, "Bash", "{command: pytest")
    assert broken_json.tool_ok and not broken_json.json_ok
    nothing = score_case(case, None, None)
    assert not nothing.tool_ok and nothing.param_score == 0.0


def _row_long_command():
    """A case the size real cases are, not the fixture's.

    In the 103 cases of the frozen suite the expected value is 75 characters long at the
    median; `_row` above uses `pytest`, with 6. That is why the old gate passed in the test
    and gave 0.0000 in all 12 recorded runs.
    """
    cmd = "grep -rn 'param_score' --include=*.py . | grep -v .venv | head -20"
    assert len(cmd) > 60
    return {
        "id": "long",
        "messages": [
            {"role": "user", "content": "search for it"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t-long",
                        "name": "Bash",
                        "input": {"command": cmd, "timeout": 60},
                    }
                ],
            },
        ],
    }


def test_the_gate_is_structural_not_a_transcription_check():
    """The gate opens with the right executable; it does not require the line char by char."""
    case = build_tool_suite([_row_long_command()])[0]

    almost = score_case(case, "Bash", {"command": "grep -rn param_score .", "timeout": 60})
    assert almost.param_score < 1.0, "exact equality still fails, as it should"
    assert almost.param_struct == 1.0
    assert almost.passed, "the old gate returned False here, and did so on every real case"

    other_exe = score_case(case, "Bash", {"command": "rg -n param_score .", "timeout": 60})
    assert not other_exe.passed and other_exe.param_struct == 0.5

    exact = score_case(case, "Bash", dict(case.expected_input))
    assert exact.param_score == 1.0 and exact.passed

    wrong_timeout = score_case(case, "Bash", {"command": "grep -rn x .", "timeout": 5})
    assert not wrong_timeout.passed, "a non-string value still requires equality"


def test_the_exact_param_score_survives_for_published_numbers():
    case = build_tool_suite([_row("a")])[0]
    s = score_case(case, "Bash", {"command": "pytest", "timeout": 60})
    assert s.param_score == 1.0 and s.param_struct == 1.0
    assert "param_score" in SuiteReport(scores=[s]).summary()
    assert "param_struct" in SuiteReport(scores=[s]).summary()


# ── runner ───────────────────────────────────────────────────────────────────


def test_extract_tool_call_structured():
    name, args = runner.extract_tool_call(
        {"tool_calls": [{"function": {"name": "Bash", "arguments": '{"command": "ls"}'}}]}
    )
    assert name == "Bash"
    assert json.loads(args) == {"command": "ls"}


def test_extract_tool_call_hermes_text():
    content = 'ok\n<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>'
    name, args = runner.extract_tool_call({"content": content})
    assert name == "Bash"
    assert args == {"command": "ls"}


def test_per_case_keeps_the_raw_text_the_model_returned():
    """Without the raw text the answer cannot be judged later: the only way out would be to
    generate again."""
    raw = (
        "<think>\nI need to run the tests\n</think>\n<tool_call>\n"
        '{"name": "Bash", "arguments": {"command": "pytest", "timeout": 60}}\n</tool_call>'
    )

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": raw}}]})

    cases = build_tool_suite([_row("a")])
    result = runner.run_tool_suite(cases, "m", client=_mock_client(handler))
    (entry,) = result.per_case()
    assert entry["got_text"] == raw  # byte for byte, `<think>` included
    assert entry["got_name"] == "Bash"  # and extraction stays the same


def test_extract_tool_call_bare_json():
    name, args = runner.extract_tool_call(
        {"content": '{"name": "Read", "arguments": {"path": "a.py"}}'}
    )
    assert name == "Read"
    assert args == {"path": "a.py"}


def test_extract_tool_call_plain_text_is_none():
    assert runner.extract_tool_call({"content": "I do not know how to use tools"}) == (None, None)


def _mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_run_tool_suite_end_to_end_with_mock_endpoint():
    seen_payloads = []

    def handler(request):
        payload = json.loads(request.content)
        seen_payloads.append(payload)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "Bash",
                                        "arguments": '{"command": "pytest", "timeout": 60}',
                                    }
                                }
                            ]
                        }
                    }
                ]
            },
        )

    cases = build_tool_suite([_row("a"), _row("b")])
    result = runner.run_tool_suite(cases, "model-x", client=_mock_client(handler))
    summary = result.report().summary()
    assert summary == {
        "cases": 2,
        "tool_acc": 1.0,
        "json_valid": 1.0,
        "param_score": 1.0,
        "param_struct": 1.0,
        "pass": 1.0,
    }
    # the payload sent is valid OpenAI: tools present, temperature 0
    assert seen_payloads[0]["tools"][0]["function"]["name"] == "Bash"
    assert seen_payloads[0]["temperature"] == 0.0
    # per_case: one entry per case, with the menu size, the basis of the paired test
    # computed outside the package.
    per_case = result.per_case()
    assert [p["interaction_id"] for p in per_case] == [c.interaction_id for c in cases]
    assert all(p["menu_size"] == 1 and p["passed"] and p["error"] is None for p in per_case)
    assert per_case[0]["expected_name"] == per_case[0]["got_name"] == "Bash"


def test_run_tool_suite_counts_http_errors_as_failures():
    def handler(request):
        return httpx.Response(500, text="boom")

    cases = build_tool_suite([_row("a")])
    result = runner.run_tool_suite(cases, "model-x", client=_mock_client(handler))
    assert result.results[0].error
    assert result.report().summary()["pass"] == 0.0


# ── per tool class ───────────────────────────────────────────────────────────


def _case(rid, expected, tools=1):
    return runner.ToolCase(
        interaction_id=rid,
        messages=[{"role": "user", "content": rid}],
        tools=[{"type": "function", "function": {"name": f"T{i}"}} for i in range(tools)],
        expected_name=expected,
        expected_input={"command": "x"},
    )


def _result(rid, expected, got, tools=1):
    case = _case(rid, expected, tools)
    args = {"command": "x"} if got else None
    return runner.CaseResult(case, got, args, score_case(case, got, args))


def test_by_tool_groups_by_expected_name_with_n_summing_to_total():
    """One row per expected class, decreasing n (ties by name), with rare classes present,
    and the sum of n is the total number of cases."""
    res = runner.ModelSuiteResult(
        "m",
        results=[
            _result("1", "Bash", "Bash"),
            _result("2", "Bash", "Bash"),
            _result("3", "Bash", None),
            _result("4", "Write", "Write"),
            _result("5", "Read", "Bash"),
        ],
    )
    by_tool = res.by_tool()
    assert list(by_tool) == ["Bash", "Read", "Write"]
    assert [r.n for r in by_tool.values()] == [3, 1, 1]
    assert sum(r.n for r in by_tool.values()) == res.report().n == 5
    assert by_tool["Bash"].summary()["pass"] == 2 / 3
    assert by_tool["Read"].summary()["tool_acc"] == 0.0
    assert res.report().summary()["pass"] == 3 / 5  # the aggregate value does not change


def test_confusion_records_none_and_cross_errors():
    """expected -> got: an answer without a tool call becomes "(none)"; a cross error
    (expected Read, got Bash) shows up in Read's row."""
    res = runner.ModelSuiteResult(
        "m",
        results=[
            _result("1", "Bash", "Bash"),
            _result("2", "Bash", None),
            _result("3", "Read", "Bash"),
        ],
    )
    assert res.confusion() == {"Bash": {"Bash": 1, "(none)": 1}, "Read": {"Bash": 1}}
    rows = res.confusion()
    assert [sum(row.values()) for row in rows.values()] == [2, 1]  # each row sums to its class n


def test_wire_messages_serializes_tool_call_arguments():
    """Context with earlier tool calls must go on the wire as a JSON string."""
    row = _row("a")
    row["messages"].extend(
        [
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t-a", "content": "ok"}],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "ls"}}
                ],
            },
        ]
    )
    case = build_tool_suite([row])[0]  # the first call; the wire test calls chat directly
    captured = {}

    def handler(request):
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    with _mock_client(handler) as client:
        runner.chat(
            client,
            runner.DEFAULT_ENDPOINT,
            "m",
            [
                *case.messages,
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "t2",
                            "type": "function",
                            "function": {"name": "Bash", "arguments": {"command": "ls"}},
                        }
                    ],
                },
            ],
        )
    sent_call = captured["messages"][-1]["tool_calls"][0]
    assert isinstance(sent_call["function"]["arguments"], str)
    assert json.loads(sent_call["function"]["arguments"]) == {"command": "ls"}


def test_load_tasks_creates_skeleton(tmp_path):
    path = tmp_path / "tasks.yaml"
    tasks = runner.load_tasks(path)
    assert path.exists()
    assert tasks and tasks[0]["id"] == "example-1"


def test_run_tasks_side_by_side_markdown():
    def handler(request):
        payload = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": f"answer from {payload['model']}"}}]},
        )

    tasks = [{"id": "t1", "prompt": "explain X"}]
    md = runner.run_tasks(tasks, ["distilled", "base"], client=_mock_client(handler))
    assert "## t1" in md
    assert "### distilled" in md and "answer from distilled" in md
    assert "### base" in md and "answer from base" in md


# ── catalog ─────────────────────────────────────────────────────────────────


def test_default_catalog_loads_and_is_valid():
    catalog = load_catalog()
    assert len(catalog) >= 6
    for recipe in catalog.values():
        assert recipe.hf_id
        assert recipe.template in ("hermes", "mistral")
        assert recipe.profiles
    # class B must fit the CPU profile (that is the reason the class exists)
    class_b = [r for r in catalog.values() if r.model_class == "B"]
    assert class_b and all("cpu-12gb" in r.profiles for r in class_b)


# ── report provenance ───────────────────────────────────────────────────────


def _models_handler(entries, tool_call_for=("distilled",), models_status=200):
    """Fake endpoint: GET /models lists `entries`; POST answers with a tool call."""

    def handler(request):
        if request.method == "GET" and request.url.path.endswith("/models"):
            if models_status != 200:
                return httpx.Response(models_status, text="boom")
            return httpx.Response(200, json={"data": entries})
        model = json.loads(request.content)["model"]
        if model in tool_call_for:
            message = {
                "tool_calls": [
                    {
                        "function": {
                            "name": "Bash",
                            "arguments": '{"command": "pytest", "timeout": 60}',
                        }
                    }
                ]
            }
        else:
            message = {"content": "I do not know how to use tools"}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    return handler


def test_repo_commit_answers_about_this_repo_not_about_the_caller_directory(tmp_path, monkeypatch):
    """Running the eval from inside another repository must not record that repository's commit.

    That was the case with `cwd=None`: called from another folder, the function returned that
    folder's HEAD and the report recorded it as if it were Alambique's.
    """
    other = tmp_path / "other-repo"
    other.mkdir()
    (other / "a.txt").write_text("x", encoding="utf-8")
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], cwd=other, check=True)
    subprocess.run([*git, "add", "a.txt"], cwd=other, check=True)
    subprocess.run([*git, "commit", "-qm", "other"], cwd=other, check=True)
    foreign = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=other,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    monkeypatch.chdir(other)
    ours = provenance.repo_commit()

    assert ours not in (foreign, f"{foreign}-dirty")
    assert ours == provenance.repo_commit(Path(provenance.__file__).resolve().parent)


def test_run_block_records_the_endpoint_used_and_the_raw_served_entry():
    entries = [
        {"id": "alambique-cycle1b-distilled-v10", "object": "model", "quantization": "Q4_K_M"},
        {"id": "other", "object": "model"},
    ]
    block = provenance.run_block(
        endpoint="http://127.0.0.1:1234/v1",
        models=["alambique-cycle1b-distilled-v10", "not-loaded"],
        limit=200,
        dataset="v20260914-150308",
        client=_mock_client(_models_handler(entries)),
    )
    assert block["endpoint"] == "http://127.0.0.1:1234/v1"  # the effective one, not the default
    assert block["mode"] == "chat" and block["limit"] == 200
    assert block["dataset"] == "v20260914-150308"
    served = block["models"]["alambique-cycle1b-distilled-v10"]["served"]
    assert served == entries[0]  # the raw entry, without renaming any field
    # an id the server does not list is a recorded error, not silence
    assert "error" in block["models"]["not-loaded"]["served"]
    assert block["started_at"].endswith("+00:00")
    # the end belongs to whoever runs the suite: nothing has run yet here
    assert block["finished_at"] is None


def test_run_block_survives_a_broken_models_endpoint():
    """Provenance never blocks the measurement: the error becomes data, the eval goes on."""
    block = provenance.run_block(
        endpoint="http://127.0.0.1:1234/v1",
        models=["m"],
        limit=3,
        dataset="d",
        client=_mock_client(_models_handler([], models_status=500)),
    )
    assert "error" in block["models"]["m"]["served"]
    assert "500" in block["models"]["m"]["served"]["error"]


def test_run_block_carries_template_sha256_when_given():
    """In completions mode the eval renders: the served template goes along."""
    block = provenance.run_block(
        endpoint="http://e/v1",
        models=["a", "b"],
        limit=1,
        dataset="d",
        mode="completions",
        client=_mock_client(_models_handler([{"id": "a"}, {"id": "b"}])),
        template_sha256={"a": "abc", "b": "abc"},
    )
    assert block["mode"] == "completions"
    assert block["models"]["a"]["template_sha256"] == block["models"]["b"]["template_sha256"]


_CONFIG = {"context_length": 8192, "eval_batch_size": 512, "parallel": 1}


def _lmstudio_models(instances):
    """LM Studio's `GET /api/v1/models` answer: `{id: config}` of loaded models."""
    return {
        "models": [
            {"key": mid, "loaded_instances": [{"id": mid, "config": cfg}]}
            for mid, cfg in instances.items()
        ]
        + [{"key": "other", "loaded_instances": []}]
    }


def _with_load(inner, sequence):
    """Wrap a handler: `/api/v1/models` answers each item of `sequence`, in order."""
    answers = iter(sequence)

    def handler(request):
        if request.method == "GET" and request.url.path == "/api/v1/models":
            item = next(answers)
            if isinstance(item, int):
                return httpx.Response(item, text="no route")
            return httpx.Response(200, json=_lmstudio_models(item))
        return inner(request)

    return handler


def test_model_load_reads_the_loaded_instance_config_from_the_server_root():
    client = _mock_client(_with_load(lambda r: httpx.Response(500), [{"base": _CONFIG}]))
    assert provenance.model_load("http://127.0.0.1:1234/v1", "base", client) == {"config": _CONFIG}


def test_model_load_not_loaded_and_missing_route_are_different_answers():
    client = _mock_client(_with_load(lambda r: httpx.Response(500), [{}, 404]))
    assert provenance.model_load("http://e/v1", "base", client) == {"config": None}
    assert "404" in provenance.model_load("http://e/v1", "base", client)["error"]


def test_load_is_stable_accepts_a_fresh_load_and_rejects_a_change_or_a_disappearance():
    loaded, other = {"config": _CONFIG}, {"config": {**_CONFIG, "parallel": 4}}
    absent, broken = {"config": None}, {"error": "HTTPStatusError: 404"}
    assert provenance.load_is_stable(loaded, loaded)
    assert provenance.load_is_stable(absent, loaded)  # the run loaded it: a fresh instance
    assert not provenance.load_is_stable(loaded, other)  # config changed half way
    assert not provenance.load_is_stable(loaded, absent)  # unloaded half way
    assert not provenance.load_is_stable(broken, loaded)


def test_eval_cmd_records_the_load_config_of_each_model_before_and_after_its_suite(
    tmp_path, monkeypatch
):
    entries = [{"id": "distilled"}, {"id": "base"}]
    both = {"distilled": _CONFIG, "base": _CONFIG}
    result, report = _run_eval_cmd(
        tmp_path,
        monkeypatch,
        _with_load(_models_handler(entries), [both, both, both, {"distilled": _CONFIG}]),
    )
    assert result.exit_code == 0, result.output
    distilled, base = report["run"]["models"]["distilled"], report["run"]["models"]["base"]
    assert distilled["load_before"] == distilled["load_after"] == {"config": _CONFIG}
    assert distilled["load_is_stable"] is True
    # the base vanished during its own suite: it is written in the report and the terminal
    assert base["load_after"] == {"config": None}
    assert base["load_is_stable"] is False
    assert "the load of base could not be confirmed stable" in result.output


def _write_dataset(tmp_path):
    dataset_dir = tmp_path / "v20260101-000000"
    dataset_dir.mkdir()
    rows = [_row("a"), _row("b")]
    (dataset_dir / "eval.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    return dataset_dir


# Kept at import time: inside a test that calls the eval twice, `httpx.Client` is already the
# first call's double, and the second call would end up talking to the wrong handler.
_HTTPX_CLIENT = httpx.Client


def _run_eval_cmd(tmp_path, monkeypatch, handler, extra_args=()):
    from click.testing import CliRunner

    from alambique.cli import main

    monkeypatch.setattr(
        httpx, "Client", lambda *a, **kw: _HTTPX_CLIENT(transport=httpx.MockTransport(handler))
    )
    monkeypatch.setenv("ALAMBIQUE_HOME", str(tmp_path / "home"))
    dataset_dir = _write_dataset(tmp_path)
    result = CliRunner().invoke(
        main,
        [
            "eval",
            "--model",
            "distilled",
            "--base",
            "base",
            "--dataset",
            str(dataset_dir),
            "--endpoint",
            "http://127.0.0.1:1234/v1",
            "--suite",
            "tools",
            "--limit",
            "2",
            *extra_args,
        ],
    )
    reports = list((tmp_path / "home" / "evals").glob("*-tools.json"))
    assert len(reports) == 1, result.output
    return result, json.loads(reports[0].read_text(encoding="utf-8"))


def test_eval_cmd_writes_the_run_block_and_announces_the_endpoint(tmp_path, monkeypatch):
    entries = [{"id": "distilled", "object": "model"}, {"id": "base", "object": "model"}]
    result, report = _run_eval_cmd(tmp_path, monkeypatch, _models_handler(entries))
    assert result.exit_code == 0, result.output
    run = report["run"]
    assert run["endpoint"] == "http://127.0.0.1:1234/v1"
    assert run["limit"] == 2 and run["dataset"] == "v20260101-000000"
    assert run["models"]["distilled"]["served"] == entries[0]
    assert run["models"]["base"]["served"] == entries[1]
    # commit: a short hash (with `-dirty` if there are changes) or None outside a repo
    assert run["commit"] is None or re.fullmatch(r"[0-9a-f]{7,}(-dirty)?", run["commit"])
    # the report says when the run started AND when it finished
    assert run["started_at"] <= run["finished_at"]
    # (d) the terminal says what it is running against BEFORE the first case: the endpoint
    # and model lines come before the first result line.
    lines = result.output.splitlines()
    announcement = lines.index("  endpoint: http://127.0.0.1:1234/v1 · mode chat")
    assert lines[announcement + 1] == "  model distilled: distilled"
    first_result = next(i for i, ln in enumerate(lines) if ln.startswith("  distilled: "))
    assert announcement < first_result


def test_eval_cmd_keeps_working_when_models_endpoint_fails(tmp_path, monkeypatch):
    result, report = _run_eval_cmd(tmp_path, monkeypatch, _models_handler([], models_status=500))
    assert result.exit_code == 0, result.output
    assert "error" in report["run"]["models"]["distilled"]["served"]
    assert report["models"]["distilled"]["pass"] == 1.0  # the measurement came out whole


def _paired_pass(report):
    """What a paired analysis reads from the report: paired per case."""
    models = list(report["models"])
    per_case = {
        m: {p["interaction_id"]: p["passed"] for p in report["per_case"][m]} for m in models
    }
    ids = sorted(per_case[models[0]])
    return [(i, tuple(per_case[m][i] for m in models)) for i in ids]


def test_report_stays_readable_for_paired_analysis_old_and_new(tmp_path, monkeypatch):
    """(c) compatibility: no key renamed, so the same reader serves both formats."""
    entries = [{"id": "distilled"}, {"id": "base"}]
    _, new = _run_eval_cmd(tmp_path, monkeypatch, _models_handler(entries))
    old = {k: v for k, v in new.items() if k != "run"}  # the format before the run block
    assert set(new) - set(old) == {"run"}
    assert _paired_pass(new) == _paired_pass(old)
    assert _paired_pass(new) == [("a", (True, False)), ("b", (True, False))]


# ── prompt parity in the eval ───────────────────────────────────────────────

TEMPLATE_FIXTURE = Path(__file__).parent / "fixtures" / "smollm3_chat_template.jinja"


# The same decision as `_models_handler`, stated in the other mode's format: there the server
# returns structured `tool_calls`, here the model writes `<tool_call>` in the text. That pair
# is what the scoring test compares.
_HIT = '<tool_call>{"name": "Bash", "arguments": {"command": "pytest", "timeout": 60}}</tool_call>'


def _completions_handler(
    entries, prompts=None, tool_call_for=("distilled",), finish_reason=None, payloads=None
):
    """A server that only speaks `/v1/completions`, the mode in which the eval renders.

    Keeps the received prompts in `prompts` (and the whole request in `payloads`) so the test
    can check what was actually sent to the model. `finish_reason` stands in for a server that
    cut the answer at the token limit.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": entries})
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(404, text="in completions mode the eval should not hit this")
        payload = json.loads(request.content)
        if prompts is not None:
            prompts.append(payload["prompt"])
        if payloads is not None:
            payloads.append(payload)
        text = _HIT if payload["model"] in tool_call_for else "I do not know how to use tools"
        return httpx.Response(
            200, json={"choices": [{"text": text, "finish_reason": finish_reason}]}
        )

    return handler


def test_a_fixed_prompt_date_reproduces_an_old_runs_prompt(tmp_path, monkeypatch, write_gguf):
    """The date goes into `Today Date:`; reproducing a run from 17 September needs that date,
    not today's."""
    template = TEMPLATE_FIXTURE.read_text(encoding="utf-8")
    gguf = write_gguf("distilled.gguf", chat_template=template)
    prompts: list[str] = []
    result, report = _run_eval_cmd(
        tmp_path,
        monkeypatch,
        _completions_handler([{"id": "distilled"}, {"id": "base"}], prompts),
        extra_args=(
            "--mode",
            "completions",
            "--template-gguf",
            str(gguf),
            "--prompt-date",
            "2026-09-17T03:55:50+00:00",
        ),
    )
    assert result.exit_code == 0, result.output
    assert report["run"]["prompt_date"] == "2026-09-17T03:55:50+00:00"
    assert prompts and all("17 September 2026" in p for p in prompts)


def test_prompt_date_without_completions_mode_is_an_error(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from alambique.cli import main

    monkeypatch.setenv("ALAMBIQUE_HOME", str(tmp_path / "home"))
    result = CliRunner().invoke(
        main, ["eval", "--model", "m", "--prompt-date", "2026-09-17T03:55:50+00:00"]
    )
    assert result.exit_code != 0
    assert "only applies to completions mode" in result.output


def test_eval_cmd_in_completions_mode_sends_the_prompt_it_rendered(
    tmp_path, monkeypatch, write_gguf
):
    """The prompt comes from here, with the GGUF's template, not from the server."""
    template = TEMPLATE_FIXTURE.read_text(encoding="utf-8")
    gguf_d = write_gguf("distilled.gguf", chat_template=template)
    gguf_b = write_gguf("base.gguf", chat_template=template)
    entries = [{"id": "distilled"}, {"id": "base"}]
    prompts: list[str] = []
    result, report = _run_eval_cmd(
        tmp_path,
        monkeypatch,
        _completions_handler(entries, prompts),
        extra_args=(
            "--mode",
            "completions",
            "--template-gguf",
            str(gguf_d),
            "--template-gguf",
            str(gguf_b),
        ),
    )
    assert result.exit_code == 0, result.output
    assert prompts, "no /completions request received"
    # the single-quoted tool menu, the same training saw
    assert "{'type': 'function'" in prompts[0]
    assert prompts[0].endswith("<|im_start|>assistant\n")
    # and the provenance records the served template, the same for both models
    run = report["run"]
    assert run["mode"] == "completions"
    shas = {m: run["models"][m]["template_sha256"] for m in ("distilled", "base")}
    assert len(set(shas.values())) == 1
    assert f"template: sha256 {shas['distilled'][:16]}" in result.output


def test_completions_mode_scores_exactly_like_chat_mode(tmp_path, monkeypatch, write_gguf):
    """(d) the mode changes how the prompt travels, not the scoring."""
    entries = [{"id": "distilled"}, {"id": "base"}]
    chat_dir, completions_dir = tmp_path / "chat", tmp_path / "completions"
    chat_dir.mkdir()
    completions_dir.mkdir()
    _, by_chat = _run_eval_cmd(chat_dir, monkeypatch, _models_handler(entries))
    gguf = write_gguf("m.gguf", chat_template=TEMPLATE_FIXTURE.read_text(encoding="utf-8"))
    _, by_completions = _run_eval_cmd(
        completions_dir,
        monkeypatch,
        _completions_handler(entries),
        extra_args=("--mode", "completions", "--template-gguf", str(gguf)),
    )
    # the same model decision (structured tool_calls there, <tool_call> in text here) must
    # give the same score, case by case
    assert by_chat["models"] == by_completions["models"]
    assert by_chat["by_tool"] == by_completions["by_tool"]
    assert by_chat["confusion"] == by_completions["confusion"]
    assert [c["got_name"] for c in by_chat["per_case"]["distilled"]] == [
        c["got_name"] for c in by_completions["per_case"]["distilled"]
    ]


def _invoke_eval(tmp_path, monkeypatch, extra_args):
    """Invoke the eval expecting it to fail BEFORE writing a report."""
    from click.testing import CliRunner

    from alambique.cli import main

    monkeypatch.setenv("ALAMBIQUE_HOME", str(tmp_path / "home"))
    dataset_dir = _write_dataset(tmp_path)
    result = CliRunner().invoke(
        main,
        ["eval", "--model", "d", "--dataset", str(dataset_dir), "--suite", "tools", *extra_args],
    )
    assert not list((tmp_path / "home" / "evals").glob("*-tools.json")), result.output
    return result


def test_completions_mode_refuses_two_models_with_different_templates(
    tmp_path, monkeypatch, write_gguf
):
    """(b) different templates = different prompts = an unpaired comparison.

    Failing here is the point: the number would come out, look normal, and be worthless.
    """
    a = write_gguf("a.gguf", chat_template="{{ 'A' }}")
    b = write_gguf("b.gguf", chat_template="{{ 'B' }}")
    result = _invoke_eval(
        tmp_path,
        monkeypatch,
        ("--mode", "completions", "--template-gguf", str(a), "--template-gguf", str(b)),
    )
    assert result.exit_code != 0
    assert "would not be paired" in result.output
    assert "a.gguf" in result.output and "b.gguf" in result.output


def test_completions_mode_requires_a_template(tmp_path, monkeypatch):
    result = _invoke_eval(
        tmp_path,
        monkeypatch,
        (
            "--mode",
            "completions",
        ),
    )
    assert result.exit_code != 0
    assert "--template-gguf" in result.output


def test_a_template_without_completions_mode_is_a_mistake_not_a_silent_noop(
    tmp_path, monkeypatch, write_gguf
):
    gguf = write_gguf("a.gguf")
    result = _invoke_eval(tmp_path, monkeypatch, ("--template-gguf", str(gguf)))
    assert result.exit_code != 0
    assert "only makes sense with --mode completions" in result.output


class _ForbiddenClock:
    """Any clock read during rendering is the defect, not a symptom."""

    @staticmethod
    def now(tz=None):
        raise AssertionError("the render read the clock in the middle of the run")


class _MidnightClock:
    """A clock that moves forward one day on every read: midnight, on purpose.

    A real run takes ~27 min and may cross midnight; this clock makes the same happen without
    waiting 27 minutes.
    """

    _calls = 0

    @classmethod
    def now(cls, tz=None):
        from datetime import datetime as _dt
        from datetime import timedelta, timezone

        cls._calls += 1
        return _dt(2026, 9, 15, 23, 59, tzinfo=tz or timezone.utc) + timedelta(days=cls._calls)


def test_the_prompt_date_is_a_single_one_for_the_whole_run(tmp_path, monkeypatch, write_gguf):
    """`Today Date:` goes into the prompt bytes, and it must be the same for both models.

    With the date resolved per call, a run crossing midnight would give the second model a
    different prompt: the paired comparison would measure two prompts, not two models. Here
    the clock moves a day on every read; if any instant were resolved after the run started,
    the four prompts would stop being two.
    """
    from datetime import datetime as _datetime

    from alambique.eval import render

    monkeypatch.setattr(render, "datetime", _ForbiddenClock)
    monkeypatch.setattr(runner, "datetime", _MidnightClock)
    template = TEMPLATE_FIXTURE.read_text(encoding="utf-8")
    gguf = write_gguf("m.gguf", chat_template=template)
    prompts: list[str] = []
    result, report = _run_eval_cmd(
        tmp_path,
        monkeypatch,
        _completions_handler([{"id": "distilled"}, {"id": "base"}], prompts),
        extra_args=("--mode", "completions", "--template-gguf", str(gguf)),
    )
    assert result.exit_code == 0, result.output
    # 2 cases times 2 models, and only two distinct prompts: the pair exists
    assert len(prompts) == 4
    assert len(set(prompts)) == 2
    date = report["run"]["prompt_date"]
    assert date, "the date that decided the prompt bytes was not recorded"
    assert f"Today Date: {_datetime.fromisoformat(date).strftime('%d %B %Y')}" in prompts[0]


def test_the_generation_budget_goes_into_the_request_and_the_report(
    tmp_path, monkeypatch, write_gguf
):
    """(e) `max_tokens` and `stop` decide the number: whoever reads the report must see them."""
    # The value is a measurement, not a taste: 41.9% of the `eval.jsonl` cases exceed 512
    # tokens and 0% exceed 1536 (real SmolLM3-3B tokenizer, n=117).
    assert runner.MAX_TOKENS == 2048
    gguf = write_gguf("m.gguf", chat_template=TEMPLATE_FIXTURE.read_text(encoding="utf-8"))
    payloads: list[dict] = []
    result, report = _run_eval_cmd(
        tmp_path,
        monkeypatch,
        _completions_handler([{"id": "distilled"}, {"id": "base"}], payloads=payloads),
        extra_args=("--mode", "completions", "--template-gguf", str(gguf)),
    )
    assert result.exit_code == 0, result.output
    assert {p["max_tokens"] for p in payloads} == {runner.MAX_TOKENS}
    assert {tuple(p["stop"]) for p in payloads} == {runner.STOP}
    run = report["run"]
    assert run["max_tokens"] == runner.MAX_TOKENS
    assert run["stop"] == list(runner.STOP)
    assert run["valid_number"] is True
    assert f"max_tokens {runner.MAX_TOKENS}" in result.output


def test_in_chat_mode_the_budget_is_not_ours_and_the_report_does_not_invent_it(
    tmp_path, monkeypatch
):
    """In `chat` mode the server renders and truncates: recording our own number would be a lie."""
    _, report = _run_eval_cmd(
        tmp_path, monkeypatch, _models_handler([{"id": "distilled"}, {"id": "base"}])
    )
    run = report["run"]
    assert run["max_tokens"] is None
    assert run["stop"] is None
    assert run["prompt_date"] is None


def test_a_truncated_case_invalidates_the_number_and_gives_no_verdict(
    tmp_path, monkeypatch, write_gguf
):
    """(e) a cut answer is scored as a wrong decision, and truncation hits the base.

    The `<tool_call>` comes after `<think>`: cutting at the limit kills the decision before it
    appears. Since the base model thinks more, truncation favours the distilled model in the
    very comparison the gate depends on, so the run gives no verdict; it calls for a repeat
    with a larger budget.
    """
    gguf = write_gguf("m.gguf", chat_template=TEMPLATE_FIXTURE.read_text(encoding="utf-8"))
    result, report = _run_eval_cmd(
        tmp_path,
        monkeypatch,
        _completions_handler([{"id": "distilled"}, {"id": "base"}], finish_reason="length"),
        extra_args=("--mode", "completions", "--template-gguf", str(gguf)),
    )
    assert result.exit_code != 0
    assert "INVALID RUN" in result.output
    # the distilled model "got" both cases right: without the rule, this would pass the gate
    assert report["models"]["distilled"]["pass"] > report["models"]["base"]["pass"]
    assert "GATE" not in result.output
    run = report["run"]
    assert run["valid_number"] is False
    assert run["models"]["distilled"]["truncated"] == report["cases"]
    assert all(c["finish_reason"] == "length" for c in report["per_case"]["distilled"])


# ------------------------------------------------ STOP per base model (end of turn from the GGUF)

_U32_K, _STR_K, _ARR_K = 4, 8, 9


def _gguf_with_vocab(write_gguf, name, tokens, eos, eot=None):
    extra = [
        ("tokenizer.ggml.tokens", _ARR_K, (_STR_K, tokens)),
        ("tokenizer.ggml.eos_token_id", _U32_K, eos),
    ]
    if eot is not None:
        extra.append(("tokenizer.ggml.eot_token_id", _U32_K, eot))
    return write_gguf(name, chat_template=TEMPLATE_FIXTURE.read_text(encoding="utf-8"), extra=extra)


def test_the_end_of_turn_comes_from_the_gguf(write_gguf):
    from alambique.eval import gguf_template

    granite = _gguf_with_vocab(
        write_gguf, "g.gguf", ["<|start_of_role|>", "<|end_of_text|>", "x"], eos=1
    )
    assert gguf_template.read_stop_strings(granite) == ("<|end_of_text|>",)
    with_eot = _gguf_with_vocab(
        write_gguf, "e.gguf", ["<|eot_id|>", "a", "<|end_of_text|>"], eos=2, eot=0
    )
    assert gguf_template.read_stop_strings(with_eot) == ("<|end_of_text|>", "<|eot_id|>")
    # without a vocabulary (the older fixtures) nothing is invented
    assert gguf_template.read_stop_strings(write_gguf("v.gguf")) == ()


def test_each_base_models_stop_goes_into_the_request_and_the_report(
    tmp_path, monkeypatch, write_gguf
):
    """A base model without ChatML (Granite: end of turn <|end_of_text|>) must stop at ITS end
    of turn; <|im_end|> stays, because it does no harm and keeps older numbers stable."""
    gguf = _gguf_with_vocab(write_gguf, "granite.gguf", ["<|end_of_text|>", "y"], eos=0)
    payloads: list[dict] = []
    result, report = _run_eval_cmd(
        tmp_path,
        monkeypatch,
        _completions_handler([{"id": "distilled"}, {"id": "base"}], payloads=payloads),
        extra_args=("--mode", "completions", "--template-gguf", str(gguf)),
    )
    assert result.exit_code == 0, result.output
    expected = (*runner.STOP, "<|end_of_text|>")
    assert {tuple(p["stop"]) for p in payloads} == {expected}
    assert report["run"]["stop"] == list(expected)
