from alambique.collectors.claude_code import collector, parser


def test_segmentation_by_user_prompt(fixture_session):
    session = parser.parse_session_file(fixture_session)
    interactions = collector.segment_session(session)
    assert len(interactions) == 2  # two real prompts

    first = interactions[0]
    assert first.source_tool == "claude_code"
    assert first.session_id == "sess-0001"
    assert first.project_path == "C:\\dev\\example"
    assert first.model_used == "claude-fable-5"
    assert first.timestamp == "2026-07-01T14:00:00.000Z"
    # agentic trace preserved: tool_use and tool_result present
    kinds = {
        b["type"] for m in first.messages if isinstance(m["content"], list) for b in m["content"]
    }
    assert {"tool_use", "tool_result"} <= kinds


def test_ingest_is_idempotent(store, fixture_session):
    r1 = collector.ingest_session(store, fixture_session)
    r2 = collector.ingest_session(store, fixture_session)
    assert r1.interactions_created == 2
    assert r2.interactions_created == 0
    assert r2.duplicates == 2
    assert store.stats()["total_interactions"] == 2


def test_ingested_is_searchable(store, fixture_session):
    collector.ingest_session(store, fixture_session)
    hits = store.search("timezone")
    assert hits and hits[0]["source_tool"] == "claude_code"


def test_discover_sessions(tmp_path):
    projects = tmp_path / "projects"
    (projects / "proj-a").mkdir(parents=True)
    (projects / "proj-a" / "sess1.jsonl").write_text("{}", encoding="utf-8")
    (projects / "proj-a" / "ignored.txt").write_text("x", encoding="utf-8")
    found = collector.discover_sessions(projects)
    assert [p.name for p in found] == ["sess1.jsonl"]
