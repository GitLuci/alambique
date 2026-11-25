"""End to end through the observer: fake upstream <-> proxy <-> httpx client.

The capture milestone: a bring-your-own-key tool session captured through the proxy end
to end, here against a canned local upstream.
"""

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from alambique.core.store import Store
from alambique.proxy.server import ProxyServer

API_KEY = "sk-ant-secret-test-key-000000000"

ANTHROPIC_RESPONSE = {
    "id": "msg_01",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5",
    "content": [{"type": "text", "text": "model answer"}],
    "stop_reason": "end_turn",
}


def _sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def _text_delta(text):
    return {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": text},
    }


ANTHROPIC_SSE = _sse(
    [
        {"type": "message_start", "message": {"model": "claude-sonnet-5", "role": "assistant"}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        _text_delta("hello "),
        _text_delta("world"),
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        {"type": "message_stop"},
    ]
)

OPENAI_RESPONSE = {
    "id": "chatcmpl-1",
    "model": "gpt-x",
    "choices": [
        {
            "index": 0,
            "message": {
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
            "finish_reason": "tool_calls",
        }
    ],
}


class _FakeUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        self._respond()

    def do_GET(self):
        self._respond()

    def log_message(self, *args):
        pass

    def _respond(self):
        length = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(length) if length else b""
        self.server.requests.append((self.path, dict(self.headers), body))
        status, ctype, payload = self.server.responses.get(
            self.path.split("?")[0], (404, "application/json", b"{}")
        )
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class FakeUpstream(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _FakeUpstreamHandler)
        self.requests = []
        self.responses = {}


@pytest.fixture
def upstream():
    server = FakeUpstream()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def proxy(upstream, tmp_path):
    base = f"http://127.0.0.1:{upstream.server_address[1]}"
    server = ProxyServer(
        0,  # ephemeral port
        anthropic_upstream=base,
        openai_upstream=base,
        db_path=tmp_path / "proxy.db",
        quiet=True,
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def _proxy_url(proxy, path):
    return f"http://127.0.0.1:{proxy.port}{path}"


def _wait_interactions(db_path, n, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        with Store(db_path) as store:
            items = store.list_interactions(source_tool="proxy")
            if len(items) >= n:
                return items
        time.sleep(0.05)
    raise AssertionError(f"expected {n} interaction(s) captured through the proxy")


def _anthropic_request(user_text="what is the capital?"):
    return {
        "model": "claude-sonnet-5",
        "max_tokens": 100,
        "system": "be brief",
        "messages": [{"role": "user", "content": user_text}],
    }


def test_anthropic_passthrough_and_capture(upstream, proxy):
    upstream.responses["/v1/messages"] = (
        200,
        "application/json",
        json.dumps(ANTHROPIC_RESPONSE).encode(),
    )
    resp = httpx.post(
        _proxy_url(proxy, "/v1/messages"),
        json=_anthropic_request(),
        headers={"x-api-key": API_KEY, "anthropic-version": "2023-06-01"},
    )
    # intact passthrough: the client sees exactly the upstream response
    assert resp.status_code == 200
    assert resp.json() == ANTHROPIC_RESPONSE
    # the upstream received the key (forwarded), the original request and path
    path, headers, body = upstream.requests[0]
    assert path == "/v1/messages"
    assert headers.get("x-api-key") == API_KEY
    assert json.loads(body) == _anthropic_request()

    (it,) = _wait_interactions(proxy.db_path, 1)
    assert it["source_tool"] == "proxy"
    assert it["model_used"] == "claude-sonnet-5"
    assert it["messages"][0] == {"role": "system", "content": "be brief"}
    assert it["messages"][-1]["content"] == [{"type": "text", "text": "model answer"}]


def test_anthropic_sse_passthrough_and_reassembly(upstream, proxy):
    upstream.responses["/v1/messages"] = (200, "text/event-stream", ANTHROPIC_SSE.encode())
    resp = httpx.post(
        _proxy_url(proxy, "/v1/messages"),
        json={**_anthropic_request("say hello"), "stream": True},
        headers={"x-api-key": API_KEY},
    )
    # the stream arrives byte for byte identical to what the upstream emitted
    assert resp.text == ANTHROPIC_SSE

    (it,) = _wait_interactions(proxy.db_path, 1)
    assert it["signals"] == {"dialect": "anthropic", "stream": True}
    assert it["messages"][-1]["content"] == [{"type": "text", "text": "hello world"}]


def test_openai_tool_calls_normalized(upstream, proxy):
    upstream.responses["/v1/chat/completions"] = (
        200,
        "application/json",
        json.dumps(OPENAI_RESPONSE).encode(),
    )
    request = {
        "model": "gpt-x",
        "messages": [{"role": "user", "content": "read a.py"}],
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
    }
    resp = httpx.post(
        _proxy_url(proxy, "/v1/chat/completions"),
        json=request,
        headers={"authorization": f"Bearer {API_KEY}"},
    )
    assert resp.json() == OPENAI_RESPONSE

    (it,) = _wait_interactions(proxy.db_path, 1)
    assert it["signals"]["dialect"] == "openai"
    tool_use = it["messages"][-1]["content"][0]
    assert tool_use["type"] == "tool_use"
    assert tool_use["input"] == {"path": "a.py"}


def test_prefix_dedup_end_to_end(upstream, proxy):
    upstream.responses["/v1/messages"] = (
        200,
        "application/json",
        json.dumps(ANTHROPIC_RESPONSE).encode(),
    )
    first = _anthropic_request()
    httpx.post(_proxy_url(proxy, "/v1/messages"), json=first, headers={"x-api-key": API_KEY})
    _wait_interactions(proxy.db_path, 1)

    # next turn: re-sends the history + the previous answer + a new prompt
    followup = {
        **first,
        "messages": [
            *first["messages"],
            {"role": "assistant", "content": ANTHROPIC_RESPONSE["content"]},
            {"role": "user", "content": "and then?"},
        ],
    }
    httpx.post(_proxy_url(proxy, "/v1/messages"), json=followup, headers={"x-api-key": API_KEY})

    deadline = time.time() + 5.0
    while time.time() < deadline:
        items = _wait_interactions(proxy.db_path, 1)
        if len(items[0]["messages"]) == 5:
            break
        time.sleep(0.05)
    assert len(items) == 1  # one conversation, one interaction, not N copies
    assert len(items[0]["messages"]) == 5  # system, u1, a1, u2, a2


def test_auth_headers_never_reach_the_store(upstream, proxy, tmp_path):
    upstream.responses["/v1/messages"] = (
        200,
        "application/json",
        json.dumps(ANTHROPIC_RESPONSE).encode(),
    )
    httpx.post(
        _proxy_url(proxy, "/v1/messages"),
        json=_anthropic_request(),
        headers={"x-api-key": API_KEY, "authorization": f"Bearer {API_KEY}"},
    )
    _wait_interactions(proxy.db_path, 1)

    for suffix in ("", "-wal", "-shm"):
        f = tmp_path / f"proxy.db{suffix}"
        if f.exists():
            assert API_KEY.encode() not in f.read_bytes()


def test_client_disconnect_is_not_an_error(proxy, capsys):
    # keep-alive dropped by the client (routine when the tool closes): silence
    try:
        raise ConnectionResetError(10054, "connection forcibly closed by the remote host")
    except ConnectionResetError:
        proxy.handle_error(None, ("127.0.0.1", 12345))
    assert capsys.readouterr().err == ""

    # real errors are still visible
    try:
        raise ValueError("a real bug")
    except ValueError:
        proxy.handle_error(None, ("127.0.0.1", 12345))
    assert "ValueError" in capsys.readouterr().err


def test_non_capture_paths_are_passthrough_only(upstream, proxy):
    upstream.responses["/v1/models"] = (200, "application/json", b'{"data": []}')
    resp = httpx.get(
        _proxy_url(proxy, "/v1/models"), headers={"authorization": f"Bearer {API_KEY}"}
    )
    assert resp.json() == {"data": []}
    time.sleep(0.2)
    with Store(proxy.db_path) as store:
        assert store.stats()["total_interactions"] == 0


def test_capture_pair_logs_its_duration(proxy):
    """Time per capture could not be measured without instrumenting the proxy. Each
    capture's log line carries its duration in ms (lock + opening the Store + capture)."""
    lines = []
    proxy.log = lines.append
    request = json.dumps(_anthropic_request()).encode()
    proxy.capture_pair("anthropic", request, json.dumps(ANTHROPIC_RESPONSE).encode(), False)
    assert len(lines) == 1 and lines[0].startswith("✓ created")
    assert re.search(r"\(\d+ ms\)$", lines[0])
