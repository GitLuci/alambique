"""The observer's gateway.

An HTTP server on localhost that forwards requests to the real upstream without
changing them, tees the response bytes (SSE streams included) and, at the end of
each successful request/response pair on the chat endpoints, reassembles and
ingests the conversation through `alambique.proxy.capture`.

Non-negotiable rules:
- Listens ONLY on localhost: the bind address is fixed, there is no host option.
- Authentication headers are never persisted: they are forwarded upstream and
  forgotten; nothing written to the store contains headers.
- Capture runs after the response has been delivered and never brings the proxy
  down: an ingestion failure becomes a console warning, not a client error.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from alambique.core.store import Store
from alambique.proxy import capture as capture_mod
from alambique.proxy import dialects

DEFAULT_PORT = 4141
ANTHROPIC_UPSTREAM = "https://api.anthropic.com"
OPENAI_UPSTREAM = "https://api.openai.com"

# Headers that make no sense to forward (hop-by-hop or recomputed).
# accept-encoding is forced to identity so the tee reads bytes without decompressing.
_SKIP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-encoding",
    "content-length",
    "accept-encoding",
    "host",
}


def detect_dialect(path: str, headers: Any) -> str:
    """Anthropic if the path or headers say so; OpenAI otherwise."""
    clean = path.split("?", 1)[0]
    if clean.startswith("/v1/messages"):
        return "anthropic"
    if headers.get("anthropic-version") or headers.get("x-api-key"):
        return "anthropic"
    return "openai"


def should_capture(dialect: str, path: str) -> bool:
    """Only chat endpoints become interactions; everything else is plain passthrough."""
    clean = path.split("?", 1)[0]
    if dialect == "anthropic":
        return clean == "/v1/messages"
    return clean.endswith("/chat/completions")


class ProxyServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        port: int = DEFAULT_PORT,
        *,
        anthropic_upstream: str = ANTHROPIC_UPSTREAM,
        openai_upstream: str = OPENAI_UPSTREAM,
        db_path: Path | None = None,
        quiet: bool = False,
    ):
        # Non-negotiable: fixed bind on localhost, no host option.
        super().__init__(("127.0.0.1", port), _ProxyHandler)
        self.upstreams = {
            "anthropic": anthropic_upstream.rstrip("/"),
            "openai": openai_upstream.rstrip("/"),
        }
        self.db_path = db_path
        self.quiet = quiet
        self.client = httpx.Client(timeout=httpx.Timeout(10.0, read=600.0))
        self._store_lock = threading.Lock()

    @property
    def port(self) -> int:
        return self.server_address[1]

    def handle_error(self, request: Any, client_address: Any) -> None:
        """A client disconnecting is routine for a proxy, not an error to print.

        Tools keep N keep-alive connections and drop them all on exit; without
        this, each one would become a socketserver traceback.
        """
        exc = sys.exc_info()[1]
        if isinstance(
            exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)
        ):
            return
        super().handle_error(request, client_address)

    def server_close(self) -> None:
        super().server_close()
        self.client.close()

    def log(self, message: str) -> None:
        if not self.quiet:
            print(message, file=sys.stderr)

    def capture_pair(
        self, dialect: str, request_bytes: bytes, response_bytes: bytes, stream: bool
    ) -> None:
        """Ingest a request/response pair. Never raises."""
        t0 = time.perf_counter()
        try:
            request_body = json.loads(request_bytes)
            if stream:
                text = response_bytes.decode("utf-8", errors="replace")
                if dialect == "anthropic":
                    response_body = dialects.assemble_anthropic_stream(text)
                else:
                    response_body = dialects.assemble_openai_stream(text)
            else:
                response_body = json.loads(response_bytes)
            with self._store_lock, Store(self.db_path) as store:
                result = capture_mod.capture(
                    store, dialect, request_body, response_body, stream=stream
                )
            self.log(
                f"✓ {result.outcome} ({dialect}, {result.n_messages} msgs) "
                f"— {result.interaction_id[:8]} ({(time.perf_counter() - t0) * 1000:.0f} ms)"
            )
        except Exception as exc:  # capture must never bring the proxy down
            self.log(f"⚠ capture failed ({dialect}): {exc}")


class _ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ProxyServer

    # Methods the SDKs actually use; nothing else matters here.
    def do_POST(self) -> None:
        self._forward()

    def do_GET(self) -> None:
        self._forward()

    def log_message(self, format: str, *args: Any) -> None:
        pass  # no per-request log, and never log headers

    def _forward(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        request_bytes = self.rfile.read(length) if length else b""

        dialect = detect_dialect(self.path, self.headers)
        if dialect == "anthropic" and self.command == "POST" and should_capture(dialect, self.path):
            request_bytes = dialects.with_thinking_display(request_bytes)
        url = self.server.upstreams[dialect] + self.path
        fwd_headers = {k: v for k, v in self.headers.items() if k.lower() not in _SKIP_HEADERS}
        fwd_headers["accept-encoding"] = "identity"

        self._responded = False
        try:
            with self.server.client.stream(
                self.command, url, content=request_bytes or None, headers=fwd_headers
            ) as resp:
                is_stream = resp.headers.get("content-type", "").startswith("text/event-stream")
                response_bytes = self._relay(resp, is_stream)
        except httpx.HTTPError as exc:
            # Once headers are sent, all that is left is closing the connection.
            if not self._responded:
                self.send_error(502, f"upstream unreachable: {exc.__class__.__name__}")
            self.close_connection = True
            return

        if (
            resp.status_code == 200
            and self.command == "POST"
            and should_capture(dialect, self.path)
        ):
            self.server.capture_pair(dialect, request_bytes, response_bytes, is_stream)

    def _relay(self, resp: httpx.Response, is_stream: bool) -> bytes:
        """Deliver the response to the client and return the accumulated bytes (tee)."""
        self.send_response(resp.status_code)
        self._responded = True
        for key, value in resp.headers.items():
            if key.lower() not in _SKIP_HEADERS:
                self.send_header(key, value)

        if is_stream:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            buffer = bytearray()
            for chunk in resp.iter_raw():
                if not chunk:
                    continue
                buffer.extend(chunk)
                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                self.wfile.write(chunk)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            return bytes(buffer)

        payload = resp.read()
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        return payload


def run(
    port: int = DEFAULT_PORT,
    *,
    anthropic_upstream: str = ANTHROPIC_UPSTREAM,
    openai_upstream: str = OPENAI_UPSTREAM,
) -> None:
    server = ProxyServer(
        port, anthropic_upstream=anthropic_upstream, openai_upstream=openai_upstream
    )
    print(
        f"alambique proxy listening on http://127.0.0.1:{server.port}\n"
        f"  Anthropic → {anthropic_upstream}\n"
        f"  OpenAI    → {openai_upstream}\n"
        f"\n"
        f"Point your tool at the proxy:\n"
        f"  ANTHROPIC_BASE_URL=http://127.0.0.1:{server.port}\n"
        f"  OPENAI_BASE_URL=http://127.0.0.1:{server.port}/v1\n"
        f"\n"
        f"Ctrl+C to stop.",
        file=sys.stderr,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
