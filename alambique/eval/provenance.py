"""Provenance of the eval report: the path a number went through.

An eval number without provenance cannot be audited after the fact: the report
used to say `"model": "smollm3-3b"`, a name the local server makes up and reuses
for the next imported model with a similar name. The `run` block records the
endpoint, the mode, the limit, the commit and, per model, the raw entry from
`GET /v1/models`: what the server says it is serving under that id.

Provenance never blocks the measurement: if probing fails, the reason is
recorded under `served` and the eval goes on.
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


def served_entries(client: httpx.Client, endpoint: str) -> tuple[dict[str, Any], str | None]:
    """`GET {endpoint}/models` -> (`{id: raw entry}`, error). Does not load any model."""
    try:
        response = client.get(f"{endpoint.rstrip('/')}/models", timeout=30)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return {}, f"{type(exc).__name__}: {exc}"
    entries: dict[str, Any] = {}
    for entry in (data or {}).get("data") or []:
        if isinstance(entry, dict) and entry.get("id"):
            entries[str(entry["id"])] = entry
    return entries, None


def model_load(endpoint: str, model: str, client: httpx.Client | None = None) -> dict[str, Any]:
    """How `model` is loaded right now: `{"config": {...}}`, `{"config": None}` if it is not
    loaded, or `{"error": ...}`.

    Reads LM Studio's `GET <root>/api/v1/models`, the only route that exposes
    `loaded_instances[].config` with `context_length` **and** `parallel`, which decided
    whether the base model's score was reproducible (a fresh instance scored 1/103, a
    second warm pass 33/103). A server without that route (Ollama) returns an error,
    and the error becomes data. Limitation: a reload with the same config is invisible,
    because the route has no load time.
    """
    root = endpoint.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    own_client = client is None
    client = client or httpx.Client()
    try:
        response = client.get(f"{root}/api/v1/models", timeout=30)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        if own_client:
            client.close()
    for entry in (data or {}).get("models") or []:
        for instance in (entry or {}).get("loaded_instances") or []:
            if isinstance(instance, dict) and instance.get("id") == model:
                return {"config": instance.get("config")}
    return {"config": None}


def load_is_stable(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """The instance that served the suite is the one that was there (or the one the run made).

    `before` without a config means the run itself loaded the model (a fresh instance,
    which is what we want), not instability. Unstable means: a probing error, the model
    missing at the end, or a different config between start and end.
    """
    if "error" in before or "error" in after or after.get("config") is None:
        return False
    return before.get("config") is None or before["config"] == after["config"]


def now_utc() -> str:
    """Current instant in UTC, in the report's format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def repo_commit(cwd: Path | None = None) -> str | None:
    """`git rev-parse --short HEAD`, with a `-dirty` suffix if there are changes; None without git.

    Runs in **this module's** directory, not the caller's: the eval can be called from
    anywhere (even from inside another repository) and the commit that matters is the
    one of the code that produced the number. With `cwd=None`, git used to answer about
    the current directory's repository: wrong provenance, which is worse than none.
    """
    cwd = Path(cwd) if cwd is not None else Path(__file__).resolve().parent

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    head = git("rev-parse", "--short", "HEAD")
    if head is None:
        return None
    dirty = git("status", "--porcelain")
    return f"{head}-dirty" if dirty else head


def run_block(
    *,
    endpoint: str,
    models: list[str],
    limit: int,
    dataset: str,
    mode: str = "chat",
    client: httpx.Client | None = None,
    template_sha256: dict[str, str] | None = None,
    prompt_date: str | None = None,
    max_tokens: int | None = None,
    stop: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """The report's `run` block: how this run was produced.

    `template_sha256` is only filled in `completions` mode, where the eval renders the
    prompt and the served template must be the same for both models.

    `finished_at` starts as `None` and is filled by whoever ran the suite: a 27-minute
    eval would otherwise record only its start, and the start/end pair gives the
    duration for free.

    `prompt_date`, `max_tokens` and `stop` belong with `limit` and `mode`: settings that
    **decide the number**. The date goes into the prompt bytes (the template's
    `Today Date:`), and without it nobody can rebuild today's prompt tomorrow; the token
    budget decides whether the answer fitted. In `chat` mode all three are `None`
    because the server renders and truncates.
    """
    own_client = client is None
    client = client or httpx.Client()
    try:
        entries, error = served_entries(client, endpoint)
    finally:
        if own_client:
            client.close()

    per_model: dict[str, Any] = {}
    for name in models:
        if error is not None:
            served: Any = {"error": error}
        elif name in entries:
            served = entries[name]
        else:
            served = {"error": f"id missing from GET /models ({len(entries)} served)"}
        item: dict[str, Any] = {"served": served}
        if template_sha256 and name in template_sha256:
            item["template_sha256"] = template_sha256[name]
        per_model[name] = item

    return {
        "started_at": now_utc(),
        "finished_at": None,
        "endpoint": endpoint,
        "mode": mode,
        "prompt_date": prompt_date,
        "max_tokens": max_tokens,
        "stop": list(stop) if stop else None,
        "limit": limit,
        "dataset": dataset,
        "commit": repo_commit(),
        "models": per_model,
    }
