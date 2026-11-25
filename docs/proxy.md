# `alambique proxy`: the universal observer

Real-time capture by protocol interception: a gateway on `localhost` that speaks the two
de facto dialects, **Anthropic Messages** and **OpenAI Chat Completions**. It forwards
every request upstream unchanged, reassembles SSE streams and ingests the request/response
pairs into the store with `source_tool: proxy`.

Because LLM APIs are stateless (every request re-sends the whole history), intercepting
the last pair of a session captures the complete session, including the final assembled
system prompt, the tool definitions and every `tool_use`/`tool_result`.

## Usage

```
alambique proxy                  # listens on http://127.0.0.1:4141
alambique proxy --port 5000
```

Point your tool at the proxy by changing **one environment variable**:

| Tool | Variable |
|---|---|
| Claude Code¹, Anthropic SDKs | `ANTHROPIC_BASE_URL=http://127.0.0.1:4141` |
| Aider, Continue, Zed, OpenAI SDKs | `OPENAI_BASE_URL=http://127.0.0.1:4141/v1` |
| Cursor (bring-your-own-key mode) | custom endpoint in the settings |

¹ For Claude Code the passive collector (`alambique ingest`) already covers it for free;
the proxy adds the assembled system prompt and the tool definitions.

The dialect is detected per request (path `/v1/messages` or `x-api-key` /
`anthropic-version` headers → Anthropic; otherwise OpenAI). Only chat endpoints become
interactions; everything else (e.g. `/v1/models`) is plain passthrough.

## Security guarantees

- **Localhost only.** The bind address is fixed at `127.0.0.1`; there is no host option.
- **Headers are never persisted.** `Authorization` / `x-api-key` are forwarded upstream and
  forgotten; nothing written to the store contains headers.
- **Prefix dedup.** Successive requests of one conversation are supersets of each other;
  the store keeps the final version, not N copies of the history. The comparison ignores
  `cache_control`, whose breakpoint moves every turn. Each replacement restarts curation
  (the new content has not been scrubbed yet).
- **Capture off the hot path.** Ingestion happens after the response is delivered and never
  brings the proxy down: a capture failure is a console warning, not a client error.

## Thinking

Thinking blocks are kept as they arrive, in the history and in the new response alike.
When a client already asks for extended thinking without choosing a display mode, the
proxy asks for `display: "summarized"`, so the response carries a readable summary instead
of an empty block. It never turns thinking on for requests that did not ask for it.

## Retroactive collapse

`alambique curate` first collapses proxy sessions that were captured in fragments, keeping
the most complete version of each prefix chain. Sessions with genuinely divergent content
under the same key are left alone and listed for manual review.

## Known limits

- Tools without an endpoint override (Claude Desktop, claude.ai, ChatGPT web) are out of
  reach.
- Cursor's subscription models route through Cursor's own servers; only bring-your-own-key
  mode is covered.
- Claude Code sessions share the same conversation head, so the proxy's per-key buckets can
  grow large; candidate lookup is indexed and streams to keep memory flat.
