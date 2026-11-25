# Architecture

## Goal and non-goals

Daily interactions with frontier AI models produce high-value content (code, reasoning,
fixes, architecture decisions) that is thrown away today. Alambique captures, curates and
accumulates that content as a training dataset, and periodically distills it into a
**personal coding assistant**: a small open model, running locally, specialized in its
user's domain, stack and style.

| Decision | Choice |
|---|---|
| What the distilled model is for | A personal coding assistant, not a generalist |
| Capture sources | Several tools, through collectors, a proxy and MCP; open source and self-hosted |
| Work code (IP) | Capture is up to the user; secret scrubbing is mandatory regardless |
| Training hardware | **Local** and modest: 12 GB of RAM (CPU-only) or a 12 GB GPU, NVIDIA (CUDA) or AMD (ROCm); a 6 GB NVIDIA profile for laptops |
| Target models | Small open models **with tool calling**, from the Mistral family (Ministral 3) down to the ~2 GB quantized class |

**Non-goals.**
- Training a generalist that replaces a frontier model on arbitrary tasks. One user's data
  volume (thousands of examples a year) supports *specialization* via LoRA, not general
  capability.
- A central service or collecting anyone else's data. Each instance is local and belongs
  to one user.
- Bypassing provider mechanisms. Only data that already reaches the user's machine
  legitimately is used.

## Capture: MCP does not listen to the conversation

An MCP server has **no passive access to the dialogue**: it only receives data when the
client or model calls one of its tools. "Plug in an MCP and record everything" does not
work, so capture is hybrid, in order of fidelity:

1. **Passive collectors (full fidelity).** Read what the tool already writes to disk.
   Claude Code stores every session as a JSONL transcript under `~/.claude/projects/`; the
   collector ingests it through a `SessionEnd` hook plus an idempotent full scan, at zero
   token cost. This is the primary source.
2. **The proxy (full fidelity where it reaches).** A localhost gateway the user controls;
   see below. The default for tools without a dedicated collector.
3. **Active capture through MCP (partial fidelity, universal reach).** Alambique exposes
   tools (`capture_interaction`, `tag_golden`, ...) that the model calls when the client's
   rules tell it to. It works in any MCP client but depends on the model's compliance and
   costs tokens. Mainly for tools without a collector and for **tagging golden examples
   in real time** ("save this exchange").

> Design rule: MCP is the **universal annotation and query interface**; capture volume
> comes from the passive collectors and the proxy.

### The universal observer: `alambique proxy`

LLM APIs are *stateless*: every request re-sends the full conversation. Intercepting the
last request/response pair of a session therefore captures the whole session, including
the final system prompt, the tool definitions and every `tool_use`/`tool_result`. That is
higher fidelity than the transcripts, which do not record the assembled system prompt.

`alambique proxy` serves a localhost gateway that speaks the two de facto dialects,
**Anthropic Messages** and **OpenAI Chat Completions**. It forwards requests upstream
unchanged, reassembles SSE streams and ingests the pairs with `source_tool: proxy`.
Adopting it in a tool means changing **one environment variable**.

| Tool | How | Coverage |
|---|---|---|
| Claude Code | `ANTHROPIC_BASE_URL=http://localhost:4141` | Full, but the JSONL collector already covers it for free |
| CLIs/IDEs with your own key (Aider, Continue, Zed, Codex CLI, ...) | `OPENAI_BASE_URL` or an endpoint setting | Full |
| Cursor | Only in bring-your-own-key mode | Partial: subscription models route through Cursor's servers |
| Claude Desktop, claude.ai, ChatGPT (web) | No endpoint override | **Out of reach**; a future path is the official data export |

**Non-negotiable proxy rules.** It listens **only** on localhost. Authentication headers
(`Authorization`, `x-api-key`) are **never persisted**. Successive requests of one session
are supersets of each other, so the store keeps the final version, not N copies of the
history (prefix dedup that ignores moving `cache_control` breakpoints).

## Components

```
┌─ MCP clients (Claude Code, Cursor, Claude Desktop, ...) ────────┐
│   tools: capture_interaction · tag_golden · rate_interaction ·  │
│          search_dataset · dataset_stats                          │
└──────────────────────────┬──────────────────────────────────────┘
                           │ MCP (stdio)
┌─ Capture ────────────────▼──────────────────────────────────────┐
│  Claude Code collector (JSONL + hook)                            │
│  alambique proxy (Anthropic / OpenAI)  ──►  SQLite store (WAL)   │
└──────────────────────────────────────────────┬──────────────────┘
                              ┌────────────────▼───────────────┐
                              │ Curation                        │
                              │ 1. collapse proxy fragments     │
                              │ 2. secret scrub (always)        │
                              │ 3. near-duplicate dedup         │
                              │ 4. quality score                │
                              └────────────────┬───────────────┘
                              ┌────────────────▼───────────────┐
                              │ Export: versioned JSONL +       │
                              │ manifest, split by session      │
                              └────────────────┬───────────────┘
                              ┌────────────────▼───────────────┐
                              │ Distill: QLoRA per hardware     │
                              │ profile → GGUF → Ollama         │
                              └────────────────┬───────────────┘
                              ┌────────────────▼───────────────┐
                              │ Eval: tool-calling suite,       │
                              │ canonical tasks, held-out loss  │
                              └────────────────────────────────┘
```

| Package | Responsibility |
|---|---|
| `alambique/core` | Data model and the SQLite store (one file, WAL, idempotent writes by content hash) |
| `alambique/collectors` | Claude Code transcript parser and collector; import from another `alambique.db` |
| `alambique/proxy` | The observer: server, dialect normalization, prefix-dedup capture, retroactive collapse |
| `alambique/mcp` | Stateless stdio MCP server with 5 tools |
| `alambique/curation` | Secret scrub, near-duplicate dedup, quality score, the curation pipeline |
| `alambique/dataset` | Export builder, frozen held-out sets, harness cleanup, tool-call translation per template |
| `alambique/train` | Hardware doctor, model catalog, run preparation and the generated training script |
| `alambique/eval` | Tool-calling suite, runner, prompt rendering, GGUF template reader, report provenance |

The CLI mirrors the pipeline: `ingest · curate · export · stats · search · mcp · rules ·
proxy · doctor · distill · eval · exam`.

## Data model and lifecycle

The unit is an **Interaction**: one coherent exchange (possibly multi-turn) inside a
session. Messages use a simplified Anthropic block format (`text`, `thinking`,
`tool_use`, `tool_result`); translation to a target model's chat template happens only at
training time.

```
Interaction
├─ id, session_id, source_tool (claude_code | mcp | cursor | proxy)
├─ timestamp, project_path, model_used
├─ messages[]            # {role, content}, order preserved
├─ tools[]               # tool definitions, when captured (proxy)
├─ signals               # inputs to the quality score
├─ quality_score (0-1), tags[], golden (bool)
└─ scrub_status          # pending | clean | redacted
```

Each interaction moves through `ingested → scrubbed → scored → exportable`; every step is
idempotent and stamps its result, so any step can be re-run. **Hard rule: nothing is
exported with `scrub_status = pending`.**

## Curation

- **Secret scrub (cannot be disabled).** Patterns modelled on well-known detectors
  (gitleaks, trufflehog) run over messages, tool inputs and outputs, and captured tool
  definitions. Findings become `<REDACTED:kind>` placeholders.
- **Near-duplicate dedup.** A bottom-k MinHash sketch over 3-word shingles. Duplicates are
  flagged, not deleted; golden examples always win, then the most complete version.
- **Quality score.** Tool use and a final text reply raise it; tool errors, error streaks
  and an immediate correction by the user ("that didn't work", in English or Portuguese)
  lower it. Golden examples always go in.

## Distillation by decision

Claude Code transcripts are **complete agentic traces**: each session holds dozens of real
tool calls with the reasoning around them, exactly the data small models lack. Training
uses three layers to keep that value:

1. **Segmentation by decision point.** Real agentic tasks run ~7k tokens at the median,
   far beyond a 2-4k training window, and the target (the tool call) sits at the end.
   Each assistant turn with a tool call becomes its own window: system + tool menu +
   the recent turns that fit, ending on the target. Left truncation in the training
   script guarantees the target survives.
2. **Per-decision loss.** Labels cover only the last assistant turn (the target) plus the
   end-of-turn token; everything else is `-100`. Without the mask, 84.5% of the gradient
   went to context the model never generates.
3. **Telemetry before rebalancing.** The run's provenance records windows per target tool,
   so rebalancing decisions come from the measured mix, not from assumptions.

Tool calls are translated per target family (`hermes` for Qwen and SmolLM3, `mistral` for
the Mistral family). The training base is always the original model, never the previous
LoRA, to avoid accumulated drift.

## Hardware profiles

| Profile | Hardware | Trains up to (4-bit QLoRA) |
|---|---|---|
| `cuda-12gb` | NVIDIA GPU ≥ 12 GB | 8B |
| `rocm-12gb` | AMD GPU ≥ 12 GB + ROCm ≥ 6.0 (Linux) | 8B |
| `cuda-6gb` | NVIDIA GPU ≥ 6 GB | ~4B (class B, seq 2k) |
| `cpu-12gb` | no usable GPU, ≥ 12 GB RAM | ~4B (overnight) |

A `--accelerator tpu` path (bf16 LoRA, FSDPv2/SPMD) exists for TPU notebooks.

## Evaluation

Three layers, all local:

1. **Held-out loss**, from training itself (decision tokens only).
2. **Canonical tasks**: ~20 fixed prompts of your own, compared side by side, judged by you.
3. **Tool-calling suite**: cases cut from held-out conversations at the point where the
   frontier model called a tool. Metrics: right tool, valid JSON, argument heads. This is
   the gate: the distilled model must beat its base.

What makes the eval trustworthy:

- **Provenance.** Each report records start and end time, endpoint, mode, limit, dataset,
  commit, and the raw `GET /v1/models` entry for each model.
- **Prompt parity** (`--mode completions`). The eval reads the chat template from the GGUF
  itself, renders it with the same Jinja2 setup as training, and refuses to compare models
  whose templates differ.
- **One instant per run.** The template prints today's date, so the eval resolves a single
  instant before the first case and uses it for both models.
- **Truncation invalidates the run.** Any case cut at the token limit makes the run invalid:
  it exits non-zero with no gate verdict.
- **Session-level splits.** No session ever crosses the train/eval boundary, and the eval
  set can be frozen by id, with content hashes as witnesses.

## Risks

| Risk | Stance |
|---|---|
| Provider terms (restrictions on training competing models with outputs) | A tool for personal use and study of your own data; Alambique distributes nothing. The user is responsible for the dataset they generate. |
| Employer IP in work code | The user's call; filter by project or source when exporting. |
| Secrets leaking into a trained model | Mandatory scrub before any export. |
| Noisy data making the model worse than its base | Quality signals plus a mandatory, objective eval gate. |
| Fragile tool calling at ≤ 4B | The core hypothesis; measured, see [results.md](results.md). |
| Hardware heterogeneity | Explicit profiles; `alambique doctor` fails early with a diagnosis. |
| Claude Code's transcript format changes | The parser is tolerant and fixture-tested: a format change breaks a test, not ingestion. |
