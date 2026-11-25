# Changelog

## 0.3.0 (first public release)

Capture
- Claude Code collector: tolerant JSONL parser, per-prompt segmentation, idempotent ingestion,
  `SessionEnd` hook support.
- `alambique proxy`: localhost observer for the Anthropic Messages and OpenAI Chat Completions
  dialects, SSE reassembly, prefix dedup that ignores `cache_control` drift, thinking kept.
- `alambique ingest --from`: read-only import from another `alambique.db`, by column name.
- MCP server with five tools: `capture_interaction`, `tag_golden`, `rate_interaction`,
  `search_dataset`, `dataset_stats`.

Curation and export
- Mandatory secret scrub (messages, tool inputs and outputs, captured tool definitions).
- Near-duplicate dedup (bottom-k MinHash) and heuristic quality score.
- Removal of the Claude Code harness's own content from proxy rows (system prompt, notices,
  permission classifier).
- Versioned export with a manifest, split by session, optional frozen held-out sets with
  content-hash witnesses and a composition trigger.

Distill and evaluate
- `alambique doctor` with CUDA, ROCm, 6 GB CUDA and CPU profiles; a TPU accelerator path.
- `alambique distill`: decision-point segmentation, per-decision loss mask, tool-call
  translation per template, a self-contained QLoRA training script with resume and time budget.
- `alambique eval`: tool-calling suite with a structural gate, canonical tasks, report
  provenance, prompt parity mode (`--mode completions`), truncation invalidating the run.
