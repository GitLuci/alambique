<p align="center">
  <img src="docs/assets/alambique-desenho-pb.svg" alt="Hand-drawn illustration of an alambique, a copper still" width="360">
</p>

# Alambique

> An *alambique* is a copper still: the apparatus used for distillation. That is what this project is.

**Collect your interactions with frontier AI models today. Distill your own local assistant tomorrow.**

Alambique is a local, self-hosted tool that captures your high-value interactions with
paid AI models (Claude Code, API-based coding tools), curates them into a training
dataset, and distills that dataset into a small open model that runs on your own
machine.

It ships **no data and no models**. You bring your own sessions and train your own model;
nothing leaves your machine.

[![ci](https://github.com/GitLuci/alambique/actions/workflows/ci.yml/badge.svg)](https://github.com/GitLuci/alambique/actions/workflows/ci.yml)
License: Apache-2.0

## Why

The code and reasoning a frontier model writes *for you*, in *your* context, is some of
the most valuable training data there is, and today it evaporates at the end of each
session. Access to frontier models is cheap and broad now; there is no guarantee it stays
that way. Alambique turns that daily by-product into an asset: a personal, versioned,
curated dataset, and the recipes to fine-tune a small local assistant on it.

## How it works

```
your AI sessions ──► capture ──► curation ──► dataset ──► distillation ──► your local model
                    (collector,   (secrets,     (versioned   (QLoRA on a     (GGUF, served by
                     proxy, MCP)   dedup, score) JSONL)       3-8B model)     Ollama/llama.cpp)
```

1. **Capture.** A collector reads Claude Code's session transcripts; a localhost proxy
   observes any tool that lets you change its API endpoint (Anthropic and OpenAI
   dialects); an MCP server lets the model tag "golden" examples during a session.
2. **Curate.** Secrets are scrubbed (this step cannot be turned off), near-duplicates are
   removed, and each interaction gets a heuristic quality score.
3. **Export.** A versioned, self-contained dataset with a manifest. Training reads only the
   export, never the live store, so every run is reproducible from its artifact.
4. **Distill.** `alambique doctor` picks a training profile for your hardware;
   `alambique distill` prepares a QLoRA run, with one example per tool-call decision and
   the loss computed only on that decision.
5. **Evaluate.** `alambique eval` runs a tool-calling suite built from your held-out data
   against the distilled model and its base. The cycle passes only if the distilled model
   wins.

## Results so far

Two real cycles on one developer's data, distilling into **SmolLM3-3B** on a free Kaggle GPU:

| Model | Picks the right tool (clean exam, 248 cases) | Same, historical suite (103 cases) |
|---|---|---|
| **Distilled, cycle 2** | **67.3%** | **80.6%** |
| Distilled, cycle 1b | 55.2% | 67.0% |
| Base SmolLM3-3B | 20.2% | 19.4% |

- **Tool choice: confirmed.** The distilled model picks the right tool 2.7× to 4.2× more
  often than its base. Cycle 2 beats cycle 1b with p = 0.0014 (paired McNemar).
- **Full tool calls: not yet established.** Getting the arguments right as well rose from
  0% to 13.6% for cycle 1b, but that is not significant at the project level.

Method, caveats and the engineering lessons behind these numbers are in
[docs/results.md](docs/results.md).

## Quickstart

Requires Python 3.10+.

```
pip install -e .                      # from a clone of this repository
alambique ingest --all                # read your Claude Code sessions (idempotent)
alambique curate                      # scrub secrets, dedup, score
alambique export                      # versioned dataset in ~/.alambique/exports/
alambique doctor                      # which training profile fits this machine?
pip install -e ".[train]"             # heavy: only on the machine that will train
alambique distill --model smollm3-3b  # prepare a QLoRA run (add --run to train now)
alambique eval --model <distilled> --base <base>   # the cycle's gate
```

Everything lives in `~/.alambique/` (override with `ALAMBIQUE_HOME`). Backup = copy the folder.

## Documentation

| Topic | Where |
|---|---|
| Architecture and design decisions | [docs/architecture.md](docs/architecture.md) |
| Distill and evaluate (doctor, distill, eval) | [docs/distill.md](docs/distill.md) |
| The capture proxy | [docs/proxy.md](docs/proxy.md) |
| Setting up with Claude Code | [docs/clients/claude-code.md](docs/clients/claude-code.md) |
| Results and caveats | [docs/results.md](docs/results.md) |

## Status

| Stage | State |
|---|---|
| Capture: Claude Code collector, proxy (Anthropic + OpenAI), MCP server (5 tools) | done |
| Curation: secret scrub, near-duplicate dedup, quality score, versioned export | done |
| Distillation: doctor, QLoRA recipes (CUDA, CPU, TPU), eval with provenance | done, used for 2 cycles |
| More collectors (Cursor), `uvx` packaging, automated GGUF conversion | planned |

Hardware used so far: early runs and benchmarks on an NVIDIA RTX 3060 Laptop (6 GB);
cycles 1b and 2 on Kaggle's free 2× Tesla T4; training smoke tests on a TPU v5e-8;
evaluation on an AMD RX 7600 (8 GB, llama.cpp Vulkan and LM Studio) with 32 GB of RAM.
The AMD/ROCm and CPU-only training profiles are specified but not yet exercised on real
hardware.

## Tests

```
pip install -e ".[dev]"
pytest -q            # 278 tests
ruff check . && ruff format --check .
```

CI runs the same commands on Windows and Ubuntu, Python 3.10 and 3.13. Install the
pre-commit hook with `scripts/install-hooks.sh` (or `.ps1` on Windows): it runs lint and
the whole test suite before every commit.

## Important notices

- **Terms of service.** AI providers commonly restrict using their outputs to train
  competing models. Alambique is a tool for studying and personally using *your own*
  interactions; you are responsible for how you use the dataset you generate, and for
  checking your providers' terms.
- **Intellectual property.** Code written in a work context may belong to your employer.
  Configure what you capture accordingly.
- **Secrets.** The curation pipeline redacts credentials and keys before anything can be
  exported. Do not disable it. It is a strong filter, not a guarantee: review your exports.
- **Privacy.** Your data never leaves your machine through Alambique. The proxy only
  listens on localhost and never stores authentication headers.

## License

[Apache-2.0](LICENSE)
