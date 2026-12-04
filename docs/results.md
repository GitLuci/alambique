# Results

What two real distillation cycles measured, with the caveats that come with them.
No dataset or model is distributed: these are numbers from one developer's own
data, reported so others can judge the method, not reuse the artifacts.

## The hypothesis

Small open models (≤ 4B) are weak at tool calling on generic benchmarks. Alambique bets
that **narrow fine-tuning on one person's own tools and calling patterns** recovers
useful tool calling in a 3B model that runs locally. The cycle's gate: the distilled
model must beat its own base model on a tool-calling suite built from held-out data.

## Setup

| | Cycle 1b | Cycle 2 |
|---|---|---|
| Student model | SmolLM3-3B, QLoRA (r 16, all-linear), 1 epoch | same |
| Source data | ~30 days of one developer's Claude Code sessions | more sessions, Claude Code only |
| Curation | 2,006 interactions; secrets redacted in 18; 891 near-duplicates removed (44%) | same pipeline |
| Training examples | 8,612 decision windows (seq 4096) | 28,529 decision windows |
| Hardware | free Kaggle GPU (2× T4), 539 steps over 2 time-capped sessions with checkpoint resume | 1,784 steps over 5 sessions |
| Output | GGUF Q4_K_M, 1.83 GB | same format |
| Evaluation hardware | AMD RX 7600 (8 GB), 32 GB RAM; LM Studio and llama.cpp (Vulkan) | same |

The base model in every comparison is the same SmolLM3-3B at the same quantization (Q4_K_M).

## Tool choice: the distilled model picks the right tool far more often

`tool_acc` = the model called the same tool the frontier model called at that point.

**Clean exam** (sessions held out of training; 248 tool-call cases; llama.cpp server):

| Model | tool_acc |
|---|---|
| **Distilled, cycle 2** | **167/248 = 0.673** |
| Distilled, cycle 1b | 137/248 = 0.552 |
| Base SmolLM3-3B | 50/248 = 0.202 |

Cycle 2 vs cycle 1b, paired McNemar exact test: 57 wins, 27 losses, **p = 0.0014**.

**Historical suite** (103 cases, the first frozen eval set; LM Studio):

| Model | tool_acc |
|---|---|
| **Distilled, cycle 2** | **83/103 = 0.806** |
| Distilled, cycle 1b | 69/103 = 0.670 |
| Base SmolLM3-3B | 20/103 = 0.194 |

Cycle 2 vs cycle 1b: 21 wins, 7 losses, **p = 0.013**.

## Arguments: still the weak spot

Choosing the tool is not enough: the call also needs the right arguments. On the
103-case suite (cycle 1b):

| Model | tool_acc | param_struct | pass (structural gate) | pass (exact match) |
|---|---|---|---|---|
| Distilled, cycle 1b | 0.670 | 0.293 | **0.136** | 0.000 |
| Base SmolLM3-3B | 0.194 | 0.015 to 0.023 | 0.000 | 0.000 |

- `param_struct`: share of expected arguments whose *head* matches (the executable of a
  `command`, a whole file path, an exact number).
- `pass`: right tool + valid JSON + every expected argument's head right.
- In the 69 cases where the distilled model picked the right tool, **96.1%** of the
  expected argument keys were present, but only **43.6%** had the right head.
- Free-text arguments drag the score down: `description` fields (a sentence) count the
  same as `command`. Scoring only `command` would raise `pass` from 0.136 to 0.388. The
  published number keeps every key.

## Verdict

- **Tool choice: confirmed.** Across both evals and both cycles, the distilled model
  chooses the right tool 2.7× to 4.2× more often than its base, and the second cycle
  improved significantly on the first.
- **Full tool calls (tool + arguments): not established.** The structural gate opens
  (0.136 vs 0.000), but the 103 cases come from only 7 projects. At the level where the
  data is independent (per project), `pass` gives +2 −0, p = 0.25, 95% CI [0.000, 0.233].
  `tool_acc` at the same level gives +7 −0, p = 0.0078.

## What the cycles taught (each one measured)

These are the engineering findings that changed the code. Each is pinned by a test.

1. **The chat template was eating the tool calls.** SmolLM3's template only reads
   `message.content` as a string; a structured `tool_calls` field is silently dropped.
   An early cycle trained on 891 examples, 77% "with tool calls", in which the model never
   saw a single call, and the gate gave 0%. Fix: the `hermes` translation writes
   `<think>` and `<tool_call>` inside `content`.
2. **Without a loss mask, 84.5% of the gradient went to context** (system prompt, tool
   menu, tool output) the model never generates. Fix: per-decision loss, where only the
   last assistant turn of each window is labelled.
3. **TRL ≥ 1.x silently re-truncated the data.** It re-applied its own preparation to
   already tokenized data (cutting at 1,024 tokens, where the target is at the end) and
   dropped the examples left without labels: 8,612 windows became ~1,635 (19%) with no
   warning. Fix: preparation skipped, plus a guard that aborts training if the split sizes
   change.
4. **The same template gives two prompts depending on the engine.** Jinja2 (training) and
   minja (llama.cpp in LM Studio) render the tool menu differently (Python `repr` vs JSON).
   Fix: `--mode completions`, where the eval renders the prompt itself with the template
   read from the GGUF, and refuses to compare models whose templates differ.
5. **An exact-match gate cannot open.** Expected argument values have a median of 75
   characters (p90 833), so character-exact equality gave 0.0000 in all 12 recorded runs.
   Fix: the structural gate (`param_struct`), with the exact score still reported.
6. **The generation budget decides the number.** 41.9% of targets exceed 512 tokens,
   because the `<tool_call>` comes after `<think>`. Truncation scores as a wrong decision
   and hurts the model that thinks more. Fix: `max_tokens` 2048 and per-case
   `finish_reason`. Any truncated case invalidates the run, which exits non-zero with no
   verdict.
7. **Memory, not CPU, was the curation bottleneck.** Hydrating the whole store cost
   16.45 GB per pass on a 32 GB machine. Fix: streaming iteration and sketch-only dedup.

## Caveats

- **One person, one corpus.** All data comes from a single developer's sessions; the
  numbers say nothing about other people's data.
- **One run per model** at temperature 0. No variance across seeds or reloads.
- **The historical suite is optimistic.** Both distilled models had seen those sessions
  in training, and its tool menu is reconstructed from observed calls, so it contains the
  target. Only the clean exam keeps whole sessions out of training.
- **The two evals are not comparable with each other.** They used different servers, and
  prompt parity between the backends was not reached.
- **Cycle 2 changed two things at once** (volume and source mix), so the gain cannot be
  attributed to either alone.
- **Training loss on 2× T4 is reported at 2×.** On that setup the Trainer halves the item
  count, which doubles training loss, grad norm and eval loss. Divide by 2 before
  comparing with single-GPU, TPU or local runs.
- **Untested profiles.** Training on AMD/ROCm and on the CPU-only profile is specified but
  has not been exercised on real hardware. The `mistral` template has not been verified
  against a real Ministral tokenizer.

## Reproducing

Every number above comes from an `alambique eval` report
(`~/.alambique/evals/<stamp>-tools.json`). Each report carries a `run` block with the
endpoint, mode, prompt date, token budget, commit and the raw `GET /v1/models` entry of
each model. Paired tests are computed from its `per_case` list. Run your own cycle with
the steps in [distill.md](distill.md).
