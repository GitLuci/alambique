# Distill: doctor · distill · eval

The full cycle, from a curated export to a local model served by Ollama or llama.cpp,
with an objective quality gate. Everything runs on your machine.

```
alambique doctor      # which training profile fits here?
alambique distill     # export -> reproducible QLoRA run
python train_qlora.py # the training itself (hours; see the run's RUN.md)
alambique eval        # did the distilled model beat its base? (the cycle's gate)
```

## 1. `alambique doctor`

Detects the GPU (NVIDIA through `nvidia-smi`; AMD through ROCm), RAM and dependencies,
and selects a training profile:

| Profile | Hardware | Trains up to | Backend |
|---|---|---|---|
| `cuda-12gb` | NVIDIA GPU ≥ 12 GB | 8B | Unsloth or TRL/PEFT |
| `rocm-12gb` | AMD GPU ≥ 12 GB + ROCm ≥ 6.0 (Linux) | 8B | TRL/PEFT (ROCm) |
| `cuda-6gb` | NVIDIA GPU ≥ 6 GB | ~4B (class B, seq 2k) | TRL/PEFT (CUDA) |
| `cpu-12gb` | ≥ 12 GB RAM, no usable GPU | ~4B (overnight) | TRL/PEFT (CPU) |

A GPU below 6 GB falls back (with a diagnosis) to the CPU profile: profiles guarantee a
reliable margin, not the hardware's theoretical maximum.

The training dependencies are heavy and **optional**; install them only on the machine
that will train:

```
pip install alambique[train]     # torch, transformers, peft, trl, datasets, bitsandbytes
pip install unsloth              # optional, NVIDIA: faster and less VRAM
```

## 2. The model catalog (`alambique distill --list`)

The catalog (`alambique/train/catalog.yaml`) is a **data file**: the frontier of small
models moves fast, so re-evaluate it every cycle. Class A = best results (needs a 12 GB
GPU); class B = light, trains even on CPU and becomes a ~2 GB GGUF.

Each entry declares the `hf_id`, the tool-call translation template (`hermes` for
Qwen/SmolLM3, `mistral` for the Mistral family), the profiles it fits and its QLoRA
config. To try models outside the catalog: `--catalog my-catalog.yaml`.

> Check the `hf_id` on Hugging Face before the first training run of each model:
> repository names change more often than this file.

## 3. `alambique distill`

```
alambique distill --model smollm3-3b                # latest export + auto profile
alambique distill --model qwen3-8b --profile cuda-12gb --dataset ~/.alambique/exports/v...
alambique distill --model smollm3-3b --source-tool claude_code   # only one source
```

Contract: distill reads **only** the versioned export (`manifest.yaml` + JSONL), never
the store, so training is reproducible from the artifact. Preparation produces a
self-contained directory in `~/.alambique/runs/`:

- `data/train.jsonl`: one window per tool-call decision, translated from the neutral
  format (`alambique-blocks-v1`) to the target model's template, with the tool menu
  attached. Examples with tool calls are **oversampled** (`tool_weight`) while they are
  a minority; never in eval.
- `data/eval.jsonl`: the held-out set, untouched (no segmentation, no oversampling).
- `config.yaml`: resolved hyperparameters + provenance (dataset version and hash, recipe,
  counts, windows per target tool). On the CPU profile `seq_len` drops to 2048 and the
  base loads without 4-bit (bitsandbytes is GPU-only).
- `train_qlora.py`: a self-contained training script (TRL `SFTTrainer` + PEFT; 4-bit NF4 on
  GPU; per-decision loss mask). Saves `adapters/`, `merged/` and `eval_loss.json`.
- `RUN.md`: the rest of the cycle, step by step: GGUF conversion (llama.cpp), `Q4_K_M`
  quantization (the floor: below it tool calling degrades first), and Ollama registration
  through the `Modelfile`.

`--run` starts training right away; without it you review everything before spending
hours of GPU or CPU.

### Session controls in `train_qlora.py`

Three environment variables, all **off by default**, change only *how much* runs at a
time, never the recipe (data, hyperparameters, mask):

| Variable | Effect | When to use it |
|---|---|---|
| `ALAMBIQUE_MAX_STEPS=N` | N steps and stop | smoke test: validate deps, dtype, template, checkpoint and merge before spending hours |
| `ALAMBIQUE_SAVE_STEPS=N` | checkpoint every N steps (keeps the last 2) instead of per epoch | time-capped sessions where an epoch does not fit |
| `ALAMBIQUE_TIME_BUDGET_S=N` | after N s of loop, save a checkpoint and **exit cleanly** (no eval or merge of the partial run) | environments that kill the process at a cap (Kaggle: 12 h); a killed kernel loses its output, so the script must end itself |

The script prints the resolved values at start (`session: max_steps=... save_steps=...
time_budget_s=...`): provenance in the log, since the variables come from outside the
run directory.

**Resuming** is behaviour, not a switch: if `adapters/` holds a `checkpoint-*`, training
continues from the highest N with the same schedule. To start from scratch, delete
`adapters/`.

Also automatic: **fp16** on GPUs without native bf16 (compute capability < 8: T4, P100,
GTX 10xx/16xx), with the LoRA adapters cast to fp32 (the GradScaler does not unscale
bf16); and a **guard** that aborts if TRL changes the size of the splits. TRL ≥ 1.x
re-applies its own preparation to already tokenized data (a `max_length` of 1024 cutting
the end, where the decision is, and dropping what is left without labels), so the script
passes `skip_prepare_dataset` and `max_length=None` and checks that the trainer received
exactly what `_encode` produced.

## 4. `alambique eval`

```
alambique eval --model alambique-2026-07 --base smollm3:3b
alambique eval --model distilled --base base --mode completions \
    --template-gguf distilled.gguf --template-gguf base.gguf --limit 200
```

The three layers:

1. **Held-out loss**: from training itself (`eval_loss.json` in the run). It measures
   decision tokens only, so it is not comparable with unmasked runs.
2. **Canonical tasks**: `~/.alambique/eval/tasks.yaml` (created with a skeleton the first
   time; edit it with ~20 tasks of *your own*). Each task runs on both models and the
   command writes a side-by-side markdown to `~/.alambique/evals/` for human judgement.
3. **Tool-calling suite**: cases cut from the held-out set at the point where the real
   assistant called a tool; the model under test answers there. Metrics: `tool_acc`,
   `json_valid`, `param_score` (exact), `param_struct` (argument heads) and `pass` (all
   three). The real captured tool menu is used when available; otherwise it is
   reconstructed from observed calls, identically for every model compared.

**Modes.** In `chat` mode the server builds the prompt. In `completions` mode the eval
renders it with the chat template read from the GGUF and the same Jinja2 setup as
training, and refuses to run if the models' templates differ. Only `completions` gives
prompt parity; numbers from the two modes are not comparable.

**When the number is invalid.** Any case cut at the token limit (`max_tokens` 2048 in
completions mode) invalidates the run: no gate verdict, exit code ≠ 0. A load change of a
model during its suite (LM Studio) is flagged in the report.

The default endpoint is local Ollama (`http://127.0.0.1:11434/v1`); any OpenAI-compatible
server works (`--endpoint`). For inference on another machine: run Ollama with
`OLLAMA_HOST=0.0.0.0`, or enable LM Studio's server on the local network (port 1234).

**The cycle's gate:** the distilled model must beat its base on the canonical tasks
**and** on the tool suite; otherwise the cycle failed, so do not ship it. This gate is
also the test of the project's central hypothesis, that narrow fine-tuning recovers
reliable tool calling in models ≤ 4B. See [results.md](results.md) for what it has shown.

### Taking the model to another machine

From the run directory only two files travel: `model-Q4_K_M.gguf` (~2 GB) and the
`Modelfile` (Ollama). The rest (`merged*/`, `model-f16.gguf`, checkpoints) are training
intermediates; `adapters/` is worth archiving, the others can be regenerated.

For **LM Studio** the `Modelfile` is not needed: put the GGUF in its models folder as
`creator/model/file.gguf`. The chat template, tool calling included, is embedded in the
GGUF metadata. On AMD GPUs use the Vulkan runtime with GPU offload. To compare against the
base, download the original model's GGUF at the **same quantization** (Q4_K_M).

## Troubleshooting (Windows)

**`OSError: [WinError 1114] ... c10.dll` when importing torch**: the system's VC++
Redistributable is too old; current torch builds need ≥ 14.38. Without admin rights,
fix it inside the venv:

```
pip install msvc-runtime
copy .venv\Scripts\msvcp140*.dll  .venv\Lib\site-packages\torch\lib\
copy .venv\Scripts\vcruntime140*.dll .venv\Lib\site-packages\torch\lib\
```

(With admin rights, `winget install Microsoft.VCRedist.2015+.x64` fixes it system-wide.)
The same problem hits **llama.cpp binaries** (`llama-quantize.exe` etc.) as a silent
crash: copy the same DLLs next to them. The converter also needs
`pip install gguf sentencepiece`.

**Training Python**: if your main Python is newer than the ML ecosystem's wheels, create
the training venv with an older one (3.12): `py -3.12 -m venv .venv-train`.

## Known limits

- Tool sequences that end in an error are not yet cut at the last valid step; today only
  the quality score penalizes error loops.
- GGUF conversion is orchestrated by instructions (RUN.md), not automated.
- Training on AMD/ROCm and on the CPU-only profile is specified but has not been
  exercised on real hardware.
- The per-decision loss mask uses fixed ChatML markers; with `template: mistral` every
  example would be dropped (found by reading, not by running).
