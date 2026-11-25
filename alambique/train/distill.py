"""`alambique distill`: prepare (and optionally run) a distillation cycle.

Contract: distill consumes ONLY the versioned export (manifest.yaml + JSONL), never
the store, so training is reproducible from the artifact. Preparation produces a
self-contained run directory:

    runs/<dataset>__<model>__<profile>/
      data/train.jsonl    # segmented per tool-call decision + tool menu
      data/eval.jsonl     # untouched held-out set (no segmentation, no oversampling)
      config.yaml         # resolved hyperparameters + provenance
      train_qlora.py      # self-contained training script (TRL/PEFT)
      Modelfile           # Ollama registration after GGUF conversion
      RUN.md              # step by step: train -> GGUF -> Ollama -> eval

Separating "prepare" from "run" lets you inspect everything before spending hours
of GPU/CPU, and lets the preparation be tested without the training dependencies.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from alambique import __version__, paths
from alambique.dataset import harness, templates
from alambique.train.recipes import Recipe

DATASET_FORMAT = "alambique-blocks-v1"
# Tight profiles: shorter sequences to fit in time (CPU) or VRAM (6 GB).
SEQ_LEN_CAP = {"cpu-12gb": 2048, "cuda-6gb": 2048}
CPU_SEQ_LEN = SEQ_LEN_CAP["cpu-12gb"]  # kept for compatibility: used in tests
# Micro-batch per profile, keeping the effective batch (bs x grad_accum = 8).
# Measured on a 6 GB RTX 3060 (2026-07-09, seq_len 2048): bs=2 peaks at 5.13 GB and
# gives ~11% more tokens/s than bs=1 (25.0 h vs 28.0 h for a 3-epoch run). GPU only:
# on CPU, doubling the micro-batch doubles RAM with no gain.
BATCH_PROFILE = {"cuda-6gb": {"batch_size": 2, "grad_accum": 4}}

#: Where training runs (`ALAMBIQUE_ACCELERATOR`). `gpu` is the default path.
ACCELERATORS = ("gpu", "tpu")
#: On TPU (v5e-8, SPMD) `per_device_train_batch_size` is the GLOBAL batch: 8 x 2 = 16
#: windows per step, the same step as 2x T4 (bs 1 x ga 8 x 2 GPUs). Measured: 5.01 s/step.
TPU_BATCH = {"batch_size": 8, "grad_accum": 2}
#: The TPU recipe is not the GPU one, and that is written into the run's config: without
#: bitsandbytes there is no NF4, and the Trainer's FSDP/XLA path only works on transformers 4.x.
TPU_RECIPE_NOTE = (
    "bf16 LoRA (no QLoRA/NF4); transformers 4.x; FSDPv2/SPMD; fixed padding to seq_len"
)


@dataclass
class RunPrep:
    directory: Path
    train_examples: int
    eval_examples: int
    tool_examples: int
    oversampled: int


def latest_export(exports_dir: Path | None = None) -> Path | None:
    base = exports_dir or paths.alambique_home() / "exports"
    if not base.is_dir():
        return None
    versions = sorted(d for d in base.iterdir() if d.is_dir() and (d / "manifest.yaml").exists())
    return versions[-1] if versions else None


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def prepare_run(
    dataset_dir: Path,
    recipe: Recipe,
    profile: str,
    runs_dir: Path | None = None,
    seq_len: int | None = None,
    source_tools: set[str] | None = None,
    accelerator: str = "gpu",
) -> RunPrep:
    """Prepare the run directory. `seq_len` overrides the profile cap (e.g. 3072 on
    cuda-6gb: a benchmark measured a 4.23 GB peak at 2048, so there is headroom; whoever
    passes the flag accepts the OOM risk).

    `source_tools` restricts rows to those sources, in both splits. Proxy rows carry Claude
    Code's real system prompt (~14.6k tokens at the median) and do not fit a 4,096 window,
    so a cycle may train only on `claude_code`. The filter goes into the run name and the
    provenance."""
    if accelerator not in ACCELERATORS:
        raise ValueError(f"unknown accelerator {accelerator!r} (use: {', '.join(ACCELERATORS)})")
    manifest = yaml.safe_load((dataset_dir / "manifest.yaml").read_text(encoding="utf-8"))
    fmt = str(manifest.get("format", "")).split()[0] if manifest.get("format") else ""
    if fmt != DATASET_FORMAT:
        raise ValueError(
            f"the manifest declares format {fmt!r}; this distill reads {DATASET_FORMAT!r}"
        )
    if profile not in recipe.profiles:
        raise ValueError(
            f"model {recipe.key} does not fit profile {profile} "
            f"(supported profiles: {', '.join(recipe.profiles)})"
        )

    version = manifest["dataset_version"]
    directory = (runs_dir or paths.alambique_home() / "runs") / (
        f"{version}__{recipe.key}__{profile}"
        + (f"__only-{'+'.join(sorted(source_tools))}" if source_tools else "")
        + ("__tpu" if accelerator == "tpu" else "")
    )
    (directory / "data").mkdir(parents=True, exist_ok=True)

    seq_len = seq_len or min(recipe.seq_len, SEQ_LEN_CAP.get(profile, recipe.seq_len))

    tool_examples = 0
    oversampled = 0
    counts = {}
    # Per-class telemetry: training windows per target tool, in the provenance.
    # Rebalancing without measuring was almost a mistake (over-predicting `Read` in eval
    # suggested "Read dominates training"; measured, it was the third class).
    tool_class_counts: dict[str, int] = {}
    outside_source = {"train": 0, "eval": 0}
    #: Proxy rows that are the permission classifier (`harness.prepare`).
    classifier = {"train": 0, "eval": 0}
    for split in ("train", "eval"):
        rows = _load_rows(dataset_dir / manifest["files"][split])
        if source_tools:
            before = len(rows)
            rows = [r for r in rows if r.get("source_tool") in source_tools]
            outside_source[split] = before - len(rows)
        examples: list[dict[str, Any]] = []
        for r in rows:
            # Proxy rows without the harness's own content; other rows pass through
            # untouched. The eval suite calls the same function.
            prepared = harness.prepare(r)
            if prepared is None:
                classifier[split] += 1
                continue
            r = {**r, "messages": prepared[0], "tools": prepared[1]}
            # Tool menu the model is conditioned on in training: the real captured one
            # (proxy) or one reconstructed by observation (JSONL collector), the same
            # fallback as the eval suite, so training and eval see the same menu, and
            # train_qlora.py injects it through the chat template's `tools=`.
            tools = r.get("tools") or templates.reconstruct_tools(r["messages"])
            # Training: one window per tool-call decision point, each with its target
            # intact and the recent context that fits in seq_len. Eval is untouched: the
            # suite already extracts the first tool call per row, and segmenting would
            # break comparability with earlier gates.
            windows = (
                templates.segment_tool_windows(r["messages"], seq_len, tools)
                if split == "train"
                else [r["messages"]]
            )
            for window in windows:
                if split == "train":
                    name = templates.window_target_tool(window)
                    if name:
                        tool_class_counts[name] = tool_class_counts.get(name, 0) + 1
                ex: dict[str, Any] = {"messages": templates.translate(window, recipe.template)}
                if tools:
                    ex["tools"] = tools
                examples.append(ex)
        output = list(examples)
        if split == "train":
            # Examples with tool calls get more weight in sampling: they are the behaviour
            # we most want to transfer. Deterministic extra copies; shuffling is left to
            # the trainer.
            with_tools = [ex for ex in examples if templates.has_tool_calls(ex["messages"])]
            tool_examples = len(with_tools)
            # Segmentation already emits one window per tool-call decision, so tool
            # examples usually DOMINATE training. Oversampling only makes sense while they
            # are still a minority (rebalancing the rare); when they are the majority,
            # duplicating would just double an already tool-heavy set and the training
            # time, highlighting nothing. It adapts to the data on its own.
            if tool_examples * 2 <= len(examples):
                for _ in range(max(recipe.tool_weight, 1) - 1):
                    output.extend(dict(ex) for ex in with_tools)
                    oversampled += len(with_tools)
        with open(directory / "data" / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for row in output:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] = len(output)

    config = {
        "hf_id": recipe.hf_id,
        "template": recipe.template,
        "profile": profile,
        "seq_len": seq_len,
        "accelerator": accelerator,
        "load_in_4bit": profile != "cpu-12gb" and accelerator != "tpu",
        "qlora": {
            **recipe.qlora,
            **(TPU_BATCH if accelerator == "tpu" else BATCH_PROFILE.get(profile, {})),
        },
        "gguf_quant": recipe.gguf_quant,
        "provenance": {
            "dataset_version": version,
            "dataset_dir": str(dataset_dir),
            "content_hash": manifest.get("content_hash"),
            "alambique_version": __version__,
            "recipe": recipe.key,
            "prepared_at": datetime.now(timezone.utc).isoformat(),
            "train_examples": counts["train"],
            "eval_examples": counts["eval"],
            "tool_examples": tool_examples,
            "oversampled": oversampled,
            "source_tools": sorted(source_tools) if source_tools else None,
            "accelerator": accelerator,
            "recipe_note": TPU_RECIPE_NOTE if accelerator == "tpu" else None,
            "excluded_by_source_tool": outside_source,
            "excluded_permission_classifier": classifier,
            "tool_class_counts": dict(sorted(tool_class_counts.items(), key=lambda kv: -kv[1])),
        },
    }
    (directory / "config.yaml").write_text(
        "# Generated by alambique distill; edit before training if you want.\n"
        + yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (directory / "train_qlora.py").write_text(TRAIN_SCRIPT, encoding="utf-8")
    (directory / "Modelfile").write_text(_modelfile(recipe), encoding="utf-8")
    (directory / "RUN.md").write_text(_run_md(recipe, profile, version), encoding="utf-8")

    return RunPrep(
        directory=directory,
        train_examples=counts["train"],
        eval_examples=counts["eval"],
        tool_examples=tool_examples,
        oversampled=oversampled,
    )


def execute_run(directory: Path) -> int:
    """Run the prepared training (blocking; hours). Requires alambique[train]."""
    proc = subprocess.run([sys.executable, "train_qlora.py"], cwd=directory)
    return proc.returncode


def _modelfile(recipe: Recipe) -> str:
    return (
        f"# Ollama registration after GGUF conversion (see RUN.md).\n"
        f"# The chat template comes from the GGUF's own metadata.\n"
        f"FROM ./model-{recipe.gguf_quant}.gguf\n"
        f"PARAMETER temperature 0.2\n"
    )


def _run_md(recipe: Recipe, profile: str, dataset_version: str) -> str:
    month = datetime.now(timezone.utc).strftime("%Y-%m")
    return f"""# Distillation cycle: {recipe.key} · {profile} · dataset {dataset_version}

## 1. Train (QLoRA)

```
pip install alambique[train]
python train_qlora.py
```

Output goes to `adapters/` (LoRA) and `merged/` (merged model, ready to convert).
`eval_loss.json` holds the held-out loss (eval layer 1).

On an NVIDIA GPU, `pip install unsloth` beforehand speeds training up (optional).

## 2. Convert to GGUF (llama.cpp)

```
git clone https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements.txt
python llama.cpp/convert_hf_to_gguf.py merged/ --outfile model-f16.gguf
llama-quantize model-f16.gguf model-{recipe.gguf_quant}.gguf {recipe.gguf_quant}
```

{recipe.gguf_quant} is the quantization floor: below it, tool-calling reliability
degrades before chat quality does.

## 3. Register with Ollama

```
ollama create alambique-{month} -f Modelfile
ollama run alambique-{month}
```

## 4. Evaluate (the cycle's gate)

```
alambique eval --model alambique-{month} --base <base-model-in-ollama>
```

The distilled model must beat the base on the canonical tasks AND on the
tool-calling suite; otherwise the cycle failed (do not ship it).
"""


# Self-contained script: plain TRL/PEFT, which works on all three profiles.
# A constant (not an f-string): the script reads everything from the config.yaml next to it.
TRAIN_SCRIPT = '''"""QLoRA training generated by `alambique distill`; reads config.yaml next to it.

Requires `pip install alambique[train]`. Works on all three profiles: CUDA loads the
base in 4-bit NF4 (bitsandbytes); CPU trains LoRA without quantization (bitsandbytes is
GPU-only), slower but the same process. A GPU without native bf16 (T4/P100, e.g. Kaggle
or free Colab) trains in fp16.
Session environment variables: ALAMBIQUE_MAX_STEPS (smoke test), ALAMBIQUE_SAVE_STEPS
(checkpoint every N steps); resumes on its own from the last checkpoint in adapters/.
"""

import json
import os
import time
from pathlib import Path

import yaml

HERE = Path(__file__).parent
cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
# TPU (measured 5.01 s/step): FSDPv2 over SPMD, bf16 LoRA without NF4 (bitsandbytes is
# CUDA-only). The Trainer's FSDP/XLA path only works on transformers 4.x. SPMD must be
# enabled BEFORE importing torch/transformers/peft: a smoke run that enabled it later was
# SIGKILLed before the first step.
use_tpu = cfg.get("accelerator") == "tpu"
if use_tpu:
    os.environ.setdefault("XLA_USE_SPMD", "1")
    import torch_xla.runtime as xr

    xr.use_spmd()

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    TrainerCallback,
)

use_cuda = torch.cuda.is_available()
# Native bf16 only from Ampere on (capability 8.0). T4 (7.5) and P100 (6.0), the GPUs
# on Kaggle and free Colab, do not have it, and torch.cuda.is_bf16_supported() may
# answer True through (slow) EMULATION, so the check is on the capability. Without bf16,
# training runs in fp16 (AMP) and the NF4 compute dtype drops to fp16 as well.
use_bf16 = use_cuda and torch.cuda.get_device_capability()[0] >= 8
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

# transformers >= 5 (used to be torch_dtype). On GPU the dtype follows the compute dtype
# (fp16 on a T4: non-quantized weights in bf16 on a GPU without bf16 would hit emulation).
model_kwargs = (
    {"dtype": torch.bfloat16, "use_cache": False}
    if use_tpu
    else {"dtype": compute_dtype if use_cuda else "auto"}
)
if use_cuda and cfg["load_in_4bit"]:
    from transformers import BitsAndBytesConfig

    model_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"])
# Explicit fused attention (do not rely on auto-detection falling back to eager).
# On TPU, `eager`: the one measured with XLA's FSDPv2.
model_kwargs["attn_implementation"] = "eager" if use_tpu else "sdpa"
model = AutoModelForCausalLM.from_pretrained(cfg["hf_id"], **model_kwargs)

data = load_dataset(
    "json",
    data_files={
        "train": str(HERE / "data" / "train.jsonl"),
        "eval": str(HERE / "data" / "eval.jsonl"),
    },
)


# Per-decision loss: a segmented window ends on the assistant turn that IS the target.
# Standard SFT puts cross-entropy on 100% of tokens (system, tool menu, tool_result
# dumps) and the target (~50-150 tokens) becomes <10% of the gradient. Here the labels
# cover ONLY the content of the last assistant turn (+ <|im_end|>, to learn to stop);
# the rest is -100 (ignored by the loss). Each decision is trained exactly once, in the
# window where it is the target; in later windows it shows up as context, and context
# produces no loss.
ASSISTANT_START = "<|im_start|>assistant\\n"
TURN_END = "<|im_end|>"


def _decision_span(text):
    """[start, end) span of the content of the LAST assistant turn in the text."""
    i = text.rfind(ASSISTANT_START)
    if i == -1:
        return None
    start = i + len(ASSISTANT_START)
    j = text.find(TURN_END, start)
    end = len(text) if j == -1 else j + len(TURN_END)
    return start, end


def _encode(example):
    # Render with the REAL chat template, injecting the tool definitions through
    # `tools=` (TRL does not pass a `tools` column to the template on its own). It is the
    # same path serving uses at inference/eval time: train/eval parity.
    text = tokenizer.apply_chat_template(
        example["messages"],
        tools=example.get("tools") or None,
        tokenize=False,
    )
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    labels = [-100] * len(enc["input_ids"])
    span = _decision_span(text)
    if span:
        s, e = span
        for k, (a, b) in enumerate(enc["offset_mapping"]):
            if a < e and b > s:  # any overlap with the decision span
                labels[k] = enc["input_ids"][k]
    # OUR OWN left truncation (not TRL's collator, whose keep_end mode is deprecated for
    # removal in 2.0): cut the oldest context and keep the end, where segmentation puts
    # the target.
    n = cfg["seq_len"]
    return {
        "input_ids": enc["input_ids"][-n:],
        "attention_mask": enc["attention_mask"][-n:],
        "labels": labels[-n:],
    }


for split in ("train", "eval"):
    before = len(data[split])
    data[split] = data[split].map(_encode, remove_columns=data[split].column_names)
    data[split] = data[split].filter(lambda ex: any(l != -100 for l in ex["labels"]))
    dropped = before - len(data[split])
    if dropped:  # "no silent caps": dropping is never silent
        print(f"warning: {dropped} {split} examples without a decision token were dropped")

q = cfg["qlora"]
peft_config = LoraConfig(
    r=q["r"],
    lora_alpha=q["alpha"],
    lora_dropout=q["dropout"],
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)
# Packing stays OFF on purpose: TRL's BFD truncates the overflow by dropping the END (the
# target) and needs FlashAttention to avoid contaminating examples packed together, which
# is unsafe with sdpa (FA2 does not install easily on Windows). Do not turn it on without
# revisiting segmentation.
# Session controls via environment variables (they do not change the recipe, only how
# much runs at a time):
#   ALAMBIQUE_MAX_STEPS      smoke test: N steps and stop (validates deps, dtype, template,
#                            checkpoint and merge before spending hours).
#   ALAMBIQUE_SAVE_STEPS     checkpoint every N steps instead of per epoch, for environments
#                            with a time cap (Kaggle: 12 h per session), where a whole epoch
#                            may not fit.
#   ALAMBIQUE_TIME_BUDGET_S  stop training (saving a checkpoint) after N seconds of loop: the
#                            session ends CLEANLY before the cap (if the environment kills the
#                            process, the output is lost) and the next one resumes from the
#                            checkpoint with the same schedule.
max_steps = int(os.environ.get("ALAMBIQUE_MAX_STEPS", "0")) or -1
save_steps = int(os.environ.get("ALAMBIQUE_SAVE_STEPS", "0"))
time_budget_s = float(os.environ.get("ALAMBIQUE_TIME_BUDGET_S", "0"))
# Provenance in the log: this session's resolved values (environment variables may come
# from outside the run dir, such as a notebook or a cron job, and the log is what remains).
print(f"session: max_steps={max_steps} save_steps={save_steps} time_budget_s={time_budget_s:g}")


class _TimeBudget(TrainerCallback):
    def __init__(self, budget_s):
        self.budget_s = budget_s
        self.t0 = time.time()
        self.hit = False

    def on_step_end(self, args, state, control, **kwargs):
        if self.budget_s and time.time() - self.t0 > self.budget_s:
            control.should_save = True
            control.should_training_stop = True
            self.hit = True
        return control


budget = _TimeBudget(time_budget_s)
save_kwargs = (
    {"save_strategy": "steps", "save_steps": save_steps, "save_total_limit": 2}
    if save_steps
    else {"save_strategy": "epoch"}
)
if use_tpu:
    from peft import get_peft_model
    from transformers import Trainer, TrainingArguments

    layer_cls = type(model.model.layers[0]).__name__
    model = get_peft_model(model, peft_config)
    args = TrainingArguments(
        output_dir=str(HERE / "adapters"),
        # With SPMD, `per_device_*_batch_size` is the GLOBAL batch (split across the 8 chips).
        per_device_train_batch_size=q["batch_size"],
        per_device_eval_batch_size=q["batch_size"],
        gradient_accumulation_steps=q["grad_accum"],
        num_train_epochs=q["epochs"],
        max_steps=max_steps,
        learning_rate=float(q["lr"]),
        optim="adamw_torch",
        logging_steps=10,
        eval_strategy="epoch",
        # Loss only: without this the Trainer keeps the whole eval's logits on the host
        # (288 x 4096 x 128k vocab ~ 300 GB) and the process is SIGKILLed half way through
        # the eval. The GPU branch's SFTTrainer does not keep them.
        prediction_loss_only=True,
        report_to=[],
        dataloader_drop_last=True,  # required with SPMD
        fsdp="full_shard",
        fsdp_config={
            "fsdp_transformer_layer_cls_to_wrap": [layer_cls],
            "xla": True,
            "xla_fsdp_v2": True,
            # XLA's gradient checkpointing: HF's did not free HBM
            "xla_fsdp_grad_ckpt": True,
        },
        **save_kwargs,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=data["train"],
        eval_dataset=data["eval"],
        # FIXED shape: every new shape is an XLA compilation (~6 min).
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, label_pad_token_id=-100, padding="max_length", max_length=cfg["seq_len"]
        ),
    )

    class _TpuStep(TrainerCallback):
        """One print per step, flushed: an earlier smoke run died without a line saying where."""

        def __init__(self):
            self.t = time.time()

        def on_step_end(self, args, state, control, **kwargs):
            now = time.time()
            print(f"tpu: step {state.global_step} in {now - self.t:.1f} s", flush=True)
            self.t = now

    trainer.add_callback(_TpuStep())
    n_eval = len(data["eval"])
    print(
        f"tpu: global batch {q['batch_size']} x {q['grad_accum']}; the eval uses "
        f"{n_eval - n_eval % q['batch_size']} of {n_eval} (dataloader_drop_last, SPMD)"
    )
else:
    from trl import SFTConfig, SFTTrainer

    args = SFTConfig(
        output_dir=str(HERE / "adapters"),
        per_device_train_batch_size=q["batch_size"],
        gradient_accumulation_steps=q["grad_accum"],
        num_train_epochs=q["epochs"],
        max_steps=max_steps,
        learning_rate=float(q["lr"]),
        # The dataset arrives READY: tokenized, left-truncated and with labels masked by
        # _encode above. Without these two lines TRL (>= 1.x) re-applies its own
        # preparation to already tokenized data: a default max_length of 1024 cutting the
        # END (the target), and then it drops the examples left without labels, 8,612 ->
        # ~1,635 windows (19%) and 21 of 117 in eval, silently (measured on 2x T4,
        # 2026-09-14). skip_prepare_dataset skips all of that; max_length=None guarantees
        # "no cut" if preparation runs for any reason.
        max_length=None,
        dataset_kwargs={"skip_prepare_dataset": True},
        # Paged 8-bit optimizer states: less VRAM held by Adam, more headroom for
        # activations on the 6 GB profile. GPU-only (bitsandbytes).
        optim="paged_adamw_8bit" if use_cuda else "adamw_torch",
        gradient_checkpointing=use_cuda,
        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,
        logging_steps=10,
        eval_strategy="epoch",
        report_to=[],
        **save_kwargs,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        train_dataset=data["train"],
        eval_dataset=data["eval"],
        peft_config=peft_config,
        # Dynamic padding that respects the -100 labels (label_pad_token_id). TRL's
        # default collator would rebuild labels = input_ids and undo the decision mask.
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
    )
# "No silent caps" guard against the dependency: TRL must not have changed the size of
# the splits. If it did, better to fail now than to train for hours on a subset without
# knowing.
for split, ds in (("train", trainer.train_dataset), ("eval", trainer.eval_dataset)):
    if len(ds) != len(data[split]):
        raise SystemExit(
            f"TRL changed the {split} dataset: {len(data[split])} -> {len(ds)} examples"
            "; refusing to train blind (see max_length/skip_prepare_dataset)"
        )
print(f"train: {len(trainer.train_dataset)} examples · eval: {len(trainer.eval_dataset)}")

# fp16 (AMP) requires trainable parameters in fp32: the GradScaler does not unscale fp16/bf16
# gradients ("not implemented for 'BFloat16'", seen on a T4 on 2026-09-14, where PEFT/TRL
# left the LoRA adapters in bf16 despite an fp16 base). With native bf16 this is not needed
# and nothing is touched.
if not use_bf16 and use_cuda:
    census = {}
    for p in trainer.model.parameters():
        if p.requires_grad:
            census[str(p.dtype)] = census.get(str(p.dtype), 0) + p.numel()
            if p.dtype in (torch.float16, torch.bfloat16):
                p.data = p.data.float()
    print(f"trainable parameters by dtype before the fp32 cast: {census}")

# Resume from the last checkpoint in adapters/, if any: a time-capped session (Kaggle)
# continues where it stopped instead of starting over. Without a checkpoint, it trains
# from the start.
ckpts = sorted(
    (HERE / "adapters").glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1])
)
if ckpts:
    print(f"resuming from {ckpts[-1].name}")
trainer.add_callback(budget)
trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)
if budget.hit:
    print(
        f"time budget ({time_budget_s:.0f} s) exhausted at step "
        f"{trainer.state.global_step}/{trainer.state.max_steps}: checkpoint saved in adapters/. "
        "PARTIAL training: run again (same run dir) to resume; no eval/merge now."
    )
    raise SystemExit(0)

# Careful when comparing runs: with the mask, eval_loss measures ONLY the decision tokens,
# so it is not comparable with the eval_loss of older runs (which averaged over
# system/menu/tool_results).
metrics = trainer.evaluate()
(HERE / "eval_loss.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(f"eval: {metrics}")

trainer.save_model()  # final adapter in adapters/

# Merge in bf16 from a base RELOADED without quantization: merge_and_unload() on the 4-bit
# model would save NF4 weights, which the GGUF conversion (convert_hf_to_gguf.py) cannot
# consume. On CPU so it does not compete for VRAM.
del trainer, model
if use_cuda:
    torch.cuda.empty_cache()
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(cfg["hf_id"], dtype=torch.bfloat16)
merged = PeftModel.from_pretrained(base, HERE / "adapters").merge_and_unload()
merged.save_pretrained(HERE / "merged", safe_serialization=True)
tokenizer.save_pretrained(HERE / "merged")
print("ok: adapters/ and merged/ (bf16) saved. Next step: GGUF (see RUN.md).")
'''
