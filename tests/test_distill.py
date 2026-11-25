import json

import pytest
import yaml

from alambique.core.model import Interaction
from alambique.curation.pipeline import curate
from alambique.dataset import templates
from alambique.dataset.builder import export
from alambique.train.distill import CPU_SEQ_LEN, latest_export, prepare_run
from alambique.train.recipes import load_catalog


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_prepare_run_produces_selfcontained_dir(dataset_dir, recipe, tmp_path):
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    for name in (
        "data/train.jsonl",
        "data/eval.jsonl",
        "config.yaml",
        "train_qlora.py",
        "Modelfile",
        "RUN.md",
    ):
        assert (prep.directory / name).exists(), name

    config = yaml.safe_load((prep.directory / "config.yaml").read_text(encoding="utf-8"))
    assert config["hf_id"] == recipe.hf_id
    assert config["load_in_4bit"] is True
    assert config["provenance"]["dataset_version"] == dataset_dir.name
    assert config["provenance"]["content_hash"]  # tied to the export that produced it


def test_tool_examples_are_oversampled(dataset_dir, recipe, tmp_path):
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    rows = _rows(prep.directory / "data" / "train.jsonl")
    with_tools = [r for r in rows if templates.has_tool_calls(r["messages"])]
    # tool_weight=2 -> every example with tools appears twice in training
    assert prep.tool_examples == 1
    assert prep.oversampled == prep.tool_examples
    assert len(with_tools) == prep.tool_examples * 2
    assert prep.train_examples == len(rows)


def test_messages_are_translated_to_target_template(dataset_dir, recipe, tmp_path):
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    rows = _rows(prep.directory / "data" / "train.jsonl") + _rows(
        prep.directory / "data" / "eval.jsonl"
    )
    flat = json.dumps(rows)
    assert "tool_use" not in flat  # Anthropic blocks do not leak into training
    assert "tool_result" not in flat


def test_prepare_run_attaches_tool_menu(dataset_dir, recipe, tmp_path):
    """Every example with a tool call carries the tool menu, reconstructed by observation
    for collector data (which stores no schemas). Otherwise the model would train without
    seeing the definitions that eval and inference provide."""
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    rows = _rows(prep.directory / "data" / "train.jsonl")
    tool_rows = [r for r in rows if r.get("tools")]
    assert tool_rows, "the example with a tool call must carry a tool menu"
    names = {t["function"]["name"] for r in tool_rows for t in r["tools"]}
    assert "Bash" in names


def test_train_script_injects_tools_into_template(dataset_dir, recipe, tmp_path):
    """The training script must inject the tools into the chat template: TRL does not
    pass the column through on its own, and this is what gives parity with inference."""
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    script = (prep.directory / "train_qlora.py").read_text(encoding="utf-8")
    assert "apply_chat_template(" in script
    assert 'tools=example.get("tools")' in script


def test_train_script_left_truncates_to_preserve_target(dataset_dir, recipe, tmp_path):
    """If an example exceeds seq_len, the old context is cut, not the target (the tool
    call at the end): the other half of segmentation. Truncation is now OURS, in _encode
    (a [-seq_len:] slice after tokenization): TRL's truncation_mode is deprecated for
    removal in 2.0 and cannot be the guarantee."""
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    script = (prep.directory / "train_qlora.py").read_text(encoding="utf-8")
    assert "[-n:]" in script and 'n = cfg["seq_len"]' in script
    assert "truncation_mode" not in script  # the deprecated dependency does not come back
    assert "truncation_side" not in script
    # TRL >= 1.x re-applies its own preparation (max_length=1024, keep_start) to already
    # tokenized data and drops whatever is left without labels: 8,612 -> ~1,635 windows
    # (19%) and 21 of 117 in eval, silently (2026-09-14). Preparation is skipped, with no
    # cut, plus a guard that aborts if the split sizes change.
    assert "max_length=None" in script
    assert '"skip_prepare_dataset": True' in script
    assert "len(ds) != len(data[split])" in script and "raise SystemExit" in script


def test_train_script_masks_loss_to_decision_tokens(dataset_dir, recipe, tmp_path):
    """Per-decision loss: labels cover only the last assistant turn (the segmented
    window's target); the rest is -100. Otherwise >90% of the gradient teaches the model
    to imitate context (system, menu, tool_results) it will never generate, and TRL's
    default collator would undo the mask."""
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    script = (prep.directory / "train_qlora.py").read_text(encoding="utf-8")
    assert "return_offsets_mapping=True" in script
    assert "-100" in script
    assert "rfind(ASSISTANT_START)" in script  # only the LAST assistant turn
    assert "DataCollatorForSeq2Seq" in script
    assert "label_pad_token_id=-100" in script
    assert "without a decision token" in script  # dropping is never silent


def test_prepare_run_records_tool_class_counts(dataset_dir, recipe, tmp_path):
    """The provenance keeps the distribution of target classes: rebalancing without
    measuring almost led to a useless cap (measured, Read was the third class, not the
    dominant one)."""
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    config = yaml.safe_load((prep.directory / "config.yaml").read_text(encoding="utf-8"))
    assert config["provenance"]["tool_class_counts"] == {"Bash": 1}


def test_prepare_run_seq_len_override(dataset_dir, tmp_path):
    """--seq-len overrides the profile cap (e.g. 3072 on cuda-6gb, which has measured VRAM
    headroom); whoever passes the flag accepts the OOM risk."""
    recipe = load_catalog()["smollm3-3b"]
    prep = prepare_run(dataset_dir, recipe, "cuda-6gb", runs_dir=tmp_path / "runs", seq_len=3072)
    config = yaml.safe_load((prep.directory / "config.yaml").read_text(encoding="utf-8"))
    assert config["seq_len"] == 3072


def test_prepare_run_batch_profile_override(dataset_dir, tmp_path):
    """On cuda-6gb the micro-batch goes up to 2 (grad_accum down to 4): the same effective
    batch of 8, ~11% faster (2026-07-09, 5.13 GB peak out of 6). Profiles without a
    measurement keep the recipe's qlora untouched."""
    recipe = load_catalog()["smollm3-3b"]
    prep = prepare_run(dataset_dir, recipe, "cuda-6gb", runs_dir=tmp_path / "runs")
    config = yaml.safe_load((prep.directory / "config.yaml").read_text(encoding="utf-8"))
    assert config["qlora"]["batch_size"] == 2
    assert config["qlora"]["grad_accum"] == 4
    assert config["qlora"]["batch_size"] * config["qlora"]["grad_accum"] == 8

    prep12 = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs12")
    config12 = yaml.safe_load((prep12.directory / "config.yaml").read_text(encoding="utf-8"))
    assert config12["qlora"] == recipe.qlora


def test_prepare_run_segments_multi_tool_interaction(store, recipe, tmp_path):
    """An interaction with N tool calls becomes N training examples, one per decision
    point, each ending on its own target."""
    store.add_interaction(
        Interaction(
            session_id="s-multi",
            source_tool="claude_code",
            messages=[
                {"role": "user", "content": "read a.py and then run the tests"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "a.py"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "contents of a"}
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"cmd": "pytest"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t2", "content": "58 passed"}
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "all green"}]},
            ],
        )
    )
    curate(store)
    dataset_dir = export(store, out_dir=tmp_path / "exports", eval_pct=0).directory
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    # two decision points (Read, Bash) -> two tool windows before oversampling
    assert prep.tool_examples == 2
    rows = _rows(prep.directory / "data" / "train.jsonl")
    tool_rows = [r for r in rows if templates.has_tool_calls(r["messages"])]
    targets = "".join(r["messages"][-1]["content"] for r in tool_rows)
    assert "Read" in targets and "Bash" in targets  # each window ended on its own target


def test_cpu_profile_reduces_seq_len_and_disables_4bit(dataset_dir, tmp_path):
    recipe = load_catalog()["smollm3-3b"]
    prep = prepare_run(dataset_dir, recipe, "cpu-12gb", runs_dir=tmp_path / "runs")
    config = yaml.safe_load((prep.directory / "config.yaml").read_text(encoding="utf-8"))
    assert config["seq_len"] == CPU_SEQ_LEN
    assert config["load_in_4bit"] is False


def test_cuda_6gb_profile_caps_seq_len_but_keeps_4bit(dataset_dir, tmp_path):
    recipe = load_catalog()["smollm3-3b"]
    prep = prepare_run(dataset_dir, recipe, "cuda-6gb", runs_dir=tmp_path / "runs")
    config = yaml.safe_load((prep.directory / "config.yaml").read_text(encoding="utf-8"))
    assert config["seq_len"] == 2048  # tight VRAM
    assert config["load_in_4bit"] is True  # NF4 is what makes the 3B fit in 6 GB


def test_profile_not_supported_by_recipe_fails_early(dataset_dir, recipe, tmp_path):
    with pytest.raises(ValueError, match="does not fit profile"):
        prepare_run(dataset_dir, recipe, "cpu-12gb", runs_dir=tmp_path / "runs")


def test_latest_export_picks_newest(dataset_dir, tmp_path):
    exports = dataset_dir.parent
    newer = exports / "v99999999-000000"
    newer.mkdir()
    (newer / "manifest.yaml").write_text("dataset_version: x", encoding="utf-8")
    assert latest_export(exports) == newer
    assert latest_export(tmp_path / "empty") is None


def test_train_script_runs_on_gpus_without_bf16(dataset_dir, recipe, tmp_path):
    """T4/P100 (Kaggle, free Colab) have no native bf16, and torch.cuda.is_bf16_supported()
    can lie through emulation. The script decides by capability and falls back to fp16,
    in AMP and in the NF4 compute dtype. Without this, the first training run on another
    GPU fails before its first step."""
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    script = (prep.directory / "train_qlora.py").read_text(encoding="utf-8")
    # The decision is by capability, not is_bf16_supported() (emulation would mislead).
    assert "use_bf16 = use_cuda and torch.cuda.get_device_capability()[0] >= 8" in script
    assert "bnb_4bit_compute_dtype=compute_dtype" in script
    assert "bf16=use_bf16" in script and "fp16=use_cuda and not use_bf16" in script
    # The fp16 GradScaler does not unscale fp16/bf16 gradients: adapters in fp32.
    assert "if not use_bf16 and use_cuda:" in script
    assert "p.data = p.data.float()" in script


def _script(dataset_dir, recipe, tmp_path):
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    return (prep.directory / "train_qlora.py").read_text(encoding="utf-8")


# The tests below are CONTENT assertions on the generated script (plus `compile()`): they
# make sure each control is still there with its written semantics; they do not run any
# training (torch is not a development dependency). None of this changes the recipe, only
# how much runs at a time.


def test_train_script_max_steps_smoke(dataset_dir, recipe, tmp_path):
    """ALAMBIQUE_MAX_STEPS: N steps and stop, validating deps/dtype/template/merge before
    spending hours. Off by default (0 -> -1 = use the epochs)."""
    script = _script(dataset_dir, recipe, tmp_path)
    assert 'int(os.environ.get("ALAMBIQUE_MAX_STEPS", "0")) or -1' in script
    assert "max_steps=max_steps" in script


def test_train_script_save_steps(dataset_dir, recipe, tmp_path):
    """ALAMBIQUE_SAVE_STEPS: checkpoint every N steps (save_total_limit 2) instead of per
    epoch, for session time caps. Off by default (per epoch)."""
    script = _script(dataset_dir, recipe, tmp_path)
    assert 'int(os.environ.get("ALAMBIQUE_SAVE_STEPS", "0"))' in script
    assert '"save_strategy": "steps", "save_steps": save_steps, "save_total_limit": 2' in script
    assert 'else {"save_strategy": "epoch"}' in script


def test_train_script_time_budget(dataset_dir, recipe, tmp_path):
    """ALAMBIQUE_TIME_BUDGET_S: after N s of loop, save a checkpoint and exit cleanly
    (SystemExit 0) WITHOUT eval/merge of a partial run; the next session resumes. Off by
    default (0). An environment that kills the process at its cap loses the output, which
    is why the script ends itself."""
    script = _script(dataset_dir, recipe, tmp_path)
    assert 'float(os.environ.get("ALAMBIQUE_TIME_BUDGET_S", "0"))' in script
    assert "control.should_save = True" in script
    assert "control.should_training_stop = True" in script
    assert "if budget.hit:" in script and "raise SystemExit(0)" in script


def test_train_script_resumes_from_last_checkpoint(dataset_dir, recipe, tmp_path):
    """Resuming is behaviour, not a switch: if adapters/ has checkpoint-*, training
    continues from the highest N with the same schedule (starting over on top would be the
    mistake; to start over, delete adapters/). Without a checkpoint, it trains from zero."""
    script = _script(dataset_dir, recipe, tmp_path)
    assert 'glob("checkpoint-*")' in script
    assert "resume_from_checkpoint=str(ckpts[-1]) if ckpts else None" in script


def test_train_script_logs_session_values_and_compiles(dataset_dir, recipe, tmp_path):
    """Provenance: the session's resolved values go to the log, because the environment
    variables come from outside the run dir (a notebook, a cron job) and the log is what
    remains."""
    script = _script(dataset_dir, recipe, tmp_path)
    assert 'print(f"session: max_steps={max_steps} save_steps={save_steps} ' in script
    compile(script, "train_qlora.py", "exec")  # the generated script must be valid Python


def test_source_tool_filters_both_splits_and_shows_in_name_and_provenance(store, recipe, tmp_path):
    """Training on `claude_code` only: proxy rows do not fit in 4,096 tokens."""
    for source in ("claude_code", "proxy"):
        for i in range(3):
            store.add_interaction(
                Interaction(
                    session_id=f"{source}-{i}",
                    source_tool=source,
                    messages=[
                        {"role": "user", "content": f"question {source} {i} with context"},
                        {"role": "assistant", "content": f"answer {source} {i}"},
                    ],
                )
            )
    curate(store)
    d = export(store, out_dir=tmp_path / "exports", eval_pct=0).directory
    everything = prepare_run(d, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    only = prepare_run(
        d, recipe, "cuda-12gb", runs_dir=tmp_path / "runs", source_tools={"claude_code"}
    )
    assert only.directory != everything.directory
    assert only.directory.name.endswith("__only-claude_code")
    assert (only.train_examples, everything.train_examples) == (3, 6)
    prov = yaml.safe_load((only.directory / "config.yaml").read_text(encoding="utf-8"))[
        "provenance"
    ]
    assert prov["source_tools"] == ["claude_code"]
    assert prov["excluded_by_source_tool"] == {"train": 3, "eval": 0}
