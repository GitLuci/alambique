"""ALAMBIQUE_ACCELERATOR=gpu|tpu: the GPU path stays exactly as it was."""

import ast
import os
import re

import pytest
import yaml
from click.testing import CliRunner

from alambique.cli import _load_dotenv, main
from alambique.train.distill import TPU_BATCH, TPU_RECIPE_NOTE, prepare_run


def _config(prep):
    return yaml.safe_load((prep.directory / "config.yaml").read_text(encoding="utf-8"))


def test_gpu_by_default_stays_as_it_was(dataset_dir, recipe, tmp_path):
    prep = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    cfg = _config(prep)
    assert not prep.directory.name.endswith("__tpu")
    assert cfg["accelerator"] == "gpu" and cfg["load_in_4bit"] is True
    assert (cfg["qlora"]["batch_size"], cfg["qlora"]["grad_accum"]) == (
        recipe.qlora["batch_size"],
        recipe.qlora["grad_accum"],
    )
    assert cfg["provenance"]["recipe_note"] is None


def test_tpu_without_nf4_with_global_batch_and_declared_recipe(dataset_dir, recipe, tmp_path):
    gpu = prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs")
    tpu = prepare_run(
        dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs", accelerator="tpu"
    )
    cfg = _config(tpu)
    assert tpu.directory != gpu.directory and tpu.directory.name.endswith("__tpu")
    assert cfg["accelerator"] == "tpu" and cfg["load_in_4bit"] is False
    assert {k: cfg["qlora"][k] for k in TPU_BATCH} == TPU_BATCH
    assert cfg["provenance"]["accelerator"] == "tpu"
    assert cfg["provenance"]["recipe_note"] == TPU_RECIPE_NOTE
    # the same data: only where and how it trains changes
    assert (tpu.directory / "data" / "train.jsonl").read_bytes() == (
        gpu.directory / "data" / "train.jsonl"
    ).read_bytes()


def test_unknown_accelerator_fails(dataset_dir, recipe, tmp_path):
    with pytest.raises(ValueError, match="accelerator"):
        prepare_run(dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs", accelerator="npu")


def test_generated_script_compiles_and_has_both_paths(dataset_dir, recipe, tmp_path):
    prep = prepare_run(
        dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs", accelerator="tpu"
    )
    src = (prep.directory / "train_qlora.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert "xla_fsdp_v2" in src and 'padding="max_length"' in src
    assert "from trl import SFTConfig, SFTTrainer" in src  # the GPU path is still there


def test_dotenv_fills_only_what_is_missing_and_only_alambique(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\nALAMBIQUE_ACCELERATOR='tpu'\nALAMBIQUE_HOME=/x\nOTHER=1\ngarbage\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("ALAMBIQUE_ACCELERATOR", raising=False)
    monkeypatch.delenv("OTHER", raising=False)
    monkeypatch.setenv("ALAMBIQUE_HOME", "/already-set")
    _load_dotenv(env)
    assert os.environ["ALAMBIQUE_ACCELERATOR"] == "tpu"
    assert os.environ["ALAMBIQUE_HOME"] == "/already-set"  # the environment wins
    assert "OTHER" not in os.environ


def test_cli_reads_the_accelerator_from_the_environment(dataset_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("ALAMBIQUE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ALAMBIQUE_ACCELERATOR", "tpu")
    r = CliRunner().invoke(
        main,
        [
            "distill",
            "--dataset",
            str(dataset_dir),
            "--model",
            "smollm3-3b",
            "--profile",
            "cuda-12gb",
        ],
    )
    assert r.exit_code == 0, r.output
    assert "__tpu" in r.output
    r = CliRunner().invoke(main, ["distill", "--accelerator", "npu", "--model", "smollm3-3b"])
    assert r.exit_code != 0


def test_spmd_is_enabled_before_importing_torch_and_transformers(dataset_dir, recipe, tmp_path):
    """As in the probe that worked; a smoke run that enabled it later was SIGKILLed before
    the first step."""
    prep = prepare_run(
        dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs", accelerator="tpu"
    )
    src = (prep.directory / "train_qlora.py").read_text(encoding="utf-8")
    spmd = src.index("xr.use_spmd()")
    # the `import torch` line, not the `import torch_xla` one (which comes earlier, correctly)
    for imp in (
        r"^import torch(?!_)",
        r"^from transformers import",
        r"^from peft import",
        r"^from datasets import",
    ):
        assert spmd < re.search(imp, src, re.M).start(), imp
    assert "tpu: step" in src


def test_tpu_eval_keeps_only_the_loss(dataset_dir, recipe, tmp_path):
    """Without this, the Trainer keeps the whole eval's logits on the host and is SIGKILLed."""
    prep = prepare_run(
        dataset_dir, recipe, "cuda-12gb", runs_dir=tmp_path / "runs", accelerator="tpu"
    )
    src = (prep.directory / "train_qlora.py").read_text(encoding="utf-8")
    start = src.index("from peft import get_peft_model")
    end = src.index("from trl import SFTConfig, SFTTrainer")
    tpu_branch = src[start:end]
    assert "prediction_loss_only=True" in tpu_branch
