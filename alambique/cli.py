"""Alambique CLI: one command per pipeline stage.

Capture and curate: ingest, curate, export, stats, search, mcp, rules, proxy.
Distill and evaluate: doctor, distill, eval, exam.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import click

from alambique import __version__
from alambique.core.store import Store


@click.group()
@click.version_option(__version__, prog_name="alambique")
def main() -> None:
    """Collect your AI interactions today. Distill your own local assistant tomorrow."""
    _load_dotenv()


def _load_dotenv(path: Path | None = None) -> None:
    """Read `ALAMBIQUE_*` variables from a `.env` in the current folder without
    overriding the environment (the environment wins). Lets you switch accelerators
    without touching code, e.g. `ALAMBIQUE_ACCELERATOR=tpu` in `.env`."""
    path = path or Path.cwd() / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (x.strip() for x in line.split("=", 1))
        if key.startswith("ALAMBIQUE_"):
            os.environ.setdefault(key, value.strip("\"'"))


@main.command()
@click.option(
    "--session",
    "session_path",
    type=click.Path(exists=True, path_type=Path),
    help="Ingest one specific JSONL transcript (used by the SessionEnd hook).",
)
@click.option(
    "--all",
    "ingest_all_flag",
    is_flag=True,
    help="Scan every Claude Code session (idempotent).",
)
@click.option(
    "--projects-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override the ~/.claude/projects directory.",
)
@click.option(
    "--from",
    "from_db",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Import the interactions of another alambique.db (opened read-only).",
)
@click.option(
    "--no-backup",
    is_flag=True,
    help="Skip the store snapshot before importing "
    "(only if you already have a snapshot taken before the write).",
)
def ingest(
    session_path: Path | None,
    ingest_all_flag: bool,
    projects_dir: Path | None,
    from_db: Path | None,
    no_backup: bool,
) -> None:
    """Ingest Claude Code sessions into the store."""
    from alambique.collectors.claude_code import collector

    if from_db:
        _ingest_from_db(from_db, backup=not no_backup)
        return

    if not session_path and not ingest_all_flag:
        raise click.UsageError("pass --session <path>, --all or --from <db>")

    with Store() as store:
        if session_path:
            results = [collector.ingest_session(store, session_path)]
        else:
            results = collector.ingest_all(store, projects_dir)

    created = sum(r.interactions_created for r in results)
    dups = sum(r.duplicates for r in results)
    click.echo(
        f"{len(results)} session(s) processed: {created} new interaction(s), {dups} already known."
    )
    for r in results:
        if r.skipped_lines:
            click.echo(
                f"  warning: {r.skipped_lines} unreadable line(s) in {r.session_path}", err=True
            )


def _ingest_from_db(from_db: Path, *, backup: bool) -> None:
    """Import from another store. Takes a snapshot before writing."""
    from datetime import datetime

    from alambique.collectors.store_db import SourceSchemaError, import_from_db

    with Store() as store:
        before = store.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
        oldest = store.conn.execute(
            "SELECT MIN(timestamp) FROM interactions WHERE timestamp IS NOT NULL"
        ).fetchone()[0]
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        click.echo(f"destination before: {before} interaction(s), oldest {oldest} (read {now})")

        if backup:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            target = store.path.with_name(f"alambique-{stamp}.backup.db")
            store.backup_to(target)
            click.echo(f"store snapshot at {target} ({target.stat().st_size} bytes)")

        try:
            result = import_from_db(
                store,
                from_db,
                on_skip=lambda ref: click.echo(f"  warning: unreadable row {ref}", err=True),
            )
        except SourceSchemaError as exc:
            raise click.ClickException(str(exc)) from exc

        after = store.conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
        new_oldest = store.conn.execute(
            "SELECT MIN(timestamp) FROM interactions WHERE timestamp IS NOT NULL"
        ).fetchone()[0]

    click.echo(
        f"{result.rows_read} row(s) read from {from_db}: "
        f"{result.interactions_created} new, {result.duplicates} already known"
        + (f", {result.rows_skipped} skipped" if result.rows_skipped else "")
        + "."
    )
    if result.json_losses:
        sample = ", ".join(result.json_losses[:5])
        ellipsis = "..." if len(result.json_losses) > 5 else ""
        click.echo(
            f"  warning: {len(result.json_losses)} JSON field(s) from the source were unusable "
            f"and came in empty. Counted only on rows that went in; what a skipped row lost "
            f"counts under 'skipped', not here: {sample}{ellipsis}",
            err=True,
        )
    click.echo(f"destination after: {after} interaction(s), oldest {new_oldest}")


@main.command()
@click.option(
    "--rescrub",
    is_flag=True,
    help="Re-apply the scrub to the whole store (use after updating detection patterns).",
)
def curate(rescrub: bool) -> None:
    """Run curation: proxy session collapse -> scrub -> dedup -> score."""
    from alambique.curation.pipeline import curate as run_curation

    with Store() as store:
        report = run_curation(store, rescrub=rescrub)
    click.echo(f"collapse: {report.collapsed} fragmented proxy snapshot(s) removed")
    if report.forked_sessions:
        click.echo(
            f"  warning: {len(report.forked_sessions)} session(s) with divergent content "
            "under the same id were not collapsed; review them manually:",
            err=True,
        )
        for session_id in report.forked_sessions:
            click.echo(f"    {session_id}", err=True)
    click.echo(f"scrub: {report.scrubbed} new, {report.redacted} with redacted secret(s)")
    if report.secrets_found:
        for kind, n in sorted(report.secrets_found.items()):
            click.echo(f"  <REDACTED:{kind}>: {n}")
    click.echo(f"dedup: {report.duplicates} near-duplicate(s) marked")
    click.echo(f"score: {report.scored} interaction(s) scored")


@main.command()
@click.option(
    "--min-score", default=0.5, show_default=True, help="Quality cut-off; golden always goes in."
)
@click.option(
    "--eval-pct",
    default=10,
    show_default=True,
    help="Eval split percentage (deterministic per session: no conversation crosses over).",
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: ~/.alambique/exports).",
)
@click.option(
    "--held-out",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help=(
        "Freeze the eval to a list of ids instead of drawing it: an export directory, "
        "a .jsonl, or a text file with one id per line. Other rows from those ids' "
        "sessions leave training."
    ),
)
@click.option(
    "--held-out-sessions",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "File with one session_id per line (the per-session exam, frozen with "
        "`alambique exam draw-sessions`): every row of those sessions goes to the "
        "eval and none to training."
    ),
)
def export(
    min_score: float,
    eval_pct: int,
    out: Path | None,
    held_out: Path | None,
    held_out_sessions: Path | None,
) -> None:
    """Export the curated dataset (versioned JSONL + manifest.yaml).

    No session ever crosses the train/eval boundary, on any path."""
    from alambique.dataset.builder import export as run_export
    from alambique.dataset.held_out import HeldOutIncomplete, load, load_sessions

    frozen = load(held_out) if held_out else None
    if frozen is not None:
        click.echo(
            f"frozen held-out set: {len(frozen.ids)} id(s) from {frozen.source}"
            + (f" (export {frozen.frozen_from})" if frozen.frozen_from else ""),
            err=True,
        )
    sessions = load_sessions(held_out_sessions) if held_out_sessions else None
    if sessions:
        click.echo(
            f"per-session held-out: {len(sessions)} session(s) from {held_out_sessions}", err=True
        )

    with Store() as store:
        try:
            result = run_export(
                store,
                out_dir=out,
                min_score=min_score,
                eval_pct=eval_pct,
                held_out=frozen,
                held_out_sessions=sessions,
            )
        except HeldOutIncomplete as exc:
            # Fail loudly with nothing written: an eval that silently shrinks is two
            # numbers under one name. To continue, reopen the cycle and register the
            # list again.
            raise click.ClickException(str(exc)) from exc

    click.echo(f"{result.directory}")
    click.echo(
        f"train: {result.train}  eval: {result.eval}  "
        f"golden: {result.golden}  near-dups excluded: {result.excluded_duplicates}"
    )
    # The table goes to stderr on **every** run: a trigger someone has to remember to
    # check is not a trigger. It goes into the manifest only when frozen: without a
    # freeze, the verdict has no action attached.
    click.echo("composition by source_tool (train x held-out):", err=True)
    for f in result.families:
        click.echo(
            f"  {f.name}: train {f.n_train} ({f.pct_train:.1%})  "
            f"held-out {f.n_eval} ({f.pct_eval:.1%})  trigger: {f.verdict}",
            err=True,
        )


@main.command()
def stats() -> None:
    """Store counts (source, status, curation)."""
    with Store() as store:
        click.echo(json.dumps(store.stats(), indent=2, ensure_ascii=False))


@main.command()
@click.argument("query")
@click.option("--golden", is_flag=True, help="Only examples marked as golden.")
@click.option("--limit", default=10, show_default=True)
def search(query: str, golden: bool, limit: int) -> None:
    """Full-text search over the captured history."""
    with Store() as store:
        hits = store.search(query, limit=limit, golden=golden or None)
    if not hits:
        click.echo("no results.")
        return
    for h in hits:
        star = "★ " if h["golden"] else "  "
        click.echo(
            f"{star}{h['id'][:8]}  {h['source_tool']:<12} "
            f"{(h['timestamp'] or '?')[:19]}  {h['snippet']}"
        )


@main.command()
def mcp() -> None:
    """Start the MCP server (stdio) for clients such as Claude Code and Cursor."""
    from alambique.mcp.server import run

    run()


@main.command()
@click.option(
    "--port",
    default=4141,
    show_default=True,
    envvar="ALAMBIQUE_PROXY_PORT",
    help="Port on localhost (the bind is always 127.0.0.1; there is no host option).",
)
@click.option(
    "--anthropic-upstream",
    default="https://api.anthropic.com",
    show_default=True,
    envvar="ALAMBIQUE_UPSTREAM_ANTHROPIC",
    help="Real Anthropic Messages API upstream.",
)
@click.option(
    "--openai-upstream",
    default="https://api.openai.com",
    show_default=True,
    envvar="ALAMBIQUE_UPSTREAM_OPENAI",
    help="Real OpenAI Chat Completions upstream.",
)
def proxy(port: int, anthropic_upstream: str, openai_upstream: str) -> None:
    """Start the observer: real-time capture by protocol interception."""
    from alambique.proxy.server import run

    run(port, anthropic_upstream=anthropic_upstream, openai_upstream=openai_upstream)


@main.command()
@click.argument("client", type=click.Choice(["claude-code", "cursor", "generic"]))
def rules(client: str) -> None:
    """Print the rules snippet that makes a client call Alambique's tools."""
    snippet = (
        "## Alambique\n"
        "- When you finish a relevant task (generated code, an architecture\n"
        "  decision, a non-trivial fix), call the `capture_interaction` tool of\n"
        "  the `alambique` server with the essential exchange.\n"
        '- When the user asks to "save this exchange", call `tag_golden`.\n'
        "- Confirmations are one line; do not repeat the captured content.\n"
    )
    target = {
        "claude-code": "CLAUDE.md",
        "cursor": ".cursorrules",
        "generic": "the client's system prompt",
    }[client]
    click.echo(f"# Paste into {target}:\n\n{snippet}")
    if client == "claude-code":
        click.echo(
            "# Register the server:\n"
            "#   claude mcp add alambique -- alambique mcp\n"
            "# (or `uvx alambique mcp` once published)"
        )


@main.command()
def doctor() -> None:
    """Detect the hardware and say which training profile fits this machine."""
    from alambique.train import doctor as doc

    report = doc.collect()
    diagnosis = doc.diagnose(report)

    for gpu in report.gpus:
        click.echo(f"GPU: {gpu.name} ({gpu.vram_mb} MB, {gpu.vendor})")
    if not report.gpus:
        click.echo("GPU: none detected" + (" (ROCm present)" if report.rocm_available else ""))
    click.echo(
        f"RAM: {report.ram_mb // 1024} GB · free disk in ~/.alambique: "
        f"{report.disk_free_gb:.0f} GB · python {report.python} · {report.platform}"
    )
    for reason in diagnosis.reasons:
        click.echo(f"  note: {reason}")

    if diagnosis.profile is None:
        click.echo("profile: NONE (this machine does not meet the project's training minimum)")
        raise SystemExit(1)

    click.echo(f"profile: {diagnosis.profile}, trains up to {diagnosis.max_model} (4-bit QLoRA)")
    click.echo(f"backend: {diagnosis.backend}")
    if diagnosis.missing_packages:
        click.echo(
            f"missing training dependencies: {', '.join(diagnosis.missing_packages)}\n"
            "  install with: pip install alambique[train]"
        )
    else:
        click.echo("training dependencies: ok")


@main.command()
@click.option(
    "--dataset",
    "dataset_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Export directory (default: the most recent one in ~/.alambique/exports).",
)
@click.option("--model", "model_key", default=None, help="Catalog model (see --list).")
@click.option(
    "--profile",
    default="auto",
    show_default=True,
    help="Hardware profile (auto = detect with doctor).",
)
@click.option(
    "--catalog",
    "catalog_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Alternative catalog (default: the one shipped in the package).",
)
@click.option("--run", "execute", is_flag=True, help="Run training after preparing (hours).")
@click.option("--list", "list_models", is_flag=True, help="List the catalog models and exit.")
@click.option(
    "--seq-len",
    "seq_len",
    type=int,
    default=None,
    help="Override the profile's seq_len (e.g. 3072 on cuda-6gb; the OOM risk is yours).",
)
@click.option(
    "--accelerator",
    type=click.Choice(["gpu", "tpu"]),
    default="gpu",
    show_default=True,
    envvar="ALAMBIQUE_ACCELERATOR",
    help=(
        "Where training runs. `tpu`: bf16 LoRA without NF4, global batch 8 x 2, "
        "transformers 4.x; the run name gets a `__tpu` suffix. Also read from `.env`."
    ),
)
@click.option(
    "--source-tool",
    "source_tools",
    multiple=True,
    help=(
        "Only rows from this source (`claude_code`, `proxy`, ...); can be repeated. "
        "Recorded in the run name and its provenance."
    ),
)
def distill(
    dataset_dir: Path | None,
    model_key: str | None,
    profile: str,
    catalog_path: Path | None,
    execute: bool,
    list_models: bool,
    seq_len: int | None,
    source_tools: tuple[str, ...],
    accelerator: str,
) -> None:
    """Prepare (and optionally run) a QLoRA distillation cycle."""
    from alambique.train import distill as dst
    from alambique.train import doctor as doc
    from alambique.train.recipes import load_catalog

    catalog = load_catalog(catalog_path)
    if list_models:
        for key, r in catalog.items():
            click.echo(
                f"{key:<18} {r.hf_id:<42} class {r.model_class} · "
                f"{r.template} · profiles: {', '.join(r.profiles)}"
            )
        return
    if not model_key:
        raise click.UsageError("pass --model (see the options with --list)")
    if model_key not in catalog:
        raise click.UsageError(f"model {model_key!r} is not in the catalog (see --list)")
    recipe = catalog[model_key]

    if profile == "auto":
        diagnosis = doc.diagnose(doc.collect())
        if diagnosis.profile is None:
            raise click.ClickException(
                "no training profile fits this machine (run `alambique doctor`)"
            )
        profile = diagnosis.profile
        click.echo(f"detected profile: {profile}")

    dataset_dir = dataset_dir or dst.latest_export()
    if dataset_dir is None:
        raise click.ClickException("no export found: run `alambique export` first")

    if seq_len:
        cap = dst.SEQ_LEN_CAP.get(profile)
        if cap and seq_len > cap:
            click.echo(f"warning: seq_len {seq_len} is above the profile cap ({cap}); OOM risk")
    prep = dst.prepare_run(
        dataset_dir,
        recipe,
        profile,
        seq_len=seq_len,
        source_tools=set(source_tools) or None,
        accelerator=accelerator,
    )
    click.echo(f"{prep.directory}")
    click.echo(
        f"train: {prep.train_examples} examples ({prep.tool_examples} with tools, "
        f"+{prep.oversampled} oversampled)  eval: {prep.eval_examples}"
    )
    if execute:
        code = dst.execute_run(prep.directory)
        if code != 0:
            raise click.ClickException(f"training ended with exit code {code}")
        click.echo("training finished; next steps in RUN.md (GGUF -> Ollama -> eval)")
    else:
        click.echo("run prepared; review config.yaml and follow RUN.md (or use --run)")


def _resolve_template(mode: str, template_ggufs: tuple[Path, ...]) -> tuple[str | None, str | None]:
    """Render template and its sha256, with parity checked before running.

    Two GGUFs with different templates produce different prompts: the comparison is no
    longer paired and the number is worthless. Better to fail here than to publish a
    comparison that is not one.
    """
    from alambique.eval import gguf_template

    if mode != "completions":
        if template_ggufs:
            raise click.ClickException("--template-gguf only makes sense with --mode completions")
        return None, None
    if not template_ggufs:
        raise click.ClickException("--mode completions requires --template-gguf PATH")
    read = {path: gguf_template.read_chat_template(path) for path in template_ggufs}
    shas = {path: gguf_template.template_sha256(t) for path, t in read.items()}
    if len(set(shas.values())) > 1:
        detail = " · ".join(f"{p.name}: {sha[:16]}" for p, sha in shas.items())
        raise click.ClickException(
            f"the GGUFs do not share the same tokenizer.chat_template ({detail}); "
            "the comparison would not be paired"
        )
    first = template_ggufs[0]
    return read[first], shas[first]


@main.command("eval")
@click.option("--model", required=True, help="Distilled model (name served by the endpoint).")
@click.option("--base", default=None, help="Base model for a side-by-side comparison.")
@click.option(
    "--dataset",
    "dataset_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Export the tool suite is built from (default: the most recent one).",
)
@click.option(
    "--endpoint",
    default="http://127.0.0.1:11434/v1",
    show_default=True,
    help="OpenAI-compatible endpoint (local Ollama; LM Studio serves http://127.0.0.1:1234/v1).",
)
@click.option(
    "--suite",
    type=click.Choice(["tools", "tasks", "all"]),
    default="all",
    show_default=True,
)
@click.option("--limit", default=30, show_default=True, help="Maximum number of tool cases.")
@click.option(
    "--mode",
    type=click.Choice(["chat", "completions"]),
    default="chat",
    show_default=True,
    help="chat: the server builds the prompt. completions: the eval renders the prompt "
    "with the GGUF's template (requires --template-gguf); the only mode with prompt "
    "parity between the compared models.",
)
@click.option(
    "--template-gguf",
    "template_ggufs",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    multiple=True,
    help="GGUF the tokenizer.chat_template is read from. Can be repeated (one per model): "
    "the templates must be identical, otherwise the comparison is not paired.",
)
@click.option(
    "--prompt-date",
    "fixed_date",
    default=None,
    help="ISO 8601 instant (e.g. 2026-09-17T03:55:50+00:00) to print in the template's "
    "`Today Date:` instead of now. Completions mode only. Used to reproduce an old run: "
    "the report records the date it used in `run.prompt_date`.",
)
def eval_cmd(
    model: str,
    base: str | None,
    dataset_dir: Path | None,
    endpoint: str,
    suite: str,
    limit: int,
    mode: str,
    template_ggufs: tuple[Path, ...],
    fixed_date: str | None,
) -> None:
    """Evaluate the distilled model: tool-calling suite + canonical tasks."""
    import json as _json
    from datetime import datetime, timezone

    from alambique import paths
    from alambique.eval import provenance, runner
    from alambique.eval.suite import build_tool_suite
    from alambique.train.distill import latest_export

    template, template_sha256 = _resolve_template(mode, template_ggufs)
    stop = runner.base_stop_strings(template_ggufs) if mode == "completions" else runner.STOP
    # One instant for the whole run. The template prints `Today Date:`, and rendering per
    # case would read the clock on every call: in a run that crossed midnight the second
    # model would see a different prompt and the paired comparison would be gone. It is
    # also recorded in the report.
    prompt_date = datetime.now(timezone.utc)
    if fixed_date is not None:
        # The date changes the prompt and, with it, the generation: reproducing an old run
        # needs the date it used, not today's.
        if mode != "completions":
            raise click.ClickException(
                "--prompt-date only applies to completions mode: in chat mode the server sets it"
            )
        try:
            prompt_date = datetime.fromisoformat(fixed_date)
        except ValueError as exc:
            raise click.ClickException(f"invalid --prompt-date: {exc}") from exc
        if prompt_date.tzinfo is None:
            raise click.ClickException("--prompt-date needs a time zone (e.g. +00:00)")
    out_dir = paths.alambique_home() / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    models = [model] + ([base] if base else [])
    gate_failed = False
    invalid_run = False

    if suite in ("tools", "all"):
        dataset_dir = dataset_dir or latest_export()
        if dataset_dir is None:
            raise click.ClickException("no export found: run `alambique export` first")
        rows = [
            _json.loads(line)
            for line in (dataset_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cases = build_tool_suite(rows, limit=limit)
        if not cases:
            raise click.ClickException("the held-out set has no examples with tool calls")
        click.echo(f"tool suite: {len(cases)} cases from {dataset_dir.name}")
        # What we are running against, before the first case: whoever watches the terminal
        # sees the endpoint and the ids; the same goes into the `run` block.
        run_block = provenance.run_block(
            endpoint=endpoint,
            models=models,
            limit=limit,
            dataset=dataset_dir.name,
            mode=mode,
            template_sha256={m: template_sha256 for m in models} if template_sha256 else None,
            # In `chat` mode the date and the budget belong to the server: recording a
            # number of ours there would be wrong provenance.
            prompt_date=prompt_date.isoformat(timespec="seconds")
            if mode == "completions"
            else None,
            max_tokens=runner.MAX_TOKENS if mode == "completions" else None,
            stop=stop if mode == "completions" else None,
        )
        click.echo(f"  endpoint: {endpoint} · mode {run_block['mode']}")
        if template_sha256:
            click.echo(f"  template: sha256 {template_sha256[:16]} (the same for every model)")
        if run_block["max_tokens"]:
            click.echo(
                f"  generation: max_tokens {run_block['max_tokens']} · "
                f"prompt date {run_block['prompt_date']}"
            )
        for m in models:
            served = run_block["models"][m]["served"]
            detail = served.get("error") if "error" in served else served.get("id", m)
            click.echo(f"  model {m}: {detail}")
        summaries, by_tool, confusion, per_case = {}, {}, {}, {}
        for m in models:
            # How the server had the model loaded when its suite started and ended: the
            # instance decides whether the number is reproducible, and a swap half way was
            # previously invisible in the report.
            load_before = provenance.model_load(endpoint, m)
            result = runner.run_tool_suite(
                cases,
                m,
                endpoint=endpoint,
                mode=mode,
                template=template,
                now=prompt_date,
                stop=stop,
            )
            load_after = provenance.model_load(endpoint, m)
            run_block["models"][m]["load_before"] = load_before
            run_block["models"][m]["load_after"] = load_after
            stable = provenance.load_is_stable(load_before, load_after)
            run_block["models"][m]["load_is_stable"] = stable
            if not stable:
                click.echo(
                    f"    WARNING: the load of {m} could not be confirmed stable "
                    f"(before {load_before}, after {load_after})"
                )
            summary = result.report().summary()
            summaries[m] = summary
            click.echo(
                f"  {m}: tool_acc {summary['tool_acc']:.0%} · json {summary['json_valid']:.0%} · "
                f"params {summary['param_score']:.0%} · struct {summary['param_struct']:.0%} · "
                f"pass {summary['pass']:.0%}"
            )
            # Per class, with n: usually only the dominant class has enough n to decide;
            # rare ones are shown as they are, not hidden.
            by_tool[m] = {name: rep.summary() for name, rep in result.by_tool().items()}
            for name, s in by_tool[m].items():
                click.echo(
                    f"    {name}: n {s['cases']} · tool_acc {s['tool_acc']:.0%} · "
                    f"json {s['json_valid']:.0%} · params {s['param_score']:.0%} · "
                    f"struct {s['param_struct']:.0%} · pass {s['pass']:.0%}"
                )
            confusion[m] = result.confusion()
            per_case[m] = result.per_case()
            truncated = result.truncated()
            run_block["models"][m]["truncated"] = truncated
            if truncated:
                click.echo(
                    f"    WARNING: {truncated} of {len(cases)} cases were cut at the token "
                    "limit; the decision may not have been emitted, so this model's number "
                    "is not valid"
                )
        run_block["finished_at"] = provenance.now_utc()
        truncated_total = sum(run_block["models"][m]["truncated"] for m in models)
        run_block["valid_number"] = truncated_total == 0
        report_path = out_dir / f"{stamp}-tools.json"
        report_path.write_text(
            _json.dumps(
                {
                    "dataset": dataset_dir.name,
                    "cases": len(cases),
                    "models": summaries,
                    "by_tool": by_tool,
                    "confusion": confusion,
                    "per_case": per_case,
                    "run": run_block,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        click.echo(f"  report: {report_path}")
        # A truncated case is scored as a wrong decision, and truncation hits hardest the
        # model that thinks more (the base), i.e. in the distilled model's favour, which is
        # exactly the comparison the gate depends on. Such a run is not a verdict; it is a
        # run to repeat.
        if truncated_total:
            click.echo(
                f"  INVALID RUN: {truncated_total} cases ended at the token limit "
                f"(max_tokens={runner.MAX_TOKENS}); repeat with a larger budget. "
                "No gate verdict in this report."
            )
            invalid_run = True
        elif base and summaries[model]["pass"] <= summaries[base]["pass"]:
            click.echo(
                "  GATE: the distilled model did NOT beat the base on the suite; cycle failed."
            )
            gate_failed = True

    if suite in ("tasks", "all"):
        tasks = runner.load_tasks()
        if not tasks:
            click.echo(f"canonical tasks: edit {runner.tasks_path()} and run again")
        else:
            markdown = runner.run_tasks(tasks, models, endpoint=endpoint)
            tasks_report = out_dir / f"{stamp}-tasks.md"
            tasks_report.write_text(markdown, encoding="utf-8")
            click.echo(f"canonical tasks: {len(tasks)} tasks · report: {tasks_report}")

    # The gate is objective: if the distilled model does not beat the base on the tool
    # suite, the cycle failed, and the process must say so (exit != 0), otherwise
    # automation or CI would treat a failed cycle as a success. An invalid run (truncation)
    # exits the same way for another reason: there is no number.
    if gate_failed or invalid_run:
        raise SystemExit(1)


@main.group()
def exam() -> None:
    """Per-session exams: draw once and freeze."""


@exam.command("draw-sessions")
@click.option("--since", required=True, help="Only sessions whose first row is later (ISO, UTC).")
@click.option("--pct", default=10, show_default=True, help="Percentage of sessions for the exam.")
@click.option(
    "--out",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="File to write. Refuses if it already exists: drawing is freezing.",
)
def exam_draw_sessions(since: str, pct: int, out: Path) -> None:
    """Draw the new exam's sessions by `sha256("exame2:" + session_id)` and freeze them."""
    from alambique.dataset.held_out import draw_sessions, freeze_sessions

    with Store() as store:
        sessions = draw_sessions(store, since, pct)
    try:
        freeze_sessions(sessions, out)
    except FileExistsError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"{len(sessions)} session(s) frozen in {out}")


if __name__ == "__main__":
    main()
