"""Dataset builder: `alambique export`.

Produces a versioned, self-contained directory:

    exports/v<timestamp>/
      train.jsonl        # multi-turn messages, tool blocks preserved
      eval.jsonl         # deterministic split by session
      manifest.yaml      # the contract with training: distill reads ONLY this

Selection: scrub done (never `pending`) + not a duplicate + (golden OR score >=
cut-off). Translating tool calls to the target model's template happens at
distill time (`distill` + catalog.yaml), not here: the export keeps the neutral
block format.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alambique import __version__, paths
from alambique.core.store import Store
from alambique.dataset import harness
from alambique.dataset.held_out import Family, HeldOut, family_table, verify

DEFAULT_MIN_SCORE = 0.5
DEFAULT_EVAL_PCT = 10


@dataclass
class ExportResult:
    directory: Path
    train: int
    eval: int
    golden: int
    excluded_duplicates: int
    #: Share of each `source_tool` on both sides, with the composition trigger's verdict.
    #: Always computed: the CLI prints it to stderr on every run; it goes into the
    #: manifest only when the held-out set is frozen.
    families: list[Family] = field(default_factory=list)


def _example(it: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, Any]:
    example = {
        "id": it["id"],
        "messages": messages,
        "source_tool": it["source_tool"],
        "project_path": it["project_path"],
        "model_used": it["model_used"],
        "golden": it["golden"],
        "quality_score": it["quality_score"],
        "tags": it["tags"],
    }
    # Captured tool definitions (proxy): the real menu the model had. The eval suite
    # prefers them to reconstruction by observation. Only written when present: JSONL
    # collector interactions carry no tool schemas.
    if it.get("tools"):
        example["tools"] = it["tools"]
    return example


def _trim_to_last_reply(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cut trailing messages with no assistant reply.

    A training example must end on its target: prompts abandoned at the end of an
    interaction (the user spoke and the session ended) are noise, not teaching. If no
    reply is left at all, the example is dropped (empty list)."""
    end = len(messages)
    while end > 0 and messages[end - 1].get("role") != "assistant":
        end -= 1
    return messages[:end]


def _held_out_yaml(held: HeldOut, witnesses: dict[str, str], families: list[Family]) -> str:
    """The manifest's `held_out` block. Only written when the eval is frozen.

    The `id`s are listed **in full**, each with its hash **recomputed** at freeze time:
    a sha of the whole set proves it did not change but does not say what it is, and
    `distill` reads only the manifest, so it must be readable on its own, without the old
    export next to it. `hash_method` is included because a witness only we know how to
    recompute cannot be verified by anyone else.
    """
    ids = "\n".join(
        f"      - id: {hid}\n        hash: {witnesses[hid]}" for hid in sorted(held.ids)
    )
    fams = "\n".join(
        f"      - source_tool: {json.dumps(f.name, ensure_ascii=False)}\n"
        f"        train: {f.n_train}\n"
        f"        held_out: {f.n_eval}\n"
        f"        pct_train: {f.pct_train:.4f}\n"
        f"        pct_held_out: {f.pct_eval:.4f}\n"
        f"        trigger: {json.dumps(f.verdict, ensure_ascii=False)}"
        for f in families
    )
    return (
        "  held_out:\n"
        f"    frozen_from: {json.dumps(held.frozen_from, ensure_ascii=False)}\n"
        f"    source: {json.dumps(held.source, ensure_ascii=False)}\n"
        f"    count: {len(held.ids)}\n"
        "    hash_method: >-\n"
        "      sha256 of the canonical JSON of {source_tool, session_id, messages},\n"
        '      sort_keys=True, ensure_ascii=False, separators=(",", ":")\n'
        "      (what Interaction.content_hash() does, in alambique/core/model.py)\n"
        f"    ids:\n{ids}\n"
        f"    families:\n{fams}\n"
    )


def _is_eval(session_id: str, eval_pct: int) -> bool:
    """Deterministic split **by session**: all rows of the same conversation land on the
    same side, across exports, so the eval held-out set cannot leak into training. It
    used to split by `id`: a session breaks into several turns (collector) and snapshots
    (proxy), and an earlier exam ended up sharing all its 21 sessions with training."""
    digest = hashlib.sha256(f"split:{session_id}".encode()).hexdigest()
    return int(digest[:8], 16) % 100 < eval_pct


def export(
    store: Store,
    out_dir: Path | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
    eval_pct: int = DEFAULT_EVAL_PCT,
    held_out: HeldOut | None = None,
    held_out_sessions: set[str] | None = None,
) -> ExportResult:
    """Export the dataset. The eval is, in this order: the `id`s of `held_out` (a frozen
    list) plus every row of the sessions in `held_out_sessions`; with neither, the
    per-session draw (`_is_eval`).

    A property that holds on every path: **no training row shares a `session_id` with an
    eval row**. With a list frozen by `id`, the other rows of those sessions leave training
    (`excluded_same_session`), and the eval stays exactly the list."""
    fixed_sessions = set(held_out_sessions or ())
    frozen = held_out is not None or bool(fixed_sessions)
    #: `id` -> why it was left out, so a held-out failure can say which one and why.
    #: Duplicates come without hydration (they can be most of the store): reason only.
    discarded: dict[str, str] = {
        hid: f"marked duplicate_of {dup}"
        for hid, dup in store.exportable_duplicates(min_score).items()
    }
    excluded = len(discarded)

    version = datetime.now(timezone.utc).strftime("v%Y%m%d-%H%M%S")
    directory = (out_dir or paths.alambique_home() / "exports") / version
    # Write into a partial directory and rename at the end: if `verify` fails, the
    # partial directory is deleted and no half eval is left on disk to be mistaken for the
    # good one, without holding everything in memory (see `Store.iter_exportable`).
    partial = directory.with_name(version + ".partial")

    exam_ids = held_out.ids if held_out is not None else set()
    # Exam sessions: the listed ones plus those of every frozen `id`. No row from these
    # sessions may go into training.
    exam_sessions = fixed_sessions | {
        r[0]
        for hid in exam_ids
        for r in store.conn.execute("SELECT session_id FROM interactions WHERE id = ?", (hid,))
    }

    n_train = n_eval = golden_count = 0
    exported_ids: list[str] = []
    fam_train: list[dict[str, Any]] = []
    fam_eval: list[dict[str, Any]] = []
    frozen_exported: dict[str, dict[str, Any]] = {}
    excluded_without_reply = 0
    excluded_same_session = 0
    excluded_classifier = 0
    parent_existed = partial.parent.exists()
    partial.mkdir(parents=True, exist_ok=False)
    try:
        with (
            open(partial / "train.jsonl", "w", encoding="utf-8") as f_train,
            open(partial / "eval.jsonl", "w", encoding="utf-8") as f_eval,
        ):
            for it in store.iter_exportable(min_score):
                # Auto mode's permission classifier is not the agent. It is dropped here,
                # not only through the curation signal: the export must not depend on
                # `curate` having already run with that rule.
                if it["source_tool"] == "proxy" and harness.is_permission_classifier(
                    it["messages"]
                ):
                    excluded_classifier += 1
                    discarded[it["id"]] = "the harness's permission classifier, not the agent"
                    continue
                messages = _trim_to_last_reply(it["messages"])
                if len(messages) < 2:  # needs at least a prompt and a reply
                    excluded_without_reply += 1
                    discarded[it["id"]] = (
                        "no assistant reply left after the cut (_trim_to_last_reply)"
                    )
                    continue
                if frozen:
                    in_eval = it["id"] in exam_ids or it["session_id"] in fixed_sessions
                    if not in_eval and it["session_id"] in exam_sessions:
                        excluded_same_session += 1
                        discarded[it["id"]] = "same session as an exam case: kept out of training"
                        continue
                else:
                    in_eval = _is_eval(it["session_id"], eval_pct)
                exported_ids.append(it["id"])
                golden_count += bool(it["golden"])
                if it["id"] in exam_ids:
                    frozen_exported[it["id"]] = it
                line = json.dumps(_example(it, messages), ensure_ascii=False) + "\n"
                if in_eval:
                    f_eval.write(line)
                    n_eval += 1
                    fam_eval.append({"source_tool": it["source_tool"]})
                else:
                    f_train.write(line)
                    n_train += 1
                    fam_train.append({"source_tool": it["source_tool"]})

        witnesses: dict[str, str] = {}
        if held_out is not None:
            witnesses = verify(held_out, frozen_exported, discarded, store, min_score)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        if not parent_existed and not any(partial.parent.iterdir()):
            partial.parent.rmdir()  # nothing written: not even the folder the export created
        raise
    families = family_table(fam_train, fam_eval)

    # The name is misleading, and that is stated: this is a sha256 of the **list of `id`s**,
    # not of the content. It proves the set is the same, nothing about what is inside. It
    # does not witness the freeze (that is per `id`, over content, in
    # `held_out.content_hash_of`). The manifest key is **not** renamed: `train/distill.py`
    # reads it, and renaming it would silently change the contract.
    ids_hash = hashlib.sha256(json.dumps(exported_ids).encode()).hexdigest()
    held_out_block = _held_out_yaml(held_out, witnesses, families) if held_out else ""
    eval_pct_value = "null            # unused: the eval is frozen" if frozen else eval_pct
    manifest = f"""# Contract between export and training: `alambique distill` reads only this file.
dataset_version: {version}
alambique_version: {__version__}
created_at: {datetime.now(timezone.utc).isoformat()}
format: alambique-blocks-v1   # {{role, content: str | [text|tool_use|tool_result]}}
selection:
  min_score: {min_score}
  eval_pct: {eval_pct_value}
  split_by: session_id   # no session crosses the train/eval boundary
  held_out_sessions: {len(fixed_sessions)}
  scrub_required: true
{held_out_block}counts:
  train: {n_train}
  eval: {n_eval}
  golden: {golden_count}
  excluded_near_duplicates: {excluded}
  excluded_without_reply: {excluded_without_reply}
  excluded_same_session: {excluded_same_session}
  excluded_permission_classifier: {excluded_classifier}
content_hash: {ids_hash}
files:
  train: train.jsonl
  eval: eval.jsonl
"""
    (partial / "manifest.yaml").write_text(manifest, encoding="utf-8")
    partial.rename(directory)

    for hid in exported_ids:
        store.update_curation(hid, status="exportable")

    return ExportResult(
        directory=directory,
        train=n_train,
        eval=n_eval,
        golden=golden_count,
        excluded_duplicates=excluded,
        families=families,
    )
