"""Frozen held-out set: the eval stops being re-drawn on every export.

Without `--held-out`, nothing in this module enters the selection path. (The
default draw is per session, so default exports change composition as the store
grows; frozen ones do not.)

Three decisions worth recording:

1. **The `id` selects, the hash witnesses.** Freezing by `id` alone left a real
   hole: `Store.update_curation` rewrites `messages` *in place*, so the content of
   a frozen `id` can change in a later scrub, and the eval would silently change
   while still being called comparable with the previous cycle's baseline.

2. **The hash is always recomputed, never read from storage.** Measured on a real
   store: 18 `redacted` rows had a stale stored `content_hash`, 2 of them inside
   the 117 frozen ones (the cause is `update_curation` itself, which rewrites the
   messages without recomputing the hash). A corollary that confirms the choice:
   when that defect is fixed and the hashes are rewritten, **the freeze does not
   break**, because rewriting changes the stored value, not the content.

3. **Fail loudly, never ship a smaller eval.** An eval that silently shrinks from
   117 to 113 is two numbers under one name. And shrinking is worse than growing:
   it removes exactly the rows the world changed, a sample chosen by what happened.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from alambique.core.model import Interaction

#: Composition trigger.
TRIGGER_SHARE = 0.10
TRIGGER_MIN_ROWS = 5
TRIGGER_FRACTION = 0.25

#: The first noise step that is **not** accepted.
#:
#: The threshold `min(5, 1/4 * share * eval)` is a staircase in `p`: crossing the
#: integer `k`, the firing set jumps to "<= k". The worst case is then "observing <= k
#: when 4k are expected", and that depends on the step, hardly on `n`: 8.05% (k=1),
#: 1.07% (k=2), 0.157% (k=3), 0.024% (k=4). Choosing the floor **is** choosing the
#: first refused step, so the floor is derived from it.
TRIGGER_NOISY_STEP = 2


def eval_floor(
    share: float = TRIGGER_SHARE,
    fraction: float = TRIGGER_FRACTION,
    step: int = TRIGGER_NOISY_STEP,
) -> int:
    """Smallest eval size at which `step` is out of reach for every family.

    Step `k` lives at `p = k / (fraction * n)` and is reachable only while that `p`
    reaches the share, i.e. while `n <= k / (fraction * share)`. Refusing it means
    requiring `n` above that.

    At today's share it gives **81**. What each share buys, so whoever changes it does
    not have to redo the binomial (worst case from pure noise, exact binomial; all three
    numbers are pinned by a test):

    | share | floor | the floor buys | the refused step cost |
    |---|---|---|---|
    | 20% | 41 | **0.665%** | 0.794% |
    | 10% | 81 | **0.983%** | 1.068% |
    | 5% | 161 | **1.170%** | 1.218% |

    So **the 1% is a consequence of the share, not the criterion**: at 5% this same
    derived floor buys 1.17%. And it buys so little more than the step it refuses
    because it always lands just above it: the expected mean at the floor is
    `share * (floor(k/(fraction*share)) + 1)`, which lies in `(k/fraction,
    k/fraction + share]`. The gain shrinks with the share: 0.130 pp at 20%, 0.085 at
    10%, 0.048 at 5%.

    The step criterion is therefore invariant in **form**, not in **cost**. If the
    share goes down and a 1% budget matters, there are two ways out, and neither is
    this function changing on its own: raise the step (`step=3` gives 241 at 5%) or
    solve directly for the budget (165 at 5%).
    """
    return int(step / (fraction * share)) + 1


#: Below this the trigger is not evaluated: it does not say "no", it says it cannot tell.
TRIGGER_MIN_EVAL = eval_floor()


class HeldOutIncomplete(RuntimeError):
    """A frozen `id` is no longer usable, or its content changed.

    The export fails and names each one with the reason. There is no code path to
    carry on: if the loss is acceptable, the cycle is reopened and the held-out set is
    **registered again**. Failing is what hands the decision back to a person.
    """

    def __init__(self, missing: dict[str, str], changed: dict[str, tuple[str, str]]):
        self.missing = missing
        self.changed = changed
        super().__init__(self._message())

    def _message(self) -> str:
        lines = [
            "frozen held-out set is incomplete: the export does not ship a smaller eval.",
        ]
        if self.missing:
            lines.append(f"{len(self.missing)} id(s) are no longer exportable:")
            lines += [f"  {hid}: {reason}" for hid, reason in sorted(self.missing.items())]
        if self.changed:
            lines.append(f"{len(self.changed)} id(s) whose content changed since the freeze:")
            lines += [
                f"  {hid}: witness {reg[:12]}..., now {act[:12]}..."
                for hid, (reg, act) in sorted(self.changed.items())
            ]
        lines.append(
            "To continue, reopen the cycle and register the held-out set again; "
            "it is not shipped anyway."
        )
        return "\n".join(lines)


@dataclass(frozen=True)
class HeldOut:
    """A frozen list of `id`s, plus whatever witnesses it brings."""

    ids: set[str]
    source: str
    frozen_from: str | None = None
    #: `id` -> `content_hash` recomputed at freeze time. Empty when this is the run that
    #: freezes (the list comes from an `eval.jsonl` without a manifest).
    witnesses: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Family:
    """One row of the composition trigger table."""

    name: str
    n_train: int
    n_eval: int
    pct_train: float
    pct_eval: float
    fires: bool
    arm: str | None
    #: What gets said out loud. Three states, not two: an eval that is too small does
    #: not say "no", it says "cannot tell" (see `TRIGGER_MIN_EVAL`).
    verdict: str


def content_hash_of(it: dict[str, Any]) -> str:
    """Recompute a store row's `content_hash` **from its content**.

    Never reads `it["content_hash"]`: that is exactly the field that may be stale.
    """
    return Interaction(
        session_id=it["session_id"],
        source_tool=it["source_tool"],
        messages=it["messages"],
    ).content_hash()


def _ids_from_jsonl(path: Path) -> tuple[set[str], dict[str, str]]:
    ids: set[str] = set()
    witnesses: dict[str, str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{n}: unreadable JSON line: {exc}") from exc
        if not isinstance(row, dict) or not row.get("id"):
            raise ValueError(f"{path}:{n}: line without an 'id' field")
        ids.add(row["id"])
        if row.get("content_hash"):
            witnesses[row["id"]] = row["content_hash"]
    return ids, witnesses


def _ids_from_text(path: Path) -> set[str]:
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.add(line)
    return ids


def _manifest_witnesses(manifest: Path) -> dict[str, str]:
    """Read the witnesses from a manifest that already froze. Absent is normal."""
    if not manifest.exists():
        return {}
    data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    block = (data.get("selection") or {}).get("held_out") or {}
    return {
        entry["id"]: entry["hash"]
        for entry in block.get("ids") or []
        if isinstance(entry, dict) and entry.get("id") and entry.get("hash")
    }


def load(path: Path) -> HeldOut:
    """Read the frozen list. Three forms, resolved in this order."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"held-out set not found: {path}")

    if path.is_dir():
        target = path / "eval.jsonl"
        if not target.exists():
            raise ValueError(f"{path} has no eval.jsonl: it does not look like an export directory")
        ids, witnesses = _ids_from_jsonl(target)
        witnesses = _manifest_witnesses(path / "manifest.yaml") or witnesses
        held = HeldOut(ids, str(target), path.name, witnesses)
    elif path.suffix == ".jsonl":
        ids, witnesses = _ids_from_jsonl(path)
        held = HeldOut(ids, str(path), path.parent.name or None, witnesses)
    else:
        held = HeldOut(_ids_from_text(path), str(path))

    if not held.ids:
        raise ValueError(f"{path}: the held-out list is empty")
    return held


def _reason_in_store(store: Any, hid: str, min_score: float) -> str:
    it = store.get(hid)
    if it is None:
        return "does not exist in the store"
    if it["scrub_status"] not in ("clean", "redacted"):
        return f"scrub_status={it['scrub_status']} (the export only sees clean/redacted)"
    if not it["golden"] and (it["quality_score"] or 0) < min_score:
        return f"quality_score={it['quality_score']} below the cut-off {min_score}"
    return "excluded from the export for an unidentified reason"


def verify(
    held: HeldOut,
    exported: dict[str, dict[str, Any]],
    discarded: dict[str, str],
    store: Any,
    min_score: float,
) -> dict[str, str]:
    """Fail closed in both cases: an `id` that is no longer usable, or changed content.

    Returns this run's (recomputed) witnesses, for the manifest.
    """
    missing = {
        hid: discarded.get(hid) or _reason_in_store(store, hid, min_score)
        for hid in held.ids
        if hid not in exported
    }
    now = {hid: content_hash_of(it) for hid, it in exported.items() if hid in held.ids}
    changed = {
        hid: (witness, now[hid])
        for hid, witness in held.witnesses.items()
        if hid in now and now[hid] != witness
    }
    if missing or changed:
        raise HeldOutIncomplete(missing, changed)
    return now


def family_table(train: list[dict[str, Any]], evals: list[dict[str, Any]]) -> list[Family]:
    """Share of each `source_tool` in train and in the held-out set, with the verdict.

    Two symmetric arms: large in train and absent from the eval, or the mirror image.
    The threshold is `min(5, 1/4 of the share the family has on the other side)`:
    without the fraction, a fixed "< 5" fires from pure sampling noise in 96% of
    200-row exports.

    Below `TRIGGER_MIN_EVAL` it is not evaluated at all: at 200 exported rows the
    threshold drops to 0.5 rows, the rule then requires the family to be *completely
    absent* and is still wrong 12% of the time. On a small eval no composition rule
    says anything; saying "does not fire" there would claim more than was measured.
    """
    tt, te = len(train), len(evals)
    names = {r["source_tool"] for r in train} | {r["source_tool"] for r in evals}
    small = te < TRIGGER_MIN_EVAL
    rows = []
    for name in sorted(names):
        nt = sum(1 for r in train if r["source_tool"] == name)
        ne = sum(1 for r in evals if r["source_tool"] == name)
        pct_train = nt / tt if tt else 0.0
        pct_eval = ne / te if te else 0.0
        arm = None
        if not small:
            eval_threshold = min(TRIGGER_MIN_ROWS, TRIGGER_FRACTION * pct_train * te)
            train_threshold = min(TRIGGER_MIN_ROWS, TRIGGER_FRACTION * pct_eval * tt)
            if pct_train >= TRIGGER_SHARE and ne < eval_threshold:
                arm = "large in train, absent from held-out"
            elif pct_eval >= TRIGGER_SHARE and nt < train_threshold:
                arm = "large in held-out, absent from train"
        if small:
            verdict = f"not evaluated: eval too small ({te} < {TRIGGER_MIN_EVAL} rows)"
        elif arm:
            verdict = f"FIRES: {arm}"
        else:
            verdict = "no"
        rows.append(Family(name, nt, ne, pct_train, pct_eval, arm is not None, arm, verdict))
    return rows


# ---------------------------------------------------------------- per-session exam


def draw_sessions(store: Any, since: str, pct: int) -> list[str]:
    """Sessions for a new exam: those that started after `since` (ISO, UTC), chosen by
    `sha256("exame2:" + session_id)`. Deterministic, but **frozen into a file** (see
    `freeze_sessions`): recomputing it on every run is what let an earlier exam drift on
    its own as the store grew. The hash prefix is kept for reproducibility."""
    sessions = [
        r[0]
        for r in store.conn.execute(
            "SELECT session_id FROM interactions GROUP BY session_id HAVING MIN(created_at) > ?",
            (since,),
        )
    ]
    chosen = [
        s
        for s in sessions
        if int(hashlib.sha256(f"exame2:{s}".encode()).hexdigest()[:8], 16) % 100 < pct
    ]
    return sorted(chosen)


def freeze_sessions(sessions: list[str], path: Path) -> None:
    """Write the list once. Refuses to overwrite: drawing is freezing."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(
            f"{path} already exists: the session list is frozen and is not drawn again"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{s}\n" for s in sessions), encoding="utf-8")


def load_sessions(path: Path) -> set[str]:
    """One `session_id` per line; blank lines and `#` are ignored."""
    sessions = {
        ln.strip()
        for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    }
    if not sessions:
        raise ValueError(f"{path}: the session list is empty")
    return sessions
