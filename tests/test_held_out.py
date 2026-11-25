"""Frozen held-out set (`alambique export --held-out`).

What these tests guard, in order of importance:

1. **without the option nothing changes**: this is what makes the option additive;
2. the frozen eval is *exactly* the given list, and none of its `id`s falls into train;
3. **fail loudly** when a frozen `id` is no longer usable, for both reasons (it stopped
   being exportable, or its content changed), and without writing anything;
4. the composition trigger, on both arms, and the third state ("cannot tell") when the
   eval is too small.
"""

import json
from math import comb
from pathlib import Path

import pytest
from click.testing import CliRunner

from alambique.cli import main
from alambique.core.model import Interaction
from alambique.core.store import Store
from alambique.curation.pipeline import curate
from alambique.dataset.builder import _is_eval, export
from alambique.dataset.held_out import (
    TRIGGER_FRACTION,
    TRIGGER_MIN_EVAL,
    TRIGGER_MIN_ROWS,
    TRIGGER_NOISY_STEP,
    TRIGGER_SHARE,
    HeldOut,
    HeldOutIncomplete,
    content_hash_of,
    eval_floor,
    family_table,
    load,
)


def _interaction(text, session="s1"):
    return Interaction(
        session_id=session,
        source_tool="claude_code",
        messages=[
            {"role": "user", "content": text},
            {"role": "assistant", "content": f"solved: {text}"},
        ],
    )


def _populate(store, count=12):
    ids = []
    for i in range(count):
        it = _interaction(f"task number {i} with enough context to curate", session=f"s{i}")
        store.add_interaction(it)
        ids.append(it.id)
    curate(store)
    return ids


def _ids(directory, name):
    path = directory / name
    return [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------- 1. additive


def test_without_held_out_the_export_keeps_drawing_with_is_eval(store, tmp_path):
    """With `held_out=None` the eval is the `_is_eval` draw, per **session**, so no
    conversation crosses the boundary."""
    _populate(store)
    result = export(store, out_dir=tmp_path, min_score=0.5, eval_pct=10)

    def session_of(hid):
        return store.conn.execute(
            "SELECT session_id FROM interactions WHERE id = ?", (hid,)
        ).fetchone()[0]

    for hid in _ids(result.directory, "eval.jsonl"):
        assert _is_eval(session_of(hid), 10)
    for hid in _ids(result.directory, "train.jsonl"):
        assert not _is_eval(session_of(hid), 10)

    manifest = (result.directory / "manifest.yaml").read_text(encoding="utf-8")
    assert "held_out:" not in manifest  # the new block does not appear by default
    assert "eval_pct: 10" in manifest


# ------------------------------------------------- 2. the eval is the given list


def test_a_frozen_eval_is_exactly_the_list_and_does_not_leak_into_train(store, tmp_path):
    ids = _populate(store)
    frozen = set(ids[:4])

    result = export(
        store,
        out_dir=tmp_path,
        min_score=0.5,
        held_out=HeldOut(ids=set(frozen), source="test"),
    )

    assert set(_ids(result.directory, "eval.jsonl")) == frozen
    assert frozen.isdisjoint(_ids(result.directory, "train.jsonl"))
    # and the draw no longer rules: some frozen ids would be put in train by `_is_eval`
    assert any(not _is_eval(hid, 10) for hid in frozen)


def test_the_manifest_lists_the_ids_in_full_with_hash_and_a_null_eval_pct(store, tmp_path):
    ids = _populate(store)
    frozen = set(ids[:3])

    result = export(
        store, out_dir=tmp_path, min_score=0.5, held_out=HeldOut(frozen, "test", "v-old")
    )
    manifest = (result.directory / "manifest.yaml").read_text(encoding="utf-8")

    assert "eval_pct: null" in manifest
    assert 'frozen_from: "v-old"' in manifest
    assert "hash_method:" in manifest
    for hid in frozen:
        assert f"- id: {hid}" in manifest
        assert content_hash_of(store.get(hid)) in manifest
    assert "families:" in manifest  # the table goes into the manifest only when frozen


# ------------------------------------------------------------- 3. fail loudly


def _nothing_written(tmp_path):
    return not any(p.is_dir() for p in tmp_path.iterdir())


def test_a_frozen_id_that_is_no_longer_exportable_fails(store, tmp_path):
    ids = _populate(store)
    target = ids[0]
    store.conn.execute("UPDATE interactions SET scrub_status = 'pending' WHERE id = ?", (target,))
    store.conn.commit()

    with pytest.raises(HeldOutIncomplete) as exc:
        export(store, out_dir=tmp_path, min_score=0.5, held_out=HeldOut(set(ids[:4]), "test"))

    assert target in exc.value.missing
    assert "pending" in exc.value.missing[target]
    assert target in str(exc.value)
    assert _nothing_written(tmp_path)  # it failed before writing


def test_a_frozen_id_dropped_by_the_trim_fails(store, tmp_path):
    """A case apart from the previous one: the row is still exportable and dies at the cut."""
    ids = _populate(store)
    target = ids[0]
    store.replace_messages(target, [{"role": "user", "content": "a question with no reply"}])
    # `replace_messages` sends the row back to `pending`, rightly: new content needs a new
    # scrub. Here that would hide the case: the row would not even become a candidate and
    # would fail for the previous test's reason (and it clears the score, for the same
    # reason). Both are restored so the cut is the only reason left.
    store.conn.execute(
        "UPDATE interactions SET scrub_status = 'clean', quality_score = 0.9 WHERE id = ?",
        (target,),
    )
    store.conn.commit()

    with pytest.raises(HeldOutIncomplete) as exc:
        export(store, out_dir=tmp_path, min_score=0.5, held_out=HeldOut(set(ids[:4]), "test"))

    assert "_trim_to_last_reply" in exc.value.missing[target]
    assert _nothing_written(tmp_path)


def test_content_changed_since_the_freeze_fails(store, tmp_path):
    """The witness is what catches a scrub that rewrote the messages."""
    ids = _populate(store)
    frozen = set(ids[:3])
    target = ids[0]

    with pytest.raises(HeldOutIncomplete) as exc:
        export(
            store,
            out_dir=tmp_path,
            min_score=0.5,
            held_out=HeldOut(frozen, "test", None, {target: "hash-of-other-content"}),
        )

    assert target in exc.value.changed
    registered, now = exc.value.changed[target]
    assert registered == "hash-of-other-content"
    assert now == content_hash_of(store.get(target))
    assert _nothing_written(tmp_path)


def test_the_witness_is_recomputed_not_read_from_storage(store, tmp_path):
    """The stored `content_hash` may be stale (18 rows on a real store).

    Stale in the database, and the freeze must still pass; otherwise fixing
    `update_curation` would break the freeze, the opposite of what we want.
    """
    ids = _populate(store)
    target = ids[0]
    right = content_hash_of(store.get(target))
    store.conn.execute(
        "UPDATE interactions SET content_hash = ? WHERE id = ?", ("stale-from-scrub", target)
    )
    store.conn.commit()

    result = export(
        store,
        out_dir=tmp_path,
        min_score=0.5,
        held_out=HeldOut({target}, "test", None, {target: right}),
    )
    assert _ids(result.directory, "eval.jsonl") == [target]


# --------------------------------------------------- the three path forms


def test_the_three_path_forms_give_the_same_list(tmp_path):
    expected = {"aaa", "bbb", "ccc"}

    directory = tmp_path / "v20260914-150308"
    directory.mkdir()
    (directory / "eval.jsonl").write_text(
        "\n".join(json.dumps({"id": i, "messages": []}) for i in sorted(expected)),
        encoding="utf-8",
    )
    loose = tmp_path / "loose.jsonl"
    loose.write_text("\n".join(json.dumps({"id": i}) for i in sorted(expected)), encoding="utf-8")
    text = tmp_path / "list.txt"
    text.write_text("# frozen ids\n\n" + "\n".join(sorted(expected)) + "\n", encoding="utf-8")

    assert load(directory).ids == expected
    assert load(loose).ids == expected
    assert load(text).ids == expected
    assert load(directory).frozen_from == "v20260914-150308"


def test_an_empty_list_is_refused(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("# comments only\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load(empty)


# ------------------------------------------------ 4. composition trigger


def _rows(family, n):
    return [{"source_tool": family} for _ in range(n)]


def test_trigger_arm_1_large_in_train_absent_from_held_out():
    train = _rows("proxy", 500) + _rows("claude_code", 500)
    evals = _rows("claude_code", 100)  # proxy: 50% of train, 0 in the eval
    proxy = next(f for f in family_table(train, evals) if f.name == "proxy")
    assert proxy.fires
    assert "train" in proxy.arm


def test_trigger_arm_2_large_in_held_out_absent_from_train():
    train = _rows("claude_code", 1000) + _rows("proxy", 2)
    evals = _rows("claude_code", 50) + _rows("proxy", 50)
    proxy = next(f for f in family_table(train, evals) if f.name == "proxy")
    assert proxy.fires
    assert "held-out" in proxy.arm


def test_trigger_does_not_fire_with_aligned_shares():
    train = _rows("claude_code", 900) + _rows("proxy", 100)
    evals = _rows("claude_code", 90) + _rows("proxy", 10)
    assert not any(f.fires for f in family_table(train, evals))


def test_the_threshold_fraction_separates_noise_from_absence():
    """The amendment a fixed `< 5` does not make, and the case that forced it.

    A family with 12% of train, expected in ~12 of the eval's 100 rows, came out with 4 by
    chance. The fixed threshold fires (4 < 5) and calls sampling noise a composition
    imbalance; with the fraction the threshold is 3 and it stays quiet. That binomial
    calculation showed the original rule was broken: on a 200-row export the fixed `< 5`
    fires 95.7% of the time by pure chance, against 12.2% with the fraction.
    """
    train = _rows("claude_code", 880) + _rows("proxy", 120)
    evals = _rows("claude_code", 96) + _rows("proxy", 4)
    proxy = next(f for f in family_table(train, evals) if f.name == "proxy")
    assert not proxy.fires
    assert proxy.verdict == "no"

    # The same family, really absent, still fires: the fraction loosens the threshold,
    # it does not switch the arm off.
    evals = _rows("claude_code", 100)
    proxy = next(f for f in family_table(train, evals) if f.name == "proxy")
    assert proxy.fires


def test_a_small_eval_gives_no_verdict_at_all():
    """Third state: below the floor the rule says "cannot tell", not "no".

    At 200 exported rows the threshold drops to 0.5 rows: the rule would require the family
    to be *completely absent* and would still be wrong 12% of the time. The floor is
    deliberately not written here: this test guards the third state, not the number (that
    is in the two tests below).
    """
    train = _rows("proxy", 500) + _rows("claude_code", 500)
    evals = _rows("claude_code", TRIGGER_MIN_EVAL - 1)
    for family in family_table(train, evals):
        assert not family.fires
        assert "too small" in family.verdict

    evals = _rows("claude_code", TRIGGER_MIN_EVAL)
    proxy = next(f for f in family_table(train, evals) if f.name == "proxy")
    assert proxy.fires  # one row above the cut, the same composition already speaks


# ------------------------------------------ 4b. the floor, and why it is that one


def _worst_false_alarm(n, share=TRIGGER_SHARE):
    """Chance of the trigger firing by pure chance, maximized over `p >= share`.

    The threshold `min(5, fraction * p * n)` is a **staircase** in `p`: crossing the integer
    `k`, the firing set jumps from "<= k-1" to "<= k". So the supremum is always at an edge
    and **above** it: a grid over `p` lands *after* the jump and returns a low number. That
    was exactly the error a review caught in an earlier version of these values. The right
    candidates: the boundary `p = share`, and each step `p = k/(fraction * n)`.
    """

    def cdf(p, k):
        return sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k + 1))

    threshold = min(TRIGGER_MIN_ROWS, TRIGGER_FRACTION * share * n)
    at_boundary = int(threshold) - 1 if threshold == int(threshold) else int(threshold)
    worst = [cdf(share, at_boundary)] if at_boundary >= 0 else []
    worst += [
        cdf(k / (TRIGGER_FRACTION * n), k)
        for k in range(1, TRIGGER_MIN_ROWS)
        if share <= k / (TRIGGER_FRACTION * n) <= 1
    ]
    return max(worst)


def test_the_floor_is_derived_from_the_constants_instead_of_written():
    """If the share changes, the floor must follow on its own.

    This fixes the defect, not the number: the floor used to be written as `65` with a
    comment justifying it at 1%, and the comment was wrong without anything exposing it. A
    literal drifts away from its justification; a derived value cannot.
    """
    assert eval_floor() == TRIGGER_MIN_EVAL
    assert eval_floor(share=0.10) == 81
    assert eval_floor(share=0.05) == 161
    assert eval_floor(share=0.20) == 41

    # It also follows the other two sides of the calculation, not just the share. The
    # fraction is on this list because a mutation test caught it: replacing it with the
    # literal `0.25` *inside the derivation itself* broke no test, the very defect this test
    # exists to prevent, inside its own fix. The product `fraction * share` is what matters,
    # so doubling the fraction must be worth the same as doubling the share.
    assert eval_floor(step=TRIGGER_NOISY_STEP + 1) == 121
    assert eval_floor(fraction=0.5) == eval_floor(share=0.20) == 41
    assert eval_floor(fraction=0.125) == eval_floor(share=0.05) == 161


def test_the_floor_is_the_first_n_that_refuses_the_noisy_step():
    """What the formula guarantees, stated as probability and at any share.

    It is not "worst case < 1%": that is a consequence of today's share. It is "step
    `TRIGGER_NOISY_STEP` is out of reach": one row below the floor it is still reachable and
    the worst case is what it costs; at the floor it is not, and the worst case drops.
    """
    for share in (0.05, TRIGGER_SHARE, 0.20):
        floor = eval_floor(share=share)
        n_at_step = floor - 1
        cost = _worst_false_alarm(n_at_step, share)
        assert _worst_false_alarm(floor, share) < cost, share

    # What today's share buys, in numbers: 0.983% at the floor, against 1.068% one row
    # below. The 1% falls between the two, narrowly, which is why it is a consequence and
    # not the criterion.
    assert _worst_false_alarm(TRIGGER_MIN_EVAL) == pytest.approx(0.00983, abs=5e-5)
    assert _worst_false_alarm(TRIGGER_MIN_EVAL - 1) == pytest.approx(0.01068, abs=5e-5)
    assert _worst_false_alarm(TRIGGER_MIN_EVAL) < 0.01 < _worst_false_alarm(TRIGGER_MIN_EVAL - 1)

    # The three costs `eval_floor`'s docstring announces. They are here because a table in a
    # docstring is three literals waiting to drift. At 5% the derived floor buys 1.17% and
    # the 1% no longer holds without the rule having changed: that is why the criterion is
    # the step and not the budget.
    assert _worst_false_alarm(eval_floor(share=0.20), 0.20) == pytest.approx(0.00665, abs=5e-5)
    assert _worst_false_alarm(eval_floor(share=0.05), 0.05) == pytest.approx(0.01170, abs=5e-5)
    assert _worst_false_alarm(eval_floor(share=0.05), 0.05) > 0.01

    # And the mechanics behind "buys little": the floor always lands just above the step it
    # refuses, between `k/fraction` and `k/fraction + share`. That is why the gain shrinks as
    # the share goes down.
    expected = TRIGGER_NOISY_STEP / TRIGGER_FRACTION
    for share in (0.03, 0.05, TRIGGER_SHARE, 0.20):
        mean = share * eval_floor(share=share)
        # The `+ 1e-9` is only floating point: `0.20 * 41` gives 8.200000000000001 against a
        # limit of 8.2. Over the reals the inequality is exact:
        # `mean = share * (floor(k/(fraction*share)) + 1)`.
        assert expected < mean <= expected + share + 1e-9, share


# ------------------------------------------- 5. the command, and where the table goes


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """The CLI's `export` opens `Store()` at the real path.

    Without this the test would run against this machine's real store and even mark its
    rows as `exportable`.
    """
    home = tmp_path / "home-alambique"
    home.mkdir()
    monkeypatch.setenv("ALAMBIQUE_HOME", str(home))
    return home


def _populate_home(home):
    with Store(home / "alambique.db") as store:
        return _populate(store)


def _output_directory(result):
    # `result.output` carries both streams in the order they came out, and with
    # `--held-out` the first one out is the stderr notice. The path is on stdout.
    return Path(result.stdout.splitlines()[0])


def test_cli_without_the_option_prints_the_table_to_stderr_not_to_the_manifest(isolated_home):
    """On every run to stderr, in the manifest only when frozen. This is the default run,
    the one that must not change."""
    _populate_home(isolated_home)

    r = CliRunner().invoke(main, ["export"])

    assert r.exit_code == 0, r.output
    assert "composition by source_tool" in r.stderr
    assert "trigger:" in r.stderr
    manifest = (_output_directory(r) / "manifest.yaml").read_text(encoding="utf-8")
    assert "held_out:" not in manifest
    assert "families:" not in manifest


def test_cli_with_held_out_freezes_and_then_the_table_goes_into_the_manifest(
    isolated_home, tmp_path
):
    ids = _populate_home(isolated_home)
    frozen_list = tmp_path / "frozen.txt"
    frozen_list.write_text("\n".join(ids[:3]) + "\n", encoding="utf-8")

    r = CliRunner().invoke(main, ["export", "--held-out", str(frozen_list)])

    assert r.exit_code == 0, r.output
    assert "frozen held-out set: 3 id(s)" in r.stderr
    assert "composition by source_tool" in r.stderr  # still printed
    directory = _output_directory(r)
    assert set(_ids(directory, "eval.jsonl")) == set(ids[:3])
    manifest = (directory / "manifest.yaml").read_text(encoding="utf-8")
    assert "families:" in manifest
    assert "eval_pct: null" in manifest


def test_cli_failing_loudly_exits_with_an_error_names_the_id_and_writes_nothing(
    isolated_home, tmp_path
):
    """`HeldOutIncomplete` must reach the user as a command error, not as a traceback nor,
    worse, as an export that passed."""
    ids = _populate_home(isolated_home)
    with Store(isolated_home / "alambique.db") as store:
        store.conn.execute(
            "UPDATE interactions SET scrub_status = 'pending' WHERE id = ?", (ids[0],)
        )
        store.conn.commit()
    frozen_list = tmp_path / "frozen.txt"
    frozen_list.write_text("\n".join(ids[:3]) + "\n", encoding="utf-8")

    r = CliRunner().invoke(main, ["export", "--held-out", str(frozen_list)])

    assert r.exit_code != 0
    assert ids[0] in r.stderr
    assert "does not ship a smaller eval" in r.stderr
    assert not (isolated_home / "exports").exists()
