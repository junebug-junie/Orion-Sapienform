"""scripts/body_witness_calibrate.py (body car Phase 6 spec 6.4 "Calibration", acceptance checks 6d and 13).

Fixture rows only: no database. The rows have the shape of the script's one SELECT.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import body_witness_calibrate as c  # noqa: E402
import orion_sql_read  # noqa: E402

OLD1, OLD2, NEW = "session:op:aaaa", "session:op:bbbb", "session:op:cccc"
DAY = {OLD1: "2026-12-10", OLD2: "2026-12-11", NEW: "2026-12-12"}
SECRET_WHY = "I want to see what is behind the door"


def row(aid, session, label, shift, strength, *, minute=0, demo_kind="drive", source="rc", threshold=None,
        reason="uncalibrated"):
    return {"action_id": aid, "source": source, "demo_kind": demo_kind, "human_label": label,
            "orion_session_id": session, "status": "completed", "witness_reason": reason,
            "at": f"{DAY.get(session, '2026-12-09')}T10:{minute:02d}:00+00:00",
            "peak_shift_px": shift, "peak_strength": strength, "threshold": threshold,
            # Not a column the script selects. Here to prove nothing carries it into the output.
            "why": SECRET_WHY}


def corpus():
    """Two earlier sessions (the fit), one newest session (held out), plus the pairs that must stay out of the fit."""
    rows = []
    for i in range(16):                       # 16 moved + 16 not_moved over the two earlier sessions
        s = OLD1 if i % 2 == 0 else OLD2
        rows.append(row(f"m-{i}", s, "moved", 4.0, 0.30 + 0.01 * i, minute=i))
        rows.append(row(f"n-{i}", s, "not_moved", 0.0, 0.85 + 0.005 * i, minute=i + 20))
    # Two not_moved pairs whose weak peak sits off (0, 0): noise. These set the lower side of the proposal.
    rows.append(row("noise-1", OLD1, "not_moved", 5.0, 0.08, minute=40))
    rows.append(row("noise-2", OLD2, "not_moved", 7.0, 0.10, minute=41))
    for i in range(6):                        # the newest session: held out whole
        rows.append(row(f"hm-{i}", NEW, "moved", 4.0, 0.35 + 0.01 * i, minute=i))
        rows.append(row(f"hn-{i}", NEW, "not_moved", 0.0, 0.90, minute=i + 10))
    # Never in the fit. Each would change the proposal if it were.
    rows.append(row("up-1", OLD1, "wheels_up", 0.0, 0.99, minute=50))
    rows.append(row("up-2", NEW, "wheels_up", 0.0, 0.98, minute=50))
    rows.append(row("conf-1", OLD2, "confounder:person", 0.0, 0.60, minute=51))
    rows.append(row("conf-2", OLD2, "confounder:lamp", 3.0, 0.05, minute=52))
    rows.append(row("arm-1", OLD1, "moved", 9.0, 0.01, minute=59, demo_kind="arm_proof"))
    return rows


def _split(rows):
    return c.split(c.to_pairs(rows))


def _ids(pairs):
    return {p.action_id for p in pairs}


# ------------------------------------------------------------ the happy path
def test_proposes_the_midpoint_and_passes_the_grade():
    text, code = c.report(corpus())
    assert code == 0
    # strongest wrong pair 0.10 (noise-2), weakest right pair 0.30 (m-0): midpoint 0.2
    assert "Proposed: ORION_BODY_WITNESS_MIN_STRENGTH=0.2\n" in text
    assert "Strongest wrong fit pair: 0.1 (noise-2)" in text and "Weakest right fit pair: 0.3 (m-0)" in text
    assert c.FIT_RULE in text                                   # the output says which rule
    assert "PASS" in text and "FAIL" not in text
    assert "held-out moved: 6 pairs; read moved 6, not moved 0, weak_pair 0" in text
    assert "held-out not_moved: 6 pairs; read moved 0, not moved 6, weak_pair 0" in text
    assert "wheels_up (every session): 2 pairs; read moved 0, not moved 2, weak_pair 0" in text
    assert "confounder (every session): 2 pairs; read moved 0, not moved 1, weak_pair 1" in text
    for aid in ("m-0", "hn-3", "up-1", "conf-2", "arm-1"):       # the per-pair table lists every labeled row
        assert re.search(rf"^S\d\s+{aid}\s", text, re.M), aid


def test_with_no_wrong_pair_zero_stands_in():
    rows = [r for r in corpus() if not r["action_id"].startswith("noise-")]
    text, code = c.report(rows)
    assert code == 0 and "Proposed: ORION_BODY_WITNESS_MIN_STRENGTH=0.15\n" in text   # (0 + 0.30) / 2
    assert "Strongest wrong fit pair: none, so 0 stands in" in text


# ------------------------------------------------- acceptance check 6d: the fit set
def test_fit_set_is_only_moved_and_not_moved_never_wheels_up_confounder_or_arm_proof():
    s = _split(corpus())
    fit = s.of("fit")
    assert len(fit) == 34 and {p.label for p in fit} == {"moved", "not_moved"}
    assert not _ids(fit) & {"up-1", "up-2", "conf-1", "conf-2", "arm-1"}
    assert _ids(s.of("check-only")) == {"up-1", "up-2", "conf-1", "conf-2"}
    assert _ids(s.of("excluded: arm_proof")) == {"arm-1"}
    # fit_threshold itself refuses such a pair, so a changed split cannot slip one in.
    for aid in ("up-1", "conf-1", "arm-1"):
        intruder = next(p for p in s.pairs if p.action_id == aid)
        with pytest.raises(ValueError, match="not a fit pair"):
            c.fit_threshold(fit + [intruder], s.of("held-out"))


def test_the_excluded_pairs_would_change_the_proposal_if_they_were_fitted():
    # The arm-proof wiggle is a "moved" label with a huge shift at strength 0.01. As a fit pair it would be the
    # weakest right pair, under the noise pairs: the rule would refuse. Excluded, the proposal stands.
    rows = corpus()
    assert c.report(rows)[1] == 0
    as_drive = [dict(r, demo_kind="drive") if r["action_id"] == "arm-1" else r for r in rows]
    text, code = c.report(as_drive)
    assert code == 1 and "No threshold proposed" in text and "the pairs overlap" in text


def test_check_only_and_held_out_pairs_never_move_the_proposal():
    def proposal(rows):
        s = _split(rows)
        return c.fit_threshold(s.of("fit"), s.of("held-out")).threshold

    base = corpus()
    changed = [dict(r, peak_strength=0.11, peak_shift_px=6.0)
               if r["action_id"].startswith(("h", "up-", "conf-")) else r for r in base]
    assert proposal(base) == proposal(changed) == 0.2


def test_an_unlabeled_demonstration_and_a_row_with_no_scores_never_reach_the_fit():
    rows = corpus()
    rows.append(row("freshness-wiggle", OLD1, None, 8.0, 0.02, minute=58))           # no --label: NULL
    rows.append(row("late", OLD1, "moved", None, None, minute=57, reason="late_pair"))
    rows.append(row("no-lease", None, "moved", 4.0, 0.4, minute=56))
    s = _split(rows)
    assert "freshness-wiggle" not in _ids(s.pairs)
    assert _ids(s.of("excluded: no scores")) == {"late"}
    assert _ids(s.of("excluded: no session")) == {"no-lease"}
    assert c.report(rows)[1] == 0 and "ORION_BODY_WITNESS_MIN_STRENGTH=0.2\n" in c.report(rows)[0]


# -------------------------------------------- acceptance check 6d: held out by session
def test_the_newest_session_is_held_out_whole_not_row_by_row():
    s = _split(corpus())
    assert s.sessions == [OLD1, OLD2, NEW] and s.heldout_sessions == [NEW]
    by_session = {sess: {p.use for p in s.pairs if p.session == sess and p.label in c.FIT_LABELS
                         and p.demo_kind != "arm_proof"}
                  for sess in s.sessions}
    assert by_session == {OLD1: {"fit"}, OLD2: {"fit"}, NEW: {"held-out"}}   # no session feeds both sets
    assert len(s.of("held-out")) == 12


def test_recency_is_by_session_time_not_by_row_order_or_name():
    # Give the session named "aaaa" the newest rows: it is the one held out.
    rows = corpus()
    for r in rows:
        if r["orion_session_id"] == OLD1:
            r["at"] = r["at"].replace("2026-12-10", "2026-12-20")
    s = _split(rows)
    assert s.heldout_sessions == [OLD1]
    assert {p.session for p in s.of("fit")} == {OLD2, NEW}


def test_a_short_newest_session_pulls_the_next_session_into_the_held_out_set():
    rows = [r for r in corpus() if not (r["orion_session_id"] == NEW and r["action_id"] not in ("hm-0", "hn-0"))]
    s = _split(rows)
    assert s.heldout_sessions == [NEW, OLD2]                    # 2 pairs in the newest: not enough alone
    assert {p.session for p in s.of("fit")} == {OLD1}
    text, code = c.report(rows)                                 # the fit is now 17 pairs: too few
    assert code == 1 and "fit set: 17 of 30 pairs from earlier sessions" in text


# ------------------------------------------------- what is missing: propose nothing
def test_too_few_pairs_prints_what_is_missing_and_proposes_nothing():
    rows = [r for r in corpus() if r["orion_session_id"] != OLD2]
    text, code = c.report(rows)
    assert code == 1 and "Proposed:" not in text and "No threshold proposed. Missing:" in text
    assert "- fit set: 17 of 30 pairs from earlier sessions" in text
    assert "- fit set: 8 of 10 'moved' pairs from earlier sessions" in text
    assert "- fit set: 9 of 10 'not_moved' pairs from earlier sessions" in text


def test_one_session_only_has_no_earlier_session_to_fit():
    rows = [dict(r, orion_session_id=OLD1) for r in corpus()]
    text, code = c.report(rows)
    assert code == 1 and "- fit set: 0 of 30 pairs from earlier sessions" in text


def test_overlapping_pairs_are_refused():
    rows = corpus()
    rows.append(row("strong-noise", OLD1, "not_moved", 6.0, 0.33, minute=45))   # wrong position, stronger than m-0
    text, code = c.report(rows)
    assert code == 1 and "Proposed:" not in text
    assert "the pairs overlap: strong-noise (not_moved, shift 6 px)" in text and "m-0 (moved)" in text


def test_a_label_with_no_right_pair_is_refused():
    # Every "moved" pair has its peak at (0, 0) (a forward drive can look like that): no threshold makes it read moved.
    rows = [dict(r, peak_shift_px=0.0) if r["human_label"] == "moved" else r for r in corpus()]
    text, code = c.report(rows)
    assert code == 1 and "no 'moved' fit pair has its peak off (0, 0)" in text


# --------------------------------------------------- acceptance check 13: the grade
@pytest.mark.parametrize("aid,label,session", [
    ("bad-still", "not_moved", NEW),            # held-out not_moved
    ("bad-up", "wheels_up", OLD1),              # wheels_up, any session
    ("bad-conf", "confounder:door", OLD2),      # confounder, any session
])
def test_a_false_moved_on_a_pair_the_fit_never_saw_fails_the_grade(aid, label, session):
    rows = corpus() + [row(aid, session, label, 3.0, 0.5, minute=55)]
    text, code = c.report(rows)
    assert code == 1
    assert "Proposed: ORION_BODY_WITNESS_MIN_STRENGTH=0.2\n" in text     # the fit did not see it
    assert f"- FAIL false 'moved': {aid} ({label}) shift 3 px strength 0.5" in text
    assert "FAIL: do not set this threshold." in text and "PASS" not in text


def test_a_confounder_under_the_threshold_reads_weak_pair_and_passes():
    s = _split(corpus())
    g = c.grade(0.2, s)
    assert g.passed and g.failures == []
    conf2 = next(p for p in s.pairs if p.action_id == "conf-2")
    assert c.verdict(conf2.shift, conf2.strength, 0.2) == "weak_pair"
    assert not c.grade(0.04, s).passed                            # a lower threshold lets it read moved


def test_a_held_out_moved_pair_that_reads_not_moved_is_noted_not_hidden():
    rows = corpus() + [row("hm-flat", NEW, "moved", 0.0, 0.7, minute=30)]
    text, code = c.report(rows)
    assert code == 0                                              # outside the pass rule of check 13
    assert "- note: a held-out 'moved' pair reads not moved: hm-flat" in text


def _motion_witness():
    spec = importlib.util.spec_from_file_location(
        "motion_witness_for_test", ROOT / "services/orion-vision-retina/app/motion_witness.py")
    mw = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mw
    spec.loader.exec_module(mw)
    return mw


def test_verdict_matches_the_witness_code():
    mw = _motion_witness()
    assert c.MIN_SHIFT_PX == mw.MIN_SHIFT_PX
    import numpy as np

    rng = np.random.default_rng(3)
    scene = rng.normal(size=(140, 200))
    still, moved = scene[10:130, 10:170], scene[10:130, 15:175]
    words = {(True, "witnessed"): "moved", (False, "witnessed"): "not_moved", (None, "weak_pair"): "weak_pair"}
    for after in (still, moved, rng.normal(size=(120, 160))):
        for threshold in (0.05, 0.5, 0.999999):
            w = mw.witness_pair(still, after, strength_threshold=threshold)
            assert c.verdict(w.peak_shift_px, w.peak_strength, threshold) == words[(w.moved, w.reason)]


# --------------------------------------------------------------- no "why", ever
def test_prints_no_why_column_and_never_selects_it():
    rows = corpus()
    text, _ = c.report(rows)
    assert SECRET_WHY not in text
    header = next(line for line in text.splitlines() if line.startswith("session"))
    assert "why" not in header.split()
    assert not re.search(r"\bwhy\b", c.ROWS_SQL, re.I)
    assert "why" not in c.Pair.__dataclass_fields__
    short, _ = c.report([r for r in rows if r["orion_session_id"] == NEW])   # the nothing-proposed output too
    assert SECRET_WHY not in short


# ------------------------------------------- read-only: no write, no re-scoring
def test_rows_are_never_re_scored_after_a_threshold_exists():
    # Earlier-session rows were stored before calibration (threshold NULL, uncalibrated). Newest-session rows were
    # stored after Juniper set 0.2. The script reads the old scores with the proposal, but changes no row.
    rows = corpus()
    for r in rows:
        if r["orion_session_id"] == NEW:
            r["threshold"], r["witness_reason"] = 0.2, "witnessed"
    before = copy.deepcopy(rows)
    text, code = c.report(rows)
    assert code == 0 and rows == before
    old = next(line for line in text.splitlines() if re.match(r"S\d\s+m-0\s", line)).split()
    new = next(line for line in text.splitlines() if re.match(r"S\d\s+hm-0\s", line)).split()
    # ... stored_threshold stored_reason reads_at_proposal
    assert old[-3:] == ["-", "uncalibrated", "moved"]            # stored: still uncalibrated
    assert new[-3:] == ["0.2", "witnessed", "moved"]


def test_the_one_query_is_a_select_that_passes_the_read_only_door():
    query = " ".join(c.ROWS_SQL.split())
    assert orion_sql_read.check(query) == query
    assert "human_label IS NOT NULL" in query and "FROM embodied_action" in query
    source = (ROOT / "scripts/body_witness_calibrate.py").read_text()
    assert not re.search(r"\b(INSERT|UPDATE|DELETE|ALTER|DROP|TRUNCATE|CREATE|GRANT)\b", source)
    assert ".commit(" not in source


def test_read_without_a_dsn_goes_through_the_read_only_door(monkeypatch):
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"] = argv
        return types.SimpleNamespace(returncode=0, stdout=json.dumps(corpus()) + "\n", stderr="")

    monkeypatch.setattr(c.subprocess, "run", fake_run)
    rows = c.read_rows(None)
    assert len(rows) == len(corpus())
    assert seen["argv"][1] == str(ROOT / "scripts/orion_sql_read.py")
    assert orion_sql_read.check(seen["argv"][2])


def test_read_with_a_dsn_opens_a_read_only_transaction_and_never_commits(monkeypatch):
    calls = []

    class Cur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, q):
            calls.append(("execute", q))

        def fetchone(self):
            return (corpus(),)

    class Conn:
        def set_session(self, **kw):
            calls.append(("set_session", kw))

        def cursor(self):
            return Cur()

        def rollback(self):
            calls.append(("rollback",))

        def commit(self):
            calls.append(("commit",))

        def close(self):
            calls.append(("close",))

    def connect(dsn):
        calls.append(("connect", dsn))
        return Conn()

    monkeypatch.setitem(sys.modules, "psycopg2", types.SimpleNamespace(connect=connect))
    rows = c.read_rows("postgresql://orion_readonly@localhost:55432/conjourney")
    assert len(rows) == len(corpus())
    names = [k[0] for k in calls]
    assert names == ["connect", "set_session", "execute", "rollback", "close"]
    assert calls[1][1] == {"readonly": True, "autocommit": False}
    assert orion_sql_read.check(calls[2][1])                     # the same single SELECT


def test_main_exit_codes(monkeypatch, capsys):
    monkeypatch.delenv(c.DSN_ENV, raising=False)
    monkeypatch.setattr(c, "read_rows", lambda dsn: corpus())
    assert c.main([]) == 0
    assert "Proposed: ORION_BODY_WITNESS_MIN_STRENGTH=0.2" in capsys.readouterr().out
    monkeypatch.setattr(c, "read_rows", lambda dsn: [])
    assert c.main([]) == 1

    def boom(dsn):
        raise RuntimeError('column "human_label" does not exist')

    monkeypatch.setattr(c, "read_rows", boom)
    assert c.main([]) == 2
    err = capsys.readouterr().err
    assert "cannot read embodied_action" in err and "manual_migration_embodied_body_v2.sql" in err


def test_dsn_comes_from_the_argument_or_the_env(monkeypatch):
    got = []
    monkeypatch.setattr(c, "read_rows", lambda dsn: got.append(dsn) or [])
    monkeypatch.setenv(c.DSN_ENV, "postgresql://env-dsn/db")
    c.main([])
    c.main(["--dsn", "postgresql://arg-dsn/db"])
    monkeypatch.delenv(c.DSN_ENV)
    c.main([])
    assert got == ["postgresql://env-dsn/db", "postgresql://arg-dsn/db", None]


# ------------------------------------------------- the numbers 30 / 10 / 10, to the pair
def exact(n_moved, n_not, n_held_each, *, extra_new=()):
    """n_moved + n_not fit pairs over the two earlier sessions, n_held_each of each label in the newest."""
    rows = []
    for i in range(n_moved):
        rows.append(row(f"m-{i}", OLD1 if i % 2 == 0 else OLD2, "moved", 4.0, 0.30 + 0.01 * i, minute=i % 30))
    for i in range(n_not):
        rows.append(row(f"n-{i}", OLD1 if i % 2 == 0 else OLD2, "not_moved", 0.0, 0.85, minute=30 + i % 25))
    for i in range(n_held_each):
        rows.append(row(f"hm-{i}", NEW, "moved", 4.0, 0.40, minute=i))
        rows.append(row(f"hn-{i}", NEW, "not_moved", 0.0, 0.90, minute=i + 20))
    return rows + list(extra_new)


def test_exactly_30_fit_pairs_with_10_of_a_label_and_10_held_out_is_enough():
    text, code = c.report(exact(10, 20, 5))
    assert code == 0 and "Proposed: ORION_BODY_WITNESS_MIN_STRENGTH=0.15\n" in text
    assert "Fit set: 30 pairs (10 moved, 20 not_moved). Held-out: 10 pairs." in text
    assert c.report(exact(20, 10, 5))[1] == 0


def test_29_fit_pairs_is_one_too_few():
    text, code = c.report(exact(10, 19, 5))
    assert code == 1 and "Proposed:" not in text
    assert "- fit set: 29 of 30 pairs from earlier sessions" in text


@pytest.mark.parametrize("n_moved,n_not,short", [(9, 21, "moved"), (21, 9, "not_moved")])
def test_9_pairs_of_one_label_is_one_too_few(n_moved, n_not, short):
    text, code = c.report(exact(n_moved, n_not, 5))
    assert code == 1 and "Proposed:" not in text
    assert f"- fit set: 9 of 10 '{short}' pairs from earlier sessions" in text
    assert "of 30 pairs" not in text                             # 30 pairs in all: only the label is short


def test_a_newest_session_of_exactly_10_pairs_is_held_out_alone_and_9_is_not():
    s = _split(exact(10, 20, 5))
    assert s.heldout_sessions == [NEW] and len(s.of("held-out")) == 10
    nine = [r for r in exact(10, 20, 5) if r["action_id"] != "hn-4"]
    s = _split(nine)
    assert s.heldout_sessions == [NEW, OLD2]                    # 9 pairs: the session before it is held out too


def test_wheels_up_and_confounder_pairs_do_not_count_toward_the_10_held_out_pairs():
    # The newest session has 4 moved / not_moved pairs and 8 wheels-up pairs. Only the 4 can grade the
    # proposal as held-out pairs, so the session before it is held out too.
    extra = [row(f"up-{i}", NEW, "wheels_up", 0.0, 0.99, minute=40 + i) for i in range(8)]
    s = _split(exact(10, 20, 2, extra_new=extra))
    assert s.heldout_sessions == [NEW, OLD2]
    assert len(s.of("check-only")) == 8


def test_fit_refuses_with_9_held_out_pairs_and_runs_with_10():
    s = _split(exact(10, 20, 5))
    fit, held = s.of("fit"), s.of("held-out")
    assert c.fit_threshold(fit, held).threshold == 0.15
    short = c.fit_threshold(fit, held[:9])
    assert short.threshold is None
    assert short.missing == ["held-out sessions: 9 of 10 moved / not_moved pairs"]


# ------------------------------------------------- the edges of the rule
def test_a_wrong_pair_exactly_as_strong_as_the_weakest_right_pair_is_an_overlap():
    # At that one strength the witness would give the wrong pair a verdict too (strength >= threshold).
    rows = corpus()
    rows.append(row("tie", OLD1, "not_moved", 6.0, 0.30, minute=45))   # m-0, a right pair, is at 0.30 too
    text, code = c.report(rows)
    assert code == 1 and "Proposed:" not in text and "the pairs overlap: tie" in text


def test_a_shift_of_exactly_2px_counts_as_moved():
    assert c.verdict(2.0, 0.9, 0.5) == "moved" and c.verdict(1.999, 0.9, 0.5) == "not_moved"
    # In the fit: a "moved" pair at exactly 2 px is a right pair. At strength 0.25 it is the weakest one.
    rows = corpus()
    rows.append(row("two-px", OLD1, "moved", 2.0, 0.25, minute=46))
    text, code = c.report(rows)
    assert code == 0 and "Proposed: ORION_BODY_WITNESS_MIN_STRENGTH=0.175\n" in text   # (0.10 + 0.25) / 2
    assert "Weakest right fit pair: 0.25 (two-px)" in text


def test_a_strength_exactly_at_the_threshold_gets_a_verdict_like_the_witness_code():
    assert c.verdict(4.0, 0.2, 0.2) == "moved" and c.verdict(0.0, 0.2, 0.2) == "not_moved"
    assert c.verdict(4.0, 0.199999, 0.2) == "weak_pair"
    mw = _motion_witness()
    import numpy as np

    scene = np.random.default_rng(3).normal(size=(140, 200))
    still = scene[10:130, 10:170]
    for after, word, moved in ((scene[10:130, 15:175], "moved", True),      # 5 px
                               (scene[10:130, 12:172], "moved", True),      # exactly 2 px
                               (scene[10:130, 11:171], "not_moved", False),  # 1 px
                               (still, "not_moved", False)):
        # The witness compares the strength before it rounds it for the answer, so "exactly at the
        # threshold" needs that unrounded number.
        _, _, raw = mw.phase_correlation(mw.prepare(still), mw.prepare(after))
        at = mw.witness_pair(still, after, strength_threshold=raw)
        assert (at.reason, at.moved) == ("witnessed", moved)
        assert c.verdict(at.peak_shift_px, raw, raw) == word
        # With the stored (rounded) strength, two millionths to either side: both agree again.
        stored = at.peak_strength
        assert mw.witness_pair(still, after, strength_threshold=stored - 2e-6).reason == "witnessed"
        assert c.verdict(at.peak_shift_px, stored, stored - 2e-6) == word
        assert mw.witness_pair(still, after, strength_threshold=stored + 2e-6).reason == "weak_pair"
        assert c.verdict(at.peak_shift_px, stored, stored + 2e-6) == "weak_pair"


# ------------------------------------------------- the SELECT names real columns
def _embodied_action_columns():
    """Column names of embodied_action from the two migrations that build it (read only)."""
    db = ROOT / "services/orion-sql-db"
    v1 = (db / "manual_migration_embodied_body_v1.sql").read_text()
    body = re.search(r"CREATE TABLE IF NOT EXISTS embodied_action \((.*?)\n\);", v1, re.S).group(1)
    cols = {line.split()[0] for line in body.splitlines() if line.strip() and not line.strip().startswith("--")}
    v2 = (db / "manual_migration_embodied_body_v2.sql").read_text()
    cols |= set(re.findall(r"^ALTER TABLE embodied_action ADD COLUMN IF NOT EXISTS (\w+)", v2, re.M))
    return cols


def test_the_select_reads_only_columns_the_migrations_create():
    cols = _embodied_action_columns()
    assert {"action_id", "witness", "started_at", "stored_at"} <= cols          # v1 was parsed
    assert {"human_label", "demo_kind", "orion_session_id", "why"} <= cols      # v2 was parsed
    inner = re.search(r"FROM \(\s*SELECT (.*?) FROM embodied_action WHERE (.*?)\) t", c.ROWS_SQL, re.S)
    select_list, where = inner.group(1), inner.group(2)
    select_list = re.sub(r"'[^']*'", " ", select_list)           # jsonb keys are not columns
    select_list = re.sub(r"\bAS \w+", " ", select_list)          # nor are the output names
    used = set(re.findall(r"[a-z_]+", select_list)) - {"coalesce"}
    used |= set(re.findall(r"[a-z_]+", where))
    assert {"witness", "orion_session_id", "human_label", "demo_kind", "started_at"} <= used   # the parse saw them
    assert used <= cols, sorted(used - cols)
    # The sql-writer model maps the same names (services/orion-sql-writer/app/models/embodied_body.py).
    model = (ROOT / "services/orion-sql-writer/app/models/embodied_body.py").read_text()
    action_model = model.split("class EmbodiedBodyEventSQL")[0]
    for col in sorted(used):
        assert re.search(rf"^    {col} = Column\(", action_model, re.M), col


def test_the_table_never_prints_the_operator_name_from_a_lease_id():
    """Orion's review of PR #4941, question 11: a lease id is session:<who>:<uuid> and the table is pasted
    into issues. The name is cut; the session column still tells sessions apart."""
    assert c.redact("rc-session:juniper:0123456789abcdef0123456789abcdef-2 (moved)") == "rc-session:01234567-2 (moved)"
    assert c.redact("orion-deadbeef no lease here") == "orion-deadbeef no lease here"
    rows = [dict(r, action_id=f"rc-{r['orion_session_id'].replace(':op:', ':juniper_at_the_car:')}-{i}",
                 orion_session_id=r["orion_session_id"].replace(":op:", ":juniper_at_the_car:"))
            for i, r in enumerate(corpus())]
    text, _ = c.report(rows)
    assert "juniper_at_the_car" not in text
    assert "rc-session:aaaa-" in text or "rc-session:bbbb-" in text or "rc-session:cccc-" in text
