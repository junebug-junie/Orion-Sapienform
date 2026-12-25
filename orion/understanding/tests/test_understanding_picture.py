"""The picture's words, its breaker, and the two reports that judge Steps 1b and 2."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.temporal_self import sources as S
from orion.temporal_self.arcs import event_available_at
from orion.understanding.evidence import ALLOWED_KINDS
from orion.understanding.picture import BREAKER_MIN_CLAIMS, CLAIMS_SHOWN, picture_text, refused_share, version_label

REPO = Path(__file__).resolve().parents[3]
NOW = datetime(2026, 12, 24, 17, 20, tzinfo=timezone.utc)


def script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / f"scripts/analysis/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def claim(i=0, hours=(5, 2), **more):
    return {"claim_id": f"c{i}", "claim_text": f"The fan still rattles, {i}.", "concern_id": None, **more,
            "citations": [{"event_id": f"e{h}", "occurred_at": (NOW - timedelta(hours=h)).isoformat()} for h in hours]}


def shown(claims, status="not_checked_yet", verdicts=None, age=timedelta(hours=3)):
    return picture_text(created_at=NOW - age, claims=claims, grade_status=status, verdicts=verdicts or {}, now=NOW)


def test_the_picture_says_its_date_its_age_and_what_each_claim_rests_on():
    head, line = shown([claim(concern_id="abc")]).splitlines()
    assert head == "Your picture as of 2026-12-24 14:20 UTC, 3 h ago (not checked yet)."
    assert line == "- The fan still rattles, 0. (about abc; 2 events, the newest from 2 h ago)"


def test_what_a_claim_expects_stands_behind_it_on_the_same_line():
    text = picture_text(created_at=NOW, claims=[claim(), claim(1)], grade_status="not_checked_yet", verdicts={}, now=NOW,
                        notes={"c1": "nothing it expected has been checked yet"})
    assert text.splitlines()[1].endswith("2 h ago)") and text.splitlines()[2].endswith("2 h ago) | nothing it expected has been checked yet")


def test_an_old_picture_is_shown_and_says_so():
    assert "3 days ago" in shown([claim()], age=timedelta(days=3)) and "more than a day old" in shown([claim()], age=timedelta(days=3))
    assert "more than a day old" not in shown([claim()], age=timedelta(hours=24))


def test_the_check_marks_a_claim_only_when_its_verdicts_stand():
    said = {"c0": "not_supported", "c1": "supported", "c2": "restatement"}
    three = [claim(i) for i in range(3)]
    lines = shown(three, "graded", said).splitlines()
    assert "did not find this" in lines[1] and lines[2].endswith("2 h ago)") and "only repeats" in lines[3]
    assert "did not find this" not in shown(three, "thrown_out", said) and "thrown out" in shown(three, "thrown_out", said)
    assert "never checked" in shown(three, "never_checked")


def test_a_long_picture_says_what_it_leaves_out_and_an_empty_one_is_refused():
    assert shown([claim(i) for i in range(CLAIMS_SHOWN + 2)]).splitlines()[-1] == "(2 more claims are not shown here)"
    with pytest.raises(ValueError):
        shown([])


def test_the_breaker_counts_what_the_model_got_wrong_and_nothing_else():
    run = {"refused_claims_by_reason": {"restatement_only": 6, "evidence_expired": 3}, "refused_carried_by_reason": {"evidence_expired": 3}, "new_claims": 6}
    assert refused_share([run] * 2) == 0.5
    assert refused_share([run]) is None, f"under {BREAKER_MIN_CLAIMS} claims it says nothing"
    assert refused_share([]) is None
    full = {**run, "refused_claims_by_reason": {"over_limit": 9, "record_lost": 9}, "refused_carried_by_reason": {}, "new_claims": 1}
    assert refused_share([full] * 20) == 0.0, "a full picture is not a model that writes bad claims"


def row(**kw):
    return {"version_id": "uv_1", "parent_version_id": "uv_0", "created_at": NOW, "available_at": NOW + timedelta(hours=2), "claims": 4,
            "claims_before": 3, "dropped": 1, "trigger_kind": "chat_turn"} | kw


def test_a_version_is_an_experience_of_counts_ordered_by_when_it_was_stored():
    e = S.understanding_version(row())
    assert (e.event_id, e.label) == ("understanding_version:uv_1", "the standing picture changed: 4 claims now, 3 before, 1 let go")
    assert e.occurred_at == NOW and event_available_at(e) == NOW + timedelta(hours=2)
    assert e.source_kind in S.EXPERIENCE_ONLY_KINDS and e.source_table in S.EXPERIENCE_ONLY_TABLES
    assert version_label(claims=1, claims_before=0, dropped=0, first=True).endswith("1 claim")
    for gone in ({"available_at": None}, {"claims": 0}, {"version_id": None}):
        assert S.understanding_version(row(**gone)) is None


def test_an_earlier_picture_is_never_evidence_for_a_later_one():
    assert "understanding_version" not in ALLOWED_KINDS


def test_the_who_am_i_now_trial_does_not_see_a_kind_that_starts_in_the_middle_of_it():
    from orion.temporal_self.now import HELD_FROM_READERS

    assert "understanding_version" in HELD_FROM_READERS["curiosity"]


# ------------------------------------------------------------------------------------------------ the two reports

def test_the_timing_report_splits_used_from_each_fallback_and_counts_a_lost_reply():
    m = script("intent_head_start_timing")
    turns = [{"id": f"t{i}", "before_writer": 90.0 + i, "to_reply": 200.0 + i} for i in range(20)]
    turns += [{"id": "u", "before_writer": 5.0, "to_reply": 100.0}, {"id": "f", "before_writer": 95.0, "to_reply": None}]
    got = m.summary(turns, [{"id": "u", "outcome": "used", "reason": None}, {"id": "f", "outcome": "fallback", "reason": "no_version"}])
    assert list(got) == [m.NO_ROW, "used", "fallback: no_version"]
    assert got[m.NO_ROW]["before_writer"] == {"n": 20, "median": 99.0, "p95": 108.0}
    assert got["fallback: no_version"]["no_reply"] == 1 and got["fallback: no_version"]["to_reply"]["n"] == 0
    assert "median 5.0 s" in m.text(got, 7) and m.text({}, 7).endswith("none")


def thoughts(arm, n, hits, *, named=("a",)):
    return [{"arm": arm, "declined_all": False, "picked": "a" if i < hits else "b", "others": ["b"] if i < hits else ["a"], "named": list(named),
             "picture_age_sec": 3600.0 * (30 if i == 0 else 2)}
            for i in range(n)]


def test_the_holdback_report_says_nothing_early_then_whether_the_picks_differ():
    m = script("prime_picture_holdback")
    early = m.readout(thoughts("shown", 200, 150) + thoughts("held_back", 99, 10))
    assert early == {"ready": False, "per_group": 100, "could_tell": {"shown": 200, "held_back": 99}}
    assert "Too early" in m.text(early) and "%" not in m.text(early)
    differs = m.readout(thoughts("shown", 200, 150) + thoughts("held_back", 100, 40))
    assert differs["picked_a_concern_the_picture_names"]["differs"] and "changes what Prime picks" in m.text(differs)
    same = m.readout(thoughts("shown", 200, 100) + thoughts("held_back", 100, 50))
    said = m.text(same)
    assert not same["picked_a_concern_the_picture_names"]["differs"] and "the link goes" not in said and "Not decided" in said
    assert "median 2.0 h with (1 of 200 over a day), median 2.0 h without (1 of 100 over a day)" in said
    assert "between -12 and +12 points" in said and "find a gap of 17 points 8 times in 10" in said
    many = m.readout(thoughts("shown", 2000, 1000) + thoughts("held_back", 1000, 500), 1000)
    assert "the link goes" in m.text(many)
    later = m.readout(thoughts("shown", 200, 100) + thoughts("held_back", 100, 50) + thoughts("shown", 500, 500) + thoughts("held_back", 500, 0))
    assert later == same  # what comes after the sample changes nothing


def test_the_gap_and_what_the_sample_can_find_are_worked_out_right():
    m = script("prime_picture_holdback")
    low, high = m.gap_interval(56, 70, 48, 80)  # Newcombe 1998, table II, example a
    assert (round(low, 4), round(high, 4)) == (0.0524, 0.3339)
    assert round(m.smallest_gap_found(100, 100), 2) == 0.20


def test_a_thought_that_cannot_tell_is_left_out():
    m = script("prime_picture_holdback")
    rows = thoughts("shown", 1, 1, named=("a", "b")) + thoughts("shown", 1, 1, named=()) + [
        {"arm": "shown", "declined_all": True, "picked": None, "others": ["a", "b"], "named": ["a"]}]
    assert m.readout(rows, 1)["could_tell"]["shown"] == 0


def test_how_far_the_comparison_is_can_be_read_without_the_groups():
    """Orion runs it, so it never names the blind table, and gives no number per group."""
    m = script("prime_picture_holdback")
    assert "prime_picture_arm" not in m.PROGRESS_SQL and "arm" not in m.PROGRESS_SQL
    rows = [{k: v for k, v in r.items() if k != "arm"} for r in thoughts("shown", 5, 2) + thoughts("held_back", 3, 1, named=())]
    rows.append({"picture_age_sec": None, "declined_all": None, "picked": None, "others": [], "named": []})  # Prime made no choice
    assert m.progress(rows) == ("thoughts in the comparison: 9, both groups together. About 5 of them can tell. The report needs 100 that can "
                                "tell in EACH group. Age of the picture: median 2.0 h, 2 of 8 over a day.")
    assert m.progress([]).startswith("No thought")


def test_a_starving_sample_and_a_used_up_surprise_are_said_per_day():
    m = script("prime_picture_holdback")
    day = {"day": "2026-12-25", "thoughts": 20, "offered": 3, "unknown": 0}
    assert m.offered_text([day, {**day, "day": "2026-12-26", "unknown": 2}]).endswith("2026-12-25 3 of 20, 2026-12-26 3 of 20 (2 not known)")
    assert "prime_picture_arm" not in m.OFFERED_SQL + m.hunger_sql(7) and "%(" not in m.hunger_sql(7)
    used = {"day": "2026-12-25", "surprises": 6, "prime": 3, "understanding": 2, "only_understanding": 1, "prime_never": 1, "others": 0, "unused": 1}
    said = m.hunger_text([used, {**used, "day": "2026-12-26"}])
    assert "all: 12 surprises" in said and "by Understanding 4 (nobody else ever used 2 of these, Prime never 2)" in said
    assert m.hunger_text([]).startswith("No surprise") and m.offered_text([]).startswith("Prime had no")


def test_a_thought_in_the_middle_of_a_turn_is_left_out_whatever_its_group():
    m = script("prime_picture_holdback")
    rows = [{**r, "thought_id": f"{r['arm']}{i}"} for i, r in enumerate(thoughts("shown", 3, 1) + thoughts("held_back", 3, 1))]
    met = [{"thought_id": t, "day": "2026-12-25", "waiting": waiting, "offered": True} for t, waiting in (
        ("shown0", True), ("held_back3", True), ("shown1", False))]  # the last: her reply was being written
    assert [r["thought_id"] for r in m.leave_out(rows, met)] == ["shown1", "shown2", "held_back4", "held_back5"]
    said = m.mid_turn_text([*met, {**met[0], "thought_id": "x", "offered": False}])
    assert "left out of the comparison: 2026-12-25 3 (2 offered a picture)" in said and "kept: 2026-12-25 1 (1 offered a picture)" in said
    assert m.mid_turn_text([]).count("none") == 2
    assert "prime_picture_arm" not in m.MID_TURN_SQL and " arm" not in m.MID_TURN_SQL


def test_the_turn_record_is_read_a_week_at_a_time_with_no_gap(monkeypatch):
    m = script("prime_picture_holdback")
    asked = []
    monkeypatch.setattr(m, "_json", lambda sql: asked.append([datetime.fromisoformat(t) for t in re.findall(r"thought_at (?:>|<=) '([^']+)'", sql)]) or [])
    assert m.read_mid_turn(16) == [] and [(end - start).days for start, end in asked] == [7, 7, 2]
    assert asked[0][0] == asked[1][1] and asked[1][0] == asked[2][1]  # one week ends where the next begins
    asked.clear()
    old = {"thought_id": "t", "thought_at": (datetime.now(timezone.utc) - timedelta(days=8, hours=1)).isoformat()}
    assert m.without_mid_turn([old], "thought_at") == [old] and asked[-1][0] < datetime.fromisoformat(old["thought_at"]) - timedelta(hours=1)
    assert m.without_mid_turn([], "thought_at") == []


@pytest.mark.parametrize("login,arm_says,ok", [
    (True, "permission denied for table prime_picture_arm", True), (True, None, False),
    (True, 'relation "prime_picture_arm" does not exist', False), (True, "docker: permission denied", False),
    (False, "permission denied for table prime_picture_arm", False)])
def test_the_receipt_needs_orions_own_login_and_the_databases_own_no(monkeypatch, capsys, login, arm_says, ok):
    m = script("prime_picture_holdback")
    for key in m.check_self_now_gate.DSN_ENVS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ORION_READONLY_PG_DSN", "postgresql://orion_readonly:pw@db/x")  # a shell on the host can have this one
    if login:
        monkeypatch.setenv("ORION_CURIOSITY_PG_DSN", "postgresql://orion_readonly:pw@db/x")

    def read(sql):
        if "prime_picture_arm" in sql and arm_says:
            raise RuntimeError(arm_says)
        return "4321"

    monkeypatch.setattr(m.check_self_now_gate, "_read", read)
    assert m.main(["--check-login"]) == (0 if ok else 1)
    said = capsys.readouterr().out
    assert ("RECEIPT: ok" in said) is ok and "pw" not in said and "4321" not in said


def test_the_receipt_needs_no_package_that_a_plain_python_lacks():
    """The host's python3 has no pydantic, and the step says python3."""
    path = REPO / "scripts/analysis/prime_picture_holdback.py"
    run = ("import runpy, subprocess, sys\n"
           "for name in ('pydantic', 'yaml', 'numpy', 'psycopg', 'psycopg2'): sys.modules[name] = None\n"
           "def no(*a, **k): raise RuntimeError('no database in this test')\n"
           "subprocess.run = no\n"
           f"sys.argv = [{str(path)!r}, '--check-login']; runpy.run_path({str(path)!r}, run_name='__main__')")
    got = subprocess.run([sys.executable, "-c", run], capture_output=True, text=True, timeout=60,
                         env={k: v for k, v in os.environ.items() if not k.endswith("_PG_DSN")})
    assert got.returncode == 1 and "NO RECEIPT" in got.stdout and "Traceback" not in got.stderr, got.stderr


def test_the_progress_count_names_the_concerns_the_picture_showed():
    m = script("prime_picture_holdback")
    claims = {m.claim_id_for("uv_1", i): f"concern-{i}" for i in range(CLAIMS_SHOWN + 3)}
    r = {"version_id": "uv_1", "claims": dict(sorted(claims.items())), "gone": [m.claim_id_for("uv_1", 2)]}
    assert m.shown_concerns(r) == [f"concern-{i}" for i in range(CLAIMS_SHOWN + 1) if i != 2]
    assert m.shown_concerns({"version_id": None, "claims": None, "gone": []}) == []


@pytest.mark.parametrize("name", ["prime_picture_holdback", "intent_head_start_timing"])
def test_orion_can_run_both_from_their_own_turn(monkeypatch, name):
    """Their turns may not `docker exec` into the database, so the read goes over the login the turn carries."""
    m = script(name)
    asked, found = [], [{"day": "2026-12-25", "n": 1}]

    class Login:
        """psycopg2: a json value comes back as Python, a text value as text."""

        def cursor(self): return self
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def close(self): pass
        def execute(self, sql): self.sql = sql
        def fetchone(self):
            return ("orion_readonly",) if "current_user" in self.sql else (json.dumps(found) if self.sql.endswith("::text") else found,)

    monkeypatch.setenv("ORION_CURIOSITY_PG_DSN", "postgresql://orion_readonly@db/x")
    monkeypatch.setattr("orion.db_readonly.open_readonly_connection", lambda dsn, **k: asked.append(dsn) or Login())
    monkeypatch.setattr(m.check_self_now_gate.subprocess, "run", lambda *a, **k: pytest.fail("went through docker"))
    sqls = [m.OFFERED_SQL.format(header="x", days=7), m.hunger_sql(7), m.PROGRESS_SQL.format(header="x"),
            m.mid_turn_sql(NOW - timedelta(days=7), NOW)] if name == "prime_picture_holdback" else [
        m.TURNS_SQL.format(days=7)]
    assert [(m._json if name == "prime_picture_holdback" else m.read)(sql) for sql in sqls] == [found] * len(sqls)
    assert asked == ["postgresql://orion_readonly@db/x"] * len(sqls)
