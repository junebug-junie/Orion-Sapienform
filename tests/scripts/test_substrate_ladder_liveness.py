"""Gate tests for the substrate ladder liveness check (freshness + schema skew).

The replay test uses timestamps recovered from live Postgres for the
2026-09-20 FieldStateV1 extra_forbidden incident, not a synthetic shape.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orion import schema_skew_discovery as ssd  # noqa: E402
from orion import substrate_ladder_liveness as ll  # noqa: E402

FIXTURE = REPO / "tests" / "fixtures" / "substrate_ladder_2026-09-20_incident.json"
FIELD_STATE = ll.STRICT_SCHEMAS[0]


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "check_substrate_ladder_liveness", REPO / "scripts" / "check_substrate_ladder_liveness.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ts(s):
    return datetime.fromisoformat(s) if s else None


def _replay(fixture: dict) -> ll.LadderReport:
    now = _ts(fixture["now"])
    report = ll.LadderReport()
    report.rungs = ll.evaluate_ladder(
        {k: _ts(v) for k, v in fixture["newest"].items()},
        now,
    )
    containers = [
        ll.RunningContainer(c["name"], c["service_dir"], _ts(c["image_created"]), schema_sha256=c.get("schema_sha256"))
        for c in fixture["containers"]
    ]
    report.skew = ll.evaluate_skew(
        FIELD_STATE,
        schema_commit_time=_ts(fixture["schema_commit_time"]),
        schema_sha256_on_ref=fixture.get("schema_sha256_on_ref"),
        consumer_services=[c["service_dir"] for c in fixture["containers"]],
        containers=containers,
    )
    return report


# ------------------------------------------------------------------ incident


def test_replay_of_2026_09_20_incident_is_red():
    report = _replay(json.loads(FIXTURE.read_text()))
    assert report.red
    red = {r.rung for r in report.red_rungs}
    # The dead rungs, and only those: field_state and everything under it kept writing.
    # (feedback and consolidation were red too on 09-20, and proposal, policy and dispatch; those
    # rungs retired 2026-11-04 and 2026-11-07. Attention, the first dead rung, still catches it.)
    assert red == {"attention"}
    status = {r.rung: r.status for r in report.rungs}
    assert status["field_state"] == "fresh"
    attention = next(r for r in report.rungs if r.rung == "attention")
    assert attention.age_sec > 47 * 3600
    skewed = {s.container for s in report.red_skew}
    assert skewed == {
        "orion-athena-attention-runtime",
        "orion-athena-proposal-runtime",
        "orion-athena-feedback-runtime",
    }
    msg = report.alert_message()
    assert "attention" in msg and "orion-athena-attention-runtime" in msg
    assert report.severity() == "critical"


def test_replay_is_red_on_the_timestamp_fallback_too():
    """Same incident when no container's schema bytes can be read."""
    fx = json.loads(FIXTURE.read_text())
    for c in fx["containers"]:
        c["schema_sha256"] = None
    report = _replay(fx)
    assert {s.container for s in report.red_skew} == {
        "orion-athena-attention-runtime",
        "orion-athena-proposal-runtime",
        "orion-athena-feedback-runtime",
    }


def test_feedback_runtime_shape_is_caught_by_skew_while_its_rung_is_fresh():
    """Live on 2026-09-25: feedback-runtime logged ~96k extra_forbidden/2h yet
    kept writing frames (field_before=None). Freshness is green; skew must not be."""
    fx = json.loads(FIXTURE.read_text())
    fx["newest"] = {k: fx["now"] for k in fx["newest"]}
    fx["containers"] = [c for c in fx["containers"] if c["service_dir"] in ("orion-field-digester", "orion-feedback-runtime")]
    report = _replay(fx)
    assert not report.red_rungs
    assert report.red_keys() == ["skew:FieldStateV1:orion-athena-feedback-runtime"]


def test_incident_is_caught_by_freshness_within_the_limit_not_after_48h():
    """At 22:20Z on 09-20 (22 minutes in) attention is already past its 15m limit."""
    fx = json.loads(FIXTURE.read_text())
    fx["now"] = "2026-09-20T22:20:00+00:00"
    fx["newest"] = {k: ("2026-09-20T22:19:50+00:00" if k not in ("attention", "proposal", "policy", "dispatch") else v)
                    for k, v in fx["newest"].items()}
    report = _replay(fx)
    assert "rung:attention" in report.red_keys()


def test_healthy_ladder_is_green():
    now = datetime(2026, 9, 25, 0, 16, tzinfo=timezone.utc)
    newest = {r.name: now - timedelta(seconds=30) for r in ll.RUNGS}
    rungs = ll.evaluate_ladder(newest, now)
    assert all(not r.red for r in rungs)
    assert len(rungs) == len(ll.RUNGS)


def test_retired_rungs_are_listed_and_never_checked():
    """Feedback and consolidation retired 2026-11-04; proposal, policy and dispatch (L7-L9) 2026-11-07.
    The check names them as retired (with what does their job now) and never reads their tables,
    which are dropped after a backup."""
    retired = {name for name, _, _ in ll.RETIRED_RUNGS}
    assert retired == {"feedback", "consolidation", "proposal", "policy", "dispatch"}
    assert not retired & {r.name for r in ll.RUNGS}
    assert not {r.table for r in ll.RUNGS} & {
        "substrate_feedback_frames", "substrate_consolidation_frames", "substrate_proposal_frames",
        "substrate_policy_decision_frames", "substrate_execution_dispatch_frames"}
    assert all(row["replaced_by"] for row in ll.LadderReport().to_dict()["retired_rungs"])
    # The top live rung is attention (M5); the sensing half stays checked.
    assert [r.name for r in ll.RUNGS][-2:] == ["field_state", "attention"]


def test_the_attention_broadcast_has_its_own_rung():
    """Issue #5919: the broadcast log stopped on 2026-12-24 at 18:20:20Z and this check stayed
    green, because its "attention" rung reads another table."""
    (rung,) = [r for r in ll.RUNGS if r.table == "substrate_attention_broadcast_log"]
    last_row = datetime(2026, 12, 24, 18, 20, 20, tzinfo=timezone.utc)
    now = datetime(2026, 12, 24, 18, 52, tzinfo=timezone.utc)
    newest = {r.name: now for r in ll.RUNGS} | {rung.name: last_row}
    report = ll.LadderReport(rungs=ll.evaluate_ladder(newest, now))
    assert report.red_keys() == ["rung:attention_broadcast"]
    assert "attention_broadcast" in report.alert_message()
    assert not ll.evaluate_rung(rung, now - timedelta(minutes=14.5), now).red  # worst live gap, 7 d


def test_camera_rungs_read_scene_change_rows_not_receipts():
    """PE retire Patch 3 (2026-11-24): the cameras send no field receipt, so a receipts rung
    would read red forever. Their liveness is their own signal-history rows."""
    names = {r.name: r for r in ll.RUNGS}
    for node in ("node:substrate.perception", "node:substrate.perception_walkway"):
        assert f"receipts:{node.removeprefix('node:')}" not in names
        rung = names[f"signal:{node.removeprefix('node:')}"]
        assert (rung.table, rung.ts_column, rung.lane_column, rung.lane_value) == (
            "substrate_node_signal_history", "observed_at", "node_id", node)


def test_alarm_rungs_read_the_signal_table_only():
    """#4234: alarms write only substrate_node_signal_history since #4187. One rung each,
    on that table alone, so the read works as orion_readonly (no grant on the PE table).
    room_arrival joined the set in PR #4627 (was 3, now 4)."""
    from orion.prediction.alarm_nodes import ALARM_NODE_IDS

    names = {r.name: r for r in ll.RUNGS}
    for node in sorted(ALARM_NODE_IDS):
        rung = names[f"signal:{node.removeprefix('node:')}"]
        assert (rung.table, rung.ts_column, rung.lane_column, rung.lane_value) == (
            "substrate_node_signal_history", "observed_at", "node_id", node)
        assert rung.max_age == ll.ALARM_SIGNAL_MAX_AGE == timedelta(minutes=30)
        sql = ll.freshness_sql(rung)
        assert "substrate_node_signal_history" in sql and "prediction_error" not in sql
    alarm_rungs = {n for n, r in names.items() if r.lane_value in ALARM_NODE_IDS}
    assert len(alarm_rungs) == len(ALARM_NODE_IDS) == 5


def test_an_alarm_quiet_past_its_limit_is_red_and_a_worst_seen_gap_is_not():
    now = datetime(2026, 12, 2, 22, 0, tzinfo=timezone.utc)
    strain = next(r for r in ll.RUNGS if r.name == "signal:substrate.strain")
    assert not ll.evaluate_rung(strain, now - timedelta(minutes=16.4), now).red  # worst live gap, 7 d
    assert ll.evaluate_rung(strain, now - timedelta(minutes=31), now).red


def test_alarm_pe_absence_is_red_on_any_row_and_green_on_none():
    newest = datetime(2026, 12, 2, 21, 55, tzinfo=timezone.utc)
    clean = ll.evaluate_alarm_pe_absence([])
    assert not clean.red and clean.rows == 0
    back = ll.evaluate_alarm_pe_absence([("node:substrate.strain", 3, newest), ("node:substrate.cabinet", 1, None)])
    assert back.red and back.rows == 4
    assert back.rows_by_node == (("node:substrate.cabinet", 1), ("node:substrate.strain", 3))
    assert back.newest == newest and "node:substrate.strain=3" in back.summary()

    rep = ll.LadderReport(alarm_pe_absence=back)
    assert rep.red and rep.red_keys() == [ll.ALARM_PE_ABSENCE_KEY]
    assert ll.ALARM_PE_ABSENCE_KEY not in rep.green_keys()
    assert "prediction-error table again" in rep.alert_message()
    assert rep.to_dict()["alarm_pe_absence"]["rows"] == 4

    ok = ll.LadderReport(alarm_pe_absence=clean)
    assert not ok.red and ll.ALARM_PE_ABSENCE_KEY in ok.green_keys()
    # Not run this tick (DB error): neither red nor green, so a delivered card is not re-armed.
    unknown = ll.LadderReport()
    assert not unknown.red and ll.ALARM_PE_ABSENCE_KEY not in unknown.green_keys()


def test_alarm_pe_absence_sql_reads_the_pe_table_for_the_three_alarms():
    from orion.prediction.alarm_nodes import ALARM_NODE_IDS

    assert set(ll.ALARM_PE_ABSENCE_NODE_IDS) == ALARM_NODE_IDS
    assert "FROM substrate_node_prediction_error_history" in ll.ALARM_PE_ABSENCE_SQL
    assert ll.ALARM_PE_ABSENCE_SQL.count("%s") == 2 and ll.ALARM_PE_ABSENCE_WINDOW == timedelta(hours=1)


class _AbsenceCursor:
    def __init__(self, rows=None, fail=False):
        self.rows, self.fail, self.executed = rows or [], fail, []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))
        if self.fail and "prediction_error" in sql:
            raise RuntimeError("permission denied for table substrate_node_prediction_error_history")

    def fetchall(self):
        return self.rows


def test_cli_alarm_pe_absence_read_passes_window_and_ids_and_a_failure_is_cannot_check():
    cli = _load_cli()
    cur = _AbsenceCursor(rows=[("node:substrate.street", 2, datetime(2026, 12, 2, tzinfo=timezone.utc))])
    result, errors = cli.read_alarm_pe_absence(SimpleNamespace(cursor=lambda: cur))
    assert errors == [] and result.red and result.rows == 2
    sql, params = cur.executed[-1]
    assert sql == ll.ALARM_PE_ABSENCE_SQL
    assert params == (3600.0, sorted(ll.ALARM_PE_ABSENCE_NODE_IDS))

    failing = _AbsenceCursor(fail=True)
    result, errors = cli.read_alarm_pe_absence(SimpleNamespace(cursor=lambda: failing))
    assert result is None and len(errors) == 1 and errors[0].startswith(ll.ALARM_PE_ABSENCE_KEY)


# ----------------------------------------------------------------- organ acts

_ORGANS = {
    "organs": {
        "prime": {"acts": ["prime"], "families": ["prime"]},
        "camera": {"acts": ["vision.ask", "vision.room_arrival"]},
        "reverie": {"owed_acts": "asks", "families": ["thought.reverie"]},
        "rhythm": {"exempt_acts": "measures", "families": ["rhythm.pass"]},
    },
    "unproven_acts": {"vision.room_arrival": {"until": date(2027, 1, 31), "why": "never seen"}},
}
_SEEN = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
_LIVE = [("prime", 9, _SEEN), ("vision.ask", 2, _SEEN)]


def test_organ_acts_are_green_when_every_actor_is_owned_and_a_new_one_waits():
    ok = ll.evaluate_organ_acts(_LIVE, _ORGANS, date(2027, 1, 31))
    assert not ok.red and ok.waiting == (("vision.room_arrival", "2027-01-31"),)
    assert "waiting: vision.room_arrival (until 2027-01-31)" in ok.summary()
    assert "NOT covered, 1 organs still owe acts: reverie" in ok.summary()
    # Its first act is good news: a note, no card.
    came = ll.evaluate_organ_acts([*_LIVE, ("vision.room_arrival", 1, _SEEN)], _ORGANS, date(2027, 2, 1))
    assert not came.red and "remove from unproven_acts: vision.room_arrival" in came.summary()
    rep = ll.LadderReport(organ_acts=ok)
    assert not rep.red


def test_organ_acts_are_red_past_the_date_and_when_unowned():
    late = ll.evaluate_organ_acts(_LIVE, _ORGANS, date(2027, 2, 1))
    assert late.red_keys() == ["organ_acts:never_seen:vision.room_arrival"] and "2027-01-31, has passed. Listed reason: never seen" in late.problems[0].text
    lost = ll.evaluate_organ_acts(_LIVE[:1], _ORGANS, date(2026, 12, 24))
    assert lost.red_keys() == ["organ_acts:never_seen:vision.ask"]

    rows = [*_LIVE, ("vision.room_arrival", 1, _SEEN), ("mystery", 3, None), ("thought.reverie", 1, _SEEN), ("rhythm.pass", 1, _SEEN)]
    bad = ll.evaluate_organ_acts(rows, _ORGANS, date(2026, 12, 24))
    text = {p.key: p.text for p in bad.problems}
    assert set(text) == {"organ_acts:unowned:mystery", "organ_acts:unowned:thought.reverie", "organ_acts:unowned:rhythm.pass"}
    assert "owing acts and now has one" in text["organ_acts:unowned:thought.reverie"]
    assert "listed as never acting" in text["organ_acts:unowned:rhythm.pass"]

    rep = ll.LadderReport(organ_acts=bad)
    assert rep.red and set(rep.red_keys()) == set(text) and not set(rep.green_keys()) & set(text)
    # The card is a warning, and re-arms once the actor is claimed.
    assert rep.severity() == "warning" and "3 act(s)" in rep.alert_message()
    assert rep.to_dict()["organ_acts"]["live_actors"] == 6
    fixed = copy.deepcopy(_ORGANS)
    fixed["organs"]["rhythm"] = {"acts": ["mystery"]}
    after = ll.LadderReport(organ_acts=ll.evaluate_organ_acts(rows, fixed, date(2026, 12, 24)))
    # So does a key whose actor has left the list; a key still red, or one of another check, does not.
    delivered = ["organ_acts:unowned:mystery", "organ_acts:never_seen:gone.actor", "organ_acts:unowned:rhythm.pass", "rung:x"]
    assert after.green_keys(delivered) == ["organ_acts:never_seen:gone.actor", "organ_acts:unowned:mystery"]
    assert ll.LadderReport().green_keys(delivered) == []  # the check did not run
    # Something that stops cognition beside it is still critical.
    rep.rungs = [ll.evaluate_rung(ll.RUNGS[0], None, _SEEN)]
    assert rep.severity() == "critical"


def test_a_retired_actor_is_quiet_until_it_files_again():
    organs = copy.deepcopy(_ORGANS)
    organs["organs"]["camera"]["retired_acts"] = {"vision.old": {"last": date(2026, 12, 24), "why": "renamed"}}
    today = date(2026, 12, 25)
    assert not ll.evaluate_organ_acts([*_LIVE, ("vision.old", 665, _SEEN)], organs, today).red
    again = ll.evaluate_organ_acts([*_LIVE, ("vision.old", 666, _SEEN + timedelta(days=1))], organs, today)
    assert again.red_keys() == ["organ_acts:retired_seen:vision.old"]


def test_expired_chronology_deferred_arc_and_planned_promotions_raise_warning():
    organs = copy.deepcopy(_ORGANS)
    organs["chronology"] = {
        "experience_only": {
            "body_change_review": {"category": "deferred_arc", "since": date(2026, 12, 27), "until": date(2027, 1, 15), "why": "PR 2"},
        },
        "planned_promotions": {
            "embodied_roam": {"target_arc": "roam", "since": date(2026, 12, 27), "until": date(2027, 1, 15), "why": "PR 2"},
        },
    }
    ok = ll.evaluate_organ_acts(_LIVE, organs, date(2027, 1, 15))
    assert not ok.red
    assert "chronology deferred:" in ok.summary()
    assert "body_change_review (since 2026-12-27, until 2027-01-15, 19d)" in ok.summary()
    assert "embodied_roam (since 2026-12-27, until 2027-01-15, 19d)" in ok.summary()
    expired = ll.evaluate_organ_acts(_LIVE, organs, date(2027, 1, 16))
    assert expired.red_keys() == [
        "organ_acts:chronology_expired:body_change_review",
        "organ_acts:chronology_expired:embodied_roam",
    ]
    assert all("2026-12-27" in p.text and "2027-01-15" in p.text for p in expired.problems)


def test_chronology_liveness_checks_per_kind_arcs_folded_retired_and_closed_issues():
    reg = {
        "chronology": {
            "arcs": {
                "curiosity_run": "curiosity",
                "faculty_status_changed": "faculty",
                "street_event": "street",
                "embodied_roam": "roam",
            },
            "folded": {
                "gpu_wait": "constraint",
                "expectation_result": "expectation",
                "visual_deferral": "constraint",
            },
            "unproven_arcs": {
                "roam": {"since": date(2026, 12, 28), "until": date(2027, 1, 31), "why": "0 rows so far"},
            },
            "experience_only": {
                "feeling_transition": {
                    "category": "deferred_arc", "since": date(2026, 12, 27), "until": date(2027, 2, 1),
                    "issue": 5625, "why": "issue #5625",
                },
            },
        },
    }
    mm = {"retired_kinds": {"reverie_chain": {"last": date(2026, 11, 24), "why": "retired"}}}
    # Quiet sparse arc (faculty, 0 source events) and quiet sparse folded (visual_deferral, 0 events) stay GREEN.
    arcs = [("attention", 10, _SEEN), ("curiosity", 5, _SEEN), ("street", 1, _SEEN)]
    evs = [("gpu_wait", 50, _SEEN), ("expectation_result", 3, _SEEN)]
    ok = ll.evaluate_chronology_liveness(arcs, evs, reg, mm, date(2026, 12, 28), open_issues={5625: True})
    assert not ok.red and ok.waiting_arcs == (("roam", "2027-01-31"),) and ok.live_arcs == 3 and ok.live_folded == 2
    # Continuous kind silent (curiosity), sparse kind whose source event landed with 0 arcs (street),
    # non-sparse folded kind silent (expectation_result), retired kind resurfacing, expired unproven arc,
    # and closed issue all alert — while quiet sparse faculty + visual_deferral still do NOT false-alert.
    bad = ll.evaluate_chronology_liveness(
        [("attention", 10, _SEEN)],
        [("gpu_wait", 50, _SEEN), ("street_event", 2, _SEEN), ("reverie_chain", 1, _SEEN)],
        reg, mm, date(2027, 3, 1), open_issues={5625: False},
    )
    assert sorted(bad.red_keys()) == [
        "chronology_liveness:arc_silent:curiosity",
        "chronology_liveness:arc_silent:roam",
        "chronology_liveness:arc_silent:street",
        "chronology_liveness:folded_silent:expectation_result",
        "chronology_liveness:issue_closed:feeling_transition",
        "chronology_liveness:retired_seen:reverie_chain",
    ]
    rep = ll.LadderReport(chronology_liveness=bad)
    assert rep.severity() == "warning" and "Rule 10 live half" in rep.alert_message()
    d = rep.to_dict()["chronology_liveness"]
    assert d["red"] is True and d["live_arcs"] == 1 and d["live_folded"] == 1 and len(d["problems"]) == 6


def test_check_github_issues_open_passes_repo_cwd_and_distinguishes_404_from_errors(monkeypatch, tmp_path):
    cli = _load_cli()
    seen_cwds = []

    def fake_run(cmd, *, cwd=None, **kw):
        seen_cwds.append(cwd)
        num = cmd[3]
        if num == "101":
            return SimpleNamespace(returncode=0, stdout="OPEN\n", stderr="")
        if num == "102":
            return SimpleNamespace(returncode=0, stdout="CLOSED\n", stderr="")
        if num == "103":
            return SimpleNamespace(returncode=1, stdout="", stderr="GraphQL: Could not resolve to an Issue with the number of 103.")
        return SimpleNamespace(returncode=1, stdout="", stderr="error connecting to api.github.com: auth token expired")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    states, errors = cli._check_github_issues_open({101, 102, 103, 104}, repo=str(tmp_path))
    assert seen_cwds == [str(tmp_path)] * 4
    assert states == {101: True, 102: False, 103: False}
    assert len(errors) == 1 and "issue#104" in errors[0] and "auth token expired" in errors[0]


def test_notify_forgets_an_organ_act_card_once_its_actor_is_off_the_list(tmp_path):
    cli = _load_cli()
    state = tmp_path / "s.json"
    state.write_text(json.dumps({"notified_keys": ["organ_acts:never_seen:gone.actor", "rung:x"]}))
    report = ll.LadderReport(organ_acts=ll.evaluate_organ_acts(_LIVE, _ORGANS, date(2026, 12, 24)))
    esc = cli.notify(report, state_file=str(state), base_url="http://none", token=None, client=SimpleNamespace())
    assert esc.sent is None and json.loads(state.read_text())["notified_keys"] == ["rung:x"]


def test_an_unowned_act_sends_one_warning_card_and_not_a_second(tmp_path):
    cli = _load_cli()
    sent = []
    client = SimpleNamespace(attention_request=lambda **kw: sent.append(kw) or SimpleNamespace(ok=True, notification_id="n"))
    report = ll.LadderReport(organ_acts=ll.evaluate_organ_acts([*_LIVE, ("mystery", 3, _SEEN)], _ORGANS, date(2026, 12, 24)))
    for _ in range(2):
        cli.notify(report, state_file=str(tmp_path / "s.json"), base_url="http://none", token=None, client=client)
    assert len(sent) == 1 and sent[0]["severity"] == "warning" and "mystery: 3 act(s)" in sent[0]["message"]


class _ActsCursor(_AbsenceCursor):
    def execute(self, sql, params=None):
        self.executed.append((sql, params))
        if self.fail and "grammar_acts" in sql:
            raise RuntimeError("permission denied for table grammar_acts")

    def fetchone(self):
        return (0, 0, None)


def test_cli_organ_acts_reads_the_repos_list_and_a_failed_read_is_cannot_check(tmp_path):
    cli = _load_cli()
    cur = _ActsCursor(rows=[("mystery", 3, _SEEN)])
    result, errors = cli.read_organ_acts(SimpleNamespace(cursor=lambda: cur), str(REPO), _SEEN)
    assert errors == [] and "organ_acts:unowned:mystery" in result.red_keys()
    assert "organ_acts:never_seen:prime" in result.red_keys()  # from the real organs.yaml
    assert cur.executed[-1][0] == ll.ORGAN_ACTS_SQL

    failing = _ActsCursor(fail=True)
    result, errors = cli.read_organ_acts(SimpleNamespace(cursor=lambda: failing), str(REPO), _SEEN)
    assert result is None and errors[0].startswith("organ_acts: RuntimeError")
    result, errors = cli.read_organ_acts(SimpleNamespace(cursor=lambda: cur), str(tmp_path), _SEEN)
    assert result is None and "FileNotFoundError" in errors[0]


@pytest.mark.parametrize("fail", [False, True])
def test_the_report_runs_the_organ_acts_read(monkeypatch, fail):
    cli = _load_cli()
    conn = SimpleNamespace(cursor=lambda: _ActsCursor(rows=[("mystery", 3, _SEEN)], fail=fail),
                           set_session=lambda **kw: None, close=lambda: None)
    monkeypatch.setitem(sys.modules, "psycopg2", SimpleNamespace(connect=lambda *a, **kw: conn))
    monkeypatch.setattr(cli, "read_freshness", lambda *a: ({}, []))
    monkeypatch.setattr(cli, "read_alarm_pe_absence", lambda *a: (None, []))
    monkeypatch.setattr(cli, "read_chronology_liveness", lambda *a: (None, []))
    monkeypatch.setattr(cli, "read_detection_rates", lambda *a: ([], []))
    report = cli.build_report(SimpleNamespace(skip_db=False, dsn="x", lookback_hours=1, skip_migrations=True, skip_docker=True, repo=str(REPO)))
    if fail:
        assert report.organ_acts is None and any(c.startswith("organ_acts:") for c in report.cannot_check)
    else:
        assert "organ_acts:unowned:mystery" in report.red_keys() and report.cannot_check == []


@pytest.mark.parametrize("fail", [False, True])
def test_the_report_runs_the_chronology_liveness_read(monkeypatch, fail):
    """End-to-end build_report -> read_chronology_liveness: runs real SQL strings through the cursor
    (stubbing only gh network calls) and confirms a DB failure lands in cannot_check, never silent green."""
    cli = _load_cli()

    class _ChronCursor(_AbsenceCursor):
        def execute(self, sql, params=None):
            self.executed.append((sql, params))
            if self.fail and "temporal_self_arc" in sql:
                raise RuntimeError("permission denied for table temporal_self_arc")

        def fetchall(self):
            last_sql = self.executed[-1][0] if self.executed else ""
            if "temporal_self_arc" in last_sql:
                return [("attention", 10, _SEEN)]
            if "temporal_self_event" in last_sql:
                return [("gpu_wait", 10, _SEEN)]
            return []

        def fetchone(self):
            return (0, 0, None)

    cur = _ChronCursor(fail=fail)
    conn = SimpleNamespace(cursor=lambda: cur, set_session=lambda **kw: None, close=lambda: None)
    monkeypatch.setitem(sys.modules, "psycopg2", SimpleNamespace(connect=lambda *a, **kw: conn))
    monkeypatch.setattr(cli, "read_freshness", lambda *a: ({}, []))
    monkeypatch.setattr(cli, "read_alarm_pe_absence", lambda *a: (None, []))
    monkeypatch.setattr(cli, "read_organ_acts", lambda *a: (None, []))
    monkeypatch.setattr(cli, "read_detection_rates", lambda *a: ([], []))
    monkeypatch.setattr(cli, "_check_github_issues_open", lambda nums, repo: ({n: True for n in nums}, []))
    report = cli.build_report(SimpleNamespace(skip_db=False, dsn="x", lookback_hours=1, skip_migrations=True, skip_docker=True, repo=str(REPO)))
    sqls = [s for s, _ in cur.executed]
    assert ll.CHRONOLOGY_ARCS_SQL in sqls
    if fail:
        assert report.chronology_liveness is None
        assert any(c.startswith("chronology_liveness: RuntimeError:") for c in report.cannot_check)
    else:
        assert ll.CHRONOLOGY_EVENTS_SQL in sqls
        assert report.chronology_liveness is not None
        assert "chronology_liveness:arc_silent:curiosity" in report.red_keys()
        assert report.cannot_check == []


# ----------------------------------------------------------------- freshness


def test_missing_row_in_window_is_stale():
    rung = ll.RUNGS[0]
    r = ll.evaluate_rung(rung, None, datetime.now(timezone.utc))
    assert r.status == "stale" and r.red and r.newest is None
    assert "no row" in r.summary()


def test_boundary_is_inclusive_and_naive_timestamps_are_utc():
    rung = ll.Rung("x", "t", "generated_at", timedelta(minutes=10))
    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    assert ll.evaluate_rung(rung, datetime(2026, 1, 1, 11, 50), now).status == "fresh"
    assert ll.evaluate_rung(rung, datetime(2026, 1, 1, 11, 49, 59), now).status == "stale"


def test_freshness_sql_is_always_time_bounded():
    for rung in ll.RUNGS:
        sql = ll.freshness_sql(rung)
        assert f"WHERE {rung.ts_column} > now() - make_interval(secs => %s)" in sql
        assert sql.count("%s") == (2 if rung.lane_column else 1)


def test_rung_names_are_unique():
    names = [r.name for r in ll.RUNGS]
    assert len(names) == len(set(names))


# ---------------------------------------------------------------------- skew

COMMIT = datetime(2026, 9, 20, 21, 56, 46, tzinfo=timezone.utc)
NEW, OLD = "n" * 64, "o" * 64


def _producer(sha=NEW, built=COMMIT + timedelta(minutes=30)):
    return ll.RunningContainer("digester", "orion-field-digester", built, schema_sha256=sha)


_DEFAULT = object()


def _skew(consumer: ll.RunningContainer, producer=_DEFAULT, main_sha=NEW, consumers=None):
    if producer is _DEFAULT:
        producer = _producer()
    containers = [consumer] + ([producer] if producer is not None else [])
    results = ll.evaluate_skew(
        FIELD_STATE,
        schema_commit_time=COMMIT,
        schema_sha256_on_ref=main_sha,
        consumer_services=consumers or [consumer.service_dir],
        containers=containers,
    )
    return {r.container or r.service_dir: r for r in results}


def test_matching_producer_bytes_is_ok_even_with_an_old_image():
    c = ll.RunningContainer("c", "orion-attention-runtime", COMMIT - timedelta(days=12), schema_sha256=NEW)
    assert _skew(c, _producer())["c"].status == "ok"


def test_older_consumer_with_different_bytes_is_red():
    c = ll.RunningContainer("c", "orion-feedback-runtime", COMMIT - timedelta(days=6), schema_sha256=OLD)
    r = _skew(c, _producer())["c"]
    assert r.status == "skew" and r.red


def test_producer_deployed_ahead_of_main_still_catches_old_consumers():
    """Review finding: comparing against main missed this. Producer runs a
    worktree build with new fields main does not have yet; the consumer matches
    main, so it looked fine -- but it cannot read what the producer writes."""
    producer = _producer(sha="w" * 64)
    c = ll.RunningContainer("c", "orion-attention-runtime", COMMIT - timedelta(days=1), schema_sha256=NEW)
    got = _skew(c, producer, main_sha=NEW)
    assert got["c"].red
    assert got["digester"].status == "producer_differs_from_main" and not got["digester"].red


def test_merged_but_undeployed_schema_change_is_not_red():
    """Review finding: comparing against main raised a false alarm here. The
    change is on main but the producer still writes the old shape, so the old
    consumers are fine."""
    producer = _producer(sha=OLD, built=COMMIT - timedelta(days=3))
    c = ll.RunningContainer("c", "orion-attention-runtime", COMMIT - timedelta(days=12), schema_sha256=OLD)
    got = _skew(c, producer, main_sha=NEW)
    assert got["c"].status == "ok"
    assert got["digester"].status == "producer_differs_from_main"
    assert not any(r.red for r in got.values())


def test_newer_consumer_with_different_bytes_is_reported_not_red():
    c = ll.RunningContainer("c", "orion-attention-runtime", COMMIT + timedelta(days=1), schema_sha256=OLD)
    r = _skew(c, _producer())["c"]
    assert r.status == "content_differs" and not r.red


def test_unreadable_bytes_fall_back_to_time():
    old = ll.RunningContainer("c", "orion-attention-runtime", COMMIT - timedelta(days=1))
    assert _skew(old, _producer(sha=None))["c"].red
    # Producer itself older than the change on main -> nothing new is being written.
    assert not _skew(old, _producer(sha=None, built=COMMIT - timedelta(days=2)))["c"].red
    new = ll.RunningContainer("c", "orion-attention-runtime", COMMIT + timedelta(days=1))
    assert not _skew(new, _producer(sha=None))["c"].red


def test_consumer_without_running_container_is_reported_not_red():
    c = ll.RunningContainer("c", "orion-attention-runtime", COMMIT + timedelta(days=1), schema_sha256=NEW)
    got = _skew(c, _producer(), consumers=["orion-attention-runtime", "orion-policy-runtime"])
    assert got["orion-policy-runtime"].status == "not_running" and not got["orion-policy-runtime"].red


def test_non_consumer_containers_are_ignored():
    c = ll.RunningContainer("c", "orion-bus", COMMIT - timedelta(days=30))
    results = ll.evaluate_skew(
        FIELD_STATE, schema_commit_time=COMMIT, schema_sha256_on_ref=None, consumer_services=[], containers=[c]
    )
    assert [r.service_dir for r in results] == ["orion-field-digester"]  # producer row only
    assert results[0].status == "not_running"


@pytest.mark.parametrize(
    "label,expected",
    [
        ("/mnt/scripts/Orion-Sapienform/services/orion-attention-runtime/docker-compose.yml", "orion-attention-runtime"),
        (
            "/mnt/scripts/Orion-Sapienform/.claude/worktrees/fix+x/services/orion-proposal-runtime/docker-compose.yml",
            "orion-proposal-runtime",
        ),
        ("/x/docker-compose.yml", None),
        (None, None),
    ],
)
def test_service_dir_from_compose_label(label, expected):
    assert ll.service_dir_from_compose_files(label) == expected


# ------------------------------------------- field-level replay (real files)
#
# The fixtures are the real bytes of the schema file on either side of the
# commit that broke each pair (``git show <sha>^:path`` / ``<sha>:path``).

SKEW_FIX = REPO / "tests" / "fixtures" / "schema_skew"


def _shapes(name: str, which: str, sha: str, path: str):
    text = (SKEW_FIX / f"{name}.{which}_{sha}.py.txt").read_text(encoding="utf-8")
    return ssd.shapes_from_sources({path: text})


FS_BEFORE = _shapes("field_state", "before", "586faf93b", "orion/schemas/field_state.py")
FS_AFTER = _shapes("field_state", "after", "586faf93b", "orion/schemas/field_state.py")
PF_PATH = "orion/schemas/proposal_frame.py"
PF_BEFORE = _shapes("proposal_frame", "before", "c95c8360c", PF_PATH)
PF_AFTER = _shapes("proposal_frame", "after", "c95c8360c", PF_PATH)


def test_real_09_20_bytes_name_the_exact_rejected_fields():
    """The field-level diff of the real 586faf93b change is the extra_forbidden
    set the readers logged; it is red whatever the image ages say."""
    producer = ll.RunningContainer("digester", "orion-field-digester", COMMIT, schema_sha256=NEW, shapes=FS_AFTER)
    # Reader image deliberately NEWER than the producer: bytes/time alone would
    # call this content_differs; the fields say it cannot read the rows.
    reader = ll.RunningContainer("att", "orion-attention-runtime", COMMIT + timedelta(days=1), schema_sha256=OLD, shapes=FS_BEFORE)
    r = _skew(reader, producer)["att"]
    assert r.red, r
    for f in ("queue_contention_score", "queue_contention_ewma", "queue_contention_driver"):
        assert f in r.detail


def test_real_09_20_bytes_after_redeploy_are_ok():
    producer = ll.RunningContainer("digester", "orion-field-digester", COMMIT, schema_sha256=NEW, shapes=FS_AFTER)
    reader = ll.RunningContainer("att", "orion-attention-runtime", COMMIT - timedelta(days=12), schema_sha256=NEW, shapes=FS_AFTER)
    assert _skew(reader, producer)["att"].status == "ok"


def test_reader_ahead_of_writer_is_not_red():
    """An old writer and a new forbid reader: optional new fields are fine."""
    producer = ll.RunningContainer("digester", "orion-field-digester", COMMIT, schema_sha256=OLD, shapes=FS_BEFORE)
    reader = ll.RunningContainer("att", "orion-attention-runtime", COMMIT - timedelta(days=1), schema_sha256=NEW, shapes=FS_AFTER)
    assert _skew(reader, producer)["att"].status == "ok"


PROPOSAL = ll.StrictSchema(
    PF_PATH,
    PF_PATH,
    "orion-proposal-runtime",
    models=("ProposalCandidateV1", "ProposalFrameV1"),
)
PF_COMMIT = datetime(2026, 8, 21, tzinfo=timezone.utc)


def test_second_real_pair_proposal_frame_skew_is_red():
    """c95c8360c (2026-08-21) added expected_signal/expected_direction to the
    forbid ProposalCandidateV1 nested in ProposalFrameV1. proposal-runtime
    writes substrate_proposal_frames; execution-dispatch-runtime validates the
    rows back. A dispatch runtime left on the old image rejects every frame."""
    writer = ll.RunningContainer("prop", "orion-proposal-runtime", PF_COMMIT, schema_sha256=NEW, shapes=PF_AFTER)
    stale = ll.RunningContainer("disp", "orion-execution-dispatch-runtime", PF_COMMIT - timedelta(days=9), schema_sha256=OLD, shapes=PF_BEFORE)
    fresh = ll.RunningContainer("pol", "orion-policy-runtime", PF_COMMIT, schema_sha256=NEW, shapes=PF_AFTER)
    got = {
        r.container: r
        for r in ll.evaluate_skew(
            PROPOSAL,
            schema_commit_time=PF_COMMIT,
            schema_sha256_on_ref=NEW,
            consumer_services=["orion-execution-dispatch-runtime", "orion-policy-runtime"],
            containers=[writer, stale, fresh],
        )
    }
    assert got["disp"].red
    assert "ProposalCandidateV1" in got["disp"].detail and "expected_signal" in got["disp"].detail
    assert got["pol"].status == "ok"
    assert got["prop"].status == "ok"
    rep = ll.LadderReport(skew=list(got.values()))
    assert rep.red_keys() == [f"skew:{PF_PATH}:disp"]


def test_bytes_differ_but_fields_compatible_is_ok():
    """A comment-only change must not page anyone."""
    commented = ssd.shapes_from_sources({PF_PATH: (SKEW_FIX / "proposal_frame.after_c95c8360c.py.txt").read_text() + "\n# note\n"})
    writer = ll.RunningContainer("prop", "orion-proposal-runtime", PF_COMMIT, schema_sha256=NEW, shapes=commented)
    reader = ll.RunningContainer("disp", "orion-execution-dispatch-runtime", PF_COMMIT - timedelta(days=9), schema_sha256=OLD, shapes=PF_AFTER)
    got = {r.container: r for r in ll.evaluate_skew(
        PROPOSAL, schema_commit_time=None, schema_sha256_on_ref=NEW,
        consumer_services=["orion-execution-dispatch-runtime"], containers=[writer, reader],
    )}
    assert got["disp"].status == "ok"


def test_loose_reader_dropping_fields_is_reported_not_red():
    src_w = "from pydantic import BaseModel\nclass A(BaseModel):\n    x: int\n    y: int = 0\n"
    src_r = "from pydantic import BaseModel\nclass A(BaseModel):\n    x: int\n"
    path = "orion/schemas/a.py"
    sc = ll.StrictSchema(path, path, "w-svc", models=("A",), strict=False)
    w = ll.RunningContainer("w", "w-svc", COMMIT, schema_sha256=NEW, shapes=ssd.shapes_from_sources({path: src_w}))
    r = ll.RunningContainer("r", "r-svc", COMMIT - timedelta(days=3), schema_sha256=OLD, shapes=ssd.shapes_from_sources({path: src_r}))
    got = {x.container: x for x in ll.evaluate_skew(sc, schema_commit_time=None, schema_sha256_on_ref=NEW, consumer_services=["r-svc"], containers=[w, r])}
    assert got["r"].status == "drops_fields" and not got["r"].red and "y" in got["r"].detail


def test_writer_not_running_is_not_red():
    old_reader = ll.RunningContainer("c", "orion-attention-runtime", COMMIT - timedelta(days=30), schema_sha256=OLD)
    got = _skew(old_reader, None)
    assert got["c"].status == "no_writer" and not got["c"].red


def test_a_key_red_against_one_writer_is_not_green():
    """One reader container is compared against every writer of a file."""
    rep = ll.LadderReport(skew=[
        ll.SkewResult("f.py", "r", "rc", "skew", "x", "w1"),
        ll.SkewResult("f.py", "r", "rc", "ok", "x", "w2"),
    ])
    assert rep.red_keys() == ["skew:f.py:rc"]
    assert "skew:f.py:rc" not in rep.green_keys()


def test_pinned_schemas_are_still_discovered(discovery):
    schemas, _ = discovery
    for pin in ll.STRICT_SCHEMAS:
        hits = [s for s in schemas if s.path == pin.path and s.producer_service == pin.producer_service]
        assert hits, f"{pin.path} written by {pin.producer_service} fell out of discovery"
        assert set(pin.models) <= set(hits[0].models)
        readers = {r for r, _ in hits[0].reader_models}
        # The services that broke on 09-20: attention (live), proposal (retired 2026-11-07) and
        # feedback (still broken on 09-25, retired 2026-11-04).
        assert "orion-attention-runtime" in readers
        assert not readers & {"orion-feedback-runtime", "orion-proposal-runtime"}


def test_the_retired_proposal_pair_is_no_longer_discovered(discovery):
    """proposal_frame.py and its writer/readers retired 2026-11-07 (ladder retirement PR 6). The
    replay of its real 2026-08-21 skew (above) stays: it pins the nested-forbid-model mechanism."""
    schemas, _ = discovery
    assert not [s for s in schemas if s.path == PF_PATH]


# ------------------------------------------------------------ CLI / notify


class _FakeClient:
    def __init__(self, ok=True):
        self.ok = ok
        self.calls = []

    def attention_request(self, **kw):
        self.calls.append(kw)
        return type("A", (), {"ok": self.ok})()


def _red_report(keys=("attention",)):
    now = datetime.now(timezone.utc)
    rep = ll.LadderReport()
    rep.rungs = [ll.RungResult(k, "stale", None, None, 900.0) for k in keys]
    return rep


def test_notify_debounces_retries_and_rearms(tmp_path):
    cli = _load_cli()
    state = str(tmp_path / "s" / "state.json")

    failing = _FakeClient(ok=False)
    assert cli.notify(_red_report(), state_file=state, base_url="x", token=None, client=failing).sent is False
    ok = _FakeClient()
    # Undelivered -> retried next tick.
    assert cli.notify(_red_report(), state_file=state, base_url="x", token=None, client=ok).sent is True
    # Delivered and still red -> silent.
    assert cli.notify(_red_report(), state_file=state, base_url="x", token=None, client=ok).sent is None
    # A new rung joins -> one more card.
    assert cli.notify(_red_report(("attention", "proposal")), state_file=state, base_url="x", token=None, client=ok).sent is True
    assert ok.calls[-1]["context"]["new_keys"] == ["rung:proposal"]
    # Verified recovery (the rungs were checked and are fresh), then recurrence -> alerts again.
    green = ll.LadderReport(rungs=[ll.RungResult(k, "fresh", None, 1.0, 900.0) for k in ("attention", "proposal")])
    assert cli.notify(green, state_file=state, base_url="x", token=None, client=ok).sent is None
    assert cli.notify(_red_report(), state_file=state, base_url="x", token=None, client=ok).sent is True
    assert len(ok.calls) == 3


def test_parse_docker_nanosecond_timestamps():
    cli = _load_cli()
    assert cli._parse_ts("2026-09-23T21:27:59.408813151Z") == datetime(2026, 9, 23, 21, 27, 59, 408813, tzinfo=timezone.utc)
    assert cli._parse_ts("0001-01-01T00:00:00Z") is None
    assert cli._parse_ts(None) is None


@pytest.fixture
def discovery(real_schema_discovery):
    return ll.schemas_from_discovery(real_schema_discovery), real_schema_discovery


def test_cli_exit_codes_without_db_or_docker():
    cli = _load_cli()
    assert cli.main(["--skip-db", "--skip-docker"]) == cli.EXIT_OK


def test_schema_commit_hash_matches_file_on_head():
    cli = _load_cli()
    try:
        when, short, sha = cli.schema_commit(str(REPO), "HEAD", FIELD_STATE.path)
    except Exception as exc:  # shallow CI clone without the history
        pytest.skip(f"git history unavailable: {exc}")
    assert when.tzinfo is not None and short
    assert sha == hashlib.sha256((REPO / FIELD_STATE.path).read_bytes()).hexdigest()


def test_flaky_read_does_not_rearm_a_delivered_card(tmp_path):
    """Review finding: a rung that vanished because its query errored counted as
    recovered, so the next good tick re-sent the card."""
    cli = _load_cli()
    state = str(tmp_path / "state.json")
    ok = _FakeClient()
    assert cli.notify(_red_report(), state_file=state, base_url="x", token=None, client=ok).sent is True
    errored = ll.LadderReport(cannot_check=["attention: QueryCanceled"])  # rung absent, not green
    assert cli.notify(errored, state_file=state, base_url="x", token=None, client=ok).sent is None
    assert cli.notify(_red_report(), state_file=state, base_url="x", token=None, client=ok).sent is None
    assert len(ok.calls) == 1


@pytest.mark.parametrize(
    "report,code",
    [
        (ll.LadderReport(), 0),
        (_red_report(), 1),
        (ll.LadderReport(cannot_check=["postgres: down"]), 2),
        (ll.LadderReport(rungs=_red_report().rungs, cannot_check=["docker: down"]), 1),  # red wins
    ],
)
def test_cli_exit_codes(monkeypatch, report, code, capsys):
    cli = _load_cli()
    monkeypatch.setattr(cli, "build_report", lambda args: report)
    assert cli.main([]) == code


class _Cursor:
    def __init__(self, fail_on: str):
        self.fail_on = fail_on
        self._last = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        if params and self.fail_on in params:
            raise RuntimeError("canceling statement due to statement timeout")
        self._last = sql

    def fetchone(self):
        return (datetime.now(timezone.utc),)

    def fetchall(self):
        return [(2,), (3,), (2,)]


class _Conn:
    def __init__(self, fail_on):
        self.fail_on = fail_on

    def cursor(self):
        return _Cursor(self.fail_on)


def test_a_failed_rung_query_is_cannot_check_not_fresh():
    cli = _load_cli()
    newest, errors = cli.read_freshness(_Conn("orion-cortex-exec"), 3600)
    assert "grammar:orion-cortex-exec" not in newest
    assert len(errors) == 1 and errors[0].startswith("grammar:orion-cortex-exec")
    rungs = ll.evaluate_ladder(newest, datetime.now(timezone.utc))
    assert "grammar:orion-cortex-exec" not in {r.rung for r in rungs}
    assert len(rungs) == len(ll.RUNGS) - 1  # every other rung


# ---------------------------------------- escalation must never be silent
# Replays of the 2026-09-26/27 incident: /mnt/telemetry/orion-athena was
# root-owned, so creating substrate-ladder-liveness/ raised PermissionError on
# every run (572/572). 204 RED runs exited 1 with one "escalation failed" log
# line and raised zero Hub cards.


class _RaisingClient:
    def attention_request(self, **kw):
        raise ConnectionError("orion-notify: connection refused")


def _unwritable_state(tmp_path):
    parent = tmp_path / "telemetry" / "orion-athena"
    parent.mkdir(parents=True)
    parent.chmod(0o555)  # root-owned in production; read-only here
    return str(parent / "substrate-ladder-liveness" / "state.json")


def _skip_if_root():
    import os

    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")


def test_unwritable_state_dir_still_cards_the_red(tmp_path):
    _skip_if_root()
    cli = _load_cli()
    state = _unwritable_state(tmp_path)
    ok = _FakeClient()
    esc = cli.notify(_red_report(), state_file=state, base_url="x", token=None, client=ok)
    assert esc.state_error and "PermissionError" in esc.state_error
    assert esc.sent is True and esc.failed
    assert len(ok.calls) == 1
    assert ok.calls[0]["context"]["dedupe_state_error"] == esc.state_error
    assert "repeats every tick" in ok.calls[0]["message"]
    # No memory: the next tick cards again (bounded repetition, not silence).
    cli.notify(_red_report(), state_file=state, base_url="x", token=None, client=ok)
    assert len(ok.calls) == 2


def test_incident_replay_red_with_unwritable_state_exits_escalation_failed(tmp_path, monkeypatch, capsys):
    _skip_if_root()
    cli = _load_cli()
    state = _unwritable_state(tmp_path)
    ok = _FakeClient()
    real_notify = cli.notify
    monkeypatch.setattr(cli, "build_report", lambda args: _red_report())
    monkeypatch.setattr(cli, "notify", lambda report, **kw: real_notify(report, **{**kw, "client": ok}))
    rc = cli.main(["--notify", "--state-file", state])
    assert rc == cli.EXIT_ESCALATION_FAILED == 4
    assert rc not in (cli.EXIT_RED, cli.EXIT_CANNOT_CHECK)
    err = capsys.readouterr()
    assert "ESCALATION FAILED: dedupe state unusable" in err.err
    assert err.out.strip().endswith("RED")
    assert len(ok.calls) == 1, "the fallback card must still be attempted"


def test_green_with_unwritable_state_is_not_exit_zero(tmp_path, monkeypatch, capsys):
    """368 of the 572 incident runs were GREEN and exited 0: the broken path was invisible."""
    _skip_if_root()
    cli = _load_cli()
    state = _unwritable_state(tmp_path)
    ok = _FakeClient()
    real_notify = cli.notify
    monkeypatch.setattr(cli, "build_report", lambda args: ll.LadderReport())
    monkeypatch.setattr(cli, "notify", lambda report, **kw: real_notify(report, **{**kw, "client": ok}))
    assert cli.main(["--notify", "--state-file", state]) == cli.EXIT_ESCALATION_FAILED
    assert ok.calls == []  # nothing red: no card, but a non-zero exit and a loud line
    assert "ESCALATION FAILED" in capsys.readouterr().err


def test_state_save_failure_after_send_does_not_double_card(tmp_path, monkeypatch):
    cli = _load_cli()
    state = str(tmp_path / "state.json")

    def boom(path, st):
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(cli, "_save_state", boom)
    ok = _FakeClient()
    esc = cli.notify(_red_report(), state_file=state, base_url="x", token=None, client=ok)
    assert esc.sent is True and esc.state_error and esc.failed
    assert len(ok.calls) == 1


@pytest.mark.parametrize("client", [_FakeClient(ok=False), _RaisingClient()])
def test_notify_down_exits_escalation_failed(tmp_path, monkeypatch, capsys, client):
    cli = _load_cli()
    state = str(tmp_path / "state.json")
    real_notify = cli.notify
    monkeypatch.setattr(cli, "build_report", lambda args: _red_report())
    monkeypatch.setattr(cli, "notify", lambda report, **kw: real_notify(report, **{**kw, "client": client}))
    assert cli.main(["--notify", "--state-file", state]) == cli.EXIT_ESCALATION_FAILED
    err = capsys.readouterr().err
    assert "ESCALATION FAILED: RED and orion-notify did not accept" in err
    # Undelivered key is not recorded, so the next tick retries.
    assert json.loads(Path(state).read_text())["notified_keys"] == []


def test_red_already_carded_is_plain_red_not_escalation_failure(tmp_path, monkeypatch):
    cli = _load_cli()
    state = str(tmp_path / "state.json")
    ok = _FakeClient()
    real_notify = cli.notify
    monkeypatch.setattr(cli, "build_report", lambda args: _red_report())
    monkeypatch.setattr(cli, "notify", lambda report, **kw: real_notify(report, **{**kw, "client": ok}))
    assert cli.main(["--notify", "--state-file", state]) == cli.EXIT_RED
    assert cli.main(["--notify", "--state-file", state]) == cli.EXIT_RED
    assert len(ok.calls) == 1


def test_test_escalation_sends_exactly_one_labelled_card(monkeypatch, capsys):
    cli = _load_cli()
    ok = _FakeClient()
    real = cli.send_test_card
    monkeypatch.setattr(cli, "send_test_card", lambda **kw: real(**{**kw, "client": ok}))
    monkeypatch.setattr(cli, "build_report", lambda args: pytest.fail("no checks run"))
    assert cli.main(["--test-escalation"]) == cli.EXIT_OK
    assert len(ok.calls) == 1
    assert ok.calls[0]["message"].startswith("TEST: substrate ladder watch escalation check")
    assert ok.calls[0]["context"]["test"] is True
    bad = _FakeClient(ok=False)
    monkeypatch.setattr(cli, "send_test_card", lambda **kw: real(**{**kw, "client": bad}))
    assert cli.main(["--test-escalation"]) == cli.EXIT_ESCALATION_FAILED


@pytest.mark.parametrize("bad", ['{"notified_keys": 5}', '{"notified_keys": [1, 2]}', '[1]', 'not json'])
def test_malformed_state_still_cards_the_red_and_is_rewritten(tmp_path, bad):
    """Review finding: {"notified_keys": 5} raised TypeError before any send, every tick."""
    cli = _load_cli()
    state = tmp_path / "state.json"
    state.write_text(bad)
    ok = _FakeClient()
    esc = cli.notify(_red_report(), state_file=str(state), base_url="x", token=None, client=ok)
    assert esc.sent is True and len(ok.calls) == 1
    assert json.loads(state.read_text())["notified_keys"] == ["rung:attention"]


def test_non_contention_flock_error_cards_instead_of_skipping(tmp_path, monkeypatch):
    import errno as _errno

    cli = _load_cli()

    def nolck(*a, **k):
        raise OSError(_errno.ENOLCK, "No locks available")

    monkeypatch.setattr(cli.fcntl, "flock", nolck)
    ok = _FakeClient()
    esc = cli.notify(_red_report(), state_file=str(tmp_path / "s.json"), base_url="x", token=None, client=ok)
    assert not esc.skipped_locked and esc.failed and esc.sent is True
    assert len(ok.calls) == 1


def test_contention_is_a_quiet_skip(tmp_path, monkeypatch):
    import errno as _errno

    cli = _load_cli()

    def busy(*a, **k):
        raise BlockingIOError(_errno.EWOULDBLOCK, "busy")

    monkeypatch.setattr(cli.fcntl, "flock", busy)
    ok = _FakeClient()
    esc = cli.notify(_red_report(), state_file=str(tmp_path / "s.json"), base_url="x", token=None, client=ok)
    assert esc.skipped_locked and not esc.failed and ok.calls == []


def test_a_crash_inside_the_dedupe_path_still_cards_the_red(monkeypatch, capsys):
    cli = _load_cli()
    ok = _FakeClient()
    monkeypatch.setattr(cli, "build_report", lambda args: _red_report())

    def crash(*a, **k):
        raise ValueError("bug")

    monkeypatch.setattr(cli, "notify", crash)
    real_stateless = cli._notify_stateless
    monkeypatch.setattr(cli, "_notify_stateless", lambda r, e, **kw: real_stateless(r, e, **{**kw, "client": ok}))
    assert cli.main(["--notify"]) == cli.EXIT_ESCALATION_FAILED
    assert len(ok.calls) == 1
    assert "dedupe state unusable (unexpected ValueError: bug)" in capsys.readouterr().err


# ------------------------------------------------- merged SQL migration section
# Incidents: PR #2424 (hardware_watch_incident table never created, orion-hardware-watch
# crash-looped 13x) and PR #2400 (a column never added, attention silently degraded). The parser
# and replay are covered in tests/test_sql_migration_drift_gate.py; these pin the WIRING: a
# missing object becomes a debounced Hub card naming the file and the apply command.

from orion import sql_migration_drift as drift  # noqa: E402

_HW = "manual_migration_hardware_watch_v1.sql"


def _migration_report(hw_present: bool) -> drift.DriftReport:
    now = datetime.now(timezone.utc)
    f = drift.MigrationFile(_HW, "create table if not exists hardware_watch_incident (id text);",
                            now - timedelta(days=2), now - timedelta(days=1))
    tables = {"hardware_watch_incident"} if hw_present else set()
    return drift.evaluate([f], drift.LiveState(tables, set(), {}, set()), now=now)


def test_missing_migration_object_makes_the_ladder_red_with_a_card_naming_the_file(tmp_path):
    cli = _load_cli()
    rep = ll.LadderReport(migrations=_migration_report(hw_present=False))
    assert rep.red
    assert rep.red_keys() == [f"migration:{_HW}"]
    assert rep.severity() == "critical"
    ok = _FakeClient()
    state = str(tmp_path / "state.json")
    assert cli.notify(rep, state_file=state, base_url="x", token=None, client=ok).sent is True
    msg = ok.calls[0]["message"]
    assert _HW in msg and "hardware_watch_incident" in msg
    assert f"psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/{_HW}" in msg
    # Debounced while still missing; re-arms after a verified apply.
    assert cli.notify(rep, state_file=state, base_url="x", token=None, client=ok).sent is None
    applied = ll.LadderReport(migrations=_migration_report(hw_present=True))
    assert not applied.red and f"migration:{_HW}" in applied.green_keys()
    assert cli.notify(applied, state_file=state, base_url="x", token=None, client=ok).sent is None
    assert cli.notify(rep, state_file=state, base_url="x", token=None, client=ok).sent is True


def test_migration_section_that_could_not_run_is_cannot_check_not_green(monkeypatch):
    cli = _load_cli()

    def boom(*a, **k):
        raise RuntimeError("git log failed")

    monkeypatch.setattr(cli.drift, "check_repo", boom)
    rep = ll.LadderReport()
    args = type("A", (), {"repo": str(REPO), "migration_days": 30})()
    cli.check_migrations(None, args, rep)
    assert rep.migrations is None
    assert rep.cannot_check == ["migrations: RuntimeError: git log failed"]
    assert not any(k.startswith("migration:") for k in rep.green_keys())


def test_migration_section_is_in_json_and_human_output(capsys):
    cli = _load_cli()
    rep = ll.LadderReport(migrations=_migration_report(hw_present=False))
    d = rep.to_dict()
    assert d["red"] and d["migrations"][0]["file"] == _HW and d["migrations"][0]["apply"]
    cli.print_human(rep)
    out = capsys.readouterr().out
    assert f"RED migration {_HW}" in out and "apply:" in out
    assert out.strip().endswith("RED")


def test_the_watch_keeps_a_carded_migration_red_past_the_window(tmp_path, monkeypatch):
    """Review finding 1: the delivered-card list is passed as sticky keys, so a carded file
    stays red until applied instead of ageing out with its debounce key stuck."""
    cli = _load_cli()
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"notified_keys": [f"migration:{_HW}", "rung:attention"]}))
    seen = {}

    def fake_check_repo(conn, repo, **kw):
        seen.update(kw)
        return _migration_report(hw_present=True)

    monkeypatch.setattr(cli.drift, "check_repo", fake_check_repo)
    args = type("A", (), {"repo": str(REPO), "migration_days": 30, "state_file": str(state)})()
    cli.check_migrations(None, args, ll.LadderReport())
    assert seen["sticky_keys"] == [f"migration:{_HW}"]
    assert cli._delivered_migration_keys(str(tmp_path / "absent.json")) == []


# --- Camera input rungs (2026-10-21) ----------------------------------------
# Timestamps from live substrate_perception_embedding_baseline: the newest cam0
# embedding before the 2026-10-18 outage and the first one after it. Receipts
# kept arriving through all 49 h (the tick writes a placeholder), so only an
# input rung can see it.
_CAM0_LAST_BEFORE_GAP = datetime(2026, 10, 18, 4, 6, 45, 132976, tzinfo=timezone.utc)
_CAM0_FIRST_AFTER_GAP = datetime(2026, 10, 20, 5, 51, 28, 892306, tzinfo=timezone.utc)


def _camera_rung(stream: str) -> "ll.Rung":
    (rung,) = [r for r in ll.RUNGS if r.name == f"camera_input:{stream}"]
    return rung


def test_camera_input_rungs_cover_the_24_7_cameras_only() -> None:
    assert set(ll.CAMERA_INPUT_STREAMS_EXPECTED_ONLINE) == {"cam0", "walkway"}
    for stream in ll.CAMERA_INPUT_STREAMS_EXPECTED_ONLINE:
        rung = _camera_rung(stream)
        assert (rung.table, rung.ts_column, rung.lane_column, rung.lane_value) == (
            "substrate_perception_embedding_baseline", "generated_at", "stream_id", stream,
        )
        assert rung.max_age == timedelta(minutes=15)
    assert not [r for r in ll.RUNGS if r.lane_value in ("doorbell", "carbon-webcam")]


def test_camera_input_rung_fires_within_one_cron_tick_of_the_2026_10_18_outage() -> None:
    rung = _camera_rung("cam0")
    # Cron runs every 10 min: the first run past 15 min of silence is red.
    first_red = None
    t = _CAM0_LAST_BEFORE_GAP
    while t < _CAM0_FIRST_AFTER_GAP:
        if ll.evaluate_rung(rung, _CAM0_LAST_BEFORE_GAP, t).red:
            first_red = t
            break
        t += timedelta(minutes=10)
    assert first_red is not None
    assert first_red - _CAM0_LAST_BEFORE_GAP <= timedelta(minutes=25)
    # Healthy cadence (a frame ~5 s ago) is green; recovery clears it.
    assert not ll.evaluate_rung(rung, _CAM0_FIRST_AFTER_GAP, _CAM0_FIRST_AFTER_GAP + timedelta(seconds=5)).red
    # The 3-day lookback returning no row at all is red, never "fine".
    assert ll.evaluate_rung(rung, None, _CAM0_FIRST_AFTER_GAP).red


# ---------------------------------------------------------------- sight unread


@pytest.mark.parametrize("asked, unread, windows, served, red, green", [
    (40, 40, 1700, 0, True, False),    # cortex down: every window asks and none is read
    (0, 0, 1700, 0, True, False),      # orch down with three cameras: bus_tract keeps none of the late asks
    (10, 5, 1700, 5, True, False),
    (40, 19, 1700, 21, False, False),  # about 2026-12-25's worst two hours: bad, not an outage, and no all-clear either
    (40, 4, 1700, 36, False, True),
    (9, 9, 1700, 3, False, False),     # too few to say
    (0, 0, 1700, 50, False, False),    # before the council's rebuild: reads are served, asks go another way
    (0, 0, 0, 0, False, False),        # dark cameras: the camera rungs say so
])
def test_sight_unread_is_red_on_an_outage_and_silent_on_too_few_asks(asked, unread, windows, served, red, green):
    rep = ll.LadderReport(sight_unread=ll.SightUnreadResult(asked, unread, _SEEN if unread else None, windows, served))
    assert rep.red is red and rep.red_keys() == (["sight_unread"] if red else [])
    assert rep.green_keys() == (["sight_unread"] if green else [])
    if red:
        assert rep.severity() == "critical" and f"{served} scene reads served for {windows} camera windows" in rep.alert_message()
        assert rep.to_dict()["sight_unread"]["served"] == served


def test_cli_sight_unread_reads_the_councils_asks_and_a_failure_is_cannot_check():
    cli = _load_cli()

    class Cur(_AbsenceCursor):
        def execute(self, sql, params=None):
            self.executed.append((sql, params))
            if self.fail and "bus_tract" in sql:
                raise RuntimeError("permission denied for table bus_tract")

        def fetchone(self):
            return (12, 12, _SEEN, 1700, 0)

    result, errors = cli.read_sight_unread(SimpleNamespace(cursor=lambda: Cur()))
    assert errors == [] and result.red and result.asked == 12
    result, errors = cli.read_sight_unread(SimpleNamespace(cursor=lambda: Cur(fail=True)))
    assert result is None and errors[0].startswith("sight_unread: RuntimeError")


@pytest.mark.parametrize("unread", [0, 12])
def test_the_report_runs_the_sight_unread_read(monkeypatch, unread):
    cli = _load_cli()

    class Cur(_ActsCursor):
        def fetchone(self):
            return (12, unread, _SEEN, 1700, 12 - unread) if self.executed[-1][0] == ll.SIGHT_UNREAD_SQL else (0, 0, None)

    conn = SimpleNamespace(cursor=lambda: Cur(), set_session=lambda **kw: None, close=lambda: None)
    monkeypatch.setitem(sys.modules, "psycopg2", SimpleNamespace(connect=lambda *a, **kw: conn))
    for name, value in (("read_freshness", ({}, [])), ("read_alarm_pe_absence", (None, [])), ("read_organ_acts", (None, [])),
                        ("read_chronology_liveness", (None, [])), ("read_detection_rates", ([], []))):
        monkeypatch.setattr(cli, name, lambda *a, value=value: value)
    report = cli.build_report(SimpleNamespace(skip_db=False, dsn="x", lookback_hours=1, skip_migrations=True, skip_docker=True, repo=str(REPO)))
    assert report.red_keys() == (["sight_unread"] if unread else []) and report.cannot_check == []


# -------------------------------------------------------------- camera visits


def test_a_visit_with_no_row_behind_it_is_a_warning_and_no_visits_prove_nothing():
    lost = ll.VisitWriterResult("rooms", 9, 2, _SEEN)
    rep = ll.LadderReport(visit_writers=[lost, ll.VisitWriterResult("beliefs", 0, 0)])
    assert rep.red and rep.red_keys() == ["visit_writer:rooms"] and rep.green_keys() == []
    assert rep.severity() == "warning" and "2 of 9 arrivals have no session" in rep.alert_message()
    assert rep.to_dict()["visit_writers"][0]["newest_missing"] == _SEEN.isoformat()
    assert "2 of 9 saved person pictures were not searched" in ll.VisitWriterResult("looks", 9, 2, _SEEN).summary()
    ok = ll.LadderReport(visit_writers=[ll.VisitWriterResult("rooms", 9, 0)])
    assert not ok.red and ok.green_keys() == ["visit_writer:rooms"]


def test_cli_one_failed_visit_read_is_cannot_check_and_hides_nothing():
    cli = _load_cli()

    class Cur(_AbsenceCursor):
        def execute(self, sql, params=None):
            if "vision_visit_belief" in sql:
                raise RuntimeError('relation "vision_visit_belief" does not exist')

        def fetchone(self):
            return (3, 0, None)

    results, errors = cli.read_visit_writers(SimpleNamespace(cursor=lambda: Cur()))
    assert [r.key for r in results] == ["visit_writer:rooms", "visit_writer:looks"] and results[0].green
    assert len(errors) == 1 and errors[0].startswith("visit_writer:beliefs: RuntimeError")


@pytest.mark.parametrize("owed", [False, True])
def test_cli_an_empty_belief_table_is_cannot_check_at_first_and_red_when_rows_are_owed(owed):
    """Between the migration and the first pass of the new writer every visit lacks its row. When rows are owed: test_vision_belief.py."""
    cli = _load_cli()

    class Cur(_AbsenceCursor):
        def execute(self, sql, params=None):
            self.sql = sql

        def fetchone(self):
            return (owed,) if self.sql == ll.BELIEFS_OWED_SQL else (3, 3, _SEEN) if "vision_visit_belief" in self.sql else (3, 0, None)

    results, errors = cli.read_visit_writers(SimpleNamespace(cursor=lambda: Cur()))
    rep = ll.LadderReport(visit_writers=results, cannot_check=errors)
    assert rep.red_keys() == (["visit_writer:beliefs"] if owed else [])
    assert "visit_writer:beliefs" not in rep.green_keys() and len(errors) == (0 if owed else 1)
    assert owed or ll.BELIEFS_NEVER in errors[0]
