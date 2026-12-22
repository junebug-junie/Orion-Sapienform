"""`dig body car`: recent embodied_action / embodied_body_event rows, read-only through the psql port (issue #4789)."""
from __future__ import annotations

import json

import pytest

import orion.dig.__main__ as dig
from orion.dig import body_car


class FakeRunner:
    role = "orion_readonly"

    def __init__(self, answers, code=0):
        self.answers, self.code, self.sql = answers, code, []

    def run(self, sql, flags):
        self.sql.append(sql)
        if self.code:
            return "ERROR:  relation \"embodied_action\" does not exist\n", self.code
        for needle, csv in self.answers:
            if needle in sql:
                return csv, 0
        return "", 0


ACTIONS = ("action_id,status,reason,witness_reason,motion_observed,source,who,ended_at,stored_at\n"
           "attended-2,failed,no_ack_from_uno,witnessed,f,attended_operator,hermes,2026-12-09 01:30:00+00,"
           "2026-12-09 01:30:02+00\n"
           "attended-1,completed,applied_output_ttl_elapsed,,,attended_operator,,2026-12-09 01:28:00+00,"
           "2026-12-09 01:28:02+00\n")
EVENTS = ("event_id,kind,from_value,to_value,observed_at,stored_at,detail\n"
          "pbs-abc,session_opened,,4f2a,2026-12-09 01:27:10+00,2026-12-09 01:27:12+00,"
          '"{""fw"": ""v2.0"", ""session_open_fault"": 0}"\n')
FELT = ("event_id,source_kind,ingested_at,label,verdict,revisions,replaced_label\n"
        "embodied_action:attended-2,embodied_action,2026-12-09 01:31:00+00,"
        "drive 0.2 s at 40/40 — failed (no_ack_from_uno) witness saw no motion,failed,1,"
        "drive 0.2 s at 40/40 — failed (no_ack_from_uno) motion not observed\n")


def test_body_car_prints_drives_and_body_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    runner = FakeRunner([("FROM embodied_action", ACTIONS), ("FROM embodied_body_event", EVENTS),
                         ("FROM temporal_self_event", FELT)])
    text = dig.cmd_body_car([], dig.Out("t"), runner=runner)
    # The detail column (PR #4797 review, question 6): fw, fw_drift, down_s are readable here.
    assert 'detail: {"fw": "v2.0", "session_open_fault": 0}' in text
    # The felt side (question 8): what Orion was shown, and the words a revision replaced.
    assert "embodied_action:attended-2  drive 0.2 s at 40/40 — failed (no_ack_from_uno) witness saw no motion" in text
    assert "[revised 1x; last replaced: drive 0.2 s at 40/40 — failed (no_ack_from_uno) motion not observed]" in text
    assert "attended-2  failed (no_ack_from_uno)  witness: witnessed, motion_observed=false" in text
    assert "operator claimed: hermes (not verified, issue #4511)" in text
    # NULL motion is printed as null, never false; an unwitnessed drive says so.
    assert "attended-1  completed (applied_output_ttl_elapsed)  witness: none, motion_observed=null" in text
    assert "operator not stated" in text
    assert "2026-12-09 01:27:10+00  session_opened  - -> 4f2a  (pbs-abc)" in text
    assert all("LIMIT 20" in q for q in runner.sql) and len(runner.sql) == 3
    files = list((tmp_path / "dig" / "t").glob("body-car-*.json"))
    assert files and json.loads(files[0].read_text())["embodied_body_event"][0]["kind"] == "session_opened"


def test_body_car_reads_only_and_takes_a_row_count(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    runner = FakeRunner([])
    text = dig.cmd_body_car(["5"], dig.Out("t"), runner=runner)
    assert "none stored" in text and "none felt" in text
    assert all("LIMIT 5" in s for s in runner.sql)
    assert all(s.lstrip().upper().startswith("SELECT") for s in runner.sql)


@pytest.mark.parametrize("args", [["0"], ["201"], ["x"], ["1", "2"]])
def test_body_car_refuses_a_bad_count(args):
    with pytest.raises(body_car.BodyCarError):
        body_car.parse_n(args)


def test_body_car_names_the_migration_when_a_table_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    with pytest.raises(dig.DigError, match="manual_migration_embodied_body_v1.sql"):
        dig.cmd_body_car([], dig.Out("t"), runner=FakeRunner([], code=1))


def test_main_routes_body_car_and_leaves_body_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    runner = FakeRunner([("FROM embodied_body_event", EVENTS)])
    monkeypatch.setattr("orion.evals.model_replay.sandbox.ReadOnlyPsql", lambda **kw: runner)
    assert dig.main(["body", "car"]) == 0
    assert dig.main(["body", "car", "nope"]) == 1
    assert len(runner.sql) == 3


def test_help_lists_body_car():
    assert "body car [<n>]" in dig.HELP


# ------------------------------------------------------------------ Phase 6: whose drive, why, session end
P6_ACTIONS = (
    "action_id,status,reason,witness_reason,motion_observed,source,who,ended_at,stored_at,"
    "why,orion_session_id,demo_kind,human_label,trace_truncated,trace_samples\n"
    "orion-m1,completed,applied_output_ttl_elapsed,uncalibrated,,orion,orion,2026-12-10 01:30:00+00,"
    "2026-12-10 01:30:02+00,I want to see what is behind the lamp,session:juniper:abc,,,,\n"
    "orion-m0,rejected,admission:too_soon,,,orion,orion,2026-12-10 01:29:00+00,2026-12-10 01:29:01+00,"
    "too eager,session:juniper:abc,,,,\n"
    "rc-session:juniper:abc-1,completed,rc_demonstration,late_pair,,rc,juniper,2026-12-10 01:28:00+00,"
    "2026-12-10 01:28:02+00,,session:juniper:abc,drive,not_moved,t,300\n")
P6_EVENTS = ("event_id,kind,from_value,to_value,observed_at,stored_at,detail\n"
             "pbs-end1,session_ended,,trouble:failed,2026-12-10 01:31:10+00,2026-12-10 01:31:12+00,"
             '"{""who"": ""juniper"", ""lease_id"": ""session:juniper:abc"", ""moves_max"": 10, ""moves_used"": 1}"\n')


def test_body_car_shows_whose_drive_it_was_its_why_and_the_session_end(tmp_path, monkeypatch):
    """Phase 6: an Orion move, an admission refusal (never felt, still readable here), an RC demonstration and the
    session_ended row are all printed with the fields that tell them apart."""
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    runner = FakeRunner([("FROM embodied_action", P6_ACTIONS), ("FROM embodied_body_event", P6_EVENTS)])
    text = dig.cmd_body_car([], dig.Out("t"), runner=runner)
    assert ("orion-m1  completed (applied_output_ttl_elapsed)  witness: uncalibrated, motion_observed=null"
            "  who: Orion's own move  session: session:juniper:abc  why: I want to see what is behind the lamp") in text
    assert "orion-m0  rejected (admission:too_soon)" in text and "why: too eager" in text
    assert ("who: RC demonstration; operator claimed: juniper (not verified, issue #4511)"
            "  demo: drive, 300 samples, truncated  label: not_moved  session: session:juniper:abc") in text
    assert "2026-12-10 01:31:10+00  session_ended  - -> trouble:failed  (pbs-end1)" in text
    assert '"moves_used": 1' in text and '"lease_id": "session:juniper:abc"' in text
    actions_sql = next(s for s in runner.sql if "FROM embodied_action" in s)
    for col in ("why", "orion_session_id", "demo_kind", "human_label", "trace_truncated", "trace_samples"):
        assert col in actions_sql, col
    assert "applied_trace)" in actions_sql and "applied_trace," not in actions_sql, "the trace's length, never the trace"


def test_body_car_names_the_v2_migration_when_a_phase6_column_is_missing():
    def rows(sql):
        raise RuntimeError('ERROR:  column "why" does not exist')

    with pytest.raises(body_car.BodyCarError, match="manual_migration_embodied_body_v2.sql"):
        body_car.read(5, rows)


def test_body_car_says_out_loud_whether_orion_ever_asked_for_a_move(tmp_path, monkeypatch):
    """Orion's review of PR #4941 (questions 2 and 10): a built ask path that nothing calls must not read as a
    working one. The count is over the whole table, not the rows shown."""
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    none_yet = ("action_id,status,source,orion_asks_ever,orion_moves_ever\n"
                "attended-1,completed,attended_operator,0,0\n")
    runner = FakeRunner([("FROM embodied_action", none_yet)])
    text = dig.cmd_body_car([], dig.Out("t"), runner=runner)
    assert "Orion-asked moves ever stored: 0. Orion has never asked this car to move" in text
    assert "OVER () AS orion_asks_ever" in runner.sql[0], "counted over the whole table, before LIMIT"

    some = ("action_id,status,source,orion_asks_ever,orion_moves_ever\n"
            "orion-1,completed,orion,3,2\n")
    text = dig.cmd_body_car([], dig.Out("t2"), runner=FakeRunner([("FROM embodied_action", some)]))
    assert "Orion-asked moves ever stored: 3 asked, 2 admitted" in text

    empty = dig.cmd_body_car([], dig.Out("t3"), runner=FakeRunner([]))
    assert "Orion-asked moves ever stored: 0." in empty
