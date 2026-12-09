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
EVENTS = ("event_id,kind,from_value,to_value,observed_at,stored_at\n"
          "pbs-abc,session_opened,,4f2a,2026-12-09 01:27:10+00,2026-12-09 01:27:12+00\n")


def test_body_car_prints_drives_and_body_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    runner = FakeRunner([("FROM embodied_action", ACTIONS), ("FROM embodied_body_event", EVENTS)])
    text = dig.cmd_body_car([], dig.Out("t"), runner=runner)
    assert "attended-2  failed (no_ack_from_uno)  witness: witnessed, motion_observed=false" in text
    assert "operator claimed: hermes (not verified, issue #4511)" in text
    # NULL motion is printed as null, never false; an unwitnessed drive says so.
    assert "attended-1  completed (applied_output_ttl_elapsed)  witness: none, motion_observed=null" in text
    assert "operator not stated" in text
    assert "2026-12-09 01:27:10+00  session_opened  - -> 4f2a  (pbs-abc)" in text
    assert "LIMIT 20" in runner.sql[0] and "LIMIT 20" in runner.sql[1]
    files = list((tmp_path / "dig" / "t").glob("body-car-*.json"))
    assert files and json.loads(files[0].read_text())["embodied_body_event"][0]["kind"] == "session_opened"


def test_body_car_reads_only_and_takes_a_row_count(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    runner = FakeRunner([])
    text = dig.cmd_body_car(["5"], dig.Out("t"), runner=runner)
    assert "none stored" in text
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
    assert len(runner.sql) == 2


def test_help_lists_body_car():
    assert "body car [<n>]" in dig.HELP
