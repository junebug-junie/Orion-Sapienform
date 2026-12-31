"""scripts/check_body_roam_ready.py: ready only when every part is there, and no answer is never ready."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_body_roam_ready as ready  # noqa: E402
import orion_sql_read  # noqa: E402

from orion.postgres.role_sql import grants_for  # noqa: E402


def _facts(**over) -> str:
    base = {"tables": dict.fromkeys(ready.TABLES, True), "role": True, "missing": [],
            "orion": dict.fromkeys(ready.TABLES, True)}
    return json.dumps({**base, **over})


def test_the_needed_grants_are_the_registrys():
    reg = yaml.safe_load((ROOT / "config/integration/postgres_table_writers.yaml").read_text())
    for role, tables in ready.NEEDS.items():
        grants = grants_for(reg, role.replace("_", "-"))
        got = {t: grants[f"public.{t}"] for t in ready.TABLES if f"public.{t}" in grants}
        assert got == {t: set(p) for t, p in tables.items()}, role


def test_the_query_passes_the_read_only_door():
    assert orion_sql_read.check(ready.facts_sql()) == ready.facts_sql()


def test_everything_there_is_ready():
    lines = ready.database(lambda _cmd: _facts())
    lines += ready.bus("redis://x", lambda _cmd: "\n".join(f"{c}\n2" for c in ready.LISTENERS))
    lines += ready.planner(lambda _u: {"planner_enabled": True, "place_store": "up"})
    assert len(lines) == 10 and ready.verdict(lines) == 0


@pytest.mark.parametrize("over,word", [
    ({"tables": {"body_place": False}}, "body_place"), ({"role": False}, "role file"),
    ({"missing": ["orion_hub SELECT body_roam_decision"]}, "orion_hub"), ({"orion": {"body_place": False}}, "read grant"),
])
def test_one_missing_part_is_named_and_not_ready(over, word, capsys):
    assert ready.verdict(ready.database(lambda _cmd: _facts(**over))) == 1
    assert any(line.startswith("MISSING") and word in line for line in capsys.readouterr().out.splitlines())


def test_the_car_may_send_its_sensors_only_when_every_reader_is_new(capsys):
    def world(column=True, orion=True, old=()):
        def run(cmd):
            if cmd[:2] == ["docker", "exec"] and cmd[2] in ready.SENSOR_READERS:
                return f"{cmd[2] not in old}\n"
            assert "sense_trace" in " ".join(cmd)
            return json.dumps({"column": column, "orion": orion})
        return run

    assert ready.verdict(ready.sensors(world()), "x") == 0
    for bad in ({"column": False, "orion": False}, {"orion": False}, *({"old": (n,)} for n in ready.SENSOR_READERS)):
        assert ready.verdict(ready.sensors(world(**bad)), "x") == 1, bad

    def down(_cmd):
        raise RuntimeError("no answer")

    assert ready.verdict(ready.sensors(down), "x") == 2


def test_the_planner_starts_only_after_every_reader_of_the_map():
    def world(old=(), down=()):
        def run(cmd):
            if cmd[2] in down:
                raise RuntimeError("no such container")
            return f"{cmd[2] not in old}\n"
        return run

    assert ready.verdict(ready.map_readers(world())) == 0
    for name in ready.MAP_READERS:
        assert [ok for ok, text in ready.map_readers(world(old=(name,))) if name in text] == [False]
        assert ready.verdict(ready.map_readers(world(down=(name,)))) == 2


def test_the_picture_key_must_be_the_same_in_both_and_is_never_printed():
    def world(roam, store):
        def run(cmd):
            got = roam if cmd[2] == "orion-athena-body-roam" else store
            if got is None:
                raise RuntimeError("exec refused")
            return f"{got}\n"
        return run

    assert ready.picture_key(world("aa11", "aa11"))[0] is True
    for roam, store in (("aa11", "bb22"), ("empty", "bb22"), ("aa11", "empty"), ("empty", "empty")):
        ok, said = ready.picture_key(world(roam, store))
        assert ok is False and "aa11" not in said and "bb22" not in said
    assert ready.picture_key(world("aa11", None))[0] is None


def _stop(**over) -> str:
    return json.dumps([{"asked_at": "2026-12-27T04:34:53+00:00", "taken_at": "2026-12-27T04:34:53+00:00",
                        "state": "answered", "taken": True, "ms": 116, "days": 0.1, **over}])


def test_a_stop_the_car_never_took_is_not_ready():
    assert ready.stop(lambda _cmd: "[]")[0] is False
    ok, text = ready.stop(lambda _cmd: _stop())
    assert ok is True and "116 ms" in text
    # The newest press counts, not the newest good one: an unanswered STOP must not hide behind an older answer.
    ok, text = ready.stop(lambda _cmd: _stop(taken=False, taken_at=None, ms=None, state="no_answer"))
    assert ok is False and "no_answer" in text
    ok, text = ready.stop(lambda _cmd: _stop(ms=4200, state="no_answer"))  # a yes after the wait: taken, but late
    assert ok is False and "late, 4200 ms" in text
    ok, text = ready.stop(lambda _cmd: _stop(days=ready.STOP_MAX_AGE_DAYS + 1))
    assert ok is False and "8 days ago" in text
    seen = []
    ready.stop(lambda cmd: seen.append(cmd) or "[]")  # sql_argv refuses a query that is not one plain read
    assert "WHERE route = 'operator' AND op = 'stop' ORDER BY asked_at DESC LIMIT 1" in " ".join(seen[0])

    def down(_cmd):
        raise RuntimeError("no database")

    assert ready.stop(down)[0] is None


def test_no_answer_is_not_ready_and_the_bus_url_is_not_printed(capsys):
    def boom(_cmd):
        raise RuntimeError("redis://user:secret@host refused")

    assert ready.verdict(ready.bus("redis://user:secret@host", boom)) == 2
    assert "secret" not in capsys.readouterr().out
    assert ready.verdict(ready.bus("")) == 2
    down = ready.planner(lambda _u: {"planner_enabled": True, "place_store": "down: no database URL"})
    assert ready.verdict(down) == 1


def test_a_deploy_run_that_left_a_reader_behind_is_not_ready(tmp_path):
    head = tmp_path / "head"
    for service in ("orion-hub", "orion-cortex-orch", "orion-body-roam"):
        head.write_text(f"abc123\npending=orion-other {service}\n")
        ok, text = ready.readers(head, lambda _cmd: "")
        assert ok is False and service in text and "orion-other" not in text

    def old(cmd):
        if "main.py" in cmd[-1]:
            raise RuntimeError("no such path")
        return ""

    assert ready.readers(head, old)[0] is False
    assert ready.readers(tmp_path / "none", lambda _cmd: "")[0] is None
