"""The real migration and the real statements of scripts/autopilot_lines.py, against a throwaway Postgres.

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_autopilot_lines_pg.py

It DROPS the tables in DROP below, before and after each test, and creates the roles orion_hub and orion_readonly when they
are not there.
"""
from __future__ import annotations

import asyncio
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.autopilot_lines import AutopilotLines

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
ROOT = Path(__file__).resolve().parents[3]
SQL = ROOT / "services/orion-sql-db"
S = "thread-1"
DROP = "DROP TABLE IF EXISTS chat_autopilot_line, chat_turn_path, chat_history_log, harness_turn_trace, chat_reply_refusal"


@pytest.fixture
def engine():
    import sqlalchemy
    engine = sqlalchemy.create_engine(PG.replace("postgresql://", "postgresql+psycopg2://", 1))
    with engine.begin() as conn:
        conn.exec_driver_sql(DROP)
        conn.exec_driver_sql("CREATE TABLE harness_turn_trace (correlation_id varchar)")
        conn.exec_driver_sql("CREATE TABLE chat_history_log (correlation_id varchar, session_id varchar, prompt text, response text, "
                             "created_at timestamp DEFAULT (now() AT TIME ZONE 'UTC'))")
        for name in ("chat_turn_path_v1", "chat_turn_path_v2", "chat_turn_path_v3"):
            conn.exec_driver_sql((SQL / f"manual_migration_{name}.sql").read_text().replace("%", "%%"))
        for _ in range(2):  # the deploy may run it again
            conn.exec_driver_sql((SQL / "manual_migration_chat_autopilot_line_v1.sql").read_text())
    yield engine
    with engine.begin() as conn:
        conn.exec_driver_sql(DROP)
    engine.dispose()


class World:
    def __init__(self, engine):
        self.engine, self.lines = engine, AutopilotLines(engine_getter=lambda: engine)

    def tell(self, message_id, session_id=S):
        return asyncio.run(self.lines.to_settle(session_id=session_id, message_id=message_id))

    def sweep(self):
        asyncio.run(self.lines.sweep())

    def rows(self, columns="message_id, line, miss_reason, turn_end, answered_in, settled, told_in"):
        self.lines._thread.submit(lambda: None).result()
        with self.engine.connect() as conn:
            return [tuple(r) for r in conn.exec_driver_sql(f"select {columns} from chat_autopilot_line order by said_at, line_id")]

    def do(self, sql):
        self.lines._thread.submit(lambda: None).result()
        with self.engine.begin() as conn:
            conn.exec_driver_sql(sql)

    def ack(self, message_id, line="I will remind you at four.", why=None, session_id=S):
        self.lines.ack(message_id, session_id=session_id, line=line, miss_reason=why)


@pytest.fixture
def world(engine, caplog):
    world = World(engine)
    yield world
    assert all(n <= 2 for n, in world.rows("tellings - cardinality(told_late)")), "Juniper: one more time, then never"
    world.lines._thread.shutdown(wait=True)
    said = [r.getMessage() for r in caplog.get_records("call")]  # caplog.text is only the teardown's here
    assert not [m for m in said if m.startswith("autopilot_lines_")]


def test_a_reply_that_settles_the_ack_and_one_that_does_not(world):
    """Acceptance check 1."""
    for message_id, settled in (("kept", True), ("left", False), ("no-judge", None)):
        world.ack(message_id)
        world.lines.mutter(message_id, session_id=S, line="Still in the logs.")
        world.lines.answered([message_id], answered_in=message_id, session_id=S, seen=[message_id], settled=settled)
    acks = {r[0]: r[3:6] for r in world.rows() if r[1] != "Still in the logs."}
    assert acks == {"kept": ("answered", "kept", "reply"), "left": ("answered", "left", "open"), "no-judge": ("answered", "no-judge", "unknown")}
    assert {r[3:6] for r in world.rows() if r[1] == "Still in the logs."} == {("answered", m, None) for m in acks}
    assert [(e.turn_end, e.settled) for e in world.tell("next")] == [("answered", "open"), ("answered", "unknown")], "not the settled one"


def test_a_stopped_turn_comes_back_once(world):
    """Acceptance check 2, the table's half: stop, the next message is told, the one after it is not."""
    world.ack("m1")
    world.do("insert into chat_turn_path (chat_correlation_id, path, session_id, message) values ('m1', 'durable', 'thread-1', 'the  bins, please')")
    assert world.tell("beside") == [], "its turn still runs"
    world.lines.ended("m1", "stopped")
    (told,) = world.tell("m2")
    assert (told.line, told.turn_end, told.her_message) == ("I will remind you at four.", "stopped", "the  bins, please")
    assert world.tell("other", session_id="thread-2") == []
    assert world.tell("beside") == [], "one turn settles it"
    assert len(world.tell("m2")) == 1, "a second attempt of the same message is told too"
    world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=True)
    assert world.rows() == [("m1", "I will remind you at four.", None, "stopped", None, "told_later", "m2")]
    assert world.tell("m3") == []


def test_when_the_turn_that_was_told_dies_too_the_next_one_is_told(world):
    world.ack("m1")
    world.lines.ended("m1", "failed")
    assert len(world.tell("m2")) == 1
    world.lines.ended("m2", "stopped")    # m2 has no row of its own here: its quick ack was off
    assert len(world.tell("m3")) == 1


def test_a_turn_without_a_line_of_its_own_gives_back_what_it_was_told(world):
    """The page's HTTP way keeps no quick ack, so no row says that its turn died."""
    world.ack("m1")
    world.lines.ended("m1", "stopped")
    assert len(world.tell("by-http")) == 1 and world.tell("m3") == []
    world.lines.give_back("by-http")
    assert len(world.tell("m3")) == 1


def test_a_reply_that_did_not_know_of_the_line_leaves_it_for_the_next_turn(world):
    for message_id in ("late", "read"):
        world.ack(message_id, line=message_id)
    world.lines.answered(["read", "late"], answered_in="read", session_id=S, seen=["read"], settled=True)
    world.lines.answered(["read"], answered_in="read", session_id=S)    # the lane's end, after the save: closed is closed
    assert dict(world.rows("message_id, settled")) == {"late": "unseen", "read": "reply"}
    assert [(e.line, e.turn_end, e.settled) for e in world.tell("next")] == [("late", "answered", "unseen")]
    world.lines.answered(["next"], answered_in="next", session_id=S, told=1, told_settled=True)
    assert dict(world.rows("message_id, settled"))["late"] == "told_later" and world.tell("after") == []


@pytest.mark.parametrize("told, judge, settled, comes_back", [
    (1, True, "told_later", False), (1, False, "told_open", True), (1, None, "told_unknown", True),
    (0, None, None, True),    # an older governor: the motor was never told
])
def test_only_the_judge_says_that_a_later_reply_settled_it(world, told, judge, settled, comes_back):
    world.ack("m1")
    world.lines.ended("m1", "stopped")
    assert len(world.tell("m2")) == 1
    world.lines.answered(["m2"], answered_in="m2", session_id=S, told=told, told_settled=judge)
    world.lines.answered(["m2"], answered_in="m2", session_id=S)    # the lane's end
    assert world.rows("settled") == [(settled,)]
    assert bool(world.tell("m3")) is comes_back


@pytest.mark.parametrize("first", [False, None])
@pytest.mark.parametrize("second, settled", [(True, "told_later"), (False, "told_open"), (None, "told_unknown")])
def test_a_line_that_is_not_known_to_be_settled_comes_back_one_more_time_and_then_never(world, first, second, settled):
    """Juniper, 2026-12-30: once more, then never."""
    world.ack("m1")
    world.lines.ended("m1", "stopped")
    assert [e.settled for e in world.tell("m2")] == [None]
    world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=first)
    assert world.tell("m2") == [], "a second attempt of an answered message is no new telling"
    assert [e.settled for e in world.tell("m3")] == ["told_unknown" if first is None else "told_open"]
    world.lines.ended("m3", "stopped")    # a turn that dies costs no telling
    assert len(world.tell("m4")) == 1 and world.tell("beside") == []
    world.lines.answered(["m4"], answered_in="m4", session_id=S, told=1, told_settled=second)
    assert world.rows("settled, told_in, told_answered, tellings") == [(settled, "m4", ["m2", "m4"], 2)]
    world.lines.ended("m4", "failed")
    world.sweep()
    assert world.tell("m5") == [] and world.rows("settled, told_in") == [(settled, "m4")]


def test_after_a_reply_that_no_judge_checked_it_comes_back_once(world):
    world.ack("m1")
    world.lines.answered(["m1"], answered_in="m1", session_id=S, seen=["m1"], settled=None)
    assert [e.settled for e in world.tell("m2")] == ["unknown"]
    assert len(world.tell("m2")) == 1
    world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=False)
    assert world.rows("settled, told_in, tellings") == [("told_open", "m2", 2)] and world.tell("m3") == []


def test_a_late_answer_of_the_judge_does_not_reach_into_the_next_telling(world):
    world.ack("m1")
    world.lines.ended("m1", "failed")
    assert len(world.tell("m2")) == 1
    world.do("insert into chat_history_log (correlation_id, prompt, response) values ('m2', 'q', 'a')")
    assert [e.settled for e in world.tell("m3")] == ["told_unknown"], "the sweep saw m2's saved reply"
    world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=True)
    assert world.rows("settled, told_in, tellings") == [("told_later", "m2", 1)], "settled is settled"
    world.lines.answered(["m3"], answered_in="m3", session_id=S, told=1, told_settled=None)
    world.lines.ended("m3", "stopped")
    assert world.rows("settled, told_in, tellings") == [("told_later", "m2", 1)] and world.tell("m4") == []


def test_a_late_no_of_the_judge_leaves_the_next_telling_alone(world):
    world.ack("m1")
    world.lines.ended("m1", "failed")
    assert len(world.tell("m2")) == 1
    world.do("insert into chat_history_log (correlation_id, prompt, response) values ('m2', 'q', 'a')")
    assert len(world.tell("m3")) == 1
    world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=False)
    assert world.rows("settled, told_in, tellings") == [("told_unknown", "m3", 1)]
    world.lines.answered(["m3"], answered_in="m3", session_id=S, told=1, told_settled=True)
    assert world.rows("settled, told_in, tellings") == [("told_later", "m3", 2)]


@pytest.mark.parametrize("judge, settled, again", [(True, "told_later", False), (None, "told_unknown", True)])
def test_a_reply_that_is_saved_after_its_turn_was_given_up_still_counts(world, judge, settled, again):
    world.ack("m1")
    world.lines.ended("m1", "failed")
    assert len(world.tell("m2")) == 1
    world.lines.give_back("m2")
    world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=judge)
    assert world.rows("settled, told_answered, tellings") == [(settled, ["m2"], 1)]
    assert bool(world.tell("m3")) is again


@pytest.mark.parametrize("m3_first", [True, False])
@pytest.mark.parametrize("judge, settled", [(True, "told_later"), (False, "told_open"), (None, "told_open")])
def test_a_late_reply_counts_when_another_turn_was_told_in_the_meantime(world, m3_first, judge, settled):
    """m2 was given up, m3 was told, then m2's reply was saved. m3's reply did not settle it."""
    world.ack("m1")
    world.lines.ended("m1", "failed")
    assert len(world.tell("m2")) == 1
    world.lines.ended("m2", "failed")
    assert len(world.tell("m3")) == 1
    late = [lambda: world.lines.answered(["m3"], answered_in="m3", session_id=S, told=1, told_settled=False),
            lambda: world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=judge)]
    for step in late if m3_first else late[::-1]:
        step()
    assert world.rows("settled") == [(settled,)] and world.tell("m4") == [], "two replies knew of it"
    if judge:
        assert world.rows("told_in") == [("m2",)]


def test_a_late_no_does_not_take_the_line_from_the_turn_that_has_it(world):
    world.ack("m1")
    world.lines.ended("m1", "failed")
    world.tell("m2")
    world.lines.ended("m2", "failed")
    world.tell("m3")
    world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=False)
    assert world.rows("settled, told_in, told_answered, tellings") == [("told_open", "m3", ["m2"], 1)] and world.tell("m4") == []
    world.lines.answered(["m3"], answered_in="m3", session_id=S, told=1, told_settled=True)
    assert world.rows("settled, told_in, told_answered, tellings") == [("told_later", "m3", ["m2", "m3"], 2)]


def test_the_row_names_the_replies_that_took_it_over_two(world):
    """Orion's review: a third telling must not read as a rule that broke. The next turn was told before the late replies landed."""
    world.ack("m1")
    world.lines.ended("m1", "failed")
    for message_id in ("m2", "m3"):
        assert len(world.tell(message_id)) == 1
        world.lines.ended(message_id, "failed")
    assert len(world.tell("m4")) == 1
    for message_id in ("m2", "m3", "m4"):
        world.lines.answered([message_id], answered_in=message_id, session_id=S, told=1, told_settled=False)
    assert world.rows("tellings, told_answered, told_late") == [(3, ["m2", "m3", "m4"], ["m2", "m3"])] and world.tell("m5") == []


def test_a_reply_that_could_not_be_saved_is_told_as_not_checked(world):
    """Orion's review: not as written without knowing of the line. That is not known."""
    from orion.harness.prefix import earlier_lines_text
    world.ack("m1")
    world.lines.answered(["m1"], answered_in="m1", session_id=S, seen=["m1"])    # the save failed (_end_with_run)
    world.lines.answered(["m1"], answered_in="m1", session_id=S)    # the lane's end
    world.lines.answered(["m1"], answered_in="m1", session_id=S, seen=["m1"])    # saved after all, and no judge answered
    told = earlier_lines_text(world.tell("m2"))
    assert told.endswith('you said: "I will remind you at four." You answered. Whether that answer settled this line was not checked.')
    world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=None)
    assert world.rows("tellings, told_late") == [(2, [])] and world.tell("m3") == []


def test_a_message_tried_again_does_not_settle_a_line_that_another_turn_has_now(world):
    world.ack("a", line="A")
    world.lines.ended("a", "failed")
    assert [e.line for e in world.tell("m2")] == ["A"]
    world.lines.give_back("m2")
    assert [e.line for e in world.tell("m3")] == ["A"]
    world.ack("b", line="B")
    world.lines.ended("b", "failed")
    assert [e.line for e in world.tell("m2")] == ["B"]
    world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=True)
    assert dict(world.rows("line, settled")) == {"A": None, "B": "told_later"}
    world.lines.ended("m3", "failed")
    assert [e.line for e in world.tell("m4")] == ["A"]


@pytest.mark.parametrize("own_first", [True, False])
def test_its_own_late_reply_that_nobody_checked_counts_as_one_that_knew_of_it(world, own_first):
    world.ack("m1")
    world.lines.ended("m1", "failed")
    assert len(world.tell("m2")) == 1
    late = [lambda: world.lines.answered(["m1"], answered_in="m1", session_id=S, seen=["m1"], settled=None),
            lambda: world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=False)]
    for step in late if own_first else late[::-1]:
        step()
        step()    # a repeat counts nothing
    assert world.rows("settled, tellings, told_late") == [("told_open", 2, ["m1"])] and world.tell("m3") == []


@pytest.mark.parametrize("told_between", [False, True])
@pytest.mark.parametrize("judge, settled", [(True, "reply"), (False, "open"), (None, "unseen")])
def test_a_reply_whose_first_save_failed_still_closes_its_own_line(world, told_between, judge, settled):
    """The save failed, the lane's end closed the row, and then the save was tried again, with the judge's answer."""
    world.ack("m1")
    world.lines.answered(["m1"], answered_in="m1", session_id=S)
    if told_between:
        assert len(world.tell("m2")) == 1
        world.lines.ended("m2", "stopped")
    world.lines.answered(["m1"], answered_in="m1", session_id=S, seen=["m1"], settled=judge)
    assert world.rows("settled") == [(settled,)]
    assert bool(world.tell("m3")) is (judge is not True)


@pytest.mark.parametrize("own_first", [True, False])
def test_its_own_reply_that_settled_it_outranks_a_later_one_nobody_checked(world, own_first):
    world.ack("m1")
    world.lines.ended("m1", "failed")
    assert len(world.tell("m2")) == 1
    late = [lambda: world.lines.answered(["m1"], answered_in="m1", session_id=S, seen=["m1"], settled=True),
            lambda: world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=None)]
    for step in late if own_first else late[::-1]:
        step()
    assert world.rows("settled") == [("reply",)] and world.tell("m3") == []


def test_a_verdict_after_the_sweep_does_not_move_the_recorded_end(world):
    world.ack("m1")
    world.do("update chat_autopilot_line set said_at = now() - interval '5 hours'")
    world.do("insert into chat_history_log (correlation_id, prompt, response, created_at) values "
             "('m1', 'q', 'a', (now() - interval '4 hours') at time zone 'UTC')")
    world.sweep()
    before = world.rows("ended_at")
    world.lines.answered(["m1"], answered_in="m1", session_id=S, seen=["m1"], settled=False)
    assert world.rows("ended_at") == before and world.rows("settled") == [("open",)]


def test_a_line_from_before_this_hub_started_is_not_called_unseen(world):
    """Its reply was published and Hub died before it closed the row: that reply may have known of the line."""
    world.ack("m1")
    world.do("update chat_autopilot_line set said_at = now() - interval '3 minutes'")
    _started(world, timedelta(seconds=20))
    world.lines.answered(["m1"], answered_in="m1", session_id=S)
    assert world.rows("settled") == [("unknown",)]


def test_an_end_that_nobody_saw_says_so_and_a_recorded_end_keeps_its_time(world):
    """Orion's second review: a conclusion of Hub's must not read as an end that somebody saw."""
    for name in ("seen", "saved", "stopped", "dead", "lost"):
        world.ack(name, line=name)
    world.lines.ended("seen", "failed")
    world.do("update chat_autopilot_line set said_at = now() - interval '5 hours' where message_id <> 'seen'")
    world.do("insert into chat_history_log (correlation_id, prompt, response, created_at) values "
             "('saved', 'q', 'a', (now() - interval '4 hours') at time zone 'UTC')")
    world.do("insert into chat_turn_path (chat_correlation_id, path, session_id, closed_reason, closed_at, unanswered_at) values "
             "('stopped', 'durable', 's', 'stopped', now() - interval '4 hours', null), ('dead', 'durable', 's', null, null, now() - interval '4 hours')")
    world.sweep()
    assert {m: (end, inferred, hours) for m, end, inferred, hours in world.rows(
        "message_id, turn_end, end_inferred, round(extract(epoch from now() - ended_at) / 3600)::int")} == {
        "seen": ("failed", False, 0), "saved": ("answered", False, 4), "stopped": ("stopped", False, 4), "dead": ("failed", False, 4),
        "lost": ("failed", True, 0)}
    assert [e.line for e in world.tell("next") if e.end_inferred] == ["lost"]
    world.lines.answered(["lost"], answered_in="lost", session_id=S, seen=["lost"], settled=True)
    assert ("lost", "answered", False) in world.rows("message_id, turn_end, end_inferred")


def test_the_judges_answer_outranks_a_sweep_that_saw_the_reply_first(world):
    world.ack("old")
    world.lines.ended("old", "failed")
    world.ack("m1")
    assert len(world.tell("m1")) == 1
    world.do("insert into chat_history_log (correlation_id, prompt, response) values ('m1', 'q', 'a')")
    world.do("update chat_autopilot_line set said_at = now() - interval '11 minutes' where message_id = 'm1'")
    world.sweep()
    assert dict(world.rows("message_id, settled")) == {"old": "told_unknown", "m1": "unknown"}
    world.lines.answered(["m1"], answered_in="m1", session_id=S, seen=["m1"], settled=False, told=1, told_settled=False)
    assert dict(world.rows("message_id, settled")) == {"old": "told_open", "m1": "open"}


def test_one_bad_row_costs_that_row_and_not_the_others(caplog):
    at = datetime(2026, 12, 30, tzinfo=timezone.utc)
    lines = AutopilotLines()
    lines._run = lambda *_a: [{"line": "bad", "said_at": at, "turn_end": "declined", "her_message": None},
                              {"line": "good", "said_at": at, "turn_end": "stopped", "her_message": None}]
    assert [e.line for e in asyncio.run(lines.to_settle(session_id=S, message_id="m"))] == ["good"]
    assert "autopilot_line_not_told" in caplog.text


def _started(world, ago: timedelta):
    world.lines._started = datetime.now(timezone.utc) - ago


def test_after_a_new_start_the_next_message_hears_of_it_within_a_minute_or_two(world):
    world.ack("m1")
    world.do("update chat_autopilot_line set said_at = now() - interval '3 minutes'")
    _started(world, timedelta(seconds=20))
    assert world.tell("m2") == [], "its reply can still be on its way to the row"
    _started(world, timedelta(seconds=90))
    assert [e.turn_end for e in world.tell("m3")] == ["failed"]


@pytest.mark.parametrize("saved, comes_back, settled", [(True, True, "told_unknown"), (False, True, None)])
def test_a_start_in_the_middle_of_the_turn_that_was_told(world, saved, comes_back, settled):
    world.ack("m1")
    world.lines.ended("m1", "failed")
    assert len(world.tell("m2")) == 1
    if saved:
        world.do("insert into chat_history_log (correlation_id, prompt, response) values ('m2', 'q', 'a')")
    world.do("update chat_autopilot_line set told_at = now() - interval '3 minutes'")
    _started(world, timedelta(seconds=90))
    world.sweep()
    assert world.rows("settled, told_in, told_answered, tellings") == [(settled, None, ["m2"] if saved else [], int(saved))]
    assert bool(world.tell("m3")) is comes_back


def test_a_durable_turn_that_still_runs_after_a_new_start_keeps_what_it_was_told(world):
    world.ack("m1")
    world.lines.ended("m1", "failed")
    assert len(world.tell("m2")) == 1
    world.do("insert into chat_turn_path (chat_correlation_id, path, session_id) values ('m2', 'durable', 'thread-1')")
    world.do("update chat_autopilot_line set told_at = now() - interval '3 minutes'")
    _started(world, timedelta(seconds=90))
    assert world.tell("m3") == []


def test_at_most_five_at_once_oldest_first_and_the_rest_later(world):
    for n in range(7):
        world.ack(f"m{n}", line=f"line {n}")
        world.lines.ended(f"m{n}", "failed")
    assert [e.line for e in world.tell("next")] == [f"line {n}" for n in range(5)]
    world.lines.answered(["next"], answered_in="next", session_id=S, told=5, told_settled=True)
    assert [e.line for e in world.tell("after")] == ["line 5", "line 6"]


@pytest.mark.parametrize("end, comes_back", [("dropped", True), ("deferred", True), ("declined", False)])
def test_a_no_is_an_answer_and_a_message_without_a_turn_is_not(world, end, comes_back):
    world.ack("m1")
    world.lines.ended("m1", end)
    assert bool(world.tell("m2")) is comes_back


def test_a_turn_without_a_quick_ack_leaves_no_row(world):
    """Acceptance check 6, the table's half: a curiosity run or a voice turn ends or answers here too, and only an ack makes a row."""
    world.lines.answered(["run-1"], answered_in="run-1", session_id=S, settled=None)
    world.lines.ended("run-2", "failed")
    world.sweep()
    assert world.rows() == []


def test_only_the_hub_socket_asks_for_a_quick_line_or_keeps_one():
    """Acceptance check 6: curiosity runs, room chat and the car's own turns never go through it."""
    found = {str(path.relative_to(ROOT)) for top in ("orion", "services") for path in (ROOT / top).rglob("*.py")
             if "/tests/" not in str(path) and "/node_modules/" not in str(path)
             and re.search(r"quick_ack\.(ack|mutter)_line\(|autopilot_lines\.(ack|mutter)\(", path.read_text(errors="ignore"))}
    assert found == {"services/orion-hub/scripts/websocket_handler.py"}


def test_a_miss_is_one_row_with_its_reason_and_never_comes_back(world):
    """Acceptance check 3."""
    world.ack("m1", line=None, why="too_slow")
    world.lines.ended("m1", "failed")
    assert world.rows("line_id, line, miss_reason, turn_end") == [("ack:m1", None, "too_slow", "failed")]
    assert world.tell("m2") == []


def test_one_reply_that_answers_two_messages_ends_both(world):
    world.ack("m1", line="one")
    world.ack("m2", line="two")
    world.lines.answered(["m1", "m2"], answered_in="m1", session_id=S, seen=["m1", "m2"], settled=True)
    assert {r[3:6] for r in world.rows()} == {("answered", "m1", "reply")}


def test_a_saved_reply_outranks_an_end_that_came_before_it(world):
    world.ack("m1", session_id=None)
    world.lines.ended("m1", "failed")
    world.lines.answered(["m1"], answered_in="m1", session_id=S, seen=["m1"], settled=True)
    world.lines.ended("m1", "stopped")
    assert world.rows("turn_end, settled, session_id") == [("answered", "reply", S)]


def test_a_hub_that_starts_again_loses_no_line_and_doubles_none(world, engine):
    """Acceptance check 4."""
    for name in ("live", "durable-runs-on", "durable-answered", "durable-stopped", "durable-dead", "new"):
        world.ack(name, line=name)
    world.do("update chat_autopilot_line set said_at = now() - interval '20 minutes' where message_id <> 'new'")
    world.do("insert into chat_turn_path (chat_correlation_id, path, session_id, closed_reason, unanswered_at) values "
             "('durable-runs-on', 'durable', 's', null, null), ('durable-answered', 'durable', 's', null, null), "
             "('durable-stopped', 'durable', 's', 'stopped', null), ('durable-dead', 'durable', 's', null, now())")
    world.do("insert into chat_history_log (correlation_id, prompt, response) values ('durable-answered', 'q', 'a')")
    again = World(engine)
    again.ack("live", line="another line")
    assert dict(again.rows("message_id, line"))["live"] == "live" and len(again.rows()) == 6
    again.sweep()
    assert {m: (end, settled) for m, end, settled in again.rows("message_id, turn_end, settled")} == {
        "live": ("failed", None), "durable-runs-on": (None, None), "durable-answered": ("answered", "unknown"),
        "durable-stopped": ("stopped", None), "durable-dead": ("failed", None), "new": (None, None)}


def test_a_long_live_turn_of_this_hub_is_left_alone(world):
    world.lines._started = datetime.now(timezone.utc) - timedelta(hours=2)
    world.ack("m1")
    world.do("update chat_autopilot_line set said_at = now() - interval '30 minutes'")
    world.sweep()
    assert world.rows("turn_end") == [(None,)]


def test_hub_writes_it_with_its_own_login_and_orion_reads_it(engine, caplog):
    import sqlalchemy
    grants = re.findall(r"^GRANT .* ON public\.(?:chat_autopilot_line|chat_turn_path|chat_history_log) TO orion_hub;$",
                        (ROOT / "scripts/sql/2026-12-11_create_role_orion_hub.sql").read_text(), re.M)
    assert len(grants) == 3
    with engine.begin() as conn:
        for role in ("orion_hub", "orion_readonly"):
            conn.exec_driver_sql(f"DO $$ BEGIN CREATE ROLE {role}; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        for grant in grants:
            conn.exec_driver_sql(grant)
    raw = engine.raw_connection()
    try:
        raw.autocommit = True
        raw.cursor().execute((ROOT / "scripts/sql/2026-12-30_grant_orion_readonly_chat_autopilot_line.sql").read_text())
    finally:
        raw.close()
    as_hub = sqlalchemy.create_engine(engine.url, connect_args={"options": "-c role=orion_hub"})
    as_orion = sqlalchemy.create_engine(engine.url, connect_args={"options": "-c role=orion_readonly"})
    try:
        world = World(as_hub)
        world.ack("m1")
        world.lines.ended("m1", "failed")
        world.sweep()
        assert len(world.tell("m2")) == 1
        world.lines.answered(["m2"], answered_in="m2", session_id=S, told=1, told_settled=True)
        world.lines._thread.submit(lambda: None).result()
        assert "autopilot_lines" not in caplog.text
        with as_orion.connect() as conn:
            named = [c[0] for c in conn.exec_driver_sql("select column_name from information_schema.columns "
                                                        "where table_name = 'chat_autopilot_line'")]
            assert len(named) == 19, "every column is in the grant"
            assert conn.exec_driver_sql("select settled from chat_autopilot_line").scalars().all() == ["told_later"]
        with pytest.raises(sqlalchemy.exc.ProgrammingError, match="permission denied"), as_orion.begin() as conn:
            conn.exec_driver_sql("update chat_autopilot_line set line = 'x'")
    finally:
        as_hub.dispose()
        as_orion.dispose()


def test_a_database_that_does_not_answer_costs_no_turn(caplog):
    broken = AutopilotLines(engine_getter=lambda: (_ for _ in ()).throw(RuntimeError("no database")))
    broken.ack("m1", session_id=S, line="x", miss_reason=None)
    assert asyncio.run(broken.to_settle(session_id=S, message_id="m2")) == []
    broken._thread.shutdown(wait=True)
    assert "autopilot_lines_failed" in caplog.text
