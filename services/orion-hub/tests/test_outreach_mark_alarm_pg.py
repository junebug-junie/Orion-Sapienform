"""A message Orion sent with no mark on its saved row reaches Juniper. Orion being quiet does not (issue #5765).

The database tests run only when ``ORION_TEST_PG_URI`` points at a throwaway Postgres;
orion-hub-office-reach-out-pg.yml runs them.
"""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import outreach_mark_alarm as M

PG = os.getenv("ORION_TEST_PG_URI", "")
needs_pg = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
NOW = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
DDL = Path(__file__).resolve().parents[2] / "orion-sql-db/manual_migration_endogenous_outreach_decisions_v1.sql"


class _Notify:
    def __init__(self, ok: bool = True) -> None:
        self.ok, self.sent = ok, []

    def attention_request(self, message, **kw):
        self.sent.append((message, kw))
        return SimpleNamespace(ok=self.ok, detail="down")


def _row(corr: str, has_row: bool = True) -> dict:
    return {"correlation_id": corr, "decided_at": NOW - timedelta(hours=2), "source": "tick", "has_row": has_row}


@pytest.fixture
def db(monkeypatch):
    from sqlalchemy import create_engine, text

    import scripts.pg_engine as pg_engine

    engine = create_engine(PG)
    monkeypatch.setattr(pg_engine, "_engine", engine)
    monkeypatch.delenv("HUB_ENDOGENOUS_OUTREACH_DECISION_LOG_ENABLED", raising=False)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS endogenous_outreach_decisions, chat_history_log"))
        conn.exec_driver_sql(DDL.read_text())
        conn.execute(text("CREATE TABLE chat_history_log (id varchar, correlation_id varchar, client_meta jsonb)"))

    def send(corr, *, ago=timedelta(hours=2), meta=None, saved=True, outreach=True, reason="sent", in_json=False):
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO endogenous_outreach_decisions (decision_id, decided_at, outreach, reason, correlation_id, "
                "result_json) VALUES (:c, :t, :o, :r, :col, CAST(:j AS jsonb))"),
                {"c": corr, "t": NOW - ago, "o": outreach, "r": reason, "col": None if in_json else corr,
                 "j": json.dumps({"correlation_id": corr})})
            if saved:
                conn.execute(text("INSERT INTO chat_history_log VALUES (:c, :c, CAST(:m AS jsonb))"),
                             {"c": corr, "m": None if meta is None else json.dumps(meta)})

    yield send
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS endogenous_outreach_decisions, chat_history_log"))
    engine.dispose()


MARKED = {"unsolicited": True, "source": "curiosity_outreach"}


@needs_pg
def test_a_sent_message_with_no_mark_reaches_juniper(db):
    db("good", meta=MARKED)
    db("no-mark", meta={"source": "curiosity_outreach"})
    db("no-meta", meta=None, in_json=True)
    db("never-saved", saved=False)
    notify = _Notify()
    assert asyncio.run(M.OutreachMarkAlarm(notify).run_once(NOW)) == 3
    ((message, kw),) = notify.sent
    assert "2 saved without the mark" in message and "1 not saved" in message
    assert kw["severity"] == "warning" and sorted(kw["context"]["correlation_ids"]) == ["never-saved", "no-mark", "no-meta"]


@needs_pg
def test_real_quiet_and_healthy_sends_raise_nothing(db):
    notify = _Notify()
    alarm = M.OutreachMarkAlarm(notify)
    db("last-week", ago=timedelta(days=6), meta=MARKED)               # then nothing: their choice
    db("declined", saved=False, outreach=False, reason="orion_passed")
    assert asyncio.run(alarm.run_once(NOW)) == 0
    db("fine", meta=MARKED)
    db("just-sent", ago=timedelta(minutes=2), saved=False)            # its row may still be on the way
    assert asyncio.run(alarm.run_once(NOW)) == 0
    assert notify.sent == []


def test_one_notice_a_day_and_a_later_miss_is_told_after_it():
    rows = [_row("a")]
    notify = _Notify()
    alarm = M.OutreachMarkAlarm(notify, fetch=lambda _now: list(rows))
    assert asyncio.run(alarm.run_once(NOW)) == 1
    rows.append(_row("b"))
    assert asyncio.run(alarm.run_once(NOW + timedelta(hours=1))) == 0
    assert asyncio.run(alarm.run_once(NOW + M.QUIET)) == 1
    assert [kw["context"]["correlation_ids"] for _, kw in notify.sent] == [["a"], ["b"]]


def test_a_notice_that_did_not_arrive_is_sent_again():
    notify = _Notify(ok=False)
    alarm = M.OutreachMarkAlarm(notify, fetch=lambda _now: [_row("a", has_row=False)])
    assert asyncio.run(alarm.run_once(NOW)) == 0
    notify.ok = True
    assert asyncio.run(alarm.run_once(NOW + timedelta(minutes=5))) == 1


def test_a_check_that_could_not_run_says_so(caplog):
    notify = _Notify()
    assert asyncio.run(M.OutreachMarkAlarm(notify, fetch=lambda _now: None).run_once(NOW)) == 0
    assert "outreach_mark_check_unavailable" in caplog.text and notify.sent == []


def test_outreach_starts_and_stops_the_alarm_even_with_its_own_tick_off(monkeypatch):
    from scripts.endogenous_outreach import EndogenousOutreach

    seen = []
    monkeypatch.setattr(M.OutreachMarkAlarm, "run_once", lambda self: _note(seen))

    async def scenario():
        outreach = EndogenousOutreach(
            enabled=False, tick_interval_sec=60, min_cooldown_sec=0, daily_cap=1, quiet_start_hour=0, quiet_end_hour=0,
            timeout_sec=1, notify_channel="n", fallback_session_id="s")
        outreach.notify_client = _Notify()
        await outreach.start(object())
        await asyncio.sleep(0.05)
        assert seen == [1]
        await outreach.stop()
        assert outreach._mark_alarm is None

    asyncio.run(scenario())


async def _note(seen: list) -> int:
    seen.append(1)
    return 0
