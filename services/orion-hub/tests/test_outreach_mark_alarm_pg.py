"""A message Orion sent with no mark on its saved row reaches Juniper. Orion being quiet does not (issue #5765).

The database tests run only when ``ORION_TEST_PG_URI`` points at a throwaway Postgres;
orion-hub-office-reach-out-pg.yml runs them.
"""
from __future__ import annotations

import asyncio
import importlib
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

    # The real client's signature: a wrong argument must fail here too.
    def attention_request(self, message, severity="info", require_ack=True, context=None, expires_in_minutes=None):
        self.sent.append((message, {"severity": severity, "context": context}))
        return SimpleNamespace(ok=self.ok, detail="down")


def _broken(_now):
    raise RuntimeError("permission denied")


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
        conn.execute(text("DROP TABLE IF EXISTS endogenous_outreach_decisions, chat_history_log, notify_requests"))
        conn.exec_driver_sql(DDL.read_text())
        conn.execute(text("CREATE TABLE notify_requests (source_service varchar, context jsonb, created_at timestamp)"))
        conn.execute(text("CREATE TABLE chat_history_log (id varchar, correlation_id varchar, client_meta jsonb, response text)"))

    def send(corr, *, ago=timedelta(hours=2), meta=None, saved=True, outreach=True, reason="sent", in_json=False,
             no_id=False, response="hello"):
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO endogenous_outreach_decisions (decision_id, decided_at, outreach, reason, correlation_id, "
                "result_json) VALUES (:c, :t, :o, :r, :col, CAST(:j AS jsonb))"),
                {"c": corr, "t": NOW - ago, "o": outreach, "r": reason, "col": None if in_json or no_id else corr,
                 "j": json.dumps({} if no_id else {"correlation_id": corr})})
            if saved:
                conn.execute(text("INSERT INTO chat_history_log VALUES (:c, :c, CAST(:m AS jsonb), :r)"),
                             {"c": corr, "r": response, "m": None if meta is None else json.dumps(meta)})

    def save_notice(kw, *, at):
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO notify_requests VALUES (:s, CAST(:c AS jsonb), :t)"),
                         {"s": kw["context"]["source_service"], "c": json.dumps(kw["context"]), "t": at.replace(tzinfo=None)})

    send.save_notice, send.engine = save_notice, engine
    yield send
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS endogenous_outreach_decisions, chat_history_log, notify_requests"))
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
    (no_mark, kw), (no_row, kw2) = notify.sent
    assert "2 messages" in no_mark and "without the mark" in no_mark and "not found in the saved chat" in no_row
    assert kw["severity"] == "warning" and sorted(kw["context"]["correlation_ids"]) == ["no-mark", "no-meta"]
    assert kw2["context"]["correlation_ids"] == ["never-saved"]
    assert (kw["context"]["reason"], kw2["context"]["reason"]) == (M.NO_MARK, M.NO_ROW)


@needs_pg
def test_real_quiet_and_healthy_sends_raise_nothing(db):
    notify = _Notify()
    alarm = M.OutreachMarkAlarm(notify)
    db("last-week", ago=timedelta(days=6), meta=MARKED)               # then nothing: their choice
    db("long-ago", ago=timedelta(days=4), saved=False)                # past the window: old news
    db("declined", saved=False, outreach=False, reason="orion_passed")
    assert asyncio.run(alarm.run_once(NOW)) == 0
    db("fine", meta=MARKED)
    db("just-sent", ago=timedelta(minutes=2), saved=False)            # its row may still be on the way
    assert asyncio.run(alarm.run_once(NOW)) == 0
    assert notify.sent == []


def test_one_notice_a_day_and_a_later_miss_is_told_after_it():
    rows = [_row("a")]
    notify = _Notify()
    alarm = M.OutreachMarkAlarm(notify, fetch=lambda _now: M.Found(list(rows)))
    assert asyncio.run(alarm.run_once(NOW)) == 1
    rows.append(_row("b"))
    assert asyncio.run(alarm.run_once(NOW + timedelta(hours=1))) == 0
    assert asyncio.run(alarm.run_once(NOW + M.QUIET)) == 1
    assert [kw["context"]["correlation_ids"] for _, kw in notify.sent] == [["a"], ["b"]]


def test_a_notice_that_did_not_arrive_is_sent_again():
    notify = _Notify(ok=False)
    alarm = M.OutreachMarkAlarm(notify, fetch=lambda _now: M.Found([_row("a", has_row=False)]))
    assert asyncio.run(alarm.run_once(NOW)) == 0
    notify.ok = True
    assert asyncio.run(alarm.run_once(NOW + timedelta(minutes=5))) == 1


@needs_pg
def test_a_restart_does_not_tell_her_again(db):
    db("a", saved=False)
    first = _Notify()
    assert asyncio.run(M.OutreachMarkAlarm(first).run_once(NOW)) == 1
    db.save_notice(first.sent[0][1], at=NOW)
    later = NOW + timedelta(hours=2)
    db("b", ago=timedelta(hours=1), saved=False)
    again = _Notify()
    assert asyncio.run(M.OutreachMarkAlarm(again).run_once(later)) == 0      # "b" is new, but she was told today
    assert asyncio.run(M.OutreachMarkAlarm(again).run_once(NOW + M.QUIET)) == 1
    assert [kw["context"]["correlation_ids"] for _, kw in again.sent] == [["b"]]


@needs_pg
def test_a_broken_check_is_not_read_as_all_fine(db):
    from sqlalchemy import text

    with db.engine.begin() as conn:
        conn.execute(text("DROP TABLE chat_history_log"))
    with pytest.raises(Exception, match="chat_history_log"):
        M.fetch_unmarked_sends(NOW)


def test_a_check_that_stays_broken_is_told_once():
    notify = _Notify()
    alarm = M.OutreachMarkAlarm(notify, fetch=_broken)
    for hours in (0, 5, 6, 40):
        assert asyncio.run(alarm.run_once(NOW + timedelta(hours=hours))) == 0
    ((message, kw),) = notify.sent
    assert "not been able to check since 2026-12-23 12:00 UTC" in message
    assert kw["context"]["reason"] == "outreach_mark_check_blind"


def test_a_switched_off_send_record_is_told_once_as_not_checking(monkeypatch, caplog):
    monkeypatch.setenv("HUB_ENDOGENOUS_OUTREACH_DECISION_LOG_ENABLED", "false")
    notify = _Notify()
    alarm = M.OutreachMarkAlarm(notify)
    for hours in (0, 24, 48):
        assert asyncio.run(alarm.run_once(NOW + timedelta(hours=hours))) == 0
    ((_, kw),) = notify.sent
    assert kw["context"]["reason"] == "outreach_mark_check_blind" and "switched off" in caplog.text


@needs_pg
def test_a_restart_does_not_repeat_the_cannot_check_notice_the_same_day(db):
    def told_after_restart(at):
        notify = _Notify()
        alarm = M.OutreachMarkAlarm(notify, fetch=_broken)
        asyncio.run(alarm.run_once(at - M.BLIND))
        asyncio.run(alarm.run_once(at))
        return notify.sent

    ((_, kw),) = told_after_restart(NOW)
    db.save_notice(kw, at=NOW)
    assert told_after_restart(NOW + timedelta(hours=8)) == []
    assert len(told_after_restart(NOW + M.QUIET)) == 1


@needs_pg
def test_a_pass_that_finds_nothing_says_it_ran(db, caplog):
    caplog.set_level("INFO")
    db("a", meta=MARKED)
    db("b", meta=MARKED)
    alarm = M.OutreachMarkAlarm(_Notify())
    for minutes in (0, 5, 10):
        asyncio.run(alarm.run_once(NOW + timedelta(minutes=minutes)))
    assert caplog.text.count("outreach_mark_check_ran sends=2 unmarked=0") == 1
    asyncio.run(alarm.run_once(NOW + M.ALIVE))
    assert caplog.text.count("outreach_mark_check_ran") == 2


def test_an_alarm_that_cannot_start_does_not_stop_outreach(monkeypatch, caplog):
    from scripts.endogenous_outreach import EndogenousOutreach

    current = importlib.import_module("scripts.outreach_mark_alarm")

    def broken_start(self):
        raise TypeError("bad notify client")

    monkeypatch.setattr(current.OutreachMarkAlarm, "start", broken_start)
    ticked = []
    monkeypatch.setattr(EndogenousOutreach, "_run", lambda self: _note(ticked))

    async def scenario():
        outreach = EndogenousOutreach(
            enabled=True, tick_interval_sec=60, min_cooldown_sec=0, daily_cap=1, quiet_start_hour=0, quiet_end_hour=0,
            timeout_sec=1, notify_channel="n", fallback_session_id="s")
        outreach.notify_client = _Notify()
        await outreach.start(object())
        await asyncio.sleep(0.05)
        await outreach.stop()

    asyncio.run(scenario())
    assert ticked == [1] and "outreach_mark_alarm_start_failed" in caplog.text


@needs_pg
def test_a_mark_on_her_words_or_a_new_word_for_sent_does_not_hide_a_miss(db):
    db("mark-on-her-half", meta=MARKED, response="")          # the forecast reads the mark on Orion's words only
    db("new-word", reason="delivered", meta={})
    db("new-word-fine", reason="delivered", meta=MARKED)
    notify = _Notify()
    assert asyncio.run(M.OutreachMarkAlarm(notify).run_once(NOW)) == 2
    assert sorted(notify.sent[0][1]["context"]["correlation_ids"]) == ["mark-on-her-half", "new-word"]


@needs_pg
def test_a_saving_outage_does_not_hide_a_lost_mark_even_across_a_restart(db):
    # Orion's review of PR #5807, question 5.
    db("unsaved", saved=False)
    first = _Notify()
    assert asyncio.run(M.OutreachMarkAlarm(first).run_once(NOW)) == 1
    db.save_notice(first.sent[0][1], at=NOW)
    db("no-mark", ago=timedelta(hours=1), meta={})
    db("unsaved-too", ago=timedelta(hours=1), saved=False)
    again = _Notify()
    assert asyncio.run(M.OutreachMarkAlarm(again).run_once(NOW + timedelta(hours=1))) == 1
    ((_, kw),) = again.sent
    assert kw["context"]["reason"] == M.NO_MARK and kw["context"]["correlation_ids"] == ["no-mark"]


@needs_pg
def test_sends_with_no_id_are_told_one_by_one_by_their_decision(db):
    db("d1", saved=False, no_id=True)
    notify = _Notify()
    alarm = M.OutreachMarkAlarm(notify)
    assert asyncio.run(alarm.run_once(NOW)) == 1
    db("d2", saved=False, no_id=True)
    assert asyncio.run(alarm.run_once(NOW + M.QUIET)) == 1
    assert [kw["context"]["correlation_ids"] for _, kw in notify.sent] == [["decision:d1"], ["decision:d2"]]


def test_one_message_is_not_told_as_a_number_gone_wrong():
    one, many = M.notice_text([_row("a", has_row=False)]), M.notice_text([_row("a"), _row("b")])
    assert "may not have reached you" in one and "reached you" not in many
    assert "was not found in the saved chat history" in one and "not safe for timing" not in one
    assert "2 messages" in many and "not safe for timing" in many


def test_a_miss_found_while_quiet_is_still_in_the_window_afterwards():
    assert M.WINDOW > M.QUIET + M.SETTLE


def test_the_loop_outlives_a_failed_pass_and_stops_when_told():
    passes = []

    def fetch(_now):
        passes.append(1)
        if len(passes) == 1:
            raise RuntimeError("database restarting")
        return M.Found([_row("a")])

    async def scenario():
        notify = _Notify()
        send, tries = notify.attention_request, []

        def flaky(*a, **kw):
            tries.append(1)
            if len(tries) == 1:
                raise OSError("notify client fell over")
            return send(*a, **kw)

        notify.attention_request = flaky
        alarm = M.OutreachMarkAlarm(notify, poll_sec=0.01, fetch=fetch)
        alarm.start()
        task = alarm._task
        alarm.start()
        assert alarm._task is task
        for _ in range(500):
            if len(passes) >= 4:
                break
            await asyncio.sleep(0.01)
        assert len(passes) >= 4 and len(notify.sent) == 1
        await alarm.stop()
        assert task.done()

    asyncio.run(scenario())


def test_outreach_starts_and_stops_the_alarm_even_with_its_own_tick_off(monkeypatch):
    from scripts.endogenous_outreach import EndogenousOutreach

    seen = []
    # Looked up now, not at import: other tests in the full suite load the scripts package again, and M is then an old copy.
    current = importlib.import_module("scripts.outreach_mark_alarm")
    monkeypatch.setattr(current.OutreachMarkAlarm, "run_once", lambda self: _note(seen))

    async def scenario():
        outreach = EndogenousOutreach(
            enabled=False, tick_interval_sec=60, min_cooldown_sec=0, daily_cap=1, quiet_start_hour=0, quiet_end_hour=0,
            timeout_sec=1, notify_channel="n", fallback_session_id="s")
        outreach.notify_client = _Notify()
        await outreach.start(object())
        task = outreach._mark_alarm._task
        await outreach.start(object())
        assert outreach._mark_alarm._task is task
        await asyncio.sleep(0.05)
        assert seen == [1]
        await outreach.stop()
        assert outreach._mark_alarm is None and task.done()

    asyncio.run(scenario())


async def _note(seen: list) -> int:
    seen.append(1)
    return 0
