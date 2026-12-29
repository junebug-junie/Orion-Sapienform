"""The daily look-back's tick (app/look_back_poll.py) and what it may touch.

What must hold: one run a Denver day, only between 09:00 and 20:00, at background priority on the agent lane; the sheets are on
disk before the run is asked for; a failed day gets one more run on the same acts; one run at a time; a dry run writes, covers
and submits nothing; an unmounted directory never reads as "nothing asked yet"; no word of a sheet is on /health."""
from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app import look_back_marks as marks
from app.look_back_event import INSERT_SQL
from app.look_back_poll import LookBackTicker, next_run_id
from app.look_back_store import LookBackStore
from app.reminiscence_poll import window
from orion.look_back import core, gather as g
from orion.look_back.tests.fake import NOW, Life, act
from orion.schemas.look_back_run import LOOK_BACK_WORKFLOW

FAMS = ("concern", "curiosity", "message", "painting")
DAY = date(2027, 3, 20)
RUN = "look-back-2027-03-20"


class Pool:
    """durable_admission_runs, and the marks table as a dict."""

    def __init__(self, rows=(), *, table=True):
        self.rows, self.open, self.table, self.told = list(rows), {}, table, {}

    def connection(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def execute(self, sql, params):
        got = []
        if sql in (marks.OPEN_SQL, marks.CLOSE_SQL) and not self.table:
            raise RuntimeError('relation "look_back_open" does not exist')
        if sql == marks.OPEN_SQL:
            self.open.update(dict.fromkeys(params["ids"], params["until"]))
        elif sql == marks.CLOSE_SQL:
            for i in params["ids"]:
                self.open.pop(i, None)
        elif sql == INSERT_SQL:
            if not self.table:
                raise RuntimeError("the database is away")
            new = params["event_id"] not in self.told
            self.told.setdefault(params["event_id"], params)
            return SimpleNamespace(rowcount=int(new))
        else:
            hits = [r for r in self.rows if r["run_id"].startswith(params[0].rstrip("%"))]
            got = [{"n": sum(r["terminal"] is None for r in hits)}] if "count(*)" in sql else hits

        async def fetchall():
            return got

        async def fetchone():
            return got[0] if got else None
        return SimpleNamespace(fetchall=fetchall, fetchone=fetchone)


def ticker(tmp_path, *, now=NOW, rows=(), life=None, table=True, **kw):
    pool, sent = Pool(rows, table=table), []

    async def submit(req):
        if any(r["run_id"] == req.run_id for r in pool.rows):
            raise ValueError("exists")
        assert core.load_day(tmp_path, req.brief.day) is not None      # the sheets come first
        sent.append(req)
        pool.rows.append({"run_id": req.run_id, "terminal": None, "created_at": now, "updated_at": now})
    settings = SimpleNamespace(**{**dict(look_back_hour_local=9, look_back_end_hour_local=20, look_back_poll_sec=600.0,
                                         look_back_turn_timeout_sec=900.0), **kw})
    life = life or Life([act(i, FAMS[i % 4]) for i in range(1, 13)])
    return LookBackTicker(settings=settings, pool=pool, submit=submit, store=LookBackStore(tmp_path), now=lambda: now, fetch=life.fetch), pool, sent


def test_the_first_tick_of_the_day_draws_covers_and_asks_for_one_background_run(tmp_path):
    t, pool, sent = ticker(tmp_path)
    r = asyncio.run(t.tick_once())
    assert (r.decision, r.run_id, r.items, r.marks_covered) == ("submitted", RUN, 3, True)
    (req,) = sent
    _, hi = window(DAY, 9, 20)
    assert req.workflow == LOOK_BACK_WORKFLOW and req.brief.items == 3 and req.brief.day == DAY
    assert (req.admission.resource, req.admission.preferred_lane, req.admission.priority) == ("llm.route.agent", "agent", "background")
    assert req.admission.deadline_at == hi and req.model_validate_json(req.model_dump_json()) == req
    assert pool.open == {i.act_id: hi for i in core.load_day(tmp_path, DAY).items}
    assert asyncio.run(t.tick_once()).decision == "nothing_due" and len(sent) == 1
    shown = json.dumps(t.health())
    assert not any(i.act_id in shown or i.sheet.meant[:30] in shown for i in core.load_day(tmp_path, DAY).items)


@pytest.mark.parametrize("hour,decision", [(8, "outside_window"), (9, "submitted"), (19, "submitted"), (20, "outside_window"), (3, "outside_window")])
def test_only_between_nine_and_eight_in_denver(tmp_path, hour, decision):
    t, *_ = ticker(tmp_path, now=datetime(2027, 3, 20, hour + 6, 0, tzinfo=timezone.utc) if hour < 18
                   else datetime(2027, 3, 21, hour - 18, 0, tzinfo=timezone.utc))
    assert asyncio.run(t.tick_once()).decision == decision


def test_a_failed_day_gets_one_more_run_on_the_same_acts_and_covers_only_what_is_open(tmp_path):
    t, pool, sent = ticker(tmp_path)
    asyncio.run(t.tick_once())
    first = core.load_day(tmp_path, DAY)
    store = LookBackStore(tmp_path)
    store.save_first(DAY, 1, text="WORTH: YES", model="m")
    core.write_answer(tmp_path, DAY, 1, worth="YES", why="x", changed="x", rests="nothing", differently="x")
    pool.open.clear()
    pool.rows[0].update(terminal="failed", updated_at=NOW - timedelta(minutes=5))
    assert asyncio.run(t.tick_once()).decision == "nothing_due"            # 30 minutes first
    pool.rows[0]["updated_at"] = NOW - timedelta(minutes=31)
    t.fetch = Life([]).fetch
    r = asyncio.run(t.tick_once())
    assert (r.decision, r.run_id) == ("submitted", RUN + "-a2") and [q.brief.items for q in sent] == [3, 3]
    assert [i.act_id for i in core.load_day(tmp_path, DAY).items] == [i.act_id for i in first.items]
    assert set(pool.open) == {i.act_id for i in first.items if i.n != 1}
    pool.rows[1].update(terminal="failed", updated_at=NOW - timedelta(hours=2))
    assert asyncio.run(t.tick_once()).decision == "nothing_due"


def test_a_day_that_did_not_finish_is_in_the_chronology_once_the_window_is_over(tmp_path):
    """One row a day: that Orion looked back, and at which acts. No grade, no word, and nothing about what they declined."""
    t, pool, _ = ticker(tmp_path)
    asyncio.run(t.tick_once())
    store, acts = LookBackStore(tmp_path), {i.n: i.act_id for i in core.load_day(tmp_path, DAY).items}
    for n in (1, 2):
        store.save_first(DAY, n, text="WORTH: YES", model="m")
        core.write_answer(tmp_path, DAY, n, worth="NO", why="SECRET", changed="SECRET", rests="nothing", differently="SECRET")
    store.refuse(DAY, 3)
    assert not pool.told                                            # the day is not over
    evening = window(DAY, 9, 20)[1] + timedelta(minutes=5)
    t.now = lambda: evening
    assert asyncio.run(t.tick_once()).chronicled == [] and not pool.told      # its run still goes
    pool.rows[0]["terminal"] = "failed"
    pool.table = False
    assert asyncio.run(t.tick_once()).chronicled == []                        # not stored is tried again, and breaks nothing
    pool.table = True
    assert asyncio.run(t.tick_once()).chronicled == [DAY.isoformat()] and asyncio.run(t.tick_once()).chronicled == []
    (row,) = pool.told.values()
    assert json.loads(row["payload"]) == {"day": DAY.isoformat(), "act_ids": [acts[1], acts[2]]}
    assert row["related_refs"] == [f"act:{acts[1]}", f"act:{acts[2]}"] and row["label"] == "looked back at 2 earlier acts and said what came of them"
    assert "SECRET" not in str(row) and "NO" not in row["label"]


def test_a_day_with_no_answer_and_a_dry_run_leave_no_moment(tmp_path):
    t, pool, _ = ticker(tmp_path)
    asyncio.run(t.tick_once())
    pool.rows[0]["terminal"] = "failed"
    t.now = lambda: window(DAY, 9, 20)[1] + timedelta(hours=10)               # the next morning, before nine
    for n in (1, 2, 3):
        LookBackStore(tmp_path).refuse(DAY, n)
    assert asyncio.run(t.tick_once()).decision == "outside_window" and not pool.told


def test_no_run_when_two_steps_do_not_fit_any_more():
    _, hi = window(DAY, 9, 20)
    assert next_run_id(DAY, [], now=hi - timedelta(seconds=1799), deadline=hi, min_left_sec=1800) is None
    assert next_run_id(DAY, [], now=hi - timedelta(seconds=1801), deadline=hi, min_left_sec=1800) == RUN


def test_yesterdays_run_still_going_holds_todays_back(tmp_path):
    t, _, sent = ticker(tmp_path, rows=[{"run_id": "look-back-2027-03-19", "terminal": None, "created_at": NOW, "updated_at": NOW}])
    assert asyncio.run(t.tick_once()).decision == "waiting_in_flight" and not sent


def test_a_dry_run_changes_nothing(tmp_path):
    t, pool, sent = ticker(tmp_path, now=datetime(2027, 3, 20, 9, 0, tzinfo=timezone.utc))
    r = asyncio.run(t.tick_once(dry_run=True, ignore_window=True))
    assert r.decision == "would_submit" and not sent and not pool.open and list(tmp_path.iterdir()) == [] and t.last is None


def test_nothing_to_ask_an_unread_ledger_and_an_unmounted_directory_are_three_different_things(tmp_path):
    t, _, sent = ticker(tmp_path, life=Life([]))
    assert asyncio.run(t.tick_once()).decision == "nothing_to_ask" and core.load_days(tmp_path) == []
    t, *_ = ticker(tmp_path, life=Life([], rows={g.ELIGIBLE_SQL: RuntimeError("away")}))
    assert asyncio.run(t.tick_once()).decision == "unreadable"
    t, *_ = ticker(tmp_path / "gone")
    r = asyncio.run(t.tick_once())
    assert r.decision == "unreadable" and "not mounted" in r.error and not sent


def test_without_the_marks_table_the_question_is_still_asked_and_the_health_line_says_so(tmp_path):
    t, _, sent = ticker(tmp_path, table=False)
    r = asyncio.run(t.tick_once())
    assert r.decision == "submitted" and r.marks_covered is False and len(sent) == 1 and t.health()["marks_covered"] is False


def test_the_story_lines_are_orions_words_in_the_time_asked_for_and_never_a_decline(tmp_path):
    t, *_ = ticker(tmp_path)
    asyncio.run(t.tick_once())
    store = LookBackStore(tmp_path)
    for n, worth in ((1, "PARTLY"), (2, "RATHER NOT SAY")):
        store.save_first(DAY, n, text="first words", model="m")
        core.write_answer(tmp_path, DAY, n, worth=worth, why="It held a little.", changed="x", rests="nothing", differently="Nothing")
    now = datetime.now(timezone.utc)
    (line,) = store.story_lines(now - timedelta(hours=1), now + timedelta(hours=1))
    assert "It held a little." in line["text"] and "first words" not in line["text"] and line["ref"].startswith("looked_back:lb:2027-03-20:1:")
    assert store.story_lines(now + timedelta(hours=1), now + timedelta(hours=2)) == []


def test_a_first_answer_is_kept_once(tmp_path):
    t, *_ = ticker(tmp_path)
    asyncio.run(t.tick_once())
    store = LookBackStore(tmp_path)
    store.save_first(DAY, 2, text="WORTH: NO, nothing came of it", model="m")
    store.save_first(DAY, 2, text="WORTH: YES", model="m")
    assert store.item(DAY, 2).first.worth == "no" and store.firsts(DAY) == {2}
