"""The Prime tick opens a project concern, and skips that read when the kill switch is off."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.prime_loop import (
    _ACTIVE_PROJECTS_SQL_BARE,
    _active_project_rows,
    _fetch_active_projects,
)
from orion.dig.project import ENABLED_ENV
from orion.prime.project_concerns import ACTIVE_PROJECTS_SQL
from orion.prime.state import PrimeStateV1
from orion.prime.thought import _concern_line
from test_prime_loop import T0, runtime

PID = "proj_aaaaaaaaaaaa"
ROW = {"project_id": PID, "title": "Ridge map", "why": "the next ridge is unmapped", "status": "active"}


def test_an_empty_dsn_reads_no_projects():
    assert _active_project_rows("") == []


def test_active_project_read_passes_the_latest_step_time_and_falls_back_without_the_table():
    assert "last_step_closed_at" in ACTIVE_PROJECTS_SQL
    assert "orion_project_step" in ACTIVE_PROJECTS_SQL
    # The daily cap counts attempts, so the read carries this project's newest step closes, not only the latest.
    assert "recent_step_closed_at" in ACTIVE_PROJECTS_SQL and "array_agg" in ACTIVE_PROJECTS_SQL

    class _Cur:
        def __init__(self):
            self.sqls = []

        def execute(self, sql):
            self.sqls.append(sql)
            if "orion_project_step" in sql:
                raise RuntimeError('relation "orion_project_step" does not exist')

        def fetchall(self):
            return [{"project_id": PID, "title": "Ridge map", "why": "w", "status": "active"}]

    cur = _Cur()
    rows = _fetch_active_projects(cur)
    assert rows == [{"project_id": PID, "title": "Ridge map", "why": "w", "status": "active"}]
    assert len(cur.sqls) == 2 and "orion_project_step" not in cur.sqls[1]
    assert "active_slot" not in _ACTIVE_PROJECTS_SQL_BARE
    assert "active_slot" not in cur.sqls[1]
    assert "ORDER BY opened_at ASC" in _ACTIVE_PROJECTS_SQL_BARE


def test_a_missing_column_is_not_read_as_a_missing_table():
    """The bare read has no daily cap, so it must not stand in for a table that only lacks migration v5."""
    sqls = []

    class _Cur:
        def execute(self, sql):
            sqls.append(sql)
            if "review_verdict" in sql:
                raise RuntimeError('column r.review_verdict does not exist\n'
                                   "LINE 1: ...SELECT r.review_verdict FROM orion_project_step r")

        def fetchall(self):
            return [ROW]

    with pytest.raises(RuntimeError, match="review_verdict"):
        _fetch_active_projects(_Cur())
    assert len(sqls) == 1


def test_prime_sees_a_standing_stop_on_the_concern_it_may_take_on(monkeypatch, caplog):
    """Issue #5272: a project whose newest review said stop was offered again without a word of it."""
    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.state = PrimeStateV1()
    now = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    rt.read_active_projects = lambda: [
        {**ROW, "last_verdict": "stop", "last_verdict_at": datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)}]
    with caplog.at_level("INFO"):
        asyncio.run(rt._open_project_concerns(now))
    [held] = rt.state.concerns
    assert f"said_stop={held.concern_id}" in caplog.text
    line = _concern_line(held, now, take_on=True)
    assert ("Ridge map (my review of 2026-11-02 said stop; my own judgement, not checked): "
            "the next ridge is unmapped") in line
    assert "you can take this on" in line  # said, not blocked


def test_upkeep_opens_a_concern_for_an_active_project(monkeypatch):
    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.state = PrimeStateV1()
    seen = {"n": 0}

    def read():
        seen["n"] += 1
        return [ROW]

    rt.read_active_projects = read
    asyncio.run(rt._upkeep())
    assert seen["n"] == 1
    assert [c.event_ref for c in rt.state.concerns] == [f"project:{PID}"]
    assert "Ridge map" in rt.state.concerns[0].text


def test_upkeep_skips_the_opener_when_the_switch_is_off(monkeypatch):
    monkeypatch.setenv(ENABLED_ENV, "off")
    rt = runtime(answer={})
    rt.state = PrimeStateV1()

    def read():
        raise AssertionError("the opener read projects while the switch was off")

    rt.read_active_projects = read
    asyncio.run(rt._upkeep())
    assert rt.state.concerns == []


def test_opener_counts_a_failed_project_intention_closed_today(monkeypatch):
    """The tick passes intentions.done into the daily cap, not only step rows."""
    from orion.prime.intention import PrimeIntentionDoneV1, PrimeIntentionsStateV1
    from orion.prime.project_concerns import concern_id_for

    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    rt.state = PrimeStateV1()
    rt.read_active_projects = lambda: [ROW]
    now = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)
    rt.intentions = PrimeIntentionsStateV1(done=[PrimeIntentionDoneV1(
        concern_id=concern_id_for(PID, now, set()), source="project_step", outcome="not_carried",
        taken_at=now, closed_at=now, act_id="act-1",
    )])
    asyncio.run(rt._open_project_concerns(now))
    assert rt.state.concerns == []


def test_the_tick_opens_a_second_attempt_when_the_key_says_two(monkeypatch):
    """issue #4524: PRIME_PROJECT_ATTEMPTS_PER_DAY is the number. Settings ships 2; the tick passes it down."""
    from datetime import timedelta

    from app.settings import Settings
    from orion.prime.intention import PrimeIntentionDoneV1, PrimeIntentionsStateV1
    from orion.prime.project_concerns import (
        DEFAULT_ATTEMPTS_PER_DAY,
        MAX_ATTEMPTS_PER_DAY,
        STEP_WINDOW,
        concern_id_for,
    )

    bounds = Settings.model_fields["PRIME_PROJECT_ATTEMPTS_PER_DAY"].metadata
    # The ceiling the service accepts is the ceiling the organ can count, so the two cannot drift apart.
    assert [b.le for b in bounds if hasattr(b, "le")] == [MAX_ATTEMPTS_PER_DAY] == [STEP_WINDOW]
    assert [b.ge for b in bounds if hasattr(b, "ge")] == [1]
    assert Settings.model_fields["PRIME_PROJECT_ATTEMPTS_PER_DAY"].default == 2
    assert DEFAULT_ATTEMPTS_PER_DAY == 1                                     # the pace before the key existed

    monkeypatch.setenv(ENABLED_ENV, "true")
    now = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)
    first = PrimeIntentionDoneV1(concern_id=concern_id_for(PID, now, set()), source="project_step",
                                 outcome="carried", taken_at=now, closed_at=now, act_id="act-1")
    second = PrimeIntentionDoneV1(
        concern_id=concern_id_for(PID, now + timedelta(minutes=1), {first.concern_id}),
        source="project_step", outcome="carried", taken_at=now, closed_at=now, act_id="act-2")

    def tick(cap, done):
        rt = runtime(answer={})
        rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True,
                                  "PRIME_PROJECT_ATTEMPTS_PER_DAY": cap})
        rt.state = PrimeStateV1()
        rt.read_active_projects = lambda: [ROW]
        rt.intentions = PrimeIntentionsStateV1(done=done)
        asyncio.run(rt._open_project_concerns(now))
        return [c.event_ref for c in rt.state.concerns]

    assert tick(1, [first]) == []                      # one attempt used up the day, as before
    assert tick(2, [first]) == [f"project:{PID}"]      # the shipped cap: a second attempt opens today
    assert tick(2, [first, second]) == []              # and both are spent
    assert tick(None, [first]) == []                   # no number in settings is not a free pass: the old pace


def test_the_tick_frees_a_project_stuck_on_an_id_already_carried_out(monkeypatch):
    """Issue #5263, live 2026-12-16: the held concern's id was carried on 12-11, so every take-on was refused."""
    from datetime import timedelta

    from orion.prime.intention import PrimeIntentionDoneV1, PrimeIntentionsStateV1, take_on_refusal
    from orion.prime.project_concerns import concern_ids_for
    from orion.prime.state import PrimeConcernV1

    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    rt.read_active_projects = lambda: [ROW]
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    old_ids = sorted(concern_ids_for(PID))
    rt.intentions = PrimeIntentionsStateV1(done=[PrimeIntentionDoneV1(
        concern_id=cid, source="project_step", outcome="carried", taken_at=now - timedelta(days=4),
        closed_at=now - timedelta(days=4), act_id=f"act-{cid}") for cid in old_ids[:30]])
    stuck = PrimeConcernV1(concern_id=old_ids[0], text="Ridge map", event_ref=f"project:{PID}",
                           opened_at=now - timedelta(hours=12), last_evidence_at=now - timedelta(hours=12))
    rt.state = PrimeStateV1(concerns=[stuck])
    assert take_on_refusal(old_ids[0], rt.state, rt.intentions, now, enabled=True) is not None
    asyncio.run(rt._open_project_concerns(now))
    [fresh] = rt.state.concerns
    assert fresh.concern_id not in old_ids and fresh.event_ref == f"project:{PID}"
    assert take_on_refusal(fresh.concern_id, rt.state, rt.intentions, now, enabled=True) is None


def test_the_tick_never_mints_an_id_that_was_already_carried_out(monkeypatch):
    from datetime import timedelta

    from orion.prime.intention import PrimeIntentionDoneV1, PrimeIntentionsStateV1
    from orion.prime.project_concerns import concern_id_for

    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    rt.state = PrimeStateV1()
    rt.read_active_projects = lambda: [ROW]
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    carried = concern_id_for(PID, now, set())
    rt.intentions = PrimeIntentionsStateV1(done=[PrimeIntentionDoneV1(
        concern_id=carried, source="project_step", outcome="carried", taken_at=now - timedelta(days=4),
        closed_at=now - timedelta(days=4), act_id="act-1")])
    asyncio.run(rt._open_project_concerns(now))
    [fresh] = rt.state.concerns
    assert fresh.concern_id != carried


def test_a_take_on_act_outlives_the_run_it_orders(monkeypatch):
    """The run's deadline counts from the order, so the act's must too: the concern here is 3 days old."""
    from datetime import timedelta

    from orion.prime.state import PrimeConcernV1

    rt = runtime(answer={})
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    cid = "0123456789abcdef"
    rt.state = PrimeStateV1(concerns=[PrimeConcernV1(
        concern_id=cid, text="Ridge map", event_ref=f"project:{PID}", opened_at=now - timedelta(days=3),
        last_evidence_at=now)])

    async def opened(*_a, **_k):
        return True

    async def ordered(*_a, **_k):
        return None

    monkeypatch.setattr(rt, "_open", opened)
    monkeypatch.setattr(rt, "_order_intention", ordered)
    move = SimpleNamespace(concern_id=cid, not_before=None, why="the next ridge")
    asyncio.run(rt._take_on(move, thought_id="t", now=now))
    [op] = rt.intentions.open
    assert op.horizon_at == now + timedelta(days=7)
    assert op.act_horizon_sec == timedelta(days=7, hours=1).total_seconds()


def test_two_active_projects_seat_one_concern(monkeypatch):
    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.state = PrimeStateV1()
    rt.read_active_projects = lambda: [
        ROW,
        {**ROW, "project_id": "proj_bbbbbbbbbbbb", "title": "Other ridge"},
    ]
    rt.read_project_ideas = lambda: []
    asyncio.run(rt._open_project_concerns(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)))
    assert len(rt.state.concerns) == 1 and rt.state.waiting == []
    assert rt.state.concerns[0].event_ref.startswith("project:")


def test_one_idea_and_no_project_seats_the_choosing_turn(monkeypatch):
    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.state = PrimeStateV1()
    rt.read_active_projects = lambda: []
    born = datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc)
    rt.read_project_ideas = lambda: [{"idea_id": "idea_aaaaaaaaaaaa", "title": "Ridge", "created_at": born}]
    asyncio.run(rt._open_project_concerns(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)))
    assert [c.event_ref for c in rt.state.concerns] == ["project_choice:1"]


def test_an_unread_shelf_is_not_treated_as_an_empty_one(monkeypatch):
    from datetime import timedelta

    from orion.prime.project_choice import CHOICE_KEY, ChoiceClockV1

    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.state = PrimeStateV1()
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    born = now - timedelta(days=2)
    rt.bus.redis.kv[CHOICE_KEY] = ChoiceClockV1(trigger_since=born).model_dump_json()
    rt.read_active_projects = lambda: []

    def unread():
        raise RuntimeError("permission denied for table orion_project_idea")

    rt.read_project_ideas = unread
    asyncio.run(rt._open_project_concerns(now))
    assert rt.state.concerns == []
    saved = ChoiceClockV1.model_validate_json(rt.bus.redis.kv[CHOICE_KEY])
    assert saved.trigger_since == born


def test_an_unread_clock_is_not_replaced_with_a_fresh_one(monkeypatch):
    """A failed Redis read must not start the 7-day wait over, and must not seat a choice."""
    from datetime import timedelta

    from orion.prime.project_choice import CHOICE_KEY, ChoiceClockV1

    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.state = PrimeStateV1()
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    quiet = ChoiceClockV1(quiet_until=now + timedelta(days=3), nothing_at=now - timedelta(days=4),
                          active_at_nothing=0, trigger_since=None)
    stored = quiet.model_dump_json()
    rt.bus.redis.kv[CHOICE_KEY] = stored
    rt.read_active_projects = lambda: []
    rt.read_project_ideas = lambda: [{"idea_id": "idea_aaaaaaaaaaaa", "created_at": now - timedelta(days=8)}]

    async def boom(_key):
        raise RuntimeError("redis down")

    rt.bus.redis.get = boom
    asyncio.run(rt._open_project_concerns(now))
    assert rt.state.concerns == []
    assert rt.bus.redis.kv[CHOICE_KEY] == stored


def test_an_empty_shelf_seats_no_choice(monkeypatch):
    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.state = PrimeStateV1()
    rt.read_active_projects = lambda: []
    rt.read_project_ideas = lambda: []
    asyncio.run(rt._open_project_concerns(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)))
    assert rt.state.concerns == []


def test_a_held_project_still_gets_the_weekly_backstop(monkeypatch):
    """The one family slot is full, so the choice is not seated. The 7-day backstop orders it anyway."""
    from datetime import timedelta

    from orion.prime.project_choice import CHOICE_KEY, ChoiceClockV1
    from orion.prime.state import PrimeConcernV1

    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    held = PrimeConcernV1(
        concern_id="0123456789abcdef", text="Ridge map", event_ref=f"project:{PID}",
        opened_at=now - timedelta(hours=1), last_evidence_at=now)
    rt.state = PrimeStateV1(concerns=[held])
    rt.read_active_projects = lambda: [ROW]
    born = now - timedelta(days=8)
    rt.read_project_ideas = lambda: [{"idea_id": "idea_aaaaaaaaaaaa", "created_at": born}]
    rt.bus.redis.kv[CHOICE_KEY] = ChoiceClockV1(trigger_since=born).model_dump_json()

    async def opened(*_a, **_k):
        return True

    async def ordered(*_a, **_k):
        return None

    monkeypatch.setattr(rt, "_open", opened)
    monkeypatch.setattr(rt, "_order_intention", ordered)
    asyncio.run(rt._open_project_concerns(now))
    assert [c.event_ref for c in rt.state.concerns] == [f"project:{PID}"]
    [op] = rt.intentions.open
    assert op.thought_id == "backstop"
    assert op.event_ref == "project_choice:1"
    assert op.source == "project_choice"
    saved = ChoiceClockV1.model_validate_json(rt.bus.redis.kv[CHOICE_KEY])
    assert saved.turn_open is True


def test_an_open_choosing_turn_is_not_ordered_again(monkeypatch):
    from datetime import timedelta

    from orion.prime.intention import PrimeIntentionOpenV1, PrimeIntentionsStateV1
    from orion.prime.project_choice import CHOICE_KEY, ChoiceClockV1

    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    rt.state = PrimeStateV1()
    rt.read_active_projects = lambda: []
    rt.read_project_ideas = lambda: [{"idea_id": "idea_aaaaaaaaaaaa", "created_at": now - timedelta(days=8)}]
    rt.intentions = PrimeIntentionsStateV1(open=[PrimeIntentionOpenV1(
        concern_id="fedcba9876543210", event_ref="project_choice:1", source="project_choice",
        why="the shelf has waited 7 days", thought_id="backstop", act_id="act-1",
        act_horizon_sec=3600, taken_at=now - timedelta(days=1), horizon_at=now + timedelta(days=6),
        run_id="run-1", correlation_id="corr-1")])
    rt.bus.redis.kv[CHOICE_KEY] = ChoiceClockV1(trigger_since=now - timedelta(days=8)).model_dump_json()

    async def opened(*_a, **_k):
        raise AssertionError("a second choosing turn was ordered")

    monkeypatch.setattr(rt, "_open", opened)
    asyncio.run(rt._open_project_concerns(now))
    assert len(rt.intentions.open) == 1
    assert rt.state.concerns == []
    saved = ChoiceClockV1.model_validate_json(rt.bus.redis.kv[CHOICE_KEY])
    assert saved.turn_open is True


def test_taking_the_choice_on_marks_the_turn_open(monkeypatch):
    from datetime import timedelta

    from orion.prime.project_choice import CHOICE_KEY, ChoiceClockV1
    from orion.prime.state import PrimeConcernV1

    rt = runtime(answer={})
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    cid = "0123456789abcdef"
    rt.state = PrimeStateV1(concerns=[PrimeConcernV1(
        concern_id=cid, text="one idea on the shelf", event_ref="project_choice:1",
        opened_at=now, last_evidence_at=now)])
    rt.bus.redis.kv[CHOICE_KEY] = ChoiceClockV1(trigger_since=now - timedelta(days=8)).model_dump_json()

    async def opened(*_a, **_k):
        return True

    async def ordered(*_a, **_k):
        return None

    monkeypatch.setattr(rt, "_open", opened)
    monkeypatch.setattr(rt, "_order_intention", ordered)
    asyncio.run(rt._take_on(SimpleNamespace(concern_id=cid, not_before=None, why="pick one"),
                            thought_id="thought-1", now=now))
    saved = ChoiceClockV1.model_validate_json(rt.bus.redis.kv[CHOICE_KEY])
    assert saved.turn_open is True
    assert rt.intentions.open[0].source == "project_choice"


def test_no_second_choosing_turn_while_the_last_ones_run_may_still_work(monkeypatch):
    from datetime import timedelta

    from orion.prime import intention as it
    from orion.prime.project_choice import CHOICE_KEY, ChoiceClockV1
    from orion.prime.state import PrimeConcernV1

    monkeypatch.setenv(ENABLED_ENV, "true")
    rt = runtime(answer={})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    until = now + timedelta(hours=1)
    first, second = (PrimeConcernV1(concern_id=c * 16, text="an idea", event_ref=f"project_choice:{n}", opened_at=now,
                                    last_evidence_at=now) for c, n in (("a", 1), ("b", 2)))
    st = it.take_on(it.PrimeIntentionsStateV1(), first, why="w", thought_id="t", horizon_sec=3600, not_before=None, now=now,
                    act=it.make_act(first.concern_id, source="project_choice", horizon_sec=3600))
    rt.intentions = it.finish(st, st.open[0], outcome="let_go", note="x", now=now, cancel_until=until)
    rt.state = PrimeStateV1()
    rt.read_active_projects = lambda: []
    rt.read_project_ideas = lambda: [{"idea_id": "idea_aaaaaaaaaaaa", "created_at": now - timedelta(days=8)}]
    rt.bus.redis.kv[CHOICE_KEY] = ChoiceClockV1(trigger_since=now - timedelta(days=8)).model_dump_json()
    opened = []

    async def record(act, *_a, **_k):
        opened.append(act)
        return True

    async def ordered(*_a, **_k):
        return None

    monkeypatch.setattr(rt, "_open", record)
    monkeypatch.setattr(rt, "_order_intention", ordered)
    asyncio.run(rt._open_project_concerns(now))
    assert rt.state.concerns == [] and opened == []             # not seated, and the weekly backstop orders none
    assert ChoiceClockV1.model_validate_json(rt.bus.redis.kv[CHOICE_KEY]).turn_open is False     # nothing would close it again
    move = SimpleNamespace(concern_id=second.concern_id, not_before=None, why="pick one")
    rt.state = PrimeStateV1(concerns=[second])                  # one already held cannot start either, and Prime is told
    asyncio.run(rt._take_on(move, thought_id="t2", now=now))
    assert opened == [] and any("my last choosing turn was told to stop" in x for x in rt.state.recent_outcomes)
    asyncio.run(rt._take_on(move, thought_id="t3", now=until))
    assert len(opened) == 1 and rt.intentions.open[0].concern_id == second.concern_id
