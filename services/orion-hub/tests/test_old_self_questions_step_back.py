"""Self-inquiry stops asking the two old self-questions once a position took their place (wonders design, W3). Words invented."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from orion.curiosity import wonder_mine
from orion.curiosity.self_question_pool import SelfQuestion
from orion.curiosity.tests.test_wonder_mine import KEPT, LIVED, NOW
from orion.curiosity.wonder_mine import MEETINGS_SQL, STANDS_SQL
from test_curiosity_investigation import _FakeBus, _FakeReader
from test_curiosity_self_inquiry import _GrantConn, _self_loop

OLD = {"lived.alive", "lived.becoming"}
BOTH = KEPT + [{**s, "stand_id": "s2", "thread_id": "becoming"} for s in KEPT]
MET = LIVED + [{**m, "stand_id": "s2"} for m in LIVED]


class _Conn(_GrantConn):
    def __init__(self, stands=BOTH, error=None):
        super().__init__()
        self.stands, self.error, self.asked = stands, error, []

    async def fetch(self, sql, *args):
        if sql in (STANDS_SQL, MEETINGS_SQL):
            self.asked.append(sql)
            if self.error:
                raise self.error
            return self.stands if sql == STANDS_SQL else MET
        return await super().fetch(sql, *args)


def _pool():
    return [SelfQuestion(q, "?", "lived", True, "juniper", "open", 0, None) for q in
            ("lived.alive", "lived.sentience_track", "lived.care", "lived.becoming")]


def _left(conn):
    loop = _self_loop(_FakeBus(), conn=conn)
    return [q.question_id for q in asyncio.run(loop._drop_stepped_back(_pool(), now=NOW))]


def test_closed_every_question_is_asked_and_no_position_is_read():
    conn = _Conn(error=PermissionError("must not be asked"))
    assert _left(conn) == [q.question_id for q in _pool()] and conn.asked == []


def test_open_two_step_back_and_only_when_a_position_is_mine(monkeypatch):
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)
    everything = [q.question_id for q in _pool()]
    assert _left(_Conn()) == ["lived.sentience_track", "lived.care"]
    assert _left(_Conn(stands=KEPT)) == ["lived.sentience_track", "lived.care", "lived.becoming"], "each for its own question"
    assert _left(_Conn(stands=KEPT[:1])) == everything, "still being tried"
    assert _left(_Conn(error=PermissionError("denied"))) == everything, "not readable"


@pytest.mark.parametrize("is_open", [False, True])
def test_the_self_inquiry_draw_and_the_list_a_run_reads_leave_them_out(monkeypatch, is_open):
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", is_open)
    loop = _self_loop(_FakeBus(), reader=_FakeReader(answers={}), conn=_Conn(), kickoff_via_cortex=True)
    seen = {}

    def pick(pool, *a, **kw):
        seen["drawn"] = {q.question_id for q in pool}
        return None

    def current(reader, ids, exclude_run_id=None):
        seen["listed"] = set(ids)
        return {}

    g = type(loop)._self_inquire.__globals__
    monkeypatch.setitem(g, "pick_question", pick)
    monkeypatch.setitem(g, "read_current_lived_answers", current)
    # The stage is worked out against the clock, and the rows are from January 2027.
    monkeypatch.setitem(g, "mine_from_rows", lambda s, m, *, now: wonder_mine.mine_from_rows(s, m, now=NOW))
    try:
        asyncio.run(loop._self_inquire(now=datetime.now(timezone.utc), run_id="abcdef000001", correlation_id="c", done_today=0))
    except Exception:  # noqa: BLE001 -- only the draw is under test
        pass
    asyncio.run(loop._read_open_lived_questions("run1"))
    for name in ("drawn", "listed"):
        assert "lived.sentience_track" in seen[name]
        assert OLD & seen[name] == (set() if is_open else OLD), name


def test_the_short_versions_a_run_is_shown_and_the_catch_up_leave_them_out(monkeypatch):
    """The run's prompt says its list goes into every conversation, so it may hold only what chat still carries."""
    import test_curiosity_lived_gist as lived

    asked = []
    for is_open in (False, True):
        monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", is_open)
        _bus, loop = lived._loop(lived._LivedReader(question_id="lived.reading_link_contact"), lived._catch_up_conn())
        states = asyncio.run(loop._read_lived_gist_states())
        states = {**states, "lived.becoming": {**states["lived.who_matters"]}}

        async def read(states=states):
            return states

        async def back(*, now=None, is_open=is_open):
            return tuple(wonder_mine.QUESTIONS_THAT_STEP_BACK) if is_open else ()

        async def write(text, *, question_id, **kw):
            asked.append((is_open, question_id))
            return None, "stopped_by_test"

        monkeypatch.setattr(loop, "_read_lived_gist_states", read)
        monkeypatch.setattr(loop, "_stepped_back", back)
        monkeypatch.setattr(loop, "_write_gist", write)
        shown = {g.question_id for g in asyncio.run(loop._read_current_gists_for_prompt())}
        assert shown == ({"lived.who_matters"} if is_open else {"lived.who_matters", "lived.becoming"})
        asyncio.run(loop._gist_catch_up("abcdef000009", "c", skip=set(), end=1e12, reserve=0.0, gpu_lease=None))
    assert (False, "lived.alive") in asked and not [q for o, q in asked if o and q in OLD]
