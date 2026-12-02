"""dream.carry reads Orion's now (#3972), durable-runs' half: the now is read once before hop 0 under
reader_run_ref dream_carry:<run>, its shown_id is checkpointed and carried to finish, hop 0 alone is shown the
items, and finish closes the read with hop 0's grounded cites (or none). The now down -> the carry runs as before."""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from langgraph.checkpoint.memory import InMemorySaver

from test_dream_carry_graph import RUN, CarryWorld, Children, Dream, drive, initial
from app.admitted_graph import AdmissionDeps
from app.dream_carry_graph import DreamCarryDeps, build_dream_carry_graph, finish_detail, now_run_ref
from orion.schemas.temporal_self import TemporalNowV1

AT = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
ITEMS = [("visual_run:vr-1", "painting", "painted a blue porch at dusk"),
         ("office_session:cam0-tr-7", "camera", "Juniper at the desk for 40 min")]


def _now(shown_id="shown-1", items=True, candidates=0, dropped=0):
    return TemporalNowV1.model_validate({
        "reader_organ": "dream", "shown_id": shown_id, "reader_run_ref": f"dream_carry:{RUN}", "since": AT.isoformat(), "as_of": AT.isoformat(),
        "items": [{"event_id": e, "organ": o, "source_kind": "visual_run", "label": lbl, "occurred_at": AT.isoformat()}
                  for e, o, lbl in (ITEMS if items else [])], "candidates": candidates, "dropped_by_total_cap": dropped})


class Now:
    def __init__(self, fail_read=None, fail_close=None):
        self.reads, self.closes = [], []
        self.fail_read, self.fail_close = fail_read, fail_close

    async def read(self, run_id):
        self.reads.append(run_id)
        if self.fail_read:
            raise self.fail_read
        return _now()

    async def close(self, shown_id, cites, ref):
        self.closes.append((shown_id, list(cites), ref))
        if self.fail_close:
            raise self.fail_close
        return {"shown_id": shown_id, "uses": [{"event_id": c} for c in cites]}


def _graph(world, saver, dream, children, now):
    return build_dream_carry_graph(
        DreamCarryDeps(run_step=dream, submit_child=children.submit, child_terminal=children.terminal,
                       read_now=now.read if now else None, close_now=now.close if now else None),
        AdmissionDeps(world.register, world.lease, world.execute, world.release, world.event,
                      now=lambda: world.now, max_attempts=1, retry_base_seconds=30.0, retry_max_seconds=300.0,
                      guard=world.guard), saver)


def _run(dream, now, children=None, hops=6):
    async def go():
        world, saver = CarryWorld(), InMemorySaver()
        g = _graph(world, saver, dream, children or Children(), now)
        return await drive(g, world, initial(world, hops=hops))
    return asyncio.run(go())


def test_hop_zero_is_shown_the_now_and_finish_closes_with_its_grounded_cites():
    now = Now()
    dream = Dream(text=[("done", {"now_cites": ["visual_run:vr-1"]})])
    result = _run(dream, now)
    assert result["status"] == "completed"
    assert now.reads == [RUN]          # read once, before hop 0
    texts = [r for r in dream.calls if r.step == "text"]
    assert [i.event_id for i in texts[0].now] == ["visual_run:vr-1", "office_session:cam0-tr-7"]
    assert all(not r.now for r in texts[1:])           # later hops are not shown it
    assert result["now_shown_id"] == "shown-1"          # carried across steps in the checkpoint
    assert now.closes == [("shown-1", ["visual_run:vr-1"], now_run_ref(RUN))]
    assert now_run_ref(RUN) == f"dream_carry:{RUN}"
    detail = finish_detail(result)
    assert detail["now_closed"] is True and detail["now_cites"] == ["visual_run:vr-1"] and detail["now_shown"] == 2


def test_finish_closes_the_read_with_zero_cites():
    now = Now()
    result = _run(Dream(), now)
    assert result["status"] == "completed"
    assert now.closes == [("shown-1", [], now_run_ref(RUN))]
    assert result["now_closed"] is True


def test_a_cite_that_was_not_shown_is_never_posted():
    now = Now()
    dream = Dream(text=[("done", {"now_cites": ["made-up:1", "office_session:cam0-tr-7"]})])
    _run(dream, now)
    assert now.closes == [("shown-1", ["office_session:cam0-tr-7"], now_run_ref(RUN))]


def test_now_endpoint_down_the_carry_still_runs_and_nothing_is_closed():
    now = Now(fail_read=ConnectionError("durable-runs now route down"))
    dream = Dream()
    result = _run(dream, now)
    assert result["status"] == "completed" and len(result["hops"]) == 6
    assert result["now_status"] == "unavailable" and not result.get("now_shown_id")
    assert all(not r.now for r in dream.calls if r.step == "text")
    assert now.closes == []


def test_a_failed_close_never_fails_the_run():
    now = Now(fail_close=RuntimeError("use endpoint 500"))
    result = _run(Dream(), now)
    assert result["status"] == "completed" and result["dream_id"] == "dream-42"
    assert not result.get("now_closed") and "use endpoint 500" in result["now_close_error"]


def test_a_terminal_finish_still_closes_a_read_hop_zero_answered():
    now = Now()
    dream = Dream(text=[("done", {"now_cites": ["visual_run:vr-1"]})], finish=[("terminal", {"reason": "bad"})])
    result = _run(dream, now)
    assert result["status"] == "failed"
    assert now.closes == [("shown-1", ["visual_run:vr-1"], now_run_ref(RUN))]


def test_a_carry_already_past_its_deadline_reads_nothing():
    async def go():
        world, saver = CarryWorld(), InMemorySaver()
        now = Now()
        g = _graph(world, saver, Dream(), Children(), now)
        state = initial(world)
        world.now = world.now + timedelta(hours=5)
        await drive(g, world, state)
        return now
    assert asyncio.run(go()).reads == []


def test_a_read_whose_opening_hop_never_came_back_stays_open():
    """Zero hops (story fallback): the model never answered having seen the now, so the read is offered again."""
    now = Now()
    dream = Dream(text=[("terminal", {"reason": "refused"})])
    result = _run(dream, now)
    assert result["status"] == "completed" and result["dream_id"].startswith("story-fallback:")
    assert now.reads == [RUN] and now.closes == []


def test_flag_off_reads_nothing():
    dream = Dream()
    result = _run(dream, None)
    assert result["status"] == "completed" and "now_status" not in result
    assert all(not r.now for r in dream.calls if r.step == "text")


def _runtime(enabled=True, last=None):
    from types import SimpleNamespace

    return SimpleNamespace(settings=SimpleNamespace(dream_carry_now_enabled=enabled), now=lambda: AT, pool=object())


def _mock_http(monkeypatch, seen):
    import httpx

    def handler(request):
        seen.append(request)
        if request.method == "GET":
            return httpx.Response(200, json=_now().model_dump(mode="json"))
        return httpx.Response(200, json={"shown_id": "shown-1", "uses": []})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


def test_runtime_wiring_follows_the_flag_and_reads_as_an_inspection_read(monkeypatch):
    """The wired read names the carry (dream_carry:<run>) and passes since=, so the server stores it with
    advances_cursor=false: a carry never moves the dream organ's cursor, which dream.day reads from."""
    from app import dream_day_store as store
    from app.admission_runtime import AdmissionRuntime
    from app.dream_carry_graph import NOW_LOOKBACK

    async def no_last(pool):
        return None

    monkeypatch.setattr(store, "last_dream_read", no_last)
    on = AdmissionRuntime._carry_now_deps(_runtime())
    assert set(on) == {"read_now", "close_now"} and AdmissionRuntime._carry_now_deps(_runtime(False)) == {}
    seen = []
    _mock_http(monkeypatch, seen)
    assert asyncio.run(on["read_now"](RUN)).shown_id == "shown-1"
    params = dict(seen[0].url.params)
    assert params["organ"] == "dream" and params["run_ref"] == f"dream_carry:{RUN}"
    assert datetime.fromisoformat(params["since"]) == AT - NOW_LOOKBACK
    asyncio.run(on["close_now"]("shown-1", [], now_run_ref(RUN)))
    assert seen[1].method == "POST" and seen[1].url.path == "/temporal-self/now/use"


def test_a_carry_reads_from_the_previous_closed_dream_read(monkeypatch):
    """Orion's review q7: consecutive carries must not be shown the same top items. since = the later of 24 h ago
    and the dream organ's newest closed read (a carry's or the day dream's); a store failure falls back to the 24 h window."""
    from app import dream_day_store as store
    from app.admission_runtime import AdmissionRuntime
    from app.dream_carry_graph import NOW_LOOKBACK

    last = AT - timedelta(hours=7)

    async def recent(pool):
        return last

    async def broken(pool):
        raise RuntimeError("db down")

    seen = []
    _mock_http(monkeypatch, seen)
    monkeypatch.setattr(store, "last_dream_read", recent)
    asyncio.run(AdmissionRuntime._carry_now_deps(_runtime())["read_now"](RUN))
    assert datetime.fromisoformat(dict(seen[-1].url.params)["since"]) == last
    monkeypatch.setattr(store, "last_dream_read", broken)
    asyncio.run(AdmissionRuntime._carry_now_deps(_runtime())["read_now"](RUN))
    assert datetime.fromisoformat(dict(seen[-1].url.params)["since"]) == AT - NOW_LOOKBACK


def test_an_old_orion_dream_refusing_the_now_costs_no_carry():
    """Orion's review q1: durable-runs deployed before orion-dream. The old orion-dream answers hop 0 terminal
    (invalid_request, extra field `now`). The carry asks for hop 0 again without the now and makes every hop; the
    read is never closed (its model never saw it)."""
    now = Now()
    refusal = ("terminal", {"reason": "invalid_request: 1 validation error for DreamCarryStepRequestV1\nnow\n  "
                                      "Extra inputs are not permitted"})
    dream = Dream(text=[refusal, ("done", {})])
    result = _run(dream, now)
    assert result["status"] == "completed" and len(result["hops"]) == 6 and result["dream_id"] == "dream-42"
    hop0 = [r for r in dream.calls if r.step == "text" and r.hop_index == 0]
    assert len(hop0) == 2 and hop0[0].now and not hop0[1].now
    assert "now" in hop0[0].model_dump(mode="json") and "now" not in hop0[1].model_dump(mode="json")  # the wire
    assert result["now_status"] == "refused" and now.closes == []


def test_an_invalid_request_not_about_the_now_still_stops():
    now = Now()
    dream = Dream(text=[("terminal", {"reason": "invalid_request: 1 validation error for brief.hops"})])
    _run(dream, now)
    assert len([r for r in dream.calls if r.step == "text"]) == 1


def test_a_terminal_hop_zero_for_another_reason_still_stops():
    now = Now()
    dream = Dream(text=[("terminal", {"reason": "reply_unparseable x3 at hop 0"})])
    result = _run(dream, now)
    assert len([r for r in dream.calls if r.step == "text"]) == 1 and now.closes == []


def test_the_day_dream_read_still_uses_its_cursor(monkeypatch):
    """dream.day's read is unchanged: no since=, so it reads from (and its close moves) the dream organ's cursor."""
    import httpx

    from app import dream_day_store as store

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=_now().model_dump(mode="json"))

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    asyncio.run(store.read_now("dream-day-2026-11-30"))
    params = dict(seen[0].url.params)
    assert "since" not in params and params["run_ref"] == "dream_day:dream-day-2026-11-30"


def test_settings_ship_the_flag_on():
    from app.settings import Settings

    assert Settings.model_fields["dream_carry_now_enabled"].default is True
    env = (Path(__file__).parents[1] / ".env_example").read_text()
    assert "DREAM_CARRY_NOW_ENABLED=true" in env


def test_last_dream_read_reads_only_closed_dream_reads():
    from app import dream_day_store as store

    seen = []

    class Conn:
        async def execute(self, sql, params):
            seen.append((sql, params))

            class R:
                async def fetchone(self_inner):
                    return {"at": datetime(2026, 12, 1, 7, 0)}
            return R()

    class Pool:
        def connection(self):
            class Ctx:
                async def __aenter__(self_inner):
                    return Conn()

                async def __aexit__(self_inner, *a):
                    return False
            return Ctx()

    at = asyncio.run(store.last_dream_read(Pool()))
    assert at == datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
    sql, params = seen[0]
    assert "closed_at IS NOT NULL" in sql and "reader_organ = %(o)s" in sql and params == {"o": "dream"}
    # both dream readers, and only them (a future dream-organ probe must not move the carry's floor)
    assert "'dream!_day:%%' ESCAPE '!'" in sql and "'dream!_carry:%%' ESCAPE '!'" in sql
    assert "cardinality(event_ids) > 0" in sql   # an empty read never moves the floor


class EmptyNow(Now):
    async def read(self, run_id):
        self.reads.append(run_id)
        return _now(items=False, candidates=5)


def test_a_read_that_showed_nothing_is_never_closed():
    """Orion's review round 3: an empty now is not "read and cited nothing" and must not move any floor."""
    now = EmptyNow()
    dream = Dream()
    result = _run(dream, now)
    assert result["status"] == "completed" and len(result["hops"]) == 6
    assert result["now_status"] == "empty" and now.closes == []
    assert all(not r.now for r in dream.calls if r.step == "text")
    detail = finish_detail(result)
    assert detail["now_status"] == "empty" and detail["now_candidates"] == 5 and detail["now_dropped"] == 5


def test_run_detail_says_how_many_of_how_many_were_shown():
    class Many(Now):
        async def read(self, run_id):
            self.reads.append(run_id)
            return _now(candidates=37, dropped=10)   # build_now's caps alone undercount: the store cut the rest

    result = _run(Dream(), Many())
    detail = finish_detail(result)
    assert detail["now_shown"] == 2 and detail["now_candidates"] == 37 and detail["now_dropped"] == 35
