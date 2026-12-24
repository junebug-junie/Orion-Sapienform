"""Gated debug lanes through the real runtime (orion/gpu_pool/debug_lane.py): who gets in, who is kept out, and when the
lane goes back to Orion's work."""
from __future__ import annotations

import json
import re
import uuid
from datetime import timedelta
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.controller_alert import build_debug_request
from app.runtime import PoolRuntime
from app.store import MemoryStore
from orion.gpu_pool.debug_lane import acquire_proof, attach_proof, open_proof, parse_debug_lanes
from orion.gpu_pool.discovery import Probe, profile_model_file
from orion.gpu_pool.lease_graph import build_lease_graph
from orion.schemas.gpu_pool import (
    GpuLeaseGrantV1, GpuLeaseRefV1, GpuLeaseRequestV1, GpuPoolControlV1, GpuPoolDebugOpenV1, LlmWorkerAnnounceV1,
)
from tests.test_runtime import CFG, LIVE, PROFILES, Clock, FakeBus, run

KEY = "k" * 40
NORMAL = {role: (*row, CFG.roles[role].backend) for role, row in LIVE.items()}
LAPILLI = next(n for n, p in PROFILES.items() if p.get("lapilli"))
OTHER_STRATA = next(n for n, p in PROFILES.items() if p.get("strata") and n != LIVE["agent"][0])
TEST_ENGINE = (LAPILLI, profile_model_file(PROFILES[LAPILLI]), 1, 4096, "lapilli")


class World:
    """One pool, its servers and its clock. ``engines`` is what really runs on each role."""

    def __init__(self, *, key=KEY, store=None, saver=None, clock=None):
        self.clock, self.bus, self.engines = clock or Clock(), FakeBus(), dict(NORMAL)
        self.store, self.saver, self.alerts = store or MemoryStore(), saver or MemorySaver(), []

        async def prober(role, url, kind, health):
            if kind == "service":
                return Probe(True, checked_at=self.clock())
            if role not in self.engines:
                return Probe(False, error="refused", checked_at=self.clock())
            _, file, slots, ctx, backend = self.engines[role]
            if (self.rt.debug.backend(role) or CFG.roles[role].backend) != backend:
                return Probe(False, error="another engine answers", checked_at=self.clock())
            return Probe(True, {"model_path": f"/m/{file}", "total_slots": slots,
                                "default_generation_settings": {"n_ctx": ctx}}, checked_at=self.clock(), backend=backend)

        async def alert(role, state, view):
            self.alerts.append((role, state, build_debug_request(role, state, view, source="t")))

        self.rt = PoolRuntime(cfg=CFG, profiles=PROFILES, store=self.store, bus=self.bus, prober=prober, now=self.clock,
                              graph=build_lease_graph(lambda: CFG, self.saver), probe_interval_sec=0,
                              debug_key=key, debug_lanes={"agent": 14400}, debug_idle_sec=1800, debug_alert=alert)

    async def boot(self):
        await self.rt.start()
        await self.later(0)
        return self

    async def later(self, sec, beat=()):
        while True:
            step = min(sec, 60)
            self.clock.advance(step)
            sec -= step
            for role, (profile, *_) in self.engines.items():
                await self.rt.on_announce(LlmWorkerAnnounceV1(host="circe", role=role, profile_name=profile,
                                                              port=CFG.roles[role].port, announced_at=self.clock()))
            for lid in beat:
                await self.rt.heartbeat(lid)
            await self.rt.tick()
            if sec <= 0:
                return

    def opening(self, *, key=KEY, actor="juniper", signed_at=None, **kw):
        f = {"role": "agent", "purpose": "a test", "minutes": 60, "backend": None,
             "signed_at": signed_at or self.clock(), "nonce": uuid.uuid4().hex, **kw}
        return GpuPoolControlV1(verb="debug_open", actor=actor, debug=GpuPoolDebugOpenV1(
            **f, proof=open_proof(key, actor=actor, **f)))

    async def open(self, **kw):
        r = await self.rt.control(self.opening(**kw))
        assert r.ok, r.reason
        return r.detail["session_id"]

    async def close(self):
        return await self.rt.control(GpuPoolControlV1(verb="debug_close", role="agent", actor="hub-operator"))

    async def seat(self, session, *, key=KEY, work_class="operator_agent"):
        rid = uuid.uuid4().hex
        return await self.rt.acquire(GpuLeaseRequestV1(
            verb="acquire", work_class=work_class, holder="operator:t", request_id=rid, kind="hold", priority="background",
            debug_session=session, debug_proof=acquire_proof(key, session_id=session, request_id=rid, holder="operator:t",
                                                             work_class=work_class)))

    async def call(self, hold, *, proof=None, work_class="operator_agent"):
        return await self.rt.attach(GpuLeaseRequestV1(
            verb="attach", work_class=work_class, holder="gw", request_id=uuid.uuid4().hex, hold_lease_id=hold.lease_id,
            hold_generation=hold.grant.generation, debug_proof=proof))

    def proof(self, hold):
        return attach_proof(KEY, hold_lease_id=hold.lease_id, generation=hold.grant.generation)

    async def orion(self, **kw):
        """Orion's own work that can run on this role only."""
        return await self.rt.acquire(GpuLeaseRequestV1(verb="acquire", work_class="memory_distill", holder="orion",
                                                       kind="hold", retryable=True, request_id=uuid.uuid4().hex, **kw))

    async def status(self, lease):
        return (await self.store.lease(lease.lease_id))["status"]


WAITS = ("queued", "backlogged")   # memory_distill is an on_unavailable: backlog class


def test_nothing_opens_without_the_right_key():
    async def go():
        for key in (None, "", "short"):
            w = await World(key=key).boot()
            assert (await w.rt.control(w.opening(key=key or "x"))).reason == "debug_key_not_set"
        w = await World().boot()
        assert (await w.rt.control(w.opening(key="q" * 40))).reason == "debug_proof_wrong"
        assert (await w.rt.control(w.opening(role="fast"))).reason == "not_a_debug_lane:fast"
        for change in ({"minutes": 61}, {"purpose": "other"}, {"backend": "lapilli"}):
            ctl = w.opening()
            assert (await w.rt.control(ctl.model_copy(update={
                "debug": ctl.debug.model_copy(update=change)}))).reason == "debug_proof_wrong"
        assert (await w.rt.control(w.opening().model_copy(update={"actor": "orion"}))).reason == "debug_proof_wrong"
        assert w.rt.debug.view() == {} and not w.bus.events("debug_opened")
        assert (await w.orion()).status == "granted"
    run(go())


def test_a_signed_open_works_once_and_not_after_a_restart():
    async def go():
        w = await World().boot()
        ctl = w.opening()
        assert (await w.rt.control(ctl)).ok
        assert (await w.rt.control(ctl)).reason == "debug_proof_stale"
        assert (await w.rt.control(w.opening(signed_at=w.clock() - timedelta(seconds=121)))).reason == "debug_proof_stale"
        old = w.opening()
        w.clock.advance(5)
        again = await World(store=w.store, saver=w.saver, clock=w.clock).boot()
        assert (await again.rt.control(old)).reason == "debug_proof_stale"
    run(go())


def test_open_lets_orions_run_finish_its_step_then_only_the_key_gets_in():
    async def go():
        w = await World().boot()
        mine = await w.orion()
        assert mine.status == "granted"
        session = await w.open(backend="lapilli")
        assert await w.status(mine) == "recalling"
        # Its step still runs on the normal engine: the test engine is not expected before it has left.
        step = await w.call(mine, work_class="memory_distill")
        assert step.status == "granted" and step.grant.backend is None
        seat = await w.seat(session)
        assert seat.status == "queued"
        await w.rt.release(step.lease_id)
        await w.rt.release(mine.lease_id)
        waiting = await w.orion()
        w.engines["agent"] = TEST_ENGINE
        await w.later(2)
        await w.later(2)
        got = await w.rt.status(seat.lease_id)
        assert got.status == "granted" and got.grant.backend == "lapilli"
        assert await w.status(waiting) in WAITS
        assert (await w.call(got)).reason == "debug_proof_wrong"
        assert (await w.call(got, proof="0" * 64)).reason == "debug_proof_wrong"
        child = await w.call(got, proof=w.proof(got))
        assert child.status == "granted" and (await w.store.lease(child.lease_id))["debug_session"] == session
        assert w.rt._ctx_seen["agent"] == LIVE["agent"][3], "the test engine's small context was taken for the lane's"
        # Neither the key nor a proof is kept or published anywhere.
        kept = json.dumps([list(w.store.leases.values()), await w.store.cards(), [e.payload for _, e in w.bus.published],
                           (await w.rt.graph.aget_state(w.rt._thread(got.lease_id))).values], default=str)
        assert KEY not in kept and "debug_proof" not in kept and w.proof(got) not in kept
    run(go())


def test_a_seat_needs_an_open_session_a_proof_and_a_class_of_that_lane():
    async def go():
        w = await World().boot()
        assert (await w.seat("no-such")).reason == "debug_closed"
        session = await w.open()
        assert (await w.seat(session, key="q" * 40)).reason == "debug_proof_wrong"
        assert (await w.seat(session, work_class="operator_chat")).reason == "debug_class_not_on_lane"
        plain = await w.rt.acquire(GpuLeaseRequestV1(verb="acquire", work_class="operator_agent", holder="operator:t",
                                                     kind="hold", priority="background"))
        assert plain.status == "queued"
        seat = await w.seat(session)
        assert seat.status == "granted"
        await w.rt.release(seat.lease_id)
        out = await w.rt.control(GpuPoolControlV1(verb="backfill", backfill={"work_class": "operator_agent", "preview": False}))
        assert seat.lease_id in out.detail["skipped_no_history"], "a replay made a seat without the key"
    run(go())


@pytest.mark.parametrize("engine", [TEST_ENGINE, (OTHER_STRATA, profile_model_file(PROFILES[OTHER_STRATA]), 1, 4096, "strata")])
def test_after_close_the_lane_waits_for_its_normal_model(engine):
    """The second engine is the trap: same backend, a valid profile, confirmed by discovery, and not Orion's model."""
    async def go():
        w = await World().boot()
        session = await w.open(backend=engine[-1])
        w.engines["agent"] = engine
        await w.later(2)
        await w.later(2)
        seat = await w.seat(session)
        assert seat.status == "granted"
        call = await w.call(seat, proof=w.proof(seat))
        mine = await w.orion()
        assert (await w.close()).ok
        assert await w.status(seat) == await w.status(call) == "recalling"
        assert (await w.call(seat, proof=w.proof(seat))).reason == "debug_closed"
        await w.later(120, beat=[seat.lease_id, call.lease_id])
        assert await w.status(seat) not in ("granted", "recalling"), "a closed session kept its seat past the grace"
        await w.later(660)
        assert await w.status(mine) in WAITS and "agent" in w.rt.debug.sessions
        await w.rt.drain_alerts()
        assert [s for _, s, _ in w.alerts] == ["opened", "not_back"] and w.alerts[-1][2].require_ack
        w.engines["agent"] = NORMAL["agent"]
        await w.later(2)
        await w.later(2)
        assert await w.status(mine) == "granted" and w.rt.debug.view() == {}
        assert all(not c.get("debug_session") for c in await w.store.cards())
        await w.rt.drain_alerts()
        assert w.alerts[-1][1] == "back"
    run(go())


def test_a_second_close_accepts_a_model_changed_on_purpose():
    async def go():
        w = await World().boot()
        await w.open()
        w.engines["agent"] = (OTHER_STRATA, profile_model_file(PROFILES[OTHER_STRATA]), 1, 131072, "strata")
        await w.close()
        await w.later(60)
        assert "agent" in w.rt.debug.sessions
        assert (await w.close()).reason == "current_model_accepted"
        await w.later(2)
        assert w.rt.debug.sessions == {}
    run(go())


def test_the_time_limit_holds_through_extensions_and_a_restart():
    async def go():
        w = await World().boot()
        start = w.clock()
        session = await w.open(minutes=200)
        seat = await w.seat(session)
        await w.later(190 * 60, beat=[seat.lease_id])
        r = await w.rt.control(w.opening(minutes=600))
        assert r.reason == "extended" and r.detail["session_id"] == session
        assert w.rt.debug.sessions["agent"].expires_at == start + timedelta(seconds=14400)
        assert (await w.rt.control(w.opening(actor="someone-else"))).reason == "debug_lane_busy:juniper"
        again = await World(store=w.store, saver=w.saver, clock=w.clock).boot()
        assert again.rt.debug.sessions["agent"].is_open and (await again.orion()).status in WAITS
        await again.later(51 * 60, beat=[seat.lease_id])
        assert again.bus.events("debug_closed")[0]["reason"] == "time_limit"
    run(go())


def test_an_unused_session_closes_by_itself():
    async def go():
        w = await World().boot()
        session = await w.open(minutes=200)
        seat = await w.seat(session)
        await w.later(3600, beat=[seat.lease_id])
        assert w.rt.debug.sessions["agent"].is_open, "a session in use was closed as idle"
        await w.rt.release(seat.lease_id)
        await w.later(1920)
        assert [e["reason"] for e in w.bus.events("debug_closed")] == ["idle"] and w.rt.debug.view() == {}
    run(go())


def test_the_state_shows_the_session_and_old_readers_see_no_new_field():
    async def go():
        w = await World().boot()
        await w.open(purpose="Tinfield on two cards")
        shown = (await w.rt.snapshot()).shed["debug_sessions"]["agent"]
        assert shown["purpose"] == "Tinfield on two cards" and shown["state"] == "open"
    run(go())
    ref = GpuLeaseRefV1(lease_id="l", generation=1, role="agent", holder="h")
    grant = GpuLeaseGrantV1(lease_id="l", generation=1, role="agent", cards=["gpu1"], url="u", served_by="s")
    req = GpuLeaseRequestV1(verb="acquire", work_class="agent")
    ctl = GpuPoolControlV1(verb="lend", card="gpu0")
    for m, new in ((ref, "debug_proof"), (grant, "backend"), (req, "debug_session"), (req, "debug_proof"),
                   (ctl, "debug"), (ctl, "role")):
        assert new not in m.model_dump(mode="json") and new not in json.loads(m.model_dump_json())


def test_the_lanes_that_ship_parse_and_a_swap_seat_is_refused():
    env = (Path(__file__).resolve().parents[1] / ".env_example").read_text()
    shipped = re.search(r"^GPU_POOL_DEBUG_LANES=(.*)$", env, re.M).group(1)
    assert parse_debug_lanes(shipped, CFG) == {"agent": 14400, "agent-deep": 43200}
    assert re.search(r"^GPU_POOL_DEBUG_KEY=$", env, re.M), "a key was written into the example file"
    for bad in ("agent-gpu2:60", "diffusion:60", "world:60", "nope:60", "agent", "agent:0"):
        with pytest.raises(ValueError):
            parse_debug_lanes(bad, CFG)
