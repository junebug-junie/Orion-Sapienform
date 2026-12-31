"""Gated debug lanes through the real runtime (orion/gpu_pool/debug_lane.py): who gets in, who is kept out, and when the
lane goes back to Orion's work."""
from __future__ import annotations

import functools
import importlib.util
import json
import re
import uuid
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.controller_alert import build_debug_request
from app.runtime import PoolRuntime
from app.store import MemoryStore
from orion.gpu_pool.debug_lane import (
    DebugLanes, DebugSession, accept_proof, acquire_proof, attach_proof, open_proof, parse_debug_lanes, proof_ok,
    read_key,
)
from orion.gpu_pool.discovery import Probe, profile_model_file
from orion.gpu_pool.lease_graph import build_lease_graph
from orion.schemas.gpu_pool import (
    GpuLeaseGrantV1, GpuLeaseRefV1, GpuLeaseRequestV1, GpuPoolControlV1, GpuPoolDebugAcceptV1, GpuPoolDebugOpenV1,
    LlmWorkerAnnounceV1,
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
                              debug_key=key if callable(key) else lambda: key, debug_lanes={"agent": 14400}, debug_idle_sec=1800, debug_alert=alert)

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

    def accepting(self, profile, *, key=KEY, actor="juniper"):
        f = {"role": "agent", "profile": profile, "signed_at": self.clock(), "nonce": uuid.uuid4().hex}
        return GpuPoolControlV1(verb="debug_accept", actor=actor, debug_accept=GpuPoolDebugAcceptV1(
            **f, proof=accept_proof(key, actor=actor, **f)))

    async def accept(self, profile, **kw):
        return (await self.rt.control(self.accepting(profile, **kw))).reason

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
        await w.later(30)   # Orion's run has left and its engine still answers: a seat now would test Orion's own model
        assert await w.status(seat) == "queued"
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


def test_a_seat_waits_for_the_engine_the_session_named():
    """The lane is empty and its normal engine answers. A grant now would score Orion's model as the test engine."""
    async def go():
        w = await World().boot()
        session = await w.open(backend="lapilli")
        seat = await w.seat(session)
        assert seat.status == "queued"
        await w.later(300)
        assert await w.status(seat) == "queued"
        w.engines["agent"] = TEST_ENGINE
        await w.later(2)
        await w.later(2)
        got = await w.rt.status(seat.lease_id)
        assert got.status == "granted" and got.grant.backend == "lapilli" and got.grant.profile_name == LAPILLI
    run(go())


def test_a_lane_without_a_known_normal_model_does_not_open():
    """With nothing to compare with after the close, any confirmed engine would be handed Orion's work."""
    async def go():
        w = await World().boot()
        del w.engines["agent"]   # the normal model was stopped first
        await w.later(2)
        await w.later(2)
        assert (await w.rt.control(w.opening())).reason == "normal_model_not_confirmed"
        assert w.rt.debug.sessions == {}
    run(go())


def test_a_lane_opened_again_still_waits_for_the_first_normal_model():
    async def go():
        w = await World().boot()
        await w.open()
        w.engines["agent"] = (OTHER_STRATA, profile_model_file(PROFILES[OTHER_STRATA]), 1, 131072, "strata")
        await w.later(2)
        await w.close()
        await w.later(2)
        await w.open()
        await w.close()
        await w.later(120)
        mine = await w.orion()
        assert await w.status(mine) in WAITS, "the last test's engine was taken for Orion's model"
        w.engines["agent"] = NORMAL["agent"]
        await w.later(2)
        await w.later(2)
        assert await w.status(mine) == "granted"
    run(go())


def test_a_session_that_cannot_be_saved_does_not_open():
    async def go():
        async def fail(rows):
            raise OSError("no database")
        w = await World().boot()
        w.store.upsert_cards = fail
        assert (await w.rt.control(w.opening())).reason == "not_persisted"
        assert w.rt.debug.sessions == {} and not w.bus.events("debug_opened")
        assert (await w.orion()).status == "granted"
        w = await World().boot()
        w.store.schema_degraded = True   # writes "succeed", in memory only
        assert (await w.rt.control(w.opening())).reason == "schema_degraded"
        assert w.rt.debug.sessions == {}
    run(go())


def test_the_lane_is_back_only_on_a_later_probe_and_when_everyone_has_left():
    now = Clock()()
    s = DebugSession(session_id="s", role="agent", actor="a", purpose="p", opened_at=now, first_opened_at=now, expires_at=now,
                     last_used_at=now, normal_profile="normal", closed_at=now)
    later = now + timedelta(seconds=1)

    def back(session=s, *, asked=later, status="confirmed", profile="normal", rows=()):
        lanes = DebugLanes(started_at=now)
        lanes.put(session)
        lanes.note_leases(rows, now)
        return lanes.is_back("agent", probes_asked_at=asked, status=status, profile=profile)

    assert back()
    assert not back(asked=now) and not back(asked=None), "a probe from before the close counted"
    assert not back(status="mismatch") and not back(profile="other")
    assert not back(replace(s, closed_at=None))
    assert not back(rows=[{"status": "recalling", "role": "agent", "debug_session": "s"}])
    assert not back(rows=[{"status": "granted", "role": "agent", "debug_session": None}])
    accepted = replace(s, accepted_profile="other")
    assert back(accepted, profile="other")
    assert not back(accepted, profile="a third"), "accepting one model let any model in"
    assert not back(replace(s, normal_profile=None), profile=None), "an unknown normal model accepted any engine"


def test_a_debug_lease_cannot_be_replayed_without_the_key():
    async def go():
        w = await World().boot()
        seat = await w.seat(await w.open())
        await w.rt.release(seat.lease_id)
        out = await w.rt.control(GpuPoolControlV1(verb="replay", lease_id=seat.lease_id, actor="juniper"))
        assert out.reason == "debug_lease_not_replayable"
    run(go())


def test_the_prober_asks_for_the_engine_the_session_put_there(monkeypatch):
    import app.main as main

    asked = []

    async def probe(client, role, url, kind, health, backend, **kw):
        asked.append((role, backend))
    monkeypatch.setattr(main, "_probe", probe)
    prober = main.make_prober(None, CFG, {"agent": "lapilli"}.get)
    for role in ("agent", "agent-deep"):
        run(prober(role, "http://x", "llm", None))
    assert asked == [("agent", "lapilli"), ("agent-deep", CFG.roles["agent-deep"].backend)]


def test_a_host_at_rest_raises_no_not_back_alarm_until_it_has_been_awake_for_the_wait():
    async def go():
        w = await World().boot()
        await w.open()
        await w.close()
        del w.engines["agent"]
        host = [frozenset({CFG.role_host("agent")})]

        async def refresh(redis):
            return host[0]
        w.rt._rest.refresh = refresh
        await w.later(20 * 3600)
        await w.rt.drain_alerts()
        assert [s for _, s, _ in w.alerts] == ["opened"]
        host[0] = frozenset()
        await w.later(300)
        await w.rt.drain_alerts()
        assert [s for _, s, _ in w.alerts] == ["opened"]
        await w.later(400)
        await w.rt.drain_alerts()
        assert [s for _, s, _ in w.alerts] == ["opened", "not_back"]
    run(go())


def test_the_migration_can_be_applied_by_the_post_pull_step():
    from orion.sql_migration_drift import auto_apply_refusals

    sql = Path(__file__).resolve().parents[2] / "orion-sql-db" / "manual_migration_gpu_pool_v5_debug_lane.sql"
    assert auto_apply_refusals(sql.read_text(), {"gpu_pool_leases", "gpu_pool_cards"}) == []


def test_another_model_takes_orions_work_only_when_someone_with_the_key_names_it():
    async def go():
        w = await World().boot()
        await w.open()
        w.engines["agent"] = (OTHER_STRATA, profile_model_file(PROFILES[OTHER_STRATA]), 1, 131072, "strata")
        await w.later(60)
        assert await w.accept(OTHER_STRATA) == "still_open"
        await w.close()
        await w.later(60)
        assert "agent" in w.rt.debug.sessions
        # A click meant to end the session, arriving after the time limit already did.
        assert (await w.close()).reason == "already_closed"
        await w.later(2)
        assert "agent" in w.rt.debug.sessions
        assert await w.accept(OTHER_STRATA, key="q" * 40) == "debug_proof_wrong"
        assert (await w.rt.control(GpuPoolControlV1(verb="debug_accept", role="agent"))).reason == "debug_accept_block_missing"
        ctl = w.accepting(OTHER_STRATA)
        for change in ({"actor": "orion"}, {"debug_accept": ctl.debug_accept.model_copy(update={"profile": "x"})}):
            assert (await w.rt.control(ctl.model_copy(update=change))).reason == "debug_proof_wrong"
        assert await w.accept(LIVE["agent"][0]) == f"loaded_model_is:{OTHER_STRATA}"
        assert (await w.rt.control(ctl)).reason == "model_accepted"
        assert (await w.rt.control(ctl)).reason == "debug_proof_stale"
        event = w.bus.events("debug_closed")[-1]
        assert (event["reason"], event["holder"], event["detail"]["accepted_profile"], event["detail"]["accepted_by"],
                event["detail"]["normal_profile"]) == ("model_accepted", "juniper", OTHER_STRATA, "juniper", LIVE["agent"][0])
        # The model that was named, not whatever is loaded when the pool next looks.
        w.engines["agent"] = (LAPILLI, *TEST_ENGINE[1:])
        await w.later(60)
        assert "agent" in w.rt.debug.sessions
        w.engines["agent"] = (OTHER_STRATA, profile_model_file(PROFILES[OTHER_STRATA]), 1, 131072, "strata")
        await w.later(60)
        assert w.rt.debug.sessions == {}
    run(go())


def test_an_accept_that_cannot_be_saved_does_not_count():
    async def go():
        async def fail(rows):
            raise OSError("no database")
        w = await World().boot()
        await w.open()
        w.engines["agent"] = (OTHER_STRATA, profile_model_file(PROFILES[OTHER_STRATA]), 1, 131072, "strata")
        await w.close()
        await w.later(60)
        w.store.upsert_cards = fail
        assert await w.accept(OTHER_STRATA) == "not_persisted"
        assert w.rt.debug.sessions["agent"].accepted_profile is None
    run(go())


def test_sessions_opened_one_after_another_share_one_time_limit():
    """Orion, PR #5894: a new session before the normal model came back started a new limit, and no alarm ever fired."""
    async def go():
        w = await World().boot()
        start = w.clock()
        await w.open(minutes=60)
        del w.engines["agent"]
        await w.later(3600)
        r = await w.rt.control(w.opening(minutes=600))
        assert r.reason == "opened"
        assert (r.detail["first_opened_at"], r.detail["expires_at"]) == (
            start.isoformat(), (start + timedelta(seconds=14400)).isoformat())
        await w.close()
        w.clock.advance(14400 - 3600)
        assert (await w.rt.control(w.opening())).reason == "debug_time_used_up"
        await w.later(700)
        await w.rt.drain_alerts()
        assert "not_back" in [s for _, s, _ in w.alerts]
        w.engines["agent"] = NORMAL["agent"]
        await w.later(60)
        await w.later(2)
        assert w.rt.debug.sessions == {}
        assert (await w.rt.control(w.opening())).ok, "the normal model ran again, and the lane still would not open"
    run(go())


def test_the_key_file_counts_as_soon_as_it_is_there_and_until_it_is_gone(tmp_path):
    async def go():
        path = tmp_path / "gpu-debug" / "key"
        w = await World(key=lambda: read_key(path)).boot()
        assert (await w.rt.control(w.opening())).reason == "debug_key_not_set"
        path.parent.mkdir()
        path.write_text(KEY + "\n")
        assert (await w.rt.control(w.opening())).ok
        path.unlink()
        assert (await w.rt.control(w.opening())).reason == "debug_key_not_set"
    run(go())


def test_only_the_pool_mounts_the_key_and_it_is_not_in_the_checkout():
    """Orion's turns run in containers that mount the checkout and could read a key kept there (Orion, PR #5894)."""
    services = Path(__file__).resolve().parents[2]
    env = (services / "orion-gpu-pool" / ".env_example").read_text()
    host_dir = re.search(r"^GPU_POOL_DEBUG_KEY_HOST_DIR=(.*)$", env, re.M).group(1)
    assert host_dir.startswith("/home/athena/.orion/secrets/") and host_dir == str(
        _script().KEY_FILE.parent).replace(str(Path.home()), "/home/athena")
    assert not re.search(r"^GPU_POOL_DEBUG_KEY=", env, re.M)
    composes = {p: p.read_text() for p in services.glob("*/docker-compose*.yml")}
    assert [p.parent.name for p, text in composes.items() if "gpu-debug" in text] == ["orion-gpu-pool"]
    for wide in ("/home/athena:", "/home/athena/.orion:", "/home/athena/.orion/secrets:"):
        assert [str(p) for p, text in composes.items() if wide in text] == []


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
                   (ctl, "debug"), (ctl, "role"), (ctl, "debug_accept")):
        assert new not in m.model_dump(mode="json") and new not in json.loads(m.model_dump_json())


def test_the_lanes_that_ship_parse_and_a_swap_seat_is_refused():
    env = (Path(__file__).resolve().parents[1] / ".env_example").read_text()
    shipped = re.search(r"^GPU_POOL_DEBUG_LANES=(.*)$", env, re.M).group(1)
    assert parse_debug_lanes(shipped, CFG) == {"agent": 14400, "agent-deep": 43200}
    for bad in ("agent-gpu2:60", "diffusion:60", "world:60", "nope:60", "agent", "agent:0"):
        with pytest.raises(ValueError):
            parse_debug_lanes(bad, CFG)


# -- scripts/gpu_debug_lane.py ------------------------------------------------------------------
def _script():
    path = Path(__file__).resolve().parents[3] / "scripts" / "gpu_debug_lane.py"
    spec = importlib.util.spec_from_file_location("gpu_debug_lane", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _PoolBus:
    """The bus the script speaks to, answered by a real pool runtime."""

    codec = SimpleNamespace(decode=lambda d: SimpleNamespace(ok=True, envelope=SimpleNamespace(payload=d)))

    def __init__(self, rt):
        self.rt = rt

    async def rpc_request(self, channel, env, **_):
        if channel.endswith("state:request"):
            return {"data": (await self.rt.snapshot()).model_dump(mode="json")}
        return {"data": (await self.rt.control(GpuPoolControlV1.model_validate(env.payload))).model_dump(mode="json")}


def test_the_script_opens_shows_and_closes_a_lane_on_a_real_pool(monkeypatch, capsys):
    mod = _script()

    async def go():
        w = await World().boot()
        for build in ("build_open", "build_accept"):
            monkeypatch.setattr(mod, build, functools.partial(getattr(mod, build), now=w.clock()))
        usual = LIVE["agent"][0]

        async def cli(*argv, key=KEY):
            code = await mod.act(_PoolBus(w.rt), mod.parser().parse_args(["--actor", "juniper", *argv]), key)
            out = capsys.readouterr()
            assert KEY not in out.out + out.err
            return code, out.out + out.err

        opening = ("open", "agent", "--minutes", "60", "--purpose", "Tinfield tasks", "--backend", "lapilli")
        assert await cli("status") == (0, "No debug lane is open.\n")
        assert (await cli("run", "agent", "--", "true"))[0] == 1
        assert await cli(*opening, key="q" * 40) == (1, "REFUSED: debug_proof_wrong\n")
        code, said = await cli(*opening)
        assert code == 0 and "agent: OPEN until" in said and "Tinfield tasks" in said and "lapilli" in said
        assert (await cli("run", "agent", "--", "true"))[0] == 0
        assert (await cli("run", "agent-deep", "--", "true"))[0] == 1, "another lane's session let a run through"
        assert await cli("accept", "agent", usual) == (1, "REFUSED: still_open\n")
        assert (await cli("close", "agent"))[0] == 0
        assert "still out of Orion's work" in (await cli("status"))[1]
        assert (await cli("run", "agent", "--", "true"))[0] == 1
        assert (await cli("accept", "agent", usual, key="q" * 40)) == (1, "REFUSED: debug_proof_wrong\n")
        code, said = await cli("accept", "agent", usual)
        assert code == 0 and "model_accepted" in said and usual in said
    run(go())


def test_the_script_writes_a_key_once_and_hands_it_only_to_the_command(tmp_path, monkeypatch, capsys):
    mod, env, key_file = _script(), tmp_path / ".env", tmp_path / "secrets" / "gpu-debug" / "key"
    env.write_text("ORION_BUS_URL=redis://x\n")
    monkeypatch.delenv("ORION_BUS_URL", raising=False)
    base, cmd = ["--env-file", str(env), "--key-file", str(key_file)], ["run", "agent-deep", "--", "eval", "--x"]
    assert mod.main([*base, *cmd]) == 1 and "no key" in capsys.readouterr().out
    assert mod.main([*base, "init-key"]) == 0
    key = read_key(key_file)
    assert len(key) == 64 and key not in capsys.readouterr().out
    assert env.read_text() == "ORION_BUS_URL=redis://x\n", "the key went into the checkout's .env"
    assert (key_file.stat().st_mode & 0o777, key_file.parent.stat().st_mode & 0o777) == (0o600, 0o700)
    assert mod.main([*base, "init-key"]) == 1 and read_key(key_file) == key

    ran, lane_open = [], [1, 0]

    async def with_bus(url, args, key):
        return lane_open.pop(0)
    monkeypatch.setattr(mod, "with_bus", with_bus)
    monkeypatch.setattr(mod.os, "execvpe", lambda file, argv, e: ran.append((file, argv, e)))
    assert mod.main([*base, *cmd]) == 1 and ran == []
    mod.main([*base, *cmd])
    [(file, argv, given)] = ran
    assert (file, argv) == ("eval", ["eval", "--x"])
    assert (given["GPU_POOL_DEBUG_KEY"], given["GPU_POOL_DEBUG_ROLE"]) == (key, "agent-deep")
    assert given["ORION_BUS_URL"] == "redis://x" and "GPU_POOL_DEBUG_KEY" not in mod.os.environ


def test_the_key_goes_where_the_pools_env_says_the_pool_looks(tmp_path):
    mod, env = _script(), tmp_path / ".env"
    env.write_text(f"GPU_POOL_DEBUG_KEY_HOST_DIR={tmp_path / 'elsewhere'}\n")
    assert mod.main(["--env-file", str(env), "init-key"]) == 0
    assert read_key(tmp_path / "elsewhere" / "key")


def test_a_proof_that_is_not_ascii_is_refused_and_does_not_raise():
    for odd in ("é", chr(0xD800)):   # the second cannot even be encoded
        assert not proof_ok("k" * 32, odd * 64, lambda k: "0" * 64)


def test_init_key_says_what_to_do_when_docker_made_the_directory(tmp_path, monkeypatch, capsys):
    mod = _script()

    def denied(*a, **kw):
        raise PermissionError
    monkeypatch.setattr(mod.os, "open", denied)
    assert mod.main(["--env-file", str(tmp_path / ".env"), "--key-file", str(tmp_path / "key"), "init-key"]) == 1
    assert "sudo chown" in capsys.readouterr().out
