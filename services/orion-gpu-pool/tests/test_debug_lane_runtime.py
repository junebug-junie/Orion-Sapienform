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
    DebugLanes, DebugSession, acquire_proof, attach_proof, open_proof, parse_debug_lanes,
)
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

    async def close(self, **kw):
        return await self.rt.control(GpuPoolControlV1(verb="debug_close", role="agent", actor="hub-operator", **kw))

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
    s = DebugSession(session_id="s", role="agent", actor="a", purpose="p", opened_at=now, expires_at=now, last_used_at=now,
                     normal_profile="normal", closed_at=now)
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
    assert back(replace(s, accepted=True), profile="other")
    assert not back(replace(s, normal_profile=None), profile="other"), "an unknown normal model accepted any engine"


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


def test_only_a_named_accept_takes_the_model_that_is_loaded():
    async def go():
        w = await World().boot()
        await w.open()
        w.engines["agent"] = (OTHER_STRATA, profile_model_file(PROFILES[OTHER_STRATA]), 1, 131072, "strata")
        assert (await w.close(accept_loaded=True)).reason == "still_open"
        await w.close()
        await w.later(60)
        assert "agent" in w.rt.debug.sessions
        # A click meant to end the session, arriving after the time limit already did.
        assert (await w.close()).reason == "already_closed"
        await w.later(2)
        assert "agent" in w.rt.debug.sessions
        assert (await w.close(accept_loaded=True)).reason == "current_model_accepted"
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
                   (ctl, "debug"), (ctl, "role"), (ctl, "accept_loaded")):
        assert new not in m.model_dump(mode="json") and new not in json.loads(m.model_dump_json())


def test_the_lanes_that_ship_parse_and_a_swap_seat_is_refused():
    env = (Path(__file__).resolve().parents[1] / ".env_example").read_text()
    shipped = re.search(r"^GPU_POOL_DEBUG_LANES=(.*)$", env, re.M).group(1)
    assert parse_debug_lanes(shipped, CFG) == {"agent": 14400, "agent-deep": 43200}
    assert re.search(r"^GPU_POOL_DEBUG_KEY=$", env, re.M), "a key was written into the example file"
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
        monkeypatch.setattr(mod, "build_open", functools.partial(mod.build_open, now=w.clock()))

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
        assert (await cli("close", "agent", "--accept-loaded")) == (1, "REFUSED: still_open\n")
        assert (await cli("close", "agent"))[0] == 0
        assert "still out of Orion's work" in (await cli("status"))[1]
        assert (await cli("run", "agent", "--", "true"))[0] == 1
        assert (await cli("close", "agent", "--accept-loaded"))[0] == 0
    run(go())


def test_the_script_writes_a_key_once_and_hands_it_only_to_the_command(tmp_path, monkeypatch, capsys):
    mod, env = _script(), tmp_path / ".env"
    env.write_text("ORION_BUS_URL=redis://x\nGPU_POOL_DEBUG_KEY=\nAFTER=1\n")
    env.chmod(0o644)
    monkeypatch.delenv("GPU_POOL_DEBUG_KEY", raising=False)
    monkeypatch.delenv("ORION_BUS_URL", raising=False)
    base, cmd = ["--env-file", str(env)], ["run", "agent", "--", "eval", "--x"]
    assert mod.main([*base, *cmd]) == 1 and "no key" in capsys.readouterr().out
    assert mod.main([*base, "init-key"]) == 0
    key = mod.env_value(env, "GPU_POOL_DEBUG_KEY")
    assert len(key) == 64 and key not in capsys.readouterr().out
    assert env.read_text() == f"ORION_BUS_URL=redis://x\nGPU_POOL_DEBUG_KEY={key}\nAFTER=1\n"
    assert env.stat().st_mode & 0o777 == 0o600 and [p.name for p in tmp_path.iterdir()] == [".env"]
    assert mod.main([*base, "init-key"]) == 1 and mod.env_value(env, "GPU_POOL_DEBUG_KEY") == key

    ran, lane_open = [], [1, 0]
    async def with_bus(url, args, key):
        return lane_open.pop(0)
    monkeypatch.setattr(mod, "with_bus", with_bus)
    monkeypatch.setattr(mod.os, "execvpe", lambda file, argv, e: ran.append((file, argv, e)))
    assert mod.main([*base, *cmd]) == 1 and ran == []
    mod.main([*base, *cmd])
    [(file, argv, given)] = ran
    assert (file, argv) == ("eval", ["eval", "--x"])
    assert given["GPU_POOL_DEBUG_KEY"] == key and given["ORION_BUS_URL"] == "redis://x"
    assert "GPU_POOL_DEBUG_KEY" not in mod.os.environ


def test_run_hands_the_command_the_key_and_the_one_role_it_is_for(monkeypatch, tmp_path):
    mod, started = _script(), []
    env = tmp_path / ".env"
    env.write_text(f"GPU_POOL_DEBUG_KEY={KEY}\nORION_BUS_URL=redis://x\n")
    monkeypatch.delenv("GPU_POOL_DEBUG_KEY", raising=False)

    async def open_lane(url, args, key):
        return 0
    monkeypatch.setattr(mod, "with_bus", open_lane)
    monkeypatch.setattr(mod.os, "execvpe", lambda file, args, env: started.append((args, env)))
    mod.main(["--env-file", str(env), "run", "agent-deep", "--", "python", "x.py"])
    (args, given), = started
    assert args == ["python", "x.py"] and KEY not in args
    assert (given["GPU_POOL_DEBUG_KEY"], given["GPU_POOL_DEBUG_ROLE"]) == (KEY, "agent-deep")
