"""The REAL GPU pool runtime, in process, for durable-runs tests (stage 4.5).

``services/orion-gpu-pool/app`` is loaded by file path under its own package name (durable-runs
owns ``app``): the real scheduler, lease graph (MemorySaver), in-memory store, hold placement,
``attach``, ``status``, recall and expiry. Only the llama.cpp servers are fixtures (a prober that
answers the way circe's do today) and the clock is fake.

Two ways to reach it:

* ``InProcessPool.install(bus)`` answers ``orion:gpu_pool:lease:request`` on a TypedBus through the
  real client (orion.gpu_pool.client) and the real codec, and publishes its lifecycle events on
  that bus (``orion:gpu_pool:event``) -- the acceptance path.
* ``PoolBus(pool)`` is a minimal bus with just ``rpc_request`` + ``codec`` for AdmissionRuntime
  unit tests that do not need a whole TypedBus.
"""
from __future__ import annotations

import contextlib
import importlib
import inspect
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType

from langgraph.checkpoint.memory import MemorySaver

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.gpu_pool.client import Lease, LeaseUnavailable, build_lease_request, gpu_lease
from orion.gpu_pool.config import load_pool_config
from orion.gpu_pool.tests.test_scheduler import cold
from orion.gpu_pool.discovery import Probe, load_profiles
from orion.gpu_pool.lease_graph import build_lease_graph
from orion.schemas.gpu_pool import (
    GPU_LEASE_REPLY_KIND, GPU_POOL_LEASE_REQUEST_CHANNEL, GpuLeaseReplyV1, GpuLeaseRequestV1, LlmWorkerAnnounceV1,
)

ROOT = Path(__file__).resolve().parents[3]
_PKG = "durable_tests_gpu_pool_app"
if _PKG not in sys.modules:
    package = ModuleType(_PKG)
    package.__path__ = [str(ROOT / "services/orion-gpu-pool/app")]
    sys.modules[_PKG] = package
PoolRuntime = importlib.import_module(f"{_PKG}.runtime").PoolRuntime
MemoryStore = importlib.import_module(f"{_PKG}.store").MemoryStore

# Warm standby off (orion/gpu_pool/tests/test_scheduler.py ``cold``): these acceptance tests pin the
# on-demand path (a hold waits after_wait_sec, the pool loads gpu2). With the live warm default the
# seat loads on its own after 900 s of diffusion quiet, which is what the pool's own tests pin.
CFG = cold(load_pool_config())
# Owner gap sharing off (orion/gpu_pool/scheduler.py H7, owner_gap_wait_sec 0): an owner call recalls a
# borrowing hold at once. Tests of the recall path itself use this; with H7 on (the live default) a recall
# happens only after an owner call waits owner_gap_wait_sec, which the recall tests do not stage.
PRE_H7 = CFG.model_copy(update={"defaults": CFG.defaults.model_copy(update={"owner_gap_wait_sec": 0})})
PROFILES = load_profiles()
SOURCE = ServiceRef(name="durable-tests-gpu-pool")
# What circe's llama.cpp servers report today (same table as services/orion-gpu-pool/tests).
LIVE = {
    "chat": ("qwen36-35b-a3b-udq5km-2xv100-32gb-deep-cognition", "Qwen3.6-35B-A3B-UD-Q5_K_M.gguf", 1, 65536),
    "agent": ("qwen3.8-27b-udq4kxl-v100-32gb-circe-agent-flex", "Qwen3.8-27B-UD-Q4_K_XL.gguf", 1, 131072),
    "fast": ("qwen35-9b-udq5kxl-v100-32gb-circe-shared-32k", "Qwen3.5-9B-UD-Q5_K_XL.gguf", 10, 32768),
}


class Clock:
    def __init__(self):
        self.t = datetime(2026, 9, 25, 12, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.t

    def advance(self, sec):
        self.t += timedelta(seconds=sec)


class _PoolSideBus:
    """What the pool runtime publishes on. Forwards to the test bus when one is installed."""

    def __init__(self, pool):
        self.pool = pool

    async def publish(self, channel, env):
        self.pool.published.append((channel, env))
        if self.pool.bus is not None:
            await self.pool.bus.publish(channel, env)

    def record_hop_success(self, hop, ms):
        pass

    def record_hop_timeout(self, hop, ms=None):
        pass


class InProcessPool:
    def __init__(self, *, clock: Clock | None = None, down=(), live=None, can_load: bool = False,
                 mode: str = "observe", cfg=None):
        cfg = cfg or CFG
        self.cfg = cfg
        self.clock = clock or Clock()
        self.down = set(down)
        self.live = dict(live or LIVE)
        self.bus = None
        self.published: list = []
        self.requests: list[GpuLeaseRequestV1] = []

        async def prober(role, url, kind, health):
            if role in self.down or (kind != "service" and role not in self.live):
                return Probe(False, error="refused", checked_at=self.clock())
            if kind == "service":
                return Probe(True, checked_at=self.clock())
            _, file, slots, ctx = self.live[role]
            return Probe(True, {"model_path": f"/models/gguf/{file}", "total_slots": slots,
                                "default_generation_settings": {"n_ctx": ctx}, "modalities": {"vision": False}},
                         checked_at=self.clock(), backend=cfg.roles[role].backend)

        self.rt = PoolRuntime(cfg=cfg, profiles=PROFILES, store=MemoryStore(),
                              graph=build_lease_graph(lambda: cfg, MemorySaver()), bus=_PoolSideBus(self),
                              prober=prober, now=self.clock, probe_interval_sec=0, mode=mode)
        # Stage 5.7: every seat with a launch block is actuated (no list). ``can_load`` reads the swap
        # guards clear (cabinet cool); otherwise they stay unread and block every load, so a fixture
        # without an actuator never sends one. mode=enforce (production) sends a boot `status` per seat,
        # which a test's actuator must answer; observe (default here) sends none.
        if can_load:
            self.rt.guard_states = {name: None for name in self.rt.guard_states}

    async def announce(self):
        for role, (profile, _, _, _) in list(self.live.items()):
            if role in self.down:
                continue
            await self.rt.on_announce(LlmWorkerAnnounceV1(host="circe", role=role, profile_name=profile,
                                                          port=self.cfg.roles[role].port, announced_at=self.rt.now()))

    async def boot(self):
        await self.rt.start()
        await self.announce()
        await self.rt.tick()
        return self

    async def later(self, sec: float, *, beat=(), every: float = 30.0):
        """Advance time like production: workers re-announce, holders in ``beat`` heartbeat inside
        their TTL, the pool ticks."""
        left = sec
        while left > 0:
            dt = min(every, left)
            self.clock.advance(dt)
            left -= dt
            for lease_id in beat:
                await self.rt.heartbeat(lease_id)
            await self.announce()
            await self.rt.tick()

    async def dispatch(self, req: GpuLeaseRequestV1) -> GpuLeaseReplyV1:
        # Mirrors services/orion-gpu-pool/app/main.py dispatch_lease (its main imports the bus chassis).
        if not self.rt._started:
            await self.boot()
        self.requests.append(req)
        rt = self.rt
        if req.verb == "acquire":
            return await rt.acquire(req)
        if req.verb == "attach":
            return await rt.attach(req)
        if not req.lease_id:
            return GpuLeaseReplyV1(status="unknown_lease", reason="lease_id required")
        verbs = {"status": rt.status, "heartbeat": rt.heartbeat, "cancel": rt.cancel}
        if req.verb in verbs:
            return await verbs[req.verb](req.lease_id)
        if req.verb == "release":
            return await rt.release(req.lease_id, req.outcome or "ok", req.detail)
        return GpuLeaseReplyV1(status="unavailable", lease_id=req.lease_id, reason=f"unknown_verb:{req.verb}")

    def install(self, bus) -> None:
        """Serve lease RPCs on ``bus`` (a TypedBus) and publish pool events on it."""
        self.bus = bus

        async def handle(env):
            reply = await self.dispatch(GpuLeaseRequestV1.model_validate(env.payload))
            if env.reply_to:
                await bus.publish(env.reply_to, BaseEnvelope(kind=GPU_LEASE_REPLY_KIND, source=SOURCE,
                    correlation_id=env.correlation_id, payload=reply.model_dump(mode="json")))

        bus.handlers[GPU_POOL_LEASE_REQUEST_CHANNEL] = handle

    async def lease(self, lease_id: str) -> dict | None:
        return await self.rt.store.lease(lease_id)

    def leases(self, **match) -> list[dict]:
        rows = list(self.rt.store.leases.values())
        return [r for r in rows if all(r.get(k) == v for k, v in match.items())]

    def events(self, name: str | None = None) -> list[dict]:
        out = [env.payload for channel, env in self.published if channel == "orion:gpu_pool:event"]
        return [e for e in out if name is None or e.get("event") == name]

    def verbs(self) -> list[str]:
        return [r.verb for r in self.requests]

    def gateway_gpu_lease(self, grants: list, url_for_role=None):
        """A stand-in for ``orion.gpu_pool.client.gpu_lease`` inside the gateway, backed by THIS pool:
        a call carrying a hold ref is an ``attach``; any other call is a plain ``acquire``. A call that
        the pool does not grant at once raises -- in these tests that can only mean it queued behind
        the run's own hold, which is exactly the self-deadlock stage 4 must never produce."""
        pool = self

        @contextlib.asynccontextmanager
        async def fixture_gpu_lease(_bus, **kw):
            # The request is built by the real client's own builder from the gateway's kwargs (PR #4355,
            # Orion Q1/Q2): every field gpu_lease sends -- route, min_ctx_tokens, retryable, and the next
            # one it adds -- reaches this pool the same way. Only the deadline runs on the fake clock.
            req = fixture_lease_request(pool.clock(), **kw)
            reply = await pool.dispatch(req)
            # pool_request is what the pool received, so a test can assert on the wire, not the kwargs.
            grants.append({**kw, "pool_verb": req.verb, "pool_status": reply.status, "lease_id": reply.lease_id,
                           "pool_request": req.model_dump(mode="json")})
            if reply.status != "granted" or reply.grant is None:
                if reply.lease_id:
                    await pool.dispatch(GpuLeaseRequestV1(verb="cancel", lease_id=reply.lease_id))
                raise LeaseUnavailable(f"fixture_pool_{reply.status}:{reply.reason}", reply.lease_id)
            grant = reply.grant
            if url_for_role is not None:
                grant = grant.model_copy(update={"url": url_for_role(grant.role)})
            try:
                yield Lease(reply.lease_id, grant)
            finally:
                await pool.dispatch(GpuLeaseRequestV1(verb="release", lease_id=reply.lease_id, outcome="ok"))

        return fixture_gpu_lease


def fixture_lease_request(now: datetime, **kw) -> GpuLeaseRequestV1:
    """What ``gpu_lease(_bus, **kw)`` would send, with the deadline taken from ``now`` (the fake clock).
    Rejects a kwarg gpu_lease does not take, as the real call would."""
    unknown = set(kw) - _GPU_LEASE_KWARGS
    if unknown:
        raise TypeError(f"gpu_lease() got unexpected keyword arguments: {sorted(unknown)}")
    args = {k: v for k, v in kw.items() if k in _BUILD_KWARGS}
    return build_lease_request(deadline_at=now + timedelta(seconds=float(kw.get("deadline_sec", 60.0))), **args)


_GPU_LEASE_KWARGS = set(inspect.signature(gpu_lease).parameters) - {"bus"}
_BUILD_KWARGS = set(inspect.signature(build_lease_request).parameters) - {"deadline_at"}


class PoolBus:
    """Just enough bus for PoolHolds (rpc_request + codec), straight to an InProcessPool."""

    def __init__(self, pool: InProcessPool):
        self.pool, self.codec = pool, OrionCodec()
        self.fail_next: int = 0   # simulate an unreachable pool for the next N RPCs

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec, health_label=None, require_listener=False):
        assert channel == GPU_POOL_LEASE_REQUEST_CHANNEL and envelope.reply_to == reply_channel
        if self.fail_next:
            self.fail_next -= 1
            raise TimeoutError("fixture: pool unreachable")
        wire = self.codec.decode(self.codec.encode(envelope)).envelope
        reply = await self.pool.dispatch(GpuLeaseRequestV1.model_validate(wire.payload))
        env = BaseEnvelope(kind=GPU_LEASE_REPLY_KIND, source=SOURCE, correlation_id=envelope.correlation_id,
                           payload=reply.model_dump(mode="json"))
        return {"type": "message", "channel": reply_channel, "data": self.codec.encode(env)}
