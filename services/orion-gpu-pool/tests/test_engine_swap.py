"""Swapping hecate's model without touching athena: the pool follows the approved model that announces itself there."""
from __future__ import annotations

import uuid

from langgraph.checkpoint.memory import MemorySaver

from app.runtime import PoolRuntime
from app.store import MemoryStore
from orion.gpu_pool.debug_lane import open_proof
from orion.gpu_pool.discovery import Probe
from orion.gpu_pool.lease_graph import build_lease_graph
from orion.schemas.gpu_pool import GpuLeaseRequestV1, GpuPoolControlV1, GpuPoolDebugOpenV1, LlmWorkerAnnounceV1
from tests.test_runtime import CFG, PROFILES, Clock, FakeBus, run

KEY = "k" * 40
ROLE, USUAL = "agent-deep", "deep.thinker.v1"
STAND_IN = next(n for n, p in PROFILES.items() if p.get("serves_role") == ROLE)
UNDER_TEST = f"{STAND_IN}-eval"
PACK = {"model_path": f"/models/lapilli/{PROFILES[STAND_IN]['lapilli']['model_file']}", "total_slots": 1,
        "default_generation_settings": {"n_ctx": 262144}, "modalities": {"vision": False}}
VLLM = {"models": {"data": [{"id": USUAL}]}, "server_info": {"vllm_config": {
    "model_config": {"model": PROFILES[USUAL]["model_id"], "max_model_len": 262144},
    "scheduler_config": {"max_num_seqs": 1},
    "parallel_config": {"tensor_parallel_size": 2, "pipeline_parallel_size": 1, "data_parallel_size": 1}}}}


class Hecate:
    def __init__(self):
        self.clock, self.loaded = Clock(), USUAL

        async def prober(role, url, kind, health):
            if role != ROLE:
                return Probe(kind == "service", checked_at=self.clock())
            asked = self.rt.engine(role) or CFG.roles[role].backend
            real = PROFILES[self.loaded]["backend"]
            if asked != real:
                return Probe(False, error="404", checked_at=self.clock())
            return Probe(True, VLLM if real == "vllm" else PACK, checked_at=self.clock(), backend=real)

        self.rt = PoolRuntime(cfg=CFG, profiles=PROFILES, store=MemoryStore(), bus=FakeBus(), prober=prober,
                              graph=build_lease_graph(lambda: CFG, MemorySaver()), now=self.clock, probe_interval_sec=0,
                              debug_key=lambda: KEY, debug_lanes={ROLE: 14400}, debug_idle_sec=1800)

    async def run_model(self, profile):
        self.loaded = profile
        for _ in range(2):   # the announcement, then the probe that finds the engine
            self.clock.advance(30)
            await self.rt.on_announce(LlmWorkerAnnounceV1(
                host="hecate", role=ROLE, profile_name=profile, port=CFG.roles[ROLE].port, cuda_visible_devices="0,1",
                announced_at=self.clock()))
            await self.rt.tick()
        return next(d for d in self.rt.discovered if d.role == ROLE)

    async def ask(self, n):
        return await self.rt.acquire(GpuLeaseRequestV1(verb="acquire", work_class=ROLE, holder="t", request_id=f"r{n}",
                                                       kind="request"))


def test_the_pool_follows_the_approved_model_there_and_back():
    async def go():
        h = Hecate()
        await h.rt.start()
        for n, (profile, backend) in enumerate([(USUAL, None), (STAND_IN, "lapilli"), (USUAL, None)]):
            row = await h.run_model(profile)
            assert (row.status, row.profile_name) == ("confirmed", profile), row.detail
            got = await h.ask(n)
            assert got.status == "granted", got.reason
            assert (got.grant.profile_name, got.grant.backend) == (profile, backend)
            await h.rt.release(got.lease_id)
    run(go())


def test_an_engine_nobody_approved_gets_no_work():
    async def go():
        h = Hecate()
        await h.rt.start()
        row = await h.run_model(UNDER_TEST)
        assert row.status != "confirmed"
        assert (await h.ask(1)).status != "granted"
    run(go())


def test_work_already_running_never_changes_model_when_the_swap_comes_too_early():
    async def go():
        h = Hecate()
        await h.rt.start()
        await h.run_model(USUAL)
        hold = await h.rt.acquire(GpuLeaseRequestV1(verb="acquire", work_class=ROLE, holder="orion", request_id="hold", kind="hold"))
        assert hold.status == "granted", hold.reason
        f = {"role": ROLE, "purpose": "swap", "minutes": 60, "backend": "lapilli", "signed_at": h.clock(), "nonce": uuid.uuid4().hex}
        opened = await h.rt.control(GpuPoolControlV1(verb="debug_open", actor="juniper", debug=GpuPoolDebugOpenV1(
            **f, proof=open_proof(KEY, actor="juniper", **f))))
        assert opened.ok, opened.reason

        async def step(n):
            return await h.rt.attach(GpuLeaseRequestV1(verb="attach", work_class=ROLE, holder="gw", request_id=f"step{n}",
                                                       hold_lease_id=hold.lease_id, hold_generation=hold.grant.generation))
        before = await step(1)
        assert before.status == "granted" and before.grant.profile_name == USUAL
        await h.rt.release(before.lease_id)
        row = await h.run_model(STAND_IN)   # the operator did not wait for the lane to empty
        assert row.status != "confirmed"
        assert (await step(2)).status != "granted"
    run(go())
