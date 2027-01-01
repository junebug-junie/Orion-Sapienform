"""A JSON answer that ran out of tokens keeps its reason when the gateway refuses it (Strata and Lapilli lanes)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.runner import DurableRunner
from orion.core.bus.bus_schemas import ServiceRef
from orion.schemas.gpu_pool import GpuLeaseRefV1

LEASE = GpuLeaseRefV1(lease_id="l", generation=1, role="agent", holder="h")


def ask(message, raw=None):
    raw = raw or {"error": "upstream_http_5xx", "details": {"reason": "http_502", "message": message}}
    payload = {"ok": False, "final_text": "",
               "steps": [{"result": {"LLMGatewayService": {"content": "", "raw": raw}}}]}

    async def rpc_request(*_a, **_kw):
        return {"data": b""}
    decoded = SimpleNamespace(ok=True, error=None, envelope=SimpleNamespace(payload=payload))
    me = SimpleNamespace(_bus=SimpleNamespace(rpc_request=rpc_request, codec=SimpleNamespace(decode=lambda _d: decoded)),
                         _source=lambda: ServiceRef(name="t"),
                         _settings=SimpleNamespace(cortex_request_channel="c"))
    me._cortex_orch_rpc = DurableRunner._cortex_orch_rpc.__get__(me, DurableRunner)
    brief = SimpleNamespace(timeout_sec=5.0, llm_route="memory_distill", max_tokens=4096)
    return asyncio.run(DurableRunner._call_frozen_evidence_llm(
        me, "p", brief=brief, run_id="r", correlation_id="00000000-0000-4000-8000-000000000001", gpu_lease=LEASE, purpose="t"))


@pytest.mark.parametrize("message, says", [
    ("structured output was incomplete (finish_reason=length); increase the output budget", "answer_cut_at_max_tokens:4096"),
    ("structured output was incomplete (finish_reason=length, 90 characters)", "answer_cut_at_max_tokens:4096"),
    ("CUDA out of memory", "gateway_error:upstream_http_5xx"),
])
def test_a_cut_answer_is_not_reported_as_a_broken_server(message, says):
    with pytest.raises(RuntimeError, match=says):
        ask(message)


@pytest.mark.parametrize("finish, says", [("length", "answer_cut_at_max_tokens:4096"), ("stop", "gateway_empty_text")])
def test_an_answer_with_no_text_says_whether_it_was_cut(finish, says):
    with pytest.raises(RuntimeError, match=says):
        ask("", raw={"choices": [{"finish_reason": finish}]})
