"""Epic 4: run_recall_step lifts recall's decision.recall_debug.pcr.continuity_authorship to
the top-level debug key pcr_chat_memory reads (real run_recall_step, fake RecallClient)."""
from __future__ import annotations

import asyncio

from app import executor
from orion.core.bus.bus_schemas import ServiceRef

STAMP = {"schema": "continuity_authorship.v1", "orion_share": 0.1, "bound_fired": True}


def _client_with(debug):
    class _Client:
        def __init__(self, bus):
            self.bus = bus

        async def query(self, *, source, req, correlation_id, reply_to, timeout_sec):
            class _Bundle:
                items: list = []
                rendered = "[Recent thread — continuity only]"

                def model_dump(self, mode="json"):
                    return {"items": [], "rendered": self.rendered, "stats": {}}

            class _Res:
                bundle = _Bundle()

            _Res.debug = debug
            return _Res()

    return _Client


def _run(monkeypatch, debug):
    monkeypatch.setattr(executor, "RecallClient", _client_with(debug))
    ctx = {"verb": "chat_general", "messages": [{"role": "user", "content": "did the fan stall?"}]}
    _step, dbg, _digest = asyncio.run(
        executor.run_recall_step(
            object(), source=ServiceRef(name="t", version="0", node="n"), ctx=ctx,
            correlation_id="corr-hoist", recall_cfg={"enabled": True}, recall_profile="chat.continuity.v1",
            step_name="pcr_continuity_recall", step_order=-1, recall_phase="continuity",
            retrieval_intent="continuity",
        )
    )
    return dbg


def test_stamp_is_hoisted_from_decision_pcr(monkeypatch):
    dbg = _run(monkeypatch, {"decision": {"recall_debug": {"pcr": {"phase": "continuity", "continuity_authorship": STAMP}}}})
    assert dbg["continuity_authorship"] == STAMP


def test_no_stamp_no_key(monkeypatch):
    dbg = _run(monkeypatch, {"decision": {"recall_debug": {"pcr": {"phase": "continuity"}}}})
    assert "continuity_authorship" not in dbg
