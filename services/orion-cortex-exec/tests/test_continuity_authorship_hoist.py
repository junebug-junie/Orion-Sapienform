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


def test_stamp_only_reply_writes_no_empty_measurements(monkeypatch):
    """Orion r2 on PR #4741, q5: the stamp-only reply (diagnostic off) carries no drop counts,
    selection summary or latency breakdown. Absent stays absent; {} would read as measured."""
    gating = {"sql_chat": "enabled", "falkor_chat": "disabled_by_profile_or_global"}
    dbg = _run(monkeypatch, {"decision": {"recall_debug": {
        "source_gating": gating, "pcr": {"continuity_authorship": STAMP},
    }}})
    assert dbg["continuity_authorship"] == STAMP
    assert dbg["source_gating"] == gating
    for key in ("drop_counts", "selected_summary", "latency_breakdown_ms"):
        assert key not in dbg, key


def test_full_diagnostic_reply_still_hoists_measurements(monkeypatch):
    dbg = _run(monkeypatch, {"decision": {"dropped": {"max_total_items": 1}, "recall_debug": {
        "source_gating": {}, "selected_summary": [], "latency_breakdown_ms": {"fuse": 3},
    }}})
    assert dbg["drop_counts"] == {"max_total_items": 1}
    assert dbg["source_gating"] == {} and dbg["selected_summary"] == []
    assert dbg["latency_breakdown_ms"] == {"fuse": 3}
