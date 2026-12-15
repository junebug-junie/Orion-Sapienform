"""A workflow that could not run because Orion rests is told as that, not as a failure."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.rest_mode.state import set_status
from orion.schemas.rest_mode import RestModeStateV1


def _raw(*hosts):
    """The rest record with these hosts marked an hour ago."""
    state = RestModeStateV1()
    for h in hosts:
        state = set_status(state, h, "resting", now=datetime.now(timezone.utc) - timedelta(hours=1), by="juniper")
    return state.model_dump_json()


def _redis(*hosts):
    return SimpleNamespace(get=lambda key: asyncio.sleep(0, _raw(*hosts)))


@pytest.mark.parametrize("hosts,ok,kind,severity", [
    (["circe"], False, "orion.workflow.resting", "info"), ([], False, "orion.workflow.failed", "warning"),
    (["circe"], True, "orion.workflow.completed", "info")])
def test_notice(monkeypatch, hosts, ok, kind, severity):
    from app import workflow_runtime as wr
    from orion.core.bus.bus_schemas import ServiceRef

    sent = []
    monkeypatch.setattr(wr, "NotifyClient", lambda **kw: SimpleNamespace(
        send=lambda n: sent.append(n) or SimpleNamespace(ok=True)))

    class Reader:
        def __init__(self, url):
            pass

        def refresh_sync(self):
            return frozenset(hosts)

    monkeypatch.setattr(wr, "RestReader", Reader)
    asyncio.run(wr._emit_workflow_notify(
        source=ServiceRef(name="orion-cortex-orch"), req=SimpleNamespace(context=SimpleNamespace(session_id="s")),
        workflow_id="w", workflow_name="Nightly", correlation_id="c", ok=ok, final_text="x", notify_on="completion",
        recipient_group="juniper_primary", execution_source="scheduler"))
    [n] = sent
    assert (n.event_kind, n.severity) == (kind, severity)
