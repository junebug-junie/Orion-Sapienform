"""Shutting a machine down on purpose misses every forecast of its watts and heat: that is not a surprise."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.rest_mode.state import set_status
from orion.rest_mode.store import RestReader
from orion.schemas.rest_mode import RestModeStateV1

T0 = datetime(2026, 12, 15, 6, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("host", ["circe", "hecate"])
def test_joint_surprise_is_not_told_for_a_forecast_that_spans_a_rest(monkeypatch, host):
    main = pytest.importorskip("app.main")
    reader = RestReader("redis://unused")
    raw = set_status(RestModeStateV1(), host, "resting", now=T0, by="juniper").model_dump_json()
    reader._client = SimpleNamespace(get=lambda key: raw)
    before = {"joint_id": "before", "origin_ts": T0 - timedelta(hours=2), "target_ts": T0 - timedelta(hours=1)}
    across = {"joint_id": "across", "origin_ts": T0 - timedelta(minutes=30), "target_ts": T0 + timedelta(minutes=30)}
    fam = SimpleNamespace(take_pending_events=lambda: [before, across], state=SimpleNamespace(counts={}))
    monkeypatch.setattr(main, "family_a", fam)
    monkeypatch.setattr(main, "_rest", reader)
    monkeypatch.setattr(main, "_bus", None)
    asyncio.run(main._publish_joint_surprise())
    assert fam.state.counts == {"events_dropped_host_resting": 1, "events_dropped_publish_disabled": 1}
