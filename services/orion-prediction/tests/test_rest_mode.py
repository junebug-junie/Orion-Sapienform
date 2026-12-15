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
def test_joint_surprise_is_not_told_for_a_forecast_across_a_shutdown(monkeypatch, host):
    main = pytest.importorskip("app.main")
    reader = RestReader("redis://unused")
    raw = set_status(RestModeStateV1(), host, "resting", now=T0, by="juniper").model_dump_json()
    reader._client = SimpleNamespace(get=lambda key: raw)

    def event(group, start_min, end_min):
        return {"joint_id": f"{group}{start_min}", "group": group, "origin_ts": T0 + timedelta(minutes=start_min),
                "target_ts": T0 + timedelta(minutes=end_min)}

    told = [event("body", -120, -60), event("room", -30, 30), event("body", 600, 660)]   # the last: a settled rest
    dropped = [event("body", -30, 30), event(None, -30, 30), event("body", 10, 70)]
    inputs = [SimpleNamespace(group=g, source=SimpleNamespace(node=n))
              for g, n in (("body", "athena"), ("body", "circe"), ("body", "hecate"), ("room", "pan-1"))]
    fam = SimpleNamespace(take_pending_events=lambda: told + dropped, state=SimpleNamespace(counts={}),
                          cfg=SimpleNamespace(inputs=inputs))
    monkeypatch.setattr(main, "family_a", fam)
    monkeypatch.setattr(main, "_rest", reader)
    monkeypatch.setattr(main, "_bus", None)
    asyncio.run(main._publish_joint_surprise())
    assert fam.state.counts == {"events_dropped_host_resting": 3, "events_dropped_publish_disabled": 3}


def test_the_room_group_reads_no_machine_that_can_rest():
    from pathlib import Path

    import yaml

    from orion.rest_mode.state import RESTABLE_HOSTS

    path = Path(__file__).resolve().parents[3] / "config/prediction/family_a.v1.yaml"
    inputs = yaml.safe_load(path.read_text())["inputs"]
    nodes = {g: {i["source"].get("node") for i in inputs if i["group"] == g} for g in ("body", "room")}
    assert not nodes["room"] & set(RESTABLE_HOSTS) and nodes["body"] >= set(RESTABLE_HOSTS)
