"""No painting alarm while the host that paints is powered down on purpose."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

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


def _monitor(raw):
    from app.visual_chain_health_monitor import VisualChainHealthMonitor
    from test_visual_chain_health_monitor import _settings

    m = VisualChainHealthMonitor(settings_obj=_settings())
    m._rest._client = SimpleNamespace(get=lambda key: raw)
    return m


@pytest.mark.parametrize("hosts,told", [(["circe"], 0), (["hecate"], 2), ([], 2)])
def test_gap_and_streak_alarms_hold_only_while_the_painting_host_rests(hosts, told):
    with patch("app.visual_chain_health_monitor.NotifyClient") as client, \
         patch("app.visual_chain_health_monitor.open_alert_reasons", return_value=set()):
        client.return_value.attention_request.return_value = SimpleNamespace(ok=True)
        m = _monitor(_raw(*hosts))
        m.record_painting_gap(age_hours=500.0)
        m.record_attempt_streak(streak=50)
        assert client.return_value.attention_request.call_count == told


def test_after_the_wake_the_gap_is_not_counted_across_the_rest_but_a_failing_streak_is():
    state = RestModeStateV1.model_validate_json(_raw("circe"))
    state = set_status(state, "circe", "awake", now=datetime.now(timezone.utc) - timedelta(minutes=30), by="heartbeat")
    with patch("app.visual_chain_health_monitor.NotifyClient") as client, \
         patch("app.visual_chain_health_monitor.open_alert_reasons", return_value=set()):
        client.return_value.attention_request.return_value = SimpleNamespace(ok=True)
        m = _monitor(state.model_dump_json())
        m.record_painting_gap(age_hours=500.0)
        assert client.return_value.attention_request.call_count == 0
        m.record_attempt_streak(streak=50)
        assert client.return_value.attention_request.call_count == 1
