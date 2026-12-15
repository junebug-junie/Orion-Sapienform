"""Hub's other panels while a host rests: grey and named, never red."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.rest_mode.state import set_status
from orion.schemas.rest_mode import RestModeStateV1
from scripts import biometrics_preview_routes, gpu_pool_routes, rest_mode_routes
from scripts.biometrics_cache import BiometricsCache

NOW = datetime.now(timezone.utc)


def _redis(*hosts):
    state = RestModeStateV1()
    for h in hosts:
        state = set_status(state, h, "resting", now=NOW, by="juniper")
    return SimpleNamespace(get=lambda key: asyncio.sleep(0, state.model_dump_json()))


def _cache(*resting):
    cache = BiometricsCache(enabled=True, stale_after_sec=90, no_signal_after_sec=600, role_weights_json="{}")
    cache._bus = SimpleNamespace(redis=_redis(*resting))
    old = {"data": {}, "ts": NOW - timedelta(hours=2)}
    cache._summary_by_node = {"athena": {"data": {}, "ts": datetime.now(timezone.utc)}, "circe": old, "hecate": old}
    return cache


def test_only_the_resting_node_reads_resting():
    nodes = asyncio.run(_cache("circe").get_snapshot())["nodes"]
    assert {n: v["status"] for n, v in nodes.items()} == {"athena": "OK", "circe": "RESTING", "hecate": "NO_SIGNAL"}


@pytest.mark.parametrize("resting,error", [(["circe"], "node_resting"), ([], "node_unreachable")])
def test_a_silent_node_says_why(monkeypatch, resting, error):
    async def silent(node):
        raise biometrics_preview_routes.BiometricsNodeClientError("unreachable")

    monkeypatch.setattr(biometrics_preview_routes.biometrics_node_client, "fetch_snapshot", silent)
    monkeypatch.setattr(rest_mode_routes, "_redis", lambda: _redis(*resting))
    monkeypatch.setattr(rest_mode_routes, "_rest", rest_mode_routes.RestReader())
    out = asyncio.run(biometrics_preview_routes.api_biometrics_preview_snapshot(node="circe"))
    assert out["ok"] is False and out["error"] == error


def test_the_pool_history_does_not_count_a_rest_as_failures():
    assert "reason IS DISTINCT FROM 'shed:host_resting'" in gpu_pool_routes._AGG


@pytest.mark.parametrize("resting,blocked", [(["circe"], "host_resting"), (["hecate"], None), ([], None)])
def test_curiosity_does_not_start_a_run_nothing_can_answer(resting, blocked):
    from test_curiosity_investigation import _FakeBus, _loop

    loop = _loop(_FakeBus())
    asyncio.run(loop._rest.refresh(lambda: _redis(*resting)))   # cached for this tick
    assert asyncio.run(loop.tick()) == blocked


@pytest.mark.parametrize("resting,severity,channels", [
    (["circe"], "info", ["in_app"]), ([], "critical", ["in_app", "email"])])
def test_an_urgent_run_waiting_on_a_resting_host_emails_nobody(resting, severity, channels):
    from test_urgent_report import _Notify, _incident, _progress, _reporter, _run_watch

    async def reader(run_id):
        return _progress(past=False)

    notify = _Notify()
    reporter = _reporter(notify=notify, reader=reader)
    asyncio.run(reporter._rest.refresh(lambda: _redis(*resting)))
    _run_watch(reporter, _incident())
    [req] = [r for r in notify.sent if r.dedupe_key.endswith(":no_gpu")]
    assert (req.severity, req.channels_requested) == (severity, channels)
    assert ("resting" in req.body_text) is bool(resting)


@pytest.mark.parametrize("resting,blocked", [(["circe"], "host_resting"), (["hecate"], None), ([], None)])
def test_no_outreach_door_composes_while_nothing_can_write_the_message(resting, blocked):
    from test_endogenous_outreach import _outreach

    outreach = _outreach(recent_chat_sec=0.0)
    outreach._bus = SimpleNamespace(redis=_redis(*resting))
    asyncio.run(outreach.refresh_human_gates())
    assert outreach.blocked_reason(skip_rate_gates=True) == blocked
