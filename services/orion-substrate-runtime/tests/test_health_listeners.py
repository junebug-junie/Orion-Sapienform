"""/health counts bus listeners: a dead listener must not read as healthy (2026-10-20)."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from orion.core.bus import resilience

REPO_ROOT = Path(__file__).resolve().parents[3]


def _import_main(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused:5432/unused")
    monkeypatch.setenv("NODE_CATALOG_PATH", str(REPO_ROOT / "config" / "biometrics" / "node_catalog.yaml"))
    import app.settings as settings_mod

    settings_mod._settings = None
    import app.main as main

    return main


def _health(main, monkeypatch, grammar_ok: bool) -> dict:
    monkeypatch.setattr(
        main, "build_substrate_grammar_truth", lambda store: {"ok": grammar_ok, "degraded": not grammar_ok}
    )
    return asyncio.run(main.health())


def test_health_degrades_when_a_listener_is_down(monkeypatch):
    main = _import_main(monkeypatch)
    monkeypatch.setattr(resilience, "_SUBSCRIPTION_STATES", {})
    resilience._SUBSCRIPTION_STATES["finalize_appraisal listener"] = resilience.SubscriptionState(
        name="finalize_appraisal listener", channel="orion:substrate:finalize_appraisal:request", subscribed=False
    )
    out = _health(main, monkeypatch, grammar_ok=True)
    assert out["ok"] is False and out["status"] == "degraded" and out["degraded"] is True
    assert out["grammar_ok"] is True and out["listeners_ok"] is False
    assert out["listeners_down"] == ["finalize_appraisal listener"]


def test_health_ok_when_grammar_and_listeners_are_ok(monkeypatch):
    main = _import_main(monkeypatch)
    monkeypatch.setattr(resilience, "_SUBSCRIPTION_STATES", {})
    resilience._SUBSCRIPTION_STATES["x"] = resilience.SubscriptionState(name="x", channel="c", subscribed=True)
    out = _health(main, monkeypatch, grammar_ok=True)
    assert out["ok"] is True and out["status"] == "ok" and out["listeners_down"] == []
    assert out["listeners"][0]["channel"] == "c"


def test_health_monitor_flags_a_down_listener(monkeypatch):
    from types import SimpleNamespace

    import app.health_monitor as hm

    monkeypatch.setattr(hm, "build_substrate_grammar_truth", lambda store: {"degraded": False})
    monkeypatch.setattr(resilience, "_SUBSCRIPTION_STATES", {})
    resilience._SUBSCRIPTION_STATES["finalize_appraisal listener"] = resilience.SubscriptionState(
        name="finalize_appraisal listener", channel="c", subscribed=False
    )
    settings = SimpleNamespace(enable_biometrics_pressure_organ=False)
    check = next(c for c in hm.run_checks(store=None, settings=settings) if c.key == "substrate_listeners_down")
    assert check.healthy is False and check.severity == "critical"
    assert "finalize_appraisal listener" in check.message

    resilience._SUBSCRIPTION_STATES["finalize_appraisal listener"].subscribed = True
    check = next(c for c in hm.run_checks(store=None, settings=settings) if c.key == "substrate_listeners_down")
    assert check.healthy is True and check.message == ""


def _loop(stalled: bool) -> dict:
    return {"stalled": stalled, "last_progress_age_sec": 3600.0, "stuck_threads": 3}


def test_health_degrades_when_a_graph_loop_stalls(monkeypatch):
    """The attention contest was dead for 41 h while /health said ok (issue #5004)."""
    main = _import_main(monkeypatch)
    monkeypatch.setattr(resilience, "_SUBSCRIPTION_STATES", {})
    monkeypatch.setattr(main.worker, "graph_loop_status", lambda: {"attention_contest": _loop(True)})
    out = _health(main, monkeypatch, grammar_ok=True)
    assert out["ok"] is False and out["status"] == "degraded" and out["degraded"] is True
    assert out["graph_loops_ok"] is False
    assert out["graph_loops"]["attention_contest"]["stuck_threads"] == 3

    monkeypatch.setattr(main.worker, "graph_loop_status", lambda: {"attention_contest": _loop(False)})
    assert _health(main, monkeypatch, grammar_ok=True)["ok"] is True


def test_the_stall_card_says_when_the_graph_cannot_be_loaded(monkeypatch):
    """Issue #5919: the loops ran on time for hours, on a graph that never loaded, and
    the card said to look for hung ticks."""
    import sys
    from types import SimpleNamespace

    main = _import_main(monkeypatch)
    worker = main.worker
    hm = sys.modules[type(worker._health_monitor).__module__]
    monkeypatch.setattr(worker, "_settings", worker._settings.model_copy(
        update={"enable_attention_broadcast": True, "enable_dynamics_tick": True}))
    receipt = SimpleNamespace(complete=False, reason="invalid durable node: object_id=4",
                              last_successful_refresh_at="2026-12-24T18:20:20+00:00")
    monkeypatch.setattr(worker, "_substrate_graph_store", SimpleNamespace(last_scan_receipt=receipt))
    contest = worker._graph_loop_runners()[0]
    monkeypatch.setattr(contest, "_last_progress", contest._last_progress - 1e6)

    checks = {c.key: c for c in hm._graph_loop_checks(worker.graph_loop_status())}
    card = checks["substrate_graph_loop_stalled:attention_contest"]
    assert not card.healthy
    assert "invalid durable node: object_id=4" in card.message
    assert "Last good load: 2026-12-24 11:20 MST" in card.message
    assert "tick_timed_out" not in card.message
    # Not a new way to be unhealthy: a loop that still makes progress stays quiet.
    assert checks["substrate_graph_loop_stalled:dynamics"].healthy

    stuck = {"x": {"stalled": True, "last_progress_age_sec": 5000, "stuck_threads": 2, "graph_read_error": "e"}}
    assert "Look for *_tick_timed_out too" in hm._graph_loop_checks(stuck)[0].message

    receipt.complete = True
    card = hm._graph_loop_checks(worker.graph_loop_status())[0]
    assert "Look for *_tick_timed_out" in card.message


def test_the_running_worker_alerts_on_a_stalled_graph_loop(monkeypatch):
    """Through the worker's own monitor, so the wiring is covered too."""
    import sys
    from types import SimpleNamespace

    main = _import_main(monkeypatch)
    worker = main.worker
    hm = sys.modules[type(worker._health_monitor).__module__]
    monkeypatch.setattr(hm, "build_substrate_grammar_truth", lambda store: {"degraded": False})
    monkeypatch.setattr(hm, "_node_availability_checks", lambda store, settings: [])
    monkeypatch.setattr(resilience, "_SUBSCRIPTION_STATES", {})
    monitor = worker._health_monitor
    monkeypatch.setattr(monitor, "_confirm_still_unhealthy", lambda key: True)
    monkeypatch.setattr(monitor, "_has_open_alert", lambda key: False)
    monkeypatch.setattr(monitor, "_last_healthy", {})
    sent = []
    monkeypatch.setattr(monitor, "_publish", lambda check, recovered: sent.append((check, recovered)) or True)
    monkeypatch.setattr(worker, "_settings", worker._settings.model_copy(
        update={"enable_attention_broadcast": True, "enable_dynamics_tick": True}))
    contest = worker._graph_loop_runners()[0]

    monitor.run_tick()
    assert sent == []
    monkeypatch.setattr(contest, "_last_progress", contest._last_progress - 1e6)
    monitor.run_tick()
    monitor.run_tick()
    assert [(c.key, c.severity, r) for c, r in sent] == [
        ("substrate_graph_loop_stalled:attention_contest", "critical", False)
    ]
    # What Orion can query after the outage: the stored card carries the numbers.
    cards = []
    monkeypatch.setattr(monitor, "_client", SimpleNamespace(
        attention_request=lambda **kw: cards.append(kw["context"]) or SimpleNamespace(ok=True)))
    assert type(monitor)._publish(monitor, sent[0][0], recovered=False) is True
    assert cards[0]["reason"] == "substrate_graph_loop_stalled:attention_contest"
    assert cards[0]["loop"] == "attention_contest"
    assert cards[0]["last_progress_age_sec"] > cards[0]["stalled_after_sec"] > 0
    assert cards[0]["stuck_threads"] == 0

    contest.mark_progress()
    monitor.run_tick()
    assert sent[-1][1] is True and len(sent) == 2

    def database_down(store):
        raise RuntimeError("no database")

    # The outage that stalls the loop can take the database checks down too.
    monkeypatch.setattr(hm, "build_substrate_grammar_truth", database_down)
    monkeypatch.setattr(contest, "_last_progress", contest._last_progress - 1e6)
    with pytest.raises(RuntimeError, match="no database"):
        monitor.run_tick()
    assert len(sent) == 3 and sent[-1][1] is False
