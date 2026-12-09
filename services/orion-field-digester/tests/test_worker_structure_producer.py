"""Hourly Layer 2 loop in the field digester (causal geometry Patch 4)."""
from __future__ import annotations

from unittest.mock import MagicMock

import app.worker as worker_module
from app.worker import FieldDigesterWorker


def _make_worker(monkeypatch, *, enabled: str = "true") -> FieldDigesterWorker:
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    monkeypatch.setenv("CAUSAL_GEOMETRY_STRUCTURE_ENABLED", enabled)
    import app.settings as settings_mod

    settings_mod._settings = None
    worker = FieldDigesterWorker.__new__(FieldDigesterWorker)
    worker._settings = settings_mod.get_settings()
    return worker


def test_structure_flag_defaults_on() -> None:
    from app.settings import Settings

    assert Settings.model_fields["causal_geometry_structure_enabled"].default is True
    assert Settings.model_fields["causal_geometry_structure_interval_minutes"].default == 60.0


def test_tick_is_a_noop_when_disabled(monkeypatch) -> None:
    worker = _make_worker(monkeypatch, enabled="false")
    cycle = MagicMock()
    monkeypatch.setattr(worker_module, "run_structure_cycle", cycle)
    worker._structure_producer_tick()
    cycle.assert_not_called()


def test_tick_runs_the_cycle_and_heartbeat_reports_it(monkeypatch) -> None:
    worker = _make_worker(monkeypatch)
    worker._causal_geometry_last_cycle = None
    cycle = MagicMock(return_value={
        "ok": True, "stage": "completed", "error": None, "structure_id": "wbs:x",
        "insufficient_data": False, "body_coupling_z": 1.0, "body_mind_coupling_z": None,
        "published": True, "elapsed_seconds": 12.0,
    })
    monkeypatch.setattr(worker_module, "run_structure_cycle", cycle)
    worker._structure_producer_tick()
    kwargs = cycle.call_args.kwargs
    assert kwargs["postgres_uri"] == worker._settings.postgres_uri
    assert kwargs["bus_url"] == worker._settings.orion_bus_url
    details = worker.causal_geometry_heartbeat_details()
    assert details["causal_geometry"] == {"last_cycle": None}
    assert details["causal_geometry_structure"]["structure_id"] == "wbs:x"
    assert details["causal_geometry_structure"]["ok"] is True


def test_failed_cycle_is_reported_not_raised(monkeypatch) -> None:
    worker = _make_worker(monkeypatch)
    worker._causal_geometry_last_cycle = None
    monkeypatch.setattr(worker_module, "run_structure_cycle", MagicMock(return_value={
        "ok": False, "stage": "measurement", "error": "db down", "structure_id": None,
        "published": False, "elapsed_seconds": 1.0,
    }))
    worker._structure_producer_tick()
    assert worker.causal_geometry_heartbeat_details()["causal_geometry_structure"]["error"] == "db down"
