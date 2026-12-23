"""GET /api/world-pulse/latest after a restart: the in-process results are gone, the stored run is not."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi import HTTPException

from app.routers import runs
from app.services import source_health
from app.state import RUN_RESULTS
from orion.schemas.world_pulse import WorldPulseRunResultV1, WorldPulseRunV1


@pytest.fixture(autouse=True)
def _fresh_process():
    RUN_RESULTS.clear()
    yield
    RUN_RESULTS.clear()


def _result(run_id: str) -> WorldPulseRunResultV1:
    now = datetime(2026, 12, 22, 13, tzinfo=timezone.utc)
    return WorldPulseRunResultV1(run=WorldPulseRunV1(run_id=run_id, date="2026-12-21", started_at=now, requested_by="test", dry_run=False))


def test_the_stored_run_is_served_after_a_restart(monkeypatch):
    monkeypatch.setattr(runs, "load_latest_run", lambda _url: _result("stored").model_dump(mode="json"))
    assert runs.world_pulse_latest()["run"]["run_id"] == "stored"


def test_a_run_of_this_process_comes_first(monkeypatch):
    monkeypatch.setattr(runs, "load_latest_run", lambda _url: pytest.fail("must not read the database"))
    RUN_RESULTS["live"] = _result("live")
    assert runs.world_pulse_latest()["run"]["run_id"] == "live"


def test_no_runs_and_an_unreadable_database_are_told_apart(monkeypatch):
    with pytest.raises(HTTPException) as none:
        runs.world_pulse_latest()
    assert none.value.status_code == 404

    def _down(_url):
        raise RuntimeError("db down")

    monkeypatch.setattr(runs, "load_latest_run", _down)
    with pytest.raises(HTTPException) as down:
        runs.world_pulse_latest()
    assert down.value.status_code == 503


def test_a_stored_run_of_another_shape_is_not_called_an_outage(monkeypatch):
    stored = {**_result("stored").model_dump(mode="json"), "a_field_the_schema_does_not_know": 1}
    monkeypatch.setattr(runs, "load_latest_run", lambda _url: stored)
    with pytest.raises(HTTPException) as wrong:
        runs.world_pulse_latest()
    assert wrong.value.status_code == 500 and "schema" in wrong.value.detail


def test_dry_runs_and_runs_without_a_digest_are_not_the_latest():
    assert "dry_run" in source_health._LATEST_SQL and "payload_json->'digest'" in source_health._LATEST_SQL
