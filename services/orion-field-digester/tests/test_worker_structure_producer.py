"""Hourly Layer 2 loop in the field digester (causal geometry Patch 4)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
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


def test_incomplete_hour_is_retried_then_published_with_a_note(monkeypatch) -> None:
    """Orion's review of PR #4846: rows are insert-only, so an hour whose last bus bucket is not
    stored yet waits and retries; only the last try publishes regardless."""
    import asyncio

    worker = _make_worker(monkeypatch)
    worker._stop = asyncio.Event()
    worker._structure_last_cycle = None
    monkeypatch.setattr(worker_module, "STRUCTURE_CLOSE_RETRY_SECONDS", 0.0)
    calls = []

    def cycle(**kwargs):
        calls.append(kwargs["require_closed"])
        if kwargs["require_closed"]:
            return {"ok": False, "stage": "window_incomplete", "error": "x", "structure_id": None,
                    "published": False, "elapsed_seconds": 0.0}
        return {"ok": True, "stage": "completed", "error": None, "structure_id": "wbs:y",
                "published": True, "elapsed_seconds": 0.0}

    monkeypatch.setattr(worker_module, "run_structure_cycle", cycle)
    asyncio.run(worker._structure_hour())
    assert calls == [True] * (worker_module.STRUCTURE_CLOSE_ATTEMPTS - 1) + [False]
    assert worker._structure_last_cycle["structure_id"] == "wbs:y"


def test_closed_hour_publishes_on_the_first_try(monkeypatch) -> None:
    import asyncio

    worker = _make_worker(monkeypatch)
    worker._stop = asyncio.Event()
    worker._structure_last_cycle = None
    cycle = MagicMock(return_value={"ok": True, "stage": "completed", "error": None,
                                    "structure_id": "wbs:z", "published": True, "elapsed_seconds": 0.0})
    monkeypatch.setattr(worker_module, "run_structure_cycle", cycle)
    asyncio.run(worker._structure_hour())
    assert cycle.call_count == 1
    assert cycle.call_args.kwargs["require_closed"] is True


def test_heartbeat_details_shape_is_pinned(monkeypatch) -> None:
    """The full heartbeat shape, both keys, so a change to either shows up here."""
    worker = _make_worker(monkeypatch)
    worker._causal_geometry_last_cycle = None
    worker._structure_last_cycle = None
    assert worker.causal_geometry_heartbeat_details() == {
        "causal_geometry": {"last_cycle": None},
        "causal_geometry_structure": {"last_cycle": None},
    }
    worker._causal_geometry_last_cycle = {"ok": True, "stage": "completed", "error": None,
                                          "elapsed_seconds": 1.0, "snapshot_published": True}
    worker._structure_last_cycle = {"ok": True, "stage": "completed", "error": None, "structure_id": "wbs:a",
                                    "insufficient_data": False, "elapsed_seconds": 2.0}
    assert worker.causal_geometry_heartbeat_details() == {
        "causal_geometry": {"ok": True, "stage": "completed", "error": None, "elapsed_seconds": 1.0,
                            "snapshot_published": True},
        "causal_geometry_structure": {"ok": True, "stage": "completed", "error": None, "structure_id": "wbs:a",
                                      "insufficient_data": False, "elapsed_seconds": 2.0},
    }


def test_failed_publish_is_retried_not_left_as_a_hole(monkeypatch) -> None:
    """Orion's round 2: one bus blip must not leave a permanent missing hour."""
    import asyncio

    worker = _make_worker(monkeypatch)
    worker._stop = asyncio.Event()
    worker._structure_last_cycle = None
    monkeypatch.setattr(worker_module, "STRUCTURE_CLOSE_RETRY_SECONDS", 0.0)
    results = iter([
        {"ok": False, "stage": "publish", "error": "bus", "structure_id": "wbs:p", "published": False,
         "elapsed_seconds": 0.0},
        {"ok": True, "stage": "completed", "error": None, "structure_id": "wbs:p", "published": True,
         "elapsed_seconds": 0.0},
    ])
    cycle = MagicMock(side_effect=lambda **kw: next(results))
    monkeypatch.setattr(worker_module, "run_structure_cycle", cycle)
    asyncio.run(worker._structure_hour())
    assert cycle.call_count == 2
    assert worker._structure_last_cycle["ok"] is True


def _freeze_now(monkeypatch, moment: datetime) -> None:
    class _Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment

    monkeypatch.setattr(worker_module, "datetime", _Frozen)


def test_backlog_scores_the_oldest_missed_hour_two_minutes_past_its_end(monkeypatch) -> None:
    worker = _make_worker(monkeypatch)
    worker._structure_backlog_skip = set()
    worker._structure_last_cycle = {"ok": True, "stage": "completed", "structure_id": "wbs:live"}
    moment = datetime(2026, 12, 11, 6, 2, tzinfo=timezone.utc)
    _freeze_now(monkeypatch, moment)
    from orion.substrate.whole_body_structure_producer import StructureHistory

    history = StructureHistory(
        first_window_end=datetime(2026, 12, 9, 6, tzinfo=timezone.utc),
        hours=[],
    )
    monkeypatch.setattr(worker_module, "list_stored_structure_hours", lambda uri, *, now: history)
    seen = {}

    def cycle(**kwargs):
        seen.update(kwargs)
        return {"ok": True, "published": True, "structure_id": "wbs:gap", "elapsed_seconds": 1.0,
                "stage": "completed"}

    monkeypatch.setattr(worker_module, "run_structure_cycle", cycle)
    worker._structure_backlog_tick()
    assert seen["require_closed"] is True
    assert seen["publish_degraded"] is False
    assert seen["now"] == datetime(2026, 12, 9, 6, 2, tzinfo=timezone.utc)
    assert worker._structure_last_cycle["structure_id"] == "wbs:live"


def test_a_hour_that_is_not_ready_does_not_block_the_next_degraded_hour(monkeypatch) -> None:
    from orion.substrate.whole_body_structure_producer import StoredStructureHour, StructureHistory

    worker = _make_worker(monkeypatch)
    worker._structure_backlog_skip = set()
    moment = datetime(2026, 12, 11, 6, 2, tzinfo=timezone.utc)
    _freeze_now(monkeypatch, moment)
    older = datetime(2026, 12, 10, 1, tzinfo=timezone.utc)
    newer = datetime(2026, 12, 10, 18, tzinfo=timezone.utc)
    start = datetime(2026, 12, 9, 6, tzinfo=timezone.utc)
    stored = []
    for i in range(48):
        hour = start + timedelta(hours=i)
        note = ("window's last bucket was never stored",) if hour in (older, newer) else ()
        missing = 37 if note else 6
        stored.append(StoredStructureHour(
            hour,
            {"meta:window_bus_buckets_missing": missing, "meta:window_body_buckets_missing": 0},
            note,
        ))
    history = StructureHistory(first_window_end=start, hours=stored)
    monkeypatch.setattr(worker_module, "list_stored_structure_hours", lambda uri, *, now: history)
    calls = []

    def cycle(**kwargs):
        calls.append(kwargs["now"])
        return {"ok": False, "published": False, "stage": "still_degraded", "structure_id": "wbs",
                "elapsed_seconds": 1.0}

    monkeypatch.setattr(worker_module, "run_structure_cycle", cycle)
    worker._structure_backlog_tick()
    worker._structure_backlog_tick()
    assert calls == [older + timedelta(minutes=2), newer + timedelta(minutes=2)]
    # Both hours are stuck. The next tick must not clear the skip and load the older one again.
    worker._structure_backlog_tick()
    assert calls == [older + timedelta(minutes=2), newer + timedelta(minutes=2)]


def test_a_stuck_hour_is_tried_again_after_the_cooldown(monkeypatch) -> None:
    from orion.substrate.whole_body_structure_producer import (
        BACKLOG_RETRY_HOURS,
        StoredStructureHour,
        StructureHistory,
    )

    worker = _make_worker(monkeypatch)
    moment = datetime(2026, 12, 11, 6, 2, tzinfo=timezone.utc)
    _freeze_now(monkeypatch, moment)
    older = datetime(2026, 12, 10, 1, tzinfo=timezone.utc)
    start = datetime(2026, 12, 9, 6, tzinfo=timezone.utc)
    stored = []
    for i in range(48):
        hour = start + timedelta(hours=i)
        note = ("window's last bucket was never stored",) if hour == older else ()
        missing = 37 if note else 6
        stored.append(StoredStructureHour(
            hour,
            {"meta:window_bus_buckets_missing": missing, "meta:window_body_buckets_missing": 0},
            note,
        ))
    history = StructureHistory(first_window_end=start, hours=stored)
    monkeypatch.setattr(worker_module, "list_stored_structure_hours", lambda uri, *, now: history)
    worker._structure_backlog_skip = {older: moment - timedelta(hours=BACKLOG_RETRY_HOURS, minutes=1)}
    calls = []
    monkeypatch.setattr(
        worker_module,
        "run_structure_cycle",
        lambda **kwargs: calls.append(kwargs["now"]) or {
            "ok": False, "published": False, "stage": "still_degraded", "structure_id": "wbs",
            "elapsed_seconds": 1.0,
        },
    )
    worker._structure_backlog_tick()
    assert calls == [older + timedelta(minutes=2)]
