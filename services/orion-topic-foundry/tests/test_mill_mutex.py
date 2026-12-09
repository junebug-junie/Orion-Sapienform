"""A second POST /runs/train waits on the shared vector-host mill (issue #4424).

One train embeds at a time. A queued run, or a running run whose stage is
missing or "training", holds the mill. A running enrich pass does not.
"""

from __future__ import annotations

import pathlib
import zlib
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException

from app.models import RunTrainRequest
from app.routers import runs as runs_module
from app.storage import repository as repository_module

HOLDER_ID = "33333333-3333-3333-3333-333333333333"
SPECS = {
    "dataset": {
        "dataset_id": "22222222-2222-2222-2222-222222222222",
        "name": "ds",
        "source_table": "chat_history_log",
        "id_column": "correlation_id",
        "time_column": "created_at",
        "text_columns": ["prompt", "response"],
        "created_at": "2026-08-29T00:00:00+00:00",
    },
}


def test_lock_key_is_the_named_crc32():
    assert repository_module.VECTOR_HOST_MILL_ADVISORY_LOCK_KEY == (
        zlib.crc32(b"topic_foundry_vector_host_mill") & 0x7FFFFFFF
    )
    assert repository_module.VECTOR_HOST_MILL_ADVISORY_LOCK_KEY == 1315557284


class _SinkCursor:
    def __init__(self, sink):
        self.sink = sink

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.sink.append((sql, params))

    def fetchone(self):
        return None


class _SinkConn:
    def __init__(self, sink):
        self.sink = sink

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self, cursor_factory=None):
        return _SinkCursor(self.sink)


def test_mill_holder_query_shape(monkeypatch):
    sink = []
    monkeypatch.setattr(repository_module, "pg_conn", lambda: _SinkConn(sink))
    assert repository_module.fetch_vector_host_mill_holder() is None
    sql, params = sink[0]
    normalized = " ".join(sql.split())
    assert normalized == (
        "SELECT * FROM topic_foundry_runs "
        "WHERE ( status = 'queued' "
        "OR ( status = 'running' AND ( stage IS NULL OR btrim(stage) = '' "
        "OR lower(stage) = 'training' "
        "OR lower(stage) = 'mill_hold' ) ) ) "
        "AND coalesce(started_at, created_at) > (now() - make_interval(secs => %s)) "
        "ORDER BY created_at ASC LIMIT 1"
    )
    assert params == (repository_module.DEFAULT_MILL_HOLDER_MAX_AGE_SEC,)


def _stage_holds_mill(stage) -> bool:
    if stage is None:
        return True
    text = str(stage).strip()
    return text == "" or text.lower() in {"training", "mill_hold"}


def _row_holds_mill(row, *, max_age_sec=None) -> bool:
    if row.get("status") == "queued":
        status_ok = True
    elif row.get("status") == "running" and _stage_holds_mill(row.get("stage")):
        status_ok = True
    else:
        status_ok = False
    if not status_ok:
        return False
    # Mirror the SQL age bound so a wrong coalesce/param cannot hide in the fake.
    age = repository_module.DEFAULT_MILL_HOLDER_MAX_AGE_SEC if max_age_sec is None else max_age_sec
    stamp = row.get("started_at") or row.get("created_at")
    if stamp is None:
        return True
    now = datetime.now(timezone.utc)
    if getattr(stamp, "tzinfo", None) is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return (now - stamp).total_seconds() <= float(age)


class _MillCursor:
    def __init__(self, db):
        self.db = db
        self._pending = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        text = " ".join(sql.split())
        self.db["statements"].append((text, params))
        self._pending = None
        lowered = text.lower()
        if "pg_advisory_xact_lock" in lowered:
            return
        if lowered.lstrip().startswith("select") and "topic_foundry_runs" in lowered:
            age = None
            if params:
                age = params[0] if isinstance(params, (list, tuple)) else params
            holders = [row for row in self.db["rows"] if _row_holds_mill(row, max_age_sec=age)]
            holders.sort(key=lambda row: row["created_at"])
            self._pending = dict(holders[0]) if holders else None
            return
        if not lowered.lstrip().startswith("insert"):
            return
        if "topic_foundry_events" in lowered:
            self.db.setdefault("events", []).append(params)
            return
        if "topic_foundry_runs" in lowered:
            self.db["inserts"].append(params)
            self.db["rows"].append(
                {
                    "run_id": params[0],
                    "status": params[5],
                    "stage": params[6],
                    "created_at": params[9],
                }
            )

    def fetchone(self):
        return self._pending


class _MillConn:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self, cursor_factory=None):
        return _MillCursor(self.db)


def _db():
    return {"rows": [], "statements": [], "inserts": []}


def _seed(db, *, status, stage, run_id=HOLDER_ID, created_at=None):
    db["rows"].append(
        {
            "run_id": run_id,
            "status": status,
            "stage": stage,
            # Default must be inside the mill age bound or the fake age filter
            # treats the seed as stranded residue (Orion R2).
            "created_at": created_at or datetime.now(timezone.utc),
        }
    )


def _install_db(monkeypatch, db):
    monkeypatch.setattr(repository_module, "pg_conn", lambda: _MillConn(db))


def _train_request(**kw):
    return RunTrainRequest(
        model_id=uuid4(),
        dataset_id=UUID(SPECS["dataset"]["dataset_id"]),
        start_at=datetime(2026, 9, 29, tzinfo=timezone.utc),
        end_at=datetime(2026, 10, 29, tzinfo=timezone.utc),
        **kw,
    )


def _install_endpoint(monkeypatch, db, *, existing=None):
    _install_db(monkeypatch, db)
    calls = {"enqueued": [], "bare_create": []}
    model_row = {
        "windowing_spec": {},
        "model_spec": {"embedding_source_url": "http://vector-host:8320/embedding"},
        "enrichment_spec": None,
    }
    monkeypatch.setattr(runs_module, "fetch_model", lambda model_id: model_row)
    monkeypatch.setattr(
        runs_module,
        "fetch_dataset",
        lambda dataset_id: SPECS["dataset"] | {"dataset_id": str(dataset_id)},
    )
    monkeypatch.setattr(runs_module, "fetch_run_by_spec_hash", lambda *a, **k: existing)
    monkeypatch.setattr(
        runs_module,
        "create_run",
        lambda run: calls["bare_create"].append(run),
        raising=False,
    )
    monkeypatch.setattr(runs_module, "enqueue_training", lambda *a, **k: calls["enqueued"].append(a))
    return calls


def _statement_kinds(db):
    kinds = []
    for sql, _params in db["statements"]:
        lowered = sql.lower()
        if "pg_advisory_xact_lock" in lowered:
            kinds.append("lock")
        elif lowered.lstrip().startswith("select"):
            kinds.append("select")
        elif lowered.lstrip().startswith("insert"):
            kinds.append("insert")
    return kinds


@pytest.mark.parametrize(
    "status,stage",
    [
        ("queued", "training"),
        ("queued", None),
        ("running", "training"),
        ("running", "Training"),
        ("running", None),
        ("running", ""),
        ("running", "   "),
    ],
)
def test_train_refuses_when_mill_is_held(monkeypatch, status, stage):
    db = _db()
    _seed(db, status=status, stage=stage)
    calls = _install_endpoint(monkeypatch, db)
    with pytest.raises(HTTPException) as exc:
        runs_module.train_run_endpoint(_train_request(), background_tasks=None)
    assert exc.value.status_code == 409
    assert exc.value.detail == {
        "reason": "vector_host_busy",
        "holding_run_id": HOLDER_ID,
        "status": status,
        "stage": stage,
    }
    assert calls["bare_create"] == []
    assert calls["enqueued"] == []
    assert db["inserts"] == []
    # lock + holder select, then mill.busy event insert (issue #4517)
    assert _statement_kinds(db) == ["lock", "select", "insert"]
    assert len(db.get("events", [])) == 1
    lock_params = [params for sql, params in db["statements"] if "pg_advisory_xact_lock" in sql]
    assert lock_params == [(repository_module.VECTOR_HOST_MILL_ADVISORY_LOCK_KEY,)]


def test_force_does_not_bypass_the_mill(monkeypatch):
    db = _db()
    _seed(db, status="running", stage="training")
    calls = _install_endpoint(monkeypatch, db)
    with pytest.raises(HTTPException) as exc:
        runs_module.train_run_endpoint(_train_request(force=True), background_tasks=None)
    assert exc.value.status_code == 409
    assert exc.value.detail["reason"] == "vector_host_busy"
    assert calls["enqueued"] == []
    assert db["inserts"] == []
    assert len(db.get("events", [])) == 1


def test_running_enriching_does_not_hold_the_mill(monkeypatch):
    db = _db()
    _seed(db, status="running", stage="enriching")
    calls = _install_endpoint(monkeypatch, db)
    resp = runs_module.train_run_endpoint(_train_request(), background_tasks=None)
    assert resp.status == "queued"
    assert calls["bare_create"] == []
    assert len(calls["enqueued"]) == 1
    assert len(db["inserts"]) == 1
    assert _statement_kinds(db) == ["lock", "select", "insert"]
    run_insert_sql = next(
        sql
        for sql, _params in db["statements"]
        if sql.lstrip().lower().startswith("insert") and "topic_foundry_runs" in sql.lower()
    )
    assert "run_id, model_id, dataset_id, specs, spec_hash, status, stage, stats, artifact_paths" in run_insert_sql


def test_second_train_sees_the_first_insert_and_refuses(monkeypatch):
    db = _db()
    calls = _install_endpoint(monkeypatch, db)
    first = runs_module.train_run_endpoint(_train_request(), background_tasks=None)
    assert first.status == "queued"
    assert len(db["inserts"]) == 1
    assert len(calls["enqueued"]) == 1
    with pytest.raises(HTTPException) as exc:
        runs_module.train_run_endpoint(_train_request(), background_tasks=None)
    assert exc.value.status_code == 409
    assert exc.value.detail["reason"] == "vector_host_busy"
    assert exc.value.detail["holding_run_id"] == str(first.run_id)
    assert exc.value.detail["status"] == "queued"
    assert exc.value.detail["stage"] == "training"
    assert len(db["inserts"]) == 1
    assert len(db.get("events", [])) == 1
    assert len(calls["enqueued"]) == 1
    assert calls["bare_create"] == []


def test_spec_hash_dedup_returns_before_the_mill_check(monkeypatch):
    db = _db()
    existing = {"run_id": HOLDER_ID, "status": "running"}
    calls = _install_endpoint(monkeypatch, db, existing=existing)
    resp = runs_module.train_run_endpoint(_train_request(), background_tasks=None)
    assert str(resp.run_id) == HOLDER_ID
    assert resp.status == "running"
    assert db["statements"] == []
    assert db["inserts"] == []
    assert calls["enqueued"] == []


def test_fetch_holder_skips_enriching_and_keeps_the_oldest_queued(monkeypatch):
    from datetime import timedelta

    db = _db()
    now = datetime.now(timezone.utc)
    older = now - timedelta(seconds=30)
    newer = now - timedelta(seconds=10)
    _seed(db, status="running", stage="enriching", run_id="enriching", created_at=older)
    _seed(db, status="queued", stage="training", run_id="newer", created_at=newer)
    _seed(db, status="queued", stage=None, run_id="older-queued", created_at=older)
    _install_db(monkeypatch, db)
    row = repository_module.fetch_vector_host_mill_holder()
    assert row["run_id"] == "older-queued"


def test_fetch_holder_ignores_rows_older_than_age_bound(monkeypatch):
    """Fake cursor applies the age clause (Orion R2 on PR #4527)."""
    db = _db()
    aged = datetime(2026, 1, 1, tzinfo=timezone.utc)
    young = datetime.now(timezone.utc)
    _seed(db, status="running", stage="training", run_id="aged", created_at=aged)
    _seed(db, status="queued", stage="training", run_id="young", created_at=young)
    _install_db(monkeypatch, db)
    row = repository_module.fetch_vector_host_mill_holder(max_age_sec=3600)
    assert row["run_id"] == "young"
    db2 = _db()
    _seed(db2, status="running", stage="training", run_id="only-aged", created_at=aged)
    _install_db(monkeypatch, db2)
    assert repository_module.fetch_vector_host_mill_holder(max_age_sec=3600) is None


def test_train_route_records_mill_busy_event() -> None:
    """Refused trains write topic_foundry_events kind=mill.busy (issue #4517)."""
    source = pathlib.Path(__file__).resolve().parents[1].joinpath("app/routers/runs.py").read_text()
    assert 'kind="mill.busy"' in source or "kind='mill.busy'" in source
    assert "create_event(" in source


def test_drift_endpoint_maps_mill_busy_to_409() -> None:
    source = pathlib.Path(__file__).resolve().parents[1].joinpath("app/routers/drift.py").read_text()
    assert "MillBusyError" in source
    assert "vector_host_busy" in source


def test_drift_mill_hold_is_released_on_success_and_error(monkeypatch):
    """Ephemeral drift hold must delete_run in finally (issue #4480)."""
    from app.services import drift as drift_module

    deleted: list = []
    created: list = []

    model_id = uuid4()
    dataset_id = uuid4()
    run_row = {
        "model_id": str(model_id),
        "dataset_id": str(dataset_id),
        # enrichment: null matches live completed-run JSON; drift must coerce it.
        "specs": {
            "dataset": SPECS["dataset"],
            "windowing": {},
            "model": {"embedding_source_url": "http://vector-host:8320/embedding"},
            "enrichment": None,
        },
    }

    monkeypatch.setattr(
        drift_module,
        "fetch_active_model_by_name",
        lambda name: {"model_id": str(model_id), "version": "v1"},
    )
    monkeypatch.setattr(drift_module, "fetch_latest_completed_run", lambda mid: run_row)
    monkeypatch.setattr(
        drift_module,
        "create_run_if_mill_free",
        lambda run: created.append(run.run_id) or None,
    )
    monkeypatch.setattr(drift_module, "delete_run", lambda rid: deleted.append(rid))
    monkeypatch.setattr(
        drift_module,
        "_load_baseline_distribution",
        lambda *a, **k: ({}, 0.0, 0.0),
    )

    # Empty baseline → early return after hold; finally must still release.
    drift_id, status = drift_module.run_drift_check(
        model_name="orion",
        window_days=None,
        window_hours=24,
        threshold_js=None,
        threshold_outlier=None,
        window_label="daily",
    )
    assert status == "skipped"
    assert len(created) == 1
    assert deleted == created

    deleted.clear()
    created.clear()

    def boom(*a, **k):
        raise RuntimeError("embed blew up")

    monkeypatch.setattr(drift_module, "_load_baseline_distribution", boom)
    with pytest.raises(RuntimeError, match="embed blew up"):
        drift_module.run_drift_check(
            model_name="orion",
            window_days=None,
            window_hours=24,
            threshold_js=None,
            threshold_outlier=None,
            window_label="daily",
        )
    assert len(created) == 1
    assert deleted == created
