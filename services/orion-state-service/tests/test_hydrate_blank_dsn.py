"""A blank Postgres URL is the hydrate switched off, not a failed query."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import _hydrate_from_postgres, settings


def test_blank_dsn_logs_reads_off_and_does_not_connect(monkeypatch) -> None:
    monkeypatch.setattr(settings, "postgres_uri", "  ")
    warned: list[str] = []
    monkeypatch.setattr("app.main.logger.warning", lambda msg, *args, **kwargs: warned.append(str(msg)))

    async def connect(**kwargs):
        raise AssertionError(f"connect attempted: {sorted(kwargs)}")

    monkeypatch.setattr("app.main.fetch_recent_spark_telemetry_metadata", connect)
    assert asyncio.run(_hydrate_from_postgres(object())) == 0
    assert warned == ["state_pg_no_dsn reads off"]


def test_permission_denied_and_empty_query_emit_distinct_logs(monkeypatch) -> None:
    """Issue #5407: blank DSN, 42501 denial, and empty query produce three distinct log lines."""
    monkeypatch.setattr(settings, "postgres_uri", "postgresql://orion_state_service:pw@db:5432/conjourney")
    warned: list[str] = []
    infos: list[str] = []
    monkeypatch.setattr("app.main.logger.warning", lambda msg, *args, **kwargs: warned.append(str(msg)))
    monkeypatch.setattr("app.main.logger.info", lambda msg, *args, **kwargs: infos.append(str(msg)))

    class _PermDenied(Exception):
        sqlstate = "42501"

    async def denied(**kwargs):
        raise _PermDenied("permission denied for table spark_telemetry")

    monkeypatch.setattr("app.main.fetch_recent_spark_telemetry_metadata", denied)
    assert asyncio.run(_hydrate_from_postgres(object())) == 0
    assert any("state_pg_permission_denied" in m and "42501" in m for m in warned)

    async def empty(**kwargs):
        return []

    monkeypatch.setattr("app.main.fetch_recent_spark_telemetry_metadata", empty)
    assert asyncio.run(_hydrate_from_postgres(object())) == 0
    assert infos == ["state_pg_empty rows=0"]
