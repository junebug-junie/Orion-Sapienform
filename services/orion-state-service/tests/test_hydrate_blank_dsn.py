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
