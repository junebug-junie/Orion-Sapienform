"""The classify retry's two reads leave out turns somebody else opened, against a real (disposable) Postgres.

Same ORION_MEMORY_EPISODE_TEST_DATABASE_URL contract as test_missed_turns_pg.py. Invented rows only.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")


def _load(rel_path: str, name: str):
    for key in list(sys.modules):
        if key == "app" or key.startswith("app."):
            del sys.modules[key]
    sys.path.insert(0, str(SERVICE_ROOT))
    spec = importlib.util.spec_from_file_location(name, SERVICE_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


retry = _load("app/retry_degraded_classifies.py", "mc_retry_speaker_pg")

CHAT_LOG = """
CREATE TABLE chat_history_log (correlation_id varchar, prompt text, response text, spark_meta jsonb,
  session_id varchar, created_at timestamp without time zone, speaker text)
"""


def test_only_junipers_turns_are_scored_again_and_only_hers_are_the_baseline(monkeypatch):
    import asyncpg

    asked: dict[str, list[str]] = {}

    async def classify(_bus, *, turn, prior_turns, settings):
        asked[turn.correlation_id] = [t["correlation_id"] for t in prior_turns]
        return {"memory_classify_status": "ok"}

    monkeypatch.setattr(retry, "classify_turn", classify)
    monkeypatch.setattr(retry, "publish_spark_meta_patch", AsyncMock())

    async def main():
        name = f"memretry_{uuid.uuid4().hex[:10]}"
        admin = await asyncpg.connect(ADMIN_DSN)
        await admin.execute(f'CREATE DATABASE "{name}"')
        pool = await asyncpg.create_pool(dsn=ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}", min_size=1, max_size=2)
        try:
            await pool.execute(CHAT_LOG)
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            for minutes, corr, speaker in ((40, "unnamed", None), (30, "hers", "juniper"), (20, "guest", "unknown"),
                                           (10, "last", "juniper")):
                await pool.execute("INSERT INTO chat_history_log VALUES ($1, 'hello', 'reply', '{}', 's', $2, $3)",
                                   corr, now - timedelta(minutes=minutes), speaker)
            await retry.retry_degraded_classifies(
                pool=pool, bus=AsyncMock(), window_store=AsyncMock(), suggest_runner=AsyncMock())
        finally:
            await pool.close()
            await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            await admin.close()

    asyncio.run(main())
    assert asked == {"unnamed": [], "hers": ["unnamed"], "last": ["unnamed", "hers"]}
