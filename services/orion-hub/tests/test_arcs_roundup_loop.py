import asyncio
from datetime import datetime, timezone

from scripts.arcs_roundup_loop import ArcsRoundupLoop, should_write


def test_should_write_at_six_denver_or_when_today_is_missing():
    # 13:00 UTC = 06:00 Denver in December (MST, UTC-7)
    six = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    later = datetime(2026, 12, 25, 18, 0, tzinfo=timezone.utc)
    assert should_write(now=six, newest_day=None, hour=6, tz_name="America/Denver") is True
    assert should_write(now=later, newest_day="2026-12-25", hour=6, tz_name="America/Denver") is False
    assert should_write(now=later, newest_day="2026-12-24", hour=6, tz_name="America/Denver") is True
    assert should_write(now=datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc),
                        newest_day="2026-12-25", hour=6, tz_name="America/Denver") is False
    # 12:00 UTC = 05:00 Denver: yesterday's row stays until 06:00 unless Hub just started.
    assert should_write(now=datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc),
                        newest_day="2026-12-24", hour=6, tz_name="America/Denver") is False


class FakePool:
    def __init__(self):
        self.rows = {}
        self.fail = False

    def acquire(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def fetchrow(self, sql, *args):
        if "ORDER BY day_id DESC" in sql:
            if not self.rows:
                return None
            day = max(self.rows)
            return self.rows[day]
        return self.rows.get(args[0])

    async def execute(self, sql, *args):
        if self.fail:
            raise RuntimeError("db down")
        if sql.strip().upper().startswith("DELETE"):
            return
        day, written_at, payload, sources = args
        self.rows[str(day)] = {"day_id": day, "written_at": written_at,
                               "payload": payload, "sources": sources}


def test_write_today_upserts_and_failed_write_keeps_yesterday(monkeypatch):
    pool = FakePool()
    pool.rows["2026-12-24"] = {"day_id": "2026-12-24", "payload": {"day": "2026-12-24"},
                               "written_at": "x", "sources": {}}

    async def fake_gather(**_k):
        return (
            [{"number": 2, "title": "open sky", "state": "open", "draft": False,
              "merged_at": None, "updated_at": "2026-12-25T13:00:00Z",
              "files": ["docs/superpowers/specs/a.md"]}],
            [],
            {"github": {"status": "ok"}, "universe": {"status": "ok"}},
        )

    monkeypatch.setattr("scripts.arcs_roundup_loop.gather", fake_gather)
    loop = ArcsRoundupLoop(enabled=True, pool_provider=lambda: pool,
                           repo="junebug-junie/Orion-Sapienform",
                           universe_url="http://map.test", token="t",
                           tz_name="America/Denver", hour=6)
    asyncio.run(loop.write_today(now=datetime(2026, 12, 25, 18, tzinfo=timezone.utc)))
    assert "2026-12-25" in pool.rows
    pool.fail = True
    try:
        asyncio.run(loop.write_today(now=datetime(2026, 12, 26, 18, tzinfo=timezone.utc)))
    except RuntimeError:
        pass
    assert "2026-12-24" in pool.rows
