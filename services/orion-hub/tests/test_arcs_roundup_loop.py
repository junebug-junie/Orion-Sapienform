import asyncio
import json
import logging
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import asyncpg
import pytest

from orion.dev_arcs.store import PRUNE_SQL, is_missing_table

# Patch this module object, not the dotted name: other Hub tests drop scripts.* from sys.modules, and
# a patch by name then lands on a fresh copy while this file runs the old one (and asks real GitHub).
import scripts.arcs_roundup_loop as loop_mod

KEEP_DAYS = loop_mod.KEEP_DAYS
ArcsRoundupLoop = loop_mod.ArcsRoundupLoop
should_write = loop_mod.should_write

DENVER = ZoneInfo("America/Denver")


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
        self.executed = []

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
        self.executed.append((sql, args))
        if sql.strip().upper().startswith("DELETE"):
            cutoff = str(args[0])[:10]
            for day in list(self.rows):
                if str(day)[:10] < cutoff:
                    del self.rows[day]
            return
        day, written_at, payload, sources = args
        self.rows[str(day)] = {"day_id": day, "written_at": written_at,
                               "payload": payload, "sources": sources}


def _fake_gather_ok():
    async def fake_gather(**_k):
        return (
            [{"number": 2, "title": "open sky", "state": "open", "draft": False,
              "merged_at": None, "updated_at": "2026-12-25T13:00:00Z",
              "files": ["docs/superpowers/specs/a.md"]}],
            [],
            {"github": {"status": "ok"}, "universe": {"status": "ok"}},
        )
    return fake_gather


def _loop(pool, pool_provider=None):
    return ArcsRoundupLoop(
        enabled=True,
        pool_provider=pool_provider or (lambda: pool),
        repo="junebug-junie/Orion-Sapienform",
        universe_url="http://map.test",
        token="t",
        tz_name="America/Denver",
        hour=6,
    )


def _denver_today() -> str:
    return datetime.now(timezone.utc).astimezone(DENVER).date().isoformat()


async def _await_named(loop: ArcsRoundupLoop, name: str) -> asyncio.Task:
    tasks = [task for task in loop._tasks if task.get_name() == name]
    assert tasks, f"start() must schedule {name} as a task"
    return tasks[0]


def test_write_today_upserts_and_failed_write_keeps_yesterday(monkeypatch):
    pool = FakePool()
    pool.rows["2026-12-24"] = {"day_id": "2026-12-24", "payload": {"day": "2026-12-24"},
                               "written_at": "x", "sources": {}}

    monkeypatch.setattr(loop_mod, "gather", _fake_gather_ok())
    loop = _loop(pool)
    asyncio.run(loop.write_today(now=datetime(2026, 12, 25, 18, tzinfo=timezone.utc)))
    assert "2026-12-25" in pool.rows
    pool.fail = True
    try:
        asyncio.run(loop.write_today(now=datetime(2026, 12, 26, 18, tzinfo=timezone.utc)))
    except RuntimeError:
        pass
    assert "2026-12-24" in pool.rows
    assert "2026-12-26" not in pool.rows


def test_write_today_prunes_rows_older_than_keep_days(monkeypatch):
    pool = FakePool()
    write_day = date(2026, 12, 25)
    cutoff = write_day - timedelta(days=KEEP_DAYS)
    stale = (cutoff - timedelta(days=1)).isoformat()
    kept = cutoff.isoformat()
    pool.rows[stale] = {"day_id": stale, "payload": {"day": stale},
                        "written_at": "x", "sources": {}}
    pool.rows[kept] = {"day_id": kept, "payload": {"day": kept},
                       "written_at": "x", "sources": {}}

    monkeypatch.setattr(loop_mod, "gather", _fake_gather_ok())
    loop = _loop(pool)
    asyncio.run(loop.write_today(now=datetime(2026, 12, 25, 18, tzinfo=timezone.utc)))

    prune_calls = [(sql, args) for sql, args in pool.executed if sql == PRUNE_SQL]
    assert prune_calls, "write_today must run PRUNE_SQL"
    assert prune_calls[0][1][0] == cutoff
    assert stale not in pool.rows
    assert kept in pool.rows
    assert "2026-12-25" in pool.rows


def test_failed_write_logs_arcs_roundup_failed_once(monkeypatch, caplog):
    pool = FakePool()
    pool.fail = True
    monkeypatch.setattr(loop_mod, "gather", _fake_gather_ok())
    loop = _loop(pool)
    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError):
            asyncio.run(loop.write_today(now=datetime(2026, 12, 25, 18, tzinfo=timezone.utc)))
    assert caplog.text.count("arcs_roundup_failed") == 1


def test_start_fails_when_pool_provider_returns_none(monkeypatch):
    monkeypatch.setattr(loop_mod, "gather", _fake_gather_ok())
    loop = _loop(None, pool_provider=lambda: None)

    async def run():
        with pytest.raises(RuntimeError, match="memory_pg_pool"):
            await loop._newest_row()
        await loop.start()
        start_write = await _await_named(loop, "arcs_roundup_start")
        with pytest.raises(RuntimeError, match="memory_pg_pool"):
            await start_write
        await loop.stop()

    asyncio.run(run())


def test_start_does_not_await_write_today(monkeypatch):
    pool = FakePool()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow_gather(**_k):
        entered.set()
        await release.wait()
        return await _fake_gather_ok()()

    monkeypatch.setattr(loop_mod, "gather", slow_gather)
    loop = _loop(pool)

    async def run():
        await asyncio.wait_for(loop.start(), timeout=1)
        await asyncio.wait_for(entered.wait(), timeout=1)
        assert _denver_today() not in pool.rows
        release.set()
        start_write = await _await_named(loop, "arcs_roundup_start")
        await asyncio.wait_for(start_write, timeout=1)
        await loop.stop()

    asyncio.run(run())
    assert _denver_today() in pool.rows


def test_start_writes_when_today_is_missing_even_if_yesterday_exists(monkeypatch):
    pool = FakePool()
    after_six = datetime(2026, 12, 25, 18, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(loop_mod, "_now", lambda: after_six)
    pool.rows["2026-12-24"] = {"day_id": "2026-12-24", "payload": {"day": "2026-12-24"},
                               "written_at": "x", "sources": {}}
    monkeypatch.setattr(loop_mod, "gather", _fake_gather_ok())
    loop = _loop(pool)

    async def run():
        await loop.start()
        start_write = await _await_named(loop, "arcs_roundup_start")
        await asyncio.wait_for(start_write, timeout=1)
        await loop.stop()

    asyncio.run(run())
    assert "2026-12-25" in pool.rows
    assert "2026-12-24" in pool.rows


def test_start_before_six_does_not_pin_the_day_when_yesterday_exists(monkeypatch):
    pool = FakePool()
    before_six = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)  # 03:00 Denver
    monkeypatch.setattr(loop_mod, "_now", lambda: before_six)
    pool.rows["2026-12-24"] = {"day_id": "2026-12-24", "payload": {"day": "2026-12-24"},
                               "written_at": "x", "sources": {}}
    gathered = {"n": 0}

    async def counting_gather(**_k):
        gathered["n"] += 1
        return await _fake_gather_ok()()

    monkeypatch.setattr(loop_mod, "gather", counting_gather)
    loop = _loop(pool)

    async def run():
        await loop.start()
        start_write = await _await_named(loop, "arcs_roundup_start")
        await asyncio.wait_for(start_write, timeout=1)
        await loop.stop()

    asyncio.run(run())
    assert gathered["n"] == 0
    assert "2026-12-25" not in pool.rows
    assert "2026-12-24" in pool.rows


def test_unread_today_is_retried_after_an_hour_not_every_tick(monkeypatch):
    pool = FakePool()
    written = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    pool.rows["2026-12-25"] = {
        "day_id": "2026-12-25",
        "written_at": written,
        "payload": {"day": "2026-12-25", "arcs": [], "no_spec": {"prs": []}},
        "sources": {"github": {"status": "UNREAD", "reason": "github down"},
                    "universe": {"status": "ok"}},
    }
    gathered = {"n": 0}

    async def counting_gather(**_k):
        gathered["n"] += 1
        return await _fake_gather_ok()()

    monkeypatch.setattr(loop_mod, "gather", counting_gather)
    loop = _loop(pool)

    asyncio.run(loop._tick_at(datetime(2026, 12, 25, 13, 30, tzinfo=timezone.utc)))
    assert gathered["n"] == 0
    asyncio.run(loop._tick_at(datetime(2026, 12, 25, 14, 0, tzinfo=timezone.utc)))
    assert gathered["n"] == 1
    sources = pool.rows["2026-12-25"]["sources"]
    if isinstance(sources, str):
        sources = json.loads(sources)
    assert sources["github"]["status"] == "ok"


OK = {"status": "ok"}
UNREAD = {"status": "UNREAD", "reason": "http_403"}


def _gather_giving(sources, *, unread_prs=(), counter=None):
    async def fake(**_k):
        if counter is not None:
            counter["n"] += 1
        prs = [] if sources["github"] is UNREAD else [
            {"number": n, "title": f"pr {n}", "state": "open", "files": [] if n in unread_prs else ["docs/superpowers/specs/a.md"],
             **({"files_unread": True} if n in unread_prs else {})} for n in (1, 2, 3)]
        return prs, [], sources
    return fake


def test_a_retry_never_replaces_the_page_with_a_worse_one(monkeypatch):
    first, second, third = (datetime(2026, 12, 25, h, 0, tzinfo=timezone.utc) for h in (13, 14, 15))

    def page_after(first_gather, retry_gather, last_gather):
        pool, loop = FakePool(), None
        loop = _loop(pool)
        for at, g in ((first, first_gather), (second, retry_gather)):
            monkeypatch.setattr(loop_mod, "gather", g)
            asyncio.run(loop._tick_at(at))
        kept = pool.rows["2026-12-25"]["written_at"]
        monkeypatch.setattr(loop_mod, "gather", last_gather)
        asyncio.run(loop._tick_at(third))
        return kept, pool.rows["2026-12-25"]["written_at"]

    whole = _gather_giving({"github": OK, "universe": OK})
    no_map = _gather_giving({"github": OK, "universe": UNREAD})
    no_github = _gather_giving({"github": UNREAD, "universe": OK})
    one = _gather_giving({"github": OK, "universe": OK}, unread_prs=(1,))
    two = _gather_giving({"github": OK, "universe": OK}, unread_prs=(1, 2))
    assert page_after(no_map, no_github, whole) == (first, third)
    assert page_after(one, no_github, whole) == (first, third)
    assert page_after(one, two, whole) == (first, third)
    assert page_after(two, one, whole) == (second, third)


def test_a_failing_write_or_a_kept_page_does_not_gather_every_minute(monkeypatch):
    start = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)

    def gathers(pool, at, minutes):
        loop, counter = _loop(pool), {"n": 0}
        monkeypatch.setattr(loop_mod, "gather", _gather_giving({"github": UNREAD, "universe": OK}, counter=counter))
        for m in range(minutes):
            try:
                asyncio.run(loop._tick_at(at + timedelta(minutes=m)))
            except RuntimeError:
                pass
        return counter["n"]

    pool = FakePool()
    pool.fail = True
    assert gathers(pool, start, 20) == 2      # missing page, write fails: every 10 minutes
    pool.rows["2026-12-25"] = {"day_id": "2026-12-25", "written_at": start, "payload": {},
                               "sources": {"github": OK, "universe": UNREAD}}
    assert gathers(pool, start + timedelta(hours=1), 59) == 1   # retry reads less and is not stored: hourly


def test_a_failed_tick_and_a_failed_start_read_each_log_once(monkeypatch, caplog):
    class Down(FakePool):
        async def fetchrow(self, sql, *args):
            raise RuntimeError("connection refused")

    monkeypatch.setattr(loop_mod, "gather", _fake_gather_ok())
    monkeypatch.setattr(loop_mod, "TICK_SEC", 0)
    write_fails = FakePool()
    write_fails.fail = True

    async def ticks():
        task = asyncio.create_task(_loop(write_fails)._tick_loop())
        await asyncio.sleep(0.05)
        task.cancel()

    with caplog.at_level(logging.ERROR):
        asyncio.run(ticks())
        assert caplog.text.count("arcs_roundup_failed") == 1
        caplog.clear()
        with pytest.raises(RuntimeError):
            asyncio.run(_loop(Down())._start_write())
        assert caplog.text.count("arcs_roundup_failed") == 1


def test_start_skips_write_when_today_already_exists(monkeypatch):
    pool = FakePool()
    today = _denver_today()
    pool.rows[today] = {"day_id": today, "payload": {"day": today, "kept": True},
                        "written_at": "x", "sources": {}}
    gathered = {"n": 0}

    async def counting_gather(**_k):
        gathered["n"] += 1
        return await _fake_gather_ok()()

    monkeypatch.setattr(loop_mod, "gather", counting_gather)
    loop = _loop(pool)

    async def run():
        await loop.start()
        start_write = await _await_named(loop, "arcs_roundup_start")
        await asyncio.wait_for(start_write, timeout=1)
        await loop.stop()

    asyncio.run(run())
    assert gathered["n"] == 0
    assert pool.rows[today]["payload"]["kept"] is True


def test_start_write_failure_logs_arcs_roundup_failed_once(monkeypatch, caplog):
    pool = FakePool()
    pool.fail = True
    monkeypatch.setattr(loop_mod, "gather", _fake_gather_ok())
    loop = _loop(pool)

    async def run():
        await loop.start()
        start_write = await _await_named(loop, "arcs_roundup_start")
        with pytest.raises(RuntimeError):
            await start_write
        await loop.stop()

    with caplog.at_level(logging.ERROR):
        asyncio.run(run())
    assert caplog.text.count("arcs_roundup_failed") == 1


class MissingTablePool(FakePool):
    def __init__(self):
        super().__init__()
        self.missing = True

    async def fetchrow(self, sql, *args):
        if self.missing:
            raise asyncpg.exceptions.UndefinedTableError('relation "orion_dev_arc_roundup" does not exist')
        return await super().fetchrow(sql, *args)


def test_missing_table_logs_one_line_then_writes_once_the_table_exists(monkeypatch, caplog):
    pool = MissingTablePool()
    gathered = {"n": 0}

    async def counting_gather(**_k):
        gathered["n"] += 1
        return await _fake_gather_ok()()

    monkeypatch.setattr(loop_mod, "gather", counting_gather)
    loop = _loop(pool)

    async def run():
        await loop._start_write()
        for _ in range(3):
            await loop._tick()
        assert gathered["n"] == 0
        pool.missing = False
        await loop._tick()

    with caplog.at_level(logging.INFO):
        asyncio.run(run())
    assert caplog.text.count("arcs_roundup_table_missing") == 1
    assert "arcs_roundup_failed" not in caplog.text
    assert "Traceback" not in caplog.text
    assert gathered["n"] == 1
    assert _denver_today() in pool.rows


def test_only_a_missing_table_counts_as_a_missing_table():
    exc = asyncpg.exceptions
    assert is_missing_table(exc.UndefinedTableError('relation "orion_dev_arc_roundup" does not exist'))
    assert not is_missing_table(exc.UndefinedColumnError('column "x" of relation "orion_dev_arc_roundup" does not exist'))
    assert not is_missing_table(exc.InsufficientPrivilegeError("permission denied for table orion_dev_arc_roundup"))


def test_another_read_error_still_raises():
    class Down(FakePool):
        async def fetchrow(self, sql, *args):
            raise RuntimeError("connection refused")

    with pytest.raises(RuntimeError, match="connection refused"):
        asyncio.run(_loop(Down())._tick())
