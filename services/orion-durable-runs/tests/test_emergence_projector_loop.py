"""Unit tests for services/orion-durable-runs/app/emergence_projector_loop.py."""
from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

SERVICE_DIR = Path(__file__).resolve().parents[1]
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from app.emergence_projector_loop import (  # noqa: E402
    EMERGENCE_ADVISORY_LOCK_KEY,
    EmergenceProjectorLoop,
)
from app.settings import Settings  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    (tmp_path / "wiki").mkdir()
    (tmp_path / "wiki" / "long-ago.md").write_text("wiki:long-ago v1 turn:t-0 written:2026-01-01T00:00:00Z\nTitle\nBody\n")   # no page at all is a fault
    monkeypatch.setenv("ORION_EMERGENCE_WIKI_DIR", str(tmp_path / "wiki"))     # never the live one, which is the default


_SIGHTING_ERROR = "boom_sighting"  # a name, so a traceback's source line does not show the text


class _FakeCursor:
    def __init__(self, rows: list[Any], cols: tuple[str, ...] = ()) -> None:
        self._rows = rows
        self.description = [(c,) for c in cols]

    async def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> list[Any]:
        return list(self._rows)


class _FakeTxCtx:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> None:
        self._conn.tx_depth += 1
        self._conn.tx_started += 1

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._conn.tx_depth -= 1
        if exc_type is None:
            self._conn.tx_committed += 1
        else:
            self._conn.tx_rolled_back += 1


class _FakeConn:
    def __init__(
        self,
        *,
        locked: bool = True,
        fail_on_sighting: bool = False,
        fail_on_unlock: bool = False,
        long_url: bool = False,
        tuple_rows: bool = False,
        no_acts: bool = False,
        many_wants: int = 0,
    ) -> None:
        self.no_acts = no_acts
        self.many_wants = many_wants
        self.locked = locked
        self.fail_on_sighting = fail_on_sighting
        self.fail_on_unlock = fail_on_unlock
        self.long_url = long_url
        self.tuple_rows = tuple_rows
        self.executed: list[tuple[str, tuple[Any, ...], int]] = []
        self.unlocked = False
        self.tx_depth = 0
        self.tx_started = 0
        self.tx_committed = 0
        self.tx_rolled_back = 0

    def transaction(self) -> _FakeTxCtx:
        return _FakeTxCtx(self)

    async def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
        self.executed.append((sql, params, self.tx_depth))
        if "pg_try_advisory_lock" in sql:
            assert params == (EMERGENCE_ADVISORY_LOCK_KEY,)
            return _FakeCursor([(self.locked,)] if self.tuple_rows else [{"locked": self.locked}], ("locked",))
        if "pg_advisory_unlock" in sql:
            if self.fail_on_unlock:
                raise ConnectionError("connection lost")
            self.unlocked = True
            return _FakeCursor([{"unlocked": True}])
        if "INSERT INTO public.emergence_sighting" in sql:
            if self.fail_on_sighting:
                raise RuntimeError(_SIGHTING_ERROR)
            return _FakeCursor([])
        if "FROM public.grammar_acts a" in sql and not self.no_acts:
            return _FakeCursor([{"act_id": "a1", "parent_act_id": None, "actor": "hub.chat_reply", "verb": "make",
                                 "object_ref": "chat:c1", "correlation_id": "c1", "opened_at": "2026-12-28T02:00:00Z"}])
        if "FROM public.orion_want_event" in sql and self.many_wants:
            return _FakeCursor([{"want_id": f"w{i}", "action": "spoke", "words": "w", "stored_at": "2026-12-28T02:40:00Z"}
                                for i in range(self.many_wants)])
        if "FROM public.orion_want_event" in sql:
            wid = ("want_" + "x" * 300) if self.long_url else "want_abc"
            row = {
                "want_id": wid,
                "action": "spoke",
                "words": "check repeats by place_id",
                "turn_corr": "corr-1",
                "supersedes_event_id": None,
                "at": "2026-12-28T02:40:00Z",
                "stored_at": "2026-12-28T02:40:00Z",
            }
            if self.tuple_rows:
                cols = tuple(row.keys())
                return _FakeCursor([tuple(row.values())], cols)
            return _FakeCursor([row])
        if "FROM public.orion_pursuit WHERE" in sql:
            wid = ("want_" + "x" * 300) if self.long_url else "want_abc"
            return _FakeCursor([
                {
                    "pursuit_id": "pursuit_xyz",
                    "words": "compare grader prompts",
                    "about_ref": None,
                    "opened_by": "orion",
                    "opened_turn_id": "corr-2",
                    "want_id": wid,
                    "state": "waiting",
                    "opened_at": "2026-12-28T04:41:00Z",
                }
            ])
        return _FakeCursor([])


class _FakeConnCtx:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeConn:
        return self._conn

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakePool:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    def connection(self) -> _FakeConnCtx:
        return _FakeConnCtx(self._conn)


class _FakeFalkor:
    def __init__(self) -> None:
        self.commands: list[tuple[object, ...]] = []
        self.closed = False

    def execute_command(self, *args: object) -> list[object]:
        self.commands.append(args)
        if args and args[0] == "GRAPH.RO_QUERY":
            from orion.graph.compact_reply import compact_reply

            assert "--compact" in args
            return compact_reply(["src", "rel", "dst"], [["orion-hub", "PUB", "orion:chat"]])
        return []

    def info(self, section: str = "memory") -> dict[str, int]:
        return {"used_memory_rss": 1_000_000}

    def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_projector_skips_cleanly_when_advisory_lock_busy() -> None:
    conn = _FakeConn(locked=False)
    settings = Settings(_env_file=None, POSTGRES_URI="postgresql://unused", FALKORDB_URI="")
    loop = EmergenceProjectorLoop(
        settings=settings,
        pool=_FakePool(conn),
        now=lambda: datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc),
    )
    res = await loop.tick_once()
    assert res["status"] == "skipped"
    assert res["reason"] == "lock_busy"
    assert loop.health() == res
    assert conn.unlocked is False


@pytest.mark.asyncio
async def test_a_run_without_the_designed_wiring_is_partial_not_ok() -> None:
    class _NoBusGraph(_FakeFalkor):
        def execute_command(self, *args: object) -> list[object]:
            if args and args[0] == "GRAPH.RO_QUERY":
                raise ConnectionError("graph is loading")
            return super().execute_command(*args)

    conn = _FakeConn(locked=True)
    settings = Settings(_env_file=None, POSTGRES_URI="postgresql://unused", FALKORDB_URI="redis://localhost:6380")
    loop = EmergenceProjectorLoop(settings=settings, pool=_FakePool(conn), falkor_client_factory=lambda uri: _NoBusGraph())
    res = await loop.tick_once()
    assert res["status"] == "partial"
    (run,) = [params for sql, params, _ in conn.executed if "INSERT INTO public.emergence_projector_run" in sql]
    assert "partial" in run


@pytest.mark.asyncio
async def test_projector_uses_real_settings_falkordb_uri_atomic_tx_and_truncates_long_refs() -> None:
    conn = _FakeConn(locked=True, long_url=True, tuple_rows=True)
    falkor = _FakeFalkor()
    seen_uris: list[str] = []

    def _factory(uri: str) -> _FakeFalkor:
        seen_uris.append(uri)
        return falkor

    settings = Settings(_env_file=None, POSTGRES_URI="postgresql://unused", FALKORDB_URI="redis://localhost:6380")
    loop = EmergenceProjectorLoop(
        settings=settings,
        pool=_FakePool(conn),
        falkor_client_factory=_factory,
        now=lambda: datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc),
    )
    res = await loop.tick_once()
    assert seen_uris == ["redis://localhost:6380"]
    assert res["status"] == "ok"
    run = next(params for sql, params, _ in conn.executed if "INSERT INTO public.emergence_projector_run" in sql)
    assert '"pursuits": "2026-12-28T04:41:00Z"' in run[14] and '"turns": null' in run[14]
    assert run[1:3] == (30, 2)
    # Nothing is written to FalkorDB: anyone can read and change it (issue #5268), and nothing reads the graph yet.
    assert {c[0] for c in falkor.commands} == {"GRAPH.RO_QUERY"}
    # Orion can read GET /health, and the counts are closed to them.
    health = loop.health()
    assert health["status"] == "ok" and health["run_id"] == res["run_id"]
    assert not {"nodes", "edges", "routine_zero_ratio", "sightings_upserted", "sightings_by_invariant"} & set(health)
    assert res["sightings_upserted"] >= 1
    assert falkor.closed is True
    assert conn.unlocked is True
    # 2 transactions: 1 read-only timeout-bounded load tx, 1 atomic write tx.
    assert conn.tx_started == 2
    assert conn.tx_committed == 2
    assert any("SET LOCAL statement_timeout" in sql and depth == 1 for sql, _, depth in conn.executed)
    assert any("INSERT INTO public.emergence_projector_run" in sql and depth == 1 for sql, _, depth in conn.executed)
    assert any("INSERT INTO public.emergence_sighting" in sql and depth == 1 for sql, _, depth in conn.executed)
    # Blind filter present in SQL for grammar_acts and act_links. A child of a hidden act does not carry its id.
    acts_sql = next(sql for sql, _, _ in conn.executed if "FROM public.grammar_acts a" in sql)
    assert "THEN NULL ELSE a.parent_act_id END" in acts_sql
    assert any("curiosity_replica_plan:" in sql for sql, _, _ in conn.executed)
    # Turns are bounded by time, two days back, not by how many turns there were.
    turns_sql, turns_params = next((sql, p) for sql, p, _ in conn.executed if "recent_ingress" in sql)
    assert turns_params == (datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc), 600)
    assert turns_sql.count("LIMIT") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("conn_args, why", [
    ({"no_acts": True}, "no act was read"),
    ({"many_wants": 2_000}, "row limit reached: wants"),
])
async def test_an_empty_or_cut_short_run_is_partial_not_ok(conn_args: dict[str, Any], why: str) -> None:
    conn = _FakeConn(**conn_args)
    settings = Settings(_env_file=None, POSTGRES_URI="postgresql://unused", FALKORDB_URI="redis://localhost:6380")
    loop = EmergenceProjectorLoop(settings=settings, pool=_FakePool(conn), falkor_client_factory=lambda uri: _FakeFalkor())
    res = await loop.tick_once()
    assert (res["status"], res["error"]) == ("partial", why)
    (run,) = [params for sql, params, _ in conn.executed if "INSERT INTO public.emergence_projector_run" in sql]
    assert run[12:14] == ("partial", why)


def test_every_read_has_a_row_limit_that_is_checked() -> None:
    from app.emergence_projector_loop import _ROW_LIMITS, _TIME_COLUMN, BUS_WIRING_LIMIT, run_problems

    acts = {"grammar_acts": [{}]}
    assert run_problems(acts, [{}]) == []
    assert run_problems(acts, [{}] * BUS_WIRING_LIMIT) == ["row limit reached: designed bus wiring"]

    assert set(_ROW_LIMITS) == set(_TIME_COLUMN)


def test_a_wiki_that_was_not_read_is_named_even_when_every_row_limit_was_reached() -> None:
    """An unlock's note shows only the start of the reason, so the long list of row limits comes last."""
    from app.emergence_projector_loop import _ROW_LIMITS, run_problems
    from orion.emergence.door import build_unlock_snapshot

    problem = "; ".join(run_problems({name: [{}] * limit for name, limit in _ROW_LIMITS.items()}, None, "scratch wiki not read in full"))
    assert problem.startswith("scratch wiki not read in full; designed bus wiring not read; row limit reached: ")
    assert "scratch wiki not read in full" in build_unlock_snapshot("turn:w", [], projector_status="partial", projector_problem=problem).note
    assert "...." in build_unlock_snapshot("turn:w", [], projector_status="partial", projector_problem=problem).note  # cut, and it says so


@pytest.mark.asyncio
async def test_the_log_carries_no_closed_count(caplog: pytest.LogCaptureFixture) -> None:
    # Orion can read this service's log with `docker logs`. It gets what GET /health gets.
    caplog.set_level(logging.DEBUG)
    settings = Settings(_env_file=None, POSTGRES_URI="postgresql://unused", FALKORDB_URI="redis://localhost:6380")
    loop = EmergenceProjectorLoop(settings=settings, pool=_FakePool(_FakeConn()), falkor_client_factory=lambda uri: _FakeFalkor())
    res = await loop.tick_once()
    lines = [r.getMessage() for r in caplog.records if "emergence" in r.name]
    assert lines == [f"emergence_projector_done {loop.health()}"]
    closed = set(res) - set(loop.health())
    assert {"nodes", "edges", "routine_zero_ratio", "sightings_upserted", "sightings_by_invariant"} <= closed
    assert not [k for k in closed if k in lines[0]]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_on_unlock", [False, True])
async def test_a_failed_tick_logs_where_it_failed_but_not_the_message(
    caplog: pytest.LogCaptureFixture, fail_on_unlock: bool
) -> None:
    # A Postgres error can quote the sighting row it refused. A failed unlock after it would print it as the cause.
    caplog.set_level(logging.DEBUG)
    settings = Settings(_env_file=None, POSTGRES_URI="postgresql://unused", FALKORDB_URI="redis://localhost:6380")
    loop = EmergenceProjectorLoop(
        settings=settings,
        pool=_FakePool(_FakeConn(fail_on_sighting=True, fail_on_unlock=fail_on_unlock)),
        falkor_client_factory=lambda uri: _FakeFalkor(),
    )
    stop = asyncio.Event()
    task = asyncio.create_task(loop.run_forever(stop))
    while loop.last is None:
        await asyncio.sleep(0.01)
    stop.set()
    await asyncio.wait_for(task, timeout=5)
    assert loop.health()["error"] == "RuntimeError"
    assert "emergence_projector_tick_failed error=RuntimeError" in caplog.text
    assert "in tick_once" in caplog.text
    assert ("emergence_projector_unlock_failed error=ConnectionError" in caplog.text) is fail_on_unlock
    assert "boom_sighting" not in caplog.text


@pytest.mark.asyncio
async def test_projector_rolls_back_atomic_tx_and_closes_falkor_and_unlocks_on_error() -> None:
    conn = _FakeConn(locked=True, fail_on_sighting=True)
    falkor = _FakeFalkor()
    settings = Settings(_env_file=None, POSTGRES_URI="postgresql://unused", FALKORDB_URI="redis://localhost:6380")
    loop = EmergenceProjectorLoop(
        settings=settings,
        pool=_FakePool(conn),
        falkor_client_factory=lambda uri: falkor,
        now=lambda: datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc),
    )
    with pytest.raises(RuntimeError, match="boom_sighting"):
        await loop.tick_once()
    assert conn.tx_rolled_back == 1
    assert falkor.closed is True
    assert conn.unlocked is True


@pytest.mark.asyncio
async def test_the_loop_reads_the_wiki_inside_its_window_and_says_when_it_could_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for name, day in (("new", "2026-12-20"), ("old", "2026-10-01")):
        (tmp_path / "wiki" / f"{name}.md").write_text(
            f"wiki:{name} v1 turn:t-{name} written:{day}T00:00:00Z kind:finding from:pursuit:pursuit_0123456789ab\nTitle\nBody\n")

    async def tick() -> tuple[dict[str, Any], tuple[Any, ...]]:
        conn = _FakeConn()
        settings = Settings(_env_file=None, POSTGRES_URI="postgresql://unused", FALKORDB_URI="redis://localhost:6380")
        loop = EmergenceProjectorLoop(settings=settings, pool=_FakePool(conn), falkor_client_factory=lambda uri: _FakeFalkor(),
                                      now=lambda: datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc))
        res = await loop.tick_once()
        return res, next(params for sql, params, _ in conn.executed if "INSERT INTO public.emergence_projector_run" in sql)

    with_wiki, run = await tick()
    assert with_wiki["status"] == "ok" and '"scratch_wiki": "2026-12-20T00:00:00Z"' in run[14]
    monkeypatch.setenv("ORION_EMERGENCE_WIKI_DIR", "")
    switched_off, run = await tick()
    assert switched_off["status"] == "ok" and '"scratch_wiki": "switched off"' in run[14]
    assert (with_wiki["wiki"], switched_off["wiki"]) == ("read", "switched off")
    assert with_wiki["edges"] == switched_off["edges"] + 2, "one write and one origin; the old page is outside the window"
    monkeypatch.setenv("ORION_EMERGENCE_WIKI_DIR", str(tmp_path / "missing"))
    caplog.clear()
    missing, run = await tick()
    assert (missing["status"], missing["error"]) == ("partial", "scratch wiki not found")
    assert '"scratch_wiki": "scratch wiki not found"' in run[14]
    done = next(r for r in caplog.records if "emergence_projector_done" in r.getMessage())
    assert done.levelname == "WARNING" and "'wiki': 'scratch wiki not found'" in done.getMessage()
    monkeypatch.setenv("ORION_EMERGENCE_WIKI_DIR", str(tmp_path / "wiki"))
    (tmp_path / "wiki" / "new.md").unlink()
    quiet, run = await tick()
    assert (quiet["status"], quiet["wiki"]) == ("ok", "read") and '"scratch_wiki": null' in run[14], "read, and nothing in the window"


def test_compose_mounts_the_wiki_read_only_and_an_empty_dir_stays_empty() -> None:
    text = (SERVICE_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    assert "${ORION_EMERGENCE_WIKI_HOST:-/mnt/orion-fcc/wiki}:${ORION_EMERGENCE_WIKI_DIR:-/mnt/orion-fcc/wiki}:ro" in text
    assert "ORION_EMERGENCE_WIKI_DIR=${ORION_EMERGENCE_WIKI_DIR-/mnt/orion-fcc/wiki}" in text
    # Juniper's hand clears for the way moments: read-only here, because only Hub writes them.
    assert "${HUB_WIKI_CLEARS_HOST:-/mnt/storage-warm/orion-wiki-clears}:/var/lib/orion/wiki-clears:ro" in text
    assert "ORION_WIKI_CLEARS_FILE=${ORION_WIKI_CLEARS_FILE:-/var/lib/orion/wiki-clears/clears.jsonl}" in text
    # Hub writes them. A reader on another host folder would see an empty one and say ok.
    for service in ("orion-hub", "orion-harness-governor"):
        other = (Path(__file__).resolve().parents[2] / service / "docker-compose.yml").read_text(encoding="utf-8")
        assert "- ${HUB_WIKI_CLEARS_HOST:-/mnt/storage-warm/orion-wiki-clears}:/var/lib/orion/wiki-clears" in other, service
