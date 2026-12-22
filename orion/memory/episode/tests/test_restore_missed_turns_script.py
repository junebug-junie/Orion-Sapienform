"""scripts/restore_missed_turns.py: the plan for named missed turns (issue #5194)."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import scripts.restore_missed_turns as R

T0 = datetime(2026, 12, 4, 6, 27)
NOW = datetime(2026, 12, 15, 19, 0, tzinfo=timezone.utc)


def _row(cid, at, *, orion=False):
    return {"correlation_id": cid, "session_id": "s", "prompt": None if orion else "hello", "response": "reply",
            "created_at": at, "client_meta": {"unsolicited": True} if orion else None, "spark_meta": {}}


def test_the_two_pairs_become_two_episodes_closed_by_no_turn():
    rows = [_row("a", T0), _row("b", T0 + timedelta(minutes=20)),
            _row("orion", T0 + timedelta(days=10), orion=True), _row("reply", T0 + timedelta(days=10, minutes=12))]
    eps = R.build_episodes(rows, rows, now=NOW)
    assert [e["turn_ids"] for e in eps] == [["a", "b"], ["orion", "reply"]]
    assert {(e["episode_status"], e["close_reason"], e["closing_turn_id"]) for e in eps} == {
        ("closed", "late:missed_turn", None)}
    assert eps[0]["last_turn_at"].startswith("2026-12-04T06:47")


class _Conn:
    """The calls claim() makes, in order."""

    def __init__(self, held):
        self.held, self.sql = held, []

    @contextlib.asynccontextmanager
    async def connection(self):
        yield self

    @contextlib.asynccontextmanager
    async def transaction(self):
        self.sql.append("BEGIN")
        yield
        self.sql.append("COMMIT")

    async def execute(self, sql, _params=None):
        self.sql.append(sql)
        return self

    async def fetchall(self):
        return self.held


def _claim(held):
    conn = _Conn(held)
    ep = R.build_episodes([_row("a", T0)], [_row("a", T0)], now=NOW)[0]
    asyncio.run(R.claim(conn, {**ep, "episode_id": "mine"}, ["mine"]))
    return conn


def test_the_held_check_and_the_write_share_one_locked_transaction():
    conn = _claim([{"episode_id": "mine", "cid": "a"}])   # a re-run finds its own row
    assert conn.sql == ["BEGIN", R.LOCK_SQL, R.HELD_SQL, R.B.INSERT_SHADOW_SQL, "COMMIT"]


def test_run_refuses_a_turn_the_service_already_placed():
    with pytest.raises(SystemExit, match="theirs"):
        _claim([{"episode_id": "theirs", "cid": "a"}])


def test_the_lock_is_the_services_own():
    src = (R.REPO / "services/orion-memory-consolidation/app/episode_shadow.py").read_text(encoding="utf-8")
    assert "pg_advisory_xact_lock(hashtext('memory_episode_shadow'))" in src and "memory_episode_shadow'))" in R.LOCK_SQL


def test_memories_are_written_now_and_dated_from_the_chat(monkeypatch):
    for name in ("ISSUE", "OUT", "RUN_PREFIX", "HOLDER", "EPISODE_NS", "memory_written_at", "validated_for"):
        monkeypatch.setattr(R.B, name, getattr(R.B, name))   # restored after the test
    said = datetime(2026, 12, 1, tzinfo=timezone.utc)
    memories = [SimpleNamespace(occurred_at=None), SimpleNamespace(occurred_at=said)]
    monkeypatch.setattr(R, "_validated_for", lambda *_a: SimpleNamespace(memories=memories))
    R.point_backfill_at_this_job()
    episode = {"last_turn_at": "2026-12-04T06:47:35+00:00"}
    assert (datetime.now(timezone.utc) - R.B.memory_written_at(episode)).total_seconds() < 60
    R.B.validated_for(episode, [], {})
    assert [m.occurred_at for m in memories] == [datetime(2026, 12, 4, 6, 47, 35, tzinfo=timezone.utc), said]


def test_a_row_the_live_path_would_not_send_is_refused():
    row = {**_row("x", T0), "client_meta": {"room_claude": True}}
    with pytest.raises(SystemExit):
        R.build_episodes([row], [row], now=NOW)
