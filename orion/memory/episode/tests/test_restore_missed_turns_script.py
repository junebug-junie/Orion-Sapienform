"""scripts/restore_missed_turns.py: the plan for named missed turns (issue #5194)."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone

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
    assert eps[0]["last_turn_at"].startswith("2026-12-04T06:47")   # memories are dated from this


def test_run_refuses_a_turn_the_service_already_placed(monkeypatch):
    async def fetch(_pool, _sql, _params=None):
        return [{"episode_id": "theirs", "cid": "a"}, {"episode_id": "mine", "cid": "b"}]

    monkeypatch.setattr(R.B, "_load_plan", lambda: {"episodes": [{"episode_id": "mine", "turn_ids": ["a", "b"]}]})
    monkeypatch.setattr(R.B, "_fetch", fetch)
    with pytest.raises(SystemExit, match="theirs"):
        asyncio.run(R.refuse_if_held_elsewhere(argparse.Namespace(dsn="x")))


def test_a_row_the_live_path_would_not_send_is_refused():
    row = {**_row("x", T0), "client_meta": {"room_claude": True}}
    with pytest.raises(SystemExit):
        R.build_episodes([row], [row], now=NOW)
