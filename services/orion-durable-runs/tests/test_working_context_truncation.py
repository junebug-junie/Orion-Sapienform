"""Prime holds 7 concerns, the working context keeps 3 while issue #5155 is graded: what is left out is logged."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from app import experience_graph as eg

AT = datetime(2026, 12, 23, tzinfo=timezone.utc)


def _held(monkeypatch, n):
    async def no_rows(*_a, **_k):
        return []

    monkeypatch.setattr(eg, "_rows", no_rows)
    return [h.ref for h in asyncio.run(eg.load_held(None, AT, [f"chore:{i}" for i in range(n)]))]


def test_the_oldest_three_are_kept_and_the_rest_are_named_in_the_log(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=eg.logger.name):
        assert _held(monkeypatch, 7) == ["chore:0", "chore:1", "chore:2"]
    assert "working_context_concerns_truncated total=7 kept=3 dropped=4" in caplog.text


def test_nothing_is_logged_when_nothing_is_left_out(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=eg.logger.name):
        assert len(_held(monkeypatch, 3)) == 3
    assert "truncated" not in caplog.text
