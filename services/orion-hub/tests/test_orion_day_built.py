"""The day's pull requests from GitHub. Every pull request here is invented."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import pytest

from scripts.orion_day_built import BuiltDayReader, made_with, opened_by, what_changed

START = datetime(2026, 9, 29, 6, tzinfo=timezone.utc)
END = START + timedelta(days=1)
IN, BEFORE, AFTER = START + timedelta(hours=3), START - timedelta(days=2), END + timedelta(hours=3)


def pull(n, **kw):
    return {"number": n, "title": f"PR {n}", "created_at": BEFORE, "merged_at": None, "closed_at": None,
            "opened_by": "orion-claude-bot[bot]", "own_branch": True, "body": "## Why\nx\n## What this changes\n\nA lamp.\n\n## Next\ny", **kw}


class Reader:
    def __init__(self, pulls, why=None, commits_fail=False):
        self.pulls, self.why, self.commits_fail = pulls, why, commits_fail

    def ready(self):
        return self.why

    @asynccontextmanager
    async def client(self):
        yield None

    async def candidate_prs(self, client, *, closed_since=None):
        assert closed_since == START
        return self.pulls

    async def commit_messages(self, client, number):
        if self.commits_fail:
            raise RuntimeError("http_500")
        return ["a\n\nCo-Authored-By: Claude Opus 5.5 <x@y>", "b\n\nCo-authored-by: Cursor <c@d>"]


def test_the_days_prs_stand_as_they_stood_at_the_days_end():
    pulls = [pull(1, merged_at=IN, closed_at=IN), pull(2, created_at=IN, merged_at=AFTER, closed_at=AFTER),
             pull(3, closed_at=IN), pull(4), pull(5, merged_at=END, closed_at=END),
             pull(6, merged_at=IN, own_branch=False)]  # a fork on a public repo: a stranger's words
    day = asyncio.run(BuiltDayReader(Reader(pulls))(START, END))
    assert [(p.number, p.state) for p in day.prs] == [(1, "merged"), (2, "opened"), (3, "closed")]
    assert day.prs[0].made_with == ["Claude Opus 5.5", "Cursor"] and day.prs[0].changed == "A lamp."


def test_no_token_raises_and_a_failed_commit_read_only_loses_the_names():
    with pytest.raises(RuntimeError, match="no_token"):
        asyncio.run(BuiltDayReader(Reader([], why="no_token"))(START, END))
    day = asyncio.run(BuiltDayReader(Reader([pull(1, merged_at=IN)], commits_fail=True))(START, END))
    assert day.prs[0].made_with == [] and day.prs[0].made_with_unread


def test_an_account_is_never_read_as_a_person():
    assert opened_by("orion-claude-bot[bot]") == "a Claude session"
    assert opened_by("orion-sapienform") == "me, from my own account"
    assert opened_by("someone") == "the GitHub account someone"
    assert what_changed("no such heading") is None and made_with(["plain"]) == []


def test_a_slow_github_is_given_up_on_and_named(monkeypatch):
    from datetime import date

    from scripts import orion_day_order as od

    async def slow(start, end):
        await asyncio.sleep(5)

    monkeypatch.setattr(od, "BUILT_TIMEOUT_SEC", 0.01)
    desk = od.OrionDayOrderDesk(enabled=True, pool_provider=lambda: None, durable=None, built_reader=slow)

    async def run():
        ready = await desk._read_built(date(2026, 9, 29))
        with pytest.raises(asyncio.TimeoutError):
            await ready(START, END)

    asyncio.run(run())
