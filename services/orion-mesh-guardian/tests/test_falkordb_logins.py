"""A FalkorDB login that is gone raises one card within a minute (issue #5267, Orion's review of PR #6022)."""
from __future__ import annotations

import asyncio

import pytest
from test_stability import T0, _FakeRedis, _guardian


def _cards(monkeypatch, users, graph_count=1):
    falkordb = _FakeRedis(graph_count=graph_count)
    falkordb.users = users
    guardian, attention = _guardian(monkeypatch, bus_redis=_FakeRedis(), falkordb=falkordb, restart_counts={"svc": 0})
    for minute in range(3):
        asyncio.run(guardian.run_stability_checks(T0 + 60 * minute))
    return [e for e in attention.events if e["context"]["event"] == "falkordb_login_lost"]


@pytest.mark.parametrize("users,lost", [
    (["default", "orion_curiosity"], ["orion_explorer"]),
    ([b"default", b"orion_explorer"], ["orion_curiosity"]),
    (["default"], ["orion_curiosity", "orion_explorer"]),  # a new login file: only default
])
def test_a_lost_login_is_one_card_that_names_it(monkeypatch, users, lost):
    (card,) = _cards(monkeypatch, users)
    assert card["context"]["lost"] == lost and card["severity"] == "error"
    assert all(name in card["message"] for name in lost)


def test_no_card_when_both_are_there(monkeypatch):
    assert _cards(monkeypatch, [b"default", b"orion_curiosity", b"orion_explorer"]) == []


def test_a_failing_graph_query_does_not_hide_a_lost_login(monkeypatch):
    assert len(_cards(monkeypatch, ["default"], graph_count=None)) == 1
