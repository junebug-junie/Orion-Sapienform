"""A FalkorDB login that is gone raises a card within a minute (issue #5267, Orion's review of PR #6022)."""
from __future__ import annotations

import asyncio

import pytest
from test_stability import T0, _FakeRedis, _guardian

BOTH = [b"default", b"orion_curiosity", b"orion_explorer"]


def _cards(monkeypatch, *minutes, refused=(), graph_count=1):
    """One minute per list of logins. Notify refuses the cards of the minutes in ``refused``. -> (minute, login) per card taken."""
    falkordb = _FakeRedis(graph_count=graph_count)
    guardian, attention = _guardian(monkeypatch, bus_redis=_FakeRedis(), falkordb=falkordb, restart_counts={"svc": 0})
    taken: list[tuple[int, str]] = []

    def publish(*, event, **_):
        if minute in refused:
            return False
        if event["context"]["event"] == "falkordb_logins_unwatched":
            taken.append((minute, "unwatched"))
        if event["context"]["event"] == "falkordb_login_lost":
            assert event["severity"] == "error" and event["context"]["login"] in event["message"]
            taken.append((minute, event["context"]["login"]))
        return True

    attention.publish_transition = publish
    for minute, falkordb.users in enumerate(minutes):
        asyncio.run(guardian.run_stability_checks(T0 + 60 * minute))
    return taken


@pytest.mark.parametrize("users,lost", [
    (["default", "orion_curiosity"], ["orion_explorer"]),
    ([b"default", b"orion_explorer"], ["orion_curiosity"]),
    (["default"], ["orion_curiosity", "orion_explorer"]),  # a new login file: only default
    (BOTH, []),
])
def test_each_lost_login_is_one_card(monkeypatch, users, lost):
    assert _cards(monkeypatch, users, users, users) == [(0, name) for name in lost]


def test_a_card_notify_did_not_take_is_offered_again_the_next_minute(monkeypatch):
    lost = BOTH[:2]
    assert _cards(monkeypatch, lost, lost, lost, lost, refused={0, 1}) == [(2, "orion_explorer")]


def test_lost_again_after_it_was_back_is_a_new_card_and_one_coming_back_is_none(monkeypatch):
    none, explorer_lost = BOTH[:1], BOTH[:2]
    assert _cards(monkeypatch, none, explorer_lost, BOTH, explorer_lost) == [
        (0, "orion_curiosity"), (0, "orion_explorer"), (3, "orion_explorer")]


def test_a_failing_graph_query_does_not_hide_a_lost_login(monkeypatch):
    assert _cards(monkeypatch, BOTH[:2], graph_count=None) == [(0, "orion_explorer")]


def test_a_check_that_keeps_failing_says_so_after_three_in_a_row(monkeypatch):
    no = PermissionError("NOPERM")
    assert _cards(monkeypatch, no, no, BOTH, no, no, no, no) == [(5, "unwatched")]
