"""Issue #4869: tell shared message traffic apart from coupling."""
from __future__ import annotations

from orion.substrate import causal_geometry_links as links


def _links(trails=(), publishers=()):
    """A three-part trail row means one message per id on each side."""
    return links.links_from_rows([(*t, t[2], t[2]) if len(t) == 3 else t for t in trails], publishers)


def test_channels_that_carry_the_same_ids_are_one_trail():
    L = _links([("bus:req", "bus:req", 25), ("bus:reply", "bus:reply", 16), ("bus:reply", "bus:req", 16)])
    assert L.trail_share("bus:req", "bus:reply") == 0.8  # sqrt(16/25 * 16/16), either order
    assert L.trail_share("bus:reply", "bus:req") == 0.8
    assert L.link(["bus:req"], ["bus:reply"]) == links.LINK_SAME_TRAIL


def test_channels_that_rarely_share_an_id_are_not_linked():
    L = _links([("bus:a", "bus:a", 100), ("bus:b", "bus:b", 100), ("bus:a", "bus:b", 10)])
    assert L.link(["bus:a"], ["bus:b"]) is None


def test_a_rare_channel_inside_a_busy_one_is_not_explained_by_it():
    """Review of PR #5651: every id of the rare one passes through the busy one, but they are 2% of it."""
    L = _links([("bus:rare", "bus:rare", 20), ("bus:busy", "bus:busy", 1000), ("bus:busy", "bus:rare", 20)])
    assert L.link(["bus:rare"], ["bus:busy"]) is None


def test_messages_without_a_shared_id_count_against_the_trail():
    """bus_tract sees only jobs that cross organs; the rollup sees every message."""
    trails = [("bus:a", "bus:a", 50), ("bus:b", "bus:b", 50), ("bus:a", "bus:b", 50)]
    assert _links(trails, [("bus:a", "x", 50), ("bus:b", "y", 50)]).link(["bus:a"], ["bus:b"]) == links.LINK_SAME_TRAIL
    assert _links(trails, [("bus:a", "x", 5000), ("bus:b", "y", 50)]).link(["bus:a"], ["bus:b"]) is None


def test_message_counts_follow_their_channel_when_the_pair_is_re_sorted():
    L = _links([("bus:b", "bus:b", 10, 40, 40), ("bus:a", "bus:a", 10, 10, 10), ("bus:b", "bus:a", 10, 20, 10)])
    assert L.message_share[("bus:b", "bus:a")] == 0.5
    assert L.message_share[("bus:a", "bus:b")] == 1.0


def test_pairs_are_counted_from_the_steps_of_each_job():
    paths = [("1", '["a", "a", "a", "b"]'), ("2", '["b", "b"]'), ("2", '["a", null]'), ("3", '["a"]'), ("3", '["a"]')]
    assert sorted(links.trail_rows(paths, turn_ids=["1", "9"])) == [
        ("bus:a", "bus:a", 3, 6, 6),
        ("bus:a", "bus:b", 2, 4, 3),  # job 2 went idle and resumed: its two paths are one job
        ("bus:a", "mind:turns", 1, 3, 1),
        ("bus:b", "bus:b", 2, 3, 3),
        ("bus:b", "mind:turns", 1, 1, 1),
        ("mind:turns", "mind:turns", 2, 2, 2),  # turn 9 left no path
    ]


def test_a_handful_of_ids_proves_nothing():
    L = _links([("bus:a", "bus:a", 9), ("bus:b", "bus:b", 500), ("bus:a", "bus:b", 9)])
    assert L.link(["bus:a"], ["bus:b"]) is None


def test_a_merged_channel_is_linked_through_any_copy_not_its_label():
    L = _links([("bus:copy", "bus:copy", 50), ("bus:c", "bus:c", 50), ("bus:c", "bus:copy", 50)])
    members = links.members_by_name(["bus:first(+1 copies)", "bus:c"], [["bus:first", "bus:copy"]])
    assert members == {"bus:first(+1 copies)": ["bus:first", "bus:copy"], "bus:c": ["bus:c"]}
    assert L.link(members["bus:first(+1 copies)"], members["bus:c"]) == links.LINK_SAME_TRAIL


def test_turns_are_linked_by_the_turn_ids():
    L = _links([("bus:s", "bus:s", 216), ("mind:turns", "mind:turns", 219), ("bus:s", "mind:turns", 216)])
    assert L.link(["bus:s"], ["mind:turns"]) == links.LINK_SAME_TRAIL


def test_spark_signal_and_equilibrium_snapshot_have_one_publisher():
    """Live 2026-12-22: equilibrium sends 5736 of 11475 spark signals, just under half."""
    L = _links((), [
        ("bus:orion:spark:signal", "biometrics", 5739),
        ("bus:orion:spark:signal", "orion-equilibrium-service", 5736),
        ("bus:orion:equilibrium:snapshot", "orion-equilibrium-service", 5736),
    ])
    assert L.link(["bus:orion:spark:signal"], ["bus:orion:equilibrium:snapshot"]) == links.LINK_SAME_PUBLISHER


def test_a_small_share_of_a_busy_channel_is_not_one_publisher():
    L = _links((), [("bus:health", "a", 10), ("bus:health", "b", 90), ("bus:x", "a", 50)])
    assert L.link(["bus:health"], ["bus:x"]) is None


def test_a_sensor_level_is_never_explained_by_message_traffic():
    """Review of PR #5651: body:cpu is a pressure level, so a shared sender says nothing about it."""
    L = _links((), [("bus:orion:biometrics:summary", "biometrics", 10), ("bus:orion:grammar:event", "biometrics", 10)])
    assert L.classify(["body:cpu"], ["body:fan"]) == links.LINK_NONE
    # Table-read channels have no sender and no ids: not tested, so not "none" (third review of PR #5651).
    for other in (["mind:act:journal"], ["mind:salience_traces"], ["mind:curiosity_runs"]):
        assert L.classify(["body:cpu"], other) == L.classify(other, ["body:cpu"]) == links.LINK_UNKNOWN
    # The service that reads the sensor also sends this channel: said, but not a link, so Layer 1 cuts nothing for it.
    for a, b in ((["body:cpu"], ["bus:orion:grammar:event"]), (["bus:orion:grammar:event"], ["body:cpu"])):
        assert L.classify(a, b) == links.LINK_SENSOR_SERVICE and L.link(a, b) is None
    # Copy-merged with a bus channel: only the bus member is tested.
    assert L.link(["body:cpu", "bus:orion:biometrics:summary"], ["bus:orion:grammar:event"]) == links.LINK_SAME_PUBLISHER
    assert L.link(["body:cpu"], ["body:gpu", "bus:orion:grammar:event"]) is None
    assert links.ChannelLinks().classify(["body:cpu"], ["bus:a"]) == links.LINK_UNKNOWN


def test_none_is_said_only_when_both_sides_could_be_tested():
    L = _links([("bus:a", "bus:a", 100)], [("bus:b", "svc", 5)])
    assert L.classify(["bus:a"], ["bus:b"]) == links.LINK_NONE
    assert L.classify(["bus:a"], ["mind:act:journal"]) == links.LINK_UNKNOWN  # table-read: no ids, no sender
    assert links.ChannelLinks().classify(["bus:a"], ["bus:b"]) == links.LINK_UNKNOWN


def test_an_empty_read_raises_instead_of_saying_nothing_is_linked(monkeypatch):
    from unittest.mock import MagicMock

    import psycopg2
    import pytest

    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchmany.return_value = []
    conn.cursor.return_value.fetchall.side_effect = [[], [("bus:a", "svc", 1)]]
    monkeypatch.setattr(psycopg2, "connect", lambda uri: conn)
    with pytest.raises(RuntimeError, match="no rows to link by"):
        links.load_links("postgresql://unused", None, None)
    conn.close.assert_called_once()
    with pytest.raises(TimeoutError, match="its 0 s limit"):
        links.load_links("postgresql://unused", None, None, budget_sec=0)


def test_the_limit_also_stops_a_read_that_keeps_sending_rows(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import psycopg2
    import pytest

    conn, now, fetches = MagicMock(), [0.0], []

    def fetchmany(_n):
        fetches.append(now[0])
        assert len(fetches) < 20, "nothing stopped the read"
        now[0] += 30.0
        return [("1", '["a", "b"]')]

    conn.cursor.return_value.__enter__.return_value.fetchmany.side_effect = fetchmany
    conn.cursor.return_value.fetchall.return_value = []
    monkeypatch.setattr(psycopg2, "connect", lambda uri: conn)
    monkeypatch.setattr(links, "time", SimpleNamespace(monotonic=lambda: now[0]))
    with pytest.raises(TimeoutError, match="its 100 s limit"):
        links.load_links("postgresql://unused", None, None, budget_sec=100)
    assert fetches == [0.0, 30.0, 60.0, 90.0]
    conn.close.assert_called_once()


def test_a_failed_read_is_tried_once_more(monkeypatch):
    import pytest

    answers, budgets = [RuntimeError("timeout"), "links"], []

    def load(*_a, budget_sec):
        budgets.append(budget_sec)
        got = answers.pop(0)
        if isinstance(got, Exception):
            raise got
        return got

    monkeypatch.setattr(links, "load_links", load)
    assert links.load_links_twice("x", None, None, budget_sec=7) == "links"
    assert budgets == [7, 7]
    answers[:] = [RuntimeError("timeout"), RuntimeError("timeout again")]
    with pytest.raises(RuntimeError, match="again"):
        links.load_links_twice("x", None, None)


def test_the_loader_and_the_links_give_a_channel_the_same_name(monkeypatch):
    """Review of PR #5651: with two spellings of one channel every pair reads as unlinked, and CI stays green."""
    from datetime import datetime, timedelta, timezone
    from unittest.mock import MagicMock

    import psycopg2

    from orion.substrate import causal_geometry_channels as channels

    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    conn = MagicMock()
    cur = conn.cursor.return_value
    cur.execute.side_effect = lambda sql, args=None: setattr(cur, "sql", sql)
    cur.fetchall.side_effect = lambda: (
        [(start, {"orion:a": 3, "orion:b": 3}, False)] if cur.sql == channels.SQL_BUS_ROLLUP
        else [(start, "turn-1")] if cur.sql == channels.SQL_TURNS else []
    )
    monkeypatch.setattr(psycopg2, "connect", lambda uri: conn)
    _x, loaded, _group, _idx, _rows = channels.load("x", start, until=start + timedelta(minutes=10))
    trails = links.trail_rows([("turn-1", '["orion:a", "orion:b"]')], turn_ids=["turn-1"])
    assert {name for row in trails for name in row[:2]} == set(loaded) == {"bus:orion:a", "bus:orion:b", "mind:turns"}
    assert "'bus:' ||" in links.SQL_PUBLISHERS  # the third reader builds the same prefix in SQL


def test_the_sensor_service_has_the_name_it_publishes_under():
    """A rename there would turn every sensor_service label into none (review of PR #5651)."""
    from pathlib import Path

    env = Path(__file__).resolve().parents[3] / "services/orion-biometrics/.env_example"
    names = [ln.split("=", 1)[1].strip() for ln in env.read_text().splitlines() if ln.startswith("SERVICE_NAME=")]
    assert names == [links.SENSOR_ORGAN]
