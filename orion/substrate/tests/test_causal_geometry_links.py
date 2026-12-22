"""Issue #4869: tell shared message traffic apart from coupling."""
from __future__ import annotations

from orion.substrate import causal_geometry_links as links


def _links(trails=(), publishers=()):
    return links.links_from_rows(trails, publishers)


def test_channels_that_carry_the_same_ids_are_one_trail():
    L = _links([("bus:req", "bus:req", 100), ("bus:reply", "bus:reply", 20), ("bus:reply", "bus:req", 20)])
    assert L.trail_share("bus:req", "bus:reply") == 1.0  # share of the rarer channel, either order
    assert L.trail_share("bus:reply", "bus:req") == 1.0
    assert L.link(["bus:req"], ["bus:reply"]) == links.LINK_SAME_TRAIL


def test_channels_that_rarely_share_an_id_are_not_linked():
    L = _links([("bus:a", "bus:a", 100), ("bus:b", "bus:b", 100), ("bus:a", "bus:b", 10)])
    assert L.link(["bus:a"], ["bus:b"]) is None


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


def test_body_pressures_are_tied_to_their_own_bus_channel_but_not_to_each_other():
    L = _links((), [("bus:orion:biometrics:summary", "biometrics", 10), ("bus:orion:biometrics:cluster", "biometrics", 10)])
    assert L.link(["body:cpu"], ["body:fan"]) is None
    assert L.link(["body:cpu"], ["bus:orion:biometrics:summary"]) == links.LINK_SAME_TRAIL
    assert L.link(["body:cpu"], ["bus:orion:biometrics:cluster"]) == links.LINK_SAME_PUBLISHER
    assert L.link(["body:gpu_mem"], ["bus:orion:exec:request:VisionHostService"]) is None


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
    conn.cursor.return_value.fetchall.side_effect = [[], [("bus:a", "svc", 1)]]
    monkeypatch.setattr(psycopg2, "connect", lambda uri: conn)
    with pytest.raises(RuntimeError, match="no rows to link by"):
        links.load_links("postgresql://unused", None, None)
    conn.close.assert_called_once()
