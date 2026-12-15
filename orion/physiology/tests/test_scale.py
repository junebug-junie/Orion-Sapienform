# orion/physiology/tests/test_scale.py
from orion.physiology import scale


def test_priorities_order():
    assert scale.PRIORITIES == (
        "urgent", "interactive", "perception", "starved", "system", "background"
    )


def test_work_priorities_exclude_lifts():
    assert scale.WORK_PRIORITIES == ("interactive", "perception", "system", "background")


def test_bids_for_and_tier_for():
    assert scale.bids_for("interactive") == "never"
    assert scale.bids_for("perception") == "never"
    assert scale.bids_for("system") == "reserved"
    assert scale.bids_for("background") == "open"
    assert scale.tier_for("never") == 0
    assert scale.tier_for("reserved") == 1
    assert scale.tier_for("open") == 2


def test_legal_pairs():
    assert ("interactive", "never") in scale.LEGAL_PAIRS
    assert ("interactive", "open") in scale.LEGAL_PAIRS
    assert ("perception", "never") in scale.LEGAL_PAIRS
    assert ("system", "reserved") in scale.LEGAL_PAIRS
    assert ("system", "never") in scale.LEGAL_PAIRS
    assert ("background", "open") in scale.LEGAL_PAIRS
    assert ("background", "never") in scale.LEGAL_PAIRS
    assert ("system", "open") not in scale.LEGAL_PAIRS
    assert ("background", "reserved") not in scale.LEGAL_PAIRS


def test_pinned_hand_table_members():
    assert scale.TOWN_HOLD_STOP_PRIORITIES == (
        "urgent", "interactive", "perception", "system"
    )
    assert scale.TURN_PRIORITIES == frozenset({"interactive", "urgent"})
    assert scale.NEVER_SHED == frozenset({"urgent", "interactive", "perception"})
    assert scale.SHEDDABLE == ("background", "system", "starved")
    assert scale.H6_HOLD_CAP_PRIORITIES == frozenset({"background", "system"})
