"""Epic 4: the continuity_authorship stamp lands in run_artifact.recall_debug."""
from __future__ import annotations

from app import bus_listener
from orion.harness.tests.fixtures import make_grounding_capsule, make_thought

STAMP = {"schema": "continuity_authorship.v1", "orion_share": 0.2, "bound_fired": False}


def test_recall_debug_carries_continuity_authorship():
    capsule = make_grounding_capsule(
        provenance={"identity_source": "configured_yaml", "pcr_ran": True, "continuity_authorship": STAMP}
    )
    recall_debug, _ = bus_listener._recall_fields_from_thought(make_thought(grounding_capsule=capsule))
    assert recall_debug["continuity_authorship"] == STAMP


def test_recall_debug_omits_the_stamp_when_recall_sent_none():
    recall_debug, _ = bus_listener._recall_fields_from_thought(make_thought(grounding_capsule=make_grounding_capsule()))
    assert "continuity_authorship" not in recall_debug


def test_missing_stamp_with_a_continuity_thread_is_loud(caplog):
    capsule = make_grounding_capsule(
        continuity_digest="[Recent thread - continuity only]\n- [sql_chat] hi",
        provenance={"identity_source": "configured_yaml", "pcr_ran": True},
    )
    thought = make_thought(grounding_capsule=capsule)
    with caplog.at_level("WARNING", logger="orion-harness-governor.bus"):
        recall_debug, _ = bus_listener._recall_fields_from_thought(thought)
    assert recall_debug["continuity_authorship_missing"] is True
    assert "continuity_authorship_missing" in caplog.text
    assert str(thought.correlation_id) in caplog.text


def test_no_alarm_when_the_stamp_arrived():
    capsule = make_grounding_capsule(
        continuity_digest="[Recent thread - continuity only]\n- [sql_chat] hi",
        provenance={"identity_source": "configured_yaml", "pcr_ran": True, "continuity_authorship": STAMP},
    )
    recall_debug, _ = bus_listener._recall_fields_from_thought(make_thought(grounding_capsule=capsule))
    assert "continuity_authorship_missing" not in recall_debug


def test_continuity_without_pcr_gets_its_own_flag_not_the_missing_stamp_one(caplog):
    # Orion r3 on PR #4741, q3: the stamp is only owed when PCR ran (the bound lives there).
    capsule = make_grounding_capsule(
        continuity_digest="[Recent thread - continuity only]\n- [sql_chat] hi",
        provenance={"identity_source": "configured_yaml", "pcr_ran": False},
    )
    thought = make_thought(grounding_capsule=capsule)
    with caplog.at_level("WARNING", logger="orion-harness-governor.bus"):
        recall_debug, _ = bus_listener._recall_fields_from_thought(thought)
    assert recall_debug["continuity_without_pcr"] is True
    assert "continuity_authorship_missing" not in recall_debug
    assert "continuity_without_pcr" in caplog.text
    assert str(thought.correlation_id) in caplog.text


def test_no_alarm_on_a_stamped_lived_memory_block():
    # Issue #4792: consult turns carry lived memories, not chat; recall now stamps them
    # (block_holds ["lived_memories"], chat chars 0), so the governor stays quiet.
    stamp = {"schema": "continuity_authorship.v1", "orion_share": None, "user_chars": 0,
             "block_holds": ["lived_memories"], "lived_lines_in_reply": 4, "bound_enabled": True}
    capsule = make_grounding_capsule(
        continuity_digest="[Lived memories that fit this turn -- kind, record id, date]\n- (episode_memory) x",
        provenance={"identity_source": "configured_yaml", "pcr_ran": True, "continuity_authorship": stamp},
    )
    recall_debug, _ = bus_listener._recall_fields_from_thought(make_thought(grounding_capsule=capsule))
    assert "continuity_authorship_missing" not in recall_debug
    assert recall_debug["continuity_authorship"]["block_holds"] == ["lived_memories"]


def test_not_measured_stamp_still_warns(caplog):
    # Orion r1 q2 on PR #4810: a block with text nobody measured is not "held nothing".
    stamp = {"schema": "continuity_authorship.v1", "block_holds": ["not_measured"], "rendered_lines": 0}
    capsule = make_grounding_capsule(
        continuity_digest="[Recent thread - continuity only]\n- [sql_timeline] x",
        provenance={"identity_source": "configured_yaml", "pcr_ran": True, "continuity_authorship": stamp},
    )
    thought = make_thought(grounding_capsule=capsule)
    with caplog.at_level("WARNING", logger="orion-harness-governor.bus"):
        recall_debug, _ = bus_listener._recall_fields_from_thought(thought)
    assert recall_debug["continuity_authorship_missing"] is True
    assert recall_debug["continuity_authorship"] == stamp
    assert "reason=not_measured" in caplog.text
