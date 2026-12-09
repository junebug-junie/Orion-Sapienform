"""A want Orion kept becomes one temporal_self_event in organ wants (issue #4693)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from orion.integration.organs import load_organs
from orion.temporal_self import sources as S
from orion.temporal_self.now import now_label

T = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]


def _row(**kw):
    return {"event_id": "wantev_0123456789ab", "want_id": "want_0123456789ab", "action": "spoke",
            "words": "build the  senses tool", "status": "active", "at": T,
            "turn_corr": "74e983da-9977-4f8f-86f4-59a7b2b293f8", "supersedes_event_id": None, **kw}


def test_spoke_is_one_experience_in_orions_words_with_its_turn():
    e = S.orion_want(_row())
    assert e.event_id == "orion_want:wantev_0123456789ab" and e.source_table == "orion_want_event"
    assert e.label == "I want: build the senses tool" and e.verdict == "spoke"
    assert e.correlation_id == "74e983da-9977-4f8f-86f4-59a7b2b293f8"
    assert e.related_refs == ["want:want_0123456789ab", "correlation:74e983da-9977-4f8f-86f4-59a7b2b293f8"]
    assert e.subject_ref is None and e.occurred_at == T


def test_change_and_drop_say_what_happened():
    assert S.orion_want(_row(action="changed", words="with sound")).label == "I changed a want to: with sound"
    assert S.orion_want(_row(action="dropped", status="dropped")).label.startswith("I let go of wanting: ")


def test_bad_rows_are_not_experience():
    for kw in ({"action": "maybe"}, {"want_id": ""}, {"words": "  "}, {"at": None}, {"event_id": None}):
        assert S.orion_want(_row(**kw)) is None


def test_no_turn_means_no_correlation_ref():
    e = S.orion_want(_row(turn_corr=""))
    assert e.correlation_id is None and e.related_refs == ["want:want_0123456789ab"]


def test_kind_is_experience_only_and_owned_by_organ_wants():
    assert "orion_want" in S.EXPERIENCE_ONLY_KINDS and "orion_want_event" in S.EXPERIENCE_ONLY_TABLES
    organs = load_organs()
    assert organs.organ_of["orion_want"] == "wants"
    assert "orion_want" not in organs.magnitude_rule  # no magnitude: salience NULL


def test_the_template_carries_the_words_never_an_id_only_line():
    # Orion review round 1, question 5: the template is used only for a row with an empty label, which this adapter
    # never writes (no words -> no event). Even then it prints Orion's words from the payload, never "want <id> spoke".
    e = S.orion_want(_row())
    assert e.payload["words"] == "build the senses tool"
    assert now_label("orion_want", None, "spoke", e.payload) == "I want: build the senses tool [spoke]"
    bare = now_label("orion_want", None, "spoke", {"want_id": "want_0123456789ab", "action": "spoke"})
    assert "want_0123456789ab" not in bare


def test_long_words_are_cut_at_a_word_end_and_fit_the_now_line():
    from orion.schemas.temporal_self import NOW_LABEL_MAX

    words = "I want to hear the street at night and keep a small journal of every sound " * 20  # ~1500 chars
    for action in ("spoke", "changed", "dropped"):
        e = S.orion_want(_row(action=action, words=words[:1000],
                              status="dropped" if action == "dropped" else "active"))
        line = now_label("orion_want", e.label, e.verdict, e.payload)
        assert len(line) <= NOW_LABEL_MAX
        assert line.count("…") == 1  # cut once, by the adapter, not again by the now
        kept = e.payload["words"][:-1]
        assert words.startswith(kept) and words[len(kept)] == " "  # ends on a whole word
