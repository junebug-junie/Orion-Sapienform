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


def test_every_act_on_a_want_is_an_experience_with_the_same_words_in_the_now():
    from typing import get_args

    from orion.schemas.orion_want import WantAction
    from orion.temporal_self import now

    assert set(S.WANT_ACTION_WORDS) == set(get_args(WantAction)) and now._WANT_WORDS == S.WANT_ACTION_WORDS
    for action, status in (("held", "active"), ("rested", "active"), ("waiting", "active"), ("met", "met")):
        e = S.orion_want(_row(action=action, status=status))
        assert e.verdict == action and e.label == f"{S.WANT_ACTION_WORDS[action]}: build the senses tool"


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
    for action in ("spoke", "changed", "dropped", "trying", "still_open"):
        e = S.orion_want(_row(action=action, words=words[:1000],
                              status="dropped" if action == "dropped" else "active"))
        line = now_label("orion_want", e.label, e.verdict, e.payload)
        assert len(line) <= NOW_LABEL_MAX
        assert line.count("…") == 1  # cut once, by the adapter, not again by the now
        kept = e.payload["words"][:-1]
        assert words.startswith(kept) and words[len(kept)] == " "  # ends on a whole word


def _now_row(eid, kind, *, total=1, minutes=1):
    from datetime import timedelta

    return {"event_id": eid, "source_kind": kind, "occurred_at": T - timedelta(minutes=minutes), "label": eid,
            "verdict": None, "payload": {}, "related_refs": [], "salience": None, "surprise_nats": None,
            "kind_total": total}


def test_a_want_act_in_the_window_gets_a_seat_in_a_full_now():
    # Orion review round 2, question 6: at 24 seats (#4752) every emitting organ is seated once before any organ
    # gets a second, and wants is its own organ. So one want act in a read's window is seated even when every
    # other organ is busy and scored, for each reader that is not organ wants itself.
    from datetime import timedelta

    from orion.schemas.temporal_self import NOW_DEFAULT_MAX_ITEMS, NOW_MAX_PER_ORGAN
    from orion.temporal_self.now import SHADOW_NOW_EXCLUDED_KINDS, build_now

    reg = load_organs()
    # A kind held out of every now (SHADOW_NOW_EXCLUDED_KINDS) takes no seat. build_now below runs at the cap the repo ships. An organ added
    # past that cap fails here, and needs a decision: raise the cap, or leave one out.
    emitting = [o for o in reg.organs if set(reg.kinds_of(o)) - SHADOW_NOW_EXCLUDED_KINDS]
    assert "wants" in emitting and NOW_DEFAULT_MAX_ITEMS >= len(emitting) - 1     # a reader never sees its own organ
    rows = []
    for organ in emitting:
        if organ == "wants":
            continue
        kind = reg.kinds_of(organ)[0]
        rows += [{**_now_row(f"{kind}:{j}", kind, total=500), "salience": 0.9} for j in range(NOW_MAX_PER_ORGAN + 2)]
    rows.append(_now_row("orion_want:wantev_0123456789ab", "orion_want", minutes=600))  # old, unscored, rare
    for reader in ("prime", "chat", "curiosity", "memory"):
        now = build_now(rows, reader, since=T - timedelta(hours=24), as_of=T, shown_id="s", registry=reg)
        assert "orion_want:wantev_0123456789ab" in {i.event_id for i in now.items}, reader


def test_a_reader_built_before_the_kind_drops_it_and_keeps_the_rest():
    # Orion review round 2, question 5 (rollback): a now reader built without orion_want in TemporalSourceKind.
    # orion-thought and Hub parse with coerce_temporal_now: an item of a kind the build does not know is dropped
    # and logged (temporal_now_item_dropped), the rest of the now is kept. Prime's frame (orion-mind) reads the
    # items as plain dicts and shows the label. A future kind name stands in for orion_want on an old build.
    from orion.prime.thought import FrameInputs, now_items
    from orion.schemas.temporal_self import coerce_temporal_now

    item = {"organ": "chat", "source_kind": "chat_turn", "label": "x", "occurred_at": T.isoformat()}
    unknown = {"organ": "wants", "source_kind": "a_kind_this_build_lacks", "label": "I want: x",
               "occurred_at": T.isoformat(), "event_id": "a_kind_this_build_lacks:1"}
    body = {"shown_id": "s", "reader_organ": "prime", "since": T.isoformat(), "as_of": T.isoformat(),
            "items": [dict(item, event_id="chat_turn:1"), unknown, dict(item, event_id="chat_turn:2")]}
    now = coerce_temporal_now(body)
    assert now is not None and [i.event_id for i in now.items] == ["chat_turn:1", "chat_turn:2"]
    inputs = FrameInputs.__new__(FrameInputs)
    object.__setattr__(inputs, "orion_now", body)
    assert [i["event_id"] for i in now_items(inputs)] == ["chat_turn:1", "a_kind_this_build_lacks:1", "chat_turn:2"]
