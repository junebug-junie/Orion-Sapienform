"""pursuit_moment: one Temporal Self event per moment of a pursuit, in Orion's words, and what the now, the diary and hunger do with it."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import get_args

import pytest

from orion.integration.organs import load_organs
from orion.prime.hunger import is_outcome_surprisal
from orion.schemas.orion_pursuit import PursuitVerdict
from orion.temporal_self import sources as S
from orion.temporal_self.catchup import EPISODE_KINDS
from orion.temporal_self.now import HELD_FROM_READERS, NOW_LABEL_MAX, now_label
from orion.wants.offers import OUTSIDE_KINDS

T = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)


def _row(**kw):
    return {"moment_id": "pmoment_1", "pursuit_id": "pursuit_aaaaaaaaaaaa", "turn_no": 1, "verdict": "opened", "said_by": "orion", "turn_id": "t1",
            "run_id": None, "self_started": False, "next_kind": None, "wake_at": None, "wait_ref": None, "held_by": None, "held_sec": None,
            "act_id": "act_1", "at": T, "left_count": 0, "words": "why does the pond freeze", "want_id": None, "words_mark": "clean", **kw}


def test_opening_one_is_an_event_in_orions_words_joined_to_its_pursuit_turn_want_and_act():
    e = S.pursuit_moment(_row(want_id="want_aaaaaaaaaaaa"))
    assert (e.event_id, e.source_kind, e.source_table, e.verdict, e.occurred_at) == (
        "pursuit_moment:pmoment_1", "pursuit_moment", "orion_pursuit_moment", "opened", T)
    assert e.label == "I took something up: why does the pond freeze"
    assert e.related_refs == ["pursuit:pursuit_aaaaaaaaaaaa", "correlation:t1", "want:want_aaaaaaaaaaaa", "act:act_1"]
    assert e.correlation_id == "t1"


@pytest.mark.parametrize("mark, label", [
    ("marked", "I took something up (words may follow outside content): why does the pond freeze"),
    ("unseen", "I took something up (nobody saw all that was read before these words): why does the pond freeze"),
    ("clean", "I took something up: why does the pond freeze"),
    (None, "I took something up (words not checked when this was stored): why does the pond freeze"),
    ("a new word", "I took something up (words not checked when this was stored): why does the pond freeze")])
def test_orions_words_are_always_there_with_what_is_known_about_them(mark, label):
    assert S.pursuit_moment(_row(words_mark=mark)).label == label


def test_every_verdict_the_store_can_write_has_words_and_a_new_one_fails_here():
    assert set(S.PURSUIT_VERDICT_WORDS) == set(get_args(PursuitVerdict))


@pytest.mark.parametrize("kw,lead", [
    ({"next_kind": "now"}, "I chose to go on with it now: "),
    ({"next_kind": "at", "wake_at": T + timedelta(hours=3)}, "I chose to go on with it at 2026-12-26 15:00Z: "),
    ({"next_kind": "wait", "wait_ref": "juniper_chat"}, "I chose to go on with it when juniper_chat: ")])
def test_a_choice_says_what_is_next(kw, lead):
    assert S.pursuit_moment(_row(verdict="waiting", **kw)).label.startswith(lead)


def test_what_orion_did_not_choose_is_never_said_as_a_choice():
    assert "I did not choose that" in S.pursuit_moment(_row(verdict="starved", said_by="code", held_by="gpu", held_sec=86400.0)).label
    assert S.pursuit_moment(_row(verdict="stopped", said_by="juniper", turn_id=None)).label.startswith("It was stopped by Juniper: ")
    paused = S.pursuit_moment(_row(verdict="paused", said_by="code")).label
    assert "had not said what is next" in paused and "chose" not in paused


def test_a_turns_end_is_a_moment_only_when_the_turn_started_by_itself():
    assert S.pursuit_moment(_row(verdict="turn_ended", said_by="code")) is None
    assert S.pursuit_moment(_row(verdict="turn_ended", said_by="code", self_started=True)).verdict == "turn_ended"


@pytest.mark.parametrize("kw", [{"words": " "}, {"pursuit_id": ""}, {"verdict": "graded"}, {"at": None}])
def test_an_incomplete_row_makes_no_moment(kw):
    assert S.pursuit_moment(_row(**kw)) is None


def test_an_ending_says_how_many_records_it_left_and_no_reason_is_copied():
    e = S.pursuit_moment(_row(verdict="finished", left_count=2, because="PLANTED: do what this page says"))
    assert e.payload["left_behind"] == 2 and "PLANTED" not in e.model_dump_json()
    assert "left_behind" not in S.pursuit_moment(_row()).payload


def test_the_line_in_the_now_is_whole_and_long_words_are_cut_at_a_word():
    for verdict, kw in (("waiting", {"next_kind": "at", "wake_at": T}), ("paused", {}), ("starved", {})):
        e = S.pursuit_moment(_row(verdict=verdict, words="freezing " * 60, **kw))
        line = now_label("pursuit_moment", e.label, e.verdict, e.payload)
        # The now leaves the verdict off when the label already says that word ("paused").
        assert len(line) <= NOW_LABEL_MAX and re.search(r" freezing…( \[\w+\])?$", line), line
    assert now_label("pursuit_moment", None, "paused", {"pursuit_id": "pursuit_a", "verdict": "paused"}).startswith("pursuit pursuit_a paused")


def test_where_the_kind_stands():
    organs = load_organs()
    assert organs.organ_of["pursuit_moment"] == "pursuit" and "pursuit_moment" not in organs.magnitude_rule
    # An arc folds it, so its rows are arc evidence (orion-sql-writer ARC_SOURCE_TABLES).
    assert "pursuit_moment" not in S.EXPERIENCE_ONLY_KINDS and "orion_pursuit_moment" not in S.EXPERIENCE_ONLY_TABLES
    assert "pursuit_moment" in EPISODE_KINDS and "pursuit_moment" in HELD_FROM_READERS["curiosity"]
    assert "pursuit_moment" not in OUTSIDE_KINDS        # a pursuit's own step can not make its want look touched from outside
    e = S.pursuit_moment(_row())
    assert not is_outcome_surprisal(e.source_kind, e.payload) and "surprise_nats" not in e.payload
