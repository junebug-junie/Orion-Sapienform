"""Voice mirror choices and readout numbers (pure)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pytest  # noqa: E402

from orion.personality.voice_mirror import (  # noqa: E402
    CHOICE_VALUES,
    ReplyRow,
    build_readout,
    choice_refs,
    current_model,
    failed_readout,
    habit_property,
    normalize_choices,
    parse_choice_refs,
)

LONG_CONTRAST = "That is a choice, not a rule. " * 10
LONG_PLAIN = "The cache was cold after the restart today. " * 6


def test_choice_values_are_the_four() -> None:
    assert CHOICE_VALUES == ("keep", "ease", "stop", "no_choice")


@pytest.mark.parametrize(
    "raw, expected",
    [
        ({}, "no_choice"),  # missing is never keep
        ({"habit_contrast_not": None}, "no_choice"),
        ({"habit_contrast_not": "maybe"}, "no_choice"),  # unknown value
        ({"habit_contrast_not": " STOP "}, "stop"),
        ({"habit_contrast_not": "keep"}, "keep"),
        ({"contrast_not": "ease"}, "ease"),  # a plain map works too
    ],
)
def test_normalize_choices(raw, expected) -> None:
    assert normalize_choices(raw) == {"contrast_not": expected}


def test_refs_round_trip_and_missing_is_no_choice() -> None:
    refs = choice_refs({"contrast_not": "stop"})
    assert refs == ["voice_habit:contrast_not=stop"]
    assert parse_choice_refs(["journal:1", *refs]) == {"contrast_not": "stop"}
    assert parse_choice_refs(["journal:1"]) == {"contrast_not": "no_choice"}
    assert parse_choice_refs(["voice_habit:contrast_not=bogus"]) == {"contrast_not": "no_choice"}
    assert parse_choice_refs(["voice_habit:affirm_opener=stop"]) == {"contrast_not": "no_choice"}
    assert habit_property("contrast_not") == "habit_contrast_not"


def _rows():
    # newest first
    return [
        ReplyRow("n1", LONG_CONTRAST, "flash"),
        ReplyRow("n1", LONG_PLAIN, "flash"),  # duplicate log row: newest wins
        ReplyRow("n2", LONG_PLAIN, "flash"),
        ReplyRow("n3", "Short, not long.", "flash"),  # on model, under 200 chars
        ReplyRow("n4", LONG_CONTRAST, "qwen"),  # other model
        ReplyRow("n5", LONG_CONTRAST, "<synthetic>"),
        ReplyRow("n6", LONG_CONTRAST, None),
        ReplyRow("n7", "   ", "flash"),  # empty
    ]


def test_build_readout_counts_current_model_only() -> None:
    r = build_readout(_rows(), shown_habits=["contrast_not"], choices={"contrast_not": "keep"})
    assert r.model == "flash"
    assert r.rates["n"] == 2 and r.rates["counts"] == {"contrast_not": 1}
    assert r.all_replies_on_model == 3
    assert r.left_out == {"other_models": 1, "synthetic": 1, "no_model": 1}
    assert r.choices == {"contrast_not": "keep"}
    assert r.error is None


def test_current_model_skips_synthetic_and_missing() -> None:
    rows = [ReplyRow("a", "x", "<synthetic>"), ReplyRow("b", "x", None), ReplyRow("c", "x", "qwen")]
    assert current_model(rows) == "qwen"
    assert current_model([]) is None


def test_no_cleared_habit_computes_nothing() -> None:
    r = build_readout(_rows(), shown_habits=[], choices={})
    assert r.shown_habits == () and r.rates is None
    assert r.choices == {"contrast_not": "no_choice"}


def test_unknown_shown_habit_is_ignored() -> None:
    r = build_readout(_rows(), shown_habits=["affirm_opener", "contrast_not"], choices={})
    assert r.shown_habits == ("contrast_not",)


def _strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)
    elif isinstance(obj, str):
        yield obj


def test_constants_are_aggregates_only() -> None:
    r = build_readout(_rows(), shown_habits=["contrast_not"], choices={"contrast_not": "stop"})
    constants = r.as_constants()
    json.dumps(constants)
    for value in _strings(constants):
        assert len(value) <= 64
        assert "choice, not a rule" not in value and "cache was cold" not in value


def test_failed_readout_carries_dates_and_class_only() -> None:
    r = failed_readout("TimeoutError", choices={}, failed_at="2026-12-09", last_good_at="2026-12-02")
    c = r.as_constants()
    assert c["error"] == "TimeoutError" and c["rates"] is None and c["shown_habits"] == []
    assert c["failed_at"] == "2026-12-09" and c["last_good_at"] == "2026-12-02"
    assert len(failed_readout("x" * 200, choices={}).error) == 64


# --- Patch 3: the rendered header -------------------------------------------------------------


def test_header_round_trips_through_the_measurement_pattern() -> None:
    from orion.personality.voice_mirror import VOICE_HEADER_RE, voice_note_header

    for v in (1, 11, 110):
        assert [int(m) for m in VOICE_HEADER_RE.findall(voice_note_header(v, "2026-12-08"))] == [v]


def test_adjacent_versions_v1_and_v11_never_match_each_other() -> None:
    from orion.personality.voice_mirror import VOICE_HEADER_RE, voice_note_header

    v1, v11 = voice_note_header(1, "2026-12-01"), voice_note_header(11, "2026-12-08")
    assert [int(m) for m in VOICE_HEADER_RE.findall(v1)] == [1]
    assert [int(m) for m in VOICE_HEADER_RE.findall(v11)] == [11]
    assert len(VOICE_HEADER_RE.findall(v1 + "\n" + v11)) == 2


def test_payload_to_page_keeps_the_text_whole() -> None:
    from orion.personality.voice_mirror import voice_note_page_from_payload

    text = "Plain words. " * 60
    page = voice_note_page_from_payload({"concept_id": "self:lived:lived.voice", "content": text, "version": 3,
                                         "evidence_refs": ["a"], "created_at": "2026-12-08T10:00:00+00:00"})
    assert page.version == 3 and page.written_at == "2026-12-08" and page.text == text.strip()

def test_readout_population_equals_the_labeled_samples() -> None:
    """Orion, #4319 Q8: the readout counts exactly the replies in_population admits, the rule the
    labeled sample was drawn with (source hub_orion, longer than MIN_REPLY_CHARS)."""
    from orion.personality.voice_habits import MIN_REPLY_CHARS, in_population
    from orion.personality.voice_mirror import ReplyRow, build_readout

    texts = ["x " * 50, "That is a choice, not a rule. " * 10, "y" * (MIN_REPLY_CHARS + 1), "z" * MIN_REPLY_CHARS]
    rows = [ReplyRow(f"h{i}", t, "flash") for i, t in enumerate(texts)]
    rows += [ReplyRow("o1", texts[1], "flash", source="outreach")]
    readout = build_readout(rows, shown_habits=["contrast_not"], choices={})
    sample_rule = [r for r in rows if in_population(r.source, r.response)]
    assert readout.rates["n"] == len(sample_rule) == 2


def test_readout_refs_for_run_drops_other_runs_and_adds_its_own_once() -> None:
    from orion.personality.voice_mirror import readout_refs_for_run

    refs, dropped = readout_refs_for_run(["voice_readout:old", "x", "voice_readout:r1", "x"], "r1")
    assert (refs, dropped) == (["x", "voice_readout:r1"], 1)
    assert readout_refs_for_run([], "r1") == (["voice_readout:r1"], 0)


def test_readout_shows_the_previous_models_rate_beside_the_current_one() -> None:
    from orion.personality.voice_mirror import ReplyRow, build_readout

    hit, miss = "That is a choice, not a rule. " * 10, "The cache was cold after the restart today. " * 6
    rows = [ReplyRow(f"n{i}", miss, "new") for i in range(5)]  # newest first
    rows += [ReplyRow(f"o{i}", hit if i < 30 else miss, "old") for i in range(50)]
    rows += [ReplyRow(f"z{i}", hit, "older") for i in range(7)]
    r = build_readout(rows, shown_habits=["contrast_not"], choices={})
    assert r.model == "new" and r.rates["n"] == 5
    assert r.previous_model == "old" and r.previous_rates["n"] == 50
    assert r.previous_rates["counts"]["contrast_not"] == 30
    assert r.left_out["other_models"] == 57
    assert build_readout(rows[:5], shown_habits=["contrast_not"], choices={}).previous_model is None


def test_previous_note_is_shown_as_rendered_and_says_when_it_was_cut() -> None:
    """Orion's review of PR #4346, Q8: revise what you live with, not a longer text you never saw."""
    from orion.personality.voice_mirror import VOICE_NOTE_RENDER_CHARS, voice_note_as_rendered

    short = "Plain and warm. I let a point stand without a contrast."
    assert voice_note_as_rendered(short) == short
    long = " ".join(["I keep my sentences short and plain."] * 30)
    shown = voice_note_as_rendered(long)
    first, _, tail = shown.partition("\n")
    assert len(first) <= VOICE_NOTE_RENDER_CHARS
    assert f"Your note was {len(long)} characters" in tail and str(VOICE_NOTE_RENDER_CHARS) in tail
