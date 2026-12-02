"""Gate tests for the voice-mirror habit detectors (pure, no I/O except the committed quality file)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pytest  # noqa: E402

from orion.personality import voice_habits as vh  # noqa: E402
from orion.personality.tone_dials import measure_tone_dials  # noqa: E402
from orion.personality.voice_habits import (  # noqa: E402
    HABIT_NAMES,
    MIN_PRECISION,
    MIN_RECALL,
    Confusion,
    cleared_habit_names,
    confusion,
    load_quality,
    measure_voice_habits,
    voice_rates,
)


def test_only_contrast_not_is_built() -> None:
    """Juniper did not approve the two word sets (affirm_opener, retelling) on 2026-12-02. Adding a
    habit needs her yes on its word set, a frozen-tuple hash test for that set, and its own blind
    labeled precision/recall check. Change this test only in that PR."""
    assert HABIT_NAMES == ("contrast_not",)


def test_no_word_lists_in_module() -> None:
    """The mirror builds no word lists: no module-level tuple / list / set of plain strings."""
    for name, value in vars(vh).items():
        if name.startswith("__") or name in {"HABIT_NAMES", "__all__"}:
            continue
        if isinstance(value, (tuple, list, frozenset, set)) and value and all(isinstance(x, str) for x in value):
            pytest.fail(f"{name} is a word list; word sets need Juniper's yes")


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("That is a choice, not a rule.", True),
        ("I want to understand it — not just log it.", True),
        ("It is physiology -- not hierarchy, and it shows.", True),
        # Pinned innocent use, accepted by tone_dials: an interjection comma counts by shape.
        ("No, not yet. I will check tomorrow.", True),
        # Pinned misses / non-matches by shape.
        ("I am not sure whether or not it helps.", False),
        ("It is, not only a number but a habit.", False),
        ("Not today. Maybe later.", False),
        ("We can rest now, and talk later.", False),
    ],
)
def test_contrast_not_matches_tone_dials(reply: str, expected: bool) -> None:
    habits = measure_voice_habits(reply)
    assert habits is not None
    assert habits["contrast_not"] is expected
    assert habits["contrast_not"] is (measure_tone_dials(reply).contrast_not_count > 0)


@pytest.mark.parametrize("reply", ["", "   \n", "```\nprint(1)\n```", None, 7])
def test_unmeasurable_is_none(reply) -> None:
    assert measure_voice_habits(reply) is None


def test_voice_rates_counts_shares_and_unmeasurable() -> None:
    rates = voice_rates(["A choice, not a rule.", "Plain words here.", "", "```\nx\n```"])
    assert rates.n == 2
    assert rates.unmeasurable == 2
    assert rates.counts["contrast_not"] == 1
    assert rates.shares["contrast_not"] == 0.5
    assert rates.words_per_reply == pytest.approx(4.0)  # 5 + 3 words
    assert rates.as_dict()["counts"] == {"contrast_not": 1}


def test_voice_rates_empty_and_unknown_habit() -> None:
    empty = voice_rates([])
    assert empty.n == 0 and empty.shares["contrast_not"] is None and empty.words_per_reply is None
    with pytest.raises(KeyError):
        voice_rates(["x"], habit_names=["affirm_opener"])


def test_confusion_and_bar_boundaries() -> None:
    c = confusion([(True, True)] * 8 + [(False, True)] * 2 + [(True, False)] * 5 + [(False, False)] * 3)
    assert (c.tp, c.fp, c.fn, c.tn) == (8, 2, 5, 3)
    assert c.precision == 0.8 and c.recall == round(8 / 13, 4)
    assert c.passes()  # 0.8 and 0.615 are on the right side of the bar
    assert not Confusion(tp=7, fp=2, fn=0, tn=0).passes()  # precision 0.78
    assert not Confusion(tp=5, fp=0, fn=4, tn=0).passes()  # recall 0.56
    assert not Confusion().passes()  # nothing labeled positive: undefined, never passes
    assert (MIN_PRECISION, MIN_RECALL) == (0.8, 0.6)


def test_cleared_habits_recompute_from_counts_not_flag() -> None:
    forged = {"habits": {"contrast_not": {"tp": 1, "fp": 9, "fn": 0, "tn": 0, "passes": True}}}
    assert cleared_habit_names(forged) == ()
    good = {"habits": {"contrast_not": {"tp": 30, "fp": 1, "fn": 3, "tn": 26, "passes": False}}}
    assert cleared_habit_names(good) == ("contrast_not",)
    assert cleared_habit_names({}) == ()
    assert cleared_habit_names({"habits": {"contrast_not": {"tp": "x"}}}) == ()


def _strings(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj


def test_committed_quality_record_is_consistent_and_aggregates_only() -> None:
    record = load_quality()
    if not record:
        pytest.skip("no committed voice_habits_quality.json yet")
    for name, counts in record["habits"].items():
        assert name in HABIT_NAMES
        c = Confusion(tp=counts["tp"], fp=counts["fp"], fn=counts["fn"], tn=counts["tn"])
        assert counts["passes"] is c.passes()
        assert counts["precision"] == c.precision and counts["recall"] == c.recall
    assert record["sample"]["n"] == sum(
        record["habits"][HABIT_NAMES[0]][k] for k in ("tp", "fp", "fn", "tn")
    ) + record["unmeasurable_or_missing"]
    # No reply text: the only long string allowed is the sample's selection rule.
    for path, value in _strings(record):
        if path == ".sample.rule":
            continue
        assert len(value) <= 64, f"{path} holds {len(value)} chars of text"
    assert len(record["sample"]["sample_sha256"]) == 64
    json.dumps(record)
