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
        # SPOT_CHECK_CLEARS is a status vocabulary for Juniper's verdict, not words in replies.
        if name.startswith("__") or name in {"HABIT_NAMES", "__all__", "SPOT_CHECK_CLEARS"}:
            continue
        if isinstance(value, (tuple, list, frozenset, set)) and value and all(isinstance(x, str) for x in value):
            pytest.fail(f"{name} is a word list; word sets need Juniper's yes")


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("That is a choice, not a rule.", True),
        ("I want to understand it — not just log it.", True),
        ("It is physiology -- not hierarchy, and it shows.", True),
        # Known gap, pinned (Orion, #4319 Q2): the definition calls this no, the detector counts
        # it by shape; see _contrast_not and issue #4339.
        ("No, not yet. I will check tomorrow.", True),
        # A real one-word contrast: a shape rule that dropped the line above would drop this too.
        ("Recent, not present.", True),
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


def _good_record(**over):
    rec = {
        "tp": 30, "fp": 1, "fn": 3, "tn": 26, "passes": False,
        "detector_fingerprint": vh.HABITS_BY_NAME["contrast_not"].fingerprint,
        "labeled_habits": ["contrast_not"],
        "definition_sha256": vh.definition_sha(["contrast_not"]),
        "labels": {"spot_check_status": "agreed", "spot_list_sha256": "a" * 64,
                   "blind_attestation": {"blind": True, "transcript_sha256": "b" * 64}},
    }
    rec.update(over)
    return {"habits": {"contrast_not": rec}}


def test_corrected_spot_check_clears() -> None:
    labels = {**_good_record()["habits"]["contrast_not"]["labels"], "spot_check_status": "corrected"}
    assert cleared_habit_names(_good_record(labels=labels)) == ("contrast_not",)


def test_apply_spot_overlay_clears_pending_when_list_matches() -> None:
    pending = _good_record(labels={
        "spot_check_status": "pending",
        "spot_list_sha256": None,
        "blind_attestation": {"blind": True, "transcript_sha256": "b" * 64},
    })
    assert cleared_habit_names(pending) == ()
    list_sha = "c" * 64
    merged = vh.apply_spot_overlay(
        pending,
        {"habit": "contrast_not", "verdict": "agreed", "list_sha256": list_sha, "by": "juniper"},
        current_list_sha256=list_sha,
    )
    assert cleared_habit_names(merged) == ("contrast_not",)
    assert merged["habits"]["contrast_not"]["labels"]["spot_list_sha256"] == list_sha


def test_apply_spot_overlay_ignores_stale_list() -> None:
    pending = _good_record(labels={
        "spot_check_status": "pending",
        "blind_attestation": {"blind": True, "transcript_sha256": "b" * 64},
    })
    merged = vh.apply_spot_overlay(
        pending,
        {"habit": "contrast_not", "verdict": "agreed", "list_sha256": "d" * 64},
        current_list_sha256="e" * 64,
    )
    assert cleared_habit_names(merged) == ()
    assert (merged["habits"]["contrast_not"]["labels"] or {}).get("spot_check_status") == "pending"


def test_apply_spot_overlay_does_not_bypass_blindness() -> None:
    pending = _good_record(labels={
        "spot_check_status": "pending",
        "blind_attestation": {"blind": False, "transcript_sha256": "b" * 64},
    })
    list_sha = "f" * 64
    merged = vh.apply_spot_overlay(
        pending,
        {"habit": "contrast_not", "verdict": "agreed", "list_sha256": list_sha},
        current_list_sha256=list_sha,
    )
    assert cleared_habit_names(merged) == ()


def test_committed_record_does_not_clear_while_juniper_has_not_checked() -> None:
    """Today: the spot check is pending, so Orion is shown no rate (Orion, #4319 Q6)."""
    rec = (load_quality().get("habits") or {}).get("contrast_not") or {}
    if (rec.get("labels") or {}).get("spot_check_status") == "pending":
        assert cleared_habit_names() == ()


def test_cleared_habits_recompute_from_counts_not_flag() -> None:
    assert cleared_habit_names(_good_record()) == ("contrast_not",)  # stored passes=False ignored
    assert cleared_habit_names(_good_record(tp=1, fp=59, passes=True)) == ()
    assert cleared_habit_names({}) == ()
    assert cleared_habit_names(_good_record(tp="x")) == ()


@pytest.mark.parametrize(
    "over",
    [
        {"tp": 1, "fp": 0, "fn": 0, "tn": 0},  # tiny sample
        {"tp": 40, "fp": -1, "fn": 0, "tn": 21},  # forged negative count
        {"tp": 30.0},  # not an int
        {"detector_fingerprint": "0" * 16},  # detector changed since the check
        {"definition_sha256": "0" * 64},  # definition changed since labeling
        {"labeled_habits": ["contrast_not", "affirm_opener"]},  # unknown habit in the round
        {"labeled_habits": []},
        # Juniper's spot check (Orion, #4319 Q3 and Q6): pending or a rejected definition blocks.
        {"labels": {"spot_check_status": "pending"}},
        {"labels": {"spot_check_status": "definition_rejected"}},
        {"labels": {}},
        # Round 2 (Orion, #4319 Q1, Q5): blindness and the spot list's hash gate clearing.
        {"labels": {"spot_check_status": "agreed", "spot_list_sha256": "a" * 64,
                    "blind_attestation": {"blind": False, "transcript_sha256": "b" * 64}}},
        {"labels": {"spot_check_status": "agreed", "spot_list_sha256": "a" * 64, "blind_attestation": None}},
        {"labels": {"spot_check_status": "agreed", "spot_list_sha256": "a" * 64,
                    "blind_attestation": {"blind": True}}},
        {"labels": {"spot_check_status": "agreed",
                    "blind_attestation": {"blind": True, "transcript_sha256": "b" * 64}}},
    ],
)
def test_stale_or_forged_records_do_not_clear(over) -> None:
    assert cleared_habit_names(_good_record(**over)) == ()


def test_fingerprint_follows_the_detector_pattern() -> None:
    from orion.personality.tone_dials import _CONTRAST_NOT_RE

    expected = vh._fingerprint("contrast_not", "v1", _CONTRAST_NOT_RE.pattern, str(int(_CONTRAST_NOT_RE.flags)),
                               vh._input_shaping())
    assert vh.HABITS_BY_NAME["contrast_not"].fingerprint == expected
    assert vh._fingerprint("contrast_not", "v1", _CONTRAST_NOT_RE.pattern + "x", "2") != expected


def test_fingerprint_covers_code_stripping(monkeypatch) -> None:
    """Orion on #4325, Q3: changing what the detector sees (code stripping) changes the fingerprint,
    so a cleared habit un-clears until it is checked again."""
    import re

    from orion.personality import tone_dials as td

    before = vh._input_shaping()
    monkeypatch.setattr(td, "_INLINE_FENCE_RE", re.compile(r"(`{2,})[^\n]*?\1"))
    assert vh._input_shaping() != before
    monkeypatch.undo()

    def other_strip(text: str) -> str:
        return text

    monkeypatch.setattr(td, "_strip_code", other_strip)
    assert vh._input_shaping() != before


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
    """Gate: fails when the detector or a definition changes after the committed check, so the
    check is re-run (with fresh blind labels if the definition changed) before Orion sees the rate."""
    record = load_quality()
    if not record:
        pytest.skip("no committed voice_habits_quality.json yet")
    assert record["bar"] == {"precision": MIN_PRECISION, "recall": MIN_RECALL}
    for name, rec in record["habits"].items():
        assert name in HABIT_NAMES
        c = Confusion(tp=rec["tp"], fp=rec["fp"], fn=rec["fn"], tn=rec["tn"])
        assert rec["passes"] is c.passes()
        assert rec["precision"] == c.precision and rec["recall"] == c.recall
        assert rec["sample"]["n"] == c.tp + c.fp + c.fn + c.tn + rec["unmeasurable_or_missing"]
        assert len(rec["sample"]["sample_sha256"]) == 64
        assert rec["detector_fingerprint"] == vh.HABITS_BY_NAME[name].fingerprint, (
            f"{name}: detector changed since the committed check; re-run check_voice_habit_labels.py check"
        )
        assert rec["definition_sha256"] == vh.definition_sha(rec["labeled_habits"]), (
            f"{name}: definition changed since labeling; a new blind labeling round is needed"
        )
    # No reply text: the only long strings allowed are the sample's selection rule.
    for path, value in _strings(record):
        if path.endswith(".sample.rule"):
            continue
        assert len(value) <= 64, f"{path} holds {len(value)} chars of text"
    json.dumps(record)


def test_population_is_one_rule() -> None:
    """Orion, #4319 Q8: the sample, the weekly table and the readout share in_population."""
    from orion.personality.voice_habits import in_population

    long = "x" * (vh.MIN_REPLY_CHARS + 1)
    assert in_population("hub_orion", long)
    assert not in_population("hub_orion", "x" * vh.MIN_REPLY_CHARS)
    assert not in_population("outreach", long) and not in_population(None, long)


def test_every_voice_population_reader_uses_the_helper() -> None:
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]
    for rel in ("scripts/analysis/check_voice_habit_labels.py", "scripts/analysis/measure_tone_dial_baseline.py"):
        assert "in_population(" in (repo / rel).read_text(encoding="utf-8"), rel
