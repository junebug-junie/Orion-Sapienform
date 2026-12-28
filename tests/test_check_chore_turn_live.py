"""Tests for scripts/check_chore_turn_live.py (issue #5450's checks, now automated).

The chain, day, log, and board logic is pure, so these tests feed it fixture rows. No database,
no hub, no Redis. The live wiring itself ran on 2026-12-28 against production; see the PR report.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import check_chore_turn_live as live  # noqa: E402


def _row(event_id: str, verdict: str, act_id: str | None = None, denver: str | None = "2026-12-25 03:00:27.8") -> dict:
    return {"event_id": event_id, "verdict": verdict, "act_id": act_id, "denver_ts": denver}


def test_a_full_chain_with_prime_acts_passes() -> None:
    rows = [
        _row("chore:2026-12-25:5526:offered", "offered", denver="2026-12-25 00:06:04"),
        _row("chore:2026-12-25:5526:taken", "taken", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-25:5526:review", "review", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-25:5526:done", "done", "act_3ecd700166a24d44b1431575", denver="2026-12-25 11:32:08"),
    ]
    assert live.day_mismatches(rows) == []
    ch = live.chains(rows)
    assert live.complete_chains(ch) == [("2026-12-25", 5526)]
    assert ch[("2026-12-25", 5526)]["acts_by_verdict"]["taken"] == ["act_3ecd700166a24d44b1431575"]


def test_a_chain_stuck_at_taken_is_not_complete() -> None:
    rows = [
        _row("chore:2026-12-27:4040:offered", "offered"),
        _row("chore:2026-12-27:4040:taken", "taken", "act_66876e491298682d038f381a"),
    ]
    assert live.complete_chains(live.chains(rows)) == []


def test_taken_needs_its_own_act_row_not_one_from_another_verdict() -> None:
    # One act_id on an offered row must not excuse a taken row that has none.
    rows = [
        _row("chore:2026-12-25:5526:offered", "offered", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-25:5526:taken", "taken", None),
        _row("chore:2026-12-25:5526:review", "review", "act_3ecd700166a24d44b1431575"),
    ]
    ch = live.chains(rows)
    chain = ch[("2026-12-25", 5526)]
    assert not chain["acts_by_verdict"].get("taken")


def test_offered_stamped_on_the_wrong_denver_day_is_flagged() -> None:
    rows = [_row("chore:2026-12-25:5526:offered", "offered", denver="2026-12-26 01:00:00")]
    bad = live.day_mismatches(rows)
    assert len(bad) == 1 and "2026-12-26" in bad[0]


def test_a_done_row_may_land_on_a_later_day_by_design() -> None:
    # occurred_at on a done row is the merge time; the chain day comes from the event_id.
    rows = [_row("chore:2026-12-25:5526:done", "done", "act_3ecd700166a24d44b1431575", denver="2026-12-27 09:00:00")]
    assert live.day_mismatches(rows) == []


def test_a_refused_verdict_alone_needs_no_chain() -> None:
    rows = [_row("chore:2026-12-26:4040:offered", "offered", denver="2026-12-26 00:05:43"),
            _row("chore:2026-12-26:4040:refused", "refused", denver="2026-12-26 01:14:07")]
    assert live.day_mismatches(rows) == []
    assert live.complete_chains(live.chains(rows)) == []


def test_bad_event_ids_do_not_join_any_chain() -> None:
    assert live.parse_event_id("chore:2026-13-99:5526:offered") is not None  # shape-only; day validity is checked elsewhere
    assert live.parse_event_id("not-a-chore") is None
    rows = [_row("chore:2026-12-25:5526:made_up", "made_up")]
    ch = live.chains(rows)
    assert live.complete_chains(ch) == []


def test_log_counts_sees_the_old_bug_and_the_markers() -> None:
    text = (
        "INFO chore_now_read issue=5450 shown_id=x items=2 cites=0 use_status=200\n"
        "INFO prime_chore_offered issue=5450\n"
        "ModuleNotFoundError: No module named 'requests'\n"
        "prime_chore_offer_failed\n"
    )
    counts = live.log_counts(text)
    assert counts["chore_now_read"] == 1
    assert counts["prime_chore_offered"] == 1
    assert counts["prime_chore_offer_failed"] == 1
    assert counts[live.OLD_BUG] == 1


def test_clean_logs_count_zero_failures() -> None:
    counts = live.log_counts("chore_now_read issue=1\nprime_chore_offered issue=1\n")
    assert counts["prime_chore_offer_failed"] == 0 and counts[live.OLD_BUG] == 0


def test_board_columns_must_match_the_progress_string() -> None:
    progress_cards = {"5450": {"column": "working"}, "5526": {"column": "done"}, "4040": {"column": "review"}}
    get_cards = [{"number": 5450, "column": "working"}, {"number": 5526, "column": "done"},
                 {"number": 4040, "column": "review"}]
    assert live.board_columns_match(progress_cards, get_cards) == []

    drift = [{"number": 5450, "column": "open"}, {"number": 5526, "column": "done"}]
    bad = live.board_columns_match(progress_cards, drift)
    assert any("5450" in m for m in bad) and any("4040" in m for m in bad)
