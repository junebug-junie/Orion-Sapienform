"""Phase 2 birth dry-run gates (wiki scratch Swing 5). Acceptance check 22."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from orion.memory.pages.birth import (
    ARCHIVE_CANDIDATES_SQL,
    BIRTH_DEMAND_SQL,
    BIRTH_WINDOW_TOTALS_SQL,
    BirthDenylist,
    BirthDryRunReport,
    check_active_sources,
    evaluate_birth_candidates,
    load_birth_denylist,
    scratch_opens_to_read_rows,
    slug_from_referent,
)
from orion.schemas.said import words_are_junipers_sql


DENY = BirthDenylist(
    blocked_keys=frozenset({"person:juniper", "concept:grounding-status"}),
    blocked_prefixes=("pr:", "file:"),
)
DAY = date(2026, 12, 31)


def _row(key: str, *, spoke: int, hub: int | None = None, memories: int = 2) -> dict:
    return {
        "referent_key": key,
        "all_hub_turns": hub if hub is not None else spoke,
        "juniper_spoke_turns": spoke,
        "distinct_memories": memories,
    }


def test_three_juniper_spoke_turns_with_two_memories_are_eligible():
    report = evaluate_birth_candidates(
        [_row("concept:drag-race", spoke=3, memories=2)],
        run_date=DAY, denylist=DENY, all_hub_total_turns=10, juniper_spoke_total_turns=8,
    )
    assert report.raw_ge_min == 1
    assert report.after_min_memories == 1
    assert report.after_denylist == 1
    assert report.candidates[0].eligible is True
    assert report.candidates[0].concept_id == "page:concept:drag-race"


def test_two_juniper_spoke_turns_are_not_eligible():
    report = evaluate_birth_candidates(
        [_row("concept:drag-race", spoke=2, memories=4)],
        run_date=DAY, denylist=DENY,
    )
    assert report.raw_ge_min == 0
    assert report.candidates[0].eligible is False


def test_hub_grounding_only_does_not_meet_the_spoke_bar():
    report = evaluate_birth_candidates(
        [_row("concept:drag-race", spoke=0, hub=5, memories=3)],
        run_date=DAY, denylist=DENY,
    )
    assert report.candidates[0].eligible is False
    assert report.candidates[0].all_hub_turns == 5
    assert report.candidates[0].juniper_spoke_turns == 0


def test_fewer_than_two_memories_is_refused_after_the_turn_bar():
    report = evaluate_birth_candidates(
        [_row("concept:drag-race", spoke=3, memories=1)],
        run_date=DAY, denylist=DENY,
    )
    assert report.raw_ge_min == 1
    assert report.after_min_memories == 0
    assert report.candidates[0].eligible is False


def test_denylist_and_scratch_collision_are_excluded():
    report = evaluate_birth_candidates(
        [
            _row("person:juniper", spoke=9, memories=4),
            _row("pr:5982", spoke=9, memories=4),
            _row("concept:cats", spoke=4, memories=3),
        ],
        run_date=DAY, denylist=DENY, scratch_slugs={"cats"},
    )
    by_key = {c.referent_key: c for c in report.candidates}
    assert by_key["person:juniper"].denylist_hit is True
    assert by_key["person:juniper"].eligible is False
    assert by_key["pr:5982"].denylist_hit is True
    assert by_key["concept:cats"].scratch_collision is True
    assert by_key["concept:cats"].eligible is False
    assert report.after_denylist == 0


def test_checked_in_denylist_loads_and_blocks_core_people():
    deny = load_birth_denylist()
    assert deny.matches("person:juniper")
    assert deny.matches("pr:1")
    assert not deny.matches("concept:drag-race")


def test_check_active_sources_requires_two_distinct_active_ids():
    ok, errors = check_active_sources(["m1", "m2"], {"m1", "m2", "m3"})
    assert ok and errors == []
    ok, errors = check_active_sources(["m1"], {"m1"})
    assert not ok and "fewer_than_2_source_memories" in errors
    ok, errors = check_active_sources(["m1", "m2"], {"m1"})
    assert not ok and any(e.startswith("inactive_source_cite:") for e in errors)


def test_scratch_opens_copy_is_idempotent(tmp_path: Path):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    line = {"slug": "cats", "version": 1, "turn_id": "turn-a", "opened_at": "2026-12-30T12:00:00+00:00"}
    (wiki / ".opens.jsonl").write_text(json.dumps(line) + "\n" + json.dumps(line) + "\n", encoding="utf-8")
    rows = scratch_opens_to_read_rows(wiki)
    assert len(rows) == 2
    assert rows[0]["read_id"] == rows[1]["read_id"]
    assert rows[0]["source_kind"] == "dig.wiki"
    assert rows[0]["concept_id"] == "wiki:cats"
    assert rows[0]["turn_id"] == "turn-a"


def test_archive_sql_pins_dig_page_and_excludes_core_pages():
    sql = ARCHIVE_CANDIDATES_SQL
    assert "source_kind = 'dig.page'" in sql
    assert "page:concept:%" in sql
    assert "page:juniper" not in sql
    assert "dig.pages" not in sql
    assert "dig.know" not in sql
    # A rewrite must not keep a page alive. Survival is the last dig.page open,
    # or the first write when the page has never been opened.
    assert "last_written" not in sql
    assert "min(created_at)" in sql
    assert "r.turn_id IS NOT NULL" in sql
    assert "juniper_spoke" not in sql
    assert "restored_at" in sql


def test_birth_demand_sql_counts_juniper_spoke_apart_from_all_hub():
    sql = BIRTH_DEMAND_SQL
    assert "hub_orion" in sql
    assert "cockpit_turn_sighting" in sql
    assert "juniper_spoke_turns" in sql
    assert "all_hub_turns" in sql
    assert "emr.memory_id::text = sv.memory_id" in sql
    assert "chat_quick" not in sql
    assert "source_kind = 'dig.page'" in sql
    assert "memory_page_read" in sql
    assert words_are_junipers_sql("c") in sql
    assert words_are_junipers_sql("c") in BIRTH_WINDOW_TOTALS_SQL
    assert "c.reply_turn_id" in sql
    assert "s.correlation_id::text = c.reply_turn_id::text" in sql
    assert "c.reply_turn_id" in BIRTH_WINDOW_TOTALS_SQL
    line = BirthDryRunReport(
        run_date=date(2026, 12, 31),
        all_hub_total_turns=3959,
        juniper_spoke_total_turns=106,
        raw_ge_min=0,
        after_min_memories=0,
        after_denylist=0,
    ).summary_line()
    assert "recall_served_all_hub_turns=3959" in line
    assert "juniper_spoke_turns=106" in line


def test_slug_from_referent_strips_the_kind_prefix():
    assert slug_from_referent("concept:Drag Race") == "drag-race"


def test_two_referent_keys_that_share_a_slug_are_not_eligible():
    report = evaluate_birth_candidates(
        [
            _row("place:office", spoke=4, memories=3),
            _row("concept:office", spoke=5, memories=3),
        ],
        run_date=DAY, denylist=DENY,
    )
    assert report.after_denylist == 0
    assert all(c.eligible is False for c in report.candidates)
    assert all(c.slug == "office" for c in report.candidates)
