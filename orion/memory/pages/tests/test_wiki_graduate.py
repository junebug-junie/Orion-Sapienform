"""Swing 6 graduation dry-run: candidate rules and pending files. Apply stays off."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.memory.pages.graduate import (
    APPLY_ENV,
    SPOKE_JOIN_TOTALS_SQL,
    SPOKE_TURN_IDS_SQL,
    evaluate_graduation_candidates,
    write_pending_reviews,
)
from orion.schemas.said import words_are_junipers_sql

NOW = datetime(2026, 12, 31, 8, 0, tzinfo=timezone.utc)
SPOKE = {"turn-a", "turn-b", "turn-c", "turn-d"}


def _page(root: Path, slug: str, title: str, body: str, *, kind: str | None = None, header_slug: str | None = None) -> None:
    path = root / f"{slug}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = f" kind:{kind}" if kind else ""
    hdr = header_slug or slug
    path.write_text(
        f"wiki:{hdr} v1 turn:turn-a written:2026-12-20T00:00:00Z{extra}\n{title}\n{body}\n",
        encoding="utf-8",
    )


def _open(root: Path, slug: str, turn_id: str | None, *, days_ago: int = 1) -> None:
    opened = (NOW - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = {"slug": slug, "version": 1, "turn_id": turn_id, "opened_at": opened}
    with (root / ".opens.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")


def _status(root: Path, slug: str, status: str) -> None:
    row = {"slug": slug, "status": status, "reason": "test", "at": "2026-12-30T00:00:00Z"}
    with (root / ".status.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def test_three_spoke_opens_of_a_draft_are_a_candidate(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    report = evaluate_graduation_candidates(
        wiki, spoke_turn_ids=SPOKE, now=NOW, joined=3, hub_orion_with_prompt=4,
    )
    assert report.candidate_count == 1
    assert report.candidates[0].slug == "cats"
    assert report.candidates[0].spoke_opens == 3
    assert report.joined == 3
    assert report.hub_orion_with_prompt == 4
    assert report.apply is False


def test_two_spoke_opens_are_not_enough(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    _open(wiki, "cats", "turn-a")
    _open(wiki, "cats", "turn-b")
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    assert report.candidate_count == 0
    assert report.candidates[0].eligible is False


def test_opens_older_than_fourteen_days_do_not_count(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    _open(wiki, "cats", "turn-a", days_ago=1)
    _open(wiki, "cats", "turn-b", days_ago=2)
    _open(wiki, "cats", "turn-c", days_ago=15)
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    assert report.candidates[0].spoke_opens == 2
    assert report.candidates[0].eligible is False


def test_non_spoke_and_null_turn_opens_do_not_count(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    _open(wiki, "cats", "turn-a")
    _open(wiki, "cats", "turn-b")
    _open(wiki, "cats", "town-1")
    _open(wiki, "cats", None)
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    assert report.candidates[0].spoke_opens == 2
    assert report.candidates[0].eligible is False


def test_archived_pages_are_not_candidates(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    _status(wiki, "cats", "archived")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    assert report.candidate_count == 0
    assert report.candidates[0].status == "archived"
    assert report.candidates[0].eligible is False


def test_missing_title_or_body_fails_lint(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "", "The office cat sat on the sill.")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    assert report.candidates[0].lint_ok is False
    assert report.candidates[0].eligible is False


def test_personal_terms_hit_fails_lint(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    report = evaluate_graduation_candidates(
        wiki, spoke_turn_ids=SPOKE, now=NOW, personal_hit_slugs={"cats"},
    )
    assert report.candidates[0].lint_ok is False
    assert report.candidates[0].eligible is False


def test_personal_terms_in_the_body_fail_lint_without_a_passed_slug_set(tmp_path: Path) -> None:
    import hashlib

    wiki = tmp_path / "wiki"
    wiki.mkdir()
    secret = "zzprivateword"
    _page(wiki, "cats", "Cats", f"The office cat sat near {secret}.")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    repo = tmp_path / "repo"
    deny = repo / "config" / "privacy" / "personal_terms.sha256"
    deny.parent.mkdir(parents=True)
    deny.write_text(hashlib.sha256(secret.encode("utf-8")).hexdigest() + "\n", encoding="utf-8")
    report = evaluate_graduation_candidates(
        wiki, spoke_turn_ids=SPOKE, now=NOW, environ={"ORION_DIG_NOW_ROOT": str(repo)},
    )
    assert report.candidates[0].lint_ok is False
    assert report.candidates[0].eligible is False


def test_unreadable_personal_terms_list_fails_lint(tmp_path: Path, monkeypatch) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    repo = tmp_path / "repo"
    repo.mkdir()
    missing = tmp_path / "no-checkout-denylist"
    monkeypatch.setattr(
        "orion.memory.pages.graduate._checkout_denylist_path",
        lambda: missing,
    )
    report = evaluate_graduation_candidates(
        wiki, spoke_turn_ids=SPOKE, now=NOW, environ={"ORION_DIG_NOW_ROOT": str(repo)},
    )
    assert report.candidates[0].lint_ok is False
    assert report.candidates[0].eligible is False
    assert report.denylist_unreadable is True
    assert "denylist_unreadable=true" in report.summary_line()


def test_missing_wiki_dir_is_not_a_quiet_empty_night(tmp_path: Path) -> None:
    missing = tmp_path / "no-wiki"
    report = evaluate_graduation_candidates(
        missing, spoke_turn_ids=SPOKE, now=NOW,
    )
    assert report.candidate_count == 0
    assert report.wiki_unreadable is True
    assert "wiki_unreadable=true" in report.summary_line()


def test_lint_reads_checkout_denylist_when_now_root_is_missing(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    missing = tmp_path / "no-host-now-root"
    report = evaluate_graduation_candidates(
        wiki, spoke_turn_ids=SPOKE, now=NOW, environ={"ORION_DIG_NOW_ROOT": str(missing)},
    )
    assert report.candidates[0].lint_ok is True
    assert report.candidates[0].eligible is True


def test_opens_after_a_move_still_count(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "pets/cats", "Cats", "The office cat sat on the sill.", header_slug="cats")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    moved = (NOW - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (wiki / ".moves.jsonl").write_text(
        json.dumps({"from": "cats", "to": "pets/cats", "moved_at": moved}) + "\n",
        encoding="utf-8",
    )
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    by_slug = {c.slug: c for c in report.candidates}
    assert by_slug["pets/cats"].spoke_opens == 3
    assert by_slug["pets/cats"].eligible is True


def test_skill_pages_are_not_graduation_candidates(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "note", "Note", "A skill note.", kind="skill")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "note", tid)
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    assert report.candidate_count == 0
    assert all(c.slug != "note" or c.eligible is False for c in report.candidates)


def test_way_and_finding_pages_are_not_graduation_candidates(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "a-way", "A way", "Walk the long path.", kind="way")
    _page(wiki, "a-finding", "A finding", "The sill stays warm.", kind="finding")
    for slug in ("a-way", "a-finding"):
        for tid in ("turn-a", "turn-b", "turn-c"):
            _open(wiki, slug, tid)
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    assert report.candidate_count == 0
    assert all(c.slug not in {"a-way", "a-finding"} for c in report.candidates)


def test_core_page_links_are_not_listed_missing(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "See [[juniper]] and the sill.")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    assert report.candidates[0].missing_links == []
    assert report.candidates[0].eligible is True


def test_pending_stems_do_not_collide_for_slash_and_double_hyphen(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "a/b", "Nested", "The nested page sat on the sill.")
    _page(wiki, "a--b", "Dashed", "The dashed page sat on the sill.")
    for slug in ("a/b", "a--b"):
        for tid in ("turn-a", "turn-b", "turn-c"):
            _open(wiki, slug, tid)
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    written = write_pending_reviews(wiki, report)
    assert set(written) == {"a/b", "a--b"}
    pending = list((wiki / "pending").glob("*.md"))
    assert len(pending) == 2


def test_missing_links_follow_a_recorded_move(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "pets/cats", "Cats", "The office cat sat on the sill.", header_slug="cats")
    _page(wiki, "notes", "Notes", "See [[cats]] and the sill.")
    moved = (NOW - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (wiki / ".moves.jsonl").write_text(
        json.dumps({"from": "cats", "to": "pets/cats", "moved_at": moved}) + "\n",
        encoding="utf-8",
    )
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "notes", tid)
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    by_slug = {c.slug: c for c in report.candidates}
    assert by_slug["notes"].missing_links == []
    assert by_slug["notes"].eligible is True


def test_missing_links_are_listed_and_do_not_block_dry_run(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "See [[missing-page]] and the sill.")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    assert report.candidates[0].missing_links == ["missing-page"]
    assert report.candidates[0].eligible is True


def test_pending_file_holds_the_review_shape_and_writes_no_concept_page(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    body = "The office cat sat on the sill."
    _page(wiki, "cats", "Cats", body)
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    written = write_pending_reviews(wiki, report)
    pending = wiki / "pending" / "cats.md"
    text = pending.read_text(encoding="utf-8")
    assert written == ["cats"]
    assert "target: cats" in text
    assert "opens: 3" in text
    assert "turn-a" in text and "turn-b" in text and "turn-c" in text
    assert body in text
    assert not (tmp_path / "self_concept_history").exists()


def test_spoke_join_totals_use_the_same_sighting_join_as_spoke_ids() -> None:
    assert "c.reply_turn_id" in SPOKE_TURN_IDS_SQL
    assert "s.correlation_id::text = c.reply_turn_id::text" in SPOKE_TURN_IDS_SQL
    assert "s.created_at" not in SPOKE_TURN_IDS_SQL
    assert "c.reply_turn_id" in SPOKE_JOIN_TOTALS_SQL
    assert "s.correlation_id::text = c.reply_turn_id::text" in SPOKE_JOIN_TOTALS_SQL
    assert "cockpit_turn_sighting" in SPOKE_JOIN_TOTALS_SQL
    assert "created_at >= since_ts AND correlation_id" not in SPOKE_JOIN_TOTALS_SQL
    assert "count(*)" in SPOKE_JOIN_TOTALS_SQL
    assert words_are_junipers_sql("c") in SPOKE_TURN_IDS_SQL
    assert words_are_junipers_sql("c") in SPOKE_JOIN_TOTALS_SQL


def test_one_motor_open_counts_once_when_both_chat_ids_are_spoke(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    _open(wiki, "cats", "motor-1")
    report = evaluate_graduation_candidates(
        wiki,
        spoke_turn_ids={"chat-1", "motor-1"},
        now=NOW,
        joined=1,
        hub_orion_with_prompt=1,
    )
    assert report.candidates[0].spoke_opens == 1
    assert report.spoke_turns == 1
    assert "spoke_turns=1" in report.summary_line()


def test_orion_own_opens_stay_visible_when_no_page_clears_the_bar(tmp_path: Path) -> None:
    """candidates=0 must not look like an unused wiki. Own-turn opens do not count toward the bar."""
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    _open(wiki, "cats", "turn-a")
    _open(wiki, "cats", "turn-a")
    _open(wiki, "cats", "orion-own-1")
    _open(wiki, "cats", "orion-own-2")
    report = evaluate_graduation_candidates(
        wiki, spoke_turn_ids=SPOKE, now=NOW, joined=3, hub_orion_with_prompt=4,
    )
    assert report.candidate_count == 0
    assert report.candidates[0].spoke_opens == 1
    assert report.candidates[0].opens == 3
    assert report.wiki_opens == 3
    assert report.wiki_opens_not_spoke == 2
    line = report.summary_line()
    assert "wiki_opens=3" in line
    assert "wiki_opens_not_spoke=2" in line
    assert "joined=3/4" in line
    assert "candidates=0" in line


def test_no_eligible_candidate_does_not_create_pending_dir(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    _open(wiki, "cats", "turn-a")
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    written = write_pending_reviews(wiki, report)
    assert written == []
    assert not (wiki / "pending").exists()


def test_apply_flag_cannot_write_a_concept_page(tmp_path: Path, monkeypatch) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    monkeypatch.setenv(APPLY_ENV, "true")
    report = evaluate_graduation_candidates(wiki, spoke_turn_ids=SPOKE, now=NOW)
    write_pending_reviews(wiki, report)
    assert report.apply is False
    assert report.apply_refused is True
