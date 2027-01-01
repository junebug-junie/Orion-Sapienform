"""Swing 6 graduation dry-run: candidate rules and pending files. Apply stays off."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.memory.pages.graduate import (
    APPLY_ENV,
    evaluate_graduation_candidates,
    write_pending_reviews,
)

NOW = datetime(2026, 12, 31, 8, 0, tzinfo=timezone.utc)
SPOKE = {"turn-a", "turn-b", "turn-c", "turn-d"}


def _page(root: Path, slug: str, title: str, body: str) -> None:
    path = root / f"{slug}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"wiki:{slug} v1 turn:turn-a written:2026-12-20T00:00:00Z\n{title}\n{body}\n",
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


def test_unreadable_personal_terms_list_fails_lint(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _page(wiki, "cats", "Cats", "The office cat sat on the sill.")
    for tid in ("turn-a", "turn-b", "turn-c"):
        _open(wiki, "cats", tid)
    repo = tmp_path / "repo"
    repo.mkdir()
    report = evaluate_graduation_candidates(
        wiki, spoke_turn_ids=SPOKE, now=NOW, environ={"ORION_DIG_NOW_ROOT": str(repo)},
    )
    assert report.candidates[0].lint_ok is False
    assert report.candidates[0].eligible is False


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
