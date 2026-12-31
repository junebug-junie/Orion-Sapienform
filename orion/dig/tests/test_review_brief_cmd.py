"""`dig review-brief` / `review-briefs` (spec 2026-12-05 code-review body-change, Patch 1)."""
from __future__ import annotations

import json
from pathlib import Path

from orion.body_atlas import review_briefs as rb
from orion.body_atlas.field_notes import BodyMapEntryV1
from orion.dig import __main__ as dig
from orion.dig.tests.test_dig import run, world  # noqa: F401  (fixture)

HUB = "organ:aaaaaaaaaa"
HUB_FILE = "services/orion-hub/app/loop.py"
LEDGER_START = (
    f"recorded from {rb.REVIEWS_BEGAN_AT}; "
    "no brief before that is the ledger start, not a claim that nothing in my body changed"
)
GOOD = (
    f"[pr_diff {HUB_FILE}] The hub peels the fence before it posts the comment. "
    "[review_answer] I read that file in the diff."
)


def _hub() -> BodyMapEntryV1:
    return BodyMapEntryV1(
        prefix="services/orion-hub/", files=1, part_id="part:orion-hub", part_live=True,
        organ_id=HUB, organ_name="hub",
    )


def _make(*, pr: int, turn: str, written: str, round_index: int = 1, impact: str | None = GOOD,
          files: list[str] | None = None, unverifiable: bool = False, no_questions: bool = True,
          live_checks: list[str] | None = None) -> rb.BodyChangeReviewBriefV1:
    fence = None
    if impact is not None or unverifiable or live_checks:
        fence = {
            "impact": impact,
            "organs": [HUB] if impact else [],
            "unverifiable": unverifiable,
            "empty_shell_risk": False,
            "live_checks": live_checks or [],
        }
    return rb.validate_and_build_brief(
        pr_number=pr, thread_id=f"th-{pr}", turn_id=turn, round_index=round_index,
        body_map=[_hub()] if impact else [], files=files if files is not None else [HUB_FILE],
        mapped_head_sha="abc123def0", denylist=set(), fence=fence, no_questions=no_questions,
        written_at=written, correlation_id=f"corr-{turn}",
    )


def _save(*recs: rb.BodyChangeReviewBriefV1) -> None:
    path = dig.review_briefs_path()
    for rec in recs:
        rb.append(path, rec)


def _file(out: str) -> dict:
    path = Path(out.strip().splitlines()[-1].split(": ", 1)[1])
    return json.loads(path.read_text(encoding="utf-8"))


def test_an_empty_ledger_lists_nothing_and_does_not_create_it(world, capsys):  # noqa: F811
    code, out, err = run(capsys, "review-briefs")
    assert code == 0, err
    assert out.startswith(LEDGER_START + "\nno live review briefs\n")
    assert "full result: " in out
    assert not dig.review_briefs_path().exists()
    saved = _file(out)
    assert saved["briefs"] == [] and saved["reviews_began_at"] == rb.REVIEWS_BEGAN_AT


def test_list_is_oldest_first_and_a_pr_filter_keeps_that_pr(world, capsys):  # noqa: F811
    newer = _make(pr=12, turn="turn-new", written="2026-12-07T01:00:00+00:00", round_index=2,
                  unverifiable=True)
    older = _make(pr=12, turn="turn-old", written="2026-12-06T01:00:00+00:00", round_index=1,
                  live_checks=["health"])
    code_rec = _make(pr=8, turn="turn-code", written="2026-12-08T01:00:00+00:00", round_index=0,
                     impact=None, files=["docs/a.md"], no_questions=False)
    _save(newer, older, code_rec)  # file order is not age order
    code, out, err = run(capsys, "review-briefs")
    assert code == 0, err
    assert out.startswith(LEDGER_START + "\n3 live review briefs, oldest first\n")
    lines = [ln for ln in out.splitlines() if ln.startswith("rb:")]
    assert [ln.split()[0] for ln in lines] == [older.brief_id, newer.brief_id, code_rec.brief_id]
    assert not lines[0].endswith(" current")
    assert lines[1].endswith(" current") and lines[2].endswith(" current")
    assert f"{older.brief_id}  #12  round 1  flags: no_questions  [pr_diff]" in out
    assert "The hub peels the fence" in out
    assert f"{newer.brief_id}  #12  round 2  flags: unverifiable, no_questions  " in out
    assert f"{code_rec.brief_id}  #8  round 0  flags: no_body_impact, docs_only  no review fence" in out
    code, out, err = run(capsys, "review-briefs", "#12")
    assert code == 0, err
    assert out.startswith(LEDGER_START + "\n2 live review briefs for #12, oldest first\n")
    assert code_rec.brief_id not in out and older.brief_id in out and newer.brief_id in out
    code, out, _ = run(capsys, "review-briefs", "99")
    assert code == 0 and out.startswith(LEDGER_START + "\nno live review brief for #99\n")


def test_review_brief_shows_one_by_id_and_every_live_brief_for_a_pr(world, capsys):  # noqa: F811
    older = _make(pr=12, turn="turn-old", written="2026-12-06T01:00:00+00:00", round_index=1,
                  live_checks=["health of the hub"])
    newer = _make(pr=12, turn="turn-new", written="2026-12-07T01:00:00+00:00", round_index=2)
    _save(newer, older)
    code, out, err = run(capsys, "review-brief", older.brief_id)
    assert code == 0, err
    assert older.brief_id in out and newer.brief_id not in out
    assert "round 1" in out and "written 2026-12-06T01:00:00+00:00" in out
    assert "impact: [pr_diff] The hub peels the fence before it posts the comment." in out
    assert "[review_answer] I read that file in the diff." in out
    assert f"organs: {HUB} \"hub\" (part:orion-hub)" in out
    assert "live_checks: health of the hub" in out
    assert f"files: {HUB_FILE}" in out
    assert "claims: 2" in out and f"  [pr_diff] {HUB_FILE}" in out
    assert "correlation: corr-turn-old" in out
    assert "  current" not in out.split("full brief:")[0]
    assert out.strip().splitlines()[-1].startswith("full brief: ")
    full = _file(out)
    assert full["briefs"][0]["brief_id"] == older.brief_id
    assert "The hub peels the fence" in full["briefs"][0]["impact"]
    code, out, err = run(capsys, "review-brief", "12")
    assert code == 0, err
    assert out.startswith(LEDGER_START + "\n2 live review briefs for #12, oldest first\n")
    assert out.index(older.brief_id) < out.index(newer.brief_id)
    assert f"written {newer.written_at}  current" in out
    assert f"written {older.written_at}  current" not in out
    assert "code record" not in out


def test_a_second_append_of_the_same_turn_stays_one_live_row(world, capsys):  # noqa: F811
    rec = _make(pr=12, turn="turn-old", written="2026-12-06T01:00:00+00:00")
    _save(rec, rec)
    assert dig.review_briefs_path().read_text(encoding="utf-8").count("\n") == 1
    code, out, err = run(capsys, "review-briefs")
    assert code == 0, err
    assert out.startswith(LEDGER_START + "\n1 live review brief\n")
    assert out.count(rec.brief_id) == 1


def test_an_unreadable_line_is_skipped_and_said(world, capsys):  # noqa: F811
    rec = _make(pr=12, turn="turn-old", written="2026-12-06T01:00:00+00:00")
    _save(rec)
    path = dig.review_briefs_path()
    path.write_text("not-json\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    code, out, err = run(capsys, "review-briefs")
    assert code == 0, err
    assert f"review-briefs ledger: 1 unreadable line(s) skipped in {path}" in out
    assert rec.brief_id in out
    code, out, err = run(capsys, "review-brief", rec.brief_id)
    assert code == 0, err
    assert "1 unreadable line(s) skipped" in out and "The hub peels the fence" in out


def test_a_long_impact_is_cut_on_the_page_and_whole_in_the_file(world, capsys):  # noqa: F811
    impact = "[review_answer] " + ("peel " * 1200)
    rec = _make(pr=12, turn="turn-long", written="2026-12-06T01:00:00+00:00", impact=impact,
                no_questions=False)
    _save(rec)
    code, out, err = run(capsys, "review-briefs")
    assert code == 0, err
    assert "peel peel" in out and "..." in out
    assert len(out) <= dig.MAX_CHARS + 1
    stored = _file(out)["briefs"][0]["impact"]
    assert stored.startswith("[review_answer] peel peel") and len(stored) > dig._IMPACT_LINE
    code, out, err = run(capsys, "review-brief", rec.brief_id)
    assert code == 0, err
    assert "cut at 4000 chars" in out
    assert _file(out)["briefs"][0]["impact"] == stored


def test_help_lists_the_commands_and_bad_keys_are_refused(world, capsys):  # noqa: F811
    code, out, _ = run(capsys, "help")
    assert "review-brief <brief_id|pr>" in out and "review-briefs [<pr>]" in out
    code, _, err = run(capsys, "review-brief", "rb:12:deadbeef00")
    assert code == 1 and "no live review brief rb:12:deadbeef00" in err
    code, _, err = run(capsys, "review-brief", "nope")
    assert code == 1 and "not a PR number" in err
    code, _, err = run(capsys, "review-briefs", "nope")
    assert code == 1 and "not a PR number" in err
    code, _, err = run(capsys, "review-brief")
    assert code == 2 and "unknown or malformed" in err
    code, _, err = run(capsys, "review-briefs", "12", "extra")
    assert code == 2 and "unknown or malformed" in err


def test_a_refusal_reason_is_printed_and_an_older_brief_is_not_current(world, capsys):  # noqa: F811
    refused = _make(
        pr=12, turn="turn-refused", written="2026-12-06T01:00:00+00:00", round_index=1,
        impact="[reflection] I may notice this change later on.",
    )
    newer = _make(pr=12, turn="turn-new", written="2026-12-07T01:00:00+00:00", round_index=2)
    assert refused.impact is None and "reflection alone" in (refused.refusal_reason or "")
    _save(refused, newer)
    code, out, err = run(capsys, "review-brief", refused.brief_id)
    assert code == 0, err
    assert "reason: " in out and "reflection alone" in out
    assert "  current" not in out.split("full brief:")[0]
