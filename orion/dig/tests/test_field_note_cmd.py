"""`dig field-note` / `field-notes` / `history` marks (spec 2026-11-04-pr-field-notes-design.md, Patch 1)."""
from __future__ import annotations

import hashlib
import json

from pathlib import Path

import pytest

from orion.dig import __main__ as dig
from orion.dig.tests.test_body_whole import _whole_atlas
from orion.dig.tests.test_dig import run, world  # noqa: F401  (fixture)


def _pr(number=7, paths=("services/orion-cortex-exec/app/x.py", "docs/superpowers/specs/s.md"), adds=120,
        merged="2025-07-03T18:00:00Z", **kw):
    pr = {"number": number, "title": f"feat: pr {number}", "body": "## Summary\n- moved the plan step\n" + "x" * 9000,
          "state": "MERGED", "mergedAt": merged, "mergeCommit": {"oid": "f" * 40}, "labels": [],
          "files": [{"path": p, "additions": 5, "deletions": 1} for p in paths], "additions": adds, "deletions": 1,
          "changedFiles": len(paths), "headRefName": "feat/x", "commits": [{"authors": [{"email": "a@b"}]}]}
    pr.update(kw)
    return pr


@pytest.fixture
def gh(world, monkeypatch):  # noqa: F811
    prs = {7: _pr(), 8: _pr(8, paths=("docs/a.md",), adds=3), 9: _pr(9, state="OPEN", mergedAt=None)}
    monkeypatch.setattr(dig, "_gh_pr", lambda n: prs[n])
    monkeypatch.setattr(dig, "_gh_file_at", lambda sha, p: "\n".join(f"spec line {i}" for i in range(80)))
    monkeypatch.setattr(dig, "_live_atlas", _whole_atlas)
    from orion.body_atlas import field_notes as fn
    monkeypatch.setattr(fn, "NOTES_BEGAN_AT", "2025-01-01T00:00:00+00:00")  # the fixtures merge in 2025
    deny = world / "repo" / "config" / "privacy" / "personal_terms.sha256"
    deny.parent.mkdir(parents=True)
    deny.write_text(hashlib.sha256(b"zorblax").hexdigest() + "\n")
    return prs


def test_read_prints_the_body_map_docs_and_a_write_line_within_the_caps(gh, capsys):
    code, out, err = run(capsys, "field-note", "7")
    assert code == 0, err
    assert len(out.splitlines()) <= dig.MAX_LINES and len(out) <= dig.MAX_CHARS + 1
    assert "services/orion-cortex-exec/ (1 files) -> part:orion-cortex-exec in organ organ:" in out
    assert "not body: docs 1" in out
    assert "cut: docs/superpowers/specs/s.md: first 60 of 80 lines" in out
    assert 'python -P -m orion.dig field-note 7 write "[pr_text] ... [reflection] ..." because "#7' in out
    assert "x" * 300 not in out  # the body is cut in the printout, whole in the file
    full = json.loads(Path(out.strip().splitlines()[-1].split(": ", 1)[1]).read_text())
    assert len(full["pr"]["body"]) > 9000 and full["read"][0]["truncated"]
    assert not dig.field_notes_path().exists()  # read-only


def test_a_huge_pr_packet_stays_inside_the_caps_and_says_so(gh, capsys):
    gh[7] = _pr(paths=tuple(f"services/s{i}/app/f.py" for i in range(100)), adds=31000, changedFiles=130)
    code, out, _ = run(capsys, "field-note", "7")
    assert code == 0
    assert len(out.splitlines()) <= dig.MAX_LINES and len(out) <= dig.MAX_CHARS + 1
    assert "huge: say in the note what you could not read" in out
    assert "file list: first 100 of 130 files" in out and "... 88 more folders in the file" in out
    # the next step is in the tail: a long map or body never cuts it (review finding, 2026-11-04)
    assert "Start every sentence with its source label" in out and "field-note 7 write" in out
    assert out.strip().splitlines()[-1].startswith("full packet: ")


def test_a_map_of_many_long_shared_lines_still_ends_with_the_write_line(gh, capsys, monkeypatch):
    from orion.body_atlas import field_notes as fn

    pkgs = [f"pkg{i}" for i in range(12)]
    monkeypatch.setattr(fn, "orion_importers", lambda root, p: {k: [f"orion-service-{j:02d}" for j in range(8)] for k in p})
    gh[7] = _pr(paths=tuple(f"orion/{k}/m.py" for k in pkgs))
    code, out, _ = run(capsys, "field-note", "7")
    assert code == 0 and len(out) <= dig.MAX_CHARS + 1
    assert 'field-note 7 write "[pr_text]' in out


def test_write_saves_one_line_and_prints_the_receipt_then_refuses_a_second(gh, capsys):
    note = "[pr_text] The builders moved the plan step into the executor, because it was split. [reflection] I may plan faster."
    # unquoted, as separate words: the note's own "because" must not be taken as the separator
    code, out, err = run(capsys, "field-note", "7", "write", *note.split(), "because", "#7")
    assert code == 0, err
    assert out.startswith("field-note #7 saved fn:7:")
    lines = dig.field_notes_path().read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["note"] == note  # last `because` splits; stored labelled
    code, _, err = run(capsys, "field-note", "7", "write", note, "because", "#7")
    assert code == 1 and "already has a note" in err
    code, out, err = run(capsys, "field-note", "7", "rewrite", "[reflection] On a second look the plan step move is small.",
                         "because", "#7")
    assert code == 0, err
    assert "supersedes fn:7:" in out
    assert len(dig.field_notes_path().read_text().splitlines()) == 2
    code, out, _ = run(capsys, "field-note", "7")
    assert "your note (fn:7:" in out and "On a second look" in out and "rewrite" in out


@pytest.mark.parametrize("note,because,words", [
    ("no label here at all, just some words about it", "#7", "carries a label"),
    ("[pr_text] The builders moved the plan step into the executor.", "#99", "refs must be #7"),
    ("[pr_text] Zorblax moved the plan step into the executor today.", "#7", "personal term"),
])
def test_a_bad_write_is_refused_and_nothing_is_saved(gh, capsys, note, because, words):
    code, _, err = run(capsys, "field-note", "7", "write", note, "because", because)
    assert code == 1 and words in err
    assert not dig.field_notes_path().exists()


def test_tiny_docs_and_unmerged_prs_get_no_note(gh, capsys):
    code, out, _ = run(capsys, "field-note", "8")
    assert code == 0 and "code record, not a note" in out and "write:" not in out
    code, _, err = run(capsys, "field-note", "8", "write", "[pr_text] A docs fix to the dig README, nothing more.", "because", "#8")
    assert code == 1 and "code record, not a note" in err
    code, _, err = run(capsys, "field-note", "9")
    assert code == 1 and "not merged" in err


def test_write_waits_when_the_live_body_is_unread(gh, capsys, monkeypatch):
    def boom():
        raise dig.DigError("live read failed")
    monkeypatch.setattr(dig, "_live_atlas", boom)
    code, out, _ = run(capsys, "field-note", "7")
    assert code == 0 and "live body UNREAD" in out
    code, _, err = run(capsys, "field-note", "7", "write", "[pr_text] The builders moved the plan step into the executor.",
                       "because", "#7")
    assert code == 1 and "Not saved" in err and not dig.field_notes_path().exists()


def test_field_notes_and_history_marks_show_coverage(gh, capsys, monkeypatch):
    monkeypatch.setattr(dig, "_gh_merged", lambda s, e: [
        {"number": 7, "title": "feat: pr 7", "mergedAt": "2025-07-03T18:00:00Z", "body": ""},
        {"number": 10, "title": "feat: pr 10", "mergedAt": "2025-07-03T19:00:00Z", "body": ""}])
    run(capsys, "field-note", "7", "write", "[pr_text] The builders moved the plan step into the executor.", "because", "#7")
    code, out, err = run(capsys, "field-notes", "2025-07-03", "2025-07-03")
    assert code == 0, err
    assert "coverage 1/2 merged PRs have a note (50%), 0 a code record, 1 neither" in out
    assert "#7 2025-07-03 [pr_text] The builders moved" in out and "no note yet: #10" in out
    code, out, _ = run(capsys, "history", "2025-07-01", "2025-07-03")
    assert "#7 2025-07-03 feat: pr 7 (noted)" in out and "#10 2025-07-03 feat: pr 10 (no note)" in out


def test_history_marks_nothing_before_the_first_record_no_backfill(gh, capsys, monkeypatch):
    monkeypatch.setattr(dig, "_gh_merged", lambda s, e: [
        {"number": 5, "title": "old", "mergedAt": "2025-07-02T18:00:00Z", "body": ""}])
    code, out, _ = run(capsys, "history", "2025-07-01", "2025-07-03")
    assert "#5 2025-07-02 old\n" in out + "\n" and "(no note)" not in out  # empty ledger: no marks
    run(capsys, "field-note", "7", "write", "[pr_text] The builders moved the plan step into the executor.", "because", "#7")
    code, out, _ = run(capsys, "history", "2025-07-01", "2025-07-03")
    assert "#5 2025-07-02 old" in out and "(no note)" not in out  # merged before the first noted PR


def test_an_empty_denylist_refuses_the_write(gh, world, capsys):  # noqa: F811
    (world / "repo" / "config" / "privacy" / "personal_terms.sha256").write_text("# nothing\n")
    code, _, err = run(capsys, "field-note", "7", "write", "[pr_text] The builders moved the plan step into the executor.",
                       "because", "#7")
    assert code == 1 and "could not be read" in err and not dig.field_notes_path().exists()


def test_only_the_docs_the_excerpt_uses_are_fetched_and_whole_files_are_kept(gh, capsys, monkeypatch):
    seen = []
    monkeypatch.setattr(dig, "_gh_file_at", lambda sha, p: seen.append(p) or "\n".join(f"l{i}" for i in range(80)))
    gh[7] = _pr(paths=tuple(f"docs/superpowers/specs/{i}.md" for i in range(5)) + ("services/orion-cortex-exec/app/x.py",))
    code, out, _ = run(capsys, "field-note", "7")
    assert code == 0 and len(seen) == 3 and "cut: 2 more spec/report file(s) not read (cap 3)" in out
    docs = next(dig.Out("t").dir.glob("field-note-7-docs.md")).read_text()
    assert "l79" in docs and "whole file at the merge" in docs


def test_help_lists_the_commands_and_bad_numbers_are_refused(world, capsys):  # noqa: F811
    code, out, _ = run(capsys, "help")
    assert "field-note <pr> [write|rewrite" in out and "field-notes <days>" in out
    code, _, err = run(capsys, "field-note", "abc")
    assert code == 1 and "not a PR number" in err


def test_coverage_does_not_count_prs_merged_before_notes_began(gh, capsys, monkeypatch):
    # live 2026-11-06: `field-notes 3` said "coverage 45/94 ... 48 neither", but all 48 merged before the
    # no-backfill cutoff (Juniper's decision 3). Every PR merged after it had a record: 100%, not 47%.
    from orion.body_atlas import field_notes as fn
    monkeypatch.setattr(fn, "NOTES_BEGAN_AT", "2025-07-03T12:00:00+00:00")
    monkeypatch.setattr(dig, "_gh_merged", lambda s, e: [
        {"number": 5, "title": "old", "mergedAt": "2025-07-03T10:00:00Z", "body": ""},
        {"number": 6, "title": "older, noted by hand", "mergedAt": "2025-07-03T09:00:00Z", "body": ""},
        {"number": 7, "title": "feat: pr 7", "mergedAt": "2025-07-03T18:00:00Z", "body": ""},
        {"number": 10, "title": "feat: pr 10", "mergedAt": "2025-07-03T19:00:00Z", "body": ""}])
    gh[6] = _pr(6, mergedAt="2025-07-03T09:00:00Z")
    note = "[pr_text] The builders moved the plan step into the executor."
    run(capsys, "field-note", "6", "write", note, "because", "#6")
    run(capsys, "field-note", "7", "write", note, "because", "#7")
    code, out, err = run(capsys, "field-notes", "2025-07-03", "2025-07-03")
    assert code == 0, err
    assert ("coverage 2/3 merged PRs have a note (66%), 0 a code record, 1 neither; "
            "1 merged before notes began, not counted (no backfill)") in out
    assert "no note yet: #10" in out and "#5" not in out.split("no note yet:")[1]
    code, out, _ = run(capsys, "history", "2025-07-01", "2025-07-03")
    assert "#5 2025-07-03 old\n" in out + "\n" and "#10 2025-07-03 feat: pr 10 (no note)" in out


def test_an_empty_ledger_counts_only_prs_merged_after_the_cutoff(gh, capsys, monkeypatch):
    # review: with no records, coverage used to count every PR as owed (pre-cutoff ones as "neither")
    from orion.body_atlas import field_notes as fn
    monkeypatch.setattr(fn, "NOTES_BEGAN_AT", "2025-07-03T12:00:00+00:00")
    monkeypatch.setattr(dig, "_gh_merged", lambda s, e: [
        {"number": 5, "title": "old", "mergedAt": "2025-07-03T10:00:00Z", "body": ""},
        {"number": 10, "title": "feat: pr 10", "mergedAt": "2025-07-03T19:00:00Z", "body": ""}])
    code, out, err = run(capsys, "field-notes", "2025-07-03", "2025-07-03")
    assert code == 0, err
    assert "coverage 0/1 merged PRs have a note (0%), 0 a code record, 1 neither; 1 merged before notes began" in out
    code, out, _ = run(capsys, "history", "2025-07-01", "2025-07-03")
    assert "(no note)" not in out  # an empty ledger still marks nothing


def _review_brief(pr: int, turn: str, *, impact: str | None, when: str, checks: list[str] | None = None,
                  unverifiable: bool = False):
    from orion.body_atlas import review_briefs as rb
    from orion.body_atlas.field_notes import BodyMapEntryV1

    hub = BodyMapEntryV1(
        prefix="services/orion-cortex-exec/", files=1, part_id="part:orion-cortex-exec", part_live=True,
        organ_id="organ:aaaaaaaaaa", organ_name="substrate",
    )
    fence = {
        "impact": impact,
        "organs": ["organ:aaaaaaaaaa"] if impact else [],
        "unverifiable": unverifiable,
        "empty_shell_risk": False,
        "live_checks": checks or [],
    }
    return rb.validate_and_build_brief(
        pr_number=pr, thread_id="th-earlier", turn_id=turn, round_index=1,
        body_map=[hub], files=["services/orion-cortex-exec/app/x.py"], mapped_head_sha="abc",
        denylist=set(), fence=fence, written_at=when, no_questions=True,
    )


def test_field_note_packet_says_when_there_was_no_earlier_review(gh, capsys):
    pk = dig._field_note_packet(7)
    assert pk["earlier_review"]["title"] == "Your earlier review of this change"
    assert pk["earlier_review"]["briefs"] == []
    code, out, err = run(capsys, "field-note", "7")
    assert code == 0, err
    assert "Your earlier review of this change" in out
    assert "no earlier review brief for #7" in out
    assert f"ledger missing: {dig.review_briefs_path()}" in out
    assert "not a review that said nothing" in out


def test_field_note_packet_shows_the_earlier_review_and_the_write_receipt_stays(gh, capsys):
    """Acceptance check 4: the packet carries the earlier review; the save line does not change."""
    from orion.body_atlas import review_briefs as rb

    # The fixture body is 9000 characters. This test is about the review text, so the body
    # stays short and the print has room for the briefs.
    gh[7]["body"] = "## Summary\n- moved the plan step\n"
    impact = (
        "[pr_diff services/orion-cortex-exec/app/x.py] I doubted the executor would see this. "
        "[review_answer] I marked the live check unverified."
    )
    first = _review_brief(7, "turn-a", impact=impact, when="2026-12-06T01:00:00+00:00",
                          checks=["confirm the executor log after deploy"], unverifiable=True)
    later_same_turn = first.model_copy(update={
        "impact": "[review_answer] This later line for the same turn must stay unread.",
        "written_at": "2026-12-06T05:00:00+00:00",
    })
    code_record = _review_brief(7, "turn-b", impact=None, when="2026-12-06T02:00:00+00:00",
                                checks=["none of this check belongs on the first brief"])
    other = _review_brief(8, "turn-c", impact=(
        "[pr_diff services/orion-cortex-exec/app/x.py] Another pull request, not this one."
    ), when="2026-12-06T03:00:00+00:00")
    path = dig.review_briefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Newer brief first in the file, so oldest-first is the sort, not the file order.
    # The duplicate turn comes after the live line. A bad line is counted, not fatal.
    path.write_text("".join(rec.model_dump_json() + "\n" for rec in (code_record, first, later_same_turn, other))
                    + "{not json\n")

    pk = dig._field_note_packet(7)
    section = pk["earlier_review"]
    assert section["title"] == "Your earlier review of this change"
    assert [b["brief_id"] for b in section["briefs"]] == [first.brief_id, code_record.brief_id]
    assert "I doubted the executor would see this." in section["briefs"][0]["impact"]
    assert section["briefs"][0]["flags"]["unverifiable"] is True
    assert section["briefs"][0]["live_checks"] == ["confirm the executor log after deploy"]
    assert section["briefs"][1]["impact"] is None
    assert "This later line for the same turn must stay unread." not in json.dumps(section)
    assert other.brief_id not in json.dumps(section)

    code, out, err = run(capsys, "field-note", "7")
    assert code == 0, err
    assert "Your earlier review of this change" in out
    assert first.brief_id in out and "round 1" in out and "I doubted the executor would see this." in out
    assert f"ledger: {dig.review_briefs_path()}" in out
    assert "unverifiable" in out and "confirm the executor log after deploy" in out
    assert code_record.brief_id in out and "no impact line written" in out
    assert other.brief_id not in out
    assert "This later line for the same turn must stay unread." not in out
    assert "1 unreadable line(s) skipped" in out
    assert out.index(first.brief_id) < out.index(code_record.brief_id)
    full = json.loads(Path(out.strip().splitlines()[-1].split(": ", 1)[1]).read_text())
    assert full["earlier_review"]["briefs"][0]["brief_id"] == first.brief_id

    note = "[pr_text] The builders moved the plan step into the executor. [reflection] The earlier doubt is still open."
    code, out, err = run(capsys, "field-note", "7", "write", note, "because", "#7")
    assert code == 0, err
    assert out.startswith("field-note #7 saved fn:7:")
    assert "Your earlier review" not in out
    assert rb.live(rb.load(path)[0])  # the write did not touch the review ledger


def _three_signal_briefs():
    impact = (
        "[pr_diff services/orion-cortex-exec/app/x.py] "
        + ("I doubted the executor would see this change. " * 6)
        + "[review_answer] I marked it unverified."
    )
    checks = [f"confirm the executor log number {i} after deploy and read the line again" for i in range(3)]
    return [
        _review_brief(7, f"turn-{i}", impact=impact, when=f"2026-12-06T0{i}:00:00+00:00",
                      checks=checks, unverifiable=True)
        for i in range(3)
    ]


def test_three_full_briefs_print_when_the_body_is_short(gh, capsys):
    gh[7]["body"] = "## Summary\n- moved the plan step\n"
    briefs = _three_signal_briefs()
    path = dig.review_briefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(rec.model_dump_json() + "\n" for rec in briefs))
    code, out, err = run(capsys, "field-note", "7")
    assert code == 0, err
    assert len(out.splitlines()) <= dig.MAX_LINES and len(out) <= dig.MAX_CHARS + 1
    for rec in briefs:
        assert rec.brief_id in out
    assert "review section cut" not in out
    assert 'field-note 7 write "[pr_text]' in out
    assert out.index("PR text") < out.index("Your earlier review of this change")


def test_three_full_briefs_yield_when_the_body_fills_the_print(gh, capsys):
    """Many PR-text lines fill the print. The review detail yields; the map and the PR text stay.

    The fixture's 9000 x's are one line, cut to 200 characters, so they do not fill the print.
    """
    line = "- the builders wrote this line about the change and why it landed "
    gh[7]["body"] = "\n".join([line * 2] * 40)
    code, bare, err = run(capsys, "field-note", "7")
    assert code == 0, err
    briefs = _three_signal_briefs()
    path = dig.review_briefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(rec.model_dump_json() + "\n" for rec in briefs))
    code, out, err = run(capsys, "field-note", "7")
    assert code == 0, err
    assert len(out.splitlines()) <= dig.MAX_LINES and len(out) <= dig.MAX_CHARS + 1
    body = out.split("Your earlier review of this change")[0]
    bare_body = bare.split("Your earlier review of this change")[0]
    assert "services/orion-cortex-exec/" in body
    assert "PR text" in body
    assert len(body) >= len(bare_body) - 200
    assert "review section cut; the rest is in the file" in out
    assert briefs[0].brief_id not in out
    assert 'field-note 7 write "[pr_text]' in out
    full = json.loads(Path(out.strip().splitlines()[-1].split(": ", 1)[1]).read_text())
    stored = [b["brief_id"] for b in full["earlier_review"]["briefs"]]
    assert stored == [rec.brief_id for rec in briefs]


def test_a_reflection_cites_this_prs_brief_and_the_reader_sees_the_earlier_doubt(gh, capsys, monkeypatch):
    """Issue #4636: the note record keeps the brief id a reflection leans on, and a reader of the note can tell an
    earlier doubt from a settled fact."""
    monkeypatch.setattr(dig, "_prs", lambda start, end: ([{"number": 7, "mergedAt": "2025-07-03T18:00:00Z"}], []))
    gh[7]["body"] = "## Summary\n- moved the plan step\n"
    doubt = _review_brief(7, "turn-a", impact="[pr_diff services/orion-cortex-exec/app/x.py] I doubted the executor "
                          "would see this.", when="2026-12-06T01:00:00+00:00", unverifiable=True)
    other_pr = _review_brief(8, "turn-c", impact="[pr_diff services/orion-cortex-exec/app/x.py] Another PR.",
                             when="2026-12-06T03:00:00+00:00")
    path = dig.review_briefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doubt.model_dump_json() + "\n" + other_pr.model_dump_json() + "\n")

    # A brief of another PR is refused, and so is a brief on a [pr_text] sentence.
    code, _, err = run(capsys, "field-note", "7", "write",
                       f"[pr_text] The builders moved the plan step. [reflection {other_pr.brief_id}] I still doubt it.",
                       "because", "#7")
    assert code != 0 and "no live review brief of #7" in err
    code, _, err = run(capsys, "field-note", "7", "write",
                       f"[pr_text {doubt.brief_id}] The builders moved the plan step into the executor.",
                       "because", "#7")
    assert code != 0 and "backs a [reflection] only" in err

    note = "[pr_text] The builders moved the plan step into the executor. [reflection] The earlier doubt is still open."
    code, out, err = run(capsys, "field-note", "7", "write", note, "because", f"#7 {doubt.brief_id}")
    assert code == 0, err
    from orion.body_atlas import field_notes as fn

    rec = fn.live(fn.load(dig.field_notes_path())[0])[7]
    assert [(c.label, c.refs) for c in rec.claims] == [("pr_text", ["#7"]), ("reflection", [doubt.brief_id])]

    code, out, err = run(capsys, "field-notes", "2025-07-03", "2025-07-03")
    assert code == 0, err
    assert f"cites {doubt.brief_id}: an earlier doubt before the merge (unverifiable), not a settled fact" in out


def test_a_missing_ledger_exists_key_counts_as_unread():
    assert dig._briefs_unread(None) is True
    assert dig._briefs_unread({}) is True
    assert dig._briefs_unread({"ledger_exists": False}) is True
    assert dig._briefs_unread({"ledger_exists": True}) is False
