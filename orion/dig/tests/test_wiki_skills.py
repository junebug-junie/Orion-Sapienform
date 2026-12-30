"""Skill pages in the scratch wiki: kept, found by words, named by version, and marked when the turn that wrote one took in outside content.

Spec: docs/superpowers/specs/2026-12-25-orion-pursuit-design.md ("Skills"). Made-up page text, temp folder, no live disk and no database.
"""
from __future__ import annotations

import pytest

from orion.dig import pursuit, wiki
from orion.dig.tests.test_wiki import run, wiki_dir, world  # noqa: F401 -- world is a fixture
from orion.harness.working_notes import outside_content_reasons

FOR, STEPS = "Making a picture smaller before sending it", "Run convert with -resize 50%, then look at the result."


@pytest.fixture
def marks(monkeypatch):
    known: dict = {}
    monkeypatch.setattr(wiki, "turn_marks", lambda turns: {t: known[t] for t in turns if t in known})
    return known


def as_turn(monkeypatch, turn):
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", turn)


def result(text):
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": text}]}}


def test_a_skill_page_is_kept_found_and_says_when_it_last_worked(world, capsys, marks):
    code, out, err = run(capsys, "wiki", "skill", "small-picture", FOR, STEPS, "--worked")
    assert code == 0, err
    assert "page:small-picture@1" in out and "last worked" in out
    assert " kind:skill\n" in (wiki_dir(world) / "small-picture.v1.md").read_text()
    run(capsys, "wiki", "write", "cats", "Cats and a picture", "The office cat sat on the sill.")

    out = run(capsys, "wiki", "find", "how", "to", "resize", "pictures")[1]
    assert "looked in 2 pages, 1 of them skill" in out
    assert out.index("small-picture") < out.index("cats"), "a skill comes first"
    assert not (wiki_dir(world) / ".opens.jsonl").exists(), "a search is not an open"

    out = run(capsys, "wiki", "small-picture")[1]
    assert STEPS in out and "last worked" in out and "--ref page:small-picture@1" in out and "MARKED" not in out


def test_a_search_that_finds_none_says_what_it_looked_in(world, capsys, marks):
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    code, out, _ = run(capsys, "wiki", "find", "soldering")
    assert code == 0 and "looked in 1 page, 1 of them skill" in out and "none shares a word with: soldering" in out
    assert run(capsys, "wiki", "find", "how", "to")[0] != 0, "small words find everything, so they find nothing"


def test_a_new_version_has_not_worked_until_orion_says_so(world, capsys, marks):
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS, "--worked")
    assert "worked" not in run(capsys, "wiki", "skill", "small-picture", FOR, STEPS + " Keep the first file.")[1]
    assert "(that was v1, not this version)" in run(capsys, "wiki", "small-picture")[1]
    assert run(capsys, "wiki", "worked", "small-picture")[0] == 0
    assert "not this version" not in run(capsys, "wiki", "small-picture")[1]


def test_an_ordinary_write_never_turns_a_skill_page_into_a_page_with_no_mark(world, capsys, marks):
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    code, _, err = run(capsys, "wiki", "write", "small-picture", "Pictures", "Something else.")
    assert code != 0 and "is a skill page" in err
    run(capsys, "wiki", "write", "cats", "Cats", "The office cat.")
    assert run(capsys, "wiki", "worked", "cats")[0] != 0


def test_a_page_from_a_marked_turn_marks_whoever_opens_it_and_its_words_are_not_listed(world, capsys, marks, monkeypatch):
    as_turn(monkeypatch, "writer")
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    assert "MARKED" not in run(capsys, "wiki", "small-picture")[1], "the turn that wrote it is judged by its own record"
    as_turn(monkeypatch, "reader")
    marks["writer"] = True
    for form in (["small-picture"], ["history", "small-picture", "1"]):
        out = run(capsys, "wiki", *form)[1]
        assert "took in outside content" in out and outside_content_reasons([result(out)]) == ["page:small-picture@1"]
        saved = open(out.strip().splitlines()[-1].removeprefix("full: ")).read()
        assert outside_content_reasons([result(saved)]) == ["page:small-picture@1"], "the saved file marks a turn too"
    for form in ([], ["find", "picture"]):
        out = run(capsys, "wiki", *form)[1]
        assert "small-picture" in out and FOR not in out and outside_content_reasons([result(out)]) == []


def test_a_page_from_a_clean_turn_carries_no_mark(world, capsys, marks, monkeypatch):
    as_turn(monkeypatch, "writer")
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    as_turn(monkeypatch, "reader")
    marks["writer"] = False
    assert "MARKED" not in run(capsys, "wiki", "small-picture")[1] and FOR in run(capsys, "wiki")[1]


def no_database(_turns):
    raise OSError("no database")


@pytest.mark.parametrize("answer,why", [
    (lambda _turns: {}, "no record says"), (no_database, "could not be read just now"),
    (lambda turns: {t: None for t in turns}, "read something that nobody could judge")])
def test_not_known_is_never_a_mark_and_the_turn_that_goes_looking_is_not_marked(world, capsys, monkeypatch, answer, why):
    """Orion's review of PR #6007: "nobody knows" and "was contaminated" were one line, and the turn that looked paid for it."""
    from orion.harness.working_notes import OutsideContent, take_shown_marks

    as_turn(monkeypatch, "writer")
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    as_turn(monkeypatch, "reader")
    monkeypatch.setattr(wiki, "turn_marks", answer)
    for form in (["small-picture"], ["history", "small-picture", "1"]):
        code, out, err = run(capsys, "wiki", *form)
        said = out + err
        assert code == 1 and why in said and "This is not a mark" in said and STEPS not in said and FOR not in said
        assert "wiki " + " ".join(form) + " --unchecked" in said
        assert outside_content_reasons([result(said)]) == []
    for form in ([], ["find", "picture"]):
        out = run(capsys, "wiki", *form)[1]
        assert "small-picture" in out and FOR not in out and why in out and "outside content" not in out
        assert ("That is not a mark" in out) == (answer is no_database)
    assert not (wiki_dir(world) / ".opens.jsonl").exists() and take_shown_marks("reader") == set()

    for form in (["small-picture"], ["history", "small-picture", "1"]):        # Orion's own choice, and it is recorded as what it is
        out = run(capsys, "wiki", *form, "--unchecked")[1]
        assert STEPS in out and why in out and "MARKED PAGE" not in out
        assert outside_content_reasons([result(out)]) == ["unchecked_page:small-picture@1"]
    seen = OutsideContent()
    seen.observe_digs("reader")
    assert seen.reasons() == ["unchecked_page:small-picture@1"]


def test_the_flag_changes_nothing_on_a_page_whose_answer_is_known(world, capsys, marks, monkeypatch):
    as_turn(monkeypatch, "writer")
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    as_turn(monkeypatch, "reader")
    for known, reasons in ((True, ["page:small-picture@1"]), (False, [])):
        marks["writer"] = known
        assert outside_content_reasons([result(run(capsys, "wiki", "small-picture", "--unchecked")[1])]) == reasons


def test_a_marks_file_a_killed_turn_left_behind_goes_away(world):
    import os
    import time

    from orion.harness import working_notes as wn

    assert wn.keep_shown_marks("MARKED PAGE small-picture@1", "killed") and wn.keep_shown_marks("MARKED PAGE small-picture@1", "running")
    old = time.time() - wn.SHOWN_MARKS_KEEP_SEC - 60
    os.utime(wn._shown_path("killed"), (old, old))
    assert wn.keep_shown_marks("MARKED PAGE small-picture@1", "reader")
    assert not wn._shown_path("killed").exists() and wn._shown_path("running").exists()


def test_the_mark_is_read_from_the_turn_record_and_only_for_plain_ids(monkeypatch):
    asked = []

    class Psql:
        def __init__(self, **_kw):
            pass

        def run_csv(self, sql, flags):
            asked.append(sql)
            return "a1,2,1,0,0\nb2,0,0,0,0\nc3,1,0,0,0\nd4,0,0,1,1\nf6,0,0,1,0\ng7,1,0,1,1\n", "", 0

    monkeypatch.setattr("orion.evals.model_replay.sandbox.ReadOnlyPsql", Psql)
    assert wiki.turn_marks({"a1", "b2", "c3", "d4", "f6", "g7", "x'; DROP"}) == {
        "a1": True, "b2": False, "c3": None, "d4": True, "f6": None, "g7": True,
    }
    assert "DROP" not in asked[0] and "r = 'dig_marks_unread'" in asked[0]     # marks that could not be read: nobody knows, so not a mark
    assert wiki.turn_marks({"x'; DROP"}) == {} and len(asked) == 1
    for answer in (("", "timed out", 3), ("a1,2\n", "", 0), ("a1|2|1\n", "", 0)):       # an empty answer would read as "no record"
        monkeypatch.setattr(Psql, "run_csv", lambda *_a, answer=answer: answer)
        with pytest.raises(wiki.MarksUnread):
            wiki.turn_marks({"a1"})


def test_a_page_is_named_by_its_version_and_looked_for_there(world, capsys, marks):
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS + " Twice.")
    assert pursuit.look_in_sandbox("page:small-picture@1") == ("page:small-picture@1", "there")
    assert pursuit.look_in_sandbox("page:small-picture") == ("page:small-picture@2", "there")
    for gone in ("page:small-picture@3", "page:no-such@1", "page:../x@1", "page:small-picture@"):
        assert pursuit.look_in_sandbox(gone)[1] == "gone", gone


def test_wiki_help_has_the_skill_forms(world, capsys, marks):
    code, out, _ = run(capsys, "wiki", "help")
    assert code == 0 and all(form in out for form in ("wiki skill <slug>", "wiki worked <slug>", "wiki find <words>"))
    # The only door to a page whose offer is recorded and can be answered (Orion, PR #6068 r3 Q4).
    assert all(form in out for form in ("wiki way <slug> --when", "--topic", "wiki way use <slug>", "wiki way skip <slug>",
                                        "wiki about <slug>", "wiki map"))
    assert run(capsys, "wiki", "write", "help", "Help", "x")[0] != 0


def test_an_old_page_without_a_kind_still_opens(world, capsys, marks):
    root = wiki_dir(world)
    root.mkdir(parents=True)
    for name in ("cats.md", "cats.v1.md"):
        (root / name).write_text("wiki:cats v1 turn:old written:2026-12-26T00:00:00Z\nCats\nThe office cat.\n")
    out = run(capsys, "wiki", "cats")[1]
    assert "The office cat." in out and "MARKED" not in out and "worked" not in out


def test_the_saved_file_of_a_page_marks_a_later_turn_even_when_its_own_turn_opened_it(world, capsys, marks, monkeypatch):
    """The turn that wrote the page is not judged yet, and the file stays. A search of the file prints one line, so the mark is on that line."""
    as_turn(monkeypatch, "writer")
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    for form in (["small-picture"], ["history", "small-picture", "1"]):
        out = run(capsys, "wiki", *form)[1]
        assert STEPS in out and "MARKED" not in out
        (line,) = [ln for ln in open(out.strip().splitlines()[-1].removeprefix("full: ")) if STEPS in ln]
        assert outside_content_reasons([result(line)]) == ["unchecked_page:small-picture@1"]
    for form in ([], ["find", "picture"]):
        out = run(capsys, "wiki", *form)[1]
        saved = open(out.strip().splitlines()[-1].removeprefix("full: ")).read()
        assert FOR in out and FOR not in saved and '"not_judged_yet"' in saved and '"clean"' not in saved


def test_a_turn_that_sees_only_the_end_of_a_marked_page_is_marked_all_the_same(world, capsys, marks, monkeypatch):
    from orion.harness.working_notes import OutsideContent

    as_turn(monkeypatch, "writer")
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    as_turn(monkeypatch, "reader")
    marks["writer"] = True
    out = run(capsys, "wiki", "small-picture")[1]
    seen = OutsideContent()
    seen.observe(result(out.splitlines()[-1]))
    assert seen.reasons() == []
    seen.observe_digs("reader")
    assert seen.reasons() == ["page:small-picture@1"]
    again = OutsideContent()
    for turn in ("reader", "writer", "../x", ""):       # taken once, by its own turn only
        again.observe_digs(turn)
    assert again.reasons() == []


def test_marks_that_cannot_be_read_count_as_a_mark(world, monkeypatch):
    from orion.harness import working_notes as wn

    path = wn._shown_path("reader")
    path.mkdir(parents=True)
    assert wn.take_shown_marks("reader") == {"dig_marks_unread"}


def test_marked_words_are_not_shown_when_the_mark_cannot_be_kept(world, capsys, marks, monkeypatch):
    from orion.harness import working_notes as wn

    as_turn(monkeypatch, "writer")
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    as_turn(monkeypatch, "reader")
    marks["writer"] = True
    wn._shown_path("reader").mkdir(parents=True)
    code, out, err = run(capsys, "wiki", "small-picture")
    assert code == 1 and STEPS not in out + err and "could not be written" in err


def test_worked_with_a_bare_name_never_credits_a_version_this_turn_did_not_open(world, capsys, marks, monkeypatch):
    as_turn(monkeypatch, "a")
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    run(capsys, "wiki", "small-picture")
    as_turn(monkeypatch, "b")
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS + " Twice.")
    as_turn(monkeypatch, "a")
    code, _, err = run(capsys, "wiki", "worked", "small-picture")
    assert code != 0 and "wiki worked small-picture@1" in err
    assert "page:small-picture@1 worked" in run(capsys, "wiki", "worked", "small-picture@1")[1]
    for wrong in ("small-picture@9", "small-picture@" + "9" * 5000):
        code, _, err = run(capsys, "wiki", "worked", wrong)
        assert code == 1 and "no version" in err
    as_turn(monkeypatch, "c")        # opened nothing
    code, _, err = run(capsys, "wiki", "worked", "small-picture")
    assert code != 0 and "did not open it" in err


def test_a_skill_step_names_a_skill_page_and_never_an_ordinary_one(world, capsys, marks):
    run(capsys, "wiki", "write", "cats", "Cats", "The office cat.")
    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    assert pursuit.look_in_sandbox("page:small-picture@01") == ("page:small-picture@1", "there")
    assert wiki.names_skill("page:small-picture@1") and not wiki.names_skill("page:cats@1") and not wiki.names_skill("page:cats@x")
    with pytest.raises(pursuit.PursuitError, match="not a skill page"):
        pursuit.pursue(["note", "used it", "--because", "x", "--kind", "skill", "--ref", "page:cats@1"], call=lambda *a: pytest.fail("sent"))


def test_a_search_still_finds_an_archived_skill_and_opening_it_brings_it_back(world, capsys, marks):
    from datetime import datetime, timedelta, timezone

    run(capsys, "wiki", "skill", "small-picture", FOR, STEPS)
    assert wiki.archive_unused(now=datetime.now(timezone.utc) + timedelta(days=60))["archived_slugs"] == ["small-picture"]
    assert "small-picture" not in run(capsys, "wiki")[1]
    out = run(capsys, "wiki", "find", "picture")[1]
    assert "looked in 1 page, 1 of them skill" in out and "ARCHIVED" in out
    assert "restored from archived" in run(capsys, "wiki", "small-picture")[1] and "small-picture" in run(capsys, "wiki")[1]


def test_ordinary_page_carries_second_hand_mark_and_handwritten_page_is_unjudged(world, capsys, monkeypatch):
    # Write an ordinary page in turn-a (marked) and open it in turn-b.
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-a")
    code, _, _ = run(capsys, "wiki", "write", "field-note", "Field note", "Some observations.")
    assert code == 0

    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-b")
    lines, data = wiki.open_page("field-note", marks=lambda _t: {"turn-a": True})
    assert lines[0].startswith("SECOND-HAND PAGE field-note@1")
    assert "MARKED PAGE" not in lines[0]
    assert data["mark"].startswith("SECOND-HAND PAGE field-note@1")

    # Direct file check (Read / cat) returns second_hand for ordinary page and first_hand for skill page.
    note_path = str(wiki.wiki_root() / "field-note.md")
    assert wiki.check_wiki_file_mark(note_path, current_turn_id="turn-b", marks=lambda _t: {"turn-a": True}) == (
        "second_hand", "page:field-note@1",
    )
    assert wiki.check_wiki_file_mark(note_path, current_turn_id="turn-b", marks=lambda _t: {"turn-a": False}) == (
        "clean", "",
    )

    # Hand-written file with no matching .v1.md version file is never judged clean.
    hand = wiki.wiki_root() / "hand-made.md"
    hand.write_text("wiki:hand-made v1 turn:turn-a written:2026-12-28T00:00:00Z\nHand\nbody\n", encoding="utf-8")
    assert wiki.check_wiki_file_mark(str(hand), current_turn_id="turn-b", marks=lambda _t: {"turn-a": False}) == (
        "second_hand", "unchecked_page:hand-made@1",
    )


def test_nested_skill_page_works_with_refs_worked_and_outside_content_marks(world, capsys, monkeypatch, marks):
    from orion.harness import working_notes

    nested = "skills/how-to-paint"
    as_turn(monkeypatch, "t-out")
    marks["t-out"] = True
    code, out, err = run(capsys, "wiki", "skill", nested, FOR, STEPS)
    assert code == 0, err
    assert pursuit.look_in_sandbox(f"page:{nested}@1") == (f"page:{nested}@1", "there")
    assert wiki.names_skill(f"page:{nested}@1")

    as_turn(monkeypatch, "t-reader")
    code, out, err = run(capsys, "wiki", nested)
    assert code == 0, err
    assert f"MARKED PAGE {nested}@1" in out
    assert f"page:{nested}@1" in working_notes._marked_words(out)
    assert working_notes._SHOWN_MARK.fullmatch(f"page:{nested}@1")

    # Unchecked nested skill page mark is also caught by working_notes.
    unchecked_line = f"UNCHECKED PAGE {nested}@2: unknown."
    assert f"unchecked_page:{nested}@2" in working_notes._marked_words(unchecked_line)
    assert working_notes._SHOWN_MARK.fullmatch(f"unchecked_page:{nested}@2")

    # Drift guard: working_notes imports SLUG_PATTERN directly from orion.dig.wiki.
    assert working_notes._WIKI_SLUG == wiki.SLUG_PATTERN

    # Traversal and reserved folders are rejected by names_skill and _versions.
    assert not wiki.names_skill("page:../skills/how-to-paint@1")
    assert not wiki.names_skill("page:pending/how-to-paint@1")
    assert wiki._versions(world / "home" / "wiki", "../skills/how-to-paint") == []
    assert wiki._versions(world / "home" / "wiki", "pending/how-to-paint") == []

    code, out, err = run(capsys, "wiki", "worked", nested)
    assert code == 0 and f"page:{nested}@1 worked" in out

    # Moving a skill page preserves its worked verdict AND old pursuit refs still resolve through .moves.jsonl!
    moved = "art/how-to-paint"
    assert run(capsys, "wiki", "move", nested, moved)[0] == 0
    assert "last worked" in run(capsys, "wiki", moved)[1]
    assert pursuit.look_in_sandbox(f"page:{nested}@1") == (f"page:{moved}@1", "there")
    assert wiki.names_skill(f"page:{nested}@1")
