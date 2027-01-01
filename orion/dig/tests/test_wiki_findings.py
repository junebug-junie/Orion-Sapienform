"""`wiki finding`: what Orion found out about how they work, kept with where it came from.

Spec: docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md ("Scratch wiki extension"). Made-up text, temp folder,
no live disk, no database and no Hub.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from orion.dig import emergence, wiki
from orion.dig.tests.test_wiki import SECRET, run, wiki_dir, world  # noqa: F401 -- world is a fixture
from orion.dig.tests.test_wiki_skills import as_turn, marks, result  # noqa: F401 -- marks is a fixture
from orion.harness.working_notes import outside_content_reasons
from orion.pursuit.trail import trail_text
from orion.schemas.orion_pursuit import OrionPursuitStepV1, OrionPursuitV1

HAPPENED, FOUND = "The same question came up in two places", "The first answer was never stored, so the second turn asked again."
UNLOCK, PURSUIT = "eun_0123456789ab", "pursuit_0123456789ab"


@pytest.fixture(autouse=True)
def looked_up(monkeypatch):
    """What Hub and the database would say. Nothing here reaches either."""
    said = {"hub": {"unlock": {"unlock_id": UNLOCK, "status": "open", "seed_ref": "turn:seed-1"}}, "pursuit": True, "asked": []}

    def call(method, url, body, timeout):
        said["asked"].append((method, url))
        if isinstance(said["hub"], Exception):
            raise said["hub"]
        return said["hub"]

    monkeypatch.setattr(emergence, "_default_call", call)
    monkeypatch.setattr(wiki, "_pursuit_on_record", lambda pid: said["pursuit"])
    return said


def test_a_finding_is_kept_with_what_it_came_from(world, capsys, marks, looked_up):
    code, out, err = run(capsys, "wiki", "finding", "asks/twice", HAPPENED, FOUND, "--from", f"unlock:{UNLOCK}")
    assert code == 0, err
    assert f"from unlock:{UNLOCK}, looked up just now, opened around turn:seed-1" in out and "--ref page:asks/twice@1" in out
    assert looked_up["asked"][0][1].endswith(f"/api/orion/emergence/unlocks/{UNLOCK}?turn_id=turn-wiki-1")
    first = (wiki_dir(world) / "asks" / "twice.v1.md").read_text().splitlines()
    assert first[0].endswith(f" kind:finding from:unlock:{UNLOCK}") and first[1:] == [HAPPENED, FOUND]
    out = run(capsys, "wiki", "find", "question")[1]
    assert "asks/twice" in out and f"finding, from unlock:{UNLOCK}" in out
    assert FOUND in run(capsys, "wiki", "asks/twice")[1]


def test_a_finding_says_which_pursuit_its_unlock_was_asked_for(world, capsys, marks, looked_up):
    looked_up["hub"]["unlock"]["pursuit_id"] = PURSUIT
    out = run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND, "--from", f"unlock:{UNLOCK}")[1]
    assert f"looked up just now, opened around turn:seed-1, for {PURSUIT}" in out


def test_a_finding_without_from_says_that_nothing_is_named(world, capsys, marks, looked_up):
    assert "from: nothing named" in run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND)[1]
    assert (wiki_dir(world) / "twice.md").read_text().splitlines()[0].endswith(" kind:finding")
    assert looked_up["asked"] == []


def test_a_new_version_keeps_the_old_one_and_its_origin_after_the_unlock_has_closed(world, capsys, marks, looked_up):
    run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND, "--from", f"emergence_unlock:{UNLOCK}")
    looked_up["hub"] = emergence.EmergenceDoorError("Hub refused (410): unlock_expired", status=410, detail="unlock_expired")
    code, out, err = run(capsys, "wiki", "finding", "twice", HAPPENED, "It was stored, under another name.")
    assert code == 0, err
    assert "kept from the version before" in out and FOUND in (wiki_dir(world) / "twice.v1.md").read_text()
    assert f"v2 " in out and f"from:unlock:{UNLOCK}" in (wiki_dir(world) / "twice.v2.md").read_text()
    assert "from: nothing named" in run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND, "--from", "none")[1]


@pytest.mark.parametrize("hub, why", [
    (emergence.EmergenceDoorError("Hub refused (404): unlock_not_found", status=404, detail="unlock_not_found"), "no unlock"),
    (emergence.EmergenceDoorError("Hub refused (410): unlock_revoked", status=410, detail="unlock_revoked"), "cannot be read any more (unlock_revoked)"),
    (emergence.EmergenceDoorError("Hub refused (404): Not Found", status=404, detail="Not Found"), "could not check"),
    (emergence.EmergenceDoorError("Hub refused (403): live_turn_required", status=403, detail="live_turn_required"), "could not check"),
    (emergence.EmergenceDoorError("Hub could not be reached: refused"), "could not check"),
    ({"unlock": {"unlock_id": "eun_ffffffffffff", "status": "open"}}, "could not check"),
    ([], "could not check"),
])
def test_an_unlock_that_is_not_known_to_be_readable_writes_nothing(world, capsys, looked_up, hub, why):
    looked_up["hub"] = hub
    code, out, err = run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND, "--from", f"unlock:{UNLOCK}")
    assert code != 0 and why in err and "Nothing was written" in err
    assert not (wiki_dir(world) / "twice.md").exists()


@pytest.mark.parametrize("there, why", [(False, "no pursuit"), (None, "could not check")])
def test_a_pursuit_that_is_not_known_to_be_there_writes_nothing(world, capsys, looked_up, there, why):
    looked_up["pursuit"] = there
    code, _out, err = run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND, "--from", f"pursuit:{PURSUIT}")
    assert code != 0 and why in err and not (wiki_dir(world) / "twice.md").exists()
    looked_up["pursuit"] = True
    assert run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND, "--from", f"pursuit:{PURSUIT}")[0] == 0


@pytest.mark.parametrize("answer, said", [((f"{PURSUIT}\n", "", 0), True), (("\n", "", 0), False), (("", "down", 2), None), (("odd", "", 0), None)])
def test_a_pursuit_is_looked_up_by_its_row_and_an_error_is_no_answer(monkeypatch, answer, said):
    from orion.evals.model_replay import sandbox

    monkeypatch.undo()
    monkeypatch.setattr(sandbox.ReadOnlyPsql, "run_csv", lambda self, sql, flags: answer)
    assert wiki._pursuit_on_record(PURSUIT) is said


@pytest.mark.parametrize("ref", ["unlock:eun_1", "want:want_1", PURSUIT, "unlock:eun_0123456789ab;x"])
def test_a_from_of_another_shape_is_refused(world, capsys, looked_up, ref):
    assert run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND, "--from", ref)[0] != 0
    assert looked_up["asked"] == [] and not (wiki_dir(world) / "twice.md").exists()


@pytest.mark.parametrize("args", [[], ["twice"], ["twice", HAPPENED], ["twice", HAPPENED, FOUND, "--from"], ["--from", "none"]])
def test_a_half_written_command_prints_the_forms(world, capsys, args):
    code, _out, err = run(capsys, "wiki", "finding", *args)
    assert code != 0 and "wiki finding <slug>" in err


def test_the_rules_of_every_other_page_hold_for_a_finding(world, capsys, marks, monkeypatch):
    assert "wiki command" in run(capsys, "wiki", "write", "finding", "A", "B")[2]
    assert "personal-terms" in run(capsys, "wiki", "finding", "twice", HAPPENED, f"It was {SECRET}.")[2]
    run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND)
    for form in ("write", "skill"):
        assert "is a finding page" in run(capsys, "wiki", form, "twice", "A", "B")[2]
    run(capsys, "wiki", "skill", "small-picture", "Making a picture smaller", "Resize it.")
    assert "is a skill page" in run(capsys, "wiki", "finding", "small-picture", HAPPENED, FOUND)[2]
    assert run(capsys, "wiki", "worked", "twice")[0] != 0
    monkeypatch.delenv("ORION_TURN_CORRELATION_ID")
    assert "turn" in run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND)[2]


def test_a_finding_from_a_marked_turn_marks_its_reader_and_its_words_are_not_listed(world, capsys, marks, monkeypatch):
    as_turn(monkeypatch, "writer")
    run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND)
    as_turn(monkeypatch, "reader")
    code, out, err = run(capsys, "wiki", "twice")
    assert code != 0 and FOUND not in out + err, "nobody has judged the writer's turn yet"
    marks["writer"] = True
    assert outside_content_reasons([result(run(capsys, "wiki", "twice")[1])]) == ["page:twice@1"]
    assert HAPPENED not in run(capsys, "wiki")[1] and HAPPENED not in run(capsys, "wiki", "find", "question")[1]
    assert HAPPENED not in run(capsys, "wiki", "map", "twice")[1], "a view that leaves no mark shows none of its words"
    assert wiki.check_wiki_file_mark(str(wiki_dir(world) / "twice.md")) == ("first_hand", "page:twice@1")
    marks["writer"] = False
    assert HAPPENED in run(capsys, "wiki")[1] and HAPPENED in run(capsys, "wiki", "map", "twice")[1]


def test_a_step_that_names_a_finding_shows_it_on_the_trail():
    """A trail names a skill page through the refs of a step. A finding takes the same road, so trail.py has no case of its own for it."""
    at = datetime(2026, 12, 30, tzinfo=timezone.utc)
    pursuit = OrionPursuitV1.model_construct(
        pursuit_id=PURSUIT, words="w", about="question", about_ref=None, why="y", state="paused", turn_no=1, active_turn_id=None, want_id=None,
        opened_turn_id="turn-1", broke_my_rule=False, left_refs=[], ended_at=None, stopped_by=None, stopped_why=None)
    step = OrionPursuitStepV1.model_construct(
        step_id="s1", pursuit_id=PURSUIT, turn_no=1, kind="note", words="kept it", because="to have it", refs=["page:asks/twice@1"], act_id=None,
        closes_step_id=None, closed_as=None, at=at)
    assert "(on record: page:asks/twice@1)" in trail_text(pursuit, [], [step])


BY_HAND = "wiki:twice v1 turn:t-hand written:2026-12-29T00:00:00Z kind:finding from:pursuit:pursuit_ffffffffffff\nLoose title\nLoose words\n"


@pytest.mark.parametrize("words", [("finding", "twice", HAPPENED, FOUND), ("write", "twice", "Title", "Body."), ("skill", "twice", "For what", "How.")])
@pytest.mark.parametrize("text", ["# Notes\nLoose words\n", BY_HAND, BY_HAND.replace(" kind:finding from:pursuit:pursuit_ffffffffffff", "")])
def test_no_write_replaces_words_that_no_saved_version_has(world, capsys, marks, looked_up, text, words):
    wiki_dir(world).mkdir(parents=True, exist_ok=True)
    page = wiki_dir(world) / "twice.md"
    page.write_text(text)
    code, _out, err = run(capsys, "wiki", *words)
    assert code != 0 and ("no saved version" in err or "is a finding page" in err)
    assert page.read_text() == text and not (wiki_dir(world) / "twice.v1.md").exists()
    code, out, err = run(capsys, "wiki", "move", "twice", "kept-aside")       # the way out that the refusal names
    assert code == 0 and "in no saved version" in out, err
    assert run(capsys, "wiki", *words)[0] == 0
    assert (wiki_dir(world) / "kept-aside.md").read_text() == text


def test_a_moved_page_says_its_name_now_keeps_its_first_line_and_takes_a_new_version(world, capsys, marks):
    run(capsys, "wiki", "write", "first-name", "Title", "Early words.")
    before = (wiki_dir(world) / "first-name.v1.md").read_bytes()
    out = run(capsys, "wiki", "move", "first-name", "notes/second-name")[1]
    assert "1 version(s) kept" in out and "no saved version" not in out
    assert (wiki_dir(world) / "notes" / "second-name.v1.md").read_bytes() == before
    assert "name now: notes/second-name. Its first line keeps the name it was written under, first-name" in run(capsys, "wiki", "notes/second-name")[1]
    code, _out, err = run(capsys, "wiki", "write", "notes/second-name", "Title", "Later words.")
    assert code == 0, err
    assert "name now:" not in run(capsys, "wiki", "notes/second-name")[1]


@pytest.mark.parametrize("moved_first", [False, True])
def test_a_page_moved_by_hand_without_its_versions_is_not_called_unsaved(world, capsys, marks, moved_first):
    run(capsys, "wiki", "write", "first-name", "Title", "Early words.")
    left = "first-name"
    if moved_first:
        run(capsys, "wiki", "move", "first-name", "between")
        left = "between"
    (wiki_dir(world) / f"{left}.md").rename(wiki_dir(world) / "second-name.md")
    assert "no saved version" not in run(capsys, "wiki", "move", "second-name", "third-name")[1]
    (wiki_dir(world) / "third-name.md").rename(wiki_dir(world) / "second-name.md")
    code, _out, err = run(capsys, "wiki", "write", "second-name", "Title", "Later words.")
    assert code == 0, err
    assert "Early words." in (wiki_dir(world) / f"{left}.v1.md").read_text()


def test_a_move_says_when_words_edited_by_hand_are_in_none_of_the_versions_it_brings(world, capsys, marks):
    run(capsys, "wiki", "write", "first-name", "Title", "Early words.")
    page = wiki_dir(world) / "first-name.md"
    page.write_text(page.read_text() + "Added by hand.\n")
    out = run(capsys, "wiki", "move", "first-name", "second-name")[1]
    assert "1 version(s) kept" in out and "in no saved version" in out


def test_an_ordinary_page_can_become_a_finding_and_its_old_words_stay_in_a_version(world, capsys, marks):
    run(capsys, "wiki", "write", "twice", "First note", "Early words.")
    code, _out, err = run(capsys, "wiki", "finding", "twice", HAPPENED, FOUND)
    assert code == 0, err
    assert "Early words." in (wiki_dir(world) / "twice.v1.md").read_text()


def test_a_list_and_a_search_show_no_title_of_a_file_that_names_a_clean_turn_and_has_no_saved_version(world, capsys, marks):
    """Opening it says that nobody knows who wrote it. A list says the same, and leaves no mark, so it shows no words."""
    marks["t-hand"] = False
    wiki_dir(world).mkdir(parents=True, exist_ok=True)
    (wiki_dir(world) / "twice.md").write_text(BY_HAND)
    assert "is not shown" in run(capsys, "wiki", "twice")[2]
    for form in ([], ["find", "loose"]):
        out = run(capsys, "wiki", *form)[1]
        assert "twice" in out and "Loose title" not in out


def test_the_map_names_no_made_up_link_of_a_page_whose_turn_is_not_known_to_be_clean(world, capsys, marks, monkeypatch):
    as_turn(monkeypatch, "writer")
    run(capsys, "wiki", "write", "clocks", "Clocks", "They run late.")
    run(capsys, "wiki", "finding", "twice", HAPPENED, "See [[clocks]] and [[do-this-next]].")
    as_turn(monkeypatch, "reader")
    marks["writer"] = True
    out = run(capsys, "wiki", "map", "twice")[1]
    assert "clocks" in out and "do-this-next" not in out
    marks["writer"] = False
    assert "do-this-next" in run(capsys, "wiki", "map", "twice")[1]
