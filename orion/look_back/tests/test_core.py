"""The draw, the two prompts, the checked answer and its ledger (orion/look_back/core.py, draw.py)."""
from __future__ import annotations

import asyncio
import json
import re
from datetime import date, datetime, timedelta, timezone

import pytest

from orion.look_back import core, gather as g
from orion.look_back.draw import day_for, draw_day
from orion.look_back.tests.fake import NOW, Life, act
from orion.schemas.look_back_run import LOOK_BACK_RECEIPT_RE

DAY = NOW.date()
FAMS = ("concern", "curiosity", "message", "painting")


def acts(n=12, **kw):
    return [act(i, FAMS[i % 4], **kw) for i in range(1, n + 1)]


def draw(tmp_path, life, *, day=DAY, now=NOW, save=True):
    return asyncio.run(day_for(life.fetch, tmp_path, day=day, now=now, cover_until=now + timedelta(hours=9), save=save))


def answered(tmp_path, n=1, *, day=DAY, first="WORTH: PARTLY. It helped.", **kw):
    d = core.load_day(tmp_path, day)
    items = [i.model_copy(update={"first": core.FirstAnswerV1(text=first, worth=core.first_grade(first), model="m", at="t")}) for i in d.items]
    core.save_day(tmp_path, d.model_copy(update={"items": items}))
    said = {"worth": "YES", "why": "It held.", "changed": "I sleep better.", "rests": "nothing", "differently": "Nothing", **kw}
    return core.write_answer(tmp_path, day, n, **said)


def test_three_acts_a_day_the_same_ones_again_and_never_one_twice(tmp_path):
    life = Life(acts(30))
    first, new = draw(tmp_path, life)
    assert new and len(first.items) == 3 and all(i.counts for i in first.items)
    again, new = draw(tmp_path, Life([]))                     # a retry reads the file, whatever the ledger says now
    assert not new and again == first
    seen = {i.act_id for i in first.items}
    for d in range(1, 4):
        day, _ = draw(tmp_path, life, day=DAY + timedelta(days=d))
        assert not seen & {i.act_id for i in day.items}
        seen |= {i.act_id for i in day.items}


def test_a_curiosity_run_is_drawn_with_its_run_id_and_nothing_else_is(tmp_path):
    d, _ = draw(tmp_path, Life(acts(12)))
    assert {i.family == "curiosity": bool(i.run_id) for i in d.items} | {True: True} == {True: True, False: False}
    d, _ = draw(tmp_path / "c", Life([act(1, "curiosity")]))
    assert d.items[0].run_id == str(act(1, "curiosity")["object_ref"]).partition(":")[2]


def test_a_dry_draw_writes_nothing(tmp_path):
    draw(tmp_path, Life(acts()), save=False)
    assert list(tmp_path.rglob("*")) == []


def test_an_act_without_facts_is_passed_over_and_counted(tmp_path):
    d, _ = draw(tmp_path, Life(acts(12), rows={g.MESSAGE_SQL: [], g.PICTURE_SQL: []}))
    assert len(d.items) == 3 and {i.family for i in d.items} <= {"concern", "curiosity"}
    assert set(d.skipped) <= {"message_no_text", "painting_no_picture"}
    assert d.eligible == {f: 3 for f in FAMS}


def test_every_act_is_as_likely_as_any_other():
    ids = [f"a{i}" for i in range(10)]
    hits = dict.fromkeys(ids, 0)
    for n in range(4000):
        for a in core.shuffled(ids, f"s{n}")[:3]:
            hits[a] += 1
    assert all(1050 < h < 1350 for h in hits.values()), hits   # 1200 each


def test_an_act_orion_chose_is_added_once_and_stands_apart(tmp_path):
    life = Life(acts(20))
    chosen = core.choose(tmp_path, act(5, FAMS[1]), DAY)
    assert core.choose(tmp_path, act(5, FAMS[1]), DAY) == chosen   # said twice, saved once
    with pytest.raises(core.LookBackError, match="one act a day"):
        core.choose(tmp_path, act(6, FAMS[2]), DAY)
    d, _ = draw(tmp_path, life)
    assert len(d.items) == 4 and [i.act_id for i in d.items if i.chosen_by == "orion"] == [chosen.act_id]
    assert not next(i for i in d.items if i.chosen_by == "orion").counts
    assert all(i.chosen_by == "random" for i in draw(tmp_path, life, day=DAY + timedelta(days=1))[0].items)
    with pytest.raises(core.LookBackError, match="already"):
        core.choose(tmp_path, act(5, FAMS[1]), DAY + timedelta(days=1))


@pytest.mark.parametrize("kw,why", [({"goal_ref": "want:w1"}, "want"), ({"verb": "ask"}, "only something"),
                                    ({"actor": "curiosity.replica"}, "only something")])
def test_some_acts_cannot_be_chosen(tmp_path, kw, why):
    with pytest.raises(core.LookBackError, match=why):
        core.choose(tmp_path, act(1, **kw), DAY)
    assert core.load_choices(tmp_path) == []


def test_a_choice_that_cannot_be_shown_is_said_and_not_kept_waiting(tmp_path):
    core.choose(tmp_path, act(99, "message"), DAY)
    d, _ = draw(tmp_path, Life(acts(), rows={g.ACT_SQL: []}))
    assert d.choice_not_shown == {act(99)["act_id"]: "not_on_the_ledger"} and len(d.items) == 3
    assert core.waiting_choice(core.load_choices(tmp_path), core.load_days(tmp_path)) is None
    # It was never asked about, so the choice is not used up: another act the same day, or the same one again.
    core.choose(tmp_path, act(98, "message"), DAY)
    with pytest.raises(core.LookBackError, match="one act a day"):
        core.choose(tmp_path, act(99, "message"), DAY)
    core.choose(tmp_path, act(99, "message"), DAY + timedelta(days=1))
    assert core.is_waiting(act(99)["act_id"], core.load_choices(tmp_path), core.load_days(tmp_path))


def test_a_concern_is_drawn_with_the_acts_that_were_its_work(tmp_path):
    work = [{"act_id": f"act_{k}", "actor": a, "correlation_id": None, "closed_at": NOW, "outcome_note": None} for k, a in (("take", "prime"), ("ran", "durable.intention"))]
    d, _ = draw(tmp_path, Life([act(1), act(2, "painting")], rows={g.CARRIED_SQL: work}))
    assert {i.family: i.work for i in d.items} == {"concern": ["act_take", "act_ran"], "painting": []}


def test_a_day_says_which_pages_it_was_asked_on_and_an_old_day_still_loads(tmp_path, monkeypatch):
    d, _ = draw(tmp_path, Life(acts(12)))
    assert {i.page for i in d.items} == {core.PAGE_VERSION} and core.PAGE_VERSION == 2
    old = d.model_dump(mode="json")
    for i in old["items"]:                                      # as every day up to 2026-12-30 was stored
        del i["page"], i["sheet"]["searched"]
    core.day_path(tmp_path, DAY).write_text(json.dumps(old))
    assert {i.page for i in core.load_day(tmp_path, DAY).items} == {1}
    rec, _ = answered(tmp_path)
    monkeypatch.setattr(core, "is_rechecked", lambda a: a == rec.act_id)
    (again,) = draw(tmp_path, Life([]), day=DAY + timedelta(days=14))[0].items
    assert again.page == 1                                      # the old sheet is shown again as it was


def test_an_old_day_saved_again_has_no_field_that_old_code_refuses(tmp_path):
    d, _ = draw(tmp_path, Life(acts(12)))
    old = d.model_dump(mode="json")
    for i in old["items"]:
        i.pop("page"), i.pop("work", None), i["sheet"].pop("searched")
    core.day_path(tmp_path, DAY).write_text(json.dumps(old))
    answered(tmp_path)                                          # keeps a first answer: the file is written again
    again = json.loads(core.day_path(tmp_path, DAY).read_text())
    assert again["items"][0]["first"] and [set(i) for i in again["items"]] == [set(i) for i in old["items"]]
    assert all("searched" not in i["sheet"] for i in again["items"])


def test_a_day_file_that_cannot_be_read_is_a_plain_refusal_without_the_words_in_it(tmp_path):
    d, _ = draw(tmp_path, Life(acts(12)))
    path, newer = core.day_path(tmp_path, DAY), d.model_dump(mode="json")
    newer["items"][0]["later_field"] = "the lemon tree"
    for text, why in ((json.dumps(newer).encode(), "written by a newer version of this code: this one does not know the field items.0.later_field"),
                      (b"half a", "json_invalid at the start"), (b"\xff", "not_text at the start")):
        path.write_bytes(text)
        for read in (lambda: core.load_day(tmp_path, DAY), lambda: core.load_days(tmp_path)):
            with pytest.raises(core.LookBackError) as exc:
                read()
            assert f"{DAY}.json cannot be read here" in str(exc.value) and why in str(exc.value) and "lemon" not in str(exc.value)


def test_a_repeat_of_a_concern_from_before_the_work_was_stored_looks_it_up_and_keeps_its_page(tmp_path, monkeypatch):
    work = [{"act_id": "act_take", "actor": "prime", "correlation_id": None, "closed_at": NOW, "outcome_note": None}]
    concern = act(1, object_ref="prime_concern:c1", actor="prime", verb="predict")
    d, _ = draw(tmp_path, Life([concern]))
    core.save_day(tmp_path, d.model_copy(update={"items": [i.model_copy(update={"page": 1, "work": []}) for i in d.items]}))
    rec, _ = answered(tmp_path)
    monkeypatch.setattr(core, "is_rechecked", lambda a: a == rec.act_id)
    later = DAY + timedelta(days=14)
    old_one = {**concern, "opened_at": NOW - timedelta(days=30)}
    (item,) = draw(tmp_path, Life([old_one], rows={g.CARRIED_SQL: work}), day=later, save=False)[0].items
    assert (item.recheck_of, item.work, item.page, item.sheet) == (rec.answer_id, ["act_take"], 1, d.items[0].sheet)
    assert draw(tmp_path, Life([]), day=later, save=False)[0].items[0].work == []             # no longer on the ledger: asked all the same


def test_one_answered_act_in_ten_is_asked_again_after_14_days_on_the_same_sheet(tmp_path, monkeypatch):
    share = sum(core.is_rechecked(f"act_{i:08x}") for i in range(5000)) / 5000
    assert 0.08 < share < 0.12
    life = Life(acts(12))
    d, _ = draw(tmp_path, life)
    rec, _ = answered(tmp_path)
    monkeypatch.setattr(core, "is_rechecked", lambda a: a == rec.act_id)
    day13, _ = draw(tmp_path, Life([]), day=DAY + timedelta(days=13), save=False)
    assert day13.items == []
    day14, _ = draw(tmp_path, Life([]), day=DAY + timedelta(days=14))
    (item,) = day14.items
    assert item.recheck_of == rec.answer_id and not item.counts and item.sheet == d.items[0].sheet and item.run_id == d.items[0].run_id
    assert draw(tmp_path, Life([]), day=DAY + timedelta(days=15))[0].items == []      # once
    # No hint: nothing Orion is shown differs from a first asking of the same act.
    asked = item.model_copy(update={"first": core.FirstAnswerV1(text="x", model="m", at="t")})
    plain = asked.model_copy(update={"recheck_of": None})
    assert core.answer_prompt(asked) == core.answer_prompt(plain)
    again, _ = answered(tmp_path, day=DAY + timedelta(days=14))
    assert again.recheck_of == rec.answer_id and not again.counts


def test_the_first_turn_says_nothing_can_be_looked_up_and_the_second_shows_the_first_answer(tmp_path):
    d, _ = draw(tmp_path, Life(acts()))
    first = core.first_prompt(d.items[0].sheet)
    assert "nothing to look up in this turn" in first and "None of these is the expected answer" in first and "orion.dig" not in first
    with pytest.raises(core.LookBackError):
        core.answer_prompt(d.items[0])
    item = d.items[0].model_copy(update={"first": core.FirstAnswerV1(text="WORTH: NO, it went nowhere.", model="m", at="t")})
    second = core.answer_prompt(item)
    assert "it went nowhere" in second and "look-back 1" in second and "realized_nats" in second and "code covers them until you have answered" in second and "covered_while_looking_back" in second and core.KEPT_WORDS in second
    for text in (first, second):
        assert "What would you do differently" in text and "RATHER NOT SAY" in text and "CAN'T TELL" in text


def test_an_answer_is_kept_as_written_with_its_records_and_the_first_beside_it(tmp_path):
    life = Life(acts(), rows={g.LINKS_SQL: [{"act_id": "act_0000aaaa", "actor": "prime", "verb": "predict", "opened_at": NOW, "kind": "caused"}]})
    draw(tmp_path, life)
    rec, new = answered(tmp_path, rests="1", why="It  held,\nmostly.", differently="Nothing")
    assert new and rec.worth == "yes" and rec.first_worth == "partly" and rec.first_text == "WORTH: PARTLY. It helped."
    assert rec.rests_on == ["act:act_0000aaaa"] and "It" in rec.why and "mostly." in rec.why and rec.differently == "Nothing"
    m = LOOK_BACK_RECEIPT_RE.search(f"look-back {rec.n} saved {rec.answer_id}")
    assert m and m.group(2) == rec.answer_id
    line = json.loads((tmp_path / core.LEDGER_FILE).read_text())
    assert line["act_id"] == rec.act_id and "score" not in line and "grade" not in line


@pytest.mark.parametrize("kw,words", [
    ({"rests": "7"}, "7"), ({"rests": "the journal"}, "numbers"), ({"rests": ""}, "RESTS ON:"), ({"worth": "YES, PARTLY"}, "more than one"),
    ({"worth": "MAYBE"}, "one of"), ({"why": "x" * 900}, "WHY:"), ({"changed": "x" * 1600}, "CHANGED:"), ({"differently": ""}, "DIFFERENTLY:")])
def test_a_refused_answer_says_why_and_saves_nothing(tmp_path, kw, words):
    draw(tmp_path, Life(acts()))
    with pytest.raises(core.LookBackError) as exc:
        answered(tmp_path, **kw)
    assert words in str(exc.value) and "othing saved" in str(exc.value)
    assert core.load_answers(tmp_path) == ([], 0)


def test_any_question_and_all_of_them_can_be_declined_and_a_no_is_not_a_decline(tmp_path):
    draw(tmp_path, Life(acts()))
    rec, _ = answered(tmp_path, worth="rather not say", why="", changed="RATHER NOT SAY", rests="RATHER NOT SAY", differently="Rather not say")
    assert (rec.worth, rec.changed, rec.rests_on, rec.differently) == ("declined", None, None, None)
    no, _ = answered(tmp_path, 2, worth="NO")
    assert no.worth == "no" and no.rests_on == []


def test_the_same_answer_twice_is_one_line_and_another_one_replaces_it(tmp_path):
    draw(tmp_path, Life(acts()))
    rec, _ = answered(tmp_path)
    assert answered(tmp_path) == (rec, False)
    new, saved = answered(tmp_path, worth="NO")
    assert saved and new.supersedes == rec.answer_id
    back, _ = answered(tmp_path)                                  # and back again: a third line, with an id of its own
    assert core.load_answers(tmp_path) == ([back], 0) and len({rec.answer_id, new.answer_id, back.answer_id}) == 3
    assert len((tmp_path / core.LEDGER_FILE).read_text().splitlines()) == 3


def test_a_no_is_never_asked_again_after_14_days(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "is_rechecked", lambda act_id: True)
    draw(tmp_path, Life(acts()))
    answered(tmp_path, worth="RATHER NOT SAY", why="")
    due = lambda: core.due_recheck(tmp_path, DAY + timedelta(days=14))   # noqa: E731
    assert due() is None
    rec, _ = answered(tmp_path, 2)
    assert due()[0] == rec                                        # the look itself works
    day = core.load_day(tmp_path, DAY)
    core.save_day(tmp_path, day.model_copy(update={"items": [i.model_copy(update={"refused": i.n == 2}) for i in day.items]}))
    assert due() is None


def test_the_second_asking_is_compared_with_the_counted_answer_and_a_later_no_stops_it(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "is_rechecked", lambda act_id: True)
    draw(tmp_path, Life(acts()))
    rec, _ = answered(tmp_path)
    core.settle(tmp_path, DAY)                                    # the marks come back here
    answered(tmp_path, worth="NO")
    assert core.due_recheck(tmp_path, DAY + timedelta(days=14))[0] == rec
    answered(tmp_path, worth="RATHER NOT SAY", why="")
    assert core.due_recheck(tmp_path, DAY + timedelta(days=14)) is None


def test_without_a_note_the_marks_came_back_at_the_end_of_the_window(tmp_path):
    draw(tmp_path, Life(acts()))
    rec, _ = answered(tmp_path)
    late = rec.model_copy(update={"answer_id": "lb:late", "worth": "no", "written_at": "2027-03-21T03:00:00+00:00"})
    rec = rec.model_copy(update={"written_at": "2027-03-20T16:00:00+00:00"})
    (tmp_path / core.LEDGER_FILE).write_text(rec.model_dump_json() + "\n" + late.model_dump_json() + "\n")
    assert core.load_counted(tmp_path) == ([rec], 1) and core.load_answers(tmp_path)[0] == [late]


@pytest.mark.parametrize("code", [0x2028, 0x2029, 0x85, 0x0B, 0x0C])
def test_a_line_break_that_is_not_a_newline_stays_inside_the_words(tmp_path, code):
    draw(tmp_path, Life(acts()))
    rec, _ = answered(tmp_path, why=f"It held.{chr(code)}Twice.")
    assert core.load_answers(tmp_path) == ([rec], 0) and chr(code) in core.load_answers(tmp_path)[0][0].why


def test_the_second_prompt_says_what_to_do_when_a_save_is_refused_for_naming_a_command(tmp_path):
    draw(tmp_path, Life(acts()))
    answered(tmp_path)
    assert "The counts then keep the answer from before the old marks came back" in core.answer_prompt(core.load_day(tmp_path, DAY).items[0])
    assert "refused because your words name a command, say that part in plain words" in core.answer_prompt(core.load_day(tmp_path, DAY).items[0])


def test_the_second_prompt_names_every_limit_and_an_answer_at_the_limits_is_saved(tmp_path):
    d, _ = draw(tmp_path, Life(acts()))
    item = d.items[0].model_copy(update={"first": core.FirstAnswerV1(text="x", model="m", at="t")})
    prompt = core.answer_prompt(item)
    most = {k: int(re.search(rf"{k}(?: takes at most)? (\d+)", prompt).group(1)) for k in ("WHY", "CHANGED", "DIFFERENTLY")}
    assert "RESTS ON takes numbers of the records above, or: nothing, or: RATHER NOT SAY." in prompt
    full = {k.lower(): "x" * n for k, n in most.items()}
    for k in full:                                                # one more than the prompt says is refused
        with pytest.raises(core.LookBackError, match=f"at most {most[k.upper()]}"):
            answered(tmp_path, **{**full, k: full[k] + "x"})
    rec, saved = answered(tmp_path, **full)
    assert saved and (rec.why, rec.changed, rec.differently) == (full["why"], full["changed"], full["differently"])
    assert answered(tmp_path, **full, rests="RATHER NOT SAY")[0].rests_on is None and answered(tmp_path, **full, rests="nothing")[0].rests_on == []


def test_no_answer_before_the_first_one_or_without_a_day(tmp_path):
    with pytest.raises(core.LookBackError):
        core.write_answer(tmp_path, DAY, 1, worth="YES", why="x", changed="x", rests="nothing", differently="x")
    draw(tmp_path, Life(acts()))
    with pytest.raises(core.LookBackError, match="no first answer"):
        core.write_answer(tmp_path, DAY, 1, worth="YES", why="x", changed="x", rests="nothing", differently="x")


@pytest.mark.parametrize("said,grade", [
    ("WORTH: YES. It held.", "yes"), ("**WORTH:** PARTLY, because", "partly"), ("WORTH: CAN’T TELL", "cant_tell"), ("worth: no", "no"),
    ("WORTH: RATHER NOT SAY", "declined"), ("WORTH: YES, PARTLY", None), ("WORTH: YES and NO", None), ("I liked it.", None),
    ("WORTH: NOTHING came of it", None)])
def test_a_first_answer_is_read_only_when_it_names_one_grade(said, grade):
    assert core.first_grade(said) == grade


def test_a_line_that_cannot_be_read_is_counted_and_a_lost_day_stops_the_draw(tmp_path):
    draw(tmp_path, Life(acts()))
    answered(tmp_path)
    with (tmp_path / core.LEDGER_FILE).open("a") as fh:
        fh.write("{broken\n")
    answers, bad = core.load_answers(tmp_path)
    assert (len(answers), bad) == (1, 1)
    core.day_path(tmp_path, DAY).write_text("{")
    with pytest.raises(ValueError):
        asyncio.run(draw_day(Life(acts()).fetch, tmp_path, day=DAY + timedelta(days=1), now=NOW, cover_until=NOW))


def _taken(tmp_path, *, settle=False, then=None):
    draw(tmp_path, Life(acts()))
    rec, _ = answered(tmp_path)
    if settle:
        core.settle(tmp_path, DAY)
    back, new = core.take_back(tmp_path, rec.answer_id)
    assert new
    return rec, back


@pytest.mark.parametrize("settle", [False, True])
def test_an_answer_taken_back_is_no_answer_anywhere_and_stays_in_the_file(tmp_path, monkeypatch, settle):
    monkeypatch.setattr(core, "is_rechecked", lambda act_id: True)
    rec, back = _taken(tmp_path, settle=settle)
    raw = (tmp_path / core.LEDGER_FILE).read_text().splitlines()
    assert "It held." in raw[0] and "taken_back" not in raw[0] and "It held." not in raw[1] and "It helped." not in raw[1]
    assert core.load_answers(tmp_path) == ([back], 0) and (back.worth, back.supersedes) == ("declined", rec.answer_id)
    (counted,), later = core.load_counted(tmp_path)
    assert (counted.worth, counted.why, counted.taken_back, later) == ("declined", "", True, 0)
    assert core.due_recheck(tmp_path, DAY + timedelta(days=14)) is None
    assert core.take_back(tmp_path, rec.answer_id) == (back, False) == core.take_back(tmp_path, back.answer_id)
    assert len((tmp_path / core.LEDGER_FILE).read_text().splitlines()) == 2


def test_declining_all_of_it_after_a_take_back_is_an_answer_of_its_own(tmp_path):
    _rec, back = _taken(tmp_path)
    no = dict.fromkeys(("worth", "why", "changed", "rests", "differently"), core.DECLINE)
    mine, saved = answered(tmp_path, **no)                         # the same values as the line that took it back
    assert saved and mine.answer_id != back.answer_id and mine.supersedes == back.answer_id and not mine.taken_back
    assert answered(tmp_path, **no) == (mine, False)


def test_only_the_answer_that_stands_can_be_taken_back_and_a_new_one_stands_again(tmp_path):
    draw(tmp_path, Life(acts()))
    old, _ = answered(tmp_path)
    core.settle(tmp_path, DAY)
    new, _ = answered(tmp_path, worth="NO")
    with pytest.raises(core.LookBackError, match=new.answer_id):
        core.take_back(tmp_path, old.answer_id)
    with pytest.raises(core.LookBackError, match="there is no answer"):
        core.take_back(tmp_path, "lb:2020-01-01:1:x")
    core.take_back(tmp_path, new.answer_id)
    again, saved = answered(tmp_path)                              # the same day, in the same words as the first
    assert saved and core.load_answers(tmp_path)[0] == [again] and again.why == "It held."
    (counted,), later = core.load_counted(tmp_path)                # said with the marks in sight, so the counts do not take it up
    assert (counted.answer_id, counted.worth, later) == (old.answer_id, "declined", 1)
