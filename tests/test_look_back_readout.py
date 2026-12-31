"""scripts/report_look_back.py: counts only, "not enough yet" below 60, never a verdict and never Orion's words."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

from orion.look_back import core, gather

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "report_look_back.py"
FAMS = ("concern", "curiosity", "message", "painting")


def answer(n, worth, *, first=None, chosen_by="random", recheck_of=None, **more):
    day = (date(2027, 1, 1) + timedelta(days=n)).isoformat()          # one answer a day: a second line for a number replaces the first
    return core.LookedBackV1(answer_id=f"lb:{day}:1:{n:010x}", day=day, n=1, act_id=f"act_{n}", act_name="SECRET WORDS",
                             family=FAMS[n % 4], act_at="t", chosen_by=chosen_by, recheck_of=recheck_of, worth=worth, why="SECRET WORDS",
                             changed="SECRET WORDS", rests_on=[], differently=None, first_worth=first, first_text="SECRET WORDS",
                             first_model="m", written_at="t", **more)


def run(tmp_path, answers):
    (tmp_path / core.LEDGER_FILE).write_text("".join(a.model_dump_json() + "\n" for a in answers))
    got = subprocess.run([sys.executable, str(SCRIPT), "--self-dir", str(tmp_path)], capture_output=True, text=True)
    assert got.returncode == 0, got.stderr
    assert "SECRET" not in got.stdout
    return got.stdout


def test_below_sixty_it_says_not_enough_yet_and_leaves_out_what_does_not_count(tmp_path):
    base = [answer(i, "partly", first="yes" if i else None) for i in range(8)] + [answer(8, "yes", first="yes"), answer(9, "declined")]
    extra = [answer(20, "no", chosen_by="orion"), answer(21, "partly", recheck_of=base[0].answer_id, read_earlier="no"),
             answer(22, "no", recheck_of=base[1].answer_id, read_earlier="no")]
    out = run(tmp_path, base + extra)
    assert "with a grade: 9 of 60" in out and "partly 8, no 0" in out and "partly, 89%" in out and "declined, counted apart: 1" in out
    assert "could be looked up: 7 of 8" in out and "(1 first answers named no single grade)" in out
    assert "asked again after 14 days: 2 pairs of 10, different grade 1. not enough pairs yet" in out and "chosen by Orion, not counted: 1" in out
    assert out.strip().endswith("not enough yet")


def test_sixty_random_answers_are_enough_to_read_and_still_no_verdict(tmp_path):
    out = run(tmp_path, [answer(i, "yes" if i % 2 else "no", first="yes") for i in range(60)])
    assert "with a grade: 60 of 60" in out and "not enough yet" not in out and "not a verdict" in out and "STOP" not in out


def test_declines_never_fill_the_sixty(tmp_path):
    out = run(tmp_path, [answer(i, "yes" if i % 2 else "no") for i in range(59)] + [answer(i, "declined") for i in range(59, 90)])
    assert "with a grade: 59 of 60" in out and "counted apart: 31" in out and out.strip().endswith("not enough yet")


def test_eighty_percent_itself_stops_and_just_under_does_not(tmp_path):
    grades = ["partly"] * 48 + ["yes"] * 12
    out = run(tmp_path, [answer(i, g) for i, g in enumerate(grades)])
    assert "STOP: 80% or more" in out and "LOOK_BACK_ENABLED=false" in out and "run the undo" in out and core.stopped(tmp_path)
    grades[0] = "cant_tell"
    assert "STOP" not in run(tmp_path, [answer(i, g) for i, g in enumerate(grades)]) and not core.stopped(tmp_path)


def test_ten_pairs_and_more_than_thirty_percent_changed_is_unsteady_and_never_an_error(tmp_path):
    def pairs(n, changed):
        base = [answer(i, "partly") for i in range(n)]
        return base + [answer(100 + i, "yes" if i < changed else "partly", recheck_of=b.answer_id, read_earlier="no").model_copy(update={"act_id": b.act_id})
                       for i, b in enumerate(base)]
    assert "9 pairs of 10, different grade 9. not enough pairs yet" in run(tmp_path, pairs(9, 9))
    assert "different grade 3. 30% or fewer changed" in run(tmp_path, pairs(10, 3))
    out = run(tmp_path, pairs(10, 4))
    assert "too unsteady for anything to choose by. Not an error" in out and "  act_0: partly on 2027-01-01, yes on 2027-04-11" in out


def test_a_pair_that_was_led_is_set_aside_and_an_unknown_one_never_counts_as_steady(tmp_path):
    base = [answer(i, "partly") for i in range(12)]
    seen = ["no"] * 9 + ["yes", "cannot_tell", None]
    out = run(tmp_path, base + [answer(100 + i, "partly" if i != 10 else "no", recheck_of=b.answer_id, read_earlier=s).model_copy(update={"act_id": b.act_id})
                                for i, (b, s) in enumerate(zip(base, seen))])
    assert "after 14 days: 9 pairs of 10, different grade 0. not enough pairs yet" in out
    assert "set aside, the first answer was read before the second one was saved: 1" in out
    assert "counted apart, not known whether the first answer was read: 2, different grade 1" in out
    lines = [x for x in out.splitlines() if x.startswith("  act_")]
    assert len(lines) == 12 and lines[9].endswith("2027-04-20, set aside") and lines[10].endswith(", counted apart") and lines[0].endswith("2027-04-11")


def test_drawn_graded_declined_and_lost_are_told_apart_by_family(tmp_path):
    from scripts import report_look_back as r

    sheet = core.SheetV1(kind="k", when="w", meant="m", came="c")
    said = answer(0, "yes").model_copy(update={"written_at": "2027-01-01T18:00:00+00:00"})
    late = said.model_copy(update={"answer_id": "lb:late", "n": 4, "written_at": "2027-01-02T09:00:00+00:00"})          # after its day: lost
    no = said.model_copy(update={"answer_id": "lb:no", "n": 3, "worth": "declined"})

    def day(on, items):
        core.save_day(tmp_path, core.LookBackDayV1(day=on, seed="s", drawn_at="t", cover_until=f"{on[:-2]}{int(on[-2:]) + 1:02d}T03:00:00+00:00", items=[
            core.DayItemV1(n=n, act_id=f"act_{on}{n}", family=f, act_at="t", chosen_by=by, page=2, sheet=sheet, **kw) for n, f, by, kw in items]))
    day(said.day, [(1, "concern", "random", {}), (2, "concern", "random", {}), (3, "message", "random", {}), (4, "message", "random", {}), (5, "painting", "orion", {})])
    day("2027-01-02", [(1, "concern", "random", {"refused": True}), (2, "curiosity", "random", {})])
    (tmp_path / core.LEDGER_FILE).write_text("".join(a.model_dump_json() + "\n" for a in (said, late, no)))
    out = "\n".join(r.report(tmp_path, r.datetime(2027, 1, 2, 20, tzinfo=r.timezone.utc)))
    assert "with a grade: 1 of 60. The 60 and the 80% rest only on these" in out
    assert "drawn on 2 days: 6; lost to a failed or late turn, and not asked again: 2; still open today: 1" in out
    for line in ("  concern: drawn 3, graded 1, declined 1, lost 1", "  message: drawn 2, graded 0, declined 1, lost 1",
                 "  curiosity: drawn 1, graded 0, declined 0, lost 0, still open 1"):
        assert line in out.splitlines()
    assert "painting: drawn" not in out                      # Orion's own choice is not a draw


def test_answers_given_on_the_old_pages_are_told_from_the_ones_on_the_pages_of_now(tmp_path):
    sheet = core.SheetV1(kind="k", when="w", meant="m", came="c")
    said = [answer(0, "yes"), answer(1, "partly"), answer(2, "no")]
    for a, page in zip(said, ({}, {"page": 1}, {"page": core.PAGE_VERSION})):
        core.save_day(tmp_path, core.LookBackDayV1(day=a.day, seed="s", drawn_at="t", cover_until="2028-01-01T00:00:00+00:00", items=[
            core.DayItemV1(n=1, act_id=a.act_id, family=a.family, act_at="t", chosen_by="random", sheet=sheet, **page)]))
    (tmp_path / core.LEDGER_FILE).write_text("".join(a.model_copy(update={"written_at": "2027-01-01T18:00:00+00:00"}).model_dump_json() + "\n" for a in said))
    out = subprocess.run([sys.executable, str(SCRIPT), "--self-dir", str(tmp_path)], capture_output=True, text=True).stdout
    assert "although records existed: 2 (yes 1, partly 1). Kept, and in no count here" in out and "with a grade: 1 of 60" in out and "no 1" in out
    assert "drawn on 1 days: 1;" in out and "most common: no, 100%" in out


def test_a_stored_day_with_no_page_key_stays_out_of_the_sixty_and_of_the_stop_rule(tmp_path):
    """The five answers of 2026-12-29 and 2026-12-30, in the shape their files really have. Written by hand here, so that no later change to how
    a day is saved can hide it."""
    said = [answer(i, "yes").model_copy(update={"written_at": "2027-01-01T18:00:00+00:00"}) for i in range(core.ENOUGH)]
    (tmp_path / core.DAY_DIR).mkdir()
    for a in said:
        (tmp_path / core.DAY_DIR / f"{a.day}.json").write_text(json.dumps({
            "schema_version": "look_back_day.v1", "day": a.day, "seed": "s", "drawn_at": "t", "cover_until": "2028-01-01T00:00:00+00:00",
            "eligible": {}, "skipped": {}, "choice_not_shown": {}, "items": [{
                "n": 1, "act_id": a.act_id, "family": a.family, "act_at": "t", "chosen_by": "random", "recheck_of": None, "run_id": None,
                "first": None, "refused": False, "sheet": {"kind": "k", "when": "w", "meant": "m", "came": "c", "after": []}}]}))
    out = run(tmp_path, said)
    assert "with a grade: 0 of 60" in out and "although records existed: 60 (yes 60)" in out and not core.stopped(tmp_path)


def test_refused_saves_are_told_in_numbers_and_an_answer_without_that_field_is_not_known(tmp_path):
    said = [answer(0, "yes", refused_saves=0), answer(1, "no", refused_saves=2), answer(2, "no")]
    assert "refused_saves" not in said[2].model_dump_json()          # an old line, saved again, is the same line
    assert "saves refused before the answer went through: 2, on 1 of 2 answers; not known for 1" in run(tmp_path, said)


def test_a_rollback_can_take_the_field_out_and_leaves_every_other_byte(tmp_path):
    script = ROOT / "scripts" / "strip_refused_saves.py"
    said = [answer(0, "yes", refused_saves=2), answer(1, "no")]
    said[0] = said[0].model_copy(update={"why": "SECRET é" + chr(0x2028) + ' ,"refused_saves":7} "'})
    path = tmp_path / core.LEDGER_FILE
    path.write_text("".join(a.model_dump_json() + "\n" for a in said), encoding="utf-8")
    was = path.read_bytes()

    def go(*more):
        got = subprocess.run([sys.executable, str(script), "--self-dir", str(tmp_path), *more], capture_output=True, text=True)
        assert got.returncode == 0 and "SECRET" not in got.stdout + got.stderr, got.stderr
        return got.stdout
    assert go().startswith("1 line(s)") and path.read_bytes() == was
    assert "out of 1 line(s)" in go("--apply")
    assert path.read_text(encoding="utf-8") == "".join(a.model_copy(update={"refused_saves": None}).model_dump_json() + "\n" for a in said)
    assert [p.read_bytes() for p in tmp_path.glob("*.before-strip-*")] == [was] and go("--apply").startswith("0 line(s)")


def _drawn(tmp_path, said, **item):
    for a in said:
        core.save_day(tmp_path, core.LookBackDayV1(day=a.day, seed="s", drawn_at="t", cover_until="2028-01-01T00:00:00+00:00", items=[
            core.DayItemV1(n=1, act_id=a.act_id, family=a.family, act_at="t", chosen_by="random", **{"page": 2, **item.get(a.act_id, {})},
                           sheet=core.SheetV1(kind="k", when="w", meant="m", came="c", after=[
                               core.AfterRecordV1(n=1, ref="r", at="t", text=item.get("text", {}).get(a.act_id, "Your journal."))]))]))


def test_answers_on_the_first_pages_never_help_to_stop_the_question(tmp_path):
    said = [answer(i, "partly", ).model_copy(update={"written_at": "2027-01-01T18:00:00+00:00"}) for i in range(60)]
    _drawn(tmp_path, said, act_0={"page": 1})
    out = run(tmp_path, said)
    assert "with a grade: 59 of 60" in out and "STOP" not in out and not core.stopped(tmp_path)
    _drawn(tmp_path, said)
    assert "STOP: 80%" in run(tmp_path, said) and core.stopped(tmp_path)


def test_the_answers_on_what_prime_took_on_are_split_by_how_the_page_says_the_work_ended(tmp_path):
    said = [answer(i, g).model_copy(update={"written_at": "2027-01-01T18:00:00+00:00"}) for i, g in ((0, "yes"), (4, "no"), (8, "partly"), (1, "no"))]
    _drawn(tmp_path, said, text={"act_0": f"Pull request 7 {gather.MERGED}", "act_4": f"The run {gather.BROKE_OFF}", "act_1": f"x {gather.MERGED}"})
    out = run(tmp_path, said)
    for line in ("shows a merged pull request: yes 1", "shows a run that ended before it finished: no 1", "shows neither: partly 1"):
        assert f"  taken on, and the page {line}\n" in out


def test_the_grades_are_split_by_what_the_second_turn_shows(tmp_path):
    known = [answer(0, "yes", lookups=0, touched_marks="no"), answer(1, "partly", lookups=3, touched_marks="yes"),
             answer(3, "no", lookups=1, touched_marks="another_act")]
    out = run(tmp_path, [*known, answer(2, "no")])
    for line in ("saving, none: yes 1", "saving, one or more: partly 1, no 1", "saving, not known: no 1", "came up, yes, of this act: partly 1",
                 "came up, another act's: no 1", "came up, no: yes 1", "came up, cannot tell: no 1"):
        assert line in out
    assert "cannot tell whether" not in out


def test_when_half_or_more_is_not_known_it_says_so_and_compares_nothing(tmp_path):
    out = run(tmp_path, [answer(0, "yes", touched_marks="no"), answer(1, "partly", touched_marks="yes"), answer(2, "no"), answer(3, "no")])
    assert "cannot tell whether looking moved the answers: for 2 of 4 it is not known" in out and "came up, " not in out


def test_a_family_with_ten_and_eighty_percent_alike_may_not_be_used_whatever_the_total_says(tmp_path):
    def family(k, grades):            # answer() gives family FAMS[n % 4]
        return [answer(4 * i + k, g) for i, g in enumerate(grades)]
    out = run(tmp_path, family(0, ["partly"] * 8 + ["yes"] * 2) + family(1, ["yes"] * 9) + family(2, ["yes"] * 7 + ["no"] * 3)
              + family(3, ["yes"] * 8 + ["no"] * 2 + ["declined"] * 5))
    lines = {x.split(":")[0].strip(): x for x in out.splitlines() if x.startswith("  ") and x.split(":")[0].strip() in FAMS}
    assert lines["concern"].endswith("May not be used by any chooser: 8 of 10 are partly")
    assert lines["painting"].endswith("May not be used by any chooser: 8 of 10 are yes")             # a decline is no grade
    assert "May not" not in lines["curiosity"] + lines["message"] and "STOP" not in out


def test_a_corrected_answer_and_one_saved_after_a_no_are_each_counted_once(tmp_path):
    old, other = answer(1, "no", first="yes"), answer(2, "yes", first="yes")
    new = old.model_copy(update={"answer_id": old.answer_id[:-1] + "f", "worth": "partly", "supersedes": old.answer_id})
    sheet = core.SheetV1(kind="k", when="w", meant="m", came="c")
    other = other.model_copy(update={"written_at": "2027-01-03T18:00:00+00:00"})
    core.save_day(tmp_path, core.LookBackDayV1(day=other.day, seed="s", drawn_at="t", cover_until="2027-01-04T03:00:00+00:00", items=[
        core.DayItemV1(n=1, act_id="act_2", family="message", act_at="t", chosen_by="random", page=2, sheet=sheet, refused=True)]))
    out = run(tmp_path, [old, other, new])
    assert "with a grade: 2 of 60" in out and "yes 1, partly 1, no 0" in out and "counted apart: 0" in out


def test_an_answer_changed_after_the_marks_came_back_is_named_and_not_counted(tmp_path):
    old = answer(1, "no", first="no")
    new = old.model_copy(update={"answer_id": old.answer_id[:-1] + "f", "worth": "yes", "supersedes": old.answer_id})
    sheet = core.SheetV1(kind="k", when="w", meant="m", came="c")
    core.save_day(tmp_path, core.LookBackDayV1(day=old.day, seed="s", drawn_at="t", cover_until="2027-01-03T03:00:00+00:00", items=[
        core.DayItemV1(n=1, act_id="act_1", family="message", act_at="t", chosen_by="random", page=2, sheet=sheet,
                       marks_back=core.MarksBackV1(at="t", answer_id=old.answer_id))]))
    again = answer(20, "no", recheck_of=old.answer_id, read_earlier="no")
    out = run(tmp_path, [old, new, again])
    assert "yes 0, partly 0, no 1" in out and "most common: no, 100%" in out and "could be looked up: 0 of 1" in out
    assert "after 14 days: 1 pairs of 10, different grade 0" in out and "after the old marks came back: 1 " in out


def test_an_empty_ledger_and_a_missing_directory_are_told_apart(tmp_path):
    assert run(tmp_path, []).strip().endswith("not enough yet")
    got = subprocess.run([sys.executable, str(SCRIPT), "--self-dir", str(tmp_path / "gone")], capture_output=True, text=True)
    assert got.returncode == 2 and "could not look" in got.stderr
