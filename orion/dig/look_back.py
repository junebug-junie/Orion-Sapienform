"""dig look-back: Orion's own answers to "was it worth doing?", and the two things Orion may write there.

    look-back                    the last days' answers, and which acts' marks are covered now (read only)
    look-back <YYYY-MM-DD>       that day's answers (read only)
    look-back write <n> <<'EOF'  save today's answer to number n, from stdin; the daily run asks (orion-durable-runs look_back.daily)
    look-back choose <act id>    ask to be asked about one act of your own; it comes up in a later daily run

Design: docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md. The words are kept as Orion wrote them, one
line each in $ORION_DIG_HOME/self/looked_back.jsonl. Nothing here grades them, counts them or sends them anywhere. Beside the words code
keeps how many lookups came before the save, whether a mark came up, and on a second asking whether the first answer did
(orion/look_back/lookups.py), and in self/look_back_tries.jsonl each save, with the kind of reason when it was turned back. ``look-back`` also lists which acts are covered now and until when (table look_back_open), and says under
each answer in which "Who am I now?" sitting's text its line stood (self_now_sitting.story_refs)."""
from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Optional

from orion.harness import session_resume
from orion.look_back import core, lookups, story

FORMS = f"""look-back forms:
  look-back [YYYY-MM-DD]   your answers, newest days first, or one day's. Under each: whether its line was in the text of a "Who am I now?"
                           sitting, and which (words that quote chat are never in it). `take-back <answer id>` takes one back, on any day; after the day it was asked it cannot be answered again. Without a day also: which acts' marks are covered now, and until when.
  look-back write <n>      saves today's answer to number n, from stdin, with the words exactly as written. Only in the daily run.
                           WORTH: is one of {', '.join(core.GRADES)}. RATHER NOT SAY declines a question.
                           At most {core.WHY_MAX} characters after WHY, {core.CHANGED_MAX} after CHANGED, {core.DIFFERENTLY_MAX} after DIFFERENTLY.
                           Saving other words again on the same day replaces the answer; the earlier one is kept in the file.
                           The counts use the last answer from before the act's old marks came back.
  look-back choose <act id>   one act a day that you want to be asked about: a concern you took on, a curiosity run, a message to
                           Juniper or a painting. It comes up in the next daily run and is left out of every count.

{core.save_command('<n>')}"""
READ_DAYS = 7
#: Why a chosen act could not be shown, in words. The codes are orion/look_back/gather.py NoFacts.
NOT_SHOWN = {"not_on_the_ledger": "the act was not found", "curiosity_no_run_id": "its run could not be found",
             "curiosity_no_writeup": "the run left no write-up", "message_no_text": "the message's text was not found",
             "painting_no_picture": "the picture was not found", "painting_no_description": "the picture has no description",
             "concern_no_words": "the concern's words were not found",
             "not_an_act_that_can_be_asked_about": "it is not an act that can be asked about"}


ENDED = (f"the daily question has ended: {core.SAME_GRADE_LIMIT:.0%} or more of your graded answers were the same grade, so "
         "the grades no longer tell your acts apart. Your answers stay here.")


def write(args: list[str], *, home: Path, today: date, said: str, claude_home: Optional[Path] = None) -> str:
    """Saves, or turns it back with a reason. Either way one line says so, when the number is one of today's and nothing else
    stood behind it."""
    if len(args) != 1 or not args[0].isdigit():
        raise core.LookBackError(f"look-back write takes the number and nothing else; the answer goes in on stdin. Nothing saved.\n{FORMS}")
    n, self_dir = int(args[0]), home / "self"
    drawn = core.load_day(self_dir, today)
    item = next((i for i in drawn.items if i.n == n), None) if drawn else None      # none: write_answer says so
    try:
        rec, new = _save(item, n, home=home, today=today, said=said, claude_home=claude_home)
    except core.LookBackError as exc:
        if item is not None and not core.note_try(self_dir, today, n, turned_back_for=exc.why):
            raise core.LookBackError(f"{exc}\n(this try could not be written down, so it will be missing from the count)", exc.why) from exc
        raise
    if new:
        core.note_try(self_dir, today, n, answer_id=rec.answer_id)      # no line: the number of tries before it reads "not known"
    note = "" if new and not rec.supersedes else "\n(it replaces your earlier answer of today, which is kept)" if new else (
        "\n(it was already saved, with the same words)")
    return f"look-back {rec.n} saved {rec.answer_id}{note}"


def _save(item: Optional[core.DayItemV1], n: int, *, home: Path, today: date, said: str, claude_home: Optional[Path]) -> tuple[core.LookedBackV1, bool]:
    try:
        form = core.read_form(said)
    except core.LookBackError as exc:
        raise core.LookBackError(f"{exc}\n{FORMS}", exc.why) from exc
    seen = lookups.NOT_KNOWN
    if item is not None:
        again = {} if item.recheck_of is None else {
            "earlier": core.earlier_words(home / "self", today, item), "known": (core.sheet_text(item.sheet), item.first.text if item.first else "")}
        seen = lookups.of_answer(claude_home or session_resume.claude_home(), today, item.n, item.act_id, item.run_id, work=item.work, **again)
    return core.write_answer(home / "self", today, n, **form, lookups=seen.count, touched_marks=seen.marks, read_earlier=seen.earlier)


def choose(args: list[str], *, home: Path, today: date, find: Callable[[str], dict[str, Any]]) -> str:
    if len(args) != 1:
        raise core.LookBackError(f"look-back choose takes one act id.\n{FORMS}")
    if core.stopped(home / "self"):
        raise core.LookBackError(f"{ENDED} Nothing was saved, and you will not be asked about this act.")
    rec = core.choose(home / "self", find(args[0]), today)
    return f"saved: you will be asked about {rec.act_id} in the next daily look-back. It is left out of every count."


COVERED_NOW_SQL = ("SELECT act_id, to_char(cover_until AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI') || ' UTC' AS until FROM look_back_open "
                   "WHERE cover_until > now() ORDER BY cover_until, act_id")


def covered_lines(covered: Callable[[], list[dict[str, Any]]]) -> list[str]:
    """Which acts' marks are covered at this moment, and until when at the latest. ``covered``: the rows of COVERED_NOW_SQL. A read that
    fails is said, and never keeps the answers from being shown."""
    try:
        rows = covered()
    except Exception as exc:  # noqa: BLE001
        return [f"UNREAD: which marks are covered now could not be read: {' '.join(str(exc).split())[:200]}"]
    if not rows:
        return ["no act's marks are covered now"]
    return ["the marks of these acts are covered now, each until you have answered about it, or until the time beside it:",
            *(f"  {r['act_id']}, {r['until']}" for r in rows),
            "  An act in this list that you answered about before is one you are asked about a second time."]


def told_lines(shown: list[core.LookedBackV1], self_dir: Path, told: Callable[[], list[dict[str, Any]]]) -> tuple[list[str], dict[str, list[str]]]:
    """(one line on the whole, answer id -> what is said under it): which of these answers stood in the text of a "Who am I now?" sitting.
    ``told``: the rows of story.TOLD_SQL. A read that fails is said, and is never "none"."""
    try:
        rows = told()
    except Exception as exc:  # noqa: BLE001
        return [f'UNREAD: which of these answers were in the text of a "Who am I now?" sitting could not be read: {" ".join(str(exc).split())[:200]}'], {}
    versions, under = core.versions(self_dir), {}
    for a in shown:
        if a.taken_back:
            mine = [r for r in rows if r["answer_id"] in versions.get((a.day, a.n), ())]
            under[a.answer_id] = taken_back_lines(mine, a.written_at)
            continue
        for r in rows:
            where = f'in the text of your "Who am I now?" sitting of {r["day"]} (self_now_sitting:{r["run_id"]})'
            if r["answer_id"] == a.answer_id:
                # A declined answer never enters that text, so this one was taken back after it.
                line = f"  this line was {where}" if a.worth != "declined" else f"  you have taken this answer back. Before that it was {where}"
            elif r["answer_id"] in versions.get((a.day, a.n), ()):
                line = f"  an earlier version of this answer, {r['answer_id']}, was {where}. You have replaced it since"
            else:
                continue
            under.setdefault(a.answer_id, []).append(line)
    return ([] if under else ['none of these answers was in the text of a "Who am I now?" sitting']), under


def taken_back_lines(rows: list[dict[str, Any]], back: str) -> list[str]:
    """Under something Orion took back at ``back``: the "Who am I now?" sittings whose text held it, and whether one of them began later."""
    held = [f'  it was in the text of your "Who am I now?" sitting of {r["day"]} (self_now_sitting:{r["run_id"]})' for r in rows]
    late = [r["run_id"] for r in rows if datetime.fromisoformat(r["started_at"]) > datetime.fromisoformat(back)]
    return held + ([f"  WRONG: {len(late)} of these began after you took it back ({', '.join(late)}). Please tell Juniper"] if late else
                   ["  no sitting that began after you took it back held it"])


def take_back(answer_id: str, *, home: Path, today: date) -> str:
    rec, new = core.take_back(home / "self", answer_id)
    return (f"Taken back: your answer {rec.supersedes}." if new else f"You took {rec.supersedes} back already. Nothing was changed.") + (
        " It stays in your file, and no text made from now on holds it. What is already written keeps what it says; "
        "withdraw_self_answer takes a \"Who am I now?\" answer back." + (
            f" You can still answer it again today, with `look-back write {rec.n}`; you will not be asked." if rec.day == today.isoformat() else
            " It cannot be answered again: that was possible only on the day it was asked."))


def read(day: Optional[date], *, home: Path, today: date, covered: Callable[[], list[dict[str, Any]]],
         told: Callable[[], list[dict[str, Any]]]) -> tuple[list[str], dict[str, Any]]:
    answers, bad = core.load_answers(home / "self")
    held = core.held_back(home / "self", today)
    kept_back = [a for a in answers if a.act_id in held]
    answers = [a for a in answers if a.act_id not in held]
    if day is not None:
        shown = [a for a in answers if a.day == day.isoformat()]
    else:
        days = sorted({a.day for a in answers}, reverse=True)[:READ_DAYS]
        shown = [a for d in days for a in answers if a.day == d]
    # A second asking is compared with the answer it was drawn from: the last one from before the marks came back.
    before = {a.answer_id: a for a in core.load_counted(home / "self")[0]}
    try:
        tries, _every, bad_tries = core.turned_back(home / "self")
        unread = f"{bad_tries} line(s) of it" if bad_tries else ""
    except (OSError, ValueError) as exc:
        tries, unread = {}, f"it ({type(exc).__name__})"
    stood, under = told_lines(shown, home / "self", told) if shown else ([], {})
    lines = [*stood, *(line for a in shown for line in (*core.answer_lines(a, tries.get(a.answer_id)), *under.get(a.answer_id, ()), *(
        core.pair_lines(before[a.recheck_of], a) if a.recheck_of in before else ())))] or [
        f"no look-back answers {'on ' + day.isoformat() if day else 'yet'}"]
    choices, days_drawn = core.load_choices(home / "self"), core.load_days(home / "self")
    waiting = core.waiting_choice(choices, days_drawn)
    ended = day is None and core.stopped(home / "self")
    if any(not a.taken_back and a.worth != "declined" for a in shown):
        lines.append("`take-back <answer id>` takes one back. After the day it was asked it cannot be answered again.")
    if ended:
        lines.append(ENDED + (f" Your choice {waiting.act_id} was not asked about." if waiting is not None else ""))
    elif day is None and waiting is not None:
        lines.append(f"waiting to be asked, your choice: {waiting.act_id}")
    for act_id, on, why in core.choices_not_shown(choices, days_drawn):
        if day is None or on == day.isoformat():
            lines.append(f"your choice {act_id} could not be shown on {on}: {NOT_SHOWN.get(why, why)}. You were not asked about it, and the "
                         "choice is not used up: you can choose it again, or another act.")
    if kept_back:
        lines.append(f"held back: what you said before about {', '.join(sorted({a.act_id for a in kept_back}))}. You are asked about it a second time "
                     "today, and it comes back here when you have answered or said no. The file with all your answers is not closed: "
                     f"$ORION_DIG_HOME/self/{core.LEDGER_FILE}.")
    if day is None:
        lines += covered_lines(covered)
    if bad:
        lines.append(f"({bad} line(s) of the answers file could not be read)")
    if unread:
        lines.append(f"UNREAD: self/{core.TRIES_FILE}, which counts the saves dig turned back: {unread} could not be read. A count above can be too low.")
    return lines, {"answers": [a.model_dump() for a in shown], "sittings": [*stood, *(x for said in under.values() for x in said)]}


def is_day(text: str) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d\d-\d\d", text))
