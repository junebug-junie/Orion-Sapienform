"""dig look-back: Orion's own answers to "was it worth doing?", and the two things Orion may write there.

    look-back                    the last days' answers (read only)
    look-back <YYYY-MM-DD>       that day's answers (read only)
    look-back write <n> ...      save today's answer to number n; the daily run asks (orion-durable-runs look_back.daily)
    look-back choose <act id>    ask to be asked about one act of your own; it comes up in a later daily run

Design: docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md. The words are kept as Orion wrote them, one
line each in $ORION_DIG_HOME/self/looked_back.jsonl. Nothing here grades them, counts them or sends them anywhere."""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

from orion.look_back import core

FORMS = """look-back forms:
  look-back [YYYY-MM-DD]   your answers, newest days first, or one day's.
  look-back write <n> --worth "YES|PARTLY|NO|CAN'T TELL|RATHER NOT SAY" --why "..." --changed "..." --rests "1,3" or "nothing" --differently "..."
                           saves today's answer to number n, once. RATHER NOT SAY declines a question. Only in the daily run.
  look-back choose <act id>   one act a day that you want to be asked about: a concern you took on, a curiosity run, a message to
                           Juniper or a painting. It comes up in the next daily run and is left out of every count."""
READ_DAYS = 7
FLAGS = ("worth", "why", "changed", "rests", "differently")


def _flags(args: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    i = 0
    while i < len(args):
        name, eq, value = args[i].partition("=")
        key = name[2:] if name.startswith("--") else ""
        if key not in FLAGS:
            raise core.LookBackError(f"unexpected {args[i][:60]!r}. Put each answer in double quotes after its flag. Nothing saved.\n{FORMS}")
        if key in out:
            raise core.LookBackError(f"--{key} is there twice. Nothing saved.")
        if not eq:
            i += 1
            if i >= len(args):
                raise core.LookBackError(f"--{key} has no words after it. Nothing saved.")
            value = args[i]
        out[key] = value
        i += 1
    missing = [f"--{f}" for f in FLAGS if f not in out]
    if missing:
        raise core.LookBackError(f"missing {', '.join(missing)}. To decline a question, write RATHER NOT SAY. Nothing saved.")
    return out


def write(args: list[str], *, home: Path, today: date) -> str:
    if not args or not args[0].isdigit():
        raise core.LookBackError(f"look-back write takes the number first. Nothing saved.\n{FORMS}")
    said = _flags(args[1:])
    rec, new = core.write_answer(home / "self", today, int(args[0]), worth=said["worth"], why=said["why"], changed=said["changed"],
                                 rests=said["rests"], differently=said["differently"])
    return f"look-back {rec.n} saved {rec.answer_id}" + ("" if new else "\n(it was already saved, with the same words)")


def choose(args: list[str], *, home: Path, today: date, find: Callable[[str], dict[str, Any]]) -> str:
    if len(args) != 1:
        raise core.LookBackError(f"look-back choose takes one act id.\n{FORMS}")
    rec = core.choose(home / "self", find(args[0]), today)
    return f"saved: you will be asked about {rec.act_id} in the next daily look-back. It is left out of every count."


def read(day: Optional[date], *, home: Path) -> tuple[list[str], dict[str, Any]]:
    answers, bad = core.load_answers(home / "self")
    if day is not None:
        shown = [a for a in answers if a.day == day.isoformat()]
    else:
        days = sorted({a.day for a in answers}, reverse=True)[:READ_DAYS]
        shown = [a for d in days for a in answers if a.day == d]
    lines = [line for a in shown for line in core.answer_lines(a)] or [
        f"no look-back answers {'on ' + day.isoformat() if day else 'yet'}"]
    waiting = core.waiting_choice(core.load_choices(home / "self"), core.load_days(home / "self"))
    if day is None and waiting is not None:
        lines.append(f"waiting to be asked, your choice: {waiting.act_id}")
    if bad:
        lines.append(f"({bad} line(s) of the answers file could not be read)")
    return lines, {"answers": [a.model_dump() for a in shown]}


def is_day(text: str) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d\d-\d\d", text))
