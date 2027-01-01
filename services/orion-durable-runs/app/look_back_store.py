"""What the daily look-back run needs from Orion's self directory, and nothing more.

* the day's sheets (``self/look_back/<day>.json``): drawn once, then each first answer is added to its own item;
* the answers ledger (``self/looked_back.jsonl``): read only, to see which numbers are answered. ``dig look-back write``
  is the only writer. What comes back from it here is ids and booleans, never Orion's words, except ``story_lines``,
  which GET /look-back/story serves for the "Who am I now?" text when LOOK_BACK_IN_STORY is on in Hub.

``asked_about`` and ``act_facts`` are for the question "was it worth doing?" in Prime's reply (app/mind_answers.py past_act): act ids, and what
happened around one act. No answer goes there.
"""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from orion.look_back import core, story
from orion.look_back.draw import day_for
from orion.look_back.gather import NoFacts, build_sheet


DRAWS_UP_TO_DAYS = core.MAX_AGE_DAYS  # an older act is never drawn here


async def act_facts(fetch: Callable[..., Awaitable[Any]], act: Any, *, now: datetime) -> tuple[Any, str, str] | None:
    """(when, what it was meant for, what came of it) of one act, from the act's own records, or None when they say nothing."""
    try:
        sheet = await build_sheet(fetch, act, now=now)
    except NoFacts:
        return None
    return sheet.when, sheet.meant, " ".join([sheet.came, *(r.text for r in sheet.after[:2])])


class LookBackStore:
    def __init__(self, self_dir: str | Path):
        self.dir = Path(self_dir)

    def _mounted(self) -> None:
        if not self.dir.is_dir():
            # An unmounted directory must never read as "nothing asked yet": the same act would be asked twice.
            raise FileNotFoundError(f"look-back directory not mounted: {self.dir}")

    def asked_about(self) -> set[str]:
        """The ids of the acts that were put on a day or that Orion chose for one. Nothing of what they said."""
        self._mounted()
        return core.picked_before(core.load_days(self.dir)) | {c.act_id for c in core.load_choices(self.dir)}

    async def day(self, fetch: Callable[..., Awaitable[Any]], *, day: date, now: datetime, cover_until: datetime,
                  save: bool) -> tuple[core.LookBackDayV1, bool]:
        self._mounted()
        return await day_for(fetch, self.dir, day=day, now=now, cover_until=cover_until, save=save)

    def item(self, day: date, n: int) -> core.DayItemV1:
        self._mounted()
        drawn = core.load_day(self.dir, day)
        found = next((i for i in drawn.items if i.n == n), None) if drawn else None
        if found is None:
            raise FileNotFoundError(f"no sheet {n} for {day}")
        return found

    def cover_until(self, day: date) -> datetime:
        """When the day's window ends, and with it every cover."""
        self._mounted()
        drawn = core.load_day(self.dir, day)
        if drawn is None:
            raise FileNotFoundError(f"no sheets for {day}")
        return datetime.fromisoformat(drawn.cover_until)

    def firsts(self, day: date) -> set[int]:
        self._mounted()
        drawn = core.load_day(self.dir, day)
        return {i.n for i in drawn.items if i.first is not None} if drawn else set()

    def save_first(self, day: date, n: int, *, text: str, model: str) -> bool:
        """Keep Orion's first answer. One that is already there stays: it was given before anything was looked up. True when the
        words are a no to all of it: the no is in the same write as the words, so a crash cannot keep one and lose the other."""
        with core.ledger_lock(self.dir):
            drawn = core.load_day(self.dir, day)
            if drawn is None or not any(i.n == n for i in drawn.items):
                raise FileNotFoundError(f"no sheet {n} for {day}")
            first = core.FirstAnswerV1(text=text.strip(), worth=core.first_grade(text), model=model,
                                       at=datetime.now(timezone.utc).isoformat())
            items = [i.model_copy(update={"first": first, "refused": i.refused or core.declines_all(text)}) if i.n == n and i.first is None else i
                     for i in drawn.items]
            core.save_day(self.dir, drawn.model_copy(update={"items": items}))
            return any(i.n == n and i.refused for i in items)

    def refuse(self, day: date, n: int) -> None:
        """Orion said no to all of it. Kept on the day's item: it is an answer, so it is not asked again."""
        with core.ledger_lock(self.dir):
            drawn = core.load_day(self.dir, day)
            if drawn is None:
                raise FileNotFoundError(f"no sheets for {day}")
            line = core.newest_lines(self.dir)[0].get((drawn.day, n))       # an answer saved before the no is taken back by it
            over = line.answer_id if line else None
            items = [i.model_copy(update={"refused": True, "refused_over": over}) if i.n == n else i for i in drawn.items]
            core.save_day(self.dir, drawn.model_copy(update={"items": items}))

    def refused(self, day: date) -> set[int]:
        self._mounted()
        drawn, newest = core.load_day(self.dir, day), core.newest_lines(self.dir)[0]
        return {i.n for i in drawn.items if core.said_no(i, newest.get((drawn.day, i.n)))} if drawn else set()

    def settle(self, day: date) -> list[str]:
        """The acts of the day that are answered or refused: their old marks need no cover any more (core.settle notes that)."""
        self._mounted()
        return core.settle(self.dir, day)

    def stopped(self) -> bool:
        """The stop rule has fired: the question is not asked any more (core.stopped)."""
        self._mounted()
        return core.stopped(self.dir)

    def unread(self) -> int:
        """How many lines of the answers file this code cannot read, for example after a rollback. They are in no count."""
        self._mounted()
        return core.newest_lines(self.dir)[1]

    def answered(self, day: date) -> dict[int, str]:
        """number -> the id of its saved answer. One that Orion took back with a no is not here. One taken back with ``dig take-back`` is:
        the act was answered, and is not asked about again."""
        self._mounted()
        no = self.refused(day)
        return {n: (a.supersedes or a.answer_id) if a.taken_back else a.answer_id for (d, n), a in core.newest_lines(self.dir)[0].items() if d == day.isoformat() and n not in no}

    def looked_back_at(self, day: date) -> tuple[list[str], str] | None:
        """(the acts with a saved answer, when the last of them was saved), or None. Ids and a time: the one thing the chronology is told."""
        self._mounted()
        no = self.refused(day)
        saved = [a for (d, n), a in sorted(core.newest_lines(self.dir)[0].items()) if d == day.isoformat() and n not in no and not a.taken_back]
        return ([a.act_id for a in saved], max(a.written_at for a in saved)) if saved else None

    async def story_lines(self, fetch: Callable[..., Awaitable[Any]], since: datetime, until: datetime) -> tuple[list[dict[str, str]], int]:
        """(the lines for the "Who am I now?" text, how many answers could not be cleaned of quoted chat). A chat table that cannot be read
        raises: without it nobody can say that a line holds no quote."""
        self._mounted()
        answers = story.due(self.dir, since, until)
        if not answers:
            return [], 0
        rows = await fetch(story.CHAT_SQL, {})
        return await asyncio.to_thread(story.story_lines, answers, rows)
