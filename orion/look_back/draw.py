"""One day's draw: three acts at random, one Orion chose, one asked again. Written down before anything is asked."""
from __future__ import annotations

import random
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

from orion.look_back import core
from orion.look_back.gather import Fetch, NoFacts, act_by_id, build_sheet, eligible_acts, run_of, work_of


async def draw_day(fetch: Fetch, self_dir: str | Path, *, day: date, now: datetime, cover_until: datetime) -> core.LookBackDayV1:
    """The day as it would be asked. Writes nothing (``core.save_day``)."""
    days = core.load_days(self_dir)
    done = core.picked_before(days)
    choice = core.waiting_choice(core.load_choices(self_dir), days)
    acts = [a for a in await eligible_acts(fetch, now) if a["act_id"] not in done and not (choice and a["act_id"] == choice.act_id)]
    by_id = {a["act_id"]: a for a in acts}
    families = Counter(core.FAMILIES[(a["actor"], a["verb"])] for a in acts)
    skipped: Counter[str] = Counter()
    found: list[dict[str, Any]] = []

    async def item(act: dict[str, Any], sheet: core.SheetV1, chosen_by: str) -> dict[str, Any]:
        return dict(act_id=act["act_id"], family=core.FAMILIES[(act["actor"], act["verb"])], act_at=act["opened_at"].isoformat(),
                    chosen_by=chosen_by, sheet=sheet, page=core.PAGE_VERSION, run_id=run_of(act), work=await work_of(fetch, act))

    for act_id in core.shuffled(by_id, core.seed_of(day)):
        if len(found) == core.RANDOM_PER_DAY:
            break
        try:
            found.append(await item(by_id[act_id], await build_sheet(fetch, by_id[act_id], now=now), "random"))
        except NoFacts as exc:
            skipped[str(exc)] += 1
    not_shown: dict[str, str] = {}
    if choice is not None:
        act = await act_by_id(fetch, choice.act_id)
        try:
            if act is None:
                raise NoFacts("not_on_the_ledger")
            found.append(await item(act, await build_sheet(fetch, act, now=now), "orion"))
        except NoFacts as exc:
            not_shown[choice.act_id] = str(exc)
    again = core.due_recheck(self_dir, day)
    if again is not None:
        a, old = again
        work = old.work
        if not work and a.family == "concern" and (act := await act_by_id(fetch, a.act_id)) is not None:
            work = await work_of(fetch, act)      # the item is older than this field. The sheet and its page version stay as they were
        found.append(dict(act_id=a.act_id, family=a.family, act_at=a.act_at, chosen_by="random", recheck_of=a.answer_id, sheet=old.sheet, page=old.page, run_id=old.run_id,
                          work=work))
    # Shuffled, so the place in the day does not say which one is a second asking.
    random.Random(core.seed_of(day) + ":order").shuffle(found)
    return core.LookBackDayV1(day=day.isoformat(), seed=core.seed_of(day), drawn_at=now.isoformat(), cover_until=cover_until.isoformat(),
                              eligible=dict(families), skipped=dict(skipped), choice_not_shown=not_shown,
                              items=[core.DayItemV1(n=n, **f) for n, f in enumerate(found, 1)])


async def day_for(fetch: Fetch, self_dir: str | Path, *, day: date, now: datetime, cover_until: datetime,
                  save: bool) -> tuple[core.LookBackDayV1, bool]:
    """(the day, True when it was drawn just now). A day already on disk is used as it is: a retry asks about the same acts."""
    old: Optional[core.LookBackDayV1] = core.load_day(self_dir, day)
    if old is not None:
        return old, False
    drawn = await draw_day(fetch, self_dir, day=day, now=now, cover_until=cover_until)
    if save and drawn.items:
        core.save_day(self_dir, drawn)
    return drawn, True
