"""Somebody Orion opened, on a day with many wants, all the way to the prompt the day letter is written from. Every name is invented.

The letter's own gather, page and prompt run here; the rows are served by a fake connection (the same SQL runs on Postgres in
services/orion-durable-runs/tests/test_someone_moments_postgres.py). No model writes the letter here."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from orion.dig import organs
from orion.orion_day import day_input as di
from orion.orion_day.brief import brief_from_material
from orion.orion_day.gather import gather_orion_day
from orion.orion_day.letter_turn import build_letter_prompt
from orion.orion_day.tests import fixtures as fx
from orion.temporal_self.sources import orion_want, someone_moment

NOON = datetime(2026, 9, 29, 18, 0, tzinfo=timezone.utc)


def _row(e) -> dict:
    return {"event_id": e.event_id, "source_kind": e.source_kind, "source_table": e.source_table, "source_ref": e.source_ref, "label": e.label,
            "verdict": e.verdict, "salience": None, "occurred_at": e.occurred_at, "payload": e.payload}


OPENED = _row(someone_moment({"event_id": "someoneev_0123456789ab", "person_id": "person-a", "action": "open", "because": "They asked what I would keep.",
                              "at": NOON, "stored_at": NOON, "turn_corr": "turn-1", "name": "Quillon"}))
# Two wants said later that day: the newest two of thirty.
WANTS = [_row(orion_want({"event_id": f"wantev_{n:012x}", "want_id": f"want_{n:012x}", "action": "spoke", "words": f"I want to read number {n}", "status": "active",
                          "at": NOON + timedelta(hours=n), "turn_corr": f"turn-{n}"})) for n in (3, 4)]


class _Conn(fx.FakeConn):
    def __init__(self):
        super().__init__(juniper_chat=fx.JUNIPER_CHAT)
        self.served = {sql: {"kinds": [{"source_kind": "orion_want", "n": 30}, {"source_kind": "someone_moment", "n": 1}], "top": [*WANTS, OPENED]}.get(name, [])
                       for name, sql in organs.queries(fx.LETTER_DATE).items()}

    async def fetch(self, sql, *args):
        return self.served[sql] if sql in self.served else await super().fetch(sql, *args)


def test_somebody_opened_at_noon_is_in_the_letter_beside_the_wants_of_the_evening():
    material = asyncio.run(gather_orion_day(_Conn(), fx.LETTER_DATE, now=NOON + timedelta(days=1), organ_roundup=True))
    line = f'"someone moment: I opened somebody (Quillon): They asked what I would keep." [experience:{OPENED["event_id"]}]'
    page = di.render_day_input(material)
    assert line in page.digest_md and f"experience:{OPENED['event_id']}" in page.included_refs    # so a sentence about it can be cited
    assert all(f"I want to read number {n}" in page.digest_md for n in (3, 4))                   # beside the wants, not instead of one
    assert line in build_letter_prompt(brief_from_material(material))
