"""Somebody Orion opened, inside the loop that offers a held want (design docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, section 5).

It adds no loop and no room of its own: app/want_life.py calls it on each pass, and every line it brings counts for the same six a day.

* ``load``: who is on record, what Orion said about them, and what others said in stored chats lately. None until the migration and its
  grants are in place, or while it can not be read: then nothing about anybody is offered, and a want that waits for somebody waits on.
* At most three of the six (offers.PEOPLE_A_DAY), so the wants keep the rest.
* ``turn``: rulings, answers and reviews, before what touched a want (rules: orion/someone/offers.py). A funded offer is one
  ``orion_someone_offer`` row, and only then does Prime's list show it (app/event_wants_menu.py).
* ``after``: last, the one line after an exchange ended.
* Silence on a review is stored as ``looked``, over the bus, by orion-sql-writer. Code writes no other act and lets nobody go.

ORION_SOMEONE_ENABLED=false: none of this runs, and every stored row stays. Logs and /health carry counts and error types only.
"""
from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, Optional

from orion.someone import carried
from orion.someone import offers as so
from orion.person_model.resolve import PERSONS_SQL, ROADS_SQL, People
from orion.someone.sightings import Sighting, beliefs_sql, judge
from orion.someone.someone import THEIR_ROWS_SQL, Exchange, Someone, as_time, exchanges, fold
from orion.physiology.appetite import no_slot_cost
from orion.physiology.event_wants import event_want
from orion.schemas.grammar import ActCostV2
from orion.schemas.orion_someone import OrionSomeoneEventV1, person_of_ref
from orion.schemas.physiology_want import WantV1
from orion.wants.offers import OFFERS_A_DAY, SALIENCE
from orion.wants.shown import shown_sql

logger = logging.getLogger("orion-durable-runs.someone_life")

READY_SQL = """
SELECT (SELECT coalesce(bool_and(coalesce(has_table_privilege(to_regclass(t)::oid, p), false)), false) FROM (VALUES
     ('person', 'SELECT'), ('person_link', 'SELECT'), ('orion_someone_event', 'SELECT'), ('orion_someone_offer', 'SELECT'),
     ('orion_someone_offer', 'INSERT')) v(t, p))
   AND (SELECT count(*) = 1 FROM pg_attribute WHERE NOT attisdropped AND attrelid = to_regclass('person') AND attname = 'said_name') AS y
"""
EVENTS_SQL = "SELECT * FROM orion_someone_event ORDER BY stored_at, event_id"
OFFERS_SQL = "SELECT * FROM orion_someone_offer"  # at most six a day
INSERT_SQL = """
INSERT INTO orion_someone_offer (offer_id, person_id, speaker, reason, cause_ref, label, offered_at)
VALUES (%(offer_id)s, %(person_id)s, %(speaker)s, %(reason)s, %(cause_ref)s, %(label)s, %(offered_at)s) ON CONFLICT DO NOTHING
"""
SHOWN_SQL = shown_sql("SELECT * FROM unnest(%(ids)s::text[], %(refs)s::text[], %(ats)s::timestamptz[])")
STATEMENT_TIMEOUT_MS = 20_000


async def _rows(conn: Any, sql: str, **params: Any) -> list[dict]:
    return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]


@dataclass
class Seen:
    """What one pass read."""

    people: People
    known: dict[str, Someone]
    offers: list[dict]
    states: dict[str, Sighting] = field(default_factory=dict)

    def today(self, now: datetime) -> list[dict]:
        return [o for o in self.offers if now - as_time(o["offered_at"]) < so.OFFER_LIFE]

    def as_want_offers(self, now: datetime) -> list[dict]:
        """Today's lines in the form of want offers of no want, so one rule counts the day (orion/wants/needs.py)."""
        return [{"offer_id": o["offer_id"], "want_id": "", "reason": "someone", "touch_ids": [], "offered_at": o["offered_at"]} for o in self.today(now)]

    def who(self, ref: Optional[str]) -> Optional[str]:
        return self.people.kept(person_of_ref(ref))


async def their_rows(conn: Any, where: str, **params: Any) -> list[dict]:
    rows = await _rows(conn, THEIR_ROWS_SQL.format(where=where), **params)
    if carried.SOURCE is not None:
        rows += await _rows(conn, carried.own_words_sql(carried.SOURCE, where=where), **params)
    return sorted(rows, key=lambda r: (as_time(r["at"]), r["ref"]))


class SomeoneLife:
    """``publish`` sends one looked event to orion-sql-writer and says whether it went out."""

    def __init__(self, publish: Callable[[OrionSomeoneEventV1], Awaitable[bool]]) -> None:
        self.publish = publish
        self.state = "starting"
        self.totals = {"ruling": 0, "answer": 0, "review": 0, "exchange": 0, "looked": 0, "bids_not_funded": 0, "held_by_day_cap": 0, "bid_again": 0}
        self.errors: dict[str, int] = {}

    def health(self) -> dict[str, Any]:
        return {"state": self.state, "since_boot": dict(self.totals), "errors": dict(self.errors), "carried_words": "there" if carried.SOURCE else "not there"}

    def _error(self, where: str, exc: BaseException) -> None:
        key = f"{where}:{type(exc).__name__}"
        self.errors[key] = self.errors.get(key, 0) + 1
        logger.warning("someone_life_error where=%s type=%s", where, type(exc).__name__)

    async def load(self, conn: Any) -> Optional[Seen]:
        try:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
                if not (await _rows(conn, READY_SQL))[0]["y"]:
                    if self.state != "waiting_for_tables":
                        logger.warning("someone_life_waiting reason=manual_migration_orion_someone_v1.sql or its grants are not in place")
                    self.state = "waiting_for_tables"
                    return None
                people = People(await _rows(conn, PERSONS_SQL), await _rows(conn, ROADS_SQL))
                seen = Seen(people, fold(await _rows(conn, EVENTS_SQL), people), await _rows(conn, OFFERS_SQL))
            self.state = "running"
            return seen
        except Exception as exc:  # noqa: BLE001 -- the wants go on without it
            self.state = "failing"
            self._error("load", exc)
            return None

    # --- what a want asks -------------------------------------------------------------------------------------------

    async def said_since(self, conn: Any, seen: Seen, ref: str, since: datetime, *, not_in: Iterable[str] = ()) -> list[Exchange]:
        """The exchanges with the somebody a ref names that began after ``since``. ``not_in``: turns that are no news."""
        pid = seen.who(ref)
        if pid is None:
            return []
        async with conn.transaction():
            await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
            rows = await their_rows(conn, "s = ANY(%(s)s::text[]) AND at > %(since)s", s=seen.people.speakers(pid), since=since)
        skip = set(not_in)
        return exchanges(r for r in rows if r["corr"] not in skip)

    @staticmethod
    def ended(seen: Seen, ref: str) -> Optional[str]:
        """Why nobody is waited for any more, or None while they matter."""
        s = seen.known.get(seen.who(ref) or "")
        if s is None or s.matters or s.ended is None:
            return None
        what = "you let them go" if s.ended["action"] == "let_go" else "you said it did not survive"
        return f"{what}, so nobody is waited for: \"{s.ended['because']}\""

    # --- the lines --------------------------------------------------------------------------------------------------

    async def turn(self, conn: Any, seen: Seen, now: datetime, room: int, bid: Callable[[WantV1], Awaitable[bool]],
                   again: Callable[[list[WantV1]], Awaitable[int]]) -> int:
        """How many lines were offered. ``room``: how many the day still has."""
        try:
            self.totals["bid_again"] += await again([bid_of(o["person_id"], o["offer_id"], o["offered_at"]) for o in seen.today(now)])
            held = [s for s in seen.known.values() if s.matters]
            cited = [c for s in held for c in s.cites if c["kind"] == "sighting"]
            if cited:
                seen.states = judge(cited, await _rows(conn, beliefs_sql("%(ids)s::text[]", views=False), ids=[c["ref"].split(":", 1)[1] for c in cited]))
            shown = await self._silence(conn, seen, held, now)
            due = []
            for s in held:
                theirs = None if seen.people.role(s.person_id) == "interlocutor" else await their_rows(  # her words come by the chat itself
                    conn, "s = ANY(%(s)s::text[]) AND at > %(since)s", s=seen.people.speakers(s.person_id), since=min([s.since, *(a.asked_at for a in s.open)]))
                due += [so.ruling(s, seen.states, seen.offers, now, shown), so.answer(s, theirs or (), seen.offers, now, shown),
                        so.review(s, seen.states, None if theirs is None else exchanges(theirs), seen.offers, now, shown)]
            # What has waited longest goes first, so whoever was opened first does not take the room every day.
            return await self._make(conn, seen, sorted((o for o in due if o is not None), key=lambda o: (o.since or now, o.offer_id)), now, room, bid)
        except Exception as exc:  # noqa: BLE001 -- nothing stored: tried again on the next pass
            self._error("turn", exc)
            return 0

    async def after(self, conn: Any, seen: Seen, now: datetime, room: int, bid: Callable[[WantV1], Awaitable[bool]]) -> int:
        try:
            rows = await their_rows(conn, "s <> 'juniper' AND at > %(since)s", since=now - so.EXCHANGE_OLD - timedelta(days=1))
            offer = so.after_exchange(rows, seen.people, seen.known, seen.offers, now)
            return await self._make(conn, seen, [offer] if offer else [], now, room, bid)
        except Exception as exc:  # noqa: BLE001
            self._error("exchange", exc)
            return 0

    async def _silence(self, conn: Any, seen: Seen, held: list[Someone], now: datetime) -> set[str]:
        """Which of the older lines Prime was shown. A review with no act after it is stored as looked."""
        asked = [o for o in seen.offers if o["reason"] in ("ruling", "answer", "review") and now - as_time(o["offered_at"]) >= so.SILENCE_IS_AN_ANSWER]
        if not asked:
            return set()
        rows = await _rows(conn, SHOWN_SQL, ids=[o["offer_id"] for o in asked], refs=[so.offer_ref(o["person_id"], o["offer_id"]) for o in asked],
                           ats=[o["offered_at"] for o in asked])
        shown = {r["id"] for r in rows if int(r["seen"])}
        for s in held:
            event = so.looked(s, seen.offers, shown, now)
            if event is not None and await self.publish(event):
                self.totals["looked"] += 1
                held[held.index(s)] = replace(s, look_on=event.look_on, look_event=event.event_id)
        return shown

    async def _make(self, conn: Any, seen: Seen, offers: Iterable[so.SomeoneOffer], now: datetime, room: int,
                    bid: Callable[[WantV1], Awaitable[bool]]) -> int:
        made, room = 0, min(room, so.PEOPLE_A_DAY - len(seen.today(now)))
        for o in offers:
            if made >= room:
                self.totals["held_by_day_cap"] += 1
                continue
            if not await bid(bid_of(o.person_id, o.offer_id, now)):
                self.totals["bids_not_funded"] += 1
                continue
            await conn.execute(INSERT_SQL, o.row(now))
            seen.offers.append(o.row(now))
            self.totals[o.reason] += 1
            made += 1
        return made


def bid_of(person_id: Optional[str], offer_id: str, offered_at: datetime) -> WantV1:
    return event_want(source="someone", key=offer_id, family=so.FAMILY, producer=so.PRODUCER, verb="infer", tier=2, event_ref=so.offer_ref(person_id, offer_id),
                      salience=SALIENCE, opened_at=offered_at, latest=offered_at + so.OFFER_LIFE, cost=ActCostV2(**no_slot_cost()))


def room_left(offered_today: int) -> int:
    return max(0, OFFERS_A_DAY - offered_today)


__all__ = ["Seen", "SomeoneLife", "bid_of", "room_left"]
