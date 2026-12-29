"""The day the map ends: Orion is told once, Juniper is asked once, and no roam is needed."""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from app.map_end import MapEnd, card
from app.map_keeper import MapKeeper, MapUse
from orion.embodiment.roam.house_map_result import asked_id, end_id
from orion.embodiment.roam.places import PlaceMemory
from orion.schemas.prediction import HouseMapAskedV1, HouseMapEndV1, HouseMapResultV1

NOW = datetime(2027, 3, 1, 12, 0, tzinfo=timezone.utc)
FIRST = NOW - timedelta(days=10)


class World:
    """orion-prediction (it keeps what it stored), orion-notify, and a planner that can restart."""

    def __init__(self, use, minutes=30.0, verdict="no_verdict"):
        self.use, self.minutes, self.verdict, self.roaming = use, minutes, verdict, False
        self.ends, self.asked, self.cards, self.fail = {}, set(), [], set()
        self.start()

    def start(self):
        async def read_use():
            if "database" in self.fail:
                raise OSError("down")
            return self.use

        async def store(body):
            if body.what in self.fail:
                raise OSError("down")
            if isinstance(body, HouseMapAskedV1):
                self.asked.add(str(body.end_id))
                return HouseMapResultV1(result_id=uuid.UUID(asked_id(str(body.end_id))), stored=True)
            i = end_id(body.first_look_at, body.minutes_allowed, body.days)
            new = i not in self.ends
            self.ends.setdefault(i, body)
            return HouseMapResultV1(result_id=uuid.UUID(i), stored=new, verdict=self.verdict, summary="It stopped",
                                    asked=i in self.asked)

        async def ask(req):
            if "notify" in self.fail:
                raise OSError("down")
            self.cards.append(req)

        keeper = MapKeeper(places=PlaceMemory(), read_use=read_use, minutes=self.minutes, now=lambda: NOW)
        self.end = MapEnd(keeper=keeper, roaming=lambda: self.roaming, store=store, ask=ask, source="t")

    def look(self, times=1):
        async def go():
            for _ in range(times):
                try:
                    await self.end.look()
                except OSError:
                    pass
        asyncio.run(go())


@pytest.mark.parametrize("use, minutes, why", [
    (MapUse(30.2, FIRST), 30, "minutes"), (MapUse(3.0, NOW - timedelta(days=61)), 30, "days"),
    (MapUse(29.0, FIRST), 30, None), (MapUse(0.0, None), 30, None), (MapUse(5.0, FIRST), 0, None)])
def test_the_end_is_told_and_asked_once_without_a_roam(use, minutes, why):
    w = World(use, minutes)
    w.look(3)
    w.start()  # a restart forgets what it said
    w.look(2)
    assert [e.why for e in w.ends.values()] == ([why] if why else []) and len(w.cards) == (1 if why else 0)
    assert w.end.said["juniper_asked"] is bool(why)


def test_more_driving_ends_again_and_is_told_again():
    w = World(MapUse(30.2, FIRST))
    w.look()
    w.minutes = 90
    w.start()
    w.look()
    assert len(w.ends) == 1
    w.use = MapUse(91.0, FIRST)
    w.look()
    assert len(w.ends) == len(w.cards) == 2


def test_more_days_end_again_and_are_told_again(monkeypatch):
    w = World(MapUse(3.0, NOW - timedelta(days=61)))
    w.look()
    assert len(w.ends) == 1
    monkeypatch.setattr("app.map_keeper.MAP_DAYS", 90)
    w.start()
    w.look()
    assert len(w.ends) == 1
    w.use = MapUse(3.0, NOW - timedelta(days=61))
    monkeypatch.setattr("app.map_keeper.MAP_DAYS", 61)
    w.look()
    assert len(w.ends) == len(w.cards) == 2


def test_nothing_is_said_during_a_roam_or_while_the_database_is_down():
    w = World(MapUse(31.0, FIRST))
    w.roaming = True
    w.look()
    w.roaming, w.fail = False, {"database"}
    w.look()
    assert w.ends == {} and w.cards == []


def test_what_failed_is_tried_again_and_what_worked_is_not():
    w = World(MapUse(31.0, FIRST))
    w.fail = {"notify"}
    w.look(2)
    assert len(w.ends) == 1 and w.cards == [] and w.end.said["orion_told"] and not w.end.said["juniper_asked"]
    w.fail = {"asked"}
    w.look(3)
    assert len(w.cards) == 1 and w.asked == set()
    w.fail = set()
    w.look()
    assert len(w.cards) == 1 and len(w.asked) == 1


@pytest.mark.parametrize("why, allowed, verdict, said", [
    ("minutes", 30, "no_verdict", "allow 90 minutes in all"), ("minutes", 30, "won_and_time_up", "It works"),
    ("days", 30, "no_verdict", "remove it, unless"), ("days", 30, "won_and_time_up", "fixed in the code"),
    ("minutes", 180, "no_verdict", "remove it, unless")])
def test_the_card_asks_one_question_and_recommends(why, allowed, verdict, said):
    end = HouseMapEndV1(why=why, first_look_at=FIRST, minutes_used=allowed, minutes_allowed=allowed, days=60)
    got = HouseMapResultV1(result_id=uuid.UUID(end_id(FIRST, allowed, 60)), stored=True, verdict=verdict, summary="It stopped")
    req = card(end, got, source="t")
    assert said in req.message and req.reason.count("?") == 1 and req.require_ack and "None" not in req.message
    assert req.attention_id == card(end, got, source="t").attention_id  # the same card, if it is ever sent twice
