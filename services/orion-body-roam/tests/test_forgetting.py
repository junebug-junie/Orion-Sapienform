"""Orion forgets or refuses a place: two steps, nothing said to be gone that is not."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from app.clients import StageError
from app.forgetting import CODE_LIVES_S, Forgetting
from app.map_keeper import MapKeeper, Refusal, Stored
from app.map_store import PlaceHolds
from app.service import PLACE_REPLY_CHANNEL
from orion.embodiment.roam.places import PlaceMemory
from orion.schemas.physical_body_roam import BodyPlaceReplyV1, BodyPlaceRequestV1
from test_planner_loop import Rig, env, status

T0 = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)


class Store:
    """The database, as far as forgetting asks it."""

    def __init__(self, place_id):
        self.store = type("S", (), {"available": True})()
        self.place_id, self.refusals, self.fail, self.log = place_id, {}, None, []

    def holds(self, pid):
        return PlaceHolds(5, 3, T0, ("aa" * 32, "bb" * 32), (1.0, 0.0), "m") if pid == self.place_id else None

    def would_catch(self, *_):
        return 6, 10

    def forget(self, pid, *, pictures, refuse=None):
        if self.fail:
            raise self.fail
        self.log.append(("forget", pictures, refuse))
        self.place_id = None
        if refuse:
            self.refusals["refusal-1"] = Refusal("refusal-1", refuse[0], refuse[1])
        return 5, 3, "refusal-1" if refuse else None

    def read(self):
        return Stored(refusals=list(self.refusals.values()))

    def save_routes(self, rows, *, replace=False):
        self.log.append(("routes", len(rows), replace))

    def has_refusal(self, rid):
        return rid in self.refusals

    def unrefuse(self, rid):
        return self.refusals.pop(rid, None) is not None


class Case:
    def __init__(self):
        self.places = PlaceMemory()
        self.pid = self.places.observe([1.0, 0.0], model="m", at=T0).place.place_id
        self.keeper, self.store, self.t = MapKeeper(places=self.places), Store(self.pid), 0.0
        self.since, self.there, self.bets, self.bets_fail = 1000.0, {"aa" * 32}, 4, None

        async def picture_there(sha):
            return sha in self.there

        async def drop(sha):
            self.there.discard(sha)

        async def bets(pid, dry_run):
            if self.bets_fail:
                raise self.bets_fail
            n = self.bets
            if not dry_run:
                self.bets = 0
            return n

        self.f = Forgetting(keeper=self.keeper, store=self.store, picture_there=picture_there, drop_picture=drop, bets=bets,
                            since_roam_s=lambda: self.since, db_lock=asyncio.Lock(), mono=lambda: self.t)

    async def ask(self, op, target=None, code=None):
        return await self.f.answer(BodyPlaceRequestV1(request_id="q", correlation_id="c", op=op,
                                                      target_id=target or self.pid, code=code))


def test_the_first_call_changes_nothing_and_the_second_does_it():
    async def go():
        c = Case()
        said = await c.ask("refuse")
        assert (said.ok, said.done, said.looks, said.routes, said.pictures, said.bets) == (True, False, 5, 3, 1, 4)
        assert (said.would_catch, said.looks_total, said.since) == (6, 10, T0) and said.code
        assert c.there and c.bets == 4 and c.store.log == [] and len(c.places) == 1
        done = await c.ask("refuse", code=said.code)
        assert done.done and done.refusal_id == "refusal-1" and done.code is None
        assert not c.there and c.bets == 0 and len(c.places) == 0 and c.keeper.known
        assert c.store.log == [("forget", 1, ((1.0, 0.0), "m")), ("routes", 0, True)]
        assert c.keeper.refused([1.0, 0.0], "m") is True
        assert (await c.ask("refuse", code=said.code)).reason == "bad_code"  # used once
        back = await c.ask("unrefuse", "refusal-1")
        assert back.ok and (await c.ask("unrefuse", "refusal-1", back.code)).done
        assert c.keeper.refused([1.0, 0.0], "m") is False

    asyncio.run(go())


@pytest.mark.parametrize("spoil", ["other_op", "late", "roam_began", "wrong"])
def test_a_code_is_for_one_act_and_one_moment(spoil):
    async def go():
        c = Case()
        code = (await c.ask("forget")).code
        op = "forget"
        if spoil == "other_op":
            op = "refuse"
        elif spoil == "late":
            c.t = CODE_LIVES_S + 1
        elif spoil == "roam_began":
            c.f.roam_began()
        else:
            code = "nothex"
        said = await c.ask(op, code=code)
        assert (said.ok, said.reason) == (False, "bad_code") and c.store.log == []

    asyncio.run(go())


@pytest.mark.parametrize("since, reason", [(None, "roam_running"), (5.0, "roam_just_ended")])
def test_not_while_the_car_roams(since, reason):
    async def go():
        c = Case()
        c.since = since
        return await c.ask("forget")

    assert asyncio.run(go()).reason == reason


def test_a_failure_half_way_is_said_and_the_same_code_finishes_it():
    async def go():
        c = Case()
        code = (await c.ask("forget")).code
        c.bets_fail = StageError("bets: down")
        assert (await c.ask("forget", code=code)).reason == "not_finished"
        assert c.store.log == [] and len(c.places) == 1 and c.keeper.known
        c.bets_fail, c.store.fail = None, OSError("database")
        assert (await c.ask("forget", code=code)).reason == "not_finished"
        c.store.fail = None
        done = await c.ask("forget", code=code)
        assert done.done and len(c.places) == 0

    asyncio.run(go())


def test_while_a_place_is_being_forgotten_no_look_is_remembered():
    async def go():
        c, seen = Case(), []
        code = (await c.ask("forget")).code
        drop = c.f._drop_picture

        async def slow(sha):
            seen.append((c.keeper.known, c.keeper.writing, c.keeper.refused([1.0, 0.0], "m")))
            await drop(sha)

        c.f._drop_picture = slow
        assert (await c.ask("forget", code=code)).done
        return seen, c.keeper.known

    assert asyncio.run(go()) == ([(False, False, None)], True)


def test_nothing_to_forget_is_said():
    async def go():
        c = Case()
        assert (await c.ask("forget", "place-x")).reason == "unknown_place"
        assert (await c.ask("unrefuse", "refusal-x")).reason == "unknown_refusal"
        c.keeper.known = False
        assert (await c.ask("forget")).reason == "store_down"

    asyncio.run(go())


def test_the_answer_goes_out_on_the_reply_channel_and_a_running_roam_refuses():
    async def go():
        rig, c = Rig(), Case()
        rig.svc.forgetting = c.f
        c.f._since_roam_s = rig.svc.since_roam_s
        ask = BodyPlaceRequestV1(request_id="q1", correlation_id="c", op="forget", target_id=c.pid)
        rig.clock.t += 31
        await rig.svc.on_envelope(env(ask))
        await rig.svc.settle_tasks()
        assert c.f._offers
        await rig.svc.on_envelope(env(status()))
        assert not c.f._offers, "a new roam cancels the code"
        await rig.svc.on_envelope(env(ask))
        await rig.svc.settle_tasks()
        return [BodyPlaceReplyV1.model_validate(m.payload) for ch, m in rig.sent if ch == PLACE_REPLY_CHANNEL]

    first, second = asyncio.run(go())
    assert first.ok and first.request_id == "q1" and first.code
    assert (second.ok, second.reason) == (False, "roam_running")
