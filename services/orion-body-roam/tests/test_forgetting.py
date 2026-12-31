"""Orion forgets or refuses a place: two steps, nothing said to be gone that is not."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from app.clients import PictureKeyError, StageError
from app.forgetting import CODE_LIVES_S, Forgetting
from app.map_keeper import MapKeeper, Refusal, Stored
from app.map_store import PlaceHolds
from app.service import PLACE_REPLY_CHANNEL
from orion.embodiment.roam.places import PlaceMemory
from orion.schemas.physical_body_roam import BodyPlaceReachV1, BodyPlaceReplyV1, BodyPlaceRequestV1
from test_planner_loop import Rig, env, status

T0 = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)


REACH = BodyPlaceReachV1(looks_total=10, looks_caught=6, places_total=4, places_inside=2, places_inside_looks=3, cut_off=0.25)


class Store:
    """The database, as far as forgetting asks it."""

    def __init__(self, place_id):
        self.store = type("S", (), {"available": True})()
        self.place_id, self.refusals, self.fail, self.log = place_id, {}, None, []
        self.lose_answer = self.read_fails = False
        self.over, self.receipts = {}, {}

    def holds(self, pid):
        return PlaceHolds(5, 3, T0, ("aa" * 32, "bb" * 32), (1.0, 0.0), "m", 7) if pid == self.place_id else None

    def reach(self, *_):
        return REACH.model_copy(update=self.over)

    def has_receipt(self, fid):
        return fid in self.receipts

    def forget(self, pid, *, pictures, refuse=None, refusal_id=None, forgotten_id=None):
        if self.fail:
            raise self.fail
        self.receipts[forgotten_id] = pictures
        self.log.append(("forget", pictures, refuse))
        self.place_id = None
        if refuse:
            self.refusals[refusal_id] = Refusal(refusal_id, refuse[0], refuse[1])
        if self.lose_answer:
            raise OSError("the connection closed at COMMIT")
        return 5, 3, refusal_id if refuse else None

    def read(self):
        if self.read_fails:
            raise OSError("blip")
        return Stored(refusals=list(self.refusals.values()))

    def save_routes(self, rows, *, replace=False):
        self.log.append(("routes", len(rows), replace))

    def has_refusal(self, rid):
        return rid in self.refusals

    def unrefuse(self, rid):
        gone = self.refusals.pop(rid, None) is not None
        if self.lose_answer:
            raise OSError("the connection closed at COMMIT")
        return gone


class Case:
    def __init__(self):
        self.places = PlaceMemory()
        self.pid = self.places.observe([1.0, 0.0], model="m", at=T0).place.place_id
        self.keeper, self.store, self.t = MapKeeper(places=self.places), Store(self.pid), 0.0
        self.since, self.there, self.bets, self.bets_fail = 1000.0, {"aa" * 32}, 4, None
        self.storing, self.lost, self.go_on, self.key = False, [], asyncio.Event(), True

        async def sleep(_s):
            await self.go_on.wait()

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
                            since_roam_s=lambda: self.since, db_lock=asyncio.Lock(), mono=lambda: self.t,
                            still_storing=lambda: self.storing, lost_pictures=lambda _p: self.lost, sleep=sleep,
                            has_picture_key=lambda: self.key)

    async def ask(self, op, target=None, code=None):
        return await self.f.answer(BodyPlaceRequestV1(request_id="q", correlation_id="c", op=op,
                                                      target_id=target or self.pid, code=code))


def test_the_first_call_changes_nothing_and_the_second_does_it():
    async def go():
        c = Case()
        said = await c.ask("refuse")
        assert (said.ok, said.done, said.looks, said.routes, said.pictures, said.bets) == (True, False, 5, 3, 1, 4)
        assert (said.reach, said.since) == (REACH, T0) and said.code
        assert c.there and c.bets == 4 and c.store.log == [] and len(c.places) == 1
        done = await c.ask("refuse", code=said.code)
        assert done.done and done.refusal_id in c.store.refusals and done.code is None
        assert not c.there and c.bets == 0 and len(c.places) == 0 and c.keeper.known
        assert c.store.log == [("forget", 1, ((1.0, 0.0), "m")), ("routes", 0, True)]
        assert c.keeper.refused([1.0, 0.0], "m") is True
        assert (await c.ask("refuse", code=said.code)).reason == "bad_code"  # used once
        back = await c.ask("unrefuse", done.refusal_id)
        assert back.ok and (await c.ask("unrefuse", done.refusal_id, back.code)).done and c.keeper.known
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


def test_what_an_earlier_try_deleted_is_counted_in_the_answer_and_the_receipt():
    async def go():
        c = Case()
        c.there.add("bb" * 32)
        code = (await c.ask("forget")).code
        drop = c.f._drop_picture

        async def one_fails(sha):
            if sha == "aa" * 32:
                raise StageError("percept delete: status 500")
            await drop(sha)

        c.f._drop_picture = one_fails
        assert (await c.ask("forget", code=code)).reason == "not_finished"
        assert c.there == {"aa" * 32} and c.store.log == []
        c.f._drop_picture, c.store.fail = drop, OSError("database")
        assert (await c.ask("forget", code=code)).reason == "not_finished"
        assert not c.there and c.bets == 0
        c.store.fail = None
        done = await c.ask("forget", code=code)
        assert done.done and (done.pictures, done.bets) == (2, 4)
        assert c.store.log[0] == ("forget", 2, None)

    asyncio.run(go())


@pytest.mark.parametrize("bare", [{"caught_by_middle": 1}, {"looks_not_compared": 1}])
def test_a_reach_with_a_stand_in_gives_no_code_and_a_measured_cut_off_does_not_open_it(bare):
    async def go():
        c = Case()
        c.store.over = {**bare, "cut_off_measured": True}
        said = await c.ask("refuse")
        assert (said.ok, said.reason, said.code) == (False, "looks_without_numbers", None)
        assert said.reach == REACH.model_copy(update=c.store.over)
        assert (await c.ask("refuse", code="c0de42")).reason == "bad_code"
        assert c.store.log == [] and len(c.places) == 1 and c.there and c.bets == 4 and c.keeper.known
        assert (await c.ask("forget")).other_routes == 7
        c.store.over = {}
        assert (await c.ask("refuse")).code

    asyncio.run(go())


def test_without_the_picture_key_it_is_said_before_anything_goes():
    async def go():
        c = Case()
        c.key = False
        assert (await c.ask("forget")).reason == "picture_key"
        c.there.clear()  # no picture is left, so no key is needed
        assert (await c.ask("forget")).code
        c.key, c.there = True, {"aa" * 32}
        code = (await c.ask("forget")).code

        async def refused(_sha):
            raise PictureKeyError("percept delete: status 403")

        c.f._drop_picture = refused
        assert (await c.ask("forget", code=code)).reason == "picture_key"
        assert c.bets == 4 and c.store.log == [] and len(c.places) == 1 and c.keeper.known

    asyncio.run(go())


@pytest.mark.parametrize("other", [None, StageError("percept delete: status 500")])
def test_a_key_that_fails_half_way_is_not_told_as_nothing_removed_and_a_new_code_goes_on_counting(other):
    async def go():
        c = Case()
        c.there |= {"bb" * 32, "cc" * 32}
        c.lost = ["cc" * 32]
        code, drop = (await c.ask("forget")).code, c.f._drop_picture

        async def restarted(sha):
            if sha == "aa" * 32 and other:
                raise other  # the first failure must not hide the one that needs a hand
            if sha == "cc" * 32 or sha == "aa" * 32:
                raise PictureKeyError("percept delete: status 403")
            await drop(sha)

        c.f._drop_picture = restarted
        assert (await c.ask("forget", code=code)).reason == "not_finished_picture_key"
        assert c.there == {"aa" * 32, "cc" * 32} and c.bets == 4 and c.store.log == [] and c.keeper.known
        c.key = False
        assert (await c.ask("forget")).reason == "not_finished_picture_key"  # an ask after it does not hide it either
        c.key, c.f._drop_picture = True, drop
        new = await c.ask("forget")
        assert new.pictures == 2 and new.code != code
        done = await c.ask("forget", code=new.code)
        assert done.done and (done.pictures, done.bets) == (3, 4) and c.store.log[0] == ("forget", 3, None)
        assert c.f._gone == {}

    asyncio.run(go())


def test_a_deletion_whose_answer_was_lost_is_counted_when_the_next_try_finds_it_gone():
    async def go():
        c = Case()
        code, drop, bets = (await c.ask("forget")).code, c.f._drop_picture, c.f._bets

        async def lost_picture(sha):
            await drop(sha)
            raise StageError("percept delete: ReadTimeout")

        async def lost_bets(pid, dry_run):
            n = await bets(pid, dry_run)
            if not dry_run:
                raise StageError("bets forget: ReadTimeout")
            return n

        c.f._drop_picture = lost_picture
        assert (await c.ask("forget", code=code)).reason == "not_finished"
        c.f._drop_picture, c.f._bets = drop, lost_bets
        assert (await c.ask("forget", code=code)).reason == "not_finished"
        c.f._bets = bets
        done = await c.ask("forget", code=code)
        assert done.done and (done.pictures, done.bets) == (1, 4) and c.store.log[0] == ("forget", 1, None)

    asyncio.run(go())


@pytest.mark.parametrize("op", ["forget", "refuse"])
def test_a_lost_answer_and_a_late_look_do_not_count_a_picture_twice(op):
    async def go():
        c = Case()
        code, real, late = (await c.ask(op)).code, c.store.forget, [True]

        def forget(pid, **kw):
            out = real(pid, **kw)
            if late:
                late.pop()
                c.store.place_id = pid  # a look with a picture was stored just now
                c.there.add("bb" * 32)
                raise OSError("the connection closed at COMMIT")
            return 1, 0, None

        c.store.forget = forget
        assert (await c.ask(op, code=code)).reason == "not_finished"
        done = await c.ask(op, code=code)
        assert done.done and (done.looks, done.pictures, done.bets) == (5, 2, 4)
        assert list(c.store.receipts.values()) == [1, 1] and len(c.store.refusals) == (op == "refuse")

    asyncio.run(go())


def test_a_look_without_numbers_stored_between_the_two_calls_stops_the_refusal():
    async def go():
        c = Case()
        code = (await c.ask("refuse")).code
        c.store.over = {"caught_by_middle": 1}
        assert (await c.ask("refuse", code=code)).reason == "looks_without_numbers"
        assert c.there and c.bets == 4 and c.store.log == [] and len(c.places) == 1 and c.keeper.known
        # Once it began, the same code can always end it.
        c.store.over, c.store.fail = {}, OSError("database")
        assert (await c.ask("refuse", code=code)).reason == "not_finished"
        c.store.over, c.store.fail = {"caught_by_middle": 1}, None
        assert (await c.ask("refuse", code=code)).done

    asyncio.run(go())


def test_a_place_whose_looks_were_never_stored_is_not_refused():
    async def go():
        c = Case()
        c.store.holds = lambda pid: PlaceHolds(0, 0, T0, (), (1.0, 0.0), "m")
        assert (await c.ask("refuse")).reason == "looks_without_numbers"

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


@pytest.mark.parametrize("op", ["forget", "refuse"])
def test_a_commit_whose_answer_was_lost_is_done_and_the_refusal_holds(op):
    async def go():
        c = Case()
        code = (await c.ask(op)).code
        c.store.lose_answer = True
        said = await c.ask(op, code=code)
        assert said.done and (said.looks, said.routes, said.pictures, said.bets) == (5, 3, 1, 4)
        assert len(c.places) == 0 and c.keeper.known
        assert c.keeper.refused([1.0, 0.0], "m") is (op == "refuse")
        assert (said.refusal_id in c.keeper.refusals) is (op == "refuse")

    asyncio.run(go())


@pytest.mark.parametrize("op", ["forget", "refuse"])
def test_while_nobody_can_say_whether_it_happened_memory_stays_closed_and_the_code_finishes_it(op):
    async def go():
        c = Case()
        code = (await c.ask(op)).code
        c.store.lose_answer = c.store.read_fails = True
        assert (await c.ask(op, code=code)).reason == "not_finished"
        assert not c.keeper.known and c.keeper.refused([0.0, 1.0], "m") is None
        assert (await c.ask(op, code=code)).reason == "not_finished"  # it may have happened: not "nothing changed"
        c.store.read_fails = False
        done = await c.ask(op, code=code)
        assert done.done and done.looks == 5 and c.keeper.known and len(c.places) == 0
        c.f.stop()

    asyncio.run(go())


@pytest.mark.parametrize("op", ["forget", "refuse"])
def test_a_row_that_lands_right_after_the_deletion_is_not_done_and_the_code_finishes_it(op):
    async def go():
        c = Case()
        code = (await c.ask(op)).code
        real, late = c.store.forget, [True]

        def forget(pid, **kw):
            out = real(pid, **kw)
            if late:
                c.store.place_id = late.pop() and pid  # sql-writer stored a look of this place just now
            return out

        c.store.forget = forget
        assert (await c.ask(op, code=code)).reason == "not_finished"
        assert c.keeper.known and c.keeper.refused([1.0, 0.0], "m") is (op == "refuse")
        c.store.holds = lambda pid: PlaceHolds(1, 0, T0, (), None, None) if pid == c.store.place_id else None  # only the row
        done = await c.ask(op, code=code)
        assert done.done and (done.looks, done.routes, done.pictures, done.bets) == (5, 3, 1, 4)
        assert c.store.place_id is None and len(c.store.refusals) == (op == "refuse")
        assert [x[2] is not None for x in c.store.log if x[0] == "forget"] == [op == "refuse", False]  # refused once

    asyncio.run(go())


def test_done_whose_reread_failed_opens_again_by_itself():
    async def go():
        c = Case()
        code = (await c.ask("forget")).code
        c.store.read_fails = True
        assert (await c.ask("forget", code=code)).done
        assert not c.keeper.known and len(c.places) == 0
        c.store.read_fails = False
        c.go_on.set()
        await asyncio.wait_for(c.f._reopener, 2)
        assert c.keeper.known and c.f._closed is None

    asyncio.run(go())


def test_a_refusal_whose_deletion_was_not_confirmed_is_looked_up():
    async def go():
        c = Case()
        c.store.refusals["r"] = Refusal("r", (1.0, 0.0), "m")
        c.keeper.refusals = dict(c.store.refusals)
        code = (await c.ask("unrefuse", "r")).code
        c.store.lose_answer = True
        said = await c.ask("unrefuse", "r", code)
        return said.done, c.keeper.refusals, c.keeper.known

    assert asyncio.run(go()) == (True, {}, True)


def test_not_while_something_is_still_on_its_way_to_a_store():
    async def go():
        c = Case()
        c.storing = True
        assert (await c.ask("forget")).reason == "roam_just_ended"
        c.storing = False
        code = (await c.ask("forget")).code
        c.storing = True
        assert (await c.ask("forget", code=code)).reason == "roam_just_ended"
        assert len(c.places) == 1 and c.keeper.known and c.store.log == []

    asyncio.run(go())


def test_the_picture_of_a_row_that_was_never_stored_goes_too():
    async def go():
        c = Case()
        c.lost = ["cc" * 32]
        c.there.add("cc" * 32)
        said = await c.ask("forget")
        assert said.pictures == 2
        assert (await c.ask("forget", code=said.code)).done and not c.there

    asyncio.run(go())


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
