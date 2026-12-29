"""The house map inside the planner loop: what a look leaves behind, routes, bets, refusals and the end."""
from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from app.clients import Frame, StageError
from app.map_keeper import MAP_MINUTES_CAP, MapKeeper, MapUse, Refusal, Stored, route_rows
from app.service import DECISION_CHANNEL
from orion.embodiment.roam import kev as kev_mod
from orion.embodiment.roam.house_map import rebuild
from orion.embodiment.roam.places import PlaceMemory
from orion.schemas.physical_body_roam import PhysicalBodyRoamSegmentV1
from test_planner_loop import T0, Rig, env, run, status

A, C = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
MODEL = "siglip-test"


class MapRig(Rig):
    """A rig whose map may write. looks are 3 s apart; drive() stores the motors for the time between them."""

    def __init__(self, use=MapUse(0.0, None, None, None), minutes=30.0, known=True):
        super().__init__()
        self.use, self.kept, self.dropped, self.saved, self.bets, self.settled = use, [], [], [], [], []

        async def read_use():
            if isinstance(self.use, Exception):
                raise self.use
            return self.use

        self.keeper = MapKeeper(places=self.places, read_use=read_use, minutes=minutes, known=known, now=self.clock.now,
                                mono=self.clock.mono)

        async def keep(jpeg):
            self.kept.append(jpeg)

        async def drop(sha):
            self.dropped.append(sha)

        async def save_routes(rows):
            self.saved += rows

        async def place_bet(bet):
            self.bets.append(bet)

        async def settle_bet(*what):
            self.settled.append(what)

        p = self.svc.planner
        p.keeper, p.deps.keep_percept, p.deps.drop_percept = self.keeper, keep, drop
        self.svc._save_routes, self.svc._place_bet, self.svc._settle_bet = save_routes, place_bet, settle_bet
        self.at, self.segments = T0, []

    async def look(self, vector, choice="left", **over):
        self.world.embedding, self.world.kev_choice = (list(vector), MODEL), choice
        self.world.frame = Frame(jpeg=b"\xff\xd8jpeg", taken_at=self.at)
        self.world.nav = self.world.nav.__class__(**{**self.world.nav.__dict__, "ts": self.at})
        await self.svc.on_envelope(env(status(observed_at=self.at, **over)))
        await self.svc.tick()
        self.at += timedelta(seconds=3)
        return self.decisions()[-1]

    async def drive(self, left, right, *, trouble=False, ended=None):
        n = len(self.segments)
        start = T0 + timedelta(seconds=3 * n)
        seg = PhysicalBodyRoamSegmentV1(
            segment_id=f"s{n}", roam_id="roam-1", lease_id="w", seq_no=n, started_by="orion", intent="x", correlation_id="c",
            started_at=start, ended_at=start + timedelta(seconds=3), speed_ceiling=180, driven_share=1.0, shift_px_total=1.0,
            trace=[[t * 250, left, right, 80, 10, 0] for t in range(13)], roam_ended_reason=ended,
            events=[[1000, "stuck", ""]] if trouble else [])
        self.segments.append(seg)
        await self.svc.on_envelope(env(seg))

    async def done(self):
        await self.svc.planner.settle_pictures()
        await self.svc.settle_tasks()

    def rows(self):
        return [m.payload for ch, m in self.sent if ch == DECISION_CHANNEL]


def test_a_look_keeps_its_embedding_belief_and_a_guess_made_before_the_steer():
    async def go():
        rig = MapRig()
        d = await rig.look(A)
        await rig.done()
        return rig, d

    rig, d = run(go())
    assert d.look_embedding == A and d.embedding_model == MODEL and d.map_state == "writing"
    assert d.belief == {d.place_id: 1.0} and d.place_sure is True
    assert d.route_guess["left"]["way"] == "left" and "hold" not in d.route_guess
    assert rig.kept == [b"\xff\xd8jpeg"] and rig.dropped == []
    # Kev reads plain history, not the guess.
    body = [b for b in rig.world.kev_bodies if kev_mod.QUESTION_ID in b["questions"]][0]
    assert "never driven this way from here" in str(body) and "no_trouble" not in str(body)
    assert rig.bets == [{"bet_id": f"car-{d.decision_id}", "domain": "car:home", "body": "car", "skill": "roam_step",
                         "context": {"way": "left"}, "place": f"{d.place_id}|left", "action": {"decision_id": d.decision_id},
                         "session_id": "roam-1"}]


@pytest.mark.parametrize("motors, trouble, want", [
    ((60, 160), False, ("success", "no_trouble")), ((60, 160), True, ("failure", "trouble")),
    ((160, 60), False, ("void", "other_way")), ((0, 0), False, ("void", "other_way"))])
def test_the_bet_is_settled_by_what_the_motors_were_told(motors, trouble, want):
    async def go():
        rig = MapRig()
        d = await rig.look(A)
        await rig.look(C)
        assert rig.settled == []
        await rig.drive(*motors, trouble=trouble)
        await rig.done()
        return rig, d

    rig, d = run(go())
    assert [s[:3] for s in rig.settled] == [(f"car-{d.decision_id}", *want)]


def test_a_bet_waits_until_the_stored_motors_cover_its_whole_step():
    async def go():
        rig = MapRig()
        first = await rig.look(A)
        await rig.look(C)
        await rig.look(A)
        await rig.drive(60, 160)
        await rig.done()
        return rig, first

    rig, first = run(go())
    assert [s[0] for s in rig.settled] == [f"car-{first.decision_id}"] and len(rig.bets) == 3


def test_a_roam_that_ends_voids_the_open_bet_and_a_late_look_places_none():
    async def go():
        rig = MapRig()
        d = await rig.look(A)
        await rig.drive(60, 160, ended="time_up")
        await rig.look(A)
        await rig.done()
        return rig, d

    rig, d = run(go())
    assert [s[:3] for s in rig.settled] == [(f"car-{d.decision_id}", "void", "roam_ended")] and len(rig.bets) == 1


def test_live_routes_are_the_rebuilt_ones():
    async def go():
        rig = MapRig()
        for n, vector in enumerate([A, C, A, A, C, A, C]):
            if n == 3:
                rig.world.caption = StageError("caption: down")  # a look with no place stands between its neighbours
            await rig.look(vector)
            rig.world.caption = "a hallway"
            if n:
                await rig.drive(*[(60, 160), (160, 60), (150, 150)][n % 3], trouble=n % 2 == 0)
        await rig.done()
        return rig

    rig = run(go())
    again = rebuild(rig.rows(), [s.model_dump(mode="json") for s in rig.segments])
    live = route_rows(rig.keeper.routes)
    assert live == route_rows(again) and sum(r["tries"] for r in live) == 4
    assert rig.keeper.routes._trust == again._trust
    last = {(r["from_place"], r["did"], r["to_place"]): r for r in rig.saved}
    assert sorted(last.values(), key=str) == sorted(live, key=str)


def test_a_refused_place_leaves_nothing_and_its_picture_goes_at_once():
    async def go():
        rig = MapRig()
        rig.keeper.refusals = {"refusal-1": Refusal("refusal-1", tuple(A), MODEL)}
        d = await rig.look([0.99, 0.05, 0.0])
        await rig.done()
        return rig, d

    rig, d = run(go())
    assert d.place_refused is True and d.outcome == "chose"  # the car still drives
    assert (d.look_sha256, d.caption, d.place_id, d.look_embedding, d.belief, d.route_guess) == (None,) * 6
    assert not any(o.things for o in d.options) and len(rig.places) == 0 and rig.world.saved_places == []
    assert len(rig.dropped) == 1 and rig.kept == [] and rig.bets == []
    asked = [b for b in rig.world.kev_bodies if kev_mod.QUESTION_ID in b["questions"]]
    assert "hallway" not in str(asked) and "chair" not in str(asked)


def test_while_the_refusals_are_not_known_nothing_is_remembered():
    async def go():
        rig = MapRig(known=False)
        first = await rig.look(A)
        rig.keeper.load(Stored())
        second = await rig.look(A)
        return rig, first, second

    _, first, second = run(go())
    assert first.place_id is None and first.caption is None and first.look_sha256 is None and first.place_refused is None
    assert first.map_state is None and first.outcome == "chose"
    assert second.place_id and second.map_state == "writing"


def test_a_look_nobody_could_compare_has_no_picture_address_while_something_is_refused():
    async def go(refusals):
        rig = MapRig()
        rig.keeper.refusals = refusals
        rig.world.caption = StageError("caption: down")
        return await rig.look(A)

    assert run(go({})).look_sha256 is not None
    assert run(go({"r": Refusal("r", tuple(C), MODEL)})).look_sha256 is None


FIRST = T0 - timedelta(days=2)


@pytest.mark.parametrize("use, minutes, want", [
    (MapUse(0, None, None, None), 30, "writing"), (MapUse(0, None, None, None), 0, None),
    (MapUse(29.9, FIRST, "writing", "r0"), 30, "writing"), (MapUse(30, FIRST, "writing", "r0"), 30, "ended_now"),
    (MapUse(30, FIRST, "ended_now", "roam-1"), 30, "ended_now"), (MapUse(30, FIRST, "ended_now", "r0"), 30, "ended"),
    (MapUse(31, FIRST, "ended", "r0"), 30, "ended"), (MapUse(31, FIRST, "ended", "r0"), 60, "writing"),
    (MapUse(1, T0 - timedelta(days=61), "writing", "r0"), 30, "ended_now"),
    (MapUse(MAP_MINUTES_CAP, FIRST, "writing", "r0"), 9999, "ended_now"), (RuntimeError("down"), 30, None)])
def test_the_map_stops_by_itself(use, minutes, want):
    async def go():
        rig = MapRig(use=use, minutes=minutes)
        d = await rig.look(A)
        await rig.done()
        return rig, d

    rig, d = run(go())
    assert d.map_state == want and d.place_id  # the plain list of places goes on
    if want != "writing":
        assert (d.look_embedding, d.belief, d.place_sure, d.route_guess) == (None,) * 4 and rig.kept == rig.bets == []
        assert not {"look_embedding", "belief", "embedding_model"} & set(rig.rows()[-1])


def test_a_new_roam_starts_without_a_belief_and_joins_nothing():
    async def go():
        rig = MapRig()
        await rig.look(A)
        await rig.look(C, roam_id="roam-2")
        await rig.drive(60, 160)
        return rig

    assert run(go()).keeper.routes.rows == {}

    async def carried():
        rig = MapRig()
        await rig.look(A)
        before = dict(rig.keeper.finder.belief)
        await rig.keeper.begin("roam-2")
        return before, rig.keeper.finder.belief

    before, after = run(carried())
    assert before and after == {}


def test_a_restart_in_a_roam_says_that_it_does_not_hold_the_stuck_choice(caplog):
    run(Rig().svc.on_envelope(env(status(stuck_decision_ids=["brd-old"]))))
    assert "roam_stuck_choice_unknown" in caplog.text


def test_loading_keeps_the_newer_copy_in_memory():
    memory = PlaceMemory()
    old = memory.observe(A, model=MODEL, at=T0).place
    memory.observe(A, model=MODEL, at=T0)
    keeper = MapKeeper(places=memory, known=False)
    keeper.load(Stored(places=[old]))
    assert keeper.known and memory.get(old.place_id).visits == 2
    assert asyncio.run(keeper.begin("r")) is None and keeper.state is None  # nobody to ask: it does not write
