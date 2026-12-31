"""The house map inside the planner loop: what a look leaves behind, routes, bets, refusals and the end."""
from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from app.clients import Frame, StageError
from app.forgetting import Forgetting
from app.map_keeper import MAP_MINUTES_CAP, MapKeeper, MapUse, Refusal, Stored, route_rows
from app.service import DECISION_CHANNEL
from orion.embodiment.roam import kev as kev_mod
from orion.embodiment.roam.house_map import rebuild
from orion.embodiment.roam.places import PlaceMemory
from orion.schemas.physical_body_roam import BodyRoamDecisionV1, BodyPlaceRequestV1, PhysicalBodyRoamSegmentV1
from test_forgetting import Store
from test_planner_loop import T0, Rig, env, run, status

A, C = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
MODEL = "siglip-test"


class MapRig(Rig):
    """A rig whose map may write. looks are 3 s apart; drive() stores the motors for the time between them."""

    def __init__(self, use=MapUse(0.0, None), minutes=30.0, known=True):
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

        self.not_stored = False  # True: sql-writer is down

        async def rows_stored(ids):
            return set() if self.not_stored else set(ids)

        self.svc._rows_stored = rows_stored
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
        await self.svc.settle_tasks()
        await self.svc.planner.settle_pictures()

    def rows(self):
        return [m.payload for ch, m in self.sent if ch == DECISION_CHANNEL]


@pytest.mark.parametrize("use", [MapUse(0.0, None), OSError("blip")])
def test_with_the_map_off_a_look_names_no_map_field_so_an_older_reader_still_takes_it(use):
    async def go():
        rig = MapRig(use=use, minutes=0)
        await rig.look(A)
        return rig.rows()[-1]

    row = run(go())
    assert row["place_id"] and not set(row) & set(BodyRoamDecisionV1.MAP_FIELDS)


def test_a_look_keeps_its_embedding_belief_and_a_guess_made_before_the_steer():
    async def go():
        rig = MapRig()
        d = await rig.look(A)
        await rig.done()
        return rig, d

    rig, d = run(go())
    assert d.look_embedding == A and d.embedding_model == MODEL and d.map_state == "writing"
    assert d.place_refused is False  # compared, and not refused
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


@pytest.mark.parametrize("unlike, refused", [(0.24, True), (0.26, False)])
def test_the_cut_off_refuses_just_inside_and_keeps_just_outside(unlike, refused):
    """0.25 for a refusal, as for places. A spot just inside leaves nothing. One just outside is kept whole."""
    async def go():
        rig = MapRig()
        rig.keeper.refusals = {"refusal-1": Refusal("refusal-1", tuple(A), MODEL)}
        near = 1.0 - unlike
        d = await rig.look([near, (1.0 - near ** 2) ** 0.5, 0.0])
        await rig.done()
        return rig, d

    rig, d = run(go())
    assert bool(d.place_refused) is refused and len(rig.places) == (0 if refused else 1)
    assert (d.place_id is None, d.look_embedding is None, d.caption is None, d.look_sha256 is None) == (refused,) * 4
    assert (len(rig.dropped), len(rig.kept)) == ((1, 0) if refused else (0, 1))


def test_while_the_refusals_are_not_known_nothing_is_remembered():
    async def go():
        rig = MapRig(known=False)
        first = await rig.look(A)
        rig.keeper.load(Stored())
        second = await rig.look(A)
        return rig, first, second

    _, first, second = run(go())
    assert first.place_id is None and first.caption is None and first.look_sha256 is None and first.place_refused is None
    assert first.map_state == "unknown" and first.outcome == "chose"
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
    (MapUse(0, None), 30, "writing"), (MapUse(0, None), 0, None),
    (MapUse(29.9, FIRST), 30, "writing"), (MapUse(30, FIRST), 30, "ended"), (MapUse(31, FIRST), 60, "writing"),
    (MapUse(1, T0 - timedelta(days=61)), 30, "ended"),
    (MapUse(MAP_MINUTES_CAP, FIRST), 9999, "ended"), (RuntimeError("down"), 30, "unknown")])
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


# ------------------------------------------------------------------ the end inside a roam
@pytest.mark.parametrize("use, minutes, steps", [
    (MapUse(29.0, FIRST), 30, 20),   # one minute left
    (MapUse(0.0, None), 2, 40),               # the first roam ever
    (MapUse(MAP_MINUTES_CAP - 1.0, FIRST), 9999, 20),
    (MapUse(1.0, T0 - timedelta(days=60) + timedelta(minutes=1)), 30, 20)])  # the 60 days
def test_the_end_comes_in_the_middle_of_a_roam(use, minutes, steps):
    async def go():
        rig = MapRig(use=use, minutes=minutes)
        rows = []
        for _ in range(steps + 10):
            start = rig.clock.t
            rows.append(await rig.look(A))
            rig.clock.t = start + 3.0
        await rig.done()
        return rig, rows

    rig, rows = run(go())
    states = [d.map_state for d in rows]
    n = states.index("ended")
    assert steps - 1 <= n <= steps + 1 and set(states[:n]) == {"writing"} and set(states[n:]) == {"ended"}
    assert all(d.look_embedding is None and d.route_guess is None and d.place_id for d in rows[n:])
    assert len(rig.kept) == n and len(rig.bets) <= n and rig.keeper.health()["state"] == "ended"


def test_rows_that_never_reach_the_database_still_use_up_the_minutes():
    async def go():
        rig = MapRig(minutes=1)
        for roam in range(4):
            for _ in range(10):
                start = rig.clock.t
                d = await rig.look(A, roam_id=f"roam-{roam}")
                rig.clock.t = start + 3.0
        return d  # the database still says: nothing was ever written

    assert run(go()).map_state == "ended"


@pytest.mark.parametrize("why", ["vision_down", "refused", "held_up"])
def test_a_roam_in_which_the_map_wrote_nothing_uses_up_no_minutes(why):
    """The stored rows count a roam only when one of its looks was kept. Counting it here too would end the map, and tell
    Orion so, on driving it never used."""
    async def go():
        rig = MapRig(use=MapUse(29.5, FIRST))
        if why == "refused":
            rig.keeper.refusals = {"r": Refusal("r", tuple(A), MODEL)}
        elif why == "held_up":
            rig.keeper.rows_lost, rig.not_stored = 3, True

        async def look(vector):
            start = rig.clock.t
            d = await rig.look(vector)
            rig.clock.t = start + 3.0
            return d

        for _ in range(20):  # a minute
            if why == "vision_down":
                await rig.keeper.begin("roam-1")
                rig.clock.t += 3.0
            else:
                await look(A)
        blind = rig.keeper.minutes_used, rig.keeper.end()
        rig.keeper.rows_lost = 0
        await look(C)
        return blind, rig.keeper.minutes_used, (await look(C)).map_state

    blind, used, state = run(go())
    assert blind == (29.5, None)
    assert used >= 30.4 and state == "ended"  # one look was kept, so the whole roam counts, as in the stored rows


# ------------------------------------------------------------------ rows on their way
def test_a_picture_is_kept_longer_only_when_its_row_is_stored():
    async def go(not_stored):
        rig = MapRig()
        rig.not_stored = not_stored
        d = await rig.look(A)
        assert rig.svc.still_storing() and rig.kept == []
        await rig.done()
        return rig, d

    rig, _ = run(go(False))
    assert len(rig.kept) == 1 and not rig.svc.still_storing() and rig.svc.lost_pictures("x") == []
    rig, d = run(go(True))
    assert rig.kept == [] and not rig.svc.still_storing() and rig.svc.beside["rows_lost"] == 1
    assert rig.svc.lost_pictures(d.place_id) == [d.look_sha256]
    rig.clock.t += 3601
    assert rig.svc.lost_pictures(d.place_id) == []


def test_three_rows_that_did_not_land_hold_up_the_map_until_one_does():
    async def go():
        rig = MapRig()
        rig.not_stored = True
        for _ in range(3):
            await rig.look(A)
            await rig.done()
        held = await rig.look(A)
        said = rig.keeper.health()["held_up"]
        rig.not_stored = False
        await rig.done()
        return held, said, await rig.look(A)

    held, said, after = run(go())
    assert said is True and held.place_id and held.map_state == "unknown" and held.look_embedding is None
    assert after.map_state == "writing" and after.look_embedding == A


def test_no_route_joins_two_looks_across_a_stretch_the_map_was_held_up():
    async def go():
        rig = MapRig()
        await rig.look(A)
        await rig.done()  # its row landed
        rig.keeper.rows_lost = 3
        await rig.look(C)
        rig.keeper.rows_lost = 0
        await rig.look(A)
        for _ in range(3):
            await rig.drive(60, 160)
        await rig.done()
        return rig

    rig = run(go())
    assert rig.keeper.routes.rows == {} == rebuild(rig.rows(), [s.model_dump(mode="json") for s in rig.segments]).rows


def test_a_bet_nobody_will_settle_is_dropped_after_its_roam():
    async def go():
        rig = MapRig()
        await rig.look(A)
        rig.keeper._trips.clear()  # its place was forgotten: nothing follows this roam any more
        await rig.drive(60, 160, ended="time_up")
        await rig.done()
        return rig

    assert run(go()).svc._bets == {}


# ------------------------------------------------------------------ refusals
def test_a_refusal_of_another_model_is_not_a_yes():
    keeper = MapKeeper(places=PlaceMemory())
    keeper.refusals = {"r": Refusal("r", tuple(A), "siglip-old")}
    assert keeper.refused(A, MODEL) is None
    keeper.refusals["s"] = Refusal("s", tuple(A), MODEL)
    assert keeper.refused(A, MODEL) is True and keeper.refused(C, MODEL) is None
    del keeper.refusals["r"]
    assert keeper.refused(C, MODEL) is False


@pytest.mark.parametrize("fails, dropped", [(2, 1), (3, 0)])
def test_the_picture_of_a_refused_place_is_tried_three_times(fails, dropped):
    async def go():
        rig, left, waits = MapRig(), [fails], []
        rig.keeper.refusals = {"r": Refusal("r", tuple(A), MODEL)}

        async def drop(_sha):
            if left[0]:
                left[0] -= 1
                raise StageError("percept store: down")

        async def sleep(s):
            waits.append(s)

        rig.svc.planner.deps.drop_percept, rig.svc.planner._sleep = drop, sleep
        await rig.look(A)
        await rig.done()
        return rig.svc.planner.pictures, waits

    pictures, waits = run(go())
    assert (pictures["dropped"], pictures["failed"]) == (dropped, 1 - dropped) and waits == [2.0, 10.0]


@pytest.mark.parametrize("op", ["forget", "refuse"])
def test_a_roam_that_starts_during_the_second_step_leaves_nothing_of_the_place(op):
    """The roam's look is under way while the place goes. Its row must not bring the place back after "done"."""
    async def go():
        rig = MapRig()
        await rig.look(A)
        await rig.done()
        place = rig.places.places()[0].place_id
        store, armed, tick = Store(place), [False], []
        rig.svc.roam = None
        rig.clock.t += 100

        async def there(_sha):
            if armed[0]:
                armed[0] = False
                tick.append(await rig.look(A, roam_id="roam-2"))
            return True

        async def nothing(*_):
            return 0

        f = Forgetting(keeper=rig.keeper, store=store, picture_there=there, drop_picture=nothing, bets=nothing,
                       since_roam_s=rig.svc.since_roam_s, db_lock=asyncio.Lock(), mono=rig.clock.mono,
                       still_storing=rig.svc.still_storing, lost_pictures=rig.svc.lost_pictures)
        rig.svc.forgetting = f

        async def ask(code=None):
            return await f.answer(BodyPlaceRequestV1(request_id="q", correlation_id="c", op=op, target_id=place, code=code))

        said = await ask()
        armed[0] = True
        done = await ask(said.code)
        return rig, place, done, tick[0]

    rig, place, done, d = run(go())
    assert done.done and rig.places.get(place) is None and rig.keeper.known
    assert (d.place_id, d.look_embedding, d.caption, d.look_sha256, d.belief) == (None,) * 5 and d.outcome == "chose"


def test_a_stretch_that_comes_late_while_a_place_goes_makes_no_route():
    """The Pi sends its last stretch again from its outbox, long after the roam. It must not put the place in a route."""
    async def go():
        rig = MapRig()
        await rig.look(A)
        await rig.look(C)
        await rig.done()
        place = rig.places.places()[0].place_id
        store, armed = Store(place), [False]
        rig.svc.roam = None
        rig.clock.t += 100

        async def there(_sha):
            if armed[0]:
                armed[0] = False
                await rig.drive(60, 160)
            return True

        async def nothing(*_):
            return 0

        f = Forgetting(keeper=rig.keeper, store=store, picture_there=there, drop_picture=nothing, bets=nothing,
                       since_roam_s=rig.svc.since_roam_s, db_lock=asyncio.Lock(), mono=rig.clock.mono,
                       still_storing=rig.svc.still_storing, lost_pictures=rig.svc.lost_pictures)

        async def ask(code=None):
            return await f.answer(BodyPlaceRequestV1(request_id="q", correlation_id="c", op="forget", target_id=place, code=code))

        said = await ask()
        armed[0] = True
        done = await ask(said.code)
        await rig.done()
        return rig, done

    rig, done = run(go())
    assert done.done and len(rig.segments) == 1 and rig.saved == [] and rig.keeper.routes.rows == {}


def blur(rig, on=True):
    n = rig.world.nav
    rig.world.nav = n.__class__(**{**n.__dict__, "free": [0.0] * 9 if on else [1.0] * 9, "floor_seen": not on, "close_up": on})


@pytest.mark.parametrize("minutes", [30.0, 0])
@pytest.mark.parametrize("vector", [A, C])
def test_a_blurred_close_up_makes_no_place_and_joins_none(vector, minutes):
    """2026-12-30: six of seven blurred looks joined a real place and one made its own."""
    async def go():
        rig = MapRig(minutes=minutes)
        first = await rig.look(A)
        blur(rig)
        d = await rig.look(vector)
        await rig.done()
        return rig, first, d

    rig, first, d = run(go())
    assert [(p.place_id, p.visits) for p in rig.places.places()] == [(first.place_id, 1)]
    assert (d.place_id, d.place_is_new, d.look_embedding, d.belief, d.place_sure, d.route_guess) == (None,) * 6
    assert d.outcome == "chose" and "blurred" in d.options[0].summary
    assert first.look_sha256 and first.caption and any(o.things for o in first.options)
    # A forget goes by place and would never reach this row, so it holds nothing of what the look was of.
    assert (d.look_sha256, d.caption) == (None, None) and not any(o.things for o in d.options)
    assert d.place_refused is None and len(rig.kept) == (1 if minutes else 0) and len(rig.bets) == (1 if minutes else 0)


def test_no_route_is_learned_into_or_out_of_a_blurred_close_up_and_the_restart_agrees():
    async def go():
        rig = MapRig()
        first = await rig.look(A)
        blur(rig)
        await rig.look(A)
        blur(rig, False)
        await rig.look(C)
        await rig.look(A)
        for _ in range(3):
            await rig.drive(60, 160)
        await rig.done()
        return rig, first

    rig, first = run(go())
    again = rebuild(rig.rows(), [s.model_dump(mode="json") for s in rig.segments])
    assert rig.keeper.routes.rows == again.rows and len(again.rows) == 1
    assert rig.keeper.routes.into_blur == again.into_blur == {(first.place_id, "left"): [1, 0]}
    assert (rig.keeper.routes.steps, rig.keeper.routes.troubles) == (again.steps, again.troubles) == (2, 0)
    assert next(iter(again.rows))[2] == first.place_id, "only the step between the two clear looks"


@pytest.mark.parametrize("motors, trouble, want", [
    ((60, 160), True, ("failure", "trouble")), ((60, 160), False, ("success", "no_trouble")),
    ((160, 60), True, ("void", "other_way"))])
def test_a_step_that_ends_at_a_blurred_surface_still_settles_its_bet(motors, trouble, want):
    """The steps into walls are the ones that end in a blur. Voided, they would leave the forecast too hopeful."""
    async def go():
        rig = MapRig()
        await rig.look(A)
        blur(rig)
        await rig.look(A)
        await rig.drive(*motors, trouble=trouble)
        await rig.done()
        return rig

    assert [s[1:3] for s in run(go()).settled] == [want]


def test_a_blurred_look_that_matches_a_refusal_is_still_a_refused_look():
    async def go():
        rig = MapRig()
        rig.keeper.refusals["r"] = Refusal("r", tuple(C), MODEL)
        blur(rig)
        return rig, await rig.look(A), await rig.look(C)

    rig, d, refused = run(go())
    assert (d.look_sha256, d.caption, d.place_id, d.place_refused) == (None,) * 4 and not any(o.things for o in d.options)
    assert refused.place_refused is True and rig.places.places() == []


def test_a_roam_that_ends_after_a_blur_settles_that_step_first_and_voids_only_the_open_bet():
    async def go():
        rig = MapRig()
        first = await rig.look(A)
        blur(rig)
        await rig.look(A)
        blur(rig, False)
        last = await rig.look(A)
        await rig.drive(60, 160, trouble=True)
        await rig.drive(60, 160)
        await rig.drive(60, 160, ended="eyes_lost")
        await rig.done()
        return rig, first, last

    rig, first, last = run(go())
    assert [s[:3] for s in rig.settled] == [(f"car-{first.decision_id}", "failure", "trouble"),
                                            (f"car-{last.decision_id}", "void", "roam_ended")]


def test_kev_reads_the_trouble_of_a_step_that_ended_at_a_blur():
    async def go():
        rig = MapRig()
        await rig.look(A)
        blur(rig)
        await rig.look(A)
        await rig.drive(60, 160, trouble=True)
        blur(rig, False)
        await rig.look(A)
        await rig.look(A)
        return rig

    body = [b for b in run(go()).world.kev_bodies if kev_mod.QUESTION_ID in b["questions"]][-1]
    assert "driven this way from here 1 time, trouble 1" in str(body)


@pytest.mark.parametrize("case, counted", [("vision_down", True), ("bad_embedding", True), ("refused", True), ("map_ended", False)])
def test_the_counts_of_blurred_looks_are_the_rebuilt_ones_on_every_path(case, counted):
    async def go():
        rig = MapRig()
        first = await rig.look(A)
        blur(rig)
        if case == "vision_down":
            async def down(sha):
                raise StageError("caption: down")
            rig.svc.planner.deps.caption = down
        if case == "refused":
            rig.keeper.refusals["r"] = Refusal("r", tuple(C), MODEL)
        if case == "map_ended":
            rig.keeper.minutes = 0.0001
            rig.clock.t += 60
        second = await rig.look([0.0, 0.0, 0.0] if case == "bad_embedding" else C if case == "refused" else A)
        await rig.drive(60, 160, trouble=True)
        await rig.done()
        return rig, first, second

    rig, first, second = run(go())
    again = rebuild(rig.rows(), [s.model_dump(mode="json") for s in rig.segments])
    want = {(first.place_id, "left"): [1, 1]} if counted else {}
    assert rig.keeper.routes.into_blur == again.into_blur == want
    assert (second.look_sha256, second.caption, second.place_id) == (None,) * 3
    if counted:
        assert [s[1:3] for s in rig.settled] == [("failure", "trouble")]
