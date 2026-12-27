"""The planner loop with a fake Pi, fake vision and a fake Kev: the happy path and each failure outcome.

What is checked is what goes out on the bus: the steer (or none) and the decision row.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.clients import Frame, Look, Nav, StageError
from app.planner import TARGET_NONE, TARGET_QUESTION_ID, Config, Deps, Planner
from app.service import DECISION_CHANNEL, REQUEST_CHANNEL, RoamService
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.embodiment.roam import kev as kev_mod
from orion.embodiment.roam.options import Detection
from orion.embodiment.roam.places import PlaceMemory
from orion.schemas.physical_body_roam import (
    BodyRoamDecisionV1,
    PhysicalBodyRoamRequestV1,
    PhysicalBodyRoamSegmentV1,
    PhysicalBodyRoamStatusV1,
    PhysicalBodyRoamSteerV1,
)

T0 = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
SHA = "ab" * 32
FREE = [0.9, 0.8, 0.7, 0.6, 0.6, 0.6, 0.2, 0.1, 0.0]
VOCAB = ["person", "door", "chair"]


class Clock:
    def __init__(self):
        self.t = 100.0

    def mono(self):
        return self.t

    def now(self):
        return T0 + timedelta(seconds=self.t - 100.0)


class World:
    """The fake Pi, vision hosts and Kev. Set a field to an exception to make that stage fail."""

    def __init__(self, clock):
        self.clock = clock
        self.frame = Frame(jpeg=b"\xff\xd8jpeg", taken_at=T0)
        self.nav = Nav(free=list(FREE), frame_age_ms=120, shift_px=1.5, floor_seen=True, ts=T0)
        self.sha = SHA
        self.look = Look(detections=[Detection("door", 0.8, (20, 100, 120, 400)),
                                     Detection("chair", 0.6, (280, 200, 360, 400))], image_width=640)
        self.caption = "a hallway with a door on the left"
        self.embedding = ([1.0, 0.0, 0.0], "siglip-test")
        self.kev_choice = "left"
        self.kev_target = "door"
        self.kev_error = None
        self.calls: list[str] = []
        self.kev_bodies: list[dict] = []
        self.detect_prompts: list[list[str]] = []
        self.saved_places: list = []
        self.on_kev = None  # a hook run while "Kev thinks"
        self.on_caption = None  # the same, while the caption model works

    async def _give(self, name, value):
        self.calls.append(name)
        self.clock.t += 0.1
        if isinstance(value, Exception):
            raise value
        return value

    async def fetch_frame(self):
        return await self._give("frame", self.frame)

    async def fetch_nav(self):
        return await self._give("nav", self.nav)

    async def store_percept(self, jpeg):
        assert jpeg == b"\xff\xd8jpeg"
        return await self._give("store", self.sha)

    async def detect(self, sha, prompts):
        self.detect_prompts.append(list(prompts))
        return await self._give("detect", self.look)

    async def caption_(self, sha):
        if self.on_caption is not None:
            self.on_caption()
        return await self._give("caption", self.caption)

    async def embed(self, sha):
        return await self._give("embed", self.embedding)

    async def ask_kev(self, body):
        self.kev_bodies.append(body)
        self.calls.append("kev")
        self.clock.t += 0.3
        if self.kev_error is not None:
            raise self.kev_error
        if TARGET_QUESTION_ID in body["questions"]:
            return {"answers": {TARGET_QUESTION_ID: {"choice": self.kev_target}}}
        if self.on_kev is not None:
            self.on_kev()
        return {"answers": {kev_mod.QUESTION_ID: {"choice": self.kev_choice, "confidence": 0.7,
                                                  "probabilities": {self.kev_choice: 0.7, "hold": 0.3}}},
                "latency_ms": 280.0}

    async def save_place(self, place):
        self.saved_places.append(place)


def status(phase="cruising", roam_id="roam-1", **over) -> PhysicalBodyRoamStatusV1:
    base = dict(event_id="e1", observed_at=T0, lease_id="window:juniper:1", roam_id=roam_id, phase=phase,
                started_by="orion", intent="find the door", started_at=T0 - timedelta(seconds=30))
    base.update(over)
    return PhysicalBodyRoamStatusV1(**base)


def env(model) -> BaseEnvelope:
    return BaseEnvelope(kind=model.kind, source=ServiceRef(name="orion-body-runtime", node="hermes"),
                        payload=model.model_dump(mode="json"))


class Rig:
    def __init__(self, *, enabled=True, learn=None):
        self.clock = Clock()
        self.world = World(self.clock)
        self.sent: list[tuple[str, BaseEnvelope]] = []
        self.places = PlaceMemory(threshold=0.25)
        ids = iter(f"id{n}" for n in range(1000))
        planner = Planner(
            deps=Deps(fetch_frame=self.world.fetch_frame, fetch_nav=self.world.fetch_nav,
                      store_percept=self.world.store_percept, detect=self.world.detect,
                      caption=self.world.caption_, embed=self.world.embed, ask_kev=self.world.ask_kev,
                      save_place=self.world.save_place),
            config=Config(kev_model="kev-test", detect_prompts=list(VOCAB)), places=self.places,
            now=self.clock.now, mono=self.clock.mono, new_id=lambda: next(ids))

        async def publish(channel, msg):
            self.sent.append((channel, msg))

        async def no_sleep(_):
            return None

        self.svc = RoamService(planner=planner, publish=publish, source=ServiceRef(name="orion-body-roam"),
                               enabled=enabled, period_s=3.0, learn=learn, learn_delay_s=0.0,
                               mono=self.clock.mono, sleep=no_sleep)

    def steers(self) -> list[PhysicalBodyRoamRequestV1]:
        return [PhysicalBodyRoamRequestV1.model_validate(m.payload) for ch, m in self.sent if ch == REQUEST_CHANNEL]

    def decisions(self) -> list[BodyRoamDecisionV1]:
        return [BodyRoamDecisionV1.model_validate(m.payload) for ch, m in self.sent if ch == DECISION_CHANNEL]


async def started(rig: Rig, **over) -> Rig:
    await rig.svc.on_envelope(env(status(**over)))
    return rig


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ the happy path
def test_a_step_looks_asks_kev_steers_and_stores_the_decision():
    async def go():
        rig = await started(Rig())
        await rig.svc.tick()
        return rig

    rig = run(go())
    (steer,), (d,) = rig.steers(), rig.decisions()
    # The steer: Kev chose left; the floor on the left is 0.8, so cruise.
    assert (steer.op, steer.chooser, steer.source_controller) == ("steer", "planner", "orion-body-roam")
    assert (steer.roam_id, steer.bias, steer.pace, steer.steer_ttl_s) == ("roam-1", -0.7, "cruise", 6.0)
    assert steer.decision_id == d.decision_id
    # The steer goes out before the decision row.
    assert [ch for ch, _ in rig.sent] == [REQUEST_CHANNEL, DECISION_CHANNEL]
    # The decision: what was seen, the options, the choice.
    assert (d.chosen_by, d.chosen, d.bias, d.pace, d.outcome) == ("kev", "left", -0.7, "cruise", "chose")
    assert d.look_sha256 == SHA and d.look_taken_at == T0 and d.caption == "a hallway with a door on the left"
    assert d.place_is_new is True and d.place_id == rig.places.places()[0].place_id
    assert d.intent == "find the door" and d.roam_id == "roam-1" and d.kev_latency_ms == 280.0
    assert d.probabilities == {"left": 0.7, "hold": 0.3}
    opts = {o.option_id: o for o in d.options}
    assert list(opts) == ["left", "ahead", "right", "hold"]
    assert opts["left"].holds_target and opts["left"].things == ["door"] and opts["ahead"].things == ["chair"]
    assert opts["ahead"].novelty == 1.0  # the first view ever
    assert set(d.timings_ms) == {"fetch", "store", "detect", "caption", "embed", "save_place", "kev"}
    assert (rig.svc.planner.place_saves_ok, rig.svc.planner.place_saves_failed) == (1, 0)
    # The detector got its word list plus the intent. Kev got the real state.
    assert rig.world.detect_prompts == [VOCAB + ["find the door"]]
    choice_body = [b for b in rig.world.kev_bodies if kev_mod.QUESTION_ID in b["questions"]][0]
    assert choice_body["state"]["intent"] == "find the door" and choice_body["state"]["seconds_roaming"] is not None
    assert choice_body["state"]["view"] == "a hallway with a door on the left"
    # The place was handed to the store.
    assert [p.place_id for p in rig.world.saved_places] == [d.place_id]


def test_the_second_look_at_the_same_view_is_a_known_place_and_kev_sees_the_last_choice():
    async def go():
        rig = await started(Rig())
        await rig.svc.tick()
        await rig.svc.on_envelope(env(status()))
        await rig.svc.tick()
        return rig

    rig = run(go())
    d1, d2 = rig.decisions()
    assert d2.place_id == d1.place_id and d2.place_is_new is False
    assert {o.option_id: o for o in d2.options}["ahead"].novelty == 0.0
    bodies = [b for b in rig.world.kev_bodies if kev_mod.QUESTION_ID in b["questions"]]
    assert bodies[0]["state"]["recent_choices"] == [] and bodies[1]["state"]["recent_choices"] == ["left"]
    # The intent's target word is asked once per wording, not on every step.
    assert sum(1 for b in rig.world.kev_bodies if TARGET_QUESTION_ID in b["questions"]) == 1
    assert rig.places.places()[0].visits == 2


def test_a_choice_the_car_had_to_escape_from_is_marked_for_kev():
    """On 2026-12-27 Kev chose "right" four times into the same box: nothing told it the car got stuck."""
    async def go():
        rig = await started(Rig())
        rig.world.kev_choice = "right"
        await rig.svc.on_envelope(env(status(escapes=1)))     # before any choice: nothing to mark
        await rig.svc.tick()
        await rig.svc.on_envelope(env(status(escapes=1)))     # no new escape
        await rig.svc.tick()
        rig.clock.t += 2.0                                    # it drove on that choice, then stood still
        await rig.svc.on_envelope(env(status(phase="escaping", escapes=2)))
        await rig.svc.on_envelope(env(status(phase="escaping", escapes=3)))   # marked once, not twice
        await rig.svc.tick()
        return rig

    bodies = [b for b in run(go()).world.kev_bodies if kev_mod.QUESTION_ID in b["questions"]]
    assert [b["state"]["recent_choices"] for b in bodies] == [[], ["right"], ["right", "right (got stuck)"]]
    assert "got stuck" in bodies[0]["questions"][kev_mod.QUESTION_ID]["instructions"]


def test_the_choice_that_led_into_the_trouble_is_marked_not_the_newest_one():
    """"right" drives into a box; the car turns in place for some seconds, and Kev has already said "left" when the
    escape starts. "left" is the way out: it must not be the one called stuck."""
    async def go():
        rig = await started(Rig())
        rig.world.kev_choice = "right"
        await rig.svc.tick()
        rig.clock.t += 1.0
        await rig.svc.on_envelope(env(status(phase="avoiding")))
        rig.world.kev_choice = "left"
        await rig.svc.tick()
        rig.clock.t += 2.0
        await rig.svc.on_envelope(env(status(phase="escaping", escapes=1)))
        first = list(rig.svc.roam.recent_choices)
        # Cruising again under "left", then a still view: the Pi says stuck 1.5 s after it began.
        await rig.svc.on_envelope(env(status(phase="cruising", escapes=1)))
        rig.clock.t += 5.0
        rig.world.kev_choice = "ahead"
        await rig.svc.on_envelope(env(status(phase="cruising", escapes=1)))
        await rig.svc.tick()
        rig.clock.t += 0.5
        await rig.svc.on_envelope(env(status(phase="escaping", escapes=2)))
        return first, list(rig.svc.roam.recent_choices)

    first, second = run(go())
    assert first == ["right (got stuck)", "left"]
    assert second == ["right (got stuck)", "left (got stuck)", "ahead"]


def test_a_slow_stall_marks_the_choice_it_began_under():
    """The Pi tries two faster speeds before it says stuck: 5 s in which Kev chooses again."""
    async def go():
        rig = await started(Rig())
        rig.world.kev_choice = "right"
        await rig.svc.tick()
        rig.clock.t += 1.0
        await rig.svc.on_envelope(env(status(left=150, right=60, shift_px=3.0)))     # it drives
        rig.clock.t += 1.0
        await rig.svc.on_envelope(env(status(left=150, right=60, shift_px=0.1)))     # it pushes and stands still
        rig.world.kev_choice = "left"
        await rig.svc.tick()
        for shift in (0.2, None, 0.0):
            rig.clock.t += 1.0
            await rig.svc.on_envelope(env(status(left=165, right=165, shift_px=shift)))
        await rig.svc.on_envelope(env(status(phase="escaping", escapes=1)))
        return list(rig.svc.roam.recent_choices)

    assert run(go()) == ["right (got stuck)", "left"]


def test_a_hold_kev_asked_for_is_not_trouble():
    async def go():
        rig = await started(Rig())
        held = PhysicalBodyRoamSteerV1(bias=0.0, pace="hold", received_at=T0, expires_at=T0 + timedelta(seconds=6))
        rig.world.kev_choice = "hold"
        await rig.svc.tick()
        rig.clock.t += 1.0
        await rig.svc.on_envelope(env(status(phase="holding", steer=held)))
        rig.world.kev_choice = "left"
        await rig.svc.tick()
        rig.clock.t += 1.0
        await rig.svc.on_envelope(env(status(phase="avoiding")))
        rig.clock.t += 4.0
        await rig.svc.on_envelope(env(status(phase="escaping", escapes=1)))
        return list(rig.svc.roam.recent_choices)

    assert run(go()) == ["hold", "left (got stuck)"]


def test_kev_names_the_detector_word_the_intent_means():
    async def go():
        rig = Rig()
        rig.world.kev_target = "person"
        rig.world.look = Look(detections=[Detection("person", 0.9, (500, 50, 620, 400))], image_width=640)
        await started(rig, intent="go and find Juniper")
        await rig.svc.tick()
        return rig

    rig = run(go())
    opts = {o.option_id: o for o in rig.decisions()[0].options}
    # "person" is not a word of the intent. Kev said it is what the intent means.
    assert opts["right"].holds_target and not opts["left"].holds_target


def test_no_target_answer_is_no_target_and_the_step_still_runs():
    async def go():
        rig = Rig()
        rig.world.kev_target = TARGET_NONE
        await started(rig, intent="look around")
        await rig.svc.tick()
        return rig

    rig = run(go())
    d = rig.decisions()[0]
    assert d.outcome == "chose" and not any(o.holds_target for o in d.options)


# ------------------------------------------------------------------ each failure: a reflex_only row and NO steer
def _reflex_only(rig: Rig, outcome: str) -> BodyRoamDecisionV1:
    assert rig.steers() == [], "no steer may be sent when a stage failed"
    (d,) = rig.decisions()
    assert (d.chosen_by, d.chosen, d.bias, d.pace, d.outcome) == ("reflex_only", None, None, None, outcome)
    assert d.probabilities == {} and d.kev_latency_ms is None
    return d


@pytest.mark.parametrize("break_it", ["frame", "nav", "old_frame"])
def test_no_frame(break_it):
    async def go():
        rig = await started(Rig())
        if break_it == "frame":
            rig.world.frame = StageError("frame: ConnectTimeout")
        elif break_it == "nav":
            rig.world.nav = StageError("nav: status 503")
        else:
            rig.world.nav = Nav(free=list(FREE), frame_age_ms=4000, shift_px=0.0, floor_seen=True, ts=T0)
        await rig.svc.tick()
        return rig

    rig = run(go())
    d = _reflex_only(rig, "no_frame")
    assert [o.option_id for o in d.options] == ["hold"] and d.look_sha256 is None and d.caption is None
    assert d.timings_ms == {} and "store" not in rig.world.calls and "kev" not in rig.world.calls


@pytest.mark.parametrize("stage", ["store", "detect", "caption", "embed"])
def test_vision_down(stage):
    async def go():
        rig = await started(Rig())
        if stage == "store":
            rig.world.sha = StageError("percept: status 500")
        elif stage == "detect":
            rig.world.look = StageError("detect: ReadTimeout")
        elif stage == "caption":
            rig.world.caption = StageError("caption: no text (queue_full)")
        else:
            rig.world.embedding = StageError("embed: no vector in the answer")
        await rig.svc.tick()
        return rig

    rig = run(go())
    d = _reflex_only(rig, "vision_down")
    # The options come from the Pi's free floor alone: no things, no novelty, no made-up caption.
    opts = {o.option_id: o for o in d.options}
    assert list(opts) == ["left", "ahead", "right", "hold"] and opts["left"].free == pytest.approx(0.8)
    assert all(o.things == [] and o.novelty is None and not o.holds_target for o in d.options)
    assert d.caption is None and d.place_id is None and d.place_is_new is None
    assert stage not in d.timings_ms and "fetch" in d.timings_ms
    assert d.look_sha256 == (None if stage == "store" else SHA)
    assert len(rig.places) == 0 and rig.world.saved_places == []
    assert not any(kev_mod.QUESTION_ID in b["questions"] for b in rig.world.kev_bodies)


def test_an_embedding_of_zeros_is_vision_down_not_a_place():
    async def go():
        rig = await started(Rig())
        rig.world.embedding = ([0.0, 0.0, 0.0], "siglip-test")
        await rig.svc.tick()
        return rig

    rig = run(go())
    _reflex_only(rig, "vision_down")
    assert len(rig.places) == 0


@pytest.mark.parametrize("how", ["unreachable", "off_contract"])
def test_kev_down(how):
    async def go():
        rig = await started(Rig())
        if how == "unreachable":
            rig.world.kev_error = StageError("kev: ConnectError")
        else:
            rig.world.kev_choice = "north"  # not one of the options
        await rig.svc.tick()
        return rig

    rig = run(go())
    d = _reflex_only(rig, "kev_down")
    # Everything that was really seen is kept. Only the choice is missing.
    assert d.caption == "a hallway with a door on the left" and d.look_sha256 == SHA and d.place_is_new is True
    assert {o.option_id for o in d.options} == {"left", "ahead", "right", "hold"}
    assert "kev" not in d.timings_ms and {"fetch", "store", "detect", "caption", "embed"} <= set(d.timings_ms)


def test_a_roam_whose_status_is_older_than_five_seconds_is_never_steered():
    async def go():
        rig = await started(Rig())
        rig.clock.t += 6.0
        await rig.svc.tick()
        first = len(rig.sent)
        await rig.svc.tick()  # still stale: said once, not every period
        return rig, first

    rig, first = run(go())
    d = _reflex_only(rig, "stale_roam")
    assert first == 1 and len(rig.sent) == 1
    assert [o.option_id for o in d.options] == ["hold"] and rig.world.calls == []


def test_a_fresh_status_after_a_stale_one_is_planned_again_and_a_long_silence_drops_the_roam():
    async def go():
        rig = await started(Rig())
        rig.clock.t += 6.0
        await rig.svc.tick()
        await rig.svc.on_envelope(env(status()))
        await rig.svc.tick()
        outcomes = [d.outcome for d in rig.decisions()]
        rig.clock.t += 61.0
        await rig.svc.tick()
        return rig, outcomes

    rig, outcomes = run(go())
    assert outcomes == ["stale_roam", "chose"] and rig.svc.roam is None and len(rig.decisions()) == 2


def test_a_roam_that_ends_while_kev_thinks_gets_no_steer():
    async def go():
        rig = await started(Rig())

        def end_it():
            asyncio.get_event_loop().create_task(
                rig.svc.on_envelope(env(status(phase="ended", ended_reason="stopped_by_juniper"))))
            rig.svc.roam = None  # what on_status does when the ended status lands

        rig.world.on_kev = end_it
        await rig.svc.tick()
        return rig

    rig = run(go())
    d = _reflex_only(rig, "stale_roam")
    assert d.caption is not None  # the look happened; only the steer was held back


# ------------------------------------------------------------------ when the planner does nothing at all
@pytest.mark.parametrize("phase,extra", [("idle", {"roam_id": None}), ("ended", {"ended_reason": "time_up"})])
def test_no_roam_no_step(phase, extra):
    async def go():
        rig = Rig()
        await rig.svc.on_envelope(env(status(phase=phase, **extra)))
        return rig, await rig.svc.tick()

    rig, result = run(go())
    assert result is None and rig.sent == [] and rig.world.calls == []


def test_planner_switch_off_looks_at_nothing_and_steers_nothing():
    async def go():
        rig = await started(Rig(enabled=False))
        return rig, await rig.svc.tick()

    rig, result = run(go())
    assert result is None and rig.sent == [] and rig.world.calls == []


def test_holding_is_still_a_running_roam():
    async def go():
        rig = await started(Rig(), phase="holding")
        rig.world.kev_choice = "hold"
        await rig.svc.tick()
        return rig

    rig = run(go())
    (steer,) = rig.steers()
    assert (steer.bias, steer.pace) == (0.0, "hold")


def test_an_ended_status_stops_the_planning():
    async def go():
        rig = await started(Rig())
        await rig.svc.tick()
        await rig.svc.on_envelope(env(status(phase="ended", ended_reason="time_up")))
        n = len(rig.sent)
        await rig.svc.tick()
        return rig, n

    rig, n = run(go())
    assert rig.svc.roam is None and len(rig.sent) == n == 2


# ------------------------------------------------------------------ segments: the join key and the fit
def segment(**over) -> PhysicalBodyRoamSegmentV1:
    base = dict(segment_id="seg-1", roam_id="roam-1", lease_id="window:juniper:1", seq_no=0, started_by="orion",
                intent="find the door", correlation_id="corr-from-the-verb", started_at=T0,
                ended_at=T0 + timedelta(seconds=20), speed_ceiling=180, trace=[], driven_share=1.0,
                shift_px_total=2.0)
    base.update(over)
    return PhysicalBodyRoamSegmentV1(**base)


def test_decisions_take_the_roams_correlation_id_once_a_segment_names_it():
    async def go():
        rig = await started(Rig())
        await rig.svc.tick()
        await rig.svc.on_envelope(env(segment()))
        await rig.svc.on_envelope(env(status()))
        await rig.svc.tick()
        return rig

    rig = run(go())
    d1, d2 = rig.decisions()
    assert d1.correlation_id == "roam-1" and d2.correlation_id == "corr-from-the-verb"
    assert rig.steers()[1].correlation_id == "corr-from-the-verb"


def test_the_speed_table_is_fitted_once_after_the_last_segment():
    fits = []

    async def learn():
        fits.append(1)
        return "1 segments, 8 samples"

    async def go():
        rig = Rig(learn=learn)
        await rig.svc.on_envelope(env(segment()))                       # not the last: no fit
        assert fits == []
        last = segment(segment_id="seg-2", seq_no=1, roam_ended_reason="time_up")
        await rig.svc.on_envelope(env(last))
        await rig.svc.on_envelope(env(last))                            # an outbox replay: still one fit
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return rig

    rig = run(go())
    assert fits == [1] and rig.svc.last_learn == "1 segments, 8 samples"


def test_a_failed_fit_is_said_not_hidden():
    async def learn():
        raise RuntimeError("no database: no database URL (BODY_ROAM_PG_DSN is empty)")

    async def go():
        rig = Rig(learn=learn)
        await rig.svc.on_envelope(env(segment(roam_ended_reason="stuck")))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return rig

    assert run(go()).svc.last_learn.startswith("fit failed: RuntimeError: no database")


# ------------------------------------------------------------------ the frame and the intent, checked again before the steer
@pytest.mark.parametrize("slow", ["caption", "kev"])
def test_a_frame_that_grew_old_while_a_model_worked_is_not_steered_from(slow):
    async def go():
        rig = await started(Rig())

        def dawdle():
            rig.clock.t += 6.0
            rig.svc.roam.received_mono = rig.clock.t  # the roam's own status stayed fresh

        setattr(rig.world, f"on_{slow}", dawdle)
        await rig.svc.tick()
        return rig

    d = _reflex_only(run(go()), "frame_too_old")
    # The row says how old, and keeps what was seen.
    assert d.timings_ms["frame_age"] > 6000 and d.look_sha256 == SHA and d.caption is not None


def test_a_step_inside_the_frame_limit_still_steers():
    async def go():
        rig = await started(Rig())
        rig.world.on_kev = lambda: setattr(rig.clock, "t", rig.clock.t + 3.0)
        await rig.svc.tick()
        return rig

    assert len(run(go()).steers()) == 1


def test_a_picture_older_than_the_floor_reading_counts_as_old():
    async def go():
        rig = await started(Rig())
        rig.world.frame = Frame(jpeg=b"\xff\xd8jpeg", taken_at=T0 - timedelta(seconds=20))
        await rig.svc.tick()
        return rig

    _reflex_only(run(go()), "no_frame")


def test_an_intent_changed_during_the_step_sends_no_steer_and_the_row_keeps_the_old_intent():
    async def go():
        rig = await started(Rig())

        def re_aim():  # what on_status does: the new status replaces the old one in the same view
            rig.svc.roam.status = status(intent="come back to the desk")

        rig.world.on_caption = re_aim
        await rig.svc.tick()
        return rig

    rig = run(go())
    d = _reflex_only(rig, "intent_changed")
    assert d.intent == "find the door"
    # Every question of the step was about the intent the row names.
    assert {b["state"]["intent"] for b in rig.world.kev_bodies} == {"find the door"}


# ------------------------------------------------------------------ nothing is waited for without an end
async def _hang(*_):
    await asyncio.sleep(3600)


def test_a_place_save_that_hangs_does_not_hold_the_steer():
    async def go():
        rig = await started(Rig())
        rig.svc.planner.deps.save_place = _hang
        rig.svc.planner.cfg.save_place_timeout_s = 0.02
        await asyncio.wait_for(rig.svc.tick(), 2.0)
        return rig

    assert len(run(go()).steers()) == 1


@pytest.mark.parametrize("dep,outcome", [("fetch_nav", "no_frame"), ("store_percept", "vision_down"),
                                         ("embed", "vision_down"), ("ask_kev", "kev_down")])
def test_a_stage_that_never_answers_ends_as_that_stages_failure(dep, outcome):
    async def go():
        rig = await started(Rig())
        rig.svc.planner.cfg.steer_frame_max_age_s = 0.05
        setattr(rig.svc.planner.deps, dep, _hang)
        await asyncio.wait_for(rig.svc.tick(), 2.0)
        return rig

    _reflex_only(run(go()), outcome)


def test_a_steer_the_bus_does_not_confirm_is_not_claimed():
    async def go():
        rig = await started(Rig())
        rig.svc.publish_timeout_s = 0.05
        send = rig.svc.publish

        async def publish(channel, msg):
            await (_hang() if channel == REQUEST_CHANNEL else send(channel, msg))

        rig.svc.publish = publish
        await asyncio.wait_for(rig.svc.tick(), 2.0)
        return rig

    (d,) = run(go()).decisions()
    assert (d.chosen_by, d.chosen, d.bias, d.pace, d.outcome) == ("kev", "left", None, None, "steer_unconfirmed")


def test_a_bus_stuck_longer_than_the_steer_limit_still_gets_the_row():
    """The stall that makes a steer unconfirmed must not also lose the row that says so."""
    async def go(row_limit):
        rig = await started(Rig())
        rig.svc.publish_timeout_s, rig.svc.decision_timeout_s = 0.05, row_limit
        send = rig.svc.publish

        async def publish(channel, msg):
            await (_hang() if channel == REQUEST_CHANNEL else asyncio.sleep(0.2))
            await send(channel, msg)

        rig.svc.publish = publish
        try:
            await asyncio.wait_for(rig.svc.tick(), 3.0)
        except asyncio.TimeoutError:
            pass
        return rig

    (d,) = run(go(2.0)).decisions()
    assert d.outcome == "steer_unconfirmed"
    lost = run(go(0.05))
    assert lost.decisions() == [] and lost.svc.counts == {"decision_not_sent": 1}


def test_a_place_that_was_not_stored_leaves_no_save_time_in_the_row():
    async def down(_place):
        raise RuntimeError("place store down: no database URL")

    async def go():
        rig = await started(Rig())
        rig.svc.planner.deps.save_place = down
        await rig.svc.tick()
        return rig

    rig = run(go())
    (d,) = rig.decisions()
    assert "save_place" not in d.timings_ms and d.place_is_new is True
    assert (rig.svc.planner.place_saves_ok, rig.svc.planner.place_saves_failed) == (0, 1)  # /health shows it
    assert len(rig.steers()) == 1  # it still steers


@pytest.mark.parametrize("told_after", [0.02, 0.62])
def test_a_stall_the_status_tells_late_blames_the_choice_that_led_there(told_after):
    """The car stops on "right", Kev chooses "left" 0.4 s later, and only then does a status show the still view."""
    async def go():
        rig = await started(Rig())
        rig.world.kev_choice = "right"
        await rig.svc.tick()
        rig.clock.t += 2.0
        await rig.svc.on_envelope(env(status(left=150, right=60, shift_px=3.0)))
        rig.clock.t += 0.5
        rig.world.kev_choice = "left"
        await rig.svc.tick()
        rig.clock.t += told_after
        await rig.svc.on_envelope(env(status(left=150, right=60, shift_px=0.1)))
        rig.clock.t += 1.12 - told_after
        await rig.svc.on_envelope(env(status(phase="escaping", escapes=1, left=-120, right=-120)))
        return list(rig.svc.roam.recent_choices)

    assert run(go()) == ["right (got stuck)", "left"]
