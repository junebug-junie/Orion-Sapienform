"""One look-and-choose step of the planner, and the roam it belongs to.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md ("The planner").

A step: fetch the car's newest frame and free-floor reading, store the frame
as a percept, detect, caption and embed it (side by side), fold it into the
place memory, build the options, ask Kev, and turn Kev's choice into a steer.

Every step ends in one BodyRoamDecisionV1. When a stage fails, the decision is
chosen_by=reflex_only with the reason and NO steer: the Pi keeps driving by its
own reflex. The planner never picks a direction itself.

    outcome      what failed                              options in the decision
    no_frame     the Pi gave no fresh frame or /nav       hold only
    vision_down  percept store, detect, caption or embed  from /nav alone (no things, no novelty)
    kev_down     Kev was unreachable or off contract      the full options
    stale_roam   the roam's status is too old or over     what was built so far
    intent_changed  the roam was re-aimed during the step  the full options (made for the old intent)
    frame_too_old   the frame is too old to steer from     the full options
    chose        nothing                                  the full options

A step is about one frame and one intent: both are taken at its start, and both
are checked again just before the steer. The row's intent is the one the
options and Kev's question were made for.

timings_ms holds one entry per stage that finished. A stage that is missing
from it is the one that failed. save_place is there only when the place was
confirmed in its table in time: a row without it was not confirmed, and a slow save can still land later. A frame_too_old row also holds frame_age: how
old the frame was when the steer would have been sent.

The house map (map_keeper.py) says what a look may leave behind. A look of a place Orion refused is chosen from the
free floor alone, and its row and the picture store keep nothing of it. So does a look nobody could check.

This module does no I/O of its own: the service passes in the calls (deps).
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional, Sequence

from orion.embodiment.roam import kev as kev_mod
from orion.embodiment.roam.options import Detection, build_options, names_target
from orion.embodiment.roam.places import Place
from orion.schemas.physical_body_roam import (
    BodyRoamDecisionV1,
    BodyRoamOptionV1,
    PhysicalBodyRoamRequestV1,
    PhysicalBodyRoamStatusV1,
)

from app.clients import Frame, Look, Nav, StageError
from app.map_keeper import MapKeeper

logger = logging.getLogger("orion-body-roam.planner")

SOURCE_CONTROLLER = "orion-body-roam"
ACTIVE_PHASES = frozenset({"cruising", "avoiding", "escaping", "holding"})
# A picture of a refused place that could not be deleted is tried again after these. Else it goes by itself in an hour.
DROP_AGAIN_S = (2.0, 10.0)
TARGET_QUESTION_ID = "intent_target"
TARGET_NONE = "none_of_these"
TARGET_INSTRUCTIONS = (
    "state.intent says what a small robot car is roaming for. "
    "Choose the one thing from the list that the intent asks the car to find or go to. "
    f"Choose {TARGET_NONE} when the intent names no thing on the list."
)


@dataclass
class Deps:
    """The outside calls of one step. Each returns real data or raises StageError."""
    fetch_frame: Callable[[], Awaitable[Frame]]
    fetch_nav: Callable[[], Awaitable[Nav]]
    store_percept: Callable[[bytes], Awaitable[str]]
    detect: Callable[[str, Sequence[str]], Awaitable[Look]]
    caption: Callable[[str], Awaitable[str]]
    embed: Callable[[str], Awaitable[tuple[list[float], str]]]
    ask_kev: Callable[[dict], Awaitable[Any]]
    # Called with the place a view was folded into, to store it. Its failure is logged, never a stage failure.
    save_place: Optional[Callable[[Place], Awaitable[None]]] = None
    # Beside the step, never waited for: keep a frame for the longer time (once its row is stored), and delete one now.
    keep_percept: Optional[Callable[[bytes], Awaitable[None]]] = None
    drop_percept: Optional[Callable[[str], Awaitable[None]]] = None


@dataclass
class Config:
    kev_model: str
    detect_prompts: list[str]
    steer_ttl_s: float = 6.0
    status_max_age_s: float = 5.0
    frame_max_age_ms: int = 1500
    # No steer from a frame older than this. No stage is waited for longer than this either: a later answer is useless.
    steer_frame_max_age_s: float = 5.0
    save_place_timeout_s: float = 1.0
    blocked_free: float = 0.15
    slow_free: float = 0.35
    fast_free: float = 0.8


@dataclass
class RoamView:
    """What the planner knows about the roam it is steering."""
    status: PhysicalBodyRoamStatusV1
    received_mono: float
    correlation_id: Optional[str] = None
    # [decision id, the choice, did the car get stuck under it], oldest first.
    choices: deque = field(default_factory=lambda: deque(maxlen=kev_mod.RECENT_CHOICES_KEPT))
    # The detector word Kev says the intent names, per intent wording. None value: Kev said none, or did not answer.
    target_terms: dict[str, Optional[str]] = field(default_factory=dict)

    @property
    def roam_id(self) -> str:
        return str(self.status.roam_id)

    @property
    def intent(self) -> str:
        return str(self.status.intent or "").strip()

    def active(self) -> bool:
        return bool(self.status.roam_id) and self.status.phase in ACTIVE_PHASES

    def take_status(self, status: PhysicalBodyRoamStatusV1, mono: float) -> None:
        """The roam's newest status. The Pi names every decision that got the car stuck in this roam: only it knows which
        one was in force when the trouble began. Those choices are marked, so Kev is told which ways did not work. An
        older Pi names none, and then nothing is marked. A named decision this planner does not hold (it restarted, or
        made it more than RECENT_CHOICES_KEPT choices ago) is logged; the segment's "stuck_choice" event has it."""
        new = [d for d in status.stuck_decision_ids if d not in self.status.stuck_decision_ids]
        for c in self.choices:
            if c[0] in status.stuck_decision_ids:
                c[2] = True
        unknown = [d for d in new if all(c[0] != d for c in self.choices)]
        if unknown:
            logger.warning("roam_stuck_choice_unknown roam_id=%s decision_ids=%s", status.roam_id, ",".join(unknown))
        self.status, self.received_mono = status, mono

    def chose(self, decision_id: str, choice: str) -> None:
        self.choices.append([decision_id, choice, False])

    @property
    def recent_choices(self) -> list[str]:
        """What Kev reads: the last choices, each marked when the car got stuck under it."""
        return [c + (kev_mod.GOT_STUCK if stuck else "") for _, c, stuck in self.choices]

    def age_s(self, mono: float) -> float:
        return mono - self.received_mono


@dataclass
class StepResult:
    decision: BodyRoamDecisionV1
    steer: Optional[PhysicalBodyRoamRequestV1]
    # The frame, when the map may keep it longer. The service asks for that once the row is in the database: a picture
    # without a row is one that Orion could not find to forget it.
    picture: Optional[bytes] = None


def frame_age_ms(frame: Frame, nav: Nav) -> Optional[float]:
    """Age of the older of the two readings when the Pi answered, or None when /nav had no frame.
    Both stamps are the Pi's own frame times, so the two hosts' clocks are never compared."""
    if nav.frame_age_ms is None:
        return None
    behind_s = (nav.ts - frame.taken_at).total_seconds() if nav.ts is not None and frame.taken_at is not None else 0.0
    return float(nav.frame_age_ms) + max(0.0, behind_s) * 1000.0


def _hold_only() -> list[BodyRoamOptionV1]:
    return [BodyRoamOptionV1(option_id="hold", summary="stop and stay here")]


def build_target_request(*, model: str, intent: str, vocabulary: Sequence[str]) -> dict[str, Any]:
    """Ask Kev which detector word the intent names. A choice among the detector's own words."""
    criteria = {w: f"the intent asks for a {w}" for w in vocabulary}
    criteria[TARGET_NONE] = "the intent names nothing on this list"
    return {"model": model, "state": {"intent": intent},
            "questions": {TARGET_QUESTION_ID: {"type": "choice", "instructions": TARGET_INSTRUCTIONS,
                                               "criteria": criteria}}}


def parse_target_answer(payload: Any, vocabulary: Sequence[str]) -> Optional[str]:
    """The detector word Kev picked, or None for "none of these". Raises KevOffContract otherwise."""
    try:
        choice = payload["answers"][TARGET_QUESTION_ID]["choice"]
    except (KeyError, TypeError) as exc:
        raise kev_mod.KevOffContract(f"no answer for {TARGET_QUESTION_ID}") from exc
    if choice == TARGET_NONE:
        return None
    if isinstance(choice, str) and choice in vocabulary:
        return choice
    raise kev_mod.KevOffContract(f"target {choice!r} is not on the list")


def with_history(options: list[BodyRoamOptionV1], keeper: MapKeeper) -> list[BodyRoamOptionV1]:
    """Add what the map counted on each way out of here: tries and trouble, never a prediction."""
    out = []
    for o in options:
        line = keeper.history(o.option_id)
        out.append(o if line is None else o.model_copy(update={"summary": f"{o.summary}; {line}"[:400]}))
    return out


def mark_targets(options: list[BodyRoamOptionV1], detections: Sequence[Detection], image_width: float,
                 target_term: Optional[str]) -> list[BodyRoamOptionV1]:
    """Also mark an option as holding the target when Kev's target word was detected in it."""
    if not target_term:
        return options
    from orion.embodiment.roam.options import third_of_box

    sides = {third_of_box(d.box, image_width) for d in detections if d.label.strip().lower() == target_term.lower()}
    out = []
    for o in options:
        if o.option_id in sides and not o.holds_target:
            o = o.model_copy(update={"holds_target": True,
                                     "summary": (o.summary + "; what the intent names is here")[:400]})
        out.append(o)
    return out


class Planner:
    def __init__(self, *, deps: Deps, config: Config, keeper: MapKeeper,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 mono: Callable[[], float] = time.monotonic,
                 new_id: Callable[[], str] = lambda: uuid.uuid4().hex,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self._sleep = sleep
        self.deps, self.cfg, self.keeper = deps, config, keeper
        self._now, self._mono, self._new_id = now, mono, new_id
        # Attempts since start, in /health. Every step tries to save its place, so a failed one is tried again.
        self.place_saves_ok = self.place_saves_failed = 0
        # Frames kept longer, deleted because Orion refused the place, and calls for either that failed.
        self.pictures = {"kept": 0, "dropped": 0, "failed": 0}
        self._beside: set[asyncio.Task] = set()

    # ------------------------------------------------------------ helpers
    def _picture(self, what: str, call: Callable[[], Awaitable[None]], again: Sequence[float] = ()) -> None:
        async def go() -> None:
            for wait in (*again, None):
                try:
                    await call()
                    self.pictures[what] += 1
                    return
                except Exception as exc:  # noqa: BLE001 - the store drops every picture after an hour anyway
                    logger.warning("roam_picture_not_%s err=%s", what, f"{type(exc).__name__}: {exc}"[:200])
                if wait is not None:
                    await self._sleep(wait)
            self.pictures["failed"] += 1
        task = asyncio.create_task(go())
        self._beside.add(task)
        task.add_done_callback(self._beside.discard)

    def keep(self, jpeg: bytes) -> None:
        """Ask the picture store for the longer time."""
        if self.deps.keep_percept is not None:
            self._picture("kept", lambda: self.deps.keep_percept(jpeg))

    @property
    def pictures_moving(self) -> bool:
        """A picture is being kept or deleted right now."""
        return bool(self._beside)

    async def settle_pictures(self) -> None:
        """Wait for the picture calls beside the steps."""
        await asyncio.gather(*self._beside)

    def _decision(self, roam: RoamView, *, decision_id: str, intent: str, options: list[BodyRoamOptionV1], outcome: str, timings: dict[str, float],
                  look_sha: Optional[str] = None, look_taken_at: Optional[datetime] = None,
                  caption: Optional[str] = None, place_id: Optional[str] = None,
                  place_is_new: Optional[bool] = None, choice: Optional[kev_mod.KevChoice] = None,
                  steer: Optional[kev_mod.Steer] = None, kev_latency_ms: Optional[float] = None,
                  **map_fields: Any) -> BodyRoamDecisionV1:
        return BodyRoamDecisionV1(
            decision_id=decision_id, roam_id=roam.roam_id,
            correlation_id=roam.correlation_id or roam.roam_id, decided_at=self._now(), intent=intent,
            look_sha256=look_sha, look_taken_at=look_taken_at, caption=caption[:600] if caption else None,
            place_id=place_id, place_is_new=place_is_new, options=options,
            chosen_by="kev" if choice is not None else "reflex_only",
            chosen=choice.choice if choice is not None else None,
            probabilities=dict(choice.probabilities) if choice is not None else {},
            kev_latency_ms=kev_latency_ms,
            bias=steer.bias if steer is not None else None, pace=steer.pace if steer is not None else None,
            outcome=outcome, timings_ms={k: round(v, 1) for k, v in timings.items()},
            # Every row of a roam says whether the map was writing: that is how the end is told once.
            map_state=self.keeper.row_state(roam.roam_id), **map_fields)

    async def _in_time(self, name: str, call: Awaitable[Any]) -> Any:
        """Wait for one outside call, never longer than a frame can still be steered from. The HTTP
        timeouts count each read, not the whole answer, so a slow drip would otherwise never end."""
        limit = self.cfg.steer_frame_max_age_s
        try:
            return await asyncio.wait_for(call, limit)
        except asyncio.TimeoutError as exc:
            raise StageError(f"{name}: no answer within {limit:g} s") from exc

    async def _timed(self, name: str, timings: dict[str, float], call: Awaitable[Any]) -> Any:
        t0 = self._mono()
        result = await self._in_time(name, call)
        timings[name] = (self._mono() - t0) * 1000.0
        return result

    async def _target_term(self, roam: RoamView, intent: str) -> Optional[str]:
        """Kev's pick of the detector word the intent names. Asked once per intent wording.
        No answer is stored as no target; the step goes on."""
        if intent in roam.target_terms:
            return roam.target_terms[intent]
        vocab = self.cfg.detect_prompts
        try:
            payload = await self._in_time("target", self.deps.ask_kev(
                build_target_request(model=self.cfg.kev_model, intent=intent, vocabulary=vocab)))
            term = parse_target_answer(payload, vocab)
        except (StageError, kev_mod.KevOffContract) as exc:
            logger.warning("roam_target_unknown roam_id=%s err=%s", roam.roam_id, str(exc)[:200])
            return None  # not cached: asked again on the next step
        roam.target_terms[intent] = term
        return term

    def fresh(self, roam: RoamView) -> bool:
        return roam.active() and roam.age_s(self._mono()) <= self.cfg.status_max_age_s

    # ------------------------------------------------------------ the step
    async def step(self, roam: RoamView, *, current: Callable[[], Optional[RoamView]]) -> StepResult:
        """One plan step for this roam. current() returns the roam's newest view at the moment it is
        called (None when the roam is gone): it is read again just before a steer is sent."""
        timings: dict[str, float] = {}
        # A new status replaces roam.status in place while the step runs. The step keeps the intent it began with.
        intent = roam.intent
        decision_id = f"brd-{self._new_id()}"
        if not self.fresh(roam):
            return StepResult(self._decision(roam, decision_id=decision_id, intent=intent, options=_hold_only(), outcome="stale_roam",
                                             timings=timings), None)

        # May the map write in this roam? Asked once, at most a second, before the frame is taken.
        await self.keeper.begin(roam.roam_id)

        # 1. The car's frame and free floor, side by side.
        try:
            fetched_at = self._mono()
            frame, nav = await self._in_time("fetch", asyncio.gather(self.deps.fetch_frame(), self.deps.fetch_nav()))
            timings["fetch"] = (self._mono() - fetched_at) * 1000.0
            age_ms = frame_age_ms(frame, nav)
            if age_ms is None or age_ms > self.cfg.frame_max_age_ms:
                raise StageError(f"frame is {age_ms} ms old")
        except StageError as exc:
            logger.warning("roam_step_no_frame roam_id=%s err=%s", roam.roam_id, str(exc)[:200])
            timings.pop("fetch", None)
            return StepResult(self._decision(roam, decision_id=decision_id, intent=intent, options=_hold_only(), outcome="no_frame",
                                             timings=timings), None)

        nav_only = build_options(free=nav.free, detections=[], image_width=1.0, novelty=None, place_visits=None,
                                 intent=intent, blocked_free=self.cfg.blocked_free, close_up=nav.close_up)

        # 2. Store the frame, then detect, caption and embed it side by side.
        sha: Optional[str] = None
        try:
            sha = await self._timed("store", timings, self.deps.store_percept(frame.jpeg))
            prompts = list(self.cfg.detect_prompts)
            if intent and intent not in prompts:
                prompts.append(intent)
            look, caption, (vector, model), target_term = await asyncio.gather(
                self._timed("detect", timings, self.deps.detect(sha, prompts)),
                self._timed("caption", timings, self.deps.caption(sha)),
                self._timed("embed", timings, self.deps.embed(sha)),
                self._target_term(roam, intent))
        except StageError as exc:
            logger.warning("roam_step_vision_down roam_id=%s err=%s", roam.roam_id, str(exc)[:200])
            self.keeper.no_place(decision_id, frame.taken_at)
            # Nobody compared this look with the refusals. While there is one, its row keeps no picture address.
            sha = sha if self.keeper.unchecked_look_may_be_named else None
            return StepResult(self._decision(roam, decision_id=decision_id, intent=intent, options=nav_only, outcome="vision_down",
                                             timings=timings, look_sha=sha, look_taken_at=frame.taken_at), None)

        # 3. Place memory. Orion's refusals first: what they refused is not remembered, described or kept.
        where = None
        try:
            refused = self.keeper.refused(vector, model)
            if refused is False and not nav.close_up:
                seen, where = self.keeper.look(vector, decision_id=decision_id, model=model, taken_at=frame.taken_at,
                                               caption=caption, look_sha256=sha)
        except ValueError as exc:
            logger.warning("roam_step_bad_embedding roam_id=%s err=%s", roam.roam_id, str(exc)[:200])
            timings.pop("embed", None)
            self.keeper.no_place(decision_id, frame.taken_at)
            clear = self.keeper.unchecked_look_may_be_named
            return StepResult(self._decision(roam, decision_id=decision_id, intent=intent, options=nav_only, outcome="vision_down",
                                             timings=timings, look_sha=sha if clear else None, look_taken_at=frame.taken_at,
                                             caption=caption if clear else None), None)
        if refused is not False:
            self.keeper.no_place(decision_id, frame.taken_at)
            if refused:
                if self.deps.drop_percept is not None:
                    self._picture("dropped", lambda: self.deps.drop_percept(sha), DROP_AGAIN_S)
            else:
                logger.warning("roam_look_not_checked roam_id=%s why=%s", roam.roam_id,
                               "refusal_of_another_model" if self.keeper.known else "refusals_unknown")
            return await self._choose(roam, current=current, decision_id=decision_id, intent=intent, options=nav_only,
                                      timings=timings, age_ms=age_ms, fetched_at=fetched_at, caption=None, place=None,
                                      place_is_new=None, row=dict(look_taken_at=frame.taken_at,
                                                                  place_refused=True if refused else None))
        if nav.close_up:
            # One blurred surface at the nose is a view of no place: it makes none and joins none. What it was of cannot
            # be compared with the refusals either, so it is described only while nothing is refused.
            self.keeper.no_place(decision_id, frame.taken_at)
            clear = self.keeper.unchecked_look_may_be_named
            options = nav_only
            if clear:
                options = mark_targets(build_options(
                    free=nav.free, detections=look.detections, image_width=look.image_width, novelty=None, place_visits=None,
                    intent=intent, blocked_free=self.cfg.blocked_free, close_up=True), look.detections, look.image_width,
                    target_term)
            return await self._choose(roam, current=current, decision_id=decision_id, intent=intent, options=options,
                                      timings=timings, age_ms=age_ms, fetched_at=fetched_at, caption=caption if clear else None,
                                      place=None, place_is_new=None,
                                      row=dict(look_taken_at=frame.taken_at, look_sha=sha if clear else None,
                                               caption=caption if clear else None))
        if self.deps.save_place is not None:
            try:
                save_from = self._mono()
                await asyncio.wait_for(self.deps.save_place(seen.place), self.cfg.save_place_timeout_s)
                timings["save_place"] = (self._mono() - save_from) * 1000.0
                self.place_saves_ok += 1
            except Exception as exc:  # noqa: BLE001 - the place stays in memory; the store is told again next visit
                self.place_saves_failed += 1
                # Never which place: Orion can forget it, and a log line stays. SQLAlchemy puts the row in its message.
                logger.warning("roam_place_not_saved err=%s", type(getattr(exc, "orig", None) or exc).__name__)

        # 4. Options.
        options = build_options(free=nav.free, detections=look.detections, image_width=look.image_width,
                                novelty=seen.novelty, place_visits=seen.place.visits, intent=intent,
                                blocked_free=self.cfg.blocked_free, close_up=nav.close_up)
        options = mark_targets(options, look.detections, look.image_width, target_term)
        row: dict[str, Any] = dict(look_sha=sha, look_taken_at=frame.taken_at, caption=caption,
                                   place_id=seen.place.place_id, place_is_new=seen.is_new,
                                   # Compared with every refusal. Empty: nobody could compare it, or the map is off.
                                   place_refused=False if self.keeper.row_state(roam.roam_id) is not None else None)
        if where is not None:
            options = with_history(options, self.keeper)
            # The guess is made here, before Kev is asked and before any steer.
            row.update(look_embedding=[round(float(x), 6) for x in vector], embedding_model=model, belief=where.belief,
                       place_sure=where.sure, route_guess=self.keeper.guess([o.option_id for o in options]) or None)
        result = await self._choose(roam, current=current, decision_id=decision_id, intent=intent, options=options,
                                    timings=timings, age_ms=age_ms, fetched_at=fetched_at, caption=caption, place=seen.place,
                                    place_is_new=seen.is_new, row=row)
        result.picture = frame.jpeg if where is not None else None
        return result

    async def _choose(self, roam: RoamView, *, current: Callable[[], Optional[RoamView]], decision_id: str, intent: str,
                      options: list[BodyRoamOptionV1], timings: dict[str, float], age_ms: float, fetched_at: float,
                      caption: Optional[str], place: Optional[Place], place_is_new: Optional[bool],
                      row: dict[str, Any]) -> StepResult:
        """Ask Kev, then steer when the roam and the frame are still good. row: what the decision says of the look."""

        # 5. Kev chooses.
        started = roam.status.started_at
        body = kev_mod.build_kev_request(
            model=self.cfg.kev_model, intent=intent, options=options, caption=caption, place_is_new=place_is_new,
            place_visits=place.visits if place is not None else None, recent_choices=roam.recent_choices,
            seconds_roaming=(self._now() - started).total_seconds() if started is not None else None)
        try:
            t0 = self._mono()
            payload = await self._in_time("kev", self.deps.ask_kev(body))
            choice = kev_mod.parse_kev_answer(payload, options)
            timings["kev"] = (self._mono() - t0) * 1000.0
        except (StageError, kev_mod.KevOffContract) as exc:
            logger.warning("roam_step_kev_down roam_id=%s err=%s", roam.roam_id, str(exc)[:200])
            return StepResult(self._decision(roam, decision_id=decision_id, intent=intent, options=options, outcome="kev_down", timings=timings, **row),
                              None)
        latency = payload.get("latency_ms") if isinstance(payload, dict) else None
        latency = float(latency) if isinstance(latency, (int, float)) and not isinstance(latency, bool) else timings["kev"]

        # 6. The steer. The roam and the frame are checked again: the roam may have ended or been re-aimed, and
        # the frame may have grown old, while the models ran.
        newest = current()
        too_late: Optional[str] = None
        if newest is None or newest.roam_id != roam.roam_id or not self.fresh(newest):
            too_late = "stale_roam"
        elif newest.intent != intent:
            too_late = "intent_changed"
        else:
            # Counted from before the fetch, so the Pi's answer time is in it.
            age_ms += (self._mono() - fetched_at) * 1000.0
            if age_ms > self.cfg.steer_frame_max_age_s * 1000.0:
                too_late = "frame_too_old"
                timings["frame_age"] = age_ms
        if too_late is not None:
            logger.warning("roam_step_no_steer roam_id=%s why=%s frame_age_ms=%.0f", roam.roam_id, too_late, age_ms)
            return StepResult(self._decision(roam, decision_id=decision_id, intent=intent, options=options, outcome=too_late, timings=timings, **row),
                              None)
        steer = kev_mod.steer_for(choice.choice, options, slow_free=self.cfg.slow_free, fast_free=self.cfg.fast_free)
        decision = self._decision(roam, decision_id=decision_id, intent=intent, options=options, outcome="chose", timings=timings, choice=choice,
                                  steer=steer, kev_latency_ms=latency, **row)
        request = PhysicalBodyRoamRequestV1(
            request_id=f"steer-{self._new_id()}", correlation_id=decision.correlation_id, op="steer",
            chooser="planner", source_controller=SOURCE_CONTROLLER, roam_id=roam.roam_id, bias=steer.bias,
            pace=steer.pace, steer_ttl_s=self.cfg.steer_ttl_s, decision_id=decision.decision_id,
            requested_at=self._now())
        roam.chose(decision.decision_id, choice.choice)
        return StepResult(decision, request)
