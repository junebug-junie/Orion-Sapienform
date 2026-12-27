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
from orion.embodiment.roam.places import Place, PlaceMemory
from orion.schemas.physical_body_roam import (
    BodyRoamDecisionV1,
    BodyRoamOptionV1,
    PhysicalBodyRoamRequestV1,
    PhysicalBodyRoamStatusV1,
)

from app.clients import Frame, Look, Nav, StageError

logger = logging.getLogger("orion-body-roam.planner")

SOURCE_CONTROLLER = "orion-body-roam"
ACTIVE_PHASES = frozenset({"cruising", "avoiding", "escaping", "holding"})
# The Pi calls a cruising car stuck after this long with a still view (STUCK_AFTER_S in its app/roam.py).
STUCK_AFTER_S = 1.5
# A camera shift under this is a view that does not move (STALL_SHIFT_PX there). The Pi may first try faster speeds for
# some seconds, so an escape can come 5 s after the car stopped moving.
STILL_VIEW_PX = 0.5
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
    # [when it was made (monotonic), the choice, did the car get stuck under it], oldest first.
    choices: deque = field(default_factory=lambda: deque(maxlen=kev_mod.RECENT_CHOICES_KEPT))
    # When the trouble the car is in now began, by its status. None: it drives freely, or holds because it was told to.
    trouble_since: Optional[float] = None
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
        """The roam's newest status. When the car had to escape since the last one, the choice that led it there
        is marked, so Kev is told which way did not work. That is the one in force when the trouble began, not
        the newest: an escape starts up to 4 s after that, and a new choice can fall in between."""
        if status.escapes > self.status.escapes:
            began = self.trouble_since if self.trouble_since is not None else mono - STUCK_AFTER_S
            if self.status.phase == "cruising":   # the view was still this long before; a status can tell it later
                began = min(began, mono - STUCK_AFTER_S)
            led_there = [c for c in self.choices if c[0] <= began]
            if led_there:
                led_there[-1][2] = True
        if not self._in_trouble(status):
            self.trouble_since = None
        elif self.trouble_since is None:
            self.trouble_since = mono
        self.status, self.received_mono = status, mono

    def _in_trouble(self, status: PhysicalBodyRoamStatusV1) -> bool:
        if status.phase == "avoiding":
            return True
        if status.phase == "holding":
            return not (status.steer is not None and status.steer.pace == "hold")
        if status.phase != "cruising" or not (status.left or status.right):
            return False
        if status.shift_px is None:      # not measured: a car that stood still a second ago still counts as still
            return self.status.phase == "cruising" and self.trouble_since is not None
        return status.shift_px < STILL_VIEW_PX   # told to drive, and the view does not move

    def chose(self, choice: str, mono: float) -> None:
        self.choices.append([mono, choice, False])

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
    def __init__(self, *, deps: Deps, config: Config, places: PlaceMemory,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 mono: Callable[[], float] = time.monotonic,
                 new_id: Callable[[], str] = lambda: uuid.uuid4().hex) -> None:
        self.deps, self.cfg, self.places = deps, config, places
        self._now, self._mono, self._new_id = now, mono, new_id
        # Attempts since start, in /health. Every step tries to save its place, so a failed one is tried again.
        self.place_saves_ok = self.place_saves_failed = 0

    # ------------------------------------------------------------ helpers
    def _decision(self, roam: RoamView, *, intent: str, options: list[BodyRoamOptionV1], outcome: str, timings: dict[str, float],
                  look_sha: Optional[str] = None, look_taken_at: Optional[datetime] = None,
                  caption: Optional[str] = None, place_id: Optional[str] = None,
                  place_is_new: Optional[bool] = None, choice: Optional[kev_mod.KevChoice] = None,
                  steer: Optional[kev_mod.Steer] = None, kev_latency_ms: Optional[float] = None) -> BodyRoamDecisionV1:
        return BodyRoamDecisionV1(
            decision_id=f"brd-{self._new_id()}", roam_id=roam.roam_id,
            correlation_id=roam.correlation_id or roam.roam_id, decided_at=self._now(), intent=intent,
            look_sha256=look_sha, look_taken_at=look_taken_at, caption=caption[:600] if caption else None,
            place_id=place_id, place_is_new=place_is_new, options=options,
            chosen_by="kev" if choice is not None else "reflex_only",
            chosen=choice.choice if choice is not None else None,
            probabilities=dict(choice.probabilities) if choice is not None else {},
            kev_latency_ms=kev_latency_ms,
            bias=steer.bias if steer is not None else None, pace=steer.pace if steer is not None else None,
            outcome=outcome, timings_ms={k: round(v, 1) for k, v in timings.items()})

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
        if not self.fresh(roam):
            return StepResult(self._decision(roam, intent=intent, options=_hold_only(), outcome="stale_roam",
                                             timings=timings), None)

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
            return StepResult(self._decision(roam, intent=intent, options=_hold_only(), outcome="no_frame",
                                             timings=timings), None)

        nav_only = build_options(free=nav.free, detections=[], image_width=1.0, novelty=None, place_visits=None,
                                 intent=intent, blocked_free=self.cfg.blocked_free)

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
            return StepResult(self._decision(roam, intent=intent, options=nav_only, outcome="vision_down",
                                             timings=timings, look_sha=sha, look_taken_at=frame.taken_at), None)

        # 3. Place memory.
        try:
            seen = self.places.observe(vector, model=model, at=self._now(), caption=caption, look_sha256=sha)
        except ValueError as exc:
            logger.warning("roam_step_bad_embedding roam_id=%s err=%s", roam.roam_id, str(exc)[:200])
            timings.pop("embed", None)
            return StepResult(self._decision(roam, intent=intent, options=nav_only, outcome="vision_down",
                                             timings=timings, look_sha=sha, look_taken_at=frame.taken_at, caption=caption), None)
        if self.deps.save_place is not None:
            try:
                save_from = self._mono()
                await asyncio.wait_for(self.deps.save_place(seen.place), self.cfg.save_place_timeout_s)
                timings["save_place"] = (self._mono() - save_from) * 1000.0
                self.place_saves_ok += 1
            except Exception as exc:  # noqa: BLE001 - the place stays in memory; the store is told again next visit
                self.place_saves_failed += 1
                logger.warning("roam_place_not_saved place_id=%s err=%s", seen.place.place_id,
                               f"{type(exc).__name__}: {exc}"[:200])

        # 4. Options.
        options = build_options(free=nav.free, detections=look.detections, image_width=look.image_width,
                                novelty=seen.novelty, place_visits=seen.place.visits, intent=intent,
                                blocked_free=self.cfg.blocked_free)
        options = mark_targets(options, look.detections, look.image_width, target_term)
        seen_kw = dict(intent=intent, look_sha=sha, look_taken_at=frame.taken_at, caption=caption,
                       place_id=seen.place.place_id, place_is_new=seen.is_new)

        # 5. Kev chooses.
        started = roam.status.started_at
        body = kev_mod.build_kev_request(
            model=self.cfg.kev_model, intent=intent, options=options, caption=caption, place_is_new=seen.is_new,
            place_visits=seen.place.visits, recent_choices=roam.recent_choices,
            seconds_roaming=(self._now() - started).total_seconds() if started is not None else None)
        try:
            t0 = self._mono()
            payload = await self._in_time("kev", self.deps.ask_kev(body))
            choice = kev_mod.parse_kev_answer(payload, options)
            timings["kev"] = (self._mono() - t0) * 1000.0
        except (StageError, kev_mod.KevOffContract) as exc:
            logger.warning("roam_step_kev_down roam_id=%s err=%s", roam.roam_id, str(exc)[:200])
            return StepResult(self._decision(roam, options=options, outcome="kev_down", timings=timings, **seen_kw),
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
            return StepResult(self._decision(roam, options=options, outcome=too_late, timings=timings, **seen_kw),
                              None)
        steer = kev_mod.steer_for(choice.choice, options, slow_free=self.cfg.slow_free, fast_free=self.cfg.fast_free)
        decision = self._decision(roam, options=options, outcome="chose", timings=timings, choice=choice,
                                  steer=steer, kev_latency_ms=latency, **seen_kw)
        request = PhysicalBodyRoamRequestV1(
            request_id=f"steer-{self._new_id()}", correlation_id=decision.correlation_id, op="steer",
            chooser="planner", source_controller=SOURCE_CONTROLLER, roam_id=roam.roam_id, bias=steer.bias,
            pace=steer.pace, steer_ttl_s=self.cfg.steer_ttl_s, decision_id=decision.decision_id,
            requested_at=self._now())
        roam.chose(choice.choice, self._mono())
        return StepResult(decision, request)
