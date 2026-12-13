"""Hub reader of the physical body bus channels (Hermes car).

Phase 3 of the physical embodiment plan (issues #4569, #4606): the Hub is the
first named consumer of

- ``orion:physical_body:state``   (PhysicalBodyStateV1)
- ``orion:physical_body:outcome`` (PhysicalBodyOutcomeV1)

It keeps the newest state by the Pi's ``observed_at`` (outbox replay can
deliver old states late, so arrival order is not trusted) and a ring of the
last outcomes. ``GET /api/physical-body/state`` returns the shared freshness
projection (``orion.embodiment.physical_body_freshness.project``). With no
state received the status is ``never_published``; silence is never shown as
calm. Invalid payloads are counted and dropped, never cached.

Fail-open: a decode error or a bus drop must never take down the Hub.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional

from fastapi import APIRouter
from pydantic import ValidationError

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.resilience import run_subscription
from orion.embodiment import physical_body_freshness as freshness
from orion.schemas.physical_body import (
    PHYSICAL_BODY_OUTCOME_KIND,
    PHYSICAL_BODY_STATE_KIND,
    PhysicalBodyOutcomeV1,
    PhysicalBodyStateV1,
)

logger = logging.getLogger("orion-hub.physical_body_presence")

STATE_CHANNEL = "orion:physical_body:state"
OUTCOME_CHANNEL = "orion:physical_body:outcome"
OUTCOME_RING_MAX = 20


def _ring_row(outcome: PhysicalBodyOutcomeV1) -> Dict[str, Any]:
    """One outcome as the ring keeps it. The ring feeds the Hub chip and Orion's body.inspect (the last 3
    outcomes go into a turn), so the two bulky Phase 6 fields stay out: traverse_acts (grammar rows that
    sql-writer opens) and applied_trace (up to 600 RC samples; the stored row keeps them). The sample
    count is kept so a reader can still see that a demonstration carried a trace."""
    row = outcome.model_dump(mode="json", exclude={"traverse_acts", "applied_trace"})
    if outcome.applied_trace is not None:
        row["applied_trace_samples"] = len(outcome.applied_trace)
    return row


class PhysicalBodyPresenceCache:
    """Newest body state + recent drive outcomes. Thread-safe, in memory."""

    def __init__(
        self,
        *,
        state_channel: str = STATE_CHANNEL,
        outcome_channel: str = OUTCOME_CHANNEL,
        max_outcomes: int = OUTCOME_RING_MAX,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.state_channel = state_channel
        self.outcome_channel = outcome_channel
        self._lock = threading.Lock()
        self._state: Optional[PhysicalBodyStateV1] = None
        # Hub clock when any valid state last arrived. Liveness is measured
        # from this, not from the Pi's clock. A late outbox replay also counts:
        # it only arrives while the Pi is up and publishing.
        self._last_received_at: Optional[datetime] = None
        self._outcomes: Deque[Dict[str, Any]] = deque(maxlen=int(max_outcomes))
        self._outcome_keys: Deque[tuple] = deque(maxlen=int(max_outcomes))
        self.received_count = 0
        self.invalid_count = 0
        self._bus: Optional[OrionBusAsync] = None
        self._task: Optional[asyncio.Task] = None

    # --- ingest (pure; tests call these directly) ---

    def ingest_state(self, payload: Any, *, received_at: Optional[datetime] = None) -> bool:
        """Validate and keep when newer by observed_at. False when invalid."""
        with self._lock:
            self.received_count += 1
        try:
            state = PhysicalBodyStateV1.model_validate(payload)
        except (ValidationError, TypeError, ValueError):
            self._mark_invalid("state")
            return False
        stored = False
        with self._lock:
            self._last_received_at = received_at or self._clock()
            if freshness.newer(self._state, state):
                self._state = state
                stored = True
        # Explore-talk (spec 2026-12-11): a session_ended change latches the
        # quiet clock off when it arrives -- the clock does not wait for the
        # next cached state. Only for a state that actually became the newest:
        # a late outbox replay of an OLD ended row must not kill the quiet of
        # a NEW live session. Lazy import keeps this module independent of the
        # bridge; fail-open, a latch failure never eats a state ingest.
        if stored and getattr(state, "change_kind", None) == "session_ended":
            try:
                from scripts.explore_talk import clock as _et_clock

                _et_clock.note_session_ended()
            except Exception:  # noqa: BLE001
                logger.debug("explore_talk_session_ended_latch_failed", exc_info=True)
        return True

    def ingest_outcome(self, payload: Any) -> bool:
        """Validate and append unless (action_id, status) was already seen."""
        with self._lock:
            self.received_count += 1
        try:
            outcome = PhysicalBodyOutcomeV1.model_validate(payload)
        except (ValidationError, TypeError, ValueError):
            self._mark_invalid("outcome")
            return False
        key = (outcome.action_id, outcome.status, outcome.reason)
        row = _ring_row(outcome)
        with self._lock:
            if key in self._outcome_keys:
                # The runtime sends the terminal outcome at once and the camera witness as a second
                # outcome with the same action_id, status and reason. Keep the witness: fill it into
                # the row already in the ring instead of dropping it as a repeat.
                if outcome.witness_reason is not None:
                    for i, old in enumerate(self._outcomes):
                        if (old.get("action_id"), old.get("status"), old.get("reason")) == key:
                            if old.get("witness_reason") is None:
                                self._outcomes[i] = row
                            break
                return True
            self._outcome_keys.append(key)
            self._outcomes.append(row)
        return True

    def _mark_invalid(self, what: str) -> None:
        with self._lock:
            self.invalid_count += 1
        logger.warning("physical_body_%s_invalid dropped", what, exc_info=True)

    # --- read ---

    @property
    def state(self) -> Optional[PhysicalBodyStateV1]:
        with self._lock:
            return self._state

    def snapshot(self, *, now: Optional[datetime] = None) -> Dict[str, Any]:
        with self._lock:
            state = self._state
            last_rx = self._last_received_at
            outcomes = list(reversed(self._outcomes))
            received, invalid = self.received_count, self.invalid_count
        out = freshness.project(state, now=now or self._clock(), last_received_at=last_rx)
        out["outcomes"] = outcomes
        out["invalid_count"] = invalid
        out["received_count"] = received
        return out

    # --- bus ---

    async def start(self, bus: OrionBusAsync) -> None:
        if self._task and not self._task.done():
            return
        self._bus = bus
        self._task = asyncio.create_task(self._run(), name="hub-physical-body-presence")

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def _run(self) -> None:
        if not self._bus:
            return
        logger.info(
            "Subscribing to physical body channels: %s %s", self.state_channel, self.outcome_channel
        )
        await run_subscription(
            self._bus,
            [self.state_channel, self.outcome_channel],
            self._handle_message,
            stop_event=None,
            name="hub.physical_body_presence",
        )

    def _handle_message(self, msg: Dict[str, Any]) -> None:
        try:
            channel = msg.get("channel")
            if isinstance(channel, bytes):
                channel = channel.decode("utf-8", "replace")
            decoded = self._bus.codec.decode(msg.get("data"))
            if not decoded.ok:
                with self._lock:
                    self.received_count += 1
                self._mark_invalid("envelope")
                return
            env = decoded.envelope
            kind = getattr(env, "kind", None)
            if channel == self.state_channel or kind == PHYSICAL_BODY_STATE_KIND:
                self.ingest_state(env.payload)
            elif channel == self.outcome_channel or kind == PHYSICAL_BODY_OUTCOME_KIND:
                self.ingest_outcome(env.payload)
        except Exception:
            logger.warning("physical_body_presence_handle_failed", exc_info=True)


# One process-wide cache; started from scripts/main.py startup.
physical_body_presence = PhysicalBodyPresenceCache()

router = APIRouter()


@router.get("/api/physical-body/state")
def get_physical_body_state() -> Dict[str, Any]:
    return physical_body_presence.snapshot()
