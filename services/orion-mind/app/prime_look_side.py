"""Prime asks a camera a question, from the resident loop (rules in orion/prime/look.py; design
docs/superpowers/specs/2026-12-25-prime-looks-design.md). On when PRIME_LOOK_ENABLED is true. It ships false.

A thought that asks does not wait. The order of the steps is what keeps a look from being asked twice or left open:

1. The look is saved in Redis (``orion:prime:looks``) before anything is sent. If it can not be saved, it is not asked.
2. Its act is opened, and one background task sends it through cortex (orion/prime/look_verb.py) and waits.
3. The tick takes in what came back: it saves the end, gives a real answer to orion-durable-runs, which keeps it as an experience of the camera
   organ, and closes the act. The act stays open until the answer is stored or its last try failed (about two hours), so it can never say "failed"
   beside an experience that exists. The next thought is shown the answer first.

Nothing of step 3 happens before the end is saved. A save that fails is tried again next tick, so what is stored, what the act says and what
Prime is told can not differ after a restart. The loop is called for an answer when a thought can be shown it: once it is stored, or once it
failed to store twice.

After a restart the task is gone. The saved look then ends as ``unknown``, its act is closed, and it is never sent again. An answer that comes
after its look has ended is dropped. With the switch off nothing here reads or writes anything. A look that was open then is ended when the
switch is on again, at the moment its time ran out. By then the act ledger has closed its act at the horizon, so the act is left alone.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Any, Optional, Sequence
from uuid import uuid4

from orion.core.bus.bus_schemas import BaseEnvelope
from orion.grammar.acts import act_closed_event
from orion.gpu_pool.placement import fetch_pool_state
from orion.prime import look as lk
from orion.prime.look_verb import HOP_SEC, plan_request, result_of
from orion.prime.state import note_outcome, touch_concern
from orion.prime.thought import FrameInputs, _all_storable, _unwrapped, parse_answer, shown_experience_ids
from orion.schemas.prime_look import ANSWER_PATH, PrimeLookResultV1

from .prime_agenda import CORTEX_CHANNEL, CORTEX_REPLY_PREFIX

logger = logging.getLogger("orion-mind.prime")

GRACE_SEC = 30.0        # past the timeout, a task that still has not ended is given up on
HORIZON_EXTRA_SEC = 600.0   # the ledger must not close the act before the loop, a busy one too, has had its turn


class LookSide:
    """Mixed into PrimeRuntime. Uses the loop's own parts: ``s``, ``bus``, ``clock``, ``source``, ``state``, ``_open``, ``_publish``, ``_post``, ``_tell``,
    ``wake``."""

    def _init_look(self) -> None:
        self.looks: Optional[lk.PrimeLooksStateV1] = None       # None: not read yet, so nothing can be asked
        self._look_tasks: dict[str, asyncio.Task] = {}
        self._look_results: dict[str, tuple[PrimeLookResultV1, datetime]] = {}      # and when it came
        self._look_shown: list[str] = []                        # in the frame of the thought under way

    def _look_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_LOOK_ENABLED", False))

    def _look_limit(self) -> int:
        return int(getattr(self.s, "PRIME_LOOK_DAILY_LIMIT", 6))

    def _look_timeout(self) -> float:
        return float(getattr(self.s, "PRIME_LOOK_TIMEOUT_SEC", 90.0))

    def _look_horizon(self) -> float:
        return lk.horizon_sec(self._look_timeout(), HORIZON_EXTRA_SEC)

    # --- saved ------------------------------------------------------------------------------------------------------------------
    async def _load_looks(self) -> bool:
        if self.looks is not None:
            return True
        try:
            raw = await self.bus.redis.get(lk.STATE_KEY)
            self.looks = lk.PrimeLooksStateV1.model_validate_json(raw) if raw else lk.PrimeLooksStateV1()
        except Exception as exc:  # noqa: BLE001 -- tried again next tick; an unreadable record is never replaced by an empty one
            logger.warning("prime_looks_unread err=%s", type(exc).__name__)
            return False
        return True

    async def _save_looks(self) -> bool:
        try:
            await self.bus.redis.set(lk.STATE_KEY, self.looks.model_dump_json())
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_looks_save_failed err=%s", type(exc).__name__)
            return False

    async def _put_look(self, look: lk.PrimeLookV1) -> bool:
        self.looks = self.looks.put(look, self.clock())
        return await self._save_looks()

    async def _put_look_or_nothing(self, look: lk.PrimeLookV1) -> bool:
        """Saved, or as if it had not happened: for a step that others build on."""
        before = self.looks
        if await self._put_look(look):
            return True
        self.looks = before
        return False

    # --- the prompt, the frame, the answer ------------------------------------------------------------------------------------------
    def _with_look(self, prompt: str) -> str:
        return lk.with_look_move(prompt, limit=self._look_limit()) if self._look_on() else prompt

    def _look_pins(self) -> list[str]:
        """What the next now must hold, so that this thought can cite it."""
        return lk.pins(self.looks, self.clock()) if self._look_on() and self.looks is not None else []

    def _look_lines(self, inputs: FrameInputs) -> Optional[list[str]]:
        self._look_shown = []
        if not self._look_on() or self.looks is None:
            return None
        now = self.clock()
        self._look_shown = [k.look_id for k in lk.unread(self.looks, now)]
        return lk.frame_lines(self.looks, now, citable=shown_experience_ids(inputs) or ()) or None

    async def _look_read(self) -> None:
        """The thought that showed them came to its end. One that never reached the model, was cut short by Juniper's turn or gave no usable reply
        does not come here, and the next one is shown them again."""
        shown, self._look_shown = self._look_shown, []
        if not shown or self.looks is None:
            return
        now = self.clock()
        self.looks = lk.PrimeLooksStateV1(looks=[k.model_copy(update={"read_at": now}) if k.look_id in shown else k for k in self.looks.looks])
        await self._save_looks()

    def _parse_look(self, parsed: Optional[dict[str, Any]], offered: Sequence[str] = ()) -> tuple[Any, Optional[str]]:
        """``parse_answer``, with this move read here. Off: ``look`` is a move Prime does not have, and is refused like any other."""
        if not self._look_on() or not isinstance(parsed, dict):
            return parse_answer(parsed, offered)
        parsed = _unwrapped(_all_storable(parsed))
        move = lk.lift(parsed.get("move"))
        if move is None:
            return parse_answer(parsed, offered)
        answer, err = parse_answer({**parsed, "move": None}, offered)
        return (answer.model_copy(update={"move": move}) if answer is not None else None), err

    # --- asking -----------------------------------------------------------------------------------------------------------------------
    async def _look_check(self, move: lk.LookMoveV1) -> Optional[str]:
        """Why it can not be asked, or None. Before the act gate, so a look that can not go uses up no probe."""
        if not self._look_on():
            return "'look' is not a move you have"
        if why := lk.move_problem(move):
            return why
        if not await self._load_looks():
            return "the record of your looks could not be read, so none can be asked for"
        if why := lk.refusal(self.looks, self.clock(), limit=self._look_limit()):
            return why
        return lk.pool_refusal(await fetch_pool_state(self.bus, source=str(self.s.SERVICE_NAME)))

    def _look_act(self, look: lk.PrimeLookV1) -> Any:
        return lk.look_act(look, horizon_sec=self._look_horizon())

    async def _look_send(self, move: lk.LookMoveV1, *, thought_id: str, thought_act_id: str, added: Sequence[str]) -> Optional[str]:
        """Save it, open its act, send it. Returns at once: why it was not sent, or None."""
        now = self.clock()
        look = lk.new_look(move, thought_id=thought_id, thought_act_id=thought_act_id, now=now,
                           concern_id=lk.concern_of(move, held={c.concern_id for c in self.state.concerns}, added=added))
        if self.looks.get(look.look_id) is not None:
            return "this thought has asked for a look already"
        if not await self._put_look_or_nothing(look):
            return "the look could not be written down, so it was not asked"
        act = self._look_act(look)
        if await self._open(act, lk.COMPONENT, at=look.asked_at):
            await self._put_look(look.model_copy(update={"act_opened": True}))
        self._look_tasks[look.look_id] = asyncio.create_task(self._look_run(look, act.act_id), name=f"prime-look-{look.look_id}")
        if self._evidence_clock_on() and look.concern_id:
            self.state = touch_concern(self.state, look.concern_id, now)
        logger.info("prime_look_asked look=%s camera=%s concern=%s", look.look_id, look.camera, look.concern_id or "-")
        return None

    async def _look_run(self, look: lk.PrimeLookV1, act_id: str) -> None:
        """The background task: one try. It changes nothing but the result it leaves for the tick."""
        try:
            result = await asyncio.wait_for(self._look_ask_cortex(look, act_id), timeout=self._look_timeout() + HOP_SEC)
        except (TimeoutError, asyncio.TimeoutError):
            result = lk.unknown(look.look_id, f"nothing came back in {self._look_timeout():g} seconds")
        except Exception as exc:  # noqa: BLE001 -- no answer is not a yes, and it is not asked again
            result = lk.unknown(look.look_id, f"{type(exc).__name__}: {' '.join(str(exc).split())[:160]}")
        self._look_results[look.look_id] = (result, self.clock())
        self.wake()

    async def _look_ask_cortex(self, look: lk.PrimeLookV1, act_id: str) -> PrimeLookResultV1:
        timeout = self._look_timeout()
        req, corr = plan_request(lk.ask_of(look, answer_within_sec=timeout - HOP_SEC), act_id=act_id), str(uuid4())
        reply = f"{CORTEX_REPLY_PREFIX}{corr}"
        msg = await self.bus.rpc_request(
            CORTEX_CHANNEL, BaseEnvelope(kind=req.kind, source=self.source, correlation_id=corr, reply_to=reply, payload=req.model_dump(mode="json")),
            reply_channel=reply, timeout_sec=timeout, require_listener=True)
        decoded = self.bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            raise ValueError("cortex-exec's reply could not be decoded")
        return result_of(decoded.envelope.payload, look_id=look.look_id)

    # --- what came back ------------------------------------------------------------------------------------------------------------------
    async def _look_upkeep(self, now: datetime) -> None:
        """A fault in here stops looks, never the rest of the tick."""
        try:
            if await self._load_looks():
                await self._look_take_in(now)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_look_upkeep_failed err=%s", type(exc).__name__, exc_info=True)

    async def _look_take_in(self, now: datetime) -> None:
        for look in [k for k in self.looks.looks if k.open]:
            (result, came), task = self._look_results.get(look.look_id, (None, now)), self._look_tasks.get(look.look_id)
            time_up = look.asked_at + timedelta(seconds=self._look_timeout())
            if result is None and (task is None or task.done()):
                result = lk.unknown(look.look_id, "orion-mind was restarted, or looks were switched off, before an answer came")
                came = min(now, time_up)
            elif result is None and (now - time_up).total_seconds() > GRACE_SEC:
                task.cancel()
                result, came = lk.unknown(look.look_id, "nothing came back in time"), time_up
            if result is not None:
                self._look_results[look.look_id] = (result, came)       # kept until its end is saved
                if await self._look_end(lk.ended(look, result, came), now):
                    self._look_results.pop(look.look_id)
        for look_id in set(self._look_results) - {k.look_id for k in self.looks.looks if k.open}:       # it came after its look had ended
            self._look_results.pop(look_id)
            logger.warning("prime_look_late look=%s (dropped)", look_id)
        self._look_tasks = {i: t for i, t in self._look_tasks.items() if not t.done()}
        due = next((k for k in self.looks.looks if lk.store_due(k, now)), None)     # one a tick: each may wait LOOK_STORE_TIMEOUT_SEC
        if due is not None:
            await self._look_store(due)
        for look in [k for k in self.looks.looks if not k.open and not k.act_closed and not lk.still_storing(k)]:    # after the store: the act says if the last try failed
            await self._look_close(look, now)
        for look in [k for k in lk.unread(self.looks, now) if k.status in lk.REAL_ANSWERS and not k.told]:
            # Something to think about: it may start the next thought, like an answered question to curiosity. Not before a thought can see it.
            self.state = note_outcome(self.state, lk.came_back(look), code="act_settled", ref=f"act:{self._look_act(look).act_id}", at=now)
            await self._put_look(look.model_copy(update={"told": True}))

    async def _look_end(self, look: lk.PrimeLookV1, now: datetime) -> bool:
        """False: its end could not be saved, so nothing is said, stored or closed yet."""
        if not await self._put_look_or_nothing(look):
            return False
        logger.info("prime_look_ended look=%s camera=%s status=%s", look.look_id, look.camera, look.status)
        if look.status not in lk.REAL_ANSWERS and now - look.ended_at < lk.SHOWN_FOR:
            self._tell(f"my question to the {look.camera} camera got no answer ({str(look.status).replace('_', ' ')})")
        return True

    async def _look_close(self, look: lk.PrimeLookV1, now: datetime) -> None:
        if (now - look.asked_at).total_seconds() >= self._look_horizon():
            await self._put_look(look.model_copy(update={"act_closed": True}))      # the ledger closed it at its horizon
            return
        act = self._look_act(look)
        if not look.act_opened:         # an earlier process may have stopped before the open; the ledger keeps the first
            if not await self._open(act, lk.COMPONENT, at=look.asked_at):
                return
            look = look.model_copy(update={"act_opened": True})
            await self._put_look(look)
        # A look that got no answer is not a wrong guess about the room: ``ran`` false, so the miss does not count as a surprise (#4125).
        # An answer that could not be stored produced nothing anybody else can read, and that is no wrong guess about the room either.
        kept = look.status in lk.REAL_ANSWERS and look.stored
        closed = act_closed_event(act, produced=kept and look.status == "answered", ran=None if kept else False,
                                  source_service=self.identity.source_service, source_component=lk.COMPONENT, note=lk.close_note(look), at=look.ended_at)
        if await self._publish(closed):
            await self._put_look(look.model_copy(update={"act_closed": True}))

    async def _look_store(self, look: lk.PrimeLookV1) -> None:
        look = look.model_copy(update={"store_tries": look.store_tries + 1})        # counted first: one that can not be built must not come back for ever
        if not await self._put_look_or_nothing(look):
            return
        answer = lk.experience_of(look)
        if answer is None:
            return
        data, err = await self._post(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{ANSWER_PATH}", answer.model_dump(mode="json"),
                                     send=self._post_look)
        stored = isinstance(data, dict) and data.get("event_id") == look.event_id
        if not stored:
            logger.warning("prime_look_unstored look=%s try=%d err=%s", look.look_id, look.store_tries, err or "not an answer about this look")
        if stored:
            await self._put_look(look.model_copy(update={"stored": True}))


__all__ = ["LookSide"]
