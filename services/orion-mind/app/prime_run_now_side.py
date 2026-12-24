"""A curiosity run Prime asks for now, from the resident loop (rules in orion/prime/run_now.py; design
docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md).

Hub starts the run, or lets it wait, and writes the one record. This side keeps what was asked in Redis (``orion:prime:gate:run_now``)
before it is sent, sends it again until Hub has it, and settles the question when Hub says that no run came of it. A question held
back as a control is not sent, like any other, and leaves a waiting one where it is. An older Hub has no route for it, and then it is not offered.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

from orion.prime import run_now
from orion.prime.acts import Settlement
from orion.refs import RefV1
from orion.schemas.prime_gate import (
    CURIOSITY_NOW, PRIME_GATE_CURIOSITY_PATH, PRIME_GATE_PATH, PrimeGateCuriosityV1, PrimeGateQuestionV1, PrimeGateRequestV1,
    PrimeGateResultV1, PrimeGateWordsV1,
)

from .prime_gate_side import GATE_RETRY_SEC

logger = logging.getLogger("orion.mind.prime_run_now")


def _still_open(state: Optional[str]) -> str:
    now = "its run is starting" if state == "starting" else "Hub is trying to start it right now"
    return f"one of my questions to curiosity is still open: {now}"


class RunNowSide:
    """Mixed into PrimeRuntime beside GateSide. The gate's switch (PRIME_GATE_ENABLED) is its switch."""

    def _init_run_now(self) -> None:
        self.run_now = run_now.PrimeRunNowStateV1()
        self._run_now_tried_at: Optional[datetime] = None

    async def _load_run_now(self) -> None:
        try:
            raw = await self.bus.redis.get(run_now.STATE_KEY)
            if raw:
                self.run_now = run_now.PrimeRunNowStateV1.model_validate_json(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_run_now_load_failed err=%s (Hub's list fills it again)", str(exc)[:200])

    async def _set_run_now(self, asks: list[run_now.PrimeRunNowAskV1]) -> None:
        if asks == self.run_now.asks:
            return
        self.run_now = run_now.PrimeRunNowStateV1(asks=asks)
        try:
            await self.bus.redis.set(run_now.STATE_KEY, self.run_now.model_dump_json())
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_run_now_save_failed err=%s", type(exc).__name__)

    # --- asking ---------------------------------------------------------------------------------------
    async def _ask_run_now(self, move: Any, *, gate_id: str, focus_id: str, thought_id: str, refs: list[RefV1],
                           words: Optional[PrimeGateWordsV1], now: datetime) -> Optional[bool]:
        """True: Hub has it. None: not known yet, and it is sent again."""
        req = PrimeGateRequestV1(
            gate_id=gate_id, what="start", kind=CURIOSITY_NOW, thought_id=thought_id, act_id=gate_id, concern_id=move.concern_id,
            concern_name=self._concern_name(move.concern_id), why=move.why, to_juniper=words, beside_move=False, at=now,
            curiosity=PrimeGateQuestionV1(question=move.question, why=move.why, refs=refs))
        await self._set_run_now([*self.run_now.asks, run_now.PrimeRunNowAskV1(focus_id=focus_id, gate_id=gate_id, request=req)])
        return True if await self._send_run_now(gate_id) else None

    async def _post_gate(self, req: PrimeGateRequestV1) -> Optional[PrimeGateResultV1]:
        """Hub's answer when it wrote the request down, else None."""
        data, err = await self._post(f"{self.s.PRIME_HUB_URL.rstrip('/')}{PRIME_GATE_PATH}", req.model_dump(mode="json", exclude_none=True))
        try:
            result = PrimeGateResultV1.model_validate(data) if data is not None else None
        except Exception as exc:  # noqa: BLE001
            result, err = None, f"unreadable answer: {str(exc)[:120]}"
        if result is None or result.status != "stored":
            logger.warning("prime_run_now_unstored gate=%s what=%s err=%s", req.gate_id, req.what, err if result is None else result.detail)
            return None
        return result

    async def _send_run_now(self, gate_id: str) -> bool:
        ask = next(a for a in self.run_now.asks if a.gate_id == gate_id)
        result = await self._post_gate(ask.request)
        if result is None:
            return False
        self._check_stored(gate_id, ask.request.to_juniper, result.to_juniper_chars)
        await self._update_ask(gate_id, stored=True, state=result.state or "waiting")
        return True

    async def _update_ask(self, gate_id: str, **update: Any) -> None:
        await self._set_run_now([a.model_copy(update=update) if a.gate_id == gate_id else a for a in self.run_now.asks])

    async def _run_now_upkeep(self, now: datetime) -> None:
        unsent = [a for a in self.run_now.asks if not a.stored and a.request is not None and a.state is None]
        if not unsent or (self._run_now_tried_at is not None and (now - self._run_now_tried_at).total_seconds() < GATE_RETRY_SEC):
            return
        self._run_now_tried_at = now
        await self._send_run_now(unsent[0].gate_id)

    # --- a question sent the normal way takes a waiting one's place -------------------------------------
    def _waits_for_now(self) -> frozenset[str]:
        return frozenset(a.focus_id for a in self.run_now.asks if a.waits)

    async def _waiting_blocks(self, inputs: Any) -> Optional[str]:
        """Why a question sent the normal way can not take the waiting one's place now, or None. The model may have thought for minutes,
        so the ask and the slot are read again. Asked before the holdback arm is drawn, so both arms are refused alike."""
        waited = self._waits_for_now()
        if not waited:
            return None
        view = await self._read_run_now()
        if view is not None and view.error:
            return "Hub did not say whether my waiting question could be taken back"
        gone = [a for a in self.run_now.asks if a.focus_id in waited and not a.waits and a.state not in run_now.FAILED_STATES]
        if gone:
            return _still_open(gone[0].state)
        taken, unread = await self._read_pending_focus(inputs)
        if taken is not False:
            return f"my waiting question keeps its place: {unread or 'another question took the next run'}"
        return None

    async def _take_back_waiting(self, thought_id: str, now: datetime) -> Optional[str]:
        """Let the waiting asks go. Returns why the new question cannot be sent, or None. Hub answers at once, so both never run."""
        for ask in [a for a in self.run_now.asks if a.waits]:
            reason = "I asked another question instead"
            result = await self._post_gate(PrimeGateRequestV1(gate_id=ask.gate_id, what="ended", kind=CURIOSITY_NOW, thought_id=thought_id,
                                                              act_id=ask.gate_id, reason=reason, let_go=True, at=now))
            if result is None:
                return "Hub did not say whether my waiting question could be taken back"
            if result.state not in run_now.FAILED_STATES:
                await self._update_ask(ask.gate_id, stored=True, state=result.state)
                return _still_open(result.state)
            await self._update_ask(ask.gate_id, stored=True, state=result.state, reason=reason)
        return None

    # --- what became of them ----------------------------------------------------------------------------
    async def _read_run_now(self) -> Optional[run_now.RunNowView]:
        """What this thought knows about runs now. None: the gate is off."""
        if not self._gate_on():
            return None
        data, err = await self._read(f"{self.s.PRIME_HUB_URL.rstrip('/')}{PRIME_GATE_CURIOSITY_PATH}")
        try:
            info = PrimeGateCuriosityV1.model_validate(data) if data is not None else None
        except Exception as exc:  # noqa: BLE001
            info, err = None, f"unreadable answer: {type(exc).__name__}"
        if info is None:
            logger.warning("prime_run_now_unread err=%s", err)
        else:
            open_focus = frozenset(n.focus_id for n in self.state.open_nominations)
            await self._set_run_now(run_now.fold(self.run_now, info, open_focus).asks)
        return run_now.RunNowView(info=info, error=err, waiting={
            a.focus_id: a.reason or "Hub has not said yet what it waits for" for a in self.run_now.asks if a.waits})

    def _run_now_ask(self, focus_id: str) -> Optional[run_now.PrimeRunNowAskV1]:
        return next((a for a in self.run_now.asks if a.focus_id == focus_id), None)

    @staticmethod
    def _run_now_settled(ask: run_now.PrimeRunNowAskV1) -> Optional[Settlement]:
        """Hub's end for an ask no finished run is listed for."""
        if ask.state not in run_now.FAILED_STATES:
            return None
        return Settlement(False, f"the run I asked for now came to nothing ({ask.state}): {ask.reason or 'no reason given'}")

    async def _drop_settled_asks(self) -> None:
        open_focus = {n.focus_id for n in self.state.open_nominations}
        await self._set_run_now([a for a in self.run_now.asks if a.focus_id in open_focus])


__all__ = ["RunNowSide"]
