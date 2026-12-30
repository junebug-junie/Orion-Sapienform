"""What Prime tells Hub's gate (design docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md; rules in orion/prime/gate.py).

Hub writes the record and sends Juniper the email. This side only makes sure Hub hears it: everything is saved in Redis
(``orion:prime:gate``) before it is sent, and sent again every GATE_RETRY_SEC until Hub says it is stored. A take-on's words travel
on its order (``IntentionOrderV1.gate``), so the act and its email leave together. Nothing here can stop or delay an act beyond one
HTTP call. PRIME_GATE_ENABLED false: no words in the prompt, nothing sent, no frame section.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from orion.prime import gate
from orion.prime import hunger as hg
from orion.prime import intention as it
from orion.prime.thought import InvestigateMoveV1, PrimeAnswerV1, RequestReviewMoveV1
from orion.prime.wants_menu import TakeUpWantMoveV1, offer_ref
from orion.schemas.grammar import ActV1
from orion.schemas.intention import IntentionOrderResultV1
from orion.schemas.prime_gate import (
    PRIME_GATE_PATH, PRIME_GATE_TODAY_PATH, TAKE_ON, TELL_JUNIPER, PrimeGateNoticeV1, PrimeGateRequestV1, PrimeGateResultV1,
    PrimeGateTodayV1, PrimeGateWordsV1,
)

logger = logging.getLogger("orion.mind.prime_gate")

GATE_RETRY_SEC = 60.0
FAILURES_PER_PASS = 3  # each can take as long as Hub waits for its database, and Prime's tick waits with it


class GateSide:
    """Mixed into PrimeRuntime. ``told``: what Hub does not have yet. (``gate`` on the runtime is the self-monitor's.)"""

    def _init_gate_side(self) -> None:
        self.told = gate.PrimeGateStateV1()
        self._told_tried_at: Optional[datetime] = None

    def _gate_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_GATE_ENABLED", False))

    async def _load_told(self) -> None:
        try:
            raw = await self.bus.redis.get(gate.STATE_KEY)
            if raw:
                self.told = gate.PrimeGateStateV1.model_validate_json(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_gate_load_failed err=%s (starting empty)", str(exc)[:200])

    async def _save_told(self) -> None:
        try:
            await self.bus.redis.set(gate.STATE_KEY, self.told.model_dump_json())
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_gate_save_failed err=%s", type(exc).__name__)

    # --- sending ----------------------------------------------------------------------------------
    async def _tell_gate(self, req: PrimeGateRequestV1) -> None:
        """Save it, then try once now. What Hub does not take goes out again from the tick."""
        self.told, gone = gate.queue(self.told, req)
        for old in gone:
            logger.error("prime_gate_dropped gate=%s what=%s kind=%s: more than %d wait for Hub", old.gate_id, old.what, old.kind,
                         gate.MAX_PENDING)
        await self._save_told()
        await self._send_told([p for p in self.told.pending if p.gate_id == req.gate_id])

    async def _gate_upkeep(self, now: datetime) -> None:
        if not self.told.pending or (self._told_tried_at is not None and (now - self._told_tried_at).total_seconds() < GATE_RETRY_SEC):
            return
        self._told_tried_at = now
        await self._send_told(list(self.told.pending))

    async def _send_told(self, reqs: list[PrimeGateRequestV1]) -> None:
        done, failed, held = [], 0, set()
        for req in reqs:
            if req.gate_id in held:  # an older one about the same act goes first
                continue
            data, err = await self._post(f"{self.s.PRIME_HUB_URL.rstrip('/')}{PRIME_GATE_PATH}", req.model_dump(mode="json", exclude_none=True))
            result = None
            if data is not None:
                try:
                    result = PrimeGateResultV1.model_validate(data)
                except Exception as exc:  # noqa: BLE001
                    err = f"unreadable answer: {str(exc)[:120]}"
            if result is None or result.status != "stored":
                logger.warning("prime_gate_unstored gate=%s what=%s err=%s (sent again)", req.gate_id, req.what, err if result is None else result.detail)
                # One Hub can not read must not hold the others back. One that Hub has no room for, or no Hub: the rest wait.
                held.add(req.gate_id)
                failed += 0 if "HTTP Error 422" in (err or "") else 1 if result is not None else FAILURES_PER_PASS
                if failed >= FAILURES_PER_PASS:
                    break
                continue
            self._check_stored(req.gate_id, req.to_juniper, result.to_juniper_chars)
            done.append((req.gate_id, req.what))
            if req.what == "waiting" and req.to_juniper is not None:
                # Hub has the words and emails them with the wait, so the order need not carry them.
                self.told = self.told.model_copy(update={"words": {k: v for k, v in self.told.words.items() if k != req.gate_id}})
        if done:
            self.told = self.told.model_copy(update={"pending": [p for p in self.told.pending if (p.gate_id, p.what) not in done]})
            await self._save_told()
        if held:  # the next pass starts with the others, so a few that Hub never takes cannot keep the rest waiting
            self.told = self.told.model_copy(update={"pending": sorted(self.told.pending, key=lambda p: p.gate_id in held)})

    @staticmethod
    def _check_stored(gate_id: str, words: Optional[PrimeGateWordsV1], stored: int) -> None:
        sent = len(gate.clean(words.text)) if words is not None else 0
        if words is not None and sent != stored:
            logger.error("prime_gate_words_mismatch gate=%s sent_chars=%d stored_chars=%d", gate_id, sent, stored)

    # --- one silence, one message -----------------------------------------------------------------
    async def _one_message_for_a_silence(self, answer: PrimeAnswerV1, now: datetime) -> tuple[PrimeAnswerV1, Optional[str]]:
        """(the answer, what Prime is told). A silence of Juniper's that brought Prime a want, or an open need, leads to one message to her
        at most (ORION_NEED_REACH_ENABLED; orion/prime/hunger.py), until she writes again. The second is left out. Before that her last
        message is read once more: she can have written since the last read, and an answer to her must go. In doubt the words go."""
        if answer.to_juniper is None or not self._gate_on():
            return answer, None
        woke = self._thought_need.ref if self._thought_need else None
        about = hg.silences_acted_on(self.state, answer, woke)
        said = {ref: at for ref in about if (at := self.state.needs.silence_offers[ref]) is not None}
        if said:
            await self._read_hunger_inputs()
            said = {ref: at for ref, at in said.items() if self._hunger_error is None and hg.silence_goes_on(ref, self._hunger_inputs)}
        if not said:
            self.state = hg.note_message(self.state, about, now) if about else self.state
            return answer, None
        logger.info("prime_words_kept reason=one_message_for_a_silence offers=%s", ",".join(about))
        return (answer.model_copy(update={"to_juniper": None}),
                f"my words to Juniper were not sent: one silence of hers gets one message from what it brought, and that went at {max(said.values()):%Y-%m-%d %H:%M} UTC")

    # --- take-ons ---------------------------------------------------------------------------------
    def _concern_name(self, concern_id: Optional[str]) -> Optional[str]:
        text = next((c.text for c in (*self.state.concerns, *reversed(self.state.concern_record)) if c.concern_id == concern_id), None)
        return " ".join(text.split())[:300] or None if text else None

    def _notice(self, op: it.PrimeIntentionOpenV1, waits_for: Optional[str]) -> PrimeGateNoticeV1:
        return PrimeGateNoticeV1(thought_id=op.thought_id[:200] or "unknown", concern_name=self._concern_name(op.concern_id),
                                 to_juniper=self.told.words.get(op.act_id), waits_for=waits_for[:300] if waits_for else None)

    def _take_on_request(self, op: it.PrimeIntentionOpenV1, what: str, now: datetime, **more: Any) -> PrimeGateRequestV1:
        return PrimeGateRequestV1(gate_id=op.act_id, what=what, kind=TAKE_ON, thought_id=op.thought_id[:200] or "unknown", act_id=op.act_id,
                                  concern_id=op.concern_id, concern_name=self._concern_name(op.concern_id), event_ref=op.event_ref[:500],
                                  why=op.why or None, source=op.source, at=now, **more)

    async def _gate_taken_on(self, op: it.PrimeIntentionOpenV1, words: Optional[PrimeGateWordsV1], now: datetime) -> None:
        """Before the order goes out: the act and the words are saved, and a start Orion put off is told."""
        if words is not None:
            self.told = self.told.model_copy(update={"words": {**self.told.words, op.act_id: words}})
        await self._save_told()
        await self._save_intentions()
        if op.not_before is not None and now < op.not_before:
            await self._tell_gate(self._take_on_request(
                op, "waiting", now, reason=f"Orion chose not to start before {gate.denver(op.not_before)}", to_juniper=words, deadline_at=op.horizon_at))

    async def _drop_words(self, act_id: str) -> Optional[PrimeGateWordsV1]:
        words = self.told.words.get(act_id)
        if words is not None:
            self.told = self.told.model_copy(update={"words": {k: v for k, v in self.told.words.items() if k != act_id}})
            await self._save_told()
        return words

    async def _gate_ordered(self, op: it.PrimeIntentionOpenV1, result: IntentionOrderResultV1, now: datetime) -> None:
        """Hub answered an order that carried a notice."""
        got = result.gate
        words = self.told.words.get(op.act_id)
        if got is not None and got.stored and got.state != "refused":
            self._check_stored(op.act_id, words, got.to_juniper_chars)
            await self._drop_words(op.act_id)
        elif result.status in ("submitted", "exists"):
            # The run is on its way and Hub could not write it down: told again until it can.
            logger.warning("prime_gate_take_on_unstored gate=%s err=%s", op.act_id, got.detail if got is not None else "no gate in the answer")
            await self._drop_words(op.act_id)
            await self._tell_gate(self._take_on_request(op, "started", now, to_juniper=words, run_id=op.run_id,
                                                        deadline_at=result.horizon_at or op.horizon_at))
        elif result.status == "refused":
            # No email comes of a refused take-on, and what Orion wrote to her still goes.
            if got is None or not got.stored:
                await self._tell_gate(self._take_on_request(op, "refused", now, reason=(result.detail or "no reason given")[:1000]))
            await self._words_alone(op, now)

    async def _words_alone(self, op: it.PrimeIntentionOpenV1, now: datetime) -> None:
        words = await self._drop_words(op.act_id)
        waits = any(p.gate_id == op.act_id and p.what == "waiting" and p.to_juniper is not None for p in self.told.pending)
        if words is not None and not waits:  # else they go out with that notice
            await self._tell_gate(PrimeGateRequestV1(
                gate_id=gate.tell_id(op.thought_id), what="start", kind=TELL_JUNIPER, thought_id=op.thought_id[:200] or "unknown",
                concern_id=op.concern_id, concern_name=self._concern_name(op.concern_id), to_juniper=words, at=now))

    async def _gate_ended(self, op: it.PrimeIntentionOpenV1, outcome: str, note: str, now: datetime) -> None:
        """Prime ends a take-on whose run did not end by itself. Told before the run is cancelled, so the reason on the record is
        this one and not "cancelled"."""
        await self._words_alone(op, now)
        await self._tell_gate(self._take_on_request(op, "ended", now, reason=note[:1000], let_go=outcome == "let_go"))

    # --- the rest of an answer ----------------------------------------------------------------------
    async def _gate_answer(self, *, words: Optional[PrimeGateWordsV1], took_on: bool, moved: bool, refused_move: Any, reason: Optional[str],
                           thought_id: str, act: ActV1, now: datetime) -> None:
        """``refused_move``: what Prime asked for and did not get (None: nothing was refused, or it could not be read). ``took_on``: the
        words already went with the take-on's order."""
        if refused_move is not None:
            concern_id = getattr(refused_move, "concern_id", None)
            concern_id = concern_id[:64] if isinstance(concern_id, str) else None
            why = getattr(refused_move, "why", None) or getattr(refused_move, "reason", None)
            name, event_ref = self._concern_name(concern_id), next(
                (c.event_ref[:500] for c in self.state.concerns if c.concern_id == concern_id and c.event_ref), None)
            if isinstance(refused_move, TakeUpWantMoveV1):      # it has no concern: the want says what it was about
                want = self._wants_known.get(refused_move.want_id.strip())
                name, event_ref = (want.words[:300], offer_ref(want.want_id, thought_id)[:500]) if want is not None else (None, None)
            if isinstance(refused_move, (InvestigateMoveV1, RequestReviewMoveV1)):
                why = refused_move.question     # all they say about why
            await self._tell_gate(PrimeGateRequestV1(
                gate_id=gate.refused_id(thought_id), what="refused", kind=str(refused_move.kind)[:40], thought_id=thought_id[:200], act_id=act.act_id,
                concern_id=concern_id, concern_name=name, event_ref=event_ref,
                why=why.strip()[:600] or None if isinstance(why, str) else None, reason=(reason or "no reason given")[:1000], at=now))
        if words is not None and not took_on:
            await self._tell_gate(PrimeGateRequestV1(
                gate_id=gate.tell_id(thought_id), what="start", kind=TELL_JUNIPER, thought_id=thought_id[:200], act_id=act.act_id,
                beside_move=moved, to_juniper=words, at=now))

    # --- the frame --------------------------------------------------------------------------------
    async def _read_told(self) -> Optional[list[str]]:
        """Today's two counts for the frame. None: the gate is off. A failed read says so."""
        if not self._gate_on():
            return None
        data, err = await self._read(f"{self.s.PRIME_HUB_URL.rstrip('/')}{PRIME_GATE_TODAY_PATH}")
        try:
            today = PrimeGateTodayV1.model_validate(data) if data is not None else None
        except Exception as exc:  # noqa: BLE001
            today, err = None, f"unreadable answer: {type(exc).__name__}"
        if today is None:
            logger.warning("prime_gate_today_unread err=%s", err)
        return gate.frame_lines(today, err)


__all__ = ["GATE_RETRY_SEC", "GateSide"]
