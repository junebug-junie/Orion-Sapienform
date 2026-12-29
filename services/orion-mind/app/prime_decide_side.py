"""Prime decides on what it holds within about 2 hours, in the resident loop (rules in orion/prime/decide.py; design
docs/superpowers/specs/2026-12-24-prime-two-hour-rule-design.md).

The record is saved in one write with Prime's state, so a restart finds both or neither. A promise notice is owed from that write on and
leaves on a later tick; Hub finds a second one by its id. PRIME_CONCERN_DECIDE_ENABLED false: no clock, no line in the frame, no
"take_on" list, and what is owed waits.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Optional

from orion.prime import decide, gate
from orion.prime.thought import Applied, CuriosityFocusMoveV1, PrimeAnswerV1, TakeOnMoveV1
from orion.schemas.grammar import ActV1
from orion.schemas.prime_gate import CHOICE_REFUSED, PRIME_GATE_PATH, TAKE_ON, UNDECIDED, PrimeGateRequestV1, PrimeGateResultV1

from .prime_gate_side import GATE_RETRY_SEC

logger = logging.getLogger("orion.mind.prime_decide")

FAILS_BEFORE_REST = 2
REST = timedelta(minutes=30)


class DecideSide:
    """Mixed into PrimeRuntime before GateSide."""

    def _init_decide(self) -> None:
        self.decisions = decide.PrimeDecideStateV1()
        self._decide_sent_at: Optional[datetime] = None
        self._decide_asked: frozenset[str] = frozenset()   # what this thought's frame said to decide on
        self._decide_tried: dict[str, str] = {}            # what this thought decided and could not have, and why
        self._decide_loaded = True                         # False: the record could not be read, so nothing is written over it
        self._decide_tries = 0                             # decision wakes in a row that ended with no readable answer
        self._decide_rest_until: Optional[datetime] = None

    def _decide_on(self) -> bool:
        """PRIME_CONCERN_DECIDE_ENABLED. Settings default True (shipped on). It needs the take-on: without one there is no "later"."""
        return bool(getattr(self.s, "PRIME_CONCERN_DECIDE_ENABLED", False)) and self._intentions_on()

    def _decide_rule(self) -> decide.Rule:
        return decide.Rule.of(getattr(self.s, "PRIME_CONCERN_DECIDE_HOURS", 2.0))

    # --- saved ----------------------------------------------------------------------------------------
    async def _load_decisions(self) -> None:
        """Unsent promise notices are in it, so a failed read is tried again each tick, and until then the record is not written and
        nothing leaves as undecided. One that is there and can not be understood is put aside under its own key first."""
        self._decide_loaded = False
        try:
            raw = await self.bus.redis.get(decide.DECIDE_KEY)
            try:
                self.decisions = decide.PrimeDecideStateV1.model_validate_json(raw) if raw else decide.PrimeDecideStateV1()
            except ValueError as exc:
                await self.bus.redis.set(f"{decide.DECIDE_KEY}:unread", raw)
                self.decisions = decide.PrimeDecideStateV1()
                logger.error("prime_decide_record_unreadable err=%s (kept under %s:unread, starting empty)", str(exc)[:200], decide.DECIDE_KEY)
            self._decide_loaded = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_decide_load_failed err=%s (tried again next tick)", str(exc)[:200])
            return
        if self._decide_on():   # what the lists hold now is known before the first tick can end any of it
            self.decisions, _ = decide.reconcile(self.decisions, self.state, self.intentions, self.clock())
        if not self._decide_on() and self.decisions.held:
            # Nobody compares the lists while the rule is off, so they would say something false when it is on again.
            self.decisions = self.decisions.model_copy(update={"held": {}})
            await self._write_decisions({})

    async def _write_decisions(self, with_it: dict[str, str]) -> None:
        try:
            await self.bus.redis.mset({**with_it, decide.DECIDE_KEY: self.decisions.model_dump_json()})
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_decide_save_failed err=%s", type(exc).__name__)

    async def _save_decisions(self) -> None:
        """At the start of every save: what left since the last one is counted, and a promise that left is owed its notice. With the record
        unread, the next save after it is read finds what left."""
        if not self._decide_loaded:
            return
        self.decisions, rep = decide.reconcile(self.decisions, self.state, self.intentions, self.clock())
        for left in rep.left:
            logger.info("prime_concern_left concern=%s outcome=%s promise_told=%s", left.concern_id, left.outcome, left.promise_told)
        await self._write_decisions({self.identity.state_key: self.state.model_dump_json()})

    # --- the tick -------------------------------------------------------------------------------------
    async def _decide_keeps(self) -> set[str]:
        """Before the fade: what it must leave on the list, because no thought was told to decide on it yet."""
        if not self._decide_loaded:
            await self._load_decisions()
        return decide.not_shown(self.state, self.decisions, self._decide_rule())

    async def _decide_upkeep(self, now: datetime) -> None:
        """Before the contest, so a place that frees is filled on this tick."""
        rule = self._decide_rule()
        self.state = decide.hold(self.state, self.intentions, now)
        if not self._decide_loaded:
            return
        self.state = decide.drop_settled(self.state, self.intentions, now)
        self.state, self.decisions, gone = decide.sweep(self.state, self.decisions, self.intentions, rule, now, can_tell=self._gate_on())
        if (self._decide_rest_until is not None and now < self._decide_rest_until) or decide.no_wakes_left(self.decisions, now):
            self.state = self.state.model_copy(update={"pending_changes": [c for c in self.state.pending_changes if c.code != decide.CODE]})
        else:
            self.state = decide.ask(self.state, self.decisions, self.intentions, rule, now)
        told = False
        for c in gone:
            e = self.decisions.held.get(c.concern_id)
            if e is not None and e.asked:
                continue   # a question that was sent settles its concern, and that has no row. One held back must not show by having one.
            logger.info("prime_concern_undecided concern=%s event_ref=%s", c.concern_id, c.event_ref or "-")
            if self._gate_on():
                told = True
                # Queued for the next pass: one request for each here would hold the tick while Hub is slow.
                self.told, _ = gate.queue(self.told, PrimeGateRequestV1(
                    gate_id=gate.undecided_id(c.concern_id, c.opened_at), what="refused",
                    kind=CHOICE_REFUSED if e and e.refused_why else UNDECIDED,
                    thought_id=((e.thought_id if e else None) or "unknown")[:200], concern_id=c.concern_id[:64], concern_name=self._concern_name(c.concern_id),
                    event_ref=c.event_ref, at=now, reason=(
                        f"Orion decided on this, and what Orion chose was refused until {rule.words} were over: {e.refused_why}. That is not a no." if e and e.refused_why
                        else f"Orion was asked to decide on this and did not within {rule.words}. That is not a no.")[:1000]))
        if told:
            await self._save_told()
        await self._send_owed_promises(now)
        self._say_the_day(now)

    async def _send_owed_promises(self, now: datetime) -> None:
        """What was owed at the last save. Kept until Hub says it is stored; with the gate off it waits."""
        if not self.decisions.owed or not self._gate_on() or (
                self._decide_sent_at is not None and (now - self._decide_sent_at).total_seconds() < GATE_RETRY_SEC):
            return
        self._decide_sent_at, stored = now, set()
        for req in self.decisions.owed:
            data, err = await self._post(f"{self.s.PRIME_HUB_URL.rstrip('/')}{PRIME_GATE_PATH}", req.model_dump(mode="json", exclude_none=True))
            try:
                ok = data is not None and PrimeGateResultV1.model_validate(data).status == "stored"
            except Exception as exc:  # noqa: BLE001
                ok, err = False, f"unreadable answer: {str(exc)[:120]}"
            if ok:
                stored.add(req.gate_id)
                continue
            logger.warning("prime_promise_left_unstored gate=%s err=%s (sent again)", req.gate_id, err or data)
            if "HTTP Error 422" not in (err or ""):  # Hub is away: each try can take as long as its timeout
                break
        if stored:
            self.decisions = self.decisions.model_copy(update={"owed": [r for r in self.decisions.owed if r.gate_id not in stored]})

    def _say_the_day(self, now: datetime) -> None:
        """One line for the last Denver day that ended."""
        today = gate.denver_day(now)
        ended = [d for d in self.decisions.days if d < today]
        if not ended or self.decisions.said_day == max(ended):
            return
        day = max(ended)
        self.decisions = self.decisions.model_copy(update={"said_day": day})
        logger.info("prime_decide_day day=%s %s", day, " ".join(f"{k}={v}" for k, v in decide.day_facts(self.decisions.days[day]).items()))

    def decide_view(self) -> dict[str, Any]:
        """For GET /decisions: how the concerns that left each day left, newest day first. Numbers only."""
        return {"on": self._decide_on(), "hours": self._decide_rule().words, "promises_owed_to_hub": len(self.decisions.owed),
                "days": [{"day": d, **decide.day_facts(self.decisions.days[d])} for d in sorted(self.decisions.days, reverse=True)]}

    # --- a thought ------------------------------------------------------------------------------------
    def _decide_frame(self, now: datetime, no_take_on: set[str]) -> dict[str, str]:
        rule = self._decide_rule()
        self._decide_asked = frozenset(c.concern_id for c in decide.due(self.state, self.intentions, rule, now))
        return decide.frame_lines(self.state, self.intentions, rule, now, no_take_on=no_take_on, tells_juniper=self._gate_on())

    def _woke_only_to_decide(self) -> bool:
        """Such a thought does not count on the daily limit of 24: the rule asked for it, not a need."""
        changes = self.state.pending_changes
        return bool(self._decide_on() and self._thought_need is None and self._thought_thread is None and bool(changes)
                and all(c.code == decide.CODE for c in changes))

    def _note_decision_wake(self, started_at: datetime) -> None:
        """An answer nobody can read leaves the wake standing, and this wake counts on no limit. After two in a row it rests, and
        there are at most WAKES_A_DAY."""
        self.decisions = decide.note_wake(self.decisions, started_at)
        self._decide_tries += 1
        if self._decide_tries >= FAILS_BEFORE_REST:
            self._decide_rest_until = started_at + REST

    def _several_take_ons(self, answer: Optional[PrimeAnswerV1]) -> Optional[PrimeAnswerV1]:
        """The first take-on of the list is the move when there is no other, so it goes the way a single one always went."""
        if answer is None or not answer.take_on:
            return answer
        if not self._decide_on():
            return answer.model_copy(update={"take_on": []})
        rest, move = list(answer.take_on), answer.move
        if move is None and answer.move_unread is None:
            move = rest.pop(0)
        elif isinstance(move, TakeOnMoveV1):
            rest = [m for m in rest if m.concern_id != move.concern_id]
        return answer.model_copy(update={"move": move, "take_on": rest})

    def _readable_decisions(self, answer: PrimeAnswerV1) -> PrimeAnswerV1:
        """A drop with no why is not done, and one of something taken on in the same answer is not a no."""
        self._decide_tried = dict(answer.unread_for)
        taking = {m.concern_id for m in (answer.move, *answer.take_on) if isinstance(m, TakeOnMoveV1)}
        open_ids = {c.concern_id for c in self.state.concerns if c.graded is None}
        drops = []
        for d in answer.concerns.drop:
            if d.concern_id in taking and d.concern_id in open_ids:
                self._tell(f"I took concern {d.concern_id} on and dropped it in one answer; the drop was left out")
            elif d.concern_id in open_ids and not d.why.strip():
                self._decide_tried[d.concern_id] = "Orion let it go and gave no why"
                self._tell(f"I dropped concern {d.concern_id} with no why, so it is still on my list: a drop needs its why")
            else:
                drops.append(d)
        return answer.model_copy(update={"concerns": answer.concerns.model_copy(update={"drop": drops})})

    async def _take_on_more(self, answer: PrimeAnswerV1, applied: Applied, *, thought_id: str, act: ActV1, now: datetime) -> None:
        """The take-ons beside the move, one by one. Each is checked against what the one before it left."""
        for m in answer.take_on:
            known = any(c.concern_id == m.concern_id for c in self.state.concerns)
            why = self._take_on_check(now)(m, self.state) or await self._move_refusal(m, thought_id=thought_id)
            if not why and not await self._take_on(m, thought_id=thought_id, now=now):
                why = "the take-on was not recorded, so nothing was ordered"
            if not why:
                applied.also_taken.append(m)
                continue
            applied.also_refused.append((m.concern_id[:64], why))
            self._tell(f"I did not take on concern {m.concern_id}: {why}")
            if self._gate_on() and known:  # an id that is no concern is an answer to repair, not a refusal
                await self._tell_gate(PrimeGateRequestV1(
                    gate_id=gate.refused_id(f"{thought_id}:{m.concern_id}"), what="refused", kind=TAKE_ON, thought_id=thought_id[:200], act_id=act.act_id,
                    concern_id=m.concern_id, concern_name=self._concern_name(m.concern_id), why=m.why, reason=why[:1000], at=now))

    def _note_decisions(self, answer: PrimeAnswerV1, applied: Applied, *, moved: bool, not_sent: Optional[str], thought_id: str, frame_at: datetime) -> None:
        """The thought finished: what its frame asked for counts as shown."""
        self._decide_tries, self._decide_rest_until = 0, None
        tried = {**self._decide_tried, **dict(applied.also_refused)}
        if not moved and isinstance(answer.move, (TakeOnMoveV1, CuriosityFocusMoveV1)) and applied.about:
            tried[applied.about] = not_sent or "it was not sent"
        done = {m.concern_id for m in applied.also_taken} | ({applied.about} if moved else set())
        tried = {cid: " ".join(str(why).split())[:600] for cid, why in tried.items() if cid not in done}
        self.decisions = decide.mark_thought(self.decisions, self.state, asked=self._decide_asked, tried=tried, thought_id=thought_id,
                                             frame_at=frame_at)
        if len(applied.dropped) >= decide.MASS_DROP and not applied.also_taken and not (
                moved and isinstance(answer.move, (TakeOnMoveV1, CuriosityFocusMoveV1))):
            self.decisions = decide.note_mass_drop(self.decisions, frame_at)
            logger.warning("prime_mass_drop thought=%s dropped=%d", thought_id, len(applied.dropped))


__all__ = ["DecideSide"]
