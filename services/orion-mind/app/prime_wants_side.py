"""Prime takes up a want that nothing offered, from the resident loop (rules in orion/prime/wants_menu.py; design
docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, amendment of 2026-12-30). On when PRIME_WANTS_MENU_ENABLED is true.

The move is turned into a concern and a take-on before the answer is applied, so everything after that is the take-on's own path: its
checks, the act gate, the one-at-a-time rule and the email. Nothing here opens a pursuit or writes a want.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable, Collection, Optional

from orion.prime import intention as it
from orion.prime import wants_menu as wm
from orion.prime.state import MAX_CONCERNS, PrimeStateV1
from orion.prime.thought import Applied, FrameInputs, PrimeAnswerV1, TakeOnMoveV1, event_ids

logger = logging.getLogger("orion-mind.prime")


class WantsSide:
    """Mixed into PrimeRuntime. Uses the loop's own ``s``, ``state``, ``intentions`` and ``_read``."""

    def _init_wants(self) -> None:
        self._wants_known: dict[str, wm.WantToTakeUpV1] = {}        # in the frame of the thought under way
        self._wants_listed: Optional[list[str]] = None              # their ids, for the thought's record. None: off or unread

    def _wants_menu_on(self) -> bool:
        # A want becomes a concern by its event_ref, which only event mode keeps, and is carried by a take-on.
        return all(bool(getattr(self.s, k, False)) for k in ("PRIME_WANTS_MENU_ENABLED", "PRIME_INTENTION_TAKE_ON_ENABLED"))

    async def _read_wants_menu(self, inputs: FrameInputs, now: datetime) -> None:
        self._wants_known, self._wants_listed = {}, None
        if not (self._wants_menu_on() and inputs.event_mode):
            return
        raw, err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{wm.LIST_PATH}")
        try:
            listed = wm.WantsToTakeUpV1.model_validate(raw) if raw is not None else None
        except ValueError as exc:       # the text of a validation error quotes the row
            listed, err = None, type(exc).__name__
        if listed is None:
            logger.warning("prime_wants_menu_unread err=%s", err)
            inputs.wants_menu = [f"(could not be read: {err or 'no answer'})"]
            return
        held = [c.event_ref for c in (*self.state.concerns, *self.state.waiting)]
        wants = wm.without_held(listed, [*held, *event_ids(inputs)], it.cooling_goals(self.intentions, now))
        inputs.wants_menu = wm.frame_lines(wants, listed.open_wants - len(listed.wants), now)
        self._wants_known, self._wants_listed = {w.want_id: w for w in wants}, [w.want_id for w in wants]

    def _wants_moves(self) -> tuple[str, ...]:
        """The move exists only in a thought that was shown a want to take up."""
        return (wm.MOVE_KIND,) if self._wants_known else ()

    def _take_up(self, answer: PrimeAnswerV1, thought_id: str, listed: Collection[str]) -> tuple[PrimeAnswerV1, Optional[str], Optional[str]]:
        """(the answer to apply, the event_ref of the want it takes up, why the move can not go). Any other answer comes back as it was.
        ``listed``: the events this thought was shown. An add that names another one is refused later, so it takes no slot."""
        move = answer.move
        if not isinstance(move, wm.TakeUpWantMoveV1):
            return answer, None, None
        gone = {d.concern_id for d in answer.concerns.drop}
        left = sum(c.concern_id not in gone for c in self.state.concerns) + sum(
            a.event_id is None or a.event_id in listed for a in answer.concerns.add)
        plain = answer.model_copy(update={"move": None})
        if why := wm.problem(move, self._wants_known, free_slots=MAX_CONCERNS - left,
                                promises_waiting=sum(bool(c.promise_text) for c in self.state.waiting)):
            return plain, None, why
        want = self._wants_known[move.want_id.strip()]
        ref = wm.offer_ref(want.want_id, thought_id)
        add = {"text": want.words[:wm.CONCERN_WORDS], "event_id": ref}
        concerns = type(answer.concerns).model_validate({**answer.concerns.model_dump(), "add": [*(a.model_dump() for a in answer.concerns.add), add]})
        return plain.model_copy(update={"concerns": concerns}), ref, None

    def _took_up(self, applied: Applied, move: Any, ref: Optional[str], why: Optional[str],
                 check: Optional[Callable[[TakeOnMoveV1, PrimeStateV1], Optional[str]]]) -> None:
        """After the answer was applied: the concern has its id, so the move is a take-on of it now."""
        if ref is None:
            if why is not None:
                applied.move, applied.move_refusal, applied.move_malformed = None, why, True
            return
        concern = next((c for c in applied.state.concerns if c.event_ref == ref), None)
        if concern is None:
            applied.state = _without(applied.state, lambda c: c.event_ref == ref)      # it may wait for a slot
            applied.move, applied.move_refusal = None, "the want got no slot, so it was not taken up"
            return
        take_on = TakeOnMoveV1(kind="take_on", concern_id=concern.concern_id, why=" ".join(str(move.why).split())[:600])
        refusal = check(take_on, applied.state) if check is not None else "taking a concern on is switched off"
        if refusal is not None:
            applied.state = self._untaken(applied, applied.state, concern.concern_id)
            applied.move, applied.move_refusal = None, refusal
            return
        applied.move, applied.about, applied.took_up = take_on, concern.concern_id, move.want_id.strip()

    @staticmethod
    def _untaken(applied: Applied, state: PrimeStateV1, concern_id: str) -> PrimeStateV1:
        """The state without the concern the move made. Nothing of it stays behind: Prime asked to take the want up, not to hold it."""
        applied.added = [c for c in applied.added if c != concern_id]
        applied.took_up = applied.about = None
        return _without(state, lambda c: c.concern_id == concern_id)

    def _settle_take_up(self, applied: Applied, not_sent: Optional[str]) -> None:
        """Once the act gate and the act ledger have answered."""
        if not applied.took_up:
            return
        if not_sent is None:
            logger.info("prime_want_taken_up concern=%s want=%s", applied.about, applied.took_up)
        elif applied.about:
            applied.move, applied.move_refusal = None, not_sent
            self.state = self._untaken(applied, self.state, applied.about)


def _without(state: PrimeStateV1, gone: Callable[[Any], bool]) -> PrimeStateV1:
    return state.model_copy(update={"concerns": [c for c in state.concerns if not gone(c)], "waiting": [c for c in state.waiting if not gone(c)]})


__all__ = ["WantsSide"]
