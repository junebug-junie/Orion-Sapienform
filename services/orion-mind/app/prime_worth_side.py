"""One past choice is asked about in a thought that can make one of the same kind (rules in orion/prime/worth_doing.py; Join 6, part 6c). On when
WAY_ROUND_ANSWERS_ENABLED is true.

The act is read once a thought, when the frame is built, and only where Prime may take a concern on. What the reply said is posted when the
thought is over, silence too: a showing counts only when the model answered. Neither can fail a thought. Logs carry ids and the kind of a fault,
never words.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from orion.prime import worth_doing as wd
from orion.prime.thought import FrameInputs, _unwrapped

logger = logging.getLogger("orion-mind.prime")


class WorthSide:
    """Mixed into PrimeRuntime. Uses the loop's own ``s``, ``clock``, ``_read``, ``_post`` and ``_post_worth``."""

    def _init_worth(self) -> None:
        self._worth_act: Optional[str] = None               # shown to a model that answered
        self._worth_said: tuple[str, str] = ("not_answered", "")

    def _worth_url(self) -> str:
        return f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{wd.PATH}"

    async def _read_worth(self, inputs: FrameInputs) -> Optional[str]:
        """The act in this frame, or None. Without an act the frame and the prompt are as they were."""
        self._worth_act, self._worth_said = None, ("not_answered", "")
        if not getattr(self.s, "WAY_ROUND_ANSWERS_ENABLED", False) or not inputs.take_on:
            return None
        raw, err = await self._read(self._worth_url())
        try:
            got = wd.WorthDoingReadV1.model_validate(raw) if raw is not None else None
        except ValueError as exc:       # the text of a validation error quotes the act
            got, err = None, type(exc).__name__
        if got is None or got.act is None:
            logger.info("prime_worth_doing_not_shown reason=%s", (got.reason if got else err) or "no answer")
            return None
        inputs.worth_doing = wd.frame_lines(got.act)
        return got.act.source_ref

    def _hear_worth(self, parsed: Any) -> None:
        if self._worth_act is not None and isinstance(parsed, dict):
            self._worth_said = wd.read_reply(_unwrapped(parsed))

    async def _store_worth(self, thought_id: Optional[str]) -> None:
        act, self._worth_act = self._worth_act, None
        if act is None or not thought_id:
            return
        word, why = self._worth_said
        body = wd.WorthDoingAnswerV1(thought_id=thought_id, source_ref=act, answer=word, reason=why, answered_at=self.clock())
        data, err = await self._post(self._worth_url(), body.model_dump(mode="json"), send=self._post_worth)
        if data is None:
            logger.warning("prime_worth_doing_unstored thought=%s err=%s", thought_id, str(err).split(":")[0])


__all__ = ["WorthSide"]
