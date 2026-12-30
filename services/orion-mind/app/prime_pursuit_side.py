"""Prime sees Orion's pursuits and can stop one, from the resident loop (rules in orion/prime/pursuits.py).

The list is read once a thought, when the frame is built. The stop is sent inside the thought and waited for, like a commissioned look: what
came of it is told in the same thought. No answer is unknown, never a success, and it is not sent again. A second stop of the same pursuit
changes nothing. orion-durable-runs stores the stop and files its act (orion/pursuit/acts.py), so none is opened here.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional
from uuid import uuid4

from orion.core.bus.bus_schemas import BaseEnvelope
from orion.prime import pursuits as pu
from orion.prime.thought import FrameInputs
from orion.pursuit.verb import STORED, UNKNOWN, prime_stop_request, result_of
from orion.schemas.orion_pursuit import PursuitListV1

from .prime_agenda import CORTEX_CHANNEL, CORTEX_REPLY_PREFIX, CORTEX_TIMEOUT_SEC

logger = logging.getLogger("orion-mind.prime")


class PursuitSide:
    """Mixed into PrimeRuntime. Uses the loop's own ``s``, ``bus``, ``source`` and ``_read``."""

    def _init_pursuits(self) -> None:
        self._pursuits_known: tuple[str, ...] = ()      # the ids in the frame of the thought under way
        self._stop_unconfirmed = False                  # the last stop was sent, and no answer said what became of it

    async def _read_pursuits(self, inputs: FrameInputs, now: datetime) -> None:
        self._pursuits_known = ()
        raw, err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{pu.LIST_PATH}")
        try:
            listed = PursuitListV1.model_validate(raw) if raw is not None else None
        except ValueError as exc:       # the text of a validation error quotes the row
            listed, err = None, type(exc).__name__
        if listed is None:
            logger.warning("prime_pursuits_unread err=%s", err)
            inputs.pursuits = pu.unread_lines(err or "no answer")
            return
        inputs.pursuits = pu.frame_lines(listed, now)
        self._pursuits_known = tuple(p.pursuit_id for p in pu.shown(listed))

    def _pursuit_moves(self) -> tuple[str, ...]:
        """The move exists only in a thought that was shown a pursuit."""
        return (pu.MOVE_KIND,) if self._pursuits_known else ()

    def _stop_problem(self, move: pu.StopPursuitMoveV1) -> Optional[str]:
        return pu.stop_problem(move, self._pursuits_known)

    async def _stop_pursuit(self, move: pu.StopPursuitMoveV1, *, thought_id: str) -> Optional[str]:
        """Send it and wait. Why it was not stopped, or None."""
        act, corr = pu.stop_request(move), str(uuid4())
        req, reply = prime_stop_request(act, request_id=f"prime-stop-{thought_id}"), f"{CORTEX_REPLY_PREFIX}{corr}"
        try:
            msg = await self.bus.rpc_request(
                CORTEX_CHANNEL, BaseEnvelope(kind=req.kind, source=self.source, correlation_id=corr, reply_to=reply, payload=req.model_dump(mode="json")),
                reply_channel=reply, timeout_sec=CORTEX_TIMEOUT_SEC, require_listener=True)
            decoded = self.bus.codec.decode(msg.get("data"))
            status, why = result_of(decoded.envelope.payload if decoded.ok else None)
        except Exception as exc:  # noqa: BLE001 -- no answer is not a yes, and it is not sent again
            status, why = UNKNOWN, type(exc).__name__
        self._stop_unconfirmed = status == UNKNOWN
        logger.info("prime_pursuit_stop pursuit=%s status=%s", act.pursuit_id, status)
        if status == STORED:
            return None
        if status == UNKNOWN:
            return f"whether {act.pursuit_id} was stopped is unknown ({why or 'no answer'}). It is not sent again for you"
        return f"{act.pursuit_id} was not stopped: {why or 'no reason was given'}"


__all__ = ["PursuitSide"]
