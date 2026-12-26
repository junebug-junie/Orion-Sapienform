"""A pursuit's turn reads Orion's now and records what it used, as the organ ``pursuit``.

Design: docs/superpowers/specs/2026-12-25-orion-pursuit-design.md ("Read back"). config/integration/organs.yaml names this module as the
organ's ``reads_now``. Only a turn that started by itself reads it here (app/pursuit_turns.py PursuitTurnRunner): a pursuit held in a chat or a
curiosity turn is worked on in that organ's own turn.

1. **Before the turn** (``read``): ``GET /temporal-self/now?organ=pursuit`` on this same service, with no ``since``, so it is what is new since
   the last such turn. ``render`` puts it below the trail, each line with its tag.
2. **After a turn that answered** (``close``): the tags in the reply go to ``POST /temporal-self/now/use``, at most 3. No tag is posted too, so the
   row says "read the now, cited nothing". A turn that never answered leaves the read open, and its next try is shown the same things.

It never fails a turn: every failure is None and one log line. No switch of its own: no turn starts while ORION_PURSUIT_ENABLED is off.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

import httpx

from orion.curiosity.now_section import extract_cites, parse_now
from orion.grammar.durable_run_acts import durable_run_act_id
from orion.schemas.orion_pursuit import PURSUIT_ORGAN
from orion.schemas.temporal_self import NOW_MAX_CITES, TemporalNowV1

logger = logging.getLogger("orion-durable-runs.pursuit")

SELF_URL = "http://127.0.0.1:8121"      # this service's own port in its container, like app/reminiscence_now.py
TIMEOUT_SEC = 5.0


def citing_ref(run_id: str) -> str:
    return f"pursuit_turn:{run_id}"


def render(now: Optional[TemporalNowV1]) -> str:
    """The lines for the prompt, or "" when there are none."""
    if now is None or not now.items:
        return ""
    out = ["What the rest of you lived since a pursuit last looked (each line starts with its tag):"]
    out += [f"- [experience:{i.event_id}] {i.organ}, {i.occurred_at:%Y-%m-%d %H:%MZ}: {i.label}" for i in now.items]
    out.append(f"If one of these changed what you did in this turn, end your reply with its tag exactly as shown, for example [experience:<id>]. "
               f"At most {NOW_MAX_CITES}. No tag is a real answer too.")
    return "\n".join(out)


class PursuitNow:
    def __init__(self, *, base_url: str = SELF_URL, timeout_sec: float = TIMEOUT_SEC, client_factory: Optional[Callable[[], Any]] = None) -> None:
        self.base_url, self.timeout_sec = base_url.rstrip("/"), float(timeout_sec)
        self._client = client_factory or (lambda: httpx.AsyncClient(timeout=self.timeout_sec))

    async def _get(self, run_id: str) -> Any:
        async with self._client() as client:
            return await client.get(f"{self.base_url}/temporal-self/now", params={"organ": PURSUIT_ORGAN, "run_ref": citing_ref(run_id)})

    async def _post(self, body: dict[str, Any]) -> Any:
        async with self._client() as client:
            return await client.post(f"{self.base_url}/temporal-self/now/use", json=body)

    async def read(self, run_id: str) -> Optional[TemporalNowV1]:
        try:
            resp = await asyncio.wait_for(self._get(run_id), self.timeout_sec)
            now, why = (parse_now(resp.json()), "not readable") if resp.status_code == 200 else (None, f"status {resp.status_code}")
        except Exception as exc:  # noqa: BLE001 -- the turn runs without the now
            now, why = None, type(exc).__name__
        if now is None:
            logger.warning("pursuit_now_unavailable run=%s why=%s", run_id, why)
        else:
            logger.info("pursuit_now_read run=%s shown_id=%s items=%d", run_id, now.shown_id, len(now.items))
        return now

    async def close(self, run_id: str, now: TemporalNowV1, text: str) -> None:
        cites = extract_cites(text, shown=[i.event_id for i in now.items])
        try:
            resp = await asyncio.wait_for(self._post({
                "shown_id": now.shown_id, "citing_ref": citing_ref(run_id), "cites": cites,
                "citing_act_id": durable_run_act_id("pursuit", run_id)}), self.timeout_sec)
            stored = len(resp.json().get("uses") or []) if resp.status_code == 200 else f"none, status {resp.status_code}"
        except Exception as exc:  # noqa: BLE001 -- a cite is never worth a failed turn
            stored = f"none, {type(exc).__name__}"
        logger.info("pursuit_now_cites run=%s shown_id=%s cites=%d stored=%s", run_id, now.shown_id, len(cites), stored)


__all__ = ["PursuitNow", "citing_ref", "render"]
