"""The day the house map's writing ends: Orion is told, and Juniper is asked one question. With or without a roam.

Spec: docs/superpowers/specs/2026-12-29-body-house-map-design.md, part 9. Every ten minutes, while no roam runs, this
reads how much the map has written. At the end it sends one HouseMapEndV1 to orion-prediction, which stores it once and
says whether the map had won. The temporal self tells Orion from that row. Then Juniper gets one Hub card. That she was
asked is stored too, so a restart does not ask again. What fails is tried again ten minutes later.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Optional
from uuid import UUID

from orion.embodiment.roam.house_map_result import GATE_MINUTES, WON_AND_TIME_UP, asked_id
from orion.schemas.notify import ChatAttentionRequest
from orion.schemas.prediction import HouseMapAskedV1, HouseMapEndV1, HouseMapResultV1

from app.map_keeper import MapKeeper

logger = logging.getLogger("orion-body-roam.map_end")

EVERY_S = 600.0


def card(end: HouseMapEndV1, got: HouseMapResultV1, *, source: str) -> ChatAttentionRequest:
    """One question with a recommendation in it."""
    more = next((m for m in GATE_MINUTES if m > end.minutes_allowed), None)
    allow = f"allow {more} minutes in all (BODY_ROAM_MAP_MINUTES={more})" if more else "keep it as it is"
    if got.verdict == WON_AND_TIME_UP:
        advice = f"{allow}. It works, and more driving makes it better."
    elif end.why == "minutes" and more:
        advice = (f"{allow}. A check after {GATE_MINUTES[0]} minutes can only confirm a clear win, so no verdict says little. "
                  "If the check was not run yet, an agent runs it first.")
    else:
        advice = "remove it, unless the car will drive again soon."
    if end.why == "days" and got.verdict == WON_AND_TIME_UP:
        advice += f" The {end.days} days are fixed in the code, so that needs a small change."
    return ChatAttentionRequest(
        attention_id=UUID(asked_id(str(got.result_id))), source_service=source, severity="warning", require_ack=True,
        reason="The car's house map stopped learning: more driving, or remove it?",
        message=f"{got.summary}.\n\nMy recommendation: {advice}\n\nNothing happens until you say so to an agent.",
        context={"source_service": source, "event_kind": "orion.body_roam.house_map_end.v1", "why": end.why,
                 "verdict": got.verdict, "minutes_used": round(end.minutes_used, 1), "minutes_allowed": end.minutes_allowed})


class MapEnd:
    def __init__(self, *, keeper: MapKeeper, roaming: Callable[[], bool],
                 store: Callable[[HouseMapEndV1 | HouseMapAskedV1], Awaitable[HouseMapResultV1]],
                 ask: Callable[[ChatAttentionRequest], Awaitable[None]], source: str,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self.keeper, self.roaming, self.source = keeper, roaming, source
        self._store, self._ask, self._sleep = store, ask, sleep
        self._asked: Optional[UUID] = None
        self._done: Optional[tuple] = None
        self.said: dict[str, Any] = {"orion_told": False, "juniper_asked": False, "error": None}

    async def look(self) -> None:
        if self.roaming() or not await self.keeper.refresh_use():
            return
        end = self.keeper.end()
        key = (end.first_look_at, end.minutes_allowed, end.days) if end is not None else None
        if end is None or key == self._done:
            return
        self.said = {"orion_told": False, "juniper_asked": False, "error": None}
        got = await self._store(end)
        self.said["orion_told"] = True
        if not got.asked:
            if self._asked != got.result_id:
                await self._ask(card(end, got, source=self.source))
                self._asked = got.result_id  # the mark below can fail: then only the mark is tried again
            await self._store(HouseMapAskedV1(end_id=got.result_id))
        self.said["juniper_asked"], self._done = True, key
        logger.info("house_map_end_told why=%s verdict=%s", end.why, got.verdict)

    async def run(self) -> None:
        while True:
            await self._sleep(EVERY_S)
            try:
                await self.look()
            except Exception as exc:  # noqa: BLE001 - tried again. /health says it
                self.said["error"] = f"{type(exc).__name__}: {exc}"[:200]
                logger.warning("house_map_end_not_told err=%s", self.said["error"])
