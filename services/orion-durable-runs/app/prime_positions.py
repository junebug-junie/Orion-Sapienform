"""The positions Orion has lived by, for Prime, with a blind holdback (wonders design, W4 and test 3).

``POST /positions/prime-read``, once per thought. The group is stored in ``prime_position_arm``, which Orion's read login cannot see, so
no log line and no error here may name one. Nothing is read or written while ``POSITIONS_OPEN`` is False (orion/curiosity/wonder_mine.py)
or an attention winner test is open.

The group is a salted hash of the thought's id. Orion can read those ids and this public file, so a fixed salt would let them work out
every group, as they did for the cooling act (orion/blind_registry.py). Each row has a salt of its own, kept beside the arm.
"""
from __future__ import annotations

import hashlib
import logging
import secrets
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException

from app.understanding_picture import attention_test_open
from app.understanding_store import _all
from orion.curiosity import wonder_mine
from orion.schemas.prime_positions import (
    PRIME_POSITIONS_PATH, PrimePositionsAskV1, PrimePositionsReadV1, positions_that_fit,
)

logger = logging.getLogger("orion-durable-runs.prime_positions")

MIGRATION = "services/orion-sql-db/manual_migration_prime_reads_positions_v1.sql"
HOLDBACK = 0.2  # design section 8, test 3. Fixed: scripts/analysis/prime_position_holdback.py is planned on it

# One answer per thought: a turn's tools can reach this route and know old thought ids, and a second answer would tell the group.
DRAW_SQL = """
INSERT INTO prime_position_arm (thought_id, drawn_at, arm, salt, stand_refs)
VALUES (%(thought_id)s, %(at)s, %(arm)s, %(salt)s, %(stand_refs)s)
ON CONFLICT (thought_id) DO NOTHING RETURNING arm
"""


def position_arm(thought_id: str, salt: str) -> str:
    u = int(hashlib.sha256(f"prime-position|{salt}|{thought_id}".encode()).hexdigest()[:8], 16) / 0x100000000
    return "held_back" if u < HOLDBACK else "shown"


class PrimePositionsDesk:
    def __init__(self, pool: Any, *, test_open: Callable[[], bool] = attention_test_open,
                 salt: Callable[[], str] = lambda: secrets.token_hex(16),
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.test_open, self.salt, self.now = pool, test_open, salt, now

    async def for_prime(self, thought_id: str) -> PrimePositionsReadV1:
        def none(reason: str) -> PrimePositionsReadV1:
            return PrimePositionsReadV1(offered=False, reason=reason)

        if not wonder_mine.positions_open():
            return none("switch_off")
        if self.test_open():
            return none("attention_test_open")
        try:
            async with self.pool.connection() as conn:
                stands, meetings = await _all(conn, wonder_mine.STANDS_SQL), await _all(conn, wonder_mine.MEETINGS_SQL)
            mine = wonder_mine.mine_from_rows(stands, meetings, now=self.now())
        except Exception as exc:  # noqa: BLE001 -- the type only: the text can hold Orion's words
            logger.warning("prime_positions_unread err=%s: is %s applied, and its rights", type(exc).__name__, MIGRATION)
            return none("read_failed")
        if not mine:
            return none("none_mine")
        text, given = positions_that_fit(mine)
        if not given:
            return none("too_long")
        salt = self.salt()
        try:
            async with self.pool.connection() as conn:
                drawn = await _all(conn, DRAW_SQL, {
                    "thought_id": thought_id, "at": self.now(), "arm": position_arm(thought_id, salt), "salt": salt,
                    "stand_refs": [f"{m.stand_id}:{m.version}" for m in given]})
        except Exception as exc:  # noqa: BLE001 -- the type only: the text can hold the row, and so the group
            logger.warning("prime_positions_not_offered err=%s: is %s applied, and its rights", type(exc).__name__, MIGRATION)
            return none("group_not_stored")
        if not drawn:
            return none("already_asked")
        return PrimePositionsReadV1(offered=True, text=text if drawn[0]["arm"] == "shown" else None)


def build_prime_positions_router(desk_of: Callable[[], Optional[PrimePositionsDesk]]) -> APIRouter:
    router = APIRouter()

    @router.post(PRIME_POSITIONS_PATH)
    async def prime_positions_read(body: PrimePositionsAskV1) -> dict[str, Any]:
        desk = desk_of()
        if desk is None:
            raise HTTPException(503, "durable runs admission is not running")
        return (await desk.for_prime(body.thought_id)).model_dump(mode="json")

    return router
