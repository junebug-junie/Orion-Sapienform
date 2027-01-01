"""What came back to a belief, Hub side: how often it was asked, and what the run said (Join 6, part 6c; orion/curiosity/asked_back.py).

Only with WAY_ROUND_ANSWERS_ENABLED. Off: nothing here reads or writes, and both curiosity prompts are what they were.
Never raises into the turn. While mind_answer cannot be read, nobody can say how often a thing was asked, so nothing is asked.
Logs carry ids and words of the four, never a reason."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from orion.curiosity import asked_back as ab
from orion.mind_answer import COLUMNS, showings
from orion.schemas.mind_answer import MindAnswerV1

logger = logging.getLogger("orion.hub.curiosity_answers")

SHOWINGS_SQL = f"""
SELECT source_ref, about_ref, run_id, shown_count, answer FROM mind_answer
WHERE answered_at > now() - interval '30 days' AND (source_ref LIKE '{ab.BET}:%' OR source_ref LIKE '{ab.STRAIN}:%')
"""
OPENED_SQL = "SELECT pursuit_id, about_ref FROM orion_pursuit WHERE opened_turn_id = $1 AND about_ref = ANY($2::text[]) ORDER BY opened_at"
OPEN_NOW_SQL = "SELECT count(*) AS n FROM orion_pursuit WHERE state IN ('open', 'waiting')"
INSERT_SQL = (f"INSERT INTO mind_answer ({', '.join(COLUMNS)}) VALUES ({', '.join(f'${i}' for i in range(1, len(COLUMNS) + 1))}) "
              "ON CONFLICT (answer_id) DO NOTHING")


def enabled() -> bool:
    from scripts.settings import settings

    return bool(getattr(settings, "WAY_ROUND_ANSWERS_ENABLED", False))


async def read_showings(pool: Any) -> Optional[list[Mapping[str, Any]]]:
    """None: it could not be read."""
    if pool is None:
        return None
    try:
        async with pool.acquire() as conn:
            return [dict(r) for r in await conn.fetch(SHOWINGS_SQL)]
    except Exception as exc:  # noqa: BLE001 -- the run goes on and asks nothing
        logger.warning("curiosity_answers_unread err=%s", type(exc).__name__)
        return None


async def store_answers(pool: Any, reader: Any, run_id: str, turn_id: str, prompt: str, now: Optional[datetime] = None) -> int:
    """One row for each question this run's prompt asked, after the turn ran. How many were new."""
    asked = ab.questions_in(prompt)
    if not asked or pool is None or reader is None:
        return 0
    try:
        found = await asyncio.to_thread(reader.query, ab.answers_cypher(run_id))
    except Exception as exc:  # noqa: BLE001 -- unknown is not a silence: nothing is stored, and the question can be asked again
        logger.warning("curiosity_answers_graph_unread run=%s err=%s", run_id, type(exc).__name__)
        return 0
    try:
        async with pool.acquire() as conn:
            before = ab.others([dict(r) for r in await conn.fetch(SHOWINGS_SQL)], run_id)
            opened: dict[str, str] = {}
            open_now = None
            try:
                for r in await conn.fetch(OPENED_SQL, turn_id, [about for _, about in asked.values()]):
                    opened.setdefault(r["about_ref"], r["pursuit_id"])
                open_now = int((await conn.fetch(OPEN_NOW_SQL))[0]["n"])
            except Exception as exc:  # noqa: BLE001 -- the answer counts without it
                logger.warning("curiosity_answers_pursuits_unread run=%s err=%s", run_id, type(exc).__name__)
            rows = ab.answer_rows(run_id, asked, found[0] if found else None, showings(before), opened=opened, open_now=open_now,
                                  at=now or datetime.now(timezone.utc))
            new = 0
            for row in rows:
                stored = MindAnswerV1.model_validate(row).model_dump()
                new += str(await conn.execute(INSERT_SQL, *(stored[c] for c in COLUMNS))).endswith(" 1")
        logger.info("curiosity_answers_stored run=%s answers=%s new=%d", run_id, [(r["source_ref"], r["answer"]) for r in rows], new)
        return new
    except Exception as exc:  # noqa: BLE001 -- the turn's own result stands
        logger.warning("curiosity_answers_failed run=%s err=%s", run_id, type(exc).__name__)
        return 0


__all__ = ["INSERT_SQL", "OPENED_SQL", "OPEN_NOW_SQL", "SHOWINGS_SQL", "enabled", "read_showings", "store_answers"]
