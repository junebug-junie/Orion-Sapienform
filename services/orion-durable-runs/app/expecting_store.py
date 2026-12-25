"""What Expecting reads and writes from ``mind.understanding`` (docs/superpowers/specs/2026-12-24-expecting-loop-design.md).

Guesses and their results belong to orion-prediction (``mind_expectation``, ``mind_expectation_result``): they are read here and written
there, over HTTP. The answers to misses (``understanding_miss_answer``) are this service's own, stored with the picture they were given in."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence

from orion.expecting.misses import Miss, records, set_aside, waiting
from orion.expecting.score import RECORD_LOST, wake_line
from orion.schemas.expecting import ExpectationMenuItemV1, MindExpectationV1, UnderstandingMissAnswerV1
from orion.schemas.feeling import FEELING_STATE_REDIS_KEY, parse_feeling_frame
from orion.schemas.understanding import UnderstandingClaimV1

logger = logging.getLogger("orion-durable-runs.expecting")

HTTP_TIMEOUT_SEC = 20.0
MENU_LIMIT = 8

# A record belongs to the exact words, so a claim that was dropped and written again starts no new one.
ROOTS_SQL = """
SELECT DISTINCT ON (claim_text) claim_text, claim_id FROM understanding_claim WHERE claim_text = ANY(%(texts)s)
ORDER BY claim_text, created_at, claim_id
"""
RESULTS_SQL = """
SELECT e.expectation_id, e.root_claim_ids, e.family, e.orion_can_cause, e.item_text, e.word, e.usual, e.usual_n, e.stated, e.why, r.result, r.weight, r.settled_at, t.event_id
FROM mind_expectation e JOIN mind_expectation_result r USING (expectation_id)
LEFT JOIN temporal_self_event t ON t.event_id = 'expectation_result:' || e.expectation_id
WHERE e.with_picture AND e.root_claim_ids && %(roots)s::text[]
"""
ANSWERS_SQL = """
SELECT expectation_id, root_claim_id, answer, shown_count FROM understanding_miss_answer WHERE root_claim_id = ANY(%(roots)s)
"""
OPEN_ROOTS_SQL = """
SELECT DISTINCT unnest(e.root_claim_ids) AS root FROM mind_expectation e
WHERE e.with_picture AND NOT EXISTS (SELECT 1 FROM mind_expectation_result r WHERE r.expectation_id = e.expectation_id)
"""
OF_VERSION_SQL = "SELECT expectation_id FROM mind_expectation WHERE version_id = %(id)s AND with_picture ORDER BY expectation_id"
LAST_TURN_SQL = """
SELECT max(occurred_at) AS at FROM temporal_self_event WHERE source_kind = 'chat_turn' AND occurred_at > %(since)s AND occurred_at <= %(at)s
"""
ANSWER_COLUMNS = tuple(UnderstandingMissAnswerV1.model_fields)
INSERT_ANSWER_SQL = (f"INSERT INTO understanding_miss_answer ({', '.join(ANSWER_COLUMNS)}) VALUES "
                     f"({', '.join(f'%({c})s' for c in ANSWER_COLUMNS)}) ON CONFLICT (answer_id) DO NOTHING")


async def _all(conn: Any, sql: str, params: Optional[Mapping[str, Any]] = None) -> list[dict[str, Any]]:
    return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]


async def read_roots(conn: Any, claims: Sequence[UnderstandingClaimV1]) -> dict[str, str]:
    """claim id -> the id of the first claim with those exact words."""
    first = {r["claim_text"]: r["claim_id"] for r in await _all(conn, ROOTS_SQL, {"texts": [c.claim_text for c in claims]})}
    return {c.claim_id: first.get(c.claim_text, c.claim_id) for c in claims}


async def read_waiting(conn: Any, claims: Sequence[UnderstandingClaimV1], *, line: float, now: datetime) -> tuple[list[Miss], list[str]]:
    """(the misses of these claims that wait for an answer, the exact words of the claims whose record is lost)."""
    if not claims:
        return [], []
    roots = await read_roots(conn, claims)
    params = {"roots": sorted(set(roots.values()))}
    results = await _all(conn, RESULTS_SQL, params)
    if not results:
        return [], []
    answers = await _all(conn, ANSWERS_SQL, params)
    totals = records(results, set_aside(results, answers))
    return (waiting(roots, results, answers, line=line, now=now),
            sorted({c.claim_text for c in claims if totals.get(roots[c.claim_id], 0.0) <= RECORD_LOST}))


async def read_lost_texts(conn: Any, texts: Iterable[str]) -> set[str]:
    """Which of these words already lost their record, also when no claim in the picture has them any more."""
    first = {r["claim_id"]: r["claim_text"] for r in await _all(conn, ROOTS_SQL, {"texts": sorted(set(texts))})}
    if not first:
        return set()
    results = await _all(conn, RESULTS_SQL, {"roots": sorted(first)})
    totals = records(results, set_aside(results, await _all(conn, ANSWERS_SQL, {"roots": sorted(first)})))
    return {text for root, text in first.items() if totals.get(root, 0.0) <= RECORD_LOST}


async def open_roots(conn: Any) -> set[str]:
    return {r["root"] for r in await _all(conn, OPEN_ROOTS_SQL)}


async def expectation_ids_of(conn: Any, version_id: str) -> list[str]:
    return [r["expectation_id"] for r in await _all(conn, OF_VERSION_SQL, {"id": version_id})]


async def insert_answers(conn: Any, answers: Sequence[UnderstandingMissAnswerV1]) -> None:
    for answer in answers:
        await conn.execute(INSERT_ANSWER_SQL, answer.model_dump())


async def feeling_line(redis_get: Callable[[str], Awaitable[Any]]) -> float:
    """The line a miss has to pass to start a run, as Feeling sets it now. Feeling cannot be read: the line without it."""
    try:
        frame = parse_feeling_frame(await asyncio.wait_for(redis_get(FEELING_STATE_REDIS_KEY), timeout=2.0))
    except Exception as exc:  # noqa: BLE001 -- Feeling is never a reason to hold up a picture
        logger.warning("expecting_feeling_unread err=%s: %s", type(exc).__name__, str(exc)[:160])
        frame = None
    return wake_line(frame.readout.activation if frame is not None else None)


class PredictionClient:
    """orion-prediction's menu and its placed guesses."""

    def __init__(self, url: Callable[[], str]) -> None:
        self._url = url

    async def _post(self, path: str, body: dict[str, Any]) -> Any:
        import httpx

        url = (self._url() or "").strip().rstrip("/")
        if not url:
            raise RuntimeError("ORION_PHYSIOLOGY_PREDICTION_URL is empty")
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SEC) as client:
            response = await client.post(f"{url}{path}", json=body)
        if response.status_code >= 400:
            raise RuntimeError(f"orion-prediction {path} answered {response.status_code}: {response.text[:200]}")
        return response.json()

    async def menu(self, at: datetime, picture_words: str) -> list[ExpectationMenuItemV1]:
        got = await self._post("/expectations/menu", {"at": at.isoformat(), "picture_words": picture_words, "limit": MENU_LIMIT})
        return [ExpectationMenuItemV1.model_validate(i) for i in got["items"]]

    async def place(self, rows: Sequence[MindExpectationV1]) -> dict[str, Any]:
        """``expectation_ids``: the ones stored now or before. ``refused``: how many were left out, by reason."""
        return await self._post("/expectations/place", {"expectations": [r.model_dump(mode="json") for r in rows]})
