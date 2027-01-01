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
from orion.understanding.back import LEFT_WITHIN, LeftMiss, left_misses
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
# Claims with a guess that was settled lately and went wrong, whether or not the picture still has them (WAY_ROUND_ANSWERS_ENABLED).
LATELY_WRONG_SQL = """
SELECT DISTINCT c.claim_id AS root, c.claim_text AS words
FROM mind_expectation e JOIN mind_expectation_result r USING (expectation_id) JOIN understanding_claim c ON c.claim_id = ANY(e.root_claim_ids)
WHERE e.with_picture AND r.weight < 0 AND r.settled_at > %(since)s ORDER BY 1
"""
BACK_ANSWERS_SQL = """
SELECT source_ref, about_ref, answer, shown_count FROM mind_answer
WHERE about_ref = ANY(%(abouts)s) AND source_ref LIKE 'mind_expectation:%%'
"""
REFUSED_SQL = """
SELECT m.pursue_refused, c.claim_text AS words FROM mind_answer m JOIN understanding_claim c ON m.about_ref = 'understanding_claim:' || c.claim_id
WHERE m.pursue_refused IS NOT NULL AND m.source_ref LIKE 'mind_expectation:%%' AND m.answered_at >= %(since)s ORDER BY m.answered_at, m.answer_id LIMIT 3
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


async def _back_answers(conn: Any, roots: Iterable[str]) -> list[dict[str, Any]]:
    """The mind_answer rows about these claims, in the shape ``misses.waiting`` reads. "not_sure" closes a miss like any other answer."""
    rows = await _all(conn, BACK_ANSWERS_SQL, {"abouts": [f"understanding_claim:{r}" for r in roots]})
    return [{"expectation_id": r["source_ref"].partition(":")[2], "root_claim_id": r["about_ref"].partition(":")[2], "answer": r["answer"],
             "shown_count": r["shown_count"]} for r in rows]


async def read_left(conn: Any, claims: Sequence[UnderstandingClaimV1], *, line: float, now: datetime) -> list[LeftMiss]:
    """The misses that wait for an answer, of claims that have left the picture. A claim is its exact words, so one that was written again has not left."""
    held = {c.claim_text for c in claims}
    words_of = {r["root"]: r["words"] for r in await _all(conn, LATELY_WRONG_SQL, {"since": now - LEFT_WITHIN}) if r["words"] not in held}
    if not words_of:
        return []
    params = {"roots": sorted(words_of)}
    answers = [*await _all(conn, ANSWERS_SQL, params), *await _back_answers(conn, words_of)]
    return left_misses(words_of, await _all(conn, RESULTS_SQL, params), answers, line=line, now=now)


async def read_refused(conn: Any, since: datetime) -> list[dict[str, Any]]:
    """What Orion asked to go after in the last picture that was asked, and no pursuit was opened for."""
    return await _all(conn, REFUSED_SQL, {"since": since})


async def read_waiting(conn: Any, claims: Sequence[UnderstandingClaimV1], *, line: float, now: datetime,
                       asks_back: bool = False) -> tuple[list[Miss], list[str]]:
    """(the misses of these claims that wait for an answer, the exact words of the claims whose record is lost).
    ``asks_back``: mind_answer is read too, because only it has "not_sure" and the showings after a claim had left."""
    if not claims:
        return [], []
    roots = await read_roots(conn, claims)
    params = {"roots": sorted(set(roots.values()))}
    results = await _all(conn, RESULTS_SQL, params)
    if not results:
        return [], []
    answers = await _all(conn, ANSWERS_SQL, params)
    totals = records(results, set_aside(results, answers))
    if asks_back:
        answers = [*answers, *await _back_answers(conn, params["roots"])]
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
