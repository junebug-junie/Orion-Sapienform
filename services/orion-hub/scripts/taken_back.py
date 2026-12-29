"""Who may ask the marks of what Juniper took back, how often, and what they are told
(docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md). Only Hub's database login can read the marks.

POST /api/privacy/taken-back   {"words": "<an outgoing text>"} -> {"held": true|false}

* The harness governor's privacy filter posts each GitHub write and push here (orion/memory/mesh_edge.py ``ask_hub``). It is told held or
  not held: no words, no count, no place.
* Hub's own filter (the consult, the posts of Orion's reviews) asks in place, through ``HERE``.
* Every ask is one log line and one count in ``juniper_taken_back_ask_day``, shown on "Questions between us".
* Asks from outside this process have a daily limit. Past it nothing is answered, and the write is held.
* ``same_question``: whether a question is one she took back, or all but one word of it. For ``curiosity_ask_juniper`` only.

HUB_TAKEN_BACK_MARKS_ENABLED=false: Forget keeps no marks, and none are asked. No log line here carries a word of a text.
"""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Any, Dict, List, Sequence, Tuple

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from orion.docker_callers import is_docker_network_caller
from orion.memory.mesh_edge import (
    ASK_WORDS, TAKEN_BACK_PATH, MeshEdgeUnavailable, TakenBack, _reader, fold_words, mark_spots, normalize, resolve_dsn, run_digest,
    why_not,
)
from orion.reverie.questions import WORD

logger = logging.getLogger("orion-hub.taken-back")
router = APIRouter(tags=["privacy"])

# A day (UTC), for all callers from outside Hub together. The busiest day so far had 24 GitHub writes and pushes (2026-12-25, one ask
# each), and the longest text 21,000 runs. A held answer is the rare one: only a text that repeats what she took back gets it.
ASKS_A_DAY = 200
RUNS_A_DAY = 600_000
HELD_A_DAY = 10
MAX_CHARS = 2_000_000
HUB, GOVERNOR = "hub", "docker"

ANY_MARK_SQL = "SELECT EXISTS (SELECT 1 FROM juniper_taken_back_mark) AS marks, EXISTS (SELECT 1 FROM juniper_taken_back_key) AS has_key"
TODAY = "(now() AT TIME ZONE 'UTC')::date"
COUNT_SQL = (
    f"INSERT INTO juniper_taken_back_ask_day AS d (day, caller, asks, runs) VALUES ({TODAY}, %s, 1, %s) "
    "ON CONFLICT (day, caller) DO UPDATE SET asks = d.asks + 1, runs = d.runs + excluded.runs"
)
SPENT_SQL = (
    "SELECT coalesce(sum(asks), 0) AS asks, coalesce(sum(runs), 0) AS runs, coalesce(sum(held), 0) AS held "
    f"FROM juniper_taken_back_ask_day WHERE day = {TODAY} AND caller <> '{HUB}'"
)
HELD_SQL = f"UPDATE juniper_taken_back_ask_day SET held = held + 1 WHERE day = {TODAY} AND caller = %s"
REFUSED_SQL = f"UPDATE juniper_taken_back_ask_day SET refused = refused + 1 WHERE day = {TODAY} AND caller = %s"
# The key is used here and never comes out.
MATCH_SQL = (
    "SELECT q.n FROM juniper_taken_back_key k CROSS JOIN unnest(%s::text[]) WITH ORDINALITY AS q(digest, n) "
    "WHERE EXISTS (SELECT 1 FROM juniper_taken_back_mark m WHERE m.mark = sha256(k.key || decode(q.digest, 'hex')))"
)
DAYS_SQL = (
    "SELECT day, sum(asks) AS asks, sum(runs) AS runs, sum(held) AS held, sum(refused) AS refused FROM juniper_taken_back_ask_day "
    f"WHERE day > {TODAY} - 14 GROUP BY day ORDER BY day DESC"
)
KEEP_QUESTION_SQL = (
    "INSERT INTO juniper_taken_back_question (mark) SELECT sha256(k.key || decode(d.digest, 'hex')) "
    "FROM unnest($1::text[]) AS d(digest) CROSS JOIN juniper_taken_back_key k ON CONFLICT DO NOTHING"
)
SAME_QUESTION_SQL = (
    "SELECT EXISTS (SELECT 1 FROM juniper_taken_back_key k CROSS JOIN unnest($1::text[]) AS d(digest) "
    "JOIN juniper_taken_back_question q ON q.mark = sha256(k.key || decode(d.digest, 'hex')))"
)


class LimitReached(MeshEdgeUnavailable):
    pass


def enabled() -> bool:
    from scripts.settings import settings

    return bool(settings.HUB_TAKEN_BACK_MARKS_ENABLED)


def look(folded: Sequence[str], caller: str, address: str = "") -> List[Tuple[int, int]]:
    """(place, words) of each run of ``folded`` she took back. Counted and logged. Raises ``MeshEdgeUnavailable``: not checked is not clean."""
    spots = mark_spots(len(folded)) if enabled() else []
    if not spots:
        return []
    started = time.monotonic()
    try:
        with _reader(resolve_dsn(), readonly=False) as cur:
            cur.execute(ANY_MARK_SQL)
            there = cur.fetchone()
            if not there["marks"]:
                return []        # nothing to test a guess against, so nothing to count
            if not there["has_key"]:     # marks nothing can match any more
                raise MeshEdgeUnavailable("the marks of what she took back have no key")
            cur.execute(COUNT_SQL, (caller, len(spots)))
            cur.execute(SPENT_SQL)
            spent = cur.fetchone()
            if caller != HUB and (spent["asks"] > ASKS_A_DAY or spent["runs"] > RUNS_A_DAY or spent["held"] >= HELD_A_DAY):
                cur.execute(REFUSED_SQL, (caller,))
                logger.error("taken_back_limit_reached caller=%s from=%s runs=%d asks_today=%d runs_today=%d held_today=%d", caller, address,
                             len(spots), spent["asks"], spent["runs"], spent["held"])
                raise LimitReached("this check was asked too often today, or found too much. It opens again at midnight UTC")
            cur.execute(MATCH_SQL, ([run_digest(folded[i:i + n]) for i, n in spots],))
            found = [spots[int(r["n"]) - 1] for r in cur.fetchall()]
            if found:
                cur.execute(HELD_SQL, (caller,))
    except MeshEdgeUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 -- no "from": the driver's text can hold the digests
        why = why_not(exc)
        logger.warning("taken_back_not_checked caller=%s err=%s why=%s", caller, type(exc).__name__, why)
        raise MeshEdgeUnavailable(f"what she took back could not be checked: {why}") from None
    logger.info("taken_back_asked caller=%s from=%s runs=%d held=%s ms=%d", caller, address, len(spots), bool(found),
                (time.monotonic() - started) * 1000)
    return found


HERE = TakenBack(held=lambda folded: bool(look(folded, HUB)), places=lambda folded: look(folded, HUB))


class AskBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    words: str = Field(max_length=MAX_CHARS)


@router.post(TAKEN_BACK_PATH)
def taken_back(request: Request, body: AskBody) -> Dict[str, bool]:     # not async: it hashes and waits for Postgres
    """Held or not held. Only for a caller on one of athena's Docker networks, where the harness governor is. Hub has no logins, so
    this keeps out the house network and Tailscale, not another container on athena."""
    address = str(getattr(request.client, "host", "") or "")
    if not address or not is_docker_network_caller(address):
        raise HTTPException(status_code=403, detail={"why": "Hub answers this only to the services on its own machine"})
    folded = fold_words(normalize(body.words))
    if len(folded) > ASK_WORDS:
        raise HTTPException(status_code=413, detail={"why": f"the text is longer than {ASK_WORDS} words"})
    try:
        return {"held": bool(look(folded, GOVERNOR, address))}
    except LimitReached as exc:
        raise HTTPException(status_code=429, detail={"why": str(exc)}) from None
    except MeshEdgeUnavailable as exc:
        raise HTTPException(status_code=503, detail={"why": str(exc)}) from None


async def asked_lately(pool: Any) -> List[Dict[str, Any]]:
    """The last 14 days with an ask, newest first: counts only."""
    return [{"day": r["day"].isoformat(), **{k: int(r[k]) for k in ("asks", "runs", "held", "refused")}} for r in await pool.fetch(DAYS_SQL)]


def _word_sets(question: str) -> Tuple[int, List[str], List[str]]:
    """How many different words, all of them as one string, and all but one, for each one. Order and repeats are not kept."""
    words = sorted(set(WORD.findall((question or "").lower())))
    return len(words), [" ".join(words)] if words else [], [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]


def _tagged(tag: str, sets: Sequence[str]) -> List[str]:
    return [hashlib.sha256(f"question:{tag}:{s}".encode()).hexdigest() for s in sets]


def question_marks(question: str) -> List[str]:
    """What Forget keeps of a question: no word of it can be tested alone, only (almost) all of them together."""
    _, whole, less_one = _word_sets(question)
    return sorted(_tagged("all", whole) + _tagged("less_one", less_one))


def question_asks(question: str) -> List[str]:
    """The marks that would make ``question`` the same as one taken back: the same words, or one more, one fewer or one other, as long as
    that is within SAME_QUESTION_JACCARD (0.85). Two changed words in a long question are not caught."""
    count, whole, less_one = _word_sets(question)
    return (_tagged("all", whole) + (_tagged("less_one", whole) if count >= 6 else []) + (_tagged("all", less_one) if count >= 7 else [])
            + (_tagged("less_one", less_one) if count >= 13 else []))


async def same_question(conn: Any, question: str) -> bool:
    """She took this question back, or one that is almost the same. A check that fails lets the question through: it is logged, and a
    broken table must not end all of Orion's questions."""
    if not enabled():
        return False
    try:
        async with conn.transaction():
            await conn.execute("SET LOCAL lock_timeout = '2s'")
            return bool(await conn.fetchval(SAME_QUESTION_SQL, question_asks(question)))
    except Exception as exc:  # noqa: BLE001
        logger.error("taken_back_question_not_checked err=%s", type(exc).__name__)
        return False


__all__ = ["HERE", "asked_lately", "enabled", "look", "question_asks", "question_marks", "router", "same_question"]
