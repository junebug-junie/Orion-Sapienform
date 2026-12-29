"""Who may ask the marks of what Juniper took back, how often, and what they are told
(docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md). Only Hub's database login can read the marks.

POST /api/privacy/taken-back   {"words": "<an outgoing text>"} -> {"held": true|false}

* The harness governor's privacy filter posts each GitHub write and push here (orion/memory/mesh_edge.py ``ask_hub``). It is told held or
  not held: no words, no count, no place.
* Hub's own filter (the consult, the posts of Orion's reviews) asks in place, through ``HERE``, and gets the same yes or no. Orion can read
  what became of a consult, so a place would be worth more to a guesser than a yes.
* Every ask is one log line and one count in ``juniper_taken_back_ask_day``, shown on "Questions between us".
* Asks from outside have a daily limit, and so have the held answers of everyone together. Past it nothing is answered, and the text is held.
* ``same_question``: whether a question is one she took back, or all but one word of it. For ``curiosity_ask_juniper`` only.

HUB_TAKEN_BACK_MARKS_ENABLED=false: Forget keeps no marks, and none are asked. No log line here carries a word of a text.
"""
from __future__ import annotations

import hashlib
import logging
import time
from collections import OrderedDict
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

# A day (UTC). Asks and runs: all callers from outside Hub together. The busiest day so far had 24 GitHub writes and pushes (2026-12-25,
# one ask each), and the longest text 21,000 runs. Held: Hub's own checks too, since Orion can see those outcomes as well. A held answer is
# the rare one: only a text that repeats what she took back gets it, and the same text again is not a new one (``_held_before``).
ASKS_A_DAY = 200
RUNS_A_DAY = 300_000
HELD_A_DAY = 10
MAX_CHARS = 2_000_000
HUB, GOVERNOR = "hub", "docker"

ANY_MARK_SQL = "SELECT EXISTS (SELECT 1 FROM juniper_taken_back_mark) AS marks, EXISTS (SELECT 1 FROM juniper_taken_back_key) AS has_key"
TODAY = "(now() AT TIME ZONE 'UTC')::date"
# One ask at a time: many at once would all read the same count.
LOCK_SQL = "SELECT pg_advisory_xact_lock(hashtext('juniper_taken_back_ask_day'))"
SPENT_SQL = (
    f"SELECT coalesce(sum(asks) FILTER (WHERE caller <> '{HUB}'), 0) AS asks, coalesce(sum(runs) FILTER (WHERE caller <> '{HUB}'), 0) AS runs, "
    f"coalesce(sum(held), 0) AS held FROM juniper_taken_back_ask_day WHERE day = {TODAY}"
)
# A refused ask adds only to ``refused``, so one text that is too long does not close the day for the others.
COUNT_SQL = (
    f"INSERT INTO juniper_taken_back_ask_day AS d (day, caller, asks, runs, held, refused) VALUES ({TODAY}, %s, %s, %s, %s, %s) "
    "ON CONFLICT (day, caller) DO UPDATE SET asks = d.asks + excluded.asks, runs = d.runs + excluded.runs, "
    "held = d.held + excluded.held, refused = d.refused + excluded.refused"
)
# The key is used here and never comes out.
MATCH_SQL = (
    "SELECT EXISTS (SELECT 1 FROM juniper_taken_back_key k CROSS JOIN unnest(%s::text[]) AS q(digest) "
    "JOIN juniper_taken_back_mark m ON m.mark = sha256(k.key || decode(q.digest, 'hex'))) AS held"
)
DAYS_SQL = (
    f"SELECT day, coalesce(sum(asks) FILTER (WHERE caller <> '{HUB}'), 0) AS asks, coalesce(sum(held) FILTER (WHERE caller <> '{HUB}'), 0) AS held, "
    f"sum(refused) AS refused, coalesce(sum(asks) FILTER (WHERE caller = '{HUB}'), 0) AS hub_asks, "
    f"coalesce(sum(held) FILTER (WHERE caller = '{HUB}'), 0) AS hub_held FROM juniper_taken_back_ask_day "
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


# Texts that were held, by digest, so that the same one again (a retry, a ticket tried every few minutes) is not a new yes.
_held_before: "OrderedDict[str, None]" = OrderedDict()


def look(folded: Sequence[str], caller: str, address: str = "") -> bool:
    """Whether ``folded`` repeats what she took back. Counted and logged. Raises ``MeshEdgeUnavailable``: not checked is not clean."""
    spots = mark_spots(len(folded)) if enabled() else []
    if not spots:
        return False
    this = run_digest(folded)
    if this in _held_before:
        logger.info("taken_back_asked caller=%s from=%s runs=%d held=True again=True", caller, address, len(spots))
        return True
    started, full = time.monotonic(), None
    digests = [run_digest(folded[i:i + n]) for i, n in spots]
    try:
        with _reader(resolve_dsn(), readonly=False) as cur:
            cur.execute(ANY_MARK_SQL)
            there = cur.fetchone()
            if not there["marks"]:
                return False        # nothing to test a guess against, so nothing to count
            if not there["has_key"]:     # marks nothing can match any more
                raise MeshEdgeUnavailable("the marks of what she took back have no key")
            cur.execute("BEGIN")
            cur.execute(LOCK_SQL)
            cur.execute(SPENT_SQL)
            spent = cur.fetchone()
            full = spent["held"] >= HELD_A_DAY or caller != HUB and (spent["asks"] >= ASKS_A_DAY or spent["runs"] + len(spots) > RUNS_A_DAY)
            held = False
            if not full:
                cur.execute(MATCH_SQL, (digests,))
                held = cur.fetchone()["held"]
            cur.execute(COUNT_SQL, (caller, *((0, 0, 0, 1) if full else (1, len(spots), int(held), 0))))
            cur.execute("COMMIT")
    except MeshEdgeUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 -- no "from": the driver's text can hold the digests
        why = why_not(exc)
        logger.warning("taken_back_not_checked caller=%s err=%s why=%s", caller, type(exc).__name__, why)
        raise MeshEdgeUnavailable(f"what she took back could not be checked: {why}") from None
    if full:
        logger.error("taken_back_limit_reached caller=%s from=%s runs=%d asks_today=%d runs_today=%d held_today=%d", caller, address,
                     len(spots), spent["asks"], spent["runs"], spent["held"])
        raise LimitReached("too many texts were checked today, or too many were held. It opens again at midnight UTC")
    if held:
        _held_before[this] = None
        while len(_held_before) > 1000:
            _held_before.popitem(last=False)
    logger.info("taken_back_asked caller=%s from=%s runs=%d held=%s ms=%d", caller, address, len(spots), held, (time.monotonic() - started) * 1000)
    return held


HERE = TakenBack(held=lambda folded: look(folded, HUB))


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
        return {"held": look(folded, GOVERNOR, address)}
    except LimitReached as exc:
        raise HTTPException(status_code=429, detail={"why": str(exc)}) from None
    except MeshEdgeUnavailable as exc:
        raise HTTPException(status_code=503, detail={"why": str(exc)}) from None


async def asked_lately(pool: Any) -> List[Dict[str, Any]]:
    """The last 14 days with an ask, newest first: counts only."""
    return [{"day": r["day"].isoformat(), **{k: int(r[k]) for k in ("asks", "held", "refused", "hub_asks", "hub_held")}} for r in await pool.fetch(DAYS_SQL)]


def _word_sets(question: str) -> Tuple[int, List[str], List[str]]:
    """How many different words, all of them as one string, and all but one, for each one. Order and repeats are not kept."""
    words = sorted(set(WORD.findall((question or "").lower())))
    return len(words), [" ".join(words)] if words else [], [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]


def _tagged(tag: str, sets: Sequence[str]) -> List[str]:
    return [hashlib.sha256(f"question:{tag}:{s}".encode()).hexdigest() for s in sets]


def question_marks(question: str) -> List[str]:
    """What Forget keeps of a question: no word of it can be tested alone, only (almost) all of them together. So a question of one or two
    different words gets no mark."""
    count, whole, less_one = _word_sets(question)
    return sorted((_tagged("all", whole) if count >= 3 else []) + (_tagged("less_one", less_one) if count >= 7 else []))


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
