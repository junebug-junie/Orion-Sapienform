"""Expecting inside ``mind.understanding`` (mind design step 3): the guesses a new picture makes, and the claims that come back.

Design: docs/superpowers/specs/2026-12-24-expecting-loop-design.md (PR #5885). THE REPLAY SAID NO: on 147 past moments, guesses made with
the picture did not beat the usual rate. Both switches are off by default.

* UNDERSTANDING_EXPECTING_ENABLED: after a run stored a picture, the same model is asked twice what is more or less likely than usual: with
  the claims, and without them. orion-prediction builds the menu, turns the words into chances, stores and settles them
  (services/orion-prediction/app/mind_expectations.py). Nothing here changes the picture.
* UNDERSTANDING_MISS_ANSWERS_ENABLED: a claim whose guesses went wrong is shown to the next run, which must answer (orion/expecting/returns.py).

Both guess calls run under the hold the run already has. They wait for no seat of their own, so no row about a wait is written, and the next
picture is not delayed. Any failure ends the run as completed, with the reason in its last event."""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from app.understanding_store import _all, prime_view, PRIME_STATE_KEY, read_claims, read_picture
from orion.expecting.guess import guess_prompt, read_guesses
from orion.expecting.returns import big_miss, returned_claims
from orion.schemas.expecting import (
    ExpectationClaimRefV1, ExpectationMenuRequestV1, ExpectationMenuV1, ExpectationPairV1, ExpectationPlacedV1, ExpectationPlaceRequestV1,
    ReturnedClaimV1,
)
from orion.schemas.understanding import UnderstandingClaimV1

logger = logging.getLogger("orion-durable-runs.understanding.expect")

GUESS_TIMEOUT_SEC = 240.0  # for both calls together
HTTP_TIMEOUT_SEC = 20.0

# A claim's record belongs to its exact words: the first claim that had them. Dropping a claim and writing it again starts no new record.
ROOTS_SQL = """
SELECT DISTINCT ON (claim_text) claim_text, claim_id FROM understanding_claim WHERE claim_text = ANY(%(texts)s)
ORDER BY claim_text, created_at, claim_id
"""
SETTLED_SQL = """
SELECT e.expectation_id, e.item_text, e.usual, e.usual_n, e.stated_p, e.claims, r.result, r.weight, r.seen_ref, r.settled_at
FROM mind_expectation e JOIN mind_expectation_result r USING (expectation_id)
WHERE e.picture_shown AND r.result <> 'unknown'
  AND EXISTS (SELECT 1 FROM jsonb_array_elements(e.claims) c WHERE c->>'root_claim_id' = ANY(%(roots)s))
"""
ANSWERS_SQL = "SELECT root_claim_id, closed, created_at FROM understanding_miss_answer WHERE root_claim_id = ANY(%(roots)s)"
OF_VERSION_SQL = "SELECT expectation_id FROM mind_expectation WHERE version_id = %(id)s AND picture_shown ORDER BY expectation_id"


async def read_roots(conn: Any, claims: Sequence[UnderstandingClaimV1]) -> dict[str, str]:
    first = {r["claim_text"]: r["claim_id"] for r in await _all(conn, ROOTS_SQL, {"texts": [c.claim_text for c in claims]})}
    return {c.claim_id: first.get(c.claim_text, c.claim_id) for c in claims}


async def read_due(conn: Any, claims: Sequence[UnderstandingClaimV1]) -> tuple[list[ReturnedClaimV1], list[dict[str, Any]]]:
    """(the claims that come back now, the settled guesses they rest on)."""
    if not claims:
        return [], []
    roots = await read_roots(conn, claims)
    params = {"roots": sorted(set(roots.values()))}
    settled = await _all(conn, SETTLED_SQL, params)
    due = returned_claims(claims, roots, settled, await _all(conn, ANSWERS_SQL, params)) if settled else []
    shown = {i for d in due for i in d.expectation_ids}
    return due, [r for r in settled if r["expectation_id"] in shown]


class PredictionClient:
    """orion-prediction's menu and its placed guesses, over the URL the needs reader already uses."""

    def __init__(self, url: str) -> None:
        self.url = (url or "").strip().rstrip("/")

    async def _post(self, path: str, body: dict[str, Any]) -> Any:
        import httpx

        if not self.url:
            raise RuntimeError("ORION_PHYSIOLOGY_PREDICTION_URL is empty")
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SEC) as client:
            response = await client.post(f"{self.url}{path}", json=body)
        if response.status_code >= 400:
            raise RuntimeError(f"orion-prediction {path} answered {response.status_code}: {response.text[:200]}")
        return response.json()

    async def menu(self, request: ExpectationMenuRequestV1) -> ExpectationMenuV1:
        return ExpectationMenuV1.model_validate(await self._post("/mind-expectations/menu", request.model_dump(mode="json")))

    async def place(self, request: ExpectationPlaceRequestV1) -> ExpectationPlacedV1:
        return ExpectationPlacedV1.model_validate(await self._post("/mind-expectations/place", request.model_dump(mode="json")))


class UnderstandingExpect:
    def __init__(self, pool: Callable[[], Any], redis_get: Callable[[str], Awaitable[Any]], client: Any, *,
                 guesses_on: bool, answers_on: bool, now: Callable[[], datetime]) -> None:
        self.pool, self.redis_get, self.client, self.now = pool, redis_get, client, now
        self.guesses_on = guesses_on
        self.answers_on = guesses_on and answers_on  # no guess, no miss to answer
        self.last: dict[str, Any] = {}
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------------------------------------ guessing
    async def guess(self, run_id: str, version_id: str, ask: Callable[[str], Awaitable[Mapping[str, str]]]) -> dict[str, Any]:
        """Two calls, and at most three placed guesses. Raises when any part of it fails: half a comparison is stored nowhere."""
        async with self.pool().connection() as conn:
            claims = await read_claims(conn, version_id)
            roots = await read_roots(conn, claims)
        concerns, _, _ = prime_view(await self.redis_get(PRIME_STATE_KEY))
        menu = await self.client.menu(ExpectationMenuRequestV1(
            run_id=run_id, picture_words=" ".join(c.claim_text for c in claims),
            concerns={f"prime_concern:{c.concern_id}": c.text for c in concerns}))
        if menu.already_placed or not menu.items:
            return {"placed": menu.already_placed, "why": "already placed" if menu.already_placed else "nothing to guess about"}
        refs = [ExpectationClaimRefV1(claim_id=c.claim_id, root_claim_id=roots[c.claim_id]) for c in claims]
        with_reply = await ask(guess_prompt(menu.items, menu.at, menu.last_message_at, [c.claim_text for c in claims]))
        without_reply = await ask(guess_prompt(menu.items, menu.at, menu.last_message_at, None))
        if with_reply["model"] != without_reply["model"]:
            raise RuntimeError("two models answered: the comparison means nothing")
        with_picture, unread = read_guesses(with_reply["text"], len(menu.items), refs)
        without_picture, unread_too = read_guesses(without_reply["text"], len(menu.items))
        placed = await self.client.place(ExpectationPlaceRequestV1(
            run_id=run_id, version_id=version_id, model_id=with_reply["model"],
            pairs=[ExpectationPairV1(item=i, with_picture=a, without_picture=b)
                   for i, a, b in zip(menu.items, with_picture, without_picture)]))
        return {"placed": len(placed.expectation_ids), "asked_about": len(menu.items), "skipped": placed.skipped,
                "as_usual": sum(g.word == "none" for g in with_picture), "unread": unread + unread_too}

    def note(self, run_id: str, result: Mapping[str, Any]) -> None:
        self.last = {"run_id": run_id, "at": self.now().isoformat(), **result}
        logger.info("understanding_expecting run=%s %s", run_id, dict(result))

    # ------------------------------------------------------------------------------------------ what comes back
    async def due(self, claims: Sequence[UnderstandingClaimV1]) -> list[ReturnedClaimV1]:
        """Read on a connection of its own. When it can not be read the picture goes on without it, and /understanding/health says why."""
        if not self.answers_on:
            return []
        try:
            async with self.pool().connection() as conn:
                due, _ = await read_due(conn, claims)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"misses unread: {type(exc).__name__}: {exc}"[:300]
            logger.warning("understanding_misses_unread err=%s", self.last_error)
            return []
        self.last_error = None
        return due

    async def big_miss(self) -> Optional[tuple[str, datetime]]:
        """(guess id, when it was settled) of the newest big miss of a claim that is due and still stands: it may start a run."""
        if not self.answers_on:
            return None
        try:
            async with self.pool().connection() as conn:
                _, claims = await read_picture(conn)
                due, settled = await read_due(conn, claims)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"misses unread: {type(exc).__name__}: {exc}"[:300]
            logger.warning("understanding_misses_unread err=%s", self.last_error)
            return None
        self.last_error = None
        big = sorted((r["settled_at"], r["expectation_id"]) for r in settled if big_miss(r)) if due else []
        return (big[-1][1], big[-1][0]) if big else None

    async def ids_of(self, version_id: str) -> list[str]:
        async with self.pool().connection() as conn:
            return [r["expectation_id"] for r in await _all(conn, OF_VERSION_SQL, {"id": version_id})]

    def health(self) -> dict[str, Any]:
        return {"guesses": self.guesses_on, "miss_answers": self.answers_on, "last": self.last, "last_error": self.last_error}
