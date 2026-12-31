"""Who may read Orion's standing picture, and what each reader gets (Understanding Steps 1b and 2, issue #5159).

* Prime, at each thought (Step 1b, ``UNDERSTANDING_REACHES_PRIME_ENABLED``): ``POST /understanding/prime-read``. On a share of
  thoughts the picture is held back. The arm is drawn at random here and stored in ``prime_picture_arm``, which Orion's read login
  cannot see. So no log line and no error in this file may name an arm. A thought whose arm could not be stored gets no
  picture: it would be in neither group.
* Intent, in the chat turn (Step 2; the switch is orion-thought's): ``GET /understanding/picture``.
* The events a version cites go to ``experience_use`` (Step 1b).

NO READER GETS IT WHILE AN ATTENTION WINNER TEST IS OPEN (none is since 2026-12-24), whatever the switches say: the picture would change what Prime reads, and
through the hand-back a changed reply does too. This image is the one that carries config/attention_win_test.json, so the rule is
kept here and not in each reader."""
from __future__ import annotations

import json
import logging
import random
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from fastapi import APIRouter, HTTPException

from app.expecting_store import ANSWERS_SQL, RESULTS_SQL, read_roots
from app.understanding_shadow import GRADED_SQL, latest
from app.understanding_store import _all
from orion.expecting.view import picture_lines
from orion.schemas.understanding import (
    IntentHeadStartV1, PrimePictureAskV1, PrimePictureReadV1, UnderstandingClaimV1, UnderstandingPictureReadV1, UnderstandingVersionV1,
)
from orion.understanding.picture import BREAKER_RECORDS, PictureAbsent, picture_text, refused_share, shown_claims

logger = logging.getLogger("orion-durable-runs.understanding.picture")

ORGAN = "understanding"
MIGRATION = "services/orion-sql-db/manual_migration_understanding_reaches_prime_v1.sql"

# The newest runs that read something, for the breaker. new_claims: written or changed, so a rewrite that passed counts like one that was refused.
REFUSED_SQL = """
SELECT v.refused_claims_by_reason, v.refused_carried_by_reason, v.created_at,
       (SELECT count(*) FROM understanding_claim c LEFT JOIN understanding_claim p ON p.claim_id = c.carried_from_claim_id
        WHERE c.version_id = v.version_id AND c.claim_text IS DISTINCT FROM p.claim_text) AS new_claims
FROM understanding_version v
UNION ALL
SELECT refused_claims_by_reason, refused_carried_by_reason, created_at, 0 FROM understanding_miss
WHERE outcome IN ('nothing_changed', 'no_valid_claims')
ORDER BY created_at DESC LIMIT %(n)s
"""
# The guesses with no result yet. Only counted (orion/expecting/view.py tally).
OPEN_GUESSES_SQL = """
SELECT e.expectation_id, e.root_claim_ids FROM mind_expectation e
WHERE e.with_picture AND e.root_claim_ids && %(roots)s::text[]
  AND NOT EXISTS (SELECT 1 FROM mind_expectation_result r WHERE r.expectation_id = e.expectation_id)
"""
# One answer per thought. Prime's thought ids are in the block that chat turns read, and a turn's tools can reach this service: a second
# answer would tell which group the thought was in. Prime asks once per id, and every try of a thought has a new id.
DRAW_SQL = """
INSERT INTO prime_picture_arm (thought_id, drawn_at, version_id, arm, picture_age_sec, concern_ids)
VALUES (%(thought_id)s, %(at)s, %(version_id)s, %(arm)s, %(age)s, %(concern_ids)s)
ON CONFLICT (thought_id) DO NOTHING RETURNING arm
"""
INTENT_SQL = """
INSERT INTO intent_head_start (correlation_id, at, outcome, reason, version_id, picture_age_sec, gather_ms, mind_ms)
VALUES (%(correlation_id)s, %(at)s, %(outcome)s, %(reason)s, %(version_id)s, %(picture_age_sec)s, %(gather_ms)s, %(mind_ms)s)
ON CONFLICT (correlation_id) DO NOTHING
"""


def attention_test_open() -> bool:
    """A file that cannot be read counts as open: the picture waits, the test is not spoiled."""
    from orion.prime.reads import TEST_FILE

    try:
        return bool(json.loads(TEST_FILE.read_text())["open"])
    except Exception:  # noqa: BLE001
        logger.warning("attention_test_file_unread path=%s: the standing picture is not shown", TEST_FILE)
        return True


def reaches_prime(settings: Any) -> bool:
    """Step 1b is on and may act: its switch, and no attention test. Read once at boot, for the chronicle and the runs."""
    return bool(getattr(settings, "understanding_reaches_prime_enabled", False)) and not attention_test_open()


class PictureDesk:
    def __init__(self, pool: Any, settings: Any, *, test_open: Callable[[], bool] = attention_test_open,
                 draw: Callable[[], float] = random.SystemRandom().random,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.test_open, self.draw, self.now = pool, test_open, draw, now
        self.to_prime = bool(getattr(settings, "understanding_reaches_prime_enabled", False))
        self.expecting = bool(getattr(settings, "understanding_expecting_enabled", True))
        self.holdback = float(getattr(settings, "understanding_prime_holdback_fraction", 0.3))
        self.refused_max = float(getattr(settings, "understanding_refused_share_max", 0.5))

    async def picture(self) -> UnderstandingPictureReadV1:
        """The newest picture, however old, or the reason there is none. Never raises."""
        return (await self._read())[0]

    async def _read(self) -> tuple[UnderstandingPictureReadV1, list[str]]:
        """The picture, and the concerns its text is about."""
        def none(reason: PictureAbsent) -> tuple[UnderstandingPictureReadV1, list[str]]:
            return UnderstandingPictureReadV1(usable=False, reason=reason), []

        if self.test_open():
            return none("attention_test_open")
        now = self.now()
        try:
            found = await latest(self.pool, now)
            if found is None:
                return none("no_version")
            if found["emptied"]:
                return none("emptied")
            async with self.pool.connection() as conn:
                share = refused_share(await _all(conn, REFUSED_SQL, {"n": BREAKER_RECORDS}))
                graded = await _all(conn, GRADED_SQL, {"id": found["version_id"]}) if found["grade_status"] == "graded" else []
            if share is not None and share > self.refused_max:
                logger.warning("understanding_picture_stopped refused_share=%.2f max=%.2f", share, self.refused_max)
                return none("refused_share_high")
            notes = await self._notes(shown_claims(found["claims"]), now)
            said = (graded[0]["grade_summary"].get("claims") or {}) if graded else {}
            return UnderstandingPictureReadV1(
                usable=True, version_id=found["version_id"], age_sec=max(0.0, found["age_sec"]),
                text=picture_text(created_at=found["created_at"], claims=found["claims"], grade_status=found["grade_status"],
                                  verdicts={k: str(v.get("verdict")) for k, v in said.items()}, now=now, notes=notes),
            ), sorted({c["concern_id"] for c in shown_claims(found["claims"]) if c.get("concern_id")})
        except Exception as exc:  # noqa: BLE001 -- a reader goes on without it, and hears that it could not be read
            logger.warning("understanding_picture_unread err=%s: %s", type(exc).__name__, str(exc)[:200])
            return none("read_failed")

    async def _notes(self, claims: Sequence[Mapping[str, Any]], now: datetime) -> dict[str, str]:
        """What each claim expects, and how the guesses made from it went (orion/expecting/view.py). Nothing while Expecting is off. On
        a connection of its own: a record that cannot be read costs its words, never the picture."""
        if not self.expecting:
            return {}
        try:
            async with self.pool.connection() as conn:
                roots = await read_roots(conn, [UnderstandingClaimV1.model_validate(c) for c in claims])
                params = {"roots": sorted(set(roots.values()))}
                results, answers = await _all(conn, RESULTS_SQL, params), await _all(conn, ANSWERS_SQL, params)
                still_open = await _all(conn, OPEN_GUESSES_SQL, params)
            # No event id: a reader may cite only what its own reads list, and this text is not one of them.
            lines = picture_lines(claims, [*({**r, "event_id": None} for r in results), *still_open], now=now, roots=roots, answers=answers)
            return {line.claim_id: line.notes for line in lines}
        except Exception as exc:  # noqa: BLE001
            logger.warning("understanding_picture_without_record err=%s: %s", type(exc).__name__, str(exc)[:200])
            return {}

    async def for_prime(self, thought_id: str) -> PrimePictureReadV1:
        if not self.to_prime:
            return PrimePictureReadV1(offered=False, reason="switch_off")
        got, concern_ids = await self._read()
        if not got.usable:
            return PrimePictureReadV1(offered=False, reason=got.reason)
        try:
            async with self.pool.connection() as conn:
                drawn = await _all(conn, DRAW_SQL, {
                    "thought_id": thought_id, "at": self.now(), "version_id": got.version_id, "age": got.age_sec, "concern_ids": concern_ids,
                    "arm": "held_back" if self.draw() < self.holdback else "shown"})
        except Exception as exc:  # noqa: BLE001 -- the error's type only: its text can hold the row, and so the arm
            logger.warning("prime_picture_not_offered err=%s: is %s applied, and its rights", type(exc).__name__, MIGRATION)
            return PrimePictureReadV1(offered=False, reason="group_not_stored")
        if not drawn:
            return PrimePictureReadV1(offered=False, reason="already_asked")
        return PrimePictureReadV1(offered=True, text=got.text if drawn[0]["arm"] == "shown" else None)

    async def store_intent(self, rec: IntentHeadStartV1) -> bool:
        async with self.pool.connection() as conn:
            return (await conn.execute(INTENT_SQL, rec.model_dump())).rowcount == 1


async def record_version_use(store: Any, run_id: str, shown_event_ids: Iterable[str], record: Any,
                             *, now: datetime) -> Optional[int]:
    """The events a new version cites, as this organ's uses (design rule 5): one closed shown row per run, which never moves a
    cursor, and at most three cites on it, as for every organ. New claims come first. A claim it only kept can cite an
    event from before this run, which was not shown now and is not counted again. Returns how many uses were stored, or None when
    there was no version, or the write failed: the version is stored by then and stays."""
    if not isinstance(record, UnderstandingVersionV1):
        return None
    from orion.temporal_self.now import record_use

    shown = list(dict.fromkeys(shown_event_ids))
    ordered = sorted(record.claims, key=lambda c: c.carried_from_claim_id is not None)
    cites = [e for e in dict.fromkeys(x.event_id for c in ordered for x in c.citations) if e in set(shown)]
    shown_id = f"understanding:{run_id}"

    def decide(row: Mapping[str, Any], already: list[str]) -> Any:
        return record_use(shown_id=shown_id, reader_organ=ORGAN, shown_event_ids=row["event_ids"], cites=cites,
                          citing_ref=record.version_id, cited_at=now, already_used=already)

    try:
        got = await store.record_arc_use(shown_id=shown_id, reader_organ=ORGAN, reader_run_ref=run_id, event_ids=shown,
                                         shown_at=now, decide=decide)
        return len(got.uses)
    except Exception as exc:  # noqa: BLE001
        logger.warning("understanding_use_unstored run=%s err=%s: %s", run_id, type(exc).__name__, str(exc)[:200])
        return None


def build_picture_router(desk_of: Callable[[], Optional[PictureDesk]]) -> APIRouter:
    router = APIRouter(prefix="/understanding")

    def on() -> PictureDesk:
        desk = desk_of()
        if desk is None:
            raise HTTPException(503, "Understanding is not running (UNDERSTANDING_SHADOW_ENABLED, durable runs admission)")
        return desk

    @router.get("/picture")
    async def read_picture_text() -> dict[str, Any]:
        return (await on().picture()).model_dump(mode="json")

    @router.post("/prime-read")
    async def prime_read(body: PrimePictureAskV1) -> dict[str, Any]:
        return (await on().for_prime(body.thought_id)).model_dump(mode="json")

    @router.post("/intent-start")
    async def intent_start(body: IntentHeadStartV1) -> dict[str, bool]:
        from psycopg.errors import InsufficientPrivilege, UndefinedTable

        try:
            return {"stored": await on().store_intent(body)}
        except (UndefinedTable, InsufficientPrivilege) as exc:
            raise HTTPException(503, f"apply {MIGRATION}, then the rights of orion_durable_runs") from exc

    return router
