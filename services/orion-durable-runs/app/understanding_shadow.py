"""The running parts of Understanding Step 1a, and what may be read of it over HTTP (issue #5159). Nothing in Orion reads it yet.

``UNDERSTANDING_SHADOW_ENABLED=false`` builds none of this: no run starts, no version is graded, no alert is sent, and the routes
answer 503. The stored rows stay."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

from fastapi import APIRouter, HTTPException, Query

from app.expecting_health import expecting_report
from app.expecting_store import expectation_ids_of
from app.understanding_grade import UnderstandingGrader
from app.understanding_health import DAY, GRADES_SQL, UnderstandingHealth, grade_status
from app.understanding_poll import READ_NOTHING, READ_UP_TO_SQL, UnderstandingPoller
from app.understanding_replies import UnderstandingReplies
from app.understanding_store import _all, read_claims, read_events, read_picture
from orion.understanding.evidence import ALLOWED_KINDS, evidence_text
from orion.understanding.grader import text_hash
from orion.understanding.verify import standing_text

EXPECTING_DAYS = 14  # a guess runs up to 72 hours, so a day of them says nothing
CHECKS_OF_SQL = "SELECT * FROM understanding_grader_check WHERE version_id = %(id)s ORDER BY check_id"
GRADED_SQL = """
SELECT grade_summary, judge_model_id, recorded_at FROM understanding_version_grade
WHERE version_id = %(id)s AND grade_status = 'graded'
"""


async def latest(pool: Any, now: datetime) -> Optional[dict[str, Any]]:
    """The standing picture: the newest version's claims without those a later miss dropped."""
    async with pool.connection() as conn:
        version, claims = await read_picture(conn)
        if version is None:
            return None
        graded = {r["version_id"]: r for r in await _all(conn, GRADES_SQL, {"since": version["created_at"] - timedelta(seconds=1)})}
        [read] = await _all(conn, READ_UP_TO_SQL, {"read_nothing": list(READ_NOTHING)})
    version.pop("stored_at", None)  # for the chronicle only (Step 1b)
    guesses, unread = await _guesses_of(pool, version["version_id"])
    at = version["created_at"]
    return {**version, "expectation_ids": guesses, **({"expectations_unread": unread} if unread else {}), "claims": [c.model_dump(mode="json") for c in claims],
            "emptied": not claims,  # every claim of it was dropped since, so this is no picture any more
            "grade_status": grade_status(graded[version["version_id"]], now),
            "line": f"my picture as of {at.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC", "age_sec": round((now - at).total_seconds(), 1),
            "stale_24h": now - at > DAY, "last_looked_at": max(t for t in (read["version_at"], read["miss_at"]) if t)}


async def _guesses_of(pool: Any, version_id: str) -> tuple[list[str], Optional[str]]:
    """(the guesses made from this version, why they could not be read). On a connection of its own: the picture is shown without them."""
    try:
        async with pool.connection() as conn:
            return await expectation_ids_of(conn, version_id), None
    except Exception as exc:  # noqa: BLE001
        return [], f"{type(exc).__name__}: {exc}"[:200]


async def grades(pool: Any, version_id: str, now: datetime) -> Optional[dict[str, Any]]:
    """Every pair the judge saw of one version, in today's words. ``text_changed``: the judge read other words."""
    async with pool.connection() as conn:
        claims = await read_claims(conn, version_id)
        if not claims:
            return None
        graded = await _all(conn, GRADED_SQL, {"id": version_id})
        checks = await _all(conn, CHECKS_OF_SQL, {"id": version_id})
        wrong = {c["wrong_event_id"] for c in checks if c["wrong_event_id"]}
        events, bodies = await read_events(conn, sorted(wrong | {x.event_id for c in claims for x in c.citations}))
    words = standing_text(claims, events=events, bodies=bodies, as_of=now)
    said = (graded[0]["grade_summary"].get("claims") or {}) if graded else {}
    text_of = {c.claim_id: c.claim_text for c in claims}

    def pair(claim_id: str, verdict: Optional[str], tier: str, texts: list[str], judged: Optional[str], **more: Any) -> dict[str, Any]:
        return {"claim_id": claim_id, "claim_text": text_of.get(claim_id), "tier": tier, "verdict": verdict, "evidence": texts,
                "text_changed": judged is not None and text_hash(texts) != judged, **more}

    def today(event_id: Optional[str]) -> list[str]:
        row = events.get(str(event_id))
        if row is None or row["source_kind"] not in ALLOWED_KINDS:
            return []
        shown = evidence_text(row, bodies.get(str(event_id)))
        return [shown.text] if shown.readable else []

    real = [pair(c.claim_id, (said.get(c.claim_id) or {}).get("verdict"), "real",
                 [words[x.event_id] for x in c.citations if x.event_id in words], (said.get(c.claim_id) or {}).get("evidence_sha256"),
                 expects=c.expects, expect_by=c.expect_by, ends_when=c.ends_when)
            for c in claims]
    return {"version_id": version_id, "graded_at": graded[0]["recorded_at"] if graded else None,
            "judge_model_id": graded[0]["judge_model_id"] if graded else None, "real": real,
            "wrong": [pair(c["claim_id"], c["judge_verdict"], c["pair_tier"], today(c["wrong_event_id"]), c["evidence_sha256"],
                           wrong_event_id=c["wrong_event_id"], wrong_event_kind=c["wrong_event_kind"], same_kind=c["same_kind"],
                           hours_to_nearest_citation=c["hours_to_nearest_citation"], arc_adjacent=c["arc_adjacent"]) for c in checks]}


def hub_notifier(settings: Any) -> Callable[[str, str, str], Awaitable[bool]]:
    """Alerts go to Hub through orion-notify, in the app only: a shadow is never worth an email."""
    async def notify(title: str, text: str, key: str) -> bool:
        from orion.notify.client import NotifyClient
        from orion.schemas.notify import NotificationRequest

        url = (settings.hecate_session_notify_url or "").strip()
        if not url:
            return False
        client = NotifyClient(url, api_token=(settings.hecate_session_notify_api_token or "").strip() or None)
        sent = await asyncio.to_thread(client.send, NotificationRequest(
            source_service=settings.service_name, event_kind="understanding_shadow", severity="warning", title=title[:140],
            body_text=text[:1200], tags=["understanding"], channels_requested=["in_app"], dedupe_key=key[:120],
            dedupe_window_seconds=86400))
        return bool(getattr(sent, "ok", False))

    return notify


class UnderstandingShadow:
    def __init__(self, *, pool: Any, redis_getter: Callable[[], Any], submit: Callable[..., Awaitable[Any]],
                 judge: Callable[..., Awaitable[dict[str, Any]]], notify: Callable[[str, str, str], Awaitable[bool]],
                 expecting: bool = True, replies: Optional[UnderstandingReplies] = None) -> None:
        self.pool, self.expecting, self.replies = pool, expecting, replies
        self.poller = UnderstandingPoller(pool, redis_getter, submit, expecting=expecting)
        self.grader = UnderstandingGrader(pool, redis_getter, judge)
        self.health = UnderstandingHealth(pool, redis_getter, notify, errors=lambda: {
            "poller": self.poller.last_error, "grader": self.grader.last_error})
        self._tasks: list[asyncio.Task[None]] = []

    def start(self, stop: asyncio.Event) -> None:
        self._tasks = [asyncio.create_task(part.run_forever(stop), name=f"understanding-{name}") for name, part in (
            ("poller", self.poller), ("grader", self.grader), ("health", self.health),
            *([("replies", self.replies)] if self.replies is not None else []))]

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def loops(self) -> dict[str, Any]:
        """For the service's own /health: are the loops alive. The figures are at /understanding/health."""
        return {"running": sum(not t.done() for t in self._tasks), "poller": self.poller.health(), "grader": self.grader.health(),
                "health_error": self.health.last_error,
                **({"replies": self.replies.health()} if self.replies is not None else {})}


def build_understanding_router(shadow_of: Callable[[], Optional[UnderstandingShadow]]) -> APIRouter:
    router = APIRouter(prefix="/understanding")

    def on() -> UnderstandingShadow:
        shadow = shadow_of()
        if shadow is None:
            raise HTTPException(503, "Understanding is not running (UNDERSTANDING_SHADOW_ENABLED, durable runs admission)")
        return shadow

    @router.get("/latest")
    async def read_latest() -> dict[str, Any]:
        found = await latest(on().pool, datetime.now(timezone.utc))
        if found is None:
            raise HTTPException(404, "no version has been stored yet")
        return found

    @router.get("/replies")
    async def read_replies(days: int = Query(14, ge=1, le=60)) -> dict[str, Any]:
        """Whether Juniper wrote again after Orion's chat replies, against the chance the act ledger stated for it."""
        replies = on().replies
        if replies is None:
            raise HTTPException(503, "reply outcomes are not read (UNDERSTANDING_REPLY_OUTCOMES_ENABLED)")
        return await replies.report(days)

    @router.get("/health")
    async def read_health(days: int = Query(1, ge=1, le=60)) -> dict[str, Any]:
        shadow = on()
        return {**await shadow.health.report(days), "loops": shadow.loops(),
                "expecting": await expecting_report(shadow.pool, days=max(days, EXPECTING_DAYS), now=datetime.now(timezone.utc), on=shadow.expecting)}

    @router.get("/grades/{version_id}")
    async def read_grades(version_id: str) -> dict[str, Any]:
        found = await grades(on().pool, version_id, datetime.now(timezone.utc))
        if found is None:
            raise HTTPException(404, f"no version {version_id}")
        return found

    return router
