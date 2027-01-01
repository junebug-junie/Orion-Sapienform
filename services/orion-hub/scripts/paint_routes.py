"""Queue a picture Orion asked for during a turn, then tell Juniper when it ends.

``POST /api/paint`` accepts one prompt per turn, at most six accepted asks per
Denver day. It submits the existing ``reverie.visual`` run and only then records
the notice, so a refusal is not counted. ``GET /api/paint/last`` and
``GET /api/paint/file/{run_id}`` are how ``paint last`` copies the file into the
dig home. The loop sends the same words to chat and email.

Clock paintings are not in this table. Deploy durable-runs and thought before Hub:
the brief field is extra=forbid on the older services.
"""
from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Callable

from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from orion.regulation.chat_asker import chat_asker
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.resource_admission import ResourceRequirementV1
from orion.schemas.reverie_visual import VisualRunRequestV1
from orion.schemas.said import speaker_is_juniper_sql
from orion.schemas.reverie_visual_run import (
    REVERIE_VISUAL_HOLD_LANE,
    REVERIE_VISUAL_MAX_RETRY_WINDOW_SEC,
    REVERIE_VISUAL_WORKFLOW,
    ReverieVisualRunBriefV1,
    TurnPaintV1,
    PAINT_PROMPT_MAX_CHARS,
    reverie_visual_run_id,
)

from .docker_caller_guard import is_docker_network_caller
from .paint_notice import (
    LOCK_ID,
    MAX_ASKS_PER_DENVER_DAY,
    POLL_SEC,
    ask_decision,
    build_email,
    chat_body,
    clean_prompt,
    delivery_decision,
    dispatch_id_for,
    email_mark_action,
    notice_lines,
    observe_terminal,
    paint_notification_id,
)
from .settings import settings

logger = logging.getLogger("orion-hub.paint")

router = APIRouter(prefix="/api/paint", tags=["paint"])

_HUB_SOURCES = ("hub_orion", "hub_ws", "hub_http")


class PaintAsk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(..., min_length=1, max_length=200)
    prompt: str = Field(..., max_length=4000)


def build_paint_run(turn_id: str, prompt: str, issued_at: datetime) -> DurableRunRequestV1:
    """One ``reverie.visual`` run. No visual baseline, so it does not move the clock."""
    when = issued_at if issued_at.tzinfo else issued_at.replace(tzinfo=timezone.utc)
    dispatch_id = dispatch_id_for(turn_id)
    visual = VisualRunRequestV1(dispatch_id=dispatch_id, correlation_id=turn_id)
    return DurableRunRequestV1(
        run_id=reverie_visual_run_id(dispatch_id),
        workflow=REVERIE_VISUAL_WORKFLOW,
        correlation_id=turn_id,
        requested_at=when,
        brief=ReverieVisualRunBriefV1(
            visual_request=visual,
            turn_paint=TurnPaintV1(turn_correlation_id=turn_id, prompt=prompt),
        ),
        admission=ResourceRequirementV1(
            resource=f"service.route.{REVERIE_VISUAL_HOLD_LANE}",
            preferred_lane=REVERIE_VISUAL_HOLD_LANE,
            deadline_at=when + timedelta(seconds=REVERIE_VISUAL_MAX_RETRY_WINDOW_SEC),
        ),
    )


def post_run(base_url: str, request: DurableRunRequestV1, *, timeout_sec: float = 10.0) -> str | None:
    """None when durable-runs registered this run. Otherwise a reason. Never raises."""
    url = (base_url or "").strip().rstrip("/")
    if not url:
        return "no_durable_runs_url"
    body = request.model_dump_json(exclude_none=True).encode("utf-8")
    req = urllib.request.Request(
        url + "/runs", data=body, method="POST", headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:  # noqa: S310 -- internal service URL
            if resp.status not in (200, 202):
                return f"http_{resp.status}"
            data = json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return f"http_{exc.code}"
    except Exception as exc:  # noqa: BLE001
        return f"unreachable:{type(exc).__name__}"
    if (not isinstance(data, dict) or data.get("run_id") != request.run_id
            or data.get("workflow_kind") != request.workflow
            or data.get("requested_resource") != request.admission.resource):
        return "receipt_mismatch"
    return None


def fetch_run(base_url: str, run_id: str, *, timeout_sec: float = 10.0) -> dict[str, Any] | None:
    """The run's status, ``{"_missing": True}`` on 404, or None when the read failed."""
    url = (base_url or "").strip().rstrip("/")
    if not url:
        return None
    req = urllib.request.Request(url + "/runs/" + urllib.parse.quote(run_id), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:  # noqa: S310
            data = json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {"_missing": True}
        logger.warning("paint_run_unreadable run=%s http=%s", run_id, exc.code)
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("paint_run_unreadable run=%s err=%s", run_id, type(exc).__name__)
        return None
    return data if isinstance(data, dict) else None


def find_visual_file(storage_dir: str, sha: str):
    from pathlib import Path

    base = Path(storage_dir)
    for ext in ("png", "jpg", "jpeg", "webp", "gif"):
        path = base / f"{sha}.{ext}"
        if path.is_file():
            return path
    return None


class MemoryPaintStore:
    """The notice table in memory, for tests. The same decisions as Postgres."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.turns: dict[str, dict[str, Any]] = {}
        self.hub_session: str | None = None
        self._lock = asyncio.Lock()
        self._tx = False

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        async with self._lock:
            self._tx = True
            try:
                yield
            finally:
                self._tx = False

    async def get_by_turn(self, turn_id: str) -> dict[str, Any] | None:
        for row in self.rows.values():
            if row["turn_correlation_id"] == turn_id:
                return dict(row)
        return None

    async def count_day(self, now: datetime) -> int:
        from .paint_notice import denver_day

        day = denver_day(now)
        return sum(1 for row in self.rows.values() if denver_day(row["created_at"]) == day)

    async def insert(self, row: dict[str, Any]) -> dict[str, Any]:
        self.rows[row["run_id"]] = dict(row)
        return dict(row)

    async def pending(self) -> list[dict[str, Any]]:
        out = []
        for row in self.rows.values():
            if row.get("chat_sent_at") is None or (
                    row.get("email_attempted_at") is None and row.get("emailed_at") is None):
                out.append(dict(row))
        out.sort(key=lambda r: r["created_at"])
        return out

    async def save_terminal(self, run_id: str, observed: dict[str, Any]) -> None:
        row = self.rows.get(run_id)
        if row is None or row.get("run_ended_at") is not None:
            return
        row.update(observed)

    async def mark_chat_sent(self, run_id: str, when: datetime) -> bool:
        row = self.rows.get(run_id)
        if row is None or row.get("chat_sent_at") is not None:
            return False
        row["chat_sent_at"] = when
        return True

    async def mark_email_attempt(self, run_id: str, when: datetime) -> int | None:
        row = self.rows.get(run_id)
        if row is None or row.get("email_attempted_at") is not None:
            return None
        row["email_attempted_at"] = when
        row["email_sends"] = int(row.get("email_sends") or 0) + 1
        return row["email_sends"]

    async def clear_email_attempt(self, run_id: str) -> None:
        row = self.rows.get(run_id)
        if row is not None and row.get("emailed_at") is None:
            row["email_attempted_at"] = None

    async def mark_emailed(self, run_id: str, when: datetime) -> None:
        row = self.rows.get(run_id)
        if row is not None:
            row["emailed_at"] = when

    async def latest(self) -> dict[str, Any] | None:
        if not self.rows:
            return None
        return dict(max(self.rows.values(), key=lambda r: r["created_at"]))

    async def get(self, run_id: str) -> dict[str, Any] | None:
        row = self.rows.get(run_id)
        return dict(row) if row else None

    async def load_turn(self, turn_id: str) -> dict[str, Any]:
        return dict(self.turns.get(turn_id) or {
            "has_chat_row": False, "prompt": None, "response": None,
            "run_artifact_stored": False, "workflow": None, "session_id": None,
        })

    async def latest_hub_session(self) -> str | None:
        return self.hub_session


class PostgresPaintStore:
    def __init__(self, pool: Any) -> None:
        self.pool = pool
        self._conn: Any = None

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK_ID)
                self._conn = conn
                try:
                    yield
                finally:
                    self._conn = None

    def _conn_or_raise(self) -> Any:
        if self._conn is None:
            raise RuntimeError("paint store read outside its lock")
        return self._conn

    async def get_by_turn(self, turn_id: str) -> dict[str, Any] | None:
        row = await self._conn_or_raise().fetchrow(
            "SELECT * FROM orion_paint_notice WHERE turn_correlation_id=$1", turn_id,
        )
        return dict(row) if row else None

    async def count_day(self, now: datetime) -> int:
        return int(await self._conn_or_raise().fetchval(
            """
            SELECT count(*) FROM orion_paint_notice
             WHERE (created_at AT TIME ZONE 'America/Denver')::date
                 = ($1 AT TIME ZONE 'America/Denver')::date
            """,
            now,
        ))

    async def insert(self, row: dict[str, Any]) -> dict[str, Any]:
        await self._conn_or_raise().execute(
            """
            INSERT INTO orion_paint_notice
                (run_id, turn_correlation_id, clipped_prompt, notify_id, created_at)
            VALUES ($1, $2, $3, $4, $5)
            """,
            row["run_id"], row["turn_correlation_id"], row["clipped_prompt"],
            row["notify_id"], row["created_at"],
        )
        return row

    async def pending(self) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM orion_paint_notice
                 WHERE chat_sent_at IS NULL
                    OR (email_attempted_at IS NULL AND emailed_at IS NULL)
                 ORDER BY created_at
                 LIMIT 20
                """
            )
        return [dict(row) for row in rows]

    async def save_terminal(self, run_id: str, observed: dict[str, Any]) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE orion_paint_notice
                   SET file_sha256=$2, caption=$3, failure_reason=$4, run_ended_at=$5
                 WHERE run_id=$1 AND run_ended_at IS NULL
                """,
                run_id, observed.get("file_sha256"), observed.get("caption"),
                observed.get("failure_reason"), observed["run_ended_at"],
            )

    async def mark_chat_sent(self, run_id: str, when: datetime) -> bool:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE orion_paint_notice SET chat_sent_at=$2
                 WHERE run_id=$1 AND chat_sent_at IS NULL
                RETURNING run_id
                """,
                run_id, when,
            )
        return row is not None

    async def mark_email_attempt(self, run_id: str, when: datetime) -> int | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE orion_paint_notice
                   SET email_attempted_at=$2, email_sends = email_sends + 1
                 WHERE run_id=$1 AND email_attempted_at IS NULL
                RETURNING email_sends
                """,
                run_id, when,
            )
        return None if row is None else int(row["email_sends"])

    async def clear_email_attempt(self, run_id: str) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE orion_paint_notice SET email_attempted_at=NULL
                 WHERE run_id=$1 AND emailed_at IS NULL
                """,
                run_id,
            )

    async def mark_emailed(self, run_id: str, when: datetime) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE orion_paint_notice SET emailed_at=$2 WHERE run_id=$1 AND emailed_at IS NULL",
                run_id, when,
            )

    async def latest(self) -> dict[str, Any] | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM orion_paint_notice ORDER BY created_at DESC LIMIT 1"
            )
        return dict(row) if row else None

    async def get(self, run_id: str) -> dict[str, Any] | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM orion_paint_notice WHERE run_id=$1", run_id)
        return dict(row) if row else None

    async def load_turn(self, turn_id: str) -> dict[str, Any]:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT c.session_id, c.prompt, c.response, c.speaker, c.speaker_basis, c.door, c.found AS has_chat_row,
                       h.workflow, (h.run_artifact IS NOT NULL) AS run_artifact_stored
                  FROM (SELECT $1::text AS turn_id) t
                  LEFT JOIN LATERAL (
                        SELECT session_id, prompt, response, speaker, speaker_basis, door, true AS found
                          FROM chat_history_log
                         WHERE correlation_id = coalesce(
                                   (SELECT chat_correlation_id FROM harness_turn_trace WHERE correlation_id = t.turn_id),
                                   t.turn_id)
                         ORDER BY created_at DESC LIMIT 1
                  ) c ON true
                  LEFT JOIN LATERAL (
                        SELECT workflow, run_artifact
                          FROM harness_turn_trace
                         WHERE correlation_id = t.turn_id
                         ORDER BY created_at DESC LIMIT 1
                  ) h ON true
                """,
                turn_id,
            )
        if row is None:
            return {"has_chat_row": False, "prompt": None, "response": None,
                    "run_artifact_stored": False, "workflow": None, "session_id": None}
        return {
            "has_chat_row": bool(row["has_chat_row"]),
            "prompt": row["prompt"],
            "asker": chat_asker(row),
            "response": row["response"],
            "run_artifact_stored": bool(row["run_artifact_stored"]),
            "workflow": row["workflow"],
            "session_id": row["session_id"],
        }

    async def latest_hub_session(self) -> str | None:
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                f"""
                SELECT session_id FROM chat_history_log
                 WHERE source = ANY($1::text[]) AND {speaker_is_juniper_sql()}
                   AND session_id IS NOT NULL AND session_id <> ''
                 ORDER BY created_at DESC LIMIT 1
                """,
                list(_HUB_SOURCES),
            )


def _refused(reason: str, turn_id: str, prompt: str = "", **extra: Any) -> dict[str, Any]:
    body = {"status": "refused", "reason": reason, "turn_correlation_id": turn_id, "prompt": prompt,
            "limit": MAX_ASKS_PER_DENVER_DAY}
    body.update(extra)
    return body


def _queued(status: str, row: dict[str, Any], prompt: str) -> dict[str, Any]:
    return {
        "status": status,
        "reason": None,
        "run_id": row["run_id"],
        "turn_correlation_id": row["turn_correlation_id"],
        "prompt": row.get("clipped_prompt") or prompt,
        "limit": MAX_ASKS_PER_DENVER_DAY,
    }


async def accept_paint(
    store: Any,
    submit: Callable[[DurableRunRequestV1], Any],
    *,
    turn_id: str,
    prompt: str,
    now: datetime,
    lookup: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Check the cap, submit, then insert, all under the day lock.

    A second ask waits until this one commits, so it sees the row or a full
    day before it spends a diffusion run. A refused submit is not inserted.
    ``http_409`` with no row means durable-runs already has this run and the
    notice never committed. A timeout is the same when ``lookup`` finds that
    run. Insert the notice, and report it as already queued.
    """
    turn_id = (turn_id or "").strip()
    words = clean_prompt(prompt)
    if not turn_id:
        return _refused("no_turn", "")
    if not words:
        return _refused("empty_prompt", turn_id)
    if len(words) > PAINT_PROMPT_MAX_CHARS:
        # Said, not cut: a cut prompt paints half a sentence and Orion is not told.
        return _refused("prompt_too_long", turn_id, words, length=len(words), max_chars=PAINT_PROMPT_MAX_CHARS)
    async with store.transaction():
        existing = await store.get_by_turn(turn_id)
        count = await store.count_day(now)
        decision = ask_decision(existing, count)
        if decision == "already_queued":
            return _queued("already_queued", existing, words)
        if decision == "day_cap":
            return _refused("day_cap", turn_id, words, count=count)
        request = build_paint_run(turn_id, words, now)
        reason = await submit(request)
        if isinstance(reason, str) and reason.startswith("unreachable:") and lookup is not None:
            found = await lookup(request.run_id)
            if isinstance(found, dict) and not found.get("_missing"):
                reason = "http_409"
        if reason not in (None, "http_409"):
            logger.info("paint_not_accepted turn=%s run=%s reason=%s", turn_id, request.run_id, reason)
            return _refused("not_accepted", turn_id, words, detail=reason, run_id=request.run_id)
        # A 409 with no notice row means durable-runs already accepted this run
        # (a timed-out submit, or a crash before commit). Insert the notice now
        # so the picture still comes back. The day lock is still held.
        status = "already_queued" if reason == "http_409" else "queued"
        row = {
            "run_id": request.run_id,
            "turn_correlation_id": turn_id,
            "clipped_prompt": words,  # the column's old name; nothing is clipped now
            "notify_id": paint_notification_id(request.run_id),
            "created_at": now,
            "file_sha256": None,
            "caption": None,
            "failure_reason": None,
            "session_id": None,
            "chat_sent_at": None,
            "email_attempted_at": None,
            "emailed_at": None,
            "email_sends": 0,
            "run_ended_at": None,
        }
        await store.insert(row)
    return _queued(status, row, words)


def last_view(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {"status": "none"}
    if row.get("run_ended_at") is None and not row.get("failure_reason"):
        status = "waiting"
    elif (row.get("caption") or "").strip():
        status = "ready"
    else:
        status = "failed"
    return {
        "status": status,
        "run_id": row["run_id"],
        "turn_correlation_id": row["turn_correlation_id"],
        "prompt": row.get("clipped_prompt"),
        "caption": row.get("caption"),
        "failure_reason": row.get("failure_reason"),
        "file_sha256": row.get("file_sha256"),
    }


def _store_for(request: Request) -> PostgresPaintStore | None:
    pool = getattr(request.app.state, "memory_pg_pool", None)
    if pool is None:
        return None
    return PostgresPaintStore(pool)


@router.post("")
async def post_paint(body: PaintAsk, request: Request) -> dict[str, Any]:
    host = getattr(getattr(request, "client", None), "host", None)
    if not is_docker_network_caller(host):
        return _refused("not_accepted", body.turn_id, detail="caller")
    store = _store_for(request)
    if store is None:
        return _refused("not_accepted", body.turn_id, detail="no_pool")

    async def submit(run: DurableRunRequestV1) -> str | None:
        return await asyncio.to_thread(post_run, settings.HUB_CURIOSITY_DURABLE_RUNS_URL, run)

    async def lookup(run_id: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(fetch_run, settings.HUB_CURIOSITY_DURABLE_RUNS_URL, run_id)

    return await accept_paint(
        store, submit, turn_id=body.turn_id, prompt=body.prompt, now=datetime.now(timezone.utc),
        lookup=lookup,
    )


@router.get("/last")
async def paint_last(request: Request) -> dict[str, Any]:
    host = getattr(getattr(request, "client", None), "host", None)
    if not is_docker_network_caller(host):
        return {"status": "refused", "reason": "not_accepted"}
    store = _store_for(request)
    if store is None:
        return {"status": "none", "reason": "no_pool"}
    return last_view(await store.latest())


@router.get("/file/{run_id}")
async def paint_file(run_id: str, request: Request) -> Response:
    host = getattr(getattr(request, "client", None), "host", None)
    if not is_docker_network_caller(host):
        return Response(status_code=403)
    store = _store_for(request)
    row = await store.get(run_id) if store is not None else None
    sha = (row or {}).get("file_sha256")
    if row is None or not (row.get("caption") or "").strip() or not sha:
        return Response(status_code=404)
    path = find_visual_file(settings.REVERIE_VISUAL_STORAGE_DIR, sha)
    if path is None:
        return Response(status_code=404)
    return Response(content=path.read_bytes(), media_type="image/png")


class PaintNoticeLoop:
    """Poll asked pictures and send each notice once the turn's reply is stored."""

    def __init__(
        self,
        store: Any,
        *,
        fetch: Callable[[str], Any],
        notify: Any = None,
        deliver_chat: Callable[..., Any] | None = None,
        live_session: Callable[[], str | None] | None = None,
        load_file: Callable[[str], Any] | None = None,
        attach: Callable[[bytes], str | None] | None = None,
        transcode: Callable[[bytes], bytes | None] | None = None,
        clock: Callable[[], datetime] | None = None,
        poll_sec: float = POLL_SEC,
        source_service: str = "orion-hub",
    ) -> None:
        self.store = store
        self.fetch = fetch
        self.notify = notify
        self.deliver_chat = deliver_chat
        self.live_session = live_session
        self.load_file = load_file
        self.attach = attach
        self.transcode = transcode
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.poll_sec = poll_sec
        self.source_service = source_service
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run())
        logger.info("paint_notice_loop started poll=%ss", self.poll_sec)

    async def stop(self) -> None:
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _run(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.exception("paint_notice_tick_failed")
            await asyncio.sleep(self.poll_sec)

    async def tick(self) -> None:
        for row in await self.store.pending():
            try:
                await self._one(row)
            except Exception:  # noqa: BLE001
                logger.exception("paint_notice_row_failed run=%s", row.get("run_id"))

    async def _one(self, row: dict[str, Any]) -> None:
        run_id = row["run_id"]
        if row.get("run_ended_at") is None and not row.get("failure_reason"):
            payload = await self.fetch(run_id)
            if not isinstance(payload, dict):
                return
            observed = observe_terminal(payload, self.clock())
            if observed is None:
                if payload.get("_missing"):
                    logger.warning("paint_run_missing run=%s", run_id)
                return
            await self.store.save_terminal(run_id, observed)
            row = {**row, **observed}
        ended = row.get("run_ended_at")
        if ended is None:
            return
        quote = await self.store.load_turn(row["turn_correlation_id"])
        decision = delivery_decision(quote, now=self.clock(), run_ended_at=ended)
        if decision == "wait":
            return
        raw = self._file(row)
        lines = notice_lines(
            turn_id=row["turn_correlation_id"],
            prompt=row.get("clipped_prompt") or "",
            quote=quote,
            decision=decision,
            caption=row.get("caption"),
            failure_reason=row.get("failure_reason"),
            file_found=raw is not None,
            asked_at=row["created_at"],
        )
        text = "\n\n".join(lines)
        if row.get("chat_sent_at") is None and self.deliver_chat is not None:
            await self._chat(row, quote, text, raw)
        if row.get("emailed_at") is None and row.get("email_attempted_at") is None and self.notify is not None:
            await self._email(row, text, raw)

    def _file(self, row: dict[str, Any]) -> bytes | None:
        if not (row.get("caption") or "").strip() or not row.get("file_sha256") or self.load_file is None:
            return None
        loaded = self.load_file(row["file_sha256"])
        return loaded[1] if loaded else None

    async def _chat(self, row: dict[str, Any], quote: dict[str, Any], text: str, raw: bytes | None) -> None:
        session_id = quote.get("session_id") or row.get("session_id")
        if not session_id and self.live_session is not None:
            session_id = self.live_session()
        if not session_id:
            session_id = await self.store.latest_hub_session()
        if not session_id:
            return
        sha = None
        if raw and self.attach is not None:
            try:
                sha = self.attach(raw)
            except Exception as exc:  # noqa: BLE001
                logger.warning("paint_attach_failed run=%s err=%s", row["run_id"], type(exc).__name__)
                sha = None
            if not sha:
                text = text + "\n\nthe picture did not arrive in this chat"
        body = chat_body(text, sha, row.get("caption"))
        correlation_id = str(row.get("notify_id") or paint_notification_id(row["run_id"]))
        ok = await self.deliver_chat(
            text=body, session_id=session_id, correlation_id=correlation_id,
            client_meta={
                "source": "orion_paint",
                "turn_correlation_id": row["turn_correlation_id"],
                "run_id": row["run_id"],
            },
        )
        if ok:
            await self.store.mark_chat_sent(row["run_id"], self.clock())

    async def _email(self, row: dict[str, Any], text: str, raw: bytes | None) -> None:
        jpeg = None
        if raw and self.transcode is not None:
            try:
                jpeg = self.transcode(raw)
            except Exception as exc:  # noqa: BLE001
                logger.warning("paint_transcode_failed run=%s err=%s", row["run_id"], type(exc).__name__)
                jpeg = None
            if not jpeg:
                text = text + "\n\nthe picture did not arrive by email"
        note = build_email(
            run_id=row["run_id"], turn_id=row["turn_correlation_id"], text=text, jpeg=jpeg,
            caption=row.get("caption"),
            source_service=self.source_service,
        )
        sends = await self.store.mark_email_attempt(row["run_id"], self.clock())
        if sends is None:
            return
        try:
            accepted = await asyncio.to_thread(self.notify.send, note)
        except Exception as exc:  # noqa: BLE001
            logger.warning("paint_email_outcome_unknown run=%s err=%s", row["run_id"], type(exc).__name__)
            return
        status = getattr(accepted, "email_status", None)
        detail = getattr(accepted, "detail", None)
        action = email_mark_action(status, detail, sends=sends)
        if action == "stamp":
            await self.store.mark_emailed(row["run_id"], self.clock())
        elif action == "clear":
            await self.store.clear_email_attempt(row["run_id"])
            logger.warning("paint_email_not_sent run=%s email_status=%s detail=%s", row["run_id"], status, detail)


def _live_session() -> str | None:
    from scripts import main as hub_main

    outreach = getattr(hub_main, "endogenous_outreach", None)
    if outreach is None:
        return None
    for entry in reversed(list(getattr(outreach, "_connections", {}).values())):
        sid = str(entry.get("session_id") or "")
        if sid and not sid.startswith("retro-guest-"):
            return sid
    return None


async def deliver_paint_chat(*, text: str, session_id: str, correlation_id: str, client_meta: dict) -> bool:
    """Publish the notice as Orion and push ``orion_paint``. False when the bus is down.

    The history correlation id is the notice id, not the turn id, so sql-writer does
    not upsert over the turn's prompt and reply. ``unsolicited`` stays unset.
    """
    from uuid import uuid4

    from scripts import main as hub_main
    from scripts.chat_history import build_chat_history_envelope, publish_chat_history

    bus = getattr(hub_main, "bus", None)
    if bus is None or not getattr(bus, "enabled", False):
        return False
    message_id = str(uuid4())
    env = build_chat_history_envelope(
        content=text, role="assistant", session_id=session_id, correlation_id=correlation_id,
        speaker="Orion", tags=["orion_paint"], message_id=message_id,
        client_meta=dict(client_meta),
    )
    await publish_chat_history(bus, [env])
    _push_paint(hub_main, text=text, session_id=session_id, correlation_id=correlation_id, message_id=message_id)
    return True


def _push_paint(hub_main: Any, *, text: str, session_id: str, correlation_id: str, message_id: str) -> None:
    outreach = getattr(hub_main, "endogenous_outreach", None)
    if outreach is None:
        return
    payload = {
        "kind": "orion_paint",
        "llm_response": text,
        "mode": "orion",
        "correlation_id": correlation_id,
        "message_id": message_id,
        "session_id": session_id,
    }
    for connection_id, entry in list(getattr(outreach, "_connections", {}).items()):
        if str(entry.get("session_id") or "") != session_id:
            continue
        queue = entry.get("queue")
        if queue is None:
            continue
        try:
            queue.put_nowait(dict(payload))
        except asyncio.QueueFull:
            logger.warning("paint_push_queue_full connection=%s", connection_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("paint_push_failed connection=%s err=%s", connection_id, type(exc).__name__)


def _load_file(sha: str):
    path = find_visual_file(settings.REVERIE_VISUAL_STORAGE_DIR, sha)
    if path is None:
        return None
    try:
        return path, path.read_bytes()
    except OSError:
        return None


def _attach(data: bytes) -> str | None:
    from .chat_attachments import store_bytes

    return store_bytes(data, filename="painted.png").sha256


def _transcode(data: bytes) -> bytes | None:
    from .orion_day_email import transcode_jpeg

    return transcode_jpeg(data, max_px=1024, max_bytes=450_000)


def make_paint_notice_loop(pool: Any, notify: Any) -> PaintNoticeLoop:
    store = PostgresPaintStore(pool)

    async def fetch(run_id: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(fetch_run, settings.HUB_CURIOSITY_DURABLE_RUNS_URL, run_id)

    return PaintNoticeLoop(
        store, fetch=fetch, notify=notify, deliver_chat=deliver_paint_chat,
        live_session=_live_session, load_file=_load_file, attach=_attach, transcode=_transcode,
        source_service=getattr(settings, "SERVICE_NAME", "orion-hub"),
    )
