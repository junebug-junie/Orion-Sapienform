"""Prime's work agenda for Juniper: what the explorers and sentinels found, and her answers (issue #5158, task D8).

- ``GET /api/prime-agenda/state``: orion-mind's ``GET /agenda`` in plain words (orion/prime/agenda_view.py). An agenda that could not be read is
  an error with the reason, never an empty one. One that is switched off says so.
- ``POST /api/prime-agenda/{about}/answer``: forwarded to orion-mind's ``POST /agenda/{about}/answer``. orion-mind alone decides and writes; when its
  rules refuse the answer, the page shows the reason (409).

The caller rule is the one of Prime's OFF switch: only the tailnet and this host, and a POST only from a Hub page. orion-mind trusts Hub to have
asked, because it sees every Hub request as coming from the host.
"""

from __future__ import annotations

import asyncio
import logging
import urllib.parse
from typing import Any, Optional

import httpx
from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from app.settings import settings
from orion.prime import agenda_view
from orion.schemas.agenda import REASON_CAP, TARGETS_MAX, THINGS_MAX, AnswerAction, Id, PrimeAgendaV1, Ref
from orion.schemas.exploration import Domain
from scripts.prime_presence_routes import _client
from scripts.rest_mode_routes import CSRF_HEADER_VALUE

logger = logging.getLogger("orion-hub.prime_agenda")

router = APIRouter(prefix="/api/prime-agenda", tags=["prime-agenda"])

READ_TIMEOUT_SEC = 8.0
ANSWER_TIMEOUT_SEC = 20.0       # an accept is also told to orion-prediction before orion-mind replies
WORDS_TIMEOUT_MS = 2000
OFF = "the agenda is off"       # how orion-mind's 404 starts when PRIME_EXPLORER_URL is empty
OLD_MIND = "Prime's service is running a version that has no agenda yet."


class AnswerBody(BaseModel):
    """What orion-mind takes (services/orion-mind/app/prime_agenda.py JuniperAnswerV1). It adds who answered and when."""

    model_config = ConfigDict(extra="forbid")

    action: AnswerAction
    reason: Optional[str] = Field(default=None, max_length=REASON_CAP)
    item_ids: list[Id] = Field(default_factory=list, max_length=TARGETS_MAX)
    with_thread_id: Optional[Id] = None
    prefer_refs: list[Ref] = Field(default_factory=list, max_length=THINGS_MAX)
    avoid_refs: list[Ref] = Field(default_factory=list, max_length=THINGS_MAX)
    domains: list[Domain] = Field(default_factory=list, max_length=5)


def _http(timeout: float) -> httpx.AsyncClient:
    base = str(settings.HUB_MIND_URL or "").strip().rstrip("/")
    if not base:
        raise HTTPException(503, "Hub has no address for Prime's service (HUB_MIND_URL is empty).")
    return httpx.AsyncClient(base_url=base, timeout=timeout)


def _detail(resp: httpx.Response) -> str:
    try:
        said = resp.json().get("detail")
    except (ValueError, AttributeError):
        said = None
    return str(said or f"HTTP {resp.status_code}")[:400]


def _read_words(refs: list[str]) -> dict[str, str]:
    import os

    from sqlalchemy import text

    from .pg_engine import module_engine

    sql = agenda_view.words_sql(refs)
    if sql is None:
        return {}
    uri = os.getenv("POSTGRES_URI", "").strip()
    if not uri:
        raise RuntimeError("POSTGRES_URI is empty")
    with module_engine("prime_agenda", uri).connect() as conn, conn.begin():
        conn.execute(text("SET TRANSACTION READ ONLY"))
        conn.execute(text(f"SET LOCAL statement_timeout = {WORDS_TIMEOUT_MS}"))
        # no_parameters: a "%" in a ref is a character, not a place for a value
        return agenda_view.words_of(conn.execution_options(no_parameters=True).exec_driver_sql(sql).mappings())


@router.get("/state")
async def prime_agenda_state(request: Request) -> dict[str, Any]:
    _client(request)
    try:
        async with _http(READ_TIMEOUT_SEC) as http:
            resp = await http.get("/agenda")
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Prime's service does not answer ({type(exc).__name__}).") from exc
    if resp.status_code == 404:
        if _detail(resp).startswith(OFF):
            return {"on": False}
        raise HTTPException(502, OLD_MIND)
    if resp.status_code != 200:
        raise HTTPException(503, f"Prime's service is there, but could not read the agenda: {_detail(resp)}.")
    try:
        body = resp.json()
        agenda = PrimeAgendaV1.model_validate(body["agenda"])
        out = {"on": True, "wakes": bool(body["wakes"]), "wakes_used": int(body["wakes_used_24h"]), "wakes_budget": int(body["wakes_budget"]),
               "findings_read_at": body["findings_read_at"], "findings_error": body["findings_error"], "regions_read": bool(body["regions_read"])}
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(502, f"Hub does not understand the agenda Prime's service sent ({type(exc).__name__}).") from exc
    refs = agenda_view.refs_of(agenda)
    words, words_error = {}, f"only {agenda_view.WORDS_REFS_MAX} of {len(refs)} were asked for" if len(refs) > agenda_view.WORDS_REFS_MAX else None
    try:
        words = await asyncio.to_thread(_read_words, refs)
    except Exception as exc:  # noqa: BLE001 -- the agenda is still true; its records show as a kind and an id
        logger.warning("prime_agenda_words_unread err=%s", type(exc).__name__)
        words_error = type(exc).__name__
    return {**out, **agenda_view.view(agenda, words), "words_error": words_error}


@router.post("/{about}/answer")
async def prime_agenda_answer(about: str, body: AnswerBody, request: Request, x_requested_with: str | None = Header(default=None)) -> dict[str, Any]:
    """``about``: a thread, or the request_id of a look Prime asked for. Returns orion-mind's reply: {answered, action, about, saved, epoch, seq}."""
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(403, "prime_agenda_requires_hub_page")
    client = _client(request)
    try:
        async with _http(ANSWER_TIMEOUT_SEC) as http:
            resp = await http.post(f"/agenda/{urllib.parse.quote(about, safe='')}/answer", json=body.model_dump(mode="json"))
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise HTTPException(502, "Prime's service does not answer, so nothing was sent.") from exc
    except httpx.HTTPError as exc:  # it was sent, and the reply was lost
        raise HTTPException(504, "No reply came back, so Hub cannot say whether your answer was taken. Look at the list before you try again.") from exc
    logger.info("prime_agenda_answer action=%s about=%s status=%s client=%s", body.action, about, resp.status_code, client)
    said = _detail(resp) if resp.status_code != 200 else ""
    if resp.status_code == 409:
        raise HTTPException(409, said)
    if resp.status_code == 404:
        raise HTTPException(*((409, "The agenda is switched off, so it takes no answer.") if said.startswith(OFF)
                              else (502, OLD_MIND) if said == "Not Found" else (404, said)))
    if resp.status_code != 200:
        raise HTTPException(503 if resp.status_code == 503 else 502, f"Prime's service did not take the answer: {said}.")
    try:
        return dict(resp.json())
    except (TypeError, ValueError) as exc:
        raise HTTPException(502, "Prime's service took the answer, but Hub does not understand its reply.") from exc
