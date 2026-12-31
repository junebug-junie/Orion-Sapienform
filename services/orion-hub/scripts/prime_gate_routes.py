"""The gate's routes and pages (scripts/prime_gate.py; design docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md).

- ``POST /api/prime/gate``: Prime's requests. Always HTTP 200 with ``stored`` or ``unavailable``, 422 for an invalid body.
- ``GET /api/prime/gate/today``: today's two counts for Prime's frame.
- ``GET /api/prime/gate/curiosity``: whether a curiosity run can start now, and what became of the ones Prime asked for.
- ``GET /api/prime/gate/names``: what each run of the last week is, in words, and its page. The GPU page knows a run only by its id.
- ``GET /prime/gate/<id>``: the record of one act, whole. ``GET /prime/gate``: the newest acts, and the emails Hub can not say arrived.
- ``POST /api/prime/gate/<id>/stop``: "stop this". Only this changes anything: opening a page, or a mail program that opens links,
  does not. It needs the header and the JSON body only a Hub page sends, like the other control routes.

The pages and the stop are for this host and the private network only, like Prime's OFF switch.
"""

from __future__ import annotations

import logging
from datetime import datetime
from html import escape
from typing import Any, Callable, Optional

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict

from orion.prime import gate
from orion.schemas.prime_gate import (
    PRIME_GATE_CURIOSITY_PATH, PRIME_GATE_PATH, PRIME_GATE_TODAY_PATH, PURSUIT, PURSUIT_ASK, PrimeGateCuriosityV1, PrimeGateRequestV1, PrimeGateResultV1, PrimeGateTodayV1,
)
from scripts.prime_presence_routes import _client
from scripts.rest_mode_routes import CSRF_HEADER_VALUE

logger = logging.getLogger("orion-hub.prime_gate")

STATE_WORDS = {"waiting": "waiting", "starting": "queued for the GPU, or trying to start", "needs_juniper": "ended, and needs Juniper", "refused": "refused",
               "done": "done", "did_not_work": "did not work", "lost": "lost", "stopped": "stopped",
               "undecided": "left undecided when its time ran out, which is not a no", "promise_left": "left what Orion holds, and was not kept",
               "not_confirmed": "ran to its end and may have worked: its reply was not confirmed as saved"}
EMAIL_WORDS = {"pending": "waiting to be sent", "sending": "being sent", "sent": "sent", "skipped": "not sent: orion-notify's rules", "switched_off": "not sent: gate emails are switched off",
               "unknown": "not known: orion-notify gave no clear answer", "expired": "never sent: tried for 24 hours",
               "empty": "nothing to send", "already_told": "not sent again: already told"}
_STYLE = ("body{font-family:sans-serif;max-width:46rem;margin:1.5rem auto;padding:0 1rem;background:#111;color:#ddd;line-height:1.45;"
          "overflow-wrap:anywhere}a{color:#8ab4f8}dt{color:#999;margin-top:.7rem}dd{margin:0}blockquote{margin:.2rem 0;padding:.2rem .8rem;"
          "border-left:3px solid #666;white-space:pre-wrap}button{font-size:1rem;padding:.5rem 1rem}li{margin:.5rem 0}")
_STOP_JS = """
const button = document.getElementById("stop"), said = document.getElementById("said");
button.addEventListener("click", async () => {
  button.disabled = true; said.textContent = "Stopping...";
  try {
    const r = await fetch(button.dataset.url, {method: "POST", headers: {"Content-Type": "application/json", "X-Requested-With": "orion-hub"}, body: "{}"});
    const answer = await r.json();
    said.textContent = r.ok ? answer.said : "Not stopped: " + (answer.detail || r.status);
    button.disabled = r.ok;
  } catch (e) { said.textContent = "Not known whether it stopped: " + e; button.disabled = false; }
});
"""


class StopBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _at(value: Optional[datetime]) -> str:
    return gate.denver(value) if value else "-"


def _page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                        f"<title>{escape(title)}</title><style>{_STYLE}</style></head><body><h1>{escape(title)}</h1>{body}</body></html>",
                        headers={"Cache-Control": "no-store"})


def _now_words(row: dict[str, Any]) -> str:
    if row["kind"] in (PURSUIT, PURSUIT_ASK):  # this row is only about the email, so its "done" says nothing about the pursuit
        return "on the card \"Orion's pursuits\", which says how it stands"
    if row["state"] == "starting" and row.get("gpu_at"):
        return "working, on the GPU"
    return STATE_WORDS.get(row["state"], row["state"])


def record_page(rec: dict[str, Any]) -> HTMLResponse:
    rows: list[tuple[str, Any, bool]] = [
        ("Now", _now_words(rec), False), ("Kind", str(rec["kind"]).replace("_", " "), False),
        ("What it is about, in Orion's words", rec["concern_name"], True), ("What Orion found, in their words", rec.get("found"), True), ("Orion wrote to Juniper", rec["to_juniper"], True),
        ("Orion's reason", rec["why"], True), ("What the reply says it needs, in Orion's words", rec["ask"], True),
        ("Recorded reason", rec["reason"], True), ("The Docker door", rec["door_fact"], False),
        ("Decided", _at(rec["decided_at"]), False), ("Accepted", _at(rec["started_at"]), False), ("Got the GPU", _at(rec["gpu_at"]) if rec.get("gpu_at") else None, False), ("Ended", _at(rec["ended_at"]), False),
        ("Stop asked", _at(rec["stop_asked_at"]) if rec["stop_asked_at"] else None, False), ("Run", rec["run_id"], False),
        ("Thought", rec["thought_id"], False), ("Record", rec["gate_id"], False)]
    if rec["kind"] == PURSUIT_ASK:
        rows[2:2] = [("The question, in Orion's words", rec["question"], True)]
    if rec.get("asked"):
        asked = rec["asked"]
        rows[2:2] = [("The question, in Orion's words", rec["question"], True),
                     ("What the run did with the question", asked["disposition"] or asked["disposition_raw"], True)]
        rows.append(("Question", asked["focus_id"], False))
    out = ["<dl>"]
    for name, value, quoted in rows:
        if value:
            shown = escape(str(value))
            out.append(f"<dt>{escape(name)}</dt><dd>{f'<blockquote>{shown}</blockquote>' if quoted else shown}</dd>")
    out.append("</dl>")
    if rec["ended_at"] is None and rec["kind"] != "tell_juniper":
        note = "The stop is saved. Hub is still trying to reach the run." if rec["stop_asked_at"] else "This cancels its run. Nothing new starts for it."
        stop_url = escape(f"/api/prime/gate/{rec['gate_id']}/stop", quote=True)
        out.append(f'<p><button id="stop" data-url="{stop_url}">Stop this</button> '
                   f'<span id="said" role="status">{note}</span></p><script>{_STOP_JS}</script>')
    out.append("<h2>Emails</h2><ul>" + ("".join(_email_line(e) for e in rec["emails"]) or "<li>none</li>") + "</ul>")
    out.append('<p><a href="/prime/gate">All of Orion\'s acts</a> &middot; <a href="/">Chat</a></p>')
    return _page("What Orion did", "".join(out))


def _email_line(e: dict[str, Any], *, link: bool = False) -> str:
    said = f"{escape(str(e['title'] or e['step'].replace('_', ' ')))}: {escape(EMAIL_WORDS.get(e['status'], e['status']))}"
    when = _at(e["sent_at"] or e["claimed_at"] or e["created_at"])
    more = f" ({escape(str(e['detail']))})" if e["detail"] and e["status"] != "sent" else ""
    name = f'<a href="/prime/gate/{escape(e["gate_id"], quote=True)}">{said}</a>' if link else said
    return f"<li>{name}, {escape(when)}{more}</li>"


def list_page(acts: list[dict[str, Any]], bad: list[dict[str, Any]]) -> HTMLResponse:
    out = ["<h2>Emails Hub cannot say arrived (last 14 days)</h2><ul>" + ("".join(_email_line(e, link=True) for e in bad) or "<li>none</li>") + "</ul>",
           "<h2>What Orion did</h2><ul>"]
    for a in acts:
        what = a["subject"] or (a["question"] if a["kind"] == PURSUIT_ASK else None) or a["concern_name"] or str(a["kind"]).replace("_", " ")
        reason = f" <q>{escape(a['reason'])}</q>" if a["reason"] and a["state"] in ("waiting", "refused", "did_not_work", "lost", "stopped", "undecided", "promise_left", "not_confirmed") else ""
        found = f"<br>Found: <q>{escape(a['found'])}</q>" if a.get("found") else ""
        out.append(f'<li><a href="/prime/gate/{escape(a["gate_id"], quote=True)}">{escape(str(what))}</a><br>{escape(_at(a["decided_at"]))}: '
                   f"{escape(_now_words(a))}{reason}{found}</li>")
    return _page("Orion's acts", "".join(out) + ("</ul>" if acts else "<li>none yet</li></ul>"))


def build_prime_gate_router(provider: Callable[[], Any]) -> APIRouter:
    """``provider`` returns the live gate (None while Hub is still starting)."""
    router = APIRouter()

    def ready() -> Any:
        live = provider()
        if live is None:
            raise HTTPException(503, "prime_gate_not_ready")
        return live

    async def read(work: Any) -> Any:
        try:
            return await work
        except Exception as exc:
            logger.warning("prime_gate_unread err=%s: %s", type(exc).__name__, exc)
            raise HTTPException(503, f"prime_gate_unreadable:{type(exc).__name__}") from exc

    @router.post(PRIME_GATE_PATH, response_model=PrimeGateResultV1)
    async def prime_gate_ask(req: PrimeGateRequestV1) -> PrimeGateResultV1:
        live = provider()
        if live is None:
            return PrimeGateResultV1(gate_id=req.gate_id, status="unavailable", detail="prime_gate_not_ready")
        return await live.ask(req)

    @router.get(PRIME_GATE_TODAY_PATH, response_model=PrimeGateTodayV1)
    async def prime_gate_today() -> PrimeGateTodayV1:
        return await read(ready().today())

    @router.get(PRIME_GATE_CURIOSITY_PATH, response_model=PrimeGateCuriosityV1)
    async def prime_gate_curiosity() -> PrimeGateCuriosityV1:
        return await read(ready().run_now.view())

    @router.get("/api/prime/gate/names")
    async def prime_gate_names(request: Request) -> dict[str, dict[str, str]]:
        _client(request)
        return await read(ready().names())

    @router.get("/prime/gate", response_class=HTMLResponse)
    async def prime_gate_list(request: Request) -> HTMLResponse:
        _client(request)
        return list_page(*await read(ready().recent()))

    @router.get("/prime/gate/{gate_id}", response_class=HTMLResponse)
    async def prime_gate_record(gate_id: str, request: Request) -> HTMLResponse:
        _client(request)
        rec = await read(ready().record(gate_id))
        if rec is None:
            raise HTTPException(404, "no such record")
        return record_page(rec)

    @router.post("/api/prime/gate/{gate_id}/stop")
    async def prime_gate_stop(gate_id: str, body: StopBody, request: Request, x_requested_with: str | None = Header(default=None)) -> dict[str, str]:
        if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
            raise HTTPException(403, "prime_gate_stop_requires_hub_page")
        client = _client(request)
        try:
            state, said = await ready().stop(gate_id)
        except KeyError as exc:
            raise HTTPException(404, "no such record") from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, f"prime_gate_stop_unconfirmed:{type(exc).__name__}") from exc
        logger.info("prime_gate_stop gate=%s state=%s client=%s", gate_id, state, client)
        return {"gate_id": gate_id, "state": state, "said": said}

    return router


__all__ = ["build_prime_gate_router", "list_page", "record_page"]
