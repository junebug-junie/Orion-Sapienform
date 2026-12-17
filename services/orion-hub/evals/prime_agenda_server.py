#!/usr/bin/env python3
"""The Hub page with the real agenda routes over a made-up orion-mind, for evals/prime_agenda_browser.cjs. No database, no bus, no Hub workers.

The agenda is made and answered by the real rules (orion/prime/agenda.py), so a click in the browser goes the whole way. GET /eval/use/{case}
chooses what orion-mind says: busy, empty, long, off, unread, old, down, stale. Binds loopback; never deploy it.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HUB), str(HUB.parents[1])]
for key in ("CHANNEL_VOICE_TRANSCRIPT", "CHANNEL_VOICE_LLM", "CHANNEL_VOICE_TTS", "CHANNEL_COLLAPSE_INTAKE", "CHANNEL_COLLAPSE_TRIAGE"):
    os.environ.setdefault(key, "unused")    # the Hub settings ask for these; this server uses none

import httpx  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from jinja2 import Environment, FileSystemLoader  # noqa: E402

from orion.prime import agenda as ag  # noqa: E402
from orion.prime.tests import agenda_world as world  # noqa: E402
from orion.schemas.agenda import REQUEST_REF, AgendaAnswerV1  # noqa: E402
from scripts import prime_agenda_routes as routes  # noqa: E402

NOW = datetime.now(timezone.utc)
CASE = {"name": "busy", "agenda": None, "sent": []}


def use(name: str) -> None:
    make = {"busy": world.busy, "stale": world.busy, "long": world.long_one, "empty": lambda: ag.new_agenda(NOW)}.get(name)
    CASE.update(name=name, agenda=make() if make else None, sent=[])


def mind(request: httpx.Request) -> httpx.Response:
    name = CASE["name"]
    if name == "down":
        raise httpx.ConnectError("refused", request=request)
    if name in ("off", "old", "unread"):
        code, why = {"off": (404, "the agenda is off (PRIME_EXPLORER_URL is empty)"), "old": (404, "Not Found"),
                     "unread": (503, "agenda_unread: the saved agenda does not parse")}[name]
        return httpx.Response(code, json={"detail": why})
    if request.method == "GET":
        extra = {"findings_error": "orion-explorer did not answer", "wakes_used_24h": 8} if name == "stale" else {}
        return httpx.Response(200, json=world.upstream(CASE["agenda"], **extra))
    import json

    about, said = request.url.path.split("/")[2], json.loads(request.content)
    CASE["sent"].append({"about": about, **said})
    thread = any(t.thread_id == about for t in CASE["agenda"].threads)
    a = AgendaAnswerV1(**said, at=NOW, by="juniper", thread_id=about if thread else None, applies_to=[] if thread else [REQUEST_REF + about])
    CASE["agenda"], refused = ag.answer(CASE["agenda"], [a], shown_threads=None, shown_items=None, now=NOW)
    if refused:
        return httpx.Response(409, json={"detail": refused[0].why})
    return httpx.Response(200, json={"answered": True, "action": a.action, "about": about, "saved": True, "epoch": "e", "seq": 1})


def make_app() -> FastAPI:
    routes._http = lambda timeout: httpx.AsyncClient(base_url="http://mind", transport=httpx.MockTransport(mind))
    routes._read_words = lambda refs: {r: world.WORDS[r] for r in refs if r in world.WORDS}
    app = FastAPI()
    app.mount("/static", StaticFiles(directory=HUB / "static"))
    app.include_router(routes.router)

    @app.get("/eval/use/{name}")
    def choose(name: str) -> dict:
        use(name)
        return {"case": name}

    @app.get("/eval/sent")
    def sent() -> JSONResponse:
        return JSONResponse(CASE["sent"])

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return Environment(loader=FileSystemLoader(HUB / "templates")).get_template("index.html").render(
            HUB_UI_ASSET_VERSION="prime-agenda-eval", NOTIFY_TOAST_SECONDS="8", HUB_CFG='{"apiBaseOverride":"","wsBaseOverride":""}',
            HUB_AUTONOMY_SUBJECT_DISPLAY="Orion", HUB_MEMORY_STORE_BANNER_CLASS="hidden", HUB_MEMORY_STORE_READY="false")

    use("busy")
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18103)
    uvicorn.run(make_app(), host="127.0.0.1", port=parser.parse_args().port, access_log=False)
