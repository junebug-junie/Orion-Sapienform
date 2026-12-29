"""Curiosity Atlas — a read-only operator surface for Orion's world view.

WHY. On 2026-08-27 the accumulation loop went to zero and the only symptom was
one log line — `priors=0/0` — that nobody read for four hours. Everything needed
to see it was already in FalkorDB, Postgres, Redis and docker logs; nothing put
it on one screen. This module is that screen.

NOTHING HERE WRITES TO ORION'S GRAPH, and that is a design constraint rather
than a phase-one scope cut. Hub never writes to `orion_worldview` — Orion authors
its own graph — and a surface that could edit it would need auth thinking, an
audit trail, and a story about what it means for an operator to overwrite a
belief Orion formed. That has not changed and should not.

There is now exactly one POST, and it is narrower than it looks: `/api/run-now`
asks the loop to take a turn sooner than the cooldown would have. It writes no
memory, no prior, no finding. Orion still authors everything the turn produces.
An earlier version of this docstring said "no POST routes here and there should
not be", which was a claim about writes to the graph stated as a claim about
HTTP verbs; a control action is not a write, and conflating them would have
forced an operator button into a module that has nothing to do with this page.

Follows `concept_atlas_routes.py`: JSON GETs plus a standalone page route,
degrading to an honest "unavailable" payload rather than a 500, because this is
an interpretability surface and a broken panel must never take Hub down.

Three reads feed the page (design: docs/superpowers/specs/2026-09-22-curiosity-
tab-redesign-design.md):

- `/api/atlas`   -- priors, revisions, pool totals, self panel, peer briefs.
- `/api/runs`    -- the 14-day sittings strip: one summary per run across the
                    three lines, plus the reach-out tally and the per-line
                    budget read from the same Redis keys the loop writes.
- `/api/run/{id}` -- one run's story: a clock-ordered timeline joined across
                    lifecycle rows, Orion's graph, the journal, the outreach
                    decision and any reply.

One write beyond `/api/run-now`: `POST /api/run/{id}/reply` lets Juniper
answer a run's reach-out from the story itself with an EXPLICIT reply link
(`client_meta.in_reply_to`, not the time-adjacency heuristic chat replies
use), gated on a confirmed `sent` outreach decision for that exact run.

`POST /api/self-inquiry/backfill-gist` runs one question of the one-time lived-gist
backfill (scripts/backfill_lived_gists.py): Orion writes and checks the gist with the
live hops; Hub publishes the row. Nothing here writes text of its own.
`POST /api/self-inquiry/gist-check-eval` runs the check-hop eval
(evals/run_lived_gist_check_eval.py): one check hop on a fixed answer/gist pair, or the gist
hop then the check hop on Orion's own answer to a pinned question. It publishes no gist row
and returns outcomes only (409 busy, 503 failed).

`POST /api/urgent` is the "Run urgent" button: it publishes an urgent request
on the bus (the hardware watcher's path too) and writes nothing itself;
`GET /api/urgent` lists the incidents `start_urgent` recorded.

`GET /api/focus/pending` returns only the pending focus (one indexed read) for
callers that need "is a focus waiting?" without the dashboard: Prime's move check
(#3366). `DELETE /api/focus/{id}` is the Clear button on the pending curiosity focus
(orion/curiosity/focus.py): it marks that one pending row `cleared` and touches
nothing else. Orion queues a focus with the `queue_curiosity_focus` tool; the
schedule payload carries the pending one as `pending_focus`, and each run in
`/api/runs` that took a focus carries `focus`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from uuid import UUID
from zoneinfo import ZoneInfo

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, JSONResponse

from orion.curiosity.atlas import read_atlas, to_payload, valid_run_id
from orion.curiosity import focus as curiosity_focus
from orion.curiosity.run_story import LINES
from orion.curiosity.self_panel import read_self_panel
from orion.curiosity.self_panel import to_payload as self_panel_to_payload
from orion.curiosity.worldview import WorldviewReader

logger = logging.getLogger("orion-hub.curiosity_routes")

# Strong references to in-flight forced turns. asyncio only holds a weak
# reference to a running task, so without this the turn can be garbage-collected
# mid-run -- the button would return ok and nothing would happen.
_RUN_NOW_TASKS: set = set()

router = APIRouter(prefix="/curiosity", tags=["curiosity"])

# Same keys the loop itself uses to reach Orion's graph, read through the same
# settings object -- a second copy of the host/port here is how a dashboard ends
# up describing a graph nobody is writing to.
_NO_CACHE = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


def _build_reader() -> Optional[WorldviewReader]:
    """The same reader the loop builds, or None when the graph half is off.

    None and "unreachable" are deliberately different: a graph that was never
    configured is not an outage, and rendering the two identically is the exact
    confusion `worldview.read_snapshot` exists to prevent.
    """
    try:
        from app.settings import get_settings

        cfg = get_settings()
    except Exception as exc:  # noqa: BLE001 -- a dashboard never 500s on config
        logger.warning("curiosity_atlas_settings_unavailable err=%s", exc)
        return None
    host = getattr(cfg, "HUB_CURIOSITY_GRAPH_HOST", "") or ""
    user = getattr(cfg, "HUB_CURIOSITY_GRAPH_ORION_USER", "") or ""
    password = getattr(cfg, "HUB_CURIOSITY_GRAPH_ORION_PASSWORD", "") or ""
    if not (host and user and password):
        return None
    return WorldviewReader(
        host=host,
        port=int(getattr(cfg, "HUB_CURIOSITY_GRAPH_PORT", 6380) or 6380),
        graph_name=getattr(cfg, "HUB_CURIOSITY_GRAPH_OWN", "orion_worldview"),
    )


def _stamp_to_next(last: Any, cooldown: float) -> tuple[Optional[str], Optional[str]]:
    """(last ISO, next-eligible ISO) from one cooldown key's value."""
    if isinstance(last, (bytes, bytearray)):
        last = last.decode("utf-8", errors="replace")
    if not last:
        return None, None
    if not cooldown:
        return str(last), None
    try:
        stamped = datetime.fromisoformat(str(last))
    except ValueError:
        # The loop writes this key, not Orion, so a malformed value is a
        # real defect worth seeing rather than swallowing.
        logger.warning("curiosity_atlas_bad_cooldown_stamp value=%r", last)
        return str(last), None
    if stamped.tzinfo is None:
        stamped = stamped.replace(tzinfo=timezone.utc)
    return str(last), (stamped + timedelta(seconds=cooldown)).isoformat()


async def _read_schedule() -> dict[str, Any]:
    """Cooldown, daily cap and next-eligible for each of the three lines --
    the half of the picture that lives in Redis rather than the graph.

    The key names are IMPORTED from the loop that writes them, never retyped.
    A dashboard reading `orion:curiosity:count:...` from its own string literal
    would keep rendering a confident 0 forever the day that prefix changes.

    The daily counter is keyed on the OPERATOR'S LOCAL date, and the zone comes
    from the same setting the loop uses (`HUB_ENDOGENOUS_OUTREACH_TZ`), NOT from
    this process's own locale. The container sets no `TZ`, so `datetime.now()
    .astimezone()` here is UTC: between 18:00 and 23:59 in Juniper's zone that
    reads tomorrow's key, finds nothing, and reports `runs_today: 0` while the
    loop is at cap -- the tile would sit at 0 of 3 every evening and the at-cap
    highlight would never fire. Caught in review; the earlier version of this
    docstring claimed to avoid the exact bug it had.

    The top-level fields describe the investigate line (kept for the one
    existing consumer); `lines` carries all three.
    """
    out: dict[str, Any] = {
        "available": False,
        "local_date": None,
        "tz": None,
        "last_investigation_at": None,
        "next_eligible_at": None,
        "runs_today": None,
        "daily_cap": None,
        "cooldown_sec": None,
        "lines": {},
        "pending_focus": await _read_pending_focus(),
    }
    try:
        from app.settings import get_settings

        from . import main as hub_main
        from .curiosity_investigation import (
            _COOLDOWN_KEY,
            _DAILY_COUNT_KEY_PREFIX,
            _SELF_COOLDOWN_KEY,
            _SELF_DAILY_COUNT_KEY_PREFIX,
            _SENSE_EVAL_COOLDOWN_KEY,
            _SENSE_EVAL_DAILY_COUNT_KEY_PREFIX,
            _WONDER_COOLDOWN_KEY,
            _WONDER_DAILY_COUNT_KEY_PREFIX,
        )

        cfg = get_settings()
        spec = {
            "investigate": (
                _COOLDOWN_KEY, _DAILY_COUNT_KEY_PREFIX,
                "HUB_CURIOSITY_INVESTIGATION_ENABLED",
                "HUB_CURIOSITY_INVESTIGATION_DAILY_CAP",
                "HUB_CURIOSITY_INVESTIGATION_MIN_COOLDOWN_SEC",
            ),
            "self_inquiry": (
                _SELF_COOLDOWN_KEY, _SELF_DAILY_COUNT_KEY_PREFIX,
                "HUB_CURIOSITY_SELF_INQUIRY_ENABLED",
                "HUB_CURIOSITY_SELF_INQUIRY_DAILY_CAP",
                "HUB_CURIOSITY_SELF_INQUIRY_MIN_COOLDOWN_SEC",
            ),
            "self_sense_eval": (
                _SENSE_EVAL_COOLDOWN_KEY, _SENSE_EVAL_DAILY_COUNT_KEY_PREFIX,
                "HUB_CURIOSITY_SELF_SENSE_EVAL_ENABLED",
                "HUB_CURIOSITY_SELF_SENSE_EVAL_DAILY_CAP",
                "HUB_CURIOSITY_SELF_SENSE_EVAL_MIN_COOLDOWN_SEC",
            ),
            "wonder": (
                _WONDER_COOLDOWN_KEY, _WONDER_DAILY_COUNT_KEY_PREFIX,
                "HUB_CURIOSITY_WONDER_ENABLED",
                "HUB_CURIOSITY_WONDER_DAILY_CAP",
                "HUB_CURIOSITY_WONDER_MIN_COOLDOWN_SEC",
            ),
        }
        assert set(spec) == set(LINES), "a line was added without a budget tile"
        lines: dict[str, dict[str, Any]] = {}
        for line, (_, _, enabled_key, cap_key, cooldown_key) in spec.items():
            lines[line] = {
                "enabled": bool(getattr(cfg, enabled_key, False)),
                "daily_cap": int(getattr(cfg, cap_key, 0) or 0),
                "cooldown_sec": float(getattr(cfg, cooldown_key, 0) or 0),
                "runs_today": None,
                "last_at": None,
                "next_eligible_at": None,
            }
        out["daily_cap"] = lines["investigate"]["daily_cap"]
        out["cooldown_sec"] = lines["investigate"]["cooldown_sec"]
        out["lines"] = lines

        redis = getattr(getattr(hub_main, "bus", None), "redis", None)
        if redis is None:
            return out

        try:
            tz = ZoneInfo(getattr(cfg, "HUB_ENDOGENOUS_OUTREACH_TZ", "UTC") or "UTC")
        except Exception:  # noqa: BLE001 -- same fallback the loop takes
            tz = timezone.utc
        local_date = datetime.now(timezone.utc).astimezone(tz).date().isoformat()
        for line, (cooldown_key_name, count_prefix, _, _, _) in spec.items():
            last = await redis.get(cooldown_key_name)
            count = await redis.get(f"{count_prefix}{local_date}")
            if isinstance(count, (bytes, bytearray)):
                count = count.decode("utf-8", errors="replace")
            last_iso, next_iso = _stamp_to_next(last, lines[line]["cooldown_sec"])
            lines[line]["runs_today"] = int(count) if count else 0
            lines[line]["last_at"] = last_iso
            lines[line]["next_eligible_at"] = next_iso

        out["available"] = True
        out["local_date"] = local_date
        out["tz"] = str(tz)
        out["last_investigation_at"] = lines["investigate"]["last_at"]
        out["runs_today"] = lines["investigate"]["runs_today"]
        out["next_eligible_at"] = lines["investigate"]["next_eligible_at"]
    except Exception as exc:  # noqa: BLE001 -- a dashboard never 500s
        logger.warning("curiosity_atlas_schedule_unavailable err=%s", exc)
    return out


def _focus_payload(row: Any) -> dict[str, Any]:
    return {
        "focus_id": row.focus_id,
        "question": row.question,
        "why": row.why,
        "origin": row.origin,
        "status": row.status,
        "queued_at": row.created_at.isoformat() if row.created_at and not curiosity_focus.never_waited(row) else None,
        # A carried question did not wait for its run, so it has a time it was asked and nothing to expire.
        "carried": curiosity_focus.was_carried(row),
        "asked_at": row.offered_at.isoformat() if curiosity_focus.was_carried(row) else None,
        "expires_at": row.expires_at.isoformat() if row.expires_at and not curiosity_focus.was_carried(row) else None,
        "taken_by_run": row.offered_run_id,
        "disposition": row.disposition,
        "disposition_words": curiosity_focus.disposition_words(row),
        "story": curiosity_focus.focus_story(row),
    }


async def _read_pending_focus() -> dict[str, Any]:
    """The one pending focus Orion queued for the next investigate run. `available: false`
    when the table cannot be read (migration not applied, pool down) -- never "none pending"."""
    out: dict[str, Any] = {"available": False, "focus": None, "enabled": None}
    try:
        from app.settings import get_settings

        out["enabled"] = bool(getattr(get_settings(), "HUB_CURIOSITY_FOCUS_ENABLED", False))
    except Exception:  # noqa: BLE001
        pass
    pool = _get_memory_pg_pool()
    if pool is None:
        return out
    try:
        row = await curiosity_focus.read_pending(pool)
    except Exception as exc:  # noqa: BLE001 -- a dashboard never 500s
        logger.warning("curiosity_focus_pending_unreadable err=%s", exc)
        return out
    out["available"] = True
    out["focus"] = _focus_payload(row) if row is not None else None
    return out


async def _attach_run_focus(runs: list[dict[str, Any]]) -> None:
    """Mark each run that took a focus. A failed read leaves the runs as they were."""
    pool = _get_memory_pg_pool()
    ids = [str(r.get("run_id")) for r in runs if r.get("run_id")]
    if pool is None or not ids:
        return
    try:
        found = await curiosity_focus.read_for_runs(pool, ids)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_focus_run_marks_unreadable err=%s", exc)
        return
    for run in runs:
        row = found.get(str(run.get("run_id")))
        if row is not None:
            run["focus"] = _focus_payload(row)


def _get_memory_pg_pool() -> Any:
    """Hub's shared asyncpg pool, or None if it is not up yet. One place to
    change if `app.state.memory_pg_pool` ever moves -- review finding,
    2026-09-09: this lookup was duplicated inline in two readers in this file."""
    try:
        from . import main as hub_main

        state = getattr(getattr(hub_main, "app", None), "state", None)
        return getattr(state, "memory_pg_pool", None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory_pg_pool_lookup_failed err=%s", exc)
        return None


def _runs_on_local_date(
    runs: list[dict[str, Any]], local_date: Optional[str], tz_name: Optional[str]
) -> Optional[dict[str, int]]:
    """How many runs per line the STORES show on the SAME calendar day the
    Redis counter keys on -- so a tile can say "counter 3, stores 2: one run
    left no trace".

    Computed here rather than in the browser. The daily counter is keyed in
    `HUB_ENDOGENOUS_OUTREACH_TZ`, while a browser's date is the viewer's own
    zone, and comparing a count from one zone against a count from another
    makes the tile disagree with the counter for reasons that have nothing to
    do with Orion. A run is dated by its start, else its end; an undated run
    is on no day. None when the server could not name the day at all.
    """
    if not local_date:
        return None
    try:
        tz = ZoneInfo(tz_name) if tz_name else timezone.utc
    except Exception:  # noqa: BLE001
        tz = timezone.utc
    out: dict[str, int] = {}
    for run in runs:
        stamp = run.get("started_at") or run.get("finished_at")
        if not stamp:
            continue
        when = datetime.fromtimestamp(int(stamp) / 1000, timezone.utc).astimezone(tz)
        if when.date().isoformat() == local_date:
            line = str(run.get("line") or "")
            out[line] = out.get(line, 0) + 1
    return out


@router.get("/api/atlas")
async def curiosity_atlas_api() -> JSONResponse:
    """Priors, revisions, pool totals, self panel, peer briefs, schedule.

    One read for every panel that is a projection of the priors, so the
    priors list and its sparklines cannot disagree. Runs are NOT here any
    more: `/api/runs` and `/api/run/{id}` own them, bounded by a window
    rather than by the total number of runs Orion has ever taken.
    """
    reader = _build_reader()
    if reader is None:
        payload: dict[str, Any] = {
            "available": False,
            "reason": "graph_not_configured",
        }
    else:
        # `to_payload` and not just `read_atlas`: building the payload walks
        # every prior's trajectory and deep-copies every dataclass, and Hub runs
        # one uvicorn worker -- doing that on the event loop stalls every
        # connected websocket, which is the rule `WorldviewReader` already
        # states for its own blocking call.
        payload = await asyncio.to_thread(lambda: to_payload(read_atlas(reader)))
    payload["schedule"] = await _read_schedule()
    payload["self"] = await _read_self_panel_payload()
    return JSONResponse(content=payload, headers=_NO_CACHE)


def _run_store():
    """Lazy, like `from . import main`: `tests/test_curiosity_atlas.py` loads
    this module by file path with no parent package, where a top-level
    relative import cannot resolve."""
    from . import curiosity_run_store

    return curiosity_run_store


@router.get("/api/runs")
async def curiosity_runs_api(
    days: Optional[int] = None,
    line: str = "all",
    until: Optional[str] = None,
) -> JSONResponse:
    """The sittings strip: one summary per run in the window, newest first,
    across all three lines (or one), plus the reach-out tally and the
    per-line budget. `days` is clamped to 1..90; an unknown `line` is `all`.
    `until` (ISO or epoch) ends the half-open window; omit for the live
    fortnight. Never 500s: a dead store is named in `stores`, both dead is
    `available: false`."""
    try:
        store = _run_store()
        payload = await store.read_runs_payload(
            pool=_get_memory_pg_pool(), reader=_build_reader(),
            days=store.clamp_days(days), line=store.clamp_line(line), until=until,
        )
    except Exception as exc:  # noqa: BLE001 -- a dashboard never 500s
        logger.warning("curiosity_runs_api_failed err=%s", exc)
        payload = {"available": False, "reason": f"{type(exc).__name__}: {str(exc)[:160]}"}
    if isinstance(payload.get("runs"), list):
        await _attach_run_focus(payload["runs"])
    payload["schedule"] = await _read_schedule()
    # Counter-vs-stores warn is only meaningful on the live window; a paged
    # fortnight would under-count "today" and false-alarm.
    if payload.get("until_is_now", True):
        payload["schedule"]["runs_seen_today"] = _runs_on_local_date(
            payload.get("runs", []), payload["schedule"].get("local_date"),
            payload["schedule"].get("tz"),
        )
    else:
        payload["schedule"]["runs_seen_today"] = None
    return JSONResponse(content=payload, headers=_NO_CACHE)


@router.get("/api/run/{run_id}")
async def curiosity_run_api(run_id: str) -> JSONResponse:
    """One run's story. `found: false` for an id no store knows; the id is
    validated before it reaches any query."""
    try:
        payload = await _run_store().read_run_payload(
            pool=_get_memory_pg_pool(), reader=_build_reader(), run_id=run_id
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_run_api_failed run=%s err=%s", run_id[:64], exc)
        payload = {"available": False, "reason": f"{type(exc).__name__}: {str(exc)[:160]}"}
    return JSONResponse(content=payload, headers=_NO_CACHE)


_REPLY_TEXT_LIMIT = 4000


async def _handle_chat_request(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Indirection so tests can patch `cr._handle_chat_request` directly,
    the same pattern `_run_store()` uses for `curiosity_run_store` -- this
    repo has two same-named `scripts` packages (root and this service's),
    and a bare `from .api_routes import handle_chat_request` at call time can
    resolve against whichever one a test's own import happened to load
    first, silently missing a monkeypatch set on the other. Patching this
    module-level name is safe because it is looked up in THIS module's own
    globals, which is always the one object a test importing
    `scripts.curiosity_routes` actually holds."""
    from .api_routes import handle_chat_request

    return await handle_chat_request(*args, **kwargs)


@router.post("/api/run/{run_id}/reply")
async def curiosity_run_reply_api(run_id: str, payload: dict) -> JSONResponse:
    """Juniper answers a curiosity run's reach-out from the run story itself.

    Missing question 1, option (b) in the redesign design doc: chat replies
    (PR #2290) link by TIME ADJACENCY -- her next message in that session,
    within 12h, is guessed to be the answer. This route instead carries an
    EXPLICIT `client_meta.in_reply_to` because she clicked reply on this
    exact run: no guessing.

    Refuses a reply for any run whose Door-A outreach was not actually
    delivered (`409`) rather than composing into a session nothing was ever
    sent to. A downstream CHAT-turn failure never 500s -- that comes back as
    `ok: false` with a 200, matching the never-500 contract every other route
    on this page keeps for its own read. A bad request body, an unresolvable
    outreach/session, or a DB failure on the lookup itself DO get a non-200
    status (400/409/500): those are refusals or infra failures, not a turn
    that ran and failed. Every status still carries the same
    `{"ok": false, "reason": ...}` shape so a caller does not need two error
    paths to check.
    """
    rid = valid_run_id(run_id)
    if rid is None:
        return JSONResponse(
            content={"ok": False, "reason": "invalid_run_id"}, status_code=400, headers=_NO_CACHE
        )
    text = str((payload or {}).get("text") or "").strip()
    if not text:
        return JSONResponse(
            content={"ok": False, "reason": "empty_text"}, status_code=400, headers=_NO_CACHE
        )
    if len(text) > _REPLY_TEXT_LIMIT:
        return JSONResponse(
            content={"ok": False, "reason": "text_too_long"}, status_code=400, headers=_NO_CACHE
        )

    pool = _get_memory_pg_pool()
    try:
        sent, session_id = await _run_store().fetch_sent_outreach_session(pool, rid)
    except Exception as exc:  # noqa: BLE001 -- a DB outage is ok:false, never a 500
        logger.warning("curiosity_run_reply_lookup_failed run=%s err=%s", rid[:64], exc)
        return JSONResponse(
            content={"ok": False, "reason": f"{type(exc).__name__}: {str(exc)[:160]}"},
            status_code=500,
            headers=_NO_CACHE,
        )
    if not sent:
        return JSONResponse(
            content={"ok": False, "reason": "no_sent_outreach_to_reply_to"},
            status_code=409,
            headers=_NO_CACHE,
        )
    if not session_id:
        return JSONResponse(
            content={"ok": False, "reason": "session_unresolvable"},
            status_code=500,
            headers=_NO_CACHE,
        )

    try:
        from . import main as hub_main
        from orion.curiosity.run_story import outreach_key
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_run_reply_import_failed err=%s", exc)
        return JSONResponse(
            content={"ok": False, "reason": "chat_handler_unavailable"},
            status_code=500,
            headers=_NO_CACHE,
        )
    cortex_client = getattr(hub_main, "cortex_client", None)
    if cortex_client is None:
        return JSONResponse(
            content={"ok": False, "reason": "cortex_client_unavailable"},
            status_code=500,
            headers=_NO_CACHE,
        )

    client_meta = {
        "in_reply_to": outreach_key(rid),
        "in_reply_to_source": "curiosity_outreach",
        "in_reply_to_explicit": True,
    }
    try:
        result = await _handle_chat_request(
            cortex_client,
            {"messages": [{"role": "user", "content": text}], "mode": "orion"},
            session_id,
            no_write=False,
            client_meta=client_meta,
        )
    except Exception as exc:  # noqa: BLE001 -- a downstream turn failure is ok:false
        logger.warning("curiosity_run_reply_turn_failed run=%s err=%s", rid[:64], exc)
        return JSONResponse(
            content={"ok": False, "reason": f"{type(exc).__name__}: {str(exc)[:160]}"},
            headers=_NO_CACHE,
        )

    if not isinstance(result, dict) or result.get("type") == "turn_error" or result.get("error"):
        reason = (
            (result or {}).get("error")
            or (result or {}).get("phase")
            or (result or {}).get("reason")
            or "turn_failed"
        )
        return JSONResponse(content={"ok": False, "reason": str(reason)[:200]}, headers=_NO_CACHE)

    return JSONResponse(
        content={
            "ok": True,
            "correlation_id": result.get("correlation_id"),
            "session_id": session_id,
        },
        headers=_NO_CACHE,
    )


async def _read_self_panel_payload() -> dict[str, Any]:
    """Orion's own definition, its version history, and the self-inquiry
    journal -- read directly from Postgres (see `orion.curiosity.self_panel`
    for why this does not go through the `:TurnOutcome`-keyed run list)."""
    view = await read_self_panel(_get_memory_pg_pool())
    return self_panel_to_payload(view)


@router.post("/api/run-now")
async def curiosity_run_now() -> JSONResponse:
    """Take a turn now, skipping the cooldown and the daily cap.

    Every health gate still applies. `enabled` is NOT overridable: a loop
    switched off is a decision already made, and a button that quietly undid it
    would make the switch meaningless.

    The run still counts against today. A forced run that did not would make the
    daily counter lie, and that counter is what the page compares against to
    notice a run that left no trace.
    """
    try:
        from . import main as hub_main

        loop = getattr(hub_main, "curiosity_investigation", None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_run_now_import_failed err=%s", exc)
        loop = None

    if loop is None:
        return JSONResponse(
            content={"ok": False, "reason": "loop_not_running"},
            status_code=503,
            headers=_NO_CACHE,
        )

    logger.warning("curiosity_run_now_requested -- operator asked for a turn")
    try:
        # A turn runs for ~20 minutes and this is a browser request. Fire it and
        # return the acceptance, rather than holding an HTTP connection open
        # across the whole turn and reporting a proxy timeout as a failure.
        task = asyncio.create_task(loop.tick(force=True))
        _RUN_NOW_TASKS.add(task)
        task.add_done_callback(_RUN_NOW_TASKS.discard)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_run_now_failed err=%s", exc)
        return JSONResponse(
            content={"ok": False, "reason": str(exc)[:200]},
            status_code=500,
            headers=_NO_CACHE,
        )
    return JSONResponse(
        content={
            "ok": True,
            "detail": "Turn requested. It takes ~20 minutes; the page will "
                      "show it once the run writes its first node.",
        },
        headers=_NO_CACHE,
    )


@router.get("/api/focus/pending")
async def curiosity_focus_pending_api() -> JSONResponse:
    """Only the pending focus (``curiosity_focus.PENDING_FOCUS_PATH``): one indexed row read, the same
    payload the schedule carries as ``pending_focus``. Prime's move check reads this, not
    ``/api/runs``, which builds the whole dashboard and took 4-44 s live (#3366). Never 500s:
    an unreadable table is ``available: false``."""
    return JSONResponse(content=await _read_pending_focus(), headers=_NO_CACHE)


@router.delete("/api/focus/{focus_id}")
async def curiosity_focus_clear(focus_id: str) -> JSONResponse:
    """Juniper's Clear button: the pending focus becomes `cleared`. Only a pending focus can be
    cleared; one a run already took keeps its record."""
    try:
        parsed = UUID(str(focus_id))
    except ValueError:
        return JSONResponse(content={"ok": False, "reason": "invalid_focus_id"}, status_code=400, headers=_NO_CACHE)
    pool = _get_memory_pg_pool()
    if pool is None:
        return JSONResponse(content={"ok": False, "reason": "store_unavailable"}, status_code=503, headers=_NO_CACHE)
    try:
        cleared = await curiosity_focus.clear_focus(pool, focus_id=parsed)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_focus_clear_failed focus_id=%s err=%s", parsed, exc)
        return JSONResponse(content={"ok": False, "reason": "store_unavailable"}, status_code=503, headers=_NO_CACHE)
    if not cleared:
        return JSONResponse(content={"ok": False, "reason": "not_pending"}, status_code=409, headers=_NO_CACHE)
    logger.info("curiosity_focus_cleared focus_id=%s by=hub", parsed)
    return JSONResponse(content={"ok": True, "focus_id": str(parsed)}, headers=_NO_CACHE)


@router.post("/api/self-inquiry/run-now")
async def curiosity_self_inquiry_run_now() -> JSONResponse:
    """Take a SELF-INQUIRY turn now (orion/curiosity/self_inquiry.py),
    skipping that line's cooldown and daily cap. Same rules as run-now above:
    `enabled` and every health gate still apply, and the run still counts
    against the self-inquiry budget."""
    try:
        from . import main as hub_main

        loop = getattr(hub_main, "curiosity_investigation", None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_self_inquiry_run_now_import_failed err=%s", exc)
        loop = None
    if loop is None:
        return JSONResponse(
            content={"ok": False, "reason": "loop_not_running"},
            status_code=503,
            headers=_NO_CACHE,
        )
    logger.warning("curiosity_self_inquiry_run_now_requested -- operator asked for a self-inquiry turn")
    try:
        task = asyncio.create_task(loop.tick_self_inquiry(force=True))
        _RUN_NOW_TASKS.add(task)
        task.add_done_callback(_RUN_NOW_TASKS.discard)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_self_inquiry_run_now_failed err=%s", exc)
        return JSONResponse(
            content={"ok": False, "reason": str(exc)[:200]},
            status_code=500,
            headers=_NO_CACHE,
        )
    return JSONResponse(
        content={
            "ok": True,
            "detail": "Self-inquiry turn requested. It takes ~20 minutes; the "
                      "definition appears in self_concept_history once mirrored.",
        },
        headers=_NO_CACHE,
    )


_BACKFILL_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@router.post("/api/self-inquiry/backfill-gist")
async def curiosity_self_inquiry_backfill_gist(body: dict[str, Any]) -> JSONResponse:
    """One question of the one-time lived-gist backfill (scripts/backfill_lived_gists.py drives
    it, one call per question). Runs the live gist and check hops inside Hub's loop. Body:
    ``{"question_id": "lived.care", "day": "2026-12-03", "dry_run": true}``. 409 when
    HUB_CURIOSITY_SELF_GIST_ENABLED is off: nothing is generated or written."""
    try:
        from . import main as hub_main

        loop = getattr(hub_main, "curiosity_investigation", None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_backfill_gist_import_failed err=%s", exc)
        loop = None
    if loop is None:
        return JSONResponse(content={"ok": False, "reason": "loop_not_running"}, status_code=503, headers=_NO_CACHE)
    question_id = str((body or {}).get("question_id") or "").strip()
    day = str((body or {}).get("day") or "").strip()
    if not question_id or not _BACKFILL_DAY_RE.match(day):
        return JSONResponse(content={"ok": False, "reason": "bad_request"}, status_code=400, headers=_NO_CACHE)
    dry_run = (body or {}).get("dry_run", True) is not False
    result = await loop.backfill_lived_gist(question_id, day=day, dry_run=dry_run)
    level = logging.WARNING if result.get("outcome") in ("publish_failed", "store_unavailable", "failed") else logging.INFO
    logger.log(level, "curiosity_backfill_gist %s", " ".join(f"{k}={v}" for k, v in result.items()))
    status = 409 if result.get("outcome") == "gist_disabled" else 200
    return JSONResponse(content={"ok": status == 200, **result}, status_code=status, headers=_NO_CACHE)


_GIST_EVAL_ANSWER_MAX = 4000
_GIST_EVAL_GIST_MAX = 400


@router.post("/api/self-inquiry/gist-check-eval")
async def curiosity_self_inquiry_gist_check_eval(body: dict[str, Any]) -> JSONResponse:
    """The check-hop eval. Body ``{"answer": ..., "gist": ...}`` (a fixed pair) or
    ``{"question_id": "lived.care"}`` (Orion's own current answer: gist hop, then check hop).
    Publishes no gist row; returns outcomes only. 409 while a curiosity run holds the lock, 503
    when a hop failed or returned nothing, 400 on a bad body. Runs with the gist flag off too."""
    try:
        from . import main as hub_main

        loop = getattr(hub_main, "curiosity_investigation", None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_gist_check_eval_import_failed err=%s", exc)
        loop = None
    if loop is None:
        return JSONResponse(content={"ok": False, "reason": "loop_not_running"}, status_code=503, headers=_NO_CACHE)
    answer = str((body or {}).get("answer") or "").strip()
    gist = str((body or {}).get("gist") or "").strip()
    question_id = str((body or {}).get("question_id") or "").strip()
    pair_ok = bool(answer and gist and len(answer) <= _GIST_EVAL_ANSWER_MAX and len(gist) <= _GIST_EVAL_GIST_MAX)
    if question_id and not (answer or gist):
        result = await loop.gist_check_eval(question_id=question_id)
    elif pair_ok and not question_id:
        result = await loop.gist_check_eval(answer=answer, gist=gist)
    else:
        return JSONResponse(content={"ok": False, "reason": "bad_request"}, status_code=400, headers=_NO_CACHE)
    logger.info("curiosity_gist_check_eval %s", " ".join(f"{k}={v}" for k, v in result.items()))
    # Only a real verdict is a 200: busy and failed must never be counted as "Orion said no".
    status = {"busy": 409, "failed": 503, "store_unavailable": 503}.get(str(result.get("outcome")), 200)
    return JSONResponse(content={"ok": status == 200, **result}, status_code=status, headers=_NO_CACHE)


_URGENT_QUESTION_LIMIT = 2000
_URGENT_LIST_LIMIT = 20
# The list is a status view; the evidence bundle (up to 32 KB each) stays in Redis.
_URGENT_LIST_FIELDS = (
    "incident_id", "run_id", "question", "trigger", "subject", "requested_at", "requested_by", "status",
)


async def _collect_urgent_evidence() -> dict[str, Any]:
    """Indirection so tests patch this module's name, like `_handle_chat_request`."""
    from .urgent_evidence import collect_evidence

    return await collect_evidence()


def _urgent_source_ref() -> Any:
    from orion.core.bus.bus_schemas import ServiceRef

    try:
        from app.settings import get_settings

        cfg = get_settings()
        return ServiceRef(name=cfg.SERVICE_NAME, version=cfg.SERVICE_VERSION, node=cfg.NODE_NAME)
    except Exception:  # noqa: BLE001 -- settings env not loaded (bare test process)
        return ServiceRef(name="orion-hub", version="0.0.0", node="athena")


def _urgent_refusal(reason: str, status_code: int) -> JSONResponse:
    return JSONResponse(content={"ok": False, "reason": reason}, status_code=status_code, headers=_NO_CACHE)


@router.post("/api/urgent")
async def curiosity_urgent_api(payload: dict) -> JSONResponse:
    """Juniper's "Run urgent": publish a `CuriosityUrgentRequestV1` on the
    urgent request channel, the same path the hardware watcher uses, so there
    is one way into `start_urgent`. The run's own refusals (incident already
    open, admission off, dispatch failure) land later in the urgent-runs list
    and the critical report; this route only refuses what it can see now,
    including "nothing is listening" -- a request published with no consumer
    would read as started and then never run.
    """
    question = str((payload or {}).get("question") or "").strip()
    if not question:
        return _urgent_refusal("question_required", 400)
    if len(question) > _URGENT_QUESTION_LIMIT:
        return _urgent_refusal("question_too_long", 400)

    try:
        from . import main as hub_main

        loop = getattr(hub_main, "curiosity_investigation", None)
        bus = getattr(hub_main, "bus", None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_urgent_import_failed err=%s", exc)
        loop, bus = None, None
    if loop is None:
        return _urgent_refusal("loop_not_running", 503)
    if not getattr(loop, "urgent_enabled", False):
        return _urgent_refusal("urgent_disabled", 503)
    if not getattr(loop, "durable_admission_enabled", False):
        # start_urgent would refuse it anyway; say so now, not in a later email.
        return _urgent_refusal("durable_admission_disabled", 503)
    listener = getattr(loop, "urgent_listener_task", None)
    if listener is None or listener.done():
        return _urgent_refusal("urgent_listener_not_running", 503)
    if bus is None or not getattr(bus, "enabled", False):
        return _urgent_refusal("bus_unavailable", 503)
    if getattr(bus, "redis", None) is None:
        return _urgent_refusal("redis_unavailable", 503)

    from uuid import uuid4

    from orion.core.bus.bus_schemas import BaseEnvelope
    from orion.schemas.curiosity_urgent import (
        URGENT_REQUEST_CHANNEL,
        URGENT_REQUEST_KIND,
        CuriosityUrgentRequestV1,
    )

    incident = uuid4()
    try:
        request = CuriosityUrgentRequestV1(
            incident_id=incident.hex,
            question=question,
            trigger="manual",
            subject="",
            evidence=await _collect_urgent_evidence(),
            requested_at=datetime.now(timezone.utc),
            requested_by="juniper",
        )
        await bus.publish(
            URGENT_REQUEST_CHANNEL,
            BaseEnvelope(
                kind=URGENT_REQUEST_KIND,
                source=_urgent_source_ref(),
                correlation_id=incident,
                payload=request.model_dump(mode="json"),
            ),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_urgent_publish_failed incident_id=%s err=%s", incident.hex, exc)
        return _urgent_refusal(f"{type(exc).__name__}: {str(exc)[:160]}", 500)
    logger.warning(
        "curiosity_urgent_requested incident_id=%s chars=%s -- operator asked for an urgent run",
        incident.hex, len(question),
    )
    return JSONResponse(content={"ok": True, "incident_id": incident.hex}, headers=_NO_CACHE)


def _urgent_sort_key(item: dict[str, Any]) -> float:
    try:
        stamp = datetime.fromisoformat(str(item.get("requested_at") or ""))
    except ValueError:
        return 0.0
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.timestamp()


@router.get("/api/urgent")
async def curiosity_urgent_list_api() -> JSONResponse:
    """The newest urgent incidents from the hash `start_urgent` writes, without
    their evidence bundles. Never 500s."""
    try:
        from . import main as hub_main
        from .curiosity_investigation import URGENT_INCIDENTS_KEY

        redis = getattr(getattr(hub_main, "bus", None), "redis", None)
        if redis is None:
            return JSONResponse(
                content={"available": False, "reason": "redis_unavailable", "incidents": []},
                headers=_NO_CACHE,
            )
        rows = await redis.hgetall(URGENT_INCIDENTS_KEY)
    except Exception as exc:  # noqa: BLE001 -- a dashboard never 500s
        logger.warning("curiosity_urgent_list_failed err=%s", exc)
        return JSONResponse(
            content={"available": False, "reason": f"{type(exc).__name__}: {str(exc)[:160]}", "incidents": []},
            headers=_NO_CACHE,
        )
    incidents: list[dict[str, Any]] = []
    for raw in (rows or {}).values():
        try:
            record = json.loads(raw)
        except Exception:  # noqa: BLE001 -- one unreadable row does not hide the rest
            continue
        if isinstance(record, dict) and record.get("incident_id"):
            incidents.append({k: record.get(k) for k in _URGENT_LIST_FIELDS})
    incidents.sort(key=_urgent_sort_key, reverse=True)
    return JSONResponse(
        content={"available": True, "incidents": incidents[:_URGENT_LIST_LIMIT]}, headers=_NO_CACHE
    )


@router.get("")
@router.get("/")
async def curiosity_atlas_page() -> HTMLResponse:
    from .main import TEMPLATES_DIR, build_hub_ui_asset_version

    template = (TEMPLATES_DIR / "curiosity_atlas.html").read_text(encoding="utf-8")
    rendered = template.replace(
        "{{HUB_UI_ASSET_VERSION}}", build_hub_ui_asset_version()
    )
    return HTMLResponse(content=rendered, status_code=200, headers=_NO_CACHE)
