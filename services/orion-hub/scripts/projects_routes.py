"""Orion's projects: one card per project Orion opened, what happens on it now, and each step.

Juniper asked for it on 2026-12-16. Read-only: Orion chooses and runs their own projects, so there is no
approve, veto, edit or order control. Facts and Orion's own words only; nothing here is written by a model.

- GET /api/projects: every project (active first), a plain line for what is happening now, the plan's
  next step, the newest review, and the closed steps (newest first).
- GET /api/projects/runs/{run_id}: what Orion did in one step's turn: the recorded steps in order and
  Orion's closing reply. Also works while the step is still running.

How a step finds its recorded turn, by stored ids only:

    orion_project_step.correlation_id = durable_admission_runs.request->>'correlation_id'   (the run)
    durable_resource_events 'run.started' of that run -> detail.step_correlation_id          (each turn)
    orion_turn_step.correlation_id, harness_turn_trace.correlation_id = that turn id

The turn has its own id, because a run can try more than once. A step with no such link says so.

Project folders are written by Orion: their text is untrusted, and git is never started here (a repo's config
can make git run a program). The file readers are orion.dig.project and orion.dig.project_plan.
Text is rendered by static/js/projects.js with textContent only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request

from orion.dig.project import (
    PLAN_FILE, ProjectError, assert_workdir_under_root, enabled as project_steps_enabled, projects_root, read_commit_info,
)
from orion.dig.project_plan import changed_names, read_plan
from orion.prime.block import DEFAULT_STALE_AFTER, PRIME_STATE_KEY
from orion.prime.intention import INTENTIONS_KEY
from orion.prime.project_concerns import names_project
from orion.prime.state import PRIME_CONCERNS_KEY, PROJECT_EVENT_PREFIX

from scripts import ask_routes

logger = logging.getLogger("orion-hub.projects")

router = APIRouter(prefix="/api/projects", tags=["projects"])

MAX_PROJECTS = 50
MAX_STEPS = 50  # closed steps listed per project; the counts cover all of them
MAX_RUNS = 500  # newest project-step runs, all projects together; when cut, a missing run is "unknown", never "none"
MAX_FILES = 20
MAX_TURNS = 3  # tries of one step, newest kept
MAX_TURN_STEPS = 200
TURN_STEP_CHARS = 600
REPLY_CHARS = 6000
NEXT_STEP_CHARS = 600
REDIS_TIMEOUT_SEC = 2.0
# Prime delivers a finished run within a minute or two; past this, a finished run with no step row is stuck.
CLOSE_GRACE = timedelta(hours=1)
RUN_ID_RE = re.compile(r"intention-[0-9a-f]{16}")
QUOTE_PREFIX = "orion_project:"
# The run events that say where a run stands. run.accepted comes from orion/durable_runs/registry_store.py, the rest
# from services/orion-durable-runs. Others (run.checkpoint_resume_failed, run.lane_assigned, ...) can come
# after these and would hide them.
_RUN_EVENTS = ["run.accepted", "run.economy_held", "run.economy_admitted", "run.waiting_resource", "run.started",
               "run.running", "run.preempted", "run.listener_wait", "run.retrying", "run.completed", "run.failed",
               "run.cancelled"]
# Rows of a turn that hold no readable text: harness start-up, heartbeats, context markers.
_NOISE_KINDS = ["system", "tool_progress", "context_pressure"]

_PROJECTS_SQL = """
SELECT to_jsonb(p) AS row FROM orion_project p
ORDER BY (p.status = 'active') DESC, coalesce(p.closed_at, p.opened_at) DESC LIMIT $1
"""

# to_jsonb: a database without migration v5 simply has no plan_updated / review_* keys.
_STEPS_SQL = """
SELECT to_jsonb(s) AS row FROM (
    SELECT t.*, row_number() OVER (PARTITION BY project_id ORDER BY closed_at DESC, step_id) AS n,
           count(*) OVER (PARTITION BY project_id) AS n_all,
           sum(produced) OVER (PARTITION BY project_id) AS n_produced
    FROM orion_project_step t WHERE project_id = ANY($1::text[])
) s WHERE s.n <= $2 ORDER BY s.project_id, s.n
"""

_RUNS_SQL = """
WITH r AS MATERIALIZED (
    SELECT run_id, control, terminal, created_at, updated_at, request FROM durable_admission_runs
    WHERE run_id LIKE 'intention-%' AND request->'brief'->>'source' = 'project_step'
    ORDER BY created_at DESC LIMIT $1
)
SELECT r.run_id, r.control, r.terminal, r.created_at, r.updated_at,
       r.request->>'correlation_id' AS correlation_id, r.request->'brief'->>'quote_ref' AS quote_ref,
       r.request->'brief'->>'workdir' AS workdir,
       r.request->'brief'->>'head_before' AS head_before, r.request->'brief'->>'head_before_ok' AS head_before_ok,
       r.request->'brief'->>'timeout_sec' AS timeout_sec,
       e.event AS last_event, e.generated_at AS last_event_at, e.error,
       s.generated_at AS started_at, s.turn_id,
       (SELECT max(generated_at) FROM durable_resource_events
         WHERE run_id = r.run_id AND event = 'run.preempted') AS preempted_at
FROM r
LEFT JOIN LATERAL (SELECT event, generated_at, payload->'detail'->>'error' AS error FROM durable_resource_events
                    WHERE run_id = r.run_id AND event = ANY($2::text[])
                    ORDER BY generated_at DESC, entry_id DESC LIMIT 1) e ON true
LEFT JOIN LATERAL (SELECT generated_at, payload->'detail'->>'step_correlation_id' AS turn_id FROM durable_resource_events
                    WHERE run_id = r.run_id AND event = 'run.started'
                    ORDER BY generated_at DESC, entry_id DESC LIMIT 1) s ON true
ORDER BY r.created_at DESC
"""

_RUN_SQL = """
SELECT run_id, terminal, created_at, request->>'correlation_id' AS correlation_id FROM durable_admission_runs
WHERE run_id = $1 AND request->'brief'->>'source' = 'project_step'
"""

_TURNS_SQL = """
SELECT payload->'detail'->>'step_correlation_id' AS turn_id, min(generated_at) AS started_at
FROM durable_resource_events
WHERE run_id = $1 AND event = 'run.started' AND payload->'detail'->>'step_correlation_id' <> ''
GROUP BY 1 ORDER BY 2 DESC LIMIT $2
"""

_TURN_STEPS_SQL = """
SELECT step_index, kind, left(summary, 4000) AS summary, recorded_at,
       count(*) OVER () AS readable,
       (SELECT count(*) FROM orion_turn_step a WHERE a.correlation_id = $1) AS recorded
FROM orion_turn_step
WHERE correlation_id = $1 AND NOT (kind = ANY($2::text[])) AND position(': ' IN summary) > 0
ORDER BY step_index DESC LIMIT $3
"""

_LAST_MOVE_SQL = "SELECT max(recorded_at) AS at FROM orion_turn_step WHERE correlation_id = $1"

_TURN_COUNT_SQL = "SELECT count(*) FROM orion_turn_step WHERE correlation_id = $1"

_REPLY_SQL = f"""
SELECT left(run_artifact->>'final_text', {REPLY_CHARS}) AS text, length(run_artifact->>'final_text') AS chars,
       updated_at
FROM harness_turn_trace WHERE correlation_id = $1
"""

_SCHEMA_ERRORS = tuple(e for e in (ask_routes._AsyncpgUndefinedTableError, ask_routes._AsyncpgUndefinedColumnError)
                       if e is not None)


# --- small readers ------------------------------------------------------------------------------


def _dt(value: Any) -> Optional[datetime]:
    if isinstance(value, str):
        # Hub runs Python 3.10, whose fromisoformat takes only 3 or 6 decimals; to_jsonb drops trailing zeros.
        text = re.sub(r"\.(\d{1,6})\d*", lambda m: "." + m[1].ljust(6, "0"), value.strip().replace("Z", "+00:00"))
        try:
            value = datetime.fromisoformat(text)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    # harness_turn_trace.updated_at is timestamp without time zone holding UTC.
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Any) -> Optional[str]:
    at = _dt(value)
    return at.isoformat() if at else None


def _seconds(value: Any, default: float = 3600.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _say(value: Any) -> str:
    at = _dt(value)
    return at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if at else "an unknown time"


def _row(record: Any) -> dict[str, Any]:
    raw = dict(record)["row"]
    return json.loads(raw) if isinstance(raw, str) else dict(raw)


def _clip(text: Any, cap: int) -> str:
    s = str(text or "").strip()
    return s if len(s) <= cap else s[: cap - 1].rstrip() + "…"


def next_step_of(plan: str) -> Optional[str]:
    """The text under (or after) the plan's "next step" heading, or None when it has no such part."""
    lines = plan.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        level = len(s) - len(s.lstrip("#"))  # 0 for a line that is not a heading
        body = s.lstrip("#*_-0123456789.)> \t")
        m = re.match(r"(?:the |my )?next steps?\b", body, re.IGNORECASE)
        if not m:
            continue
        rest = body[m.end():].strip("*_ \t")
        if not (level or not rest or rest[0] in ":—–-"):
            continue  # a sentence that only starts with the words
        out = [rest.lstrip("*_:—–- \t")]
        for follow in lines[i + 1:]:
            f = follow.strip()
            if f.startswith("#") and (not level or len(f) - len(f.lstrip("#")) <= level):
                break  # a deeper heading still belongs to this part
            if not level and any(out) and (not f or re.match(r"\*\*[^*]+\*\*:?$|\*\*[^*]+:\*\*", f)):
                break
            out.append(f)
        return _clip("\n".join(out), NEXT_STEP_CHARS) or None
    return None


def _no_git(*_a: Any, **_k: Any) -> Any:
    """read_commit_info falls back to git when a folder has no .git. This card never starts git."""
    raise OSError("the projects card does not run git")


def _folder_of(project: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """(folder, None) when it can be read here, else (None, why not)."""
    folder = str(project.get("workdir") or "").strip()
    if not folder:
        return None, "it has no folder recorded"
    try:
        assert_workdir_under_root(Path(folder), projects_root())
        there = Path(folder).is_dir()
    except ProjectError:
        return None, "its folder is outside the projects folder"
    except (OSError, ValueError, RuntimeError):
        return None, "its folder could not be read"
    return (folder, None) if there else (None, "its folder is missing")


def _plan(folder: str) -> dict[str, Any]:
    status, text = read_plan(folder)
    try:
        changed = datetime.fromtimestamp(Path(folder, PLAN_FILE).lstat().st_mtime, timezone.utc) if text else None
    except OSError:
        changed = None
    return {"status": status, "changed_at": _iso(changed), "next_step": next_step_of(text) if text else None, "text": text or None}


def _commit(folder: str, artifact: str, run: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Subject and the top-level names this step changed. None where the folder cannot show it."""
    info = read_commit_info(folder, artifact, run=_no_git) or {}
    names = None
    # An empty "before" means an empty repo only when the read before the step is known to have worked.
    if run and (run.get("head_before") or run.get("head_before_ok") == "true"):
        names = changed_names(folder, run.get("head_before"), artifact)
    return {"subject": info.get("subject") or None, "files": None if names is None else sorted(names)[:MAX_FILES],
            "files_total": None if names is None else len(names)}


# --- Orion's attention (Prime), read from Redis -------------------------------------------------


def parse_prime(raw_state: Any, raw_view: Any, raw_intentions: Any, now: datetime) -> dict[str, Any]:
    """What Prime holds about projects. ok False means unknown, never "nothing".

    Read as plain JSON, not with the strict models: those refuse a key from a newer orion-mind.
    """
    out: dict[str, Any] = {"ok": False, "held": {}, "waiting": {}, "open": [], "done": []}
    try:
        state, view = json.loads(raw_state), json.loads(raw_view)
        intentions = json.loads(raw_intentions) if raw_intentions else {}
        as_of = _dt(view.get("as_of"))
        if as_of is None or now - as_of > DEFAULT_STALE_AFTER:
            return out
        for name, key in (("held", "concerns"), ("waiting", "waiting")):
            for c in state.get(key) or []:
                ref = str(c.get("event_ref") or "")
                if ref.startswith(PROJECT_EVENT_PREFIX):
                    out[name][ref[len(PROJECT_EVENT_PREFIX):]] = {
                        "id": c.get("concern_id"), "at": c.get("opened_at"), "graded": c.get("graded")}
        out["open"] = [o for o in intentions.get("open") or [] if o.get("source") == "project_step"]
        out["done"] = [d for d in intentions.get("done") or [] if d.get("source") == "project_step"]
        out["ok"] = True
    except (TypeError, ValueError, AttributeError):
        return {"ok": False, "held": {}, "waiting": {}, "open": [], "done": []}
    return out


async def _read_prime(now: datetime) -> dict[str, Any]:
    try:
        import scripts.main as hub_main  # lazy: main imports this module

        redis = getattr(getattr(hub_main, "bus", None), "redis", None)
        raw = await asyncio.wait_for(
            asyncio.gather(*(redis.get(k) for k in (PRIME_STATE_KEY, PRIME_CONCERNS_KEY, INTENTIONS_KEY))),
            REDIS_TIMEOUT_SEC)
        return parse_prime(*raw, now)
    except Exception as exc:  # noqa: BLE001 -- the card says the state is unknown
        logger.warning("projects_prime_read_failed error=%s", exc)
        return parse_prime(None, None, None, now)


# --- what is happening now ----------------------------------------------------------------------


def _state(code: str, text: str, since: Any = None) -> dict[str, Any]:
    return {"code": code, "text": text, "since": _iso(since)}


def _same_day(value: Any, now: datetime) -> bool:
    at = _dt(value)
    return at is not None and at.astimezone(timezone.utc).date() == now.astimezone(timezone.utc).date()


def _open_run_state(run: dict[str, Any], now: datetime) -> dict[str, Any]:
    event, started = str(run.get("last_event") or ""), _dt(run.get("started_at"))
    taken = f"Orion took the next step on at {_say(run.get('created_at'))}"
    control = str(run.get("control") or "")
    if control:
        said = {"paused": "It is paused.", "cancelled": "It was cancelled and is closing."}
        return _state("held_up", f"{taken}. {said.get(control, f'It is marked {control}.')}", run.get("created_at"))
    if event == "run.started" and started:
        limit = _seconds(run.get("timeout_sec"))
        move = _dt(run.get("last_move_at"))
        moved = f" The last thing recorded from it was at {_say(move)}." if move else ""
        if (now - started).total_seconds() > limit:
            return _state("stuck", f"Stuck: a step has been running since {_say(started)}, longer than its limit of "
                                   f"{int(limit // 60)} minutes.{moved}", started)
        return _state("running", f"A step is running since {_say(started)}.{moved}", started)
    if event == "run.running":
        return _state("finishing", f"A step's work is done; the run is closing since {_say(run.get('last_event_at'))}.",
                      run.get("last_event_at"))
    if event == "run.retrying":
        return _state("retrying", f"{taken}. One try failed, and it will try again.", run.get("last_event_at"))
    # A pause is followed at once by run.waiting_resource, so the last event alone never shows it.
    paused = _dt(run.get("preempted_at"))
    if paused and event in ("run.preempted", "run.waiting_resource") and (not started or paused > started):
        return _state("queued", f"{taken}. It was paused at {_say(paused)} for a more urgent run, and has "
                                "waited for a GPU since then.", paused)
    if started:
        return _state("queued", f"{taken}. One try started at {_say(started)} and did not finish; it waits to go on.",
                      run.get("created_at"))
    why = "It waits for a free GPU." if event == "run.waiting_resource" else "It has not started yet."
    return _state("queued", f"{taken}. {why}", run.get("created_at"))


def _ended_state(outcome: Any, what: str, reason: Any, at: Any) -> dict[str, Any]:
    """A try that ended today with no step. Orion letting go is their choice, so it is not called stuck."""
    reason = _clip(reason or "no reason was recorded", 300).rstrip(".")
    if outcome == "let_go":
        return _state("let_go", f"Orion let today's step go ({reason}). {NEXT_DAY}", at)
    return _state("stuck", f"Stuck: {what} ({reason}). {NEXT_DAY}", at)


NEXT_DAY = "The next one can start after 00:00 UTC at the earliest."


def state_line(project: dict[str, Any], *, steps: Optional[list[dict[str, Any]]], runs: Optional[list[dict[str, Any]]],
               prime: dict[str, Any], folder_problem: Optional[str], now: datetime, steps_on: bool = True,
               ) -> dict[str, Any]:
    """One plain sentence about an active project, from stored facts only.

    steps and runs are this project's, newest first; None means the table could not be read.
    """
    pid = str(project.get("project_id") or "")
    if project.get("status") != "active":
        return _state("closed", f"Closed on {_say(project.get('closed_at'))}.", project.get("closed_at"))
    open_run = next((r for r in runs or [] if not r.get("terminal")), None)
    if open_run:
        return _open_run_state(open_run, now)
    if not steps_on:
        return _state("stuck", "Stuck: project steps are switched off (ORION_DIG_PROJECT_ENABLED).")
    if folder_problem:
        return _state("stuck", f"Stuck: {folder_problem}.")
    if runs is None:
        return _state("unknown", "The run tables could not be read, so this card cannot say whether a step is running.")

    # The newest run ended. Did it become a step?
    run = runs[0] if runs else None
    last_try = ""
    if run and steps is not None and not any(s.get("correlation_id") == run.get("correlation_id") for s in steps):
        ended, at = run["terminal"], _dt(run.get("last_event_at")) or _dt(run.get("updated_at"))
        # Prime keeps its record of the run open while the result is not delivered, and opens nothing new until then.
        held = next((o for o in prime["open"] if o.get("run_id") == run.get("run_id")), None)
        done = next((d for d in prime["done"] if d.get("run_id") == run.get("run_id") and d.get("outcome") != "carried"), {})
        fresh = ended == "completed" and at is not None and now - at <= CLOSE_GRACE
        if held and held.get("deliver_detail") and not fresh:
            return _state("stuck", f"Stuck: a step's turn ended ({ended}) at {_say(at)}, but its result could not be "
                                   f"recorded ({_clip(held['deliver_detail'], 300).rstrip('.')}). No new step can start "
                                   "until it is.", at)
        if fresh and not done:
            why = f" ({_clip(held['deliver_detail'], 300).rstrip('.')})" if held and held.get("deliver_detail") else ""
            return _state("finishing", f"A step's turn ended at {_say(at)}. Its result is not recorded yet{why}.", at)
        how = "finished, but its result was never recorded" if ended == "completed" else f"ended {ended}"
        what, reason = f"the last try {how} at {_say(at)}", done.get("note") or run.get("error")
        if _same_day(at, now):
            return _ended_state(done.get("outcome"), what, reason, at)
        last_try = f" Before that, {what} ({_clip(reason or 'no reason was recorded', 300).rstrip('.')})."

    # Taken on, but no run is stored for it: Hub has not answered, refused, or Orion chose a later start.
    run_ids = {r.get("run_id") for r in runs}
    for o in prime["open"]:
        if o.get("event_ref") == PROJECT_EVENT_PREFIX + pid and o.get("run_id") not in run_ids:
            took, detail = f"Orion took the next step on at {_say(o.get('taken_at'))}", _clip(o.get("order_detail"), 300)
            if o.get("order_status") in ("refused", "unavailable"):
                return _state("stuck", f"Stuck: {took}, but the order was {o['order_status']}"
                                       f"{': ' + detail if detail else ''}.", o.get("taken_at"))
            later = _dt(o.get("not_before"))
            when = f"They chose to start it after {_say(later)}." if later and later > now else "The run has not started yet."
            return _state("queued", f"{took}. {when}", o.get("taken_at"))

    if steps and _same_day(steps[0].get("closed_at"), now):
        return _state("done_today", f"A step was already closed today, at {_say(steps[0].get('closed_at'))}. {NEXT_DAY}",
                      steps[0].get("closed_at"))
    for d in prime["done"]:  # tried today without any run row: refused, let go, or expired
        if _same_day(d.get("closed_at"), now) and names_project(str(d.get("concern_id") or ""), pid) \
                and d.get("outcome") != "carried":
            return _ended_state(d.get("outcome"), "today's try ended without a step", d.get("note"), d.get("closed_at"))

    if not prime["ok"]:
        return _state("unknown", "No step is running. Orion's attention could not be read, so this card cannot say "
                                 "whether the next step is coming." + last_try)
    concern = prime["held"].get(pid) or prime["waiting"].get(pid)
    if concern and (concern["graded"] or concern["id"] in {d.get("concern_id") for d in prime["done"]}):
        # Prime refuses to take one concern on twice, and opens no other while this one is on its list.
        return _state("resting", "No step is running. Orion's concern from an earlier step is still on their list; "
                                 "the next step can come after a new one opens." + last_try, concern["at"])
    if pid in prime["held"]:
        return _state("waiting", f"Waiting for Orion to take the next step. It is one of their open concerns since "
                                 f"{_say(concern['at'])}." + last_try, concern["at"])
    if concern:
        return _state("waiting", f"Waiting for a free place among Orion's open concerns since "
                                 f"{_say(concern['at'])}." + last_try, concern["at"])
    return _state("idle", "No step is running, and it is not among Orion's open concerns now." + last_try)


# --- the cards ----------------------------------------------------------------------------------


def _run_card(run: dict[str, Any], now: datetime) -> dict[str, Any]:
    return {"run_id": run.get("run_id"), "state": None if run.get("terminal") else _open_run_state(run, now)["code"], "taken_at": _iso(run.get("created_at")), "started_at": _iso(run.get("started_at")),
            "ended": run.get("terminal"), "ended_at": _iso(run.get("last_event_at")) if run.get("terminal") else None,
            "error": _clip(run.get("error"), 300) or None}


def _step_card(step: dict[str, Any], folder: Optional[str], run: Optional[dict[str, Any]], runs_known: bool,
               ) -> dict[str, Any]:
    artifact = step.get("artifact")
    commit = _commit(folder, artifact, run) if folder and artifact else {"subject": None, "files": None, "files_total": None}
    return {
        "step_id": step.get("step_id"), "closed_at": _iso(step.get("closed_at")), "produced": step.get("produced") == 1,
        "note": step.get("note"), "commit": artifact, "commit_subject": commit["subject"], "files": commit["files"],
        "files_total": commit["files_total"], "plan_updated": step.get("plan_updated"),
        "review_verdict": step.get("review_verdict"), "review_quote": step.get("review_quote"),
        "review_refused": step.get("review_refused"), "run_id": run.get("run_id") if run else None,
        # linked: open run_id to see the turn. none: no run is stored under the step's id. unknown: not readable now.
        "turn_link": "linked" if run else ("none" if runs_known else "unknown"),
    }


def _project_of(run: dict[str, Any], owner: dict[Any, str]) -> str:
    """The project a run belongs to: the step row that names it, else its quote_ref, else the folder it works in.

    An open run has no step row yet, so the folder is what its quote_ref is checked against."""
    quoted = str(run.get("quote_ref") or "").removeprefix(QUOTE_PREFIX)
    folder = Path(str(run.get("workdir") or "")).name
    stepped = owner.get(run.get("correlation_id")) or ""
    if len({stepped, quoted, folder} - {""}) > 1 or not quoted:
        logger.warning("projects_run_project_mismatch run=%s step_project=%s quoted=%s folder=%s",
                       run.get("run_id"), stepped, quoted, folder)
    return stepped or quoted or folder


def _unclosed(run: dict[str, Any], closed_corrs: set[Any], now: datetime) -> bool:
    if not run.get("terminal") or run.get("correlation_id") in closed_corrs:
        return False
    at = _dt(run.get("last_event_at"))
    return not (run["terminal"] == "completed" and at and now - at <= CLOSE_GRACE)


def build_cards(projects: list[dict[str, Any]], steps: Optional[list[dict[str, Any]]],
                runs: Optional[list[dict[str, Any]]], prime: dict[str, Any], now: datetime,
                notes: list[str]) -> list[dict[str, Any]]:
    """Rows -> one card per project. Reads the project folders, so call it in a thread. Adds to notes."""
    cards = []
    steps_on = project_steps_enabled()
    by_corr = {r.get("correlation_id"): r for r in runs or []}
    owner = {s["correlation_id"]: s.get("project_id") for s in steps or [] if s.get("correlation_id")}
    run_project = {r.get("run_id"): _project_of(r, owner) for r in runs or []}
    listed = {p.get("project_id") for p in projects}
    if any(not r.get("terminal") and run_project[r.get("run_id")] not in listed for r in runs or []):
        notes.append("open_run_without_project")
    runs_whole = runs is not None and len(runs) < MAX_RUNS
    for p in projects:
        pid = str(p.get("project_id") or "")
        mine = None if steps is None else [s for s in steps if s.get("project_id") == pid]
        my_runs = None if runs is None else [r for r in runs if run_project[r.get("run_id")] == pid]
        folder, problem = _folder_of(p)
        step_cards = [_step_card(s, folder, by_corr.get(s.get("correlation_id")), runs_whole) for s in mine or []]
        review = next((s for s in step_cards if s["review_verdict"]), None)
        closed_corrs = {s.get("correlation_id") for s in mine or []}
        active = p.get("status") == "active"
        n_all = int(mine[0].get("n_all") or 0) if mine else 0
        whole = mine is not None and n_all <= len(mine)
        cards.append({
            "project_id": pid, "title": p.get("title"), "why": p.get("why"), "status": p.get("status"),
            "opened_at": _iso(p.get("opened_at")), "closed_at": _iso(p.get("closed_at")),
            # False: no turn of Orion's is stored as opening it (the deploy tests look like this). None: not known.
            "opened_in_turn": bool(p["opened_corr"]) if "opened_corr" in p else None,
            "state": state_line(p, steps=mine, runs=my_runs, prime=prime, folder_problem=problem, now=now,
                                steps_on=steps_on),
            "step_count": None if mine is None else n_all,
            "produced_count": None if mine is None else (int(mine[0].get("n_produced") or 0) if mine else 0),
            "review": review and {"verdict": review["review_verdict"], "quote": review["review_quote"],
                                  "at": review["closed_at"]},
            "folder_problem": problem,
            "plan": _plan(folder) if active and folder else None,
            "open_run": next((_run_card(r, now) for r in my_runs or [] if not r.get("terminal")), None),
            # Ended tries with no step row, except one whose result is still on its way. Left out when the steps cannot
            # be read or are cut: its step may be in the part not read.
            "unclosed_runs": [_run_card(r, now) for r in my_runs or [] if _unclosed(r, closed_corrs, now)][:MAX_STEPS]
            if whole else [],
            "unclosed_known": whole and runs_whole,
            "steps": step_cards,
        })
    return cards


async def _optional(conn: Any, notes: list[str], note: str, sql: str, *args: Any) -> Optional[list[Any]]:
    """Rows, or None plus a note when the table or a column is missing."""
    try:
        return list(await conn.fetch(sql, *args))
    except _SCHEMA_ERRORS as exc:
        logger.warning("projects_schema_missing note=%s error=%s", note, exc)
        notes.append(note)
        return None


@router.get("")
async def list_projects(request: Request) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    now = _now()
    notes: list[str] = []
    steps = runs = None
    try:
        async with pool.acquire() as conn:
            rows = await _optional(conn, notes, "orion_project_unavailable", _PROJECTS_SQL, MAX_PROJECTS)
            projects = [_row(r) for r in rows or []]
            if projects:
                ids = [p["project_id"] for p in projects]
                step_rows = await _optional(conn, notes, "orion_project_step_unavailable", _STEPS_SQL, ids, MAX_STEPS)
                steps = None if step_rows is None else [_row(r) for r in step_rows]
                run_rows = await _optional(conn, notes, "durable_runs_unavailable", _RUNS_SQL, MAX_RUNS, _RUN_EVENTS)
                runs = None if run_rows is None else [dict(r) for r in run_rows]
                for r in runs or []:
                    if not r["terminal"] and r["turn_id"]:
                        move = await _optional(conn, notes, "orion_turn_step_unavailable", _LAST_MOVE_SQL, r["turn_id"])
                        r["last_move_at"] = move[0]["at"] if move else None
        prime = await _read_prime(now) if projects else parse_prime(None, None, None, now)
        cards = await asyncio.to_thread(build_cards, projects, steps, runs, prime, now, notes)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("projects_list_failed error=%s", exc)
        raise HTTPException(status_code=503, detail="projects_unavailable") from exc
    return {"ok": True, "generated_at": now.isoformat(), "projects": cards,
            "active": sum(1 for c in cards if c["status"] == "active"), "shown_cap": MAX_PROJECTS,
            "steps_cap": MAX_STEPS, "notes": notes}


# --- one step's turn ----------------------------------------------------------------------------

_RISK_RE = re.compile(r" ⚠ context (?:risk|critical) \([^)]*\)$")  # orion/fcc/context_budget.py
_LEAD_RE = re.compile(r"^\[\d+\] ?(?:(?:assistant|user|result): )?(?:tool_use )?")
_RESULT_RE = re.compile(r"^tool_result(?P<bad> \[error\])?(?: \((?P<chars>\d+) chars\))?:? ?")


def _turn_step(row: dict[str, Any]) -> dict[str, Any]:
    kind = str(row.get("kind") or "")
    text = _RISK_RE.sub("", str(row.get("summary") or ""), count=1)
    text = _LEAD_RE.sub("", text, count=1)
    # Tool arguments below a fixed depth are stored as this marker (issue #5239): a hole, not content.
    text = text.replace("<max-depth>", "(not recorded)")
    result = _RESULT_RE.match(text) if kind == "user" else None
    if result:
        text = text[result.end():]
    # A user row with no tool result is the harness (or the turn) speaking to Orion, not a tool.
    what = {"user": "answer" if result else "told", "assistant": "said", "result": "end"}.get(kind, "tool")
    return {"index": row.get("step_index"), "what": what,
            "text": _clip(text, TURN_STEP_CHARS) or "(no text recorded)", "error": bool(result and result["bad"]),
            "chars": int(result["chars"]) if result and result["chars"] else None, "at": _iso(row.get("recorded_at"))}


async def _turn(conn: Any, notes: list[str], turn_id: str, started_at: Any) -> dict[str, Any]:
    rows = await _optional(conn, notes, "orion_turn_step_unavailable", _TURN_STEPS_SQL, turn_id, _NOISE_KINDS,
                           MAX_TURN_STEPS)
    recorded = readable = None
    if rows:
        recorded, readable = int(rows[0]["recorded"]), int(rows[0]["readable"])
    elif rows is not None:
        recorded, readable = int(await conn.fetchval(_TURN_COUNT_SQL, turn_id) or 0), 0
    reply_rows = await _optional(conn, notes, "harness_turn_trace_unavailable", _REPLY_SQL, turn_id)
    reply = next((dict(r) for r in reply_rows or [] if (r["text"] or "").strip()), None)
    return {
        "turn_id": turn_id, "started_at": _iso(started_at), "recorded": recorded, "readable": readable,
        "steps": [_turn_step(dict(r)) for r in reversed(rows or [])],
        "reply": reply and {"text": reply["text"], "chars": reply["chars"], "at": _iso(reply["updated_at"])},
    }


@router.get("/runs/{run_id}")
async def project_run(run_id: str, request: Request) -> dict[str, Any]:
    if not RUN_ID_RE.fullmatch(run_id):
        raise HTTPException(status_code=404, detail="not_a_project_run")
    pool = ask_routes._pool(request)
    notes: list[str] = []
    try:
        async with pool.acquire() as conn:
            found = await _optional(conn, notes, "durable_runs_unavailable", _RUN_SQL, run_id)
            if found is not None and not found:
                raise HTTPException(status_code=404, detail="not_a_project_run")
            run = dict(found[0]) if found else {}
            turn_rows = await _optional(conn, notes, "durable_runs_unavailable", _TURNS_SQL, run_id, MAX_TURNS + 1)
            turns = [await _turn(conn, notes, r["turn_id"], r["started_at"]) for r in (turn_rows or [])[:MAX_TURNS]]
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("project_run_failed run=%s error=%s", run_id, exc)
        raise HTTPException(status_code=503, detail="projects_unavailable") from exc
    return {"ok": True, "run_id": run_id, "running": bool(run) and not run.get("terminal"), "ended": run.get("terminal"),
            "turns": turns, "more_turns": len(turn_rows or []) > MAX_TURNS, "turns_cap": MAX_TURNS,
            "steps_cap": MAX_TURN_STEPS, "step_chars_cap": TURN_STEP_CHARS, "reply_chars_cap": REPLY_CHARS,
            "notes": sorted(set(notes))}
