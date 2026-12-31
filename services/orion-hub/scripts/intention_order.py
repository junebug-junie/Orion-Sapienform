"""Intentions Prime takes on: the order and the delivery (choice-as-EFE Step -1, orion/schemas/intention.py).

Hub never decides that Orion takes something on. Prime (orion-mind) does, with its ``take_on`` move, and calls here:

``POST /api/intention/run``     IntentionOrderV1   -> IntentionOrderResultV1
``POST /api/intention/deliver`` IntentionDeliverV1 -> IntentionDeliverResultV1

Order. Hub picks the adapter by the concern's ``event_ref`` prefix (orion/prime/intention.py ``ADAPTERS``; none claims it:
the general one, ``own_choice``), reads the source rows with it (read-only SQL; the general one reads none and uses the
words on the order), lets it build the turn's task, and submits ONE durable run: workflow
``intention.carry``, admission on the agent lane with ``deadline_at`` = the adapter's horizon (the binding family's
window ``latest``). Answers (always HTTP 200, 422 only for an invalid body): ``submitted``, ``exists`` (the run id is
already in the registry), ``refused`` (the adapter refused, too close to the horizon, or durable-runs
answered 4xx), ``unavailable`` (no Postgres pool, a read failed, durable-runs down or 5xx: Prime sends it again).

Delivery (route ``chat_thread``). Hub reads the completed run's reply (``GET /runs/{run_id}`` harness_steps) and:

1. tries ONE live send into the originating thread through outreach (``offer_message(session_id=...)``) after the
   body economy admits it (door ``intention``): quiet hours, the shared daily cap, recent chat and strain all apply,
   and a sent message counts on the cap. A send writes the thread's history itself.
2. when the send is held for a timing reason (anything but ``CONTENT_REFUSALS``: quiet hours, the cap, the economy),
   writes the reply into that thread's history anyway (``record_in_thread``): it is there when Juniper opens that
   chat (acceptance S-1.6). When outreach's CONTENT guards refuse it (a PASS, an ungrounded internal-signal claim,
   empty text), nothing is written and the answer is ``failed``: a guard's refusal is never bypassed.

Either way the answer is ``published``, not proof: Prime asks again, and only a ``chat_history_log`` row with this
intention's correlation id in that session (``already_delivered``) closes its act 1. A repeat call after a publish
never sends or writes again (in-process memo; after a restart the row, or ``already_told`` for the ping, stops it).
``notes_only`` is delivered only when the carry brief's source is ``project_step``: Hub writes ``orion_project_step``
on the same asyncpg pool the adapter used to fetch the project (``memory_pg_pool`` / ``RECALL_PG_DSN``), from git
HEAD before the order and HEAD after the run, and answers ``already_delivered`` with no chat ping. The step row is
the proof. A missing ``head_before_ok`` is an unread before-HEAD, not a successful capture. An after-HEAD git error
does not close the step as "no lasting trace". Before that order, Hub reads ``GET /temporal-self/now?organ=projects``
and records the use. The now often cites nothing for this project (the organ's own steps are filtered, and only
``project_step`` emits ``project:<id>``). So Hub always adds the last 1–3
``orion_project_step`` rows as "Already lived (project ledger):". A failed now read never refuses the order.
Hub also reads PLAN.md from the project folder (orion/dig/project_plan.py) and shows it, or says plainly that there is
none. Every 5th step is told to start with a review and leave REVIEW.json. At delivery Hub compares the file names in
the commits before and after: a step that changed only the plan closes produced=0 ("plan only"), and a step that
changed work but not the plan is marked, so the next prompt says the plan is behind. A review the prompt asked for is stored only when
its quote is in the project's why and its commits can be read; otherwise the row says why it was refused.
``next_letter`` (an attention win, a promise made outside a chat with Juniper, or a general take-on) stores the reply in ``orion_letter_input`` and answers ``already_delivered``. That row is
the proof: the act does not wait for the letter. orion-durable-runs shows it to the next daily letter and marks which one
used it. No chat ping. A reply that is nothing but the word PASS is not
stored: the answer is ``failed``. ``chore_pr`` reads the carry reply: a pull request URL moves the card to
review, a ``BLOCKED:`` line sends one email and moves the card to blocked, and anything else leaves the card
working. A chore order also writes Orion's rank (``record_orion_rank``). A failed rank write does not refuse
the order.

A fix picked from a daily letter (``letter_chore``, route ``letter_chore_pr``) is started through Cortex
(scripts/cortex_kickoff.py), not straight at orion-durable-runs. The registry is still asked first, so a re-sent order
follows the run that exists. Its state, its events and the check that the whole letter was read are in
scripts/letter_chore_desk.py. The desk itself sends no email. Prime's gate tells Juniper about it as about every take-on.

The live check of that fix once it is merged (``letter_verify``, route ``letter_verify_chat``) starts through Cortex too, at
system priority, and reports into Juniper's chat like ``chat_thread``. Its start is told there once, under its own
correlation id. Its verdict is worked out and stored (scripts/letter_verify_desk.py) only after the reply's
``chat_history_log`` row exists, so a reply a content guard refused leaves no verdict from this path.
Every accepted take-on, whatever its adapter and however it starts, ends in ``IntentionDesk._accepted``.
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from fastapi import APIRouter

from orion.chores.board import ORION_KEY, PROGRESS_KEY, dump_order, order_from_raw
from orion.chores import letter_chore, letter_verify
from orion.chores.now_read import read_chore_now
from orion.chores.turn import (
    apply_reply,
    blocker_email,
    delivery_detail,
    denver_day,
    dump_progress,
    issue_number,
    mark_emailed,
    mark_rank_event,
    progress_from_raw,
    read_carry_reply,
    repo_name,
    unwritten_taken,
)
from orion.dig.project import (
    LEDGER_SQL,
    PROJECTS_ROOT_ENV,
    AsyncpgProjectStore,
    ProjectError,
    StepReview,
    close_project_step,
    judge_step,
    git_head,
    git_head_status,
    projects_root,
    read_commit_info,
    resolve_before_head,
)
from orion.dig.project_plan import (
    changed_names,
    plan_block,
    read_plan,
    read_review,
    review_block,
    review_due,
    stop_block,
)
from orion.dig.project_now import read_project_now
from orion.prime.gate import run_found
from orion.prime.intention import WAITING_PREFIX, MIN_RUN_ROOM_SEC, OBJECT_PREFIX, adapter_for, carry_prompt
from orion.prime.intention_sources import letter_chore as letter_adapter
from orion.prime.intention_sources import letter_verify as check_adapter
from orion.prime.intention_sources import own_choice as own_choice_adapter
from orion.prime.intention_sources import project_choice as project_choice_adapter
from orion.prime.intention_sources import project_step as project_step_adapter
from orion.projects.hecate_session import plan_has_next_step
from orion.prime.intention_sources.chore import record_orion_rank
from orion.schemas.prime_gate import PrimeGateAnswerV1
from orion.schemas.intention import (
    INTENTION_CARRY_STEP_KEY,
    INTENTION_CARRY_TAG,
    INTENTION_CARRY_WORKFLOW,
    INTENTION_DELIVER_PATH,
    INTENTION_READS_FOUND,
    INTENTION_ORDER_PATH,
    IntentionCarryBriefV1,
    IntentionDeliverResultV1,
    IntentionDeliverV1,
    IntentionOrderResultV1,
    IntentionOrderV1,
    IntentionSourceV1,
)
from scripts.chore_events import write_chore_event
from scripts.endogenous_outreach import pass_shape
from scripts.letter_chore_desk import LetterChoreInvalid, LetterChoreUnavailable, fetch_letter
from scripts.orion_day_order import DurableUnavailable

logger = logging.getLogger("orion-hub.intention_order")
# A run's window ends at its first terminal line (#4714 review: later lines must not stretch it).
_TERMINAL_RUN_EVENTS = frozenset({"run.completed", "run.failed", "run.abandon_acked"})

DETAIL_MAX_CHARS = 500
DOOR = "intention"
# A hecate session's 150-minute step cutoff is much tighter than MIN_RUN_ROOM_SEC (7200 s).
# Require at least IntentionOrderV1's minimum 60 s timeout before the cutoff; clamp timeout_sec to fit.
MIN_HECATE_STEP_ROOM_SEC = 60.0


# undefined_column, undefined_table, insufficient_privilege
_REPAIRED_WHILE_WAITING = frozenset({"42703", "42P01", "42501"})


def _step_close_is_programming_error(exc: BaseException) -> bool:
    """Code/bind bugs must fail closed. Outages (pool down, git, network) stay unavailable.

    asyncpg.DataError on a bad closed_at bind is the live case that motivated this split
    (PR #4526 Q1): unavailable would re-order until the concern horizon.
    """
    if isinstance(exc, (TypeError, ValueError, AttributeError)):
        return True
    code = str(getattr(exc, "sqlstate", None) or "")
    # A missing column, missing table or missing grant is repaired by a migration or a GRANT while the step waits,
    # and the retry then lands the row. Prime asks at most once a minute, until the step's deadline (PR #5271).
    if code in _REPAIRED_WHILE_WAITING:
        return False
    # SQLSTATE class 22: Postgres refused the value itself. Class 42: the statement is wrong. Neither heals by waiting.
    if code.startswith(("22", "42")):
        return True
    # Match by name so tests need no asyncpg import; live Hub raises asyncpg.exceptions.DataError.
    return type(exc).__name__ in {"DataError", "InterfaceError", "InternalClientError"}


def _parse_ts(value: Any) -> Optional[datetime]:
    """An ISO string or datetime as an aware UTC datetime, or None when unread."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
# A repeat delivery keeps the first row. The SELECT after it is the proof.
LETTER_INPUT_INSERT_SQL = (
    "INSERT INTO orion_letter_input (correlation_id, source, ref, about_ref, tool_calls, reply_text, stored_at) "
    "VALUES ($1, $2, $3, $4, $5, $6, $7) ON CONFLICT (correlation_id) DO NOTHING")
# What the run did, from its turns' recorded steps. A run that was cut short tries again in a new turn, which may only write up
# what the first one found, so every turn of the run counts. Finding or listing tools is not a look at anything.
RUN_TOOLS_SQL = """
WITH last AS (SELECT $1::text AS id),
     turns AS (SELECT id FROM last UNION
               SELECT payload->'detail'->>'step_correlation_id' FROM durable_resource_events
                WHERE run_id = $2 AND event = 'run.started' AND payload->'detail'->>'step_correlation_id' <> '')
SELECT (SELECT count(*) FROM turns) AS turns,
       (SELECT count(*) FROM orion_turn_step s JOIN last ON s.correlation_id = last.id) AS last_steps,
       (SELECT count(DISTINCT b->>'id') FROM turns JOIN orion_turn_step s ON s.correlation_id = turns.id
          CROSS JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(s.step #> '{raw,message,content}') = 'array'
                                                       THEN s.step #> '{raw,message,content}' ELSE '[]'::jsonb END) b
         WHERE b->>'type' = 'tool_use' AND b->>'name' NOT IN ('ToolSearch', 'TodoWrite')) AS tools
"""
LETTER_INPUT_STORED_SQL = "SELECT tool_calls FROM orion_letter_input WHERE correlation_id = $1"
DELIVERED_SQL = "SELECT 1 FROM chat_history_log WHERE correlation_id = $1 AND session_id = $2 LIMIT 1"
FAILED_RUN = frozenset({"failed", "cancelled", "abandoned"})
# Outreach reasons that refuse the reply's CONTENT (endogenous_outreach.offer_message): never written into the
# thread. Every other reason (quiet hours, the cap, recent chat, the economy, strain ...) only means "not now".
CONTENT_REFUSALS = frozenset({"orion_passed", "named_ungrounded_signal", "empty_generation", "no_why_juniper"})
_QUOTE_PREFIX = "orion_project:"
# IntentionCarryBriefV1.prompt allows 20000 characters. The plan may use what the rest of the prompt leaves.
PROMPT_ROOM = 19500
# A refused step's note with its window is about 200 characters; 180 cut the window's end off (issue #5000).
LEDGER_LINE_MAX = 320


def _project_id_from_quote(quote_ref: Any) -> str:
    ref = str(quote_ref or "")
    return ref[len(_QUOTE_PREFIX):].strip() if ref.startswith(_QUOTE_PREFIX) else ""


def _merge_carry(remembered: Optional[dict[str, Any]], live: Any) -> dict[str, Any]:
    facts = dict(remembered or {})
    if isinstance(live, dict):
        for key, value in live.items():
            if value not in (None, ""):
                facts[key] = value
    return facts


def _clip(text: Any) -> str:
    return str(text or "")[:DETAIL_MAX_CHARS]


def captured_before_ok(facts: Mapping[str, Any]) -> bool:
    """Whether the before-HEAD on a project step was actually read.

    A missing ``head_before_ok`` is unknown. It must not default to a successful capture:
    that would credit a later HEAD to a step whose start was never seen.
    """
    if "head_before_ok" not in facts:
        return False
    return bool(facts.get("head_before_ok"))


def _ledger_line(row: Any) -> str:
    if not isinstance(row, Mapping):
        return ""
    closed = _parse_ts(row.get("closed_at"))
    try:
        produced = int(row.get("produced") or 0)
    except (TypeError, ValueError):
        produced = 0
    artifact = " ".join(str(row.get("artifact") or "").split())
    note = " ".join(str(row.get("note") or "").split())
    bits = [f"step closed {closed:%Y-%m-%d %H:%MZ}" if closed else "step closed at an unread time",
            f"produced {produced}"]
    if artifact:
        bits.append(f"artifact {artifact[:12]}")
    if row.get("plan_updated") is False:
        bits.append("plan not updated")
    if row.get("review_verdict"):
        bits.append(f"your review said {row.get('review_verdict')} (your own judgement, not checked)")
    elif row.get("review_refused"):
        bits.append(f"review not recorded: {' '.join(str(row.get('review_refused')).split())[:90]}")
    if note:
        bits.append(note)
    return "; ".join(bits)


def _plan_is_behind(rows: Any) -> bool:
    """The newest step whose changed files were read changed work but not the plan."""
    for row in rows or []:
        if isinstance(row.get("plan_updated"), bool):
            return not row["plan_updated"]
    return False


def lived_source_name(summary: Optional[dict]) -> Optional[str]:
    """``now_cites`` when the now cited this project (the step table is shown as well), ``ledger`` when
    only the step table had something, or None (``none``) when neither was handed. None is omitted on the brief.
    """
    if not isinstance(summary, dict):
        return None
    cites = [c for c in (summary.get("cites") or []) if str(c).strip()]
    if cites:
        return "now_cites"
    ledger = summary.get("ledger")
    if isinstance(ledger, dict) and not ledger.get("unread"):
        lines = [x for x in (ledger.get("lines") or []) if str(x).strip()]
        if lines:
            return "ledger"
    lived = [x for x in (summary.get("lived") or []) if str(x).strip()]
    if lived:
        return "now_cites"
    return None


def already_lived_block(summary: Optional[dict]) -> str:
    """Lines for the carry prompt from a projects-now read, plus the step ledger."""
    if not isinstance(summary, dict):
        return ""
    lines: list[str] = []
    for raw in summary.get("lived") or []:
        text = " ".join(str(raw).split())
        if text:
            lines.append(text[:180])
    if summary.get("unread") and not lines:
        now_part = "\n\nAlready lived (projects now): could not be read."
    elif not lines:
        now_part = "\n\nAlready lived (projects now): none."
    else:
        body = "\n".join(f"- {line}" for line in lines[:3])
        now_part = f"\n\nAlready lived (projects now):\n{body}"
    ledger = summary.get("ledger")
    if not isinstance(ledger, dict):
        return now_part
    if ledger.get("unread"):
        return now_part + "\n\nAlready lived (project ledger): could not be read."
    ledger_lines: list[str] = []
    for raw in ledger.get("lines") or []:
        text = " ".join(str(raw).split())
        if text:
            ledger_lines.append(text[:LEDGER_LINE_MAX])
    if not ledger_lines:
        return now_part
    body = "\n".join(f"- {line}" for line in ledger_lines[:3])
    return now_part + f"\n\nAlready lived (project ledger):\n{body}"


def warn_projects_root_mismatch() -> None:
    """Log when Hub's ORION_PROJECTS_ROOT is not the path the step adapter checks."""
    raw = (os.environ.get(PROJECTS_ROOT_ENV) or "").strip()
    used = projects_root()
    if not raw:
        logger.warning(
            "ORION_PROJECTS_ROOT is unset in this process; the project step adapter uses %s",
            used,
        )
        return
    try:
        got = Path(raw).resolve()
    except OSError:
        logger.warning(
            "projects_root_mismatch env %s=%r is not a path; adapter uses %s",
            PROJECTS_ROOT_ENV, raw, used,
        )
        return
    if got != used:
        logger.warning(
            "projects_root_mismatch env %s=%s adapter projects_root=%s",
            PROJECTS_ROOT_ENV, raw, used,
        )


def _within_act(order: IntentionOrderV1, src: IntentionSourceV1) -> IntentionSourceV1:
    """The source with a deadline no later than Prime's own act can wait for, when the order names one."""
    if order.horizon_at is None or src.horizon_at <= order.horizon_at:
        return src
    return src.model_copy(update={"horizon_at": order.horizon_at})


def _contract_words(exc: ValueError) -> str:
    """Which fields broke and how, never their values: pydantic quotes its input, and this input is a letter's task."""
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return type(exc).__name__
    return "; ".join(f"{'.'.join(map(str, e.get('loc') or ())) or '-'}: {e.get('type')}" for e in errors())[:300]


TOO_LATE = "the order waited too long in Hub, so no run was started: send it again"


class IntentionDesk:
    def __init__(self, *, pool_provider: Callable[[], Any], durable: Any,
                 outreach_provider: Callable[[], Any], clock: Callable[[], datetime] | None = None,
                 project_store: Any = None, head_reader: Callable[[str], Optional[str]] | None = None,
                 durable_runs_url: str = "", now_reader: Callable[..., Any] | None = None,
                 chore_redis_provider: Callable[[], Any] | None = None,
                 notify_provider: Callable[[], Any] | None = None,
                 chore_event_writer: Callable[..., bool] | None = None,
                 session_starter: Callable[..., Any] | None = None,
                 letter_desk: Any = None, cortex_kickoff: Callable[..., Any] | None = None,
                 gate_provider: Callable[[], Any] | None = None) -> None:
        # scripts/prime_gate.py: the record and the email of every take-on. None: neither, and every order goes as before.
        self._gate_provider = gate_provider
        self._letter_desk = letter_desk
        self._cortex_kickoff = cortex_kickoff
        self._pool_provider = pool_provider
        self.durable = durable
        self._outreach_provider = outreach_provider
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._durable_runs_url = str(durable_runs_url or "").strip()
        self._now_reader = now_reader or read_project_now
        self._chore_redis_provider = chore_redis_provider
        self._notify_provider = notify_provider
        self._chore_event_writer = chore_event_writer
        self._session_starter = session_starter
        self._locks: dict[str, asyncio.Lock] = {}
        # run_id -> the ``published`` answer already given (no second send or write in this process).
        self._published: dict[str, IntentionDeliverResultV1] = {}
        # run_id -> project_step facts captured at order (source, workdir, quote_ref, head_before).
        # The durable copy is the carry brief, returned on GET /runs as ``carry``. This map covers the
        # same process if that view is missing.
        self._carry_facts: dict[str, dict[str, Any]] = {}
        self._project_store = project_store
        self._head_reader = head_reader or git_head

    def _lock_for(self, concern_id: str) -> asyncio.Lock:
        lock = self._locks.get(concern_id)
        if lock is None:
            lock = self._locks[concern_id] = asyncio.Lock()
        return lock

    # --- order -------------------------------------------------------------------------------------------------

    async def order(self, order: IntentionOrderV1) -> IntentionOrderResultV1:
        gate = self._gate_provider() if self._gate_provider is not None else None
        # Prime's own record says that another general take-on may still be running: it waits, and Prime sends it again.
        waits = order.gate.waits_for if order.gate is not None else None
        async with self._lock_for(order.concern_id):
            if gate is not None and await gate.stopped(order):
                result = self._result(order, "refused", detail="Juniper stopped it")
            elif waits:
                result = self._result(order, "unavailable", detail=f"{WAITING_PREFIX}{waits}")
            else:
                result = await self._order_locked(order)
            if gate is not None and result.detail == TOO_LATE:
                # Prime stopped waiting for this answer and may have let the act go. It sends the order again when it still wants it.
                if order.gate is not None:
                    result = result.model_copy(update={"gate": PrimeGateAnswerV1(stored=False, detail=TOO_LATE)})
            elif gate is not None:
                # After the answer, on every path that has one: ``_accepted`` alone would miss a run whose first answer was
                # lost, an act that waits, and one that was refused. It never raises and never changes the answer.
                told = await gate.record_take_on(order, result, waiting=self._held(waits, result))
                if order.gate is not None:
                    result = result.model_copy(update={"gate": told})
        logger.info("intention_order concern=%s run=%s act=%s status=%s detail=%s", order.concern_id, result.run_id,
                    order.prime_act_id, result.status, (result.detail or "")[:200])
        return result

    @staticmethod
    def _held(waits: Optional[str], result: IntentionOrderResultV1) -> Optional[str]:
        """What a held order waits for, or None: another take-on, or hecate (its week's budget, its heat, its waking up)."""
        if waits or result.status != "unavailable":
            return waits
        return result.detail if result.source == "project_step" and "hecate" in (result.detail or "") else None

    def _result(self, order: IntentionOrderV1, status: str, *, detail: Optional[str] = None,
                src: Optional[IntentionSourceV1] = None) -> IntentionOrderResultV1:
        return IntentionOrderResultV1(
            concern_id=order.concern_id, run_id=order.run_id if status in ("submitted", "exists") else None,
            status=status, detail=_clip(detail) if detail else None,
            **({"source": src.source, "horizon_at": src.horizon_at, "route": src.route,
                "route_target": src.route_target} if src is not None else {}))

    async def _read_source(self, order: IntentionOrderV1, adapter: Any) -> IntentionSourceV1 | IntentionOrderResultV1:
        """The adapter's source, or the answer that stops an order for a run that does not exist yet."""
        if adapter is own_choice_adapter:
            row: Any = {"concern_text": order.concern_text, "for_need": order.for_need}  # nothing to read: Orion looks the source up themselves
        elif adapter is check_adapter:
            if self._letter_desk is None or self._outreach_provider() is None:
                return self._result(order, "unavailable", detail="the letter check is not wired in this Hub yet")
            try:  # Hub's own rows, not a table read here
                row = await self._letter_desk.verify.row(
                    order.event_ref, lambda: self._outreach_provider().juniper_session_id())
            except Exception as exc:  # noqa: BLE001 -- DB down, or no chat yet
                return self._result(order, "unavailable", detail=f"store: {type(exc).__name__}: {exc}")
        else:
            pool = self._pool_provider()
            if pool is None:
                return self._result(order, "unavailable", detail="postgres_pool_unavailable")
            try:
                async with pool.acquire() as conn:
                    # A letter's row is read here, not in the adapter: Prime imports the adapters and may not read letters.
                    fetch = fetch_letter if adapter is letter_adapter else adapter.fetch
                    row = await fetch(conn, order.event_ref)
            except Exception as exc:  # noqa: BLE001 -- DB down
                return self._result(order, "unavailable", detail=f"store: {type(exc).__name__}: {exc}")
        src = adapter.adapt(order.event_ref, row, why=order.why, now=self._clock())
        if isinstance(src, str):
            return self._result(order, "refused", detail=src)
        return _within_act(order, src)

    async def _follow_run(self, order: IntentionOrderV1, adapter: Any,
                          read: IntentionSourceV1 | IntentionOrderResultV1, existing: Any) -> IntentionOrderResultV1:
        """``exists``, with the route and deadline the run was ordered with. The run says both itself (its ``carry`` view); an
        orion-durable-runs from before it did is answered from the adapter, when the adapter still can."""
        if adapter.SOURCE == letter_verify.SOURCE and isinstance(read, IntentionOrderResultV1) and read.status == "unavailable":
            return read  # its start is stored and told here, once: not while Hub cannot do either. Prime asks again.
        view = existing if isinstance(existing, Mapping) else {}
        carry = view.get("carry") if isinstance(view.get("carry"), Mapping) else {}
        src = read if isinstance(read, IntentionSourceV1) else None
        route = carry.get("route") or (src.route if src is not None else None)
        target = carry.get("route_target") or (src.route_target if src is not None and src.route == route else None)
        if route is None or (target is None and route not in ("next_letter", "notes_only")):
            # Prime cannot deliver without it. Asked again; never refused, the run is real.
            return self._result(order, "unavailable", detail="the run exists and does not say where its reply goes "
                                f"({getattr(read, 'detail', None) or 'no detail'})")
        # The run keeps the deadline it was first ordered with: a re-send must not move it. A chore has no order_horizon:
        # Prime's act still uses the concern's own 24 h, and the two hours stay the timeout.
        ordered_at = _parse_ts(view.get("created_at"))
        count = getattr(adapter, "order_horizon", None) or getattr(adapter, "ordered_horizon", None)
        horizon = _parse_ts(carry.get("horizon_at"))
        if horizon is None and ordered_at is not None and count is not None:
            horizon = count(ordered_at)
        if horizon is None and src is not None:
            horizon = src.horizon_at
        if horizon is not None and order.horizon_at is not None:
            horizon = min(horizon, order.horizon_at)
        if adapter.SOURCE == "chore":
            await self._record_chore_rank(order)
        if adapter.SOURCE == letter_chore.SOURCE and self._letter_desk is not None:
            await self._letter_desk.taken(order, target, at=ordered_at)
        if adapter.SOURCE == letter_verify.SOURCE and self._letter_desk is not None:
            await self._check_started(order, route, target, at=ordered_at)
        if src is None:
            logger.info("intention_order_followed_run run=%s adapter_said=%s", order.run_id, (read.detail or read.status)[:200])
        return IntentionOrderResultV1(
            concern_id=order.concern_id, run_id=order.run_id, status="exists", source=adapter.SOURCE, horizon_at=horizon,
            route=route, route_target=target)

    async def _order_locked(self, order: IntentionOrderV1) -> IntentionOrderResultV1:
        adapter = adapter_for(order.event_ref)
        try:
            # Before anything may refuse: a re-sent order for a run that already exists must follow it (review m3). Prime
            # sends an order again when its answer was lost, and a refusal then would throw the finished reply away.
            existing = await self.durable.get_run(order.run_id)
        except DurableUnavailable as exc:
            return self._result(order, "unavailable", detail=f"durable_runs: {exc}")
        read = await self._read_source(order, adapter)
        if existing is not None:
            return await self._follow_run(order, adapter, read, existing)
        if isinstance(read, IntentionOrderResultV1):
            return read
        src = read
        if self._clock() >= src.horizon_at - timedelta(seconds=MIN_RUN_ROOM_SEC):
            return self._result(order, "refused", src=src,
                                detail=f"the concern's horizon ({src.horizon_at.isoformat()}) leaves no room for a run")
        if src.source in letter_chore.SOURCES:
            return await self._order_letter(order, src)
        if src.source == "chore":
            read_chore_now(self._durable_runs_url, issue=int(src.route_target or 0),
                           citing_ref=f"correlation:{order.correlation_id}")
        hecate_session_id: Optional[str] = None
        if src.source == "project_step" and src.needs_hecate:
            pid = _project_id_from_quote(src.quote_ref) or project_step_adapter.project_id(order.event_ref)
            sess_res = await self._start_hecate_session(order, pid)
            sess_status = str(sess_res.get("status") or "unavailable")
            sess_detail = sess_res.get("detail")
            if sess_status == "refused":
                return self._result(order, "refused", src=src, detail=sess_detail or "hecate session refused")
            if sess_status == "unavailable":
                return self._result(order, "unavailable", src=src, detail=sess_detail or "hecate session unavailable")
            hecate_session_id = str(sess_res.get("session_id") or "") or None
            sess_state = str(sess_res.get("state") or "")
            if sess_state != "running":
                return self._result(
                    order, "unavailable", src=src,
                    detail=f"hecate session {hecate_session_id or '-'} is {sess_state or 'waking'}; "
                           "waiting for hecate heartbeat and agent-deep readiness",
                )
            cutoff = _parse_ts(sess_res.get("step_cutoff_at"))
            if cutoff is not None:
                remaining_sec = (cutoff - self._clock()).total_seconds()
                if remaining_sec < MIN_HECATE_STEP_ROOM_SEC:
                    return self._result(
                        order, "refused", src=src,
                        detail=f"hecate session {hecate_session_id} past 150-minute step cutoff",
                    )
                if cutoff < src.horizon_at:
                    src = src.model_copy(update={"horizon_at": cutoff})
                if remaining_sec < order.timeout_sec:
                    order = order.model_copy(update={"timeout_sec": max(MIN_HECATE_STEP_ROOM_SEC, remaining_sec)})
        head_before, head_ok = self._remember_project_step(order, src)
        lived = self._read_project_now(order, src)
        if src.source == "project_step":
            warn_projects_root_mismatch()
            # Always, not only when the now cites nothing: the now hides this organ's own steps.
            pid = _project_id_from_quote(src.quote_ref) or project_step_adapter.project_id(order.event_ref)
            ledger = await self._project_ledger(pid)
            base = lived if isinstance(lived, dict) else {"lived": [], "unread": True}
            lived = {**base, "ledger": ledger}
            closed = ledger.get("closed_steps")
            step = review_due(closed) if closed is not None else None
            # What this prompt really asked (0 = no review), so the close never marks a step for skipping one.
            self._carry_facts.setdefault(order.run_id, {})["review_step"] = step or 0
            review = stop_block(pid) if ledger.get("last_verdict") == "stop" else ""
            if step is not None:
                review += review_block(step, pid)
            src = with_project_context(
                order, src, lived, plan=read_plan(src.workdir), behind=bool(ledger.get("plan_behind")),
                review=review)
        try:
            request = build_carry_request(
                order, src, head_before=head_before, head_before_ok=head_ok, lived=lived)
        except ValueError as exc:
            # The contract refuses it (a project's why of 17000 characters, say). The same order would fail again.
            said = _contract_words(exc) if src.route == "next_letter" else exc  # that prompt quotes Orion's own words
            return self._result(order, "refused", detail=f"the order does not fit its contract: {said}")
        if self._too_late(order):
            return self._result(order, "unavailable", detail=TOO_LATE)
        try:
            status, body = await self.durable.submit(request.model_dump(mode="json"))
        except DurableUnavailable as exc:
            return self._result(order, "unavailable", detail=f"durable_runs: {exc}")
        if status == 409:
            if src.source == "chore":
                await self._record_chore_rank(order)
            return self._result(order, "exists", src=src, detail=body or "http_409")
        if status >= 500 or status == 422:
            # 422: an orion-durable-runs older than this contract (deploy-order window): try again, never lose it.
            return self._result(order, "unavailable", detail=f"http_{status}: {body}")
        if status >= 400:
            return self._result(order, "refused", detail=f"http_{status}: {body}")
        if hecate_session_id:
            await self._attach_hecate_session_run(hecate_session_id, order.run_id)
        if src.source == "chore":
            await self._record_chore_rank(order)
        return self._accepted(order, src, via="durable")

    def _too_late(self, order: IntentionOrderV1) -> bool:
        """Asked last, right before the run would start: the order waited here for its lock, the store or a read, and Prime
        may have ended the take-on since. Nothing is lost: when Prime still wants it, it sends the order again."""
        return order.start_by is not None and self._clock() > order.start_by

    def _accepted(self, order: IntentionOrderV1, src: IntentionSourceV1, *, via: str) -> IntentionOrderResultV1:
        """The ONE place a take-on is accepted: its run was just started, on either path. Called once per run by the order
        that started it; a re-sent order answers ``exists`` and does not pass here. So when the answer to the starting
        call was lost, the run lives and this never ran for it. The gate therefore records in ``order``, which sees every answer."""
        logger.info("intention_submitted run=%s corr=%s source=%s horizon=%s route=%s via=%s", order.run_id,
                    order.correlation_id, src.source, src.horizon_at.isoformat(), src.route, via)
        return self._result(order, "submitted", src=src)

    async def _order_letter(self, order: IntentionOrderV1, src: IntentionSourceV1) -> IntentionOrderResultV1:
        """Start a letter fix, or the live check of one, through Cortex. Only a brief that breaks its contract is refused; the rest is asked again."""
        if self._letter_desk is None or self._cortex_kickoff is None:
            return self._result(order, "unavailable", detail="the letter chore is not wired in this Hub")
        is_check = src.source == letter_verify.SOURCE
        try:
            src = src if is_check else await self._letter_desk.prepare(order, src)
        except LetterChoreUnavailable as exc:
            return self._result(order, "unavailable", detail=str(exc))
        try:
            request = build_carry_request(order, src)
        except ValueError as exc:
            return self._result(order, "refused", detail=f"the order does not fit its contract: {_contract_words(exc)}")
        if self._too_late(order):
            return self._result(order, "unavailable", detail=TOO_LATE)
        answer, said = await self._cortex_kickoff(request, label=order.event_ref)
        said = self._letter_desk.clean(said)[:300]
        if answer == "accepted":
            if is_check:
                await self._check_started(order, src.route, src.route_target)
            else:
                await self._letter_desk.taken(order, src.route_target)
            return self._accepted(order, src, via="cortex")
        disabled = answer == "disabled"
        logger.warning("letter_chore_cortex_kickoff_failed run=%s reason=%s", order.run_id,
                       "admission_disabled" if disabled else (said or "unconfirmed"))
        return self._result(order, "unavailable",
                            detail="cortex_durable_admission_disabled" if disabled else f"cortex: {said or 'unconfirmed'}")

    async def _check_started(self, order: IntentionOrderV1, route: str, target: Optional[str], *,
                             at: Optional[datetime] = None) -> None:
        """The check is registered: store the yes, and tell Juniper once that it runs. Nothing here undoes the order."""
        desk = self._letter_desk.verify
        await desk.taken(order, at=at)
        outreach = self._outreach_provider()
        if outreach is None or not await desk.claim_start(order.event_ref):
            return
        day, pr, attempt = letter_verify.parse_ref(order.event_ref)
        text = letter_verify.start_notice(day, pr, attempt)
        # Its own correlation id: the delivery looks for the findings by the order's.
        note = IntentionDeliverV1(concern_id=order.concern_id, run_id=order.run_id, route=route,
                                  route_target=target,
                                  correlation_id=letter_verify.start_correlation_id(pr, attempt))
        meta = {"concern_id": order.concern_id, "run_id": order.run_id, "door_policy": INTENTION_CARRY_TAG}
        try:
            pinged, reason = await self._ping(outreach, note, text, meta, key=f"{order.concern_id}:start")
            kept = pinged or (reason or "") in CONTENT_REFUSALS or await outreach.record_in_thread(
                text=text, session_id=target, correlation_id=note.correlation_id,
                source_tag=INTENTION_CARRY_TAG, meta=meta)
            if kept and (pinged or (reason or "") not in CONTENT_REFUSALS):
                await desk.start_told(order.event_ref)
            logger.info("letter_verify_start_notice run=%s pinged=%s reason=%s stored=%s", order.run_id, pinged, reason, bool(kept))
        except Exception as exc:  # noqa: BLE001 -- the check runs either way, and its findings are told
            logger.warning("letter_verify_start_untold run=%s err=%s", order.run_id, type(exc).__name__)

    # --- delivery ----------------------------------------------------------------------------------------------

    async def deliver(self, req: IntentionDeliverV1) -> IntentionDeliverResultV1:
        async with self._lock_for(req.concern_id):
            result = await self._deliver_locked(req)
        if result.status == "already_delivered" and result.stored:
            result = result.model_copy(update={"found": await self._found(req.run_id)})
        gate = self._gate_provider() if self._gate_provider is not None else None
        if gate is not None:
            await gate.delivered(req, result)
        logger.info("intention_deliver concern=%s run=%s status=%s stored=%s pinged=%s ping_reason=%s detail=%s",
                    req.concern_id, req.run_id, result.status, result.stored, result.pinged, result.ping_reason,
                    (result.detail or "")[:200])
        return result

    async def _found(self, run_id: str) -> Optional[str]:
        """What the run found, in Orion's words, for Prime and for their event history. Never costs the delivery."""
        try:
            run = await self.durable.get_run(run_id)
            return run_found(str(((run or {}).get("carry") or {}).get("source") or "") or None, run)
        except Exception as exc:  # noqa: BLE001 -- the reply is in its place either way
            logger.warning("intention_found_unread run=%s err=%s: %s", run_id, type(exc).__name__, exc)
            return None

    def _deliver_result(self, req: IntentionDeliverV1, status: str, **kw: Any) -> IntentionDeliverResultV1:
        if "detail" in kw and kw["detail"]:
            kw["detail"] = _clip(kw["detail"])
        return IntentionDeliverResultV1(concern_id=req.concern_id, status=status, **kw)

    async def _start_hecate_session(self, order: IntentionOrderV1, project_id: str) -> dict[str, Any]:
        """Check weekly budget + strict cabinet heat and open/reuse a hecate session in durable-runs."""
        payload = {
            "project_id": project_id,
            "concern_id": order.concern_id,
            "correlation_id": order.correlation_id,
        }
        if self._session_starter is not None:
            res = await self._session_starter(payload)
            return dict(res) if isinstance(res, Mapping) else {"status": "unavailable", "detail": "invalid response"}
        if not self._durable_runs_url:
            return {"status": "unavailable", "detail": "durable_runs_url_unset"}
        import json as _json
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen

        def _post() -> dict[str, Any]:
            url = f"{self._durable_runs_url.rstrip('/')}/project-sessions/start"
            req = Request(url, data=_json.dumps(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urlopen(req, timeout=10.0) as resp:
                    return _json.loads(resp.read().decode("utf-8"))
            except HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:300]
                # 404/422 can occur during rolling deploys before durable-runs exposes the new route/schema.
                status = "refused" if (400 <= exc.code < 500 and exc.code not in (404, 422)) else "unavailable"
                return {"status": status, "detail": f"http_{exc.code}: {body}"}
            except (URLError, OSError, ValueError) as exc:
                return {"status": "unavailable", "detail": f"project_session_start: {type(exc).__name__}: {exc}"}

        return await asyncio.to_thread(_post)

    async def _attach_hecate_session_run(self, session_id: str, run_id: str) -> None:
        """Attach ``run_id`` to the session after durable-runs accepted the step."""
        if not self._durable_runs_url or self._session_starter is not None:
            return
        import json as _json
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen

        def _post() -> None:
            url = f"{self._durable_runs_url.rstrip('/')}/project-sessions/{session_id}/attach-run"
            req = Request(url, data=_json.dumps({"run_id": run_id}).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urlopen(req, timeout=5.0):
                    pass
            except (HTTPError, URLError, OSError) as exc:
                logger.warning("project_session_attach_run_failed session=%s run=%s err=%s",
                               session_id, run_id, type(exc).__name__)

        await asyncio.to_thread(_post)

    async def _report_hecate_plan_status(self, project_id: str, workdir: str) -> None:
        """Tell durable-runs when ``PLAN.md`` has no next step so any active hecate session closes."""
        if not self._durable_runs_url or not workdir:
            return
        plan_status, plan_text = read_plan(workdir)
        if plan_status not in ("ok", "too_long"):
            return
        if plan_has_next_step(plan_text):
            return
        import json as _json
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen

        def _post() -> None:
            url = f"{self._durable_runs_url.rstrip('/')}/project-sessions/project/{project_id}/plan-status"
            req = Request(url, data=_json.dumps({"plan_has_next_step": False}).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urlopen(req, timeout=5.0):
                    pass
            except (HTTPError, URLError, OSError) as exc:
                logger.warning("project_session_plan_status_failed project=%s err=%s",
                               project_id, type(exc).__name__)

        await asyncio.to_thread(_post)

    def _remember_project_step(self, order: IntentionOrderV1,
                               src: IntentionSourceV1) -> tuple[Optional[str], Optional[bool]]:
        """(HEAD, read_ok) before the carry is spawned.

        Non-project sources return (None, None) so the brief omits both keys. An empty repo is
        (None, True). A failed read is (None, False).
        """
        if src.source != "project_step" or not src.workdir:
            return None, None
        head_s: Optional[str] = None
        head_ok = False
        try:
            # Prefer status so empty repos stay "known" and read failures stay unknown.
            if self._head_reader is git_head:
                status, head = git_head_status(src.workdir)
                head_ok = status in ("ok", "empty")
                head_s = (head or "").strip() or None
            else:
                head = self._head_reader(src.workdir)
                head_s = (head or "").strip() or None
                head_ok = True  # test doubles return a deliberate value (hash or None=empty)
        except Exception as exc:  # noqa: BLE001 -- unread: close must not credit a later HEAD
            logger.warning("project_step_head_unread run=%s err=%s", order.run_id, exc)
            head_s, head_ok = None, False
        self._carry_facts[order.run_id] = {
            "source": src.source, "workdir": src.workdir, "quote_ref": src.quote_ref,
            "head_before": head_s, "head_before_ok": head_ok,
        }
        while len(self._carry_facts) > 500:
            self._carry_facts.pop(next(iter(self._carry_facts)))
        return head_s, head_ok

    def _read_project_now(self, order: IntentionOrderV1, src: IntentionSourceV1) -> Optional[dict]:
        """Organ projects reads the now before the step. Never refuses the order.

        Returns None when this order is not a project step (the prompt is unchanged).
        Returns a summary dict otherwise, with ``unread`` set when the now could not be read.
        """
        if src.source != "project_step":
            return None
        pid = _project_id_from_quote(src.quote_ref) or project_step_adapter.project_id(order.event_ref)
        if not pid or not self._durable_runs_url:
            return {"lived": [], "unread": True}
        try:
            summary = self._now_reader(
                self._durable_runs_url, project_id=pid, step_ref=order.correlation_id)
        except Exception as exc:  # noqa: BLE001 -- now is observational; the step still runs
            logger.info("project_now_order_skipped run=%s err=%s", order.run_id, type(exc).__name__)
            return {"lived": [], "unread": True}
        if not isinstance(summary, dict):
            return {"lived": [], "unread": True}
        return summary

    def _pool_store(self) -> AsyncpgProjectStore:
        pool = self._pool_provider()
        if pool is None:
            raise ProjectError("postgres_pool_unavailable")
        return AsyncpgProjectStore(pool)

    async def _existing_step(self, correlation_id: str) -> Any:
        if self._project_store is not None:
            return self._project_store.step_by_correlation(correlation_id)
        return await self._pool_store().step_by_correlation(correlation_id)

    async def _last_artifact(self, project_id: str) -> Optional[str]:
        if self._project_store is not None:
            return self._project_store.last_artifact(project_id)
        return await self._pool_store().last_artifact(project_id)

    def _after_head(self, workdir: str) -> tuple[str, Optional[str]]:
        """(status, head) after the carry. status is ok, empty, or error.

        The live reader is ``git_head_status``. A test double that returns a hash is ok;
        a double that returns None is an empty repo. An exception is an unread error.
        """
        if self._head_reader is git_head:
            return git_head_status(workdir)
        try:
            head = self._head_reader(workdir)
        except Exception as exc:  # noqa: BLE001 -- unread: do not close as "no lasting trace"
            logger.warning("project_step_after_head_unread err=%s", exc)
            return "error", None
        head_s = (str(head).strip() if head else "") or None
        if not head_s:
            return "empty", None
        return "ok", head_s

    def _run_window(self, run: Mapping[str, Any]) -> tuple[Optional[datetime], Optional[datetime]]:
        """(start, end) for the carry's run window, from its own record.

        Start is the run's ``created_at``. End is the first terminal event (completed, failed,
        abandon acked), so a later line (a delivery receipt, a release) cannot stretch the window
        over another turn's commit. With no terminal event, end is the newest event; with no
        readable history, None — an unknown end never assumes a commit is inside. ISO strings
        are parsed aware; naive stamps are read as UTC.
        """
        start = _parse_ts(run.get("created_at"))
        newest: Optional[datetime] = None
        terminal: Optional[datetime] = None
        for event in run.get("history") or []:
            if not isinstance(event, Mapping):
                continue
            at = _parse_ts(event.get("generated_at"))
            if at is None:
                continue
            if newest is None or at > newest:
                newest = at
            if event.get("event") in _TERMINAL_RUN_EVENTS and (terminal is None or at < terminal):
                terminal = at
        return start, (terminal if terminal is not None else newest)

    async def _record_closed_step(self, project_id: str, correlation_id: str,
                                  before: Optional[str], after: Optional[str], *,
                                  before_known: bool, workdir: str,
                                  commit_info: Optional[dict[str, Any]] = None,
                                  window: tuple[Optional[datetime], Optional[datetime]] = (None, None),
                                  review_asked: Optional[int] = None) -> Any:
        """``review_asked``: the review step the prompt asked for, 0 for none, None when Hub restarted since
        the order and cannot tell. Then the count of closed steps decides, and a refusal says it is unsure."""
        changed = changed_names(workdir, before, after) if before_known else None
        if changed is None and before_known and after and after != (before or ""):
            logger.warning("project_step_files_unread project=%s before=%s after=%s (packed, missing or too big): "
                           "a plan-only commit would be credited", project_id, before, after)
        review, step = None, review_asked
        if review_asked != 0:
            facts = await self._why_and_closed_steps(project_id)
            if facts and review_asked is None:
                step = review_due(facts[1])
            if facts and step:
                review = read_review(workdir, facts[0], step)
                if review.refused and review_asked is None:
                    review = StepReview(refused=f"may not have been asked (Hub restarted): {review.refused}")
        if review is not None:
            logger.info("project_step_review project=%s step=%s verdict=%s refused=%s",
                        project_id, step, review.verdict, review.refused)
        if self._project_store is not None:
            return close_project_step(
                self._project_store, project_id, correlation_id, before, after,
                before_known=before_known, workdir=workdir,
                commit_info=commit_info, window_start=window[0], window_end=window[1],
                changed=changed, review=review)
        verdict = judge_step(before, after, before_known=before_known, commit_info=commit_info,
                             window_start=window[0], window_end=window[1], changed=changed)
        return await self._pool_store().record_step(
            project_id, correlation_id, verdict.produced, verdict.artifact, verdict.note, workdir=workdir,
            plan_updated=verdict.plan_updated, review=review)

    async def _why_and_closed_steps(self, project_id: str) -> Optional[tuple[str, int]]:
        if self._project_store is not None:
            return self._project_store.why_and_closed_steps(project_id)
        return await self._pool_store().why_and_closed_steps(project_id)

    async def _project_ledger(self, project_id: str) -> dict[str, Any]:
        """Last 1–3 closed steps for the prompt, how many ever closed, and whether the plan is behind.

        Never refuses the order. ``closed_steps`` is absent when the read failed: no review is asked then."""
        pid = (project_id or "").strip()
        if not pid:
            return {"lines": [], "unread": True}
        pool = self._pool_provider()
        if pool is None:
            return {"lines": [], "unread": True}
        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(LEDGER_SQL, pid)
        except Exception as exc:  # noqa: BLE001 -- the step still runs; the prompt says the ledger was unread
            logger.info("project_ledger_unread project=%s err=%s", pid, type(exc).__name__)
            return {"lines": [], "unread": True}
        # An asyncpg Record is not a Mapping: handed over as it is, every line came out empty.
        rows = [dict(row) for row in rows or []]
        lines: list[str] = []
        for row in rows:
            text = _ledger_line(row)
            if text:
                lines.append(text)
            if len(lines) >= 3:
                break
        return {"lines": lines, "unread": False, "plan_behind": _plan_is_behind(rows),
                "closed_steps": int(rows[0].get("closed_steps") or 0) if rows else 0,
                "last_verdict": rows[0].get("last_verdict") if rows else None}

    async def _deliver_locked(self, req: IntentionDeliverV1) -> IntentionDeliverResultV1:
        if req.route == "chore_pr":
            return await self._deliver_chore(req)
        if req.route == letter_chore.ROUTE:
            return await self._deliver_letter(req)
        if req.route == "notes_only":
            return await self._deliver_notes_only(req)
        if req.route == "next_letter":
            return await self._deliver_next_letter(req)
        is_check = req.route == letter_verify.ROUTE
        if (req.route != "chat_thread" and not is_check) or not req.route_target:
            return self._deliver_result(req, "refused", detail=f"route {req.route} is not delivered by Hub yet")
        try:
            run = await self.durable.get_run(req.run_id)
        except DurableUnavailable as exc:
            return self._deliver_result(req, "unavailable", detail=f"durable_runs: {exc}")
        if run is None:
            return self._deliver_result(req, "failed", detail=f"run {req.run_id} not found")
        status = str(run.get("status") or "")
        if status in FAILED_RUN:
            # A check's note is stored for others to read, and an error text is not checked for private names.
            why = "" if is_check else f": {run.get('error') or '-'}"
            return self._deliver_result(req, "failed", detail=f"the run ended {status}{why}")
        if status != "completed":
            return self._deliver_result(req, "not_ready", detail=f"run {status or 'unknown'}")
        step = (run.get("harness_steps") or {}).get(INTENTION_CARRY_STEP_KEY) or {}
        text = str(step.get("text") or "").strip()
        if not text:
            return self._deliver_result(req, "failed", detail="the run completed with no reply text")
        result = await self._put_in_thread(req, text)
        if is_check and result.status == "already_delivered":
            return await self._settle_check(req, run, text)
        return result

    async def _settle_check(self, req: IntentionDeliverV1, run: Mapping[str, Any], text: str) -> IntentionDeliverResultV1:
        """The reply is in the chat. Work out and store what the check found."""
        if self._letter_desk is None:
            return self._deliver_result(req, "unavailable", detail="the letter check is not wired in this Hub")
        try:
            done = await self._letter_desk.verify.settle(req, run, text, ordered_at=_parse_ts(run.get("created_at")))
        except LetterChoreUnavailable as exc:
            return self._deliver_result(req, "unavailable", detail=str(exc))
        except LetterChoreInvalid as exc:
            return self._deliver_result(req, "failed", detail=str(exc))
        if "not_ready" in done:
            return self._deliver_result(req, "not_ready", detail=done["not_ready"])
        return self._deliver_result(req, "already_delivered", stored=True, detail=done["detail"], reply_chars=len(text))

    async def _put_in_thread(self, req: IntentionDeliverV1, text: str) -> IntentionDeliverResultV1:
        """One reply into one chat: sent live when the gates allow it, else written to the history. ``already_delivered``
        only when its row exists."""
        pool = self._pool_provider()
        if pool is None:
            return self._deliver_result(req, "unavailable", detail="postgres_pool_unavailable")
        try:
            async with pool.acquire() as conn:
                if await conn.fetchval(DELIVERED_SQL, req.correlation_id, req.route_target):
                    return self._deliver_result(req, "already_delivered", stored=True, reply_chars=len(text))
        except Exception as exc:  # noqa: BLE001
            return self._deliver_result(req, "unavailable", detail=f"store: {type(exc).__name__}: {exc}")
        if req.run_id in self._published:
            return self._published[req.run_id]
        outreach = self._outreach_provider()
        if outreach is None:
            return self._deliver_result(req, "unavailable", detail="outreach_not_ready")
        meta = {"concern_id": req.concern_id, "run_id": req.run_id, "door_policy": INTENTION_CARRY_TAG}
        pinged, reason = await self._ping(outreach, req, text, meta)
        if pinged:
            return self._remember(req, self._deliver_result(req, "published", pinged=True, ping_reason=reason,
                                                            reply_chars=len(text)))
        if (reason or "") in CONTENT_REFUSALS:
            # A content guard refused the reply (PASS, ungrounded signal claim, empty): never written (review M4).
            return self._deliver_result(req, "failed", ping_reason=reason,
                                        detail=f"outreach refused the reply's content: {reason or 'no reason'}")
        try:
            written = await outreach.record_in_thread(text=text, session_id=req.route_target,
                                                      correlation_id=req.correlation_id,
                                                      source_tag=INTENTION_CARRY_TAG, meta=meta)
        except Exception as exc:  # noqa: BLE001
            return self._deliver_result(req, "unavailable", ping_reason=reason,
                                        detail=f"history write: {type(exc).__name__}: {exc}")
        if not written:
            return self._deliver_result(req, "unavailable", ping_reason=reason,
                                        detail="chat history is not published (no bus, or PUBLISH_CHAT_HISTORY_LOG off)")
        return self._remember(req, self._deliver_result(req, "published", pinged=False, ping_reason=reason,
                                                        reply_chars=len(text)))

    async def _deliver_next_letter(self, req: IntentionDeliverV1) -> IntentionDeliverResultV1:
        """The stored row is the delivery. No outreach, no chat history. Nothing here waits for the letter."""
        try:
            run = await self.durable.get_run(req.run_id)
        except DurableUnavailable as exc:
            return self._deliver_result(req, "unavailable", detail=f"durable_runs: {exc}")
        if run is None:
            return self._deliver_result(req, "failed", detail=f"run {req.run_id} not found")
        status = str(run.get("status") or "")
        if status in FAILED_RUN:
            return self._deliver_result(req, "failed", detail=f"the run ended {status}: {run.get('error') or '-'}")
        if status != "completed":
            return self._deliver_result(req, "not_ready", detail=f"run {status or 'unknown'}")
        step = (run.get("harness_steps") or {}).get(INTENTION_CARRY_STEP_KEY) or {}
        # Postgres text cannot hold a NUL byte.
        text = str(step.get("text") or "").replace("\x00", "").strip()
        if not text:
            return self._deliver_result(req, "failed", detail="the run completed with no reply text")
        # Refused: a reply that is nothing but the word PASS. The carry prompt never offers PASS as an answer, so a report with
        # a PASS line in it (a check that passed) is a finding, and the chat route's wider PASS check would throw it away.
        # The chat route's other content check is not used here either: it asks whether an internal signal Orion names is
        # active right now, and this reply is about a reading that won their attention earlier.
        if pass_shape(text) == "bare":
            return self._deliver_result(req, "failed", detail="the reply was a PASS: nothing to put in the letter")
        carry = run.get("carry") or {}
        source = str(carry.get("source") or "")
        if not source:
            return self._deliver_result(req, "unavailable", detail="the run does not say which source it carried")
        about = carry.get("quote_ref") or None
        if source == "attention_win" and about is None:
            # The adapter always names the win, so this is a bug. A row without it could never be joined back to its win.
            logger.error("letter_input_no_win corr=%s run=%s", req.correlation_id, req.run_id)
            return self._deliver_result(req, "failed", detail="the run does not say which win it was about")
        pool = self._pool_provider()
        if pool is None:
            return self._deliver_result(req, "unavailable", detail="postgres_pool_unavailable")
        try:
            async with pool.acquire() as conn:
                tools = await self._run_tools(conn, step, req.run_id)
                await conn.execute(LETTER_INPUT_INSERT_SQL, req.correlation_id, source,
                                   f"{OBJECT_PREFIX}{req.concern_id}", about, tools, text, self._clock())
                stored = await conn.fetchrow(LETTER_INPUT_STORED_SQL, req.correlation_id)
        except Exception as exc:  # noqa: BLE001 -- split: code bugs fail closed; outages retry
            detail = f"letter input: {type(exc).__name__}: {exc}"
            if _step_close_is_programming_error(exc):
                logger.exception("letter_input_programming_error corr=%s", req.correlation_id)
                return self._deliver_result(req, "failed", detail=detail)
            return self._deliver_result(req, "unavailable", detail=detail)
        if stored is None:
            return self._deliver_result(req, "unavailable", detail="the letter input row is not readable")
        tools = stored["tool_calls"]   # the row's own count: a repeat call must not say another one than the letter shows
        return self._deliver_result(req, "already_delivered", stored=True, reply_chars=len(text),
                                    detail="tool calls in that run: " + ("not known" if tools is None else str(tools)))

    async def _run_tools(self, conn: Any, step: Mapping[str, Any], run_id: str) -> Optional[int]:
        """How many tools the run that wrote the reply called, or None when that is not known. A 0 is only said of a run with one
        turn whose every step was stored: how many steps an earlier turn had is not known. Never costs Orion the reply."""
        turn, debug = step.get("turn_correlation_id"), step.get("debug") or {}
        if not turn:
            return None
        try:
            row = await conn.fetchrow(RUN_TOOLS_SQL, str(turn), run_id)
            turns, steps, tools = int(row["turns"]), int(row["last_steps"]), int(row["tools"])
            expected = int(debug["harness_step_count"])
        except Exception as exc:  # noqa: BLE001 -- the reply matters more than its count
            logger.warning("letter_input_tools_unread turn=%s err=%s: %s", turn, type(exc).__name__, exc)
            return None
        return tools if 0 < expected <= steps and (tools or turns == 1) else None

    def _chore_redis(self) -> Any:
        if self._chore_redis_provider is None:
            return None
        try:
            return self._chore_redis_provider()
        except Exception as exc:  # noqa: BLE001
            logger.warning("chore_redis_unread err=%s", type(exc).__name__)
            return None

    async def _stamp_taken_event(self, progress: dict[str, Any]) -> dict[str, Any]:
        """Write a taken row the order saved without its event. Delivery does not wait on a board read."""
        pending = unwritten_taken(progress)
        if pending is None:
            return progress
        wrote = write_chore_event(
            issue=pending["issue"], verdict="taken", day=pending["day"], occurred_at=self._clock(),
            act_id=pending["act_id"], writer=self._chore_event_writer)
        if not wrote:
            return progress
        progress = mark_rank_event(progress, pending["issue"], pending["act_id"])
        redis = self._chore_redis()
        if redis is None:
            return progress
        try:
            await redis.set(PROGRESS_KEY, dump_progress(progress))
        except Exception:  # noqa: BLE001 — the next board read tries again
            logger.warning("chore_taken_event_unwritten issue=%s", pending["issue"], exc_info=True)
        return progress

    async def _record_chore_rank(self, order: IntentionOrderV1) -> None:
        """Write Orion's rank after a chore order is accepted. A failure is logged and the order still stands."""
        issue = issue_number(order.event_ref)
        if issue is None:
            return
        redis = self._chore_redis()
        if redis is None:
            logger.warning("chore_rank_unwritten run=%s reason=no_redis", order.run_id)
            return
        try:
            progress = progress_from_raw(await redis.get(PROGRESS_KEY))
            current = order_from_raw(await redis.get(ORION_KEY))
            day = denver_day(self._clock())
            progress, ranked, event = record_orion_rank(
                progress, current, issue=issue, act_id=order.prime_act_id, day=day)
            if event is not None:
                wrote = write_chore_event(
                    issue=issue, verdict="taken", day=day, occurred_at=self._clock(),
                    act_id=order.prime_act_id, label=event.get("label"), writer=self._chore_event_writer)
                if wrote:
                    progress = mark_rank_event(progress, issue, order.prime_act_id)
                else:
                    logger.warning("chore_rank_event_unwritten run=%s issue=%s", order.run_id, issue)
            await redis.set(ORION_KEY, dump_order(ranked))
            await redis.set(PROGRESS_KEY, dump_progress(progress))
        except Exception:  # noqa: BLE001 -- the carry is already ordered
            logger.warning("chore_rank_unwritten run=%s", order.run_id, exc_info=True)

    async def _email_chore_block(self, issue: int, reason: str, day: str) -> bool:
        if self._notify_provider is None:
            return False
        try:
            notify = self._notify_provider()
        except Exception as exc:  # noqa: BLE001
            logger.warning("chore_block_email_unread issue=%s err=%s", issue, type(exc).__name__)
            return False
        if notify is None:
            return False
        from orion.schemas.notify import NotificationRequest

        request = NotificationRequest(**blocker_email(issue=issue, reason=reason, day=day, repo=repo_name()))
        try:
            accepted = await asyncio.to_thread(notify.send, request)
        except Exception as exc:  # noqa: BLE001
            logger.warning("chore_block_email_failed issue=%s err=%s", issue, type(exc).__name__)
            return False
        # Only "sent" means SMTP accepted it. "skipped" is no transport or a
        # policy decline: nothing left, so Prime must not close the card as emailed.
        # Notify stores dedupe_key after the send, so it does not stop a retry.
        if getattr(accepted, "ok", False) and getattr(accepted, "email_status", None) == "sent":
            return True
        return False

    async def _deliver_letter(self, req: IntentionDeliverV1) -> IntentionDeliverResultV1:
        """The verdict on one letter fix. The desk stores it; no email, no chat."""
        if self._letter_desk is None:
            return self._deliver_result(req, "unavailable", detail="the letter chore is not wired in this Hub")
        if letter_chore.letter_day(letter_chore.event_ref(req.route_target or "")) is None:
            return self._deliver_result(req, "refused", detail="letter delivery has no letter date")
        try:
            run = await self.durable.get_run(req.run_id)
        except DurableUnavailable as exc:
            return self._deliver_result(req, "unavailable", detail=f"durable_runs: {exc}")
        if run is None:
            return self._deliver_result(req, "failed", detail=f"run {req.run_id} not found")
        status = str(run.get("status") or "")
        if status in FAILED_RUN:
            return self._deliver_result(req, "failed", detail=f"the run ended {status}")  # its error text is not checked for names
        if status != "completed":
            return self._deliver_result(req, "not_ready", detail=f"run {status or 'unknown'}")
        try:
            done = await self._letter_desk.deliver(req, run, ordered_at=_parse_ts(run.get("created_at")))
        except LetterChoreUnavailable as exc:
            return self._deliver_result(req, "unavailable", detail=str(exc))
        except LetterChoreInvalid as exc:
            return self._deliver_result(req, "failed", detail=str(exc))
        if "not_ready" in done:
            return self._deliver_result(req, "not_ready", detail=done["not_ready"])
        return self._deliver_result(req, "already_delivered", stored=True, detail=done["detail"])

    async def _block_told(self, req: IntentionDeliverV1) -> None:
        """One block, one email: the gate hears of the chore's own at once, because what follows it can fail until the deadline."""
        gate = self._gate_provider() if self._gate_provider is not None else None
        if gate is not None:
            await gate.block_told(req.run_id)

    async def _deliver_chore(self, req: IntentionDeliverV1) -> IntentionDeliverResultV1:
        """A pull request, one blocker email, or an unclear ending. No second runner."""
        try:
            number = int(req.route_target or 0)
        except (TypeError, ValueError):
            number = 0
        if number <= 0:
            return self._deliver_result(req, "refused", detail="chore delivery has no issue number")
        try:
            run = await self.durable.get_run(req.run_id)
        except DurableUnavailable as exc:
            return self._deliver_result(req, "unavailable", detail=f"durable_runs: {exc}")
        if run is None:
            return self._deliver_result(req, "failed", detail=f"run {req.run_id} not found")
        status = str(run.get("status") or "")
        if status in FAILED_RUN:
            return self._deliver_result(req, "failed", detail=f"the run ended {status}: {run.get('error') or '-'}")
        if status != "completed":
            return self._deliver_result(req, "not_ready", detail=f"run {status or 'unknown'}")
        step = (run.get("harness_steps") or {}).get(INTENTION_CARRY_STEP_KEY) or {}
        text = str(step.get("text") or "").strip()
        if not text:
            return self._deliver_result(req, "failed", detail="the run completed with no reply text")
        reply = read_carry_reply(text)
        redis = self._chore_redis()
        if redis is None:
            return self._deliver_result(req, "unavailable", detail="chore_board_unavailable")
        try:
            progress = progress_from_raw(await redis.get(PROGRESS_KEY))
        except Exception as exc:  # noqa: BLE001
            return self._deliver_result(req, "unavailable", detail=f"chore progress: {type(exc).__name__}")
        day = denver_day(self._clock())
        progress = await self._stamp_taken_event(progress)
        card = (progress.get("cards") or {}).get(str(number)) or {}
        emailed = bool(card.get("emailed"))
        if reply.get("kind") == "blocked" and not emailed:
            if not await self._email_chore_block(number, str(reply.get("reason") or ""), day):
                return self._deliver_result(req, "unavailable", detail="the blocker email was not sent")
            emailed = True
            await self._block_told(req)
            # Store the flag before the temporal row. A lost event must not send a second email,
            # and the column stays put so the retry still writes the row.
            progress = mark_emailed(progress, number)
            try:
                await redis.set(PROGRESS_KEY, dump_progress(progress))
            except Exception as exc:  # noqa: BLE001
                return self._deliver_result(req, "unavailable", detail=f"chore progress: {type(exc).__name__}")
        elif reply.get("kind") == "blocked":
            await self._block_told(req)  # emailed on an earlier try, when the gate may not have heard it
        progress, event = apply_reply(progress, number, reply, emailed=emailed)
        if event is not None:
            wrote = write_chore_event(
                issue=number, verdict=str(event["verdict"]), day=day, occurred_at=self._clock(),
                act_id=event.get("act_id"), pr_url=event.get("pr_url"), label=event.get("label"),
                writer=self._chore_event_writer)
            if not wrote:
                return self._deliver_result(req, "unavailable", detail="the chore event was not stored")
        try:
            await redis.set(PROGRESS_KEY, dump_progress(progress))
        except Exception as exc:  # noqa: BLE001
            return self._deliver_result(req, "unavailable", detail=f"chore progress: {type(exc).__name__}")
        detail = delivery_detail(reply, emailed=emailed)
        pinged = reply.get("kind") == "blocked" and emailed
        return self._deliver_result(req, "already_delivered", stored=True, pinged=pinged, detail=detail,
                                    reply_chars=len(text))

    async def _deliver_notes_only(self, req: IntentionDeliverV1) -> IntentionDeliverResultV1:
        """project_step only: the step row is the delivery. No outreach, no chat history."""
        try:
            run = await self.durable.get_run(req.run_id)
        except DurableUnavailable as exc:
            return self._deliver_result(req, "unavailable", detail=f"durable_runs: {exc}")
        if run is None:
            return self._deliver_result(req, "failed", detail=f"run {req.run_id} not found")
        status = str(run.get("status") or "")
        if status in FAILED_RUN:
            return self._deliver_result(req, "failed", detail=f"the run ended {status}: {run.get('error') or '-'}")
        if status != "completed":
            return self._deliver_result(req, "not_ready", detail=f"run {status or 'unknown'}")
        facts = _merge_carry(self._carry_facts.get(req.run_id), run.get("carry"))
        if facts.get("source") == "project_choice":
            return await self._deliver_project_choice(req)
        if facts.get("source") != "project_step":
            return self._deliver_result(
                req, "refused",
                detail=f"route notes_only is delivered only for project_step (source {facts.get('source')!r})")
        pid = _project_id_from_quote(facts.get("quote_ref"))
        if not pid:
            return self._deliver_result(req, "failed", detail="project step brief has no project id")
        workdir = str(facts.get("workdir") or "").strip()
        try:
            existing = await self._existing_step(req.correlation_id)
            if existing is None:
                if not workdir:
                    return self._deliver_result(req, "failed", detail="project step has no workdir")
                status, after = self._after_head(workdir)
                if status == "error":
                    return self._deliver_result(
                        req, "unavailable",
                        detail="after HEAD unread (git error); step not closed")
                before, before_known = resolve_before_head(
                    facts.get("head_before"), await self._last_artifact(pid),
                    captured_ok=captured_before_ok(facts))
                # #4707/#4714: read the commit Hub is about to credit, and credit it only if
                # its own committer clock falls inside this run's window. A commit another
                # turn made in the same folder is not this step's work. An unread commit or
                # window still closes the step, with the note saying the credit was unverified.
                commit_info = read_commit_info(workdir, after) if after else None
                window = self._run_window(run)
                existing = await self._record_closed_step(
                    pid, req.correlation_id, before, after, before_known=before_known,
                    workdir=workdir, commit_info=commit_info, window=window,
                    review_asked=facts.get("review_step"))
        except ProjectError as exc:
            if str(exc) == "postgres_pool_unavailable":
                return self._deliver_result(req, "unavailable", detail=str(exc))
            return self._deliver_result(req, "failed", detail=str(exc))
        except Exception as exc:  # noqa: BLE001 -- split: code bugs fail closed; outages retry
            detail = f"step close: {type(exc).__name__}: {exc}"
            if _step_close_is_programming_error(exc):
                # DataError / TypeError from a bad bind is not an outage. Prime must not re-send
                # forever (unavailable keeps the concern open until the horizon).
                logger.exception("project_step_close_programming_error corr=%s", req.correlation_id)
                return self._deliver_result(req, "failed", detail=detail)
            return self._deliver_result(req, "unavailable", detail=detail)
        produced = int(existing.produced) == 1
        if workdir:
            await self._report_hecate_plan_status(pid, workdir)
        # The step's own note (the commit subject, or why the credit was refused) rides the
        # detail so Prime's intention close carries the same words the experience row holds.
        note_s = " ".join(str(existing.note or "").split())
        if produced:
            detail = f"project step closed produced=1 artifact={existing.artifact}"
            if note_s:
                detail += f" note={note_s!r}"
            detail += "; no chat ping"
        else:
            detail = f"project step closed produced=0 ({note_s or 'no lasting trace'})"
            detail += "; no chat ping"
        return self._deliver_result(req, "already_delivered", stored=True, pinged=False, step_produced=produced,
                                    detail=detail)

    async def _deliver_project_choice(self, req: IntentionDeliverV1) -> IntentionDeliverResultV1:
        """The choice row is the delivery. No chat ping. A missing row still reports whether the turn changed one."""
        pool = self._pool_provider()
        if pool is None:
            return self._deliver_result(req, "unavailable", detail="postgres_pool_unavailable")
        try:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(project_choice_adapter.CHOICE_BY_CORR_SQL, req.correlation_id)
                changed = bool(row["changed"]) if row is not None else False
                # The row can say changed=false when the mirror had not caught the start yet.
                # By delivery the rows are the record. A false flag does not win over them.
                if not changed:
                    changed = await project_choice_adapter.turn_changed(conn, req.correlation_id)
        except Exception as exc:  # noqa: BLE001 -- a missing table is retried, never counted as choosing nothing
            return self._deliver_result(req, "unavailable", detail=f"choice read: {type(exc).__name__}: {exc}")
        stored = row is not None
        return self._deliver_result(
            req, "already_delivered" if stored else "failed", stored=stored, pinged=False,
            detail=project_choice_adapter.delivery_detail(stored=stored, changed=changed))

    def _remember(self, req: IntentionDeliverV1, result: IntentionDeliverResultV1) -> IntentionDeliverResultV1:
        self._published[req.run_id] = result
        while len(self._published) > 500:
            self._published.pop(next(iter(self._published)))
        return result

    async def _ping(self, outreach: Any, req: IntentionDeliverV1, text: str, meta: dict[str, Any], *,
                    key: Optional[str] = None) -> tuple[bool, Optional[str]]:
        """One live send through the normal gates. (sent, the outreach decision's reason). ``key``: what makes this
        message its own, when a concern sends more than its reply."""
        key = key or req.concern_id
        admit, _economy = await outreach.economy_admit(door=DOOR, key=key)
        if not admit:
            return False, "economy_held"
        sent = False
        try:
            res = await outreach.offer_message(
                text=text, correlation_id=req.correlation_id, tag=INTENTION_CARRY_TAG, meta=meta,
                # The pacing gates (cooldown, rest drive) are skipped like reading findings; quiet hours, recent
                # chat, strain and the shared daily cap still hold, and a send counts on the cap.
                skip_rate_gates=True, finding_key=f"intention:{key}", session_id=req.route_target)
            sent = bool((res or {}).get("outreach"))
            return sent, str((res or {}).get("reason") or "")[:200] or None
        except Exception as exc:  # noqa: BLE001 -- the history write below still lands the reply
            logger.warning("intention_ping_failed concern=%s err=%s", req.concern_id, exc)
            return False, f"ping_error:{type(exc).__name__}"
        finally:
            await outreach.economy_done(door=DOOR, key=key, sent=sent)


def with_project_context(order: IntentionOrderV1, src: IntentionSourceV1, lived: Optional[dict], *,
                         plan: tuple[str, str], behind: bool, review: str) -> IntentionSourceV1:
    """The step's prompt plus the plan and, when due, the review. The plan takes only the room the rest leaves."""
    rest = len(carry_prompt(order.concern_id, f"{src.prompt}{already_lived_block(lived)}{review}", source=src.source))
    return src.model_copy(update={
        "prompt": f"{src.prompt}{plan_block(*plan, behind=behind, room=PROMPT_ROOM - rest)}{review}"})


def build_carry_request(order: IntentionOrderV1, src: IntentionSourceV1, *,
                        head_before: Optional[str] = None,
                        head_before_ok: Optional[bool] = None,
                        lived: Optional[dict] = None) -> Any:
    from orion.schemas.durable_run import DurableRunRequestV1
    from orion.schemas.resource_admission import ResourceRequirementV1

    lived_name = lived_source_name(lived) if src.source == "project_step" else None
    if src.source == "project_step":
        logger.info(
            "project_step_lived_source run=%s lived_source=%s",
            order.run_id, lived_name or "none",
        )
    return DurableRunRequestV1(
        run_id=order.run_id, workflow=INTENTION_CARRY_WORKFLOW, correlation_id=order.correlation_id,
        brief=IntentionCarryBriefV1(
            intention="intention.carry", concern_id=order.concern_id, source=src.source,
            prime_act_id=order.prime_act_id,
            prompt=carry_prompt(order.concern_id, f"{src.prompt}{already_lived_block(lived)}", source=src.source),
            route=src.route,
            route_target=src.route_target, quote_ref=src.quote_ref, horizon_at=src.horizon_at,
            retrieval_query=src.retrieval_query, timeout_sec=order.timeout_sec, promised_at=src.promised_at,
            workdir=src.workdir, head_before=(head_before or "").strip() or None,
            head_before_ok=head_before_ok if src.source == "project_step" else None,
            lived_source=lived_name),
        # The concern's horizon is the run's deadline: the binding family's window ``latest`` (hold end = it - 1800 s).
        # The agent route's own pool priority is system. An explicit background demotes the lease,
        # and a shed that names only background can drop it. A chore and a check keep system. A promise, a
        # project step and a letter fix (tier 2) stay background.
        admission=ResourceRequirementV1(
            preferred_lane="agent-deep" if (src.source == "project_step" and src.needs_hecate) else "agent",
            resource="llm.route.agent-deep" if (src.source == "project_step" and src.needs_hecate) else "llm.route.agent",
            priority="system" if src.source in ("chore", letter_verify.SOURCE) else "background",
            deadline_at=src.horizon_at),
    )


def build_intention_router(desk_provider: Callable[[], Optional[IntentionDesk]]) -> APIRouter:
    """``desk_provider`` returns the live desk (None while Hub is still starting: ``unavailable``)."""
    router = APIRouter()

    @router.post(INTENTION_ORDER_PATH, response_model=IntentionOrderResultV1)
    async def intention_order(order: IntentionOrderV1) -> IntentionOrderResultV1:
        desk = desk_provider()
        if desk is None:
            return IntentionOrderResultV1(concern_id=order.concern_id, status="unavailable",
                                          detail="intention_desk_not_ready")
        return await desk.order(order)

    @router.post(INTENTION_DELIVER_PATH, response_model=IntentionDeliverResultV1)
    async def intention_deliver(req: IntentionDeliverV1, reads: str = "") -> IntentionDeliverResultV1:
        desk = desk_provider()
        if desk is None:
            return IntentionDeliverResultV1(concern_id=req.concern_id, status="unavailable",
                                            detail="intention_desk_not_ready")
        answer = await desk.deliver(req)
        if answer.found is not None and reads != INTENTION_READS_FOUND:
            logger.warning("intention_found_kept_back concern=%s run=%s: this Prime is older and cannot read it", req.concern_id, req.run_id)
            answer = answer.model_copy(update={"found": None})
        return answer

    return router


__all__ = [
    "DELIVERED_SQL", "DOOR", "IntentionDesk", "already_lived_block", "build_carry_request",
    "lived_source_name",
    "build_intention_router", "captured_before_ok", "warn_projects_root_mismatch",
]
