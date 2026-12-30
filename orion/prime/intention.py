"""Intentions Orion takes on or lets go (Step -1, docs/superpowers/specs/2026-11-13-choice-as-expected-free-energy-design.md).

Pure. CPU only. One primitive. Some sources have an adapter of their own (``ADAPTERS``); every other concern goes through
the general one (``FALLBACK``, orion/prime/intention_sources/own_choice.py), so no kind of concern is refused for having no
adapter (Juniper, 2026-12-23).

The three choices, on what already exists:

* **take on** -- the one new Prime move, ``{"kind": "take_on", "concern_id", "why", "not_before"?}`` (orion/prime/
  thought.py ``TakeOnMoveV1``). Offered on every held concern its adapter does not refuse. Prime opens a
  ``make`` act (actor ``prime``, ``object_ref intention:<concern_id>``, ``make_act``): taking on is the graded act,
  since a turn concern places no bet of its own (orion/prime/handback.py). Prime holds the order until
  ``not_before`` itself (nothing reads ``WantWindowV1.earliest``), then orders one carry run from Hub.
* **let go** -- the existing concern ``drop`` with its why. With an open take-on act, the act closes 0 with
  ``let go: <why>`` and the reply is never delivered.
* **not yet** -- the existing ``keep``, or no edit. A source's concern ages out at its horizon (``age_out``).

The act closes 1 when the carry run completed and Hub stored its reply on the adapter's route; 0 when the run
failed, Hub refused, the reply could not be stored, Prime let it go, or the horizon passed. While an intention is
open its concern is kept alive (``keep_taken_on``): Orion settled the whether; the run settles the concern.

Adding a source: one adapter module in orion/prime/intention_sources/ (``PREFIX``, ``SOURCE``, ``HORIZON_SEC``,
``horizon_from``, ``fetch``, ``adapt``; optionally ``order_horizon(ordered_at)``, when the run's deadline counts from the order, and
``take_on_refusal(concern)``, a pure check Prime runs before the
act opens, for a concern the adapter already knows Hub will refuse) and one entry in ``ADAPTERS``. ``letter_chore`` and
``letter_verify`` have no ``fetch``: Hub reads their rows, because Prime imports these modules and has no right to read letters. Prime, the order route, the workflow and the
family do not change (acceptance S-1.9). A source whose ROUTE is new also needs that route's delivery in Hub
(``chat_thread``, ``notes_only`` for a project step or a choosing turn, ``chore_pr`` for a chore, ``letter_chore_pr`` for a
fix from a daily letter, ``letter_verify_chat`` for its live check, ``next_letter`` for an attention win, a promise made
outside a chat with Juniper and the general take-on). A specific adapter always wins over the general one, and its refusal
is final: ``adapter_for`` never falls through to ``FALLBACK`` for a ref an adapter claims. A chore does not
define ``order_horizon``: Hub refuses an order within two hours of ``horizon_at``, so the two-hour budget is
``TIMEOUT_SEC`` on the order and the horizon stays about a day ahead. ``turn_timeout_sec`` sends that budget.

One attention win is open at a time (``ONE_AT_A_TIME``, ``open_same_kind``): Prime cannot see a win's source, and a carry that acts on
the body could cause the next win. The second one stays held and is offered again when the first closes.
One general take-on RUNS at a time (``WAITS_ITS_TURN``, ``general_wait``), because any concern can be one and they could fill the GPU.
A second one is taken on and waits (design docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md: over a limit means
waits, not no). Two about the same thing are never open together (``same_thing_open``).

State lives in its own Redis key (``INTENTIONS_KEY``), apart from ``orion:prime:state``, so an older image still
loads Prime's state after a rollback. It never holds a promise's quote: the quote reaches only the carry turn's
prompt, which Hub builds (acceptance S-1.8: ordinary turns' motor prefix carries no promise text from this path).
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from types import ModuleType
from typing import Any, Collection, Iterable, Literal, Optional

from pydantic import (
    AwareDatetime, BaseModel, ConfigDict, Field, GetJsonSchemaHandler, SerializerFunctionWrapHandler, model_serializer,
)

from orion.grammar.acts import build_act
from orion.grammar.output_used_families import act_signal_for
from orion.prime.acts import ACTOR
from orion.prime.intention_sources import (
    attention_win,
    chore,
    letter_chore,
    letter_verify,
    own_choice,
    project_choice,
    project_step,
    turn_promise,
)
from orion.prime.state import PrimeConcernV1, PrimeStateV1, close_concern, note_change
from orion.prime.wants import goal_ref_of
from orion.schemas.grammar import ActV1
from orion.schemas.intention import IntentionRoute, IntentionSource

# prefix of a concern's event_ref -> its adapter. One line per source.
ADAPTERS: dict[str, ModuleType] = {
    turn_promise.PREFIX: turn_promise,
    project_choice.PREFIX: project_choice,  # before any prefix that could shadow it; project: does not
    project_step.PREFIX: project_step,  # Swing B slice 2: notes_only step in the project folder
    chore.PREFIX: chore,  # one GitHub issue, route chore_pr; the two hours are TIMEOUT_SEC, not the horizon
    letter_chore.PREFIX: letter_chore,  # one fix from a written daily letter, route letter_chore_pr
    letter_verify.PREFIX: letter_verify,  # the live check of that fix once merged, route letter_verify_chat
    attention_win.PREFIX: attention_win,  # what won Orion's attention, route next_letter; one open at a time
}
# Every concern no adapter above claims: a letter thread, a dream's concern, a funded event, one Prime wrote itself.
FALLBACK: ModuleType = own_choice
# source -> how a refusal names it. One open at a time each.
ONE_AT_A_TIME: dict[str, str] = {attention_win.SOURCE: "something that won my attention"}
# One RUNS at a time. The next one is taken on and waits (``general_wait``).
WAITS_ITS_TURN = frozenset({own_choice.SOURCE})
# How Hub's answer to an order that only waits begins: no run can have started for it.
WAITING_PREFIX = "waiting: "

INTENTIONS_KEY = "orion:prime:intentions"
INTENTION_COMPONENT = "prime.intention"
OBJECT_PREFIX = "intention:"
# The act's horizon past the concern's own: the run's terminal and the delivery land inside it.
ACT_GRACE_SEC = 3600.0
# A not_before this close to the horizon leaves the run no room (the hold releases 1800 s before the deadline).
MIN_RUN_ROOM_SEC = 7200.0
# How often the tick looks at an open intention (HTTP reads).
CHECK_INTERVAL_SEC = 60.0
MAX_DONE = 30
# How long a general take-on's end holds back another one about the same event, under whatever concern id: a day when its reply
# was stored or Prime let it go. When it ended with no reply for another reason, two hours, once: a second such end within a day
# waits the day. So one event gets at most two runs in 24 h (Orion's review of PR #5845).
RETAKE_SEC = 86400.0
RETAKE_FAILED_SEC = 7200.0
# When "no such run" (404) on a cancel is final, counted from the close. Every order went out before the close, and each names
# the last moment Hub may start its run (orion/schemas/intention.py ORDER_START_SEC, 120 s). From there Hub's own client waits
# at most 15 s to connect, 15 s to send and 15 s for the answer, so orion-durable-runs has the request within 3 min at the
# latest. What is left covers a slow insert there and clocks that differ between hosts. Nothing in the code bounds an insert.
CANCEL_404_FINAL_SEC = 600.0
# Consecutive failed reads of a submitted run (one per CHECK_INTERVAL_SEC) before it counts as gone.
MAX_UNREAD_READS = 30
NOTE_CAP = 300
TERMINAL = frozenset({"completed", "failed", "cancelled", "abandoned"})

MAKE_BASIS = (
    "artifact_produced = the one intention.carry durable run this take-on ordered ended completed AND Hub stored "
    "its reply on the source's route (chat_thread: a chat_history_log row in the originating session; read from "
    "Hub POST /api/intention/deliver; next_letter: an orion_letter_input row, whether or not a letter used it yet). 0 when the run failed or was cancelled, Hub refused the order, the reply "
    "could not be stored, Prime let the concern go, or the concern's horizon passed (turn promises: promise time + "
    "72 h; project steps: 7 days after the order; a chore: 24 h from the offer; an attention win or a general take-on: 24 h after the order). A project step is 1 only when its "
    "step row closed produced 1. A chore is 1 only when the reply names a pull request; a blocked email is 0. "
    "A fix from a daily letter is 1 when the reply names a pull request in this repo (note 'pull request ...') or says "
    "nothing needs fixing after a turn that received every part of the letter (note 'nothing to fix: ...'); blocked "
    "('blocked: ...'), unclear ('unclear: ...') and a run that never got a GPU ('never ran: ...') are 0. "
    "A live check of that fix is 1 when its reply is in the chat and says it works, with evidence Hub looked up "
    "('verified fixed: ...'), or says it does not ('still broken: ...'); 'not deployed ...' and unclear are 0. "
    "horizon = that deadline + 3600 s"
)

IntentionOutcome = Literal["carried", "not_carried", "let_go", "expired"]


class PrimeIntentionOpenV1(BaseModel):
    """One concern Prime took on, from the take-on until its act closes."""

    model_config = ConfigDict(extra="forbid")

    concern_id: str
    event_ref: str
    source: IntentionSource
    why: str = Field(max_length=600)
    thought_id: str
    act_id: str
    act_horizon_sec: float
    taken_at: AwareDatetime
    # Prime orders no run before this (None: at once).
    not_before: Optional[AwareDatetime] = None
    # Prime's estimate at take-on; Hub's answer (the adapter's) replaces it.
    horizon_at: AwareDatetime
    run_id: str
    correlation_id: str
    # Hub's last answer (None = not ordered yet, or not answered: send it again).
    order_status: Optional[str] = None
    order_detail: Optional[str] = Field(default=None, max_length=500)
    ordered_at: Optional[AwareDatetime] = None
    route: Optional[IntentionRoute] = None
    route_target: Optional[str] = None
    # The run's last read status, and the delivery's last answer.
    run_status: Optional[str] = None
    deliver_status: Optional[str] = None
    deliver_detail: Optional[str] = Field(default=None, max_length=500)
    # Consecutive failed reads of the run (it may be gone: pruned, or never registered).
    unread_reads: int = 0
    # A decided close whose act publish failed: only the close is retried, never the lifecycle (review M1).
    pending_close: Optional[dict[str, Any]] = None
    # Prime dropped the concern after the reply was already made: the reply is still delivered (review M2).
    detached: bool = False


class PrimeIntentionDoneV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concern_id: str
    source: IntentionSource
    outcome: IntentionOutcome
    note: str = Field(default="", max_length=NOTE_CAP)
    taken_at: AwareDatetime
    closed_at: AwareDatetime
    act_id: str
    run_id: Optional[str] = None
    pinged: Optional[bool] = None
    # What it was about, for a general take-on only: its event, or a hash of its words when it has none (``_same_again_key``).
    # The same thing can come back as a new concern, with a new id (``cooling``). Left out of the saved record when None, so
    # an image without the field reads every other entry.
    carry_ref: Optional[str] = Field(default=None, max_length=500)
    # Set while its run may still be working for nobody: the run's latest deadline. Prime asks for the cancel again until
    # orion-durable-runs says the run is over, or until this passes. Left out of the saved record when None.
    cancel_until: Optional[AwareDatetime] = None

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema: Any, handler: GetJsonSchemaHandler) -> Any:
        if handler.mode == "serialization":
            return handler({k: v for k, v in core_schema.items() if k != "serialization"})
        return handler(core_schema)

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        out = handler(self)
        for key in ("carry_ref", "cancel_until"):
            if out.get(key, 0) is None:
                del out[key]
        return out


class PrimeIntentionsStateV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["prime.intentions.v1"] = "prime.intentions.v1"
    open: list[PrimeIntentionOpenV1] = Field(default_factory=list)
    done: list[PrimeIntentionDoneV1] = Field(default_factory=list)

    def counts_as_open(self, source: str, now: datetime) -> bool:
        """A take-on of this source is open, or an ended one's run is not known to have stopped (never past its latest deadline)."""
        return any(o.source == source for o in self.open) or any(d.source == source for d in stopping(self, now))


# --- adapters ---------------------------------------------------------------------------------------------------


def adapter_for(event_ref: Optional[str]) -> ModuleType:
    """The adapter that claims this ref, else the general one. Case and outer spaces do not matter, so a ref written
    slightly differently cannot reach the general one past a specific adapter's refusal."""
    ref = (event_ref or "").strip().lower()
    return next((a for prefix, a in ADAPTERS.items() if ref.startswith(prefix)), FALLBACK)


def carry_ref(concern: PrimeConcernV1) -> str:
    """The ref an order names this concern by: its event, or its own id when it has none."""
    return concern.event_ref or f"{own_choice.CONCERN_REF_PREFIX}{concern.concern_id}"


def _same_again_key(ref: str, concern_id: str, text: Optional[str]) -> str:
    """What the wait before a second take-on goes by (``cooling``). A concern with no event is named by its own id, and that
    id is new each time it is added, so its words stand in for it. A hash, not the words: the saved record holds no more of
    them than it must. "words-" keeps it from reading as a concern id."""
    if ref != f"{own_choice.CONCERN_REF_PREFIX}{concern_id}" or not (text or "").strip():
        return ref
    words = " ".join(text.casefold().split())
    return f"{own_choice.CONCERN_REF_PREFIX}words-{hashlib.sha256(words.encode()).hexdigest()[:16]}"


def source_refusal(concern: PrimeConcernV1) -> Optional[str]:
    """The adapter's own reason this concern cannot be taken on (``take_on_refusal``, optional per adapter), or
    None. Checked before the act opens, so Prime never spends a take-on on an order Hub must refuse (#3772)."""
    check = getattr(adapter_for(concern.event_ref), "take_on_refusal", None)
    return check(concern) if check is not None else None


def can_take_on(concern: PrimeConcernV1) -> bool:
    """Whether the frame may mark this concern "you can take this on": its adapter does not refuse it."""
    return source_refusal(concern) is None


def horizon_for(concern: PrimeConcernV1) -> Optional[datetime]:
    """Prime's estimate of the concern's deadline (Hub's adapter answers the exact one). None for a general take-on: only
    the concern's own life ends it before it is taken on."""
    return adapter_for(concern.event_ref).horizon_from(concern.opened_at)


def latest_for(concern: PrimeConcernV1, now: datetime) -> Optional[datetime]:
    """What a take-on's ``not_before`` is held against: the concern's horizon, or the deadline of a run ordered now when
    the concern has none (a general take-on may not hold its one slot waiting longer than that)."""
    return horizon_for(concern) or order_horizon_for(concern, now)


# The sub-agent types the hint names. The carry turn's Agent tool lists claude, Explore, general-purpose, Plan,
# statusline-setup (read live from the FCC transcripts, 2026-11-17) plus orion-repo-agent, which the governor
# passes on every non-reading turn with `--agents` (orion/fcc/claude_spawn.py::fcc_agents_argv, #3650): project
# setting scope stays off, so the repo's .claude/agents/ is never loaded there.
CARRY_SUBAGENT_TYPES: tuple[str, ...] = ("Explore", "orion-repo-agent")
# One line, take-on turns only (#3639). `python -P -m orion.dig take-ons` counts the calls it leads to.
CARRY_SUBAGENT_HINT = (
    "Sub-agents: for a long multi-step dig or independent pieces that can run in parallel, call the Agent tool "
    'with subagent_type "Explore" (read-only search across many files) or "orion-repo-agent" (one multi-step '
    "piece in the repo that needs Bash, tests or edits on a branch); give it a self-contained brief and use the "
    "summary it returns.")


def order_horizon_for(concern: PrimeConcernV1, ordered_at: datetime) -> Optional[datetime]:
    """The deadline of a run ordered at ``ordered_at``. A source with ``order_horizon`` counts from the order
    (project_step, issue #5258; attention_win); every other source keeps the concern's own deadline. A chore has no
    ``order_horizon``: its two hours are the order's timeout, and this deadline stays the concern's 24 h."""
    from_order = getattr(adapter_for(concern.event_ref), "order_horizon", None)
    return from_order(ordered_at) if from_order is not None else horizon_for(concern)


def turn_timeout_sec(event_ref: Optional[str], default: float) -> float:
    """A source with ``TIMEOUT_SEC`` (a chore) sends that many seconds. Every other order keeps ``default``
    (the settings value, itself capped at 3600 so an env bump cannot make every carry two hours)."""
    specific = getattr(adapter_for(event_ref), "TIMEOUT_SEC", None)
    if specific is None:
        return float(default)
    return float(specific)


def carry_prompt(concern_id: str, body: str, *, source: Optional[str] = None) -> str:
    """The carry turn's prompt: the concern ref first, so the hand-back settles it when the turn completes
    (orion/prime/handback.py reads ``prime_concern:<id>`` from the PROMPT only). The sub-agent line goes last,
    after the task: how the work may be done, not part of it. ``source``: how a reply says what it found and that it needs Juniper,
    unless that source's reply already ends with a line of its own (orion/prime/gate.py)."""
    from orion.prime.gate import ENDING_INSTRUCTION, asked_for_found

    needs = f"\n\n{ENDING_INSTRUCTION}" if asked_for_found(source) else ""
    return f"prime_concern:{concern_id}\n\n{body}{needs}\n\n{CARRY_SUBAGENT_HINT}"


# --- the take-on ------------------------------------------------------------------------------------------------


def find_open(st: PrimeIntentionsStateV1, concern_id: str) -> Optional[PrimeIntentionOpenV1]:
    return next((o for o in st.open if o.concern_id == concern_id), None)


def take_on_refusal(concern_id: str, state: PrimeStateV1, st: PrimeIntentionsStateV1, now: datetime, *,
                    enabled: bool) -> Optional[str]:
    """Why a take-on cannot go, or None. Never silent: the reason is shown in Prime's next frame (S-1.1)."""
    if not enabled:
        return "taking a concern on is switched off"
    concern = next((c for c in state.concerns if c.concern_id == concern_id), None)
    if concern is None:
        return f"I hold no concern {concern_id[:40]!r}"
    if concern.graded == "settled":
        return "that concern is already settled"
    refused = source_refusal(concern)
    if refused is not None:
        return refused
    if find_open(st, concern_id) is not None:
        return "I already took that concern on; its run is not finished"
    if any(d.concern_id == concern_id for d in st.done):
        return "I already took that concern on once (one run per concern)"
    held = cooling(st, concern, now)
    if held is not None:
        ended, wait, why = held
        again = ended.closed_at + timedelta(seconds=wait)
        return (f"I already took something on about this same thing, and that ended {ended.closed_at:%Y-%m-%d %H:%MZ}: {why}. "
                f"I can take it on again after {again:%Y-%m-%d %H:%MZ}")
    same = same_thing_open(st, concern, state.concerns)
    if same is not None:
        return (f"I already took something on about this same thing, and that is not over yet (concern {same.concern_id}). "
                "This one stays held until it is")
    busy = open_same_kind(st, concern)
    if busy is not None:
        return (f"I am already carrying {ONE_AT_A_TIME[busy.source]} (concern {busy.concern_id}), and I carry one at a "
                "time. This one stays held until that one closes. Letting that concern go frees the slot, unless its "
                "run is already done")
    live = stopping_same_kind(st, concern, now)
    if live is not None:
        return (f"the run of {ONE_AT_A_TIME[live.source]} (concern {live.concern_id}) was told to stop and that is not confirmed "
                "yet, and I carry one at a time. This one stays held until it is, or until "
                f"{live.cancel_until:%Y-%m-%d %H:%MZ} at the latest")
    horizon = horizon_for(concern)
    if horizon is not None and now >= horizon - timedelta(seconds=MIN_RUN_ROOM_SEC):
        return f"its horizon ({horizon.strftime('%Y-%m-%d %H:%MZ')}) leaves no room for a run"
    return None


def parse_not_before(raw: Any, now: datetime, horizon: Optional[datetime]) -> tuple[Optional[datetime], Optional[str]]:
    """(not_before or None = at once, refusal). A time already past means at once. A naive time is UTC."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, None
    try:
        when = raw if isinstance(raw, datetime) else datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None, f"not_before {str(raw)[:60]!r} is not an ISO time"
    if when.tzinfo is None:
        from datetime import timezone

        when = when.replace(tzinfo=timezone.utc)
    if when <= now:
        return None, None
    if horizon is not None and when >= horizon - timedelta(seconds=MIN_RUN_ROOM_SEC):
        return None, (f"not_before {when.strftime('%Y-%m-%d %H:%MZ')} is too close to the concern's horizon "
                      f"({horizon.strftime('%Y-%m-%d %H:%MZ')}) to leave a run room")
    return when, None


def make_act(concern_id: str, *, source: str, horizon_sec: float, event_ref: Optional[str] = None) -> ActV1:
    """``event_ref``: the concern's. An act for a want names the want in ``goal_ref``. Its 1 says that a reply was stored, never that the
    want is met: only Orion's own turn says that."""
    return build_act(actor=ACTOR, verb="make", key=f"{OBJECT_PREFIX}{concern_id}",
    **act_signal_for("make", ACTOR, horizon_sec=float(horizon_sec), basis=MAKE_BASIS),
                     object_ref=f"{OBJECT_PREFIX}{concern_id}",
                     test_before=f"intention_source:{source}", goal_ref=goal_ref_of(event_ref))


def act_horizon_sec(horizon_at: datetime, now: datetime) -> float:
    return max(ACT_GRACE_SEC, (horizon_at - now).total_seconds() + ACT_GRACE_SEC)


def take_on(st: PrimeIntentionsStateV1, concern: PrimeConcernV1, *, why: str, thought_id: str, act: ActV1,
            horizon_sec: float, not_before: Optional[datetime], now: datetime) -> PrimeIntentionsStateV1:
    from orion.schemas.intention import intention_correlation_id, intention_run_id

    adapter = adapter_for(concern.event_ref)
    op = PrimeIntentionOpenV1(
        concern_id=concern.concern_id, event_ref=carry_ref(concern), source=adapter.SOURCE, why=why[:600],
        thought_id=thought_id, act_id=act.act_id, act_horizon_sec=horizon_sec, taken_at=now, not_before=not_before,
        horizon_at=order_horizon_for(concern, not_before or now), run_id=intention_run_id(concern.concern_id),
        correlation_id=intention_correlation_id(concern.concern_id))
    return st.model_copy(update={"open": [*st.open, op]})


def update_open(st: PrimeIntentionsStateV1, op: PrimeIntentionOpenV1) -> PrimeIntentionsStateV1:
    return st.model_copy(update={"open": [op if o.concern_id == op.concern_id else o for o in st.open]})


def open_ids(st: PrimeIntentionsStateV1) -> set[str]:
    return {o.concern_id for o in st.open}


# Also one at a time, kept where they are offered: orion/chores/turn.py, orion/chores/letter_chore.py and the choosing turn in
# services/orion-mind/app/prime_loop.py. Each asks ``counts_as_open``.
OFFERED_ONE_AT_A_TIME = frozenset({"chore", "letter_chore", "letter_verify", "project_choice"})


def open_same_kind(st: PrimeIntentionsStateV1, concern: PrimeConcernV1) -> Optional[PrimeIntentionOpenV1]:
    """The open take-on that holds this concern back (``ONE_AT_A_TIME``), or None."""
    source = adapter_for(concern.event_ref).SOURCE
    return next((o for o in st.open if o.source == source), None) if source in ONE_AT_A_TIME else None


def same_thing_open(st: PrimeIntentionsStateV1, concern: PrimeConcernV1,
                    concerns: Iterable[PrimeConcernV1]) -> Optional[PrimeIntentionOpenV1]:
    """The open general take-on about the same thing as this concern, or None. ``cooling`` holds back the next one about it only
    once the first has ended, so without this one thing could get two runs. ``concerns``: the held ones, for their words."""
    if adapter_for(concern.event_ref) is not FALLBACK:
        return None
    words = {c.concern_id: c.text for c in concerns}

    def key(ref: str, concern_id: str, text: Optional[str]) -> str:
        # Two offers of one want are the same thing while a run is open. ``cooling`` still goes by the offer: a new touch is news.
        return goal_ref_of(ref) or _same_ref(_same_again_key(ref, concern_id, text))

    mine = key(carry_ref(concern), concern.concern_id, concern.text)
    return next((o for o in st.open if o.source == FALLBACK.SOURCE and o.concern_id != concern.concern_id
                 and key(o.event_ref, o.concern_id, words.get(o.concern_id)) == mine), None)


def may_have_started(op: PrimeIntentionOpenV1) -> bool:
    """Whether a run may be working for this take-on: Hub accepted it, or an order went out and no answer said that it only waits."""
    if op.run_status in TERMINAL or op.order_status in (None, "refused"):
        return False
    return op.order_status in ("submitted", "exists") or not (op.order_detail or "").startswith(WAITING_PREFIX)


def general_wait(st: PrimeIntentionsStateV1, op: PrimeIntentionOpenV1, now: datetime) -> Optional[str]:
    """Why this take-on must wait for another one's run, in the third person (Juniper reads it), or None. One whose run may have
    started already never waits: its order goes out again until Hub says what became of it. The rest go in the order they were
    taken on, so exactly one is next."""
    if op.source not in WAITS_ITS_TURN or may_have_started(op):
        return None
    rule = "Orion carries one thing of this kind at a time"
    others = [o for o in st.open if o.source == op.source and o.concern_id != op.concern_id]
    running = next((o for o in others if may_have_started(o)), None)
    if running is not None:
        return f"something else Orion took on may still be running (concern {running.concern_id}), and {rule}"
    live = next((d for d in stopping(st, now) if d.source == op.source), None)
    if live is not None:
        return f"the run of concern {live.concern_id} was told to stop and that is not confirmed yet, and {rule}"
    earlier = [o.concern_id for o in st.open].index(op.concern_id) if find_open(st, op.concern_id) is not None else len(st.open)
    first = next((o for o in st.open[:earlier] if o.source == op.source and order_due(o, now)), None)
    return f"something Orion took on before it goes first (concern {first.concern_id}), and {rule}" if first is not None else None


def owed_cancels(st: PrimeIntentionsStateV1) -> list[PrimeIntentionDoneV1]:
    return [d for d in st.done if d.cancel_until is not None]


def no_run_is_final(done: PrimeIntentionDoneV1, now: datetime) -> bool:
    """Whether "no such run" means there will be none. Never for a letter fix: its start goes through Cortex, which has no
    last moment to start one, so only the run's latest deadline ends the asking."""
    return done.source not in ("letter_chore", "letter_verify") and now >= done.closed_at + timedelta(seconds=CANCEL_404_FINAL_SEC)


def with_unused_reply(done: PrimeIntentionDoneV1) -> PrimeIntentionDoneV1:
    said = f". Its run {OBJECT_PREFIX.rstrip(':')}-{done.concern_id} had already finished; its reply was not passed on"
    return done.model_copy(update={"note": done.note[:NOTE_CAP - len(said)] + said})


def stopping(st: PrimeIntentionsStateV1, now: datetime) -> list[PrimeIntentionDoneV1]:
    """Ended take-ons whose run is not known to be over yet. Never past the run's latest deadline."""
    return [d for d in st.done if d.cancel_until is not None and now < d.cancel_until]


def stopping_same_kind(st: PrimeIntentionsStateV1, concern: PrimeConcernV1, now: datetime) -> Optional[PrimeIntentionDoneV1]:
    """The ended take-on whose run still counts as open for this concern's kind (``ONE_AT_A_TIME``), or None."""
    source = adapter_for(concern.event_ref).SOURCE
    return next((d for d in stopping(st, now) if d.source == source), None) if source in ONE_AT_A_TIME else None


def update_done(st: PrimeIntentionsStateV1, done: PrimeIntentionDoneV1) -> PrimeIntentionsStateV1:
    return st.model_copy(update={"done": [done if d.act_id == done.act_id else d for d in st.done]})


def _same_ref(ref: Optional[str]) -> str:
    return (ref or "").strip().lower()


def _still_holds(done: PrimeIntentionDoneV1, now: datetime) -> bool:
    """Whether this entry may still hold something back: its run, or its event. Two days, because the end before the newest
    one decides how long the newest one counts."""
    return (done.cancel_until is not None and now < done.cancel_until) or (
        done.carry_ref is not None and now < done.closed_at + timedelta(seconds=2 * RETAKE_SEC))


def cooling(st: PrimeIntentionsStateV1, concern: PrimeConcernV1,
            now: datetime) -> Optional[tuple[PrimeIntentionDoneV1, float, str]]:
    """(the newest general take-on about the same thing, how long its end counts, why) while it still counts, or None.
    A dropped concern can be added again at once and gets a new id, so the id alone does not say "once". The same thing is
    the same event, or for a concern with none the same words. One written in other words is a new concern."""
    if adapter_for(concern.event_ref) is not FALLBACK:
        return None
    ref = _same_ref(_same_again_key(carry_ref(concern), concern.concern_id, concern.text))
    return _still_counts([d for d in st.done if d.carry_ref is not None and _same_ref(d.carry_ref) == ref], now)


def cooling_goals(st: PrimeIntentionsStateV1, now: datetime) -> set[str]:
    """The wants (``want:<id>``) whose last take-on is open or still counts, by any offer of them. For what no event brings back
    (orion/prime/wants_menu.py): a new touch is news and goes by its own offer, a list that is read each thought is not."""
    ended: dict[str, list[PrimeIntentionDoneV1]] = {}
    for d in st.done:
        if goal := goal_ref_of(d.carry_ref):
            ended.setdefault(goal, []).append(d)
    return ({g for o in st.open if (g := goal_ref_of(o.event_ref))}
            | {goal for goal, same in ended.items() if _still_counts(same, now) is not None})


def _still_counts(same: list[PrimeIntentionDoneV1], now: datetime) -> Optional[tuple[PrimeIntentionDoneV1, float, str]]:
    """``cooling``'s answer for the ended take-ons about one thing, oldest first."""
    if not same:
        return None
    last = same[-1]
    if last.outcome == "carried":
        wait, why = RETAKE_SEC, "its reply was stored, so I wait a day"
    elif last.outcome == "let_go":
        wait, why = RETAKE_SEC, "I let it go, so I wait a day"
    elif any(d.outcome not in ("carried", "let_go") and last.closed_at - d.closed_at < timedelta(seconds=RETAKE_SEC)
             for d in same[:-1]):
        wait, why = RETAKE_SEC, "the second time in a day that no reply came of it, so I wait a day"
    else:
        wait, why = RETAKE_FAILED_SEC, "no reply came of it, so I wait two hours"
    return (last, wait, why) if now < last.closed_at + timedelta(seconds=wait) else None


def no_take_on_ids(st: PrimeIntentionsStateV1, concerns: Iterable[PrimeConcernV1], now: datetime) -> set[str]:
    """Concerns the frame must not mark "you can take this on": already taken on, open or ended, every one held back by an
    open take-on of its own kind (or by an ended one whose run is not known to have stopped), and one about something just
    carried or still open (``take_on_refusal`` would refuse it)."""
    concerns = list(concerns)
    return (open_ids(st) | {d.concern_id for d in st.done}
            | {c.concern_id for c in concerns if open_same_kind(st, c) is not None or stopping_same_kind(st, c, now) is not None
               or cooling(st, c, now) is not None or same_thing_open(st, c, concerns) is not None or _no_room(c, now)})


def _no_room(concern: PrimeConcernV1, now: datetime) -> bool:
    """Its horizon leaves no room for a run, so a take-on is refused (issue #5647)."""
    horizon = horizon_for(concern)
    return horizon is not None and now >= horizon - timedelta(seconds=MIN_RUN_ROOM_SEC)


def finish(st: PrimeIntentionsStateV1, op: PrimeIntentionOpenV1, *, outcome: IntentionOutcome, note: str,
           now: datetime, pinged: Optional[bool] = None, cancel_until: Optional[datetime] = None,
           concern_text: Optional[str] = None) -> PrimeIntentionsStateV1:
    """``concern_text``: the concern's words, for a general take-on with no event behind it (``_same_again_key``).
    ``cancel_until``: its run may still work, orion-durable-runs has not said otherwise, and this is the run's latest deadline."""
    done = PrimeIntentionDoneV1(concern_id=op.concern_id, source=op.source, outcome=outcome, note=note[:NOTE_CAP],
                                taken_at=op.taken_at, closed_at=now, act_id=op.act_id,
                                run_id=op.run_id if op.order_status in ("submitted", "exists") else None, pinged=pinged,
                                carry_ref=(_same_again_key(op.event_ref, op.concern_id, concern_text)
                                           if op.source == FALLBACK.SOURCE else None),
                                cancel_until=cancel_until if cancel_until is not None and now < cancel_until else None)
    ended = [*st.done, done]
    # MAX_DONE is a size, not a time: an entry that still holds something back stays past it.
    return st.model_copy(update={"open": [o for o in st.open if o.concern_id != op.concern_id],
                                 "done": [d for d in ended[:-MAX_DONE] if _still_holds(d, now)] + ended[-MAX_DONE:]})


def run_may_live(op: PrimeIntentionOpenV1, now: datetime) -> bool:
    """Whether closing this intention could leave a run working for nobody. An unanswered order may have started one: only
    its answer was lost. Not when the run is known to have ended, Hub refused the order, or ``not_before`` still held it."""
    if op.detached or op.run_status in TERMINAL or op.order_status == "refused":
        return False
    return op.order_status is not None or op.not_before is None or now >= op.not_before


def order_due(op: PrimeIntentionOpenV1, now: datetime) -> bool:
    """The order should be sent (again) now: not answered yet (or unavailable) and not held by not_before."""
    if op.order_status in ("submitted", "exists", "refused"):
        return False
    return op.not_before is None or now >= op.not_before


def past_horizon(op: PrimeIntentionOpenV1, now: datetime) -> bool:
    return now >= op.horizon_at + timedelta(seconds=ACT_GRACE_SEC)


def run_terminal(run: Optional[dict[str, Any]]) -> tuple[Optional[str], str]:
    """(terminal status or None while running, a short note) from ``GET /runs/<run_id>``."""
    if not isinstance(run, dict):
        return None, "unread"
    status = str(run.get("status") or "")
    if status not in TERMINAL:
        return None, status or "unknown"
    if status == "completed":
        return status, "the carry run completed"
    err = str(run.get("error") or "no error recorded")
    return status, f"the carry run ended {status}: {err}"[:NOTE_CAP]


# --- concern upkeep ---------------------------------------------------------------------------------------------


def keep_taken_on(state: PrimeStateV1, st: PrimeIntentionsStateV1, now: datetime) -> PrimeStateV1:
    """A concern Prime took on does not fade while its run is open: the whether is settled, only the doing
    remains. Bounded: the intention itself closes at its horizon."""
    taken = {o.concern_id for o in st.open}
    if not taken:
        return state
    return state.model_copy(update={"concerns": [
        c.model_copy(update={"last_evidence_at": now}) if c.concern_id in taken else c for c in state.concerns]})


def age_out(state: PrimeStateV1, st: PrimeIntentionsStateV1, now: datetime, *, keep: Collection[str] = ()) -> PrimeStateV1:
    """"Not yet" has an end: a concern whose adapter gives it a horizon that passed, not taken on, leaves Prime's list.
    ``keep``: concerns that stay although it passed. Not something that won attention: that always ends after its day."""
    taken = open_ids(st)
    ended = {d.concern_id: d.outcome for d in st.done}
    kept: list[PrimeConcernV1] = []
    for c in state.concerns:
        horizon = horizon_for(c)
        kept_for_now = c.concern_id in keep and adapter_for(c.event_ref).SOURCE != "attention_win"
        if horizon is None or c.concern_id in taken or now < horizon or kept_for_now:
            kept.append(c)
            continue
        hours = (horizon - c.opened_at).total_seconds() / 3600.0
        why = (f"I took it on and it ended {ended[c.concern_id]}" if c.concern_id in ended
               else "already settled" if c.graded == "settled" else "I never took it on")
        state = close_concern(state, c, end="lapsed", now=now, note=f"aged out: its {hours:.0f} h horizon passed; {why}")
        state = note_change(state, f"a concern aged out at its horizon ({why}): {c.text[:120]!r}",
                            code="concern_lapsed", ref=f"prime_concern:{c.concern_id}", at=now)
    return state.model_copy(update={"concerns": kept})


# --- the frame --------------------------------------------------------------------------------------------------


def _age(now: datetime, then: datetime) -> str:
    secs = max(0, int((now - then).total_seconds()))
    return f"{secs // 60} min ago" if secs < 7200 else f"{secs // 3600} h ago"


FRAME_DETAIL_MAX = 200


def frame_lines(st: PrimeIntentionsStateV1, now: datetime) -> list[str]:
    out = []
    for o in st.open:
        if o.order_status is None and o.not_before is not None and now < o.not_before:
            doing = f"waiting until {o.not_before.strftime('%Y-%m-%d %H:%MZ')} as I chose"
        elif o.order_status in ("submitted", "exists"):
            doing = f"run {o.run_id} {o.run_status or 'ordered'}"
            if o.deliver_status:
                doing += f", reply {o.deliver_status}"
                if o.deliver_status == "unavailable" and o.deliver_detail:
                    doing += f" ({' '.join(o.deliver_detail.split())[:FRAME_DETAIL_MAX]})"
        elif o.order_status == "unavailable" and (o.order_detail or "").startswith(WAITING_PREFIX):
            doing = f"{o.order_detail}. It starts by itself when that is over"
        else:
            doing = f"order not taken yet ({o.order_detail or 'unanswered'})"
        out.append(f"- concern {o.concern_id} ({o.source}), taken on {_age(now, o.taken_at)}: {doing}; horizon "
                   f"{o.horizon_at.strftime('%Y-%m-%d %H:%MZ')}")
    live = stopping(st, now)
    for d in [*(d for d in live if d not in st.done[-3:]), *st.done[-3:]]:
        line = f"- concern {d.concern_id} ({d.source}) ended {d.outcome} {_age(now, d.closed_at)}: {d.note}"
        if d in live:
            line += ". Its run was told to stop and that is not confirmed yet"
            if d.source in ONE_AT_A_TIME or d.source in OFFERED_ONE_AT_A_TIME:
                line += (f", so I take on nothing else of this kind until it is, or until {d.cancel_until:%Y-%m-%d %H:%MZ} "
                         "at the latest")
            elif d.source in WAITS_ITS_TURN:
                line += f", so the next one of this kind waits until it is, or until {d.cancel_until:%Y-%m-%d %H:%MZ} at the latest"
        out.append(line)
    return out or ["(nothing taken on yet)"]


__all__ = [
    "ACT_GRACE_SEC", "ADAPTERS", "FALLBACK", "WAITING_PREFIX", "WAITS_ITS_TURN", "general_wait", "may_have_started", "same_thing_open", "ONE_AT_A_TIME", "OFFERED_ONE_AT_A_TIME", "CHECK_INTERVAL_SEC", "INTENTIONS_KEY", "INTENTION_COMPONENT", "MAKE_BASIS", "MAX_DONE",
    "RETAKE_SEC", "MAX_UNREAD_READS", "MIN_RUN_ROOM_SEC", "OBJECT_PREFIX", "PrimeIntentionDoneV1", "PrimeIntentionOpenV1", "PrimeIntentionsStateV1",
    "CARRY_SUBAGENT_HINT", "CARRY_SUBAGENT_TYPES", "act_horizon_sec", "adapter_for", "age_out", "can_take_on", "carry_prompt", "carry_ref", "cooling", "cooling_goals", "CANCEL_404_FINAL_SEC", "RETAKE_FAILED_SEC", "stopping", "stopping_same_kind", "owed_cancels", "no_run_is_final", "with_unused_reply", "update_done", "find_open", "finish", "frame_lines", "latest_for", "open_same_kind",
    "horizon_for", "order_horizon_for", "turn_timeout_sec", "keep_taken_on", "make_act", "no_take_on_ids", "open_ids", "order_due", "parse_not_before", "past_horizon", "run_may_live", "run_terminal",
    "source_refusal",
    "take_on", "take_on_refusal", "update_open",
]
