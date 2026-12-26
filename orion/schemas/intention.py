"""Intentions Orion takes on (Step -1 of docs/superpowers/specs/2026-11-13-choice-as-expected-free-energy-design.md).

One primitive; a source with no adapter of its own goes through the general one (``own_choice``). Prime holds a concern; with the ``take_on`` move it decides to carry the
concern through. Prime opens a ``make`` act (actor ``prime``, ``object_ref intention:<concern_id>``) and orders ONE
durable run from Hub. Hub calls the source's adapter (orion/prime/intention.py ``ADAPTERS``), builds the brief and
submits the run (workflow ``intention.carry``, family ``durable.intention``, tier 1 by Juniper's decision 2026-11-13).
The run is one unified turn (session ``orion_intention``) whose prompt starts with ``prime_concern:<id>``, so the
turn hand-back settles the concern. When the run is terminal, Prime asks Hub to deliver the reply on the adapter's
route and closes the act: 1 = the reply was stored on its route.

    Prime  --IntentionOrderV1  (POST INTENTION_ORDER_PATH)-->   Hub  --DurableRunRequestV1-->  orion-durable-runs
    Prime  <--IntentionOrderResultV1--                          Hub
    Prime  --GET /runs/<run_id>-->                                                             orion-durable-runs
    Prime  --IntentionDeliverV1 (POST INTENTION_DELIVER_PATH)--> Hub: chat thread history + one outreach attempt
    Prime  <--IntentionDeliverResultV1--                         Hub

HTTP only: no new bus channel, no new table.

ROLLOUT: ``intention.carry`` is an ADDITIVE ``DurableWorkflowV1`` value on ``Literal``/``extra="forbid"`` models.
Deploy the state consumers (orion-sql-writer, orion-hub, orion-actions) and orion-cortex-orch, then
orion-durable-runs, and orion-mind (Prime, the only producer of orders) last.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from uuid import NAMESPACE_URL, uuid5

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_serializer

from orion.schemas.prime_gate import PrimeGateAnswerV1, PrimeGateNoticeV1

INTENTION_CARRY_WORKFLOW = "intention.carry"
# The want family (config/physiology/families.yaml, tier 1) and act-ledger actor of the run's own act.
INTENTION_FAMILY = "durable.intention"
# The carry turn's Hub session. Prime's turn hand-back reads it as "intention" (orion/prime/handback.py); the
# loop guard keys on it: a promise made inside this session opens no concern.
INTENTION_SESSION_ID = "orion_intention"
INTENTION_CARRY_TAG = "intention_carry"
INTENTION_CARRY_STEP_KEY = "carry"
INTENTION_CARRY_NODES: tuple[str, ...] = ("harness_step", "finish")
INTENTION_ORDER_PATH = "/api/intention/run"
INTENTION_DELIVER_PATH = "/api/intention/deliver"
# Prime says that it can read ``IntentionDeliverResultV1.found``: ``?reads=found``. An older Hub ignores it.
INTENTION_READS_FOUND = "found"
# The carry turn's budget per attempt (the attempt timer and Hub's turn limit derive from it; the FCC motor gets it
# minus the 30 s reply grace and Hub's 330 s finalize reserve). 1800 -> 3600 (#3354): the first live carry (a "look
# into X" dig on the agent lane, Bonsai 2 27B) needed ~1,757 s of FCC work in total (attempt 1 cut at its 1,440 s
# motor budget, attempt 2 finished in 317 s from the carried findings); consult turns on the same seam run at 3600.
INTENTION_TURN_TIMEOUT_SEC = 3600.0
# How long after an order leaves Prime Hub may still start its run (``IntentionOrderV1.start_by``). Prime itself waits 45 s for the
# answer and then sends the order again, so a run started later than this answers nobody.
ORDER_START_SEC = 120.0
CONCERN_ID_PATTERN = r"^[0-9a-f]{16}$"

# One value per adapter. ``letter_thread`` was declared for a letter adapter that was never built: a letter thread is an
# ``own_choice`` take-on. It stays readable, nothing makes it. ``project_step`` is the Swing B project-folder carry (slice 2).
# ``project_choice`` is the choosing turn (issue #5273).
# ``chore`` is one open GitHub issue (orion/prime/intention_sources/chore.py). Route ``chore_pr``.
# ``attention_win`` is something that won Orion's attention (orion/prime/intention_sources/attention_win.py). Route
# ``next_letter``. Deploy orion-hub and orion-durable-runs before orion-mind offers it: an older Hub refuses the order,
# and a refusal spends the concern's one run.
# ADDITIVE on these Literals (extra=forbid). An older Hub rejects route chore_pr, and an older
# durable-runs rejects timeout 7200. Prime retries both. Deploy orion-thought, orion-prediction,
# and orion-mind first: an older now reader drops a chore item and keeps the rest of the now.
# It does not answer 422. Then orion-durable-runs. Hub is last: it accepts the order and writes
# the first chore row.
# ``letter_chore`` is one fix picked from a written daily letter (orion/chores/letter_chore.py), route
# ``letter_chore_pr``. Its order goes through Cortex, so orion-cortex-orch validates the brief too: deploy
# orion-durable-runs and orion-cortex-orch before orion-hub, and orion-mind (which offers it) last.
# ``letter_verify`` is the live check of that fix once it is merged (orion/chores/letter_verify.py), route
# ``letter_verify_chat``. Same order of deploy.
# ``own_choice`` is every concern no adapter claims (orion/prime/intention_sources/own_choice.py), route ``next_letter``.
# Same deploy rule: orion-durable-runs and orion-hub before orion-mind. An older Hub answers 422 to
# ``IntentionOrderV1.concern_text``, and an older durable-runs 422 to the source; Prime sends the order again either way.
IntentionSource = Literal["turn_promise", "letter_thread", "project_step", "project_choice", "chore",
                          "letter_chore", "attention_win", "letter_verify", "own_choice"]
IntentionRoute = Literal["chat_thread", "next_letter", "notes_only", "chore_pr", "letter_chore_pr", "letter_verify_chat"]

def intention_run_id(concern_id: str) -> str:
    """One durable run per take-on (no retries in v1), so one per concern."""
    return f"intention-{concern_id}"


def intention_correlation_id(concern_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"orion:intention:{concern_id}"))


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IntentionSourceV1(_Model):
    """What an adapter returns for one concern: the turn's task, its deadline and where the result goes."""

    source: IntentionSource
    # The concern's own deadline (the run's admission deadline: WantWindowV1.latest).
    horizon_at: AwareDatetime
    prompt: str = Field(min_length=1, max_length=20000)
    route: IntentionRoute
    # chat_thread: the chat session_id of the originating exchange.
    route_target: Optional[str] = Field(default=None, max_length=200)
    # harness_turn_trace:<corr>#promises_made[i] (the intention ledger's reference form).
    quote_ref: Optional[str] = Field(default=None, max_length=300)
    # What recall searches for during the turn.
    retrieval_query: Optional[str] = Field(default=None, max_length=1000)
    # When Orion made the promise (turn_promise: the harness_turn_trace row's created_at). The carry run's want
    # opens here: its body-economy rank is the promise's age (#3640). None: the run's own request time.
    promised_at: Optional[AwareDatetime] = None
    # Project folder for a ``project_step`` carry. None for every other source. The governor accepts only a
    # path under ``/mnt/orion-fcc/projects/`` (``orion.dig.project.assert_workdir_under_root``).
    workdir: Optional[str] = Field(default=None, max_length=500)
    # True when a ``project_step`` belongs to a project whose scope card says ``needs_hecate``.
    # Hub checks the weekly hecate budget + strict cabinet heat and routes the step to ``agent-deep``.
    needs_hecate: bool = False


class IntentionOrderV1(_Model):
    """``POST {HUB}/api/intention/run``: Prime took a concern on and orders its one carry run."""

    schema_version: Literal["intention.order.v1"] = "intention.order.v1"
    concern_id: str = Field(pattern=CONCERN_ID_PATTERN)
    # The concern's event_ref: the adapter is chosen by its prefix.
    event_ref: str = Field(min_length=1, max_length=500)
    run_id: str = Field(min_length=6, max_length=80)
    correlation_id: str = Field(min_length=1, max_length=200)
    prime_act_id: str = Field(min_length=1, max_length=200)
    why: str = Field(min_length=1, max_length=600)
    # 7200 is a chore or letter_chore order only (adapter TIMEOUT_SEC). The default stays 3600, and
    # PRIME_INTENTION_TURN_TIMEOUT_SEC stays le=3600, so an env bump cannot make every carry two hours.
    # An older orion-hub or orion-durable-runs still has le=3600 and answers 422, which Prime retries.
    # Deploy orion-thought, orion-prediction, and orion-mind before Hub writes the first chore row
    # (an older now reader drops a chore item and keeps the rest; it does not answer 422). Deploy
    # orion-durable-runs before
    # Hub puts 7200 on the brief. Hub is last: it accepts the order and writes the row.
    timeout_sec: float = Field(default=INTENTION_TURN_TIMEOUT_SEC, ge=60.0, le=7200.0)
    # The latest deadline Prime's take-on act can wait for. Hub never gives the run a later one, so an order answered
    # late cannot finish after its act closed. (A pause for a body session still moves a run's own deadline later.) Sent for a letter_chore, an own_choice and an
    # attention_win: an orion-hub from before PR #5769 answers 422, which Prime retries. orion-durable-runs never sees this key: the
    # brief and the run's deadline carry the smaller of the two times, under the names they always had.
    horizon_at: Optional[AwareDatetime] = None
    # What the concern says (PrimeConcernV1.text). Sent for ``own_choice`` only: Hub has no other way to know it, and an
    # older orion-hub answers 422 to an unknown key.
    concern_text: Optional[str] = Field(default=None, max_length=1000)
    # The need that brought the want this order is about (orion/prime/wants.py). Sent only for a want a silence of Juniper's brought, while
    # ORION_NEED_REACH_ENABLED is on. An older orion-hub answers 422 to it, which Prime retries: deploy orion-hub first.
    for_need: Optional[Literal["connection"]] = None
    # Hub starts no run after this. Without it an order stuck in Hub could start one after Prime had closed the take-on and
    # read "no such run" as the end of it. Sent with every order: an older orion-hub answers 422, which Prime retries.
    start_by: Optional[AwareDatetime] = None
    # What Juniper is told about this take-on (orion/schemas/prime_gate.py). An older orion-hub answers 422 to it, which Prime
    # retries: deploy orion-hub first.
    gate: Optional[PrimeGateNoticeV1] = None


IntentionOrderStatus = Literal["submitted", "exists", "refused", "unavailable"]


class IntentionOrderResultV1(_Model):
    """Hub's answer. ``submitted``/``exists``: follow ``run_id``. ``refused``: the adapter refused
    (no promise record, a carry turn's own promise, past the horizon) or durable-runs answered 4xx; ``detail`` says
    which. ``unavailable``: transient (no Postgres pool, durable-runs down or 5xx): Prime sends it again."""

    schema_version: Literal["intention.order_result.v1"] = "intention.order_result.v1"
    concern_id: str
    run_id: Optional[str] = None
    status: IntentionOrderStatus
    detail: Optional[str] = Field(default=None, max_length=500)
    source: Optional[IntentionSource] = None
    horizon_at: Optional[AwareDatetime] = None
    route: Optional[IntentionRoute] = None
    route_target: Optional[str] = Field(default=None, max_length=200)
    # What the gate stored. Only on the answer to an order with ``gate``, and left off the wire otherwise, so a Prime from before
    # the gate still reads the answer.
    gate: Optional[PrimeGateAnswerV1] = None

    @model_serializer(mode="wrap")
    def _omit_unset_gate(self, handler):
        data = handler(self)
        if isinstance(data, dict) and data.get("gate") is None:
            data.pop("gate", None)
        return data


class IntentionCarryBriefV1(_Model):
    """``DurableRunRequestV1.brief`` for ``intention.carry``. ``intention`` is a required literal so the brief is
    never confused with another member of the brief union (they all forbid unknown keys)."""

    intention: Literal["intention.carry"]
    concern_id: str = Field(pattern=CONCERN_ID_PATTERN)
    source: IntentionSource
    prime_act_id: str = Field(min_length=1, max_length=200)
    # Starts with ``prime_concern:<concern_id>`` (the hand-back settles the concern when the turn completes).
    prompt: str = Field(min_length=1, max_length=20000)
    route: IntentionRoute
    route_target: Optional[str] = Field(default=None, max_length=200)
    quote_ref: Optional[str] = Field(default=None, max_length=300)
    horizon_at: AwareDatetime
    retrieval_query: Optional[str] = Field(default=None, max_length=1000)
    # Same ceiling as IntentionOrderV1.timeout_sec. Only a chore or letter_chore brief sends 7200. Deploy
    # orion-durable-runs before orion-hub puts 7200 on this brief (an older image answers 422).
    timeout_sec: float = Field(default=INTENTION_TURN_TIMEOUT_SEC, ge=60.0, le=7200.0)
    # IntentionSourceV1.promised_at: the want's opened_at in orion-durable-runs (app/run_bids.py, #3640). ROLLOUT:
    # additive on an extra=forbid model -- deploy orion-durable-runs before orion-hub (an older durable-runs answers
    # 422, which Hub reports as ``unavailable`` and Prime re-sends).
    promised_at: Optional[AwareDatetime] = None
    # IntentionSourceV1.workdir. Omitted from every dump when unset, so a turn_promise / letter_thread order
    # stays byte-compatible with an older orion-durable-runs (extra=forbid would 422 on a null key). A set
    # path is additive: deploy orion-durable-runs before orion-hub sends one. The governor must be deployed
    # before Hub copies it onto HarnessRunRequestV1.workspace (an older governor ignores that key).
    workdir: Optional[str] = Field(default=None, max_length=500)
    # git HEAD in ``workdir`` at order time, so the step close can tell a new commit from the one already
    # there. Omitted when unset (same deploy rule as ``workdir``: an older durable-runs 422s on an unknown key).
    head_before: Optional[str] = Field(default=None, max_length=64)
    # False: the before-HEAD read failed (missing folder, git exit 128). An empty repo is True with
    # ``head_before`` omitted. Omitted when unset, same deploy rule as ``workdir``. Close must not
    # treat a missing flag as a failed read: only an explicit False is unread.
    head_before_ok: Optional[bool] = None
    # Which input the step prompt was handed: cited now items (the step ledger is shown as
    # well), or only the step ledger.
    # Omitted when neither (``none``), same deploy rule as ``workdir``: an older durable-runs
    # 422s on an unknown key. Deploy durable-runs before Hub sends ``now_cites`` or ``ledger``.
    lived_source: Optional[Literal["now_cites", "ledger"]] = None

    @model_serializer(mode="wrap")
    def _omit_unset_workdir(self, handler):
        data = handler(self)
        if isinstance(data, dict):
            for key in ("workdir", "head_before", "head_before_ok", "lived_source"):
                if data.get(key) is None:
                    data.pop(key, None)
        return data


class IntentionDeliverV1(_Model):
    """``POST {HUB}/api/intention/deliver``: the carry run is completed; put its reply on its route."""

    schema_version: Literal["intention.deliver.v1"] = "intention.deliver.v1"
    concern_id: str = Field(pattern=CONCERN_ID_PATTERN)
    run_id: str = Field(min_length=6, max_length=80)
    correlation_id: str = Field(min_length=1, max_length=200)
    route: IntentionRoute
    route_target: Optional[str] = Field(default=None, max_length=200)


IntentionDeliverStatus = Literal["published", "already_delivered", "not_ready", "failed", "refused", "unavailable"]


class IntentionDeliverResultV1(_Model):
    """``already_delivered`` (``stored`` true): a ``chat_history_log`` row with this intention's correlation id is
    in the thread (route ``next_letter``: its ``orion_letter_input`` row exists). That row is the only proof that
    closes Prime's act 1. ``published``: the reply was published
    on the bus (sent live, or written to the thread's history only) and its row is not visible yet: ask again.
    ``pinged``: it was sent live through the normal outreach gates (quiet hours, the shared daily cap, the
    economy); ``ping_reason`` is the outreach decision's reason either way. ``not_ready``: the run is not
    completed. ``failed``: the run ended without a reply, or outreach's content guards refused the reply (a PASS,
    an ungrounded internal-signal claim): it is never written into Juniper's thread. On the route next_letter only a
    reply that is nothing but the word PASS is refused. ``unavailable``: transient."""

    schema_version: Literal["intention.deliver_result.v1"] = "intention.deliver_result.v1"
    concern_id: str
    status: IntentionDeliverStatus
    stored: bool = False
    pinged: bool = False
    ping_reason: Optional[str] = Field(default=None, max_length=200)
    detail: Optional[str] = Field(default=None, max_length=500)
    reply_chars: int = 0
    # ``notes_only`` project_step only: the step row's produced (a commit landed). None on a chat delivery,
    # and left off the wire then so an older Prime still reads the result.
    step_produced: Optional[bool] = None
    # What the run found, in Orion's own words (orion/prime/found.py). Only on ``already_delivered``, and left off the wire when
    # there is none, and for a Prime that did not say it can read it: an older one forbids the key, and would in the end close a run
    # that worked as not carried.
    found: Optional[str] = Field(default=None, max_length=700)

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        data = handler(self)
        if isinstance(data, dict):
            for key in ("step_produced", "found"):
                if data.get(key) is None:
                    data.pop(key, None)
        return data


def aware(value: Optional[datetime]) -> Optional[datetime]:
    """A naive timestamp from Postgres (``timestamp without time zone``, UTC by convention) made aware."""
    from datetime import timezone

    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


__all__ = [
    "CONCERN_ID_PATTERN", "INTENTION_CARRY_NODES", "INTENTION_CARRY_STEP_KEY", "INTENTION_CARRY_TAG",
    "INTENTION_CARRY_WORKFLOW", "INTENTION_DELIVER_PATH", "INTENTION_READS_FOUND", "INTENTION_FAMILY", "INTENTION_ORDER_PATH",
    "INTENTION_SESSION_ID", "INTENTION_TURN_TIMEOUT_SEC", "IntentionCarryBriefV1", "IntentionDeliverResultV1",
    "IntentionDeliverStatus", "IntentionDeliverV1", "IntentionOrderResultV1", "IntentionOrderStatus",
    "IntentionOrderV1", "IntentionRoute", "IntentionSource", "IntentionSourceV1", "aware", "intention_correlation_id",
    "intention_run_id",
]
