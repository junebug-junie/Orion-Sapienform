"""Act-ledger producer for durable runs Orion starts for itself (body economy Patch A5, producer 1).

docs/superpowers/specs/2026-10-23-organism-body-economy-design.md, "Patch A results" -> producer
split item 1. Every run in a WANT family below writes an efference copy to ``grammar_acts``
(orion/grammar/act_ledger.py, via orion-sql-writer): ``act_opened`` when the run starts real work,
``act_closed`` when it ends. The economy grades and prices these families from those rows.

When an act opens and closes:

* **Open** on the call that records the run's FIRST pool grant (``run.resource_granted``): the run
  starts real work there. The GPU queue wait before it is the scheduler's, not the act's (the same
  rule the reading act uses, services/orion-hub/scripts/act_emit.py READ_BASIS). A run refused or
  cancelled before any grant never did anything and opens no act.
* **Close** in ``AdmissionRuntime._terminal`` with the run's actual terminal status: ``completed``
  -> 1, anything else (failed, cancelled; the registry has no other terminal) -> 0. A run that never
  reaches a terminal (driver bug, crash after the projection) is closed at 0 by the ledger's own
  expiry at ``horizon_at`` + EXPIRY_GRACE_SEC: every act here carries an ``artifact_produced``
  expectation for exactly that reason.

Idempotency: ``act_id = stable_act_id(actor, verb, run_id)``. The open is published only by the
call whose ``record_event`` actually INSERTED the run's first grant row, so a restart that re-reads
the same grant (ON CONFLICT DO NOTHING) or a later re-grant publishes nothing. Should an open still
arrive twice, the writer ignores it (``ON CONFLICT ... WHERE opened_at IS NULL``); the first close
wins. The one gap: a crash between that insert and the publish loses the open; the close then
creates the row itself (act_ledger close-before-open path) and the act is still graded.

Correlation: the act carries the run's ``correlation_id``, which is the ``turn_correlation_id`` on
the run's pool HOLD lease (``PoolHolds.acquire(..., correlation_id=state["correlation_id"])``). The
ledger's GPU cost fill (PR #2864) joins on it. Child calls inside a curiosity turn carry the turn's
own fenced id (app/graph.py ``turn_correlation_id``) and are not joined; live 7 d to 2026-10-23
they are about 4 % of these families' slot time, and the ones on the hold's own lane share its slot.

Cost: the producer sends only ActCostV1 ``seconds`` = wall time from the first grant to the
terminal. Never an ActCostV2-only field: the ledger fills GPU slot-seconds itself.

Gated by ORION_DURABLE_ACT_EMIT_ENABLED. Best-effort: never raises into the run.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable

from orion.grammar.acts import act_closed_event, act_opened_event, build_act
from orion.grammar.output_used_families import act_signal_for
from orion.grammar.publish import GRAMMAR_EVENT_CHANNEL
from orion.schemas.grammar import ActCostV1, ActV1, ActVerb, GrammarEventV1
from orion.schemas.consult_turn_run import CONSULT_ORION_TURN_WORKFLOW
from orion.schemas.intention import INTENTION_CARRY_WORKFLOW
from orion.schemas.orion_pursuit import PURSUIT_FAMILY, PURSUIT_TURN_WORKFLOW
from orion.schemas.session_roundup_run import SESSION_ROUNDUP_WORKFLOW
from orion.schemas.orion_pr_fix_run import ORION_PR_FIX_WORKFLOW
from orion.schemas.journal_compose_run import JOURNAL_COMPOSE_WORKFLOW
from orion.schemas.pr_field_note_run import PR_FIELD_NOTE_WORKFLOW
from orion.schemas.look_back_run import LOOK_BACK_WORKFLOW
from orion.schemas.reminiscence_run import REMINISCENCE_WORKFLOW
from orion.schemas.dream_day import DREAM_DAY_WORKFLOW

logger = logging.getLogger(__name__)

GRAMMAR_EVENT_KIND = "grammar.event.v1"
SOURCE_SERVICE = "orion-durable-runs"
GRANT_EVENT = "run.resource_granted"
# Same strings as app.admission_runtime DEFAULT_WORKFLOW / SELF_SENSE_WORKFLOW (that module imports
# this one; tests/test_run_acts.py pins the equality).
CURIOSITY_WORKFLOW = "curiosity.investigate"
SELF_SENSE_WORKFLOW = "self_sense_eval"
# Margin past a run's own admission deadline: the driver fails a run past its deadline on its next
# drive (one admission tick), so its producer close arrives inside this.
DEADLINE_HORIZON_MARGIN_SEC = 600.0


@dataclass(frozen=True)
class RunActFamily:
    family: str
    actor: str
    verb: ActVerb
    horizon_sec: float
    basis: str
    # True: the act's outcome is the run's own grade (``state["produced"]``, note ``state["produced_note"]``),
    # not just "the run completed". The day dream: a completed night that wrote no memory grades 0.
    graded_by_run: bool = False


# Horizons: from the run's first pool grant to its terminal, measured 2026-10-23 over 30 days of
# durable_admission_runs + durable_resource_events (non-urgent runs). The horizon only backstops a
# run that never reaches a terminal: a late producer close loses to the expiry (first close wins),
# so each horizon covers the slowest completed run seen, not the median.
_CURIOSITY_BASIS = (
    "artifact_produced (the durable run ends completed) by 86400s after its first GPU pool grant: "
    "first-grant->terminal over 30d for completed {line} runs p99 {p99}s, max {max}s (n={n}, measured "
    "2026-10-23); the run closes its own act at its terminal, the horizon only expires a run that never ends"
)
FAMILIES: dict[str, RunActFamily] = {
    "curiosity_investigate": RunActFamily(
        "curiosity_investigate", "durable.curiosity_investigate", "infer", 86400.0,
        _CURIOSITY_BASIS.format(line="investigate", p99=55648, max=74107, n=147)),
    "self_inquiry": RunActFamily(
        "self_inquiry", "durable.self_inquiry", "ask", 86400.0,
        _CURIOSITY_BASIS.format(line="self_inquiry", p99=49700, max=52130, n=157)),
    "wonder": RunActFamily(
        "wonder", "durable.wonder", "infer", 86400.0,
        "artifact_produced (the durable run ends completed) by 86400s after its first GPU pool grant. "
        "ESTIMATE: a wonder sitting is three turns and has no live history yet (2026-12-26)."),
    "self_sense_eval": RunActFamily(
        "self_sense_eval", "durable.self_sense_eval", "sense", 43200.0,
        "artifact_produced (the durable run ends completed) by 43200s after its first GPU pool grant: "
        "first-grant->terminal over 30d for completed self_sense_eval runs p99 14843s, max 25905s (n=181, "
        "measured 2026-10-23); the run closes its own act at its terminal, the horizon only expires a run "
        "that never ends"),
    "journal_compose": RunActFamily(
        "journal_compose", "durable.journal_compose", "make", 3600.0,
        "artifact_produced (the durable run ends completed) by 3600s after its first GPU pool grant, or by "
        "the run's own admission deadline + 600s when that is later: first-grant->terminal over 30d for "
        "completed journal.compose runs p99 26s, max 27s (n=26, measured 2026-10-23)"),
    # PR field notes Patch 2 (2026-11-04). Tier 1 by Juniper's decision (config/physiology/families.yaml).
    # No pr.field_note run has ever completed, so the horizon is a bound from the run's own limits, not a
    # measurement: 3 attempts x the 900 s turn + backoff (<= 300 s each) is about an hour; 7200 s doubles it.
    # A run with a deadline gets deadline + 600 s instead (_horizon_sec), whichever is later.
    "pr_field_note": RunActFamily(
        "pr_field_note", "durable.pr_field_note", "make", 7200.0,
        "artifact_produced (the durable run ends completed: a field note saved and its receipt found in the "
        "ledger) by 7200s after its first GPU pool grant, or by the run's own admission deadline + 600s when "
        "that is later. ESTIMATE, not measured (no completed runs yet, 2026-11-04): 3 attempts x 900s turn + "
        "backoff fits in 3600s"),
    # Daily reminiscence Patch 2 (2026-11-07). Tier 2 (design default, config/physiology/families.yaml). No
    # run has completed, so the horizon is a bound from the run's own limits: its admission deadline is the
    # end of the overnight window (03:00-09:00 Denver), so _horizon_sec gives deadline + 600 s; 21600 s is
    # the floor for a run submitted with less of the window left.
    "reminiscence": RunActFamily(
        "reminiscence", "durable.reminiscence", "make", 21600.0,
        "artifact_produced (the durable run ends completed: five hops and one cross-read, each receipt found in "
        "the ledger, all five hops live) by 21600s after its first GPU pool grant, or by the run's own admission "
        "deadline + 600s when that is later. ESTIMATE, not measured (no completed runs yet, 2026-11-07): the "
        "window is 6 h"),
    # The daily look-back (2026-12-29). No run has completed, so the horizon is a bound from its own limits: the admission
    # deadline is the end of the 09:00-20:00 Denver window, and _horizon_sec gives deadline + 600 s.
    "look_back": RunActFamily(
        "look_back", "durable.look_back", "make", 39600.0,
        "artifact_produced (the durable run ends completed: every act of the day answered, each receipt found in the "
        "ledger) by 39600s after its first GPU pool grant, or by the run's own admission deadline + 600s when that is "
        "later. ESTIMATE, not measured (no completed runs yet, 2026-12-29): the window is 11 h"),
    # Consult turns (2026-11-12): one of Orion's turns in a consult with Claude
    # (docs/superpowers/specs/2026-11-11-consult-claude-before-juniper-design.md). Tier 2 by Juniper's decision
    # (config/physiology/families.yaml). One completed run so far, so the horizon is a bound from the run's own
    # limits: 3 attempts x 3600 s + backoff + GPU queue waits between attempts (agent-lane queues ran 1921 s
    # on 11-11 and curiosity's own first-grant->terminal p99 is 15.5 h); 43200 s, so a slow but live turn is
    # not expired (graded refuted) while it still runs.
    "consult_orion_turn": RunActFamily(
        "consult_orion_turn", "durable.consult_orion_turn", "ask", 43200.0,
        "artifact_produced (the durable run ends completed: Orion's consult turn text checkpointed for Hub) by "
        "43200s after its first GPU pool grant. ESTIMATE, not measured (one completed run, 2026-11-11): 3 "
        "attempts x 3600s turn + backoff fits in 11000s; the rest is GPU queue between attempts"),
    # Intentions Prime takes on (2026-11-13, orion/schemas/intention.py). Tier 1 by Juniper's decision
    # (config/physiology/families.yaml). The run's own act gives the family its history (weights, hunger); Prime's
    # ``make intention:<concern_id>`` act grades the take-on itself. No run has completed, so the horizon is a bound:
    # the run's admission deadline is the concern's horizon (promise + 72 h), so _horizon_sec gives deadline + 600 s;
    # 43200 s is the floor, like a consult turn (3 attempts x 1800 s + backoff + agent-lane queues).
    "intention_carry": RunActFamily(
        "intention_carry", "durable.intention", "make", 43200.0,
        "artifact_produced (the durable run ends completed: the carry turn's reply checkpointed for Hub) by 43200s "
        "after its first GPU pool grant, or by the run's own admission deadline + 600s when that is later. "
        "ESTIMATE, not measured (no completed runs yet, 2026-11-13)"),
    # The next turn of a pursuit (2026-12-26, app/pursuit_turns.py). The outcome says that the turn ran to its end, never that the pursuit came to
    # anything. The run's deadline is 28 h after it came due, so _horizon_sec gives deadline + 600 s when that is later.
    "pursuit": RunActFamily(
        "pursuit", PURSUIT_FAMILY, "make", 43200.0,
        "artifact_produced (the durable run ends completed: the pursuit's turn ran to its end) by 43200s after its first GPU pool grant, or by the "
        "run's own admission deadline + 600s when that is later. ESTIMATE, not measured (no completed runs yet, 2026-12-26)"),
    # A fix picked from a daily letter (2026-12-23, orion/chores/letter_chore.py): the same workflow, its own tier-2
    # family. The run's deadline is 24 h after the order, so _horizon_sec gives deadline + 600 s when that is later.
    "letter_chore": RunActFamily(
        "letter_chore", "durable.letter_chore", "make", 43200.0,
        "artifact_produced (the durable run ends completed, whatever the reply's verdict: a pull request, nothing to "
        "fix, blocked or unclear) by 43200s after its first GPU pool grant, or by the run's own admission deadline + "
        "600s when that is later. ESTIMATE, not measured (no completed runs yet, 2026-12-23)"),
    # Session threads (2026-11-15, orion/schemas/session_roundup_run.py): Orion's hourly read of the messages
    # coding sessions sent. Its OWN family, so a round-up never spends the consult family's hunger or history.
    # Tier 1 upkeep (Juniper 2026-11-30, config/physiology/families.yaml; it was tier 2, the design default).
    # Measured (durable_admission_runs + durable_resource_events, 2026-11-16..12-02, 155 completed runs, all on the
    # old 1800 s attempt): first GPU grant -> completed p50 686 s, p90 2667 s, p99 8586 s, max 8989 s. On the
    # 4320 s attempt (2026-12-09..16, 303 completed): p50 12 min, p90 49 min, p99 111 min, max 175 min. The attempt is
    # now 7200 s (2026-12-16, Juniper: two-hour reviews), so the tail can grow; 28800 s stays above the 27000 s
    # run deadline, so a slow but live round is not expired while it still runs.
    "session_roundup": RunActFamily(
        "session_roundup", "durable.session_roundup", "ask", 28800.0,
        "artifact_produced (the durable run ends completed: Orion's questions on the held session threads "
        "checkpointed for Hub) by 28800s after its first GPU pool grant. Measured on 303 completed runs with the "
        "4320s attempt (2026-12-09..16): grant to completed p90 49 min, max 175 min; with the 7200s attempt the "
        "bound is the 27000s run deadline plus margin, not yet re-measured"),
    "orion_pr_fix": RunActFamily(
        "orion_pr_fix", "durable.orion_pr_fix", "make", 14400.0,
        "artifact_produced (the durable run ends completed AND the pull request's head commit moved while the turn ran: a "
        "summary with no pushed commit grades 0) by 14400s after its first GPU pool grant, or by the run's own admission "
        "deadline + 600s when that is later. ESTIMATE, not measured (no completed runs yet, 2026-12-29)",
        graded_by_run=True),
    # The day dream (2026-11-18, orion/schemas/dream_day.py): one sleep a night that reads the whole closed day. It
    # is a dream, so it bids and is graded as the EXISTING family dream.cycle (the spec: no new family), with its
    # own act per run (key = run_id; the sleep cycle's acts key on cycle_id). Graded by the run (pillar 5): 1 only
    # when at least one memory was written, else 0 with "no lasting trace". No run has completed, so the horizon is
    # a bound: the run's deadline is the end of its 01:00-03:00 Denver window (deadline + 600 s), 10800 s the floor.
    "dream_day": RunActFamily(
        "dream_day", "dream.cycle", "make", 10800.0,
        "artifact_produced (the dream.day run wrote at least one memory of the day, channel dream, read back in the "
        "same transaction) by 10800s after its first GPU pool grant, or by the run's own admission deadline + 600s "
        "when that is later. ESTIMATE, not measured (no completed runs yet, 2026-11-18)",
        graded_by_run=True),
}


def run_act_family(state: dict[str, Any]) -> RunActFamily | None:
    """The want family of a run, or None for a run that is not one of Orion's own wants.

    Included: curiosity.investigate (line investigate -> infer, self_inquiry -> ask),
    self_sense_eval (sense), journal.compose (make), reminiscence.episode (make; tier 2,
    design default 2026-11-07), pr.field_note (make; tier-1 upkeep, Juniper
    2026-11-04 -- named here so each note is an act with a measured cost), consult.orion_turn
    (ask; tier 2, Juniper 2026-11-12), intention.carry (make; tier 1, Juniper 2026-11-13; a letter_chore one is its own tier-2 family),
    session_roundup.orion_turn (ask; tier 1, Juniper 2026-11-30), dream.day (make; actor dream.cycle,
    the existing tier-1 family, graded by the run's own ``produced``). Excluded on purpose:

    * urgent curiosity runs (``brief.urgent`` set): an incident report a sensor alarm forced
      (cabinet AC, GPU heat), a reflex rather than a want;
    * every other workflow: reading.turn and reverie.visual already have acts in Hub and thought,
      dream.carry belongs to the dream producer, and memory.episode_distill, curiosity.compaction
      and compactor.digest are upkeep, not wants (design Organ 3b Tier 1). pr.review_brief is
      code-only upkeep too: Hub already stored the fence, and this run only writes the dig line.
      It opens no act and bids nothing. orion_day.letter opens
      no run act here: Prime opens and closes its ``make`` act itself (actor prime; living Prime
      #3224 Part 3). chat.orion_turn opens no run act here: Hub's own ``_publish_reply_say_act``
      already opens the ``hub.chat_reply`` ``say`` act keyed on ``chat_correlation_id``.
      temporal_self / physiology / personality / situation are timer threads, not durable runs.
    """
    workflow = state.get("workflow") or CURIOSITY_WORKFLOW
    brief = state.get("brief") if isinstance(state.get("brief"), dict) else {}
    if workflow == CURIOSITY_WORKFLOW:
        if brief.get("urgent"):
            return None
        line = brief.get("line") or "investigate"
        if line == "self_inquiry":
            return FAMILIES["self_inquiry"]
        if line == "wonder":
            return FAMILIES["wonder"]
        if line == "investigate":
            return FAMILIES["curiosity_investigate"]
        return None
    if workflow == SELF_SENSE_WORKFLOW:
        return FAMILIES["self_sense_eval"]
    if workflow == JOURNAL_COMPOSE_WORKFLOW:
        return FAMILIES["journal_compose"]
    if workflow == PR_FIELD_NOTE_WORKFLOW:
        return FAMILIES["pr_field_note"]
    if workflow == REMINISCENCE_WORKFLOW:
        return FAMILIES["reminiscence"]
    if workflow == LOOK_BACK_WORKFLOW:
        return FAMILIES["look_back"]
    if workflow == CONSULT_ORION_TURN_WORKFLOW:
        return FAMILIES["consult_orion_turn"]
    if workflow == INTENTION_CARRY_WORKFLOW:
        return FAMILIES["letter_chore" if brief.get("source") == "letter_chore" else "intention_carry"]
    if workflow == PURSUIT_TURN_WORKFLOW:
        return FAMILIES["pursuit"]
    if workflow == SESSION_ROUNDUP_WORKFLOW:
        return FAMILIES["session_roundup"]
    if workflow == ORION_PR_FIX_WORKFLOW:
        return FAMILIES["orion_pr_fix"]
    if workflow == DREAM_DAY_WORKFLOW:
        return FAMILIES["dream_day"]
    # Everything else opens no act. mind.understanding stays here: an act closes as an action_outcome row in
    # temporal_self_event, and with UNDERSTANDING_REACHES_PRIME_ENABLED off it may write no event. On, its event is the version.
    return None


def _horizon_sec(family: RunActFamily, state: dict[str, Any], opened_at: datetime) -> float:
    deadline = (state.get("admission") or {}).get("deadline_at")
    if not deadline:
        return family.horizon_sec
    try:
        remaining = (datetime.fromisoformat(str(deadline).replace("Z", "+00:00")) - opened_at).total_seconds()
    except (TypeError, ValueError):
        return family.horizon_sec
    return max(family.horizon_sec, remaining + DEADLINE_HORIZON_MARGIN_SEC)


def run_parent_act_id(family: RunActFamily, state: dict[str, Any]) -> str | None:
    """The act that caused this run (issue #5590), only where the run's own brief names it: a carried intention holds
    Prime's take-on act (``IntentionCarryBriefV1.prime_act_id``), an investigate run that took Prime's question holds
    that question's act (``CuriosityRunBriefV1.parent_act_id``). None for every other family; never guessed."""
    key = {"intention_carry": "prime_act_id", "letter_chore": "prime_act_id", "curiosity_investigate": "parent_act_id"}.get(family.family)
    brief = state.get("brief") if isinstance(state.get("brief"), dict) else {}
    return (str(brief.get(key) or "").strip() or None) if key else None


def build_run_act(family: RunActFamily, state: dict[str, Any], *, opened_at: datetime, grant_entry_id: str) -> ActV1:
    run_id = str(state["run_id"])
    act = build_act(
        actor=family.actor,
        verb=family.verb,
        key=run_id,
        **act_signal_for(family.verb, family.actor, horizon_sec=_horizon_sec(family, state, opened_at),
                         basis=family.basis),
        object_ref=f"durable_run:{run_id}",
        test_before=f"gpu_pool_grant:{grant_entry_id}",
        parent_act_id=run_parent_act_id(family, state),
    )
    return act


def _session(state: dict[str, Any]) -> str | None:
    brief = state.get("brief") if isinstance(state.get("brief"), dict) else {}
    value = brief.get("session_id")
    return str(value) if value else None


def opened_event(family: RunActFamily, state: dict[str, Any], *, opened_at: datetime, grant_entry_id: str) -> GrammarEventV1:
    act = build_run_act(family, state, opened_at=opened_at, grant_entry_id=grant_entry_id)
    return act_opened_event(act, source_service=SOURCE_SERVICE, source_component=f"durable_run.{family.family}.act",
                            correlation_id=str(state.get("correlation_id") or "") or None,
                            session_id=_session(state), at=opened_at)


# Exception classes whose failure means the work never ran: the request reached no listener, or the GPU pool gave no
# seat. admitted_graph.failed_attempt writes last_error as "<ExceptionClass>: ..." (after "retry_skipped_insufficient_time: "
# when the deadline left no room for a retry, or "deterministic: " when no retry could help), so the class is read from that fixed position, never from the message.
NOT_RUN_EXCEPTIONS = frozenset({
    "HarnessTurnNotRun", "HarnessTurnRefused", "RpcNoListener", "RpcPublishedToNobody", "LeaseUnavailable"})
_ERROR_PREFIXES = ("retry_skipped_insufficient_time: ", "deterministic: ")


def run_could_not_run(status: str, last_error: Any, attempt: Any = 0) -> bool:
    """True when a run's terminal state says its act could not run (ActOutcomeV1.ran False, #4125):
    * cancelled;
    * failed on its deadline ("workflow_deadline") before any attempt failed (attempt 0): no attempt ever ran;
    * failed on an exception whose class is in NOT_RUN_EXCEPTIONS (also inside a skipped retry).
    Any other failure (a turn that ran and came back empty or without its receipt, a model error, a deadline after a
    failed attempt) is not said: it stays a miss."""
    if status == "cancelled":
        return True
    if status != "failed" or not isinstance(last_error, str):
        return False
    if last_error == "workflow_deadline":
        return not int(attempt or 0)
    for prefix in _ERROR_PREFIXES:
        last_error = last_error.removeprefix(prefix)
    return last_error.split(":", 1)[0] in NOT_RUN_EXCEPTIONS


def closed_event(family: RunActFamily, state: dict[str, Any], *, status: str, opened_at: datetime,
                 grant_entry_id: str, closed_at: datetime, stopped_midway: bool = False) -> GrammarEventV1:
    act = build_run_act(family, state, opened_at=opened_at, grant_entry_id=grant_entry_id)
    wall = (closed_at - opened_at).total_seconds()
    note = status
    error = state.get("last_error")
    if status != "completed" and error:
        note = f"{status}: {error}"
    produced = status == "completed"
    if family.graded_by_run and produced:
        produced = bool(state.get("produced"))
        note = str(state.get("produced_note") or ("produced" if produced else "no lasting trace"))
    return act_closed_event(
        act, produced=produced, source_service=SOURCE_SERVICE,
        source_component=f"durable_run.{family.family}.act", note=note,
        ran=False if run_could_not_run(status, error, state.get("attempt")) and not stopped_midway else None,
        cost=ActCostV1(seconds=round(wall, 3)) if wall >= 0 else None,
        correlation_id=str(state.get("correlation_id") or "") or None,
        session_id=_session(state), at=closed_at)


Publish = Callable[[str, str, Any, Any], Awaitable[bool]]


class RunActEmitter:
    """Opens and closes the act of each want-family durable run. ``publish`` is the runner's
    ``_publish(channel, kind, model, corr) -> bool`` (reconnecting, never raises)."""

    def __init__(self, *, enabled: bool, store: Any, publish: Publish, corr_for: Callable[[Any], Any], now):
        self.enabled = bool(enabled)
        self.store, self.publish, self.corr_for, self.now = store, publish, corr_for, now
        self._opened: set[str] = set()   # runs whose open this process already published

    async def _send(self, event: GrammarEventV1, state: dict[str, Any]) -> bool:
        return await self.publish(GRAMMAR_EVENT_CHANNEL, GRAMMAR_EVENT_KIND, event,
                                  self.corr_for(state.get("correlation_id")))

    async def on_grant(self, state: dict[str, Any], granted: Any) -> bool:
        """After ``store.record_event(run.resource_granted)`` returned ``granted`` (the event payload):
        open the act when THIS call inserted the run's first grant. A later grant (re-queue after a
        lost hold) or a re-read of the same grant after a restart (ON CONFLICT DO NOTHING: the stored
        row keeps its original time) publishes nothing, so a resume never re-opens. True when an
        open was published."""
        if not self.enabled or not isinstance(granted, dict):
            return False
        run_id = str(state.get("run_id") or "")
        try:
            family = run_act_family(state)
            if family is None or not run_id or run_id in self._opened:
                return False
            first = await self.store.first_event(run_id, GRANT_EVENT)
            at = granted.get("generated_at")
            at = datetime.fromisoformat(at) if isinstance(at, str) else at
            if first is None or first[0] != granted.get("entry_id") or first[1] != at:
                return False
            sent = await self._send(opened_event(family, state, opened_at=first[1], grant_entry_id=first[0]), state)
            if sent:
                self._opened.add(run_id)
            return sent
        except Exception:  # noqa: BLE001 -- the act is a trace of the run; never block the run
            logger.warning("durable_act_open_failed run=%s", run_id, exc_info=True)
            return False

    async def on_terminal(self, state: dict[str, Any], status: str | None) -> bool:
        """After ``finish_projection`` returned the run's actual terminal status: close its act.
        A run with no grant never opened one and closes nothing. True when a close was published."""
        run_id = str(state.get("run_id") or "")
        self._opened.discard(run_id)
        if not self.enabled or status not in ("completed", "failed", "cancelled"):
            return False
        try:
            family = run_act_family(state)
            if family is None or not run_id:
                return False
            first = await self.store.first_event(run_id, GRANT_EVENT)
            if first is None:
                return False
            # A pursuit's turn that was stopped halfway did run (its trail has the steps), so its act does not say "could not run".
            midway = family.family == "pursuit" and status == "cancelled" and await self.store.first_event(run_id, "run.started") is not None
            event = closed_event(family, state, status=status, opened_at=first[1], grant_entry_id=first[0],
                                 closed_at=self.now(), stopped_midway=midway)
            return await self._send(event, state)
        except Exception:  # noqa: BLE001
            logger.warning("durable_act_close_failed run=%s status=%s", run_id, status, exc_info=True)
            return False
