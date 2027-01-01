"""Orion Prime's resident loop (rollout step 2A): orion-mind keeps thinking between conversations.

Design: docs/superpowers/specs/2026-10-29-orion-prime-design.md, sections 7.2 and 8. Pure logic is in
orion/prime/; this module does Prime's I/O. Since 2026-11-04 (curiosity replica design, section 10) Prime is
instance #1 of the loop library ``orion/mindloop/``: the tick, the Juniper-first yield, the bid, the model call
with its seat wait, no-model backoff and starved route, the thought act, act publishing and the state in Redis
are ``orion/mindloop/runtime.py``; this module keeps what only Prime does (its reads, concerns, frame, answer,
moves and how they settle). Log line names (``prime_thought``, ``prime_try_no_model``, ``prime_started`` ...),
the actor, act ids, family, Redis key and env keys did not change.

Two clocks:

* **tick** (every PRIME_TICK_SEC, CPU only): read the body (durable-runs GET /physiology/state) and
  attention (GET /temporal-self/frame; with PRIME_CONCERNS_FROM_EVENT_WANTS, the funded event wants
  instead, GET /physiology/event-wants, Prime's only concern source then), record what changed
  (orion.prime.state.observe), settle any
  open question, save the state to Redis. Most ticks stop here.
* **thought** (only when something changed or a hunger need crossed its threshold, the refractory interval has
  passed, no Juniper turn is running, and the body economy FUNDS the bid): one model call on route PRIME_LLM_ROUTE
  (circe chat lane 0 at pool priority system), then at most one move.

Seat wait and generation are two numbers (2026-11-03). The call may wait PRIME_SEAT_WAIT_SEC for a pool
seat and then generate for PRIME_LLM_TIMEOUT_SEC (the gateway's ``gateway_pool_wait_sec`` option); the
bid's cost ceiling is the generation alone. A try that never reached the model (no seat, no gateway
reply, or an upstream 5xx after one immediate retry) is not a thought: no act is opened, the refractory
interval does not start, and the next tick re-bids (orion/prime/state.py ``note_no_model``, with a
bounded backoff). After a no-seat try the next one goes on PRIME_STARVED_LLM_ROUTE (pool priority
``starved``: ahead of other system work, still behind Juniper's turn and shed by heat).

The thought act is opened only once the model answered (or failed in a way that is the model's own:
empty, unparseable, out of generation time), stamped with the time the try started, and closed at once.
That keeps the act ledger honest: a ``prime`` infer act is a thought that happened, so queue failures
neither count as failed thoughts nor reset the market's hunger for the ``prime`` family.

Prime obeys its own bid: ``funded`` thinks, and so does a ``capacity_reserved`` deferral with a positive net
(the lane is full but the thought is worth its price: it queues at the GPU pool, orion/mindloop/runtime.py).
Anything else (another deferral, no answer, flag off) waits. It is
the first producer whose decision binds (every other bid is still shadow); it never fails open.

The move (2A): one question for curiosity's next regular investigate run, queued through Hub's
existing focus slot (orion/curiosity/focus.py) with binding.invocation_context "prime". A share of
questions (PRIME_HOLDBACK_FRACTION) is the narrator arm: opened as an act, never sent.

The second move (step 3, 2026-10-30): a regulate signal ("slow" / "quicken") to one want family that
declares the receptor in config/physiology/families.yaml (today curiosity investigate and the dream cycle). Written to
Redis ``orion:prime:regulate:<family>`` (orion/physiology/prime_charge.py), where the body-economy market
(orion-durable-runs) applies it as a bounded, temporary charge on that family's bids and records what it
did to each bid. Each signal is a ``regulate`` act; after the signal ends the runtime reads the market's
record and closes the act (1 = the charge changed at least one decision). A share is held back
(PRIME_HOLDBACK_FRACTION): written as ``control``, never applied, graded the same way. PRIME_REGULATE_ENABLED
false: the move is not offered and any regulate answer is refused (signals already sent are still graded).

Organs answer (curiosity replica patch 4, docs/superpowers/specs/2026-11-04-curiosity-replica-design.md section 9).
Curiosity's planner (app/replica_loop.py, same process, separate state) may challenge or refuse a question or
signal of Prime's. Prime reads only the replica's published replies view (Redis ``orion:curiosity:replica:replies``):
in its frame (ORGAN REPLIES, while answering is on) and when it settles -- a treated question the organ refused
closes 0 at once with ``refused by curiosity.replica: <reason>`` (still the treated arm: intention to treat); a
regulate act's note names a refusal of its signal (the market's record already shows the charge did nothing).

Juniper first: a Juniper turn through run_mind (engine.carries_live_turn) is tracked by JUNIPER_TURNS.
Since 2026-11-13 ``mind_run`` runs the synchronous run_mind in a worker thread (it used to freeze the
event loop, and every tick with it), so ticks DO run during a turn; ``JUNIPER_TURNS.active()`` keeps
Prime from bidding while one is live. What does the
work today: a thought whose model call (in a worker thread) overlapped a turn is recorded ``preempted``
and discarded, and the pool ranks Juniper's turn (interactive) ahead of both Prime routes (system,
starved), so a Prime call does not START while Juniper's call waits for the slot. A call already
generating is NOT cancelled (the bus RPC has no cancel); the gateway generates nothing for a call
granted after its seat wait (llm-gateway app/main.py).

Self-monitor act gate (E1, 2026-11-03; orion/self_monitor/gate.py): Prime opens its acts itself, so
the gate sits here, on the same faculty names the organ grades (``act.prime.<verb>[.<name>]``) and the
same rules: refuse-only, an unknown/stale/absent state or a gate fault changes nothing, one re-test
probe per faculty per SELF_MONITOR_PROBE_INTERVAL_SEC, spent only when the act really opens. Where
each verb is gated, and what a refusal means:

* ``predict`` (a concern bet): before the concern's act opens. A refusal places no bet; the concern
  itself stays in Prime's state, keeps its TTL, can be kept, dropped or settled by a question, and
  shows in the track record as before. Prime is told once per concern (a frame line, not a change).
  When a concern whose act never opened ends, a late open+close is placed only if the gate admits it
  as an ordinary act at that moment; while the faculty is failing it is not (not even as the probe:
  its outcome is known, so it would test nothing) and the record is marked sent with no act. The
  probe is spent only after the open was published.
* ``ask`` / ``regulate`` (a move): before the holdback arm is drawn, so a refusal removes the move
  from both arms alike and the treated/control comparison stays fair. Shown as "my move was not sent".
* ``infer`` (the thought): before the bid. A refusal is no bid and no model call; the probe is spent
  only when the model was reached (the thought act opens), matching the act's own rule.

Every turn ends back in Prime (living Prime design Part 2, PRIME_TURN_HANDBACK_ENABLED; orion/prime/handback.py):
a listener on the bus channel orion:cockpit:hop (the hops Hub already publishes for every unified turn) cuts each
ingress and finalize hop to a small signal and queues it in memory; the tick drains the queue and folds it into
Prime's state deterministically. A turn that made a promise opens a concern (event_ref ``turn:<correlation_id>``)
within the loop-guard bounds; a turn whose prompt cites an open ``prime_concern:<id>`` and replied settles it.
Only those two wake a thought; every finished turn shows in the next frame. The hand-back record lives in its own
Redis key (orion:prime:turns). Pub/sub is not durable: a turn that finishes while orion-mind is down is not handed
back. Flag off: no listener, no fold, no frame section.

The day letter is Prime's end-of-day turn (living Prime design Part 3, PRIME_DAY_LETTER_ENABLED;
orion/prime/day_letter.py): on the tick, when the temporal chronicle has closed yesterday and Hub has no letter for
it, Prime opens a ``make`` act at once. Tier 0 (Juniper 2026-11-12, "It needs to happen each day"): no bid, no
price, no self-monitor gate. Prime orders the run from Hub (one durable unified turn). A run that wrote nothing is
ordered again as the next attempt (PRIME_DAY_LETTER_MAX_ATTEMPTS) while the first order's deadline holds; all
attempts failed -> no letter that day, and the next order names the day. The run's terminal state
(GET /runs/<run_id> on durable-runs) closes the act, and the letter's threads become Prime concerns (at most 2,
never past MAX_CONCERNS), so curiosity hears them only through Prime's own graded ``ask``. Its record lives in its
own Redis key (orion:prime:day_letter). No thought is spent on it: the tick decides.

Intentions Prime takes on (Step -1 of docs/superpowers/specs/2026-11-13-choice-as-expected-free-energy-design.md,
PRIME_INTENTION_TAKE_ON_ENABLED; orion/prime/intention.py): a third move, ``take_on``, on any held concern
its adapter does not refuse. Prime opens a ``make`` act (``object_ref intention:<concern_id>``),
holds the order until ``not_before`` itself, then orders ONE ``intention.carry`` run from Hub (POST
/api/intention/run). The run binds in the body economy as family ``durable.intention`` (tier 1, Juniper 2026-11-13):
the economy picks the time inside the concern's horizon. When the run is terminal, Prime asks Hub to deliver the reply
(POST /api/intention/deliver: the originating chat thread's history, plus one outreach attempt through the normal
gates, for a promise made in a chat with Juniper; stored for the next daily letter for most others) and closes the act: 1 = the reply was stored. Dropping the concern lets it go (the act closes 0, nothing is
delivered). A concern taken on does not fade while its run is open; one never taken on ages out at its horizon. Own
Redis key (orion:prime:intentions). Flag off: no move, no frame section, nothing watched.

Orion's now (integration design Part A, patch 3; docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md):
each thought reads GET /temporal-self/now?organ=prime&since=<last thought time> on durable-runs (the experiences of
other organs since Prime last thought, at most NOW_MAX_ITEMS, 24) into the frame section WHAT YOUR ORGANS LIVED SINCE YOUR LAST
THOUGHT, and keeps the returned ``shown_id``. At the thought's close, the experiences it cited (``refs`` of kind
``experience``, only ones the frame showed, at most 3) go to POST /temporal-self/now/use with that ``shown_id``;
durable-runs checks them again and stores the valid ones (``experience_use``). The now off (404,
TEMPORAL_SELF_NOW_ENABLED=false on durable-runs) or unreachable: no section, nothing cited, the thought goes on.
A failed use POST is logged and never fails the thought. Curiosity's recent runs reach the frame through the now;
the dashboard read (/curiosity/api/runs) is only for settling Prime's questions.

Hunger (integration design Part B, patch 5; PRIME_HUNGER_NEEDS_ENABLED; orion/prime/hunger.py): the tick computes
Prime's needs (horizon from its own concerns and the funded event wants; surprise and connection from durable-runs
GET /temporal-self/hunger, read every PRIME_HUNGER_READ_SEC; learning from orion-prediction GET /learning-progress on
PRIME_PREDICTION_URL, on the same clock, empty = off) and wakes Prime when the strongest damped need crosses
PRIME_HUNGER_THRESHOLD, within PRIME_HUNGER_DAILY_BUDGET thoughts a day. The 6-hour quiet floor is deleted. The bid
carries the waking need's drive as ``salience`` (never an ``event_ref``); the frame shows the needs' content lines; a need's experience
is pinned into the now read (``include=``); a need-woken thought's close note starts ``woke: need:<name> <ref>``.

The work agenda (issue #5158; PRIME_EXPLORER_URL; app/prime_agenda.py): after hunger, the tick reads what the explorers found, groups it into
threads, and lets a ripe thread start a thought when neither a need nor a change does (AGENDA_WAKES, at most AGENDA_DAILY_BUDGET in 24 h, on a list
of its own). Every thought shows WHAT YOUR PROCESSES ARE DOING and may answer its threads. Two more larger moves: commission_look, which runs
through cortex, and steer. Both are verb ``look`` in the act ledger and pass the same gate. So do investigate and request_review (issue #5159,
step 7b), which exist only while PRIME_INVESTIGATIONS_ENABLED or PRIME_REVIEW_REQUESTS_ENABLED is on.

Everything here is best-effort: a failed read, publish or save is logged and the loop goes on.
``run_mind`` never waits on this loop: every blocking call runs in a worker thread.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable, Optional
from uuid import uuid4

from orion.chores import letter_chore, letter_verify, turn as chore_turn
from orion.chores.now_read import read_chore_now
from orion.core.bus.bus_schemas import BaseEnvelope
from orion.curiosity import wonder_mine
from orion.curiosity.focus import PENDING_FOCUS_PATH
from orion.introspect.transport import (
    QUEUE_CURIOSITY_FOCUS_REQUEST_CHANNEL,
    REQUEST_KIND,
    RESULT_KIND,
    RESULT_PREFIX,
)
from orion.mindloop.gate import GATE_RECHECK_SEC, build_act_gate, gate_why
from orion.mindloop.instance import LoopIdentity
from orion.mindloop.runtime import MindLoopRuntime, ModelReply, utcnow
from orion.mindloop.turns import JUNIPER_TURNS, JuniperTurns
from orion.physiology import prime_charge as pc
from orion.prime.acts import (
    ACTOR,
    organ_refusal,
    refusal_words,
    CONCERN_COMPONENT,
    REGULATE_COMPONENT,
    regulate_act,
    regulation_hours,
    settle_regulation,
    GONE_READS_TO_SETTLE,
    NOMINATION_COMPONENT,
    NOMINATION_HORIZON_SEC,
    SOURCE_SERVICE,
    THOUGHT_COMPONENT,
    chat_correlation_id,
    concern_act,
    draw_arm,
    lapse_concerns,
    nomination_act,
    prime_focus_id,
    Settlement,
    settle_concern,
    run_taking,
    settle_nomination,
    thought_act,
    treated_focus_gone,
)
from orion.dig import project as dig_project
from orion.prime import attention_line as al
from orion.prime.found import cut, with_found
from orion.prime import day_dream as dd
from orion.prime import decide
from orion.prime import day_letter as dl
from orion.prime import hunger as hg
from orion.prime import intention as it
from orion.prime.intention_sources import attention_win, own_choice
from orion.prime import project_choice as project_choice
from orion.prime import project_concerns as project_concerns
from orion.prime import sitting as sw
from orion.schemas.agenda import PRIME_AGENDA_KEY, REQUEST_REF, THREAD_REF
from orion.prime.choice import (
    body_situation,
    care_promoted_events,
    event_families,
    listed_wants,
    prime_choice,
    shown_concerns,
)
from orion.prime.tending import FRAME_PATH as PERSONALITY_FRAME_PATH, tendencies_from_frame
from orion.prime.handback import (
    HANDBACK_CHANNEL,
    TURN_EVENT_PREFIX,
    TURNS_KEY,
    PrimeTurnsStateV1,
    TurnSignalV1,
    fold_turn_signals,
    link_started_turn,
    note_opened_later,
    signal_from_hop,
    thread_refusal,
    turn_lines,
)
from orion.prime import slots
from orion.prime import presence as pres
from orion.prime.look import OBJECT_PREFIX as LOOK_OBJECT_PREFIX, LookMoveV1, move_problem as look_problem
from orion.prime.pursuits import StopPursuitMoveV1
from orion.prime.readings import PRIME_READINGS_KEEP, PRIME_READINGS_KEY, PrimeReadingV1, build_reading, test_in_view
from orion.prime.stretch import SHOWN_NOTE_MAX, episode_ids, shown_note, split_cites
from orion.prime.state import (
    INTENTION_OUTCOME_LET_GO_PREFIX,
    NEED_REACH_KEY,
    PrimeNeedReachV1,
    PRIME_STRETCH_KEY,
    PROJECT_STOP_RE,
    PrimeStretchViewV1,
    stretch_view,
    MAX_RECENT_OUTCOMES,
    concern_turn_who,
    is_promise_concern,
    PRIME_CONCERNS_KEY,
    PrimeConcernV1,
    PrimeNominationV1,
    PrimeRegulationOpenV1,
    PrimeSnapshotV1,
    PrimeStateV1,
    new_id,
    note_outcome,
    observe,
    concerns_view,
    touch_concern,
    trim_record,
    wants_to_think,
)
from orion.prime.attention_line import READS_CAP
from orion.prime.reads import prime_reads
from orion.prime.wants import is_need_offer, want_id_of, without_need_offers
from orion.prime.wake import WAKE_DATA_CAP, WAKE_MARK, wake_fields, wake_note
from orion.prime.thought import (
    AGENDA_MOVES,
    CuriosityFocusMoveV1,
    FrameInputs,
    RegulateMoveV1,
    SteerMoveV1,
    TakeOnMoveV1,
    apply_answer,
    build_frame,
    drop_unopened,
    event_ids,
    frame_sections,
    about_now_refs,
    held_now_refs,
    shown_experience_ids,
    shows_now,
    shows_organ_replies,
    shows_needs,
    shows_someone_line,
    shows_want,
    summary_note,
    woke_note,
    system_prompt,
)
from orion.refs import RefV1, resolve as resolve_ref
from orion.schemas.cockpit_sighting import CockpitHopV1
from orion.schemas.curiosity_replica import REPLIES_KEY, CuriosityReplicaRepliesViewV1
from orion.schemas.grammar import ActV1
from orion.schemas.personality import PERSONALITY_CHOICE_CHANNEL, PERSONALITY_CHOICE_KIND
from orion.schemas.physiology_want import FundedEventWantsV1
from orion.schemas.prime_gate import PrimeGateWordsV1
from orion.schemas.prime_positions import POSITIONS_FAILED, POSITIONS_HEADER, POSITIONS_OFFERED, PRIME_POSITIONS_PATH, PrimePositionsReadV1
from orion.schemas.prime_self import PRIME_SELF_PATH, PrimeSelfReadV1, SELF_HEADER
from orion.schemas.temporal_self import TemporalCatchupV1, TemporalHungerInputsV1
from orion.temporal_self.catchup import ASKED_FOR_KINDS
from orion.schemas.understanding import PrimePictureReadV1
from orion.understanding.picture import LAST_READING_HEADER, PICTURE_HEADER
from orion.schemas.introspect import (
    IntrospectRequestV1,
    IntrospectResultV1,
    IntrospectToolBindingV1,
    QueueCuriosityFocusArguments,
)
from orion.schemas.orion_day import (
    ORION_DAY_ORDER_PATH,
    ORION_DAY_STATUS_PATH,
    OrionDayLetterOrderResultV1,
    OrionDayLetterOrderV1,
    OrionDayLetterStatusV1,
)
from orion.schemas.intention import (
    INTENTION_DELIVER_PATH,
    INTENTION_READS_FOUND,
    INTENTION_ORDER_PATH,
    INTENTION_TURN_TIMEOUT_SEC,
    ORDER_START_SEC,
    intention_run_id,
    IntentionDeliverResultV1,
    IntentionDeliverV1,
    IntentionOrderResultV1,
    IntentionOrderV1,
)
from orion.regulation.arousal_read import read_arousal_async
from orion.schemas.presence import (
    PRIME_PRESENCE_CHANNEL,
    PRIME_PRESENCE_EVENT_KIND,
    PRIME_PRESENCE_KEY,
    PRIME_PRESENCE_SWITCH_KEY,
    TEMPORAL_SURPRISE_CHANNEL,
    PrimePresenceSwitchV1,
    PrimePresenceV1,
    TemporalSurpriseV1,
    parse_presence,
    switched_off,
)
from orion.self_monitor.gate import GateDecision

from .prime_agenda import DIRECTION_NOTE_MAX, AgendaSide, direction_note
from .prime_decide_side import DecideSide
from .prime_gate_side import GateSide
from .prime_look_side import LookSide
from .prime_pursuit_side import PursuitSide
from .prime_values_side import POST_TIMEOUT_SEC as VALUE_POST_TIMEOUT_SEC
from .prime_values_side import ValuesSide
from .prime_wants_side import WantsSide
from .prime_worth_side import WorthSide
from .prime_run_now_side import RunNowSide

logger = logging.getLogger("orion-mind.prime")

STATE_KEY = "orion:prime:state"
FAMILY = "prime"
PRODUCER = "orion-mind.prime"
HTTP_TIMEOUT_SEC = 4.0
# GET /api/chores lists GitHub issues, then may spend chore_routes.SETTLE_BUDGET_SEC (2s) asking
# whether a stored pull request merged. A read on 2026-12-18 took 2.1s from this process and 3.0s
# on the host, with no review card. 8s covers that list plus the merge check. Other reads stay at 4s.
CHORE_HTTP_TIMEOUT_SEC = 8.0
# Hub's curiosity dashboard (/curiosity/api/runs) builds runs, stores and reach-outs and took 4-44 s live
# (#3366); settling reads it with this longer timeout (PRIME_CURIOSITY_DASHBOARD_TIMEOUT_SEC). The frame does not
# read it (integration patch 3: curiosity's runs arrive through the now), and the move check reads
# PENDING_FOCUS_PATH with HTTP_TIMEOUT_SEC.
CURIOSITY_DASHBOARD_TIMEOUT_SEC = 30.0
# Hub gathers the day before it answers an order (read-only SQL, seconds); a timed-out order is re-sent and Hub
# answers ``exists`` for a run it already submitted.
ORDER_HTTP_TIMEOUT_SEC = 45.0
FOCUS_RPC_TIMEOUT_SEC = 10.0
CURIOSITY_RUNS_DAYS = 4  # covers a nomination's whole horizon (48 h focus TTL + 24 h run)
# Orion's now (integration patch 3). durable-runs cuts each read this far before its clock (NOW_COMMIT_MARGIN_SEC in
# services/orion-durable-runs/app/main.py), so the read for the last thought covered events up to about (that
# thought's start - 120 s). Reading from there again leaves no gap; the overlap is a few seconds.
NOW_PATH = "/temporal-self/now"
NOW_USE_PATH = "/temporal-self/now/use"
THOUGHT_ATTENTION_PATH = "/prime/thought-attention"  # what woke the thought and what its attention line named
THOUGHT_ATTENTION_TIMEOUT_SEC = 3.0
PICTURE_PATH = "/understanding/prime-read"  # the standing picture for one thought (Step 1b)
PICTURE_TIMEOUT_SEC = 5.0  # its own: a thought that hears nothing in time is lost to the comparison, and the read is several queries
SELF_TIMEOUT_SEC = 5.0  # Orion's own words for one thought (Join 5, step 9d)
POSITIONS_TIMEOUT_SEC = 5.0  # the positions Orion has lived by, for one thought (wonders test 3)
NOW_ORGAN = "prime"
NOW_SINCE_MARGIN_SEC = 120.0
NOW_USE_TIMEOUT_SEC = 10.0
LOOK_STORE_TIMEOUT_SEC = 4.0
CATCHUP_PATH = "/temporal-self/catch-up"  # the episodes Prime has not read yet, in order (orion/prime/stretch.py)
HUNGER_PATH = "/temporal-self/hunger"
LEARNING_PATH = "/learning-progress"  # orion-prediction (choice-as-EFE Step 1), read beside the hunger read
STRETCH_LOOK_SEC = 60.0  # the look costs the database up to 0.3 s with a month unread; a tick is 15 s
NOW_REUSE_MAX_SEC = 1800.0  # an unseen now older than this is read again rather than reused
# A regulate act is graded this long after its signal ends: the market's last bid under it has landed.
REGULATE_SETTLE_LAG_SEC = 120.0
# Hand-back signals queued between ticks (a tick drains them). Hops of sessions that are not handed back never
# reach it (signal_from_hop); world-pulse finalize hops do, ~300 a day, so a 15 s tick never comes near this.
TURN_INBOX_MAX = 500
LISTEN_BACKOFF_CAP_SEC = 10.0
EXPERIENCE_PREFIX = "experience:"  # a Temporal Self row, as hunger names it
# How long the saved presence is kept fresh while the loop is busy: one tick's reads and orders (each HTTP call has its own
# timeout, the longest 45 s), and beside a thought's two possible model calls.
BEAT_SLACK_SEC = 180.0
CLOSE_RETRY_SEC = (1.0, 3.0)
HEARD_WHILE_OFF_KEY = "orion:prime:presence:heard"  # turns heard while Prime was OFF, folded when it is back

# Prime on the bus, in the body economy, the ledger, Redis and the logs (orion/mindloop/instance.py).
PRIME_IDENTITY = LoopIdentity(
    name="prime", family=FAMILY, actor=ACTOR, producer=PRODUCER, state_key=STATE_KEY, settings_prefix="PRIME_",
    source_service=SOURCE_SERVICE, thought_component=THOUGHT_COMPONENT, thought_ref="prime_thought:", tier=1,
    logger_name=logger.name, verb="infer", temperature=0.4, thinking=False, cost_unit="thought",
)

__all__ = ["JUNIPER_TURNS", "JuniperTurns", "PRIME_IDENTITY", "PrimeRuntime", "STATE_KEY", "build_act_gate"]


def _get_json(url: str, timeout: float = HTTP_TIMEOUT_SEC) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 -- internal service URL
        return json.loads(resp.read())


# The attention schema read (choice-as-EFE Step 2a): read-only, short timeouts, one row.
_PG_CONNECT_TIMEOUT_SEC = 3
_PG_STATEMENT_TIMEOUT_MS = 2000


def _act_track_bundle(dsn: str) -> dict[str, Any]:
    """Read-only citing counts, last goal episode, and recent action_outcome / goal_episode ids."""
    from datetime import datetime, timedelta, timezone

    from orion.act_consequence import (CITING_BY_ACTOR_SQL, GOAL_EPISODE_SQL, TRACK_EVENTS_SQL,
                                       citing_sql_params)
    from orion.integration.organs import load_organs

    import psycopg2
    import psycopg2.extras

    as_of = datetime.now(timezone.utc)
    lo = as_of - timedelta(days=14)
    conn = psycopg2.connect(dsn, connect_timeout=_PG_CONNECT_TIMEOUT_SEC,
                            options=f"-c statement_timeout={_PG_STATEMENT_TIMEOUT_MS}")
    try:
        conn.set_session(readonly=True, autocommit=True)
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(CITING_BY_ACTOR_SQL, citing_sql_params(load_organs(), lo=lo, as_of=as_of))
            citing = [dict(r) for r in cur.fetchall()]
            cur.execute(GOAL_EPISODE_SQL)
            goal = cur.fetchone()
            cur.execute(TRACK_EVENTS_SQL, {"lo": lo, "as_of": as_of})
            events = [dict(r) for r in cur.fetchall()]
        return {"citing": citing, "goal": dict(goal) if goal else None, "events": events}
    finally:
        conn.close()


def _attention_schema_row(dsn: str) -> Optional[dict[str, Any]]:
    """The newest substrate_attention_self_model row ({generated_at, self_model_json}) or None; raises on failure."""
    import psycopg2  # inside: a missing driver degrades to an unread line, not a dead loop
    import psycopg2.extras

    conn = psycopg2.connect(dsn, connect_timeout=_PG_CONNECT_TIMEOUT_SEC,
                            options=f"-c statement_timeout={_PG_STATEMENT_TIMEOUT_MS}")
    try:
        conn.set_session(readonly=True, autocommit=True)
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(al.LATEST_ROW_SQL)
            row = cur.fetchone()
            return dict(row) if row else None
    finally:
        conn.close()


# Bare fallback for orion_project without orion_project_step. v2 adds that table and
# active_slot together, so this SQL must not name active_slot: on the schema it
# exists to survive, that column is missing and the read would fail closed.
_ACTIVE_PROJECTS_SQL_BARE = (
    "SELECT project_id, title, why, status FROM orion_project "
    "WHERE status = 'active' ORDER BY opened_at ASC "
    "LIMIT 3"
)
# The step table arrives with manual_migration_orion_project_v2.sql. Until then, fall back to the bare read.


def _step_table_missing(exc: BaseException) -> bool:
    # Only the whole table. A missing column quotes the table's name too, and the bare read has no daily cap.
    return 'relation "orion_project_step" does not exist' in str(exc).lower()


def _fetch_active_projects(cur: Any) -> list[dict[str, Any]]:
    try:
        cur.execute(project_concerns.ACTIVE_PROJECTS_SQL)
    except Exception as exc:
        if not _step_table_missing(exc):
            raise
        cur.execute(_ACTIVE_PROJECTS_SQL_BARE)
    return [dict(row) for row in cur.fetchall()]


def _project_idea_rows(dsn: str) -> list[dict[str, Any]]:
    """Unstarted ideas, or [] when the shelf table is not there yet. A real failure raises."""
    if not (dsn or "").strip():
        return []
    import psycopg2
    conn = psycopg2.connect(dsn)
    try:
        with conn.cursor() as cur:
            try:
                cur.execute(project_choice.IDEAS_SQL)
            except Exception as exc:
                conn.rollback()
                if "orion_project_idea" in str(exc).lower() and "does not exist" in str(exc).lower():
                    return []
                raise
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
    finally:
        conn.close()


def _active_project_rows(dsn: str) -> list[dict[str, Any]]:
    """Active orion_project rows, read-only, or [] when no DSN. Raises on a failed read.

    Same connect pattern as the attention-schema read. The DSN is PRIME_ATTENTION_SCHEMA_PG_DSN:
    that database is conjourney, which holds orion_project.
    """
    if not (dsn or "").strip():
        return []
    import psycopg2  # inside: a missing driver skips the opener, it does not kill the tick
    import psycopg2.extras

    conn = psycopg2.connect(dsn, connect_timeout=_PG_CONNECT_TIMEOUT_SEC,
                            options=f"-c statement_timeout={_PG_STATEMENT_TIMEOUT_MS}")
    try:
        conn.set_session(readonly=True, autocommit=True)
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            return _fetch_active_projects(cur)
    finally:
        conn.close()


def _timed_out(exc: BaseException) -> bool:
    """A client timeout (read or connect), as urllib raises it."""
    return isinstance(exc, TimeoutError) or (
        isinstance(exc, urllib.error.URLError) and isinstance(getattr(exc, "reason", None), TimeoutError))


# What Prime keeps to send again when Hub did not hear that Prime let a letter fix go. Hub's verb is never_ran.
LETTER_LET_GO = "let_go"
# What each moment is called when it is about the live check of a merged letter fix.
CHECK_VERBS = {"offered": "verify_offered", "refused": "verify_refused", "never_ran": "verify_ended", LETTER_LET_GO: "verify_ended"}


def letter_key(ref: Optional[str]) -> Optional[str]:
    """What Hub knows a letter concern by: the letter date of a fix, the whole reference of a check. Else None."""
    return letter_chore.letter_day(ref) or (ref if letter_verify.parse_ref(ref) is not None else None)


def letter_lived_body(verb: str, key: str) -> dict[str, Any]:
    """One moment of a fix or of a check, as Hub's POST /api/chores/letter/lived takes it."""
    let_go = {"let_go": True} if verb == LETTER_LET_GO else {}
    check = letter_verify.parse_ref(key)
    if check is not None:
        return {"verb": CHECK_VERBS[verb], "day": check[0], "ref": key, **let_go}
    return {"verb": "never_ran" if let_go else verb, "day": key, **let_go}


def _post_json(url: str, body: dict[str, Any], timeout: float = ORDER_HTTP_TIMEOUT_SEC) -> Any:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 -- internal service URL
        return json.loads(resp.read())


def _held_used(page: dict[str, Any]) -> Optional[int]:
    """How many held refs the now says it ranked with. None: it did not say (an older orion-durable-runs, or none arrived)."""
    n = page.get("held_used")
    return n if isinstance(n, int) and not isinstance(n, bool) else None


def _with_outcome_line(state: PrimeStateV1, text: str) -> PrimeStateV1:
    """Show a line in the next frame WITHOUT making it a change (a refusal Prime caused itself must
    not wake it again, or a refused move would loop)."""
    return state.model_copy(update={"recent_outcomes": [*state.recent_outcomes, text][-MAX_RECENT_OUTCOMES:]})


# An act's note is at most 500 characters, and what the run found comes after it, whole (orion/prime/found.py FOUND_CHARS).
ACT_NOTE_WITH_FOUND = 500 + 700


class PrimeRuntime(DecideSide, GateSide, RunNowSide, LookSide, PursuitSide, WantsSide, ValuesSide, WorthSide, AgendaSide, MindLoopRuntime):
    identity = PRIME_IDENTITY
    state_model = PrimeStateV1
    # The parts ``_thought_close_note`` joins: the note's 500, " | ", ``directions:``, " | ", ``shown_episodes:``, and last the wake as data
    # (``wake_data:``, orion/prime/wake.py). Added up from their own limits, so a raised one is never cut here. A test
    # holds the sum under what a producer may send (orion/grammar/acts.py PRODUCER_NOTE_MAX).
    note_cap = 500 + len(" | ") + DIRECTION_NOTE_MAX + len(" | ") + SHOWN_NOTE_MAX + len(WAKE_MARK) + WAKE_DATA_CAP

    def __init__(
        self,
        *,
        settings: Any,
        bus: Any,
        llm: Any,
        get_json: Callable[[str], Any] = _get_json,
        get_json_long: Optional[Callable[[str], Any]] = None,
        post_json: Callable[[str, dict[str, Any]], Any] = _post_json,
        bid: Optional[Callable[[Any], Awaitable[Any]]] = None,
        release: Optional[Callable[[str], Awaitable[Any]]] = None,
        clock: Callable[[], datetime] = utcnow,
        turns: JuniperTurns = JUNIPER_TURNS,
    ) -> None:
        super().__init__(settings=settings, bus=bus, llm=llm, bid=bid, release=release, clock=clock, turns=turns)
        self.state: PrimeStateV1
        self.get_json = get_json
        # The curiosity dashboard read (frame, settling): its own longer timeout. An injected get_json (tests)
        # serves it too unless a separate one is given.
        if get_json_long is None:
            get_json_long = (functools.partial(_get_json, timeout=float(getattr(
                settings, "PRIME_CURIOSITY_DASHBOARD_TIMEOUT_SEC", CURIOSITY_DASHBOARD_TIMEOUT_SEC)))
                if get_json is _get_json else get_json)
        self.get_json_long = get_json_long
        # The chores board. An injected get_json (tests) serves it too.
        self.get_json_chore = (functools.partial(_get_json, timeout=CHORE_HTTP_TIMEOUT_SEC)
                               if get_json is _get_json else get_json)
        self.post_json = post_json
        # The now's use POST: its own short timeout on the real client (an injected post_json, in tests, serves it).
        self._post_use = (functools.partial(_post_json, timeout=NOW_USE_TIMEOUT_SEC) if post_json is _post_json
                          else post_json)
        # The per-thought record: shorter still, because it runs before the thought's state is saved.
        self._post_record = (functools.partial(_post_json, timeout=THOUGHT_ATTENTION_TIMEOUT_SEC)
                             if post_json is _post_json else post_json)
        # A camera's answer (app/prime_look_side.py): short, because it runs inside the tick. One not stored is offered again.
        self._post_look = functools.partial(_post_json, timeout=LOOK_STORE_TIMEOUT_SEC) if post_json is _post_json else post_json
        # The value named after a choice (app/prime_values_side.py). It runs beside the tick, never in it.
        self._post_value = functools.partial(_post_json, timeout=VALUE_POST_TIMEOUT_SEC) if post_json is _post_json else post_json
        # What Prime said about one past choice (app/prime_worth_side.py): short, because it runs before the state is saved.
        self._post_worth = functools.partial(_post_json, timeout=THOUGHT_ATTENTION_TIMEOUT_SEC) if post_json is _post_json else post_json
        self._ask_picture = functools.partial(_post_json, timeout=PICTURE_TIMEOUT_SEC) if post_json is _post_json else post_json
        self._ask_self = functools.partial(_post_json, timeout=SELF_TIMEOUT_SEC) if post_json is _post_json else post_json
        self._ask_positions = functools.partial(_post_json, timeout=POSITIONS_TIMEOUT_SEC) if post_json is _post_json else post_json
        # The day letter (Part 3): its own record, saved under dl.DAY_LETTER_KEY.
        self.day_letter = dl.PrimeDayLetterStateV1()
        self._day_letter_checked_at: Optional[datetime] = None
        # The day dream's plan (day-dream Patch 2b): its own record, saved under dd.DREAM_DAY_KEY.
        self.dream_day = dd.PrimeDreamDayStateV1()
        self._dream_day_checked_at: Optional[datetime] = None
        # Intentions (Step -1): its own record, saved under it.INTENTIONS_KEY. concern_id -> last look.
        self.intentions = it.PrimeIntentionsStateV1()
        self._init_decide()
        self._init_gate_side()
        self._init_run_now()
        self._init_look()
        self._init_pursuits()
        self._init_wants()
        self._init_values()
        self._init_worth()
        self._intention_checked_at: dict[str, datetime] = {}
        # One look at the chore board per CHECK_SEC. A lived POST that failed is tried again without that wait.
        # The list keeps an unstored offer and an unstored refusal. One slot would let the no drop the offer.
        self._chore_offer_checked_at: Optional[datetime] = None
        self._chore_lived_pending: list[tuple[str, int, str]] = []
        # The same two for a fix picked from a written daily letter, and for its live check: (verb, letter date or the
        # check's reference). A check has no date to run out, so when its moment was first sent is kept beside it.
        self._letter_offer_checked_at: Optional[datetime] = None
        self._letter_lived_pending: list[tuple[str, str]] = []
        self._letter_lived_since: dict[tuple[str, str], datetime] = {}
        # concern_id -> when its bet was last refused (re-check throttle; also: never a late bet for it).
        self._bet_refused_at: dict[str, datetime] = {}
        self._last_settle: Optional[datetime] = None
        # Turn hand-back (Part 2): the listener appends, the tick drains (one event loop, no lock needed).
        self.turn_record = PrimeTurnsStateV1()
        self._turn_inbox: deque[TurnSignalV1] = deque(maxlen=TURN_INBOX_MAX)
        self._turn_hops_dropped = 0
        self._listener: Optional[asyncio.Task] = None
        # The thought being built (set by _new_thought_id, read by _ask for the now's run_ref).
        self._thought_id: Optional[str] = None
        # Orion's now (integration patch 3), in memory only. ``_now_seen_as_of``: the cut-off of the last now a
        # model call actually saw; the next read starts there (a failed read leaves it, so nothing is skipped).
        # ``_now_unseen``: (since, read at, page) of a now read for a try that never reached the model; the retry
        # reuses it instead of storing another experience_shown row the model never saw.
        self._now_seen_as_of: Optional[datetime] = None
        self._now_unseen: Optional[tuple[Optional[str], datetime, dict[str, Any]]] = None
        self._now_unseen_include: str = ""
        self._now_refs: Optional[tuple[int, Optional[int]]] = None  # held refs sent with the now shown / how many it used
        # The catch-up (PRIME_CATCHUP_ENABLED, orion/prime/stretch.py), in memory only: what is read is decided by the
        # closed rows in Postgres, so losing this, or Redis, hides no episode. ``_stretch_view``: the last good read's
        # summary for the Prime block. ``_stretch_unseen``: (read at, page) stored for a try that never reached the
        # model, reused by the retry. ``_stretch_shown``: the page the model saw, until its close is posted.
        # ``_stretch_note_ids``: the ids this thought was shown, for its close note.
        self._stretch_view: Optional[PrimeStretchViewV1] = None
        self._stretch_unseen: Optional[tuple[datetime, TemporalCatchupV1]] = None
        self._stretch_shown: Optional[TemporalCatchupV1] = None
        self._stretch_note_ids: list[str] = []
        self._stretch_looked_at: Optional[datetime] = None
        self._wake_data: Optional[dict[str, Any]] = None  # why the thought being built woke, as data (set by _woke_note)
        # Presence and activation (orion/prime/presence.py), saved under PRIME_PRESENCE_KEY. ``_thinking``: the ref of the
        # thought under way. ``_switch_off``: the last switch value read (a failed read keeps it).
        self.presence: Optional[PrimePresenceV1] = None
        self._presence_lock = asyncio.Lock()
        self._presence_sent = 0
        self._thinking: Optional[str] = None
        self._next_thought_id: Optional[str] = None
        self._heard_saved = False  # HEARD_WHILE_OFF_KEY holds turns that are not folded yet
        self._beat_until = 0.0  # time.monotonic(): until when the loop may be busy
        self._clocks_moved = False  # the clocks moved over a pause, and the state and the presence that say so are not saved yet
        self._switch_off: Optional[bool] = None
        self._switch: Optional[PrimePresenceSwitchV1] = None
        self._switch_lost = False  # the key is gone while Prime is off (said once)
        self._surprise_listener: Optional[asyncio.Task] = None
        self._hunger_nudged = False
        self._hunger_due: Optional[datetime] = None  # when the read would have run with no nudge
        self._stretch_cites: list[str] = []  # what the thought cited, kept for the one retry of a failed close
        # Hunger (integration Part B, orion/prime/hunger.py). The durable-runs read (surprise, connection) is cached
        # for PRIME_HUNGER_READ_SEC; the needs are recomputed every tick. ``_thought_need``: the need that woke the
        # thought being built (set by _woke_note, cleared after the thought); ``_shown_needs``: what its frame showed.
        self._hunger_inputs: Optional[dict[str, Any]] = None
        self._hunger_error: Optional[str] = None
        # Guard 6 (ORION_NEED_REACH_ENABLED): the open offer each need has, and since when each is over the bar. In memory only:
        # after a restart a need waits its few minutes again.
        self._need_offers: dict[str, str] = {}
        self._offers_listed: Optional[list[str]] = None  # the needs' offers in this tick's frame; None: the event list was not read
        self._risen_at: dict[str, datetime] = {}
        # Guard 6's memory has a key of its own (NEED_REACH_KEY): what is stored there now, and whether it was read. Unread is tried again
        # each tick and is not written over.
        self._reach_saved: Optional[str] = None
        self._reach_loaded = False
        # orion-prediction GET /learning-progress (the learning need), on the hunger read's clock. Same rule as the
        # hunger read: one failure keeps the last good read, a second drops it (unknown, never flat).
        self._learning: Optional[dict[str, Any]] = None
        self._learning_error: Optional[str] = None
        # The attention schema read (Step 2a), injectable for tests: () -> the newest row or None; raises on failure.
        _schema_dsn = str(getattr(settings, "PRIME_ATTENTION_SCHEMA_PG_DSN", "") or "").strip()
        self.read_attention_schema_row: Callable[[], Optional[dict[str, Any]]] = (
            lambda: _attention_schema_row(_schema_dsn))
        self.read_act_track_bundle: Callable[[], dict[str, Any]] = (
            lambda: _act_track_bundle(_schema_dsn) if _schema_dsn else {"citing": [], "goal": None, "events": []})
        # Active projects for the concern opener. Same DSN as the attention schema (conjourney).
        # Injectable so a test never opens a socket. Empty DSN reads as no projects.
        self.read_active_projects: Callable[[], list[dict[str, Any]]] = (
            lambda: _active_project_rows(_schema_dsn))
        # Ideas on the shelf. A missing table reads as none, so the project slot still seats.
        self.read_project_ideas: Callable[[], list[dict[str, Any]]] = (
            lambda: _project_idea_rows(_schema_dsn))
        # What this thought was woken by and what its attention line named; posted when it ends (_after_think). None: no
        # thought reached the model.
        self._line_facts: dict[str, Optional[str]] = al.no_winner("the line is off")
        self._thought_attention: Optional[dict[str, Any]] = None
        self._hunger_read_at: Optional[datetime] = None
        self._needs: list[hg.NeedV1] = []
        self._wake_need: Optional[hg.NeedV1] = None
        self._thought_need: Optional[hg.NeedV1] = None
        self._shown_needs: list[hg.NeedV1] = []
        # The work agenda (issue #5158, app/prime_agenda.py). On when PRIME_EXPLORER_URL is set.
        self._agenda_init()
        self._findings_listener: Optional[asyncio.Task] = None

    # --- turn hand-back (living Prime design, Part 2) ----------------------------------------
    def _handback_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_TURN_HANDBACK_ENABLED", False))

    async def start(self, *, connect: bool = False) -> None:
        await super().start(connect=connect)
        if self._handback_on():
            self._listener = asyncio.create_task(self._listen_turns(), name="orion-prime-turn-handback")
        if self._presence_on() and self._hunger_on():
            self._surprise_listener = asyncio.create_task(self._listen_surprises(), name="orion-prime-surprise")
        if self._agenda_on():
            self._findings_listener = asyncio.create_task(self._listen_findings(), name="orion-prime-findings")

    async def stop(self) -> None:
        listening = self._listener is not None
        if self._listener is not None:
            self._listener.cancel()
            try:
                await self._listener
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._listener = None
        if self._surprise_listener is not None:
            self._surprise_listener.cancel()
            await asyncio.gather(self._surprise_listener, return_exceptions=True)
            self._surprise_listener = None
        if self._findings_listener is not None:
            self._findings_listener.cancel()
            await asyncio.gather(self._findings_listener, return_exceptions=True)
            self._findings_listener = None
        await super().stop()
        if self.agenda is not None:
            await self._save_agenda()
        if listening and self._turn_inbox:
            # Hops heard since the last tick would otherwise be lost on every deploy: fold and save them now
            # (the loop task is cancelled above, so nothing else touches the state).
            try:
                if self._is_off():
                    await self._keep_heard()
                else:
                    self._fold_turns(self.clock())
                await self.save()
            except Exception as exc:  # noqa: BLE001
                logger.warning("prime_handback_final_fold_failed err=%s", type(exc).__name__)
        await self._stop_values()       # after the saves: it may wait for a row to be stored

    async def _listen_turns(self) -> None:
        async def heard(data: Any) -> None:
            ref = self._held_turn_ref(self.accept_hop(data))
            if ref:
                await self._event_arrived(ref)

        await self._listen(HANDBACK_CHANNEL, "prime_handback", heard)

    async def _listen_surprises(self) -> None:
        await self._listen(TEMPORAL_SURPRISE_CHANNEL, "prime_surprise", self.accept_surprise)

    async def _listen(self, channel: str, name: str, heard: Callable[[Any], Awaitable[None]]) -> None:
        """Subscribe to one channel; resubscribe with backoff on any failure (a silent socket included:
        iter_messages raises on it)."""
        delay = 1.0
        while not self._stop.is_set():
            try:
                async with self.bus.subscribe(channel) as pubsub:
                    logger.info(f"{name}_subscribed channel=%s", channel)
                    delay = 1.0
                    async for msg in self.bus.iter_messages(pubsub):
                        await heard(msg.get("data"))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"{name}_listen_failed err=%s retry_in=%.0fs", type(exc).__name__, delay)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
            # Capped low: a hop is only heard while subscribed, so a long backoff is lost turns.
            delay = min(delay * 2, LISTEN_BACKOFF_CAP_SEC)

    def accept_hop(self, data: Any) -> Optional[TurnSignalV1]:
        """One bus message: decode, validate as CockpitHopV1 (the channel's registered schema), cut to a signal (None: not
        one Prime folds)."""
        try:
            decoded = self.bus.codec.decode(data)
            if not decoded.ok:
                raise ValueError("undecodable")
            hop = CockpitHopV1.model_validate(decoded.envelope.payload)
            signal = signal_from_hop(hop.model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001
            self._turn_hops_dropped += 1
            if self._turn_hops_dropped in (1, 10, 100) or self._turn_hops_dropped % 1000 == 0:
                logger.warning("prime_handback_hop_dropped total=%d err=%s", self._turn_hops_dropped,
                               str(exc)[:160])
            return None
        if signal is not None:
            if len(self._turn_inbox) == self._turn_inbox.maxlen:
                # The oldest queued hop is pushed out (counted, never silent).
                self._turn_hops_dropped += 1
                logger.warning("prime_handback_inbox_full dropped_total=%d", self._turn_hops_dropped)
            self._turn_inbox.append(signal)
        return signal

    def _held_turn_ref(self, signal: Optional[TurnSignalV1]) -> Optional[str]:
        """A finished turn that is about a concern Prime holds, or that made or kept a promise, is a relevant event. Its
        ref, else None."""
        if signal is None or signal.stage != "finalize":
            return None
        held = {c.concern_id for c in self.state.concerns}
        asked = {i for p in self.turn_record.pending if p.correlation_id == signal.correlation_id for i in p.prompt_concern_ids}
        asked |= {i for s in self._turn_inbox if s.correlation_id == signal.correlation_id for i in s.prompt_concern_ids}
        if not (held & asked or signal.promise_indices or signal.promises_kept):
            return None
        return f"{TURN_EVENT_PREFIX}{signal.correlation_id}"

    async def accept_surprise(self, data: Any) -> None:
        """The chronicle stored a surprise hunger counts: read hunger on a tick that starts now. A nudge only: the read is the
        usual one, and without this message it happens at its usual time."""
        try:
            decoded = self.bus.codec.decode(data)
            if not decoded.ok:
                raise ValueError("undecodable")
            msg = TemporalSurpriseV1.model_validate(decoded.envelope.payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_surprise_dropped err=%s", str(exc)[:160])
            return
        self._hunger_nudged = True
        await self._event_arrived(*[f"{EXPERIENCE_PREFIX}{i}" for i in msg.event_ids])

    # --- presence (issue #5156) -------------------------------------------------------------------
    def _presence_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_PRESENCE_ENABLED", False))

    def _presence_tick_sec(self) -> float:
        return float(self.s.PRIME_TICK_SEC)

    async def _event_arrived(self, *refs: str) -> None:
        """Relevant events: unread until a tick has read the stored record behind each. Ends the wait between ticks."""
        if self._presence_on() and self.presence is not None:
            for ref in refs:
                self.presence = pres.arrived(self.presence, ref, self.clock())
            await self._presence_step()
        self.wake()

    def _events_read(self, prefix: str, started_at: datetime) -> None:
        if self.presence is not None:
            self.presence = pres.read(self.presence, prefix, started_at)

    async def _load_presence(self) -> None:
        """Read what was saved. A failed read leaves presence unloaded and the next tick tries again: starting new would lose
        a pause and the changes not stored yet."""
        try:
            stored = parse_presence(await self.bus.redis.get(PRIME_PRESENCE_KEY))
            heard = await self.bus.redis.get(HEARD_WHILE_OFF_KEY)
            self._heard_saved = bool(heard)
            self._turn_inbox.extendleft(reversed([TurnSignalV1.model_validate(raw) for raw in json.loads(heard or "[]")]))
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_presence_load_failed err=%s (trying again next tick)", type(exc).__name__)
            return
        now = self.clock()
        if stored is None:
            self.presence = pres.first(now, self._presence_tick_sec())
            return
        self.presence, silent = pres.back_after_gap(stored, now)
        self._presence_sent = stored.seq
        if silent:
            self._stop_clocks(now - silent, now)
            logger.info("prime_presence_back silent_sec=%.0f", silent.total_seconds())

    async def _forget_presence(self) -> None:
        """The flag is off: nothing keeps the saved value true, so it goes. Left there, the flag coming back on would read as
        one long pause."""
        try:
            if await self.bus.redis.get(PRIME_PRESENCE_KEY):
                await self.bus.redis.delete(PRIME_PRESENCE_KEY)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_presence_not_removed err=%s", type(exc).__name__)

    def _stop_clocks(self, paused_from: datetime, now: datetime) -> None:
        self.state = pres.stop_clocks(self.state, paused_from, now)
        if self._intentions_on():
            self.intentions = pres.stop_intention_clocks(self.intentions, paused_from, now)
        if self._day_letter_on():
            self.day_letter = dl.missed_while_off(self.day_letter, paused_from, now)
        self._stop_agenda_clocks(paused_from, now)
        self._clocks_moved = True

    def _is_off(self) -> bool:
        return self._presence_on() and self.presence is not None and self.presence.presence == "off"

    async def _read_switch(self) -> bool:
        """True while Juniper's switch says OFF. An unreadable switch keeps the last value known, and a lost one does too."""
        try:
            raw = await self.bus.redis.get(PRIME_PRESENCE_SWITCH_KEY)
            self._switch = PrimePresenceSwitchV1.model_validate_json(raw) if raw else None
            off = switched_off(self._switch, self.presence)
            if off and self._switch is None and not self._switch_lost:
                logger.warning("prime_presence_switch_missing: Prime stays off until it is turned on in Hub")
            self._switch_lost = off and self._switch is None
            self._switch_off = off
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_presence_switch_unread err=%s", type(exc).__name__)
            if self._switch_off is None:
                self._switch_off = self.presence is not None and self.presence.presence == "off"
        return self._switch_off

    async def _presence_step(self) -> None:
        """Work out presence and activation now, save them, then say what changed. The saved value keeps every recent change,
        so a lost message loses nothing."""
        if not self._presence_on() or self.presence is None:
            return
        async with self._presence_lock:
            off = await self._read_switch()
            now = self.clock()
            body = (await read_arousal_async(self.bus, enabled=True, reader="prime-presence", now=now)).level
            before = self.presence
            if not off and before.presence == "off":
                self._stop_clocks(before.since, now)
            elif before.recent and before.presence == "present":
                # This process was too busy to save for 3 ticks, so readers took it as OFF: the rows must say so too.
                self.presence, _ = pres.back_after_gap(before, now)
            self.presence = pres.step(self.presence, now, off=off, thought=self._thinking, body=body,
                                      switch=self._switch, ripe=self._ripe_refs())
            if self.presence.seq != before.seq:
                logger.info("prime_presence presence=%s activation=%s reason=%s cause=%s body=%s", self.presence.presence,
                            self.presence.activation, self.presence.reason, self.presence.cause_ref or "-", body)
            saved = self.presence.model_dump_json()
            try:
                if self._clocks_moved:
                    # Together: a stop between two writes would lose the pause, or count it twice.
                    both = {PRIME_PRESENCE_KEY: saved, self.identity.state_key: self.state.model_dump_json()}
                    if self._intentions_on():
                        both[it.INTENTIONS_KEY] = self.intentions.model_dump_json()
                    if self._day_letter_on():
                        both[dl.DAY_LETTER_KEY] = self.day_letter.model_dump_json()
                    if self.agenda is not None:
                        both[PRIME_AGENDA_KEY] = self.agenda.model_dump_json()
                    await self.bus.redis.mset(both)
                    self._clocks_moved = False
                else:
                    await self.bus.redis.set(PRIME_PRESENCE_KEY, saved)
            except Exception as exc:  # noqa: BLE001
                logger.warning("prime_presence_save_failed err=%s", type(exc).__name__)
                return
            for event in [e for e in self.presence.recent if e.seq > self._presence_sent]:
                try:
                    await self.bus.publish(PRIME_PRESENCE_CHANNEL, BaseEnvelope(
                        kind=PRIME_PRESENCE_EVENT_KIND, source=self.source, payload=event.model_dump(mode="json")))
                except Exception as exc:  # noqa: BLE001 -- the stored value holds it
                    logger.warning("prime_presence_publish_failed seq=%d err=%s", event.seq, type(exc).__name__)
                self._presence_sent = event.seq

    async def tick(self) -> None:
        """OFF: no thought starts and nothing is ordered, opened or let go. A cancel still owed is asked again. Turns are still
        heard, and are folded when presence is back. A thought under way when the switch is thrown finishes."""
        self._value_choice = None
        try:
            await self._tick_once()
        except BaseException as exc:    # a stop of the service is one too
            await self._value_tick_failed(exc)
            raise
        self._start_value_question()    # last, when the thought is over and saved, and beside the loop (app/prime_values_side.py)

    async def _tick_once(self) -> None:
        if not self._presence_on():
            return await super().tick()
        if self.presence is None:
            await self._load_presence()
            if self.presence is None:
                return  # the switch may say OFF: nothing starts until it can be read
        self._beat_until = time.monotonic() + BEAT_SLACK_SEC
        beat = asyncio.create_task(self._beat(), name="orion-prime-presence-beat")
        try:
            await self._presence_step()
            if self._is_off():
                await self._keep_heard()
                if self._intentions_on():
                    await self._ask_owed_cancels(self.clock())
                await self.save()
                return
            await super().tick()
            await self._heard_is_folded()
        finally:
            beat.cancel()
            await asyncio.gather(beat, return_exceptions=True)

    async def _keep_heard(self) -> None:
        kept = pres.keep_heard(list(self._turn_inbox), {c.concern_id for c in self.state.concerns}, TURN_INBOX_MAX - 100)
        self._turn_inbox.clear()
        self._turn_inbox.extend(kept)
        try:
            await self.bus.redis.set(HEARD_WHILE_OFF_KEY, json.dumps([s.model_dump(mode="json") for s in kept]))
            self._heard_saved = True
        except Exception as exc:  # noqa: BLE001 -- still in memory
            logger.warning("prime_presence_heard_not_saved err=%s", type(exc).__name__)

    async def _heard_is_folded(self) -> None:
        if not self._heard_saved or self._is_off():
            return
        try:
            await self.bus.redis.delete(HEARD_WHILE_OFF_KEY)
            self._heard_saved = False
        except Exception as exc:  # noqa: BLE001 -- tried again next tick
            logger.warning("prime_presence_heard_not_removed err=%s", type(exc).__name__)

    async def think(self, inputs: Any) -> None:
        if not self._presence_on() or self.presence is None:
            return await super().think(inputs) if self._still_awake() else None
        await self._presence_step()
        if self._is_off():  # switched off while the tick was reading or bidding
            logger.info("prime_thought_not_started reason=presence_off")
            return
        if not self._still_awake():
            return
        self._next_thought_id = new_id()
        self._thinking = f"prime_thought:{self._next_thought_id}"
        # A 5xx is tried once more, with a new wait for a seat.
        self._beat_until = time.monotonic() + BEAT_SLACK_SEC + 2 * (
            self._seat_wait_sec() + float(self.s.PRIME_LLM_TIMEOUT_SEC))
        await self._presence_step()
        try:
            if self._still_awake():     # asked again: that save waited, and nothing waits from here to the note of why it woke
                await super().think(inputs)
        finally:
            self._thinking = None
            self._beat_until = time.monotonic() + BEAT_SLACK_SEC

    def _still_awake(self) -> bool:
        """False only when a thread alone was to start this thought and it no longer may (Juniper answered it while the bid was out)."""
        if self.state.pending_changes or not self._agenda_on() or (self._hunger_on() and self._wake_need is not None):
            return True
        if self._thread_still_wakes():
            return True
        logger.info("prime_thought_not_started reason=thread_no_longer_ripe")
        return False

    async def _beat(self) -> None:
        """A tick can be slow and a thought may wait minutes for a seat, and the loop saves nothing then. Keep the saved
        presence fresh for as long as that may take, and no longer: a loop that hangs must still read as OFF."""
        while True:
            await asyncio.sleep(self._presence_tick_sec())
            if time.monotonic() < self._beat_until:
                await self._presence_step()

    async def _close(self, act: ActV1, component: str, *, produced: bool, note: str,
                     at: Optional[datetime] = None) -> bool:
        """A thought's close carries why it woke. A close that could not be sent is tried twice more: without it the thought
        has no reason in the record and the count of the day comes up short."""
        done = await super()._close(act, component, produced=produced, note=note, at=at)
        for wait in CLOSE_RETRY_SEC if component == THOUGHT_COMPONENT else ():
            if done:
                break
            await asyncio.sleep(wait)
            done = await super()._close(act, component, produced=produced, note=note, at=at)
        if component == THOUGHT_COMPONENT:
            self._note_thought_closed(done)
        return done

    def _fold_turns(self, now: datetime) -> None:
        if not self._turn_inbox:
            return
        signals = list(self._turn_inbox)
        self._turn_inbox.clear()
        self.state, self.turn_record, folded = fold_turn_signals(self.state, self.turn_record, signals, now,
                                                                 taken_on=self._taken_on(),
                                                                 contest=self._contest_on())
        for t in folded:
            logger.info("prime_turn_handback corr=%s who=%s verdict=%s promises=%d opened=%s refused=%s settled=%s",
                        t.correlation_id, t.who, t.verdict, len(t.promise_refs), t.opened_concern_id or "-",
                        t.thread_refused or "-", ",".join(t.settled_concern_ids) or "-")

    async def load(self) -> None:
        await super().load()
        await self._load_records()
        if self._presence_on():
            await self._load_presence()  # last: it moves the clocks of what was just read
        else:
            await self._forget_presence()

    async def _load_reach(self) -> None:
        """Guard 6's memory, beside the state. With the switch off it is removed, so that switched on again it says nothing old."""
        try:
            raw = await self.bus.redis.get(NEED_REACH_KEY)
            if raw and not self._need_reach_on():
                await self.bus.redis.delete(NEED_REACH_KEY)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_need_reach_load_failed err=%s (trying again next tick)", type(exc).__name__)
            return
        self._reach_loaded = True
        if raw and self._need_reach_on():
            try:
                self.state = PrimeNeedReachV1.model_validate_json(raw).into(self.state)
                self._reach_saved = raw.decode() if isinstance(raw, bytes) else raw
            except Exception as exc:  # noqa: BLE001
                logger.warning("prime_need_reach_unreadable err=%s (starting empty)", type(exc).__name__)

    async def _save_reach(self) -> None:
        """Before the state: a stop between the two leaves a thought or a message counted, never forgotten."""
        if not self._need_reach_on() or not self._reach_loaded:
            return
        new = PrimeNeedReachV1.of(self.state).model_dump_json()
        if new == self._reach_saved:
            return
        try:
            await self.bus.redis.set(NEED_REACH_KEY, new)
            self._reach_saved = new
        except Exception as exc:  # noqa: BLE001 -- the next save tries again
            logger.warning("prime_need_reach_save_failed err=%s", type(exc).__name__)

    async def _load_records(self) -> None:
        await self._load_reach()
        await self._load_agenda()
        if self._day_letter_on():
            try:
                raw = await self.bus.redis.get(dl.DAY_LETTER_KEY)
                if raw:
                    self.day_letter = dl.PrimeDayLetterStateV1.model_validate_json(raw)
            except Exception as exc:  # noqa: BLE001
                logger.warning("prime_day_letter_load_failed err=%s (starting empty)", str(exc)[:200])
        if self._dream_day_on():
            try:
                raw = await self.bus.redis.get(dd.DREAM_DAY_KEY)
                if raw:
                    self.dream_day = dd.PrimeDreamDayStateV1.model_validate_json(raw)
            except Exception as exc:  # noqa: BLE001
                logger.warning("prime_dream_day_load_failed err=%s (starting empty)", str(exc)[:200])
        if self._intentions_on():
            try:
                raw = await self.bus.redis.get(it.INTENTIONS_KEY)
                if raw:
                    self.intentions = it.PrimeIntentionsStateV1.model_validate_json(raw)
            except Exception as exc:  # noqa: BLE001
                logger.warning("prime_intentions_load_failed err=%s (starting empty)", str(exc)[:200])
        await self._load_decisions()
        if self._gate_on():
            await self._load_told()
            await self._load_run_now()
        if not self._handback_on():
            return
        try:
            raw = await self.bus.redis.get(TURNS_KEY)
            if raw:
                self.turn_record = PrimeTurnsStateV1.model_validate_json(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_turns_load_failed err=%s (starting empty)", str(exc)[:200])

    # --- persistence: Prime's first published call ------------------------------------------
    async def save(self) -> None:
        """Save the state, then publish the read-only concerns view (curiosity replica design section 2):
        ids, words, age and arc of the open concerns, for another loop instance to read without touching
        Prime's state. Written on every save, so its ``as_of`` doubles as Prime's liveness: a reader that
        finds it old knows Prime stopped."""
        await self._save_reach()
        if self._decide_on():
            await self._save_decisions()
        elif not self._decide_loaded:
            await self._load_decisions()   # so that what was held then is not compared when the rule is on again
        await super().save()
        await self._presence_step()
        await self._save_agenda()
        if self._handback_on():
            try:
                await self.bus.redis.set(TURNS_KEY, self.turn_record.model_dump_json())
            except Exception as exc:  # noqa: BLE001
                logger.warning("prime_turns_save_failed err=%s", type(exc).__name__)
        if self._day_letter_on():
            try:
                await self.bus.redis.set(dl.DAY_LETTER_KEY, self.day_letter.model_dump_json())
            except Exception as exc:  # noqa: BLE001
                logger.warning("prime_day_letter_save_failed err=%s", type(exc).__name__)
        if self._dream_day_on():
            try:
                await self.bus.redis.set(dd.DREAM_DAY_KEY, self.dream_day.model_dump_json())
            except Exception as exc:  # noqa: BLE001
                logger.warning("prime_dream_day_save_failed err=%s", type(exc).__name__)
        if self._intentions_on():
            await self._save_intentions()
        if self._gate_on():
            await self._save_told()
        try:
            await self.bus.redis.set(PRIME_CONCERNS_KEY, concerns_view(self.state, now=self.clock()).model_dump_json())
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_concerns_view_publish_failed err=%s", type(exc).__name__)
        if self._stretch_view is not None:
            try:
                await self.bus.redis.set(PRIME_STRETCH_KEY, self._stretch_view.model_dump_json())
            except Exception as exc:  # noqa: BLE001
                logger.warning("prime_stretch_view_publish_failed err=%s", type(exc).__name__)

    async def _save_intentions(self) -> None:
        try:
            await self.bus.redis.set(it.INTENTIONS_KEY, self.intentions.model_dump_json())
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_intentions_save_failed err=%s", type(exc).__name__)

    # --- loop hooks (orion/mindloop/runtime.py) ----------------------------------------------
    def _log_started(self) -> None:
        logger.info("prime_started tick_sec=%s route=%s holdback=%s concerns=%d open_questions=%d",
                    self.s.PRIME_TICK_SEC, self.s.PRIME_LLM_ROUTE, self.s.PRIME_HOLDBACK_FRACTION,
                    len(self.state.concerns), len(self.state.open_nominations))

    async def _upkeep(self) -> tuple[FrameInputs, datetime]:
        """Read the body and attention, record what changed, settle what is due, publish concern acts."""
        snap, inputs = await self._read_body_and_attention()
        now = self.clock()
        if self._intentions_on():
            # Before observe(): a concern taken on does not fade while its run is open.
            self.state = it.keep_taken_on(self.state, self.intentions, now)
        unseen = await self._decide_keeps() if self._decide_on() else set()
        self.state = lapse_concerns(observe(
            self.state, snap, now, keep=decide.outlasts_the_day(self.state, unseen, can_tell=self._gate_on()) if self._decide_on() else ()), now, keep=unseen)
        if self._sitting_wake_on():
            sitting, watch, err = await self._read_sitting()
            self.state = sw.observe_sitting(self.state, sitting, read_ok=err is None, now=now)
            inputs.sitting_line = sw.sitting_frame_line(sitting, watch, now=now, read_error=err)
        if self._intentions_on():
            self.state = it.age_out(self.state, self.intentions, now, keep=unseen)
        if self._handback_on():
            self._fold_turns(now)
            self._events_read(TURN_EVENT_PREFIX, now)
            inputs.turns = turn_lines(self.turn_record, now)
        if self._day_letter_on():
            await self._day_letter_upkeep(now)
        if self._dream_day_on():
            await self._dream_day_upkeep(now)
        if self._intentions_on():
            await self._intention_upkeep(now)
        if self._gate_on():
            await self._gate_upkeep(now)
            await self._run_now_upkeep(now)
        if dig_project.enabled():
            await self._open_project_concerns(now)
        if self._intentions_on():
            await self._chore_offer(now)
            if bool(getattr(self.s, "PRIME_LETTER_CHORE_ENABLED", False)):
                await self._letter_chore_offer(now)
        # The concern contest (orion/prime/slots.py): after every path that opens, ends or queues a concern this tick,
        # before the concern acts are flushed, so a seated concern opens its act and a displaced one closes on this tick.
        if self._decide_on():
            await self._decide_upkeep(now)
        self._run_contest(now)
        await self._maybe_settle(now)
        await self._settle_regulations(now)
        if self._look_on():
            await self._look_upkeep(now)
        await self._flush_concern_acts()
        if self._hunger_on():
            await self._hunger_upkeep(now, inputs)
        if self._agenda_on():
            await self._agenda_upkeep(now)
        if self._stretch_on():
            await self._look_at_stretch(now)
        return inputs, now

    def _project_attempts_per_day(self) -> Any:
        """How many attempts one project may use per UTC day (issue #4524).

        Passed as read: the opener turns an unread or out-of-range value into its own default (1, the pace
        before the key existed) and holds any value to the widest attempt count the step read can see. That
        clamp is for a caller that hands over something raw; a bad value in the environment fails
        ``Settings`` validation first and the service does not start, as with every other bounded key here.
        """
        return getattr(self.s, "PRIME_PROJECT_ATTEMPTS_PER_DAY",
                       project_concerns.DEFAULT_ATTEMPTS_PER_DAY)

    async def _open_project_concerns(self, now: datetime) -> None:
        """One concern per active project that has none held or waiting. A failed read skips the tick."""
        try:
            rows = await asyncio.to_thread(self.read_active_projects)
        except Exception as exc:  # noqa: BLE001 -- a project read never fails the tick
            logger.warning("prime_project_concerns_unread err=%s", f"{type(exc).__name__}: {str(exc)[:160]}")
            return
        open_refs: set[str] = set()
        attempts: dict[str, int] = {}
        used: set[str] = set()
        if self._intentions_on():
            finished = project_concerns.finished_ids(self.intentions)
            open_ids = it.open_ids(self.intentions)
            used = set(finished) | open_ids
            # Before the opener, so the replacement opens on this same tick (issue #5263).
            self.state, ended = project_concerns.end_reused_id_concerns(
                self.state, now, finished=finished, open_ids=open_ids)
            if ended:
                logger.info("prime_project_concerns_reused_id_ended n=%d ids=%s", len(ended), ",".join(ended))
            open_refs = project_concerns.open_intention_project_refs(self.intentions, self.state)
            # intentions.done, source project_step, closed today: per-project counts. No new column.
            attempts = project_concerns.project_attempts_today(self.intentions, rows or [], now)
        ideas: list[dict[str, Any]] = []
        ideas_unread = False
        try:
            ideas = await asyncio.to_thread(self.read_project_ideas)
        except Exception as exc:  # noqa: BLE001 -- an unread shelf still seats a project
            ideas_unread = True
            logger.warning("prime_project_ideas_unread err=%s (not an empty shelf)",
                           f"{type(exc).__name__}: {str(exc)[:160]}")
        if ideas_unread:
            # A failed read is not an empty shelf. Seating a project still happens. The clock stays.
            self.state, added = project_concerns.open_missing_project_concerns(
                self.state, rows or [], now, open_event_refs=open_refs, attempts_today=attempts,
                attempts_per_day=self._project_attempts_per_day(), used_ids=used, choice=None)
            if added:
                stops = [c.concern_id for c in (*self.state.concerns, *self.state.waiting)
                         if c.concern_id in added and PROJECT_STOP_RE.search(c.text)]
                logger.info("prime_project_concerns_opened n=%d ids=%s said_stop=%s", len(added), ",".join(added),
                            ",".join(stops) or "none")
            return
        active_n = sum(1 for r in (rows or []) if str(r.get("status") or "") == "active")
        newest = None
        for idea in ideas:
            at = idea.get("created_at")
            if isinstance(at, datetime) and (newest is None or at > newest):
                newest = at
        clock_unread = False
        try:
            raw_clock = await self.bus.redis.get(project_choice.CHOICE_KEY)
            if isinstance(raw_clock, bytes):
                raw_clock = raw_clock.decode()
            clock = (project_choice.ChoiceClockV1.model_validate_json(raw_clock)
                     if raw_clock else project_choice.ChoiceClockV1())
        except Exception as exc:  # noqa: BLE001
            # A failed read is not a new clock. Writing a fresh one would restart the 7-day wait.
            clock_unread = True
            logger.warning("prime_project_choice_clock_unread err=%s (the wait stays)",
                           type(exc).__name__)
        if clock_unread:
            self.state, added = project_concerns.open_missing_project_concerns(
                self.state, rows or [], now, open_event_refs=open_refs, attempts_today=attempts,
                attempts_per_day=self._project_attempts_per_day(), used_ids=used, choice=None)
            if added:
                stops = [c.concern_id for c in (*self.state.concerns, *self.state.waiting)
                         if c.concern_id in added and PROJECT_STOP_RE.search(c.text)]
                logger.info("prime_project_concerns_opened n=%d ids=%s said_stop=%s", len(added), ",".join(added),
                            ",".join(stops) or "none")
            return
        clock, due = project_choice.advance(
            clock, now, active_n=active_n, idea_n=len(ideas), newest_idea_at=newest)
        choice_open = any(op.source == "project_choice" for op in self.intentions.open)
        if choice_open and not clock.turn_open:
            # The clock write was lost. The turn is already open, so nothing seats or orders another.
            clock = project_choice.note_turn_opened(clock, now)
        offer = None
        # A choosing turn already open, or one whose run is not known to have stopped, does not seat a second one beside it.
        if (not clock.turn_open and not self.intentions.counts_as_open("project_choice", now) and project_choice.trigger_on(
                active_n, len(ideas), quiet_until=clock.quiet_until, now=now)):
            born = newest or now
            offer = project_choice.ChoiceOffer(
                n=clock.choice_n + 1, idea_n=len(ideas), born=born,
                text=f"{len(ideas)} idea{'s' if len(ideas) != 1 else ''} on the shelf, and a project slot is free")
        self.state, added = project_concerns.open_missing_project_concerns(
            self.state, rows or [], now, open_event_refs=open_refs, attempts_today=attempts,
            attempts_per_day=self._project_attempts_per_day(), used_ids=used, choice=offer)
        if offer is not None and any(
                (c.event_ref or "").startswith(project_choice.CHOICE_PREFIX)
                for c in (*self.state.concerns, *self.state.waiting) if c.concern_id in added):
            clock = clock.model_copy(update={"choice_n": offer.n})
        if due and not clock.turn_open:
            if self._intentions_on() and offer is not None:
                held_choice = next((c for c in self.state.concerns
                                    if (c.event_ref or "").startswith(project_choice.CHOICE_PREFIX)), None)
                # Seated: Prime's own take-on path. Not seated (a project holds the one slot): order
                # directly, the way the day letter does, so a full list cannot starve the shelf.
                concern = held_choice or project_concerns.choice_concern(
                    offer, now, project_concerns.known_ids(self.state) | used)
                opened = await self._open_taken_on(
                    concern, "the shelf has waited 7 days", "backstop", None, now)
                if opened:
                    clock = project_choice.note_turn_opened(clock, now)
                    if clock.choice_n < offer.n:
                        clock = clock.model_copy(update={"choice_n": offer.n})
                    logger.info("prime_project_choice_backstop ideas=%d active=%d seated=%s",
                                len(ideas), active_n, held_choice is not None)
            elif clock.backstop_said_at is None or now - clock.backstop_said_at >= timedelta(days=1):
                clock = clock.model_copy(update={"backstop_said_at": now})
                logger.info("prime_project_choice_backstop_waiting ideas=%d active=%d", len(ideas), active_n)
        try:
            await self.bus.redis.set(project_choice.CHOICE_KEY, clock.model_dump_json())
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_project_choice_clock_unwritten err=%s", type(exc).__name__)
        if added:
            stops = [c.concern_id for c in (*self.state.concerns, *self.state.waiting)
                     if c.concern_id in added and PROJECT_STOP_RE.search(c.text)]
            logger.info("prime_project_concerns_opened n=%d ids=%s said_stop=%s", len(added), ",".join(added),
                        ",".join(stops) or "none")

    def _wants_to_think(self, now: datetime) -> bool:
        if self._is_off():  # switched off while this tick was reading
            return False
        return wants_to_think(self.state, now, refractory=timedelta(seconds=float(self.s.PRIME_REFRACTORY_SEC)),
                              need_wake=(self._hunger_on() and self._wake_need is not None)
                              or (self._agenda_on() and self._wake_thread is not None))

    # --- hunger (integration design Part B; orion/prime/hunger.py) ----------------------------------------
    def _hunger_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_HUNGER_NEEDS_ENABLED", False))

    def _need_reach_on(self) -> bool:
        """A need can bring a want (orion/prime/wants.py). Off: no such event reaches the frame, whatever orion-durable-runs offers."""
        return bool(getattr(self.s, "ORION_NEED_REACH_ENABLED", False))

    async def _read_hunger_inputs(self) -> None:
        """durable-runs GET /temporal-self/hunger?organ=prime (TemporalHungerInputsV1). A failed read keeps the last
        good one for one more read interval, then drops it: surprise and connection are then unknown (no need from
        them, and the frame says so), never "calm"."""
        url = f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{HUNGER_PATH}?organ={NOW_ORGAN}"
        if self._presence_on() and self._hunger_due is not None:
            # When this read would have run with no nudge: durable-runs stores it beside the time it did run.
            url += f"&due={urllib.parse.quote(self._hunger_due.isoformat())}"
        try:
            raw = await asyncio.to_thread(self.get_json, url)
            data = TemporalHungerInputsV1.model_validate(raw).model_dump(mode="python")
        except Exception as exc:  # noqa: BLE001 -- hunger never fails the tick
            why = (f"{type(exc).__name__}: {str(exc)[:120]}" if not (isinstance(exc, urllib.error.HTTPError)
                                                                   and exc.code == 404) else "the read is off (404)")
            if self._hunger_error is not None:  # second failure in a row: the old read is too old to trust
                self._hunger_inputs = None
            self._hunger_error = why
            logger.warning("prime_hunger_unread reason=%s url=%s", why, url)
            return
        self._hunger_inputs, self._hunger_error = data, None

    async def _read_learning(self) -> None:
        """orion-prediction GET /learning-progress. Off (no need, no unread line) when PRIME_PREDICTION_URL is empty."""
        base = str(getattr(self.s, "PRIME_PREDICTION_URL", "") or "").strip()
        if not base:
            self._learning, self._learning_error = None, None
            return
        url = f"{base.rstrip('/')}{LEARNING_PATH}"
        try:
            raw = await asyncio.to_thread(self.get_json, url)
            if not isinstance(raw, dict) or not isinstance(raw.get("series"), list):
                raise ValueError("no series list")
        except Exception as exc:  # noqa: BLE001 -- hunger never fails the tick
            why = ("the read is off (404)" if isinstance(exc, urllib.error.HTTPError) and exc.code == 404
                   else f"{type(exc).__name__}: {str(exc)[:120]}")
            if self._learning_error is not None:
                self._learning = None
            self._learning_error = why
            logger.warning("prime_learning_unread reason=%s url=%s", why, url)
            return
        self._learning, self._learning_error = raw, None

    def _learning_on(self) -> bool:
        return bool(str(getattr(self.s, "PRIME_PREDICTION_URL", "") or "").strip())

    async def _hunger_upkeep(self, now: datetime, inputs: FrameInputs) -> None:
        """Refresh the read when due, recompute the needs, decide which (if any) wakes Prime."""
        every = float(getattr(self.s, "PRIME_HUNGER_READ_SEC", 300.0))
        due = None if self._hunger_read_at is None else self._hunger_read_at + timedelta(seconds=every)
        planned = due is None or now >= due
        if self._hunger_nudged or planned:
            # An early read is an extra one: the plan does not move, so a failed early read costs nothing, and ``due`` stays
            # what the wait would have been with no message.
            self._hunger_nudged = False
            if planned:
                self._hunger_read_at = now
            self._hunger_due = due or now
            asked_at = self.clock()  # not ``now``: a surprise told since the tick began is in this read too
            await self._read_hunger_inputs()
            if self._hunger_error is None:
                self._events_read(EXPERIENCE_PREFIX, asked_at)
            await self._read_learning()
        self.state = hg.prune(self.state, now)
        taken = it.open_ids(self.intentions) if self._intentions_on() else set()
        self._needs = hg.compute_needs(self.state, now, self._hunger_inputs, taken_on=taken,
                                       horizon_of=it.horizon_for if self._intentions_on() else None,
                                       events=inputs.events if inputs.event_mode else None,
                                       evidence_clock=self._evidence_clock_on(), learning=self._learning,
                                       sentinel_road=bool(getattr(self.s, "SENTINEL_HUNGER_ROAD", False)))
        self.state = hg.track_troughs(self.state, self._needs,
                                      events_read=not inputs.event_mode or inputs.events is not None,
                                      hunger_read=self._hunger_inputs is not None and self._hunger_error is None,
                                      learning_read=self._learning is not None and self._learning_error is None,
                                      now=now)
        held: set[str] = set()
        if self._need_reach_on():
            if not self._reach_loaded:
                await self._load_reach()
            events = inputs.events if inputs.event_mode else None
            self._offers_listed = None if events is None else [str(e["event_ref"]) for e in events.get("wants") or [] if is_need_offer(e)]
            if events is not None or not inputs.event_mode:  # unread is unknown: the last known offers still stand
                self._need_offers = hg.offers_of_needs(self._needs, events, now)
            self.state = hg.note_silence_offers(self.state, events)
            self.state = hg.track_rises(self.state, self._needs, self._need_offers, now,
                                        hunger_read=self._hunger_inputs is not None and self._hunger_error is None,
                                        learning_read=self._learning is not None and self._learning_error is None,
                                        silence=hg.silence_key(self._hunger_inputs))
            held, self._risen_at = hg.held_back(self._needs, self._need_offers, self._risen_at, now, self.state.needs.reached)
        else:
            self.state = hg.without_reaches(self.state)
        wake = hg.pick_wake(self._needs, self.state, now, held=held,
                            threshold=float(getattr(self.s, "PRIME_HUNGER_THRESHOLD", hg.THRESHOLD)),
                            budget=int(getattr(self.s, "PRIME_HUNGER_DAILY_BUDGET", hg.DAILY_BUDGET)))
        if (wake.key if wake else None) != (self._wake_need.key if self._wake_need else None):
            logger.info("prime_need_wake need=%s ref=%s drive=%.3f damped=%.3f needs=%d budget_used=%d",
                        wake.name if wake else "-", wake.ref if wake else "-", wake.drive if wake else 0.0,
                        wake.damped if wake else 0.0, len(self._needs), hg.thoughts_in_window(self.state.needs, now))
        self._wake_need = wake

    def _want_extras(self) -> dict[str, Any]:
        """The bid carries hunger (spec Part B, "How hunger reaches the market"): ``salience`` = the waking need's
        damped drive, so the market's intensity is max(clock hunger, need). Only when a need crossed its threshold:
        a weak need waits for the clock. NO ``event_ref``: GET /physiology/event-wants lists every want that has one,
        so Prime's own bid would come back to Prime as an event to think about (review finding, a self-feeding
        loop). The need is named in the prime_need_wake and prime_thought log lines."""
        if not self._hunger_on() or self._wake_need is None:
            return {}
        return {"salience": round(self._wake_need.damped, 6)}

    async def _open_thought(self, act: ActV1, started_at: datetime) -> None:
        await super()._open_thought(act, started_at)
        if self._sitting_wake_on():
            # Game company patch 4: each sitting is named by at most 2 thoughts (orion/prime/sitting.py).
            self.state = sw.note_sitting_thought(self.state)
        if self._offers_listed is not None:
            self.state = hg.note_offers_shown(self.state, self._need_offers, started_at, self._offers_listed)
        if self._woke_only_to_decide():
            self._note_decision_wake(started_at)
            return
        if self._hunger_on() or self._thought_thread is not None:
            # Guards 4 and 5: the thought counts for the budget; its content line is recorded as having fired.
            # One a ripe thread started is on the agenda's own list (8 a day), never on both.
            woke = self._thought_need
            with_it = [n for n in self._needs if woke is not None and self._need_offers.get(n.key) == woke.ref]
            self.state = hg.note_thought(self.state, started_at, woke, agenda=self._thought_thread is not None, with_it=with_it)

    def _pending_count(self) -> int:
        return len(self.state.pending_changes)

    def _tell(self, text: str) -> None:
        self.state = _with_outcome_line(self.state, text)

    def _thought_act(self, thought_id: str, horizon_sec: float) -> ActV1:
        return thought_act(thought_id, llm_timeout_sec=horizon_sec)

    def _woke_note(self) -> str:
        """Why this thought woke (the act's close note). A need wake starts ``woke: need:<name> <ref>`` (the stable
        trace the roundup counts, orion/prime/hunger.py); a change wake is ``woke: <changes>`` as before."""
        self._thought_need = self._thought_thread = None
        threshold = float(getattr(self.s, "PRIME_HUNGER_THRESHOLD", hg.THRESHOLD))
        texts = [c.text for c in self.state.pending_changes]
        if self._hunger_on() and self._wake_need is not None and (not texts or self._wake_need.damped >= threshold):
            self._thought_need = self._wake_need
        self._wake_data = wake_fields(self.state.pending_changes, woke_need=self._thought_need,
                                 needs=[n for n in self._needs if n.damped >= threshold] if self._hunger_on() else [],
                                 dropped=self.state.pending_dropped, threads=self._ripe())
        if self._thought_need is not None:
            changes = woke_note(texts)[len("woke: "):] if texts else ""
            if len(changes) > 100:
                changes = changes[:97] + "..."
            return hg.woke_prefix(self._thought_need) + (f" (also: {changes})" if changes else "")
        if self._wake_data is not None and self._wake_data["wake_road"] == "agenda":
            self._thought_thread = self._wake_data["wake_ref"].removeprefix(THREAD_REF)
            return f"woke: {self._wake_data['wake_reason']} {self._wake_data['wake_ref']}"
        return woke_note(texts)

    def _new_thought_id(self) -> str:
        # The runtime makes the id just before _ask; the now read names the thought it is for (run_ref).
        self._thought_id, self._next_thought_id = self._next_thought_id or new_id(), None
        self._stretch_note_ids = []
        self._direction_note_ids = []
        return self._thought_id

    # --- the catch-up: what happened, in order (orion/prime/stretch.py) ------------------------------------------
    def _stretch_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_CATCHUP_ENABLED", False))

    async def _get_stretch(self, run_ref: Optional[str] = None) -> tuple[Optional[TemporalCatchupV1], Optional[str]]:
        """GET /temporal-self/catch-up. (page, None) or (None, why); a failed read is never an empty stretch."""
        # ``knows``: the newer kinds this build can read; the server holds the others back instead of breaking the page.
        ask = {"knows": ",".join(sorted(ASKED_FOR_KINDS)), **({"run_ref": run_ref} if run_ref else {})}
        url = f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{CATCHUP_PATH}?{urllib.parse.urlencode(ask)}"
        try:
            page = TemporalCatchupV1.model_validate(await asyncio.to_thread(self.get_json, url))
        except Exception as exc:  # noqa: BLE001 -- the stretch never fails a tick or a thought
            why = ("the read is off (404)" if isinstance(exc, urllib.error.HTTPError) and exc.code == 404
                   else f"{type(exc).__name__}: {str(exc)[:120]}")
            logger.warning("prime_stretch_unread reason=%s url=%s", why, url)
            return None, why
        if run_ref and page.episodes and not page.shown_id:
            return None, "the read was not stored"  # it could not be closed, so it must not be shown
        return page, None

    async def _look_at_stretch(self, now: datetime) -> None:
        """Once a minute: how much is unread, for the Prime block. Stores nothing, wakes nothing. A failed read keeps the
        last summary (it goes stale in the block on its own clock)."""
        if self._stretch_looked_at is not None and (now - self._stretch_looked_at).total_seconds() < STRETCH_LOOK_SEC:
            return
        self._stretch_looked_at = now
        page, _err = await self._get_stretch()
        if page is not None:
            self._stretch_view = stretch_view(page, now=now)

    async def _read_stretch(self) -> tuple[Optional[TemporalCatchupV1], Optional[str]]:
        """The stretch this thought shows. A page stored for a try that never reached the model is reused."""
        clock = self.clock()
        if self._stretch_unseen is not None:
            read_at, page = self._stretch_unseen
            if (clock - read_at).total_seconds() <= NOW_REUSE_MAX_SEC:
                return page, None
            self._stretch_unseen = None
        page, err = await self._get_stretch(f"{PRIME_IDENTITY.thought_ref}{self._thought_id}")
        if page is not None and page.episodes:
            self._stretch_unseen = (clock, page)
        return page, err

    def _stretch_after_call(self, page: Optional[TemporalCatchupV1], *, reached: bool) -> None:
        if not reached or page is None or not page.episodes:
            return
        self._stretch_unseen, self._stretch_shown = None, page
        self._stretch_note_ids, self._stretch_cites = episode_ids(page), []
        # How far behind the reading is: oldest first, so the first episode shown is the oldest unread one.
        logger.info("prime_stretch_shown episodes=%d waiting=%d oldest_at=%s", len(page.episodes), page.remaining,
                    page.episodes[0].at.isoformat())

    async def _close_stretch(self, cites: list[str], thought_id: str) -> str:
        """Mark the shown episodes read. Called once the model was reached; a failed post leaves them unread and
        ``_after_think`` tries once more."""
        page = self._stretch_shown
        if page is None:
            return "none"
        use = await self._record_now_use(shown_id=page.shown_id, cites=cites, thought_id=thought_id)
        if use != "failed":
            self._stretch_shown = None
        else:
            self._stretch_cites = cites
        return use

    def _thought_close_note(self, woke: str, note: str) -> str:
        base = super()._thought_close_note(woke, note).replace(WAKE_MARK, " | wake data: ")  # quoted text is never the mark
        # The ids go after the note's usual 500 characters, so they neither cut it nor are cut with it.
        ids = [part for part in (direction_note(self._direction_note_ids), shown_note(self._stretch_note_ids)) if part]
        return " | ".join([base[:500], *ids]) + wake_note(self._wake_data)

    def _parse_answer(self, parsed: Optional[dict[str, Any]]) -> tuple[Any, Optional[str]]:
        self._hear_worth(parsed)
        answer, err = self._parse_look(parsed, (*self._work_moves(), *self._pursuit_moves(), *self._wants_moves()))
        return self._several_take_ons(answer), err

    async def _after_think(self) -> None:
        self._thought_need, self._shown_needs, self._wake_data, self._thought_thread = None, [], None, None
        if self._stretch_shown is not None:
            # The model saw the stretch but the thought did not conclude (preempted, an unusable answer), or the close
            # post failed: it was read either way.
            await self._close_stretch(self._stretch_cites, self._thought_id or "")
            self._stretch_shown = None
        await self._post_thought_attention()
        await self._store_worth(self._thought_id)
        await self._flush_concern_acts()

    # --- the day letter: Prime's end-of-day turn (living Prime design, Part 3) -----------------
    # --- the day dream's plan (day-dream Patch 2b) ---------------------------------------------
    def _dream_day_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_DREAM_DAY_ENABLED", False))

    async def _dream_day_upkeep(self, now: datetime) -> None:
        """Once per Denver day: read last night's dream_day row and apply its plan (orion/prime/day_dream.py).
        Throttled to dd.CHECK_INTERVAL_SEC. Never raises into the tick."""
        last = self._dream_day_checked_at
        if last is not None and (now - last).total_seconds() < dd.CHECK_INTERVAL_SEC:
            return
        self._dream_day_checked_at = now
        try:
            await self._dream_day_step(now)
        except Exception:  # noqa: BLE001
            logger.warning("prime_dream_day_step_failed", exc_info=True)

    async def _dream_day_step(self, now: datetime) -> None:
        day = dl.yesterday(now)
        if dd.is_applied(self.dream_day, day):
            return
        url = f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}/dream-day/result?day={day.isoformat()}"
        data, err = await self._read(url)
        if data is None:
            logger.info("prime_dream_day_unread day=%s err=%s", day, err)
            return
        if not data.get("found"):
            return  # tonight's run has not written yet; checked again later
        plan = dd.parse_plan(data.get("plan"))
        taken_on = frozenset(it.open_ids(self.intentions)) if self._intentions_on() else frozenset()
        self.state, done = dd.apply_plan(self.state, day, plan, now, run_id=data.get("run_id"), taken_on=taken_on)
        self.dream_day = dd.record(self.dream_day, done)
        logger.info("prime_dream_day_applied day=%s run=%s dropped=%s opened=%s kept=%d skipped=%s", day,
                    done.run_id or "-", ",".join(done.dropped) or "-", ",".join(done.opened) or "-", done.kept,
                    "; ".join(done.skipped) or "-")

    def _day_letter_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_DAY_LETTER_ENABLED", False))

    def _letter_cfg(self, name: str, default: float) -> float:
        return float(getattr(self.s, f"PRIME_DAY_LETTER_{name}", default))

    async def _post(self, url: str, body: dict[str, Any], *,
                    send: Optional[Callable[[str, dict[str, Any]], Any]] = None) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        try:
            data = await asyncio.to_thread(send or self.post_json, url, body)
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {str(exc)[:160]}"
        if not isinstance(data, dict):
            return None, "not a JSON object"
        return data, None

    def _letter_check_due(self, now: datetime) -> bool:
        last = self._day_letter_checked_at
        if last is not None and (now - last).total_seconds() < dl.CHECK_INTERVAL_SEC:
            return False
        self._day_letter_checked_at = now
        return True

    async def _day_letter_upkeep(self, now: datetime) -> None:
        """One step of the end-of-day move per tick at most. Never raises into the tick."""
        try:
            await self._day_letter_step(now)
        except Exception:  # noqa: BLE001
            logger.warning("prime_day_letter_step_failed", exc_info=True)

    async def _day_letter_step(self, now: datetime) -> None:
        op = self.day_letter.open
        if op is not None and op.act_id is not None:
            # Writing: the order was not answered yet (send it again), or the run is out (read it).
            if not self._letter_check_due(now):
                return
            if op.order_status in (None, "unavailable"):
                if op.deadline_at is not None and now >= op.deadline_at:
                    # The first order may have landed with its answer lost: a run that exists is followed.
                    run, _err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}/runs/{op.run_id}")
                    if run is not None:
                        self.day_letter = self.day_letter.model_copy(update={"open": op.model_copy(update={
                            "order_status": "exists"})})
                        await self._settle_letter(now)
                        return
                    await self._close_letter(now, produced=False, outcome="not_written",
                                             note=f"Hub never took the order before the run's deadline "
                                                  f"({op.order_detail or 'no answer'})")
                    return
                await self._order_letter(now)
                return
            await self._settle_letter(now)
            return
        if op is not None:
            # The act's open failed last time: try again (no bid; tier 0).
            if self._letter_check_due(now):
                await self._open_letter(now)
            return
        if not self._letter_check_due(now):
            return
        day = dl.yesterday(now)
        if dl.handled(self.day_letter, day):
            return
        closed, _err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}/temporal-self/day/{day.isoformat()}")
        if closed is None:
            # Not drained by the chronicle yet (404), or unreadable: look again later. A day the chronicle never
            # closes gets no letter; Hub names it in the next letter's order (the day before with no row).
            logger.info("prime_day_letter_day_not_closed day=%s err=%s", day, (_err or "-")[:160])
            return
        status_raw, err = await self._read(
            f"{self.s.PRIME_HUB_URL.rstrip('/')}{ORION_DAY_STATUS_PATH.format(letter_date=day.isoformat())}")
        if status_raw is None:
            logger.info("prime_day_letter_status_unread day=%s err=%s", day, err)
            return
        try:
            status = OrionDayLetterStatusV1.model_validate(status_raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_day_letter_status_invalid day=%s err=%s", day, str(exc)[:160])
            return
        if status.letter_exists:
            self.day_letter = dl.finish(self.day_letter, dl.PrimeDayLetterDoneV1(
                letter_date=day, outcome="already_written", reason=f"run {status.run_id} wrote it", closed_at=now,
                run_id=status.run_id))
            logger.info("prime_day_letter_already_written day=%s run=%s", day, status.run_id)
            return
        self.day_letter = dl.start(self.day_letter, day, now)
        self._tell(f"yesterday ({day}) is closed and has no letter yet: I am writing it")
        logger.info("prime_day_letter_due day=%s", day)
        await self._open_letter(now)

    async def _open_letter(self, now: datetime) -> None:
        """Tier 0 (Juniper 2026-11-12: "It needs to happen each day"): no bid, no price, no self-monitor gate.
        Open the make act and order the first run. Live 11-11: a tier-2 bid was deferred for 10 h."""
        op = self.day_letter.open
        day = op.letter_date
        deadline_h = self._letter_cfg("RUN_DEADLINE_HOURS", 12.0)
        act = dl.make_act(day, horizon_sec=deadline_h * 3600.0 + dl.ACT_HORIZON_GRACE_SEC)
        if not await self._open(act, dl.DAY_LETTER_COMPONENT, at=now):
            logger.info("prime_day_letter_act_open_failed day=%s (tried again next check)", day)
            return
        self.day_letter = self.day_letter.model_copy(update={"open": op.model_copy(update={
            "act_id": act.act_id, "act_opened_at": now, "attempt": 1,
            "run_id": dl.letter_run_id(day, 1), "correlation_id": dl.letter_correlation_id(day, 1),
            "deadline_at": now + timedelta(hours=deadline_h)})})
        logger.info("prime_day_letter_opened day=%s act=%s", day, act.act_id)
        self._day_letter_checked_at = now
        await self._order_letter(now)

    async def _order_letter(self, now: datetime) -> None:
        op = self.day_letter.open
        missed = dl.missed_for(self.day_letter, op.letter_date)
        order = OrionDayLetterOrderV1(
            letter_date=op.letter_date, run_id=op.run_id, correlation_id=op.correlation_id, prime_act_id=op.act_id,
            missed_letters=missed, deadline_at=op.deadline_at, timeout_sec=self._letter_cfg("TURN_TIMEOUT_SEC", 3600.0))
        data, err = await self._post(f"{self.s.PRIME_HUB_URL.rstrip('/')}{ORION_DAY_ORDER_PATH}",
                                     order.model_dump(mode="json"))
        result: Optional[OrionDayLetterOrderResultV1] = None
        if data is not None:
            try:
                result = OrionDayLetterOrderResultV1.model_validate(data)
            except Exception as exc:  # noqa: BLE001
                err = f"unreadable answer: {str(exc)[:120]}"
        if result is None or result.status == "unavailable":
            detail = err if result is None else (result.detail or "unavailable")
            self.day_letter = self.day_letter.model_copy(update={"open": op.model_copy(update={
                "order_status": "unavailable", "order_detail": (detail or "")[:500]})})
            logger.info("prime_day_letter_order_unanswered day=%s run=%s err=%s", op.letter_date, op.run_id, detail)
            return
        logger.info("prime_day_letter_ordered day=%s run=%s status=%s missed=%d detail=%s", op.letter_date, op.run_id,
                    result.status, len(missed), result.detail or "-")
        if result.status in ("submitted", "exists"):
            # "Told" only once the letter that carried them is written (_close_letter): a failed run tells nobody.
            self.day_letter = self.day_letter.model_copy(update={
                "open": op.model_copy(update={"order_status": result.status, "order_detail": result.detail,
                                              "missed_sent": [m.letter_date for m in missed]})})
            return
        if result.status == "already_written" and dl.own_run(op, result.run_id):
            # An earlier attempt of ours wrote the row after all (a later step failed that run). It is this act's
            # letter: close it written, with that run's threads when its detail is readable.
            run, _err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}/runs/{result.run_id}")
            detail = run.get("orion_day") if isinstance(run, dict) and isinstance(run.get("orion_day"), dict) else {}
            threads = [str(t) for t in (detail.get("threads") or []) if isinstance(t, str)]
            turn = detail.get("turn_correlation_id")
            logger.info("prime_day_letter_own_attempt_wrote_it day=%s run=%s", op.letter_date, result.run_id)
            await self._close_letter(now, produced=True, outcome="written",
                                     note=f"an earlier attempt's run ({result.run_id}) wrote the day's letter",
                                     run_id=result.run_id, turn_correlation_id=str(turn) if turn else None,
                                     threads=threads)
            return
        outcome = {"already_written": "already_written", "empty_day": "empty"}.get(result.status, "not_written")
        note = {"already_written": f"a letter for this day already existed (run {result.run_id})",
                "empty_day": "the day held nothing to write about"}.get(
            result.status, f"Hub refused the order: {result.detail or result.status}")
        await self._close_letter(now, produced=False, outcome=outcome, note=note, run_id=result.run_id)

    async def _settle_letter(self, now: datetime) -> None:
        op = self.day_letter.open
        run, err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}/runs/{op.run_id}")
        if run is None:
            past = op.deadline_at is not None and now >= op.deadline_at + timedelta(seconds=dl.ACT_HORIZON_GRACE_SEC)
            if past:
                await self._close_letter(now, produced=False, outcome="not_written",
                                         note=f"the letter run {op.run_id} could not be read past its deadline ({err})")
            return
        produced, note, detail = dl.run_outcome(run)
        if produced is None:
            # A paused or stuck run must not hold the day open forever (it would block every later letter).
            if op.deadline_at is not None and now >= op.deadline_at + timedelta(seconds=dl.ACT_HORIZON_GRACE_SEC):
                await self._close_letter(now, produced=False, outcome="not_written",
                                         note=f"the letter run {op.run_id} was still {note} past its deadline")
            return
        threads = [str(t) for t in (detail.get("threads") or []) if isinstance(t, str)]
        turn = detail.get("turn_correlation_id")
        outcome = dl.done_outcome(produced, detail)
        max_attempts = int(self._letter_cfg("MAX_ATTEMPTS", float(dl.DEFAULT_MAX_ATTEMPTS)))
        # A cancel is someone's decision: not retried. Failed, or completed with no row: the next attempt.
        retryable = outcome == "not_written" and str(run.get("status") or "") != "cancelled"
        if retryable and dl.can_retry(op, now, max_attempts=max_attempts):
            # Live 11-11: one failed run (E2BIG, fixed in #3248) ended the day. Order the next attempt.
            self.day_letter = self.day_letter.model_copy(update={"open": dl.next_attempt(op, note)})
            nxt = self.day_letter.open
            logger.info("prime_day_letter_retry day=%s attempt=%d/%d run=%s why=%r", op.letter_date, nxt.attempt,
                        max_attempts, nxt.run_id, note)
            await self._order_letter(now)
            return
        await self._close_letter(now, produced=produced, outcome=outcome, note=note,
                                 run_id=op.run_id, turn_correlation_id=str(turn) if turn else None, threads=threads)

    async def _close_letter(self, now: datetime, *, produced: bool, outcome: dl.DoneOutcome, note: str,
                            run_id: Optional[str] = None, turn_correlation_id: Optional[str] = None,
                            threads: Optional[list[str]] = None) -> None:
        """Close the make act (kept open and retried next check if the publish fails), turn the threads into
        concerns, record the day."""
        op = self.day_letter.open
        day = op.letter_date
        if not produced:
            note = dl.attempts_note(op, note, max_attempts=int(self._letter_cfg(
                "MAX_ATTEMPTS", float(dl.DEFAULT_MAX_ATTEMPTS))))
        act = dl.make_act(day, horizon_sec=self._letter_cfg("RUN_DEADLINE_HOURS", 12.0) * 3600.0
                          + dl.ACT_HORIZON_GRACE_SEC)
        act_note = f"{note}; turn {turn_correlation_id}" if turn_correlation_id else note
        if not await self._close(act, dl.DAY_LETTER_COMPONENT, produced=produced, note=act_note[:500]):
            return
        threads = threads or []
        concern_ids: list[str] = []
        no_room = 0
        if produced and threads:
            self.state, concern_ids, no_room = dl.thread_concerns(self.state, day, threads, now)
            # The contest runs at once, so the letter's line says what it really holds (a waiting thread may take a
            # quiet concern's slot on this tick).
            self._run_contest(now)
            mine = {dl.thread_concern_id(day, i) for i in range(len(threads))}
            concern_ids = [c.concern_id for c in self.state.concerns if c.concern_id in mine]
            no_room = sum(1 for w in self.state.waiting if w.concern_id in mine)
        if produced and op.missed_sent:
            self.day_letter = dl.mark_told(self.day_letter, list(op.missed_sent))
        if turn_correlation_id and self._handback_on():
            self.turn_record = link_started_turn(self.turn_record, turn_correlation_id, op.act_id)
        self.day_letter = dl.finish(self.day_letter, dl.PrimeDayLetterDoneV1(
            letter_date=day, outcome=outcome, reason="" if produced else note[:dl.REASON_CAP], closed_at=now,
            act_id=op.act_id, run_id=run_id or op.run_id, turn_correlation_id=turn_correlation_id,
            threads=len(threads), concern_ids=concern_ids, threads_without_room=no_room))
        logger.info("prime_day_letter_closed day=%s act=%s produced=%s outcome=%s run=%s turn=%s threads=%d "
                    "concerns=%s no_room=%d note=%r", day, op.act_id, produced, outcome, run_id or op.run_id,
                    turn_correlation_id or "-", len(threads), ",".join(concern_ids) or "-", no_room, note)
        tail = (f"; {len(threads)} thread(s), {len(concern_ids)} now held as concerns"
                + (f", {no_room} waiting for a slot" if no_room else "")) if produced else ""
        self.state = note_outcome(self.state, f"my letter for {day} (act {op.act_id}): {note}{tail}",
                                  code="letter_written", ref=f"act:{op.act_id}" if op.act_id else None, at=now)


    # --- intentions Prime takes on (choice-as-EFE Step -1) -------------------------------------
    def _intentions_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_INTENTION_TAKE_ON_ENABLED", False))

    def _take_on_check(self, now: datetime) -> Callable[[TakeOnMoveV1, PrimeStateV1], Optional[str]]:
        def check(move: TakeOnMoveV1, state: PrimeStateV1) -> Optional[str]:
            refusal = it.take_on_refusal(move.concern_id, state, self.intentions, now, enabled=True)
            if refusal is not None:
                return refusal
            concern = next(c for c in state.concerns if c.concern_id == move.concern_id)
            return it.parse_not_before(move.not_before, now, it.latest_for(concern, now))[1]
        return check

    async def _take_on(self, move: TakeOnMoveV1, *, thought_id: str, now: datetime, words: Optional[PrimeGateWordsV1] = None) -> bool:
        """False: nothing was taken on."""
        concern: Optional[PrimeConcernV1] = next(
            (c for c in self.state.concerns if c.concern_id == move.concern_id), None)
        if concern is None:  # checked in apply_answer; a gate wait cannot change it
            return False
        return await self._open_taken_on(concern, move.why, thought_id, move.not_before, now, words)

    async def _open_taken_on(self, concern: PrimeConcernV1, why: str, thought_id: str,
                             not_before_raw: Any, now: datetime, words: Optional[PrimeGateWordsV1] = None) -> bool:
        """Open the act and the intention, then order when it is due. False when the act was not recorded."""
        adapter = it.adapter_for(concern.event_ref)
        if adapter.SOURCE == "project_choice" and self.intentions.counts_as_open("project_choice", now):
            logger.info("prime_project_choice_already_open concern=%s", concern.concern_id)
            if not any(op.source == "project_choice" for op in self.intentions.open):
                self._tell(f"I did not take on concern {concern.concern_id}: my last choosing turn was told to stop and that is "
                           "not confirmed yet")
            return False
        not_before, _ = it.parse_not_before(not_before_raw, now, it.latest_for(concern, now))
        # The act must outlive the run it orders: a project step's deadline counts from the order, not the concern.
        horizon = it.order_horizon_for(concern, not_before or now)
        hsec = it.act_horizon_sec(horizon, now)
        act = it.make_act(concern.concern_id, source=adapter.SOURCE, horizon_sec=hsec, event_ref=concern.event_ref)
        if not await self._open(act, it.INTENTION_COMPONENT, at=now):
            self._tell(f"my take-on of concern {concern.concern_id} was not recorded (the act ledger did not take "
                       "it); nothing was ordered")
            logger.info("prime_intention_open_failed concern=%s", concern.concern_id)
            return False
        self.intentions = it.take_on(self.intentions, concern, why=why, thought_id=thought_id, act=act,
                                     horizon_sec=hsec, not_before=not_before, now=now)
        self.state = it.keep_taken_on(self.state, self.intentions, now)
        logger.info("prime_intention_taken concern=%s act=%s source=%s not_before=%s horizon=%s why=%r",
                    concern.concern_id, act.act_id, adapter.SOURCE, not_before.isoformat() if not_before else "-",
                    horizon.isoformat(), why[:160])
        when = f"not before {not_before.strftime('%Y-%m-%d %H:%MZ')}" if not_before else "now"
        self._tell(f'I took on concern {concern.concern_id} (act {act.act_id}), "{cut(concern.text, 200)}"; it runs {when}')
        op = it.find_open(self.intentions, concern.concern_id)
        if self._gate_on():
            await self._gate_taken_on(op, words, now)
        if it.order_due(op, now):
            self._intention_checked_at[op.concern_id] = now
            await self._order_intention(op, now)
        if adapter.SOURCE == "project_choice":
            await self._note_choice_opened(now)
        return True

    async def _let_go_dropped(self, answer: Any, now: datetime) -> None:
        """A concern Prime dropped while it was taken on: let go. Its act closes 0 with Prime's why, the run is
        cancelled and its reply is never delivered. Not when the carry turn already answered it (the hand-back
        settled the concern, or the run completed): dropping a settled concern is tidying up, so the reply is still
        delivered and graded (review M2)."""
        held = {c.concern_id for c in self.state.concerns}
        for drop in answer.concerns.drop:
            op = it.find_open(self.intentions, drop.concern_id)
            if op is None or drop.concern_id in held or op.pending_close is not None:
                continue
            settled = any(r.concern_id == op.concern_id and r.end == "settled" for r in self.state.concern_record)
            if settled or op.run_status == "completed":
                self.intentions = it.update_open(self.intentions, op.model_copy(update={"detached": True}))
                logger.info("prime_intention_detached concern=%s (dropped after its turn answered it)", op.concern_id)
                continue
            await self._close_intention(op, now, outcome="let_go", produced=False,
                                        note=f"{INTENTION_OUTCOME_LET_GO_PREFIX} {drop.why[:200] or 'no reason given'}")

    async def _ask_owed_cancels(self, now: datetime) -> None:
        """Also runs while presence is OFF: it only stops what Prime already ended."""
        for done in it.owed_cancels(self.intentions):
            last = self._intention_checked_at.get(done.concern_id)
            if last is not None and (now - last).total_seconds() < it.CHECK_INTERVAL_SEC:
                continue
            self._intention_checked_at[done.concern_id] = now
            try:
                await self._cancel_again(done, now)
            except Exception:  # noqa: BLE001
                logger.warning("prime_intention_cancel_retry_failed concern=%s", done.concern_id, exc_info=True)

    async def _intention_upkeep(self, now: datetime) -> None:
        """One step per open intention at most every CHECK_INTERVAL_SEC. Never raises into the tick."""
        for op in list(self.intentions.open):
            last = self._intention_checked_at.get(op.concern_id)
            if last is not None and (now - last).total_seconds() < it.CHECK_INTERVAL_SEC:
                continue
            self._intention_checked_at[op.concern_id] = now
            try:
                await self._intention_step(op, now)
            except Exception:  # noqa: BLE001
                logger.warning("prime_intention_step_failed concern=%s", op.concern_id, exc_info=True)
        await self._ask_owed_cancels(now)
        live = {o.concern_id for o in self.intentions.open} | {d.concern_id for d in it.owed_cancels(self.intentions)}
        for cid in [k for k in self._intention_checked_at if k not in live]:
            del self._intention_checked_at[cid]

    async def _intention_step(self, op: it.PrimeIntentionOpenV1, now: datetime) -> None:
        if op.pending_close is not None:
            # The end is decided; only its act publish failed. Retry that alone (review M1).
            pc_ = op.pending_close
            await self._close_intention(op, now, outcome=pc_["outcome"], produced=bool(pc_["produced"]),
                                        note=str(pc_["note"]), pinged=pc_.get("pinged"), found=pc_.get("found"))
            return
        if op.order_status not in ("submitted", "exists"):
            if it.past_horizon(op, now):
                await self._close_intention(op, now, outcome="expired", produced=False,
                                            note=f"never ordered before the horizon ({op.order_detail or 'no answer'})")
            elif it.order_due(op, now):
                await self._order_intention(op, now)
            return
        if op.run_status == "completed":
            await self._deliver_intention(op, now)
            return
        run, err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}/runs/{op.run_id}")
        if run is None:
            op = op.model_copy(update={"unread_reads": op.unread_reads + 1})
            self.intentions = it.update_open(self.intentions, op)
            if op.unread_reads >= it.MAX_UNREAD_READS:
                await self._close_intention(op, now, outcome="not_carried", produced=False,
                                            note=f"the carry run could not be read {op.unread_reads} times in a row "
                                                 f"({err})")
                return
        elif op.unread_reads:
            op = op.model_copy(update={"unread_reads": 0})
            self.intentions = it.update_open(self.intentions, op)
        status, note = it.run_terminal(run)
        if status is None:
            if it.past_horizon(op, now):
                await self._close_intention(op, now, outcome="expired", produced=False,
                                            note=f"the carry run was still {err or note} past the horizon")
            elif run is not None:
                self.intentions = it.update_open(self.intentions, op.model_copy(update={"run_status": note}))
            return
        if status != "completed":
            asked, never = await self._letter_never_ran(op)
            if not asked and not it.past_horizon(op, now):
                return  # Hub could not say whether it ever ran: asked again next check
            if op.source in letter_chore.SOURCES:
                note = f"the carry run ended {status}"  # its error text is not checked for private names
            op = op.model_copy(update={"run_status": status})
            await self._close_intention(op, now, outcome="not_carried", produced=False, note=never or note, letter_told=asked)
            return
        op = op.model_copy(update={"run_status": "completed"})
        self.intentions = it.update_open(self.intentions, op)
        await self._deliver_intention(op, now)

    async def _chore_offer(self, now: datetime) -> None:
        """At most one open issue a Denver day. A failed read seats nothing. Never raises into the tick."""
        try:
            await self._chore_offer_step(now)
        except Exception:  # noqa: BLE001
            logger.warning("prime_chore_offer_failed", exc_info=True)

    async def _chore_offer_step(self, now: datetime) -> None:
        if self._chore_lived_pending:
            await self._flush_chore_lived(now)
        last = self._chore_offer_checked_at
        if last is not None and (now - last).total_seconds() < chore_turn.CHECK_SEC:
            return
        self._chore_offer_checked_at = now
        data, _err = await self._read(
            f"{self.s.PRIME_HUB_URL.rstrip('/')}/api/chores", get_json=self.get_json_chore)
        if not isinstance(data, dict) or "prime_order" not in data:
            return
        if data.get("order_error"):  # no offer and no retry on an unread day; the next check asks again
            logger.info("prime_chore_order_unread err=%s", str(data["order_error"])[:200])
        today = chore_turn.denver_day(now)
        retry = chore_turn.lived_retry_issue(data, self.state, today)
        if retry is not None:
            await self._remember_chore_lived("offered", retry, today)
        if chore_turn.chore_is_open(self.state, self.intentions, now):
            return
        issue = chore_turn.decide(data, today=today, chore_open=False)
        if issue is None:
            return
        known = slots.known_ids(self.state)
        concern = chore_turn.concern_for(issue, chore_turn.card_title(data, issue), today, known, now)
        read_chore_now(
            str(getattr(self.s, "PRIME_DURABLE_RUNS_URL", "") or ""),
            issue=issue, citing_ref=f"prime_concern:{concern.concern_id}")
        self.state, seated = slots.seat_or_wait(self.state, concern, now)
        # Offered means placed with Prime, in a slot or on the waiting list. seated=False: Prime sees it waiting and
        # cannot take it on or refuse it until the contest (_run_contest, later this tick) gives it a slot.
        logger.info("prime_chore_offered issue=%s concern=%s seated=%s", issue, concern.concern_id, seated)
        await self._remember_chore_lived("offered", issue, today)

    async def _remember_chore_lived(self, verb: str, issue: int, day: str) -> None:
        ok = await self._post_chore_lived(verb, issue, day)
        self._chore_lived_pending = chore_turn.queue_lived(
            self._chore_lived_pending, verb, issue, day, stored=ok)

    async def _flush_chore_lived(self, now: datetime) -> None:
        today = chore_turn.denver_day(now)
        kept: list[tuple[str, int, str]] = []
        for verb, issue, day in chore_turn.lived_still_due(self._chore_lived_pending, today):
            if not await self._post_chore_lived(verb, issue, day):
                kept.append((verb, int(issue), day))
        self._chore_lived_pending = kept

    async def _post_chore_lived(self, verb: str, issue: int, day: str) -> bool:
        body: dict[str, Any] = {"verb": verb, "issue": int(issue), "day": day}
        # Read when the row is sent, so a retried offer says what is true then.
        placed = chore_turn.placed_concern(self.state, issue) if verb == "offered" else None
        if placed is not None:
            body["concern_id"], body["seated"] = placed
        data, err = await self._post(
            f"{self.s.PRIME_HUB_URL.rstrip('/')}/api/chores/lived", body)
        if data is None or data.get("stored") is not True:
            logger.info("prime_chore_lived_unstored verb=%s issue=%s err=%s", verb, issue, err or data)
            return False
        return True

    # --- one fix from a written daily letter (orion/chores/letter_chore.py), and its live check (letter_verify.py) ---
    async def _letter_chore_offer(self, now: datetime) -> None:
        """At most one offer per written letter, and one per attempt of a check. A read that failed seats nothing. Never
        raises into the tick."""
        try:
            await self._letter_chore_offer_step(now)
        except Exception:  # noqa: BLE001
            logger.warning("prime_letter_chore_offer_failed", exc_info=True)

    async def _letter_chore_offer_step(self, now: datetime) -> None:
        for verb, key in list(self._letter_lived_pending):
            await self._remember_letter_lived(verb, key, now)
        last = self._letter_offer_checked_at
        if last is not None and (now - last).total_seconds() < letter_chore.CHECK_SEC:
            return
        self._letter_offer_checked_at = now
        status, _err = await self._read(f"{self.s.PRIME_HUB_URL.rstrip('/')}/api/chores/letter/status")
        unstored = letter_chore.unstored_offer(status, self.state)
        if unstored is not None:
            await self._remember_letter_lived("offered", unstored, now)
        check = status.get("verify") if isinstance(status, dict) else None
        if isinstance(check, str) and letter_chore.placed_ref(self.state, check) is not None:
            await self._remember_letter_lived("offered", check, now)  # held here, and Hub still offers it: it missed the offer
        # known_ids: a letter Prime answered is not offered again, even when Hub missed the answer.
        is_open, known = letter_chore.letter_is_open(self.state, self.intentions, now), slots.known_ids(self.state)
        # The check first: a fix may be offered for two days, so it can wait for the one place the two share.
        key = letter_verify.decide(status, letter_open=is_open, known_ids=known)
        if key is not None:
            concern = letter_verify.concern_for(key, now)
        else:
            key = letter_chore.decide(status, letter_open=is_open, known_ids=known)
            if key is None:
                return
            concern = letter_chore.concern_for(key, now)
        self.state, seated = slots.seat_or_wait(self.state, concern, now)
        logger.info("prime_letter_chore_offered ref=%s concern=%s seated=%s", concern.event_ref, concern.concern_id, seated)
        await self._remember_letter_lived("offered", key, now)

    async def _remember_letter_lived(self, verb: str, key: str, now: datetime) -> None:
        """Tell Hub, and keep what it did not store. A no must not push out an offer that is still waiting."""
        body, is_check = letter_lived_body(verb, key), letter_verify.parse_ref(key) is not None
        ref = key if is_check else letter_chore.event_ref(key)
        placed = letter_chore.placed_ref(self.state, ref) if verb == "offered" else None
        if placed is not None:
            body["concern_id"], body["seated"] = placed
        data, err = await self._post(f"{self.s.PRIME_HUB_URL.rstrip('/')}/api/chores/letter/lived", body)
        # "ran": Hub wrote how the letter ended, or already knew.
        stored = data is not None and (data.get("stored") is True or data.get("ran") is True)
        if not stored:
            logger.info("prime_letter_chore_lived_unstored verb=%s ref=%s err=%s", verb, ref, err or data)
        self._letter_lived_pending = [p for p in self._letter_lived_pending if p != (verb, key)]
        since = self._letter_lived_since.pop((verb, key), now)
        if not stored and (letter_verify.worth_sending(since, now) if is_check
                           else letter_chore.worth_storing(verb, key, now)):
            self._letter_lived_pending.append((verb, key))
            self._letter_lived_since[(verb, key)] = since

    async def _letter_never_ran(self, op: it.PrimeIntentionOpenV1, *, let_go: bool = False) -> tuple[bool, Optional[str]]:
        """(Hub answered, the note when the run never got a GPU). Never a refusal: Prime said yes and got no turn.
        Any other source is (True, None)."""
        key = letter_key(op.event_ref)
        if key is None:
            return True, None
        data, err = await self._post(f"{self.s.PRIME_HUB_URL.rstrip('/')}/api/chores/letter/lived",
                                     letter_lived_body(LETTER_LET_GO if let_go else "never_ran", key))
        if data is None:
            logger.info("prime_letter_chore_never_ran_unanswered ref=%s err=%s", op.event_ref, err)
            return False, None
        return True, (f"never ran: {data.get('reason') or 'queued at the pool'}" if data.get("stored") is True else None)

    async def _end_letter(self, op: it.PrimeIntentionOpenV1, outcome: str, note: str) -> tuple[str, Optional[str]]:
        """Every close of a letter fix, or of its check, that delivered nothing passes here. The run is cancelled first, so
        it cannot open a pull request nobody waits for. Then Hub writes how the letter ended; asked again later when it is away.
        (The note, how the run ended: ``_cancel_run``.)"""
        ended = await self._cancel_run(op.concern_id, op.run_id)
        asked, never = await self._letter_never_ran(op, let_go=outcome == "let_go")
        key = letter_key(op.event_ref)
        if not asked and key is not None:
            self._letter_lived_pending.append((LETTER_LET_GO if outcome == "let_go" else "never_ran", key))
        return (f"{never}; {note}" if never and outcome != "let_go" else note), ended

    async def _close_letter_chore_delivery(self, op: it.PrimeIntentionOpenV1, now: datetime,
                                           result: Optional[IntentionDeliverResultV1], err: Optional[str]) -> None:
        """A fix: a pull request, or nothing to fix after the whole letter, is produced 1. Blocked and unclear are 0.
        A check: "it works" with evidence, or "still broken", is produced 1. ``published`` means its reply is on the way to
        the chat, and Hub gives the verdict once the chat has it."""
        rules, what = ((letter_verify, "letter check") if op.source == letter_verify.SOURCE else (letter_chore, "letter fix"))
        if result is None or result.status in ("unavailable", "not_ready", "published"):
            detail = (err if result is None else (result.detail or result.status)) or "unavailable"
            if it.past_horizon(op, now):
                await self._close_intention(op, now, outcome="not_carried", produced=False,
                                            note=f"the {what} was not delivered before the horizon: {detail}")
                return
            if result is not None and result.status == "published":
                detail = "Juniper was told" if result.pinged else f"Juniper was not pinged ({result.ping_reason or 'no ping'})"
            elif op.deliver_status == "published":
                return  # the first answer says whether Juniper was pinged, and a later one does not
            self.intentions = it.update_open(self.intentions, op.model_copy(update={
                "deliver_status": "unavailable" if result is None else result.status, "deliver_detail": detail[:500]}))
            return
        if result.status == "already_delivered" and result.stored:
            closed = rules.close_from_detail(result.detail)
            await self._close_intention(op, now, outcome=closed["outcome"], produced=closed["produced"],
                                        note=(result.detail or "unclear: no verdict")[:300],
                                        pinged=op.deliver_status == "published" and op.deliver_detail == "Juniper was told",
                                        letter_told=True)
            return
        await self._close_intention(op, now, outcome="not_carried", produced=False,
                                    note=f"the {what} was not delivered: {result.status} ({result.detail or 'no detail'})")

    def _concern_words(self, op: it.PrimeIntentionOpenV1) -> Optional[str]:
        """The concern's text, for the general take-on only. Read from Prime's state, not saved on the intention: the saved
        record holds no more words than it must. A concern Prime let go after its turn answered it is in the record of ended
        concerns, words and all, so an order whose answer was lost can still be sent again."""
        return self._held_words(op.concern_id) if op.source == own_choice.SOURCE else None

    def _held_words(self, concern_id: str) -> Optional[str]:
        """What a concern says, held or ended."""
        return next((c.text for c in (*self.state.concerns, *reversed(self.state.concern_record))
                     if c.concern_id == concern_id), None)

    @staticmethod
    def _latest_deadline(op: it.PrimeIntentionOpenV1) -> Optional[datetime]:
        """The latest deadline a run may get from an order sent only now. A general take-on and an attention win count their
        day from the order, so an order answered hours late would outlive the act. None: the source keeps its own rule."""
        if op.source in letter_chore.SOURCES:
            return op.horizon_at
        if op.source not in (own_choice.SOURCE, attention_win.SOURCE):
            return None
        # A pause moves horizon_at, never the act's own end.
        act_end = op.taken_at + timedelta(seconds=op.act_horizon_sec - it.ACT_GRACE_SEC)
        return min(op.horizon_at, act_end)

    def _run_ends_by(self, op: it.PrimeIntentionOpenV1, now: datetime) -> datetime:
        """The latest deadline the run of this take-on can have."""
        latest = self._latest_deadline(op)
        if latest is not None:
            return latest
        # The other sources send no limit. Hub counts some of their deadlines from the order, and an unanswered one may
        # have started its run at any time until now.
        adapter = it.adapter_for(op.event_ref)
        count = getattr(adapter, "order_horizon", None) or getattr(adapter, "ordered_horizon", None)
        if count is None or op.order_status in ("submitted", "exists"):
            return op.horizon_at
        return max(op.horizon_at, count(now))

    async def _order_intention(self, op: it.PrimeIntentionOpenV1, now: datetime) -> None:
        waits_for = it.general_wait(self.intentions, op, now)
        if waits_for is not None and not self._gate_on():
            # Nothing to tell Hub: the order goes once this one may start.
            self.intentions = it.update_open(self.intentions, op.model_copy(update={
                "order_status": "unavailable", "order_detail": f"{it.WAITING_PREFIX}{waits_for}"[:500]}))
            return
        order = IntentionOrderV1(concern_id=op.concern_id, event_ref=op.event_ref, run_id=op.run_id,
                                 correlation_id=op.correlation_id, prime_act_id=op.act_id, why=op.why or "taken on",
                                 timeout_sec=it.turn_timeout_sec(
                                     op.event_ref, float(getattr(self.s, "PRIME_INTENTION_TURN_TIMEOUT_SEC",
                                                                 INTENTION_TURN_TIMEOUT_SEC))),
                                 horizon_at=self._latest_deadline(op),
                                 start_by=self.clock() + timedelta(seconds=ORDER_START_SEC),
                                 concern_text=self._concern_words(op),
                                 for_need="connection" if want_id_of(op.event_ref) and op.event_ref in self.state.needs.silence_offers else None,
                                 gate=self._notice(op, waits_for) if self._gate_on() else None)
        data, err = await self._post(f"{self.s.PRIME_HUB_URL.rstrip('/')}{INTENTION_ORDER_PATH}",
                                     order.model_dump(mode="json", exclude_none=True))
        result: Optional[IntentionOrderResultV1] = None
        if data is not None:
            try:
                result = IntentionOrderResultV1.model_validate(data)
            except Exception as exc:  # noqa: BLE001
                err = f"unreadable answer: {str(exc)[:120]}"
        if result is not None and self._gate_on():
            await self._gate_ordered(op, result, now)
        if result is None or result.status == "unavailable":
            detail = (err if result is None else (result.detail or "unavailable")) or "unavailable"
            if waits_for is not None and not detail.startswith(it.WAITING_PREFIX):
                # This order said that it only waits, so no run can have started for it, whatever happened to the answer.
                detail = f"{it.WAITING_PREFIX}{waits_for} ({detail})"
            self.intentions = it.update_open(self.intentions, op.model_copy(update={
                "order_status": "unavailable", "order_detail": detail[:500]}))
            logger.info("prime_intention_order_unanswered concern=%s run=%s err=%s", op.concern_id, op.run_id, detail)
            if detail == "cortex_durable_admission_disabled":
                # Not a refusal: a setting on orion-cortex-orch stops every such run until someone turns it on.
                logger.warning("prime_intention_cortex_admission_disabled concern=%s run=%s", op.concern_id, op.run_id)
            return
        logger.info("prime_intention_ordered concern=%s run=%s status=%s detail=%s", op.concern_id, op.run_id,
                    result.status, result.detail or "-")
        if result.status == "refused":
            # An earlier unanswered order may still have started a run (an older Hub refuses before it looks).
            op = op.model_copy(update={"order_status": op.order_status or "refused"})
            await self._close_intention(op, now, outcome="not_carried", produced=False,
                                        note=f"Hub refused the order: {result.detail or 'refused'}")
            return
        self.intentions = it.update_open(self.intentions, op.model_copy(update={
            "order_status": result.status, "order_detail": result.detail, "ordered_at": now,
            "horizon_at": result.horizon_at or op.horizon_at, "route": result.route,
            "route_target": result.route_target}))

    async def _deliver_intention(self, op: it.PrimeIntentionOpenV1, now: datetime) -> None:
        req = IntentionDeliverV1(concern_id=op.concern_id, run_id=op.run_id, correlation_id=op.correlation_id,
                                 route=op.route or "chat_thread", route_target=op.route_target)
        data, err = await self._post(f"{self.s.PRIME_HUB_URL.rstrip('/')}{INTENTION_DELIVER_PATH}?reads={INTENTION_READS_FOUND}",
                                     req.model_dump(mode="json"))
        result: Optional[IntentionDeliverResultV1] = None
        if data is not None:
            try:
                result = IntentionDeliverResultV1.model_validate(data)
            except Exception as exc:  # noqa: BLE001
                err = f"unreadable answer: {str(exc)[:120]}"
        if op.source == "project_step" and (op.route or "") == "notes_only":
            await self._close_project_step_delivery(op, now, result, err)
            return
        if op.source in letter_chore.SOURCES:
            await self._close_letter_chore_delivery(op, now, result, err)
            return
        if op.source == "chore" or (op.route or "") == "chore_pr":
            await self._close_chore_delivery(op, now, result, err)
            return
        if op.source == "project_choice" and (op.route or "") == "notes_only":
            await self._close_project_choice_delivery(op, now, result, err)
            return
        if result is None or result.status in ("unavailable", "not_ready", "published"):
            # "published": the reply is on the bus; only the chat_history_log row closes the act 1 (review M3).
            # Keep the first answer's ping facts: a later "already_delivered" does not repeat them.
            detail = (err if result is None else (result.detail or result.status)) or "unavailable"
            if it.past_horizon(op, now):
                why = ("its chat history row never appeared" if op.deliver_status == "published"
                       else f"it could not be delivered ({detail})")
                await self._close_intention(op, now, outcome="not_carried", produced=False,
                                            note=f"the reply was not stored before the horizon: {why}")
                return
            update: dict[str, Any] = {"deliver_status": "unavailable" if result is None else result.status,
                                      "deliver_detail": detail[:500]}
            if result is not None and result.status == "published":
                ping = ("Juniper was told" if result.pinged
                        else f"Juniper was not pinged ({result.ping_reason or 'no ping'})")
                update["deliver_detail"] = f"{result.reply_chars} chars; {ping}"[:500]
            self.intentions = it.update_open(self.intentions, op.model_copy(update=update))
            return
        stored = result.status == "already_delivered" and result.stored
        told = op.deliver_detail if op.deliver_status == "published" else "delivered earlier"
        where = (f"stored for my next daily letter ({result.detail or 'no detail'})" if op.route == "next_letter"
                 else f"in the chat thread {op.route_target} ({told})")
        note = (f"carried: the reply is {where}"
                if stored else f"the reply was not stored: {result.status} ({result.detail or 'no detail'})")
        pinged = bool(op.deliver_detail and "Juniper was told" in op.deliver_detail) if stored else None
        await self._close_intention(op, now, outcome="carried" if stored else "not_carried", produced=stored,
                                    note=note, pinged=pinged, found=result.found if stored else None)

    async def _close_chore_delivery(self, op: it.PrimeIntentionOpenV1, now: datetime,
                                    result: Optional[IntentionDeliverResultV1], err: Optional[str]) -> None:
        """A pull request is produced 1. A blocked email is produced 0 and pinged. Unclear is carried and not produced."""
        if result is None or result.status in ("unavailable", "not_ready"):
            detail = (err if result is None else (result.detail or result.status)) or "unavailable"
            if it.past_horizon(op, now):
                await self._close_intention(op, now, outcome="not_carried", produced=False,
                                            note=f"the chore was not delivered before the horizon: {detail}")
                return
            self.intentions = it.update_open(self.intentions, op.model_copy(update={
                "deliver_status": "unavailable" if result is None else result.status,
                "deliver_detail": detail[:500]}))
            return
        if result.status == "already_delivered" and result.stored:
            closed = chore_turn.close_from_detail(result.detail)
            await self._close_intention(
                op, now, outcome=closed["outcome"], produced=bool(closed["produced"]),
                note=(result.detail or "chore delivered")[:300], pinged=closed.get("pinged"))
            return
        await self._close_intention(
            op, now, outcome="not_carried", produced=False,
            note=f"the chore was not delivered: {result.status} ({result.detail or 'no detail'})")

    async def _close_project_step_delivery(self, op: it.PrimeIntentionOpenV1, now: datetime,
                                          result: Optional[IntentionDeliverResultV1], err: Optional[str]) -> None:
        """A project step closes from its step row, not from a chat ping. ``step_produced`` is the act's produced."""
        if result is None or result.status in ("unavailable", "not_ready"):
            detail = (err if result is None else (result.detail or result.status)) or "unavailable"
            if it.past_horizon(op, now):
                await self._close_intention(op, now, outcome="not_carried", produced=False,
                                            note=f"the project step was not closed before the horizon: {detail}")
                return
            self.intentions = it.update_open(self.intentions, op.model_copy(update={
                "deliver_status": "unavailable" if result is None else result.status,
                "deliver_detail": detail[:500]}))
            return
        if result.status == "already_delivered" and result.stored:
            produced = bool(result.step_produced)
            note = result.detail or ("project step closed with a commit" if produced
                                     else "project step closed with no lasting trace")
            await self._close_intention(op, now, outcome="carried", produced=produced, note=note, pinged=False, found=result.found)
            return
        await self._close_intention(
            op, now, outcome="not_carried", produced=False,
            note=f"the project step was not closed: {result.status} ({result.detail or 'no detail'})")

    async def _close_project_choice_delivery(self, op: it.PrimeIntentionOpenV1, now: datetime,
                                             result: Optional[IntentionDeliverResultV1], err: Optional[str]) -> None:
        """A choosing turn closes from its choice row. Choosing nothing is carried and changed nothing."""
        if result is None or result.status in ("unavailable", "not_ready"):
            detail = (err if result is None else (result.detail or result.status)) or "unavailable"
            if it.past_horizon(op, now):
                note = f"the choosing turn was not closed before the horizon: {detail}"
                if "changed=" not in note:
                    note = f"{note}; {project_choice.changed_mark(False)}"
                await self._close_intention(op, now, outcome="not_carried", produced=False, note=note)
                return
            self.intentions = it.update_open(self.intentions, op.model_copy(update={
                "deliver_status": "unavailable" if result is None else result.status,
                "deliver_detail": detail[:500]}))
            return
        note = result.detail or project_choice.changed_mark(False)
        if "changed=" not in note:
            note = f"{note}; {project_choice.changed_mark(False)}"
        carried = result.status == "already_delivered" and result.stored
        await self._close_intention(
            op, now, outcome="carried" if carried else "not_carried",
            produced=carried and project_choice.note_says_changed(note), note=note, pinged=False, found=result.found if carried else None)

    async def _note_choice_opened(self, now: datetime) -> None:
        """A choosing turn was ordered, by Prime or by the backstop. A second one waits."""
        try:
            raw = await self.bus.redis.get(project_choice.CHOICE_KEY)
            if isinstance(raw, bytes):
                raw = raw.decode()
            clock = (project_choice.ChoiceClockV1.model_validate_json(raw)
                     if raw else project_choice.ChoiceClockV1())
            clock = project_choice.note_turn_opened(clock, now)
            await self.bus.redis.set(project_choice.CHOICE_KEY, clock.model_dump_json())
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_project_choice_clock_unwritten err=%s", type(exc).__name__)

    async def _note_choice_closed(self, op: it.PrimeIntentionOpenV1, now: datetime, note: str) -> None:
        try:
            rows = await asyncio.to_thread(self.read_active_projects)
            active_n: Optional[int] = sum(1 for r in (rows or []) if str(r.get("status") or "") == "active")
        except Exception:  # noqa: BLE001
            active_n = None
        try:
            raw = await self.bus.redis.get(project_choice.CHOICE_KEY)
            if isinstance(raw, bytes):
                raw = raw.decode()
            clock = (project_choice.ChoiceClockV1.model_validate_json(raw)
                     if raw else project_choice.ChoiceClockV1())
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_project_choice_clock_unread err=%s", type(exc).__name__)
            clock = project_choice.ChoiceClockV1()
        if active_n is None:
            active_n = clock.active_at_nothing if clock.active_at_nothing is not None else 0
        clock = project_choice.close_from_note(
            clock, note=note, thought_id=op.thought_id, active_n=active_n, at=now)
        try:
            await self.bus.redis.set(project_choice.CHOICE_KEY, clock.model_dump_json())
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_project_choice_clock_unwritten err=%s", type(exc).__name__)

    async def _cancel_run(self, concern_id: str, run_id: str) -> Optional[str]:
        """Stop a run whose reply nobody will deliver (review m4): it would hold agent share, beside the next take-on's run.
        How it ended ("cancelled", "completed", ...), "no run" when orion-durable-runs knows none, or None: not known, ask
        again. orion-durable-runs leaves a run that already ended as it is and answers with its status."""
        data, err = await self._post(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}/runs/{run_id}/cancel", {})
        status = str((data or {}).get("status") or "")
        if status in it.TERMINAL:
            logger.info("prime_intention_run_cancel concern=%s run=%s status=%s", concern_id, run_id, status)
            return status
        if err is not None and "HTTP Error 404" in err:
            logger.info("prime_intention_run_cancel concern=%s run=%s status=no_run", concern_id, run_id)
            return "no run"
        logger.warning("prime_intention_run_cancel_failed concern=%s run=%s err=%s", concern_id, run_id,
                       err or f"status {status or 'missing'}")
        return None

    async def _cancel_again(self, done: it.PrimeIntentionDoneV1, now: datetime) -> None:
        """The cancel a closed take-on still owes. Its act is closed and stays as it closed, whatever the run did: a reply that
        was finished first is not delivered. Prime let it go, or its act already says 0."""
        run_id = intention_run_id(done.concern_id)
        if now >= done.cancel_until:
            logger.warning("prime_intention_run_cancel_given_up concern=%s run=%s (past the run's latest deadline)",
                           done.concern_id, run_id)
        else:
            ended = await self._cancel_run(done.concern_id, run_id)
            if ended is None or (ended == "no run" and not it.no_run_is_final(done, now)):
                return
            if ended == "completed":
                done = it.with_unused_reply(done)
        self.intentions = it.update_done(self.intentions, done.model_copy(update={"cancel_until": None}))

    async def _close_intention(self, op: it.PrimeIntentionOpenV1, now: datetime, *, outcome: it.IntentionOutcome,
                               produced: bool, note: str, pinged: Optional[bool] = None, letter_told: bool = False,
                               found: Optional[str] = None) -> None:
        """Close the make act (kept open and retried next check if the publish fails), then record the end.
        ``letter_told``: Hub already knows how this letter fix ended. ``found``: what the run found, in Orion's words: on the
        act's note, so Orion's event history has it, and in the line Prime sees."""
        if self._gate_on() and not produced and op.pending_close is None and op.run_status not in it.TERMINAL:
            await self._gate_ended(op, outcome, note.removeprefix(INTENTION_OUTCOME_LET_GO_PREFIX).strip(), now)
        is_letter = op.source in letter_chore.SOURCES
        ended, asked = None, False
        if is_letter and not letter_told and op.pending_close is None:
            note, ended = await self._end_letter(op, outcome, note)
            asked = True
        act = it.make_act(op.concern_id, source=op.source, horizon_sec=op.act_horizon_sec, event_ref=op.event_ref)
        if not await self._close(act, it.INTENTION_COMPONENT, produced=produced, note=with_found(note[:500], found, ACT_NOTE_WITH_FOUND)):
            # Only the close is retried next check, never the lifecycle (review M1).
            self.intentions = it.update_open(self.intentions, op.model_copy(update={"pending_close": {
                "outcome": outcome, "produced": produced, "note": note[:500], "pinged": pinged, "found": found}}))
            logger.info("prime_intention_close_failed concern=%s (tried again next check)", op.concern_id)
            return
        may_live = it.run_may_live(op, now)
        if may_live and not asked:
            ended = await self._cancel_run(op.concern_id, op.run_id)
        # "no run" is not the end yet: an order may still be on its way through Hub (it.CANCEL_404_FINAL_SEC).
        self.intentions = it.finish(self.intentions, op, outcome=outcome, note=note, now=now, pinged=pinged,
                                    concern_text=self._concern_words(op),
                                    cancel_until=self._run_ends_by(op, now) if may_live and ended not in it.TERMINAL else None)
        if may_live and ended == "completed":
            self.intentions = it.update_done(self.intentions, it.with_unused_reply(self.intentions.done[-1]))
        if produced:
            # The hand-back normally settled it when the carry turn completed; pub/sub is not durable.
            self.state, _line = settle_concern(self.state, op.concern_id, arm="treated", produced=True, now=now,
                                               note=f"carried by run {op.run_id}")
        logger.info("prime_intention_closed concern=%s act=%s outcome=%s produced=%s note=%r", op.concern_id,
                    op.act_id, outcome, produced, note)
        words = self._held_words(op.concern_id)
        about = f', "{cut(words, 200)}"' if words else ""
        self.state = note_outcome(self.state, f"what I took on{about} (concern {op.concern_id}, act {op.act_id}): {with_found(note, found, 900)}",
                                  code="taken_on_moved", ref=f"prime_concern:{op.concern_id}", at=now, detail=outcome)
        if op.source == "project_choice":
            await self._note_choice_closed(op, now, note)

    # --- organ replies (curiosity replica patch 4) --------------------------------------------
    def _organ_replies_on(self) -> bool:
        """The replica answers Prime in this process (its own two switches)."""
        return bool(getattr(self.s, "CURIOSITY_REPLICA_ENABLED", False)) and bool(
            getattr(self.s, "CURIOSITY_REPLICA_ANSWERS_ENABLED", False))

    async def _read_organ_replies(self) -> tuple[Optional[CuriosityReplicaRepliesViewV1], Optional[str]]:
        """The replica's published replies view; (None, None) when none was ever published."""
        try:
            raw = await self.bus.redis.get(REPLIES_KEY)
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {str(exc)[:120]}"
        if not raw:
            return None, None
        try:
            return CuriosityReplicaRepliesViewV1.model_validate_json(raw), None
        except Exception as exc:  # noqa: BLE001
            return None, f"the replies view is unreadable ({str(exc)[:120]})"

    async def _ask(self, inputs: FrameInputs, now: datetime) -> ModelReply:
        """Build the frame and call the model (one immediate retry on an upstream 5xx: _ask_model)."""
        if self._hunger_on():
            # Before the now read: a need's experience is pinned into the now, so citing it is valid.
            self._shown_needs = hg.shown_needs(self._needs, self._thought_need)
            inputs.needs = hg.frame_lines(self._needs, self._thought_need,
                                          unread=self._hunger_error if self._hunger_inputs is None else None,
                                          learning_unread=(self._learning_error if self._learning_on()
                                                           and self._learning is None else None))
        from orion.act_consequence import readers_live
        self._act_track_ids = None
        if readers_live():
            # Before the now read: the track-record ids pin into the now, so citing them is valid.
            line, ids = await self._read_act_track_record(now)
            inputs.act_track_record = line
            inputs.act_track_ids = ids
            self._act_track_ids = ids
        # The move check depends on the cheap pending-focus read (#3366). Curiosity's runs arrive through the now
        # (integration patch 3): the frame no longer reads Hub's curiosity dashboard. Both reads run at once.
        (focus_pending, focus_unread), orion_now, inputs.told_juniper, inputs.run_now, _, _ = await asyncio.gather(
            self._read_pending_focus(inputs), self._read_now(), self._read_told(), self._read_run_now(), self._read_pursuits(inputs, now),
            self._read_wants_menu(inputs, now))
        inputs.orion_now, inputs.now = orion_now, now
        inputs.stretch_on = self._stretch_on()
        if inputs.stretch_on:
            inputs.stretch, inputs.stretch_error = await self._read_stretch()
        # Once per thought, never per tick: the report takes ~1.5 s to build.
        inputs.energy, inputs.energy_error = await self._read(
            f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}/physiology/report")
        inputs.organ_replies_on = self._organ_replies_on()
        if inputs.organ_replies_on:
            inputs.organ_replies, inputs.organ_replies_error = await self._read_organ_replies()
        receptors, receptors_err = self._receptors()
        inputs.receptors, inputs.receptors_error = receptors, receptors_err
        if receptors is not None or receptors_err:
            for reg in self.state.open_regulations:
                rec = await self._read_regulation(reg.family, reg.signal_id)
                inputs.regulation_effects[reg.signal_id] = (
                    None if rec is None or rec[0] is None or rec[0].signal_id != reg.signal_id else rec[1])
        if self._intentions_on():
            inputs.take_on = True
            inputs.intentions = it.frame_lines(self.intentions, now)
            inputs.no_take_on = it.no_take_on_ids(self.intentions, self.state.concerns, now)
        if self._personality_line_on():
            inputs.tending, inputs.tending_error = await self._read_tending(now)
        self._line_facts = al.no_winner("the line is off")  # every thought: never the last thought's winner
        if self._attention_schema_on():
            inputs.attention_schema = await self._read_attention_schema(now)
        inputs.evidence_clock = self._evidence_clock_on()
        if self._decide_on():
            inputs.decide = self._decide_frame(now, inputs.no_take_on)
        if self._contest_on():
            inputs.standings = slots.standing_lines(self.state, now, taken_on=self._taken_on())
            inputs.waiting = slots.waiting_lines(self.state, now)
        processes_shown = await self._read_processes(inputs, now) if self._agenda_on() else None
        inputs.looked = self._look_lines(inputs)
        if self._picture_on():
            inputs.picture_offered, inputs.picture = await self._read_picture()
        if self._self_on():
            inputs.self_offered, inputs.self_words = await self._read_self()
        if wonder_mine.positions_open():
            inputs.positions_offered, inputs.positions, inputs.positions_unread = await self._read_positions()
        worth_act = await self._read_worth(inputs)
        frame = build_frame(self.state, inputs)
        # The choice point's options: the concerns this frame shows, captured now (the answer may add or drop).
        shown = shown_concerns(self.state.concerns)
        reply = await self._ask_model(self._with_look(system_prompt(receptors, events=inputs.event_mode,
                                                    organ_replies=shows_organ_replies(inputs),
                                                    take_on=inputs.take_on, experiences=shows_now(inputs),
                                                    act_track=bool(inputs.act_track_record),
                                                    needs=inputs.needs is not None,
                                                    evidence_clock=inputs.evidence_clock,
                                                    contest=self._contest_on(),
                                                    stretch=bool(episode_ids(inputs.stretch)),
                                                    processes=processes_shown is not None,
                                                    accept_threads=self._shows_region(processes_shown),
                                                    to_juniper=self._gate_on(),
                                                    decide_in=self._decide_rule().words if self._decide_on() else None,
                                                    wants=shows_want(self.state, inputs), **shows_needs(self.state, inputs),
                                                    someone=shows_someone_line(self.state, inputs),
                                                    work_moves=self._work_moves(), pursuits=bool(self._pursuit_moves()),
                                                    wants_menu=bool(self._wants_moves()), worth_doing=worth_act is not None,
                                                    run_now=inputs.run_now is not None and not inputs.run_now.closed)), frame)
        if reply.kind == "model":
            self._worth_act = worth_act
            need = self._thought_need  # its ref is cut at REF_CAP, so the listed refs are too: the two must compare equal
            self._thought_attention = {
                "thought_id": self._thought_id, "thought_at": now.isoformat(), "woke_ref": need.ref if need else None,
                "event_refs": [r[:hg.REF_CAP] for r in event_ids(inputs)] if inputs.event_mode and inputs.events is not None else None,
                "did_something": None, "prime_reads": self._prime_reads(inputs), "wants_listed": self._wants_listed, **self._line_facts}
        self._now_after_call(orion_now, reached=reply.kind == "model")
        self._stretch_after_call(inputs.stretch, reached=reply.kind == "model")
        reply.context.update(focus_pending=focus_pending, focus_unread=focus_unread,
                             now_shown_id=(orion_now or {}).get("shown_id"), now_refs=self._now_refs,
                             now_event_ids=shown_experience_ids(inputs),
                             receptors=receptors, shown_concerns=shown, shown_processes=processes_shown,
                             ranked_event_ids=event_ids(inputs) if inputs.event_mode else [],
                             event_families=event_families(inputs.events) if inputs.event_mode else {},
                             care_promoted_events=care_promoted_events(inputs.events) if inputs.event_mode else set())
        return reply

    def _prime_reads(self, inputs: FrameInputs) -> Optional[list[str]]:
        """What this thought could read, by name (orion/prime/reads.py). It stops the attention winner test when it changes
        (issue #5334). None when it could not be worked out: the record never costs a thought."""
        try:
            got = prime_reads(self.s, self.state, frame_sections(self.state, inputs))
            if inputs.picture_offered:  # both sections, always: which one it was shown is blind (table prime_picture_arm)
                got = sorted({*got, PICTURE_HEADER, LAST_READING_HEADER})
            if inputs.self_offered:  # both groups alike: which one it was shown is blind (table prime_self_arm)
                got = sorted({*got, SELF_HEADER})
            if inputs.positions_offered:  # the same rule (table prime_position_arm), under a name that does not say it was read
                got = sorted({*got, POSITIONS_OFFERED} - {POSITIONS_HEADER})  # the header is in a shown frame only
            if len(got) > READS_CAP:  # too long would be refused with the whole record, and with it what woke this thought
                logger.warning("prime_reads_too_many n=%d cap=%d", len(got), READS_CAP)
                return None
            return got
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_reads_unknown err=%s: %s", type(exc).__name__, str(exc)[:160])
            return None

    # --- the standing picture (Understanding Step 1b) --------------------------------------------
    def _picture_on(self) -> bool:
        return bool(getattr(self.s, "UNDERSTANDING_REACHES_PRIME_ENABLED", False))

    async def _read_picture(self) -> tuple[bool, Optional[str]]:
        """(is this thought in the comparison, the picture or None). orion-durable-runs draws which thoughts it is held back
        from. That is blind, so it is not logged here either: only a picture that was not offered is, with its reason."""
        why = "no thought id"
        if self._thought_id:
            url = f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{PICTURE_PATH}"
            try:
                got = PrimePictureReadV1.model_validate(
                    await asyncio.to_thread(self._ask_picture, url, {"thought_id": self._thought_id}))
                if got.offered:
                    return True, got.text
                why = got.reason
            except Exception as exc:  # noqa: BLE001 -- the thought goes on with its last reading
                why = f"unread ({type(exc).__name__})"  # the type only: the text of a refused answer holds the answer
        logger.info("prime_picture_not_offered thought=%s reason=%s", self._thought_id, why)
        return False, None

    # --- Orion's own words (Join 5, step 9d) -----------------------------------------------------
    def _self_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_READS_SELF_ENABLED", False))

    async def _read_self(self) -> tuple[bool, Optional[str]]:
        """(is this thought in the comparison, Orion's own words or None). orion-durable-runs draws which thoughts they are
        held back from. That is blind, so it is not logged here either: only words not offered are logged, with the reason."""
        why = "no thought id"
        if self._thought_id:
            url = f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{PRIME_SELF_PATH}"
            try:
                got = PrimeSelfReadV1.model_validate(
                    await asyncio.to_thread(self._ask_self, url, {"thought_id": self._thought_id}))
                if got.offered:
                    return True, got.text
                why = got.reason
            except Exception as exc:  # noqa: BLE001 -- the thought goes on without them
                why = f"unread ({type(exc).__name__})"  # the type only: the text of a refused answer holds the answer
        logger.info("prime_self_not_offered thought=%s reason=%s", self._thought_id, why)
        return False, None

    # --- the positions Orion has lived by (wonders test 3) ----------------------------------------
    async def _read_positions(self) -> tuple[bool, Optional[str], bool]:
        """(is this thought in the comparison, the positions or None, did the read fail). Blind, so a held-back thought is not logged."""
        why, failed = "no thought id", False
        if self._thought_id:
            url = f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{PRIME_POSITIONS_PATH}"
            try:
                got = PrimePositionsReadV1.model_validate(
                    await asyncio.to_thread(self._ask_positions, url, {"thought_id": self._thought_id}))
                if got.offered:
                    return True, got.text, False
                why, failed = got.reason, got.reason in POSITIONS_FAILED
            except Exception as exc:  # noqa: BLE001 -- the thought goes on, and is told they could not be read
                why, failed = f"unread ({type(exc).__name__})", True  # the type only: the text can hold the answer
        logger.info("prime_positions_not_offered thought=%s reason=%s", self._thought_id, why)
        return False, None, failed

    # --- the attention schema (choice-as-EFE Step 2a; orion/prime/attention_line.py) -----------
    def _attention_schema_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_ATTENTION_SCHEMA_LINE_ENABLED", False))

    async def _read_attention_schema(self, now: datetime) -> str:
        """The schema line, read once per thought (never per tick). Fail-open: a failed read is an absent line that
        names why, never a failed thought and never a calm reading."""
        row, why = None, None
        if not str(getattr(self.s, "PRIME_ATTENTION_SCHEMA_PG_DSN", "") or "").strip():
            why = "PRIME_ATTENTION_SCHEMA_PG_DSN is empty"
        else:
            try:
                row = await asyncio.to_thread(self.read_attention_schema_row)
            except Exception as exc:  # noqa: BLE001 -- the schema never fails a thought
                why = f"{type(exc).__name__}: {str(exc)[:120]}"
                logger.warning("prime_attention_schema_unread reason=%s", why)
        self._line_facts = al.line_facts(row, now=now, read_error=why)
        return al.attention_schema_line(row, now=now, read_error=why)

    async def _read_act_track_record(self, now: datetime) -> tuple[Optional[str], Optional[list[str]]]:
        """Patch 3 line. Called only while the switch is on. A failed read leaves the section out."""
        from orion.act_consequence import (families_from_faculties, goal_from_row, readers_by_actor,
                                           track_record_line)
        from orion.grammar.output_used_families import load_output_used_actors

        try:
            bundle = await asyncio.to_thread(self.read_act_track_bundle)
        except Exception as exc:  # noqa: BLE001 -- the line never fails a thought
            logger.warning("prime_act_track_unread reason=%s", f"{type(exc).__name__}: {str(exc)[:120]}")
            return None, None
        # Read the published view. Do not call gate.begin: that clears the probe batch.
        try:
            view = self.gate._read_view(now)
        except Exception as exc:  # noqa: BLE001 -- a failed view leaves rates unread
            logger.warning("prime_act_track_view_unread reason=%s", f"{type(exc).__name__}: {str(exc)[:120]}")
            view = None
        faculties = view.faculties if view is not None and getattr(view, "known", False) else {}
        readers = readers_by_actor(bundle.get("citing") or [])
        families = families_from_faculties(
            faculties, readers, prefer_actors=sorted(load_output_used_actors()))
        events = bundle.get("events") or []
        ids: list[str] = []
        for fam in families:
            for ev in events:
                payload = ev.get("payload_json") or {}
                if isinstance(payload, str):
                    continue
                if str(ev.get("source_kind")) == "action_outcome" and str(payload.get("target_id") or "") == fam["actor"]:
                    fam["event_id"] = ev.get("event_id")
                    ids.append(str(ev["event_id"]))
                    break
        goal = goal_from_row(bundle.get("goal"))
        goal_row = bundle.get("goal") or {}
        goal_target = str(goal_row.get("field_target_id") or "")
        goal_episode = str(goal_row.get("episode_id") or "")
        for ev in events:
            if str(ev.get("source_kind")) != "goal_episode":
                continue
            payload = ev.get("payload_json") or {}
            if isinstance(payload, str):
                continue
            same_target = goal_target and str(payload.get("field_target_id") or "") == goal_target
            same_episode = goal_episode and goal_episode in str(ev.get("event_id") or "")
            if not (same_target or same_episode or not goal_target):
                continue
            if goal is None:
                goal = {"target": "a goal", "open": False}
            goal["event_id"] = ev.get("event_id")
            ids.append(str(ev["event_id"]))
            break
        line = track_record_line(families=families, goal=goal)
        if not line:
            return None, None
        return line, ids or None

    async def _post_thought_attention(self) -> None:
        """Store what this thought was woken by and what its line named. A failure is logged, never raised: the thought
        already happened."""
        rec, self._thought_attention = self._thought_attention, None
        if rec is None:
            return
        url = f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{THOUGHT_ATTENTION_PATH}"
        try:
            await asyncio.to_thread(self._post_record, url, rec)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_thought_attention_unstored thought=%s err=%s: %s", rec["thought_id"],
                           type(exc).__name__, str(exc)[:160])

    # --- personality (spec 2026-10-16 rev 4): the tending lines and the choice point ------------
    def _personality_line_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_PERSONALITY_LINE_ENABLED", False))

    async def _read_tending(self, now: datetime) -> tuple[Optional[list[str]], Optional[str]]:
        """The same <= 2 ``tending:`` lines the Prime block shows (orion/prime/tending.py). Fail-open: a
        failed or stale read is a gap line in the frame, never a failed thought."""
        raw, err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{PERSONALITY_FRAME_PATH}")
        if raw is None:
            return None, f"the personality frame could not be read ({err})"
        tends, why = tendencies_from_frame(raw, now=now)
        if why in ("invalid_frame", "stale"):
            return None, f"the personality frame is {'stale' if why == 'stale' else 'unreadable'}"
        return [t.line() for t in tends], None

    async def _publish_choice(self, *, act: ActV1, thought_id: str, inputs: FrameInputs, now: datetime,
                              reply: ModelReply, answer: Any) -> str:
        """One PersonalityChoiceV1 for this thought, when it made one (orion/prime/choice.py). Fail-open:
        a build or publish failure is logged and the thought goes on. Returns the outcome for the log line."""
        try:
            choice, why = prime_choice(
                answer, reply.context.get("shown_concerns") or [], thought_id=thought_id, occurred_at=now,
                ranked_event_ids=reply.context.get("ranked_event_ids") or [],
                situation=body_situation(inputs.body, self._binding(inputs.body), event_mode=inputs.event_mode),
                # No model-call correlation id reaches here (ModelReply carries none); the act id names the call.
                act_id=act.act_id, correlation_id=None,
                families=reply.context.get("event_families") or {},
                care_promoted=reply.context.get("care_promoted_events") or ())
            if choice is None:
                return why
            await self.bus.publish(PERSONALITY_CHOICE_CHANNEL, BaseEnvelope(
                kind=PERSONALITY_CHOICE_KIND, source=self.source, payload=choice.model_dump(mode="json")))
            return f"{why}:published"
        except Exception as exc:  # noqa: BLE001 -- a choice row must never break a thought
            logger.warning("prime_choice_publish_failed thought=%s err=%s", thought_id, type(exc).__name__)
            return "publish_failed"

    # --- reads -----------------------------------------------------------------------------
    async def _read(self, url: str, *, get_json: Optional[Callable[[str], Any]] = None
                    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        try:
            data = await asyncio.to_thread(get_json or self.get_json, url)
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {str(exc)[:120]}"
        if not isinstance(data, dict):
            return None, "not a JSON object"
        return data, None

    async def _read_body_and_attention(self) -> tuple[PrimeSnapshotV1, FrameInputs]:
        base = self.s.PRIME_DURABLE_RUNS_URL.rstrip("/")
        body, body_err = await self._read(f"{base}/physiology/state")
        if body is not None and not body.get("ok", False):
            body, body_err = None, "body state not ok"
        # Attention is read for the frame (background), never as a change that wakes Prime. Event mode
        # (PRIME_CONCERNS_FROM_EVENT_WANTS): the funded event wants replace the Temporal Self arcs.
        if self._event_mode():
            events, events_err = await self._read(
                f"{base}/physiology/event-wants?hours={float(self.s.PRIME_EVENT_WANTS_HOURS):g}"
                f"&limit={int(self.s.PRIME_EVENT_WANTS_LIMIT)}&care=1")
            if events is not None:
                # Only the documented contract's fields reach the frame (FundedEventWantsV1).
                try:
                    events = FundedEventWantsV1.model_validate(events).model_dump(mode="json")
                except Exception as exc:  # noqa: BLE001
                    events, events_err = None, f"not a funded event wants payload ({type(exc).__name__})"
                else:
                    events = events if self._need_reach_on() else without_need_offers(events)
            snap = PrimeSnapshotV1(binding=self._binding(body), body_ok=body is not None)
            inputs = FrameInputs(now=self.clock(), body=body, body_error=body_err, events=events,
                                 events_error=events_err, event_mode=True, bid_lane=self.s.PRIME_BID_LANE)
            return snap, inputs
        temporal, temporal_err = await self._read(f"{base}/temporal-self/frame")
        active = (temporal or {}).get("active_arc") or {}
        snap = PrimeSnapshotV1(binding=self._binding(body), body_ok=body is not None)
        arc_ids = [a.get("arc_id") for a in (temporal or {}).get("arcs_today") or [] if a.get("arc_id")]
        if active.get("arc_id"):
            arc_ids.append(active["arc_id"])
        inputs = FrameInputs(now=self.clock(), body=body, body_error=body_err, temporal=temporal,
                             temporal_error=temporal_err, arc_ids=arc_ids, bid_lane=self.s.PRIME_BID_LANE)
        return snap, inputs

    # --- game sittings (game company patch 4; orion/prime/sitting.py) ---------------------------------------
    def _sitting_wake_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_SITTING_WAKE_ENABLED", False))

    async def _read_sitting(self) -> tuple[Optional[sw.PrimeSittingV1], Optional[dict[str, Any]], Optional[str]]:
        """(open sitting or None, its watch state or None, read error or None) from the bus Redis: the gateway's copy
        of the open sitting (orion:retro:sitting, deleted at close) and its watch (orion:retro:watch). A failed read
        is an error, never "nobody plays": the wakes then change nothing this tick. Not this prime concern source's
        only consumer: CI cannot see it (scripts/check_integration_seam.py); config/integration/organs.yaml organ
        play names it in a comment."""
        from orion.retro.sitting import SITTING_KEY

        try:
            redis = self.bus.redis
            raw = await asyncio.wait_for(redis.get(SITTING_KEY), 2.0)
            wraw = await asyncio.wait_for(redis.get(sw.WATCH_KEY), 2.0) if raw is not None else None
        except Exception as exc:  # noqa: BLE001 -- an unread sitting is not a closed one
            logger.warning("prime_sitting_unread err=%s", type(exc).__name__)
            return None, None, f"redis read failed ({type(exc).__name__})"

        def load(v: Any) -> Optional[dict[str, Any]]:
            if v is None:
                return None
            try:
                out = json.loads(v.decode() if isinstance(v, (bytes, bytearray)) else str(v))
            except ValueError:
                return None
            return out if isinstance(out, dict) else None

        data = load(raw)
        if raw is not None and data is None:
            return None, None, "the open sitting's copy is not JSON"
        return sw.parse_sitting(data), load(wraw), None

    def _event_mode(self) -> bool:
        return bool(getattr(self.s, "PRIME_CONCERNS_FROM_EVENT_WANTS", False))

    def _contest_on(self) -> bool:
        """PRIME_CONCERN_CONTEST_ENABLED (design 2026-11-17 patch 2, #3574, #3656): a waiting concern can take the slot
        of a quiet one, and a new promise pushes out the weakest non-promise (orion/prime/slots.py). Off: no
        displacement; threads and promises without room still wait for a free slot. Settings default True (shipped
        on); the getattr default False only matters for fake test settings that lack the key."""
        return bool(getattr(self.s, "PRIME_CONCERN_CONTEST_ENABLED", False))

    def _contest_margin(self) -> float:
        return float(getattr(self.s, "PRIME_CONCERN_CONTEST_MARGIN", slots.DEFAULT_MARGIN))

    def _taken_on(self) -> frozenset[str]:
        return frozenset(it.open_ids(self.intentions)) if self._intentions_on() else frozenset()

    def _run_contest(self, now: datetime) -> slots.ContestReport:
        """One contest pass over the waiting list (orion/prime/slots.py ``run_contest``). A waiting promise opens only
        when the hand-back's loop guard allows it (one turn concern held, 4 opened in 24 h); when it opens, it counts
        toward the 4 a day."""
        taken_on = self._taken_on()
        bound = None
        held_before = {c.concern_id for c in self.state.concerns}
        if self._handback_on():
            def bound(state: PrimeStateV1, promise: PrimeConcernV1) -> Optional[str]:
                if self._decide_on() and decide.is_chat_promise(promise):
                    return None  # it is decided within 2 hours, so it does not hold the place for a day, and it cannot be decided while it waits
                # Promises seated earlier in this same pass count toward the 4 a day: the tally below is written
                # only after the pass, so without this one pass could open more than the cap.
                seated = sum(1 for c in state.concerns if c.concern_id not in held_before and is_promise_concern(c))
                turns = self.turn_record
                if seated:
                    turns = turns.model_copy(update={"turn_concerns_opened_at": [
                        *turns.turn_concerns_opened_at, *([now] * seated)]})
                return thread_refusal(state, turns, now, exempt=taken_on, room=False, for_who=concern_turn_who(promise))
        self.state, rep = slots.run_contest(self.state, now, taken_on=taken_on, contest=self._contest_on(),
                                            margin=self._contest_margin(), promise_bound=bound)
        held = {c.concern_id: c for c in self.state.concerns}
        opened_promises = [cid for cid in rep.seated if cid in held and is_promise_concern(held[cid])]
        if opened_promises and self._handback_on():
            self.turn_record = self.turn_record.model_copy(update={"turn_concerns_opened_at": [
                *self.turn_record.turn_concerns_opened_at, *([now] * len(opened_promises))]})
            for cid in opened_promises:
                self.turn_record = note_opened_later(self.turn_record, cid)
        # A blocked contest repeats every tick; log its kept pairs only when they change (Orion's review, PR #4904).
        kept_now = frozenset(rep.kept)
        kept_changed = kept_now != getattr(self, "_contest_kept_last", frozenset())
        self._contest_kept_last = kept_now
        if rep.seated or rep.displaced or rep.moved or rep.expired or (kept_now and kept_changed):
            logger.info("prime_concern_contest seated=%s displaced=%s moved=%s expired=%s kept=%s waiting=%d",
                        ",".join(rep.seated) or "-", ",".join(f"{h}>{b}" for h, b in rep.displaced) or "-",
                        ",".join(f"{h}>{b}" for h, b in rep.moved) or "-",
                        ",".join(rep.expired) or "-", ",".join(f"{p}<{w}" for p, w in rep.kept) or "-",
                        len(self.state.waiting))
        return rep

    def _evidence_clock_on(self) -> bool:
        """PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED (#3574): a bare keep no longer renews a concern; a sent question or a
        take-on does (orion/prime/state.py ``touch_concern``). Settings default True (shipped on); the getattr default
        False only matters for fake test settings that lack the key, so the golden replay runs with the clock off."""
        return bool(getattr(self.s, "PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED", False))

    @staticmethod
    def _binding(body: Optional[dict[str, Any]]) -> Optional[list[str]]:
        prices = (body or {}).get("prices")
        return (sorted(n for n, p in prices.items() if isinstance(p, dict) and p.get("bind_state") == "binding")
                if isinstance(prices, dict) else None)

    async def _read_now(self) -> Optional[dict[str, Any]]:
        """Orion's now for Prime (GET /temporal-self/now?organ=prime&since=...): the other organs' experiences since
        the last thought. None when it is off (404), unreachable or malformed: the frame has no section and the
        thought goes on (logged). Every successful read is stored by durable-runs as an experience_shown row."""
        base = self.s.PRIME_DURABLE_RUNS_URL.rstrip("/")
        params: dict[str, str] = {"organ": NOW_ORGAN}
        since = self._now_since()
        if since is not None:
            params["since"] = since
        from orion.act_consequence import now_pin_cap

        look_ids = [i for i in self._look_pins() if i]
        hunger_ids = [i for i in (n.experience_id for n in self._shown_needs) if i]
        track_ids = [str(x).strip() for x in (getattr(self, "_act_track_ids", None) or []) if str(x).strip()]
        pinned = list(dict.fromkeys([*look_ids, *hunger_ids, *track_ids]))[:now_pin_cap(organ="prime")]
        include = ",".join(pinned)
        if include:
            params["include"] = include
        # #3783: what Prime holds, so rows about a held concern rank first. Repeated ``held=`` keys (refs may hold
        # commas); the reuse check below keys on them too, so a concern change reads a fresh now.
        held = held_now_refs(self.state)
        # The way round: an empty about= still asks for what the server adds. No switch: no key, and the old body.
        about = (about_now_refs(self.state) or [""]) if self.s.WAY_ROUND_SEATS_ENABLED else []
        self._now_refs = None
        reuse_key = include + "\n" + "\n".join([*held, *(f"about={a}" for a in about)])
        clock = self.clock()
        if self._now_unseen is not None:
            u_since, read_at, page = self._now_unseen
            if (u_since == since and reuse_key == self._now_unseen_include
                    and (clock - read_at).total_seconds() <= NOW_REUSE_MAX_SEC):
                logger.info("prime_now_reused shown_id=%s items=%d", page.get("shown_id"), len(page.get("items") or []))
                self._now_refs = (len(held), _held_used(page))
                return page
            self._now_unseen = None
        if self._thought_id:
            params["run_ref"] = f"{PRIME_IDENTITY.thought_ref}{self._thought_id}"
        url = f"{base}{NOW_PATH}?{urllib.parse.urlencode([*params.items(), *(('held', h) for h in held), *(('about', a) for a in about)])}"
        try:
            data = await asyncio.to_thread(self.get_json, url)
        except Exception as exc:  # noqa: BLE001 -- the now never fails a thought
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
                logger.info("prime_now_unread reason=off url=%s", url)  # TEMPORAL_SELF_NOW_ENABLED=false
            else:
                logger.warning("prime_now_unread reason=%s: %s url=%s", type(exc).__name__, str(exc)[:120], url)
            return None
        if not isinstance(data, dict) or not data.get("shown_id") or not isinstance(data.get("items"), list):
            logger.warning("prime_now_unread reason=not_a_now_payload url=%s", url)
            return None
        logger.info("prime_now_read shown_id=%s items=%d candidates=%s", data["shown_id"], len(data["items"]),
                    data.get("candidates"))
        self._now_unseen, self._now_unseen_include = (since, clock, data), reuse_key
        self._now_refs = (len(held), _held_used(data))
        return data

    def _now_since(self) -> Optional[str]:
        """Where the next read starts: the cut-off of the last now a model saw; after a restart (memory only), the
        last thought's start less durable-runs' 120 s commit margin; before any thought, None (the server's
        default). Prime always sends since= after that, so the server's per-organ cursor (moved only by reads
        without since=) stays where Prime's first read left it; Prime does not use it."""
        if self._now_seen_as_of is not None:
            return self._now_seen_as_of.isoformat()
        last = self.state.last_thought_at
        return (last - timedelta(seconds=NOW_SINCE_MARGIN_SEC)).isoformat() if last is not None else None

    def _now_after_call(self, orion_now: Optional[dict[str, Any]], *, reached: bool) -> None:
        """The model saw this now (reached): the next read starts at its cut-off. Not reached: keep it for the
        retry. Read failed: change nothing, so the next read covers the gap."""
        if not reached or orion_now is None:
            return
        try:
            as_of = datetime.fromisoformat(str(orion_now.get("as_of")).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            as_of = None
        if as_of is not None and as_of.tzinfo is not None:
            self._now_seen_as_of = as_of
        self._now_unseen = None

    async def _record_now_use(self, *, shown_id: Optional[str], cites: list[str], thought_id: str) -> str:
        """POST the thought's experience cites (already only shown ones, at most 3, possibly none) with the now's
        shown_id. Called only once the model answered, so the post closes the read (#3498): a closed read with no
        cite is "read, cited nothing" in the coverage report, not "never closed". Prime keeps its own cursor
        (``_now_seen_as_of``) and reads with since=, whose close never moves the server cursor; only its first
        read after a restart with no last thought has no since=, and that close moves a server cursor Prime never
        reads. Returns the outcome for the
        log ("none" when nothing was cited). A failure is logged, never raised: the thought already happened."""
        if not shown_id:
            return "none"
        url = f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{NOW_USE_PATH}"
        body = {"shown_id": shown_id, "citing_ref": f"{PRIME_IDENTITY.thought_ref}{thought_id}", "cites": list(cites)}
        try:
            res = await asyncio.to_thread(self._post_use, url, body)
        except Exception as exc:  # noqa: BLE001 -- never fails the thought
            logger.warning("prime_now_use_failed thought=%s shown_id=%s cites=%d err=%s: %s", thought_id, shown_id,
                           len(cites), type(exc).__name__, str(exc)[:160])
            return "failed"
        uses = (res or {}).get("uses") if isinstance(res, dict) else None
        stored = len(uses) if isinstance(uses, list) else 0
        rejected = (len((res or {}).get("rejected_not_shown") or []) + len((res or {}).get("rejected_over_cap") or [])
                    if isinstance(res, dict) else 0)
        logger.info("prime_now_use thought=%s shown_id=%s cited=%s stored=%d rejected=%d", thought_id, shown_id,
                    ",".join(cites), stored, rejected)
        return f"stored {stored}/{len(cites)}" if cites else "none"

    async def _read_curiosity(self) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """Hub's curiosity dashboard (runs) for settling Prime's questions, with the long timeout. Not read for the
        frame (integration patch 3: curiosity's runs arrive through the now)."""
        base = self.s.PRIME_HUB_URL.rstrip("/")
        url = f"{base}/curiosity/api/runs?days={CURIOSITY_RUNS_DAYS}&line=investigate"
        try:
            data = await asyncio.to_thread(self.get_json_long, url)
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {str(exc)[:120]}"
        if not isinstance(data, dict):
            return None, "not a JSON object"
        return data, None

    async def _read_pending_focus(self, inputs: FrameInputs) -> tuple[Optional[bool], Optional[str]]:
        """``_pending_focus_once``, asked once more when the first read gave no answer (3 of 66 refused moves in 14
        days were one failed read). Read before the frame, so the frame says when a question cannot go; Hub still
        refuses one that lost the slot while Prime was thinking (queue_curiosity_focus answers before it writes)."""
        pending, why = await self._pending_focus_once(inputs)
        if pending is None:
            inputs.pending_focus_error = None
            pending, why = await self._pending_focus_once(inputs)
        return pending, why

    async def _pending_focus_once(self, inputs: FrameInputs) -> tuple[Optional[bool], Optional[str]]:
        """(is a focus waiting, the refusal sentence when unknown) from Hub's cheap pending-focus read, with
        the short timeout. Fills the frame's pending-focus fields. Never fails open: a timed-out, failed,
        malformed or ``available: false`` read is None (unknown), and an ask move is refused."""
        url = f"{self.s.PRIME_HUB_URL.rstrip('/')}{PENDING_FOCUS_PATH}"
        try:
            data = await asyncio.to_thread(self.get_json, url)
        except Exception as exc:  # noqa: BLE001
            if _timed_out(exc):
                inputs.pending_focus_error = f"Hub did not answer in {HTTP_TIMEOUT_SEC:g} s"
                logger.warning("prime_pending_focus_unread reason=timeout url=%s", url)
                return None, ("timed out reading whether curiosity already has a focus waiting "
                              f"(no answer from Hub in {HTTP_TIMEOUT_SEC:g} s)")
            why = f"{type(exc).__name__}: {str(exc)[:120]}"
            inputs.pending_focus_error = why
            logger.warning("prime_pending_focus_unread reason=%s url=%s", why, url)
            return None, f"could not read whether curiosity already has a focus waiting ({why})"
        focus = data.get("focus") if isinstance(data, dict) else None
        if not isinstance(data, dict) or data.get("available") is not True or not (
                focus is None or isinstance(focus, dict)):
            why = ("Hub could not read the focus table" if isinstance(data, dict) and data.get("available") is False
                   else "not a pending-focus payload")
            inputs.pending_focus_error = why
            logger.warning("prime_pending_focus_unread reason=%r url=%s", why, url)
            return None, f"could not read whether curiosity already has a focus waiting ({why})"
        inputs.pending_focus_read, inputs.pending_focus = True, focus
        return focus is not None, None

    # --- self-monitor act gate (E1): Prime's own acts -------------------------------------
    async def _concern_bet(self, concern_id: str, text: str, now: datetime) -> tuple[bool, Optional[GateDecision]]:
        """(may open, the decision). The probe is spent by the caller only after the open was published,
        so a failed publish spends nothing (and leaves no in-process memo a restart could lose)."""
        refused_at = self._bet_refused_at.get(concern_id)
        ref = f"prime_concern:{concern_id}"
        d = await self._gate_decide("predict", ref, job_key=ref, recheck_soon=(
            refused_at is not None and (now - refused_at).total_seconds() < GATE_RECHECK_SEC))
        if d is None or d.admit:
            self._bet_refused_at.pop(concern_id, None)
            return True, d
        if refused_at is None:
            # Once per concern: a frame line, not a change (a refusal must not wake Prime by itself).
            self.state = _with_outcome_line(self.state, f"my bet that the concern {text[:120]!r} leads somewhere "
                                                        f"was not placed: {gate_why(d, self.gate.probe_interval_sec)}")
            logger.info("prime_act_refused verb=predict concern=%s gate=%s", concern_id, d.label())
            self._bet_refused_at[concern_id] = now
        elif (now - refused_at).total_seconds() >= GATE_RECHECK_SEC:
            self._bet_refused_at[concern_id] = now
        return False, d

    def _bet_opened(self, d: Optional[GateDecision], concern_id: str) -> None:
        if d is None:
            return
        ref = f"prime_concern:{concern_id}"
        if d.probe:
            self.gate.claim_probe(d.faculty, now=self.clock(), job_key=ref)
        else:
            self.gate.note_job_started(d.faculty, ref, now=self.clock())

    async def _late_concern_bet_allowed(self, concern_id: str) -> bool:
        """A concern whose act never opened has ended: open+close it now only if the gate admits it as an
        ordinary act NOW (gate off, unknown/stale/absent view, healthy faculty, or a same-job retry). A
        failing faculty -> no late bet, not even as its probe: the outcome is known, so a late open would
        test nothing."""
        ref = f"prime_concern:{concern_id}"
        d = await self._gate_decide("predict", ref, job_key=ref)
        return d is None or (d.admit and not d.probe)

    async def _move_refusal(self, move: Any, *, thought_id: str) -> Optional[str]:
        """None: the move may go (probe spent if it was one). Else why it was refused. Asked before the
        holdback arm is drawn, so both arms are refused alike."""
        if isinstance(move, RegulateMoveV1):
            verb, ref = "regulate", f"physiology_family:{move.family}"
        elif isinstance(move, TakeOnMoveV1):
            verb, ref = "make", f"{it.OBJECT_PREFIX}{move.concern_id}"
        elif isinstance(move, LookMoveV1):
            verb, ref = "look", f"{LOOK_OBJECT_PREFIX}{str(move.camera).strip().lower()}"
        elif isinstance(move, SteerMoveV1):
            verb, ref = "look", f"steer:{move.action}:{move.thread_id or move.request_id}"
        elif isinstance(move, AGENDA_MOVES):
            verb, ref = "look", f"{REQUEST_REF}{thought_id}"
        else:
            verb = "ask"
            ref = f"curiosity_focus:{prime_focus_id(question=move.question, why=move.why, thought_id=thought_id)}"
        d = await self._gate_decide(verb, ref)
        if self._admit(d):
            return None
        logger.info("prime_act_refused verb=%s gate=%s", verb, d.label() if d else "-")
        what = {"regulate": "signals", "make": "take-ons", "look": "looks"}.get(verb, "questions")
        return gate_why(d, self.gate.probe_interval_sec).replace("these", f"my {what}", 1)

    async def _flush_concern_acts(self) -> None:
        """Open the act of every concern that has none yet (new, or held from before concern acts), then
        publish the close of every unpublished concern record. Marked done only after a publish
        succeeds, so a failed or interrupted send is retried next tick; the ledger keeps the first open
        and the first close of an act, so a retry never counts twice. The self-monitor gate decides
        each open (see the module docstring)."""
        now = self.clock()
        no_bet = set(self.turn_record.no_bet_concern_ids)
        concerns = []
        for c in self.state.concerns:
            if c.act_opened_at is None and c.concern_id not in no_bet:
                allowed, decision = await self._concern_bet(c.concern_id, c.text, now)
                if allowed and await self._open(concern_act(c.concern_id), CONCERN_COMPONENT, at=now):
                    self._bet_opened(decision, c.concern_id)
                    c = c.model_copy(update={"act_opened_at": now})
            concerns.append(c)
        records = []
        for r in self.state.concern_record:
            if not r.published and r.act_opened_at is None and r.concern_id in no_bet:
                # A concern a turn opened: it never placed a bet (orion/prime/handback.py), so nothing to close.
                logger.info("prime_concern_ended_without_bet concern=%s end=%s reason=opened_by_turn",
                            r.concern_id, r.end)
                records.append(r.model_copy(update={"published": True}))
                continue
            if not r.published:
                act = concern_act(r.concern_id)
                if r.act_opened_at is None and not await self._late_concern_bet_allowed(r.concern_id):
                    # No bet was placed for this concern, so there is no act to close.
                    logger.info("prime_concern_ended_without_bet concern=%s end=%s", r.concern_id, r.end)
                    records.append(r.model_copy(update={"published": True}))
                    continue
                opened = r.act_opened_at is not None or await self._open(act, CONCERN_COMPONENT, at=r.opened_at)
                if opened and await self._close(act, CONCERN_COMPONENT, produced=r.produced, note=r.note,
                                                at=r.closed_at):
                    logger.info("prime_concern_closed concern=%s end=%s", r.concern_id, r.end)
                    r = r.model_copy(update={"published": True})
            records.append(r)
        self.state = self.state.model_copy(update={"concerns": concerns, "concern_record": trim_record(records)})
        live = {c.concern_id for c in self.state.concerns} | {r.concern_id for r in self.state.concern_record
                                                             if not r.published}
        for cid in [k for k in self._bet_refused_at if k not in live]:
            del self._bet_refused_at[cid]

    async def _conclude(self, act: ActV1, thought_id: str, inputs: FrameInputs, now: datetime,
                        reply: ModelReply, answer: Any) -> tuple[bool, str]:
        if self._decide_on():
            answer = self._readable_decisions(answer)
        answer, words_kept = await self._one_message_for_a_silence(answer, now)
        receptors = reply.context.get("receptors")
        # From the cheap pending-focus read (_read_pending_focus), never the dashboard (#3366).
        focus_pending = reply.context.get("focus_pending")
        # The concern is gone after apply_answer. A drop of a seated chore that was not taken on is a no.
        chore_refusal = (chore_turn.refusal_from_answer(self.state, self.intentions, answer)
                         if self._intentions_on() else None)
        letter_refusal = (letter_chore.refusal_from_answer(self.state, self.intentions, answer)
                          or letter_verify.refusal_from_answer(self.state, self.intentions, answer)
                          if self._intentions_on() else None)
        # Two shown reads, one cite list: a cite must be in one of them, and is posted against the one that held it.
        now_ids, stretch_ids = reply.context.get("now_event_ids"), self._stretch_note_ids
        processes_shown = reply.context.get("shown_processes")
        citable = None if now_ids is None and not stretch_ids else list(dict.fromkeys([*(now_ids or ()), *stretch_ids]))
        asked, (answer, taken_ref, not_taken) = answer.move, self._take_up(answer, thought_id, event_ids(inputs))
        take_on_check = self._take_on_check(now) if self._intentions_on() else None
        listed = [*event_ids(inputs), *([taken_ref] if taken_ref else [])]
        applied = apply_answer(self.state, answer, now=now, arc_ids=inputs.arc_ids, focus_pending=focus_pending,
                               run_now_closed=inputs.run_now.closed if inputs.run_now is not None else "it is not offered",
                               waits_for_now=self._waits_for_now(),
                               focus_unread=reply.context.get("focus_unread"),
                               receptors=receptors, event_ids=listed if inputs.event_mode else None,
                               event_wants=listed_wants(inputs.events) if inputs.event_mode else None,
                               take_on_check=take_on_check,
                               shown_experience=citable,
                               agenda_move_check=self._agenda_move_check(processes_shown, thought_id),
                               evidence_clock=self._evidence_clock_on() or self._decide_on(), contest=self._contest_on())
        self._took_up(applied, asked, taken_ref, not_taken, take_on_check)
        if isinstance(applied.move, TakeOnMoveV1) and applied.took_up:
            answer = answer.model_copy(update={"move": applied.move})
        if self._thought_attention is not None:
            # Before any gate clears the move: a move tried and refused is still interest, not silence. So is a concern
            # that has to wait because every slot is full.
            held = {c.concern_id for c in self.state.waiting}
            waits = any(c.concern_id not in held for c in applied.state.waiting)
            self._thought_attention["did_something"] = bool(applied.move is not None or applied.move_refusal
                                                            or applied.added or applied.dropped or waits)
        if inputs.event_mode:
            new = set(applied.added)
            for c in applied.state.concerns:
                if c.concern_id in new:
                    logger.info("prime_concern_added concern=%s event_ref=%s", c.concern_id, c.event_ref)
        slots_seen = (len(self.state.concerns), len(self.state.waiting))  # as this thought found them, before its own edits
        held_before, in_view = {c.concern_id: c.text for c in self.state.concerns}, test_in_view(self.state)
        waiting_before = {c.concern_id for c in self.state.waiting}
        promises = {c.concern_id: c.promise_text for c in (*self.state.concerns, *applied.state.concerns) if c.promise_text}
        self.state = applied.state.model_copy(update={"last_thought_id": thought_id})
        async def keep_reading() -> None:
            await self._keep_reading(build_reading(
                thought_id=thought_id, act_id=act.act_id, at=now, reading=self.state.last_reading, before=held_before,
                after={c.concern_id: c.text for c in self.state.concerns}, added=applied.added, dropped=applied.dropped,
                in_view=in_view, promises=promises))
        wants_a_want = applied.took_up is not None
        if not wants_a_want:
            await keep_reading()
        if self._intentions_on():
            await self._let_go_dropped(answer, now)
            if chore_refusal is not None:
                await self._remember_chore_lived("refused", chore_refusal, chore_turn.denver_day(now))
            if letter_refusal is not None:
                await self._remember_letter_lived("refused", letter_refusal, now)
        threads_note = await self._answer_threads(answer.threads, processes_shown, thought_id)
        await self._look_read()
        if isinstance(applied.move, AGENDA_MOVES):
            # Asked again: an answer of this same thought can have closed the thread it is about.
            why = self._agenda_move_check(processes_shown, thought_id)(applied.move)
            if why:
                applied.move, applied.move_refusal = None, why
        if isinstance(applied.move, LookMoveV1):
            applied.move_malformed = look_problem(applied.move) is not None     # a mistake in the asking is told; it is no gate
            why = await self._look_check(applied.move)
            if why:
                applied.move, applied.move_refusal = None, why
        if isinstance(applied.move, StopPursuitMoveV1) and (why := self._stop_problem(applied.move)):
            applied.move, applied.move_refusal, applied.move_malformed = None, why, True
        if applied.move is not None and applied.refs:
            unopened = await self._unresolved(applied.refs)
            if unopened:
                # The question still goes, without the ids a run could not open (paperwork never loses a move).
                applied.warnings.append("refs dropped, a curiosity run could not open them: " + "; ".join(e for _, e in unopened)[:300])
                applied.move, applied.refs, applied.move_refusal = drop_unopened(
                    applied.move, applied.refs, [ref for ref, _ in unopened])
                if applied.move_refusal:
                    applied.move, applied.refs, applied.move_malformed = None, [], True
        # A stop does not ask the act gate: it places no bet and only ends work, so a faculty that is held back must not keep Prime from it.
        if applied.move is not None and not isinstance(applied.move, StopPursuitMoveV1):
            gate_refusal = await self._move_refusal(applied.move, thought_id=thought_id)
            if gate_refusal:
                applied.move, applied.refs = None, []
                applied.move_refusal = gate_refusal
        if isinstance(applied.move, CuriosityFocusMoveV1) and not applied.move.wants_now:
            why = await self._waiting_blocks(inputs)
            if why is None and self._question_arm(applied.move, thought_id)[1] == "treated":  # one held back takes no place
                why = await self._take_back_waiting(thought_id, now)
            if why:
                applied.move, applied.refs, applied.move_refusal = None, [], why
        if isinstance(applied.move, AGENDA_MOVES):
            why = await self._agenda_move(applied.move, processes_shown, thought_id=thought_id, thought_act_id=act.act_id, added=applied.added)
            if why:
                applied.move, applied.move_refusal = None, why
            applied.move_unconfirmed = self._work_unconfirmed       # the note reads it for an investigation or a review only
        if isinstance(applied.move, LookMoveV1):
            why = await self._look_send(applied.move, thought_id=thought_id, thought_act_id=act.act_id, added=applied.added)
            if why:
                applied.move, applied.move_refusal = None, why
        lead, stop_unknown = "my move was not sent", None
        if isinstance(applied.move, StopPursuitMoveV1):
            lead = "what came of my stop"      # it was sent, or nobody knows
            why = await self._stop_pursuit(applied.move, thought_id=thought_id)
            if why:
                stop_unknown = applied.move if self._stop_unconfirmed else None
                applied.move, applied.move_refusal = None, why
        if applied.move_refusal:
            self.state = _with_outcome_line(self.state, f"{lead}: {applied.move_refusal}")
        if words_kept:
            self._tell(words_kept)
        took_on, not_sent = False, applied.move_refusal
        words = None if answer.take_on else answer.to_juniper  # with several acts they go as a message of their own
        if isinstance(applied.move, RegulateMoveV1):
            await self._regulate(applied.move, thought_id=thought_id, thought_act_id=act.act_id, now=now)
        elif isinstance(applied.move, TakeOnMoveV1):
            took_on = await self._take_on(applied.move, thought_id=thought_id, now=now, words=words)
            not_sent = None if took_on else "the take-on was not recorded, so nothing was ordered"
        elif isinstance(applied.move, CuriosityFocusMoveV1):
            took_on = await self._nominate(applied.move, thought_id=thought_id, thought_act_id=act.act_id, now=now,
                                           refs=applied.refs, words=words)
            nom = self.state.open_nominations[-1]
            not_sent = f"Hub did not take the question: {nom.queue_error or 'no reason given'}" if nom.queued is False else None
        if self._gate_on():
            await self._gate_answer(words=answer.to_juniper, took_on=took_on and words is not None, moved=applied.move is not None and not_sent is None,
                                    refused_move=asked if not_sent and not applied.move_malformed else None, reason=not_sent,
                                    thought_id=thought_id, act=act, now=now)
        if wants_a_want:        # what was taken up is known only now
            self._settle_take_up(applied, not_sent)
            await keep_reading()
        await self._take_on_more(answer, applied, thought_id=thought_id, act=act, now=now)
        if applied.also_taken and self._thought_attention is not None:
            self._thought_attention["did_something"] = True
        if self._decide_on():
            self._note_decisions(answer, applied, moved=applied.move is not None and not_sent is None, not_sent=not_sent,
                                 thought_id=thought_id, frame_at=inputs.now)
        # What the thought used from the now (never fails the thought); the server's verdict goes on the act note.
        now_cites, stretch_cites = split_cites(applied.experience_cites, now_ids, stretch_ids)
        use = await self._record_now_use(shown_id=reply.context.get("now_shown_id"), cites=now_cites,
                                         thought_id=thought_id)
        stretch_use = await self._close_stretch(stretch_cites, thought_id)
        if stretch_cites:
            use = f"{use}, stretch {stretch_use}" if now_cites else f"stretch {stretch_use}"
        note = summary_note(applied, now_use=None if use == "none" else use,
                            slots=slots_seen, now_refs=reply.context.get("now_refs"),
                            wins=[c.concern_id for c in self.state.concerns if it.adapter_for(c.event_ref).SOURCE == "attention_win"]) + (f"; {threads_note}" if threads_note else "")
        if self._hunger_on():
            # Guard 1: shown needs and nothing changed (no move sent, no concern added or dropped) -> halve them.
            acted = applied.move is not None or bool(applied.added) or bool(applied.dropped) or bool(applied.also_taken)
            added = set(applied.added)
            # The evidence clock: a bare keep answers no horizon need (it no longer renews the concern either).
            touched = hg.answered_refs(kept=() if self._evidence_clock_on() else applied.kept,
                                       dropped=applied.dropped, cited=applied.experience_cites,
                                       added_event_refs=[c.event_ref for c in self.state.concerns
                                                         if c.concern_id in added and c.event_ref])
            before = dict(self.state.needs.damp)
            self.state = hg.after_answer(self.state, self._shown_needs, now, acted=acted, touched=touched,
                                         woke_ref=self._thought_need.ref if self._thought_need else None)
            # The damp keys actually halved (an answered key is not; #3552: the log used to name every shown need).
            halved = sorted(k for k, d in self.state.needs.damp.items() if before.get(k) != d)
            if halved:
                logger.info("prime_needs_damped thought=%s needs=%s", thought_id, ",".join(halved))
        # After the move: the pick is Orion's choice whether the move was sent, held back or refused.
        choice = await self._publish_choice(act=act, thought_id=thought_id, inputs=inputs, now=now, reply=reply,
                                            answer=answer)
        need = self._thought_need
        logger.info("prime_thought thought=%s route=%s need=%s choice=%s now_use=%s %s reading=%r", thought_id,
                    reply.route, f"{need.name}:{need.ref}" if need else "-", choice, use, note, answer.reading[:200])
        self._note_choice(applied, answer, thought_id=thought_id, now=now, route=reply.route, not_sent=not_sent, unknown=stop_unknown,
                          held_before=held_before, waiting_before=waiting_before, shown=[*(inputs.pursuits or ()), *(inputs.processes or ())])
        return True, note

    async def _keep_reading(self, record: PrimeReadingV1) -> None:
        """Prime's own words for this thought, for the daily letter. A failed save never fails the thought."""
        try:
            await self.bus.redis.rpush(PRIME_READINGS_KEY, record.model_dump_json())
            await self.bus.redis.ltrim(PRIME_READINGS_KEY, -PRIME_READINGS_KEEP, -1)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_reading_save_failed thought=%s err=%s", record.thought_id, type(exc).__name__)

    async def _unresolved(self, refs: list[RefV1]) -> list[tuple[RefV1, str]]:
        """The refs that do not open, each with why. The same resolver a curiosity run's ``orion.dig <kind> <id>`` uses."""
        base = self.s.PRIME_DURABLE_RUNS_URL
        out = []
        for ref in refs:
            res = await asyncio.to_thread(resolve_ref, ref, base_url=base, get_json=self.get_json)
            if not res.ok:
                out.append((ref, res.error or f"{ref.kind} {ref.id}"))
        return out

    def _question_arm(self, move: Any, thought_id: str) -> tuple[str, str]:
        """(the question's id, its holdback arm). The arm is drawn from the id, so it is the same each time it is asked."""
        focus_id = prime_focus_id(question=move.question, why=move.why, thought_id=thought_id)
        return focus_id, draw_arm(focus_id, float(self.s.PRIME_HOLDBACK_FRACTION))

    async def _nominate(self, move: Any, *, thought_id: str, thought_act_id: str, now: datetime,
                        refs: Optional[list[RefV1]] = None, words: Any = None) -> bool:
        """Whether ``words`` went with it: only a run asked for now carries them, on its own record."""
        focus_id, arm = self._question_arm(move, thought_id)
        act = nomination_act(focus_id=focus_id, arm=arm, thought_act_id=thought_act_id, concern_id=move.concern_id)
        await self._open(act, NOMINATION_COMPONENT)
        nom = PrimeNominationV1(act_id=act.act_id, thought_id=thought_id, focus_id=focus_id, question=move.question,
                                why=move.why, arm=arm, opened_at=now, concern_id=move.concern_id)
        run_now = arm == "treated" and move.wants_now
        if run_now:
            nom = nom.model_copy(update={"queued": await self._ask_run_now(move, gate_id=act.act_id, focus_id=focus_id, thought_id=thought_id,
                                                                           refs=refs or [], words=words, now=now)})
        elif arm == "treated":
            queued, error = await self._queue_focus(move.question, move.why, thought_id, refs=refs or [])
            nom = nom.model_copy(update={"queued": queued, "queue_error": error})
        logger.info("prime_nomination focus=%s arm=%s queued=%s err=%s question=%r",
                    focus_id, arm, nom.queued, nom.queue_error, move.question[:160])
        if move.wants_now:
            logger.info("prime_nomination_now focus=%s arm=%s stored=%s", focus_id, arm, nom.queued)
        self.state = self.state.model_copy(update={"open_nominations": [*self.state.open_nominations, nom]})
        # The evidence clock (#3574): a question Prime sent about a concern is evidence for it. Both arms count (a
        # held-back question is the same act by Prime; counting only treated would make control-arm concerns fade
        # sooner and bias the hold-back comparison). Not when Hub refused it before writing (queued False). An unknown
        # Hub answer (queued None: timeout or error) counts as sent: the question may have been written.
        if self._evidence_clock_on() and move.concern_id and nom.queued is not False:
            self.state = touch_concern(self.state, move.concern_id, now)
        return run_now

    async def _queue_focus(self, question: str, why: str, thought_id: str, *,
                           refs: Optional[list[RefV1]] = None) -> tuple[Optional[bool], Optional[str]]:
        """(True, None) queued; (False, why) Hub refused before writing; (None, why) answer unknown."""
        corr = uuid4()
        reply = f"{RESULT_PREFIX}{corr}"
        args = QueueCuriosityFocusArguments(question=question, why=why, origin="self",
                                            refs=refs or []).model_dump(mode="json")
        if not args["refs"]:
            args.pop("refs")  # a Hub from before refs (extra="forbid") still accepts a question that cites nothing
        request = IntrospectRequestV1(
            operation="queue_curiosity_focus",
            binding=IntrospectToolBindingV1(invocation_context="prime", parent_run_id=thought_id,
                                            parent_trace_id=chat_correlation_id(thought_id), memory_allowed=False),
            args=args,
        )
        try:
            raw = await self.bus.rpc_request(
                QUEUE_CURIOSITY_FOCUS_REQUEST_CHANNEL,
                BaseEnvelope(kind=REQUEST_KIND, correlation_id=corr, reply_to=reply, source=self.source,
                             payload=request.model_dump(mode="json")),
                reply_channel=reply, timeout_sec=FOCUS_RPC_TIMEOUT_SEC,
            )
            decoded = self.bus.codec.decode(raw.get("data"))
            if not decoded.ok or decoded.envelope.kind != RESULT_KIND:
                return None, "malformed reply"
            result = IntrospectResultV1.model_validate(decoded.envelope.payload)
        except Exception as exc:  # noqa: BLE001
            return None, f"no answer: {type(exc).__name__}"
        if result.ok:
            return True, None
        # Hub answers ok=false only before it writes, except its own "answer unknown".
        if "answer unknown" in (result.error or ""):
            return None, result.error
        return False, (result.error or "refused")[:300]

    # --- regulate signals (step 3) ------------------------------------------------------------
    def _receptors(self) -> tuple[Optional[dict[str, tuple[str, ...]]], Optional[str]]:
        """(family -> directions it receives, None) when regulation is on; (None, None) when off;
        (None, reason) when the families config could not be read (shown to Prime as a gap)."""
        if not bool(getattr(self.s, "PRIME_REGULATE_ENABLED", False)):
            return None, None
        from orion.physiology.families import load_families

        fams, err = load_families(getattr(self.s, "PRIME_FAMILIES_PATH", "/repo/config/physiology/families.yaml"))
        if fams is None:
            return None, f"families config unreadable ({err})"
        return {f: c.receptors for f, c in fams.families.items() if c.receptors}, None

    async def _read_regulation(
        self, family: str, signal_id: str,
    ) -> Optional[tuple[Optional[pc.PrimeRegulationV1], list[pc.PrimeChargeEffectV1]]]:
        """(the signal in the hash, the market's per-want record for ``signal_id``); None when Redis could
        not be read."""
        try:
            fields = await self.bus.redis.hgetall(pc.key(family))
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_regulation_read_failed family=%s err=%s", family, type(exc).__name__)
            return None
        fields = fields or {}
        raw = fields.get(pc.SIGNAL_FIELD, fields.get(pc.SIGNAL_FIELD.encode()))
        return pc.parse_signal(raw), pc.parse_effects(fields, signal_id=signal_id)

    async def _market_regulation_on(self) -> Optional[bool]:
        """The market's own switch, from orion-durable-runs /health (None: unread or the market is off)."""
        data, _err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}/health")
        market = (data or {}).get("physiology_market")
        if not isinstance(market, dict) or "prime_regulation" not in market:
            return None
        return bool(market["prime_regulation"])

    async def _regulate(self, move: RegulateMoveV1, *, thought_id: str, thought_act_id: str, now: datetime) -> None:
        signal_id = new_id()
        arm = draw_arm(f"regulate:{signal_id}", float(self.s.PRIME_HOLDBACK_FRACTION))
        hours = float(move.hours or pc.DEFAULT_HOURS)
        act = regulate_act(signal_id, family=move.family, arm=arm, hours=hours, thought_act_id=thought_act_id)
        await self._open(act, REGULATE_COMPONENT, at=now)
        expires = now + timedelta(hours=hours)
        reg = PrimeRegulationOpenV1(act_id=act.act_id, signal_id=signal_id, thought_id=thought_id, family=move.family,
                                    direction=move.direction, why=move.why, arm=arm, magnitude=pc.DEFAULT_MAGNITUDE,
                                    opened_at=now, expires_at=expires)
        sig = pc.PrimeRegulationV1(signal_id=signal_id, act_id=act.act_id, family=move.family,
                                   direction=move.direction, arm=arm, magnitude=pc.DEFAULT_MAGNITUDE,
                                   why=move.why[:600], opened_at=now, expires_at=expires)
        key = pc.key(move.family)
        try:
            # Both arms are written: the market applies a treated signal and only records what a control
            # one would have done. The key outlives the signal by GRACE_SEC so the final record can be read.
            # One MULTI: the signal is in force with its expiry, or not at all (never "not delivered" while
            # the market applies it, never a key without a TTL).
            async with self.bus.redis.pipeline(transaction=True) as pipe:
                pipe.delete(key)
                pipe.hset(key, pc.SIGNAL_FIELD, pc.dumps(sig))
                pipe.expire(key, int(hours * 3600.0 + pc.GRACE_SEC))
                await pipe.execute()
            reg = reg.model_copy(update={"written": True})
        except Exception as exc:  # noqa: BLE001
            reg = reg.model_copy(update={"written": False, "write_error": f"{type(exc).__name__}: {str(exc)[:120]}"})
        logger.info("prime_regulate signal=%s act=%s family=%s direction=%s arm=%s hours=%g written=%s err=%s why=%r",
                    signal_id, act.act_id, move.family, move.direction, arm, hours, reg.written, reg.write_error,
                    move.why[:160])
        self.state = self.state.model_copy(update={"open_regulations": [*self.state.open_regulations, reg]})

    async def _settle_regulations(self, now: datetime) -> None:
        """Grade each signal once it has ended (+ a short lag): its act closes with what the MARKET recorded.
        A record that is gone (Redis lost it, or Prime was down past the grace) is not graded here: the act
        is left to the ledger's horizon expiry, which is not counted as Prime's outcome."""
        keep: list[PrimeRegulationOpenV1] = []
        rest = dict(self.state.regulation_rest_until)
        for fam in [f for f, until in rest.items() if until <= now]:
            del rest[fam]
        for reg in self.state.open_regulations:
            if reg.expires_at <= now:
                # The rest (no new signal to this organ) runs as long as the signal did, from its end.
                rest[reg.family] = max(rest.get(reg.family, now), reg.expires_at + (reg.expires_at - reg.opened_at))
            act = regulate_act(reg.signal_id, family=reg.family, arm=reg.arm, hours=regulation_hours(reg),
                               thought_act_id=thought_act(reg.thought_id, llm_timeout_sec=0).act_id)
            if reg.written is False:
                produced, note = settle_regulation(reg, [])
                if not await self._close(act, REGULATE_COMPONENT, produced=produced, note=note):
                    keep.append(reg)
                    continue
                self.state = _with_outcome_line(self.state, f"my {reg.direction} signal to {reg.family} was not "
                                                            f"delivered: {reg.write_error or 'write failed'}")
                continue
            if (now - reg.expires_at).total_seconds() < REGULATE_SETTLE_LAG_SEC:
                keep.append(reg)
                continue
            rec = await self._read_regulation(reg.family, reg.signal_id)
            gone = rec is not None and (rec[0] is None or rec[0].signal_id != reg.signal_id)
            past_grace = (now - reg.expires_at).total_seconds() > pc.GRACE_SEC
            if rec is None and not past_grace:
                keep.append(reg)          # Redis unread: try again next tick
                continue
            if rec is None or gone:
                self.state = note_outcome(self.state, f"my {reg.direction} signal to {reg.family} (act {reg.act_id}) "
                                                      "could not be graded: the market's record of it is gone",
                                          code="act_settled", ref=f"act:{reg.act_id}", at=now, detail="ungraded")
                continue
            market_on = None if rec[1] else await self._market_regulation_on()
            produced, note = settle_regulation(reg, rec[1], market_on=market_on)
            replies, _ = await self._read_organ_replies()
            refused = organ_refusal(reg.act_id, replies)
            if refused is not None:
                # The market already graded what happened (unchanged from the refusal on); name who and why.
                note = f"{note}; {refusal_words(refused)} (at {refused.at.strftime('%H:%MZ')})"
            if not await self._close(act, REGULATE_COMPONENT, produced=produced, note=note):
                keep.append(reg)
                continue
            logger.info("prime_regulation_settled signal=%s act=%s produced=%s note=%s",
                        reg.signal_id, reg.act_id, produced, note)
            self.state = note_outcome(self.state, f"my {reg.direction} signal to {reg.family} (act {reg.act_id}): {note}",
                                      code="act_settled", ref=f"act:{reg.act_id}", at=now)
        self.state = self.state.model_copy(update={"open_regulations": keep, "regulation_rest_until": rest})

    # --- settling questions ----------------------------------------------------------------
    @staticmethod
    def _run_turn_correlation(runs: list[Any], run_id: Optional[str]) -> Optional[str]:
        """The unified turn a curiosity run ran as (Hub's runs API ``harness.turn_correlation_id``), or None."""
        if not run_id:
            return None
        run = next((r for r in runs if isinstance(r, dict) and str(r.get("run_id") or "") == run_id), None)
        corr = ((run or {}).get("harness") or {}).get("turn_correlation_id")
        return str(corr)[:200] if corr else None

    async def _maybe_settle(self, now: datetime) -> None:
        if not self.state.open_nominations:
            return
        due = self._last_settle is None or (now - self._last_settle).total_seconds() >= float(self.s.PRIME_SETTLE_INTERVAL_SEC)
        if not due:
            return
        self._last_settle = now
        curiosity, err = await self._read_curiosity()
        runs = (curiosity or {}).get("runs") if curiosity else None
        if not isinstance(runs, list):
            logger.info("prime_settle_skipped err=%s", err or "no runs list")
            return
        replies = None
        if any(n.arm == "treated" for n in self.state.open_nominations):
            await self._read_run_now()  # also when this side forgot its asks: Hub's list brings them back
            replies, _ = await self._read_organ_replies()
        keep: list[PrimeNominationV1] = []
        for nom in self.state.open_nominations:
            if nom.arm == "treated" and nom.run_id is None:
                nom = nom.model_copy(update={"run_id": run_taking(nom.focus_id, runs)})
            settled = settle_nomination(arm=nom.arm, focus_id=nom.focus_id, opened_at=nom.opened_at, queued=nom.queued,
                                        queue_error=nom.queue_error, runs=runs, now=now)
            refused = organ_refusal(nom.act_id, replies) if settled is None and nom.arm == "treated" else None
            if refused is not None:
                # The organ refused it: no run was shown it. Still the treated arm (intention to treat).
                settled = Settlement(False, refusal_words(refused))
            asked = self._run_now_ask(nom.focus_id)
            if asked is not None:  # never in the waiting slot: it cannot have left it, and Hub says when it stops waiting
                taken = run_taking(nom.focus_id, runs)
                if taken is None:
                    settled = None
                settled = settled or self._run_now_settled(asked)
                nom = nom.model_copy(update={"run_id": asked.run_id or taken})  # what Hub says now: an earlier run can be lost
            elif settled is None and nom.arm == "treated":
                gone = treated_focus_gone(nom.focus_id, curiosity)
                nom = nom.model_copy(update={"gone_reads": nom.gone_reads + 1 if gone else 0})
                if nom.gone_reads >= GONE_READS_TO_SETTLE:
                    settled = Settlement(False, "treated focus left Hub's slot with no run taking it "
                                                "(replaced, cleared, expired, or never written)")
            if settled is None and (now - nom.opened_at).total_seconds() <= NOMINATION_HORIZON_SEC:
                keep.append(nom)
                continue
            act = nomination_act(focus_id=nom.focus_id, arm=nom.arm,
                                 thought_act_id=thought_act(nom.thought_id, llm_timeout_sec=0).act_id,
                                 concern_id=nom.concern_id)
            if settled is None:
                # Past the horizon with no outcome: the ledger expires the act at 0; Prime lets go.
                self.state = note_outcome(self.state, f"my question {nom.question[:120]!r} got no outcome before its horizon",
                                          code="question_settled", detail="no_outcome", at=now,
                                          ref=f"curiosity_run:{nom.run_id}" if nom.run_id else f"act:{act.act_id}")
                continue
            turn_corr = self._run_turn_correlation(runs, settled.run_id)
            if turn_corr and self._handback_on():
                self.turn_record = link_started_turn(self.turn_record, turn_corr, act.act_id)
            await self._close(act, NOMINATION_COMPONENT, produced=settled.produced,
                              note=f"{settled.note} turn {turn_corr}" if turn_corr else settled.note)
            logger.info("prime_nomination_settled focus=%s arm=%s produced=%s note=%s",
                        nom.focus_id, nom.arm, settled.produced, settled.note)
            seen = settled.note if nom.arm == "treated" else "held back as a control (it was never sent)"
            self.state, concern_line = settle_concern(self.state, nom.concern_id, arm=nom.arm,
                                                      produced=settled.produced, now=now,
                                                      note=f"question act {act.act_id}: {settled.note}")
            tail = f"; {concern_line}" if concern_line else ""
            self.state = note_outcome(self.state, f"my question {nom.question[:120]!r} (act {act.act_id}): {seen}{tail}",
                                      code="question_settled", at=now, detail=(
                                          "held_back" if nom.arm != "treated" else "refused" if refused is not None
                                          or nom.queued is False else "answered" if settled.produced else "no_outcome"),
                                      # Only a treated question started a run; a control's run is the comparison's.
                                      ref=f"curiosity_run:{settled.run_id or nom.run_id}" if nom.arm == "treated" and (
                                          settled.run_id or nom.run_id) else f"act:{act.act_id}")
        self.state = self.state.model_copy(update={"open_nominations": keep})
        await self._drop_settled_asks()
