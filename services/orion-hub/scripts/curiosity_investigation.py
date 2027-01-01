"""Orion's own time: it looks at what it has been forming, and follows what it wants.

    open priors  --select-->  a real unified turn  -->  what it worked out
         ^                    Orion researches one         |
         |                    using its own credentials    |
         |                                                 v
         +---------  updated priors + new priors  <--  journal (prose, for Juniper)
                              |                       graph  (structure, for Orion)
                              v
                      world-view graph

WHAT THIS REPLACED, AND WHY IT MATTERS. The first version ran a term-frequency
detector over Juniper's typed words and handed Orion the highest-lift word to
investigate. Juniper's verdict: "this isnt supposed to be determinstic and it
shouldn't be words... this is just turdy keyword cathedrals masquerading as
autonomy and substance." Both halves of that were right. A word is not a
concept, and being told what to be curious about is not curiosity. Nothing in
this loop chooses a subject: code decides only WHEN Orion gets time, and Orion
decides what to do with it.

WHAT THE LOOP COULD NOT DO BEFORE THIS PATCH: LEARN. It showed Orion a random
12 of 646 approved concepts every four hours, forever. Nothing accumulated
between runs -- the only state carried forward was "when did I last run", so
run 40 was exactly as ignorant as run 1. Orion could not become less uncertain
about anything, because it never recorded what it was uncertain about.

WHAT CARRIES FORWARD NOW, and where each piece lives:

  priors           `:Prior` nodes in `orion_worldview`, Orion's own FalkorDB
                   graph. A claim it holds that could turn out to be wrong,
                   with a confidence and a status. Orion writes them; Hub only
                   reads. See `orion/curiosity/worldview.py`.
  continuation     a `:TurnOutcome` node this run's turn may write to itself.
                   The next run opens on that note instead of a cold menu.
  hop notes        `:Hop` nodes, written as the turn goes rather than
                   reconstructed at the end, so the journal can recount the
                   path actually taken instead of a conclusion with the working
                   thrown away.

THE ASYMMETRY IS DELIBERATE AND SHOULD BE ON PURPOSE. Orion is fully autonomous
inside its own graph -- it writes there directly, in-turn, with real Cypher, and
nothing it adds needs approval. Everything that leaves the turn is mediated: the
journal entry is published by this loop, and any message to Juniper goes through
a SECOND turn with its own stance gate and the existing outreach gates. The
graph is private; the journal and the outreach are shared.

WHY IT LIVES IN HUB. The investigation is a real
`orion.hub.turn_orchestrator.execute_unified_turn` -- the same function a
browser chat turn calls, already driven unprompted by `endogenous_outreach.py`.
Measured 2026-08-26: calling it from a standalone process inside the Hub
container times out at 300s with `session_turn_phase_read_bus_unbound`, because
the harness RPC worker and several module bus binds live in Hub's own event
loop. It also reads `app.state.memory_pg_pool`, the same asyncpg pool
`crystallization_routes.py` uses. So: a sibling loop, not a service.

THE CREDENTIALS ARE NOT A NEW CAPABILITY SURFACE. `execute_unified_turn` still
hard-codes every turn read-only at the Orion capability layer. What changed is
that the `claude -p` subprocess underneath it now finds a Postgres DSN and
FalkorDB credentials in its environment -- both already reachable from that
sandbox through a mounted file, and both bounded by the database itself: a role
with SELECT on four tables and nothing else, and an ACL user that is read-only
on the Juniper-curated Atlas and write-capable only on Orion's own graph. See
`orion/curiosity/sandbox_env.py`.

SILENCE OVER A FALSE POSITIVE. Every failure path -- no material, unreadable
store, unreachable graph, deferred turn, empty text, a turn that looked nothing
up -- writes nothing and says why at INFO or WARNING. A loop that always finds
something worth writing up manufactures significance daily.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib

import httpx
import json
import logging
import os
import re
import time
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from typing import Any, Awaitable, Callable, Literal, Mapping, Optional, Sequence, Tuple, overload
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from orion.core.bus.bus_schemas import BaseEnvelope, LLMMessage, ServiceRef
from orion.core.bus.resilience import run_subscription

from orion.quiet_hours import in_quiet_hours
from orion.regulation.arousal_view import (
    AROUSAL_ENGAGED_COOLDOWN_REASON,
    AROUSAL_ENGAGED_REASON,
    AROUSAL_STRAINED_REASON,
    engaged_cooldown_sec,
)

from .arousal_reader import ArousalReader
from .rest_drive_reader import RestDriveReader
from .personality_cue_reader import cue_status, read_personality_cue
from .outreach_door_policy import (
    ALREADY_TOLD_REASON,
    NOT_FOR_JUNIPER_REASON,
    curiosity_finding_key,
    curiosity_reaches_juniper,
)
from .energy_stakes_gate import (
    HOLD_REASON as ENERGY_HOLD_REASON,
    EnergyHold,
    energy_stakes_hold,
    hold_attention_row,
)
from .curiosity_replica_plan import plan_offer
from .curiosity_now import CuriosityNow
from .voice_readout import read_voice_readout
from orion.personality.voice_habits import cleared_habit_names
from orion.personality.voice_mirror import VoiceReadout, parse_choice_refs, readout_refs_for_run
from orion.curiosity.register import (
    CORPUS_CYPHER as REGISTER_CORPUS_CYPHER,
    corpus_items as register_corpus_items,
    run_question_and_answer,
)
from .curiosity_finding_register import (
    LETTERS_SQL as REGISTER_LETTERS_SQL,
    PER_PRIOR_SQL as REGISTER_PER_PRIOR_SQL,
    QUESTIONS_SQL as REGISTER_QUESTIONS_SQL,
    already_recorded,
    http_embedder,
    judge_finding,
    per_prior_list,
    score_and_record,
)
from .curiosity_answer_checks import read_answer_checks, store_answer_checks
from . import curiosity_answers
from .curiosity_finding_bets import (
    load_belief_bets, mark_returned, place_finding_bet, read_prior_bets, read_readable_tables,
)
from .self_now_sitting_run import REREAD_PROMPT, SITTING_PROMPT, SelfNowSittings, is_sitting_prompt
from orion.curiosity.wonder import LINE_WONDER, SITTING_PROMPT as WONDER_SITTING_PROMPT, SOURCE_TAG as WONDER_TAG
from orion.curiosity.wonder_sitting import PostgresWonderStore, WonderSittings
from .self_question_door import demote_after_finding
from .curiosity_offer_decisions import (
    load_prior_test_history,
    load_turn_snapshot,
    offered_rows,
    read_prior_states,
    read_run_revisions,
    record_offer_decision,
    record_run_outcome,
    record_turn_snapshot,
)
from orion.harness.task_anchor import split_task_header
from orion.curiosity import asked_back
from orion.curiosity.acl import assert_orion_acl, ensure_graph_exists
from orion.mind_answer import showings
from orion.curiosity.investigation_subject import build_investigation_subject
from orion.curiosity.temporal_fact import curiosity_today_fact, thread_run_ids_from_view
from orion.curiosity.kickoff_prompt import (
    DEFAULT_MAX_HOPS,
    build_kickoff_prompt,
    build_prior_drift_preamble,
    build_resume_preamble,
    kickoff_material_ids,
    offered_priors_in_prompt,
)
from orion.curiosity.focus import (
    ORIGIN_JUNIPER,
    TAKEN as FOCUS_TAKEN,
    CarriedQuestion,
    FocusAlreadyAsked,
    FocusRow,
    carry_focus,
    fail_focus,
    LostRun,
    free_unregistered,
    is_door_focus,
    is_letter_verify_focus,
    is_prime_focus,
    read_disposition,
    read_for_runs as read_focus_for_runs,
    release_focus,
    stamp_focus_outcome,
    take_focus,
)
from orion.curiosity.replica.answers import question_act_id
from orion.consult.beliefs import (
    PRIOR_RUNS_CYPHER,
    consult_evidence_cypher,
    finding_id_for,
    recorded_evidence,
    source_prior_ids,
)
from orion.orion_day.corrections import (
    MAX_CORRECTIONS_PER_RUN,
    correction_outcome,
    offered_corrections_for_run,
    read_named_priors,
    release_corrections,
    stamp_correction_outcome,
    take_corrections,
)
from orion.dream.hypotheses import release_hypotheses_for_run, take_hypotheses_for_offer
from orion.curiosity.peer_briefs import (
    REFUSED_OR_FAILED_RECENT_CYPHER,
    UNUSED_OK_BRIEFS_CYPHER,
    brief_ids_for_consume,
    list_unused_ok_briefs_from_rows,
    publish_help_requests_for_run,
    publish_peer_briefs_consumed,
)
from orion.curiosity.self_inquiry import (
    LEDGER_SQL_TEMPLATE,
    LEDGER_TS_COLUMNS,
    LINE_INVESTIGATE,
    LINE_SELF_INQUIRY,
    LIVED_OPEN_QUESTIONS_CAP,
    LIVE_SELF_PRIORS_CYPHER,
    SELF_COUNTS_CYPHER,
    SELF_INQUIRY_GRANTS_SQL,
    SELF_INQUIRY_PG_TABLE_NAMES,
    SELF_INQUIRY_PG_TABLES,
    SELF_INQUIRY_TAG,
    SELF_DEFINITION_TEXT_CAP,
    SELF_FIT_DEFINITION_FIELD,
    SELF_FIT_TAG,
    SELF_GIST_CHECK_TAG,
    SELF_GIST_TAG,
    GIST_STATE_CURRENT,
    GIST_STATE_RETIRED,
    LedgerRow,
    LivedAnswer,
    LivedGistRetire,
    accept_gist_text,
    backfill_gist_entry_id,
    build_lived_gist_history_write,
    build_lived_gist_retire_write,
    current_gist,
    lived_answer_entry_id,
    lived_gist_concept_id,
    lived_gist_entry_id,
    mirrored_content,
    read_lived_gist_retires,
    parse_gist_check,
    resolve_gist_check,
    OpenLivedQuestion,
    ANATOMY_QUESTION_ID,
    BODY_QUESTION_ID,
    BODY_RUN_IDS_SQL,
    SELF_BODY_CONCEPT_ID,
    SELF_CONCEPT_ID,
    SELF_NOW_QUESTION_ID,
    SelfDefinition,
    build_lived_answer_history_write,
    build_self_definition_history_write,
    definition_retest,
    rendered_definition_run_id,
    shows_previous_definition,
    accept_fit_text,
    fit_source_hash,
    lived_answer_from_detail,
    lived_concept_id,
    needs_fit,
    with_fit_text,
    read_body_self_definition_count,
    read_latest_body_self_definition,
    read_current_lived_answers,
    valid_question_id,
    read_lived_answer,
    read_lived_answers_for_run,
    read_self_definition,
    read_self_question_mints,
    self_definition_from_detail,
    pinned_floor_overdue,
    read_disposition_naming,
    valid_naming_id,
)
from orion.curiosity.self_showing import (
    SHOWING_NOTE_RENDER_CHARS,
    ShowingReadout,
    check_showing_note_length,
    is_showing_question,
    showing_note_as_rendered,
    showing_readout_refs_for_run,
    showing_surface,
)
from orion.curiosity.self_showing_gather import gather_showing_readout
from orion.cognition.cortex_payload_extract import cortex_exec_failure_detail, cortex_payload_truncated, looks_like_error_text
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective
from orion.schemas.self_concept_history import SelfConceptHistoryV1
from orion.curiosity.self_now_gather import (
    SELF_NOW_ENTRY_IDS_SQL,
    first_story_start,
    gather_self_now,
    letter_still_to_come,
    newest_material_at,
)
from orion.curiosity.self_now_sitting import LANDED_SQL as SITTING_LANDED_SQL
from orion.curiosity.self_now_sitting import STORED
from orion.curiosity.self_now_sitting import (
    CLAIM_REREAD_SQL,
    DRAFT_REPLACEABLE_AFTER,
    FINISH_SITTING_SQL,
    INSERT_SITTING_START_SQL,
    LAST_ANSWERED_SQL,
    REARM_REREAD_SQL,
    REFUSED,
    REREAD_LOST_AFTER,
    REREAD_RETRY,
    REREAD_RUN_ENDED_SQL,
    WAITING_DRAFT_SQL,
    start_args,
)
from orion.personality.naming_check import check_naming
from orion.cognition.recall_query import cap_retrieval_query
from orion.curiosity.self_inquiry_prompt import (
    CurrentLivedGist,
    PreviousLivedAnswer,
    build_answer_fit_prompt,
    build_answer_gist_prompt,
    build_gist_check_prompt,
    build_self_inquiry_prompt,
    build_self_naming_prompt,
)
from orion.curiosity.shown import MORE as SHOWN_MORE, NORMAL as SHOWN_NORMAL, OFF as SHOWN_OFF, RunShown, shown_view
from orion.self_tests.never_touch import QUESTIONS as NEVER_TOUCHED, RunFacts, reason as never_touch_reason
from orion.self_tests.store import USUAL as USUAL_RUN, Draw
from orion.curiosity.self_question_pool import (
    SELECT_ALL_SQL,
    UPSERT_ASK_SQL,
    UPSERT_MINT_SQL,
    UPSERT_SEED_SQL,
    UPSERT_SKIP_SQL,
    is_self_now_question,
    is_voice_question,
    load_seed_questions,
    merge_seed_with_rows,
    rendered_lived_question_ids,
    passes_door,
    pick_question,
    self_now_eligible,
)
from orion.curiosity.wonder_mine import MEETINGS_SQL, STANDS_SQL, mine_from_rows, positions_open
from orion.curiosity.wonder_shown import stepping_back
from orion.curiosity.outreach_prompt import build_outreach_composition_prompt
from orion.curiosity.value import (
    ARM_REPLICA_ORDER,
    ARM_SELF_INQUIRY,
    ARM_VALUE_ORDER,
    YieldModel,
    build_yield_model,
    diff_snapshots,
    draw_offer_arm,
    revision_agreement,
    valid_confidence,
)
from orion.curiosity.study_material import (
    APPROVED_COUNT_SQL,
    APPROVED_SAMPLE_SQL,
    DEFAULT_CRYSTALLIZATION_SAMPLE,
    DEFAULT_RELATION_SAMPLE,
    DEFAULT_STREET_CAPTION_LOOKBACK_HOURS,
    DEFAULT_UNRESOLVED_LOOKBACK_HOURS,
    DEFAULT_UNRESOLVED_SAMPLE,
    RELATION_COUNT_SQL,
    RELATION_RESOLVABLE_SQL,
    RELATION_SAMPLE_SQL,
    STREET_CAPTION_FETCH_ROWS,
    STREET_CAPTIONS_RECENT_SQL,
    StudyMaterial,
    UNRESOLVED_RECENT_SQL,
    assemble_study_material,
    build_street_caption_cards,
    build_street_day_card,
    STREET_DAY_ROLLUP_SQL,
    build_unresolved_cards,
)
from orion.curiosity.attention_schema import (
    read_attended_priors,
    to_attention_schema as curiosity_to_attention_schema,
)
from orion.curiosity.worldview import (
    FindingConnectivity,
    TurnOutcome,
    WorldviewReader,
    WorldviewSnapshot,
    next_hop_n,
    read_finding_connectivity,
    read_hop_notes,
    read_run_footprint,
    COUNTS_CYPHER,
    LIVE_PRIORS_CYPHER,
    read_recent_runs,
    read_snapshot,
    read_turn_outcome,
)
from orion.llm.routes import FCC_LLAMACPP_MODEL_PREFIX, fcc_model_for_route
from orion.gpu_pool.client import LeaseUnavailable, durable_run_holder, validate_hold_ref
from orion.llm.resource_lease import GPU_LEASE_ROUTE
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.resource_admission import ResourceRequirementV1
from orion.journaler.schemas import JournalEntryWriteV1
from orion.curiosity.journal import (  # moved 2026-09-06; names unchanged for callers/tests
    INVESTIGATION_TAG,
    OUTREACH_TAG,
    _AUTHOR,
    _JOURNAL_SOURCE_KIND,
    build_investigation_journal_entry,
    format_evidence,
    format_footprint,
)
from orion.hub.chat_turn_idempotency import EFFECT_CHAT_TURN, FACT_SAVED_TURN, chat_turn_effect_done, chat_turn_fact, release_chat_turn_effect
from scripts import durable_chat_delivery
from orion.hub.chat_turn_path import CHAT_PATH_UNREADABLE, REFUSED_CLOSED, begin_durable_turn, shown_reply
from orion.hub.durable_chat_reply import SavedReply, attempt_run, run_with_text, saved_reply
from orion.hub.runtime_activity import get_runtime_activity
from orion.rest_mode.state import LLM_HOST
from orion.rest_mode.store import RestReader
from orion.schemas.attention_schema import ATTENTION_SCHEMA_CHANNEL, ATTENTION_SCHEMA_KIND, bind_correlation
from orion.schemas.durable_run import (
    CURIOSITY_TURN_REQUEST_CHANNEL,
    CURIOSITY_TURN_RESULT_KIND,
    DURABLE_RUN_STATE_CHANNEL,
    CuriosityMaterialBriefV1,
    CuriosityRunBriefV1,
    CuriosityTurnRequestV1,
    CuriosityTurnResultV1,
    DurableRunRequestV1,
    DurableRunStateV1,
)
from orion.curiosity.urgent_prompt import build_urgent_prompt
from orion.schemas.curiosity_urgent import CuriosityUrgentSeedV1
from orion.schemas.thought import refused_error
from orion.schemas.chat_turn_run import CHAT_ORION_TURN_TAG
from orion.schemas.orion_pursuit import unmarked_tag
from orion.schemas.orion_day import ORION_DAY_LETTER_SOURCE_TAG
from orion.schemas.session_roundup_run import SESSION_ROUNDUP_TAG
from orion.schemas.orion_pr_fix_run import ORION_PR_FIX_TAG
from orion.schemas.curiosity_focus import FOCUS_QUESTION_MAX_CHARS, CuriosityFocusAnchorV1
from orion.schemas.personality import (
    PERSONALITY_NAMING_KIND,
    DispositionNamingPacketV1,
    DispositionNamingV1,
    PersonalityCueV1,
)

# RPC source name on the pool ``status`` reads Hub makes for a carried hold ref (stage 4.4).
GPU_LEASE_STATUS_SOURCE = "orion-hub"

logger = logging.getLogger("orion-hub.curiosity_investigation")


# Durable turns served on this seam that are NOT curiosity runs: a consult reply to Claude
# (consult.orion_turn, source "consult_orion_turn:<turn>"), Prime's day letter
# (orion_day.letter, living Prime Part 3), the hourly session round-up (session_roundup.orion_turn,
# source "session_roundup:<round>"), and durable Hub chat turns (chat.orion_turn, source "chat").
# Their reads are not framed as a curiosity run's.
NON_CURIOSITY_TURN_SOURCES: tuple[str, ...] = (
    "consult_orion_turn",
    ORION_DAY_LETTER_SOURCE_TAG,
    SESSION_ROUNDUP_TAG,
    ORION_PR_FIX_TAG,
    CHAT_ORION_TURN_TAG,
)


def is_non_curiosity_turn_source(source: Any) -> bool:
    return str(source or "").startswith(NON_CURIOSITY_TURN_SOURCES)


def is_session_roundup_turn_source(source: Any) -> bool:
    """True for a session round-up turn (source "session_roundup" or "session_roundup:<round>")."""
    text = str(source or "")
    return text == SESSION_ROUNDUP_TAG or text.startswith(SESSION_ROUNDUP_TAG + ":")

JOURNAL_WRITE_CHANNEL = "orion:journal:write"
# Upper bound on the attention-surface graph read that precedes the journal
# write (see _publish_attention_schema). Above the reader's 5s socket_timeout
# so a merely slow read completes; below the ~10s a dead host would cost.
ATTENTION_SCHEMA_GRAPH_READ_TIMEOUT_SEC = 6.0
# The kickoff's "today so far" chronicle read: one deadline for both GETs. Short, because
# the line is optional and the kickoff must not wait on it.
TEMPORAL_SELF_FACT_TIMEOUT_SEC = 1.5
# How long a finished harness-turn result is served to a re-issued request for
# the same run_id (a runner that restarted mid-turn asks again). One hour
# covers the longest turn plus the runner's own RPC timeout.
TURN_RESULT_CACHE_SEC = 3600.0
# The most one comparison of Orion's last known words may hold up a run (WAY_ROUND_CHANGES_ENABLED).
MIND_CHANGE_TIMEOUT_SEC = 30.0
# A chat reply Hub published is stored by orion-sql-writer a moment later. How long a retry waits for that row.
SAVED_REPLY_WAIT_SEC = 20.0
SAVED_REPLY_POLL_SEC = 2.0
# How far back the spend log's scored tests feed learning yield. Matches the
# curiosity lifecycle tables' 90-day window (curiosity_run_store.py).
SPEND_HISTORY_DAYS = 90.0

# Cooldown/daily-count state lives in Redis, not in the process. Review finding
# 2026-08-26: both were plain instance fields, so every Hub restart reset the
# cooldown to "never" and the daily counter to 0 -- demonstrated live, six
# consecutive restarts produced six journal entries against a configured cap of
# 3/day with 4h between. A redeploy is not a licence to investigate again.
_COOLDOWN_KEY = "orion:curiosity:last_investigation_at"
_DAILY_COUNT_KEY_PREFIX = "orion:curiosity:count:"

# The id of the run whose `:TurnOutcome` the NEXT run should open on.
#
# Keyed on the run rather than read as "the newest TurnOutcome in the graph",
# and that distinction is load-bearing: reading the newest would silently
# re-open a note from two runs ago every time a turn died before writing its
# own, which is exactly the case whose safe default (a cold menu) this design
# depends on. Redis, not process state, for the same restart reason as above.
_LAST_RUN_KEY = "orion:curiosity:last_run_id"
_STATE_TTL_SEC = 172800

# The fit hop (orion/curiosity/self_inquiry.py, SELF_FIT_TAG). One Redis hash
# per run: field = "definition" or a lived question_id, value = Orion's own
# shorter version. Written inside the turn (under the run's GPU hold), read at
# mirror time, which on the durable path is a later event in this process or a
# restarted one. TTL is the state TTL: a mirror never lands days later.
_SELF_FIT_KEY_PREFIX = "orion:curiosity:self_fit:"
# Motor time per hop. A rewrite of one paragraph is well under this. Under a GPU
# hold the hop's turn limit is this PLUS the finalize reserve, because
# `_generate` gives the motor the limit minus that reserve.
SELF_FIT_TIMEOUT_SEC = 300.0
# Under a GPU hold: skip the hop when the motor would get less than this before
# the hold ends, and end the hop this long before the hold so the reply lands.
SELF_FIT_MIN_TIMEOUT_SEC = 60.0
SELF_FIT_DEADLINE_MARGIN_SEC = 30.0
# A run writes one definition or one lived answer; an investigation run can
# revise a few. Bounded so a run that revised many cannot hold the GPU long:
# all hops of one turn also share SELF_FIT_TOTAL_SEC of wall time.
SELF_FIT_MAX_PER_RUN = 3
SELF_FIT_TOTAL_SEC = 900.0
# The gist hop (spec 2026-12-02-lived-answers-gist-and-relevance-design.md, section 2) stores its
# result in the same per-run hash as the fits, field "gist:<question_id>", tied to the answer text.
SELF_GIST_FIELD_PREFIX = "gist:"
# question_id -> epoch of its last catch-up attempt, so a question whose gist keeps being refused
# does not take every run's catch-up slot.
_SELF_GIST_CATCH_UP_KEY = "orion:curiosity:self_gist:catch_up_tried"


def _unless_placeholder(value: str) -> str:
    """"" for a MERGE placeholder copied unchanged ("<why ...>"), else the value."""
    text = str(value or "").strip()
    return "" if text.startswith("<") and text.endswith(">") else text

# Urgent runs (start_urgent). One open run per incident, held by an NX key the
# must-deliver reporter releases when the run ends; the incident hash is what
# the Hub urgent list and the reporter read back.
URGENT_OPEN_KEY_PREFIX = "orion:curiosity:urgent:open:"
URGENT_INCIDENTS_KEY = "orion:curiosity:urgent:incidents"
URGENT_INCIDENTS_MAX = 50
# Past the overall urgent deadline, so the key outlives the run's own watchdog.
URGENT_OPEN_KEY_GRACE_SEC = 600
URGENT_PG_ROLE_CHECK_SEC = 5.0


def urgent_open_key(incident_id: str) -> str:
    return f"{URGENT_OPEN_KEY_PREFIX}{incident_id}"


def _urgent_requested_ts(value: Any) -> float:
    """Epoch seconds for an incident's `requested_at` (naive = UTC); -inf when unreadable."""
    try:
        stamp = datetime.fromisoformat(str(value or ""))
    except ValueError:
        return float("-inf")
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.timestamp()

# The self-inquiry line (orion/curiosity/self_inquiry.py) keeps ITS OWN
# cooldown, daily counter and continuation key, so its budget is separate
# from the investigation budget and neither line's run consumes the other's
# slot. Same Redis, same TTLs, same restart reasoning as the keys above.
_SELF_COOLDOWN_KEY = "orion:curiosity:self:last_inquiry_at"
_SELF_DAILY_COUNT_KEY_PREFIX = "orion:curiosity:self:count:"
_SELF_LAST_RUN_KEY = "orion:curiosity:self:last_run_id"
# The naming branch of the self-inquiry line (Orion names their own dispositions; spec
# docs/superpowers/specs/2026-10-17-personality-orion-names-dispositions-design.md). Its own
# daily counter (a naming run also counts as one self-inquiry run), and the packet each naming
# run was shown -- kept so the durable completion event, which may arrive hours later or after
# a Hub restart, can check the answer against exactly what Orion saw.
_SELF_NAMING_DAILY_COUNT_KEY_PREFIX = "orion:curiosity:self_naming:count:"
_SELF_NAMING_PACKET_KEY_PREFIX = "orion:curiosity:self_naming:packet:"
_SELF_NAMING_PACKET_TTL_SEC = 7 * 86400
PERSONALITY_NAMING_CHANNEL = "orion:personality:naming"
NAMING_NEXT_PATH = "/personality/naming/next"
NAMING_FETCH_TIMEOUT_SEC = 3.0
_SELF_RECENT_FAMILIES_KEY = "orion:curiosity:self:recent_families"
_SELF_RECENT_FAMILIES_MAX = 12

# The self-sense eval line: the daily fixed-question identity check
# (orion/evals/self_sense_runner.py, orion/schemas/self_sense.py), previously
# only run by hand (`make eval-self-sense`) and dark for 9+ days before this.
# A THIRD line in the same loop, own budget, no graph write and no new
# grants -- it only reads `self_concept_history` / publishes
# `self_sense_eval_log` rows, both already granted (PR #2183 / #2171).
LINE_SELF_SENSE_EVAL = "self_sense_eval"
_SELF_SENSE_EVAL_TAG = "self_sense_eval"
_SENSE_EVAL_COOLDOWN_KEY = "orion:curiosity:self_sense_eval:last_run_at"
_SENSE_EVAL_DAILY_COUNT_KEY_PREFIX = "orion:curiosity:self_sense_eval:count:"
_SENSE_EVAL_LAST_RUN_KEY = "orion:curiosity:self_sense_eval:last_run_id"

# The channel Hub mirrors a run's `:SelfDefinition` into. Registered in
# orion/bus/channels.yaml; orion-sql-writer subscribes.
SELF_CONCEPT_HISTORY_WRITE_CHANNEL = "orion:self_concept:history:write"
SELF_CONCEPT_HISTORY_WRITE_KIND = "self_concept.history.write.v1"
SELF_CONCEPT_ENTRY_EXISTS_SQL = "SELECT 1 FROM self_concept_history WHERE entry_id = $1"
SELF_CONCEPT_CONTENT_SQL = "SELECT content FROM self_concept_history WHERE entry_id = $1"
# Newest row per concept id: the current answer of each pinned question, and the newest row of
# each gist lineage (the pairing rule only ever reads the newest gist row).
LIVED_NEWEST_ROWS_SQL = (
    "SELECT DISTINCT ON (concept_id) concept_id, entry_id, content, evidence_refs, created_at "
    "FROM self_concept_history WHERE concept_id = ANY($1::text[]) "
    "ORDER BY concept_id, created_at DESC, version DESC"
)
SELF_CONCEPT_VERSION_SQL = (
    "SELECT COALESCE(MAX(version), 0) + 1 FROM self_concept_history WHERE concept_id = $1"
)
_SELF_NOW_RUN_IDS_KEY = "orion:curiosity:self_now:run_ids"
# A "Who am I now?" turn (orion/cognition/verbs/self_now_turn.yaml). The longest reply is a 1,200-character answer or a list
# of record numbers.
SELF_NOW_VERB = "self_now_turn"
SELF_NOW_MAX_TOKENS = 2000
SELF_NOW_ASK_TIMEOUT_SEC = 580.0
SELF_NOW_MIN_ASK_SEC = 30.0
WONDER_ORPHAN_DURABLE_MIN, WONDER_ORPHAN_IN_PROCESS_MIN = 390, 30  # when an open sitting nobody runs is called failed
# One attempt: up to 5 turns of at most 580 s, and the rivals. A retry runs only when a whole attempt fits before the 6 h deadline.
# With curiosity's 8,840 s none could after 3.5 h of waiting, and a sitting lost its position that way (2026-12-31).
WONDER_ATTEMPT_SEC = 3600.0
WONDER_JUNIPER_QUIET_SEC = 300.0  # no wonder turn starts within 5 minutes of a message from Juniper
SELF_NOW_LANDED_POLLS = 40
# Under REREAD_LOST_AFTER, so a second reading that found no seat has ended before the next one is sent.
SELF_NOW_REREAD_DEADLINE_SEC = 4 * 3600.0
PREVIOUS_LIVED_SQL = (
    "SELECT version, created_at, content, evidence_refs "
    "FROM self_concept_history WHERE concept_id = $1 "
    "ORDER BY created_at DESC LIMIT 1"
)


_WONDER_COOLDOWN_KEY = "orion:curiosity:wonder:cooldown"
_WONDER_DAILY_COUNT_KEY_PREFIX = "orion:curiosity:wonder:daily:"
_WONDER_LAST_RUN_KEY = "orion:curiosity:wonder:last"


def _line_keys(line: str) -> tuple[str, str, str]:
    """(cooldown key, daily-count key prefix, last-run key) for a line."""
    if line == LINE_SELF_INQUIRY:
        return _SELF_COOLDOWN_KEY, _SELF_DAILY_COUNT_KEY_PREFIX, _SELF_LAST_RUN_KEY
    if line == LINE_WONDER:
        return _WONDER_COOLDOWN_KEY, _WONDER_DAILY_COUNT_KEY_PREFIX, _WONDER_LAST_RUN_KEY
    if line == LINE_SELF_SENSE_EVAL:
        return (
            _SENSE_EVAL_COOLDOWN_KEY,
            _SENSE_EVAL_DAILY_COUNT_KEY_PREFIX,
            _SENSE_EVAL_LAST_RUN_KEY,
        )
    return _COOLDOWN_KEY, _DAILY_COUNT_KEY_PREFIX, _LAST_RUN_KEY


def _standing_question_from_view(view) -> str | None:
    """What a world-curiosity run is still asking: the note the last run asked
    itself to keep pulling on. None at a fresh kickoff (Orion has not chosen a
    question yet), and recall then falls back to the Mind appraisal."""
    outcome = getattr(view, "continuation", None)
    if outcome is None or not getattr(outcome, "continue_line", False):
        return None
    return cap_retrieval_query(getattr(outcome, "continue_note", None))


def _investigation_subject_from_view(view) -> str:
    """Claim is unset at kickoff: Orion has not chosen yet. Continuation note
    is only the note the last run asked itself to keep pulling on."""
    continue_note = None
    outcome = getattr(view, "continuation", None)
    if outcome is not None and getattr(outcome, "continue_line", False):
        continue_note = str(getattr(outcome, "continue_note", "") or "").strip() or None
    return build_investigation_subject(claim=None, continue_note=continue_note)

# The turn has to show evidence it actually went and looked. `harness_step_count`
# is already on the final frame (orion/hub/turn_orchestrator.py) and costs
# nothing to read.
#
# THIS IS THE LOAD-BEARING GATE OF THE WHOLE FEATURE. The prompt asks Orion to
# only say what a lookup supports, but a prompt is an instruction, not a
# mechanism: a turn that called no tools and simply wrote four fluent paragraphs
# from parametric knowledge produces a perfectly well-formed `llm_response` and,
# without this check, lands in the journal byte-for-byte indistinguishable from
# a real investigation. That is AGENTS.md 0A's no-empty-shell-cognition clause
# verbatim -- "if Orion says it remembered or reflected, there must be
# inspectable evidence for that claim."
#
# 3 rather than 1: a turn that merely answers takes a step or two on its own.
# The first real live investigation reached 29 steps with Read and ToolSearch,
# so this bar is far below a genuine run and only excludes the degenerate case.
MIN_HARNESS_STEPS = 3

# Does the read-only role the FCC sandbox connects as actually exist? Checked
# through Hub's OWN pool, which connects as a different (privileged) user, so
# this is a real independent check and not the credential validating itself.
PG_ROLE_EXISTS_SQL = "SELECT 1 FROM pg_roles WHERE rolname = $1"

_RUN_ID_RE = re.compile(r"^[0-9a-f]{6,32}$")


async def prior_drift_preamble(reader: Optional[WorldviewReader], request: CuriosityTurnRequestV1) -> str:
    """Empty unless an offered prior moved since the brief was built. One RO
    read of current prior state; never raises into the turn.

    Exactly one log line per call, whatever the outcome. Before this, the
    no-drift and skip paths were silent, so "the check ran and nothing had
    moved" was indistinguishable from "the check never ran" -- live
    2026-10-13 a whole investigation went into proving which one it was.
    """
    if reader is None:
        logger.info("curiosity_prior_drift_skipped run=%s attempt=%s reason=reader_missing",
                    request.run_id, request.attempt)
        return ""
    if "prior_id: " not in request.prompt:
        logger.info("curiosity_prior_drift_skipped run=%s attempt=%s reason=no_prior_in_prompt",
                    request.run_id, request.attempt)
        return ""
    offered = offered_priors_in_prompt(request.prompt)
    if not offered:
        if "[confidence=" in request.prompt:
            # A menu line is printed but none parse: `Prior.preview`'s format
            # and `_OFFERED_PRIOR_RE` drifted apart, and drift can never be seen.
            logger.warning("curiosity_prior_drift_skipped run=%s attempt=%s reason=no_priors_parsed",
                           request.run_id, request.attempt)
        else:
            # Healthy: `prior_id:` lines from sections that are not an offer
            # menu (recently settled priors, Orion's Day corrections).
            logger.info("curiosity_prior_drift_skipped run=%s attempt=%s reason=no_offered_priors",
                        request.run_id, request.attempt)
        return ""
    try:
        states = await asyncio.to_thread(read_prior_states, reader)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_prior_drift_read_failed run=%s err=%s", request.run_id, exc)
        return ""
    if states is None:
        logger.info("curiosity_prior_drift_unknown run=%s -- prior state unreadable", request.run_id)
        return ""
    drift = build_prior_drift_preamble(request.prompt, states, attempt=request.attempt)
    if drift:
        logger.info(
            "curiosity_prior_drift_preamble run=%s attempt=%s offered=%s moved=%s",
            request.run_id, request.attempt, len(offered), drift.count("  - prior_id: "),
        )
    else:
        logger.info(
            "curiosity_prior_drift_checked run=%s attempt=%s offered=%s moved=0",
            request.run_id, request.attempt, len(offered),
        )
    return drift


@dataclass(frozen=True)
class SchedulingGateInputs:
    """The CHEAP gates -- everything decidable without reading the corpus."""

    enabled: bool
    seconds_since_last: Optional[float]
    min_cooldown_sec: float
    done_today: int
    daily_cap: int
    # Hour of day in the OPERATOR'S zone, not UTC -- the same zone the daily
    # counter is keyed on. None means "no window configured", which is the
    # pre-window behaviour exactly.
    local_hour: Optional[int] = None
    window_start_hour: int = 0
    window_end_hour: int = 0
    # The rest drive (scripts/rest_drive_reader.py): the longer cooldown kept
    # while Orion is tired, or None when the drive is not `due`, unknown, or
    # switched off -- None is exactly the behaviour before the drive existed.
    rest_drive_cooldown_sec: Optional[float] = None
    # Arousal (scripts/arousal_reader.py, Temporal Self R3). `arousal_level` is a fresh
    # "engaged" / "idle" / "strained", or None when unknown or this line's flag is off --
    # None is exactly the behaviour before arousal existed. `arousal_engaged_cooldown_sec` is
    # the stretched cooldown kept while Juniper is talking (investigation line; strain does
    # not hold that line -- its body-economy bid does); `arousal_idle_only` makes the line run
    # only at `idle`, so engaged and strained both hold it (self-inquiry). The daily cap, the
    # hour window and `enabled` never read any of it.
    arousal_level: Optional[str] = None
    arousal_engaged_cooldown_sec: Optional[float] = None
    arousal_idle_only: bool = False


def window_is_configured(start_hour: int, end_hour: int) -> bool:
    """Is a waking window actually in force?

    `start == end` disables it, and so does EITHER BEING NEGATIVE -- matching
    `orion.quiet_hours.in_quiet_hours`, the rule of the sibling hour-pair setting in
    this same service whose `.env_example` documents "equal values or -1 disable it".
    Two hour-pair configs of opposite polarity now sit in the same `.env`; an
    operator copying the adjacent convention must not get a live, wrong window.
    """
    return start_hour >= 0 and end_hour >= 0 and start_hour != end_hour


def window_seconds(start_hour: int, end_hour: int) -> int:
    """Length of the waking window, handling a window that spans midnight.

    A disabled window is the whole day rather than none of it -- `paced_cooldown_sec`
    never divides by this when disabled, but returning 0 here would make the two
    functions disagree about what "disabled" means.
    """
    if not window_is_configured(start_hour, end_hour):
        return 24 * 3600
    if start_hour < end_hour:
        return (end_hour - start_hour) * 3600
    return (24 - start_hour + end_hour) * 3600


def in_window(hour: int, start_hour: int, end_hour: int) -> bool:
    """Is `hour` inside [start, end)? A disabled window admits every hour.

    DELEGATES THE SHAPE to `orion.quiet_hours.in_quiet_hours`, which is the
    identical half-open wrap-midnight computation, and already had the negative-hour guard this one had dropped. Only the polarity
    differs -- that one names hours to avoid, this one names hours to use -- so
    the disable case is handled here and the arithmetic is not written twice.

    Hour granularity: a run may still START at 21:59 in an 08-22 window and
    finish after it closes. The window bounds when a turn may begin, not when
    it must be over.
    """
    if not window_is_configured(start_hour, end_hour):
        return True
    return in_quiet_hours(hour, start_hour, end_hour)


def paced_cooldown_sec(
    *, min_cooldown_sec: float, daily_cap: int, start_hour: int, end_hour: int
) -> float:
    """How far apart runs should actually be.

    THE DAILY CAP WAS A BUDGET AND NEVER A PACE, and that is what put every one
    of Juniper's six runs between 00:48 and 02:57 on 2026-08-28 -- the counter
    is keyed on the local date, so the cap frees at local midnight, and the loop
    then spends the whole day's budget as fast as the cooldown allows. With the
    cooldown stamped at turn START and a turn taking ~20 minutes, a 30-minute
    cooldown is about ten minutes of rest. Six runs, three hours, all of them
    while she was asleep, then twenty hours of `blocked reason=daily_cap`.

    Spreading the budget over the window is therefore DERIVED rather than
    configured: one knob (`daily_cap`) sets both how much Orion thinks and how
    often, and raising the cap cannot silently re-create the 3am cluster.

    `min_cooldown_sec` stays as a FLOOR. A large cap divided by a short window
    would otherwise produce a spacing shorter than a turn takes, which the run
    lock would then serialise into exactly the greedy back-to-back behaviour
    this function exists to remove.

    TWO LIMITS, BOTH DELIBERATE AND NEITHER FREE.

    `daily_cap <= 0` means "no cap", and with no cap there is no budget to
    spread -- pacing falls back to the floor alone, so `DAILY_CAP=-1` inside an
    08-22 window is up to 28 runs a day at 30-minute spacing. The window still
    keeps them out of the small hours; it is the cap that makes them rare.

    Spacing is measured from the LAST RUN, not anchored to window open, so a day
    that starts late ends early: a first run at 15:00 with cap 6 and 2h20m
    spacing fires three times before 22:00 and strands the other three. That is
    the accepted trade -- anchoring to window open would mean either a burst at
    08:00 to catch up, which is the clustering this function removes, or a
    schedule that ignores how long turns actually take.
    """
    if daily_cap <= 0 or not window_is_configured(start_hour, end_hour):
        # NO WINDOW MEANS NO PACING, not pacing derived from a 24-hour day.
        # Deriving here would change the gap between runs for every deployment
        # that never asked for a window -- caught by
        # `test_the_daily_cap_survives_a_restart`, which builds a loop with a
        # zero cooldown and expects three ticks back to back.
        return min_cooldown_sec
    spread = window_seconds(start_hour, end_hour) / daily_cap
    return max(min_cooldown_sec, spread)


@dataclass(frozen=True)
class SignalGateInputs:
    """The gates that need the stores, checked only after the cheap ones pass.

    Note what is NOT here: there is no "already investigated this" gate,
    because there is no longer a subject for code to compare. Orion is shown
    what it has settled and may repeat itself if it wants to -- that is its
    call, not a lock."""

    has_material: bool
    # Could not read the stores at all. Distinct from "nothing there" on
    # purpose -- see `signal_block_reason`.
    stores_unavailable: bool = False
    # The asyncpg pool does not exist YET. Distinct from `stores_unavailable`
    # for the same reason that one is distinct from "nothing there": Hub builds
    # `app.state.memory_pg_pool` during startup, and this loop's first tick
    # fires immediately when it starts. Measured live on the first real deploy
    # 2026-08-26: the tick blocked at 06:28:12,044 and `memory_pg_pool_ready`
    # logged at 06:28:12,183 -- a 139 MILLISECOND race, self-healing on the
    # next tick 300s later.
    stores_not_ready: bool = False


REST_DRIVE_BLOCK_REASON = "rest_drive_cooldown"
# Earlier investigation briefs still waiting for a GPU hold: a brief admitted
# behind a backlog is built now and read hours later (live 2026-10-09: seven
# briefs, 8-12 h in the queue). Checked on scheduled ticks only.
QUEUE_BACKLOG_BLOCK_REASON = "queue_backlog"
# Investigation-line runs orion-durable-runs accepted and has not yet admitted
# (no `run.admitted` event) or finished. Read-only, through Hub's own pool; the
# table is orion-durable-runs' run registry (`orion/durable_runs/registry_store.py`).
# 24 h bound: a registry row that never terminated (a crashed runner) must not
# block the line forever -- it stops counting after a day.
# Deliberately NOT counted: a run admitted once and re-queued for a retry, and
# self-inquiry briefs. Both still read a frozen brief; the turn-start drift
# block (`prior_drift_preamble`) is what corrects those.
QUEUED_INVESTIGATIONS_SQL = (
    "SELECT count(*) FROM durable_admission_runs r "
    "WHERE r.request->>'workflow' = 'curiosity.investigate' "
    "AND COALESCE(r.request->'brief'->>'line', 'investigate') = 'investigate' "
    "AND COALESCE(r.request->'brief'->>'urgent', '') = '' "
    "AND r.terminal IS NULL "
    "AND r.control IS DISTINCT FROM 'cancelled' "
    "AND r.created_at > now() - interval '24 hours' "
    "AND NOT EXISTS (SELECT 1 FROM durable_resource_events e "
    "WHERE e.run_id = r.run_id AND e.event = 'run.admitted')"
)
# A self-inquiry run that was accepted and has not ended: waiting for a GPU hold, or running. `_run_lock` covers only the kickoff.
# orion-durable-runs touches `updated_at` each time it takes a run up, and a turn ends within 8840 s, so a row it has not touched for
# 3 hours is dead and must not hold the phrase.
OPEN_SELF_INQUIRY_SQL = (
    "SELECT r.run_id FROM durable_admission_runs r "
    "WHERE r.request->>'workflow' = 'curiosity.investigate' "
    f"AND r.request->'brief'->>'line' = '{LINE_SELF_INQUIRY}' "
    "AND r.terminal IS NULL "
    "AND r.control IS DISTINCT FROM 'cancelled' "
    "AND r.created_at > now() - interval '24 hours' "
    "AND r.updated_at > now() - interval '3 hours' LIMIT 1"
)
# Reasons an operator's forced run overrides: pacing, never "can this work".
# Arousal's holds are pacing too: an operator asking for a run on purpose has made that call.
FORCE_OVERRIDABLE_REASONS = frozenset({
    "cooldown", "daily_cap", "outside_window", REST_DRIVE_BLOCK_REASON,
    AROUSAL_STRAINED_REASON, AROUSAL_ENGAGED_REASON, AROUSAL_ENGAGED_COOLDOWN_REASON,
})


# The only holds a run may skip without the operator's `force`: the line's own pace. Everything about the body, the
# hour and the machine still holds it. A question carried into `tick` stops here. Juniper's chat phrase may also skip
# "in conversation" (`CHAT_FORCE_REASONS`).
PACING_ONLY_REASONS = frozenset({"cooldown", "daily_cap"})

# "Reflect on yourself" in chat. Juniper's decisions: it may skip the line's pacing (2026-10-30) and the "in
# conversation" hold (2026-12-24), because typing it is itself a turn with Orion, so that hold would refuse nearly
# every request. Strain, tiredness and the time window still hold it.
CHAT_FORCE_REASONS = PACING_ONLY_REASONS | {AROUSAL_ENGAGED_REASON}


def scheduling_block_reason(
    inp: SchedulingGateInputs, *, ignore: frozenset = frozenset()
) -> Optional[str]:
    """First scheduling reason this tick must not investigate, or None.

    `ignore`: holds this run may skip. They are left out BEFORE the check, so the answer is the
    first hold that is left. Dropping one answer afterwards also dropped every hold behind it: at
    the daily cap, a run that may skip only `daily_cap` skipped the window, tiredness and arousal
    too. `disabled` can never be ignored.

    Checked BEFORE anything else is read. With the cheap gates first, the
    Postgres samples, the graph reads and the ACL round trip happen at most
    once per cooldown window instead of once per tick."""
    if not inp.enabled:
        return "disabled"
    if "daily_cap" not in ignore and inp.daily_cap >= 0 and inp.done_today >= inp.daily_cap:
        return "daily_cap"
    # BEFORE the cooldown, so the reason logged through the night is the true
    # one. Ordered after `daily_cap` because a spent budget is the more
    # informative state when both are true.
    if "outside_window" not in ignore and inp.local_hour is not None and not in_window(
        inp.local_hour, inp.window_start_hour, inp.window_end_hour
    ):
        return "outside_window"
    if (
        "cooldown" not in ignore
        and inp.seconds_since_last is not None
        and inp.seconds_since_last < inp.min_cooldown_sec
    ):
        return "cooldown"
    # After `cooldown`, so this names only the stretch tiredness added: the
    # plain cooldown has already passed (or this run may skip it), the tired one has not.
    if (
        REST_DRIVE_BLOCK_REASON not in ignore
        and inp.rest_drive_cooldown_sec is not None
        and inp.seconds_since_last is not None
        and inp.seconds_since_last < inp.rest_drive_cooldown_sec
    ):
        return REST_DRIVE_BLOCK_REASON
    # Arousal, last: it only ever adds a hold after every pacing gate has passed, so the
    # reason names exactly what arousal blocked. Unknown (None) skips all of it.
    # Strain no longer holds the investigation line (retired 2026-11-07): those runs obey
    # their body-economy bid in durable-runs (ORION_PHYSIOLOGY_BID_CURIOSITY_INVESTIGATE=on,
    # #3010), which is what decides now. Self-inquiry (idle-only) still runs only at idle,
    # so strained and engaged both hold it; its family's bid does not bind yet.
    if AROUSAL_STRAINED_REASON not in ignore and inp.arousal_idle_only and inp.arousal_level == "strained":
        return AROUSAL_STRAINED_REASON
    if AROUSAL_ENGAGED_REASON not in ignore and inp.arousal_idle_only and inp.arousal_level == "engaged":
        return AROUSAL_ENGAGED_REASON
    if (
        AROUSAL_ENGAGED_COOLDOWN_REASON not in ignore
        and inp.arousal_level == "engaged"
        and inp.arousal_engaged_cooldown_sec is not None
        and inp.seconds_since_last is not None
        and inp.seconds_since_last < inp.arousal_engaged_cooldown_sec
    ):
        return AROUSAL_ENGAGED_COOLDOWN_REASON
    return None


# Holds only a run that carries its own question can meet. The run would otherwise start without the
# question it exists for, or ask it a second time.
CARRY_NOT_RECORDED_REASON = "question_not_recorded"
CARRY_ALREADY_ASKED_REASON = "question_already_asked"
# The kickoff could not leave Hub at all (no bus).
CARRY_NOT_SENT_REASON = "run_not_sent"


@dataclass(frozen=True)
class CarriedRunResult:
    """What became of a run asked for with `tick(carry=...)`.

    `started`: the run was accepted (or, without cortex, its turn is already over, well or badly).
    `unconfirmed`: it was handed over and no receipt came back, so it may be running. Asking again
    never starts a second one; after ten minutes, if orion-durable-runs has no such run, it starts
    the first. `held`: nothing started and nothing was spent; `hold` names what stopped it."""

    state: Literal["started", "unconfirmed", "held"]
    run_id: Optional[str] = None
    hold: Optional[str] = None
    # Only with CARRY_ALREADY_ASKED_REASON: the earlier run that has this question, if one took it.
    earlier_run_id: Optional[str] = None


@dataclass
class _CarriedRun:
    """One carried question on its way through a tick."""

    question: CarriedQuestion
    run_id: Optional[str] = None
    claimed: Optional[Callable[[str], Awaitable[None]]] = None
    focus: Optional[FocusRow] = None
    claim_tried: bool = False
    # The budget was stamped, with the cooldown stamp it replaced: given back if no run comes of it.
    spent: bool = False
    counted: bool = False  # the daily count in Redis really went up
    previous_stamp: Optional[str] = None
    previous_in_process: tuple[Optional[float], int] = (None, 0)
    # From here the run may exist, so `tick` no longer gives back its question or its slot.
    handed_over: bool = False
    unconfirmed: bool = False
    earlier_run_id: Optional[str] = None

    def result(self, reason: Optional[str]) -> CarriedRunResult:
        if self.handed_over:
            return CarriedRunResult("unconfirmed" if self.unconfirmed else "started", run_id=self.run_id)
        return CarriedRunResult("held", hold=reason or CARRY_NOT_SENT_REASON, earlier_run_id=self.earlier_run_id)


def signal_block_reason(inp: SignalGateInputs) -> Optional[str]:
    """First corpus-derived reason this tick must not investigate, or None."""
    if inp.stores_not_ready:
        # NOT `stores_unavailable`, and the difference is the whole point of
        # this branch. An unreadable store is a fault; a store that has not
        # finished starting is a 139ms race the next tick fixes by itself. Both
        # used to log the same WARNING, which meant that warning fired on EVERY
        # Hub restart -- and a line that always fires on restart is a line
        # everyone learns to scroll past. That is precisely how the 21h vision
        # blackout stayed invisible. The caller escalates this to WARNING if it
        # persists past one tick, so a pool that never arrives is still loud.
        return "stores_not_ready"
    if inp.stores_unavailable:
        # A BROKEN QUERY OR AN ABSENT POOL, not an empty mind. These must never
        # be the same state: an unreadable store and a mind with nothing in it
        # are indistinguishable otherwise, and the only symptom of the former
        # would be an absence of journal entries -- which is also what a quiet
        # stretch looks like. Same shape as the 21h vision blackout.
        return "stores_unavailable"
    if not inp.has_material:
        return "no_approved_material"
    return None








# In-process only: `execute_unified_turn` turns it into the harness request's
# `reply_budget_sec`. A monotonic stamp, so it never leaves this process.
REPLY_DEADLINE_PAYLOAD_KEY = "harness_reply_deadline_monotonic"


def held_turn_fcc_budget_sec(turn_timeout_sec: float, reserve_sec: float) -> float:
    """The motor's budget for a held turn: the turn's limit minus the finalize reserve.

    An upper bound only: `_generate` also sends the reserve (`harness_finalize_reserve_sec`), and
    `turn_orchestrator._held_turn_budgets` takes it again from the time really left when the motor
    starts, after the pre-turn appraisal and the thought (issue #4126).

    durable-runs stops the attempt and releases the run's GPU hold at the turn's limit
    (`brief.timeout_sec`), and Hub stops waiting at the same limit. A motor given the
    whole limit is still running when the hold goes, so finalize's LLM calls fail with
    `hold_not_granted:released` and the draft is thrown away (run a153451fe423). A
    reserve that would leave the motor nothing is ignored rather than starving it."""
    turn = float(turn_timeout_sec)
    budget = turn - max(0.0, float(reserve_sec))
    if budget > 0:
        return budget
    if reserve_sec > 0:
        logger.warning(
            "curiosity_held_turn_reserve_exceeds_turn turn_sec=%.0f reserve_sec=%.0f -- motor gets the whole "
            "turn; finalize will be cut at the reply deadline and the draft returned", turn, reserve_sec,
        )
    return turn


def salvage_urgent_draft(frame: Any) -> str:
    """Orion's unfinalized draft from a `turn_error` frame (`partial_draft`), or "".
    A context-overflow frame's draft is not Orion's answer and is never salvaged."""
    if not isinstance(frame, dict) or frame.get("context_overflow"):
        return ""
    draft = str(frame.get("partial_draft") or "").strip()
    from orion.fcc.context_budget import is_context_overflow_text

    return "" if is_context_overflow_text(draft) else draft


def _chat_turn_payload(
    *, source: str, mode: str | None, fcc_model_label: str | None, user_id: str | None,
    surface_context: Mapping[str, Any] | None, attachments: Sequence[Any] | None, history_source: str | None,
    turn_origin: str | None,
) -> dict[str, Any]:
    """The unified-turn payload of a durable chat turn: what the page sent, as far as the turn reads it."""
    payload: dict[str, Any] = {"mode": str(mode or "orion").strip().lower() or "orion", "source": source}
    for key, value in (("fcc_model_label", fcc_model_label), ("user_id", user_id),
                       ("chat_history_source", history_source), ("turn_origin", turn_origin)):
        if value:
            payload[key] = value
    if surface_context:
        payload["surface_context"] = dict(surface_context)
    if attachments:
        payload["attachments"] = [
            a.model_dump(mode="json") if hasattr(a, "model_dump") else dict(a) for a in attachments]
    return payload


def _turn_payload(source: str, fcc_model_label: Optional[str]) -> dict:
    """The unified-turn payload for one curiosity turn.

    `no_write` because the journal entry is this loop's sole persistence path,
    so the turn must not also land as an untagged chat row.

    `fcc_model_label` is OMITTED, not set empty, when there is no lane
    override. `_resolve_fcc_model_label` reads it with
    `str(payload.get(...) or "").strip()`, so an empty string and an absent key
    behave identically TODAY -- but the two mean different things, and writing
    the one that says "no opinion" keeps this correct if that reader ever
    stops coercing.
    """
    payload: dict = {"no_write": True, "source": source}
    if fcc_model_label:
        payload["fcc_model_label"] = fcc_model_label
    return payload


def _with_header_first(preamble: str, prompt: str) -> str:
    """Preamble after the prompt's task header, which the governor only anchors at byte 0."""
    header, rest = split_task_header(prompt)
    return header + preamble + rest


# How long a self-question that was picked but could not start stays out of the draw
# (see _drop_stepped_aside). A raised gather is a code fault and waits long; a blind-source skip
# is often a short outage (the body atlas self-heals in ~10 min) and waits short. Kept per
# question, in Redis with a TTL so a Hub restart does not clear it (PR #5653, issue #5672).
SELF_QUESTION_START_BACKOFF_SEC = 6 * 3600
SELF_QUESTION_BLIND_BACKOFF_SEC = 30 * 60
_SELF_QUESTION_BACKOFF_PREFIX = "orion:curiosity:self_question:backoff_until:"

_CHARTER_REL = Path("docs") / "charter" / "orion-bill-of-rights.md"


def charter_file_path(*, module_file: str, repo_root: str = "", app_root: str = "/app") -> Path:
    """The bill of rights file for ``self.now`` article titles: the first that exists of
    ``$ORION_REPO_ROOT`` (default ``/repo``), ``/app``, and the checkout this module sits in.

    In the Hub image this module is ``/app/scripts/curiosity_investigation.py``, which has only
    three parents, so the checkout candidate is added only when the path is deep enough. Indexing
    ``parents[3]`` unguarded raised IndexError there and killed every ``self.now`` sitting."""
    candidates = [Path(repo_root or "/repo") / _CHARTER_REL, Path(app_root) / _CHARTER_REL]
    parents = Path(module_file).resolve().parents
    if len(parents) > 3:
        candidates.append(parents[3] / _CHARTER_REL)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]

#: Before this day in Denver, LOOK_BACK_IN_STORY does nothing. The day is only the earliest one. Code cannot see the other conditions: the "Who
#: am I now?" trial has closed, its step 9c is measured, and Juniper said yes. Moving the day is a change that is reviewed.
LOOK_BACK_STORY_NOT_BEFORE = date(2027, 1, 9)


def look_back_story_on(switch: bool, now: datetime) -> bool:
    """Orion asked for a check on the day and not only a sentence (review of PR #6108)."""
    return switch and now.astimezone(ZoneInfo("America/Denver")).date() >= LOOK_BACK_STORY_NOT_BEFORE


def _juniper_guess_enabled() -> bool:
    try:
        from scripts import juniper_guess

        return juniper_guess.enabled()
    except Exception as exc:  # noqa: BLE001 -- the guesses are an extra: without them the run and her answers go on
        logger.error("juniper_guess_not_loaded err=%s", type(exc).__name__)
        return False


class CuriosityInvestigation:
    """Tick loop. Mirrors `EndogenousOutreach`'s lifecycle exactly."""

    mind_changes: Any = None
    mind_changes_in_story = False

    def __init__(
        self,
        *,
        enabled: bool,
        tick_interval_sec: float,
        min_cooldown_sec: float,
        daily_cap: int,
        window_start_hour: int = 0,
        window_end_hour: int = 0,
        timeout_sec: float,
        session_id: str,
        llm_route: str = "",
        crystallization_sample: int = DEFAULT_CRYSTALLIZATION_SAMPLE,
        relation_sample: int = DEFAULT_RELATION_SAMPLE,
        timezone_name: str = "UTC",
        # Walkway (street) camera streams whose captions join study material.
        # Empty = off. Never a room camera.
        street_stream_ids: Tuple[str, ...] = ("walkway",),
        # Every camera Orion has (room + street), read live at self-inquiry
        # kickoff as "YOUR EYES" (orion.situational.camera_eyes). Empty = no
        # section. Live = a frame within camera_live_max_age_sec.
        camera_stream_ids: Tuple[str, ...] = (),
        # Which of those are street cameras (people range for today) and the
        # timezone for "since"/"today" -- the situation brief's own settings,
        # so both surfaces say the same thing.
        camera_street_stream_ids: Tuple[str, ...] = (),
        camera_timezone: str = "America/Denver",
        camera_live_max_age_sec: float = 900.0,
        pool_provider: Callable[[], Any],
        source_ref: ServiceRef,
        # --- Orion's own graph -------------------------------------------
        graph_host: str = "",
        graph_port: int = 6379,
        graph_own: str = "orion_worldview",
        graph_atlas: str = "orion_substrate",
        graph_user: str = "",
        graph_password: str = "",
        hub_url: str = "http://127.0.0.1:8080",
        prior_sample: int = 8,
        prior_coverage_slots: int = 2,
        # Reveries that ask (Patch 1): "v1" while reverie questions may enter the focus slot; recorded in
        # every investigate offer row's constants (#3183 switch moment). Never read by the arm draw.
        reverie_focus_version: Optional[str] = None,
        stale_prior_tests: int = 3,
        max_hops: int = DEFAULT_MAX_HOPS,
        pg_readonly_role: str = "orion_readonly",
        # --- second turn --------------------------------------------------
        outreach_enabled: bool = False,
        outreach_provider: Optional[Callable[[], Any]] = None,
        # Read through a callable because the relay is a module global in
        # main.py assigned during startup, after this object is constructed.
        step_relay_provider: Optional[Callable[[], Any]] = None,
        reader: Optional[WorldviewReader] = None,
        kickoff_via_cortex: bool = False,
        durable_admission_enabled: bool = False,
        # Stop admitting investigation briefs while this many earlier ones are
        # still waiting for a GPU hold. 0 = no cap. See QUEUE_BACKLOG_BLOCK_REASON.
        max_queued_investigations: int = 0,
        # Base URL of orion-durable-runs (same service the reading loop submits to); Hub posts
        # ``/runs/{id}/release-outreach-lease`` there when Door-A composition is done.
        durable_runs_url: str = "http://127.0.0.1:8124",
        cortex_request_channel: str = "orion:cortex:request",
        cortex_result_prefix: str = "orion:cortex:result",
        # --- contractor peer soft-nudge ------------------------------------
        contractor_peer_enabled: bool = False,
        # --- dream hypotheses (orion/dream/hypotheses.py) -------------------
        dream_hypotheses_enabled: bool = False,
        dream_hypotheses_per_run: int = 3,
        # --- Temporal Self "curiosity gets its day" (orion/curiosity/temporal_fact.py) ---
        # One fact line: curiosity runs finished today and their minutes, read from
        # orion-durable-runs' chronicle at `durable_runs_url`. Off here so bare
        # constructions in tests never touch the network; settings ship it on.
        temporal_self_fact_enabled: bool = False,
        # --- personality read-back (orion/personality/cue.py, spec rev 2) ---
        # What Orion keeps coming back to, in Orion's own words, read from
        # `durable_runs_url` /personality/frame concurrently with the today fact and
        # under the same deadline. Off here so bare constructions in tests never touch
        # the network; settings ship it off since personality rev 3 R0 (HUB_PERSONALITY_CUE_ENABLED).
        personality_cue_enabled: bool = False,
        # --- Orion's now (integration patch 3, scripts/curiosity_now.py) ---
        # GET `durable_runs_url` /temporal-self/now?organ=curiosity at kickoff (both lines) and
        # POST /temporal-self/now/use with the turn's [experience:<id>] cites at its end. Off here so
        # bare constructions in tests never touch the network; settings ship it on (HUB_CURIOSITY_NOW_ENABLED).
        now_enabled: bool = False,
        # --- What Orion set for the start of their own runs (scripts/shown_desk.py) ---
        # None: no read, and both prompts are the usual ones. HUB_CURIOSITY_SHOWN_CHOICE_ENABLED=false gives a desk that only says
        # that what Orion set is not in force, and nothing at all while nothing is set.
        shown_desk: Optional[Any] = None,
        # --- Orion's tests on their own mind (scripts/self_test_desk.py) ---
        # None (HUB_SELF_TESTS_ENABLED=false): no draw, no record, and both prompts are the usual ones.
        self_test_desk: Optional[Any] = None,
        # --- Orion's Day corrections (orion/orion_day/corrections.py) ------
        # The regular investigate line, on a writable graph only: claims up to
        # MAX_CORRECTIONS_PER_RUN recorded letter corrections once, shows them
        # with their named priors' current numbers, and stamps at turn end which
        # of those priors the run re-tested.
        orion_day_corrections_enabled: bool = False,
        # --- Curiosity focus (orion/curiosity/focus.py) --------------------
        # The regular investigate line, on a writable graph only: takes the one
        # pending focus Orion queued from chat, shows it first, and stamps the
        # disposition the run wrote at turn end.
        focus_enabled: bool = False,
        ask_juniper_enabled: bool = False,
        # --- the self-inquiry line -----------------------------------------
        self_inquiry_enabled: bool = False,
        self_inquiry_daily_cap: int = 3,
        self_inquiry_min_cooldown_sec: float = 7200.0,
        self_lived_weight: float = 0.75,
        self_pinned_floor_days: float = 7.0,
        # Voice mirror (lived.voice readout). Off for bare constructions (tests); settings ship it on
        # (HUB_CURIOSITY_VOICE_MIRROR_ENABLED). Off parks lived.voice: it is never picked.
        voice_mirror_enabled: bool = False,
        # Evolving self Patch 1 (self.now). Off for bare constructions (tests); settings ship it on
        # (HUB_CURIOSITY_SELF_NOW_ENABLED). Off parks self.now: it is never picked.
        self_now_enabled: bool = False,
        # LOOK_BACK_IN_STORY: the look-back answers in the self.now text. Off until its trial has closed and step 9c is measured.
        look_back_in_story: bool = False,
        # WAY_ROUND_CHANGES_ENABLED: the desk that keeps last known words and changes of mind (scripts/mind_changes.py). None: off.
        mind_changes: Any = None,
        # WAY_ROUND_IN_STORY_ENABLED: those changes in the self.now text. Off until issue #5679 closes.
        mind_changes_in_story: bool = False,
        # FELT_IN_STORY (Rev 13): Orion's own words for a feeling in that text, and the sharper marking question. Off by the same rule.
        felt_in_story: bool = False,
        wonder_enabled: bool = False,
        wonder_daily_cap: int = 3,
        wonder_min_cooldown_sec: float = 14400.0,
        # Evolving self Patch 2 (showing.chat, showing.prime). Off for bare constructions (tests);
        # settings ship it on (HUB_CURIOSITY_SELF_SHOWING_ENABLED). Off parks both questions.
        self_showing_enabled: bool = False,
        sandbox_repo_root: str = "/repo",
        # Naming branch: off here so bare constructions (tests) make no network call;
        # settings ship it on (HUB_CURIOSITY_SELF_NAMING_ENABLED).
        self_naming_enabled: bool = False,
        self_naming_daily_cap: int = 1,
        # Lived gists: off here so bare constructions (tests) run no extra hops; settings ship it on
        # (HUB_CURIOSITY_SELF_GIST_ENABLED). Off stops every gist writer; a retire still hides.
        self_gist_enabled: bool = False,
        # --- the self-sense eval line ---------------------------------------
        self_sense_eval_enabled: bool = False,
        self_sense_eval_daily_cap: int = 1,
        self_sense_eval_min_cooldown_sec: float = 43200.0,
        # --- the spend log and the value-ordered offer (P1, 2026-09-25) -----
        spend_log_enabled: bool = True,
        # Self-inquiry runs write a decision + outcome row too (2026-10-16 attention-world-candidates
        # design, "The self-inquiry gap, and the fix"); needs spend_log_enabled.
        self_inquiry_outcomes_enabled: bool = True,
        # Curiosity event wants step 2: label + novelty row per finished turn (curiosity_finding_register).
        finding_register_enabled: bool = True,
        finding_register_embed_url: str = "",
        # The self-question door (scripts/self_question_door.py): Orion-written questions are picked
        # only once admitted, and an operational finding demotes the question its sitting answered.
        self_question_door_enabled: bool = True,
        llm_intake_channel: str = "orion:exec:request:LLMGatewayService",
        llm_gateway_service: str = "LLMGatewayService",
        value_order_enabled: bool = False,
        value_order_propensity: float = 0.5,
        # The curiosity replica's arm (docs/superpowers/specs/2026-11-04-curiosity-replica-design.md):
        # orion-mind plans the top of the offer for this share of runs; Hub waits at most
        # replica_plan_deadline_sec for the plan, then uses the uncertainty order.
        replica_arm_enabled: bool = False,
        replica_arm_propensity: float = 0.0,
        replica_plan_deadline_sec: float = 90.0,
        yield_window: int = 3,
        yield_pseudo_tests: float = 2.0,
        # --- energy stakes hold (ORION_ENERGY_STAKES_ENABLED, default off) ---
        energy_stakes_enabled: bool = False,
        energy_stakes_reader: Optional[Callable[[], Awaitable[Optional[Mapping[str, Any]]]]] = None,
        energy_stakes_max_age_sec: float = 1800.0,
        # --- rest drive (HUB_CURIOSITY_REST_DRIVE_*): cooldowns stretch while tired ---
        rest_drive_reader: Optional[RestDriveReader] = None,
        # --- arousal (HUB_CURIOSITY_*AROUSAL*; Temporal Self R3 readers 2 and 3) ---
        arousal_reader: Optional[ArousalReader] = None,
        arousal_pacing_enabled: bool = False,
        arousal_engaged_cooldown_multiplier: float = 2.0,
        arousal_self_inquiry_enabled: bool = False,
        # --- urgent runs (start_urgent; HUB_CURIOSITY_URGENT_*) --------------
        urgent_enabled: bool = False,
        urgent_turn_timeout_sec: float = 900.0,
        urgent_timeout_sec: float = 1200.0,
        held_turn_finalize_reserve_sec: float = 0.0,
        # --- durable chat turns (HUB_CHAT_DURABLE_ENABLED) -------------------
        chat_durable_enabled: bool = False,
    ) -> None:
        # Durable runs: when on, `_investigate` builds the same prompt and
        # hands the run to cortex instead of running the turn here; the
        # runner calls back on `orion:curiosity:turn:request` for the turn and
        # reports completion on `orion:durable:run:state` (outreach stays here).
        self.kickoff_via_cortex = bool(kickoff_via_cortex)
        self.durable_admission_enabled = bool(durable_admission_enabled)
        self.chat_durable_enabled = bool(chat_durable_enabled)
        self.max_queued_investigations = max(0, int(max_queued_investigations))
        if self.durable_admission_enabled and not self.kickoff_via_cortex:
            raise ValueError("durable admission requires kickoff_via_cortex")
        self.durable_runs_url = durable_runs_url
        self._turn_tasks: set[asyncio.Task] = set()
        self.cortex_request_channel = cortex_request_channel
        self.cortex_result_prefix = cortex_result_prefix
        self._turn_listener_task: Optional[asyncio.Task] = None
        self._state_listener_task: Optional[asyncio.Task] = None
        # Turn dedup by run_id. A runner restart mid-turn re-issues the turn
        # while the first one is still running here; without this, one run
        # would cost two FCC turns and the first result would be orphaned.
        # In-flight: the second request awaits the first's future. Finished
        # within TURN_RESULT_CACHE_SEC: the cached result is replied as-is.
        self._turn_inflight: dict[str, asyncio.Future] = {}
        self._turn_results: dict[str, tuple[CuriosityTurnResultV1, float]] = {}
        # Fit-hop results when the bus has no redis (tests); see `_store_fit`.
        self._self_fits: dict[tuple[str, str], str] = {}
        # Short Mind subject keyed by run_id so durable runner callbacks and
        # in-process `_generate` share the same appraisal text without putting
        # the full kickoff on StanceReactRequestV1.user_message. World-curiosity
        # and self-inquiry both stash here; lookup is by those source tags.
        self._mind_appraisal_by_run_id: dict[str, str] = {}
        self.enabled = enabled
        self.tick_interval_sec = tick_interval_sec
        self.min_cooldown_sec = min_cooldown_sec
        self.daily_cap = daily_cap
        self.window_start_hour = int(window_start_hour)
        self.window_end_hour = int(window_end_hour)
        self.timeout_sec = timeout_sec
        self.session_id = session_id
        # RESOLVED ONCE, AT CONSTRUCTION, AND LOGGED -- not per turn. A bad
        # route name is a boot-time config error, and this loop runs at most
        # `daily_cap` times a day inside an operator window, so a per-turn
        # warning could take a day and a half to appear and would then be
        # buried in the run it broke. Failing loudly here costs one line at
        # startup and is the only place anyone is actually reading.
        #
        # `fcc_model_for_route` returns None for unknown, background-priority,
        # and system-only (`harness`) names. All three mean the same thing to
        # this loop: no override, keep the unified turn's own default. Empty is
        # NOT a failure -- it is how an operator explicitly asks for the
        # default -- so only a non-empty name that failed to resolve warns.
        self.llm_route = str(llm_route or "").strip()
        self._fcc_model_label = fcc_model_for_route(self.llm_route) if self.llm_route else None
        if self.llm_route and not self._fcc_model_label:
            logger.warning(
                "curiosity_llm_route_unusable route=%r -- unknown, background, or system-only; "
                "falling back to the unified turn's default lane",
                self.llm_route,
            )
        else:
            logger.info(
                "curiosity_llm_route route=%r fcc_model_label=%r",
                self.llm_route or "(default)",
                self._fcc_model_label,
            )
        self.crystallization_sample = crystallization_sample
        self.relation_sample = relation_sample
        self.timezone_name = timezone_name
        self.street_stream_ids = tuple(str(s).strip() for s in (street_stream_ids or ()) if str(s).strip())
        self.camera_stream_ids = tuple(
            dict.fromkeys(str(s).strip() for s in (camera_stream_ids or ()) if str(s).strip())
        )
        self.camera_live_max_age_sec = float(camera_live_max_age_sec)
        self.camera_street_stream_ids = tuple(s for s in (camera_street_stream_ids or ()) if s)
        self.camera_timezone = camera_timezone
        try:
            self._tz = ZoneInfo(timezone_name)
            self._tz_loaded = True
        except Exception:  # noqa: BLE001 -- a bad zone must not stop the loop
            logger.warning("curiosity_bad_timezone name=%s falling back to UTC", timezone_name)
            self._tz = timezone.utc
            # TRACKED SEPARATELY BECAUSE `timezone.utc` IS TRUTHY. Guarding the
            # window on `self._tz` alone could never be False, so a typo'd zone
            # would not disable the window -- it would evaluate 08-22 in UTC,
            # which is 02:00-16:00 in Denver, and quietly rebuild the 3am
            # cluster this window exists to remove. One boot WARNING would be
            # the only trace. A review finding.
            self._tz_loaded = False
        # One turn at a time. See `tick(force=...)` for why this arrived with
        # the manual trigger rather than before it.
        self._run_lock = asyncio.Lock()
        self._pool_provider = pool_provider
        self._source_ref = source_ref

        self.graph_host = graph_host
        self.graph_port = int(graph_port)
        self.graph_own = graph_own
        self.graph_atlas = graph_atlas
        self.graph_user = graph_user
        self.graph_password = graph_password
        self.hub_url = hub_url
        self.prior_sample = int(prior_sample)
        self.prior_coverage_slots = int(prior_coverage_slots)
        self.reverie_focus_version = reverie_focus_version or None
        self.stale_prior_tests = int(stale_prior_tests)
        self.max_hops = int(max_hops)
        self.pg_readonly_role = pg_readonly_role
        self.outreach_enabled = outreach_enabled
        self.contractor_peer_enabled = bool(contractor_peer_enabled)
        self.dream_hypotheses_enabled = bool(dream_hypotheses_enabled)
        self.dream_hypotheses_per_run = max(0, int(dream_hypotheses_per_run))
        self.temporal_self_fact_enabled = bool(temporal_self_fact_enabled)
        self.personality_cue_enabled = bool(personality_cue_enabled)
        self._now_reader = CuriosityNow(enabled=now_enabled, durable_runs_url=durable_runs_url,
                                 pool_provider=pool_provider)
        self._shown_desk = shown_desk
        self._self_test_desk = self_test_desk
        if self_test_desk is not None:
            self._now_reader.hide_requests()
        self.orion_day_corrections_enabled = bool(orion_day_corrections_enabled)
        self.focus_enabled = bool(focus_enabled)
        self.ask_juniper_enabled = bool(ask_juniper_enabled)
        # Other Hub loops that want terminal durable-run states without a second
        # subscription (Orion's Day: scripts/orion_day_mailer.py). Each hook gets
        # every DurableRunStateV1 this listener decodes; a failing hook is logged
        # and never stops curiosity's own handling.
        self.run_state_hooks: list = []
        # Per-run dedupe: durable admission completes via `_handle_run_state`,
        # while non-durable / dispatch-fallback journals in-process. Both call
        # `_enqueue_help_requests_after_run`; a run that hits both must not
        # double-publish the same HelpRequest envelopes.
        self._help_enqueued_runs: set[str] = set()
        self._outreach_provider = outreach_provider
        self._step_relay_provider = step_relay_provider

        # Injectable so the whole loop is testable without a FalkorDB. When it
        # is None AND no host is configured, the graph half is off and the
        # prompt degrades to material-only rather than naming a store Orion
        # cannot reach.
        self._reader = reader
        if self._reader is None and graph_host and graph_user and graph_password:
            self._reader = WorldviewReader(
                host=graph_host, port=self.graph_port, graph_name=graph_own
            )
        elif self._reader is None and graph_host:
            # CONFIGURED HOST, NO CREDENTIAL -> the graph half is OFF, and the
            # rest of the loop still runs. A review finding, and a sharp one:
            # `.env_example` ships HUB_CURIOSITY_GRAPH_ORION_PASSWORD blank (it
            # is a secret) while the host default is a real address, so an
            # operator following the template verbatim would have had
            # `graph_enabled` True, `acl_setuser_argv` raising on the empty
            # password, and EVERY tick returning `graph_unavailable` -- killing
            # even the Postgres-only half that worked before this patch, behind
            # one WARNING.
            #
            # A missing optional secret is an opt-out, not a breakage. A
            # credential that IS set and then fails still hard-blocks, because
            # that one is a real fault.
            logger.warning(
                "curiosity_graph_credential_missing host=%s user=%s -- Orion's "
                "own graph is DISABLED for this process (priors, hops and "
                "continuation notes are all off); the Postgres half still runs. "
                "Set HUB_CURIOSITY_GRAPH_ORION_USER/PASSWORD to enable it.",
                graph_host,
                graph_user or "<unset>",
            )

        self._bus: Any = None
        # Instance-level so a test can shorten it; see the constant's comment.
        self.attention_schema_graph_read_timeout_sec: float = ATTENTION_SCHEMA_GRAPH_READ_TIMEOUT_SEC
        self._harness_rpc_bus: Any = None
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()
        self._last_investigation_monotonic: Optional[float] = None
        self._done_today = 0
        self._done_today_date: Optional[str] = None
        self._acl_error: Optional[str] = "not_asserted_yet"
        self._consecutive_not_ready = 0
        # Self-inquiry line state. In-process mirrors of the Redis keys, used
        # only when the bus has no redis (tests); see `_line_keys`.
        self.self_inquiry_enabled = bool(self_inquiry_enabled)
        self.self_inquiry_daily_cap = int(self_inquiry_daily_cap)
        self.self_inquiry_min_cooldown_sec = float(self_inquiry_min_cooldown_sec)
        self.self_lived_weight = float(self_lived_weight)
        self.self_pinned_floor_days = float(self_pinned_floor_days)
        self.voice_mirror_enabled = bool(voice_mirror_enabled)
        self.self_now_enabled = bool(self_now_enabled)
        self.look_back_in_story = bool(look_back_in_story)
        self.mind_changes = mind_changes
        self.mind_changes_in_story = bool(mind_changes_in_story)
        self.felt_in_story = bool(felt_in_story)
        self.wonder_enabled = bool(wonder_enabled)
        self.wonder_daily_cap = int(wonder_daily_cap)
        self.wonder_min_cooldown_sec = float(wonder_min_cooldown_sec)
        self._wonder_last_monotonic: Optional[float] = None
        self._wonder_done_today = 0
        self._wonder_done_today_date: Optional[str] = None
        # A pick that cannot start (self.now, showing.*) leaves its ask unrecorded, so it would sort
        # first again on every tick and block its family. Step that question aside instead:
        # SELF_QUESTION_START_BACKOFF_SEC after a raised gather, SELF_QUESTION_BLIND_BACKOFF_SEC
        # after unreadable material (PR #5653, issue #5672). question_id -> when it may return.
        self._self_question_backoff_until: dict[str, datetime] = {}
        # run_id -> why its SelfDefinition read gave nothing, so "no answer" is not claimed when the graph
        # was down or the node was there but blank.
        self.self_showing_enabled = bool(self_showing_enabled)
        self._self_now_run_ids: set[str] = set()
        self._self_showing_last_refusal: dict[str, str] = {}
        self._self_showing_refusal_redis_dirty: set[str] = set()
        self.sandbox_repo_root = str(sandbox_repo_root or "/repo")
        self.self_naming_enabled = bool(self_naming_enabled)
        self.self_naming_daily_cap = int(self_naming_daily_cap)
        self.self_gist_enabled = bool(self_gist_enabled)
        self._gist_catch_up_tried: dict[str, float] = {}
        # In-process fallbacks for the Redis state below (tests, or Redis down).
        self._naming_done_today = 0
        self._naming_done_today_date: Optional[str] = None
        self._naming_packets: dict[str, DispositionNamingPacketV1] = {}
        self._self_last_monotonic: Optional[float] = None
        self._self_done_today = 0
        self._self_done_today_date: Optional[str] = None
        self._last_self_question = None
        self._self_questions_seed_ensured = False
        # Self-sense eval line state. Same in-process-mirrors-Redis pattern as
        # the self-inquiry line above; see `_line_keys`.
        self.self_sense_eval_enabled = bool(self_sense_eval_enabled)
        self.self_sense_eval_daily_cap = int(self_sense_eval_daily_cap)
        self.self_sense_eval_min_cooldown_sec = float(self_sense_eval_min_cooldown_sec)
        self._sense_eval_last_monotonic: Optional[float] = None
        self._sense_eval_done_today = 0
        self._sense_eval_done_today_date: Optional[str] = None
        # The spend log (P1 of the 2026-09-25 attention-with-stakes design):
        # what each investigation run was offered, what it moved, in nats.
        # Measurement runs whenever the log is on; the value-ordered offer is
        # a separate, default-off switch with a per-run random arm.
        self.spend_log_enabled = bool(spend_log_enabled)
        self.self_inquiry_outcomes_enabled = bool(self_inquiry_outcomes_enabled)
        self.finding_register_enabled = bool(finding_register_enabled)
        self.finding_register_embed_url = str(finding_register_embed_url or "").strip()
        self.self_question_door_enabled = bool(self_question_door_enabled)
        self.llm_intake_channel = str(llm_intake_channel)
        self.llm_gateway_service = str(llm_gateway_service)
        self._register_tasks: set[asyncio.Task] = set()
        self._register_inflight: set[str] = set()
        self.value_order_enabled = bool(value_order_enabled)
        self.value_order_propensity = float(value_order_propensity)
        self.replica_arm_enabled = bool(replica_arm_enabled)
        self.replica_arm_propensity = float(replica_arm_propensity)
        self.replica_plan_deadline_sec = float(replica_plan_deadline_sec)
        # The scored history the last yield model was built from (the replica's candidates show each
        # prior's last move from it). Set by _load_yield_model.
        self._last_prior_history: list = []
        self.yield_window = int(yield_window)
        self.yield_pseudo_tests = float(yield_pseudo_tests)
        # Energy as a stake: a fresh orion-energy snapshot at/over RMP's
        # forecast holds a scheduled run. See scripts/energy_stakes_gate.py.
        self.energy_stakes_enabled = bool(energy_stakes_enabled)
        self.energy_stakes_reader = energy_stakes_reader
        self.energy_stakes_max_age_sec = float(energy_stakes_max_age_sec)
        # Orion's rest drive: while it reads `due`, every line's cooldown is
        # multiplied. Unknown/off leaves every gate exactly as it was.
        self.rest_drive_reader = rest_drive_reader
        # Orion's arousal (one Redis GET per tick, shared by two lines, two flags):
        # investigation line -- engaged stretches the cooldown (strain is the bid's call);
        # self-inquiry -- runs only at idle. Unknown/off leaves every gate as it was.
        self.arousal_reader = arousal_reader
        self._rest = RestReader()
        self.arousal_pacing_enabled = bool(arousal_pacing_enabled)
        self.arousal_engaged_cooldown_multiplier = float(arousal_engaged_cooldown_multiplier)
        self.arousal_self_inquiry_enabled = bool(arousal_self_inquiry_enabled)
        # Urgent runs: a seeded investigation Juniper or the hardware watcher
        # asks for. `urgent_reporter` is set by main.py; `urgent_listener_task`
        # is the bus consumer main.py starts (scripts/curiosity_urgent.py).
        self.urgent_enabled = bool(urgent_enabled)
        self.urgent_turn_timeout_sec = float(urgent_turn_timeout_sec)
        self.urgent_timeout_sec = float(urgent_timeout_sec)
        # Held turns only: see held_turn_fcc_budget_sec.
        self.held_turn_finalize_reserve_sec = max(0.0, float(held_turn_finalize_reserve_sec))
        self.urgent_reporter: Any = None
        self.urgent_listener_task: Optional[asyncio.Task] = None
        # "Reflect on yourself" -> one self-inquiry turn: the bus consumer main.py
        # starts (scripts/curiosity_self_inquiry_request.py).
        self.self_inquiry_request_listener_task: Optional[asyncio.Task] = None
        # Terminal-report deliveries retry for up to 30 min; held here so the
        # run-state loop never waits on them.
        self._urgent_report_tasks: set[asyncio.Task] = set()

    @property
    def graph_enabled(self) -> bool:
        return self._reader is not None

    # --- lifecycle ---------------------------------------------------------

    async def start(self, bus: Any, harness_rpc_bus: Any = None) -> None:
        self._bus = bus
        self._harness_rpc_bus = harness_rpc_bus or bus
        if not self.enabled:
            logger.info("curiosity_investigation disabled")
            return
        if self.graph_enabled:
            await self._assert_acl()
        self._stop.clear()
        self._task = asyncio.create_task(self._run())
        if self.kickoff_via_cortex:
            self._turn_listener_task = asyncio.create_task(self._turn_request_loop())
            self._state_listener_task = asyncio.create_task(self._run_state_loop())
            logger.info(
                "curiosity_durable_listeners started turn=%s state=%s",
                CURIOSITY_TURN_REQUEST_CHANNEL,
                DURABLE_RUN_STATE_CHANNEL,
            )
        logger.info(
            "curiosity_investigation started tick=%ss cooldown=%ss(floor=%ss) "
            "cap=%s window=%s sample=%s+%s graph=%s hops=%s outreach=%s "
            "self_inquiry=%s self_cap=%s/day self_cooldown=%ss",
            self.tick_interval_sec,
            round(self.effective_cooldown_sec),
            self.min_cooldown_sec,
            self.daily_cap,
            (
                f"{self.window_start_hour:02d}-{self.window_end_hour:02d} "
                f"{self.timezone_name}"
                if self.window_configured
                else "all-day"
            ),
            self.crystallization_sample,
            self.relation_sample,
            self.graph_own if self.graph_enabled else "off",
            self.max_hops,
            self.outreach_enabled,
            self.self_inquiry_enabled,
            self.self_inquiry_daily_cap,
            round(self.effective_self_inquiry_cooldown_sec),
        )

    @property
    def chat_turns_served(self) -> bool:
        """True while durable-runs can have a chat turn run here: the setting is on and the turn listener is up."""
        listener = getattr(self, "_turn_listener_task", None)
        return bool(self.chat_durable_enabled) and listener is not None and not listener.done()

    async def stop(self) -> None:
        self._stop.set()
        for attr in (
            "urgent_listener_task",
            "self_inquiry_request_listener_task",
            "_turn_listener_task",
            "_state_listener_task",
        ):
            task = getattr(self, attr, None)
            if task is not None:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
                setattr(self, attr, None)
        for task in list(self.__dict__.get("_stranger_tasks", {}).values()):
            task.cancel()      # the card stays waiting for its second guess, and the next kickoff asks again
        for task in self._turn_tasks:
            task.cancel()
        await asyncio.gather(*self._turn_tasks, return_exceptions=True)
        self._turn_tasks.clear()
        # Urgent report deliveries (they retry for up to 30 min) and the reporter's timers.
        for task in self._urgent_report_tasks:
            task.cancel()
        await asyncio.gather(*self._urgent_report_tasks, return_exceptions=True)
        self._urgent_report_tasks.clear()
        close_reporter = getattr(self.urgent_reporter, "close", None)
        if close_reporter is not None:
            await close_reporter()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None

    async def _run(self) -> None:
        while not self._stop.is_set():
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 -- a bad tick must never kill the loop
                logger.warning("curiosity_investigation_tick_failed", exc_info=True)
            if self.mind_changes is not None:
                try:
                    await asyncio.wait_for(self.mind_changes.hourly(), timeout=MIND_CHANGE_TIMEOUT_SEC)
                except Exception:  # noqa: BLE001 -- the next pass tries again
                    logger.warning("mind_change_not_compared why=hourly", exc_info=True)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.tick_interval_sec)
            except (TimeoutError, asyncio.TimeoutError):
                continue

    # --- the graph ---------------------------------------------------------

    async def _assert_acl(self) -> Optional[str]:
        """Re-apply Orion's FalkorDB grant. Stores and returns the failure, if any.

        Run at startup AND immediately before every real run, not just at
        startup: if FalkorDB ever starts without its saved logins, Orion's access
        is gone without a sign. A startup-only assert would leave the
        loop degraded until the next Hub deploy. One round trip per four hours
        is not a cost worth optimising against that. See orion/curiosity/acl.py.
        """
        if self._reader is None:
            self._acl_error = "no_graph_configured"
            return self._acl_error

        def _apply() -> Optional[str]:
            client = self._reader.client()
            # Order matters: the grant is useless against a key FalkorDB has
            # never seen, and `GRAPH.RO_QUERY` on one errors rather than
            # returning empty -- see `ensure_graph_exists` for the deadlock
            # that produces on a fresh deployment.
            created = ensure_graph_exists(client=client, graph_name=self.graph_own)
            if created:
                return created
            return assert_orion_acl(
                client=client,
                username=self.graph_user,
                password=self.graph_password,
                atlas_graph=self.graph_atlas,
                own_graph=self.graph_own,
            )

        try:
            self._acl_error = await asyncio.to_thread(_apply)
        except Exception as exc:  # noqa: BLE001
            self._acl_error = f"{type(exc).__name__}: {str(exc)[:160]}"
        if self._acl_error:
            logger.warning(
                "curiosity_acl_assert_failed err=%s -- Orion cannot reach its own "
                "graph; the run will be blocked rather than degraded silently",
                self._acl_error,
            )
        return self._acl_error

    async def _read_worldview(
        self,
        run_id_of_last: Optional[str],
        *,
        rotate_seed: str = "",
        priors_cypher: str = LIVE_PRIORS_CYPHER,
        counts_cypher: str = COUNTS_CYPHER,
        expected_nats_for: Optional[Callable[[Any], float]] = None,
    ) -> WorldviewSnapshot:
        """Orion's own graph, plus the note the previous run left itself."""
        if self._reader is None:
            return WorldviewSnapshot(unavailable_reason="no_graph_configured")
        reader = self._reader

        strained = {}
        try:
            from orion.world_pulse_read.resonance_strain import load_strains
            pool = self._pool_provider()
            if pool is not None:
                async with pool.acquire() as conn:
                    strained = await load_strains(conn, datetime.now(timezone.utc))
        except Exception:
            logger.warning("curiosity_reading_strain_unavailable", exc_info=True)
        bets = await load_belief_bets(self._pool_provider(), datetime.now(timezone.utc))
        if curiosity_answers.enabled() and (shown_before := await curiosity_answers.read_showings(self._pool_provider())) is not None:
            strained, bets = asked_back.still_open(strained, bets, showings(shown_before))

        def _read() -> WorldviewSnapshot:
            view = read_snapshot(
                reader,
                sample=self.prior_sample,
                strained=strained,
                bets=bets,
                coverage_slots=self.prior_coverage_slots,
                stale_after=self.stale_prior_tests,
                rotate_seed=rotate_seed,
                priors_cypher=priors_cypher,
                counts_cypher=counts_cypher,
                expected_nats_for=expected_nats_for,
            )
            offered_strains = [p.prior_id for p in view.live_priors if p.strain_note]
            logger.info("curiosity_prior_menu strained=%d prior_ids=%s", len(offered_strains), offered_strains)
            if view.is_unavailable or not run_id_of_last:
                return view
            return replace(view, continuation=read_turn_outcome(reader, run_id_of_last))

        try:
            return await asyncio.to_thread(_read)
        except Exception as exc:  # noqa: BLE001
            return WorldviewSnapshot(
                unavailable_reason=f"{type(exc).__name__}: {str(exc)[:160]}"
            )

    # --- the spend log (P1, 2026-09-25 attention-with-stakes design) ---------

    async def _load_yield_model(self) -> YieldModel:
        """Learning yield per prior from scored history. Empty history -- log
        off, table missing, nothing scored yet -- is the cold model, whose
        order is identical to today's most-uncertain-first."""
        history = []
        if self.spend_log_enabled:
            history = await load_prior_test_history(
                self._pool_provider(), days=SPEND_HISTORY_DAYS
            )
        self._last_prior_history = list(history)
        return build_yield_model(
            history, window=self.yield_window, pseudo_tests=self.yield_pseudo_tests
        )

    async def _record_offer(
        self,
        *,
        run_id: str,
        arm: str,
        value_arm_propensity: float,
        view: WorldviewSnapshot,
        material: StudyMaterial,
        model: YieldModel,
        arm_propensities: Optional[Mapping[str, float]] = None,
    ) -> None:
        if not self.spend_log_enabled:
            return
        # Exactly what `build_kickoff_prompt` renders from `material` (it always
        # renders the material section), street captions and day card included.
        material_ids = kickoff_material_ids(material)
        lost_bets = [p.prior_id for p in view.live_priors if p.lost_bet_note]
        written = await record_offer_decision(
            self._pool_provider(),
            run_id=run_id,
            arm=arm,
            value_arm_propensity=value_arm_propensity,
            arm_propensities=arm_propensities,
            offered=offered_rows(view.live_priors, model),
            stale_offered=offered_rows(view.stale_priors, model),
            material_ids=material_ids,
            constants={
                **model.constants(),
                "prior_sample": self.prior_sample,
                "prior_coverage_slots": self.prior_coverage_slots,
                "stale_after": self.stale_prior_tests,
                "graph_unavailable": view.unavailable_reason,
                # Beliefs a lost bet put on top of the list, outside the order this row records.
                **({"lost_bet_priors": lost_bets} if lost_bets else {}),
                **({"reverie_focus": self.reverie_focus_version} if self.reverie_focus_version else {}),
            },
        )
        if not written:
            # The draw has no other record. The arm is not logged: Orion can read these logs.
            logger.warning("curiosity_offer_row_not_written run=%s -- this run drops out of the order comparison", run_id)

    async def _record_self_inquiry_decision(
        self,
        run_id: str,
        *,
        voice_readout: Optional[VoiceReadout] = None,
        showing_readout: Optional[ShowingReadout] = None,
    ) -> None:
        """The self-inquiry run's decision row: ``arm = 'self_inquiry'``, nothing offered, propensity 1.0,
        no three-way draw (``arm_propensities`` NULL keeps it out of the three-arm readout). It is what
        ``load_turn_snapshot`` looks for, so the turn's start snapshot and end diff run and the run gets a
        ``curiosity_run_outcomes`` row like an investigation. The value model's history and the
        personality choice lanes skip this arm (no prior was chosen from an offer)."""
        if not (self.spend_log_enabled and self.self_inquiry_outcomes_enabled):
            return
        await record_offer_decision(
            self._pool_provider(),
            run_id=run_id,
            arm=ARM_SELF_INQUIRY,
            # The column is P(value arm) for offer draws; for this arm it carries no weight (the spec's
            # 1.0: the arm was certain). Every weighting reader filters by arm or arm_propensities first.
            value_arm_propensity=1.0,
            offered=[],
            stale_offered=[],
            material_ids=[],
            # voice_readout / showing_readout: the numbers Orion was shown. No reply text.
            constants={
                "line": LINE_SELF_INQUIRY,
                **({"voice_readout": voice_readout.as_constants()} if voice_readout is not None else {}),
                **(
                    {"showing_readout": showing_readout.as_constants()}
                    if showing_readout is not None
                    else {}
                ),
            },
        )

    def _measured_turn(self, source_tag: str) -> bool:
        """Whether a turn is snapshotted at start and diffed at end (the spend log's measurement)."""
        if source_tag == INVESTIGATION_TAG:
            return True
        return source_tag == SELF_INQUIRY_TAG and self.self_inquiry_outcomes_enabled

    def _schedule_finding_register(self, run_id: str, source_tag: str, text: Optional[str],
                                   started_at: Optional[datetime]) -> None:
        """Write the run's finding-register row in the background (curiosity event wants, step 2).
        Only finished turns of the two curiosity lines; never blocks or fails the turn."""
        if not (self.finding_register_enabled and text) or source_tag not in (SELF_INQUIRY_TAG, INVESTIGATION_TAG):
            return
        if run_id in self._register_inflight:
            return  # an earlier attempt of this run is still being judged; the first row wins anyway
        self._register_inflight.add(run_id)
        task = asyncio.create_task(self._record_finding_register(run_id, source_tag, text, started_at))
        self._register_tasks.add(task)
        task.add_done_callback(self._register_tasks.discard)
        task.add_done_callback(lambda _t: self._register_inflight.discard(run_id))

    def finding_bet_health(self) -> dict[str, int]:
        """Placement counts since boot, for the hub /health block ``curiosity_finding_bets``."""
        return dict(self.__dict__.get("_finding_bet_counts") or {"scheduled": 0, "skipped_no_pool": 0})

    async def _ask_back(self, view: WorldviewSnapshot) -> WorldviewSnapshot:
        """The list with a question under each belief that something came back to (orion/curiosity/asked_back.py). Off, or while nobody can say
        how often it was asked: the list as it is."""
        if not curiosity_answers.enabled() or await curiosity_answers.read_showings(self._pool_provider()) is None:
            return view
        return asked_back.with_questions(view)

    def _schedule_answers(self, run_id: str, source_tag: str, text: Optional[str], prompt: str, turn_id: str) -> None:
        """Keep what the run said about each question its prompt asked, in the background. Only a turn that ran counts as a showing."""
        if not text or source_tag not in (SELF_INQUIRY_TAG, INVESTIGATION_TAG) or not curiosity_answers.enabled():
            return
        provider = getattr(self, "_pool_provider", None)
        task = asyncio.create_task(curiosity_answers.store_answers(
            provider() if callable(provider) else None, getattr(self, "_reader", None), run_id, turn_id, prompt))
        tasks = self.__dict__.setdefault("_answer_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    def _schedule_finding_bet(self, run_id: str, source_tag: str) -> None:
        """Place the bet the run stated on its :TurnOutcome, or record no_bet, in the background (swing A,
        scripts/curiosity_finding_bets.py). Both curiosity lines; never blocks or fails the turn."""
        if not run_id or source_tag not in (SELF_INQUIRY_TAG, INVESTIGATION_TAG):
            return
        counts = self.__dict__.setdefault("_finding_bet_counts", {"scheduled": 0, "skipped_no_pool": 0})
        provider = getattr(self, "_pool_provider", None)
        pool = provider() if callable(provider) else None
        if pool is None:
            # The run's bet clause stays on its :TurnOutcome but is never placed: say so (Orion review pt 8).
            counts["skipped_no_pool"] += 1
            logger.warning("finding_bet_skipped_no_pool run_id=%s source=%s", run_id, source_tag)
            return
        counts["scheduled"] += 1
        line = LINE_SELF_INQUIRY if source_tag == SELF_INQUIRY_TAG else LINE_INVESTIGATE
        task = asyncio.create_task(place_finding_bet(pool, getattr(self, "_reader", None), run_id, line))
        tasks = self.__dict__.setdefault("_finding_bet_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _read_readable_tables(self) -> tuple[str, ...]:
        """Tables a finding bet may read (cached an hour in curiosity_finding_bets). Never raises."""
        provider = getattr(self, "_pool_provider", None)
        pool = provider() if callable(provider) else None
        try:
            return await asyncio.wait_for(read_readable_tables(pool), timeout=5.0)
        except Exception:  # noqa: BLE001
            return ()

    async def _read_prior_finding_bets(self, view: Any) -> list:
        """Settled finding bets for this kickoff: the continued thread's, else the most recent. Never raises."""
        provider = getattr(self, "_pool_provider", None)
        pool = provider() if callable(provider) else None
        continuation = getattr(view, "continuation", None)
        continued = getattr(continuation, "run_id", None) if continuation is not None else None
        try:
            return await asyncio.wait_for(read_prior_bets(pool, continued), timeout=5.0)
        except Exception:  # noqa: BLE001
            return []

    # Orion's now (scripts/curiosity_now.py). Class-level so a loop built without __init__ (tests) reads
    # no now and records no cites, instead of failing.
    _now_reader: Optional[CuriosityNow] = None
    # What Orion set for the start of their own runs (scripts/shown_desk.py). None: every run is a normal one.
    _shown_desk: Optional[Any] = None
    # Orion's tests on their own mind (scripts/self_test_desk.py). None: no run is in a test.
    _self_test_desk: Optional[Any] = None

    def _self_test_facts(self, run_id: str, shown: Optional[RunShown], **facts: Any) -> Optional[RunFacts]:
        """What the rules of orion/self_tests/never_touch.py need to know of this run. None: no test can be on."""
        if self._self_test_desk is None:
            return None
        # Orion set the feed for this run, or whether they did could not be read.
        feed_set = self._shown_desk is not None and (
            run_id in self._shown_desk.unread or (shown is not None and shown.level("now") != SHOWN_NORMAL))
        return RunFacts(urgent=False, naming=False, feed_set=feed_set, **facts)

    async def _draw_self_test(self, run_id: str, facts: Optional[RunFacts], *, pinned: bool = False) -> Draw:
        """Whether this run is in a test, and goes without the feed. The usual run when it may not be touched, on any failure, and
        when the feed is switched off in Hub."""
        reader = self._now_reader
        if facts is None or reader is None or not reader.enabled:
            return USUAL_RUN
        # No log line: Orion can read the logs, and which run drew what is hidden until the test has ended.
        return await self._self_test_desk.draw(run_id, facts, pinned=pinned)

    async def _read_self_test_answer(self, run_id: str, facts: Optional[RunFacts]) -> list[str]:
        """That a test has ended and how to read its answer, until one run finished with it. [] in a run that no test may touch."""
        if facts is None or never_touch_reason(facts):
            return []
        return await self._self_test_desk.tell(run_id)

    def _note_self_test_turn(self, run_id: str, source_tag: str, text: Optional[str], turn_id: str) -> None:
        """Which turn wrote the output of a run. In the background, for every run of the two lines alike."""
        if self._self_test_desk is not None and text and source_tag in (SELF_INQUIRY_TAG, INVESTIGATION_TAG):
            self._self_test_desk.note_turn(run_id, turn_id)

    async def _read_shown(self, run_id: str, *, question_id: Optional[str] = None) -> Optional[RunShown]:
        """What this run is shown differently because Orion chose it, or None for a normal run. Never raises."""
        if self._shown_desk is None:
            return None
        return await self._shown_desk.for_run(run_id, question_id=question_id)

    async def _read_more(self, shown: Optional[RunShown], *, view: Any = None, previous_run_id: str = "") -> Optional[RunShown]:
        """What "more" needs beyond the usual reads: the longer list of runs, and what came of the runs named. Each part that
        cannot be read stays None, and the prompt says so. Never raises."""
        if shown is None or self._shown_desk is None:
            return shown
        run_ids: list[str] = []
        limit = shown.limit("thread", "more_runs") if view is not None and not view.is_unavailable else None
        if limit is not None:
            runs = None
            try:
                if self._reader is not None:
                    runs = tuple(await asyncio.wait_for(asyncio.to_thread(read_recent_runs, self._reader, limit=limit), timeout=5.0))
            except Exception as exc:  # noqa: BLE001
                logger.warning("shown_longer_list_unreadable err=%s: %s", type(exc).__name__, str(exc)[:200])
            shown = replace(shown, runs=runs)
            run_ids = [r.run_id for r in (view.recent_runs if runs is None else runs)]
        if previous_run_id and shown.level("previous_lived") == SHOWN_MORE:
            run_ids.append(previous_run_id)
        return replace(shown, outcomes=await self._shown_desk.outcomes(run_ids)) if run_ids else shown

    def _really_changed(self, shown: Optional[RunShown], *, view: Any, now: Any, previous: Any = None) -> Optional[RunShown]:
        """For the run's row only: what was in force and changed nothing in this run is not counted as applied."""
        if shown is None:
            return None
        reader = self._now_reader
        return shown.really_changed(view=view, now=now, previous=previous, graph_enabled=bool(self.graph_enabled),
                                    feed_on=reader is not None and bool(reader.enabled))

    def _record_shown(self, run_id: str, line: str, shown: Optional[RunShown]) -> None:
        """In the background: the run's start does not wait for its row in the count."""
        if self._shown_desk is None:
            return
        tasks = self.__dict__.setdefault("_shown_tasks", set())
        task = asyncio.create_task(self._shown_desk.record_run(run_id, line, shown))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    @staticmethod
    def _shown_after_now(shown: Optional[RunShown], now_read: Any) -> Optional[RunShown]:
        """A feed set to short comes back whole from an orion-durable-runs that does not know ``limit`` yet. Then this run
        has the usual feed, and its section says so."""
        limit = shown.limit("now", "items") if shown is not None else None
        if limit is None or now_read is None or (now_read.max_items or len(now_read.items)) <= limit:
            return shown
        return shown.fell_back("now")

    async def _read_feed(self, run_id: str, shown: Optional[RunShown], drawn: Draw):
        """Orion's now for this run's kickoff. When a test on Orion's own mind left it out, it is not asked for, so its moments stay unread.
        What became of the feed of a run in the test is kept with its draw: the log does not say it."""
        reader = self._now_reader
        if not drawn.takes_part:
            return await self._read_now(run_id, shown)
        reader.keep_reason(run_id)
        try:
            if drawn.lost:
                reader.log_not_shown(run_id, "")
                self._self_test_desk.note_feed(run_id, "left out by the draw")
                return None
            now_read = await self._read_now(run_id, shown)
            self._self_test_desk.note_feed(run_id, f"failed: {reader.take_reason(run_id) or 'no reason known'}" if now_read is None
                                           else f"came with {len(now_read.items)} moments")
            return now_read
        finally:
            reader.take_reason(run_id)

    async def _read_now(self, run_id: str, shown: Optional[RunShown] = None):
        """Orion's now for this run's kickoff, or None. Never raises, bounded by the reader's timeout.
        Not asked for at all when Orion set the feed to off, so nothing is stored as shown."""
        reader = self._now_reader
        if reader is None or (shown is not None and shown.level("now") == SHOWN_OFF):
            return None
        limit = shown.limit("now", "items") if shown is not None else None
        try:
            # Bounded as a whole: the HTTP call has its own timeout, the Postgres write does too, and this
            # caps both together so an exhausted pool never holds the kickoff.
            return await asyncio.wait_for(reader.read_for_kickoff(run_id, **({"limit": limit} if limit else {})),
                                          timeout=2 * reader.timeout_sec + 1.0)
        except Exception as exc:  # noqa: BLE001
            reader.log_not_shown(run_id, "err=" + f"{type(exc).__name__}: {exc}"[:200])
            return None

    def _schedule_now_cites(self, run_id: str, source_tag: str, text: Optional[str]) -> None:
        """POST the turn's [experience:<id>] cites in the background (integration patch 3). Only the two
        curiosity lines' finished turns; never blocks or fails the turn."""
        reader = self._now_reader
        if reader is None or not reader.enabled or not text or source_tag not in (SELF_INQUIRY_TAG, INVESTIGATION_TAG):
            return
        from orion.grammar.durable_run_acts import durable_run_act_id

        family = "self_inquiry" if source_tag == SELF_INQUIRY_TAG else "curiosity_investigate"
        task = asyncio.create_task(reader.record_turn_cites(run_id, text, act_id=durable_run_act_id(family, run_id)))
        tasks = self.__dict__.setdefault("_now_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _record_finding_register(self, run_id: str, source_tag: str, text: str,
                                       started_at: Optional[datetime]) -> None:
        pool = self._pool_provider()
        if pool is None or self._reader is None or self._bus is None or not self.finding_register_embed_url:
            logger.info("curiosity_register_skipped run=%s reason=not_configured", run_id)
            return
        try:
            if await already_recorded(pool, run_id):
                return
            line = LINE_SELF_INQUIRY if source_tag == SELF_INQUIRY_TAG else LINE_INVESTIGATE
            graph = {kind: await asyncio.to_thread(self._reader.query, cypher)
                     for kind, cypher in REGISTER_CORPUS_CYPHER.items()}
            async with pool.acquire() as conn:
                letters = [dict(r) for r in await conn.fetch(REGISTER_LETTERS_SQL)]
                per_prior_raw = await conn.fetchval(REGISTER_PER_PRIOR_SQL, run_id)
                questions = {str(r["question_id"]): str(r["text"] or "")
                             for r in await conn.fetch(REGISTER_QUESTIONS_SQL)}
            items = register_corpus_items(graph, letters)
            detail: dict[str, Any] = {"line": line, "finding_text": text}
            if line == LINE_SELF_INQUIRY:
                definition = await asyncio.to_thread(read_self_definition, self._reader, run_id)
                lived = await asyncio.to_thread(read_lived_answers_for_run, self._reader, run_id)
                if definition is not None and (definition.text or definition.still_stands):
                    sd_detail: dict[str, Any] = {"text": definition.text}
                    if definition.question_id:
                        sd_detail["question_id"] = definition.question_id
                        detail["self_question_id"] = definition.question_id
                    if definition.still_stands:
                        sd_detail["still_stands"] = True
                    detail["self_definition"] = sd_detail
                elif lived:
                    detail["lived_answer"] = {"question_id": lived[0].question_id, "text": lived[0].text}
            question, question_ref, answer = run_question_and_answer(
                detail, per_prior=per_prior_list(per_prior_raw), questions=questions,
                prior_claims={str(r.get("prior_id")): str(r.get("text") or "") for r in graph.get("prior", [])},
                graph_findings=[str(r.get("text") or "") for r in graph.get("finding", []) if r.get("run_id") == run_id],
            )
            route = self.llm_route or "agent"
            async with httpx.AsyncClient() as client:
                written = await score_and_record(
                    pool=pool, run_id=run_id, line=line, question=question, question_ref=question_ref, answer=answer,
                    items=items, started_at=started_at, route=route,
                    embed=http_embedder(client, self.finding_register_embed_url),
                    judge=lambda: judge_finding(
                        self._bus, intake_channel=self.cortex_request_channel, gateway_service=self.llm_gateway_service,
                        source_ref=self._source_ref, route=route, question=question, answer=answer),
                )
            if written is not None:
                # The check after the sitting: an operational finding demotes the admitted Orion
                # question it answered (never a Juniper question; never on a judge error).
                await demote_after_finding(pool, written, enabled=self.self_question_door_enabled)
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_register_failed run=%s", run_id, exc_info=True)

    @contextlib.asynccontextmanager
    async def _words_watched(self, run_id: str, correlation_id: str, source_tag: str, *, deadline: Optional[float] = None):
        """Compare Orion's last known words with the graph before and after a curiosity turn (WAY_ROUND_CHANGES_ENABLED). Never raises
        into the turn, and never holds back what Orion writes. ``deadline`` (monotonic): past it nothing is compared, so a finished
        answer is not lost to it. The hourly pass finds the change then."""
        desk = self.mind_changes
        if desk is None or source_tag not in (INVESTIGATION_TAG, SELF_INQUIRY_TAG):
            yield
            return

        async def compare(why: str) -> None:
            room = MIND_CHANGE_TIMEOUT_SEC if deadline is None else min(MIND_CHANGE_TIMEOUT_SEC, deadline - time.monotonic())
            if room <= 0:
                logger.info("mind_change_not_compared why=%s run=%s reason=no_time_left", why, run_id)
                return
            try:
                await asyncio.wait_for(desk.compare(why), timeout=room)
            except Exception:  # noqa: BLE001 -- the hourly pass finds the change, only with a wider time
                logger.warning("mind_change_not_compared why=%s run=%s", why, run_id, exc_info=True)

        desk.turns.run_opened(run_id, correlation_id)
        try:
            await compare("run_start")
            try:
                yield
            except Exception:
                await compare("run_end")
                raise
            await compare("run_end")
        finally:
            desk.turns.run_closed(correlation_id)

    async def _spend_turn_started(self, run_id: str) -> None:
        """Snapshot every prior as the turn begins. Never raises into the turn."""
        if not self.spend_log_enabled or self._reader is None:
            return
        try:
            # None when unreadable: the start is still recorded, with no
            # snapshot. A retry may fill it in; the score refuses a start that
            # already carries this run's stamps, so unknown is never zero and
            # never a retry's partial number.
            states = await asyncio.to_thread(read_prior_states, self._reader)
            await record_turn_snapshot(self._pool_provider(), run_id, states)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_spend_turn_start_failed run=%s err=%s", run_id, exc)

    async def _spend_turn_ended(self, run_id: str, *, turn_ok: bool) -> None:
        """Diff against the start snapshot and record what the run moved.
        `turn_ok` is whether the turn produced text: a failed turn is still
        scored (it may have written before failing) but flagged, so its 0.0
        is not read as "tested, nothing moved"."""
        if not self.spend_log_enabled or self._reader is None:
            return
        try:
            pool = self._pool_provider()
            found, before = await load_turn_snapshot(pool, run_id)
            if not found:
                # No decision row: not an investigation Hub dispatched, or its
                # dispatch-time write failed. Nothing to score it against.
                return
            after = await asyncio.to_thread(read_prior_states, self._reader)
            revisions = await asyncio.to_thread(read_run_revisions, self._reader, run_id)
            outcome = diff_snapshots(before, after, run_id=run_id)
            agreement = revision_agreement(outcome, revisions) if revisions is not None else None
            await record_run_outcome(pool, run_id, outcome, agreement, turn_ok=turn_ok)
            logger.info(
                "curiosity_spend_outcome run=%s turn_ok=%s realized_nats=%s tested=%s moved=%s "
                "formed=%s moved_untested=%s unattributed=%s revision_agreement=%s",
                run_id,
                turn_ok,
                (
                    f"unknown({outcome.unknown_reason})"
                    if outcome.realized_nats is None
                    else f"{outcome.realized_nats:.4f}"
                ),
                outcome.n_tested,
                outcome.n_moved,
                outcome.n_formed,
                outcome.n_moved_untested,
                outcome.n_unattributed,
                agreement,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_spend_turn_end_failed run=%s err=%s", run_id, exc)

    async def _take_dream_hypotheses(self, view: WorldviewSnapshot, run_id: str) -> tuple:
        """Claim this run's dream hypotheses. () unless Orion could adopt one.

        Claiming stamps `offered_at`, and each hypothesis is offered once, so
        claim only when the prompt will actually show them: the same
        writable condition `build_kickoff_prompt` gates the section on.
        """
        if not self.dream_hypotheses_enabled or self.dream_hypotheses_per_run <= 0:
            return ()
        if not self.graph_enabled or view.is_unavailable or not run_id:
            return ()
        return await take_hypotheses_for_offer(
            self._pool_provider(), run_id=run_id, limit=self.dream_hypotheses_per_run
        )

    async def _read_today_fact(self, view: WorldviewSnapshot, now: datetime) -> Optional[str]:
        """The kickoff's "today so far" fact line, or None.

        Two GETs on orion-durable-runs, in parallel, under one short deadline: the frame
        (freshness and day) and the uncapped curiosity arc list (the frame's own list is
        capped and drops morning runs on a busy day). Any failure -- off, unreachable,
        slow, 404 before the first window commits, bad JSON -- is no line, never a
        failed or delayed kickoff."""
        if not self.temporal_self_fact_enabled:
            return None
        root = str(self.durable_runs_url or "").strip().rstrip("/")
        if not root:
            return None

        async def _get(client: httpx.AsyncClient, path: str) -> Any:
            resp = await client.get(f"{root}{path}")
            return resp.json() if resp.status_code == 200 else None

        try:
            async with httpx.AsyncClient(timeout=TEMPORAL_SELF_FACT_TIMEOUT_SEC) as client:
                frame, arcs = await asyncio.wait_for(
                    asyncio.gather(
                        _get(client, "/temporal-self/frame"),
                        _get(client, "/temporal-self/arcs?kind=curiosity"),
                        return_exceptions=True,
                    ),
                    timeout=TEMPORAL_SELF_FACT_TIMEOUT_SEC,
                )
        except Exception as exc:  # noqa: BLE001
            logger.info("curiosity_today_fact_unavailable err=%s", exc)
            return None
        if isinstance(frame, BaseException) or frame is None:
            logger.info("curiosity_today_fact_unavailable err=%s", frame or "no frame")
            return None
        fact = curiosity_today_fact(
            frame,
            now=now,
            thread_run_ids=thread_run_ids_from_view(view) if self.graph_enabled else (),
            curiosity_arcs=arcs if isinstance(arcs, dict) else None,
        )
        if fact is None:
            logger.info("curiosity_today_fact_withheld day=%s as_of=%s",
                        frame.get("day_id") if isinstance(frame, dict) else None,
                        frame.get("as_of") if isinstance(frame, dict) else None)
        return fact

    async def _read_personality_cue(self, now: datetime) -> PersonalityCueV1:
        """The kickoff's personality read-back cue. ``text == ""`` (with a skip reason) on
        any failure -- never a failed or delayed kickoff. Same deadline as the today fact;
        the kickoff gathers both, so they cost one wait, not two."""
        return await read_personality_cue(
            self.durable_runs_url, TEMPORAL_SELF_FACT_TIMEOUT_SEC,
            now=now, enabled=self.personality_cue_enabled,
        )

    # Consults (scripts/consult_loop.py): main sets this to ``lambda: consult_loop`` after both
    # exist. Class-level so a loop built without __init__ (tests) has no consults, not an error.
    consult_provider: Optional[Callable[[], Any]] = None

    def _consult_loop(self) -> Any:
        provider = self.consult_provider
        return provider() if provider is not None else None

    async def _offer_consult(self, *, run_id: str, line: str, finding_text: str) -> Optional[str]:
        """A plumbing finding Orion wanted to tell Juniper goes to a consult with Claude first.
        One consult per run, ever. Never raises into the investigation."""
        if line == LINE_WONDER:
            return None
        loop = self._consult_loop()
        if loop is None or not run_id or not (finding_text or "").strip():
            return None
        try:
            return await loop.offer(
                source_kind="curiosity_run", source_ref=f"curiosity_run:{run_id}",
                question=finding_text, detail=f"{line} line, run {run_id}",
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_consult_offer_failed run=%s err=%s", run_id, exc)
            return None

    async def _take_consult_outcomes(self, view: WorldviewSnapshot, run_id: str) -> tuple:
        """Claim consult outcomes Orion has not recorded on a belief: answered consults and
        Juniper's answers to briefs, each with the beliefs its source names as the graph holds
        them now (``belief_priors``; None when unreadable). Only when Orion can write the belief
        (same rule as corrections)."""
        if self._consult_loop() is None or not run_id:
            return ()
        if not self.graph_enabled or view.is_unavailable:
            return ()
        try:
            from scripts.consult_loop import take_outcomes

            taken = await take_outcomes(self._pool_provider(), run_id=run_id)
        except Exception as exc:  # noqa: BLE001 -- the run goes on without them
            logger.warning("curiosity_consult_outcomes_failed run=%s err=%s", run_id, exc)
            return ()
        if not taken:
            return ()
        try:
            prior_runs = await asyncio.to_thread(self._reader.query, PRIOR_RUNS_CYPHER)
            named = {cid: source_prior_ids(row, prior_runs) for cid, row in ((r["consult_id"], r) for r in taken)}
            current = await asyncio.to_thread(read_named_priors, self._reader, sorted({p for v in named.values() for p in v}))
        except Exception as exc:  # noqa: BLE001 -- the section says the beliefs could not be read
            logger.warning("curiosity_consult_priors_read_failed run=%s err=%s", run_id, exc)
            named, current = {}, None
        out = []
        for row in taken:
            ids = named.get(row["consult_id"], [])
            row["belief_priors"] = None if current is None else [current[p] for p in ids if current.get(p) is not None]
            out.append(row)
        return tuple(out)

    async def _stamp_consult_beliefs(self, run_id: str, *, release_missing: bool = True) -> None:
        """Which offered consult outcomes this run recorded: a finding with the expected id joined
        to a prior by an allowed edge (``orion.consult.beliefs.EDGES_FOR``). Read-only on the graph;
        the only writes are the consult rows. Never raises into the turn.

        Recorded: stamped. Not recorded: given back for a later run (the offer counted) when
        ``release_missing`` -- the run has ended. A durable attempt's turn end passes False: a retry
        of the same run still holds the prompt and may yet write it; the terminal run state settles
        it. A failed graph read keeps every claim: a blip must not spend an offer, and
        ``STALE_CLAIM_SEC`` reclaims a claim nothing else settles."""
        if not run_id:
            return
        try:
            from scripts.consult_loop import outcomes_offered_to, release_outcomes, stamp_belief

            pool = self._pool_provider()
            offered = await outcomes_offered_to(pool, run_id)
            if not offered:
                return
            cypher = consult_evidence_cypher(finding_id_for(r["consult_id"], r.get("ending")) for r in offered)
            if self._reader is None or cypher is None:
                logger.warning("curiosity_consult_beliefs_unreadable run=%s offered=%d", run_id, len(offered))
                return
            try:
                rows = await asyncio.to_thread(self._reader.query, cypher)
            except Exception as exc:  # noqa: BLE001 -- the claims stay; see docstring
                logger.warning("curiosity_consult_evidence_read_failed run=%s err=%s", run_id, exc)
                return
            found, wrong = recorded_evidence(offered, rows)
            for cid, (finding_id, prior_ids, writer) in found.items():
                await stamp_belief(pool, cid, run_id=writer or run_id, finding_id=finding_id, prior_ids=prior_ids)
            missing = [r["consult_id"] for r in offered if r["consult_id"] not in found]
            if missing and release_missing:
                await release_outcomes(pool, run_id, consult_ids=missing, refund=False)
            logger.info(
                "curiosity_consult_beliefs run=%s recorded=%s not_recorded=%s wrong_edge=%s released=%s", run_id,
                ",".join(f"{c}->{'+'.join(found[c][1])}" for c in found) or "-", ",".join(missing) or "-",
                ",".join(f"{c}:{'+'.join(v)}" for c, v in wrong.items()) or "-", bool(missing and release_missing),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_consult_beliefs_failed run=%s err=%s", run_id, exc)

    async def _take_juniper_answers(self, run_id: str) -> tuple:
        """What came of Orion's earlier questions for Juniper (scripts/curiosity_ask_juniper.py), claimed for this
        run. Not gated on the flag: a card opened while it was on still gets its answer back."""
        pool = self._pool_provider()
        if not run_id or pool is None:
            return ()
        try:
            from scripts.curiosity_ask_juniper import remember_card_answers, runs_without_a_card, take_answers

            await remember_card_answers(pool)  # an answer whose memory was not written when she gave it
            if self.ask_juniper_enabled:
                for missed in await runs_without_a_card(pool):
                    await self._ask_juniper(missed)
            taken = await take_answers(pool, run_id=run_id)
        except Exception as exc:  # noqa: BLE001 -- the run goes on without them; they stay unclaimed
            logger.warning("curiosity_juniper_answers_failed run=%s err=%s", run_id, type(exc).__name__)
            return ()
        return tuple(await self._with_juniper_guesses(pool, taken, run_id))

    async def _with_juniper_guesses(self, pool: Any, taken: list, run_id: str) -> list:
        """The answers with Orion's guess and her tap beside each, and any she tapped or corrected since a run saw them.
        Never raises: without it the run still gets her answers."""
        if not _juniper_guess_enabled():
            return taken
        try:
            from scripts import juniper_guess as jg

            for card in await jg.cards_waiting_for_a_stranger(pool):  # Hub went away before the second guess was made
                self._schedule_stranger(card)
            await jg.check_again(pool, self._reader)    # a tap whose check failed, say while the graph was away
            news = await jg.take_news(pool, run_id=run_id)
            try:
                return await jg.add_guesses(pool, [*taken, *news])
            except Exception:
                await jg.release_news(pool, run_id=run_id)
                raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_juniper_guesses_failed run=%s err=%s", run_id, type(exc).__name__)
            return taken

    def _schedule_stranger(self, card: dict) -> None:
        """The second guess, with only the card's words. In the background: it may wait for a GPU, and may be asked again to get the
        model that made Orion's guess. The route says nothing about the model: ``agent`` has four seats and three models."""
        from scripts import juniper_guess as jg

        ask_id, tasks = str(card["ask_id"]), self.__dict__.setdefault("_stranger_tasks", {})
        if ask_id in tasks:
            return

        async def run() -> None:
            try:
                await jg.ask_the_stranger(
                    self._pool_provider(), self._bus, card, route=self.llm_route or "agent", source=self._source_ref,
                    request_channel=self.cortex_request_channel, result_prefix=self.cortex_result_prefix)
            except Exception as exc:  # noqa: BLE001 -- the card stands without it; the next kickoff tries again
                logger.warning("juniper_guess_stranger_failed ask_id=%s err=%s", ask_id, type(exc).__name__)
            finally:
                tasks.pop(ask_id, None)

        tasks[ask_id] = asyncio.create_task(run())

    async def _keep_what_orion_took(self, run_id: str) -> None:
        """The one line a run may leave about an answer of hers it was shown. Never raises."""
        pool = self._pool_provider()
        if not run_id or pool is None or getattr(self, "_reader", None) is None:
            return
        try:
            from orion.curiosity.ask_juniper import parse_took, took_cypher
            from scripts import juniper_guess as jg

            if not jg.enabled() or not await jg.shown_to_run(pool, run_id=run_id):
                return
            rows = await asyncio.to_thread(self._reader.query, took_cypher(run_id))
            took = parse_took(rows[0]) if rows else None
            if took is not None:
                await jg.keep_what_was_taken(pool, run_id=run_id, ask_id=took[0], line=took[1])
        except Exception as exc:  # noqa: BLE001 -- the run's own result stands
            logger.warning("curiosity_juniper_took_failed run=%s err=%s", run_id, type(exc).__name__)

    async def _juniper_cards(self, shown: Sequence[Any]) -> tuple:
        """Ids and statuses of Orion's own recent cards, so an answer shown once can be looked up later. Never raises."""
        pool = self._pool_provider()
        if pool is None:
            return ()
        try:
            from scripts.curiosity_ask_juniper import recent_cards

            return tuple(await recent_cards(pool, but=[a["ask_id"] for a in shown]))
        except Exception as exc:  # noqa: BLE001 -- the run goes on without the list
            logger.warning("curiosity_juniper_cards_failed err=%s", type(exc).__name__)
            return ()

    async def _confirm_juniper_answers(self, run_id: str) -> None:
        """This run's turn ended with text, so Orion saw what its prompt held. Never raises."""
        pool = self._pool_provider()
        if not run_id or pool is None:
            return
        try:
            from scripts.curiosity_ask_juniper import confirm_answers

            await confirm_answers(pool, run_id=run_id)
            if _juniper_guess_enabled():
                from scripts import juniper_guess

                await juniper_guess.confirm_news(pool, run_id=run_id)
        except Exception as exc:  # noqa: BLE001 -- unconfirmed: offered again after a day
            logger.warning("curiosity_juniper_answers_confirm_failed run=%s err=%s", run_id, type(exc).__name__)
        await self._keep_what_orion_took(run_id)

    async def _release_juniper_answers(self, run_id: str) -> None:
        pool = self._pool_provider()
        if not run_id or pool is None:
            return
        try:
            from scripts.curiosity_ask_juniper import release_answers

            await release_answers(pool, run_id=run_id)
            if _juniper_guess_enabled():
                from scripts import juniper_guess

                await juniper_guess.release_news(pool, run_id=run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_juniper_answers_release_failed run=%s err=%s", run_id, type(exc).__name__)

    async def _ask_juniper(self, run_id: str) -> None:
        """A finished run that began from a reverie question may have left one for Juniper. Never raises."""
        pool = self._pool_provider()
        if not self.ask_juniper_enabled or not run_id or pool is None or self._reader is None:
            return
        try:
            from orion.curiosity.ask_juniper import ask_cypher, parse_ask
            from orion.curiosity.focus import REVERIE_CORRELATION_PREFIX, is_reverie_focus
            from scripts.curiosity_ask_juniper import ask_id_for, note_missing_outcome, open_card

            focus = (await read_focus_for_runs(pool, [run_id])).get(run_id)
            if focus is None or not is_reverie_focus(focus):
                return
            rows = await asyncio.to_thread(self._reader.query, ask_cypher(run_id))
            if not rows:
                await note_missing_outcome(pool, run_id=run_id)
                return
            question_id = str(focus.chat_correlation_id or "")[len(REVERIE_CORRELATION_PREFIX):]
            ask, guessing = parse_ask(rows[0]), _juniper_guess_enabled()
            if guessing and str(rows[0].get("ask_guess") or "").strip() and not ask.guess:
                logger.info("juniper_guess_dropped run=%s reason=not_in_the_agreed_form", run_id)
            guessed = guessing and bool(ask.guess)
            asked = await open_card(pool, run_id=run_id, ask=ask, **({"with_guess": True} if guessed else {}),
                                    refs=[f"reverie_question:{question_id}", f"curiosity_focus:{focus.focus_id}"])
            if asked == "asked" and guessed:
                self._schedule_stranger({"ask_id": ask_id_for(run_id), "question": ask.question, "why": ask.why,
                                         "found": ask.found})
        except Exception as exc:  # noqa: BLE001 -- the run's own result stands
            logger.warning("curiosity_ask_juniper_failed run=%s err=%s", run_id, type(exc).__name__)

    async def _release_consult_outcomes(self, run_id: str, *, refund: bool) -> None:
        try:
            from scripts.consult_loop import release_outcomes

            await release_outcomes(self._pool_provider(), run_id, refund=refund)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_consult_outcomes_release_failed run=%s err=%s", run_id, exc)

    async def _take_corrections(self, view: WorldviewSnapshot, run_id: str) -> tuple:
        """Claim this run's Orion's Day corrections, with each named prior as the graph holds
        it now. () unless Orion could re-test them: the same writable condition
        `build_kickoff_prompt` shows the section on (claiming means "shown to Orion")."""
        if not self.orion_day_corrections_enabled or not run_id:
            return ()
        if not self.graph_enabled or view.is_unavailable:
            return ()
        taken = await take_corrections(self._pool_provider(), run_id=run_id, limit=MAX_CORRECTIONS_PER_RUN)
        named = sorted({p for c in taken for p in c.prior_ids})
        if not named:
            return taken
        try:
            current = await asyncio.to_thread(read_named_priors, self._reader, named)
        except Exception as exc:  # noqa: BLE001 -- the section says the numbers could not be read
            logger.warning("curiosity_corrections_priors_read_failed run=%s err=%s", run_id, exc)
            current = None
        return tuple(dataclasses.replace(c, current_priors=current) for c in taken)

    async def _stamp_corrections(self, run_id: str) -> None:
        """After the turn: which named priors this run re-tested and moved, on each correction
        it was offered. Read-only on the graph (the turn-start snapshot and a fresh read); the
        only write is the correction row's outcome columns. Never raises into the turn.
        Not gated on the flag: corrections taken while it was on still get their outcome
        (one indexed lookup per measured turn)."""
        if not run_id:
            return
        try:
            pool = self._pool_provider()
            offered = await offered_corrections_for_run(pool, run_id)
            if not offered:
                return
            before = after = None
            if any(prior_ids for _, prior_ids in offered):
                _, before = await load_turn_snapshot(pool, run_id)
                if self._reader is not None:
                    after = await asyncio.to_thread(read_prior_states, self._reader)
            for correction_id, prior_ids in offered:
                # A correction that named no prior claims no belief movement: stamped empty.
                result = correction_outcome(prior_ids, before, after, run_id=run_id) if prior_ids else ([], [])
                if result is None:
                    logger.warning(
                        "curiosity_correction_outcome_unknown run=%s correction_id=%s reason=no_end_snapshot",
                        run_id, correction_id,
                    )
                    continue
                retested, moved = result
                await stamp_correction_outcome(
                    pool, correction_id=correction_id, run_id=run_id, retested=retested, moved=moved,
                )
                logger.info(
                    "curiosity_correction_outcome run=%s correction_id=%s named=%d retested=%s moved=%s",
                    run_id, correction_id, len(prior_ids), ",".join(retested) or "-",
                    "unknown" if moved is None else (",".join(moved) or "-"),
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_correction_outcome_failed run=%s err=%s", run_id, exc)

    async def _take_focus(self, view: WorldviewSnapshot, run_id: str):
        """Claim the one pending curiosity focus for this run. None unless Orion could record a
        disposition for it: the same writable condition the kickoff shows the section on
        (claiming means "shown to Orion"). Called only from `_investigate`, after every gate."""
        if not self.focus_enabled or not run_id:
            return None
        if not self.graph_enabled or view.is_unavailable:
            return None
        return await take_focus(self._pool_provider(), run_id=run_id)

    async def _claim_carried_question(self, carried: _CarriedRun, view: WorldviewSnapshot) -> Optional[str]:
        """Write the question this run carries as already taken by it. Returns the hold, or None. The same
        writable condition as `_take_focus`; but there a run goes on without a focus, and here it must not."""
        pool = self._pool_provider()
        if not self.focus_enabled or not self.graph_enabled or view.is_unavailable or pool is None:
            return CARRY_NOT_RECORDED_REASON
        carried.claim_tried = True
        try:
            try:
                carried.focus = await carry_focus(pool, carried.question, run_id=str(carried.run_id))
            except FocusAlreadyAsked as exc:
                # A kickoff lost on the way must not lose the question. Only admitted runs are registered.
                if not self.durable_admission_enabled or not (lost := await free_unregistered(pool, exc.focus.focus_id)):
                    raise
                await self._give_back_lost(lost)
                carried.focus = await carry_focus(pool, carried.question, run_id=str(carried.run_id))
            if carried.claimed is not None:
                await carried.claimed(str(carried.run_id))
        except FocusAlreadyAsked as exc:
            logger.info("curiosity_carried_question_refused run=%s detail=%s", carried.run_id, exc)
            carried.earlier_run_id = exc.focus.offered_run_id
            return CARRY_ALREADY_ASKED_REASON
        except Exception as exc:  # noqa: BLE001 -- held, never run without its question or its caller's record
            logger.warning("curiosity_carried_question_write_failed run=%s err=%s", carried.run_id, exc)
            return CARRY_NOT_RECORDED_REASON
        return None

    def _focus_anchor(self, focus, run_id: str) -> Optional[CuriosityFocusAnchorV1]:
        """The typed focus for the governor's task anchor, or None (no focus, or a row that does
        not fit the contract -- logged; the kickoff still shows the focus)."""
        if focus is None:
            return None
        graph = str(self.graph_own or "")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{0,64}", graph):
            graph = ""  # outside the contract's charset: left out, not fatal
        try:
            return CuriosityFocusAnchorV1(
                focus_id=str(focus.focus_id),
                run_id=run_id,
                question=" ".join(str(focus.question or "").split())[:FOCUS_QUESTION_MAX_CHARS],
                origin=focus.origin,
                graph=graph,
            )
        except Exception as exc:  # noqa: BLE001 -- the anchor is a safety net, never a gate
            logger.warning("curiosity_focus_anchor_invalid run=%s focus_id=%s err=%s", run_id, focus.focus_id, exc)
            return None

    @staticmethod
    def _focus_parent_act_id(focus) -> Optional[str]:
        """Prime's question act when this run took Prime's question (issue #5590), else None: a focus from a chat,
        from Juniper or from the self-question door has no question act."""
        return question_act_id(str(focus.focus_id)) if focus is not None and is_prime_focus(focus) else None

    async def _stamp_focus(self, run_id: str, *, turn_ok: bool) -> None:
        """Turn end: the focus this run took becomes `ran` (with the disposition the run wrote on
        its :TurnOutcome; none = unknown) or `failed`. Read-only on the graph. Never raises.
        Not gated on the flag: a focus taken while it was on still gets its outcome."""
        if not run_id:
            return
        try:
            pool = self._pool_provider()
            if pool is None:
                return
            if run_id not in await read_focus_for_runs(pool, [run_id]):
                return
            disposition, raw, graph_read = (None, None, False)
            if self._reader is not None:
                disposition, raw, graph_read = await asyncio.to_thread(read_disposition, self._reader, run_id)
            focus_id = await stamp_focus_outcome(
                pool, run_id=run_id, turn_ok=turn_ok, disposition=disposition, disposition_raw=raw,
                graph_read=graph_read,
            )
            logger.info(
                "curiosity_focus_outcome run=%s focus_id=%s turn_ok=%s disposition=%s graph_read=%s",
                run_id, focus_id, turn_ok, disposition or ("unknown:" + raw if raw else "unknown"), graph_read,
            )
        except Exception as exc:  # noqa: BLE001 -- the turn's own result stands
            logger.warning("curiosity_focus_outcome_failed run=%s err=%s", run_id, exc)

    async def _durable_run_started(self, run_id: str) -> Optional[bool]:
        """Whether durable-runs' history for this run holds its own `run.started` event. None
        on any doubt (unreachable, unknown run): callers keep claims then."""
        root = str(self.durable_runs_url or "").strip().rstrip("/")
        if not root or not run_id:
            return None
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{root}/runs/{run_id}")
            if resp.status_code != 200:
                return None
            history = resp.json().get("history") or []
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_run_started_check_failed run=%s err=%s", run_id, exc)
            return None
        return any(isinstance(e, dict) and e.get("event") == "run.started" for e in history)

    async def _settle_focus_after_run_end(self, run_id: str, *, completed: bool = False) -> None:
        """A durable investigate run ended while its focus is still `taken` (no turn end stamped
        it). Completed: stamp it now (the disposition is re-read from the graph). Otherwise:
        never started, give the focus back; started, Orion may have seen it, so it is `failed`
        and never re-queued; in doubt, left `taken` (the stale sweep in `take_focus` ends it)."""
        try:
            pool = self._pool_provider()
            if pool is None or not run_id:
                return
            row = (await read_focus_for_runs(pool, [run_id])).get(run_id)
            if row is None or row.status != FOCUS_TAKEN:
                return
            if completed:
                await self._stamp_focus(run_id, turn_ok=True)
                return
            started = await self._durable_run_started(run_id)
            if started is False:
                status = await release_focus(pool, run_id=run_id)
                logger.info("curiosity_focus_released_unstarted run=%s focus_id=%s now=%s", run_id, row.focus_id, status)
            elif started is True:
                await fail_focus(pool, run_id=run_id)
                logger.info("curiosity_focus_outcome run=%s focus_id=%s turn_ok=False disposition=unknown "
                            "reason=run_ended_without_turn_end", run_id, row.focus_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_focus_settle_failed run=%s err=%s", run_id, exc)

    async def _run_started(self, run_id: str) -> Optional[bool]:
        """Whether a durable run reached its turn: its own `run.started` event in durable-runs'
        history (GET /runs/{id}). None on any doubt (unreachable, unknown run)."""
        root = str(self.durable_runs_url or "").strip().rstrip("/")
        if not root or not run_id:
            return None
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{root}/runs/{run_id}")
            if resp.status_code != 200:
                return None
            history = resp.json().get("history") or []
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_run_started_check_failed run=%s err=%s", run_id, exc)
            return None
        return any(isinstance(e, dict) and e.get("event") == "run.started" for e in history)

    async def _release_offers_after_failed_run(self, run_id: str) -> None:
        """A durable run that ended failed, abandoned or cancelled.

        Orion's Day corrections: given back only when the run never started (on any doubt the
        claim is kept -- a lost offer is recoverable by the next day's letter, a double offer is
        not). Consult outcomes: a started run may have recorded some, so they are read back
        first; the rest go back (the offer refunded when the run never started). A finding is
        MERGEd on its fixed id, so a re-offer cannot write a second one."""
        if not run_id:
            return
        started = await self._run_started(run_id)
        if self.orion_day_corrections_enabled and started is False:
            await release_corrections(self._pool_provider(), run_id=run_id)
            logger.info("curiosity_corrections_released_unstarted run=%s", run_id)
        if started is False:
            await self._release_consult_outcomes(run_id, refund=True)
            await self._release_juniper_answers(run_id)
        else:
            await self._stamp_consult_beliefs(run_id)

    async def _release_offers(
        self, run_id: str, *, dream: bool, corrections: bool = False,
        focus: bool = False, consults: bool = False, answers: bool = False,
    ) -> None:
        """Give back what this run claimed but Orion never saw (cancelled before the turn)."""
        if answers:
            await self._release_juniper_answers(run_id)
        if consults:
            await self._release_consult_outcomes(run_id, refund=True)
        if focus:
            await release_focus(self._pool_provider(), run_id=run_id)
        if dream:
            await release_hypotheses_for_run(self._pool_provider(), run_id=run_id)
        if corrections:
            await release_corrections(self._pool_provider(), run_id=run_id)

    async def _read_peer_briefs_for_nudge(self) -> tuple:
        """Unused PeerBriefs for kickoff soft-nudge (RO_QUERY only).

        Combines ok + refused/failed rows so `format_soft_nudge` can show both
        "peer looked" and "could not hire". Empty on any graph fault — silence
        over a false peer section.
        """
        if self._reader is None:
            return ()
        reader = self._reader

        def _read() -> tuple:
            rows: list[dict[str, Any]] = []
            try:
                rows.extend(reader.query(UNUSED_OK_BRIEFS_CYPHER))
            except Exception as exc:  # noqa: BLE001
                logger.warning("curiosity_peer_briefs_ok_read_failed err=%s", exc)
            try:
                rows.extend(reader.query(REFUSED_OR_FAILED_RECENT_CYPHER))
            except Exception as exc:  # noqa: BLE001
                logger.warning("curiosity_peer_briefs_refused_read_failed err=%s", exc)
            return tuple(list_unused_ok_briefs_from_rows(rows))

        try:
            return await asyncio.to_thread(_read)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_peer_briefs_read_failed err=%s", exc)
            return ()

    async def _read_turn_result(
        self, run_id: str
    ) -> Tuple[
        Optional[TurnOutcome],
        Optional[dict[str, int]],
        list[tuple[int, str]],
        Optional[FindingConnectivity],
    ]:
        """What the turn left behind in Orion's own graph.

        A `None` footprint means the graph could not answer, which is NOT the
        same as Orion having written nothing -- see `read_run_footprint`. The
        same rule holds for the connectivity read next to it.

        All four reads share ONE `to_thread` hop rather than getting their own.
        They are sequential queries against the same reader either way, and
        splitting them would buy no concurrency while giving a partial result
        four ways to be half-populated."""
        if self._reader is None:
            return None, None, [], None
        reader = self._reader

        def _read() -> Tuple[
            Optional[TurnOutcome],
            Optional[dict[str, int]],
            list[tuple[int, str]],
            Optional[FindingConnectivity],
        ]:
            return (
                read_turn_outcome(reader, run_id),
                read_run_footprint(reader, run_id),
                read_hop_notes(reader, run_id),
                read_finding_connectivity(reader, run_id),
            )

        try:
            return await asyncio.to_thread(_read)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_turn_result_read_failed run=%s err=%s", run_id, exc)
            return None, None, [], None

    # --- the tick ----------------------------------------------------------

    @property
    def effective_cooldown_sec(self) -> float:
        """The spacing actually enforced -- the configured floor, or the
        window spread over the cap, whichever is longer."""
        return paced_cooldown_sec(
            min_cooldown_sec=self.min_cooldown_sec,
            daily_cap=self.daily_cap,
            start_hour=self.window_start_hour,
            end_hour=self.window_end_hour,
        )

    @property
    def effective_self_inquiry_cooldown_sec(self) -> float:
        """Same derivation as `effective_cooldown_sec`, for the self line's
        own cap and floor. Three a day over an 08-22 window is one every
        4h40m, floored by HUB_CURIOSITY_SELF_INQUIRY_MIN_COOLDOWN_SEC."""
        return paced_cooldown_sec(
            min_cooldown_sec=self.self_inquiry_min_cooldown_sec,
            daily_cap=self.self_inquiry_daily_cap,
            start_hour=self.window_start_hour,
            end_hour=self.window_end_hour,
        )

    @property
    def effective_self_sense_eval_cooldown_sec(self) -> float:
        """Same derivation as the other two lines. With `daily_cap=1` this is
        close to trivial -- there is really only "already ran today" versus
        "hasn't" -- but the shape stays identical to the other two lines
        rather than special-casing cap=1."""
        return paced_cooldown_sec(
            min_cooldown_sec=self.self_sense_eval_min_cooldown_sec,
            daily_cap=self.self_sense_eval_daily_cap,
            start_hour=self.window_start_hour,
            end_hour=self.window_end_hour,
        )

    def _rest_drive_cooldown(self, base_sec: float, now: datetime) -> Optional[float]:
        if self.rest_drive_reader is None:
            return None
        return self.rest_drive_reader.cooldown_sec(base_sec, now)

    def _arousal_level(self, line_enabled: bool, now: datetime) -> Optional[str]:
        """A fresh arousal level for a line whose flag is on, else None (= today)."""
        if not line_enabled or self.arousal_reader is None:
            return None
        return self.arousal_reader.level(now)

    def _arousal_engaged_cooldown(self, base_sec: float, now: datetime) -> Optional[float]:
        if not self.arousal_pacing_enabled or self.arousal_reader is None:
            return None
        return engaged_cooldown_sec(base_sec, self.arousal_reader.view(now), self.arousal_engaged_cooldown_multiplier)

    @property
    def window_configured(self) -> bool:
        return window_is_configured(self.window_start_hour, self.window_end_hour)

    def _roll_daily_counter(self, now: datetime) -> None:
        today = now.date().isoformat()
        if self._done_today_date != today:
            self._done_today_date = today
            self._done_today = 0
        if self._self_done_today_date != today:
            self._self_done_today_date = today
            self._self_done_today = 0
        if self._sense_eval_done_today_date != today:
            self._sense_eval_done_today_date = today
            self._sense_eval_done_today = 0
        if self._wonder_done_today_date != today:
            self._wonder_done_today_date = today
            self._wonder_done_today = 0

    def _seconds_since_last_in_process(self, line: str = LINE_INVESTIGATE) -> Optional[float]:
        if line == LINE_SELF_INQUIRY:
            last = self._self_last_monotonic
        elif line == LINE_WONDER:
            last = self._wonder_last_monotonic
        elif line == LINE_SELF_SENSE_EVAL:
            last = self._sense_eval_last_monotonic
        else:
            last = self._last_investigation_monotonic
        if last is None:
            return None
        return time.monotonic() - last

    def _done_today_in_process(self, line: str = LINE_INVESTIGATE) -> int:
        if line == LINE_SELF_INQUIRY:
            return self._self_done_today
        if line == LINE_WONDER:
            return self._wonder_done_today
        if line == LINE_SELF_SENSE_EVAL:
            return self._sense_eval_done_today
        return self._done_today

    def _daily_key(self, now: datetime, line: str = LINE_INVESTIGATE) -> str:
        # Keyed on the operator's LOCAL date, not UTC. "3 per day" meaning
        # 18:00-to-18:00 for someone in MDT is not what the setting says.
        local = now.astimezone(self._tz) if self._tz else now
        _, prefix, _ = _line_keys(line)
        return f"{prefix}{local.date().isoformat()}"

    async def _read_persisted_state(
        self, now: datetime, line: str = LINE_INVESTIGATE
    ) -> tuple[Optional[float], int]:
        """(seconds since last investigation, count so far today) from Redis.

        Fail-open to in-process state -- an unreadable Redis must not silently
        freeze Orion's curiosity."""
        redis = getattr(self._bus, "redis", None)
        cooldown_key, _, _ = _line_keys(line)
        if redis is None:
            return self._seconds_since_last_in_process(line), self._done_today_in_process(line)
        since: Optional[float] = None
        count = 0
        try:
            raw = await redis.get(cooldown_key)
            if raw is not None:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                last = datetime.fromisoformat(str(raw))
                if last.tzinfo is None:
                    last = last.replace(tzinfo=timezone.utc)
                since = max(0.0, (now - last).total_seconds())
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_cooldown_read_failed", exc_info=True)
        try:
            raw_count = await redis.get(self._daily_key(now, line))
            if raw_count is not None:
                count = int(raw_count)
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_daily_count_read_failed", exc_info=True)
        return since, count

    async def _read_last_run_id(self, line: str = LINE_INVESTIGATE) -> Optional[str]:
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return None
        _, _, last_run_key = _line_keys(line)
        try:
            raw = await redis.get(last_run_key)
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_last_run_read_failed", exc_info=True)
            return None
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        value = str(raw).strip()
        # Validated here as well as at the Cypher builder: a junk value in
        # Redis must read as "no previous run", never as a query fragment.
        return value if _RUN_ID_RE.match(value) else None

    async def _refund_investigation(
        self, previous_stamp: Optional[str], line: str = LINE_INVESTIGATE, *, counted: bool = True
    ) -> None:
        """Give back a slot a turn never got to use.

        ONLY on cancellation, and that distinction is the whole design. The
        counter is written BEFORE the turn on purpose: a turn that errors, times
        out, or gets deferred still consumes its slot, because otherwise a
        reliably failing turn retries every tick forever. That protection has to
        survive this.

        A cancellation is not a failing turn. It means the event loop is going
        away -- Hub got SIGTERM because the container is being replaced -- which
        is the host being rebuilt, not Orion failing at anything. Measured
        twice: run `5fd3349e2ba7` (2026-08-27 06:17) and `8d1e2fa92879`
        (2026-08-28 04:51) were each killed minutes in by a redeploy, wrote
        nothing, and each still cost a slot and stamped the cooldown. Two of
        twelve daily runs spent on being restarted.

        A crash-loop cannot farm this: every refund costs a full container
        start, so the rate is bounded by how fast something can restart Hub, not
        by the tick.

        The previous stamp is RESTORED rather than deleted -- deleting it would
        report "never investigated", which reads as eligible-immediately and
        would let a redeploy storm start a turn per restart.
        """
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return
        cooldown_key, _, _ = _line_keys(line)
        try:
            now = datetime.now(timezone.utc)
            key = self._daily_key(now, line)
            current = await redis.get(key)
            if current is not None and counted:
                await redis.decr(key)
            if previous_stamp:
                await redis.setex(cooldown_key, _STATE_TTL_SEC, previous_stamp)
            else:
                await redis.delete(cooldown_key)
            if line == LINE_SELF_INQUIRY:
                self._self_done_today = max(0, self._self_done_today - 1)
            elif line == LINE_SELF_SENSE_EVAL:
                self._sense_eval_done_today = max(0, self._sense_eval_done_today - 1)
            else:
                self._done_today = max(0, self._done_today - 1)
            logger.warning(
                "curiosity_investigation_refunded -- the turn was cancelled "
                "before it finished, which means Hub is shutting down rather "
                "than the turn failing; the slot is given back"
            )
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_state_refund_failed", exc_info=True)

    async def _give_back_lost(self, lost: list[LostRun]) -> None:
        """The daily slot of each carried run that never reached orion-durable-runs: nothing ran for it. On the day it
        was counted, and once, because each lost run is freed once. Its cooldown stamp stays."""
        redis = getattr(self._bus, "redis", None)
        for run in lost if redis is not None else ():
            try:
                key = self._daily_key(run.sent_at)
                if int(await redis.get(key) or 0) > 0:
                    await redis.decr(key)
            except Exception:  # noqa: BLE001
                logger.warning("curiosity_lost_run_refund_failed", exc_info=True)

    async def _record_investigation(
        self, now: datetime, run_id: str, line: str = LINE_INVESTIGATE
    ) -> bool:
        """Persist the cooldown stamp, today's counter, and this run's id. True when the counter went up."""
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return False
        counted = False
        cooldown_key, _, last_run_key = _line_keys(line)
        try:
            # Two days of TTL so the counter cannot outlive its own date key.
            await redis.setex(cooldown_key, _STATE_TTL_SEC, now.isoformat())
            key = self._daily_key(now, line)
            await redis.incr(key)
            counted = True
            await redis.expire(key, _STATE_TTL_SEC)
            # Longer than the others on purpose: a continuation note should
            # survive a quiet weekend. Seven days.
            await redis.setex(last_run_key, 604800, run_id)
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_state_write_failed", exc_info=True)
        return counted

    async def _queued_investigations(self) -> Optional[int]:
        """Investigation briefs accepted by orion-durable-runs and still waiting
        for a GPU hold, or None when it could not be read."""
        pool = self._pool_provider()
        if pool is None:
            return None
        try:
            async with pool.acquire() as conn:
                return int(await conn.fetchval(QUEUED_INVESTIGATIONS_SQL) or 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_queue_backlog_unreadable err=%s", str(exc)[:200])
            return None

    async def open_self_inquiry_run(self) -> Optional[str]:
        """The self-inquiry run that is waiting or running, or None: there is none, or it could not be read."""
        pool = self._pool_provider()
        if pool is None:
            return None
        try:
            async with pool.acquire() as conn:
                run_id = await conn.fetchval(OPEN_SELF_INQUIRY_SQL)
        except Exception as exc:  # noqa: BLE001 -- an unreadable count must not silence Juniper's request
            logger.warning("curiosity_open_self_inquiry_unreadable err=%s", str(exc)[:200])
            return None
        return str(run_id) if run_id else None

    async def _queue_backlog_blocks(self) -> bool:
        """True when admitting a new brief would put it behind the cap.

        Only on the admitted durable path -- in-process runs never queue. Fails
        OPEN on an unreadable count, loudly: the cap protects prompt freshness,
        which the turn-start drift preamble also covers, so a broken read must
        not silence the line."""
        cap = self.max_queued_investigations
        if cap <= 0 or not (self.kickoff_via_cortex and self.durable_admission_enabled):
            return False
        queued = await self._queued_investigations()
        if queued is None or queued < cap:
            return False
        logger.info(
            "curiosity_investigation_blocked reason=%s queued=%s cap=%s",
            QUEUE_BACKLOG_BLOCK_REASON, queued, cap,
        )
        return True

    async def _read_cooldown_stamp(self, line: str = LINE_INVESTIGATE) -> Optional[str]:
        """The persisted cooldown stamp as written, or None."""
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return None
        cooldown_key, _, _ = _line_keys(line)
        try:
            raw = await redis.get(cooldown_key)
        except Exception:  # noqa: BLE001
            return None
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="replace")
        return str(raw) if raw else None

    async def _read_study_material(self, now: datetime) -> StudyMaterial:
        """Read both stores. Never raises -- an unreadable store is reported as
        `unavailable`, which is a DIFFERENT state from an empty one."""
        pool = self._pool_provider()
        if pool is None:
            return StudyMaterial(generated_at=now, unavailable_reason="no_pool")
        try:
            async with pool.acquire() as conn:
                approved_counts = await conn.fetch(APPROVED_COUNT_SQL)
                approved_rows = await conn.fetch(
                    APPROVED_SAMPLE_SQL, self.crystallization_sample
                )
                relation_counts = await conn.fetch(RELATION_COUNT_SQL)
                relation_rows = await conn.fetch(RELATION_SAMPLE_SQL, self.relation_sample)
                resolvable = await conn.fetchval(RELATION_RESOLVABLE_SQL)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_study_material_read_failed err=%s", exc, exc_info=True)
            return StudyMaterial(
                generated_at=now, unavailable_reason=f"query_failed:{type(exc).__name__}"
            )
        material = assemble_study_material(
            now=now,
            approved_counts=approved_counts,
            approved_rows=approved_rows,
            relation_counts=relation_counts,
            relation_rows=relation_rows,
            relation_resolvable=int(resolvable or 0),
        )
        material.local_timezone = self.timezone_name
        material.unresolved = await self._read_unresolved_percepts(pool)
        material.street_captions = await self._read_street_captions(pool, now=now)
        material.street_day = await self._read_street_day(pool)
        return material

    async def _read_street_day(self, pool: Any) -> Any:
        """The walkway's newest day rollup (2026-10-18, vision_rollup): own read, own
        failure -- a missing table costs this card only. Empty stream list = off."""
        ids = [s for s in self.street_stream_ids if s]
        if not ids:
            return None
        try:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(STREET_DAY_ROLLUP_SQL, ids)
        except Exception as exc:  # noqa: BLE001
            logger.info("curiosity_street_day_unreadable err=%s", type(exc).__name__)
            return None
        return build_street_day_card(row)

    async def _read_street_captions(self, pool: Any, *, now: datetime) -> list:
        """What the walkway (street) camera said lately (2026-10-15): the newest
        distinct captions from `street_stream_ids` only -- never the room
        cameras. Own read, own failure, like `_read_unresolved_percepts`: any
        error costs this section only. Empty stream list = off, no query.
        """
        ids = [s for s in self.street_stream_ids if s]
        if not ids:
            return []
        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    STREET_CAPTIONS_RECENT_SQL,
                    ids,
                    DEFAULT_STREET_CAPTION_LOOKBACK_HOURS,
                    STREET_CAPTION_FETCH_ROWS,
                )
        except Exception as exc:  # noqa: BLE001
            logger.info("curiosity_street_captions_unreadable err=%s", type(exc).__name__)
            return []
        return build_street_caption_cards(rows, now=now)

    async def _read_unresolved_percepts(self, pool: Any) -> list:
        """Recent percepts Orion's cameras could not name (walkway spec idea 4),
        any camera; each card names its own from the row's stream_id.

        Its own read, its own failure: `vision_unresolved` ships as a manual
        migration, so on a host that has not applied it this query raises
        UndefinedTable. That must cost this section only -- never flip the
        whole menu to `unavailable`, which would block the run.
        """
        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    UNRESOLVED_RECENT_SQL,
                    DEFAULT_UNRESOLVED_LOOKBACK_HOURS,
                    DEFAULT_UNRESOLVED_SAMPLE,
                )
        except Exception as exc:  # noqa: BLE001
            logger.info("curiosity_unresolved_percepts_unreadable err=%s", type(exc).__name__)
            return []
        return build_unresolved_cards(rows)

    async def _pg_role_missing(self) -> bool:
        """Does the role the FCC sandbox connects as exist? True if it does NOT.

        A DETERMINISTIC GATE, not a courtesy check. Without it, a dropped or
        renamed `orion_readonly` produces a turn that spends its whole budget
        discovering it cannot authenticate, then writes an articulate paragraph
        about being unable to reach its memory -- which lands in the journal
        looking like a finding. AGENTS.md: the right fix for a silent
        dependency is a failing gate, not a hopeful prompt.

        Unreadable answers as "present": Hub's own pool being unavailable is
        already caught by `stores_unavailable` one step later, and guessing
        `missing` here would block on the wrong evidence.
        """
        pool = self._pool_provider()
        if pool is None:
            return False
        try:
            async with pool.acquire() as conn:
                found = await conn.fetchval(PG_ROLE_EXISTS_SQL, self.pg_readonly_role)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_pg_role_check_failed err=%s", exc)
            return False
        return found is None

    @overload
    async def tick(self, *, force: bool = False) -> Optional[str]: ...

    @overload
    async def tick(self, *, carry: CarriedQuestion, skip: frozenset = frozenset(),
                   claimed: Optional[Callable[[str], Awaitable[None]]] = None) -> CarriedRunResult: ...

    async def tick(
        self, *, force: bool = False, skip: frozenset = frozenset(), carry: Optional[CarriedQuestion] = None,
        claimed: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> Optional[str] | CarriedRunResult:
        """One decision. Returns the block reason, or None if it investigated.

        With `carry`, the run is asked for one question, and the answer is a `CarriedRunResult`.
        `skip` may name `cooldown` and `daily_cap` and nothing else: unlike `force`, the resting
        model host, the time window, tiredness, arousal, the queue backlog, the energy hold and
        every health gate still hold it. The pending focus is neither shown nor taken nor offered
        to the planner; it waits for the next regular run. The run stamps the cooldown and the
        daily count like any other. A hold spends nothing, so the same question can be asked again.
        Without `kickoff_via_cortex` this waits for the whole turn. `claimed` is told the run's id once
        the question is written as taken by it, before the run leaves Hub; if it fails, the run is held.

        `force` SKIPS THE SCHEDULING GATE AND NOTHING ELSE -- cooldown, daily
        cap, and the waking window. Those exist to bound cost and to keep Orion
        off Juniper's small hours; an
        operator asking for a run on purpose has already made that call. The
        energy-stakes hold is discretionary-spend only and is skipped too. Every
        other gate still applies -- `enabled`, the Postgres role, the graph ACL,
        the stores, whether there is any material -- because those answer "can
        this run work at all", which an operator cannot override by wanting it.

        The run is still RECORDED: it stamps the cooldown and increments the
        daily counter like any other. A forced run that did not count would make
        the counter lie, and the counter is what the atlas page compares against
        to notice a run that left no trace.
        """
        if carry is None:
            if skip or claimed is not None:
                raise ValueError("skip is only for a run that carries its question")
            return await self._tick(force=force)
        if force:
            raise ValueError("force is the operator's; a carried question uses skip")
        if not_pacing := frozenset(skip) - PACING_ONLY_REASONS:
            raise ValueError(f"a carried question cannot skip {sorted(not_pacing)}")
        run = _CarriedRun(question=carry, claimed=claimed)
        try:
            reason = await self._tick(skip=frozenset(skip), carried=run)
        except Exception:
            if not run.handed_over:
                raise
            # The run happened and something after it broke. The caller must still learn its id.
            logger.exception("curiosity_carried_run_error run=%s", run.run_id)
            await fail_focus(self._pool_provider(), run_id=run.run_id)  # only if no turn end was stamped
            reason = None
        finally:
            if run.claim_tried and not run.handed_over:
                # No run exists for it: everything it claimed or spent is given back, and it can be asked again.
                await self._release_offers(run.run_id, dream=True, corrections=True, focus=True, consults=True,
                                           answers=True)
                if run.spent:
                    await self._refund_investigation(run.previous_stamp, counted=run.counted)
                    self._last_investigation_monotonic, self._done_today = run.previous_in_process
        return run.result(reason)

    async def _scheduling_inputs(self, now: datetime) -> SchedulingGateInputs:
        since_last, done_today = await self._read_persisted_state(now)
        return SchedulingGateInputs(
            enabled=self.enabled,
            seconds_since_last=since_last,
            min_cooldown_sec=self.effective_cooldown_sec,
            rest_drive_cooldown_sec=self._rest_drive_cooldown(self.effective_cooldown_sec, now),
            arousal_level=self._arousal_level(self.arousal_pacing_enabled, now),
            arousal_engaged_cooldown_sec=self._arousal_engaged_cooldown(self.effective_cooldown_sec, now),
            done_today=done_today,
            daily_cap=self.daily_cap,
            # `None` disables the window for this tick. A zone that failed
            # to load means every local hour is a guess, and a guessed
            # window is worse than none: it would run Orion at the wrong
            # hours while the config insists it is bounded.
            local_hour=(
                now.astimezone(self._tz).hour
                if (self.window_configured and self._tz_loaded)
                else None
            ),
            window_start_hour=self.window_start_hour,
            window_end_hour=self.window_end_hour,
        )

    async def carried_hold_now(self) -> Optional[str]:
        """What would hold a run that carries its own question if it were asked for now, or None. The quick checks of
        `tick(carry=...)` only, in its order: starting one can still meet a later hold. Starts, spends and publishes nothing."""
        now = datetime.now(timezone.utc)
        self._roll_daily_counter(now)
        if self.rest_drive_reader is not None:
            await self.rest_drive_reader.refresh(self._bus, now)
        if self.arousal_reader is not None:
            await self.arousal_reader.refresh(self._bus, now)
        if LLM_HOST in await self._rest.refresh(lambda: self._bus.redis):
            return "host_resting"
        if self._run_lock.locked():
            return "already_running"
        hold = scheduling_block_reason(await self._scheduling_inputs(now), ignore=PACING_ONLY_REASONS)
        if hold is None and await self._queue_backlog_blocks():
            return QUEUE_BACKLOG_BLOCK_REASON
        return hold

    async def _tick(
        self, *, force: bool = False, skip: frozenset = frozenset(), carried: Optional[_CarriedRun] = None,
    ) -> Optional[str]:
        now = datetime.now(timezone.utc)
        # The operator's run and a carried question ask for THIS line, so the other two do not go first.
        asked_for = force or carried is not None
        self._roll_daily_counter(now)
        if self.rest_drive_reader is not None:
            # One Redis GET per tick; the three lines below judge it at `now`.
            await self.rest_drive_reader.refresh(self._bus, now)
        if self.arousal_reader is not None:
            await self.arousal_reader.refresh(self._bus, now)

        # A question whose own run never reached durable-runs must not read as asked for good (Orion, PR #5872).
        if not asked_for and self.durable_admission_enabled and (pool := self._pool_provider()) is not None:
            await self._give_back_lost(await free_unregistered(pool))

        if not asked_for and await self._tick_self_now_reread(now=now) == "dispatched":
            return "dispatched"

        # Every line below needs Orion's model host. While it is powered down on purpose a started run would only sit in
        # the GPU queue until its deadline and be recorded as a failed one. An operator's forced run still queues.
        if not force and LLM_HOST in await self._rest.refresh(lambda: self._bus.redis):
            logger.info("curiosity_investigation_blocked reason=host_resting")
            return "host_resting"

        # The self-inquiry line gets first refusal on every scheduled tick
        # (never on a run someone asked for). It is the rarer line and it
        # shares the lock, so letting the investigation line go first would
        # let a busier budget starve the quieter one. Its own gates decide;
        # a block there falls through to the investigation line as before.
        if self.self_inquiry_enabled and not asked_for:
            took = await self.tick_self_inquiry(now=now)
            if took is None or took == "dispatched":
                return took

        if not asked_for:
            try:
                took = await self.tick_wonder(now=now)
            except Exception:  # noqa: BLE001 -- a fault in this line must not end the tick for the lines after it
                logger.exception("wonder_tick_failed")
                took = "wonder_tick_failed"
            if took is None or took == "dispatched":
                return took

        # The self-sense eval line gets second refusal, same shape as
        # self-inquiry above and for the same starvation reason: letting the
        # busier investigation budget claim the lock first could starve a
        # line capped at once a day. Never on a run someone asked for --
        # that asks for THAT line, not licence for this one too.
        if self.self_sense_eval_enabled and not asked_for:
            took = await self.tick_self_sense_eval(now=now)
            if took is None:
                return took

        # No two turns at once. There was no lock before this because the
        # cooldown made overlap impossible -- a turn runs ~20 minutes and the
        # next was 4 hours away. A manual trigger removes that guarantee: it can
        # land in the middle of a scheduled turn, and two concurrent turns would
        # race on the same run-id key and the same FCC sandbox.
        #
        # `locked()` then `async with` is safe rather than racy here: acquiring
        # an unlocked asyncio.Lock does not yield, so nothing can interleave
        # between the check and the acquisition on this single-threaded loop.
        if self._run_lock.locked():
            logger.info("curiosity_investigation_blocked reason=already_running")
            return "already_running"

        gate = await self._scheduling_inputs(now)
        since_last, done_today = gate.seconds_since_last, gate.done_today
        reason = scheduling_block_reason(gate, ignore=FORCE_OVERRIDABLE_REASONS if force else skip)
        skipped = scheduling_block_reason(gate) if reason is None else None
        if force and skipped is not None:
            logger.warning(
                "curiosity_investigation_forced overriding=%s since_last=%.0fs "
                "done_today=%s cap=%s -- an operator asked for this run; it "
                "still counts against today",
                skipped,
                since_last if since_last is not None else -1.0,
                done_today,
                self.daily_cap,
            )
        elif skipped is not None:
            logger.info(
                "curiosity_investigation_carried skipping=%s done_today=%s cap=%s -- the run carries its own "
                "question; it still counts against today", skipped, done_today, self.daily_cap,
            )
        if reason is not None:
            # INFO, not DEBUG. These fire at most once per tick (5 min), so the
            # volume is trivial, and a loop whose every refusal is invisible is
            # indistinguishable from a loop that is dead.
            logger.info("curiosity_investigation_blocked reason=%s", reason)
            return reason

        # Scheduled ticks only: an operator's forced run is their call.
        if not force and await self._queue_backlog_blocks():
            return QUEUE_BACKLOG_BLOCK_REASON

        # Discretionary spend only: a forced run is an operator's call, not curiosity's.
        if self.energy_stakes_enabled and not force:
            if await self._energy_stakes_hold(now) is not None:
                return ENERGY_HOLD_REASON

        if self.pg_readonly_role and await self._pg_role_missing():
            logger.warning(
                "curiosity_investigation_blocked reason=pg_role_missing role=%s -- "
                "the FCC sandbox has a DSN for a role Postgres does not have; "
                "recreate it before this loop can read its own material",
                self.pg_readonly_role,
            )
            return "pg_role_missing"

        # Re-asserted here, not only at startup -- see `_assert_acl`.
        if self.graph_enabled:
            acl_error = await self._assert_acl()
            if acl_error:
                logger.warning(
                    "curiosity_investigation_blocked reason=graph_unavailable detail=%s",
                    acl_error,
                )
                return "graph_unavailable"

        material = await self._read_study_material(now)
        not_ready = material.unavailable_reason == "no_pool"
        if not not_ready:
            self._consecutive_not_ready = 0
        reason = signal_block_reason(
            SignalGateInputs(
                has_material=material.has_material,
                stores_unavailable=material.is_unavailable and not not_ready,
                stores_not_ready=not_ready,
            )
        )
        if reason is not None:
            if reason == "stores_not_ready":
                # First one after a start is expected. A second means the pool
                # has been absent for a whole tick interval, which is no longer
                # a startup race -- escalate so a genuinely broken pool can
                # never sit at INFO forever.
                self._consecutive_not_ready += 1
                if self._consecutive_not_ready <= 1:
                    logger.info(
                        "curiosity_investigation_blocked reason=stores_not_ready "
                        "-- app.state.memory_pg_pool is not up yet; normal for "
                        "the first tick after a Hub start, retrying in %ss",
                        self.tick_interval_sec,
                    )
                else:
                    logger.warning(
                        "curiosity_investigation_blocked reason=stores_not_ready "
                        "consecutive=%s -- the memory pool has now been absent "
                        "for %.0fs, which is no longer a startup race; check "
                        "app.state.memory_pg_pool",
                        self._consecutive_not_ready,
                        self._consecutive_not_ready * self.tick_interval_sec,
                    )
                return reason
            if reason == "stores_unavailable":
                logger.warning(
                    "curiosity_investigation_blocked reason=stores_unavailable detail=%s "
                    "-- check app.state.memory_pg_pool and the two memory tables",
                    material.unavailable_reason,
                )
            else:
                logger.info(
                    "curiosity_investigation_blocked reason=%s approved=%s relations=%s",
                    reason,
                    material.approved_total,
                    material.relation_total,
                )
            return reason

        # UUID-shaped, because `BaseEnvelope.correlation_id` validates as one --
        # and `execute_unified_turn` builds envelopes internally, so a readable
        # `tag:term:ts` string fails the whole turn before it starts. Confirmed
        # live 2026-08-26 on the first deploy: the loop detected its subject
        # correctly and then died on `uuid_parsing`. uuid5 rather than uuid4 so
        # the id is still deterministic from the same seed and can be traced
        # back to a readable one.
        run_id = uuid4().hex[:12]
        correlation_id = str(uuid5(NAMESPACE_URL, f"{INVESTIGATION_TAG}:{run_id}"))
        if carried is not None:
            carried.run_id = run_id

        # HELD FOR THE WHOLE TURN, not just checked at the top. The check up
        # there rejects a second trigger early and cheaply; this is what makes
        # the rejection true, since the gate reads between the two both await.
        if self._run_lock.locked():
            logger.info("curiosity_investigation_blocked reason=already_running")
            return "already_running"
        async with self._run_lock:
            return await self._investigate(
                now=now,
                run_id=run_id,
                correlation_id=correlation_id,
                material=material,
                done_today=done_today,
                operator_forced=force,
                carried=carried,
            )

    async def _investigate(
        self,
        *,
        now: datetime,
        run_id: str,
        correlation_id: str,
        material: StudyMaterial,
        done_today: int,
        operator_forced: bool = False,
        carried: Optional[_CarriedRun] = None,
    ) -> Optional[str]:
        """The turn itself. Split out so `tick` can hold one lock across it."""
        last_run_id = await self._read_last_run_id()
        # Which order Orion is shown its priors in: today's most-uncertain
        # first, or expected belief change (entropy x measured learning
        # yield). A per-run random arm, so the two can be compared; with the
        # switch off every run is the uncertainty arm. See orion/curiosity/value.py.
        # The draw is three-way (value / replica / uncertainty): on the replica arm orion-mind's
        # curiosity replica writes the top of the order (docs/superpowers/specs/2026-11-04-curiosity-
        # replica-design.md). The arm is drawn BEFORE any plan exists, so every replica-arm run counts
        # as replica, fallback or not (intention to treat).
        # The offer row below is the only record of the draw.
        draw = draw_offer_arm(
            value_enabled=self.value_order_enabled,
            value_propensity=self.value_order_propensity,
            replica_enabled=self.replica_arm_enabled,
            replica_propensity=self.replica_arm_propensity,
        )
        arm, value_arm_propensity = draw.arm, draw.value_arm_propensity
        yield_model = await self._load_yield_model()
        expected_nats_for = (
            (
                lambda prior: yield_model.expected_nats(
                    prior.prior_id, valid_confidence(prior.confidence)
                )
            )
            if arm == ARM_VALUE_ORDER
            else None
        )
        # Seeded with THIS run's id so ties in the prior ordering rotate
        # between runs instead of pinning the same `sample` priors forever.
        view = await self._read_worldview(
            last_run_id, rotate_seed=run_id, expected_nats_for=expected_nats_for
        )
        if carried is not None:
            # Before the plan, the offer row and the budget: a run that cannot carry its question leaves none of them.
            hold = await self._claim_carried_question(carried, view)
            if hold is not None:
                logger.info("curiosity_investigation_blocked reason=%s", hold)
                return hold
        if arm == ARM_REPLICA_ORDER:
            # After the arm draw and the worldview read, before the offer row: the row records the
            # order this run is really shown. `view` is the uncertainty order (the fallback); a good
            # plan only re-orders its top. The plan's reasons go to the plan row, never into `view`.
            view = (await plan_offer(
                bus=self._bus,
                pool=self._pool_provider(),
                run_id=run_id,
                view=view,
                yield_model=yield_model,
                history=self._last_prior_history,
                sample=self.prior_sample,
                stale_after=self.stale_prior_tests,
                coverage_slots=self.prior_coverage_slots,
                deadline_sec=self.replica_plan_deadline_sec,
                source=self._source_ref,
                # The planner may refuse the pending focus. A run that will not show it does not offer it.
                focus_enabled=self.focus_enabled and carried is None,
            )).view
        await self._record_offer(
            run_id=run_id,
            arm=arm,
            value_arm_propensity=value_arm_propensity,
            arm_propensities=draw.propensities,
            view=view,
            material=material,
            model=yield_model,
        )
        await mark_returned(self._pool_provider(), run_id, view)
        view = await self._ask_back(view)
        if view.is_unavailable and self.graph_enabled:
            # The ACL assert above succeeded, so this is a query-level failure
            # rather than a missing grant. Reported and NOT fatal: Orion can
            # still investigate its Postgres material, and the prompt says the
            # graph could not be read rather than implying an empty mind.
            logger.warning(
                "curiosity_worldview_degraded run=%s detail=%s", run_id, view.unavailable_reason
            )

        # Counted BEFORE the turn, so a turn that errors, times out, or gets
        # deferred by Thought still consumes its slot -- otherwise a reliably
        # failing turn would be retried every tick forever.
        previous_in_process = (self._last_investigation_monotonic, self._done_today)
        self._last_investigation_monotonic = time.monotonic()
        self._done_today = done_today + 1
        # Captured before the stamp is overwritten, so a cancelled turn can put
        # back the value that was there rather than clearing it.
        previous_stamp = await self._read_cooldown_stamp()
        if carried is not None:
            carried.spent, carried.previous_stamp = True, previous_stamp
            carried.previous_in_process = previous_in_process
        counted = await self._record_investigation(now, run_id)
        if carried is not None:
            carried.counted = counted

        logger.info(
            "curiosity_investigation_starting run=%s offered=%s/%s concepts "
            "%s/%s relations priors=%s/%s continuing=%s corr=%s",
            run_id,
            len(material.crystallizations),
            material.approved_total,
            len(material.relations),
            material.relation_total,
            len(view.live_priors) + len(view.stale_priors),
            view.live_total,
            bool(view.continuation and view.continuation.continue_line),
            correlation_id,
        )

        peer_briefs = ()
        if self.contractor_peer_enabled:
            peer_briefs = await self._read_peer_briefs_for_nudge()
        dream_hypotheses = await self._take_dream_hypotheses(view, run_id)
        corrections = await self._take_corrections(view, run_id)
        consult_outcomes = await self._take_consult_outcomes(view, run_id)
        juniper_answers = await self._take_juniper_answers(run_id)
        focus = carried.focus if carried is not None else await self._take_focus(view, run_id)
        # Typed copy for the governor's task anchor (survives CLI compaction).
        focus_anchor = self._focus_anchor(focus, run_id)
        parent_act_id = self._focus_parent_act_id(focus)
        lived_ranked = await self._rank_open_lived_questions(run_id)
        open_lived_questions = lived_ranked[:LIVED_OPEN_QUESTIONS_CAP]
        # Both durable-runs reads at once: each is bounded by TEMPORAL_SELF_FACT_TIMEOUT_SEC
        # and neither ever raises, so the kickoff waits for the slower one only.
        # Orion's now joins the same wait (integration patch 3): after the offer row, which carries its shown_id.
        # First what Orion set for these runs: the today line counts the runs the prompt lists, so it reads the same view.
        shown = await self._read_more(await self._read_shown(run_id), view=view)
        view_shown = shown_view(view, shown)
        self_test_facts = self._self_test_facts(
            run_id, shown, kind=LINE_INVESTIGATE, question_id="", family="", forced=operator_forced,
            from_juniper=focus is not None and focus.origin == ORIGIN_JUNIPER,
            carried_over=carried is not None or (focus is not None and any(
                handed(focus) for handed in (is_prime_focus, is_door_focus, is_letter_verify_focus))),
        )
        self_test = await self._draw_self_test(
            run_id, self_test_facts,
            pinned=not view.is_unavailable and any(q.question_id in NEVER_TOUCHED for q in open_lived_questions),
        )
        if self_test.takes_part:
            # With the feed or without it: such a run must not revise an answer that other things are read from.
            open_lived_questions = [q for q in lived_ranked if q.question_id not in NEVER_TOUCHED][:LIVED_OPEN_QUESTIONS_CAP]
        today_fact, personality_cue, now_read = await asyncio.gather(
            self._read_today_fact(view_shown, now), self._read_personality_cue(now),
            self._read_feed(run_id, shown, self_test),
        )
        shown = self._shown_after_now(shown, now_read)
        prompt = build_kickoff_prompt(
            material,
            view=view,
            run_id=run_id,
            own_graph=self.graph_own,
            atlas_graph=self.graph_atlas,
            hub_url=self.hub_url,
            max_hops=self.max_hops,
            stale_after=self.stale_prior_tests,
            # `graph_enabled` says a graph is CONFIGURED, not that it answered.
            # The prompt splits those apart itself: an unreadable graph is
            # disclosed to Orion and the write sections are dropped. Collapsing
            # them here would silence the disclosure -- see build_kickoff_prompt.
            graph_enabled=self.graph_enabled,
            contractor_peer_enabled=self.contractor_peer_enabled,
            peer_briefs=peer_briefs,
            dream_hypotheses=dream_hypotheses,
            open_lived_questions=open_lived_questions,
            current_gists=await self._read_current_gists_for_prompt(run_id),
            corrections=corrections,
            today_fact=today_fact,
            personality_cue=personality_cue.text or None,
            focus=focus,
            consult_outcomes=consult_outcomes,
            juniper_answers=juniper_answers,
            juniper_cards=await self._juniper_cards(juniper_answers),
            ask_juniper_enabled=self.ask_juniper_enabled,
            juniper_guess_enabled=_juniper_guess_enabled(),
            now=now_read,
            prior_finding_bets=await self._read_prior_finding_bets(view),
            readable_tables=await self._read_readable_tables(),
            shown=shown,
            self_test_answer=await self._read_self_test_answer(run_id, self_test_facts),
        )
        self._record_shown(run_id, LINE_INVESTIGATE, self._really_changed(shown, view=view, now=now_read))
        logger.info("curiosity_personality_cue run=%s %s", run_id, cue_status(personality_cue))
        if juniper_answers:
            logger.info("curiosity_juniper_answers_shown run=%s asks=%s", run_id,
                        ",".join(f"{a['ask_id']}:{a['status']}" for a in juniper_answers))
        if today_fact:
            logger.info("curiosity_today_fact_offered run=%s fact=%s", run_id, today_fact)
        if open_lived_questions:
            logger.info(
                "curiosity_open_lived_questions_offered run=%s ids=%s",
                run_id, ",".join(q.question_id for q in open_lived_questions),
            )
        if corrections:
            logger.info(
                "curiosity_corrections_offered run=%s correction_ids=%s named_priors=%d",
                run_id, ",".join(c.correction_id for c in corrections),
                sum(len(c.prior_ids) for c in corrections),
            )
        if focus is not None:
            logger.info(
                "curiosity_focus_offered run=%s focus_id=%s origin=%s chat_corr=%s",
                run_id, focus.focus_id, focus.origin, focus.chat_correlation_id,
            )
        if dream_hypotheses:
            logger.info(
                "curiosity_dream_hypotheses_offered run=%s ids=%s",
                run_id,
                ",".join(h.hypothesis_id for h in dream_hypotheses),
            )
        # Claim is unset at kickoff (Orion has not chosen). Continuation note
        # rides on Mind; the HelpRequest teach block stays on the harness prompt.
        # `view_shown`: a note Orion set to off is not searched with either.
        self._mind_appraisal_by_run_id[run_id] = _investigation_subject_from_view(view_shown)
        # What recall searches for during the turn. Carried on the durable brief
        # (and the in-process turn request), not only in the in-memory dict
        # above, so a Hub restart mid-run does not lose it.
        # A focus Orion queued is what it chose to look at: recall searches for it first.
        retrieval_query = focus.question if focus is not None else _standing_question_from_view(view_shown)
        if peer_briefs:
            # Hub is RO on worldview; peer service MERGEs consumed=true.
            await publish_peer_briefs_consumed(
                bus=self._bus,
                brief_ids=brief_ids_for_consume(peer_briefs),
                consumer_run_id=run_id,
            )
        if self.kickoff_via_cortex:
            try:
                dispatched = await self._dispatch_durable_run(
                    run_id=run_id,
                    correlation_id=correlation_id,
                    prompt=prompt,
                    material=material,
                    retrieval_query=retrieval_query,
                    **({"focus": focus_anchor} if focus_anchor is not None else {}),
                    **({"parent_act_id": parent_act_id} if parent_act_id else {}),
                    **({"operator_forced": True} if operator_forced else {}),
                    **({"carried": carried} if carried is not None else {}),
                )
            except asyncio.CancelledError:
                # Hub going away mid-dispatch (the RPC to cortex-orch can take
                # up to ~20s) is the same shutdown case the fallback-turn path
                # below refunds -- this call sits outside that try/except, so
                # without this a cancellation here left the cap slot and
                # cooldown stamp spent for a run cortex never confirmed.
                # A carried question is asked by one run only, and cortex may have this one: `tick` gives
                # everything back when it was not sent, and nothing when it was.
                if not self.durable_admission_enabled and carried is None:
                    await self._refund_investigation(previous_stamp)
                    await self._release_offers(
                        run_id, dream=bool(dream_hypotheses),
                        corrections=bool(corrections), focus=focus is not None,
                        consults=bool(consult_outcomes), answers=bool(juniper_answers),
                    )
                raise
            if dispatched:
                return "dispatched"
            if self.durable_admission_enabled:
                # Registration may have committed before the receipt was lost.
                # Never bypass admission or refund a potentially queued run.
                logger.warning("curiosity_admission_unconfirmed run=%s", run_id)
                if carried is not None:
                    carried.unconfirmed = True
                return None
            # A failed dispatch falls back to the direct path so the run this
            # tick already paid for still happens; the log line says so.
            logger.warning(
                "curiosity_durable_dispatch_fell_back run=%s -- running the turn in-process",
                run_id,
            )
        if carried is not None:
            carried.handed_over = True
        turn_began = False
        try:
            if self.kickoff_via_cortex:
                # Fallback after a failed dispatch: go through the same
                # per-run_id dedup the runner's turn RPC uses, so if the
                # dispatch did land after all, the runner's request joins
                # this turn instead of starting a second one.
                turn_began = True
                turn = await self._turn_result_for(
                    CuriosityTurnRequestV1(
                        run_id=run_id,
                        correlation_id=correlation_id,
                        prompt=prompt,
                        fcc_model_label=self._fcc_model_label,
                        timeout_sec=float(self.timeout_sec),
                        source_tag=INVESTIGATION_TAG,
                        retrieval_query=retrieval_query,
                        focus=focus_anchor,
                    ),
                    hold_lock=False,  # tick already holds _run_lock
                )
                text, debug = turn.text, dict(turn.debug)
            else:
                # From here Orion may have the prompt: a cancel no longer means "unseen".
                turn_began = True
                turn_started_at = datetime.now(timezone.utc)
                await self._spend_turn_started(run_id)
                async with self._words_watched(run_id, correlation_id, INVESTIGATION_TAG):
                    text, debug = await self._generate(
                        prompt, correlation_id, parent_run_id=run_id,
                        **({"retrieval_query": retrieval_query} if retrieval_query else {}),
                        **({"curiosity_focus": focus_anchor} if focus_anchor is not None else {}),
                    )
                await self._spend_turn_ended(run_id, turn_ok=bool(text))
                self._schedule_finding_register(run_id, INVESTIGATION_TAG, text, turn_started_at)
                self._schedule_finding_bet(run_id, INVESTIGATION_TAG)
                self._schedule_answers(run_id, INVESTIGATION_TAG, text, prompt, correlation_id)
                self._schedule_now_cites(run_id, INVESTIGATION_TAG, text)
                self._note_self_test_turn(run_id, INVESTIGATION_TAG, text, correlation_id)
                await self._stamp_corrections(run_id)
                await self._stamp_consult_beliefs(run_id)
                await self._stamp_focus(run_id, turn_ok=bool(text))
        except asyncio.CancelledError:
            # Hub is going away mid-turn. Give the slot back and let the
            # cancellation continue -- swallowing it would leave a task the
            # shutdown is waiting on.
            await self._refund_investigation(previous_stamp)
            await self._release_offers(
                run_id, dream=bool(dream_hypotheses),
                # Corrections are released only when Orion cannot have seen them: a correction
                # re-offered after a started turn could be re-tested twice.
                corrections=bool(corrections) and not turn_began,
                # Same rule for the focus: once the turn began, Orion may have seen it.
                focus=focus is not None and not turn_began,
                # Consult outcomes go back either way (a finding is MERGEd, so a re-offer cannot
                # write twice); the offer is refunded only when Orion never saw them.
                consults=bool(consult_outcomes) and not turn_began,
                answers=bool(juniper_answers) and not turn_began,
            )
            if consult_outcomes and turn_began:
                # Orion may have written them before the cancel: read back, give back the rest.
                # Bounded: shutdown must not wait on the graph. A claim left behind is reclaimed
                # after STALE_CLAIM_SEC.
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(self._stamp_consult_beliefs(run_id), timeout=5.0)
            if focus is not None and turn_began:
                # Hub going away mid-turn: this turn's end will never be stamped, and it is no
                # durable run, so nothing else will settle it. Best effort; never blocks the cancel.
                with contextlib.suppress(Exception):
                    await fail_focus(self._pool_provider(), run_id=run_id)
            raise
        if not text:
            logger.info("curiosity_investigation_no_text run=%s debug=%s", run_id, debug)
            return "empty_generation"
        await self._confirm_juniper_answers(run_id)
        await self._ask_juniper(run_id)

        outcome, footprint, hops, evidence = await self._read_turn_result(run_id)
        await self._publish_attention_schema(
            run_id=run_id, outcome=outcome, correlation_id=correlation_id, now=now
        )

        await self._journal(
            material=material,
            text=text,
            correlation_id=correlation_id,
            run_id=run_id,
            harness_step_count=debug.get("harness_step_count"),
            harness_grounding_status=debug.get("harness_grounding_status"),
            harness_elapsed_sec=debug.get("elapsed_sec"),
            harness_fcc_elapsed_sec=debug.get("fcc_elapsed_sec"),
            graph_footprint=footprint,
            hop_notes=hops,
        )
        await self._enqueue_help_requests_after_run(run_id)
        if not self.kickoff_via_cortex:
            # `_turn_result_for` already ran the hop on the cortex branch.
            await self._fit_run_answers_quietly(run_id, correlation_id, source_tag=INVESTIGATION_TAG)
        await self._mirror_investigation_lived_answers(run_id, correlation_id)
        # `evidence=` is OPERATOR TELEMETRY and stays out of the journal on
        # purpose. The journal is Orion's own written result; an orphan-rate
        # statistic there would be a health check wearing Orion's voice, and
        # nothing reads a journal entry back into a later prompt anyway, so it
        # would inform no one it was not already informing here.
        logger.info(
            "curiosity_investigation_journaled run=%s chars=%s wrote=%s evidence=%s "
            "hops=%s continue=%s reach_out=%s corr=%s",
            run_id,
            len(text),
            "unreadable" if footprint is None else (format_footprint(footprint) or "nothing"),
            format_evidence(evidence, graph_configured=self._reader is not None),
            len(hops),
            bool(outcome and outcome.continue_line),
            bool(outcome and outcome.reach_out),
            correlation_id,
        )

        if outcome is not None and outcome.reach_out:
            await self._maybe_reach_out(
                outcome=outcome,
                finding_text=text,
                run_id=run_id,
                hop_notes=hops,
                line=LINE_INVESTIGATE,
            )
        return None

    # --- urgent runs ------------------------------------------------------------
    #
    # A seeded investigation Juniper (Hub button) or the hardware watcher (bus
    # request) asks for right now. Same durable run and turn as `_investigate`,
    # but: no `_run_lock`, no gates, no cooldown or daily-cap spend, the urgent
    # prompt instead of the kickoff one, and GPU admission at `urgent` priority.
    # Plan: docs/superpowers/plans/2026-09-28-urgent-curiosity-plan-3-seeded-urgent-runs.md

    @staticmethod
    def _urgent_incident(seed: CuriosityUrgentSeedV1, *, run_id: str, status: str) -> dict[str, Any]:
        return {
            "incident_id": seed.incident_id,
            "run_id": run_id,
            "question": seed.question,
            "trigger": seed.trigger,
            "subject": seed.subject,
            "requested_at": seed.requested_at.isoformat(),
            "requested_by": seed.requested_by,
            # Hardware/pool readings only; the reporter attaches them when a run
            # fails or never gets a GPU, since no run row may exist to read back.
            "evidence": seed.evidence,
            "status": status,
        }

    def urgent_open_key_ttl_sec(self) -> int:
        """Outlives every way the run can still end: the admission deadline, then
        up to two turn attempts and the 10 s urgent retry backoff past it, plus grace."""
        return int(self.urgent_timeout_sec + 2 * self.urgent_turn_timeout_sec + 10 + URGENT_OPEN_KEY_GRACE_SEC)

    async def _refuse_urgent(self, seed: CuriosityUrgentSeedV1, reason: str) -> dict[str, Any]:
        """A refused urgent request still ends in a failed report (Hub + email) --
        the requester is never left believing it started."""
        incident_id = seed.incident_id
        logger.warning("curiosity_urgent_refused incident_id=%s reason=%s", incident_id, reason)
        stub = self._urgent_incident(seed, run_id="", status=f"refused:{reason}")
        redis = getattr(self._bus, "redis", None)
        if redis is not None:
            try:
                held = await redis.get(urgent_open_key(incident_id))
            except Exception:  # noqa: BLE001 -- unsure: leave the record alone, still report
                held = b"unknown"
            if held is None:
                await self._record_urgent_incident(stub)
            elif held != b"unknown":
                # A run is still open for this incident and will report; a "failed"
                # notice now would be false. Leave its record alone too.
                logger.info("curiosity_urgent_refusal_not_reported incident_id=%s reason=run_open", incident_id)
                return {"ok": False, "reason": reason, "incident_id": incident_id}
        if self.urgent_reporter is None:
            logger.warning("urgent_reporter_missing incident_id=%s", incident_id)
        else:
            try:
                await self.urgent_reporter.dispatch_failed(stub, f"refused: {reason}")
            except Exception:  # noqa: BLE001
                logger.exception("urgent_reporter_dispatch_failed_error incident_id=%s", incident_id)
        return {"ok": False, "reason": reason, "incident_id": incident_id}

    async def start_urgent(self, seed: CuriosityUrgentSeedV1) -> dict[str, Any]:
        incident_id = seed.incident_id
        if not self.urgent_enabled:
            return await self._refuse_urgent(seed, "urgent_disabled")
        if not self.enabled:
            # Without the loop running, nothing serves the runner's turn request.
            return await self._refuse_urgent(seed, "curiosity_disabled")
        if not self.durable_admission_enabled:
            # Never run an urgent investigation at background priority.
            return await self._refuse_urgent(seed, "durable_admission_disabled")
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return await self._refuse_urgent(seed, "redis_unavailable")

        # A missing role does not refuse an urgent run (the evidence bundle is
        # still there); it only drops the psql sources from the prompt. Checked before the
        # open key is taken and bounded: a hung pool must not strand the incident.
        pg_available = True
        if self.pg_readonly_role:
            try:
                pg_available = not await asyncio.wait_for(self._pg_role_missing(), URGENT_PG_ROLE_CHECK_SEC)
            except asyncio.TimeoutError:
                logger.warning("curiosity_urgent_pg_role_check_timeout incident_id=%s", incident_id)

        run_id = uuid4().hex[:12]
        open_key = urgent_open_key(incident_id)
        if not await redis.set(open_key, run_id, nx=True, ex=self.urgent_open_key_ttl_sec()):
            # The open run reports for this incident; a second notice would be a duplicate.
            logger.info("curiosity_urgent_refused incident_id=%s reason=incident_already_open", incident_id)
            return {"ok": False, "reason": "incident_already_open", "incident_id": incident_id}

        correlation_id = str(uuid5(NAMESPACE_URL, f"{INVESTIGATION_TAG}:{run_id}"))
        incident = self._urgent_incident(seed, run_id=run_id, status="dispatched")
        prompt = build_urgent_prompt(
            seed,
            run_id=run_id,
            own_graph=self.graph_own,
            graph_enabled=self._reader is not None,
            pg_available=pg_available,
        )
        self._mind_appraisal_by_run_id[run_id] = seed.question
        # The seed's question is the standing question; durable on the brief.
        retrieval_query = cap_retrieval_query(seed.question)
        logger.info(
            "curiosity_urgent_starting incident_id=%s run=%s trigger=%s subject=%s corr=%s",
            incident_id, run_id, seed.trigger, seed.subject or "-", correlation_id,
        )
        try:
            confirmed = await self._dispatch_durable_run(
                run_id=run_id,
                correlation_id=correlation_id,
                prompt=prompt,
                material=None,
                priority="urgent",
                urgent=seed,
                timeout_sec=self.urgent_turn_timeout_sec,
                retrieval_query=retrieval_query,
            )
        except asyncio.CancelledError:
            await self._release_urgent_open_key(open_key)
            raise
        except Exception as exc:  # noqa: BLE001 -- reported below, never raised to the caller
            failure = f"{type(exc).__name__}: {exc}"[:300]
            # Raised before the request left Hub: no run can exist. Released so
            # Juniper can retry.
            incident["status"] = "dispatch_failed"
            await self._record_urgent_incident(incident)
            await self._release_urgent_open_key(open_key)
            self._mind_appraisal_by_run_id.pop(run_id, None)
            logger.warning(
                "curiosity_urgent_dispatch_failed incident_id=%s run=%s reason=%s", incident_id, run_id, failure
            )
            if self.urgent_reporter is None:
                logger.warning("urgent_reporter_missing incident_id=%s", incident_id)
            else:
                try:
                    await self.urgent_reporter.dispatch_failed(incident, failure)
                except Exception:  # noqa: BLE001
                    logger.exception("urgent_reporter_dispatch_failed_error incident_id=%s", incident_id)
            return {"ok": False, "reason": "dispatch_failed", "incident_id": incident_id}

        if not confirmed:
            # No `accepted` from cortex (rejected, timed out, or the receipt was
            # lost) -- registration may still have landed. Keep the open key so a
            # retry cannot start a second run; the grant-wait check reports "not
            # investigated" if no run appears.
            incident["status"] = "dispatch_unconfirmed"
            logger.warning("curiosity_urgent_dispatch_unconfirmed incident_id=%s run=%s", incident_id, run_id)
        await self._record_urgent_incident(incident)
        if self.urgent_reporter is None:
            logger.warning("urgent_reporter_missing incident_id=%s", incident_id)
        else:
            try:
                self.urgent_reporter.watch(incident)
            except Exception:  # noqa: BLE001
                logger.exception("urgent_reporter_watch_error incident_id=%s", incident_id)
        if not confirmed:
            return {"ok": True, "run_id": run_id, "incident_id": incident_id, "unconfirmed": True}
        return {"ok": True, "run_id": run_id, "incident_id": incident_id}

    async def _handle_urgent_run_state(self, state: DurableRunStateV1) -> None:
        """completed -> final report; terminal failed / cancelled -> failed report."""
        detail = state.detail or {}
        if state.status == "completed":
            kind, reason = "final", ""
        elif state.status == "cancelled" or (state.status == "failed" and state.node == "failed"):
            kind, reason = "failed", str(detail.get("error") or state.status)
        else:
            return
        urgent = detail.get("urgent") or {}
        incident_id = str(urgent.get("incident_id") or "")
        incident = await self._load_urgent_incident(incident_id)
        if incident is not None and str(incident.get("run_id") or "") == state.run_id:
            incident["status"] = state.status
            await self._record_urgent_incident(incident)
        else:
            # Evicted, never recorded, or the record belongs to another run of the
            # same incident: the finish detail still names the incident, so the
            # report goes out from the event alone. Another run's record is never
            # overwritten -- that run's own reporting reads it.
            if incident is None:
                logger.warning(
                    "curiosity_urgent_incident_missing incident_id=%s run=%s", incident_id, state.run_id
                )
            else:
                logger.warning(
                    "curiosity_urgent_run_mismatch incident_id=%s stored_run=%s run=%s",
                    incident_id, incident.get("run_id"), state.run_id,
                )
            stored = incident
            incident = {**urgent, "run_id": state.run_id, "evidence": None, "status": state.status}
            if stored is None:
                await self._record_urgent_incident(incident)
        await self.release_urgent_open_key_for(incident_id, state.run_id)
        self._mind_appraisal_by_run_id.pop(state.run_id, None)
        logger.info("curiosity_urgent_ended incident_id=%s run=%s status=%s", incident_id, state.run_id, state.status)
        if self.urgent_reporter is None:
            logger.warning("urgent_reporter_missing incident_id=%s", incident_id)
            return
        from .urgent_report import compose_urgent_report

        request = compose_urgent_report(incident, kind=kind, detail=detail, reason=reason)
        task = asyncio.create_task(self.urgent_reporter.deliver(incident, request, kind=kind))
        self._urgent_report_tasks.add(task)
        task.add_done_callback(self._urgent_report_tasks.discard)

    async def _load_urgent_incident(self, incident_id: str) -> Optional[dict[str, Any]]:
        redis = getattr(self._bus, "redis", None)
        if redis is None or not incident_id:
            return None
        try:
            raw = await redis.hget(URGENT_INCIDENTS_KEY, incident_id)
            record = json.loads(raw) if raw else None
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_urgent_incident_read_failed incident_id=%s", incident_id, exc_info=True)
            return None
        return record if isinstance(record, dict) else None

    async def release_urgent_open_key_for(self, incident_id: str, run_id: str) -> None:
        """Release the open key only if it still belongs to this run."""
        redis = getattr(self._bus, "redis", None)
        if redis is None or not incident_id:
            return
        open_key = urgent_open_key(incident_id)
        try:
            held = await redis.get(open_key)
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_urgent_open_key_read_failed key=%s", open_key, exc_info=True)
            return
        if held is None:
            return
        held = held.decode() if isinstance(held, bytes) else str(held)
        if held == run_id:
            await self._release_urgent_open_key(open_key)

    async def _release_urgent_open_key(self, open_key: str) -> None:
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return
        try:
            await redis.delete(open_key)
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_urgent_open_key_release_failed key=%s", open_key, exc_info=True)

    async def _record_urgent_incident(self, incident: dict[str, Any]) -> None:
        """Upsert the incident into the hash and keep only the newest `URGENT_INCIDENTS_MAX`."""
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return
        try:
            await redis.hset(URGENT_INCIDENTS_KEY, incident["incident_id"], json.dumps(incident, default=str))
            if await redis.hlen(URGENT_INCIDENTS_KEY) <= URGENT_INCIDENTS_MAX:
                return
            rows = await redis.hgetall(URGENT_INCIDENTS_KEY)
            by_age = []
            for field, raw in rows.items():
                try:
                    requested_at = _urgent_requested_ts(json.loads(raw).get("requested_at"))
                except Exception:  # noqa: BLE001 -- an unreadable row is the first to go
                    requested_at = float("-inf")
                by_age.append((requested_at, field))
            by_age.sort(key=lambda item: item[0])
            stale = []
            for _, field in by_age[: len(by_age) - URGENT_INCIDENTS_MAX]:
                name = field.decode() if isinstance(field, bytes) else str(field)
                # An incident whose run is still open keeps its record: the reporter reads it.
                if await redis.get(urgent_open_key(name)) is None:
                    stale.append(field)
            if stale:
                await redis.hdel(URGENT_INCIDENTS_KEY, *stale)
        except Exception:  # noqa: BLE001
            logger.warning(
                "curiosity_urgent_incident_record_failed incident_id=%s", incident.get("incident_id"), exc_info=True
            )

    # --- the self-inquiry line ------------------------------------------------
    #
    # orion/curiosity/self_inquiry.py. Same turn, same credentials, same graph,
    # same journal channel, same durable runner -- a different standing
    # question, its own budget, and one extra write (`:SelfDefinition`) that
    # Hub mirrors into self_concept_history so the stance identity kernel can
    # show Orion its own words in every chat turn.

    async def tick_self_inquiry(
        self,
        *,
        force: bool = False,
        now: Optional[datetime] = None,
        force_reasons: frozenset = FORCE_OVERRIDABLE_REASONS,
    ) -> Optional[str]:
        """One self-inquiry decision. Returns the block reason, or None if it
        ran (or "dispatched" when cortex took it).

        `force` skips this line's pacing gates in `force_reasons` -- nothing else --
        exactly like `tick(force=True)` does for the investigation line. The operator's
        run-now button passes the full set; the chat phrase ("reflect on yourself", via
        orion:curiosity:self_inquiry:request) passes cooldown, daily cap and `arousal_engaged`
        (typing it is a conversation), so strain, rest and the time window still hold it, also at the cap.
        """
        now = now or datetime.now(timezone.utc)
        self._roll_daily_counter(now)
        if self._run_lock.locked():
            logger.info("curiosity_self_inquiry_blocked reason=already_running")
            return "already_running"

        since_last, done_today = await self._read_persisted_state(now, LINE_SELF_INQUIRY)
        gate = SchedulingGateInputs(
            enabled=self.self_inquiry_enabled,
            seconds_since_last=since_last,
            min_cooldown_sec=self.effective_self_inquiry_cooldown_sec,
            rest_drive_cooldown_sec=self._rest_drive_cooldown(self.effective_self_inquiry_cooldown_sec, now),
            arousal_level=self._arousal_level(self.arousal_self_inquiry_enabled, now),
            arousal_idle_only=self.arousal_self_inquiry_enabled,
            done_today=done_today,
            daily_cap=self.self_inquiry_daily_cap,
            local_hour=(
                now.astimezone(self._tz).hour
                if (self.window_configured and self._tz_loaded)
                else None
            ),
            window_start_hour=self.window_start_hour,
            window_end_hour=self.window_end_hour,
        )
        reason = scheduling_block_reason(gate, ignore=force_reasons if force else frozenset())
        skipped = scheduling_block_reason(gate) if reason is None else None
        if skipped is not None:
            logger.warning(
                "curiosity_self_inquiry_forced overriding=%s since_last=%.0fs "
                "done_today=%s cap=%s -- an operator asked for this run; it "
                "still counts against today",
                skipped,
                since_last if since_last is not None else -1.0,
                done_today,
                self.self_inquiry_daily_cap,
            )
        if reason is not None:
            logger.info("curiosity_self_inquiry_blocked reason=%s", reason)
            return reason

        # A self-inquiry run has to be able to WRITE its definition; with no
        # graph there is nothing to mirror and the turn would be prose only.
        if not self.graph_enabled:
            logger.info("curiosity_self_inquiry_blocked reason=graph_required")
            return "graph_required"

        if self.pg_readonly_role and await self._pg_role_missing():
            logger.warning(
                "curiosity_self_inquiry_blocked reason=pg_role_missing role=%s",
                self.pg_readonly_role,
            )
            return "pg_role_missing"

        grant_status, missing = await self._self_inquiry_grants_missing()
        if grant_status == "not_ready":
            logger.info(
                "curiosity_self_inquiry_blocked reason=stores_not_ready -- "
                "the memory pool is not up yet, so the grants cannot be checked"
            )
            return "stores_not_ready"
        if grant_status == "failed":
            # NOT fail-open. `_pg_role_missing` reads an unreadable answer as
            # "present" because the role check is a courtesy ahead of a gate
            # that catches the same fault one step later; here there is no
            # later gate, and a turn that starts without these tables spends
            # its whole budget on permission errors. Review finding 2026-09-08.
            logger.warning(
                "curiosity_self_inquiry_blocked reason=grant_check_failed role=%r "
                "-- the grant query itself errored (empty role name, or Postgres "
                "unreachable); nothing is assumed granted",
                self.pg_readonly_role,
            )
            return "grant_check_failed"
        if missing:
            logger.warning(
                "curiosity_self_inquiry_blocked reason=pg_grants_missing role=%s "
                "tables=%s -- apply scripts/sql/2026-09-08_grant_orion_readonly_"
                "self_inquiry.sql; the flag alone does not turn this line on",
                self.pg_readonly_role,
                ",".join(missing),
            )
            return "pg_grants_missing"

        acl_error = await self._assert_acl()
        if acl_error:
            logger.warning(
                "curiosity_self_inquiry_blocked reason=graph_unavailable detail=%s", acl_error
            )
            return "graph_unavailable"

        run_id = uuid4().hex[:12]
        correlation_id = str(uuid5(NAMESPACE_URL, f"{SELF_INQUIRY_TAG}:{run_id}"))
        if self._run_lock.locked():
            logger.info("curiosity_self_inquiry_blocked reason=already_running")
            return "already_running"
        async with self._run_lock:
            return await self._self_inquire(
                now=now, run_id=run_id, correlation_id=correlation_id, done_today=done_today, forced=force
            )

    async def _self_inquiry_grants_missing(self) -> tuple[str, list[str]]:
        """(status, missing tables). Status is `ok`, `not_ready` (no pool yet)
        or `failed` (the query itself errored). Missing is by name, and a
        table that does not exist counts as missing (see
        SELF_INQUIRY_GRANTS_SQL). A `failed` check is never read as granted --
        the caller blocks on it."""
        pool = self._pool_provider()
        if pool is None:
            return "not_ready", []
        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    SELF_INQUIRY_GRANTS_SQL, self.pg_readonly_role, list(SELF_INQUIRY_PG_TABLE_NAMES)
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_inquiry_grant_check_failed err=%s", exc)
            return "failed", []
        return "ok", sorted(str(r["table_name"]) for r in rows)

    async def _ensure_self_question_seed(self) -> None:
        if self._self_questions_seed_ensured:
            return
        pool = self._pool_provider()
        if pool is None:
            return
        try:
            async with pool.acquire() as conn:
                for q in load_seed_questions():
                    await conn.execute(
                        UPSERT_SEED_SQL,
                        q.question_id,
                        q.text,
                        q.family,
                        q.pinned,
                        q.minted_by,
                        q.words_by,
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_questions_seed_failed err=%s", exc)
            return
        self._self_questions_seed_ensured = True

    async def _read_open_lived_questions(self, run_id: str) -> list[OpenLivedQuestion]:
        """The open lived questions an ordinary run is shown: the first few of `_rank_open_lived_questions`."""
        return (await self._rank_open_lived_questions(run_id))[:LIVED_OPEN_QUESTIONS_CAP]

    async def _rank_open_lived_questions(self, run_id: str) -> list[OpenLivedQuestion]:
        """Open lived questions with the answer each holds now, unanswered
        first, then oldest answer first. Empty on any read failure --
        the section is an offer, not a dependency of the run."""
        if self._reader is None or not self.graph_enabled:
            return []
        try:
            pool = merge_seed_with_rows(load_seed_questions(), await self._fetch_self_questions())
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_open_lived_questions_pool_failed err=%s", exc)
            return []
        pool = await self._drop_stepped_back(pool, now=datetime.now(timezone.utc))
        # A question the door has not admitted is not offered either: offering it would let a sitting
        # answer it as self-inquiry, which the door exists to prevent.
        # lived.voice and showing.* are answered only in their own self-inquiry run, which shows the readout first.
        open_lived = [q for q in pool if q.family == "lived" and q.status == "open"
                      and not is_voice_question(q.question_id)
                      and not is_showing_question(q.question_id)
                      and passes_door(q, door_enabled=self.self_question_door_enabled)]
        # Orion mints question ids; one that cannot be spliced into the shown
        # MERGE is dropped here, loudly, rather than shown with no answer.
        dropped = [q.question_id for q in open_lived if valid_question_id(q.question_id) is None]
        if dropped:
            logger.warning("curiosity_open_lived_questions_invalid_ids ids=%r", dropped[:5])
            open_lived = [q for q in open_lived if valid_question_id(q.question_id) is not None]
        if not open_lived:
            return []
        try:
            current = await asyncio.to_thread(
                read_current_lived_answers, self._reader, [q.question_id for q in open_lived],
                exclude_run_id=run_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_open_lived_questions_read_failed err=%s", exc)
            return []
        if current is None:
            return []
        rows = [
            OpenLivedQuestion(question_id=q.question_id, text=q.text, current=current.get(q.question_id))
            for q in open_lived
        ]
        rows.sort(key=lambda r: (
            r.current is not None,
            (r.current.written_at or 0) if r.current is not None else 0,
            r.question_id,
        ))
        return rows

    async def _top_surprise_action_outcome(self, now: datetime) -> Optional[dict]:
        """The day's top-surprise action_outcome. Called only while ACT_CONSEQUENCE_READERS_LIVE is on."""
        from orion.act_consequence import TOP_SURPRISE_ACTION_OUTCOME_SQL, denver_day_bounds

        pool = self._pool_provider()
        if pool is None:
            return None
        lo, hi = denver_day_bounds(now)
        sql = TOP_SURPRISE_ACTION_OUTCOME_SQL.replace("%(lo)s", "$1").replace("%(hi)s", "$2")
        try:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(sql, lo, hi)
        except Exception as exc:  # noqa: BLE001 -- a failed seed read leaves the pool as it was
            logger.warning("curiosity_act_consequence_seed_unread err=%s", exc)
            return None
        if not row:
            return None
        out = dict(row)
        payload = out.get("payload_json") or {}
        if isinstance(payload, str):
            import json
            try:
                payload = json.loads(payload)
            except (TypeError, ValueError):
                payload = {}
        if not isinstance(payload, dict):
            payload = {}
        out["payload"] = payload
        upheld = None
        verdict = str(out.get("verdict") or "")
        if "claim_upheld=false" in verdict:
            upheld = False
        elif "claim_upheld=true" in verdict:
            upheld = True
        out["claim_upheld"] = upheld
        return out

    async def _fetch_self_questions(self) -> list[dict]:
        pool = self._pool_provider()
        if pool is None:
            return []
        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(SELECT_ALL_SQL)
            return [dict(r) for r in rows]
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_questions_read_failed err=%s", exc)
            return []

    async def _record_self_question_ask(self, picked, *, now: datetime) -> None:
        pool = self._pool_provider()
        if pool is None:
            return
        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    UPSERT_ASK_SQL,
                    picked.question_id,
                    picked.text,
                    picked.family,
                    picked.pinned,
                    picked.minted_by,
                    picked.status,
                    now,
                    picked.words_by,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "curiosity_self_question_ask_failed question_id=%s err=%s",
                picked.question_id,
                exc,
            )

    async def _record_self_question_skip(self, picked, *, now: datetime, reason: str) -> None:
        pool = self._pool_provider()
        if pool is None:
            return
        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    UPSERT_SKIP_SQL,
                    picked.question_id,
                    picked.text,
                    picked.family,
                    picked.pinned,
                    picked.minted_by,
                    picked.status,
                    picked.words_by,
                    now,
                    reason,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "curiosity_self_question_skip_failed question_id=%s reason=%s err=%s",
                picked.question_id, reason, exc,
            )

    async def _upsert_orion_minted_questions(self, run_id: str) -> int:
        """Scrape `:SelfQuestionMint` nodes for this run into Postgres."""
        reader = self._reader
        if reader is None:
            return 0
        pool = self._pool_provider()
        if pool is None:
            return 0
        try:
            mints = await asyncio.to_thread(read_self_question_mints, reader, run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "curiosity_self_question_mint_read_failed run=%s err=%s", run_id, exc
            )
            return 0
        if not mints:
            return 0
        upserted = 0
        try:
            async with pool.acquire() as conn:
                for mint in mints:
                    await conn.execute(
                        UPSERT_MINT_SQL,
                        mint.question_id,
                        mint.text,
                        mint.family,
                        False,
                    )
                    upserted += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "curiosity_self_question_mint_upsert_failed run=%s err=%s", run_id, exc
            )
            return upserted
        if upserted:
            logger.info(
                "curiosity_self_question_mints_upserted run=%s count=%s", run_id, upserted
            )
        return upserted

    async def _read_recent_self_families(self) -> list[str]:
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return []
        try:
            raw = await redis.lrange(_SELF_RECENT_FAMILIES_KEY, 0, -1)
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_self_recent_families_read_failed", exc_info=True)
            return []
        out: list[str] = []
        for item in raw or []:
            if isinstance(item, bytes):
                item = item.decode("utf-8", errors="replace")
            value = str(item).strip()
            if value in {"lived", "anatomy"}:
                out.append(value)
        return out

    async def _push_recent_self_family(self, family: str) -> None:
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return
        try:
            await redis.rpush(_SELF_RECENT_FAMILIES_KEY, family)
            await redis.ltrim(_SELF_RECENT_FAMILIES_KEY, -_SELF_RECENT_FAMILIES_MAX, -1)
            await redis.expire(_SELF_RECENT_FAMILIES_KEY, _STATE_TTL_SEC)
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_self_recent_families_write_failed", exc_info=True)

    async def _read_self_senses(self) -> list[str]:
        """One clause per camera for the self-inquiry prompt ("YOUR EYES").

        Off the event loop (synchronous SQLAlchemy read over POSTGRES_URI, the
        same engine the situation brief uses). Never raises: an unread
        database is no section, never "every camera is dark".
        """
        if not self.camera_stream_ids:
            return []
        from orion.situational.camera_eyes import (
            CAMERA_EYES_DEADLINE_SEC,
            build_senses,
            eye_phrase,
            fetch_camera_eyes,
        )

        now = datetime.now(timezone.utc)
        try:
            tz = ZoneInfo(self.camera_timezone)
        except Exception:  # noqa: BLE001
            tz = timezone.utc
        try:
            eyes = await asyncio.wait_for(
                asyncio.to_thread(
                    fetch_camera_eyes,
                    self.camera_stream_ids,
                    people_range_for=self.camera_street_stream_ids,
                    tz_name=self.camera_timezone,
                    now=now,
                ),
                timeout=CAMERA_EYES_DEADLINE_SEC,
            )
        except Exception as exc:  # noqa: BLE001 -- includes TimeoutError
            logger.info("curiosity_self_senses_unreadable err=%s", type(exc).__name__)
            return []
        if not eyes:
            return []
        senses = build_senses(eyes, now=now, tz=tz, live_max_age_seconds=self.camera_live_max_age_sec)
        return [eye_phrase(s) for s in senses]

    async def _read_self_ledger(self) -> list[LedgerRow]:
        """Row count and latest timestamp per outcome table. Orientation for the
        prompt, never a subject. A table that fails to answer is left out."""
        pool = self._pool_provider()
        if pool is None:
            return []
        out: list[LedgerRow] = []
        try:
            async with pool.acquire() as conn:
                for table, _ in SELF_INQUIRY_PG_TABLES:
                    ts = LEDGER_TS_COLUMNS.get(table, "created_at")
                    try:
                        row = await conn.fetchrow(LEDGER_SQL_TEMPLATE.format(ts=ts, table=table))
                    except Exception as exc:  # noqa: BLE001
                        logger.info("curiosity_self_ledger_table_skipped table=%s err=%s", table, exc)
                        continue
                    if row is None:
                        continue
                    last = row["last"]
                    out.append(
                        LedgerRow(
                            table=table,
                            count=int(row["n"] or 0),
                            last=last.isoformat() if isinstance(last, datetime) else (str(last) if last else ""),
                        )
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_ledger_read_failed err=%s", exc)
        return out

    async def _record_self_now_run_id(self, run_id: str) -> None:
        """Record every ``self.now`` sitting's run_id at kickoff (before any refusal or finish).

        Used for two guards: (1) excluding refused/unlabeled ``self.now`` graph drafts from
        ``anatomy.as_one`` priors, and (2) knowing a ``self.now`` run at its finish, so it is closed and never mirrored,
        even if an older ``orion-durable-runs`` dropped ``self_question_id`` and the node omitted
        ``s.question_id``.
        """
        rid = str(run_id or "").strip()
        if not rid:
            return
        self._self_now_run_ids.add(rid)
        redis = getattr(self._bus, "redis", None)
        if redis is not None and hasattr(redis, "sadd"):
            try:
                await redis.sadd(_SELF_NOW_RUN_IDS_KEY, rid)
            except Exception as exc:  # noqa: BLE001
                logger.warning("curiosity_self_now_run_id_record_failed run=%s err=%s", rid, exc)

    async def _is_recorded_self_now_run(self, run_id: str) -> bool:
        rid = str(run_id or "").strip()
        if not rid:
            return False
        if rid in self._self_now_run_ids:
            return True
        redis = getattr(self._bus, "redis", None)
        if redis is not None and hasattr(redis, "sismember"):
            try:
                return bool(await redis.sismember(_SELF_NOW_RUN_IDS_KEY, rid))
            except Exception as exc:  # noqa: BLE001
                logger.warning("curiosity_self_now_run_id_check_failed run=%s err=%s", rid, exc)
        return False

    async def _self_now_excluded_run_ids(self) -> tuple[tuple[str, ...], bool]:
        """Run ids of every known ``self.now`` sitting (mirrored in Postgres OR kicked off in Redis).

        Returns ``(run_ids, ok)``. If a configured store fails to answer, logs WARNING and returns
        ``((), False)`` so ``anatomy.as_one`` declines to pick a prior rather than silently
        dropping the exclusion guard for that kickoff.
        """
        ids: set[str] = set(self._self_now_run_ids)
        redis = getattr(self._bus, "redis", None)
        if redis is not None and hasattr(redis, "smembers"):
            try:
                raw_members = await redis.smembers(_SELF_NOW_RUN_IDS_KEY)
                for m in raw_members or ():
                    if isinstance(m, bytes):
                        m = m.decode("utf-8", errors="replace")
                    s = str(m or "").strip()
                    if s:
                        ids.add(s)
            except Exception as exc:  # noqa: BLE001
                logger.warning("curiosity_self_now_run_ids_redis_read_failed err=%s", exc)
                return (), False
        pool = self._pool_provider()
        if pool is not None:
            try:
                async with pool.acquire() as conn:
                    rows = await conn.fetch(SELF_NOW_ENTRY_IDS_SQL)
            except Exception as exc:  # noqa: BLE001
                logger.warning("curiosity_self_now_run_ids_pg_read_failed err=%s", exc)
                return (), False
            prefix = "self-definition:"
            for r in rows or ():
                eid = str(r.get("entry_id") or "").strip()
                if eid.startswith(prefix) and len(eid) > len(prefix):
                    ids.add(eid[len(prefix):])
                reaff_run = str(r.get("reaffirmed_run_id") or "").strip()
                if reaff_run:
                    ids.add(reaff_run)
                raw_ids = r.get("reaffirmed_run_ids") or ()
                if isinstance(raw_ids, str):
                    raw_ids = [part.strip() for part in raw_ids.strip("{}").split(",") if part.strip()]
                for raw in raw_ids:
                    rid = str(raw or "").strip()
                    if rid:
                        ids.add(rid)
        return tuple(sorted(ids)), True

    async def _recorded_body_run_ids(self) -> Optional[tuple[str, ...]]:
        """Sittings recorded as asking the body question, so an answer whose node left the question id
        out is still found. None when they could not be read: then only labelled answers are found, and
        how many answers there are is not known."""
        pool = self._pool_provider()
        if pool is None:
            return ()
        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(BODY_RUN_IDS_SQL, BODY_QUESTION_ID)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_body_run_ids_read_failed err=%s", exc)
            return None
        return tuple(str(r.get("run_id") or "") for r in rows or ())

    async def _read_self_context(self) -> tuple[Optional[SelfDefinition], Optional[int]]:
        """The latest body-map definition Orion wrote, and how many exist. One thread hop.

        Excludes ``self.now`` nodes (by graph properties, mirrored Postgres run_ids, AND
        kickoff-recorded Redis run_ids covering refused drafts) so ``anatomy.as_one`` never
        revises a ``self.now`` answer. Declines to pick a prior if the exclusion list could not
        be built.
        """
        reader = self._reader
        if reader is None:
            return None, None
        exclude_run_ids, guard_ok = await self._self_now_excluded_run_ids()
        if not guard_ok:
            logger.warning(
                "curiosity_self_context_skipped reason=self_now_exclusion_unavailable -- "
                "declining to pick an anatomy.as_one prior without the self.now exclusion list"
            )
            return None, None
        body_run_ids = await self._recorded_body_run_ids()

        def _read() -> tuple[Optional[SelfDefinition], Optional[int]]:
            return (
                read_latest_body_self_definition(
                    reader, exclude_run_ids=exclude_run_ids, body_run_ids=body_run_ids or ()),
                None if body_run_ids is None else read_body_self_definition_count(
                    reader, exclude_run_ids=exclude_run_ids, body_run_ids=body_run_ids),
            )

        try:
            latest, count = await asyncio.to_thread(_read)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_context_read_failed err=%s", exc)
            return None, None
        return await self._with_mirrored_fit(latest), count

    async def _with_mirrored_fit(self, definition: Optional[SelfDefinition]) -> Optional[SelfDefinition]:
        """The graph keeps the full definition; the mirrored row holds Orion's
        fit when the hop wrote one. Read-back shows that fit, so the prompt and
        chat show Orion the same words. No fit -> the definition unchanged."""
        if definition is None or not needs_fit(definition):
            return definition
        pool = self._pool_provider()
        if pool is None:
            return definition
        try:
            async with pool.acquire() as conn:
                content = await conn.fetchval(
                    SELF_CONCEPT_CONTENT_SQL, f"self-body:{definition.run_id}"
                )
                if not content:
                    content = await conn.fetchval(
                        SELF_CONCEPT_CONTENT_SQL, f"self-definition:{definition.run_id}"
                    )
        except Exception as exc:  # noqa: BLE001
            logger.info("curiosity_self_definition_fit_lookup_failed run=%s err=%s", definition.run_id, exc)
            return definition
        content = str(content or "").strip()
        full = definition.text.strip()
        # A prefix of the full text is a cut (the pre-2026-11-03 blind cut), not a fit.
        if content and len(content) <= SELF_DEFINITION_TEXT_CAP and not full.startswith(content):
            return with_fit_text(definition, content)
        return definition

    async def _read_previous_lived(
        self, question_id: str, *, run_id: str = ""
    ) -> Optional[PreviousLivedAnswer]:
        """The most recent answer to one lived question -- the one a new answer
        revises. Graph first: the mirror table skips evidence-less drafts, so
        it named a 10-01 answer as "previous" while a 10-04 one existed, and
        the 10-09 answer recorded `revises` against the older one. The mirror
        is the fallback when the graph cannot answer or holds nothing."""
        graph_answered = False
        if self._reader is not None:
            try:
                current = await asyncio.to_thread(
                    read_current_lived_answers, self._reader, [question_id],
                    exclude_run_id=run_id,
                )
                graph_answered = current is not None
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "curiosity_previous_lived_graph_read_failed question_id=%s err=%s",
                    question_id, exc,
                )
                current = None
            answer = (current or {}).get(question_id)
            if answer is not None:
                content = (
                    showing_note_as_rendered(answer.text)
                    if is_showing_question(question_id)
                    else answer.text
                )
                return PreviousLivedAnswer(
                    content=content, evidence=list(answer.evidence), run_id=answer.run_id,
                    habits=dict(answer.habits),
                )
        mirrored = await self._read_previous_lived_mirror(question_id)
        if mirrored is None and not graph_answered:
            # The mirror skips answers without evidence, so its silence does not mean "never written".
            return PreviousLivedAnswer(content="", evidence=[], unreadable=True)
        return mirrored

    async def _read_previous_lived_mirror(self, question_id: str) -> Optional[PreviousLivedAnswer]:
        """Latest mirrored answer for one lived draw from self_concept_history."""
        pool = self._pool_provider()
        if pool is None:
            return None
        concept_id = lived_concept_id(question_id)
        try:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(PREVIOUS_LIVED_SQL, concept_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "curiosity_previous_lived_read_failed question_id=%s err=%s",
                question_id,
                exc,
            )
            return None
        if row is None:
            return None
        raw_evidence = row.get("evidence_refs")
        if isinstance(raw_evidence, list):
            evidence = [str(v) for v in raw_evidence]
        elif isinstance(raw_evidence, str):
            try:
                parsed = json.loads(raw_evidence)
            except (ValueError, TypeError):
                evidence = []
            else:
                evidence = [str(v) for v in parsed] if isinstance(parsed, list) else []
        else:
            evidence = []
        content = str(row.get("content") or "").strip()
        if not content:
            return None
        run_id = ""
        for ref in evidence:
            if ref.startswith("worldview:LivedAnswer:"):
                run_id = ref.removeprefix("worldview:LivedAnswer:")
                break
        habits = parse_choice_refs(evidence) if is_voice_question(question_id) else {}
        if is_voice_question(question_id):
            from orion.personality.voice_mirror import voice_note_as_rendered

            content = voice_note_as_rendered(content)
        elif is_showing_question(question_id):
            content = showing_note_as_rendered(content)
        return PreviousLivedAnswer(content=content, evidence=evidence, run_id=run_id, habits=habits)

    def _voice_pool(self, pool: list) -> list:
        """With the voice mirror off, lived.voice is parked: left out of the pool, never picked."""
        if self.voice_mirror_enabled:
            return pool
        return [q for q in pool if not is_voice_question(q.question_id)]

    def _showing_pool(self, pool: list) -> list:
        """With self-showing off, showing.chat and showing.prime are parked: never picked."""
        if self.self_showing_enabled:
            return pool
        return [q for q in pool if not is_showing_question(q.question_id)]

    def _showing_refusal_key(self, surface: str) -> str:
        return f"orion:curiosity:self_showing:last_refusal:{surface}"

    async def _record_showing_refusal(self, surface: str, note: str) -> None:
        cleaned = str(note or "").strip()
        self._self_showing_last_refusal[surface] = cleaned
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            self._self_showing_refusal_redis_dirty.add(surface)
            return
        try:
            key = self._showing_refusal_key(surface)
            if cleaned:
                await redis.set(key, cleaned, ex=30 * 86400)
            else:
                await redis.delete(key)
            self._self_showing_refusal_redis_dirty.discard(surface)
        except Exception as exc:  # noqa: BLE001
            self._self_showing_refusal_redis_dirty.add(surface)
            logger.warning("curiosity_self_showing_refusal_store_failed surface=%s err=%s", surface, exc)

    async def _read_showing_refusal(self, surface: str) -> str:
        redis = getattr(self._bus, "redis", None)
        if redis is not None:
            try:
                raw = await redis.get(self._showing_refusal_key(surface))
                if raw is None:
                    return (
                        self._self_showing_last_refusal.get(surface, "")
                        if surface in self._self_showing_refusal_redis_dirty
                        else ""
                    )
                if isinstance(raw, (bytes, bytearray)):
                    raw = raw.decode("utf-8", errors="replace")
                return str(raw).strip()
            except Exception as exc:  # noqa: BLE001
                logger.warning("curiosity_self_showing_refusal_read_failed surface=%s err=%s", surface, exc)
        return self._self_showing_last_refusal.get(surface, "")

    async def _gather_showing_readout(self, surface: str, *, now: datetime) -> ShowingReadout:
        last_refusal = await self._read_showing_refusal(surface)
        pool = self._pool_provider()
        if pool is None:
            return ShowingReadout(
                surface=surface,
                now_day=now.astimezone(timezone.utc).date().isoformat(),
                unreadable={"postgres": "no_pool"},
                last_refusal_note=last_refusal,
            )
        try:
            async with pool.acquire() as conn:
                return await gather_showing_readout(
                    conn.fetch,
                    surface=surface,
                    now=now,
                    last_refusal_note=last_refusal,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_showing_readout_failed surface=%s err=%s", surface, exc)
            detail = str(exc).strip()
            return ShowingReadout(
                surface=surface,
                now_day=now.astimezone(timezone.utc).date().isoformat(),
                unreadable={"postgres": f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__},
                last_refusal_note=last_refusal,
            )

    def _charter_file_path(self) -> Path:
        """Where Hub reads Orion's bill of rights for ``self.now`` article titles."""
        return charter_file_path(module_file=__file__, repo_root=os.environ.get("ORION_REPO_ROOT", ""))

    async def _self_question_backoff(self, question_id: str) -> Optional[datetime]:
        """When a stepped-aside question may return, or None. Reads Redis when this process holds
        nothing (e.g. after a restart)."""
        held = self._self_question_backoff_until.get(question_id)
        if held is not None:
            return held
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return None
        try:
            raw = await redis.get(_SELF_QUESTION_BACKOFF_PREFIX + question_id)
            if raw is None:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            until = datetime.fromisoformat(str(raw).strip())
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_question_backoff_read_failed question_id=%s err=%s", question_id, exc)
            return None
        until = until if until.tzinfo else until.replace(tzinfo=timezone.utc)
        self._self_question_backoff_until[question_id] = until
        return until

    async def _step_self_question_aside(
        self, picked, *, now: datetime, seconds: int, reason: str
    ) -> datetime:
        """A picked question could not start: keep it out of the draw for ``seconds`` and store why
        (issues #5672 and #5682). Returns when it may be picked again."""
        until = now + timedelta(seconds=seconds)
        self._self_question_backoff_until[picked.question_id] = until
        redis = getattr(self._bus, "redis", None)
        if redis is not None:
            try:
                await redis.set(
                    _SELF_QUESTION_BACKOFF_PREFIX + picked.question_id, until.isoformat(), ex=int(seconds)
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "curiosity_self_question_backoff_write_failed question_id=%s err=%s", picked.question_id, exc
                )
        await self._record_self_question_skip(picked, now=now, reason=reason)
        return until

    async def _drop_stepped_aside(self, pool: list, *, now: datetime) -> list:
        """The pool without questions that lately could not start. Runs before the naming branch too:
        its pinned-floor check would otherwise wait on a question that is not going to be asked."""
        kept = []
        for q in pool:
            if is_self_now_question(q.question_id) or is_showing_question(q.question_id):
                until = await self._self_question_backoff(q.question_id)
                if until is not None and now < until:
                    logger.info(
                        "curiosity_self_question_backoff question_id=%s until=%s", q.question_id, until.isoformat()
                    )
                    continue
            kept.append(q)
        return kept

    async def _stepped_back(self, *, now: Optional[datetime] = None) -> tuple[str, ...]:
        """The old self-questions that a position Orion lived by took the place of (wonders design, W3). Their stored
        answers stay. When the positions can not be read, none has stepped back."""
        if not positions_open():
            return ()
        now = now or datetime.now(timezone.utc)
        try:
            async with self._pool_provider().acquire() as conn:
                mine = mine_from_rows(await conn.fetch(STANDS_SQL), await conn.fetch(MEETINGS_SQL), now=now)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_questions_step_back_unread err=%s", type(exc).__name__, exc_info=exc)
            return ()
        return stepping_back(mine)

    async def _drop_stepped_back(self, pool: list, *, now: datetime) -> list:
        back = await self._stepped_back(now=now)
        return [q for q in pool if q.question_id not in back]

    # --- "Who am I now?" -----------------------------------------------------
    #
    # Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, Rev 11. A sitting is a durable run whose one
    # turn is several plain model calls, each saved on self_now_sitting before the next (scripts/self_now_sitting_run.py).
    # Nothing Orion writes there travels on the run, in the journal or in a log.

    async def _self_now_pool(self, pool: list, *, now: datetime) -> list:
        """The pool, without ``self.now`` when no sitting may be held: switched off, asked under 24 hours ago, no letter
        written after the letter fix yet, yesterday's letter still to come (before noon), a draft still waiting for its second reading (for its first 7 days), nothing
        new since the last answer, or any of this could not be read."""
        others = [q for q in pool if not is_self_now_question(q.question_id)]
        sn = next((q for q in pool if is_self_now_question(q.question_id)), None)
        if sn is None or not self.self_now_enabled:
            return others
        if not self_now_eligible(sn, now=now, last_version_at=None, newest_material_at=None):
            return others
        pg_pool = self._pool_provider()
        if pg_pool is None:
            return others
        try:
            async with pg_pool.acquire() as conn:
                draft = await conn.fetchrow(WAITING_DRAFT_SQL)
                last = await conn.fetchval(LAST_ANSWERED_SQL)
                newest = await newest_material_at(conn.fetch) if last is not None else None
                first = await first_story_start(conn.fetch) if last is None else None
                early = await letter_still_to_come(conn.fetchval, now)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_now_eligibility_failed err=%s", exc)
            return others
        if draft is not None and now - draft["finished_at"] < DRAFT_REPLACEABLE_AFTER:
            reason = "draft_waits_for_second_reading"
        elif last is None and first is None:
            reason = "no_letter_since_the_letter_fix"
        elif early:
            reason = "yesterdays_letter_still_to_come"
        elif not self_now_eligible(sn, now=now, last_version_at=last, newest_material_at=newest):
            reason = "nothing_new"
        else:
            return pool
        logger.info("curiosity_self_now_skipped reason=%s", reason)
        return others

    async def _looked_back_lines(self, since: datetime, until: datetime) -> dict[str, Any]:
        """The look-back answers between two times, from orion-durable-runs, which holds them and takes quoted chat out: ``lines``, and
        ``left_out``, how many could not be cleaned. A failed read is said in the text."""
        root = str(self.durable_runs_url or "").strip().rstrip("/")
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(f"{root}/look-back/story", params={"since": since.isoformat(), "until": until.isoformat()})
        resp.raise_for_status()
        return dict(resp.json())

    async def _self_now_sit(
        self, picked, *, now: datetime, run_id: str, correlation_id: str, done_today: int
    ) -> Optional[str]:
        """Write down what this sitting shows, then hand it to its run. Held under `_run_lock`. A sitting that cannot be
        written down, or has no letters, wants or chats, is not held and uses up nothing."""
        try:
            pg_pool = self._pool_provider()
            if pg_pool is None:
                raise RuntimeError("no postgres pool")
            async with pg_pool.acquire() as conn:
                last = await conn.fetchval(LAST_ANSWERED_SQL)
                since = last or await first_story_start(conn.fetch)
                if since is None:
                    raise RuntimeError("no letter to start from")
                looked_back = self._looked_back_lines if look_back_story_on(self.look_back_in_story, now) else None
                if self.look_back_in_story and looked_back is None:
                    logger.warning("curiosity_self_now_look_back_too_early run=%s: LOOK_BACK_IN_STORY is on before its day, so no answer enters", run_id)
                story, not_held = await gather_self_now(
                    conn.fetch, now=now, since=since, first_story=last is None, charter_file=self._charter_file_path(),
                    looked_back=looked_back, mind_changes=self.mind_changes_in_story, felt=self.felt_in_story)
                if not_held is None:
                    await conn.execute(INSERT_SITTING_START_SQL, *start_args(run_id=run_id, started_at=now, story=story))
        except Exception as exc:  # noqa: BLE001 -- a crash here must not block the family
            until = await self._step_self_question_aside(
                picked, now=now, seconds=SELF_QUESTION_START_BACKOFF_SEC, reason=f"self_now_gather_failed: {type(exc).__name__}")
            logger.warning("curiosity_self_now_skipped run=%s reason=gather_failed err=%s backoff_until=%s",
                           run_id, f"{type(exc).__name__}: {exc}", until.isoformat(), exc_info=exc)
            return "self_now_gather_failed"
        if not_held is not None:
            sources = ",".join(sorted(story.unreadable)) or "none"
            until = await self._step_self_question_aside(
                picked, now=now, seconds=SELF_QUESTION_BLIND_BACKOFF_SEC, reason=f"self_now_not_held: {not_held}; unread: {sources}")
            logger.warning("curiosity_self_now_skipped run=%s reason=%s unread=%s backoff_until=%s",
                           run_id, not_held, sources, until.isoformat())
            return "self_now_not_held"
        await self._record_self_question_ask(picked, now=now)
        await self._push_recent_self_family(picked.family)
        self._last_self_question = picked
        self._self_last_monotonic = time.monotonic()
        self._self_done_today = done_today + 1
        previous_stamp = await self._read_cooldown_stamp(LINE_SELF_INQUIRY)
        await self._record_investigation(now, run_id, LINE_SELF_INQUIRY)
        await self._record_self_inquiry_decision(run_id)
        await self._record_self_now_run_id(run_id)
        logger.info("curiosity_self_now_starting run=%s since=%s story_chars=%s records=%s unread=%s corr=%s",
                    run_id, since.isoformat(), len(story.text), len(story.records), sorted(story.unreadable), correlation_id)
        stop, text, debug = await self._run_self_turn(
            run_id=run_id, correlation_id=correlation_id, prompt=SITTING_PROMPT, material=StudyMaterial(generated_at=now),
            retrieval_query=None, previous_stamp=previous_stamp, self_question_id=picked.question_id,
        )
        if stop is not None:
            return stop or None
        if not text:
            await self._self_now_run_ended(run_id, f"turn_failed: {debug.get('error') or 'no reason given'}")
            return "empty_generation"
        return None

    async def _self_now_run_ended(self, run_id: str, reason: str) -> None:
        """A run is over. Close its sitting if the sitting did not close itself, or let its second reading be tried
        again. Both match nothing for any other run."""
        pool = self._pool_provider()
        now = datetime.now(timezone.utc)
        try:
            if pool is None:
                raise RuntimeError("no postgres pool")
            async with pool.acquire() as conn:
                landed = await conn.fetchval(SITTING_LANDED_SQL, run_id)
                await conn.execute(FINISH_SITTING_SQL, run_id, now, STORED if landed else REFUSED,
                                   None if landed else reason[:300], landed, None)
                await conn.execute(REREAD_RUN_ENDED_SQL, run_id, now + REREAD_RETRY, reason[:300])
        except Exception as exc:  # noqa: BLE001 -- the second reading's own clock comes due again without this
            logger.warning("curiosity_self_now_run_end_failed run=%s err=%s", run_id, exc)

    async def _self_now_ask(self, step: str, prompt: str, *, run_id: str, timeout_sec: float,
                            gpu_lease: GpuLeaseRefV1 | None) -> str:
        """One call of the cortex verb `self_now_turn`: the prompt as the only message, no tools, nothing added. Raises
        unless a whole answer came back."""
        corr = uuid4()
        reply_channel = f"{self.cortex_result_prefix}:{corr}"
        request = CortexClientRequest(
            mode="brain", route_intent="none", verb=SELF_NOW_VERB, packs=[],
            options={
                "caller_messages_verbatim": True, "llm_route": GPU_LEASE_ROUTE if gpu_lease else (self.llm_route or "agent"),
                "llm_lane": "agent", "execution_lane": "background", "max_tokens": SELF_NOW_MAX_TOKENS,
                "chat_template_kwargs": {"enable_thinking": False}, "gateway_read_timeout_sec": timeout_sec,
                "skip_brain_reply_context": True, "skip_unified_beliefs": True, "skip_autonomy_context": True,
                "skip_chat_stance_inputs": True, "skip_spark_candidate_publish": True, "no_write": True,
                **({"gpu_lease": gpu_lease.model_dump(mode="json")} if gpu_lease else {}),
            },
            recall=RecallDirective(enabled=False, required=False),
            context=CortexClientContext(messages=[LLMMessage(role="user", content=prompt)], raw_user_text=prompt,
                                        trace_id=str(corr), metadata={"purpose": SELF_NOW_VERB}),
        )
        raw = await self._bus.rpc_request(
            self.cortex_request_channel,
            BaseEnvelope(kind="cortex.orch.request", source=self._source_ref, correlation_id=corr, reply_to=reply_channel,
                         payload=request.model_dump(mode="json")),
            reply_channel=reply_channel, timeout_sec=timeout_sec, require_listener=True,
        )
        decoded = self._bus.codec.decode(raw.get("data") if isinstance(raw, dict) else raw)
        payload = decoded.envelope.payload if decoded.ok else None
        if not isinstance(payload, dict) or not payload.get("ok", False):
            raise RuntimeError(f"self_now_{step}_failed: {cortex_exec_failure_detail(payload or {}) or 'no usable reply'}"[:300])
        text = str(payload.get("final_text") or "").strip()
        if not text or looks_like_error_text(text):
            raise RuntimeError(f"self_now_{step}_no_answer")
        if cortex_payload_truncated(payload):
            raise RuntimeError(f"self_now_{step}_cut_off")
        logger.info("curiosity_self_now_turn run=%s step=%s prompt_chars=%s chars=%s", run_id, step, len(prompt), len(text))
        return text

    async def _publish_self_now_answer(self, row: SelfConceptHistoryV1) -> None:
        """Send the answer to its one writer (sql-writer) and wait until it is in the table."""
        await self._bus.publish(
            SELF_CONCEPT_HISTORY_WRITE_CHANNEL,
            BaseEnvelope(kind=SELF_CONCEPT_HISTORY_WRITE_KIND, source=self._source_ref,
                         correlation_id=uuid5(NAMESPACE_URL, f"{SELF_INQUIRY_TAG}:{row.entry_id}"), payload=row.model_dump(mode="json")))
        for _ in range(SELF_NOW_LANDED_POLLS):
            if await self._self_concept_entry_exists(row.entry_id):
                return
            await asyncio.sleep(0.5)
        raise RuntimeError("self_now_answer_did_not_reach_the_table")

    async def _wonder_is_idle(self, now: Optional[datetime] = None) -> bool:
        now = now or datetime.now(timezone.utc)
        level = self._arousal_level(self.arousal_self_inquiry_enabled, now)
        if level in ("strained", "engaged"):
            return False
        # Juniper is talking right now: the same clock Orion's unasked messages wait on. None is "no database" or "no
        # message found", which that read does not tell apart, so it is unknown, and unknown is not idle.
        from scripts.endogenous_outreach import _seconds_since_juniper_spoke

        try:
            spoke_ago = await asyncio.to_thread(_seconds_since_juniper_spoke)
        except Exception as exc:  # noqa: BLE001 -- unknown is not idle, and a failed read must not end curiosity's tick
            logger.warning("wonder_idle_unread err=%s", exc)
            return False
        if spoke_ago is None:
            logger.warning("wonder_idle_unread err=no_clock")
            return False
        return spoke_ago >= WONDER_JUNIPER_QUIET_SEC

    async def tick_wonder(self, *, now: Optional[datetime] = None) -> Optional[str]:
        """One wonder decision. Returns a block reason, None if it ran, or 'dispatched'."""
        from scripts.curiosity_ask_juniper import WONDER_ASK_KIND
        from scripts.wonder_run import (
            gather_live_tensions,
            governor_supports_wonder_binding,
            one_want_went_the_whole_way,
        )

        now = now or datetime.now(timezone.utc)
        pool = self._pool_provider()
        store = PostgresWonderStore(pool) if pool is not None else None

        async def _mark(state: str) -> str:
            if store is not None:
                try:
                    await store.set_line_state(state, now)
                except Exception:  # noqa: BLE001
                    pass
            return state

        if not self.wonder_enabled:
            return await _mark("off")
        if self._run_lock.locked():
            return "already_running"
        if pool is None or store is None:
            return "stores_not_ready"

        # Section 13 deploy safety: check governor capability BEFORE touching wonder_* tables so Hub
        # landing before the migration or governor upgrade skips cleanly without damaging the curiosity tick.
        gov_url = str(
            getattr(self, "governor_health_url", "")
            or os.environ.get("HARNESS_GOVERNOR_HEALTH_URL", "http://127.0.0.1:7156")
        )
        if not await governor_supports_wonder_binding(gov_url):
            logger.info("wonder_skipped reason=governor_lacks_wonder_binding url=%s", gov_url)
            return await _mark("governor_lacks_wonder_binding")  # `dig wonder` says it; a refused start is no sitting row

        def _is_missing_relation(exc: Exception) -> bool:
            cls = type(exc).__name__
            msg = str(exc).lower()
            return cls == "UndefinedTableError" or ("does not exist" in msg and "wonder_" in msg)

        try:
            # Recover an orphaned mid-sitting row left open by a Hub restart (no active sitting token in this Hub
            # process), instead of holding the line queued. A durable run resumes its own sitting after a restart or
            # while it waits for quiet, for as long as its 6 hours last, so only one older than that is orphaned.
            from scripts.wonder_hands_backend import has_active_sitting_token

            stale_rows = await pool.fetch(
                "SELECT sitting_id FROM wonder_sitting WHERE started_at IS NOT NULL "
                "AND finished_at IS NULL AND outcome IS NULL "
                "AND started_at < now() - make_interval(mins => $1)",
                WONDER_ORPHAN_DURABLE_MIN if self.kickoff_via_cortex else WONDER_ORPHAN_IN_PROCESS_MIN,
            )
            for sr in stale_rows or []:
                stale_id = str(sr["sitting_id"])
                if not has_active_sitting_token(stale_id):
                    await pool.execute(
                        "UPDATE wonder_sitting SET finished_at = $2, outcome = 'failed', "
                        "outcome_reason = 'no_run_came_back' "
                        "WHERE sitting_id = $1 AND finished_at IS NULL AND outcome IS NULL",
                        stale_id,
                        now,
                    )
                    logger.warning("wonder_stale_sitting_recovered sitting_id=%s reason=no_run_came_back", stale_id)

            # One sitting open/queued at a time.
            active = await pool.fetchval(
                "SELECT sitting_id FROM wonder_sitting WHERE finished_at IS NULL AND outcome IS NULL "
                "AND queued_at > now() - interval '6 hours' LIMIT 1"
            )
            if active:
                return await _mark("queued")

            if not await self._wonder_is_idle(now):
                return await _mark("not_idle")

            # Section 7: only sittings that actually got the card (started_at IS NOT NULL) count toward the 3.
            started_today = await store.count_started_today(now)
            if started_today >= self.wonder_daily_cap:
                return await _mark("daily_cap")

            last_started = await store.last_started_at()
            if last_started is not None and (now - last_started).total_seconds() < self.wonder_min_cooldown_sec:
                return await _mark("cooldown")

            # Section 4 gate: W1 waits until PR #5908 is live and one want has gone the whole way.
            if not await one_want_went_the_whole_way(pool):
                return await _mark("off")

            await store.seed_threads()
            due_close = await store.find_thread_due_for_closing()
            if due_close is None:
                has_answered_card = bool(
                    await pool.fetchval(
                        "SELECT EXISTS (SELECT 1 FROM orion_ask WHERE source_kind = $1 AND applied_at IS NULL "
                        "AND status = 'answered' AND coalesce(answer, '') <> '')",
                        WONDER_ASK_KIND,
                    )
                )
                quiet_due = await store.find_quiet_due_threads(now)
                if not has_answered_card and not quiet_due:
                    unread: list[str] = []
                    tensions = await gather_live_tensions(pool, now=now, unread=unread)
                    if not tensions:
                        return await _mark("sources_unread" if unread else "no_tension")
        except Exception as exc:  # noqa: BLE001
            if _is_missing_relation(exc):
                logger.warning("wonder_skipped reason=tables_missing err=%s", exc)
                return "tables_missing"
            raise

        run_id = f"wonder-{now.strftime('%Y%m%dT%H%M%S')}"
        correlation_id = run_id
        await store.save_sitting(
            {
                "sitting_id": run_id,
                "kind": "take_a_stand" if due_close is not None else "open_out",
                "offered": [],
                "queued_at": now,
                "started_at": None,
                "outcome": None,
            }
        )
        if self.kickoff_via_cortex:
            dispatched = await self._dispatch_durable_run(
                run_id=run_id,
                correlation_id=correlation_id,
                prompt=WONDER_SITTING_PROMPT,
                material=None,
                line=LINE_WONDER,
                deadline_sec=21600.0,
                timeout_sec=WONDER_ATTEMPT_SEC,
            )
            if dispatched:
                await _mark("queued")
                return "dispatched"
            # Never fall through to an unleased in-process sitting (Section 7 GPU isolation).
            await store.save_sitting(
                {
                    "sitting_id": run_id,
                    "kind": "take_a_stand" if due_close is not None else "open_out",
                    "offered": [],
                    "finished_at": datetime.now(timezone.utc),
                    "outcome": "gave_up_waiting",
                    "outcome_reason": "durable_dispatch_refused",
                }
            )
            return await _mark("dispatch_failed")
        request = CuriosityTurnRequestV1(
            run_id=run_id,
            correlation_id=correlation_id,
            prompt=WONDER_SITTING_PROMPT,
            timeout_sec=WONDER_ATTEMPT_SEC,
            source_tag=WONDER_TAG,
        )
        await self._wonder_turn(request, received=time.monotonic())
        return None

    async def _wonder_turn(self, request: CuriosityTurnRequestV1, *, received: float) -> str:
        from scripts.wonder_run import execute_wonder_sitting_run, only_attempt

        pool = self._pool_provider()
        if pool is None:
            raise RuntimeError("no postgres pool")
        left = max(60.0, request.timeout_sec - (time.monotonic() - received))
        # Hub as the governor's container sees it (HUB_CURIOSITY_SANDBOX_HUB_URL). Hub is on the host network, so it has no
        # container name: with one here every hand answers "could not reach Hub" and the sitting holds nothing of Orion's life.
        hub_url = self.hub_url
        durable_url = str(getattr(self, "durable_runs_url", "") or os.environ.get("HUB_CURIOSITY_DURABLE_RUNS_URL", ""))
        status = await only_attempt(request.run_id, execute_wonder_sitting_run(
            pool=pool,
            bus=self._bus,
            source_ref=self._source_ref,
            cortex_request_channel=self.cortex_request_channel,
            cortex_result_prefix=self.cortex_result_prefix,
            durable_runs_url=durable_url,
            hub_url=hub_url,
            run_id=request.run_id,
            timeout_sec=left,
            gpu_lease=request.gpu_lease,
            is_idle=self._wonder_is_idle,
            turn_corr=request.correlation_id,
        ))
        self._wonder_last_monotonic = time.monotonic()
        if status not in ("no_tension", "sources_unread", "gave_up_waiting"):
            self._wonder_done_today += 1
        return status

    async def _wonder_run_ended(self, run_id: str, *, status: str, reason: str) -> None:
        """Close a queued/failed wonder sitting cleanly. If it never got the GPU card (started_at IS NULL),
        mark it gave_up_waiting so it uses none of the 3 and holds no thread."""
        from scripts.curiosity_ask_juniper import release_wonder_answers

        pool = self._pool_provider()
        if pool is None:
            return
        now = datetime.now(timezone.utc)
        try:
            await release_wonder_answers(pool, sitting_id=run_id)
            row = await pool.fetchrow(
                "SELECT started_at, outcome FROM wonder_sitting WHERE sitting_id = $1", run_id
            )
            if row is None or row["outcome"] is not None:
                return
            never_started = row["started_at"] is None
            outcome = "gave_up_waiting" if never_started else "failed"
            if never_started:
                from scripts.wonder_run import seat_came

                await pool.execute("UPDATE wonder_sitting SET unreadable = unreadable || jsonb_build_object('seat', $2::text) "
                                   "WHERE sitting_id = $1", run_id, await seat_came(pool, run_id))
            await pool.execute(
                # What Orion finished stands, even when the run then failed: a position or page of theirs is not a failure.
                # The reason carries what last stopped it, so a hand that failed never reads as "nothing to think about".
                "UPDATE wonder_sitting s SET finished_at = $2, "
                "outcome_reason = left(concat_ws(' | ', $4::text, nullif(unreadable->>'last_stop', '')), 300), outcome = CASE "
                "WHEN EXISTS (SELECT 1 FROM wonder_stand w WHERE w.sitting_id = s.sitting_id) THEN 'stand' "
                "WHEN EXISTS (SELECT 1 FROM wonder_page p WHERE p.sitting_id = s.sitting_id) THEN 'page' ELSE $3 END "
                "WHERE sitting_id = $1 AND outcome IS NULL",
                run_id,
                now,
                outcome,
                reason[:300],
            )
            if never_started:
                await PostgresWonderStore(pool).set_line_state("gave_up_waiting", now)
        except Exception as exc:  # noqa: BLE001
            logger.warning("wonder_run_end_failed run=%s err=%s", run_id, exc)

    async def _self_now_turn(self, request: CuriosityTurnRequestV1, *, received: float) -> str:
        """The run's one turn. What is saved is never asked again, so a retry carries on where the last attempt stopped."""
        pool = self._pool_provider()
        if pool is None:
            raise RuntimeError("no postgres pool")

        async def ask(step: str, prompt: str) -> str:
            left = request.timeout_sec - (time.monotonic() - received)
            if left < SELF_NOW_MIN_ASK_SEC:
                raise RuntimeError("self_now_no_time_left")
            return await self._self_now_ask(
                step, prompt, run_id=request.run_id, timeout_sec=min(left, SELF_NOW_ASK_TIMEOUT_SEC), gpu_lease=request.gpu_lease)

        sittings = SelfNowSittings(pool=pool, publish=self._publish_self_now_answer, ask=ask, felt=self.felt_in_story)
        return await (sittings.sit if request.prompt == SITTING_PROMPT else sittings.reread)(request.run_id)

    async def _self_now_reread_hold(self, now: datetime) -> Optional[str]:
        """What keeps the second reading from being sent now, or None. It is background work: anything live goes first."""
        if not (self.kickoff_via_cortex and self.durable_admission_enabled):
            return "durable_runs_off"
        if LLM_HOST in await self._rest.refresh(lambda: self._bus.redis):
            return "host_resting"
        if self._run_lock.locked():
            return "already_running"
        level = self._arousal_level(self.arousal_self_inquiry_enabled, now)
        if level in ("strained", "engaged"):
            return f"arousal_{level}"
        if await self.open_self_inquiry_run() is not None:
            return "another_self_inquiry_run_is_open"
        if await self._queue_backlog_blocks():
            return QUEUE_BACKLOG_BLOCK_REASON
        return ENERGY_HOLD_REASON if await self._energy_stakes_hold(now) is not None else None

    async def _tick_self_now_reread(self, *, now: datetime) -> Optional[str]:
        """Send the second reading of a waiting draft when it is due. None: nothing is due. The clock is the row's, so a
        restart loses nothing, and a reading that cannot run is put off with its reason, never dropped."""
        pool = self._pool_provider()
        if not self.self_now_enabled or pool is None:
            return None
        try:
            async with pool.acquire() as conn:
                draft = await conn.fetchrow(WAITING_DRAFT_SQL)
            if draft is None or draft["reread_due_at"] is None or draft["reread_due_at"] > now:
                return None
            hold = await self._self_now_reread_hold(now)
            run_id = uuid4().hex[:12]
            if hold is None:
                async with pool.acquire() as conn:
                    claimed = await conn.execute(CLAIM_REREAD_SQL, draft["run_id"], run_id, now, now + REREAD_LOST_AFTER)
                if str(claimed).endswith(" 0"):
                    return None
                await self._record_self_now_run_id(run_id)
                if await self._dispatch_durable_run(
                    run_id=run_id, correlation_id=str(uuid5(NAMESPACE_URL, f"{SELF_INQUIRY_TAG}:{run_id}")),
                    prompt=REREAD_PROMPT, material=None, line=LINE_SELF_INQUIRY, self_question_id=SELF_NOW_QUESTION_ID,
                    deadline_sec=SELF_NOW_REREAD_DEADLINE_SEC,
                ):
                    logger.info("curiosity_self_now_reread_sent sitting=%s run=%s", draft["run_id"], run_id)
                    return "dispatched"
                hold = "run_not_accepted"
            async with pool.acquire() as conn:
                await conn.execute(REARM_REREAD_SQL, draft["run_id"], now + REREAD_RETRY, hold)
            logger.info("curiosity_self_now_reread_put_off sitting=%s reason=%s", draft["run_id"], hold)
            return hold
        except Exception as exc:  # noqa: BLE001 -- the row stays due; the other lines still run
            logger.warning("curiosity_self_now_reread_failed err=%s", exc, exc_info=True)
            return None

    async def _build_voice_readout(
        self, *, now: datetime, previous: Optional[PreviousLivedAnswer]
    ) -> VoiceReadout:
        """The readout for a lived.voice run. Only habits that cleared the blind label check are
        computed (orion/personality/voice_habits_quality.json). Never raises."""
        choices = dict(previous.habits) if previous is not None else {}
        shown = await self._cleared_habits_with_ask_overlay()
        readout = await read_voice_readout(
            self._pool_provider(),
            now=now,
            shown_habits=shown,
            choices=choices,
            arm=ARM_SELF_INQUIRY,
        )
        return replace(readout, has_note=None if previous is not None and previous.unreadable else previous is not None)

    async def _cleared_habits_with_ask_overlay(self) -> tuple:
        """Committed quality plus a matching answered eval_label_review ask (live clear).

        Current freeze is the open ask's list_sha when one is open for that sample; otherwise
        the answered row's own list. An answered L1 never overlays when an open L2 exists.
        """
        from orion.personality.voice_habits import apply_spot_overlay, load_quality
        from scripts.eval_label_review import (
            EVAL_LABEL_REVIEW_KIND,
            overlay_from_answer_detail,
            resolve_overlay_freeze,
        )

        quality = load_quality()
        try:
            pool = self._pool_provider()
            async with pool.acquire() as conn:
                open_rows = await conn.fetch(
                    """
                    SELECT DISTINCT ON (s.habit)
                        s.habit, s.sample_sha256, s.list_sha256
                    FROM orion_ask a
                    JOIN eval_label_review_state s ON s.ask_id = a.ask_id
                    WHERE a.source_kind = $1 AND a.status = 'open'
                      AND (a.expires_at IS NULL OR a.expires_at > now())
                    ORDER BY s.habit, a.created_at DESC
                    """,
                    EVAL_LABEL_REVIEW_KIND,
                )
                # Newest answered row per habit — including definition_rejected — so a
                # later rejection cannot be hidden behind an older agreed clear.
                answered_rows = await conn.fetch(
                    """
                    SELECT DISTINCT ON (s.habit)
                        a.ask_id, a.answer, a.answer_detail,
                        s.list_sha256, s.sample_sha256, s.habit
                    FROM orion_ask a
                    JOIN eval_label_review_state s ON s.ask_id = a.ask_id
                    WHERE a.source_kind = $1
                      AND a.status = 'answered'
                      AND a.answer = ANY($2::text[])
                    ORDER BY s.habit, a.answered_at DESC NULLS LAST
                    """,
                    EVAL_LABEL_REVIEW_KIND,
                    ["agreed", "corrected", "definition_rejected"],
                )
        except Exception as exc:  # noqa: BLE001 -- fail open to committed quality only
            logger.warning("voice_ask_overlay_unavailable error=%s", exc)
            return cleared_habit_names(quality)
        open_by_habit = {str(r["habit"]): r for r in (open_rows or [])}
        merged = quality
        for row in answered_rows or []:
            detail = row["answer_detail"]
            if isinstance(detail, str):
                import json as _json
                try:
                    detail = _json.loads(detail)
                except Exception:
                    detail = None
            overlay = overlay_from_answer_detail(detail)
            if not overlay:
                continue
            habit = str(overlay.get("habit") or row["habit"] or "")
            open_freeze = open_by_habit.get(habit)
            current_list = resolve_overlay_freeze(
                quality=merged if isinstance(merged, dict) else quality,
                habit=habit,
                answered_sample=str(row["sample_sha256"] or ""),
                answered_list=str(overlay.get("list_sha256") or ""),
                open_sample=str(open_freeze["sample_sha256"]) if open_freeze else None,
                open_list=str(open_freeze["list_sha256"]) if open_freeze else None,
                answered_verdict=str(overlay.get("verdict") or ""),
            )
            if current_list is None:
                continue
            before = cleared_habit_names(merged if isinstance(merged, dict) else quality)
            merged = apply_spot_overlay(merged, overlay, current_list_sha256=current_list)
            after = cleared_habit_names(merged)
            logger.info(
                "voice_ask_overlay_applied ask_id=%s habit=%s verdict=%s list_sha=%s "
                "cleared_before=%s cleared_after=%s",
                row.get("ask_id"),
                habit,
                overlay.get("verdict"),
                (overlay.get("list_sha256") or "")[:16],
                before,
                after,
            )
        return cleared_habit_names(merged)

    async def _self_inquire(
        self, *, now: datetime, run_id: str, correlation_id: str, done_today: int, forced: bool = False
    ) -> Optional[str]:
        """The self-inquiry turn. Held under `_run_lock` by the caller. ``forced``: a person asked for it."""
        last_run_id = await self._read_last_run_id(LINE_SELF_INQUIRY)
        view = await self._read_worldview(
            last_run_id,
            rotate_seed=run_id,
            priors_cypher=LIVE_SELF_PRIORS_CYPHER,
            counts_cypher=SELF_COUNTS_CYPHER,
        )
        if view.is_unavailable:
            logger.warning(
                "curiosity_self_worldview_degraded run=%s detail=%s", run_id, view.unavailable_reason
            )
        latest, definition_count = await self._read_self_context()
        ledger = await self._read_self_ledger()
        senses = await self._read_self_senses()

        await self._ensure_self_question_seed()
        pool = self._showing_pool(
            self._voice_pool(
                merge_seed_with_rows(load_seed_questions(), await self._fetch_self_questions())
            )
        )
        pool = await self._drop_stepped_aside(pool, now=now)
        pool = await self._drop_stepped_back(pool, now=now)
        # Pre-pick branch: one naming sitting instead of a pool question, when durable-runs has a
        # disposition due and Juniper's pinned floor is not overdue (spec section 1).
        packet = await self._choose_naming_packet(pool, now=now)
        if packet is not None:
            return await self._self_name(
                packet=packet, view=view, now=now, run_id=run_id,
                correlation_id=correlation_id, done_today=done_today,
            )
        recent = await self._read_recent_self_families()
        pool = await self._self_now_pool(pool, now=now)
        from orion.act_consequence import action_outcome_seed, readers_live
        if readers_live():
            seed = action_outcome_seed(await self._top_surprise_action_outcome(now))
            if seed is not None:
                pool = [*pool, seed]
        picked = pick_question(
            pool=pool,
            recent_families=recent,
            lived_weight=self.self_lived_weight,
            pinned_floor_days=self.self_pinned_floor_days,
            now=now,
            door_enabled=self.self_question_door_enabled,
        )
        if is_self_now_question(picked.question_id):
            return await self._self_now_sit(
                picked, now=now, run_id=run_id, correlation_id=correlation_id, done_today=done_today)
        showing_readout: Optional[ShowingReadout] = None
        if is_showing_question(picked.question_id):
            surface = showing_surface(picked.question_id)
            if surface is not None:
                showing_readout = await self._gather_showing_readout(surface, now=now)
                if not showing_readout.counts and showing_readout.unreadable:
                    sources = ",".join(sorted(showing_readout.unreadable))
                    until = await self._step_self_question_aside(
                        picked, now=now, seconds=SELF_QUESTION_BLIND_BACKOFF_SEC,
                        reason=f"self_showing_readout_unreadable: {sources}",
                    )
                    logger.warning(
                        "curiosity_self_showing_skipped run=%s surface=%s reason=readout_unreadable sources=%s "
                        "backoff_until=%s",
                        run_id, surface, sources, until.isoformat(),
                    )
                    return "self_showing_readout_unreadable"
        await self._record_self_question_ask(picked, now=now)
        await self._push_recent_self_family(picked.family)
        self._last_self_question = picked

        # Counted BEFORE the turn, same rule as the investigation line.
        self._self_last_monotonic = time.monotonic()
        self._self_done_today = done_today + 1
        previous_stamp = await self._read_cooldown_stamp(LINE_SELF_INQUIRY)
        await self._record_investigation(now, run_id, LINE_SELF_INQUIRY)
        previous_lived = None
        voice_readout: Optional[VoiceReadout] = None
        voice = is_voice_question(picked.question_id)
        if voice:
            # Read before the decision row, which stores the numbers Orion is shown; the readout
            # needs the previous note's choices.
            previous_lived = await self._read_previous_lived(picked.question_id, run_id=run_id)
            voice_readout = await self._build_voice_readout(now=now, previous=previous_lived)
        await self._record_self_inquiry_decision(
            run_id, voice_readout=voice_readout, showing_readout=showing_readout
        )
        # After the decision row, which carries the shown_id (integration patch 3). Started now, awaited
        # just before the prompt, so it overlaps the reads below instead of adding its wait.
        shown = await self._read_shown(run_id, question_id=picked.question_id)
        self_test_facts = self._self_test_facts(
            run_id, shown, kind=LINE_SELF_INQUIRY, question_id=picked.question_id, family=picked.family, forced=forced,
            from_juniper="juniper" in (picked.minted_by, picked.words_by), carried_over=False,
        )
        self_test = await self._draw_self_test(run_id, self_test_facts)
        now_task = asyncio.create_task(self._read_feed(run_id, shown, self_test))

        logger.info(
            "curiosity_self_inquiry_starting run=%s definitions=%s self_priors=%s/%s "
            "ledger_tables=%s continuing=%s corr=%s",
            run_id,
            definition_count if definition_count is not None else "unreadable",
            len(view.live_priors) + len(view.stale_priors),
            view.live_total,
            len(ledger),
            bool(view.continuation and view.continuation.continue_line),
            correlation_id,
        )

        peer_briefs = ()
        if self.contractor_peer_enabled:
            peer_briefs = await self._read_peer_briefs_for_nudge()
        if picked.family == "lived" and not voice:
            # Other lived questions read here, overlapping now_task.
            previous_lived = await self._read_previous_lived(picked.question_id, run_id=run_id)
            if previous_lived is not None:
                checks = await read_answer_checks(self._pool_provider(), picked.question_id)
                previous_lived = replace(previous_lived, checks=checks)
                shown = await self._read_more(shown, previous_run_id=previous_lived.run_id)
        elif shown is not None:
            shown = shown.without_answer()
        now_read = await now_task
        shown = self._shown_after_now(shown, now_read)
        await mark_returned(self._pool_provider(), run_id, view)
        view = await self._ask_back(view)
        prompt = build_self_inquiry_prompt(
            view=view,
            latest=latest,
            definition_count=definition_count,
            ledger=ledger,
            granted_tables=SELF_INQUIRY_PG_TABLES,
            run_id=run_id,
            own_graph=self.graph_own,
            atlas_graph=self.graph_atlas,
            hub_url=self.hub_url,
            repo_root=self.sandbox_repo_root,
            max_hops=self.max_hops,
            stale_after=self.stale_prior_tests,
            graph_enabled=self.graph_enabled,
            contractor_peer_enabled=self.contractor_peer_enabled,
            peer_briefs=peer_briefs,
            question=picked,
            previous_lived=previous_lived,
            senses=senses,
            now=now_read,
            voice_readout=voice_readout,
            showing_readout=showing_readout,
            current_gists=await self._read_current_gists_for_prompt(run_id),
            shown=shown,
            self_test_answer=await self._read_self_test_answer(run_id, self_test_facts),
        )
        self._record_shown(run_id, LINE_SELF_INQUIRY, self._really_changed(shown, view=view, now=now_read, previous=previous_lived))
        # The run id the previous-definition section actually rendered.
        rendered_prior = rendered_definition_run_id(
            latest,
            shows_definition=shows_previous_definition(graph_enabled=bool(self.graph_enabled), question_id=picked.question_id),
        )
        # Claim is unset at kickoff (Orion has not chosen). Continuation note
        # rides on Mind; the SelfDefinition / HelpRequest teach stays on the
        # harness prompt. Same subject builder as world-curiosity.
        self._mind_appraisal_by_run_id[run_id] = _investigation_subject_from_view(shown_view(view, shown))
        # The picked question is this run's standing question: what recall
        # searches for. Durable on the brief / turn request, not the dict above.
        retrieval_query = cap_retrieval_query(picked.text)
        if peer_briefs:
            await publish_peer_briefs_consumed(
                bus=self._bus,
                brief_ids=brief_ids_for_consume(peer_briefs),
                consumer_run_id=run_id,
            )
        material = StudyMaterial(generated_at=now)
        stop, text, debug = await self._run_self_turn(
            run_id=run_id, correlation_id=correlation_id, prompt=prompt, material=material,
            retrieval_query=retrieval_query, previous_stamp=previous_stamp,
            rendered_prior_run_id=rendered_prior,
            self_question_id=picked.question_id,
        )
        if stop is not None:
            return stop or None
        if not text:
            logger.info("curiosity_self_inquiry_no_text run=%s debug=%s", run_id, debug)
            return "empty_generation"

        outcome, footprint, hops, evidence = await self._read_turn_result(run_id)
        if picked.family == "lived":
            lived_answer = await self._read_run_lived_answer(run_id)
            definition = None
        else:
            lived_answer = None
            definition = await self._read_run_self_definition(run_id)
        await self._publish_attention_schema(
            run_id=run_id, outcome=outcome, correlation_id=correlation_id, now=now
        )
        await self._journal(
            material=material,
            text=text,
            correlation_id=correlation_id,
            run_id=run_id,
            harness_step_count=debug.get("harness_step_count"),
            harness_grounding_status=debug.get("harness_grounding_status"),
            harness_elapsed_sec=debug.get("elapsed_sec"),
            harness_fcc_elapsed_sec=debug.get("fcc_elapsed_sec"),
            graph_footprint=footprint,
            hop_notes=hops,
            line=LINE_SELF_INQUIRY,
        )
        await self._enqueue_help_requests_after_run(run_id)
        await self._mirror_self_inquiry_write(
            run_id=run_id,
            correlation_id=correlation_id,
            family=picked.family,
            definition=definition,
            lived_answer=lived_answer,
            rendered_prior_run_id=rendered_prior,
            self_question_id=picked.question_id,
        )
        await self._upsert_orion_minted_questions(run_id)
        write_label = "lived_answer" if picked.family == "lived" else "definition"
        wrote = lived_answer if picked.family == "lived" else definition
        logger.info(
            "curiosity_self_inquiry_journaled run=%s chars=%s wrote=%s evidence=%s hops=%s "
            "%s=%s continue=%s reach_out=%s corr=%s",
            run_id,
            len(text),
            "unreadable" if footprint is None else (format_footprint(footprint) or "nothing"),
            format_evidence(evidence, graph_configured=self._reader is not None),
            len(hops),
            write_label,
            "written" if wrote is not None else "absent",
            bool(outcome and outcome.continue_line),
            bool(outcome and outcome.reach_out),
            correlation_id,
        )
        if outcome is not None and outcome.reach_out:
            await self._maybe_reach_out(
                outcome=outcome,
                finding_text=text,
                run_id=run_id,
                hop_notes=hops,
                line=LINE_SELF_INQUIRY,
            )
        return None

    async def _run_self_turn(
        self,
        *,
        run_id: str,
        correlation_id: str,
        prompt: str,
        material: StudyMaterial,
        retrieval_query: Optional[str],
        previous_stamp: Optional[str],
        rendered_prior_run_id: Optional[str] = None,
        self_question_id: Optional[str] = None,
    ) -> tuple[Optional[str], str, dict]:
        """Run one self-inquiry turn: durable dispatch first, in-process as the fallback.

        Returns ``(stop, text, debug)``. ``stop`` is ``"dispatched"`` when durable-runs took the
        run, ``""`` when admission is unconfirmed (the caller returns None and must not refund),
        and None when the turn ran here and ``text``/``debug`` hold its result."""
        if self.kickoff_via_cortex:
            try:
                dispatched = await self._dispatch_durable_run(
                    run_id=run_id,
                    correlation_id=correlation_id,
                    prompt=prompt,
                    material=material,
                    line=LINE_SELF_INQUIRY,
                    retrieval_query=retrieval_query,
                    rendered_prior_run_id=rendered_prior_run_id,
                    self_question_id=self_question_id,
                )
            except asyncio.CancelledError:
                if not self.durable_admission_enabled:
                    await self._refund_investigation(previous_stamp, LINE_SELF_INQUIRY)
                raise
            if dispatched:
                return "dispatched", "", {}
            if self.durable_admission_enabled:
                # Registration may have committed before the receipt was lost.
                # Never bypass admission or refund a potentially queued run.
                logger.warning("curiosity_admission_unconfirmed run=%s", run_id)
                return "", "", {}
            logger.warning(
                "curiosity_durable_dispatch_fell_back run=%s line=%s -- running the turn in-process",
                run_id,
                LINE_SELF_INQUIRY,
            )
        try:
            if self.kickoff_via_cortex or is_sitting_prompt(prompt):
                turn = await self._turn_result_for(
                    CuriosityTurnRequestV1(
                        run_id=run_id,
                        correlation_id=correlation_id,
                        prompt=prompt,
                        fcc_model_label=self._fcc_model_label,
                        timeout_sec=float(self.timeout_sec),
                        source_tag=SELF_INQUIRY_TAG,
                        retrieval_query=retrieval_query,
                    ),
                    hold_lock=False,
                )
                text, debug = turn.text, {**dict(turn.debug), **({"error": turn.error} if turn.error else {})}
            else:
                measured = self._measured_turn(SELF_INQUIRY_TAG)
                turn_started_at = datetime.now(timezone.utc)
                if measured:
                    await self._spend_turn_started(run_id)
                async with self._words_watched(run_id, correlation_id, SELF_INQUIRY_TAG):
                    text, debug = await self._generate(
                        prompt,
                        correlation_id,
                        source=SELF_INQUIRY_TAG,
                        parent_run_id=run_id,
                        **({"retrieval_query": retrieval_query} if retrieval_query else {}),
                    )
                if measured:
                    await self._spend_turn_ended(run_id, turn_ok=bool(text))
                self._schedule_finding_register(run_id, SELF_INQUIRY_TAG, text, turn_started_at)
                self._schedule_finding_bet(run_id, SELF_INQUIRY_TAG)
                self._schedule_answers(run_id, SELF_INQUIRY_TAG, text, prompt, correlation_id)
                self._schedule_now_cites(run_id, SELF_INQUIRY_TAG, text)
                self._note_self_test_turn(run_id, SELF_INQUIRY_TAG, text, correlation_id)
        except asyncio.CancelledError:
            await self._refund_investigation(previous_stamp, LINE_SELF_INQUIRY)
            raise
        if text and not self.kickoff_via_cortex:
            # `_turn_result_for` already ran the hop on the cortex branch.
            await self._fit_run_answers_quietly(run_id, correlation_id, source_tag=SELF_INQUIRY_TAG)
        return None, text, debug

    # --- the naming branch --------------------------------------------------
    #
    # Orion names their own dispositions (spec docs/superpowers/specs/2026-10-17-personality-
    # orion-names-dispositions-design.md, sections 1-4; decisions 2026-10-20). Same turn, same
    # credentials and budget as any self-inquiry run; one different question, one different
    # write (`:DispositionNaming`), one different mirror (`orion:personality:naming`, never
    # self_concept_history -- that store folds back into the personality graph as evidence).

    def _naming_daily_key(self, now: datetime) -> str:
        local = now.astimezone(self._tz) if self._tz else now
        return f"{_SELF_NAMING_DAILY_COUNT_KEY_PREFIX}{local.date().isoformat()}"

    def _roll_naming_counter(self, now: datetime) -> None:
        today = (now.astimezone(self._tz) if self._tz else now).date().isoformat()
        if self._naming_done_today_date != today:
            self._naming_done_today_date = today
            self._naming_done_today = 0

    async def _naming_runs_today(self, now: datetime) -> int:
        """Naming runs started today (operator's local date). Redis is the durable source, the
        same store as every other line's daily cap; counted at start, so a run still in flight
        counts. In-process fallback when Redis is absent or unreadable."""
        self._roll_naming_counter(now)
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return self._naming_done_today
        try:
            raw = await redis.get(self._naming_daily_key(now))
            return max(int(raw or 0), self._naming_done_today)
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_self_naming_count_read_failed", exc_info=True)
            return self._naming_done_today

    async def _record_naming_run(
        self, now: datetime, run_id: str, packet: DispositionNamingPacketV1
    ) -> None:
        self._roll_naming_counter(now)
        self._naming_done_today += 1
        self._naming_packets[run_id] = packet
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return
        try:
            key = self._naming_daily_key(now)
            await redis.incr(key)
            await redis.expire(key, _STATE_TTL_SEC)
            await redis.setex(
                f"{_SELF_NAMING_PACKET_KEY_PREFIX}{run_id}",
                _SELF_NAMING_PACKET_TTL_SEC,
                packet.model_dump_json(),
            )
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_self_naming_state_write_failed run=%s", run_id, exc_info=True)

    async def _naming_packet_for(self, run_id: str) -> Optional[DispositionNamingPacketV1]:
        """The packet a naming run was shown, or None when this run was not a naming run."""
        packet = self._naming_packets.get(run_id)
        if packet is not None:
            return packet
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return None
        try:
            raw = await redis.get(f"{_SELF_NAMING_PACKET_KEY_PREFIX}{run_id}")
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_self_naming_packet_read_failed run=%s", run_id, exc_info=True)
            return None
        if not raw:
            return None
        try:
            return DispositionNamingPacketV1.model_validate_json(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_naming_packet_invalid run=%s err=%s", run_id, exc)
            return None

    async def _fetch_naming_packet(self) -> tuple[Optional[DispositionNamingPacketV1], str]:
        """(packet, reason). GET {durable_runs_url}/personality/naming/next -- same base URL as
        the personality cue. 204 -> (None, "nothing_due"). Never raises."""
        root = str(self.durable_runs_url or "").strip().rstrip("/")
        if not root:
            return None, "no_url"
        try:
            async with httpx.AsyncClient(timeout=NAMING_FETCH_TIMEOUT_SEC) as client:
                resp = await asyncio.wait_for(
                    client.get(f"{root}{NAMING_NEXT_PATH}"), timeout=NAMING_FETCH_TIMEOUT_SEC
                )
        except Exception as exc:  # noqa: BLE001
            logger.info("curiosity_self_naming_fetch_failed err=%s: %s", type(exc).__name__, str(exc)[:200])
            return None, "fetch_failed"
        if resp.status_code == 204:
            return None, "nothing_due"
        if resp.status_code != 200:
            return None, f"http_{resp.status_code}"
        try:
            return DispositionNamingPacketV1.model_validate(resp.json()), "ok"
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_naming_packet_invalid err=%s", str(exc)[:300])
            return None, "invalid_packet"

    async def _choose_naming_packet(
        self, pool: Any, *, now: datetime
    ) -> Optional[DispositionNamingPacketV1]:
        """The pre-pick decision. A packet only when: the branch is on, no pinned lived question
        is overdue, today's naming cap has room, and durable-runs has a disposition due."""
        if not self.self_naming_enabled:
            return None
        reason: Optional[str] = None
        packet: Optional[DispositionNamingPacketV1] = None
        if pinned_floor_overdue(pool, pinned_floor_days=self.self_pinned_floor_days, now=now,
                                door_enabled=self.self_question_door_enabled):
            reason = "pinned_floor_due"
        elif self.self_naming_daily_cap >= 0 and (
            await self._naming_runs_today(now)
        ) >= self.self_naming_daily_cap:
            reason = "daily_cap"
        else:
            packet, fetched = await self._fetch_naming_packet()
            if packet is None:
                reason = fetched
            elif valid_naming_id(packet.packet_id) is None or valid_naming_id(packet.disposition_id) is None:
                reason, packet = "unsafe_ids", None
        if packet is None:
            logger.info("curiosity_self_naming_skipped reason=%s", reason)
        return packet

    async def _self_name(
        self,
        *,
        packet: DispositionNamingPacketV1,
        view: WorldviewSnapshot,
        now: datetime,
        run_id: str,
        correlation_id: str,
        done_today: int,
    ) -> Optional[str]:
        """One naming sitting. Held under `_run_lock`. Uses one self-inquiry slot; adds none."""
        prompt = build_self_naming_prompt(
            packet=packet,
            run_id=run_id,
            view=view,
            granted_tables=SELF_INQUIRY_PG_TABLES,
            own_graph=self.graph_own,
            atlas_graph=self.graph_atlas,
            hub_url=self.hub_url,
            max_hops=self.max_hops,
            graph_enabled=self.graph_enabled,
        )
        self._self_last_monotonic = time.monotonic()
        self._self_done_today = done_today + 1
        previous_stamp = await self._read_cooldown_stamp(LINE_SELF_INQUIRY)
        await self._record_investigation(now, run_id, LINE_SELF_INQUIRY)
        await self._record_self_inquiry_decision(run_id)
        await self._record_naming_run(now, run_id, packet)
        logger.info(
            "curiosity_disposition_naming_shown run=%s disposition=%s packet=%s evidence=%s "
            "neighbors=%s prior=%s corr=%s",
            run_id,
            packet.disposition_id,
            packet.packet_id,
            len(packet.evidence),
            len(packet.neighbors),
            packet.prior_verdict.verdict if packet.prior_verdict else "-",
            correlation_id,
        )
        self._mind_appraisal_by_run_id[run_id] = _investigation_subject_from_view(view)
        material = StudyMaterial(generated_at=now)
        stop, text, debug = await self._run_self_turn(
            run_id=run_id, correlation_id=correlation_id, prompt=prompt, material=material,
            retrieval_query=cap_retrieval_query(packet.label_excerpt), previous_stamp=previous_stamp,
        )
        if stop is not None:
            # Durable-runs owns the turn; the completion (or failure) event publishes the row.
            return stop or None
        outcome = None
        if text:
            outcome, footprint, hops, _evidence = await self._read_turn_result(run_id)
            await self._publish_attention_schema(
                run_id=run_id, outcome=outcome, correlation_id=correlation_id, now=now
            )
            await self._journal(
                material=material,
                text=text,
                correlation_id=correlation_id,
                run_id=run_id,
                harness_step_count=debug.get("harness_step_count"),
                harness_grounding_status=debug.get("harness_grounding_status"),
                harness_elapsed_sec=debug.get("elapsed_sec"),
                harness_fcc_elapsed_sec=debug.get("fcc_elapsed_sec"),
                graph_footprint=footprint,
                hop_notes=hops,
                line=LINE_SELF_INQUIRY,
            )
            await self._enqueue_help_requests_after_run(run_id)
        else:
            logger.info("curiosity_self_inquiry_no_text run=%s debug=%s", run_id, debug)
        # Exactly one row per naming run, with or without text.
        await self._mirror_disposition_naming(run_id=run_id, correlation_id=correlation_id, packet=packet)
        if not text:
            return "empty_generation"
        if outcome is not None and outcome.reach_out:
            await self._maybe_reach_out(
                outcome=outcome, finding_text=text, run_id=run_id, hop_notes=(), line=LINE_SELF_INQUIRY,
            )
        return None

    async def _read_run_disposition_naming(self, run_id: str) -> Optional[dict[str, Any]]:
        reader = self._reader
        if reader is None:
            return None
        try:
            return await asyncio.to_thread(read_disposition_naming, reader, run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_disposition_naming_read_failed run=%s err=%s", run_id, exc)
            return None

    async def _mirror_disposition_naming(
        self,
        *,
        run_id: str,
        correlation_id: str,
        packet: DispositionNamingPacketV1,
        read_graph: bool = True,
    ) -> Optional[DispositionNamingV1]:
        """Read the run's `:DispositionNaming` read-only, check its structure, publish exactly one
        `DispositionNamingV1` on orion:personality:naming. ``read_graph=False`` for a run that
        never finished (published as no_answer). Returns the row, or None if publishing failed."""
        raw = await self._read_run_disposition_naming(run_id) if read_graph else None
        row = check_naming(raw, packet, run_id)
        self._naming_packets.pop(run_id, None)
        if self._bus is None:
            return None
        try:
            await self._bus.publish(
                PERSONALITY_NAMING_CHANNEL,
                BaseEnvelope(
                    kind=PERSONALITY_NAMING_KIND,
                    source=self._source_ref,
                    correlation_id=uuid5(NAMESPACE_URL, f"{SELF_INQUIRY_TAG}:naming:{run_id}"),
                    payload=row.model_dump(mode="json"),
                ),
            )
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_disposition_naming_publish_failed run=%s", run_id, exc_info=True)
            return None
        logger.info(
            "curiosity_disposition_naming_published run=%s disposition=%s packet=%s verdict=%s "
            "hub_check=%s reasons=%s naming_id=%s corr=%s",
            run_id,
            row.disposition_id,
            row.packet_id,
            row.verdict,
            row.hub_check,
            ",".join(row.refused_reasons) or "-",
            row.naming_id,
            correlation_id,
        )
        return row

    async def _read_run_self_definition(self, run_id: str) -> Optional[SelfDefinition]:
        reader = self._reader
        if reader is None:
            return None
        try:
            return await asyncio.to_thread(read_self_definition, reader, run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_definition_read_failed run=%s err=%s", run_id, exc)
            return None

    async def _read_run_lived_answer(self, run_id: str) -> Optional[LivedAnswer]:
        reader = self._reader
        if reader is None:
            return None
        try:
            return await asyncio.to_thread(read_lived_answer, reader, run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_lived_answer_read_failed run=%s err=%s", run_id, exc)
            return None

    async def _next_self_concept_version(self, concept_id: str) -> int:
        pool = self._pool_provider()
        if pool is None:
            return 1
        try:
            async with pool.acquire() as conn:
                value = await conn.fetchval(SELF_CONCEPT_VERSION_SQL, concept_id)
            return int(value or 1)
        except Exception as exc:  # noqa: BLE001
            logger.info(
                "curiosity_self_concept_version_lookup_failed concept_id=%s err=%s",
                concept_id,
                exc,
            )
            return 1

    async def _mirror_self_definition(
        self,
        definition: Optional[SelfDefinition],
        *,
        run_id: str,
        correlation_id: str,
        rendered_prior_run_id: Optional[str] = None,
        self_question_id: Optional[str] = None,
    ) -> bool:
        """Append the run's `:SelfDefinition` to self_concept_history as ``self:body``, or say exactly why not. True only
        when a row was published."""
        if self._bus is None:
            return False
        if definition is None:
            logger.info("curiosity_self_definition_not_mirrored run=%s reason=absent", run_id)
            return False
        effective_qid = (
            str(self_question_id or "").strip()
            or str(definition.question_id or "").strip()
        )
        if not effective_qid and await self._is_recorded_self_now_run(run_id):
            effective_qid = SELF_NOW_QUESTION_ID
        if not effective_qid:
            effective_qid = ANATOMY_QUESTION_ID
        if effective_qid == SELF_NOW_QUESTION_ID:
            # A "Who am I now?" sitting stores its own answer. A graph node under that question is not one.
            logger.warning("curiosity_self_definition_not_mirrored run=%s reason=self_now_is_stored_by_its_sitting", run_id)
            return False
        definition = await self._with_stored_fit(run_id, SELF_FIT_DEFINITION_FIELD, definition)
        version = await self._next_self_concept_version(SELF_BODY_CONCEPT_ID)
        prior_entry_id = None
        outcome = None
        if definition is not None and definition.is_substantive:
            prior_entry_id, outcome = await self._measure_definition_retest(
                rendered_run_id=rendered_prior_run_id,
                content=mirrored_content(definition),
                concept_id=SELF_BODY_CONCEPT_ID,
            )
        row = build_self_definition_history_write(
            definition,
            version=version,
            prior_entry_id=prior_entry_id,
            retest_outcome=outcome,
            concept_id=SELF_BODY_CONCEPT_ID,
        )
        if row is None:
            logger.warning(
                "curiosity_self_definition_not_mirrored run=%s reason=no_evidence chars=%s -- "
                "a definition with nothing cited stays a draft in Orion's own graph",
                run_id,
                len(definition.text),
            )
            return False
        try:
            await self._bus.publish(
                SELF_CONCEPT_HISTORY_WRITE_CHANNEL,
                BaseEnvelope(
                    kind=SELF_CONCEPT_HISTORY_WRITE_KIND,
                    source=self._source_ref,
                    correlation_id=uuid5(NAMESPACE_URL, f"{SELF_INQUIRY_TAG}:{run_id}"),
                    payload=row.model_dump(mode="json"),
                ),
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "curiosity_self_definition_publish_failed run=%s", run_id, exc_info=True
            )
            return False
        logger.info(
            "curiosity_self_definition_mirrored run=%s concept=%s version=%s chars=%s evidence=%s "
            "revises=%s prior=%s outcome=%s corr=%s",
            run_id,
            row.concept_id,
            row.version,
            len(row.content),
            len(row.evidence_refs),
            definition.revises or "-",
            row.prior_entry_id or "-",
            row.retest_outcome or "-",
            correlation_id,
        )
        return True

    async def _mirror_lived_answer(
        self,
        answer: Optional[LivedAnswer],
        *,
        run_id: str,
        correlation_id: str,
        per_question: bool = False,
    ) -> bool:
        """Append the run's `:LivedAnswer` to self_concept_history, or say why not.
        `per_question` for an investigation run, which may answer several."""
        if self._bus is None:
            return False
        if answer is None:
            logger.info("curiosity_lived_answer_not_mirrored run=%s reason=absent", run_id)
            return False
        if per_question and is_voice_question(answer.question_id):
            # The voice note comes only from its own self-inquiry run, which showed the readout.
            logger.info(
                "curiosity_lived_answer_not_mirrored run=%s reason=voice_only_from_self_inquiry", run_id
            )
            return False
        if per_question and is_showing_question(answer.question_id):
            # Showing notes come only from their own self-inquiry run, which showed the counts.
            logger.info(
                "curiosity_lived_answer_not_mirrored run=%s reason=showing_only_from_self_inquiry", run_id
            )
            return False
        showing_surf = showing_surface(answer.question_id)
        if showing_surf is not None:
            ok_len, char_count = check_showing_note_length(answer.text)
            if not ok_len:
                note = (
                    f"Your last {showing_surf} note was {char_count} characters; the limit is "
                    f"{SHOWING_NOTE_RENDER_CHARS} characters. It was kept as a draft — please shorten it."
                )
                await self._record_showing_refusal(showing_surf, note)
                logger.warning(
                    "curiosity_lived_answer_not_mirrored run=%s reason=over_length_limit "
                    "question_id=%s chars=%s limit=%s",
                    run_id,
                    answer.question_id,
                    char_count,
                    SHOWING_NOTE_RENDER_CHARS,
                )
                return False
            # A showing_readout ref must name the run that showed the readout; any other is dropped,
            # and this run's own ref is added (matching voice_readout handling).
            refs, dropped = showing_readout_refs_for_run(answer.evidence, run_id)
            if dropped:
                logger.warning(
                    "curiosity_showing_readout_ref_dropped run=%s dropped=%s", run_id, dropped
                )
            answer = replace(answer, evidence=refs)
        if is_voice_question(answer.question_id):
            # A voice_readout ref must name the run that showed the readout; any other is dropped,
            # and this run's own ref is added (Orion's review of #4325, Q10).
            refs, dropped = readout_refs_for_run(answer.evidence, run_id)
            if dropped:
                logger.warning(
                    "curiosity_voice_readout_ref_dropped run=%s dropped=%s", run_id, dropped
                )
            answer = replace(answer, evidence=refs)
        if showing_surf is None:
            answer = await self._with_stored_fit(run_id, answer.question_id, answer)
        version = await self._next_self_concept_version(lived_concept_id(answer.question_id))
        row = build_lived_answer_history_write(answer, version=version, per_question=per_question)
        if row is None:
            logger.warning(
                "curiosity_lived_answer_not_mirrored run=%s reason=no_evidence "
                "question_id=%s chars=%s",
                run_id,
                answer.question_id,
                len(answer.text),
            )
            return False
        try:
            await self._bus.publish(
                SELF_CONCEPT_HISTORY_WRITE_CHANNEL,
                BaseEnvelope(
                    kind=SELF_CONCEPT_HISTORY_WRITE_KIND,
                    source=self._source_ref,
                    correlation_id=uuid5(
                        NAMESPACE_URL,
                        f"{SELF_INQUIRY_TAG}:lived:{run_id}"
                        + (f":{answer.question_id}" if per_question else ""),
                    ),
                    payload=row.model_dump(mode="json"),
                ),
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "curiosity_lived_answer_publish_failed run=%s", run_id, exc_info=True
            )
            return False
        logger.info(
            "curiosity_lived_answer_mirrored run=%s question_id=%s version=%s chars=%s "
            "evidence=%s revises=%s corr=%s",
            run_id,
            answer.question_id,
            row.version,
            len(row.content),
            len(row.evidence_refs),
            answer.revises or "-",
            correlation_id,
        )
        if showing_surf is not None:
            await self._record_showing_refusal(showing_surf, "")
            return True
        # The answer is stored; its checks (or none) now replace the older answer's. Never raises.
        await store_answer_checks(self._pool_provider(), self._reader, run_id=run_id,
                                  question_id=answer.question_id, written_at_ms=answer.written_at)
        try:
            await self._mirror_lived_gist(
                answer, answer_entry_id=row.entry_id, run_id=run_id,
                correlation_id=correlation_id, per_question=per_question,
            )
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_self_gist_mirror_crashed run=%s", run_id, exc_info=True)
        return True

    # --- the fit hop -------------------------------------------------------
    #
    # An answer Orion wrote about themself that runs over the reading budget
    # (SELF_DEFINITION_TEXT_CAP) gets ONE more turn from the same model, under
    # the same GPU hold: "rewrite this to fit". The reply is mirrored as the
    # self_concept_history row; the full answer stays on the graph node. A
    # refused or failed hop leaves the full text as the row, and readers cut it
    # at a sentence (orion/text_fit.py). Never a blind mid-word cut.

    async def _fit_run_answers(
        self,
        run_id: str,
        correlation_id: str,
        *,
        source_tag: str,
        gpu_lease: GpuLeaseRefV1 | None = None,
        deadline: float | None = None,
    ) -> int:
        """Run the fit hop for every over-budget answer this run will mirror.
        Returns how many fits were stored. Never raises: the turn already
        succeeded (cancellation still propagates).

        Only answers that WILL be mirrored: a `:SelfDefinition` only on the
        self-inquiry line (investigation runs mirror lived answers only), and
        only evidenced answers (no evidence -> no row). All hops of one turn
        share SELF_FIT_TOTAL_SEC and end before ``deadline``."""
        if self._reader is None:
            return 0
        try:
            definition = (
                await asyncio.to_thread(read_self_definition, self._reader, run_id)
                if source_tag == SELF_INQUIRY_TAG
                else None
            )
            lived = await asyncio.to_thread(read_lived_answers_for_run, self._reader, run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_fit_read_failed run=%s err=%s", run_id, exc)
            return 0
        targets: list[tuple[str, Any]] = []
        if needs_fit(definition) and definition.is_substantive:
            targets.append((SELF_FIT_DEFINITION_FIELD, definition))
        targets += [
            (a.question_id, a)
            for a in lived
            if needs_fit(a) and a.is_substantive and not is_showing_question(a.question_id)
        ]
        if len(targets) > SELF_FIT_MAX_PER_RUN:
            logger.info(
                "curiosity_self_fit_capped run=%s over_budget=%s fitting=%s",
                run_id, len(targets), SELF_FIT_MAX_PER_RUN,
            )
        total_end = time.monotonic() + SELF_FIT_TOTAL_SEC
        end = total_end if deadline is None else min(total_end, deadline - SELF_FIT_DEADLINE_MARGIN_SEC)
        reserve = self.held_turn_finalize_reserve_sec if gpu_lease is not None else 0.0
        fitted = 0
        for field_name, answer in targets[:SELF_FIT_MAX_PER_RUN]:
            if await self._read_stored_fit(run_id, field_name, answer.text):
                continue  # a retried turn already fitted this exact answer
            timeout = min(SELF_FIT_TIMEOUT_SEC, end - time.monotonic() - reserve)
            if timeout < SELF_FIT_MIN_TIMEOUT_SEC:
                logger.info(
                    "curiosity_self_fit_skipped run=%s field=%s reason=no_time_left chars=%s",
                    run_id, field_name, len(answer.text),
                )
                break
            try:
                raw, debug = await self._generate(
                    build_answer_fit_prompt(answer.text),
                    str(uuid5(NAMESPACE_URL, f"{correlation_id}:{SELF_FIT_TAG}:{field_name}")),
                    source=SELF_FIT_TAG,
                    require_lookup=False,
                    timeout_sec=timeout + reserve,
                    resume_key=f"{run_id}:{SELF_FIT_TAG}:{field_name}",
                    **(
                        {
                            "gpu_lease": gpu_lease,
                            "fcc_model_label": f"{FCC_LLAMACPP_MODEL_PREFIX}{GPU_LEASE_ROUTE}",
                        }
                        if gpu_lease is not None
                        else {}
                    ),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("curiosity_self_fit_failed run=%s field=%s err=%s", run_id, field_name, exc)
                continue
            fit = accept_fit_text(raw, answer.text)
            if not fit:
                logger.info(
                    "curiosity_self_fit_refused run=%s field=%s chars=%s reply_chars=%s error=%s",
                    run_id, field_name, len(answer.text), len(raw or ""),
                    (debug or {}).get("error") or "-",
                )
                continue
            if await self._store_fit(run_id, field_name, answer.text, fit):
                fitted += 1
                logger.info(
                    "curiosity_self_fit_stored run=%s field=%s chars=%s fit_chars=%s reply_chars=%s",
                    run_id, field_name, len(answer.text), len(fit), len(raw or ""),
                )
        # After the fit, inside the same time budget (spec section 2): the gist is written from the
        # text that is mirrored, which is the fit when one exists. Not counted in SELF_FIT_MAX_PER_RUN.
        await self._gist_run_answers(
            run_id, correlation_id, source_tag=source_tag, lived=lived,
            end=end, reserve=reserve, gpu_lease=gpu_lease,
        )
        return fitted

    async def _fit_run_answers_quietly(self, run_id: str, correlation_id: str, **kwargs) -> None:
        """`_fit_run_answers` for callers whose turn already succeeded: a cancel
        mid-hop (Hub shutdown) must not turn that success into a refund or a
        retry, so the hop is shielded and its cancellation is swallowed here."""
        try:
            await asyncio.shield(self._fit_run_answers(run_id, correlation_id, **kwargs))
        except asyncio.CancelledError:
            logger.info("curiosity_self_fit_cancelled run=%s", run_id)
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_self_fit_crashed run=%s", run_id, exc_info=True)

    async def _store_fit(self, run_id: str, field_name: str, source_text: str, fit: str) -> bool:
        value = json.dumps({"src": fit_source_hash(source_text), "fit": fit})
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            self._self_fits[(run_id, field_name)] = value
            return True
        key = f"{_SELF_FIT_KEY_PREFIX}{run_id}"
        try:
            await redis.hset(key, field_name, value)
            await redis.expire(key, _STATE_TTL_SEC)
            return True
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_self_fit_store_failed run=%s field=%s", run_id, field_name, exc_info=True)
            return False

    async def _read_stored_fit(self, run_id: str, field_name: str, source_text: str) -> str:
        """The stored fit, only when it was written from exactly ``source_text``."""
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            raw = self._self_fits.get((run_id, field_name), "")
        else:
            try:
                raw = await redis.hget(f"{_SELF_FIT_KEY_PREFIX}{run_id}", field_name)
            except Exception:  # noqa: BLE001
                logger.warning("curiosity_self_fit_read_back_failed run=%s field=%s", run_id, field_name, exc_info=True)
                return ""
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        try:
            stored = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            return ""
        if not isinstance(stored, dict) or stored.get("src") != fit_source_hash(source_text):
            return ""
        return str(stored.get("fit") or "")

    async def _with_stored_fit(self, run_id: str, field_name: str, answer):
        """The answer carrying its stored fit, when the hop wrote one for this text."""
        if answer is None or answer.fit_text.strip():
            return answer
        fit = await self._read_stored_fit(run_id, field_name, answer.text)
        return with_fit_text(answer, fit) if fit else answer

    # --- the gist hop ------------------------------------------------------
    #
    # Spec: docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md, sections
    # 2-2c. After the fit, the same model under the same GPU hold writes a short version of each
    # pinned lived answer (the gist hop), then checks it against the answer (the check hop). Code
    # never writes or cuts a gist. The run's own gists are stored here and published at mirror time
    # next to their answer row; a catch-up gist and a retire act on answers already mirrored, so
    # they publish now.

    @staticmethod
    def _gist_field(question_id: str) -> str:
        return f"{SELF_GIST_FIELD_PREFIX}{question_id}"

    async def _hop_generate(
        self,
        prompt: str,
        hop_corr: str,
        *,
        tag: str,
        resume_key: str,
        timeout: float,
        reserve: float,
        gpu_lease: GpuLeaseRefV1 | None,
        session_id: str | None = None,
    ) -> tuple[str, dict]:
        """One short writing turn, the same call shape as the fit hop.

        ``hop_corr`` must be a plain UUID string: ``HarnessGovernorClient.run`` builds
        ``BaseEnvelope(correlation_id=...)`` with no coercion, so a tagged id like
        ``{uuid}:gist`` fails before the turn starts.
        """
        try:
            UUID(str(hop_corr))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"hop_corr must be a UUID, got {hop_corr!r}") from exc
        return await self._generate(
            prompt,
            hop_corr,
            source=tag,
            require_lookup=False,
            timeout_sec=timeout + reserve,
            resume_key=resume_key,
            **({"session_id": session_id} if session_id else {}),
            **(
                {"gpu_lease": gpu_lease, "fcc_model_label": f"{FCC_LLAMACPP_MODEL_PREFIX}{GPU_LEASE_ROUTE}"}
                if gpu_lease is not None
                else {}
            ),
        )

    async def _write_gist(
        self,
        text: str,
        *,
        run_id: str,
        correlation_id: str,
        question_id: str,
        origin: str,
        end: float,
        reserve: float,
        gpu_lease: GpuLeaseRefV1 | None,
        draft: str = "",
        session_id: str | None = None,
    ) -> tuple[Optional[dict[str, Any]], str]:
        """Gist hop then check hop for one answer text. Returns ``(record, "")`` for an accepted
        gist, else ``(None, reason)`` with reason ``no_time``, ``failed`` or ``refused`` (each
        logged). ``draft`` skips the gist hop: a retire replacement Orion already wrote goes
        straight to the check hop."""
        key = f"{run_id}:{origin}:{question_id}"
        hop_corr = str(uuid5(NAMESPACE_URL, f"{correlation_id}:{SELF_GIST_TAG}:{key}"))
        model_label = ""
        if not draft:
            timeout = min(SELF_FIT_TIMEOUT_SEC, end - time.monotonic() - reserve)
            if timeout < SELF_FIT_MIN_TIMEOUT_SEC:
                logger.info(
                    "curiosity_self_gist_skipped run=%s question_id=%s reason=no_time_left from=%s",
                    run_id, question_id, origin,
                )
                return None, "no_time"
            try:
                raw, debug = await self._hop_generate(
                    build_answer_gist_prompt(text), hop_corr, tag=SELF_GIST_TAG,
                    resume_key=f"{run_id}:{SELF_GIST_TAG}:{origin}:{question_id}",
                    timeout=timeout, reserve=reserve, gpu_lease=gpu_lease, session_id=session_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("curiosity_self_gist_failed run=%s question_id=%s err=%s", run_id, question_id, exc)
                return None, "failed"
            model_label = str((debug or {}).get("fcc_model_label") or "")
            draft = accept_gist_text(raw, text)
            if not draft:
                logger.info(
                    "curiosity_self_gist_refused run=%s question_id=%s reply_chars=%s reason=shape from=%s error=%s",
                    run_id, question_id, len(raw or ""), origin, (debug or {}).get("error") or "-",
                )
                return None, ("failed" if (debug or {}).get("error") and not raw else "refused")
        timeout = min(SELF_FIT_TIMEOUT_SEC, end - time.monotonic() - reserve)
        if timeout < SELF_FIT_MIN_TIMEOUT_SEC:
            logger.info(
                "curiosity_self_gist_skipped run=%s question_id=%s reason=no_time_left from=%s hop=check",
                run_id, question_id, origin,
            )
            return None, "no_time"
        check_corr = str(uuid5(NAMESPACE_URL, f"{correlation_id}:{SELF_GIST_CHECK_TAG}:{key}"))
        try:
            # The check hop gets a session of its own: it sees only the answer and the short
            # version in its prompt, never the run's history or the turn that wrote the draft.
            raw_check, check_debug = await self._hop_generate(
                build_gist_check_prompt(text, draft), check_corr, tag=SELF_GIST_CHECK_TAG,
                resume_key=f"{run_id}:{SELF_GIST_CHECK_TAG}:{origin}:{question_id}",
                timeout=timeout, reserve=reserve, gpu_lease=gpu_lease,
                session_id=f"{SELF_GIST_CHECK_TAG}:{check_corr}",
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_self_gist_check_failed run=%s question_id=%s err=%s", run_id, question_id, exc)
            return None, "failed"
        outcome, gist = resolve_gist_check(raw_check, answer=text, gist=draft)
        if not gist:
            logger.info(
                "curiosity_self_gist_refused run=%s question_id=%s reply_chars=%s reason=check_%s from=%s",
                run_id, question_id, len(raw_check or ""), outcome, origin,
            )
            return None, ("failed" if (check_debug or {}).get("error") and not raw_check else "refused")
        written_by = model_label or str((check_debug or {}).get("fcc_model_label") or "")
        if origin == "retire":
            written_by = "run_turn"  # Orion's own run turn wrote the replacement; the hop only checked it
        return {
            "gist": gist,
            "check": outcome,
            "model_label": written_by,
            "hop_corr": hop_corr,
            "origin": origin,
        }, ""

    async def _read_lived_gist_states(self) -> Optional[dict[str, dict[str, Any]]]:
        """question_id -> {answer row, gist state, newest gist row} for every rendered pinned lived
        question (seed order; the voice question is left out). None when the store did not answer."""
        pool = self._pool_provider()
        if pool is None:
            return None
        qids = list(rendered_lived_question_ids())
        if not qids:
            return {}
        ids = [lived_concept_id(q) for q in qids] + [lived_gist_concept_id(q) for q in qids]
        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(LIVED_NEWEST_ROWS_SQL, ids)
        except Exception as exc:  # noqa: BLE001
            logger.info("curiosity_self_gist_states_read_failed err=%s", exc)
            return None
        newest = {str(r["concept_id"]): dict(r) for r in rows or []}
        out: dict[str, dict[str, Any]] = {}
        for qid in qids:
            answer = newest.get(lived_concept_id(qid))
            gist_row = newest.get(lived_gist_concept_id(qid))
            answer_entry = str((answer or {}).get("entry_id") or "")
            state, row = current_gist(answer_entry, [gist_row] if gist_row else [])
            out[qid] = {"answer": answer, "state": state, "gist_row": row}
        return out

    async def _read_current_gists_for_prompt(self, run_id: str = "") -> list[CurrentLivedGist]:
        """The current gists Orion is shown with the retire MERGE. Empty on any read failure.

        Logs which gist rows this run's prompt carried (``curiosity_self_gists_shown``), so a later
        answer can be traced to the short versions that were in front of Orion when it was written
        (PR #4320 round 3, Q3). A log line, not a stored ref: see the ticket in the PR report."""
        out = await self._current_gists_for_prompt()
        logger.info(
            "curiosity_self_gists_shown run=%s n=%d ids=%s",
            run_id or "-", len(out), ",".join(g.gist_entry_id for g in out) or "-",
        )
        return out

    async def _current_gists_for_prompt(self) -> list[CurrentLivedGist]:
        states = await self._read_lived_gist_states()
        back = await self._stepped_back()  # chat does not carry these, and this list says that it does
        out: list[CurrentLivedGist] = []
        for qid, st in (states or {}).items():
            row = st.get("gist_row")
            if st.get("state") == GIST_STATE_CURRENT and row and qid not in back:
                out.append(CurrentLivedGist(
                    question_id=qid, gist_entry_id=str(row.get("entry_id") or ""),
                    gist=str(row.get("content") or "").strip(),
                ))
        return out

    async def _publish_gist_row(
        self, row, *, run_id: str, correlation_id: str, question_id: str, record: Optional[dict] = None,
    ) -> bool:
        try:
            await self._bus.publish(
                SELF_CONCEPT_HISTORY_WRITE_CHANNEL,
                BaseEnvelope(
                    kind=SELF_CONCEPT_HISTORY_WRITE_KIND,
                    source=self._source_ref,
                    correlation_id=uuid5(NAMESPACE_URL, f"{SELF_GIST_TAG}:{row.entry_id}"),
                    payload=row.model_dump(mode="json"),
                ),
            )
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_self_gist_publish_failed run=%s question_id=%s", run_id, question_id, exc_info=True)
            return False
        return True

    async def _gist_run_answers(
        self,
        run_id: str,
        correlation_id: str,
        *,
        source_tag: str,
        lived: list,
        end: float,
        reserve: float,
        gpu_lease: GpuLeaseRefV1 | None,
    ) -> int:
        """Retires, the run's own gists, then (self-inquiry only) one catch-up. Returns how many
        gists were stored or published. Never raises (cancellation still propagates)."""
        done = 0
        try:
            done += await self._apply_gist_retires(
                run_id, correlation_id, end=end, reserve=reserve, gpu_lease=gpu_lease
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_self_gist_retire_crashed run=%s", run_id, exc_info=True)
        if not self.self_gist_enabled:
            return done
        pinned = set(rendered_lived_question_ids())
        own_qids: set[str] = set()
        for answer in lived:
            if answer.question_id not in pinned or not answer.is_substantive:
                continue
            own_qids.add(answer.question_id)
            # Keyed on the text that is mirrored (the fit when one exists): a retried turn whose fit
            # changed writes a new gist, because the gist must speak for the row it sits next to.
            text = mirrored_content(await self._with_stored_fit(run_id, answer.question_id, answer))
            if await self._read_stored_gist(run_id, answer.question_id, text):
                continue  # a retried turn already wrote this exact text's gist
            record, _why = await self._write_gist(
                text, run_id=run_id, correlation_id=correlation_id, question_id=answer.question_id,
                origin="own", end=end, reserve=reserve, gpu_lease=gpu_lease,
            )
            if record is None:
                continue
            if await self._store_gist(run_id, answer.question_id, text, record):
                done += 1
                logger.info(
                    "curiosity_self_gist_stored run=%s question_id=%s from=own chars=%s check=%s "
                    "model_label=%s hop_corr=%s",
                    run_id, answer.question_id, len(record["gist"]), record["check"],
                    record["model_label"] or "-", record["hop_corr"],
                )
        if source_tag == SELF_INQUIRY_TAG:
            done += await self._gist_catch_up(
                run_id, correlation_id, skip=own_qids, end=end, reserve=reserve, gpu_lease=gpu_lease
            )
        return done

    async def _gist_catch_up(
        self,
        run_id: str,
        correlation_id: str,
        *,
        skip: set[str],
        end: float,
        reserve: float,
        gpu_lease: GpuLeaseRefV1 | None,
    ) -> int:
        """At most one gist for another pinned question whose current answer has no current gist,
        the oldest answer first. A retired gist is Orion's choice and is not caught up."""
        states = await self._read_lived_gist_states()
        if not states:
            return 0
        skip = skip | set(await self._stepped_back())
        due = [
            (qid, st) for qid, st in states.items()
            if qid not in skip and st.get("answer") and st.get("state") not in (GIST_STATE_CURRENT, GIST_STATE_RETIRED)
        ]
        if not due:
            return 0
        # Least recently tried first, then the oldest answer: a question whose gist keeps being
        # refused cannot starve the others.
        tried = await self._catch_up_attempts()

        def _order(item):
            created = item[1]["answer"].get("created_at")
            return (tried.get(item[0], 0.0), created is None, created or 0)

        due.sort(key=_order)
        qid, st = due[0]
        answer = st["answer"]
        entry_id = lived_gist_entry_id(run_id, qid, per_question=True)
        if await self._self_concept_entry_exists(entry_id):
            return 0  # a retried turn already caught this one up
        await self._record_catch_up_attempt(qid)
        record, _why = await self._write_gist(
            str(answer.get("content") or "").strip(), run_id=run_id, correlation_id=correlation_id,
            question_id=qid, origin="catch_up", end=end, reserve=reserve, gpu_lease=gpu_lease,
        )
        if record is None:
            return 0
        return int(await self._publish_gist_record(
            record, run_id=run_id, correlation_id=correlation_id, question_id=qid,
            answer_entry_id=str(answer.get("entry_id") or ""), entry_id=entry_id,
        ))

    async def _publish_gist_record(
        self, record: dict, *, run_id: str, correlation_id: str, question_id: str,
        answer_entry_id: str, entry_id: str,
    ) -> bool:
        version = await self._next_self_concept_version(lived_gist_concept_id(question_id))
        row = build_lived_gist_history_write(
            question_id=question_id, gist=record["gist"], answer_entry_id=answer_entry_id,
            entry_id=entry_id, version=version, model_label=record.get("model_label") or "",
            origin=record.get("origin") or "own", check=str(record.get("check") or ""),
        )
        if row is None or not await self._publish_gist_row(
            row, run_id=run_id, correlation_id=correlation_id, question_id=question_id
        ):
            return False
        logger.info(
            "curiosity_self_gist_stored run=%s question_id=%s from=%s chars=%s check=%s "
            "model_label=%s hop_corr=%s entry=%s answer=%s",
            run_id, question_id, record.get("origin"), len(row.content), record.get("check"),
            record.get("model_label") or "-", record.get("hop_corr") or "-", row.entry_id, answer_entry_id,
        )
        return True

    async def _apply_gist_retires(
        self,
        run_id: str,
        correlation_id: str,
        *,
        end: float,
        reserve: float,
        gpu_lease: GpuLeaseRefV1 | None,
    ) -> int:
        """Every `:LivedGistRetire` this run wrote. A valid replacement that passes the shape and
        check hops becomes a new gist paired to the current answer; otherwise a retire row hides
        the gist. A retire naming a gist that is no longer current is ignored and logged."""
        if self._reader is None:
            return 0
        retires: list[LivedGistRetire] = await asyncio.to_thread(read_lived_gist_retires, self._reader, run_id)
        if not retires:
            return 0
        states = await self._read_lived_gist_states()
        if states is None:
            # A store outage is not Orion's mistake: nothing is dropped as stale; a retried turn retries.
            logger.info("curiosity_self_gist_retire_deferred run=%s reason=store_unavailable n=%s", run_id, len(retires))
            return 0
        done = 0
        for retire in retires:
            st = states.get(retire.question_id) or {}
            row = st.get("gist_row") or {}
            if st.get("state") != GIST_STATE_CURRENT or str(row.get("entry_id") or "") != retire.gist_entry_id:
                logger.info(
                    "curiosity_self_gist_retire_stale run=%s question_id=%s gist_entry=%s state=%s",
                    run_id, retire.question_id, retire.gist_entry_id, st.get("state") or "unknown",
                )
                continue
            answer = st.get("answer") or {}
            answer_entry_id = str(answer.get("entry_id") or "")
            entry_id = lived_gist_entry_id(run_id, retire.question_id, per_question=True) + ":retire"
            if await self._self_concept_entry_exists(entry_id):
                continue
            replacement = _unless_placeholder(retire.replacement)
            record = None
            outcome = "none"
            if replacement and not self.self_gist_enabled:
                outcome = "disabled"
            elif replacement:
                answer_text = str(answer.get("content") or "").strip()
                draft = accept_gist_text(replacement, answer_text)
                if draft:
                    record, why = await self._write_gist(
                        answer_text, run_id=run_id, correlation_id=correlation_id,
                        question_id=retire.question_id, origin="retire", end=end, reserve=reserve,
                        gpu_lease=gpu_lease, draft=draft,
                    )
                    outcome = why or "accepted"
                    if why in ("no_time", "failed"):
                        # Orion's replacement is not lost: nothing is published, a retried turn checks it again.
                        logger.info(
                            "curiosity_self_gist_retire_deferred run=%s question_id=%s reason=%s",
                            run_id, retire.question_id, why,
                        )
                        continue
                else:
                    outcome = "refused"
                    logger.info(
                        "curiosity_self_gist_refused run=%s question_id=%s reply_chars=%s reason=shape from=retire",
                        run_id, retire.question_id, len(replacement),
                    )
            if record is not None:
                if await self._publish_gist_record(
                    record, run_id=run_id, correlation_id=correlation_id, question_id=retire.question_id,
                    answer_entry_id=answer_entry_id, entry_id=entry_id,
                ):
                    done += 1
                continue
            version = await self._next_self_concept_version(lived_gist_concept_id(retire.question_id))
            retire_row = build_lived_gist_retire_write(
                question_id=retire.question_id, reason=_unless_placeholder(retire.reason),
                retired_gist_entry_id=retire.gist_entry_id, answer_entry_id=answer_entry_id,
                entry_id=entry_id, version=version,
            )
            if retire_row is not None and await self._publish_gist_row(
                retire_row, run_id=run_id, correlation_id=correlation_id, question_id=retire.question_id
            ):
                done += 1
                logger.info(
                    "curiosity_self_gist_retired run=%s question_id=%s gist_entry=%s replacement=%s",
                    run_id, retire.question_id, retire.gist_entry_id, outcome,
                )
        return done

    async def _catch_up_attempts(self) -> dict[str, float]:
        """question_id -> epoch of its last catch-up attempt (Redis hash; in-process without Redis)."""
        redis = getattr(self._bus, "redis", None)
        if redis is None or not hasattr(redis, "hgetall"):
            return dict(self._gist_catch_up_tried)
        try:
            raw = await redis.hgetall(_SELF_GIST_CATCH_UP_KEY) or {}
        except Exception:  # noqa: BLE001
            return dict(self._gist_catch_up_tried)
        out: dict[str, float] = {}
        for k, v in raw.items():
            k = k.decode() if isinstance(k, bytes) else str(k)
            try:
                out[k] = float(v.decode() if isinstance(v, bytes) else v)
            except (TypeError, ValueError):
                continue
        return out

    async def _record_catch_up_attempt(self, question_id: str) -> None:
        now = time.time()
        self._gist_catch_up_tried[question_id] = now
        redis = getattr(self._bus, "redis", None)
        if redis is None:
            return
        try:
            await redis.hset(_SELF_GIST_CATCH_UP_KEY, question_id, str(now))
        except Exception:  # noqa: BLE001
            logger.info("curiosity_self_gist_catch_up_stamp_failed question_id=%s", question_id)

    async def _store_gist(self, run_id: str, question_id: str, source_text: str, record: dict) -> bool:
        return await self._store_fit(run_id, self._gist_field(question_id), source_text, json.dumps(record))

    async def _read_stored_gist(self, run_id: str, question_id: str, source_text: str) -> Optional[dict]:
        """The run's stored gist record, only when it was written for exactly ``source_text``."""
        raw = await self._read_stored_fit(run_id, self._gist_field(question_id), source_text)
        if not raw:
            return None
        try:
            record = json.loads(raw)
        except (TypeError, ValueError):
            return None
        return record if isinstance(record, dict) and record.get("gist") else None

    async def _mirror_lived_gist(
        self, answer: LivedAnswer, *, answer_entry_id: str, run_id: str, correlation_id: str, per_question: bool,
    ) -> bool:
        """Right after the answer row: the run's own stored gist, paired to that row. No stored
        gist, no gist row; the answer row is unchanged either way. ``answer`` carries its fit, so
        its mirrored content is the text the gist was written and stored for."""
        if not self.self_gist_enabled:
            return False
        record = await self._read_stored_gist(run_id, answer.question_id, mirrored_content(answer))
        if record is None:
            return False
        version = await self._next_self_concept_version(lived_gist_concept_id(answer.question_id))
        row = build_lived_gist_history_write(
            question_id=answer.question_id, gist=str(record.get("gist") or ""),
            answer_entry_id=answer_entry_id,
            entry_id=lived_gist_entry_id(run_id, answer.question_id, per_question=per_question),
            version=version, model_label=str(record.get("model_label") or ""), origin="own",
            check=str(record.get("check") or ""),
        )
        if row is None or not await self._publish_gist_row(
            row, run_id=run_id, correlation_id=correlation_id, question_id=answer.question_id
        ):
            return False
        logger.info(
            "curiosity_self_gist_mirrored run=%s question_id=%s entry=%s answer=%s chars=%s check=%s corr=%s",
            run_id, answer.question_id, row.entry_id, answer_entry_id, len(row.content),
            record.get("check") or "-", correlation_id,
        )
        return True

    async def backfill_lived_gist(self, question_id: str, *, day: str, dry_run: bool) -> dict[str, Any]:
        """One question of the one-time gist backfill (spec section 2c; Juniper, #4301). Runs the
        live path's own hops and checks on the question's newest answer row, inside Hub's event
        loop (a standalone process cannot reach the harness worker). ``dry_run`` reads only: it
        generates nothing and writes nothing. Never raises."""
        out: dict[str, Any] = {"question_id": question_id, "dry_run": bool(dry_run)}
        if not self.self_gist_enabled:
            return {**out, "outcome": "gist_disabled"}
        if question_id not in rendered_lived_question_ids():
            return {**out, "outcome": "not_pinned"}
        states = await self._read_lived_gist_states()
        if states is None:
            return {**out, "outcome": "store_unavailable"}
        st = states.get(question_id) or {}
        answer = st.get("answer")
        out["state_before"] = st.get("state")
        if not answer:
            return {**out, "outcome": "no_answer"}
        answer_entry_id = str(answer.get("entry_id") or "")
        out["answer_entry_id"] = answer_entry_id
        if st.get("state") == GIST_STATE_CURRENT:
            return {**out, "outcome": "skipped_current"}
        if st.get("state") == GIST_STATE_RETIRED:
            return {**out, "outcome": "skipped_retired"}
        entry_id = backfill_gist_entry_id(day, question_id)
        out["entry_id"] = entry_id
        if await self._self_concept_entry_exists(entry_id):
            return {**out, "outcome": "skipped_exists"}
        if dry_run:
            return {**out, "outcome": "would_write"}
        if self._run_lock.locked():
            return {**out, "outcome": "busy"}  # never overlap a live curiosity turn; try again later
        run_key = f"backfill-{day}"
        async with self._run_lock:
            return await self._backfill_write(out, question_id, answer, run_key=run_key, entry_id=entry_id)

    async def _backfill_write(
        self, out: dict, question_id: str, answer: dict, *, run_key: str, entry_id: str,
    ) -> dict[str, Any]:
        answer_entry_id = out["answer_entry_id"]
        # No GPU hold: the hops run on the curiosity loop's own lane, in their own session so they
        # never read or write the live runs' session history.
        record, why = await self._write_gist(
            str(answer.get("content") or "").strip(), run_id=run_key,
            correlation_id=str(uuid5(NAMESPACE_URL, f"{SELF_GIST_TAG}:{run_key}:{question_id}")),
            question_id=question_id, origin="backfill", end=time.monotonic() + SELF_FIT_TOTAL_SEC,
            reserve=0.0, gpu_lease=None, session_id=f"{SELF_GIST_TAG}:{run_key}",
        )
        if record is None:
            return {**out, "outcome": why or "refused"}
        if not await self._publish_gist_record(
            record, run_id=run_key, correlation_id=run_key, question_id=question_id,
            answer_entry_id=answer_entry_id, entry_id=entry_id,
        ):
            return {**out, "outcome": "publish_failed"}
        return {
            **out, "outcome": "stored", "check": record["check"], "chars": len(record["gist"]),
            "model_label": record.get("model_label") or "",
        }

    async def gist_check_eval(
        self, *, answer: str = "", gist: str = "", question_id: str = "",
    ) -> dict[str, Any]:
        """The check-hop eval (spec check 13), on the live prompts, lane and parser. Two modes:

        - ``answer`` + ``gist``: one check hop on a fixed pair (the planted pairs).
        - ``question_id``: Orion's own current answer to that pinned question. The gist hop writes
          a short version, then the check hop reads it. This is how often the checker disagrees
          with the writer on Orion's real answers.

        Every hop gets a new session, so no call sees another's history. Publishes no gist or
        history row (the turns' normal traces are written as for any turn) and runs with the gist
        flag off too, so it can run before any gist exists. Holds the curiosity run lock: a
        scheduled tick during an eval is skipped. Returns outcomes and counts, never text."""
        if self._run_lock.locked():
            return {"outcome": "busy"}  # never overlap a live curiosity turn
        out: dict[str, Any] = {}
        if question_id:
            if question_id not in rendered_lived_question_ids():
                return {"outcome": "not_pinned", "question_id": question_id}
            states = await self._read_lived_gist_states()
            row = ((states or {}).get(question_id) or {}).get("answer") if states is not None else None
            if states is None:
                return {"outcome": "store_unavailable", "question_id": question_id}
            answer = str((row or {}).get("content") or "").strip()
            if not answer:
                return {"outcome": "no_answer", "question_id": question_id}
            out["question_id"] = question_id
        async with self._run_lock:
            # Independent re-grade: call_id is in corr, resume_key, and session_id so a second
            # eval of the same pair does not collide on orion_turn_step PK or continue a prior
            # transcript. Within one POST, harness retries still share the same call_id.
            stamp = hashlib.sha1(f"{question_id}\n{answer}\n{gist}".encode("utf-8")).hexdigest()[:12]
            call_id = uuid4().hex[:12]
            corr = str(uuid5(NAMESPACE_URL, f"{SELF_GIST_CHECK_TAG}:eval:{stamp}:{call_id}"))
            gist_corr = ""

            def _empty_fail(hop: str, hop_corr: str, dbg: dict | None) -> dict[str, Any]:
                """Tell 'hop raised inside _generate' apart from 'reply came back empty'."""
                err = str((dbg or {}).get("error") or "")
                detail = str((dbg or {}).get("detail") or "")[:160]
                kind = "hop_error" if err else "empty_reply"
                logger.warning(
                    "curiosity_gist_check_eval_failed hop=%s corr=%s fail_kind=%s err=%s:%s",
                    hop, hop_corr, kind, err or "-", detail or "-",
                )
                return {**out, "outcome": "failed", "reply_chars": 0, "fail_kind": kind, "error": err or None}

            if question_id:
                gist_corr = str(uuid5(NAMESPACE_URL, f"{SELF_GIST_TAG}:eval:{stamp}:{call_id}"))
                out["gist_corr"] = gist_corr
                out["check_corr"] = corr
                try:
                    raw_gist, gist_dbg = await self._hop_generate(
                        build_answer_gist_prompt(answer), gist_corr, tag=SELF_GIST_TAG,
                        resume_key=f"eval:{SELF_GIST_TAG}:{stamp}:{call_id}",
                        timeout=SELF_FIT_TIMEOUT_SEC,
                        reserve=0.0, gpu_lease=None,
                        session_id=f"{SELF_GIST_TAG}:eval:{stamp}:{call_id}",
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "curiosity_gist_check_eval_failed hop=gist corr=%s fail_kind=raised err=%s:%s",
                        gist_corr, type(exc).__name__, str(exc)[:160],
                    )
                    return {**out, "outcome": "failed", "fail_kind": "raised", "error": type(exc).__name__}
                if not raw_gist:
                    return _empty_fail("gist", gist_corr, gist_dbg)
                gist = accept_gist_text(raw_gist, answer)
                out["gist_chars"] = len(gist)
                if not gist:
                    return {**out, "outcome": "gist_refused", "reply_chars": len(raw_gist)}
            else:
                out["check_corr"] = corr
            try:
                raw, debug = await self._hop_generate(
                    build_gist_check_prompt(answer, gist), corr, tag=SELF_GIST_CHECK_TAG,
                    resume_key=f"eval:{SELF_GIST_CHECK_TAG}:{stamp}:{call_id}",
                    timeout=SELF_FIT_TIMEOUT_SEC,
                    reserve=0.0, gpu_lease=None,
                    session_id=f"{SELF_GIST_CHECK_TAG}:eval:{stamp}:{call_id}",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "curiosity_gist_check_eval_failed hop=check corr=%s fail_kind=raised err=%s:%s",
                    corr, type(exc).__name__, str(exc)[:160],
                )
                return {**out, "outcome": "failed", "fail_kind": "raised", "error": type(exc).__name__}
        if not raw:
            return _empty_fail("check", corr, debug)
        verdict, _rest = parse_gist_check(raw)
        outcome, _gist = resolve_gist_check(raw, answer=answer, gist=gist)
        return {
            **out, "outcome": outcome, "verdict": verdict or "unparsed", "reply_chars": len(raw),
            "model_label": str((debug or {}).get("fcc_model_label") or ""),
        }

    async def _self_concept_content(self, entry_id: str) -> Optional[str]:
        """The stored text of one row, or None when it is missing or unreadable."""
        pool = self._pool_provider()
        if pool is None:
            return None
        try:
            async with pool.acquire() as conn:
                value = await conn.fetchval(SELF_CONCEPT_CONTENT_SQL, entry_id)
            return None if value is None else str(value)
        except Exception as exc:  # noqa: BLE001
            logger.info("curiosity_self_concept_content_lookup_failed entry=%s err=%s", entry_id, exc)
            return None

    async def _measure_definition_retest(
        self,
        *,
        rendered_run_id: Optional[str],
        content: str,
        concept_id: str = SELF_CONCEPT_ID,
    ):
        """The edge Hub stores. The model's revises field is not read here."""
        rendered = str(rendered_run_id or "").strip()
        entry_id = ""
        exists = False
        if rendered:
            candidates = (
                (f"self-body:{rendered}", f"self-definition:{rendered}")
                if concept_id == SELF_BODY_CONCEPT_ID
                else (f"self-definition:{rendered}",)
            )
            entry_id = candidates[0]
            for candidate in candidates:
                if await self._self_concept_entry_exists(candidate):
                    entry_id = candidate
                    exists = True
                    break
        prior = await self._self_concept_content(entry_id) if exists else None
        if exists and prior is None:
            # The row is there and the text is not. definition_retest keeps the
            # link and says unreadable, instead of collapsing to no_prior (#5415).
            logger.info(
                "curiosity_self_definition_prior_unreadable rendered=%s entry=%s",
                rendered, entry_id,
            )
        elif rendered and not exists:
            logger.info(
                "curiosity_self_definition_prior_unmirrored rendered=%s entry=%s",
                rendered, entry_id,
            )
        return definition_retest(
            content=content,
            rendered_run_id=rendered or None,
            prior_exists=exists,
            prior_content=prior,
            prior_entry_id_override=entry_id if exists else None,
        )

    async def _self_concept_entry_exists(self, entry_id: str) -> bool:
        """True when this row is already mirrored. False on any read failure:
        the write is keyed on entry_id (primary key), so a repeat is refused
        downstream anyway -- this only keeps the version number honest."""
        pool = self._pool_provider()
        if pool is None:
            return False
        try:
            async with pool.acquire() as conn:
                return bool(await conn.fetchval(SELF_CONCEPT_ENTRY_EXISTS_SQL, entry_id))
        except Exception as exc:  # noqa: BLE001
            logger.info("curiosity_self_concept_entry_lookup_failed entry=%s err=%s", entry_id, exc)
            return False

    async def _mirror_investigation_lived_answers(self, run_id: str, correlation_id: str) -> int:
        """Mirror every `:LivedAnswer` an investigation run revised. Returns
        how many were published. Never raises into the completion path."""
        if self._reader is None:
            return 0
        try:
            answers = await asyncio.to_thread(read_lived_answers_for_run, self._reader, run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_investigation_lived_read_failed run=%s err=%s", run_id, exc)
            return 0
        mirrored = 0
        for answer in answers:
            # A redelivered completion event must not republish at version+1.
            if await self._self_concept_entry_exists(
                f"self-lived:{answer.run_id}:{answer.question_id}"
            ):
                # Its checks may still be unstored (a stop between the two writes). Repeating this changes nothing.
                await store_answer_checks(self._pool_provider(), self._reader, run_id=run_id,
                                          question_id=answer.question_id, written_at_ms=answer.written_at)
                continue
            if await self._mirror_lived_answer(
                answer, run_id=run_id, correlation_id=correlation_id, per_question=True
            ):
                mirrored += 1
        if answers:
            logger.info(
                "curiosity_investigation_lived_answers run=%s written=%s mirrored=%s",
                run_id, len(answers), mirrored,
            )
        return mirrored

    async def _mirror_self_inquiry_write(
        self,
        *,
        run_id: str,
        correlation_id: str,
        family: str,
        definition: Optional[SelfDefinition] = None,
        lived_answer: Optional[LivedAnswer] = None,
        rendered_prior_run_id: Optional[str] = None,
        self_question_id: Optional[str] = None,
    ) -> bool:
        if family == "lived":
            return await self._mirror_lived_answer(
                lived_answer, run_id=run_id, correlation_id=correlation_id
            )
        return await self._mirror_self_definition(
            definition,
            run_id=run_id,
            correlation_id=correlation_id,
            rendered_prior_run_id=rendered_prior_run_id,
            self_question_id=self_question_id,
        )

    # --- the self-sense eval line -------------------------------------------
    #
    # orion/evals/self_sense_runner.py / orion/schemas/self_sense.py. The
    # daily identity check -- previously only run by hand
    # (`make eval-self-sense`) and dark for 9+ days, which Orion itself
    # flagged in a 2026-09-18 self-description. No graph write, no new grants:
    # this reads `self_concept_history` (already granted) and publishes
    # `self_sense_eval_log` rows over the same channel the host script uses,
    # via the SAME row-assembly module so the two producers cannot drift.
    #
    # NOT gated on recent human chat activity. Investigated: Hub has no
    # turn-serialization lock and no existing "a human chat turn is in
    # flight" signal to read (see `services/orion-hub/README.md` for where
    # this is discussed). Building a new detector for that would be exactly
    # the keyword-cathedral / speculative-signal move AGENTS.md 0A bans for a
    # cap=1/day line -- gated on the shared waking window
    # (`window_start_hour`/`window_end_hour`, the same one self-inquiry uses)
    # instead. A run landing mid-chat costs one extra concurrent turn on
    # Hub's own harness worker, not a correctness issue.

    async def tick_self_sense_eval(
        self, *, force: bool = False, now: Optional[datetime] = None
    ) -> Optional[str]:
        """One self-sense eval decision. Returns the block reason, or None if
        it ran.

        `force` skips this line's cooldown, cap and window -- nothing else --
        the same contract `tick(force=True)` and `tick_self_inquiry(force=True)`
        already have for their own lines.
        """
        now = now or datetime.now(timezone.utc)
        self._roll_daily_counter(now)
        if self._run_lock.locked():
            logger.info("curiosity_self_sense_eval_blocked reason=already_running")
            return "already_running"

        since_last, done_today = await self._read_persisted_state(now, LINE_SELF_SENSE_EVAL)
        gate = SchedulingGateInputs(
            enabled=self.self_sense_eval_enabled,
            seconds_since_last=since_last,
            min_cooldown_sec=self.effective_self_sense_eval_cooldown_sec,
            rest_drive_cooldown_sec=self._rest_drive_cooldown(self.effective_self_sense_eval_cooldown_sec, now),
            done_today=done_today,
            daily_cap=self.self_sense_eval_daily_cap,
            local_hour=(
                now.astimezone(self._tz).hour
                if (self.window_configured and self._tz_loaded)
                else None
            ),
            window_start_hour=self.window_start_hour,
            window_end_hour=self.window_end_hour,
        )
        reason = scheduling_block_reason(gate, ignore=FORCE_OVERRIDABLE_REASONS if force else frozenset())
        skipped = scheduling_block_reason(gate) if reason is None else None
        if skipped is not None:
            logger.warning(
                "curiosity_self_sense_eval_forced overriding=%s since_last=%.0fs "
                "done_today=%s cap=%s -- an operator asked for this run; it "
                "still counts against today",
                skipped,
                since_last if since_last is not None else -1.0,
                done_today,
                self.self_sense_eval_daily_cap,
            )
        if reason is not None:
            logger.info("curiosity_self_sense_eval_blocked reason=%s", reason)
            return reason

        if self._run_lock.locked():
            logger.info("curiosity_self_sense_eval_blocked reason=already_running")
            return "already_running"
        async with self._run_lock:
            return await self._run_self_sense_eval(now=now, done_today=done_today)

    async def _run_self_sense_eval(self, *, now: datetime, done_today: int) -> Optional[str]:
        """The fixed questions, in-process. Held under `_run_lock` by the
        caller. A per-question failure never aborts the run -- it still
        produces a `"none"`-source row per `build_row`'s own contract, and the
        rest still run. Only `asyncio.CancelledError` propagates (Hub going
        away mid-turn), same as the other two lines."""
        from orion.evals.self_sense import (
            lived_answers_from_history_rows,
            pinned_lived_concept_ids,
            self_definition_version_from_row,
        )
        from orion.evals.self_sense_runner import (
            SELF_DEFINITION_VERSION_ARGS,
            SELF_DEFINITION_VERSION_SQL_POSITIONAL,
            SESSION_ID,
            build_envelope,
            build_row,
            lived_answers_sql_positional,
            new_run_id,
        )
        from orion.schemas.self_sense import CHANNEL_SELF_SENSE_EVAL_WRITE, SELF_SENSE_QUESTIONS

        run_id = new_run_id(now)

        # Counted BEFORE the turns, same rule as the other two lines: a run
        # that errors partway through still consumes its slot, or a reliably
        # failing question would be retried every tick forever.
        self._sense_eval_last_monotonic = time.monotonic()
        self._sense_eval_done_today = done_today + 1
        previous_stamp = await self._read_cooldown_stamp(LINE_SELF_SENSE_EVAL)
        await self._record_investigation(now, run_id, LINE_SELF_SENSE_EVAL)

        pool = self._pool_provider()
        self_definition_version: Optional[int] = None
        lived_answers: list[dict] = []
        if pool is not None:
            try:
                async with pool.acquire() as conn:
                    row = await conn.fetchrow(
                        SELF_DEFINITION_VERSION_SQL_POSITIONAL, *SELF_DEFINITION_VERSION_ARGS
                    )
                    self_definition_version = self_definition_version_from_row(
                        tuple(row) if row else None
                    )
                    concept_ids = pinned_lived_concept_ids()
                    if concept_ids:
                        lived_rows = await conn.fetch(
                            lived_answers_sql_positional(concept_ids), *concept_ids
                        )
                        lived_answers = lived_answers_from_history_rows(
                            [dict(r) for r in lived_rows]
                        )
            except Exception as exc:  # noqa: BLE001
                logger.warning("curiosity_self_sense_eval_context_read_failed err=%s", exc)

        logger.info(
            "curiosity_self_sense_eval_starting run=%s self_definition_version=%s "
            "lived_answers=%s",
            run_id,
            self_definition_version,
            len(lived_answers),
        )

        if self.kickoff_via_cortex:
            try:
                dispatched = await self._dispatch_self_sense_eval_durable_run(
                    run_id=run_id, correlation_id=str(uuid4()),
                    self_definition_version=self_definition_version, lived_answers=lived_answers,
                )
            except asyncio.CancelledError:
                if not self.durable_admission_enabled:
                    await self._refund_investigation(previous_stamp, LINE_SELF_SENSE_EVAL)
                raise
            if dispatched:
                logger.info("curiosity_self_sense_eval_dispatched run=%s", run_id)
                return None
            if self.durable_admission_enabled:
                # Registration may have committed before the receipt was
                # lost -- never bypass admission or refund a potentially
                # queued run (same contract as investigation's own dispatch).
                logger.warning("curiosity_self_sense_eval_admission_unconfirmed run=%s", run_id)
                return None
            logger.warning(
                "curiosity_self_sense_eval_durable_dispatch_fell_back run=%s -- running in-process",
                run_id,
            )

        published = failed = empty = 0
        for question_key, question in SELF_SENSE_QUESTIONS:
            correlation_id = str(uuid4())
            try:
                # SESSION_ID, not self.session_id: this must run under the
                # SAME clean session `make eval-self-sense` uses, or the
                # scheduled and ad hoc runs answer under different chat
                # continuity and stop being comparable rows in the same
                # table. Review finding, 2026-09-19.
                text, debug = await self._generate(
                    question,
                    correlation_id,
                    source=_SELF_SENSE_EVAL_TAG,
                    require_lookup=False,
                    session_id=SESSION_ID,
                )
            except asyncio.CancelledError:
                await self._refund_investigation(previous_stamp, LINE_SELF_SENSE_EVAL)
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "curiosity_self_sense_eval_generate_failed run=%s question=%s err=%s",
                    run_id,
                    question_key,
                    exc,
                )
                text, debug = "", {"error": type(exc).__name__}
            if not text:
                empty += 1
                logger.info(
                    "curiosity_self_sense_eval_no_text run=%s question=%s debug=%s",
                    run_id,
                    question_key,
                    debug,
                )
            row = build_row(
                run_id=run_id,
                question_key=question_key,
                question=question,
                http_text=text,
                trace_text=None,
                correlation_id=correlation_id,
                self_definition_version=self_definition_version,
                lived_answers=lived_answers,
                motor_steps=(debug or {}).get("harness_step_count"),
                self_definition_entry_id=(debug or {}).get("self_definition_entry_id"),
                hydrated_definition_version=(debug or {}).get("self_definition_hydrated_version"),
                self_definition_status=(debug or {}).get("self_definition_status"),
                self_definition_read_error=(debug or {}).get("self_definition_read_error"),
                prompt_felt_lane=(debug or {}).get("prompt_felt_lane"),
            )
            if self._bus is None:
                failed += 1
                continue
            try:
                await self._bus.publish(
                    CHANNEL_SELF_SENSE_EVAL_WRITE,
                    build_envelope(row, source=self._source_ref),
                )
                published += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "curiosity_self_sense_eval_publish_failed run=%s question=%s err=%s",
                    run_id,
                    question_key,
                    exc,
                )
                failed += 1

        logger.info(
            "curiosity_self_sense_eval_done run=%s published=%s failed=%s empty=%s",
            run_id,
            published,
            failed,
            empty,
        )
        return None

    async def _attach_role_teach_progress_hints(
        self, payload: dict[str, Any], run_id: str
    ) -> None:
        """Populate hop-note + PeerBrief hints for Hub role-teach progress.

        Fail-open per source. Does not read FieldState here — Hub turn
        orchestrator reads the official digester score (no Hub EWMA).
        """
        hops: list[tuple[int, str]] = []
        if self._reader is not None:
            try:
                hops = await asyncio.to_thread(read_hop_notes, self._reader, run_id)
                payload["role_teach_hop_notes"] = [note for _, note in hops]
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "curiosity_role_teach_hop_notes_failed run=%s err=%s",
                    run_id,
                    exc,
                )

        try:
            briefs = await self._read_peer_briefs_for_nudge()
            refused = [
                b
                for b in briefs
                if getattr(b, "status", None) == "refused_budget"
                and (not getattr(b, "run_id", None) or str(b.run_id) == str(run_id))
            ]
            if refused:
                payload["role_teach_peer_brief"] = {
                    "status": "refused_budget",
                    "next_hop_n": next_hop_n(hops) if hops else None,
                    # Newest first (REFUSED_OR_FAILED_RECENT_CYPHER orders DESC).
                    "refusal_reason": getattr(refused[0], "refusal_reason", None),
                }
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "curiosity_role_teach_peer_brief_failed run=%s err=%s",
                run_id,
                exc,
            )

    # --- the turn ----------------------------------------------------------

    async def _build_chat_continuity_messages(
        self,
        *,
        session_id: str,
        user_message: str,
        correlation_id: str,
    ) -> list[dict[str, Any]] | None:
        """Rehydrate session history + cross-chat blend for a durable chat turn.

        Fail-open to None when Hub settings or Postgres history are unavailable (e.g. unit tests
        or cold startup) so a durable chat turn still executes rather than crashing before the
        motor runs.
        """
        try:
            from scripts.chat_history_rehydrate import blend_history_with_other_chats, rehydrate_history
            from scripts.cortex_request_builder import build_continuity_messages
            from scripts.settings import settings as hub_settings

            turns = int(getattr(hub_settings, "HUB_CONTEXT_TURNS", 10))
            max_age_hours = float(getattr(hub_settings, "HUB_HISTORY_REHYDRATE_MAX_AGE_HOURS", 48.0))
            history: list[dict[str, Any]] = []
            await rehydrate_history(
                history,
                session_id=session_id,
                # A re-sent turn must not read its own saved reply as an earlier turn.
                exclude_correlation_id=correlation_id,
                max_turns=turns,
                max_age_hours=max_age_hours,
                enabled=bool(getattr(hub_settings, "HUB_HISTORY_REHYDRATE_ENABLED", True)),
                side_exchange_max=int(getattr(hub_settings, "HUB_HISTORY_SIDE_EXCHANGE_MAX", 3) or 0),
                side_exchange_trim_chars=int(
                    getattr(hub_settings, "HUB_HISTORY_SIDE_EXCHANGE_TRIM_CHARS", 300)
                ),
            )
            history.append({"role": "user", "content": user_message})
            turn_history = await blend_history_with_other_chats(
                history,
                session_id=session_id,
                max_turns=turns,
                max_age_hours=max_age_hours,
                enabled=bool(getattr(hub_settings, "HUB_HISTORY_ALL_CHATS_ENABLED", False)),
                correlation_id=correlation_id,
            )
            return build_continuity_messages(
                history=turn_history,
                latest_user_prompt=user_message,
                turns=turns,
                keep_timestamps=True,
            )
        except Exception as exc:  # noqa: BLE001 -- fail-open to cold continuity
            logger.warning(
                "durable_chat_continuity_failed session=%s corr=%s err=%s",
                session_id,
                correlation_id,
                exc,
            )
            return None

    async def _generate(
        self,
        prompt: str,
        correlation_id: str,
        source: str = INVESTIGATION_TAG,
        require_lookup: bool = True,
        parent_run_id: str | None = None,
        fcc_model_label: str | None = None,
        timeout_sec: float | None = None,
        session_id: str | None = None,
        gpu_lease: GpuLeaseRefV1 | None = None,
        urgent: bool = False,
        retrieval_query: str | None = None,
        resume_key: str | None = None,
        curiosity_focus: CuriosityFocusAnchorV1 | None = None,
        workdir: str | None = None,
        persist_as: str | None = None,
        chat_correlation_id: str | None = None,
        chat_mode: str | None = None,
        chat_client_meta: Mapping[str, Any] | None = None,
        chat_attachments: Sequence[Any] | None = None,
        chat_user_id: str | None = None,
        chat_surface_context: Mapping[str, Any] | None = None,
        chat_utterance_origin: str | None = None,
        chat_turn_origin: str | None = None,
        chat_history_source: str | None = None,
        chat_caller_outside_docker: bool | None = None,
        chat_user_message: str | None = None,
        chat_retry_remains: bool | None = None,
        chat_attempt: int | None = None,
        chat_sent_at: str | None = None,
        chat_page: Any = None,
        chat_presence: Mapping[str, Any] | None = None,
        continuity_messages: list[dict[str, Any]] | None = None,
    ) -> Tuple[str, dict]:
        """Real unified-turn generation. Returns ("", debug) on any failure,
        defer, or degraded run -- same "never fabricate, silence over a false
        positive" contract `endogenous_outreach._generate` uses.

        `require_lookup=False` for the COMPOSITION turn, and that is not a
        loosening of the gate -- it is the gate being applied to the turn it was
        written for. `MIN_HARNESS_STEPS` proves an INVESTIGATION went and
        looked; the composition turn is deliberately the opposite (see
        `orion/curiosity/outreach_prompt.py`: no material, no priors, no
        schema, nothing to look up). A pure writing turn produces about three
        stream-json lines, so it would have cleared the bar by a margin of zero
        -- this gate's own comment estimates "a turn that merely answers takes a
        step or two", i.e. BELOW it. Any change to the stream shape would then
        have killed outreach silently, reported as `empty_generation`, which is
        indistinguishable from a real generation failure. A review finding.

        `session_id` defaults to `self.session_id` (the shared investigation/
        self-inquiry session). Pass an explicit one when the caller needs a
        clean session with its own continuity, not this loop's -- the
        self-sense eval line does, so its scheduled runs match the host
        script's `orion/evals/self_sense_runner.SESSION_ID` instead of
        picking up unrelated curiosity-loop history as context. Review
        finding, 2026-09-19.

        `urgent=True` (an urgent run's typed seed was on the turn request)
        makes `execute_unified_turn` proceed past a stance defer/refuse and
        fail -- not defer -- when stance is unavailable; that turn_error's
        reason becomes `debug["error"]` so the run says why it failed.

        `retrieval_query` is what recall searches for: the run's standing
        question, carried durably on the run's brief / turn request. When a run
        does not carry one it is None and recall condenses the prompt itself.
        Never the Mind appraisal: at kickoff that is `build_investigation_subject`
        boilerplate ("Investigation claim: not yet chosen."), and sending it would
        label boilerplate as a caller query in recall telemetry (PR #2423 review).
        Every real standing question -- the self-inquiry question, the urgent
        seed's question, the continuation note -- is already on the brief."""
        if self._bus is None:
            return "", {"error": "no_bus"}
        from orion.hub.turn_orchestrator import execute_unified_turn, run_unified_turn

        started = time.monotonic()
        turn_timeout = self.timeout_sec if timeout_sec is None else timeout_sec
        chat_persist = persist_as == "chat"
        if chat_persist:
            # Durable chat turn (docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md):
            # persists as a real chat turn under chat_correlation_id instead of no_write.
            payload: dict[str, Any] = _chat_turn_payload(
                source=source, mode=chat_mode, fcc_model_label=fcc_model_label, user_id=chat_user_id,
                surface_context=chat_surface_context, attachments=chat_attachments,
                history_source=chat_history_source, turn_origin=chat_turn_origin)
            if chat_presence is not None:
                payload["presence_context"] = dict(chat_presence)
        else:
            payload = _turn_payload(source, fcc_model_label or self._fcc_model_label)
        if curiosity_focus is not None:
            # The focus this run took: the governor anchors it in the system prompt
            # (orion/harness/task_anchor.py::build_focus_anchor).
            payload["curiosity_focus"] = curiosity_focus.model_dump(mode="json")
        if resume_key:
            # Durable-run retry: the governor resumes this run's killed `claude`
            # session instead of starting over (orion/harness/session_resume.py).
            payload["resume_key"] = resume_key
        if is_session_roundup_turn_source(source):
            # A round-up never uses circe gpu3 (issue #4131). Mind's background metacog trigger carries no
            # hold and runs there, so this turn asks Mind not to spawn it. Other turns omit the key.
            payload["background_metacog"] = False
        if gpu_lease is not None:
            # Stage 4: every LLM call of the turn attaches to the run's GPU pool hold.
            payload["gpu_lease"] = gpu_lease.model_dump(mode="json")
        if gpu_lease is not None or chat_persist:
            # The motor gets the turn's limit minus the finalize reserve, and the harness is
            # told when Hub stops waiting: durable-runs ends the attempt at this same limit,
            # so finalize must run -- and the reply land -- before it (run a153451fe423).
            payload["inference_timeout_sec"] = held_turn_fcc_budget_sec(
                turn_timeout, self.held_turn_finalize_reserve_sec
            )
            payload[REPLY_DEADLINE_PAYLOAD_KEY] = started + turn_timeout
            # Issue #4126: the reserve is taken again from what is REALLY left when the motor starts
            # (turn_orchestrator._held_turn_budgets, after the pre-turn appraisal and the thought, which
            # took 60-350 s on round-ups). Without it a motor that ran to its fixed budget left finalize
            # seconds, the turn came back with no final frame, and the whole attempt was thrown away.
            if self.held_turn_finalize_reserve_sec > 0:
                payload["harness_finalize_reserve_sec"] = self.held_turn_finalize_reserve_sec
        appraisal = None
        if not chat_persist and parent_run_id and source in (INVESTIGATION_TAG, SELF_INQUIRY_TAG):
            appraisal = self._mind_appraisal_by_run_id.get(parent_run_id)
            # Hop notes + refused_budget PeerBrief for role-teach progress.
            # Queue score is read inside turn_orchestrator from FieldState
            # (official digester meter — no Hub EWMA). Each hint fails open.
            await self._attach_role_teach_progress_hints(payload, parent_run_id)
        turn_retrieval_query = cap_retrieval_query(retrieval_query)
        turn_kwargs: dict[str, Any] = {
            # A consult turn (consult.orion_turn), day letter (orion_day.letter), session round-up,
            # or durable chat turn is not a curiosity run: no reading tool framed as one, and no
            # read later told "a curiosity run of yours queued".
            # A durable chat turn is bound as live chat is, so its reading and introspect tools work.
            "reading_context": "unified_chat" if chat_persist else (
                "curiosity" if parent_run_id and not is_non_curiosity_turn_source(source) else None),
            "reading_parent_run_id": None if is_non_curiosity_turn_source(source) else parent_run_id,
            "bus": self._bus,
            "correlation_id": correlation_id,
            "session_id": session_id or self.session_id,
            "user_message": prompt,
            "mind_appraisal_text": appraisal,
            "retrieval_query": turn_retrieval_query,
            # no_write (every turn but a durable chat turn): the journal entry below is the
            # sole persistence path, so this does not also land as an untagged chat row.
            # `fcc_model_label` is branch 1 of
            # `turn_orchestrator._resolve_fcc_model_label` -- an
            # explicit label wins outright, so this steers the LANE
            # without touching `mode`. That matters: `mode_tag` is not
            # cosmetic, it tags the chat_history_log row and rides into
            # HarnessRunRequestV1.mode, and this loop's turns are
            # Orion-mode turns that happen to run elsewhere, not Hub
            # Agent-mode turns. Omitted entirely when unresolved, so
            # `.get()` sees no key rather than an empty string.
            "payload": payload,
            "continuity_messages": continuity_messages if chat_persist else None,
            "harness_rpc_bus": self._harness_rpc_bus or self._bus,
            # THE RELAY IS PASSED, THE QUEUE IS NOT, and that pairing is
            # the whole point. `turn_orchestrator` builds its
            # `liveness_check` from the RELAY alone; the queue is only
            # for fanning steps out to a watching browser, which an
            # unattended loop has none of. `_dispatch_step` records
            # `_last_seen[cid]` BEFORE any queue fan-out, so liveness
            # works with no queue registered.
            #
            # Passing None here -- copied from endogenous_outreach, which
            # still does -- made `liveness_check` None, and
            # `_liveness_alive` returns False for that. So Hub's
            # DELIBERATELY SOFT governor RPC ceiling
            # (HUB_HARNESS_GOVERNOR_RPC_TIMEOUT_SEC, extendable to a hard
            # HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC while the turn is
            # visibly stepping) was effectively HARD for every curiosity
            # run. The one mechanism built to stop a long, genuinely
            # working turn being killed was unreachable by construction.
            "harness_step_relay": (
                self._step_relay_provider() if self._step_relay_provider else None
            ),
            "harness_step_queue": None,
            "urgent": urgent,
        }
        if workdir:
            # Project-step carry: the governor uses this as the FCC cwd. None keeps the env workspace.
            turn_kwargs["workspace"] = workdir
        if chat_persist:
            turn_kwargs["client_meta"] = dict(chat_client_meta) if chat_client_meta else None
            turn_kwargs["turn_origin"] = chat_turn_origin
            turn_kwargs["caller_outside_docker"] = bool(chat_caller_outside_docker)
            turn_kwargs["persist_correlation_id"] = chat_correlation_id
            turn_kwargs["chat_retry_remains"] = bool(chat_retry_remains)
            turn_kwargs["persist_attempt"] = chat_attempt
            turn_kwargs["user_sent_at"] = chat_sent_at
            if chat_user_message is not None:
                turn_kwargs["stored_user_message"] = chat_user_message
        if chat_page is not None:
            # The page's own entry point: the same turn, and its steps, draft and reply go to her page as they come.
            # It reads as "unified_chat" itself and owns the step queue; the rest is unset on a chat turn.
            for key in ("reading_context", "reading_parent_run_id", "mind_appraisal_text", "retrieval_query",
                        "harness_step_queue", "urgent"):
                turn_kwargs.pop(key)
            turn = run_unified_turn(
                chat_page, utterance_origin="juniper" if chat_utterance_origin == "juniper" else None, **turn_kwargs)
        else:
            turn = execute_unified_turn(
                # Spelled out here, not in turn_kwargs: tests/test_mind_tier_by_caller.py reads it.
                utterance_origin=chat_utterance_origin if chat_persist else "orion",
                **turn_kwargs,
            )
        try:
            frames = await asyncio.wait_for(turn, timeout=turn_timeout)
        except (TimeoutError, asyncio.TimeoutError):
            # `elapsed_sec` here too, though this path cannot journal today:
            # it returns no text, so `_investigate` bails at `empty_generation`
            # first. That is the load-bearing half of the footprint's
            # invariant and it is NOT enforced by anything -- a later change
            # that salvages a partial draft here (exactly what `fcc_motor`
            # already does with `accumulated`) would make `debug.get(
            # "elapsed_sec")` return None for precisely the runs the number
            # exists for, and the footprint would drop it with no error and no
            # failing test. Cheaper to be right now than to notice then.
            return "", {
                "error": "timeout",
                "timeout_sec": turn_timeout,
                "elapsed_sec": round(time.monotonic() - started, 3),
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_generate_failed corr=%s err=%s", correlation_id, exc)
            return "", {"error": type(exc).__name__, "detail": str(exc)[:240]}

        elapsed = round(time.monotonic() - started, 3)
        final = next(
            (f for f in frames if isinstance(f, dict) and f.get("type") == "final"), None
        )
        if final is None:
            # turn_deferred / turn_error / turn_degraded. Thought declining an
            # unsolicited turn is a legitimate outcome, not an error to alarm on.
            other = frames[-1] if frames else {}
            frame_type = other.get("type") if isinstance(other, dict) else None
            error = "no_final_frame"
            if urgent and frame_type == "turn_error" and other.get("error"):
                error = str(other["error"])
            salvaged = salvage_urgent_draft(other) if urgent and frame_type == "turn_error" else ""
            if salvaged and not looks_like_error_text(salvaged):
                # An urgent run must end in Orion's own words, not a bare failure: the
                # motor's draft, unfinalized, flagged so the report says what it is.
                logger.warning(
                    "curiosity_urgent_draft_salvaged corr=%s error=%s chars=%s",
                    correlation_id, error, len(salvaged),
                )
                return salvaged, {
                    "draft_salvaged": True,
                    "salvaged_from_error": error[:300],
                    "harness_step_count": other.get("partial"),
                    "elapsed_sec": elapsed,
                }
            if chat_persist and isinstance(other, dict):
                error = str(other.get("error") or other.get("reason") or error)[:1000]
            refused = refused_error(other)
            if refused is not None:
                # Orion's no. durable-runs ends the run on this prefix instead of asking again.
                error = refused[:1000]
            out = {"error": error, "frame_type": frame_type, "elapsed_sec": elapsed}
            if chat_persist and isinstance(other, dict):
                # durable-runs decides by these two whether this spends an attempt (chat_turn_path.refused_for_no_gpu).
                out["model_answered"] = bool(other.get("model_answered"))
            draft = salvage_urgent_draft(other) if frame_type == "turn_error" else ""
            if draft and not looks_like_error_text(draft):
                # Never the turn's answer (text stays ""): the unfinished draft rides on the failure so a
                # durable run that carries cut-short work (session_roundup.orion_turn) hands it to its retry.
                out["partial_draft"] = draft[:8000]
            return "", out
        if final.get("context_overflow"):
            return "", {"error": "context_overflow", "elapsed_sec": elapsed}
        text = str(final.get("llm_response") or "").strip()
        if looks_like_error_text(text):
            logger.warning("curiosity_error_shaped_text corr=%s", correlation_id)
            return "", {"error": "error_shaped_text", "elapsed_sec": elapsed}

        # Did it actually look? See MIN_HARNESS_STEPS.
        steps = final.get("harness_step_count")
        grounding = final.get("harness_grounding_status")
        fcc_elapsed = final.get("harness_fcc_elapsed_sec")
        try:
            step_count = int(steps) if steps is not None else 0
        except (TypeError, ValueError):
            step_count = 0
        if require_lookup and step_count < MIN_HARNESS_STEPS:
            logger.warning(
                "curiosity_no_lookup corr=%s steps=%s grounding=%s chars=%s -- "
                "refusing to journal a turn that did not look anything up",
                correlation_id,
                step_count,
                grounding,
                len(text),
            )
            return "", {
                "error": "no_lookup",
                "harness_step_count": step_count,
                "harness_grounding_status": grounding,
                "elapsed_sec": elapsed,
            }
        debug = {
            "elapsed_sec": elapsed,
            "fcc_elapsed_sec": fcc_elapsed,
            "harness_step_count": step_count,
            "harness_grounding_status": grounding,
            "fcc_model_label": final.get("fcc_model_label"),
        }
        # The same stamp the run artifact stores. Present only when this turn
        # hydrated a definition, so the eval row can copy it without a later read.
        if final.get("self_definition_entry_id"):
            debug["self_definition_entry_id"] = final.get("self_definition_entry_id")
        if final.get("self_definition_hydrated_version") is not None:
            debug["self_definition_hydrated_version"] = final.get("self_definition_hydrated_version")
        # Present only when the read of it was degraded, so a grader can leave the turn out (issue #5600).
        for key in ("self_definition_status", "self_definition_read_error"):
            if final.get(key):
                debug[key] = final.get(key)
        # Self-sense turns only. An empty list means the prompt was read and named nothing.
        if final.get("prompt_felt_lane") is not None:
            debug["prompt_felt_lane"] = final.get("prompt_felt_lane")
        return text, debug

    # --- the second turn ---------------------------------------------------

    @staticmethod
    def _record_outreach_skip(
        outreach: Any,
        reason: str,
        *,
        correlation_id: str,
        run_id: str,
        line: str,
        **extra_keys: Any,
    ) -> None:
        """Write a decision row for a reach-out that never reached `offer_message`.

        Every Door-A decision gets a row (2026-09-22). Until then the pre-check
        block, `disabled` and `no_outreach_loop` only logged, and a log line
        is wiped on the next container restart -- the six `reach_out=true`
        runs of 2026-09-19..21 have no trace anywhere except their own graph
        node. Goes through the loop's own `_record` writer when there is a
        loop (`record_blocked`), and straight to the decision-log module when
        there is none to go through (`disabled` with no provider, or
        `no_outreach_loop` by definition). Best-effort: never raises into the
        investigation, matching `_record`'s own contract.
        """
        extra = {**{k: v for k, v in extra_keys.items() if v is not None}, "run_id": run_id, "line": line}
        try:
            recorder = getattr(outreach, "record_blocked", None) if outreach is not None else None
            if callable(recorder):
                recorder(
                    reason,
                    correlation_id=correlation_id,
                    source=OUTREACH_TAG,
                    extra=extra,
                )
                return
            from scripts.endogenous_outreach_decisions import record_decision

            record_decision(
                {
                    **extra,
                    "outreach": False,
                    "reason": reason,
                    "source": OUTREACH_TAG,
                    "correlation_id": correlation_id,
                    "at": datetime.now(timezone.utc).isoformat(),
                },
                forced=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "curiosity_outreach_decision_record_failed run=%s reason=%s err=%s",
                run_id,
                reason,
                exc,
            )

    async def _curiosity_door(self, run_id: str, line: str) -> tuple[bool, str]:
        """(may_send, why) for this run's reach-out (``outreach_door_policy.curiosity_reaches_juniper``).

        A self-inquiry run needs no lookup. Otherwise the run's taken focus decides; when it cannot
        be read the run is treated as unasked (``focus_unreadable``): a system finding is the
        default for a non-self-inquiry line, and the run's records keep the result. Never raises."""
        if line == LINE_WONDER:
            return False, "line:wonder"
        ok, why = curiosity_reaches_juniper(line)
        if ok:
            return ok, why
        try:
            provider = getattr(self, "_pool_provider", None)
            pool = provider() if callable(provider) else None
            if pool is None:
                return False, f"{why}:focus_unreadable"
            focus = (await read_focus_for_runs(pool, [run_id])).get(run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_outreach_focus_read_failed run=%s err=%s", run_id, exc)
            return False, f"{why}:focus_unreadable"
        if focus is None:
            return False, why
        return curiosity_reaches_juniper(
            line, focus_origin=focus.origin, focus_chat_correlation_id=focus.chat_correlation_id,
        )

    async def _asked_question(self, run_id: str) -> str:
        """The question of a run marked as Juniper's, in the words Orion queued. "" when it cannot be read: the
        message is still composed, and the prompt then does not refer to a question it lacks."""
        try:
            pool = self._pool_provider()
            focus = (await read_focus_for_runs(pool, [run_id])).get(run_id) if pool is not None else None
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_outreach_question_read_failed run=%s err=%s", run_id, exc)
            return ""
        return str(getattr(focus, "question", "") or "")

    async def _maybe_reach_out(
        self,
        *,
        outcome: TurnOutcome,
        finding_text: str,
        run_id: str,
        hop_notes: Optional[list[tuple[int, str]]] = None,
        line: str = LINE_INVESTIGATE,
        gpu_lease: GpuLeaseRefV1 | None = None,
    ) -> Optional[str]:
        """Orion decided a finding is worth telling Juniper about. Compose it.

        A SECOND TURN, not a reuse of the first one's text, and the extra cost
        buys one specific thing: the second turn gets its OWN
        `ThoughtClient.react()` stance check. So Orion can find something
        genuinely worth saying and the system can still independently decide
        "not now, she is mid-turn" via `turn_in_flight`. One turn would collapse
        "this is interesting" and "this is worth interrupting her for" into a
        single judgement made at the wrong moment.

        Schedule gates (quiet hours / daily cap / cooldown) do NOT apply here
        (2026-09-22): if Orion burned a run and asked to share, they share.
        Delivery still goes through `offer_message(skip_schedule_gates=True)`.

        When ``gpu_lease`` is set (durable-runs kept the run's GPU pool hold past
        finish for Door-A), composition runs under that hold and Hub asks
        durable-runs to release it afterward so the GPU slot is not stranded.

        EVERY exit below leaves a decision row (2026-09-22): the ones that
        reach `offer_message` are recorded there; the ones that do not go
        through `_record_outreach_skip`. The row's key is the same
        deterministic `correlation_id` in every case, and `result_json`
        carries `run_id` + `line`, so the run story can find its outreach
        decision without recomputing the uuid5.
        """
        correlation_id = str(uuid5(NAMESPACE_URL, f"{OUTREACH_TAG}:{run_id}"))
        try:
            return await self._maybe_reach_out_inner(
                outcome=outcome,
                finding_text=finding_text,
                run_id=run_id,
                hop_notes=hop_notes,
                line=line,
                gpu_lease=gpu_lease,
                correlation_id=correlation_id,
            )
        finally:
            if gpu_lease is not None:
                # Durable-runs owns the release of the hold (a pool ``release``); Hub only
                # says it is done composing.
                await self._release_outreach_lease(run_id)

    async def _maybe_reach_out_inner(
        self,
        *,
        outcome: TurnOutcome,
        finding_text: str,
        run_id: str,
        hop_notes: Optional[list[tuple[int, str]]],
        line: str,
        correlation_id: str,
        gpu_lease: GpuLeaseRefV1 | None = None,
    ) -> Optional[str]:
        if not self.outreach_enabled:
            # Same order as before: the provider is not consulted when this
            # loop's own outreach switch is off. The row goes straight to the
            # decision-log module.
            logger.info("curiosity_outreach_disabled run=%s", run_id)
            self._record_outreach_skip(
                None, "disabled", correlation_id=correlation_id, run_id=run_id, line=line
            )
            return "disabled"
        outreach = self._outreach_provider() if self._outreach_provider else None
        if outreach is None:
            logger.warning(
                "curiosity_outreach_unavailable run=%s -- Orion asked to reach out "
                "and there is no outreach loop to deliver through",
                run_id,
            )
            self._record_outreach_skip(
                None, "no_outreach_loop", correlation_id=correlation_id, run_id=run_id, line=line
            )
            return "no_outreach_loop"

        # Door policy (2026-11-10, scripts/outreach_door_policy.py): only self-inquiry results reach
        # Juniper unasked; an investigation of Orion's own code and systems reaches her only when
        # she asked for that run (a juniper-origin focus carrying her chat turn). The run's own
        # records (journal, graph, run story) are unchanged either way. Before composing: a
        # refused run spends no compose turn.
        verdict, door_why = await self._curiosity_door(run_id, line)
        if not verdict:
            logger.info("curiosity_outreach_not_for_juniper run=%s line=%s why=%s", run_id, line, door_why)
            # Not for Juniper yet: Orion takes it to Claude first (scripts/consult_loop.py). The
            # consult decides whether it reaches her, as one brief.
            consult_id = await self._offer_consult(run_id=run_id, line=line, finding_text=finding_text)
            self._record_outreach_skip(
                outreach, NOT_FOR_JUNIPER_REASON, correlation_id=correlation_id, run_id=run_id,
                line=line, door_policy=door_why, consult_id=consult_id,
            )
            return NOT_FOR_JUNIPER_REASON
        finding_key = curiosity_finding_key(run_id)
        already = getattr(outreach, "already_told", None)
        if callable(already) and await already(finding_key):
            self._record_outreach_skip(
                outreach, ALREADY_TOLD_REASON, correlation_id=correlation_id, run_id=run_id,
                line=line, door_policy=door_why, finding_key=finding_key,
            )
            return ALREADY_TOLD_REASON

        # A run Juniper asked for is her own request: the daily cap neither holds nor counts it.
        asked = door_why == "asked_by_juniper"
        blocked = (outreach.blocked_reason(skip_schedule_gates=True, cap_exempt=True) if asked
                   else outreach.blocked_reason(skip_schedule_gates=True))
        if blocked:
            logger.info(
                "curiosity_outreach_blocked run=%s reason=%s why=%s",
                run_id,
                blocked,
                outcome.reach_out_why[:120],
            )
            self._record_outreach_skip(
                outreach, str(blocked), correlation_id=correlation_id, run_id=run_id, line=line,
                door_policy=door_why, finding_key=finding_key,
            )
            return str(blocked)

        notes: list[tuple[int, str]]
        if hop_notes is not None:
            notes = list(hop_notes)
        elif self._reader is not None:
            try:
                notes = await asyncio.to_thread(read_hop_notes, self._reader, run_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "curiosity_outreach_hop_notes_failed run=%s err=%s",
                    run_id,
                    exc,
                )
                notes = []
        else:
            notes = []

        if gpu_lease is not None:
            # Door-A under a pool hold (stage 4): the pool is the fence, same check as a durable
            # turn. Never compose without the ref -- a held agent card would queue this behind it.
            try:
                await validate_hold_ref(
                    self._bus, gpu_lease, source=GPU_LEASE_STATUS_SOURCE,
                    expected_holder=durable_run_holder(run_id),
                )
            except LeaseUnavailable as exc:
                logger.warning("curiosity_outreach_gpu_lease_rejected run=%s reason=%s", run_id, exc.reason)
                self._record_outreach_skip(
                    outreach, "gpu_lease_invalid", correlation_id=correlation_id, run_id=run_id, line=line,
                door_policy=door_why, finding_key=finding_key,
                )
                return "gpu_lease_invalid"

        prompt = build_outreach_composition_prompt(
            finding_text=finding_text,
            reach_out_why=outcome.reach_out_why,
            hop_notes=notes,
            from_juniper=asked,
            asked_question=await self._asked_question(run_id) if asked else "",
        )
        # Recall searches the finding Orion is composing about, not the
        # composition prompt (recall retrieval design phase 3, PR #2423 review).
        outreach_query = cap_retrieval_query(" ".join(str(finding_text or "").split()))
        text, debug = await self._generate(
            prompt,
            correlation_id,
            source=OUTREACH_TAG,
            require_lookup=False,
            gpu_lease=gpu_lease,
            **({"retrieval_query": outreach_query} if outreach_query else {}),
        )
        if not text:
            logger.info("curiosity_outreach_no_text run=%s debug=%s", run_id, debug)
            self._record_outreach_skip(
                outreach, "empty_generation", correlation_id=correlation_id, run_id=run_id, line=line,
                door_policy=door_why, finding_key=finding_key,
            )
            return "empty_generation"

        result = await outreach.offer_message(
            text=text,
            correlation_id=correlation_id,
            tag=OUTREACH_TAG,
            model=debug.get("fcc_model_label"),
            meta={"run_id": run_id, "line": line, "door_policy": door_why},
            skip_schedule_gates=True,
            require_why_juniper=True,
            finding_key=finding_key,
            **({"cap_exempt": True} if asked else {}),
        )
        logger.info(
            "curiosity_outreach_result run=%s sent=%s reason=%s",
            run_id,
            result.get("outreach"),
            result.get("reason"),
        )
        return None if result.get("outreach") else str(result.get("reason") or "not_sent")

    async def _release_outreach_lease(self, run_id: str) -> None:
        """Free the GPU pool hold durable-runs kept past finish for Door-A composition.

        Best-effort: durable-runs bounds an unreleased outreach hold itself
        (DURABLE_RUNS_OUTREACH_HOLD_MAX_SEC), so Hub never blocks the
        investigation path on this call.
        """
        url = self._outreach_lease_release_url(run_id)
        if not url:
            return
        try:
            import httpx

            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.post(url)
            if response.status_code >= 400:
                logger.warning(
                    "curiosity_outreach_lease_release_failed run=%s status=%s body=%s",
                    run_id,
                    response.status_code,
                    (response.text or "")[:200],
                )
            else:
                logger.info("curiosity_outreach_lease_released run=%s", run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "curiosity_outreach_lease_release_failed run=%s err=%s", run_id, exc
            )

    def _outreach_lease_release_url(self, run_id: str) -> str:
        """``<durable_runs_url>/runs/{run_id}/release-outreach-lease``; empty base = no call."""
        root = str(self.durable_runs_url or "").strip().rstrip("/")
        if not root:
            return ""
        return f"{root}/runs/{run_id}/release-outreach-lease"

    # --- durable runs: kickoff through cortex, turn on request, outreach on completion --

    def _run_brief(
        self,
        *,
        prompt: str,
        material: Optional[StudyMaterial],
        line: str = LINE_INVESTIGATE,
        urgent: Optional[CuriosityUrgentSeedV1] = None,
        timeout_sec: Optional[float] = None,
        retrieval_query: Optional[str] = None,
        focus: Optional[CuriosityFocusAnchorV1] = None,
        parent_act_id: Optional[str] = None,
        operator_forced: bool = False,
        rendered_prior_run_id: Optional[str] = None,
        self_question_id: Optional[str] = None,
    ) -> CuriosityRunBriefV1:
        # An urgent run is shown no study material: the brief's counts stay zero.
        material_brief = (
            CuriosityMaterialBriefV1(
                approved_total=int(material.approved_total),
                approved_by_kind=dict(material.approved_by_kind or {}),
                crystallization_count=len(material.crystallizations),
                relation_total=int(material.relation_total),
                relation_count=len(material.relations),
            )
            if material is not None
            else CuriosityMaterialBriefV1()
        )
        return CuriosityRunBriefV1(
            prompt=prompt,
            session_id=self.session_id,
            fcc_model_label=self._fcc_model_label,
            timeout_sec=float(self.timeout_sec if timeout_sec is None else timeout_sec),
            graph_configured=self._reader is not None,
            material=material_brief,
            source_tag=(WONDER_TAG if line == LINE_WONDER else SELF_INQUIRY_TAG if line == LINE_SELF_INQUIRY else INVESTIGATION_TAG),
            line=line,
            urgent=urgent,
            retrieval_query=cap_retrieval_query(retrieval_query),
            focus=focus,
            parent_act_id=parent_act_id,
            operator_forced=True if operator_forced else None,
            rendered_prior_run_id=(str(rendered_prior_run_id).strip() or None) if rendered_prior_run_id else None,
            self_question_id=(str(self_question_id).strip() or None) if self_question_id else None,
        )

    async def _dispatch_via_cortex(
        self,
        *,
        run_id: str,
        correlation_id: str,
        request: DurableRunRequestV1,
        line: str,
        content_label: str,
        log_prefix: str,
        carried: Optional[_CarriedRun] = None,
    ) -> bool:
        """Shared envelope-build/RPC/decode/accepted-check for every durable
        dispatch (`_dispatch_durable_run`, `_dispatch_self_sense_eval_durable_run`)
        -- same ingress every verb already shares
        (`cortex-orch/app/durable_runs.py: has_durable_run_request`/
        `dispatch_durable_run`), just a caller-built `DurableRunRequestV1`
        and a couple of labels. Factored out 2026-09-21 (review finding):
        the two callers had drifted -- the self-sense-eval one was missing
        the `run_dispatched` activity-tracking call below, an accidental
        omission from copy-pasting ~65 lines instead of sharing them; a
        second fix to this same decode step (see the 2026-09-06 comment
        below) would otherwise have needed hand-applying twice again.

        True only when cortex replied `accepted`."""
        if self._bus is None:
            return False
        payload = {
            "mode": "brain",
            "context": {
                "messages": [{"role": "user", "content": content_label}],
                "user_message": content_label,
                "session_id": self.session_id,
                "metadata": {"durable_run": request.model_dump(mode="json", exclude_none=True)},
            },
        }
        reply_channel = f"{self.cortex_result_prefix}:{correlation_id}"
        envelope = BaseEnvelope(
            kind="cortex.orch.request",
            source=self._source_ref,
            correlation_id=uuid5(NAMESPACE_URL, f"durable_kickoff:{run_id}"),
            reply_to=reply_channel,
            payload=payload,
        )
        if carried is not None:
            carried.handed_over = True  # from the next line on, cortex may have it
        try:
            raw = await self._bus.rpc_request(
                self.cortex_request_channel, envelope, reply_channel=reply_channel, timeout_sec=20.0
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s_failed run=%s err=%s", log_prefix, run_id, exc)
            return False
        # rpc_request hands back the raw pubsub message; decode the envelope.
        # (Live 2026-09-06 20:52Z: reading `payload` off the raw message read
        # nothing, every kickoff logged status=no_reply and fell back to the
        # in-process turn while the runner ALSO ran the run -- two turns.)
        try:
            decoded = self._bus.codec.decode(raw.get("data") if isinstance(raw, dict) else raw)
            result = decoded.envelope.payload if decoded.ok else None
        except Exception:  # noqa: BLE001
            result = None
        status = str((result or {}).get("status") or "")
        accepted = status == "accepted"
        logger.info("%s run=%s corr=%s status=%s", log_prefix, run_id, correlation_id, status or "no_reply")
        if accepted:
            # The only place that knows the run's line before it finishes;
            # the runner's state events carry `line` only in finish_detail.
            get_runtime_activity().run_dispatched(run_id=run_id, correlation_id=correlation_id, line=line)
        return accepted

    async def _dispatch_durable_run(
        self,
        *,
        run_id: str,
        correlation_id: str,
        prompt: str,
        material: Optional[StudyMaterial],
        line: str = LINE_INVESTIGATE,
        priority: str = "background",
        urgent: Optional[CuriosityUrgentSeedV1] = None,
        timeout_sec: Optional[float] = None,
        retrieval_query: Optional[str] = None,
        focus: Optional[CuriosityFocusAnchorV1] = None,
        parent_act_id: Optional[str] = None,
        operator_forced: bool = False,
        rendered_prior_run_id: Optional[str] = None,
        self_question_id: Optional[str] = None,
        carried: Optional[_CarriedRun] = None,
        deadline_sec: Optional[float] = None,
    ) -> bool:
        """Hand the run to cortex. True only when cortex replied `accepted`."""
        if self._bus is None:
            return False
        request = DurableRunRequestV1(
            run_id=run_id,
            workflow="curiosity.investigate",
            correlation_id=correlation_id,
            brief=self._run_brief(
                prompt=prompt, material=material, line=line, urgent=urgent, timeout_sec=timeout_sec,
                retrieval_query=retrieval_query, focus=focus, parent_act_id=parent_act_id,
                operator_forced=operator_forced,
                rendered_prior_run_id=rendered_prior_run_id,
                self_question_id=self_question_id,
            ),
            admission=(ResourceRequirementV1(
                preferred_lane="wonder" if line == LINE_WONDER else (self.llm_route or "agent"),
                resource=f"llm.route.{'wonder' if line == LINE_WONDER else (self.llm_route or 'agent')}",
                priority=priority,
                # Urgent runs end by the overall urgent deadline: durable-runs fails
                # the run (queued or running) with `workflow_deadline` and its
                # urgent detail, so Hub sends the failed report and frees the incident.
                deadline_at=(
                    datetime.now(timezone.utc) + timedelta(seconds=self.urgent_timeout_sec)
                    if urgent is not None
                    else datetime.now(timezone.utc) + timedelta(seconds=deadline_sec) if deadline_sec is not None else None
                ),
            ) if self.durable_admission_enabled else None),
        )
        return await self._dispatch_via_cortex(
            run_id=run_id, correlation_id=correlation_id, request=request, line=line,
            content_label="curiosity.investigate", log_prefix="curiosity_durable_dispatched", carried=carried,
        )

    async def _dispatch_self_sense_eval_durable_run(
        self,
        *,
        run_id: str,
        correlation_id: str,
        self_definition_version: Optional[int],
        lived_answers: list[dict],
    ) -> bool:
        """Hand a self-sense-eval run to cortex -- same shared helper
        `_dispatch_durable_run` uses, different workflow name and brief
        shape only. True only when cortex replied `accepted`."""
        if self._bus is None:
            return False
        from orion.evals.self_sense_runner import SESSION_ID as SELF_SENSE_SESSION_ID
        from orion.schemas.self_sense import SELF_SENSE_QUESTIONS, self_sense_run_budget_sec

        request = DurableRunRequestV1(
            run_id=run_id,
            workflow="self_sense_eval",
            correlation_id=correlation_id,
            brief=CuriosityRunBriefV1(
                # Unused by the self_sense_eval graph (it asks `questions`,
                # not one `prompt`) but required by the schema -- kept
                # honest rather than a fabricated investigation-shaped value.
                # No count: `questions` below is the count. run_story knows this as a placeholder.
                prompt="self-sense eval",
                session_id=SELF_SENSE_SESSION_ID,
                timeout_sec=float(self.timeout_sec),
                source_tag=_SELF_SENSE_EVAL_TAG,
                line=LINE_SELF_SENSE_EVAL,
                questions=list(SELF_SENSE_QUESTIONS),
                self_definition_version=self_definition_version,
                lived_answers=list(lived_answers),
            ),
            # Size deadline_at to len(questions) * question_share_sec + slack (not raw
            # timeout_sec) so five shares of 2,210 s (11,050 s + slack) are not cut at
            # the 8,840 s four-question budget. Issues #5534, #5535.
            admission=(ResourceRequirementV1(
                preferred_lane=self.llm_route or "agent",
                resource=f"llm.route.{self.llm_route or 'agent'}",
                deadline_at=datetime.now(timezone.utc) + timedelta(
                    seconds=self_sense_run_budget_sec(float(self.timeout_sec), len(SELF_SENSE_QUESTIONS))
                ),
            ) if self.durable_admission_enabled else None),
        )
        return await self._dispatch_via_cortex(
            run_id=run_id, correlation_id=correlation_id, request=request, line=LINE_SELF_SENSE_EVAL,
            content_label="self_sense_eval", log_prefix="curiosity_self_sense_eval_durable_dispatched",
        )

    async def _turn_request_loop(self) -> None:
        """Keep intake available while admitted lanes execute independently.

        Legacy turns still serialize with the tick in `_turn_result_for`.
        Only broker-admitted turns can bypass that local lock.
        """
        if self._bus is None:
            return

        def _spawn(msg: dict[str, Any]) -> None:
            # Returns None, not the task: run_subscription awaits what the handler
            # returns, and awaiting a turn here would serialize the stream.
            task = asyncio.create_task(self._serve_turn_request(msg))
            self._turn_tasks.add(task)
            task.add_done_callback(self._turn_tasks.discard)

        await run_subscription(
            self._bus,
            CURIOSITY_TURN_REQUEST_CHANNEL,
            _spawn,
            stop_event=self._stop,
            name="hub.curiosity_turn_request",
        )

    async def _serve_turn_request(self, msg: dict[str, Any]) -> None:
        try:
            await self._handle_turn_request(msg)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("curiosity_turn_request_failed")

    async def _handle_turn_request(self, msg: dict[str, Any]) -> None:
        decoded = self._bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            return
        env = decoded.envelope
        try:
            request = CuriosityTurnRequestV1.model_validate(env.payload or {})
        except Exception as exc:  # noqa: BLE001
            logger.warning("curiosity_turn_request_invalid err=%s", exc)
            return
        logger.info(
            "curiosity_turn_request run=%s attempt=%s corr=%s", request.run_id, request.attempt, request.correlation_id
        )
        try:
            result = await self._turn_result_for(
                request, hold_lock=(request.gpu_lease is None and request.persist_as != "chat")
            )
        except Exception as exc:
            # A stale fence is a prompt refusal, not a full inference RPC wait.
            result = CuriosityTurnResultV1(
                run_id=request.run_id, correlation_id=request.correlation_id,
                ok=False, error=f"{type(exc).__name__}: {exc}"[:300],
            )
        if env.reply_to:
            await self._bus.publish(
                env.reply_to,
                BaseEnvelope(
                    kind=CURIOSITY_TURN_RESULT_KIND,
                    source=self._source_ref,
                    correlation_id=env.correlation_id,
                    payload=result.model_dump(mode="json"),
                ),
            )

    async def _prompt_for_attempt(self, request: CuriosityTurnRequestV1) -> str:
        """The frozen brief prompt, with a drift preamble when an offered prior
        moved since the brief was built, and a resume preamble on a retry.

        Drift, every attempt: the brief is built at admission and can wait
        hours for a GPU hold (live 2026-10-09: 8-12 h), so the confidences it
        prints can be several revisions old. One RO read of current prior
        state, compared against the numbers the prompt itself prints.

        durable-runs re-sends `CuriosityRunBriefV1.prompt` byte-for-byte on
        every attempt of the same run_id, and that prompt says "n: 1" -- so
        before this, a retried sitting renumbered its hops from 1 on top of
        the first attempt's and redid its work blind (`Hop.n` collision,
        design doc "Two data defects"). The hop read runs on `attempt > 1`
        only: a fresh run_id holds nothing to resume. The drift read runs
        whenever the prompt shows a prior.
        """
        reader = self._reader
        # Called before the reader check so a missing reader is logged as a
        # skip rather than leaving no trace at all.
        drift = await prior_drift_preamble(reader, request)
        if reader is None:
            return request.prompt
        if request.attempt <= 1:
            return _with_header_first(drift, request.prompt)
        hops = await asyncio.to_thread(read_hop_notes, reader, request.run_id)
        preamble = build_resume_preamble(hops, run_id=request.run_id)
        if not preamble:
            logger.info(
                "curiosity_resume_no_prior_hops run=%s attempt=%s",
                request.run_id, request.attempt,
            )
            return _with_header_first(drift, request.prompt)
        logger.info(
            "curiosity_resume_preamble run=%s attempt=%s prior_hops=%s next_n=%s",
            request.run_id, request.attempt, len(hops), next_hop_n(hops),
        )
        return _with_header_first(drift + preamble, request.prompt)

    async def _begin_durable_chat(self, request: CuriosityTurnRequestV1) -> str | None:
        """None when this durable run may answer its message, else the refusal code (issue #5683).

        No database means no answer: running anyway could put a second reply next to a live one."""
        pool = self._pool_provider()
        if pool is None:
            return CHAT_PATH_UNREADABLE
        try:
            return await begin_durable_turn(
                pool, chat_correlation_id=str(request.chat_correlation_id), session_id=str(request.session_id or ""))
        except Exception:  # noqa: BLE001 -- the run retries; nothing was said
            logger.warning("durable_chat_path_check_failed run=%s", request.run_id, exc_info=True)
            return CHAT_PATH_UNREADABLE

    async def _already_answered(self, request: CuriosityTurnRequestV1) -> CuriosityTurnResultV1 | None:
        """This message's reply when an earlier attempt of this run already made it, else None: run the model.

        Hub can publish a reply and then lose the answer to durable-runs. The next attempt hands back that reply and
        finishes what was left (its acts), instead of asking the model for a second reply nobody would get (issue #5664)."""
        chat_corr, pool = str(request.chat_correlation_id), self._pool_provider()

        def result(**kw: Any) -> CuriosityTurnResultV1:
            return CuriosityTurnResultV1(run_id=request.run_id, correlation_id=request.correlation_id, **kw)

        try:
            reply = await saved_reply(pool, chat_correlation_id=chat_corr)
            published = reply is None and await chat_turn_effect_done(
                self._bus, effect=EFFECT_CHAT_TURN, chat_correlation_id=chat_corr)
            give_up_at = time.monotonic() + SAVED_REPLY_WAIT_SEC
            while published and reply is None and time.monotonic() < give_up_at:
                await asyncio.sleep(SAVED_REPLY_POLL_SEC)
                reply = await saved_reply(pool, chat_correlation_id=chat_corr)
            in_history = reply is not None
            turn_id = reply.turn_id if reply is not None else (
                await chat_turn_fact(self._bus, fact=FACT_SAVED_TURN, chat_correlation_id=chat_corr) if published else None)
            # A reply she read whose save was lost is saved again: she is never given a second one.
            shown = await shown_reply(pool, chat_correlation_id=chat_corr) if reply is None else None
            if shown is not None:
                turn_id = shown["shown_turn_id"]
            run = await attempt_run(pool, turn_id)
        except Exception:  # noqa: BLE001 -- unknown: running the model could make a second reply. The run retries.
            logger.warning("durable_chat_saved_reply_unread run=%s", request.run_id, exc_info=True)
            return result(ok=False, error=CHAT_PATH_UNREADABLE)
        if shown is not None:
            reply = SavedReply(text=str(shown["shown_text"]), turn_id=turn_id, attempt=shown["shown_attempt"])
            run = run_with_text(run, turn_id=str(turn_id), text=reply.text)
        if reply is None and run is not None and str(run.final_text or "").strip():
            reply = SavedReply(text=str(run.final_text), turn_id=turn_id, attempt=None)
        if reply is None:
            if published:
                logger.error("durable_chat_published_reply_lost corr=%s turn=%s: the model runs again", chat_corr, turn_id)
                await release_chat_turn_effect(self._bus, effect=EFFECT_CHAT_TURN, chat_correlation_id=chat_corr)
            return None
        logger.info("durable_chat_saved_reply_returned corr=%s attempt_corr=%s saved_turn=%s in_history=%s",
                    chat_corr, request.correlation_id, reply.turn_id, in_history)
        from orion.hub.turn_orchestrator import settle_saved_reply

        try:
            await settle_saved_reply(
                bus=self._bus, run=run, turn_id=str(reply.turn_id or chat_corr), persist_correlation_id=chat_corr,
                in_history=in_history, session_id=request.session_id,
                user_message=request.chat_user_message or request.prompt,
                payload=_chat_turn_payload(
                    source=request.source_tag, mode=request.chat_mode, fcc_model_label=request.fcc_model_label,
                    user_id=request.chat_user_id, surface_context=request.chat_surface_context,
                    attachments=request.chat_attachments, history_source=request.chat_history_source,
                    turn_origin=request.chat_turn_origin),
                utterance_origin=request.chat_utterance_origin,
                client_meta=dict(request.chat_client_meta) if request.chat_client_meta else None,
                turn_origin=request.chat_turn_origin,
                # A lost reply is written again as the attempt before this one, so a later attempt may still replace it.
                persist_attempt=reply.attempt or max(1, request.attempt - 1),
                user_sent_at=request.chat_sent_at.isoformat() if request.chat_sent_at else None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("durable_chat_saved_reply_settle_failed corr=%s in_history=%s", chat_corr, in_history, exc_info=True)
            if not in_history:    # still not saved: the run must not end as answered
                return result(ok=False, error=f"{type(exc).__name__}: {exc}"[:300])
        async with durable_chat_delivery.message_for(chat_corr, str(request.session_id or "")) as message:
            await durable_chat_delivery.show_saved(message, pool, self._bus, reply.text, turn_id=reply.turn_id, attempt=reply.attempt)
        return result(ok=True, text=reply.text, debug={"saved_reply": True, "saved_turn_id": reply.turn_id})

    async def _turn_result_for(
        self, request: CuriosityTurnRequestV1, *, hold_lock: bool
    ) -> CuriosityTurnResultV1:
        """One harness turn per (run_id, correlation_id), however many times
        it is asked for.

        Correlation_id, not bare run_id, is the real turn identity: investigation
        sends the SAME correlation_id on every retry of one logical turn
        (`graph.py:turn_correlation_id`, deterministic per run_id+lease
        generation), so keying on it still cache-hits a retry exactly as
        before. self_sense_eval breaks the "one turn per run_id" assumption
        bare run_id alone encoded -- it sends FOUR requests under one run_id,
        one per question, each with its own correlation_id
        (`self_sense_graph.py`'s `"{run_corr}:{question_key}"`). Keying on
        run_id alone made questions 2-4 silently receive question 1's cached
        answer (review finding, 2026-09-21) -- exactly the "no empty-shell
        cognition" failure mode CLAUDE.md 0A warns about, just quieter: not
        an empty answer, a WRONG one that looks fully valid.

        `hold_lock=True` from the RPC listener (serialise with the tick);
        `False` from inside the tick, which already holds `_run_lock`
        (asyncio.Lock is not re-entrant)."""
        now = time.monotonic()
        # durable-runs' attempt timer is already running: a held turn's limit counts from
        # receipt, not from when `_generate` starts (hold fence, prompt read, lock wait).
        received = now
        chat_persist = request.persist_as == "chat"
        if chat_persist and not self.chat_durable_enabled:
            logger.warning(
                "durable_chat_turn_refused_disabled run=%s corr=%s chat_corr=%s",
                request.run_id,
                request.correlation_id,
                request.chat_correlation_id,
            )
            return CuriosityTurnResultV1(
                run_id=request.run_id,
                correlation_id=request.correlation_id,
                ok=False,
                error="chat_durable_disabled",
            )
        key = f"{request.run_id}:{request.correlation_id}"
        if request.gpu_lease is not None:
            # Stage 4: the pool is the fence. Refuse a hold that is gone, re-granted (stale
            # generation) or another run's before spending a harness turn on it.
            ref = request.gpu_lease
            try:
                await validate_hold_ref(
                    self._bus, ref, source=GPU_LEASE_STATUS_SOURCE,
                    expected_holder=durable_run_holder(request.run_id),
                )
            except LeaseUnavailable as exc:
                raise ValueError(f"curiosity gpu lease rejected: {exc.reason}") from exc
            key = f"{key}:hold:{ref.lease_id}:{ref.generation}"
        if chat_persist:
            # Also asks for the live run behind the request: a forged one can not mark a message as begun and block its live fallback.
            refused = await self._begin_durable_chat(request)
            if refused is not None:
                logger.warning("durable_chat_turn_refused run=%s corr=%s chat_corr=%s reason=%s",
                               request.run_id, request.correlation_id, request.chat_correlation_id, refused)
                return CuriosityTurnResultV1(
                    run_id=request.run_id, correlation_id=request.correlation_id, ok=False, error=refused)
            settled = await self._already_answered(request)
            if settled is not None:
                return settled
        cached = self._turn_results.get(key)
        if cached is not None and now - cached[1] <= TURN_RESULT_CACHE_SEC and cached[0].ok:
            logger.info("curiosity_turn_request_served_from_cache run=%s attempt=%s", request.run_id, request.attempt)
            return cached[0]
        inflight = self._turn_inflight.get(key)
        if inflight is not None and not inflight.done():
            logger.info("curiosity_turn_request_joined_inflight run=%s attempt=%s", request.run_id, request.attempt)
            return await asyncio.shield(inflight)
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._turn_inflight[key] = future

        measured = (not chat_persist) and self._measured_turn(request.source_tag)
        investigation = (not chat_persist) and request.source_tag == INVESTIGATION_TAG

        async def _run_turn() -> CuriosityTurnResultV1:
            if not chat_persist:
                return await _one_turn()
            async with durable_chat_delivery.message_for(
                    str(request.chat_correlation_id), str(request.session_id or "")) as message:
                page = durable_chat_delivery.AttemptPage(
                    message, pool=self._pool_provider(), attempt_id=request.correlation_id, attempt=request.attempt,
                    retry_remains=bool(request.chat_retry_remains), max_attempts=request.chat_max_attempts)
                result = await _one_turn(message, page)
                if page.declined:    # Orion's no is an answer: the run ends, it does not ask again
                    result = result.model_copy(update={"ok": False, "text": "", "error": REFUSED_CLOSED})
                await page.finish(error=None if result.ok else result.error)
                return result

        async def _one_turn(message: Any = None, page: Any = None) -> CuriosityTurnResultV1:
            turn_started_at = datetime.now(timezone.utc)
            try:
                if measured:
                    await self._spend_turn_started(request.run_id)
                if request.prompt == WONDER_SITTING_PROMPT or is_sitting_prompt(request.prompt):
                    async with self._words_watched(request.run_id, request.correlation_id, request.source_tag,
                                                   deadline=received + request.timeout_sec):
                        status = (
                            await self._wonder_turn(request, received=received)
                            if request.prompt == WONDER_SITTING_PROMPT
                            else await self._self_now_turn(request, received=received)
                        )
                    if measured:
                        await self._spend_turn_ended(request.run_id, turn_ok=True)
                    return CuriosityTurnResultV1(
                        run_id=request.run_id, correlation_id=request.correlation_id, text=status, ok=True)
                prompt = request.prompt if chat_persist else await self._prompt_for_attempt(request)
                continuity_messages = None
                if message is not None and message.continuity is not None and request.chat_user_message is None:
                    # What her tab holds, as live chat reads it. A cut-short retry's prompt is another text.
                    continuity_messages = message.continuity
                elif chat_persist and request.session_id:
                    continuity_messages = await self._build_chat_continuity_messages(
                        session_id=request.session_id,
                        user_message=request.chat_user_message or request.prompt,
                        correlation_id=request.chat_correlation_id or request.correlation_id,
                    )
                generate_kwargs: dict[str, Any] = {
                    "source": request.source_tag,
                    "parent_run_id": request.run_id,
                    # Durable-run turns can name an explicit session (e.g.
                    # self_sense_eval's shared clean session or durable chat's
                    # browser session) -- `_generate` already falls back to
                    # `self.session_id` when this is None.
                    "session_id": request.session_id,
                    # Stable across attempts, leases and restarts; the purpose keeps two
                    # different turns of one run from sharing a session.
                    # A second try of a pursuit's turn can carry the outside mark in its tag. It is the same turn.
                    "resume_key": f"{request.run_id}:{unmarked_tag(request.source_tag)}",
                }
                if request.gpu_lease is not None:
                    # A hold's role (e.g. agent-gpu2) is not a route: FCC names the hold's
                    # work-class route and the gateway attaches every call to the hold.
                    generate_kwargs["fcc_model_label"] = f"{FCC_LLAMACPP_MODEL_PREFIX}{GPU_LEASE_ROUTE}"
                    generate_kwargs["timeout_sec"] = max(1.0, request.timeout_sec - (time.monotonic() - received))
                    generate_kwargs["gpu_lease"] = request.gpu_lease
                elif chat_persist:
                    # No hold: every call takes its own lease on the route she chose, as in live chat.
                    generate_kwargs["timeout_sec"] = max(1.0, request.timeout_sec - (time.monotonic() - received))
                    if request.fcc_model_label:
                        generate_kwargs["fcc_model_label"] = request.fcc_model_label
                if request.urgent is not None:
                    generate_kwargs["urgent"] = True
                if request.retrieval_query:
                    generate_kwargs["retrieval_query"] = request.retrieval_query
                if request.focus is not None:
                    generate_kwargs["curiosity_focus"] = request.focus
                if request.require_lookup is not None:
                    # A writing-only durable step (consult.orion_turn, chat.orion_turn) says so;
                    # None keeps the lookup gate.
                    generate_kwargs["require_lookup"] = request.require_lookup
                if request.workdir:
                    generate_kwargs["workdir"] = request.workdir
                if chat_persist:
                    generate_kwargs.update(
                        persist_as="chat",
                        chat_correlation_id=request.chat_correlation_id,
                        chat_mode=request.chat_mode,
                        # The lane's own stamp when it is here: another lane can hand its stamp over while this runs.
                        chat_client_meta=(message.reply_stamp if message.reply_stamp is not None
                                          else request.chat_client_meta),
                        chat_page=page,
                        chat_presence=message.presence,
                        chat_attachments=request.chat_attachments,
                        chat_user_id=request.chat_user_id,
                        chat_surface_context=request.chat_surface_context,
                        chat_utterance_origin=request.chat_utterance_origin,
                        chat_turn_origin=request.chat_turn_origin,
                        chat_history_source=request.chat_history_source,
                        chat_caller_outside_docker=request.chat_caller_outside_docker,
                        chat_user_message=request.chat_user_message,
                        chat_retry_remains=request.chat_retry_remains,
                        chat_attempt=request.attempt,
                        chat_sent_at=request.chat_sent_at.isoformat(),
                        continuity_messages=continuity_messages,
                    )
                async with self._words_watched(request.run_id, request.correlation_id, request.source_tag,
                                               deadline=received + request.timeout_sec):
                    if self.mind_changes is not None and "timeout_sec" in generate_kwargs:  # the comparison took some of it
                        generate_kwargs["timeout_sec"] = max(1.0, request.timeout_sec - (time.monotonic() - received))
                    text, debug = await self._generate(
                        prompt, request.correlation_id, **generate_kwargs
                    )
                if measured:
                    await self._spend_turn_ended(request.run_id, turn_ok=bool(text))
                if investigation:
                    await self._stamp_corrections(request.run_id)
                    # A retry of this run may still record it: the run's end state settles the rest.
                    await self._stamp_consult_beliefs(request.run_id, release_missing=False)
                    await self._stamp_focus(request.run_id, turn_ok=bool(text))
                if not chat_persist and text and request.source_tag in (SELF_INQUIRY_TAG, INVESTIGATION_TAG):
                    # After the spend/focus stamps: the hop is not part of the
                    # investigation's measured spend. Ends before the turn's limit.
                    await self._fit_run_answers_quietly(
                        request.run_id,
                        request.correlation_id,
                        source_tag=request.source_tag,
                        gpu_lease=request.gpu_lease,
                        deadline=received + request.timeout_sec,
                    )
                if not chat_persist:
                    # After the fit hop, in the background: the turn result never waits on the judge.
                    self._schedule_finding_register(request.run_id, request.source_tag, text, turn_started_at)
                    self._schedule_finding_bet(request.run_id, request.source_tag)
                    self._schedule_answers(request.run_id, request.source_tag, text, request.prompt, request.correlation_id)
                    self._schedule_now_cites(request.run_id, request.source_tag, text)
                    self._note_self_test_turn(request.run_id, request.source_tag, text, request.correlation_id)
                return CuriosityTurnResultV1(
                    run_id=request.run_id,
                    correlation_id=request.correlation_id,
                    text=text or "",
                    debug=dict(debug or {}),
                    ok=bool(text),
                    error=None if text else str((debug or {}).get("error") or "empty_generation"),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                if investigation:
                    # A retry may still stamp `ran`; until then the focus reads failed, not taken.
                    await self._stamp_focus(request.run_id, turn_ok=False)
                return CuriosityTurnResultV1(
                    run_id=request.run_id, correlation_id=request.correlation_id, ok=False, error=f"{type(exc).__name__}: {exc}"[:300]
                )

        try:
            if hold_lock:
                async with self._run_lock:
                    result = await _run_turn()
            else:
                result = await _run_turn()
            self._turn_results[key] = (result, time.monotonic())
            # Bounded: forget results older than the cache window.
            cutoff = time.monotonic() - TURN_RESULT_CACHE_SEC
            for rid in [r for r, (_, ts) in self._turn_results.items() if ts < cutoff]:
                self._turn_results.pop(rid, None)
            if not future.done():
                future.set_result(result)
            return result
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
                future.exception()  # retrieve even if no duplicate caller joined
            raise
        finally:
            self._turn_inflight.pop(key, None)

    async def _run_state_loop(self) -> None:
        """Outreach stays here: a `completed` run whose outcome asked to reach
        out goes through the same second turn and the same gates as before."""
        if self._bus is None:
            return
        await run_subscription(
            self._bus,
            DURABLE_RUN_STATE_CHANNEL,
            self._handle_run_state,
            stop_event=self._stop,
            name="hub.curiosity_run_state",
        )

    async def _enqueue_help_requests_after_run(self, run_id: str) -> int:
        """Enqueue HelpRequests for a finished run at most once.

        Live default is durable admission: Hub returns after dispatch and the
        in-process journal path never runs, so completion must enqueue from
        `_handle_run_state`. Non-durable / fallback still enqueues after the
        in-process journal. Deduped by `run_id` so a late completed state after
        fallback cannot double-publish.
        """
        if not self.contractor_peer_enabled:
            return 0
        # An offer precedes dispatch and is not evidence that this run finished.
        # Completion is separately replay-safe at the peer graph writer.
        await publish_peer_briefs_consumed(
            bus=self._bus, brief_ids=[], consumer_run_id=run_id, phase="completed",
            source_ref=self._source_ref,
        )
        if run_id in self._help_enqueued_runs:
            return 0
        self._help_enqueued_runs.add(run_id)
        return await publish_help_requests_for_run(
            enabled=True,
            run_id=run_id,
            reader=self._reader,
            bus=self._bus,
            source_ref=self._source_ref,
        )

    async def _handle_run_state(self, msg: dict[str, Any]) -> None:
        decoded = self._bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            return
        try:
            state = DurableRunStateV1.model_validate(decoded.envelope.payload or {})
        except Exception:  # noqa: BLE001
            return
        # Every transition feeds Hub's live activity surface, before the
        # outreach filter below narrows to `completed`.
        get_runtime_activity().run_state(state.model_dump(mode="json"))
        for hook in list(self.run_state_hooks):
            try:
                await hook(state)
            except Exception:  # noqa: BLE001
                logger.exception("curiosity_run_state_hook_failed run=%s", state.run_id)
        if state.workflow == "curiosity.investigate" and isinstance((state.detail or {}).get("urgent"), dict):
            # Urgent runs end in a report, never in reach-out or the ordinary
            # completion hooks.
            await self._handle_urgent_run_state(state)
            return
        if state.workflow == "curiosity.investigate" and state.status in {"failed", "abandoned", "cancelled"}:
            if str((state.detail or {}).get("line") or "") == LINE_WONDER or str(state.run_id or "").startswith("wonder-"):
                if not (state.status == "failed" and state.next_node):
                    await self._wonder_run_ended(
                        state.run_id,
                        status=state.status,
                        reason=f"run_{state.status}: {(state.detail or {}).get('error') or 'no reason given'}",
                    )
                return
            await self._release_offers_after_failed_run(state.run_id)
            await self._settle_focus_after_run_end(state.run_id)
            if not (state.status == "failed" and state.next_node):  # one with a next node is resumed, and so is its sitting
                await self._self_now_run_ended(
                    state.run_id, f"run_{state.status}: {(state.detail or {}).get('error') or 'no reason given'}")
            # A naming run that never finished still leaves its one row (no_answer), so the
            # re-ask clock and the refusal rate stay countable. Keyed on the stored packet.
            failed_packet = await self._naming_packet_for(state.run_id)
            if failed_packet is not None:
                await self._mirror_disposition_naming(
                    run_id=state.run_id, correlation_id=state.correlation_id,
                    packet=failed_packet, read_graph=False,
                )
        if state.workflow != "curiosity.investigate" or state.status != "completed":
            return
        detail = state.detail or {}
        if str(detail.get("line") or "") == LINE_WONDER or str(state.run_id or "").startswith("wonder-"):
            # Wonder sittings own their own persistence, wonder_question cards, and never trigger
            # finding register/bets/lived gists/consults/outreach (design section 7).
            return
        # Normally the turn end already stamped it; this only catches a stamp that failed.
        await self._settle_focus_after_run_end(state.run_id, completed=True)
        # A durable run's card is opened only here, after its last attempt: an earlier attempt opens none, and
        # ask_cypher reads the newest TurnOutcome. (The other call, at an in-process turn's end, is never a durable run.)
        await self._confirm_juniper_answers(state.run_id)
        await self._ask_juniper(state.run_id)
        # The durable turn end stamps without giving anything back (a retry may still write it);
        # the run is over now, so what it did not record goes to a later run.
        await self._stamp_consult_beliefs(state.run_id)
        detail = state.detail or {}
        # Same completion hook as SelfDefinition / outreach: durable admission
        # never reaches the in-process journal enqueue.
        await self._enqueue_help_requests_after_run(state.run_id)
        if str(detail.get("line") or LINE_INVESTIGATE) == LINE_INVESTIGATE:
            # An investigation may revise lived answers it was shown
            # (`_lived_questions_section`); Hub owns the mirror, same as below.
            await self._mirror_investigation_lived_answers(state.run_id, state.correlation_id)
        if detail.get("self_question_id") == SELF_NOW_QUESTION_ID or await self._is_recorded_self_now_run(state.run_id):
            # The sitting stored its own answer. This only closes one that never did.
            await self._self_now_run_ended(state.run_id, "run_completed_without_an_answer")
            return
        naming_packet = (
            await self._naming_packet_for(state.run_id)
            if str(detail.get("line") or LINE_INVESTIGATE) == LINE_SELF_INQUIRY
            else None
        )
        if naming_packet is not None:
            # A naming sitting writes `:DispositionNaming`, never LivedAnswer/SelfDefinition.
            await self._mirror_disposition_naming(
                run_id=state.run_id, correlation_id=state.correlation_id, packet=naming_packet
            )
        elif str(detail.get("line") or LINE_INVESTIGATE) == LINE_SELF_INQUIRY:
            # Hub owns the mirror because Hub has the memory pool for the version
            # lookup. Prefer detail when the runner carried it; otherwise read
            # the run's graph node directly (same as the in-process path).
            #
            # Lived draws write `:LivedAnswer`, not `:SelfDefinition`. Older
            # durable-runs finish events omit family/lived_answer and leave
            # self_definition null -- without a graph fallback those sits never
            # mirrored (live 2026-09-19: three LivedAnswers on graph, zero
            # self:lived:* rows).
            family = str(detail.get("self_question_family") or "").strip()
            lived_answer = lived_answer_from_detail(detail)
            definition = self_definition_from_detail(detail)
            if family not in {"lived", "anatomy"}:
                if lived_answer is not None:
                    family = "lived"
                elif definition is not None:
                    family = "anatomy"
                else:
                    lived_answer = await self._read_run_lived_answer(state.run_id)
                    if lived_answer is not None:
                        family = "lived"
                    else:
                        definition = await self._read_run_self_definition(state.run_id)
                        family = "anatomy"
            if family == "lived":
                if lived_answer is None:
                    lived_answer = await self._read_run_lived_answer(state.run_id)
                elif is_voice_question(lived_answer.question_id):
                    # The habit choices live on the node. A durable-runs build older than the voice
                    # mirror carries no habit_* keys in detail, which would mirror as no_choice; Hub
                    # reads the node itself (its own field list has them) and prefers that.
                    from_graph = await self._read_run_lived_answer(state.run_id)
                    if from_graph is not None:
                        lived_answer = from_graph
                await self._mirror_self_inquiry_write(
                    run_id=state.run_id,
                    correlation_id=state.correlation_id,
                    family="lived",
                    lived_answer=lived_answer,
                )
            else:
                detail_qid = str(detail.get("self_question_id") or "").strip() or None
                if definition is None:
                    definition = await self._read_run_self_definition(state.run_id)
                await self._mirror_self_inquiry_write(
                    run_id=state.run_id,
                    correlation_id=state.correlation_id,
                    family="anatomy",
                    definition=definition,
                    rendered_prior_run_id=str(detail.get("rendered_prior_run_id") or "").strip() or None,
                    self_question_id=detail_qid,
                )
            await self._upsert_orion_minted_questions(state.run_id)
        if not detail.get("reach_out"):
            return
        outcome = TurnOutcome(
            run_id=state.run_id,
            continue_line=bool(detail.get("continue_line")),
            continue_note="",
            reach_out=True,
            reach_out_why=str(detail.get("reach_out_why") or ""),
        )
        gpu_lease = None
        raw_ref = detail.get("gpu_lease")
        if raw_ref is not None:
            try:
                gpu_lease = GpuLeaseRefV1.model_validate(raw_ref)
            except Exception as exc:  # noqa: BLE001
                # Composing without the ref would queue behind the run's own hold. Skip, and
                # still hand the grant back so it is not stranded until TTL.
                logger.warning(
                    "curiosity_outreach_gpu_lease_invalid run=%s err=%s",
                    state.run_id,
                    exc,
                )
                self._record_outreach_skip(
                    None, "gpu_lease_malformed",
                    correlation_id=str(uuid5(NAMESPACE_URL, f"{OUTREACH_TAG}:{state.run_id}")),
                    run_id=state.run_id, line=str(detail.get("line") or LINE_INVESTIGATE),
                )
                await self._release_outreach_lease(state.run_id)
                return
        await self._maybe_reach_out(
            outcome=outcome,
            finding_text=str(detail.get("finding_text") or ""),
            run_id=state.run_id,
            line=str(detail.get("line") or LINE_INVESTIGATE),
            gpu_lease=gpu_lease,
        )

    async def _energy_stakes_hold(self, now: datetime) -> Optional[EnergyHold]:
        """A fresh, healthy snapshot at/over RMP's forecast holds; anything else never does."""
        reader = self.energy_stakes_reader
        if reader is None:
            return None
        try:
            snapshot = await asyncio.wait_for(reader(), timeout=5.0)
            hold = energy_stakes_hold(snapshot, now=now, max_age_sec=self.energy_stakes_max_age_sec)
        except Exception:  # noqa: BLE001 -- unreadable is "no stake", never a hold
            logger.warning("curiosity_energy_stakes_unreadable -- not holding", exc_info=True)
            return None
        if hold is None:
            return None
        row, corr = bind_correlation(hold_attention_row(hold, now=now))
        logger.info(
            "curiosity_investigation_blocked reason=%s pressure=%s ratio=%s snapshot_as_of=%s correlation_id=%s",
            ENERGY_HOLD_REASON, hold.pressure, hold.ratio, hold.as_of.isoformat(), corr,
        )
        if self._bus is not None:
            try:
                await self._bus.publish(
                    ATTENTION_SCHEMA_CHANNEL,
                    BaseEnvelope(
                        kind=ATTENTION_SCHEMA_KIND,
                        source=self._source_ref,
                        correlation_id=corr,
                        payload=row.model_dump(mode="json"),
                    ),
                )
            except Exception:  # noqa: BLE001
                logger.warning("curiosity_energy_hold_publish_failed", exc_info=True)
        return hold

    async def _publish_attention_schema(
        self,
        *,
        run_id: str,
        outcome: Optional[TurnOutcome],
        correlation_id: str,
        now: datetime,
    ) -> None:
        """One AttentionSchemaV1 row per run onto the shared attention surface
        (orion/curiosity/attention_schema.py). Reads which prior this run
        stamped from Orion's own graph; never raises, never blocks the
        journal -- a failed publish is a warning and a missing row, not a
        lost investigation."""
        if self._bus is None:
            return
        try:
            reader = self._reader
            priors = None
            if reader is not None:
                # Bounded: this sits BEFORE the journal write, this loop's sole
                # persistence path. The reader's own redis socket_timeout is
                # 5s on connect and again on read, so an unhealthy graph
                # could hold the journal ~10s per run; a timeout here is
                # reported as `graph_unreadable` (not "touched nothing") and
                # the journal proceeds. Review finding 2026-09-06.
                try:
                    priors = await asyncio.wait_for(
                        asyncio.to_thread(read_attended_priors, reader, run_id),
                        timeout=self.attention_schema_graph_read_timeout_sec,
                    )
                except (TimeoutError, asyncio.TimeoutError):
                    logger.warning(
                        "curiosity_attention_schema_graph_read_timeout run=%s timeout_sec=%s",
                        run_id,
                        self.attention_schema_graph_read_timeout_sec,
                    )
            row, corr = bind_correlation(
                curiosity_to_attention_schema(
                    run_id=run_id,
                    outcome=outcome,
                    priors=priors,
                    correlation_id=correlation_id,
                    generated_at=now,
                )
            )
            await self._bus.publish(
                ATTENTION_SCHEMA_CHANNEL,
                BaseEnvelope(
                    kind=ATTENTION_SCHEMA_KIND,
                    source=self._source_ref,
                    correlation_id=corr,
                    payload=row.model_dump(mode="json"),
                ),
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "curiosity_attention_schema_publish_failed run=%s", run_id, exc_info=True
            )

    async def _journal(
        self,
        *,
        material: StudyMaterial,
        text: str,
        correlation_id: str,
        run_id: str,
        harness_step_count: Optional[int] = None,
        harness_grounding_status: Optional[str] = None,
        harness_elapsed_sec: Optional[float] = None,
        harness_fcc_elapsed_sec: Optional[float] = None,
        graph_footprint: Optional[dict[str, int]] = None,
        hop_notes: Optional[list[tuple[int, str]]] = None,
        line: str = LINE_INVESTIGATE,
    ) -> None:
        # BUILD INSIDE THE TRY. The journal is the only place this turn is
        # persisted -- the unified turn runs with `no_write`, so a raise here
        # destroys an investigation that cost up to 7200s of FCC budget, with
        # nothing to recover from. It sat outside until 2026-09-01, which was
        # survivable only because every value rendered with a bare `{}` that
        # cannot raise; `harness_elapsed_sec` is the first that formats with
        # `:.0f`, and this builder is public with hint-only types.
        try:
            entry = build_investigation_journal_entry(
                material=material,
                run_id=run_id,
                body_text=text,
                correlation_id=correlation_id,
                harness_step_count=harness_step_count,
                harness_grounding_status=harness_grounding_status,
                harness_elapsed_sec=harness_elapsed_sec,
                harness_fcc_elapsed_sec=harness_fcc_elapsed_sec,
                graph_footprint=graph_footprint,
                hop_notes=hop_notes,
                line=line,
            )
            await self._bus.publish(
                JOURNAL_WRITE_CHANNEL,
                BaseEnvelope(
                    kind="journal.entry.write.v1",
                    source=self._source_ref,
                    payload=entry.model_dump(mode="json"),
                ),
            )
        except Exception:  # noqa: BLE001
            logger.warning("curiosity_journal_publish_failed corr=%s", correlation_id, exc_info=True)
