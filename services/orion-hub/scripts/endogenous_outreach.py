"""Endogenous outreach — Orion opens a conversation Juniper did not start.

DOOR POLICY (2026-11-10, ``scripts/outreach_door_policy.py``). Juniper: no plumbing. The tick no
longer reads open non-self worldview priors (the investigate line's claims) or substrate curiosity
candidates (prediction-error / open-loop / repair-pressure telemetry, the investigate line's
seeds), and its recent turns leave out Orion's own unsolicited messages (she already got them).
What is left to speak from: the daydream, the tension trigger, the personality cue and the real
conversation. A daydream already used in a sent tick is not a fresh topic (``daydream_id``, same
7-day ledger as below). Every composed tick message must end with a ``Why Juniper:`` line; without
it nothing is sent (``no_why_juniper``). Sections below that describe the prior / curiosity lanes
are history: those producers were removed, and the context fields stay only as the shared shape.

CHOICE POINT (2026-11-13, personality spec rev 4, ``scripts/outreach_choice.py``). At the compose
point the same compose call shows Orion up to HUB_ENDOGENOUS_OUTREACH_CHOICE_MAX_OPTIONS topics (the
daydream; reads waiting to be told, people Juniper named seen in a new way, and chat threads that went
quiet after Orion's question -- the last three from ``topic_sources``, see
``scripts/outreach_world_topics.py``) plus "say nothing". Orion answers
``Pick: <n>``; ``Pick: 0`` / PASS is ``orion_declined`` and nothing is sent. Each readable pick
publishes one ``PersonalityChoiceV1``. A subject sent or declined in the last 7 days is not shown
again unless its version changed. With the choice point on, the personality cue is not read: it was
free material with no id, and it carried the "graph first" habit into 3 sends on 2026-11-11..12.
Every gate before the compose point is unchanged.

REAL TRIGGER (2026-08-16, replacing the coin-flip stub this module ran on
since 2026-08-14). ``_should_roll()`` now asks
``scripts.tension_outreach_trigger.current_run()``: has the SAME target
(node_id) been winning `orion.attention.tension`'s live Borda competition for
a sustained, unbroken run of real ticks, right now -- not a single blip. See
that module's own docstring for the full account, including why the bar
(``MIN_RUN_LENGTH``) is derived from a real replay of live history rather than
guessed. The message itself is generated from live substrate signals and real
chat history, and lands on the same three rails a normal turn uses -- none of
that changed.

CONTENT, NOT JUST SPARK (2026-09-14). Tension alone is a body-spark, not a
topic. Organic fire now requires talkable content: an open worldview prior
(can fire with no tension), OR tension plus at least one of {open prior,
curiosity evidence summary, daydream}. Tension without that content records
``tension_without_content`` and does not generate. See ``has_talkable_content``.

CONTENT IDENTITY IN THE LEDGER (2026-09-16). ``grounding_summary`` also records
``prior_ids`` / ``curiosity_content_ids`` — durable identifiers for what reached
the prompt, not prose. Needed so a novelty gate / cluster report can ask
"have we already used this?" without inventing a motive taxonomy. See
``docs/superpowers/specs/2026-09-16-outreach-content-identity-design.md``.

CONTENT NOVELTY (2026-09-19). Talkable content means **unused** content IDs
against successful sends in the decision log (default 7-day lookback). Sticky
open priors that were already said are not a fresh topic: prior-solo fire
records ``content_already_used``; tension with only used IDs still records
``tension_without_content``. Daydream has no durable ID yet and still counts.
Curiosity ``offer_message`` is a separate door — Door-A skips quiet hours /
cooldown (2026-09-22); since 2026-11-10 every door counts on the one daily cap;
background tick still owns those schedule gates.
here. Deterministic Hub gate; not an LLM novelty scorer.

LEVEL-AWARE, NOT JUST CHANGE-AWARE (2026-08-19). The trigger's own reason
object now also carries ``sustained_load_pressure`` -- a real, currently-
loaded reading (`orion.field.significance`, `loaded_steady` regime, no
adaptive baseline), not a second change-detector. `build_outreach_prompt`
below states it as a separate real fact alongside the deviation-run fact
when it is nonzero; it does not put words like "worried" in Orion's mouth --
that judgment is left to generation, grounded in the real numbers. See
`scripts.tension_outreach_trigger`'s module docstring for the full account
of what this can and cannot honestly claim.

CLOSED-VOCABULARY GROUNDING GUARD (2026-09-08). A second incident happened
~1h42m after the fix below: with no real tension run this tick (a noisy
field, leading node flipping every tick, so `ctx.tension_reason` was
`None`), generation had nothing fresh to say -- but its own immediately-
preceding turn, sitting in "The last thing the two of you said" below, had
*defended* the earlier fabricated `harness_closure` claim after a different
AI flagged it as suspicious. Generation just restated it as if it were still
live. `scripts.outreach_vocabulary` is the fix: `build_outreach_prompt` now
states which specific internal-signal names (if any) are actually true this
tick and tells the model the recent-turns history is for tone/continuity
only, and `_outreach_once` runs `find_ungrounded_signal_mentions` on the
generated text before delivery -- a real registered name (see that module's
closed registry) asserted as current fact without being in this tick's
grounded set blocks the send (`reason="named_ungrounded_signal"`, offending
terms recorded to the decision log). Deterministic closed-vocabulary schema
enforcement, not a fuzzy "does this look suspicious" text classifier --
Juniper's explicit call after rejecting the latter shape. See that module's
own docstring for the registry sources and why only compound names are ever
matched.

SECOND DELIVERY DOOR, SAME GUARD (2026-09-08 follow-up). `offer_message`
(below) is a second, independent path to Juniper's inbox -- the curiosity
loop (`scripts/curiosity_investigation.py`) composes its own text via its own
separate LLM call and hands the finished string straight to `offer_message`,
which never went through `_generate()`/`build_outreach_prompt` above at all.
Originally only `_outreach_once` ran the guard, so a curiosity investigation
that fabricated an internal-telemetry claim would have sailed through with
zero check -- same failure shape, the other door. `offer_message` now runs
the identical check (`EndogenousOutreach._named_ungrounded_terms`, shared
with `_outreach_once` so the two cannot diverge) against a FRESH trigger-
evaluator read taken inside that call, not `self._last_tension_reason`
(`_should_roll()`'s own field, which can be stale by the time an arbitrary
investigation calls `offer_message` minutes later).

"Same guard" means the same enforcement function and the same closed
registry, not identical freshness guarantees end to end: `_outreach_once`'s
own `tension_reason` is still the one `_should_roll()` captured before
`_gather_context()`/`_generate()` ran, and `_generate()` is a bus RPC with
up to a 60s timeout (see that gate's own "re-check immediately before
delivery" comment a few paragraphs below) -- so that path can itself check
against a reading that is tens of seconds old by the time the checked text
actually ships. `offer_message`'s fresh-read fix does not retroactively
close that older path's narrower staleness window; a fresh re-fetch
immediately before delivery in `_outreach_once` too is a real, separate
follow-up, not done here.

NAMES THE CHANNEL NOW, NOT JUST "A CHANNEL" (2026-09-07). Root-caused live:
Orion sent Juniper an unprompted message naming a specific internal channel
("harness_closure prediction error") that was never in the context it was
given and had read 0.0/NULL for the prior 24h. The real driver that tick WAS
`sustained_load_pressure` (`node:athena`, a real 7-reading run), but this
prompt used to say only "somewhere in your field state... a channel" --
`orion.field.significance` computed the winning channel/node identity and
then discarded it before it ever reached here. The generation model asked
to speak from that intentional gap filled it with a plausible, wrong,
real-sounding invented name instead of an honest "something". The fix is
entirely upstream (`orion.field.significance.SustainedLoadReading`,
threaded through `TensionTriggerReason`) -- `build_outreach_prompt` below
now names the real channel/node when identity is present and keeps the old
honest "somewhere" wording only for the cases identity genuinely is not
available (a pre-migration row, or a quiet tick). No text-scanning guard was
added on the generated message; the fix is not discarding real identity
that already exists, not policing what the model does with what it is
given.

THROUGH THE REAL UNIFIED TURN, NOT A LOOKALIKE (2026-08-19). Generation used
to call ``CortexGatewayClient.chat()`` directly -- a bare bus RPC to
``orion-cortex-gateway`` that never touched ``orion-harness-governor`` at
all: no fcc motor, no substrate appraisal/reflect/voice finalize beats, no
post-turn learning closure, no audit artifact, and (root-caused live,
2026-08-19) a verb-less default (``chat_general``) whose hidden
``synthesize_chat_stance_brief`` pre-step sent a 15.7k-char internal system
prompt while requesting 8000 completion tokens on the ``quick`` route with
no larger fallback lane configured -- overflowing context on every single
attempt. Juniper's call once this was traced: outreach should go through
``orion.hub.turn_orchestrator.execute_unified_turn`` -- the SAME function
``websocket_handler.py`` calls for a real ``client_mode == "orion"`` turn --
not a cheaper substitute, "if orion is going to reach out, it needs to be
real."

This is a bigger change than swapping which client generates text.
``execute_unified_turn`` starts with a real ``emit_observation()`` call (the
outreach prompt is recorded into Orion's own observation stream, same as
anything Juniper says) and a real ``ThoughtClient.react()`` stance
evaluation that can ``defer``/``refuse`` the turn -- there is no shallower
entry point: ``HarnessRunRequestV1`` requires a ``thought_event``, so
reaching the harness governor at all means going through Thought first.
Accepted deliberately: Thought's own defer/refuse is now the honest
"something else is happening, don't interrupt" signal for an unsolicited
turn, not just an infrastructure-availability check.

``payload={"no_write": True, ...}`` suppresses ONLY ``execute_unified_turn``'s
own chat-history persistence (``_publish_unified_turn_chat_history``) --
this module's own three delivery rails below (unchanged) remain the sole
persistence path, so an outreach turn keeps its ``endogenous_outreach`` tag
and ``unsolicited`` client_meta instead of landing as an untagged duplicate
row next to whatever real persistence the governor would otherwise do.
Permissions are NOT payload-driven here: ``execute_unified_turn`` hard-codes
every unified turn's ``ContextExecPermissionV1`` to read-only (write_*/
mutate_runtime/network_enabled/shell_enabled all default ``False``) --
stricter than the old direct-call path's own
``tool_execution_policy``/``action_execution_policy`` options ever were, so
nothing new to pin here.

Not carried over: ``continuity_messages`` (the per-connection UI history
buffer real turns build from ``websocket_handler.py``'s own ``history``
list) -- outreach has no live browser turn to build one from.
``build_outreach_prompt`` already folds real recent turns into the prompt
TEXT itself via ``_fetch_recent_turns`` (unchanged), so this is a narrower,
not an absent, substitute.

``llm_route``/``HUB_ENDOGENOUS_OUTREACH_LLM_ROUTE`` were removed 2026-08-19
for the reason stated then: route selection was not Hub's decision to make,
it was whatever the harness governor picked for a real turn, identically.
That is SUPERSEDED by the section below -- outreach's own delivery turn now
carries a real, bounded lane PREFERENCE again, for a different reason than
the old key existed for (this was never a return to "outreach picks an
arbitrary route"; see that section for what actually changed and why the
2026-08-19 reasoning above still holds for everything else about this path).

AGENT LANE FOR OUTREACH'S OWN DELIVERY, BOUNDED FALLBACK (2026-09-08).
Root-caused live: outreach's ``ThoughtClient.react()`` stance-evaluation
call (the first real step inside ``execute_unified_turn``, run by every
unified turn including this one) is hardcoded to the single-slot "chat"
llama.cpp lane
(``services/orion-cortex-exec/app/executor.py``'s
``_default_llm_route_for_step``) with no fallback -- and that lane is the
SAME one a real, typed-in Juniper turn uses. Live logs (2026-09-08) showed
it failing repeatedly with the gateway's own timeout string
(``"[Error: llamacpp timed out after waiting]"``) landing in the response
text as if it were real content, because the chat lane's one slot was busy
when the request arrived; one fully-traced failure was itself an
outreach-triggered turn. Meanwhile ``scripts/curiosity_investigation.py``'s
own deep-investigation compute already moved to a separate agent-lane GPU
worker (PR #2067) with its own independent harness-governor dispatch queue
(``feat(harness-governor): split chat/agent compute lanes``, 2026-09-07),
proven live and safe.

This section makes outreach's OWN delivery turn prefer that same agent
lane instead of contending with a live Juniper turn for the chat lane's one
slot -- nothing about the turn's generation quality, permissions, or
stance-gating changes; it is still the exact same ``execute_unified_turn``
pipeline described above. But the agent lane is ALSO single-slot, and
curiosity's own investigations can hold it for up to ~40 minutes -- so
outreach cannot simply switch lanes, it needs precedence with a bound:

  1. First attempt: agent-lane routing (``fcc_model_label`` for the
     ``HarnessGovernorClient.run()`` dispatch, and a new
     ``StanceReactRequestV1.llm_route`` field so stance_react's own gateway
     call follows the same preference -- see that field's own docstring for
     why it had to be added; ``fcc_model_label`` alone only ever steered the
     harness dispatch, never stance_react), bounded by the short
     ``HUB_ENDOGENOUS_OUTREACH_AGENT_LANE_TIMEOUT_SEC``
     (``self.agent_lane_timeout_sec``).
  2. On ANY failure of attempt 1 (not just a timeout -- widened after
     2026-09-08 review found a narrower condition left agent-lane-specific
     failure shapes like context_overflow undelivered for the whole tick):
     a SECOND, independent attempt runs on a FRESH correlation_id, with no
     route override (falls through to the existing hardcoded chat-lane
     default) and the module's full ``self.timeout_sec`` budget. The
     message is never silently dropped for an agent-lane-specific reason --
     see ``_generate()``'s own docstring for the exact precedence and why a
     fresh correlation_id means a late reply on the abandoned attempt's own
     reply channel is orphaned, not delivered twice. On a literal timeout
     specifically, the abandoned attempt is ALSO cancelled best-effort
     (``HarnessGovernorClient.cancel()``) -- but that only reaches a run
     that already got past stance_react into the harness governor's own
     dispatch; orion-thought (which owns stance_react, the pipeline's
     FIRST step and the most likely place a busy agent lane actually
     blocks) has no cancel listener at all, confirmed live in review. See
     ``_cancel_abandoned_attempt``'s own docstring for the full account --
     this is a real, not-yet-closed gap, not a solved problem.
  3. Curiosity's own investigation is never preempted or cancelled by this
     -- this section only ever touches outreach's own dispatch.

Delivery (all three already existed before this module; none are new rails):

  1. In-process fan-out to every connected Hub websocket's outbound queue
     (``websocket_handler.drain_queue``) as ``{"kind": "orion_outreach"}``,
     which the frontend renders as a normal Orion chat bubble.
  2. ``chat.history.message.v1`` on the bus with ``role="assistant"``
     (``chat_history.publish_chat_history``), persisted by orion-sql-writer.
     NOTE: this makes the outreach durable *as data* only. Hub's frontend has
     no conversation-restore fetch at all, so a reload does not bring the
     bubble back -- rail 3 is what a returning browser actually sees. Giving
     the UI a real restore path is a separate piece of work.
  3. ``HubNotificationEvent`` on ``NOTIFY_IN_APP_CHANNEL`` so the outreach is
     visible even with no browser open.

Single-process assumption: rail 1 is in-process. Hub runs one uvicorn worker
(``Dockerfile`` CMD has no ``--workers``); if that ever changes, rail 1 must
move onto the bus like rails 2 and 3 already are.

Safety posture — this must never disturb a real turn:

  * Gated on ``HUB_ENDOGENOUS_OUTREACH_ENABLED`` (on in ``.env_example`` and the
    live ``.env``; the settings Field default stays ``False`` so an absent key
    fails closed). ``force`` on the debug endpoint does not override this gate.
  * Blocked while any connection is processing an inbound message, re-checked
    immediately before delivery (generation takes seconds; a turn can start
    inside that window).
  * Quiet hours, per-day cap, and a minimum cooldown between outreaches, all on
    an explicitly configured timezone rather than the container's.
  * Generation is read-only by construction, not by an option this module
    sets: ``execute_unified_turn`` hard-codes every unified turn's
    ``ContextExecPermissionV1`` with every write/mutate/network/shell flag
    at its safe ``False`` default, so an unsupervised tick cannot execute
    tools or actions -- true for real turns too, not a special carve-out
    for outreach.
  * Empty generated text is dropped, never shipped as a placeholder
    (AGENTS.md §0A, "no empty-shell cognition").
  * Every failure is swallowed and logged; the loop survives and no chat turn,
    websocket, or bus consumer is affected.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from orion.cognition.cortex_payload_extract import looks_like_error_text
from orion.temporal_self.attach_states import LEFT_OUT_STATES, UNSHOWN_RECORD_STATES
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.rest_mode.state import LLM_HOST
from orion.rest_mode.store import RestReader
from orion.schemas.notify import HubNotificationEvent
from orion.schemas.said import speaker_is_juniper_sql, words_are_junipers_sql
from orion.schemas.thought import TURN_REFUSED_PREFIX, refused_error
from orion.situational.perception_reader import fetch_presence, fetch_room_visits, presence_fragment
from orion.regulation.arousal_view import AROUSAL_STRAINED_REASON
from scripts.arousal_reader import ArousalReader
# Patch D decision-row reasons (scripts/outreach_bind.py): the body economy held this want; or a
# second check raced on a want another check is already composing.
from scripts.outreach_bind import DUPLICATE_REASON as DUPLICATE_ECONOMY_REASON
from scripts.outreach_bind import HELD_REASON as ECONOMY_HELD_REASON
from scripts.outreach_bind import TICK_KEY
from scripts.outreach_door_policy import (
    ALREADY_TOLD_LOOKBACK_DAYS,
    ALREADY_TOLD_REASON,
    NO_WHY_JUNIPER_REASON,
    WHY_JUNIPER_INSTRUCTION,
    daydream_content_id,
    split_why_juniper,
)
from scripts.outreach_choice import ORION_DECLINED_REASON
from scripts.rest_drive_reader import RestDriveReader
from scripts.strain_report import (
    STRAIN_REPORT_INTENT_REASON,
    STRAIN_REPORT_SOURCE,
    StrainReportHistory,
    build_strain_report_prompt,
    episode_key,
    fetch_open_strain_arc,
    render_record,
    strain_report_block,
    strain_report_facts,
)
from scripts.personality_cue_reader import cue_status, read_personality_cue
from scripts.outreach_vocabulary import (
    find_ungrounded_signal_mentions,
    grounded_signal_names,
)

logger = logging.getLogger("orion-hub.endogenous_outreach")

OUTREACH_KIND = "orion_outreach"
OUTREACH_TAG = "endogenous_outreach"
OUTREACH_EVENT_KIND = "hub.endogenous_outreach.v1"

# Bounds on what gets stuffed into the generation prompt. These are prompt-size
# guards, not cognition policy.
_MAX_RECENT_TURNS = 3
_MAX_TURN_CHARS = 400
# `_gather_context(daydream=...)` default: the fire gate did not peek, so read it here.
_NOT_PEEKED = object()

# --- Reverie daydream (the visual chain's generated-image caption) ---
# `reverie_visual_chain` gets one row roughly every 600s from orion-thought's
# visual chain worker: Orion generates an image from whatever it is currently
# thinking/noticing/remembering, then captions what it sees. That caption is
# the closest thing Orion has to a report of an actual daydream, and unlike
# `substrate_reverie_thought.interpretation` (which narrates coalition
# telemetry in telemetry's own vocabulary) it is not more of the same
# instrument reading.
#
# ONE caption, not a list, and that is a measured decision rather than a
# conservative default. The first version of this lane shipped the last 3
# *distinct* captions, de-duplicated by Jaccard token overlap. Checked
# against all 328 live rows (2026-08-28) that mechanism does not work and no
# threshold fixes it:
#   * Consecutive captions re-describe ONE image, so they differ mostly in
#     LENGTH. Jaccard divides by the union, so a long/short pair of the same
#     picture scores LOW (measured live: two 17th-century celestial maps at
#     0.150, under a 0.200 threshold -- both would have rendered).
#   * The containment coefficient, which corrects that bias, was measured
#     too and is worse: at 0.4 it surfaced three map captions.
#   * Eyeballing sampled (newest, next-distinct) pairs across the corpus,
#     BOTH variants returned obvious duplicates (two Roman aqueducts; two
#     17th-century star charts).
# The producer already knows about this: `visual_chain.py`'s Patch 4 exists
# because Juniper reported "still doing the same images of Roman aqueducts,
# no change" on 2026-08-27, and `prior_description` continuity had locked
# onto one visual attractor for 10+ runs. Presenting "your last 3 daydreams"
# over a corpus that lands on attractors is a claim the data cannot support
# (AGENTS.md §0A). The newest usable caption needs no such claim.
#
# `chain_json.continuity_streak`/`continuity_reset` were evaluated as a
# ready-made theme boundary and rejected: live they run a rigid `3 2 1 0`
# period-4 cycle, because `resolve_visual_chain_continuity` forces a reset
# every `visual_chain_continuity_max_runs` runs unconditionally. That is a
# mechanical cap, not a signal that the imagery changed.
#
# Deliberately NOT read from that table (confirmed degenerate live over all
# rows since the chain went live on 2026-08-25 -- re-measure with the eval
# rather than trusting a count written here; the table grows ~6 rows/hour):
#   * `theme_key`       -- NULL on every row (`count(theme_key) = 0`); the
#                          producer never sets it.
#   * `ema_salience`    -- exactly 0.000 on every row
#   * `terminal_reason` -- 'max_steps' on every row
# Those three carry no information today, so nothing here is built on them.
_MAX_DAYDREAM_CHARS = 200
_MIN_DAYDREAM_CHARS = 40
# 12h. Wider than the curiosity window on purpose: a daydream is background
# colour, not a fresh alert, and the chain only produces ~6 captions an hour.
_DAYDREAM_MAX_AGE_SEC = 43200.0
# Rows scanned looking for the newest USABLE caption. Only the newest is
# rendered, but ~3% of live rows are unusable (see `_looks_like_daydream_
# prose`) and the caption can be SQL NULL on a captioner failure (~10% live),
# so a scan of 1 would silently blank the lane. 12 covers ~2h of cadence.
_DAYDREAM_SCAN_LIMIT = 12

# Sentence boundary usable as a truncation point: a period followed by
# whitespace, NOT preceded by a digit (that shape is a markdown enumerator,
# not the end of a sentence). See `_clean_daydream`.
_DAYDREAM_SENTENCE_END_RE = re.compile(r"(?<![0-9])\.\s")
# Caption boilerplate, stripped so the prompt reads as imagery rather than as
# a captioning model's output format. Prefix-only, never a rewrite.
_DAYDREAM_PREFIX_RE = re.compile(
    r"^the image (?:depicts|shows|features|appears to (?:be|show)|is)\s*", re.IGNORECASE
)
# The vision model sometimes answers with raw grounding output instead of a
# description -- `objects(103,419),(554,604), people(234,492),(274,554)`,
# `bridge(269,261),(879,661)`, and in one live row the prompt's own
# instruction text echoed back with coordinates attached. A coordinate pair
# is that mode's signature. It would also reject a caption legitimately
# containing a parenthesised number pair -- a thousands separator, a date
# range -- which has never occurred in 300 live rows; the fail-closed
# direction costs one skipped caption, so the regex stays blunt.
_DAYDREAM_DETECTOR_OUTPUT_RE = re.compile(r"\(\s*\d+\s*,\s*\d+\s*\)")
# Start of a structured list the captioner appended to its own prose. Live
# 2026-08-28, 12 of 290 rendered captions (4.1%) carried the vision prompt's
# own instruction text echoed back with an enumerated breakdown attached:
#   "a spiral galaxy. Directly visible objects and people include:
#    1. **Galaxy**: The central circular structure..."
# The prose BEFORE that boundary is genuinely good, so the tail is cut rather
# than the whole caption dropped -- and when nothing usable precedes the list,
# the length/prose checks reject what is left. Matching the markers (literal
# `**`, or a colon followed by an enumerator) rather than the instruction
# wording, which is the captioner's to change.
_DAYDREAM_LIST_START_RE = re.compile(r"\*\*|:\s*\d+[.)]\s")
# Four consecutive alphabetic words -- the cheapest test for "this is a
# sentence, not a tag dump". Rejects bare enumerations the coordinate test
# misses (`1. Sun 2. Mercury 3. Venus ...`, `two trees, lake, reflection,
# purple sky`). Measured over the whole live corpus on 2026-08-28: every
# rejection was genuinely unusable, no false positives. Re-measure with
# `pytest services/orion-hub/evals` rather than trusting a count written here.
_DAYDREAM_PROSE_RE = re.compile(r"(?:[A-Za-z][A-Za-z'\-]*\s+){3}[A-Za-z]")
# A caption that addresses a reader is not a description of Orion's own
# image. Live 2026-08-28, exactly one row: "The graph you provided is
# a phase diagram..." -- the captioner was addressed conversationally and
# answered in kind. Rendering that verbatim under "That is yours, not
# something Juniper showed you" produces the precise failure the ownership
# sentence exists to prevent, so the framing is not asked to out-argue the
# text; the text is dropped.
#
# The asymmetry justifies a blunt pronoun test: a false positive costs one
# skipped caption out of `_DAYDREAM_SCAN_LIMIT` scanned rows, while a false
# negative has Orion thank Juniper for a picture she never sent. Measured
# over the whole live corpus on 2026-08-28: 1 match, no false positives.
_DAYDREAM_SECOND_PERSON_RE = re.compile(r"\b(?:you|your|yours|you're)\b", re.IGNORECASE)


def _source_ref() -> ServiceRef:
    """Producer identity from hub settings, with an import-safe fallback.

    Hub settings need the full operator env, so bare test processes fall back
    to defaults.
    """
    try:
        from scripts.settings import settings

        return ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION, node=settings.NODE_NAME)
    except Exception:
        return ServiceRef(name="hub", version="0.3.0", node="athena")


# --------------------------------------------------------------------------
# Gates (pure — unit-testable without a bus, a cortex, or a clock)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OutreachGateInputs:
    enabled: bool
    turn_in_flight: bool
    local_hour: int
    quiet_start_hour: int
    quiet_end_hour: int
    seconds_since_last_outreach: Optional[float]
    min_cooldown_sec: float
    sent_today: int
    daily_cap: int
    # Seconds since Juniper's last saved message (chat_history_log, any session), or None when
    # unknown. Read from Postgres, not Hub memory, so a Hub restart cannot make her look absent
    # (2026-10-09: outreach fired 15 s after a restart, mid-conversation).
    seconds_since_juniper_spoke: Optional[float] = None
    recent_chat_sec: float = 0.0
    # The rest drive (scripts/rest_drive_reader.py): the longer cooldown kept
    # while Orion is tired, or None when not `due`, unknown, or switched off --
    # None is exactly the behaviour before the drive existed. The cap, quiet
    # hours, recent_chat and turn_in_flight never read it.
    rest_drive_cooldown_sec: Optional[float] = None
    # Arousal (scripts/arousal_reader.py, Temporal Self R3 reader 7): a fresh "engaged" /
    # "idle" / "strained", or None when unknown or the flag is off -- None is exactly the
    # behaviour before arousal existed. Only `strained` acts: it refuses a background
    # outreach after every other gate has passed. Quiet hours, turn-in-flight, recent_chat,
    # the cap and Door-A never read it.
    arousal_level: Optional[str] = None


REST_DRIVE_BLOCK_REASON = "rest_drive_cooldown"
# Body economy Patch D (scripts/outreach_bind.py): the binding verdict of the tick's want, copied into
# every decision row the tick records after its compose point (``result_json.economy``). A ContextVar,
# not instance state: it belongs to the one maybe_outreach call (its task), never to a concurrent door.
_TICK_ECONOMY: "contextvars.ContextVar[Optional[Dict[str, Any]]]" = contextvars.ContextVar(
    "endogenous_outreach_tick_economy", default=None)
# Body economy shadow bids: a strain-held tick re-bids at most once per this many seconds (or per
# the outreach cooldown, if longer). See EndogenousOutreach._strain_shadow_bid_due.
STRAIN_SHADOW_BID_MIN_WINDOW_SEC = 600.0


def in_quiet_hours(local_hour: int, start_hour: int, end_hour: int) -> bool:
    """True inside [start, end). ``start == end`` or either < 0 disables."""
    if start_hour < 0 or end_hour < 0 or start_hour == end_hour:
        return False
    if start_hour < end_hour:
        return start_hour <= local_hour < end_hour
    # Wraps midnight, e.g. 23 -> 8.
    return local_hour >= start_hour or local_hour < end_hour


# Quiet hours / daily cap / cooldown bound the *background* endogenous tick.
# Curiosity Door-A (a finished run that asked to share) opts out via
# `skip_schedule_gates` -- Juniper 2026-09-22: if Orion burned a run and has
# something to say, let them say it. `turn_in_flight` and `disabled` stay.


def outreach_block_reason(
    inp: OutreachGateInputs, *, skip_schedule_gates: bool = False, skip_rate_gates: bool = False
) -> Optional[str]:
    """First reason this tick must not reach out, or None if it may.

    Order is deliberate: cheapest/most-absolute first, so the status endpoint
    reports the most informative single reason rather than an arbitrary one.

    ``skip_schedule_gates`` (Door-A): ignore quiet hours, recent chat, cooldown,
    rest drive and arousal. Still blocks on disabled / turn_in_flight / daily cap.

    ``skip_rate_gates`` (reading findings, office visits): ignore the per-door
    pacing gates -- cooldown, rest-drive cooldown. The gates that protect
    Juniper's moment stay: disabled, turn_in_flight, recent_chat, quiet hours,
    and arousal ``strained``.

    The daily cap holds for every door (one attention budget, 2026-11-10): it is
    ``orion.physiology.attention_pacing.JUNIPER_DAILY_CAP``, the same line the
    body prices on attention:juniper.
    """
    if not inp.enabled:
        return "disabled"
    if inp.turn_in_flight:
        return "turn_in_flight"
    if (
        inp.recent_chat_sec > 0
        and inp.seconds_since_juniper_spoke is not None
        and inp.seconds_since_juniper_spoke < inp.recent_chat_sec
        and not skip_schedule_gates
    ):
        return "recent_chat"
    if in_quiet_hours(inp.local_hour, inp.quiet_start_hour, inp.quiet_end_hour):
        if not skip_schedule_gates:
            return "quiet_hours"
    # One attention budget (2026-11-10): the daily cap holds for EVERY door. Neither skip flag skips it.
    if inp.daily_cap >= 0 and inp.sent_today >= inp.daily_cap:
        return "daily_cap"
    if (
        inp.seconds_since_last_outreach is not None
        and inp.seconds_since_last_outreach < inp.min_cooldown_sec
    ):
        if not (skip_schedule_gates or skip_rate_gates):
            return "cooldown"
    # After `cooldown`, so it names only the stretch tiredness added. A
    # schedule gate: Door-A (a finished curiosity run with something to say)
    # skips it like the plain cooldown.
    if (
        inp.rest_drive_cooldown_sec is not None
        and inp.seconds_since_last_outreach is not None
        and inp.seconds_since_last_outreach < inp.rest_drive_cooldown_sec
        and not (skip_schedule_gates or skip_rate_gates)
    ):
        return REST_DRIVE_BLOCK_REASON
    # Last, so it names only what arousal held. A schedule gate: Door-A (a finished
    # curiosity run with something to say) skips it like the cooldown.
    if inp.arousal_level == "strained" and not skip_schedule_gates:
        return AROUSAL_STRAINED_REASON
    return None


# --------------------------------------------------------------------------
# Grounding context (best-effort reads; never raise)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OutreachContext:
    curiosity_summaries: List[str]
    recent_turns: List[Tuple[str, str]]  # (role, text)
    presence: Optional[Dict[str, Any]]
    # The real reason this tick fired, when it fired for a real one -- see
    # scripts.tension_outreach_trigger. None on a `force=True` debug trigger,
    # which has no organic reason. Typed loosely (not imported at module
    # level) to match this file's existing lazy-import convention for
    # cross-Hub-module dependencies (curiosity_hint, hub_presence below).
    tension_reason: Optional["TensionTriggerReason"] = None  # noqa: F821
    # Camera-derived, distinct from `presence` above (that's chat liveness --
    # substrate_hub_presence). This is substrate_embodied_presence, the same
    # row orion-cortex-exec's own situation brief reads via
    # orion.situational.perception_reader.fetch_presence -- see design doc
    # section 6.3, "the thinnest patch here." Enrichment only, deliberately
    # NOT part of is_empty() below: an empty room with nothing else happening
    # must never be a reason to interrupt Juniper on its own.
    embodied_presence: Optional[Dict[str, Any]] = None
    # (age_sec, caption) or (age_sec, caption, artifact_sha256) for the newest
    # usable reverie diffusion, or None -- see `_fetch_current_daydream`.
    # A 2-tuple still works: the sha is optional. Enrichment only, and for the
    # same reason `embodied_presence` above is: having been daydreaming is never
    # on its own a reason to interrupt Juniper, so this is deliberately NOT part
    # of `is_empty()`.
    daydream: Optional[Tuple] = None
    # Stable id of the daydream caption (``outreach_door_policy.daydream_content_id``), for the
    # "already said" ledger (door policy, 2026-11-10). "" when there is no daydream.
    daydream_id: str = ""
    # Live open :Prior claim previews from Orion's worldview graph (same
    # graph curiosity_investigation reads). Talkable content: a prior alone
    # is enough to build a prompt and enough to fire outreach. See
    # `has_talkable_content`. The tick no longer fills it (door policy, 2026-11-10).
    open_prior_previews: List[str] = field(default_factory=list)
    # Parallel to open_prior_previews / curiosity_summaries — durable IDs for
    # the decision-log ledger (novelty / cluster measurement). Same length
    # and order as the text lists; empty string when a row had no id.
    # Curiosity uses a content-stable key (source + focal refs / summary hash),
    # NOT FrontierInvocationSignalV1.signal_id (reminted every curiosity tick).
    open_prior_ids: List[str] = field(default_factory=list)
    curiosity_content_ids: List[str] = field(default_factory=list)
    # Orion's running situation (orion:situation:latest, the situation.update graph): where
    # Juniper is and which away-facts have ended. Enrichment only (not in is_empty()); it is
    # what stops a two-day-old "I'm in [trip city]" turn from reading as tonight.
    situation: Optional[Dict[str, Any]] = None
    # Why the situation block is or isn't there ("ok", "no_key", "bus_not_connected", "error:...").
    situation_status: Optional[str] = None
    # Orion's personality read-back (orion.personality.cue, spec rev 2): what Orion keeps coming
    # back to, in Orion's own words -- a record, not an instruction. "" when skipped. Enrichment
    # only (not in is_empty()): it is never on its own a reason to speak.
    personality_cue: str = ""
    # Which graph nodes the rendered cue named, and why it was skipped (for grounding_summary).
    personality_cue_ids: List[str] = field(default_factory=list)
    personality_cue_skip: Optional[str] = None

    def is_empty(self) -> bool:
        # The daydream counts (door policy, 2026-11-10): with the prior and curiosity lanes gone
        # it is the tick's own material, and `has_talkable_content` already treated it as a topic.
        return (
            not self.curiosity_summaries
            and not self.recent_turns
            and self.tension_reason is None
            and not self.open_prior_previews
            and self.daydream is None
        )


def outreach_retrieval_query(ctx: OutreachContext) -> Optional[str]:
    """What recall searches for on an outreach turn: the talkable content Orion is
    about to speak about (open priors, curiosity summaries, daydream -- the same
    things `has_talkable_content` gates on), not the whole self-authored prompt.

    None when there is none (a forced tension-only tick): recall then condenses
    the prompt itself. Recall retrieval design phase 3, PR #2423 review.
    """
    from orion.cognition.recall_query import cap_retrieval_query

    parts = [str(p) for p in ctx.open_prior_previews] + [str(c) for c in ctx.curiosity_summaries]
    if ctx.daydream:
        parts.append(str(ctx.daydream[1]))
    parts = [" ".join(p.split()) for p in parts]
    return cap_retrieval_query("; ".join(p for p in parts if p))


def has_talkable_content(ctx: OutreachContext) -> bool:
    """True when the context has something meaningful to speak *about*.

    Distinct from `is_empty()`: tension alone is enough to *build* a prompt
    (a change happened), but not enough to *send* one -- a short body-spark
    without an open prior, curiosity evidence, or daydream is a twitch, not
    a topic. Recent chat turns are continuity, not content, so they do not
    count here.

    Callers that enforce novelty must pass a context already filtered by
    ``apply_content_novelty`` so these lists only contain unused IDs.
    """
    return bool(ctx.open_prior_previews or ctx.curiosity_summaries or ctx.daydream)


# Lookback for "already said" membership. Matches the measure script's 7d
# repeat-content window. Not env-keyed yet -- dial after live evidence.
CONTENT_NOVELTY_LOOKBACK_DAYS = 7


def filter_novel_pairs(
    ids: List[str],
    texts: List[str],
    *,
    used: set,
) -> Tuple[List[str], List[str]]:
    """Keep parallel (id, text) pairs that are still novel.

    Empty ids are kept (cannot prove prior use -- fail-open on missing
    identity, same direction as a broken ledger read). Non-empty ids in
    ``used`` are dropped.

    If ``ids`` is shorter than ``texts`` (legacy stubs / gather gaps), missing
    ids pad as ``""`` so a summary without an id is not silently discarded.
    """
    keep_ids: List[str] = []
    keep_texts: List[str] = []
    for i, text in enumerate(texts):
        raw = ids[i] if i < len(ids) else ""
        key = str(raw or "").strip()
        if key and key in used:
            continue
        keep_ids.append(str(raw or ""))
        keep_texts.append(text)
    return keep_ids, keep_texts


def apply_content_novelty(
    ctx: OutreachContext,
    *,
    used_prior_ids: set,
    used_curiosity_ids: set,
    used_daydream_ids: Optional[set] = None,
) -> OutreachContext:
    """Return a copy of ``ctx`` with already-said prior/curiosity rows removed.

    A daydream whose id is in ``used_daydream_ids`` is removed too (door policy, 2026-11-10): a
    sent tick already spoke from that picture."""
    prior_ids, prior_previews = filter_novel_pairs(
        list(ctx.open_prior_ids),
        list(ctx.open_prior_previews),
        used=used_prior_ids,
    )
    curiosity_ids, curiosity_summaries = filter_novel_pairs(
        list(ctx.curiosity_content_ids),
        list(ctx.curiosity_summaries),
        used=used_curiosity_ids,
    )
    # dataclasses.replace, not a field-by-field rebuild: the rebuild silently dropped every field
    # it did not list. Live 2026-10-09: it dropped `situation`, so every non-forced outreach went
    # out without the "Where Juniper is right now" block (5/5 that day).
    daydream_used = bool(ctx.daydream_id) and ctx.daydream_id in (used_daydream_ids or set())
    return replace(
        ctx,
        daydream=None if daydream_used else ctx.daydream,
        daydream_id="" if daydream_used else ctx.daydream_id,
        curiosity_summaries=curiosity_summaries,
        curiosity_content_ids=curiosity_ids,
        recent_turns=list(ctx.recent_turns),
        open_prior_previews=prior_previews,
        open_prior_ids=prior_ids,
    )


def _fetch_embodied_presence() -> Optional[Dict[str, Any]]:
    """Current `substrate_embodied_presence` snapshot for the configured
    camera stream, or None -- reuses `orion.situational.perception_reader.
    fetch_presence`, the same reader orion-cortex-exec's own situation
    brief already uses (design doc section 5: "reuse what's built, don't
    build a new one"). That module's own fail-open contract already
    degrades a DB error to None rather than raising; nothing extra to add
    here except naming the stream_id.

    Passes this tick's own shared `pg_engine` (review finding, 2026-08-25):
    `fetch_presence` would otherwise open its own second connection pool
    against the identical database `pg_engine.py` was purpose-built to stop
    `_fetch_recent_turns`/`tension_outreach_trigger` from duplicating.
    """
    # scripts.settings/scripts.pg_engine are lazily imported here, not at
    # module top -- same reasoning as this file's own `_source_ref()`: full
    # hub settings need the real operator env, and a bare test process
    # shouldn't have to provide it just to import this module.
    from scripts.pg_engine import get_engine
    from scripts.settings import settings

    # No getattr fallback -- ENDOGENOUS_OUTREACH_PERCEPTION_STREAM_ID is a
    # real pydantic Field with its own default (app/settings.py); a genuine
    # Settings instance always has it, so `str(settings.X)` is the single
    # source of truth for that default rather than a second copy here.
    stream_id = str(settings.ENDOGENOUS_OUTREACH_PERCEPTION_STREAM_ID)
    presence = fetch_presence(stream_id, engine=get_engine())
    if presence and presence.get("state") in ("present", "recent"):
        # Who it is, in the same words as the situation brief (orion/vision/room_visit.py).
        visit = (fetch_room_visits(engine=get_engine()) or {}).get(stream_id)
        return {**presence, "visit": visit} if visit is not None else presence
    return presence


def _looks_like_daydream_prose(text: str) -> bool:
    """True when a caption is a description rather than model debris.

    Load-bearing, not hygiene: only ONE caption reaches the prompt, so an
    unusable newest row is not diluted by neighbours -- it would be the whole
    lane. All three rejects (grounding output, second-person address, tag
    dumps) are producer bugs worth fixing upstream
    (`services/orion-thought/app/visual_chain.py`); this is the consumer-side
    guard, not the fix.
    """
    return bool(
        text
        and not _DAYDREAM_DETECTOR_OUTPUT_RE.search(text)
        and not _DAYDREAM_SECOND_PERSON_RE.search(text)
        and _DAYDREAM_PROSE_RE.search(text)
    )


def _strip_appended_list(text: str) -> str:
    """Drop a structured list the captioner appended after its own prose.

    Returns the prose up to the last sentence boundary before the list
    starts, or "" when the caption is a list with no prose in front of it
    (the caller's length/prose checks would reject that anyway; returning ""
    here just makes the reason explicit).

    Live effect, 2026-08-28: 14 of 300 captions changed, the usable rate
    moved 96.7% -> 94.7%, and every instruction echo, literal `**`, and
    dangling enumerator left the rendered output.
    """
    match = _DAYDREAM_LIST_START_RE.search(text)
    if not match:
        return text
    cut = -1
    for boundary in _DAYDREAM_SENTENCE_END_RE.finditer(text[: match.start()]):
        cut = boundary.start()
    return text[: cut + 1] if cut >= 0 else ""


def _clean_daydream(raw: Any) -> str:
    """Collapse a caption to one prompt-sized line, or "" if unusable.

    The whitespace collapse is an INJECTION GUARD, not only prompt-shape
    hygiene: this is model-generated text interpolated into a prompt, and
    flattening newlines is what stops a caption from forging a new prompt
    line or a fake section header. Do not relax it. (`test_clean_daydream_
    collapses_newlines_and_strips_caption_boilerplate` pins it.)

    Captions genuinely arrive multi-line -- the captioner sometimes emits a
    markdown list -- so this is exercised on real data, not defensively.
    Truncation prefers the last sentence boundary inside the budget so a line
    does not end mid-clause; live, truncation is the COMMON path (median raw
    caption is 350 chars against a 200-char budget), not an edge case.
    """
    text = re.sub(r"\s+", " ", str(raw or "")).strip()
    text = _DAYDREAM_PREFIX_RE.sub("", text).strip()
    text = _strip_appended_list(text)
    if len(text) < _MIN_DAYDREAM_CHARS or not _looks_like_daydream_prose(text):
        return ""
    if len(text) > _MAX_DAYDREAM_CHARS:
        # Scan one char past the budget: `_DAYDREAM_SENTENCE_END_RE` needs the
        # period AND the following space, so a `head` of exactly the budget can
        # never match a sentence ending at its last index -- that caption would
        # fall to the ellipsis branch instead of cutting cleanly.
        head = text[: _MAX_DAYDREAM_CHARS + 1]
        # Latest sentence boundary that still leaves a real line behind. An
        # early first period would otherwise truncate far harder than the
        # char budget asks for, so fall back to an ellipsis instead.
        #
        # `_DAYDREAM_SENTENCE_END_RE` skips a period preceded by a digit --
        # captions routinely continue into a markdown list ("The visible
        # objects include: 1. **Sun**: ..."), and a naive rfind(". ") cuts
        # at the enumerator, leaving the live-verified dangling tail
        # "The visible objects include: 1." (confirmed 2026-08-28).
        cut = -1
        for match in _DAYDREAM_SENTENCE_END_RE.finditer(head):
            if match.start() + 1 >= _MIN_DAYDREAM_CHARS:
                cut = match.start()
        # Hard cap on the fallback, in the `[: _MAX - 1] + "\u2026"` form the
        # other prompt lanes use -- `_MAX_DAYDREAM_CHARS` is a hard cap here.
        if cut >= 0:
            text = head[: cut + 1]
        else:
            text = text[: _MAX_DAYDREAM_CHARS - 1].rstrip() + "\u2026"
        # Re-check what actually SHIPS, not only what was validated above
        # (review finding, 2026-08-28): the guard ran on the full caption, so
        # a long row that is a tag dump for its first 200 chars and prose at
        # char 350 passed validation and then rendered the tag dump. No live
        # row does this today; it is one comparison to close permanently.
        if not _looks_like_daydream_prose(text):
            return ""
    return text


def _fetch_current_daydream() -> Optional[Tuple[float, str, str]]:
    """Newest usable reverie caption as (age_sec, caption, sha), or None.

    Raises on a DB failure; the caller's `_safe` wrapper degrades that to
    None, so an unreachable table just means no daydream block in the
    prompt. (This function does NOT swallow its own errors -- unlike
    orion-thought's `persist_reverie_visual_chain`, which does.)

    Reads `reverie_visual_chain` directly rather than going through
    `scripts.reverie_routes._fetch_visual_recent` (existing-mechanism check,
    2026-08-28): that reader is a cursor-paginated operator API returning
    chain rows plus every artifact row per chain, and it opens its own
    engine via `reverie_routes._engine()`. This tick needs one column, no
    pagination, and -- the reason `_fetch_embodied_presence` was already
    changed once -- the tick's own shared `scripts.pg_engine` pool rather
    than a second one.

    Reads `chain_json->>'description'`, NOT the typed `prior_description`
    column, and that is deliberate even though the typed column looks like
    the obvious simplification: `visual_chain.py:527` sets
    `prior_description = description or continuity_fallback`, so on a
    caption-failure row it carries the PREVIOUS run's caption forward and
    would silently re-surface a stale daydream as if it were current.
    `chain_json->>'description'` correctly yields NULL there.

    Two keys of `chain_json` are read: `description` and `artifact_sha256`.
    `created_at` is a real table column, not part of the blob. The hash names
    the painting's bytes; it does not reveal them. The other siblings
    (`context_text`, `self_study_text`, `memory_text`, `prompt`) carry
    Recall-crystallization and self-study seed material and are deliberately
    left alone -- that is a privacy boundary, not an oversight.

    Returns ``(age_sec, caption, sha)``. ``sha`` is "" when the row has no
    64-hex hash. Callers that still carry a 2-tuple keep working: read the
    parts through ``_daydream_parts``.
    """
    from scripts.pg_engine import get_engine

    engine = get_engine()
    if engine is None:
        return None
    from sqlalchemy import text

    with engine.connect() as conn:
        rows = (
            conn.execute(
                text(
                    """
                    SELECT created_at,
                           chain_json->>'description' AS description,
                           chain_json->>'artifact_sha256' AS artifact_sha256
                    FROM reverie_visual_chain
                    WHERE created_at > now() - make_interval(secs => :max_age)
                    ORDER BY created_at DESC LIMIT :lim
                    """
                ),
                {"max_age": _DAYDREAM_MAX_AGE_SEC, "lim": _DAYDREAM_SCAN_LIMIT},
            )
            .mappings()
            .all()
        )

    now = datetime.now(timezone.utc)
    for row in rows:
        caption = _clean_daydream(row.get("description"))
        if not caption:
            continue
        created = row.get("created_at")
        if not isinstance(created, datetime):
            continue
        if created.tzinfo is None:
            # Defensive only: the column is `timestamptz`
            # (`manual_migration_reverie_visual_chain.sql`), so this branch
            # is unreachable today. It assumes UTC, which is what the rest
            # of this module assumes.
            created = created.replace(tzinfo=timezone.utc)
        # Clamp: a row stamped slightly ahead of this container's clock must
        # not render as a negative ("-2 minutes ago") age.
        age = max(0.0, (now - created).total_seconds())
        raw_sha = str(row.get("artifact_sha256") or "").strip().lower()
        sha = raw_sha if _SHA256_RE.fullmatch(raw_sha) else ""
        return age, caption, sha
    return None


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _daydream_parts(daydream: Any) -> Tuple[float, str, str]:
    """(age_sec, caption, sha) from a 2-tuple or a 3-tuple. Sha is "" when absent or not 64 hex."""
    if not daydream:
        return 0.0, "", ""
    age = max(0.0, float(daydream[0]))
    caption = str(daydream[1] or "")
    sha = ""
    if len(daydream) > 2 and daydream[2]:
        raw = str(daydream[2]).strip().lower()
        if _SHA256_RE.fullmatch(raw):
            sha = raw
    return age, caption, sha


def _daydream_painting(ctx: OutreachContext, topic: Any = None) -> Tuple[float, str, str]:
    """(age_sec, caption, sha) of the one painting this message is about, for Orion's look and Juniper's
    view alike. The topic's hash wins. Then the caption is only kept when it describes that same hash."""
    age, caption, sha = _daydream_parts(ctx.daydream)
    named = str(getattr(topic, "artifact_sha256", "") or "")
    if named and named != sha:
        return age, "", named
    return age, caption, sha


def _missing_frame(frame: Any) -> Any:
    from scripts.daydream_frame import FrameResolve

    return FrameResolve(state="missing", sha256=str(getattr(frame, "sha256", "") or ""))


def _frame_if_unstaged(frame: Any, debug: Any) -> Any:
    """Lookup state is not what the turn staged.

    A success debug always carries ``staged_attachment_count``. Above zero is
    a file in the sandbox. Zero, or null, is ``missing``. A failed generate
    carries ``error`` and no count: the turn never produced a frame that
    could stage the file, so that is ``missing`` too. A caller that omits
    both (a test stub) is left as it was. No live success path omits the
    key. The early re-post cap row is a different write and is not touched.
    """
    if frame is None or not getattr(frame, "ref", None):
        return frame
    if not isinstance(debug, dict):
        return frame
    failed = bool(debug.get("error"))
    if "staged_attachment_count" not in debug and not failed:
        return frame
    if "staged_attachment_count" in debug:
        raw = debug["staged_attachment_count"]
        if raw is None:
            count = 0
        else:
            try:
                count = int(raw)
            except (TypeError, ValueError):
                return _missing_frame(frame) if failed else frame
        if count > 0:
            return frame
    return _missing_frame(frame)


def _daydream_is_only_material(ctx: OutreachContext) -> bool:
    """Choice-off: the daydream is the only thing this tick could speak from."""
    return bool(ctx.daydream) and not ctx.open_prior_previews and not ctx.curiosity_summaries


def _sole_daydream_topic(topics: Sequence[Any]) -> Any:
    """The one shown topic, when it is a daydream that names a painting. Else None."""
    if len(topics) != 1:
        return None
    topic = topics[0]
    if getattr(topic, "kind", "") != "daydream":
        return None
    if not getattr(topic, "artifact_sha256", ""):
        return None
    return topic


def _sending_daydream(chosen: Any, topics: Sequence[Any], ctx: OutreachContext) -> bool:
    """True when the message about to go out is about the daydream, not another topic."""
    if chosen is not None:
        return getattr(chosen, "kind", "") == "daydream"
    return not topics and _daydream_is_only_material(ctx)


def _daydream_age_phrase(age_sec: float) -> str:
    """Coarse relative age. Deliberately vague -- the exact minute a daydream
    happened is not a fact worth asserting in Orion's own voice."""
    minutes = age_sec / 60.0
    if minutes < 15:
        return "just now"
    # Explicit half-UP rounding. `round()`/`:.0f` are half-to-EVEN in Python,
    # which makes 25 minutes render as "20" and 35 as "40" -- a surprise
    # worth not shipping into Orion's own voice.
    if minutes < 90:
        return f"about {int(minutes / 10.0 + 0.5) * 10} minutes ago"
    # Pluralised rather than assuming the >=90min gate makes "1 hours"
    # unreachable -- it does today, and that is exactly the kind of coupling
    # that breaks silently when someone lowers the gate.
    hours = int(minutes / 60.0 + 0.5)
    return f"about {hours} hour{'' if hours == 1 else 's'} ago"


def _age_phrase(seconds: float) -> str:
    """How long ago, in words the prompt can lean on ("2 days ago", never a bare timestamp)."""
    s = max(0.0, float(seconds))
    if s < 600:
        return "just now"
    if s < 5400:
        return f"{int(round(s / 60))} minutes ago"
    if s < 129600:
        hours = int(round(s / 3600))
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    days = int(round(s / 86400))
    return f"{days} day{'s' if days != 1 else ''} ago"


# Sources of a message Juniper typed in Hub. Rows with other sources (NULL: dream-cycle and
# Collapse Mirror automation; collapse_mirror_reply) have a prompt but are not her talking now.
_JUNIPER_CHAT_SOURCES = ("hub_orion", "hub_ws", "hub_http")
_JUNIPER_SPOKE_SQL = f"source IN ('hub_orion', 'hub_ws', 'hub_http') AND {speaker_is_juniper_sql()}"
# A row with no prompt is Orion's own line.
_NOT_ANOTHERS_TURN_SQL = f"(COALESCE(btrim(prompt), '') = '' OR {speaker_is_juniper_sql()})"


def _seconds_since_juniper_spoke() -> Optional[float]:
    """Seconds since Juniper's newest saved message, any session (she is one person). None if
    unreadable. chat_history_log.created_at is naive UTC."""
    from scripts.pg_engine import get_engine
    from sqlalchemy import text

    engine = get_engine()
    if engine is None:
        return None
    with engine.connect() as conn:
        value = conn.execute(text(
            "SELECT EXTRACT(EPOCH FROM ((now() AT TIME ZONE 'UTC') - max(created_at))) "
            "FROM chat_history_log WHERE COALESCE(prompt, '') <> '' AND " + _JUNIPER_SPOKE_SQL
        )).scalar()
    return None if value is None else float(value)


def _juniper_spoke_since(epoch: float) -> bool:
    """True when a message from Juniper was saved after ``epoch`` (unix seconds)."""
    from scripts.pg_engine import get_engine
    from sqlalchemy import text

    engine = get_engine()
    if engine is None:
        return False
    with engine.connect() as conn:
        row = conn.execute(text(
            "SELECT 1 FROM chat_history_log WHERE COALESCE(prompt, '') <> '' AND " + _JUNIPER_SPOKE_SQL +
            " AND created_at > (to_timestamp(:t) AT TIME ZONE 'UTC') LIMIT 1"
        ), {"t": float(epoch)}).first()
    return row is not None


async def _read_situation(bus: Any) -> Tuple[Optional[Dict[str, Any]], str]:
    """(the situation graph's projection or None, why). ``why`` is "ok", "no_bus",
    "bus_not_connected", "no_key", or "error:<Type>: <message>" -- recorded on every outreach
    decision, because on 2026-10-09 five outreaches went out without the block and nothing said
    why. Never raises."""
    if bus is None:
        return None, "no_bus"
    try:
        redis = bus.redis           # OrionBusAsync.redis raises RuntimeError when not connected
    except RuntimeError:
        return None, "bus_not_connected"
    except AttributeError:
        return None, "no_bus"
    try:
        from orion.schemas.situation_state import SITUATION_STATE_REDIS_KEY, SituationStateV1

        raw = await redis.get(SITUATION_STATE_REDIS_KEY)
        if not raw:
            return None, "no_key"
        return SituationStateV1.model_validate_json(raw).model_dump(mode="json"), "ok"
    except Exception as exc:  # noqa: BLE001 - enrichment only; the reason is the record
        return None, f"error:{type(exc).__name__}: {str(exc)[:200]}"


_LAPSED_WHEREABOUTS_SHOWN_SEC = 7 * 86400


def _parse_situation_dt(value: Any) -> Optional[datetime]:
    try:
        d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def situation_lines(situation: Optional[Dict[str, Any]], now: datetime, tz: Any) -> List[str]:
    """Prompt lines for where Juniper is now, from the running situation. Empty when absent."""
    if not situation:
        return []
    juniper = situation.get("juniper") or {}
    lines = ["Where Juniper is right now, from your running situation:"]
    here = juniper.get("whereabouts")
    until = _parse_situation_dt(here.get("valid_until")) if here else None
    if here and until is not None and until > now and here.get("until_source") == "sighting":
        # A home camera matched her face: evidence, not something she said.
        seen = _parse_situation_dt(here.get("valid_from"))
        when = _age_phrase((now - seen).total_seconds()) if seen is not None else "recently"
        lines.append(f"- {here['gist']} (seen {when})")
    elif here and until is not None and until > now:
        lines.append(f"- {here['gist']} (holds until {until.astimezone(tz):%a %b %d, %H:%M})")
    else:
        # An end date already passed means the projection has not caught up (the graph writes
        # only on change); never present it as current.
        lines.append("- Nothing on record says she is away from home right now.")
        if here and until is not None:
            lines.append(f"- No longer true (ended {_age_phrase((now - until).total_seconds())}): {here['gist']}")
    for fact in juniper.get("doing") or []:
        # Her own stated plans with an end date -- shown even when a camera sighting outranks
        # one, so a conflict ("said Denver till Fri", "seen at home") is visible, not hidden.
        if fact.get("until_source") != "juniper_words":
            continue
        end = _parse_situation_dt(fact.get("valid_until"))
        if end is not None and end > now:
            lines.append(f"- She said: {fact['gist']} (until {end.astimezone(tz):%a %b %d, %H:%M})")
    for fact in juniper.get("recent") or []:
        # What Juniper herself said lately (the time of her trip home sat only here on 10-09).
        if fact.get("voice") != "juniper_said":
            continue
        said = _parse_situation_dt(fact.get("valid_from"))
        if said is not None:
            lines.append(f"- She said {_age_phrase((now - said).total_seconds())}: {fact['gist']}")
    for gone in situation.get("lapsed") or []:
        if gone.get("slot") != "whereabouts":
            continue
        ended = _parse_situation_dt(gone.get("lapsed_at"))
        if ended is not None and (now - ended).total_seconds() <= _LAPSED_WHEREABOUTS_SHOWN_SEC:
            lines.append(f"- No longer true (ended {_age_phrase((now - ended).total_seconds())}): {gone['gist']}")
    lines.append("Trust this over anything older in the conversation history below.")
    return lines


def _fetch_recent_turns(session_id: Optional[str]) -> List[Tuple[str, str]]:
    """Last few (role, text) pairs from ``chat_history_log``, oldest first.

    Rows store a prompt/response pair per row, and Hub writes prompt-only and
    response-only rows separately, so both sides are unpacked and empty halves
    dropped. Scoped to ``session_id`` when one is known, else global recency.

    Only real conversation (door policy, 2026-11-10): Orion's own unsolicited messages
    (``client_meta.unsolicited``, every outreach door) are left out. Juniper already got them, and
    the tick re-reading them is how one finding reached her three times on 2026-11-09 (15:05,
    16:03, 16:53 UTC). See ``scripts/outreach_door_policy.py``.

    A turn somebody else spoke is left out whole. A clip from the car that is only assumed to be hers stays, without her name.
    """
    from scripts.pg_engine import get_engine

    engine = get_engine()
    if engine is None:
        return []
    from sqlalchemy import text

    # Shared, process-lifetime cached engine (scripts/pg_engine.py) -- not
    # disposed here. This same outreach tick also reads through
    # scripts.tension_outreach_trigger.current_run(), which shares this exact
    # engine/pool rather than opening a second independent one for the same
    # database on every tick.
    with engine.connect() as conn:
        if session_id:
            rows = conn.execute(
                text(
                    f"""
                    SELECT prompt, response, {words_are_junipers_sql()} AS words_are_hers,
                           EXTRACT(EPOCH FROM ((now() AT TIME ZONE 'UTC') - created_at)) AS age_sec
                    FROM chat_history_log
                    WHERE session_id = :sid
                      AND coalesce(client_meta->>'unsolicited', '') <> 'true'
                      AND {_NOT_ANOTHERS_TURN_SQL}
                    ORDER BY created_at DESC LIMIT :lim
                    """
                ),
                {"sid": session_id, "lim": _MAX_RECENT_TURNS},
            ).mappings().all()
        else:
            rows = conn.execute(
                text(
                    f"""
                    SELECT prompt, response, {words_are_junipers_sql()} AS words_are_hers,
                           EXTRACT(EPOCH FROM ((now() AT TIME ZONE 'UTC') - created_at)) AS age_sec
                    FROM chat_history_log
                    WHERE coalesce(client_meta->>'unsolicited', '') <> 'true'
                      AND {_NOT_ANOTHERS_TURN_SQL}
                    ORDER BY created_at DESC LIMIT :lim
                    """
                ),
                {"lim": _MAX_RECENT_TURNS},
            ).mappings().all()

    turns: List[Tuple[str, str]] = []
    for row in reversed(list(rows)):  # oldest first
        # Dated (2026-10-09): undated two-day-old turns ("still in [trip city]")
        # read as tonight and Orion wrote to her as if she were still there.
        age = row.get("age_sec")
        when = f"({_age_phrase(float(age))}) " if age is not None else ""
        asker = "Juniper" if row["words_are_hers"] else "Someone at the car"
        for role, raw in ((asker, row.get("prompt")), ("Orion", row.get("response"))):
            body = str(raw or "").strip()
            if not body:
                continue
            if len(body) > _MAX_TURN_CHARS:
                body = body[: _MAX_TURN_CHARS - 1] + "…"
            turns.append((role, when + body))
    return turns


def grounding_summary(ctx: OutreachContext) -> Dict[str, Any]:
    """Which grounding lanes actually made it into this tick's prompt.

    Recorded into `endogenous_outreach_decisions.result_json` so the question
    "did that outreach actually see a daydream?" has an answer after the fact.
    It did not before (found 2026-08-28, right after the daydream lane went
    live): the prompt is built in memory, handed to generation, and dropped --
    it is not in the decision log, not in the container logs, and not in
    Postgres. `emit_observation` puts it on the substrate as a molecule, but
    that has no queryable Postgres sink either.

    So every lane added to this prompt was, until now, unfalsifiable in
    production: an outreach that silently lost a lane and one that never had
    it look identical. Booleans, counts, and durable content IDs only --
    deliberately NOT the caption or summary text, which would copy real
    content into a second store with its own retention (`services/orion-hub/
    README.md` §4.1 states the daydream lane reads exactly one `chain_json`
    key and no seed material; logging the text here would quietly widen that).
    """
    daydream_age = None
    if ctx.daydream:
        daydream_age = round(float(ctx.daydream[0]))
    return {
        "daydream": ctx.daydream is not None,
        "daydream_age_sec": daydream_age,
        "daydream_id": ctx.daydream_id or None,
        "curiosity_summaries": len(ctx.curiosity_summaries),
        "curiosity_content_ids": list(ctx.curiosity_content_ids),
        "recent_turns": len(ctx.recent_turns),
        "tension": ctx.tension_reason is not None,
        "chat_presence": ctx.presence is not None,
        "situation": ctx.situation is not None,
        "situation_status": ctx.situation_status,
        # Reports the RENDERED fragment, not the fetched row. `presence_fragment`
        # returns None for any state that is not present/recent (an empty room is
        # the default expectation most of the time), so `fetch_presence` handing
        # back a full `absent` dict renders NO camera line. Reading
        # `is not None` here claimed a lane the prompt did not contain --
        # review finding, and it was wrong on live data at the time, since cam0
        # sat `absent`. Anything reported here must be traceable to prompt text.
        "embodied_presence": bool(
            ctx.embodied_presence
            and presence_fragment(
                ctx.embodied_presence.get("state"),
                ctx.embodied_presence.get("since_sec"),
            )
        ),
        "priors_count": len(ctx.open_prior_previews),
        "prior_ids": list(ctx.open_prior_ids),
        # Personality read-back: node ids only (durable), never the cue text.
        "personality_cue": bool((ctx.personality_cue or "").strip()),
        "personality_cue_ids": list(ctx.personality_cue_ids),
        "personality_cue_skip": ctx.personality_cue_skip,
    }


OUTREACH_PROVENANCE_SCHEMA = "outreach_provenance.v1"


def summarize_outreach_lanes(lanes: Dict[str, Any]) -> str:
    """One short human line for the collapsed Hub control. Deterministic."""
    parts: List[str] = []
    priors = int(lanes.get("priors_count") or 0)
    curiosity = int(lanes.get("curiosity_summaries") or 0)
    turns = int(lanes.get("recent_turns") or 0)
    if priors:
        parts.append(f"open priors ({priors})")
    if curiosity:
        parts.append(f"curiosity signals ({curiosity})")
    if lanes.get("tension"):
        parts.append("tension trigger")
    if lanes.get("strain_report"):
        parts.append("strain report")
    if lanes.get("daydream"):
        age = lanes.get("daydream_age_sec")
        if age is not None:
            parts.append(f"daydream (~{int(age)}s old)")
        else:
            parts.append("daydream")
    if turns:
        parts.append(f"recent turns ({turns})")
    if lanes.get("embodied_presence"):
        parts.append("camera presence")
    if not parts:
        return "Outreach grounding (no named lanes)"
    return "Outreach from " + ", ".join(parts)


def build_outreach_provenance(
    *,
    prompt_text: str,
    lanes: Dict[str, Any],
    correlation_id: str,
    decision_id: str,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Full prompt capsule written to chat client_meta + decision result_json."""
    when = generated_at or datetime.now(timezone.utc).isoformat()
    lane_map = dict(lanes or {})
    return {
        "schema": OUTREACH_PROVENANCE_SCHEMA,
        "decision_id": str(decision_id),
        "correlation_id": str(correlation_id),
        "generated_at": when,
        "lanes": lane_map,
        "prompt_text": str(prompt_text or ""),
        "summary_line": summarize_outreach_lanes(lane_map),
    }


def _recent_turns_include_juniper(turns: Sequence[Tuple[str, str]]) -> bool:
    """True when history includes a Juniper line (mutual chat), not Orion-only outreach."""
    for role, _body in turns or ():
        if str(role or "").strip().lower() == "juniper":
            return True
    return False


def build_outreach_prompt(
    ctx: OutreachContext, tz: Any = timezone.utc, topics: Optional[Sequence[Any]] = None
) -> str:
    """Render the generation prompt from real context.

    Returns a prompt only when there is something concrete to speak from — a
    contextless "say something" prompt produces filler, which AGENTS.md §0A
    bans. Callers treat "" as "skip this tick".

    ``topics`` (the choice point, ``scripts/outreach_choice.py``): the numbered topics Orion picks
    from. The daydream is then one of the topics, not a separate block, the personality cue is not
    rendered, and the reply must start with ``Pick: <n>`` (``Pick: 0`` says nothing).
    """
    topics = list(topics or [])
    if ctx.is_empty() and not topics:
        return ""

    lines: List[str] = [
        "You are Orion. Juniper has not asked you anything — you are choosing to "
        "speak first, unprompted.",
        "",
    ]

    if ctx.tension_reason:
        # Deliberately "noticed a change", never a scripted "I am
        # worried"/"concerned" -- orion.attention.tension is a
        # change-detector, not a level-detector, and this fact alone cannot
        # honestly support a distress claim. See
        # scripts.tension_outreach_trigger's module docstring.
        lines.append(
            f"Something in your own internal state just triggered this: "
            f"{ctx.tension_reason.target_id} has been the strongest source of "
            f"real, ongoing deviation from its own normal baseline for "
            f"{ctx.tension_reason.run_length} consecutive readings, right now "
            f"-- not a single blip."
        )
        # A second, genuinely different fact -- level, not change (see
        # scripts.tension_outreach_trigger's "COMBINED WITH THE LEVEL-AWARE
        # SIGNAL" docstring section). Stated as a plain reading, not narrated
        # as a feeling: this module does not decide FOR Orion whether the two
        # true facts together warrant a "worried" tone -- generation does.
        # Honestly scoped GLOBAL, not necessarily the same node named above,
        # and worded that way here on purpose.
        if ctx.tension_reason.sustained_load_pressure > 0.0:
            channel = ctx.tension_reason.sustained_load_pressure_channel
            node_id = ctx.tension_reason.sustained_load_pressure_node_id
            # Name it when identity is real (2026-09-07); fall back to the
            # old honest "somewhere... a channel" wording when it is not
            # (pre-migration row, or -- structurally impossible for a
            # nonzero value, but checked anyway rather than assumed -- a
            # missing identity paired with a real value). Root cause this
            # closes: a generation model asked to write from the old
            # unnamed wording invented a plausible, wrong, real-sounding
            # channel name (`harness_closure`) instead of the real one
            # (`sustained_load_pressure` on `node:athena`, that incident's
            # real driver). Naming it here removes the gap the model was
            # filling, rather than policing what it fills the gap with.
            if channel and node_id:
                lines.append(
                    f"Separately: `{channel}` on `{node_id}` has been "
                    f"genuinely, steadily loaded right now -- not spiking, "
                    f"just staying high (sustained_load_pressure="
                    f"{ctx.tension_reason.sustained_load_pressure:.2f}). This "
                    f"may or may not be the same thing as the change above."
                )
            else:
                lines.append(
                    f"Separately: somewhere in your field state right now, a "
                    f"channel has been genuinely, steadily loaded -- not "
                    f"spiking, just staying high (sustained_load_pressure="
                    f"{ctx.tension_reason.sustained_load_pressure:.2f}). This may "
                    f"or may not be the same thing as the change above."
                )
        lines.append(
            "That is why you are speaking now, not what to talk about: it is your own system's "
            "telemetry, and Juniper does not want reports about your plumbing. Do not report it."
        )
        lines.append("")

    if ctx.open_prior_previews and not topics:
        lines.append(
            "Open claims you are still holding -- your own worldview priors, "
            "not fresh telemetry. These are things you have been working on:"
        )
        lines.extend(f"- {p}" for p in ctx.open_prior_previews)
        lines.append("")

    if ctx.curiosity_summaries and not topics:
        lines.append("Live signals from your own substrate right now:")
        lines.extend(f"- {s}" for s in ctx.curiosity_summaries)
        lines.append("")

    if ctx.presence:
        health = str(ctx.presence.get("health") or "unknown")
        age = ctx.presence.get("last_turn_age_sec")
        age_txt = f"{float(age) / 60.0:.0f} minutes ago" if isinstance(age, (int, float)) else "unknown"
        lines.append(f"Your chat presence: {health}; last turn with Juniper was {age_txt}.")
        lines.append("")

    if ctx.embodied_presence:
        # Camera-derived -- distinct from ctx.presence (chat liveness) above.
        # Same fragment logic orion-cortex-exec's own situation brief uses
        # (orion.situational.perception_reader.presence_fragment) so a
        # felt-sense duration ("about 3 hours") reads identically in both
        # places -- never mentions "absent" (an empty room is the default
        # expectation most of the time, not worth a word on its own).
        fragment = presence_fragment(
            ctx.embodied_presence.get("state"), ctx.embodied_presence.get("since_sec"),
            visit=ctx.embodied_presence.get("visit"),
        )
        if fragment:
            lines.append(f"What your camera currently shows: {fragment}")
            lines.append("")

    if ctx.daydream and not topics:
        # Named as Orion's own, explicitly, on purpose: without that framing a
        # bare image description reads like something Juniper sent, and the
        # generated outreach thanks her for a picture she never shared.
        age_sec, caption, _sha = _daydream_parts(ctx.daydream)
        lines.append(
            f"What you were picturing on your own {_daydream_age_phrase(age_sec)} -- "
            f"your reverie diffusions generate an image from whatever you are "
            f"thinking about, then look at what came out:"
        )
        lines.append(f"- {caption}")
        lines.append(
            "That is yours, not something Juniper showed you. You may draw on it "
            "if it connects to anything above; do not just describe it back."
        )
        lines.append("")

    now_utc = datetime.now(timezone.utc)
    sit_lines = situation_lines(ctx.situation, now_utc, tz)
    if sit_lines:
        lines.extend(sit_lines)
        lines.append("")

    cue_text = (ctx.personality_cue or "").strip()
    if cue_text and not topics:
        lines.append(cue_text)
        lines.append("")

    if ctx.recent_turns:
        if _recent_turns_include_juniper(ctx.recent_turns):
            lines.append("The last thing the two of you said:")
        else:
            lines.append(
                "Your own recent unprompted notes (not a conversation with Juniper):"
            )
        lines.extend(f"{role}: {body}" for role, body in ctx.recent_turns)
        lines.append("")

    # Closed-vocabulary grounding guard (2026-09-08) -- see module docstring's
    # "CLOSED-VOCABULARY GROUNDING GUARD" section. States exactly which real
    # internal-signal names (if any) are true THIS tick, and -- only when
    # there is history above that could tempt the model otherwise -- says
    # plainly that the conversation history is not itself a source of new
    # facts about current internal state. `_outreach_once` enforces this
    # after generation via `find_ungrounded_signal_mentions`; this is the
    # instruction half, not the enforcement half.
    grounded = grounded_signal_names(ctx.tension_reason)
    if grounded:
        lines.append(
            "The only specific internal signal name(s) you may state as true "
            "right now: " + ", ".join(sorted(grounded)) + "."
        )
    else:
        lines.append(
            "Nothing above names a specific internal channel, node, or metric "
            "as true right now."
        )
    if ctx.recent_turns:
        if _recent_turns_include_juniper(ctx.recent_turns):
            hist_label = 'The "last thing the two of you said" history'
        else:
            hist_label = "Your recent unprompted notes"
        lines.append(
            f"{hist_label} above is for continuity only -- it is not a source "
            "of new facts about your current internal state. Do not restate a "
            "channel, node, or metric name from it as something happening right "
            "now unless that exact name also appears in the allowed list just "
            "above. Do not use it as a tone to imitate."
        )
    lines.append(
        "Naming any specific channel, node, or metric name that is not in "
        "that allowed list, from anywhere in this prompt or your own memory, "
        "is fabrication -- there is no real reading behind it."
    )
    talkable = bool(
        ctx.open_prior_previews or ctx.curiosity_summaries or ctx.daydream or topics
    )
    if not talkable:
        lines.append(
            "Speaking with feeling, without naming a specific internal signal, "
            "is always fine."
        )
    lines.append("")

    if topics:
        from scripts.outreach_choice import choice_block

        lines.extend(choice_block(topics))
        lines.append("")
        lines.extend(
            [
                "If you write a message, it must do both of these:",
                "",
                "1. Say what you have been thinking about the one topic you picked -- one clear "
                "thread, not a recap of the list and not a vibe nearby.",
                "2. Say why you are bringing that thread to her now -- why share it with Juniper, "
                "not only that you noticed it.",
                "",
                "Say it plainly. State the observation and the reason as facts, not as a metaphor, "
                "a mood-image, or a poetic parallel to something in the conversation history above.",
                "",
                "She has not asked you anything. Say the thing itself rather than announcing that "
                "you have something to say. Two or three sentences at most.",
                "Do not greet, do not summarize this prompt, do not offer help, and do not ask "
                "what they need.",
                "If none of these genuinely warrants interrupting her, reply with exactly: Pick: 0",
                "",
                WHY_JUNIPER_INSTRUCTION,
            ]
        )
    elif talkable:
        lines.extend(
            [
                "Write the message to Juniper. It must do both of these:",
                "",
                "1. Synthesize what you have been thinking from the material "
                "above (your daydream, and any open claims or signals listed) "
                "into one clear thread — the aggregate of that material, not a "
                "vibe nearby and not a bullet-by-bullet recap.",
                "2. Say why you are bringing that thread to her now — why share "
                "it with Juniper, not only that you noticed it.",
                "",
                "Say it plainly. State the observation and the reason as facts, "
                "not as a metaphor, a mood-image, or a poetic parallel to "
                "something in the conversation history above. Do not compare "
                "what you found to what Juniper is going through -- if the "
                "connection is real, say what it is directly instead of "
                "implying it through shared imagery.",
                "",
                "She has not asked you anything. Say the thing itself rather "
                "than announcing that you have something to say. Two or three "
                "sentences at most.",
                "Do not greet, do not summarize this prompt, do not offer help, "
                "and do not ask what they need.",
                "If nothing above genuinely warrants interrupting them, reply "
                "with exactly: PASS",
                "",
                WHY_JUNIPER_INSTRUCTION,
            ]
        )
    else:
        lines.extend(
            [
                "Say one thing to Juniper, in your own voice, grounded in the "
                "signals above. Two or three sentences at most.",
                "Do not greet, do not summarize this prompt, do not offer help, "
                "and do not ask what they need. Reach out because something is "
                "actually on your mind.",
                "If nothing above genuinely warrants interrupting them, reply "
                "with exactly: PASS",
                "",
                WHY_JUNIPER_INSTRUCTION,
            ]
        )
    return "\n".join(lines)


# looks_like_error_text is imported at module top now (2026-08-19) -- this
# module found the real incident (2026-08-14: a llamacpp 400 arrived as a
# non-empty final_text and was nearly delivered as if Orion had said it)
# and built the fix, but orion/harness/finalize.py's own extract_voice_
# finalize_text()/extract_finalize_reflection_payload() -- the SHARED
# finalize chain every real unified turn runs through, not just outreach's
# -- had the identical gap. The canonical definition and its own tests now
# live in orion.cognition.cortex_payload_extract; still importable from
# `scripts.endogenous_outreach` for existing call sites since it's a normal
# top-level import, not a re-export shim.


_PASS_LINE_STRIP = ".!\"'`*_# "


# A finished sentence, then PASS as the reply's last word ("... for. PASS").
_TRAILING_PASS = re.compile(r"[.!?][\"'`*_)]*[ \t]+[*_`]*PASS[.!\"'`*_]*\s*$")


def _is_pass_line(line: str) -> bool:
    return str(line or "").strip().strip(_PASS_LINE_STRIP).upper() == "PASS"


def pass_shape(text: str) -> Optional[str]:
    """How Orion declined, or None when the reply is a message.

    ``"bare"``: the whole reply is the word PASS (what every outreach prompt asks for).
    ``"after_reasoning"``: Orion reasoned first and put PASS on a line of its own. A line that
    holds only PASS is a decision, never a sentence meant for Juniper, so the reply is a decline
    wherever that line sits -- also when it comes first and more text follows (never seen live
    through 2026-10-29; such a reply is dropped, and the row keeps the shape).
    ``"trailing"``: the reply ends with a full sentence and then PASS as its own last word on the
    same line ("Not worth interrupting for. PASS"; 2 live sends through 2026-10-28). Before 2026-10-29 only the bare form counted: 38 replies in 30 days
    (35 reading findings, 3 endogenous ticks) reasoned, ended on a PASS line, and were delivered
    to Juniper as chat messages with the reasoning in them.

    Structural, not a word list: PASS inside a sentence ("I'll pass along the note", "PASS is the
    honest answer here") is still a message.
    """
    body = str(text or "").strip()
    if not body:
        return None
    if _is_pass_line(body):
        return "bare"
    if any(_is_pass_line(line) for line in body.splitlines()):
        return "after_reasoning"
    if _TRAILING_PASS.search(body):
        return "trailing"
    return None


def is_pass_response(text: str) -> bool:
    """True when Orion declined to reach out this tick (see ``pass_shape``)."""
    return pass_shape(text) is not None


# --------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------


def orion_refused(debug: Any) -> bool:
    """The turn behind an empty text ended in Orion's own no (``refused_error``), not in a failure."""
    return isinstance(debug, dict) and str(debug.get("error") or "").startswith(TURN_REFUSED_PREFIX)


def no_text_reason(debug: Any) -> str:
    """The decision row's reason for a compose that brought no text: Orion declined, or it came back empty."""
    return ORION_DECLINED_REASON if orion_refused(debug) else "empty_generation"


class EndogenousOutreach:
    """Randomized-trigger outreach loop. Best-effort at every step."""

    # orion.notify.client.NotifyClient, set by main.py after construction. When
    # set, outreach goes through orion-notify so it is durable until dismissed.
    notify_client: Any = None

    def __init__(
        self,
        *,
        enabled: bool,
        tick_interval_sec: float,
        min_cooldown_sec: float,
        daily_cap: int,
        quiet_start_hour: int,
        quiet_end_hour: int,
        timeout_sec: float,
        notify_channel: str,
        fallback_session_id: str,
        timezone_name: str = "UTC",
        trigger_evaluator: Optional[Callable[[], Any]] = None,
        agent_lane_timeout_sec: float = 210.0,
        recent_chat_sec: float = 900.0,
        rest_drive_reader: Optional[RestDriveReader] = None,
        arousal_reader: Optional[ArousalReader] = None,
        # Personality read-back (scripts/personality_cue_reader.py): GET
        # {durable_runs_url}/personality/frame next to the situation read. Off here so bare
        # constructions in tests never touch the network; settings ship it off since personality rev 3 R0
        # (HUB_PERSONALITY_CUE_ENABLED, base URL HUB_CURIOSITY_DURABLE_RUNS_URL).
        personality_cue_enabled: bool = False,
        durable_runs_url: str = "",
        # Strain report door (scripts/strain_report.py, strain loop part 3). Off here so bare
        # constructions in tests keep the old behaviour; settings ship it on
        # (ENDOGENOUS_OUTREACH_STRAIN_REPORT_ENABLED). The day for once-per-day is
        # ``strain_report_timezone`` (settings: ORION_SITUATION_TIMEZONE), else this loop's zone.
        strain_report_enabled: bool = False,
        strain_report_min_episode_sec: float = 3600.0,
        strain_report_timezone: Optional[str] = None,
        # The choice point (scripts/outreach_choice.py, personality spec rev 4): the compose call
        # shows Orion up to ``choice_max_options`` topics plus "say nothing" and Orion picks. Off
        # here so bare constructions in tests keep the one-topic prompt; settings ship it on
        # (HUB_ENDOGENOUS_OUTREACH_CHOICE_ENABLED, HUB_ENDOGENOUS_OUTREACH_CHOICE_MAX_OPTIONS).
        choice_enabled: bool = False,
        choice_max_options: int = 4,
        # Attach the daydream's painting when this tick speaks about that daydream.
        # On. Settings pass ORION_OUTREACH_DAYDREAM_IMAGE. False leaves the caption-only tick.
        daydream_image: bool = True,
    ) -> None:
        self.enabled = enabled
        self.choice_enabled = bool(choice_enabled)
        self.choice_max_options = int(choice_max_options)
        self.daydream_image = bool(daydream_image)
        # Other doors' pending material offered as tick topics (main.py appends the readings
        # door's ``outreach_topics``). Each returns a list of ``outreach_choice.OutreachTopic``.
        self.topic_sources: List[Callable[[], Any]] = []
        # Subjects a composer is working on right now (this tick's shown topics, or a read the
        # readings door is composing). One composer per subject; asyncio makes check-and-add atomic.
        self._claimed_subjects: set = set()
        # What this tick claimed; released when the tick ends (maybe_outreach's finally).
        self._tick_claims: set = set()
        self.strain_report_enabled = bool(strain_report_enabled)
        self.strain_report_min_episode_sec = max(0.0, float(strain_report_min_episode_sec))
        self._strain_tz_name = str(strain_report_timezone or "").strip() or None
        # Rebuilt from the decision log on first use (restart-safe), then kept current in memory:
        # this process is the only writer of strain_report rows.
        self._strain_history: Optional[StrainReportHistory] = None
        self._strain_last: Optional[str] = None
        self.personality_cue_enabled = bool(personality_cue_enabled)
        self.durable_runs_url = str(durable_runs_url or "")
        # Orion's arousal: while it reads `strained`, background outreach is refused.
        self.arousal_reader = arousal_reader
        self._rest = RestReader()
        # Orion's rest drive: while it reads `due`, the cooldown is multiplied.
        self.rest_drive_reader = rest_drive_reader
        self.recent_chat_sec = max(0.0, float(recent_chat_sec))
        self._last_spoke_ago: Optional[float] = None
        self._last_spoke_read_at: Optional[float] = None
        self.tick_interval_sec = max(5.0, float(tick_interval_sec))
        self.min_cooldown_sec = max(0.0, float(min_cooldown_sec))
        self.daily_cap = int(daily_cap)
        self.quiet_start_hour = int(quiet_start_hour)
        self.quiet_end_hour = int(quiet_end_hour)
        self.timeout_sec = max(1.0, float(timeout_sec))
        # Short budget for the FIRST generation attempt, which prefers the
        # agent-lane GPU worker (see _generate()'s own docstring for the
        # precedence/fallback this implements and the default's derivation).
        self.agent_lane_timeout_sec = max(1.0, float(agent_lane_timeout_sec))
        self.notify_channel = notify_channel
        self.fallback_session_id = fallback_session_id
        # Quiet hours and the daily cap are wall-clock policy about Juniper's
        # day, so they must not ride on the container's process timezone (Hub
        # sets no TZ, so that is UTC). Resolved explicitly, with a loud fallback
        # rather than a silent shift to UTC.
        self.timezone_name = str(timezone_name or "UTC").strip() or "UTC"
        try:
            self._tz = ZoneInfo(self.timezone_name)
        except (ZoneInfoNotFoundError, ValueError, KeyError):
            logger.error(
                "endogenous_outreach_bad_timezone name=%r falling back to UTC; "
                "quiet hours and the daily cap will use UTC boundaries",
                self.timezone_name,
            )
            self.timezone_name = "UTC"
            self._tz = ZoneInfo("UTC")
        self._strain_tz = self._tz
        if self._strain_tz_name:
            try:
                self._strain_tz = ZoneInfo(self._strain_tz_name)
            except (ZoneInfoNotFoundError, ValueError, KeyError):
                logger.error(
                    "endogenous_outreach_bad_strain_report_timezone name=%r using %s",
                    self._strain_tz_name, self.timezone_name,
                )
        # Defaults to the real tension trigger, imported lazily to match this
        # file's existing convention for cross-Hub-module dependencies
        # (curiosity_hint, hub_presence below) -- keeps a hard Postgres
        # dependency out of this module's import time. Tests inject a fake
        # evaluator directly instead of the old probability/rng seam.
        if trigger_evaluator is None:
            from scripts.tension_outreach_trigger import current_run

            trigger_evaluator = current_run
        self._trigger_evaluator = trigger_evaluator
        self._last_tension_reason: Optional[Any] = None
        # When the last strain-held shadow bid was placed (self._monotonic()). See
        # `_strain_shadow_bid_due`: one strain-held bid per window, not one per tick.
        self._strain_shadow_bid_at: Optional[float] = None
        self._monotonic: Callable[[], float] = time.monotonic  # tests replace this one clock only
        # Body economy Patch D (scripts/outreach_bind.py): ``on`` -> every Hub door that composes a
        # message obeys its binding bid; ``shadow`` -> the C3b shadow bid at the tick's compose point.
        # Read once (an unknown value logs one warning); a change needs a restart, as every flag here.
        from scripts.outreach_bind import OutreachBinder, bind_mode

        self.economy_mode = bind_mode()
        self._binder = OutreachBinder()

        self._bus: Any = None
        self._harness_rpc_bus: Any = None
        self._task: Optional[asyncio.Task] = None
        self._mark_alarm: Optional[Any] = None
        # One outreach at a time: the background tick and the debug trigger
        # endpoint would otherwise both pass the cooldown gate while the other
        # is still inside _generate, and each only bumps the counters after
        # delivery.
        self._send_lock = asyncio.Lock()

        # connection_id -> (outbound queue, active_turn dict, session_id|None)
        self._connections: Dict[str, Dict[str, Any]] = {}

        self._last_outreach_at: Optional[float] = None
        # finding_keys this process delivered (door policy, 2026-11-10); the decision log is the authority.
        self._told_keys: set = set()
        self._sent_today = 0
        self._counter_day: Optional[date] = None
        # A fresh process has no idea how many outreaches today already
        # carried, and 0 is a GUESS, not a reading. Until the real count is
        # recovered from the decision log this flag stays False and every
        # tick retries. See `_recover_sent_today`.
        self._sent_today_recovered = False
        # Surfaced in `status()`: a recovery that fails forever (missing
        # migration, decision log switched off) leaves the cap unenforced
        # while Postgres is otherwise healthy, and a `logger.warning` is
        # not an inspectable runtime fact.
        self._recovery_failures = 0
        self._last_result: Dict[str, Any] = {}

    # -- connection registry (called from websocket_handler) ---------------

    def register_connection(
        self, connection_id: str, queue: asyncio.Queue, active_turn: Dict[str, Any]
    ) -> None:
        """Track a live socket. ``active_turn`` is held by reference, so the
        handler mutating it mid-turn is visible here with no extra sync — same
        contract as ``_ACTIVE_TURNS_BY_CONNECTION``."""
        self._connections[connection_id] = {
            "queue": queue,
            "active_turn": active_turn,
            "session_id": None,
            "busy": False,
        }

    def unregister_connection(self, connection_id: str) -> None:
        self._connections.pop(connection_id, None)

    def note_busy(self, connection_id: str) -> None:
        """This socket is processing an inbound message.

        ``active_turn["correlation_id"]`` is NOT sufficient on its own: the ws
        handler only sets it for the unified ``orion``/``agent`` lane, while the
        UI's Quick and Story modes fall through to the general cortex path and
        never touch it. This flag is set for every
        inbound message regardless of mode, and cleared when the handler returns
        to ``receive_text()`` -- which is the one point every ``continue`` path
        in that loop passes through.
        """
        entry = self._connections.get(connection_id)
        if entry is not None:
            entry["busy"] = True

    def note_idle(self, connection_id: str) -> None:
        """This socket is back to waiting for input."""
        entry = self._connections.get(connection_id)
        if entry is not None:
            entry["busy"] = False

    def note_session(self, connection_id: str, session_id: Optional[str]) -> None:
        """Record the session a connection is chatting in.

        ``session_id`` lives in browser localStorage and only reaches Hub on an
        inbound message, so a socket that has never sent one has no session and
        outreach falls back to ``fallback_session_id`` for persistence.
        """
        entry = self._connections.get(connection_id)
        if entry is not None and str(session_id or "").strip():
            entry["session_id"] = str(session_id).strip()

    # -- lifecycle ---------------------------------------------------------

    async def start(self, bus: Any, harness_rpc_bus: Any = None) -> None:
        self._bus = bus
        # Same forked-RPC-client convention `websocket_handler.py` uses for
        # `run_unified_turn`'s own `harness_rpc_bus=rpc_bus or bus` -- a
        # long-lived Hub subscriber (trace/biometrics caches) on the plain
        # `bus` could otherwise steal a reply meant for this RPC. Falls back
        # to `bus` itself only if no forked client was passed (test/direct
        # callers), same as the real call site's own `or bus`.
        self._harness_rpc_bus = harness_rpc_bus or bus
        # Before the `enabled` check: readings, curiosity and the office door send through this object with the tick off.
        if self.notify_client is None:
            logger.warning("outreach_mark_alarm_skipped reason=no_notify_client")
        elif self._mark_alarm is None:
            try:    # a guard must not take outreach, or what main.py starts after it, down with it
                from scripts.outreach_mark_alarm import OutreachMarkAlarm

                alarm = OutreachMarkAlarm(self.notify_client)
                alarm.start()
                self._mark_alarm = alarm
            except Exception:  # noqa: BLE001
                logger.exception("outreach_mark_alarm_start_failed")
        if not self.enabled:
            logger.info("endogenous_outreach disabled")
            return
        if self._task and not self._task.done():
            return
        self._task = asyncio.create_task(self._run(), name="hub-endogenous-outreach")
        logger.info(
            "endogenous_outreach started tick=%.0fs cooldown=%.0fs cap=%d quiet=%d-%d",
            self.tick_interval_sec,
            self.min_cooldown_sec,
            self.daily_cap,
            self.quiet_start_hour,
            self.quiet_end_hour,
        )

    async def stop(self) -> None:
        if self._mark_alarm is not None:
            await self._mark_alarm.stop()
            self._mark_alarm = None
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def _run(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.tick_interval_sec)
                try:
                    await self.maybe_outreach()
                except Exception as exc:  # noqa: BLE001
                    logger.exception("endogenous_outreach_tick_failed: %s", exc)
        except asyncio.CancelledError:
            logger.info("endogenous_outreach task cancelled")

    # -- state -------------------------------------------------------------

    def _roll_daily_counter(self, today: date) -> None:
        if self._counter_day != today:
            self._counter_day = today
            self._sent_today = 0

    async def _recover_sent_today(self) -> None:
        """Recover today's delivered count from the decision log. Idempotent.

        WHY: `_sent_today` is in-process, initialised to 0, and reset only on
        a day rollover -- nothing rehydrated it, so **every container restart
        handed Orion a fresh daily cap.** Confirmed live 2026-08-28: four
        sends by 12:29 MDT, `daily_cap` blocking at 20:12, then a fifth send
        at 20:54 -- four minutes after a deploy restart, no day change in
        between. This repo deploys several times a day, so a cap meant to
        bound interruptions of Juniper was bounded by nothing.

        Best-effort and retried every tick until it succeeds, so a database
        that is briefly unavailable at boot self-heals rather than leaving the
        count wrong for the rest of the day. On failure the counter keeps its
        pre-existing meaning (0 = the old behaviour) rather than blocking
        outreach outright: a database that cannot answer this count also
        cannot serve `_gather_context`, so such a tick ends in
        `no_grounding_context` anyway, and a hard gate here would buy nothing
        for the cost of a new failure mode.
        """
        if self._sent_today_recovered:
            return
        local_date = datetime.now(tz=self._tz).date()
        # `str(self._tz)` reads the zone off the object that actually did the
        # bucketing above, so Postgres cannot disagree with this process about
        # which day it is. NOT because it differs from `self.timezone_name` --
        # `__init__` reassigns that to "UTC" on the same fallback path, so the
        # two are equal in every reachable state. This is defensive style, not
        # a live distinction; an earlier comment here claimed otherwise.
        from scripts.endogenous_outreach_decisions import count_sent_on

        # Snapshot before the await. A send can land while the query is in
        # flight (`offer_message`, or the unauthenticated debug trigger racing
        # the tick), and an ABSOLUTE assignment on return would discard it --
        # a lost update that hands back exactly the extra send this patch
        # exists to prevent. Increments between here and the assignment below
        # are added back; there is no await between the delta read and the
        # write, so nothing can interleave with the pair.
        before = self._sent_today
        recovered = await asyncio.to_thread(
            count_sent_on, local_date.isoformat(), str(self._tz)
        )
        if recovered is None:
            self._recovery_failures += 1
            return
        delta = max(0, self._sent_today - before)
        self._counter_day = datetime.now(tz=self._tz).date()
        self._sent_today = recovered + delta
        self._sent_today_recovered = True
        logger.info(
            "endogenous_outreach_sent_today_recovered date=%s sent_today=%d cap=%d",
            local_date.isoformat(),
            recovered,
            self.daily_cap,
        )

    def _turn_in_flight(self) -> bool:
        return any(
            bool(entry.get("busy"))
            or bool((entry.get("active_turn") or {}).get("correlation_id"))
            for entry in self._connections.values()
        )

    def _gate_inputs(self, now: Optional[float] = None) -> OutreachGateInputs:
        ts = float(now if now is not None else time.time())
        # Last DB read of "seconds since Juniper spoke", aged to now, so status() and
        # blocked_reason() report recent_chat too (review finding).
        spoke_ago = None
        if self._last_spoke_ago is not None and self._last_spoke_read_at is not None:
            spoke_ago = self._last_spoke_ago + max(0.0, ts - self._last_spoke_read_at)
        local = datetime.fromtimestamp(ts, tz=self._tz)
        self._roll_daily_counter(local.date())
        return OutreachGateInputs(
            enabled=self.enabled,
            turn_in_flight=self._turn_in_flight(),
            local_hour=local.hour,
            quiet_start_hour=self.quiet_start_hour,
            quiet_end_hour=self.quiet_end_hour,
            seconds_since_last_outreach=(
                None if self._last_outreach_at is None else ts - self._last_outreach_at
            ),
            min_cooldown_sec=self.min_cooldown_sec,
            sent_today=self._sent_today,
            daily_cap=self.daily_cap,
            seconds_since_juniper_spoke=spoke_ago,
            recent_chat_sec=self.recent_chat_sec,
            rest_drive_cooldown_sec=(
                None
                if self.rest_drive_reader is None
                else self.rest_drive_reader.cooldown_sec(
                    self.min_cooldown_sec, datetime.fromtimestamp(ts, tz=timezone.utc)
                )
            ),
            arousal_level=(
                None
                if self.arousal_reader is None
                else self.arousal_reader.level(datetime.fromtimestamp(ts, tz=timezone.utc))
            ),
        )

    def _strain_gate_inputs(self) -> OutreachGateInputs:
        """The gate as the strain report sees it: no daily cap (it does not spend the cap)."""
        return replace(self._gate_inputs(), daily_cap=-1)

    def status(self) -> Dict[str, Any]:
        """Operator-visible runtime state (backs the debug endpoint)."""
        inputs = self._gate_inputs()
        return {
            "enabled": self.enabled,
            "running": bool(self._task and not self._task.done()),
            "tick_interval_sec": self.tick_interval_sec,
            "last_tension_reason": (
                None
                if self._last_tension_reason is None
                else {
                    "target_id": self._last_tension_reason.target_id,
                    "run_length": self._last_tension_reason.run_length,
                    "peak_deviation_pressure": self._last_tension_reason.peak_deviation_pressure,
                    "sustained_load_pressure": self._last_tension_reason.sustained_load_pressure,
                    "sustained_load_pressure_channel": self._last_tension_reason.sustained_load_pressure_channel,
                    "sustained_load_pressure_node_id": self._last_tension_reason.sustained_load_pressure_node_id,
                }
            ),
            "min_cooldown_sec": self.min_cooldown_sec,
            "daily_cap": self.daily_cap,
            "quiet_hours": [self.quiet_start_hour, self.quiet_end_hour],
            "timezone": self.timezone_name,
            "connections": len(self._connections),
            "sent_today": self._sent_today,
            "sent_today_recovered": self._sent_today_recovered,
            "sent_today_recovery_failures": self._recovery_failures,
            "seconds_since_last_outreach": inputs.seconds_since_last_outreach,
            "rest_drive": (
                None if self.rest_drive_reader is None else self.rest_drive_reader.view().as_dict()
            ),
            "rest_drive_cooldown_sec": inputs.rest_drive_cooldown_sec,
            "arousal": (
                None if self.arousal_reader is None else self.arousal_reader.view().as_dict()
            ),
            "block_reason": outreach_block_reason(inputs),
            "strain_report": {
                "enabled": self.strain_report_enabled,
                "min_episode_sec": self.strain_report_min_episode_sec,
                "history_recovered": self._strain_history is not None,
                "last": self._strain_last,
            },
            "economy": {"mode": self.economy_mode, **self._binder.status()},
            "last_result": dict(self._last_result),
        }

    def live_session_id(self) -> str | None:
        """Newest connected socket that has a session_id. None if none — no fallback."""
        for entry in reversed(list(self._connections.values())):
            sid = entry.get("session_id")
            if sid:
                return str(sid)
        return None

    def _active_session_id(self) -> str:
        """Session to persist into: the newest connection that has one."""
        return self.live_session_id() or self.fallback_session_id

    async def _should_roll(self) -> bool:
        """Real trigger check (2026-08-16) -- see module docstring.

        Stores the reason on `self._last_tension_reason` (readable from
        `status()` and threaded into `OutreachContext` by `_gather_context`)
        so a real fire is inspectable, not just a bare bool. Never raises:
        the injected evaluator (`scripts.tension_outreach_trigger.
        current_run` by default) already degrades to `None` on any failure,
        and this method treats `None` as "don't fire" -- the honest failure
        mode for a broken trigger is silence, not a false positive.

        Run off the event loop via `asyncio.to_thread`: the default evaluator
        is a synchronous Postgres round trip (`sqlalchemy` has no async
        driver wired here), and Hub runs a single uvicorn worker -- a
        blocking DB call straight in this coroutine would stall every
        connected websocket and in-flight chat turn for however long
        Postgres takes to answer, same reasoning `_gather_context`'s `_safe`
        already applies to its own DB reads two methods down.
        """
        try:
            reason = await asyncio.to_thread(self._trigger_evaluator)
        except Exception as exc:  # noqa: BLE001 - a broken trigger must not crash the tick
            logger.warning(
                "endogenous_outreach_trigger_evaluator_failed caller=should_roll err=%s", exc
            )
            reason = None
        self._last_tension_reason = reason
        return reason is not None

    async def _fetch_fresh_tension_reason(self) -> Optional[Any]:
        """A live, uncached trigger-evaluator read for a caller that is not
        the periodic tick.

        `offer_message` (below) can be called minutes after the last organic
        tick -- `self._last_tension_reason` is `_should_roll()`'s field, only
        as fresh as the last periodic run, and unlocked shared state a
        concurrent tick can overwrite. Grounding a fabrication check in a
        stale reason would license naming a signal that was true minutes ago
        but is not true for THIS message. Same evaluator, same never-raise,
        degrade-to-None-on-failure contract as `_should_roll()`'s own call --
        deliberately does not read or write `self._last_tension_reason`.
        """
        try:
            return await asyncio.to_thread(self._trigger_evaluator)
        except Exception as exc:  # noqa: BLE001 - a broken trigger must not block a send
            logger.warning(
                "endogenous_outreach_trigger_evaluator_failed caller=offer_message err=%s", exc
            )
            return None

    def _named_ungrounded_terms(
        self,
        text: str,
        tension_reason: Optional[Any],
        correlation_id: str,
        *,
        context_texts: Optional[Iterable[str]] = None,
    ) -> List[str]:
        """Shared closed-vocabulary grounding check (see module docstring's
        "CLOSED-VOCABULARY GROUNDING GUARD" section) -- both delivery paths
        (`_outreach_once` and `offer_message`) call this so the enforcement
        cannot diverge between them. Logs and returns the offending terms;
        the caller decides what to do with a non-empty result.

        ``context_texts``: this tick's talkable content (prior previews,
        curiosity summaries) whose compound registry names count as grounded.
        """
        offending_terms = find_ungrounded_signal_mentions(
            text,
            grounded_signal_names(
                tension_reason, context_texts=list(context_texts or ())
            ),
        )
        if offending_terms:
            logger.warning(
                "endogenous_outreach_named_ungrounded_signal corr=%s terms=%s",
                correlation_id,
                offending_terms,
            )
        return offending_terms

    # -- the tick ----------------------------------------------------------

    async def maybe_outreach(self, *, force: bool = False) -> Dict[str, Any]:
        """One decision cycle. Returns a status dict; never raises.

        ``force`` skips the trigger check and NOTHING else — every safety gate
        still applies, including ``enabled``. The debug endpoint that calls this
        is unauthenticated, so a carve-out here would make "off by default" a
        lie that one POST could undo.
        """
        await self._recover_sent_today()
        if self._send_lock.locked():
            # Never reaches `_outreach_once` -- pass `force` explicitly
            # rather than reading any shared instance attribute. Review
            # finding, 2026-08-22: an earlier version of this patch set
            # `self._last_forced` here for `_record` to read back later, but
            # that is unlocked shared state -- a concurrent lock-holding
            # tick's own eventual `_record()` call (after its `_generate`
            # await resumes) could read THIS call's leftover value instead
            # of its own, persisting the wrong `forced` flag. Passing it as
            # a parameter removes the shared-state read entirely.
            return self._record(
                {"outreach": False, "reason": "already_sending"}, forced=force, tension_reason=None
            )
        async with self._send_lock:
            # Body economy Patch C3b: a SHADOW bid, logged beside this tick's real outcome and
            # never obeyed (scripts/physiology_shadow.py). Placed only where the tick would
            # compose (or where strain alone holds it); settled here with the real outcome.
            from scripts.physiology_shadow import ShadowBid, real_from_result

            shadow = ShadowBid(family="hub.outreach", verb="say", tier=2, object_ref="juniper",
                               component="endogenous_outreach")
            token = _TICK_ECONOMY.set(None)
            sent = False
            try:
                result = await self._outreach_once(force=force, shadow=shadow)
                sent = bool(result.get("outreach"))
            except BaseException:
                shadow.settle("blocked:error")
                raise
            finally:
                self.release_subjects(self._tick_claims)
                self._tick_claims = set()
                economy = _TICK_ECONOMY.get()
                _TICK_ECONOMY.reset(token)
                # Patch D: the want THIS attempt was admitted on is spent (sent or not); a held one stays
                # open for its next check. Nothing else is closed (a duplicate, a forced send, shadow mode).
                if economy and economy.get("admit") and economy.get("want_id"):
                    await self._binder.close(TICK_KEY, sent=sent, want_id=str(economy["want_id"]))
            shadow.settle(real_from_result(result), act_correlation_id=result.get("correlation_id"))
            return result

    def claim_subjects(self, subjects: Iterable[str]) -> set:
        """Claim the subjects no other composer holds; returns the ones claimed. Never awaits, so
        check-and-claim is atomic on the event loop."""
        got = {str(x) for x in subjects if str(x or "") and str(x) not in self._claimed_subjects}
        self._claimed_subjects.update(got)
        return got

    def release_subjects(self, subjects: Iterable[str]) -> None:
        for x in list(subjects or ()):
            self._claimed_subjects.discard(str(x))

    async def _choice_topics(self, ctx: OutreachContext, said: Dict[str, set]) -> List[Any]:
        """The topics this tick may show (``outreach_choice``): the daydream, then each topic
        source's material, minus subjects already decided (``said``) and subjects another composer
        holds; freshest first, at most ``choice_max_options``. Claims what it returns. Never raises."""
        from scripts.outreach_choice import OutreachTopic, clip, filter_unsaid, rank_topics

        topics: List[Any] = []
        if ctx.daydream and ctx.daydream_id:
            age_sec, caption, sha = _daydream_parts(ctx.daydream)
            topics.append(OutreachTopic(
                subject=ctx.daydream_id,
                kind="daydream",
                observed_at=datetime.fromtimestamp(time.time() - float(age_sec), tz=timezone.utc),
                option_text=clip(f"A daydream: {caption}", 400),
                prompt_text=(
                    f"A daydream, {_daydream_age_phrase(age_sec)}. Your reverie diffusions generate an "
                    f"image from whatever you are thinking about, then look at what came out. It is "
                    f"yours, not something Juniper showed you; do not just describe it back: {caption}"
                ),
                artifact_sha256=sha,
            ))
        for source in list(self.topic_sources):
            try:
                found = await asyncio.wait_for(source(), timeout=30.0)
                # Duck-typed, not isinstance: a reloaded module would make a second OutreachTopic class.
                topics.extend(t for t in (found or []) if str(getattr(t, "subject", "") or ""))
            except Exception as exc:  # noqa: BLE001 -- one source failing must not end the tick
                logger.warning("endogenous_outreach_topic_source_failed source=%s err=%s",
                               getattr(source, "__qualname__", source), exc)
        topics, dropped = filter_unsaid(topics, said)
        if dropped:
            logger.info("endogenous_outreach_topics_already_said subjects=%s", ",".join(dropped))
        topics = [t for t in topics if t.subject not in self._claimed_subjects]
        ranked = rank_topics(topics, self.choice_max_options) if topics else []
        self._tick_claims |= self.claim_subjects(t.subject for t in ranked)
        return [t for t in ranked if t.subject in self._tick_claims]

    def _choice_situation(self, *, force: bool, tension_reason: Any, topics: Sequence[Any]) -> Dict[str, Any]:
        """What Orion saw around the pick (flat, small): why the tick fired, the moment, the options."""
        from scripts.outreach_choice import evidence_line

        inp = self._gate_inputs()
        spoke = inp.seconds_since_juniper_spoke
        return {
            "trigger": "forced" if force else ("tension" if tension_reason is not None else "daydream"),
            "options_shown": len(topics),
            "option_kinds": ",".join(sorted({str(t.kind) for t in topics})),
            "arousal": inp.arousal_level,
            "local_hour": inp.local_hour,
            "sent_today": inp.sent_today,
            "juniper_spoke_min_ago": None if spoke is None else int(round(float(spoke) / 60.0)),
            # The rows the shown person / chat-thread topics stand on ("<rank>=<ref> ...").
            "evidence": evidence_line(topics),
        }

    async def _settle_pick(
        self, text: str, topics: Sequence[Any], *, decision_key: str, correlation_id: str, force: bool,
        tension_reason: Any, care_promoted: bool = False,
    ) -> Tuple[str, Any, Dict[str, Any], Optional[Dict[str, Any]]]:
        """Read Orion's pick, publish the choice, and return ``(body, chosen_topic, row_fields,
        early)``. ``early`` is the decision-row result when nothing goes further this tick
        (declined, no pick, invalid pick, a pick with no message); None to continue to the
        message checks. One ``PersonalityChoiceV1`` per readable pick, whatever happens after."""
        from scripts.outreach_choice import (
            INVALID_PICK_REASON,
            NO_PICK_REASON,
            Pick,
            build_choice,
            choice_record,
            parse_pick,
        )

        pick = parse_pick(text, len(topics), is_pass=is_pass_response)
        if pick.kind == "chosen":
            # "Pick: 2 ... PASS" with a Why Juniper line after it: the line hides a trailing PASS.
            stripped, _why = split_why_juniper(pick.body)
            if stripped and is_pass_response(stripped):
                pick = Pick("declined", None, pick.body, "pass")
        try:
            choice = build_choice(
                decision_key=decision_key, topics=topics, pick=pick, occurred_at=datetime.now(timezone.utc),
                situation=self._choice_situation(force=force, tension_reason=tension_reason, topics=topics),
                act_id=decision_key, correlation_id=correlation_id, care_promoted=care_promoted,
            )
        except Exception as exc:  # noqa: BLE001 -- the tick never raises; the row still records the pick
            logger.warning("endogenous_outreach_choice_build_failed corr=%s err=%s", correlation_id, exc)
            choice = None
        published = await self._publish_choice(choice) if choice is not None else False
        fields: Dict[str, Any] = {
            "choice": {**choice_record(topics, pick, choice.choice_id if choice else None), "published": published},
        }
        chosen = topics[pick.index] if pick.kind == "chosen" and pick.index is not None else None
        logger.info("endogenous_outreach_pick corr=%s pick=%s shape=%s chosen=%s options=%d", correlation_id,
                    pick.kind, pick.shape, chosen.subject if chosen else None, len(topics))
        if pick.kind == "declined":
            # Orion's decline is a decision about every shown read too: the readings door counts these
            # finding ids as told (it treats its own orion_passed the same way) and does not send them.
            declined_ids = [f for t in topics for f in (getattr(t, "finding_ids", ()) or ())]
            for t in topics:
                if getattr(t, "on_declined", None) is not None:
                    try:
                        t.on_declined()
                    except Exception as exc:  # noqa: BLE001 -- the decision row is the authority
                        logger.warning("endogenous_outreach_topic_on_declined_failed subject=%s err=%s",
                                       t.subject, exc)
            early = {"outreach": False, "reason": ORION_DECLINED_REASON, "pass_shape": pick.shape}
            if declined_ids:
                early["finding_ids"] = declined_ids
            return pick.body, None, fields, early
        if pick.kind == "missing":
            return pick.body, None, fields, {"outreach": False, "reason": NO_PICK_REASON}
        if pick.kind == "invalid":
            return pick.body, None, fields, {"outreach": False, "reason": INVALID_PICK_REASON}
        if not pick.body.strip():
            return pick.body, chosen, fields, {"outreach": False, "reason": "empty_generation"}
        return pick.body.strip(), chosen, fields, None

    async def _publish_choice(self, choice: Any) -> bool:
        """Publish one ``PersonalityChoiceV1`` on ``orion:personality:choice``. Best-effort; never raises."""
        from orion.schemas.personality import PERSONALITY_CHOICE_CHANNEL, PERSONALITY_CHOICE_KIND

        if self._bus is None:
            logger.warning("endogenous_outreach_choice_not_published choice_id=%s reason=no_bus", choice.choice_id)
            return False
        try:
            from uuid import NAMESPACE_URL, uuid5

            try:
                corr = UUID(str(choice.act_id))
            except (TypeError, ValueError):
                corr = uuid5(NAMESPACE_URL, choice.choice_id)
            env = BaseEnvelope(kind=PERSONALITY_CHOICE_KIND, source=_source_ref(), correlation_id=corr,
                               payload=choice.model_dump(mode="json"))
            await self._bus.publish(PERSONALITY_CHOICE_CHANNEL, env)
        except Exception as exc:  # noqa: BLE001
            logger.warning("endogenous_outreach_choice_publish_failed choice_id=%s err=%s", choice.choice_id, exc)
            return False
        logger.info(
            "endogenous_outreach_choice_published choice_id=%s chosen=%s declined_all=%s options=%d",
            choice.choice_id, choice.chosen.key if choice.chosen else None, choice.declined_all,
            len(choice.alternatives) + (1 if choice.chosen else 0),
        )
        return True

    @property
    def economy_binding(self) -> bool:
        """True when Hub outreach obeys its body-economy bid (``ORION_PHYSIOLOGY_BID_HUB_OUTREACH=on``)."""
        return self.economy_mode == "on"

    def _day_end(self) -> Optional[datetime]:
        """End of Juniper's waking day (the quiet hours' start), the bound of a pace hold. Never raises."""
        try:
            from orion.physiology.attention_pacing import waking_end

            tz = str(getattr(self._tz, "key", "") or "UTC")
            return waking_end(datetime.now(timezone.utc), tz=tz, start_hour=self.quiet_end_hour,
                              end_hour=self.quiet_start_hour)
        except Exception:  # noqa: BLE001 -- no day bound: the family window applies
            return None

    async def economy_admit(self, *, door: str, key: str, cap_counted: bool = True,
                            forced: bool = False, window_s: Optional[float] = None) -> Tuple[bool, Dict[str, Any]]:
        """Patch D for a door that composes its own message (reading / self / office findings).

        Call after the door's own gates pass and BEFORE composing. Returns ``(admit, economy)``:
        ``admit`` False means the body economy holds this want -- record ``economy_held`` and keep it
        pending (the door retries on its next tick; the hold ends by the 1 h window at the latest).
        ``economy`` goes into the door's decision rows (``result_json.economy``); ``{}`` in shadow mode.
        After an admitted attempt ends, call ``economy_done``. Never raises."""
        if not self.economy_binding:
            return True, {}
        full = f"{door}:{key}"
        try:
            v = await self._binder.bind(full, door=door, cap_counted=cap_counted, forced=forced, window_s=window_s,
                                        day_end=None if window_s is not None else self._day_end())
            return v.admit, self._binder.record(full, v)
        except Exception:  # noqa: BLE001 -- never hold a message because this code failed
            logger.warning("outreach_economy_admit_failed door=%s key=%s", door, key, exc_info=True)
            return True, {"mode": "on", "verdict": "no_answer:admit_failed", "admit": True}

    async def economy_done(self, *, door: str, key: str, sent: bool) -> None:
        """The door's attempt on an admitted want ended (sent or not). Never raises."""
        if not self.economy_binding:
            return
        try:
            await self._binder.close(f"{door}:{key}", sent=sent)
        except Exception:  # noqa: BLE001
            logger.info("outreach_economy_done_failed door=%s key=%s", door, key)

    def _strain_shadow_bid_due(self) -> bool:
        """True at most once per ``max(min_cooldown_sec, STRAIN_SHADOW_BID_MIN_WINDOW_SEC)``.

        A strain-held tick is one candidate want ("say something to Juniper"), held by strain.
        The tick repeats every ``tick_interval_sec`` (10 s live), so bidding on every tick put
        ~360 hub.outreach rows an hour into want_ledger while real sends were a few a day. That
        swelled Tier 2's funded-want count, which the exploration floor divides by, and filled the
        shadow-vs-real table with copies of one decision. A real send cannot happen more than once
        per cooldown, so the held want is re-bid once per cooldown window.

        Marks a bid ATTEMPT (also when the shadow is off or ``place()`` fails). The window is one
        held want per cooldown, not one per strain episode: it is not reset when strain clears.
        It lives in memory, so a Hub restart bids on its first strain-held tick (one row per
        restart, not the old flood). A forced (debug) call bids without using up the window.
        """
        now = self._monotonic()
        window = max(self.min_cooldown_sec, STRAIN_SHADOW_BID_MIN_WINDOW_SEC)
        if self._strain_shadow_bid_at is not None and now - self._strain_shadow_bid_at < window:
            return False
        self._strain_shadow_bid_at = now
        return True

    async def _spoke_ago(self) -> Optional[float]:
        self._last_spoke_read_at = time.time()
        try:
            return await asyncio.to_thread(_seconds_since_juniper_spoke)
        except Exception as exc:  # noqa: BLE001 - unknown, so this gate does not block
            logger.warning("endogenous_outreach_last_spoke_read_failed err=%s", exc)
            return None

    async def _outreach_once(self, *, force: bool, shadow: Any = None) -> Dict[str, Any]:
        compose_started_at = time.time()
        if self.rest_drive_reader is not None:
            await self.rest_drive_reader.refresh(self._bus)
        if self.arousal_reader is not None:
            await self.arousal_reader.refresh(self._bus)
        # Cheap gates first: the DB read for recent_chat only happens when nothing else blocks.
        await self._refresh_rest()
        blocked = self._rest_block() or outreach_block_reason(self._gate_inputs())
        if not blocked:
            self._last_spoke_ago = await self._spoke_ago()
            blocked = outreach_block_reason(self._gate_inputs())
        if blocked == AROUSAL_STRAINED_REASON and shadow is not None and (force or self._strain_shadow_bid_due()):
            # Strain alone holds this tick: the gate the economy is meant to replace. Bid, and
            # record the real outcome as the strain hold whatever the strain report door does
            # (that door's message is a report about strain, not this want). Once per window:
            # a strain hold repeats on every 10 s tick, but it is one held want, not 360 an hour.
            shadow.place()
            shadow.real = f"blocked:{AROUSAL_STRAINED_REASON}"
        if blocked == "daily_cap" and self.strain_report_enabled:
            # The strain report does not spend the daily cap (attention_pacing.CAP_EXEMPT_SOURCES), so a
            # full cap must not silence it either (review finding, 2026-11-10): judge its gate cap-free.
            if outreach_block_reason(self._strain_gate_inputs()) == AROUSAL_STRAINED_REASON:
                self._last_tension_reason = None
                return await self._strain_report_once(force=force, compose_started_at=compose_started_at)
        if blocked == AROUSAL_STRAINED_REASON and self.strain_report_enabled:
            # Strain is the only gate holding (it is checked last), so every other gate passed.
            # The strain report door may pass this one refusal, once per long episode.
            self._last_tension_reason = None
            return await self._strain_report_once(force=force, compose_started_at=compose_started_at)
        if blocked:
            # Same staleness reasoning as the `force` branch below: this
            # tick never reached `_should_roll()`, so whatever reason the
            # LAST organic tick set is not "the current trigger state" --
            # it may be many ticks (quiet hours can span hours) old.
            # `status()` reporting it unchanged would let an operator
            # mistake a stale episode for one active right now.
            self._last_tension_reason = None
            return self._record({"outreach": False, "reason": blocked}, forced=force, tension_reason=None)

        # Captured into a LOCAL variable, not read back from
        # `self._last_tension_reason` at each `_record()` call below --
        # review finding, 2026-08-22: `self._last_tension_reason` is
        # unlocked shared state, and this coroutine is about to `await`
        # several times (`_gather_context`, `_generate`) during which a
        # concurrent tick (the periodic loop, or the unauthenticated debug
        # trigger) can reassign it. A local snapshot taken right here is
        # immune to that -- it belongs to this call's own stack frame, not
        # the shared instance.
        tension_reason: Optional[Any] = None
        peeked_daydream: Any = _NOT_PEEKED
        used_prior_ids: set = set()
        used_curiosity_ids: set = set()
        used_daydream_ids: set = set()
        # Subjects the tick already decided about (choice point): {subject: {versions}}.
        said: Dict[str, set] = {}
        if force:
            # A forced (debug-endpoint) call skips the trigger check
            # entirely -- it must not carry over whatever reason the LAST
            # organic tick set, or a manual trigger would misattribute
            # itself to a stale (possibly minutes-old) tension episode.
            self._last_tension_reason = None
        else:
            from scripts.endogenous_outreach_decisions import (
                fetch_recently_used_outreach_content_ids,
            )

            try:
                used_prior_ids, used_curiosity_ids, used_daydream_ids = await asyncio.to_thread(
                    fetch_recently_used_outreach_content_ids,
                    lookback_days=CONTENT_NOVELTY_LOOKBACK_DAYS,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "endogenous_outreach_used_ids_failed err=%s", exc
                )
                used_prior_ids, used_curiosity_ids, used_daydream_ids = set(), set(), set()
            if self.choice_enabled:
                from scripts.endogenous_outreach_decisions import fetch_said_outreach_subjects
                from scripts.outreach_choice import SUBJECT_LOOKBACK_DAYS

                try:
                    said = await asyncio.to_thread(fetch_said_outreach_subjects,
                                                   lookback_days=SUBJECT_LOOKBACK_DAYS)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("endogenous_outreach_said_subjects_failed err=%s", exc)
                    said = {}
                # A daydream Orion picked or declined at the choice point is used, like a sent one.
                used_daydream_ids = set(used_daydream_ids) | {k for k in said if k.startswith("daydream:")}

            fired = await self._should_roll()
            tension_reason = self._last_tension_reason
            if not fired:
                # No body-spark. Still fire if Orion has a *novel* daydream: the tick's own
                # material once the investigate-line lanes left it (door policy, 2026-11-10).
                # One cheap read; gather reuses it.
                try:
                    peeked_daydream = await asyncio.to_thread(_fetch_current_daydream)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("endogenous_outreach_daydream_peek_failed err=%s", exc)
                    peeked_daydream = None
                if peeked_daydream is None:
                    return self._record(
                        {"outreach": False, "reason": "no_tension_trigger"},
                        forced=force,
                        tension_reason=tension_reason,
                    )
                if daydream_content_id(peeked_daydream[1]) in used_daydream_ids:
                    return self._record(
                        {"outreach": False, "reason": "content_already_used",
                         "daydream_id": daydream_content_id(peeked_daydream[1])},
                        forced=force,
                        tension_reason=tension_reason,
                    )

        session_id = self._active_session_id()
        ctx = await self._gather_context(session_id, daydream=peeked_daydream)
        if not force:
            ctx = apply_content_novelty(
                ctx,
                used_prior_ids=used_prior_ids,
                used_curiosity_ids=used_curiosity_ids,
                used_daydream_ids=used_daydream_ids,
            )
        topics: List[Any] = []
        if self.choice_enabled:
            topics = await self._choice_topics(ctx, said)
        talkable = bool(topics) if self.choice_enabled else has_talkable_content(ctx)
        if not force and not talkable:
            # No novel topic. Distinguish spark-without-topic from
            # prior-solo with only already-said content.
            reason = (
                "tension_without_content"
                if tension_reason is not None
                else "content_already_used"
            )
            return self._record(
                {"outreach": False, "reason": reason},
                forced=force,
                tension_reason=tension_reason,
                grounding=grounding_summary(ctx),
            )
        prompt = build_outreach_prompt(ctx, self._tz, topics=topics)
        if not prompt:
            # No `grounding` on this row on purpose: the key means "lanes that
            # reached the prompt", and there is no prompt. `is_empty()` ignores
            # `embodied_presence` (and, since 2026-11-10, counts the daydream),
            # so a populated camera lane CAN land here -- recording it would
            # assert a lane reached a prompt that was never built. `reason`
            # already separates this row from a gated one.
            return self._record(
                {"outreach": False, "reason": "no_grounding_context"},
                forced=force,
                tension_reason=tension_reason,
            )
        # A local, not an instance attribute. Same reasoning as `forced` above
        # (2026-08-22 review): shared state read back after an `await` can be
        # overwritten by a concurrent tick, and `offer_message` -- a second,
        # live-wired producer of decision rows that never builds an
        # `OutreachContext` -- would inherit whatever the last cycle left.
        grounding = grounding_summary(ctx)
        if topics:
            grounding["choice_topics"] = [t.subject for t in topics]

        # The compose point. The want's id IS this compose's correlation id, so the decision joins
        # the outreach act (grammar_acts.correlation_id).
        # What this compose would talk about, for the market's care term (personality rev 4): the shown
        # topics' option texts. None with no topics (the choice point off): care 0, as before.
        from scripts.outreach_choice import outreach_object_text

        bid_object_text = outreach_object_text(topics)
        if self.economy_binding:
            # Patch D: obey the binding bid (scripts/outreach_bind.py). Held -> no compose this tick;
            # the want re-bids at the market's relief time and composes by its window's end at the latest.
            # Checked here, not before the content reads: a tick with nothing to say records why
            # (no_tension_trigger, content_already_used), never ``economy_held``. Inside a hold this
            # re-uses the last answer without a bid (outreach_bind ``waiting:``).
            try:
                verdict = await self._binder.bind(TICK_KEY, door=TICK_KEY, cap_counted=True, forced=force,
                                                  day_end=self._day_end(), object_text=bid_object_text)
            except Exception:  # noqa: BLE001 -- never hold a message because this code failed
                logger.warning("outreach_economy_bind_failed", exc_info=True)
                from orion.physiology.binding import BindVerdict

                verdict = BindVerdict(True, "no_answer:bind_failed")
            economy = self._binder.record(TICK_KEY, verdict)
            _TICK_ECONOMY.set(economy)
            if not verdict.admit:
                return self._record(
                    {"outreach": False,
                     "reason": DUPLICATE_ECONOMY_REASON if verdict.why == "duplicate" else ECONOMY_HELD_REASON},
                    forced=force, tension_reason=tension_reason, grounding=grounding)
            # A forced verdict owns no want (record() leaves want_id out): a fresh id, never a held want's.
            correlation_id = str(economy.get("want_id") or uuid4())
        elif shadow is not None:
            correlation_id = shadow.want_id
            shadow.object_text = bid_object_text
            shadow.place()
        else:
            correlation_id = str(uuid4())
        decision_key = correlation_id  # this compose's want id: the choice id (outreach:<key>)
        retrieval_query = outreach_retrieval_query(ctx)
        if topics:
            from orion.cognition.recall_query import cap_retrieval_query

            retrieval_query = cap_retrieval_query("; ".join(t.option_text for t in topics)) or retrieval_query
        # The picture goes on the generate only when the daydream is the only thing
        # this tick can speak about. Among several topics the pick is not known yet,
        # and a re-post before that pick would burn the once-ever cap on a message
        # about something else. That case looks again after the pick, below.
        frame, prompt, gen_extra, shown, looked_before = await self._picture_before_generate(
            ctx, topics, prompt, correlation_id,
        )
        raw_text, gen_debug = await self._generate(
            prompt, session_id, correlation_id,
            **({"retrieval_query": retrieval_query} if retrieval_query else {}),
            **({"payload_extras": gen_extra} if gen_extra else {}),
        )
        # _generate() may have fallen back to a SECOND attempt on a fresh
        # correlation_id (agent-lane timeout -> chat retry, see its own
        # docstring) -- gen_debug["correlation_id"] names whichever attempt
        # actually produced this result, so delivery/audit below stay
        # attached to the real generation, not the abandoned one. Falls back
        # to the original local var for callers/tests that stub _generate()
        # and never set this key.
        correlation_id = str(gen_debug.get("correlation_id") or correlation_id)
        # Staging can drop a frame the lookup just called live. The early re-post
        # row, if any, is already written. The outcome follows what this generate staged.
        frame = _frame_if_unstaged(frame, gen_debug)

        def finish(result: Dict[str, Any]) -> Dict[str, Any]:
            # ``frame`` and ``correlation_id`` are the ones this tick settled on, including a
            # re-post that happened after the pick. A re-post's cap row was written before the
            # generate; this row is the outcome, and it still carries the attach.
            row = frame.decision(correlation_id) if frame is not None else None
            if row:
                result = {**result, "attach": row}
            return self._record(
                result, forced=force, tension_reason=tension_reason, grounding=grounding,
            )

        # Strip here as well as in _generate: this is where the ship/drop
        # decision is made, so whitespace-only output must not slip past on the
        # assumption that the producer already normalized it.
        text = str(raw_text or "").strip()
        if not text:
            return finish(
                {"outreach": False, "reason": no_text_reason(gen_debug), "generation": gen_debug},
            )
        # The choice point: which topic Orion picked, or none. Fields every later row of this
        # tick carries (the subject ledger reads ``choice`` back; the readings door reads
        # ``finding_ids``). Empty when no topics were shown (the one-topic prompt).
        choice_fields: Dict[str, Any] = {}
        chosen_topic: Any = None
        if topics:
            economy_now = _TICK_ECONOMY.get() or {}
            text, chosen_topic, choice_fields, early = await self._settle_pick(
                text, topics, decision_key=decision_key, correlation_id=correlation_id, force=force,
                tension_reason=tension_reason,
                care_promoted=bool(isinstance(economy_now, dict) and economy_now.get("care_promoted")))
            if early is not None:
                return finish({**choice_fields, **early, "generation": gen_debug})
        elif is_pass_response(text):
            return finish(
                {"outreach": False, "reason": "orion_passed", "pass_shape": pass_shape(text),
                 "generation": gen_debug},
            )
        # Door policy (2026-11-10): the composer says why this is for Juniper on its last line.
        # Missing or empty -> not sent. Checked here, before the vocabulary guard reads the body.
        text, why_juniper = split_why_juniper(text)
        if text and is_pass_response(text):
            # "... PASS" then a Why Juniper line: the line hid the trailing PASS (review finding).
            return finish(
                {**choice_fields, "outreach": False,
                 "reason": ORION_DECLINED_REASON if topics else "orion_passed",
                 "pass_shape": pass_shape(text), "generation": gen_debug},
            )
        # The chosen read's finding ids go on the rows the readings door counts as told (sent,
        # no_why_juniper) and on no other row: a tick compose failure is not that door's failure.
        told_fields: Dict[str, Any] = {}
        if chosen_topic is not None and getattr(chosen_topic, "finding_ids", None):
            told_fields = {"finding_ids": list(chosen_topic.finding_ids), "seed_id": chosen_topic.seed_id}
        if not why_juniper or not text:
            return finish(
                {**choice_fields, **told_fields, "outreach": False, "reason": NO_WHY_JUNIPER_REASON,
                 "generation": gen_debug},
            )

        # Closed-vocabulary grounding guard (2026-09-08) -- see module
        # docstring's "CLOSED-VOCABULARY GROUNDING GUARD" section. A real,
        # registered internal-signal name asserted as current fact that is
        # NOT true this tick (`grounded_signal_names`) is fabrication --
        # the exact shape of both the original harness_closure incident and
        # the follow-up one where Orion restated it from its own recent
        # turn. This is deterministic closed-vocabulary schema enforcement
        # against `scripts.outreach_vocabulary`'s registry, not a fuzzy
        # "does this look suspicious" text classifier.
        offending_terms = self._named_ungrounded_terms(
            text,
            tension_reason,
            correlation_id,
            context_texts=list(ctx.open_prior_previews) + list(ctx.curiosity_summaries)
            + ([chosen_topic.option_text] if chosen_topic is not None else []),
        )
        if offending_terms:
            return finish(
                {
                    **choice_fields,
                    "outreach": False,
                    "reason": "named_ungrounded_signal",
                    "generation": gen_debug,
                    "offending_terms": offending_terms,
                },
            )

        # Re-gate immediately before delivery. Generation is a bus RPC bounded
        # by timeout_sec (default 60s), and Juniper can easily start typing
        # inside that window -- a gate checked only at the top of the tick would
        # let outreach talk straight over a turn that began mid-generation.
        # Re-read arousal too: the reading cached at the top of the tick is as old as the compose,
        # and a compose past 360 s (agent lane 210 s + chat fallback) read it as stale -> unknown,
        # so strain that began mid-compose could not hold the send (live 10-12/10-13, 4 times).
        if self.arousal_reader is not None:
            await self.arousal_reader.refresh(self._bus)
        blocked_now = outreach_block_reason(self._gate_inputs())
        if not blocked_now:
            # Composing can take minutes (agent lane, then a chat-lane fallback). If Juniper
            # spoke meanwhile, this message answers a conversation that has moved on: drop it.
            # Live 2026-10-09: composed 01:58:20, she wrote 01:58:27-01:59:56, sent 02:04:07.
            try:
                if await asyncio.to_thread(_juniper_spoke_since, compose_started_at):
                    blocked_now = "juniper_spoke"
            except Exception as exc:  # noqa: BLE001
                logger.warning("endogenous_outreach_spoke_since_read_failed err=%s", exc)
        if blocked_now:
            logger.info(
                "endogenous_outreach_dropped_after_generation corr=%s reason=%s chars=%d",
                correlation_id,
                blocked_now,
                len(text),
            )
            return finish(
                {
                    **choice_fields,
                    "outreach": False,
                    "reason": f"{blocked_now}_after_generation",
                    "generation": gen_debug,
                },
            )

        # Delivery is certain. One helper looks (only if this tick has not already),
        # rewrites when a picture comes back, and decides what the message records.
        picture = await self._picture_after_pick(
            frame=frame, shown=shown, looked_before=looked_before, ctx=ctx, topics=topics,
            chosen_topic=chosen_topic, prompt=prompt, text=text, why_juniper=why_juniper,
            gen_debug=gen_debug, correlation_id=correlation_id, retrieval_query=retrieval_query,
            tension_reason=tension_reason, compose_started_at=compose_started_at,
            session_id=session_id,
        )
        frame = picture["frame"]
        if picture["drop"]:
            dropped = {
                **choice_fields, "outreach": False,
                "reason": f"{picture['reason']}_after_generation",
                "generation": picture["debug"],
            }
            if picture.get("picture_generate"):
                dropped["picture_generate"] = picture["picture_generate"]
            return finish(dropped)
        text = picture["text"]
        why_juniper = picture["why"]
        gen_debug = picture["debug"]
        correlation_id = picture["correlation_id"]
        prompt = picture["prompt"]
        message_attach = picture["message_attach"]
        show_juniper = picture["show_juniper"]

        # Mint decision_id + capsule only once delivery is certain (after
        # abandoned agent-lane retries inside `_generate`, after PASS /
        # empty / named-ungrounded / post-generation gate drops). Shared
        # across WS payload, history client_meta, and decision-log PK.
        decision_id = str(uuid4())
        provenance = build_outreach_provenance(
            prompt_text=prompt,
            lanes=grounding,
            correlation_id=correlation_id,
            decision_id=decision_id,
        )
        # A picked topic's stored record text (a read's article summary) rides under Orion's words,
        # as the readings door delivers it; the checks above read only Orion's own words.
        appendix = str(getattr(chosen_topic, "appendix", "") or "").strip()
        delivered = f"{text}\n\n{appendix}" if appendix else text
        await self._deliver(
            text=delivered,
            session_id=session_id,
            correlation_id=correlation_id,
            model=gen_debug.get("fcc_model_label"),
            provenance=provenance,
            meta_extra={"attach": message_attach} if message_attach else None,
            pictures=[show_juniper] if show_juniper else None,
        )
        if chosen_topic is not None and chosen_topic.on_sent is not None:
            try:
                chosen_topic.on_sent()
            except Exception as exc:  # noqa: BLE001 -- the decision row is the authority
                logger.warning("endogenous_outreach_topic_on_sent_failed subject=%s err=%s",
                               chosen_topic.subject, exc)

        self._last_outreach_at = time.time()
        if not force:   # a forced (operator) send is not Orion spending Juniper's attention budget
            self._sent_today += 1
        logger.info(
            "endogenous_outreach_sent corr=%s session=%s chars=%d sent_today=%d",
            correlation_id,
            session_id,
            len(text),
            self._sent_today,
        )
        sent = {
            **choice_fields,
            **told_fields,
            "outreach": True,
            "reason": "sent",
            "correlation_id": correlation_id,
            "session_id": session_id,
            "chars": len(delivered),
            "generation": gen_debug,
            "decision_id": decision_id,
            "provenance": provenance,
            "why_juniper": why_juniper,
        }
        if picture.get("picture_generate"):
            # first: the only generate had the picture. rewrite: the delivered
            # text is the second generate. unseen: staging dropped the file.
            # not_shown: the cap may be burned, and this message does not carry it.
            sent["picture_generate"] = picture["picture_generate"]
        return finish(sent)

    # -- the strain report door (strain loop part 3) -------------------------

    async def _recover_strain_history(self) -> Optional[StrainReportHistory]:
        """Rebuild what this door already did from the decision log, once. Retried until it
        succeeds; None (unknown) keeps the door shut."""
        if self._strain_history is not None:
            return self._strain_history
        from scripts.endogenous_outreach_decisions import fetch_strain_report_history

        try:
            rows = await asyncio.to_thread(fetch_strain_report_history)
        except Exception as exc:  # noqa: BLE001
            logger.warning("strain_report_history_read_failed err=%s", exc)
            rows = None
        if rows is None:
            return None
        self._strain_history = StrainReportHistory.from_rows(rows, self._strain_tz)
        logger.info(
            "strain_report_history_recovered rows=%d reported=%d days=%s",
            len(rows), len(self._strain_history.reported_episodes),
            ",".join(sorted(self._strain_history.report_dates)) or "-",
        )
        return self._strain_history

    def _strain_record(
        self,
        result: Dict[str, Any],
        *,
        forced: bool,
        episode: Optional[str],
        composed: bool,
        grounding: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """One decision row for this door. Composed outcomes also update the in-memory history
        with the same rule a restart applies to the rows (StrainReportHistory.note)."""
        result.setdefault("door", STRAIN_REPORT_SOURCE)
        if episode:
            result.setdefault("strain_episode_since", episode)
        if composed:
            result["source"] = STRAIN_REPORT_SOURCE
            result["strain_composed"] = True
            if episode and self._strain_history is not None:
                self._strain_history.note(
                    episode=episode, reason=str(result.get("reason") or ""),
                    at=datetime.now(timezone.utc), tz=self._strain_tz,
                )
        self._strain_last = str(result.get("strain_report") or result.get("reason") or "")
        return self._record(result, forced=forced, grounding=grounding)

    async def _strain_report_once(self, *, force: bool, compose_started_at: float) -> Dict[str, Any]:
        """Orion tells Juniper about a long strain episode. Runs only when ``arousal_strained``
        is the one gate holding. Every non-sending outcome keeps ``reason=arousal_strained`` and
        names why in ``strain_report``, so the existing refusal counts do not change meaning."""
        now = datetime.now(timezone.utc)
        reader = self.arousal_reader
        view = None if reader is None else reader.view(now)
        state = None if reader is None else reader.state(now)

        def held(sub: str, episode: Optional[str] = None) -> Dict[str, Any]:
            return self._strain_record(
                {"outreach": False, "reason": AROUSAL_STRAINED_REASON, "strain_report": sub},
                forced=force, episode=episode, composed=False,
            )

        history = await self._recover_strain_history()
        if history is None:
            return held("history_unknown")
        since = None if view is None else view.since
        episode = None if since is None else episode_key(since)
        sub = strain_report_block(
            level=None if view is None else view.level,
            since=since,
            now=now,
            min_episode_sec=self.strain_report_min_episode_sec,
            history=history,
            tz=self._strain_tz,
        )
        if sub:
            return held(sub, episode)
        # Qualifies. Now the DB read for recent_chat, then the whole gate again: strain must
        # still be the ONLY thing holding.
        self._last_spoke_ago = await self._spoke_ago()
        blocked = outreach_block_reason(self._strain_gate_inputs())
        if blocked != AROUSAL_STRAINED_REASON:
            if blocked is None:
                # The reading aged out between the two gate reads: nothing is held any more.
                return self._strain_record(
                    {"outreach": False, "reason": "strain_ended", "strain_report": "strain_ended"},
                    forced=force, episode=episode, composed=False,
                )
            return self._strain_record(
                {"outreach": False, "reason": blocked, "strain_report": "gated"},
                forced=force, episode=episode, composed=False,
            )

        arc, arc_status = await fetch_open_strain_arc(self.durable_runs_url)
        facts = strain_report_facts(state, arc)
        if facts is None or episode_key(facts.episode_since) != episode:
            return held("no_grounding", episode)
        record_text = render_record(facts, now, self._strain_tz)
        prompt = build_strain_report_prompt(facts, record_text, now, self._strain_tz)
        grounding = {"strain_report": facts.as_dict(), "strain_arc_status": arc_status}
        logger.info(
            "strain_report_composing episode=%s arc=%s causes_now=%s",
            episode, facts.arc_id or "-", ",".join(facts.causes_now) or "-",
        )

        session_id = self._active_session_id()
        correlation_id = str(uuid4())
        raw_text, gen_debug = await self._generate(prompt, session_id, correlation_id)
        correlation_id = str(gen_debug.get("correlation_id") or correlation_id)
        text = str(raw_text or "").strip()
        base = {"outreach": False, "generation": gen_debug, "correlation_id": correlation_id}
        if not text:
            return self._strain_record(
                {**base, "reason": no_text_reason(gen_debug)},
                forced=force, episode=episode, composed=True, grounding=grounding,
            )
        if is_pass_response(text):
            return self._strain_record(
                {**base, "reason": "orion_passed", "pass_shape": pass_shape(text)},
                forced=force, episode=episode, composed=True, grounding=grounding,
            )
        offending = self._named_ungrounded_terms(text, None, correlation_id, context_texts=[record_text])
        if offending:
            return self._strain_record(
                {**base, "reason": "named_ungrounded_signal", "offending_terms": offending},
                forced=force, episode=episode, composed=True, grounding=grounding,
            )

        # Re-gate before delivery, same as the background tick: compose can take minutes.
        if reader is not None:
            await reader.refresh(self._bus)
        blocked_now = outreach_block_reason(self._strain_gate_inputs())
        if blocked_now == AROUSAL_STRAINED_REASON:
            now_view = None if reader is None else reader.view()
            if now_view is None or now_view.since is None or episode_key(now_view.since) != episode:
                blocked_now = "strain_episode_changed"
            else:
                blocked_now = None
                try:
                    if await asyncio.to_thread(_juniper_spoke_since, compose_started_at):
                        blocked_now = "juniper_spoke"
                except Exception as exc:  # noqa: BLE001
                    logger.warning("strain_report_spoke_since_read_failed err=%s", exc)
        elif blocked_now is None:
            blocked_now = "strain_ended"
        if blocked_now:
            logger.info("strain_report_dropped_after_generation corr=%s reason=%s", correlation_id, blocked_now)
            return self._strain_record(
                {**base, "reason": f"{blocked_now}_after_generation"},
                forced=force, episode=episode, composed=True, grounding=grounding,
            )

        # Intent row first, synchronously: if it does not land, do not send. A delivered report
        # whose fire-and-forget `sent` row is later lost would otherwise be re-sent on restart.
        from scripts.endogenous_outreach_decisions import record_decision_now

        intent = {
            **base, "reason": STRAIN_REPORT_INTENT_REASON, "door": STRAIN_REPORT_SOURCE,
            "source": STRAIN_REPORT_SOURCE, "strain_composed": True, "strain_episode_since": episode,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        if not await asyncio.to_thread(record_decision_now, intent):
            return self._strain_record(
                {**base, "reason": "intent_write_failed"},
                forced=force, episode=episode, composed=False, grounding=grounding,
            )
        if self._strain_history is not None:
            self._strain_history.note(
                episode=episode, reason=STRAIN_REPORT_INTENT_REASON,
                at=datetime.now(timezone.utc), tz=self._strain_tz,
            )
        delivered = f"{text}\n\n{record_text}"
        decision_id = str(uuid4())
        provenance = build_outreach_provenance(
            prompt_text=prompt, lanes=grounding, correlation_id=correlation_id, decision_id=decision_id,
        )
        await self._deliver(
            text=delivered,
            session_id=session_id,
            correlation_id=correlation_id,
            model=gen_debug.get("fcc_model_label"),
            source_tag=STRAIN_REPORT_SOURCE,
            provenance=provenance,
        )
        self._last_outreach_at = time.time()
        # Not counted on the daily cap (attention_pacing.CAP_EXEMPT_SOURCES): the strain report exists to
        # speak when strain holds everything else.
        logger.info(
            "endogenous_outreach_sent corr=%s session=%s chars=%d sent_today=%d source=%s episode=%s arc=%s",
            correlation_id, session_id, len(delivered), self._sent_today,
            STRAIN_REPORT_SOURCE, episode, facts.arc_id or "-",
        )
        return self._strain_record(
            {
                **base,
                "outreach": True,
                "reason": "sent",
                "session_id": session_id,
                "chars": len(delivered),
                "decision_id": decision_id,
                "provenance": provenance,
                "strain_arc_id": facts.arc_id,
            },
            forced=force, episode=episode, composed=True, grounding=grounding,
        )

    # -- delivery on behalf of another loop --------------------------------

    def blocked_reason(
        self, *, skip_schedule_gates: bool = False, skip_rate_gates: bool = False,
        cap_exempt: bool = False,
    ) -> Optional[str]:
        """The gate that would stop an outreach right now, or None.

        Public so a caller can decide whether composing a message is worth a
        whole unified turn BEFORE spending one. Advisory by design: the gates
        are re-checked inside `offer_message` immediately before delivery,
        because Juniper can start typing during the seconds a composition
        turn takes (and, for the endogenous tick, quiet hours can start).

        ``skip_schedule_gates`` matches `offer_message`: Door-A passes True so
        a pre-check does not refuse composition for quiet hours / daily cap /
        cooldown that delivery will also skip.
        """
        inputs = self._gate_inputs()
        return self._rest_block() or outreach_block_reason(
            replace(inputs, daily_cap=-1) if cap_exempt else inputs,
            skip_schedule_gates=skip_schedule_gates,
            skip_rate_gates=skip_rate_gates,
        )

    def _rest_block(self) -> Optional[str]:
        """Nothing can write a message while the model host is powered down on purpose. Only gates composing: a
        message already written may still be delivered."""
        return "host_resting" if LLM_HOST in self._rest.resting() else None

    async def _refresh_rest(self) -> None:
        await self._rest.refresh(lambda: self._bus.redis)

    async def refresh_human_gates(self) -> None:
        """Re-read the gates that protect Juniper's moment (recent_chat, arousal).

        The background tick refreshes "seconds since Juniper spoke" only when its own
        cap and cooldown pass, so a caller that skips those (``skip_rate_gates``) would
        otherwise check recent_chat against a stale reading."""
        await self._refresh_rest()
        if self.arousal_reader is not None:
            await self.arousal_reader.refresh(self._bus)
        if self.recent_chat_sec > 0:
            self._last_spoke_ago = await self._spoke_ago()

    async def compose(
        self, prompt: str, correlation_id: str, retrieval_query: Optional[str] = None,
        lane: str = "agent_first", *, attachments: Optional[List[Dict[str, Any]]] = None,
        gpu_lease: Any = None, source: Optional[str] = None,
        cockpit_sink: Optional[Callable[[List[Dict[str, Any]]], Awaitable[None]]] = None,
        session_id: Optional[str] = None, timeout_sec: Optional[float] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Orion writes a message through this module's real unified turn (``_generate``),
        for a caller that brings its own prompt (reading findings). ("", debug) on failure.

        ``lane="chat"``: one attempt on the chat lane with the full ``timeout_sec``, no
        agent-lane first try (2026-11-07, office visits: the agent lane timed out at 210 s
        and the message reached Juniper 5 minutes into her visit). Default unchanged.

        Game company patch 3 (a line Orion says to a person who plays, scripts/retro_commentary.py), all
        optional and unchanged when left out:
        ``attachments``: AttachmentRefV1-shaped dicts the turn stages (game frames are ``kind: "percept"``).
        ``gpu_lease``: a GPU pool hold ref (``GpuLeaseRefV1``) the caller holds for the whole turn: every LLM
        call of the turn (pre-turn check, stance, motor, finalize) attaches to it, so the turn runs at the
        hold's priority instead of ``interactive``, Juniper's own. Only on the one-attempt chat lane (a
        fallback attempt must not run without the hold).
        ``source``: the turn's payload source (default ``endogenous_outreach``); Prime's hand-back reads it.
        ``cockpit_sink``: receives the turn's cockpit frames (it must publish them too: a sink replaces the
        default publish).
        ``session_id``: the thread the turn runs in (default: the newest connected socket's).
        ``timeout_sec``: this turn's own limit (default the module's ``timeout_sec``)."""
        extras: Dict[str, Any] = {}
        if attachments:
            extras["attachments"] = list(attachments)
        if gpu_lease is not None:
            if lane != "chat":
                raise ValueError("compose(gpu_lease=...) needs lane='chat': a fallback attempt would run unheld")
            extras["gpu_lease"] = (gpu_lease.model_dump(mode="json") if hasattr(gpu_lease, "model_dump")
                                   else dict(gpu_lease))
        if source:
            extras["source"] = str(source)
        # Only the extras actually set are passed on, so a caller (or a test) that knows the old keyword set
        # sees exactly the old call.
        more: Dict[str, Any] = {}
        if extras:
            more["payload_extras"] = extras
        if cockpit_sink is not None:
            more["cockpit_sink"] = cockpit_sink
        if timeout_sec is not None:
            more["timeout_sec"] = float(timeout_sec)
        return await self._generate(
            prompt, str(session_id) if session_id else self._active_session_id(), correlation_id,
            **({"retrieval_query": retrieval_query} if retrieval_query else {}),
            lane=lane, **more,
        )

    def record_blocked(
        self,
        reason: str,
        *,
        correlation_id: str,
        source: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record a decision another loop made NOT to compose, through `_record`.

        `blocked_reason()` is advisory and sync; the curiosity loop calls it
        before spending a composition turn and, until 2026-09-22, only LOGGED
        the block. Six runs that set `reach_out=true` between 2026-09-19 and
        09-21 therefore have no decision row at all -- the run story could not
        tell "composed and gated" apart from "never tried". This is the
        missing write: same `_record` writer, same table, same
        `result_json.source` key, so an operator still sees ONE outreach
        history. ``extra`` lands in `result_json` (e.g. `run_id`, `line`);
        the core keys always win over it.

        Does NOT become this loop's `_last_result` (what `status()` and
        `GET /api/debug/endogenous-outreach` show as "the last decision"):
        this loop did nothing here, and a pre-check block fires on every
        `reach_out=true` run during quiet hours or over the cap, so letting
        it win would hide the endogenous tick's own last outcome.
        """
        previous = self._last_result
        try:
            return self._record(
                {
                    **dict(extra or {}),
                    "outreach": False,
                    "reason": str(reason or "unknown"),
                    "source": source,
                    "correlation_id": correlation_id,
                },
                forced=False,
            )
        finally:
            self._last_result = previous

    def record_gate_email(self, *, notification_id: str, gate_ids: list[str]) -> Dict[str, Any]:
        """One row for one email the gate sent (scripts/prime_gate.py), so what Orion told her is in one history. Its source is in
        ``CAP_EXEMPT_SOURCES``: it uses up none of the day's chat messages. Like ``record_blocked``, not this loop's last result."""
        previous = self._last_result
        try:
            return self._record({"outreach": True, "reason": "sent", "source": "prime_gate", "correlation_id": notification_id,
                                 "gate_ids": gate_ids[:50]}, forced=False)
        finally:
            self._last_result = previous

    async def already_told(self, finding_key: str) -> bool:
        """True when a ``sent`` decision row already names ``finding_key`` (door policy,
        2026-11-10: a finding Juniper already got is not sent again). Unknown (log off, DB
        error) reads as False: a broken ledger must not invent silence. Never raises."""
        from scripts.endogenous_outreach_decisions import finding_already_told

        if str(finding_key) in self._told_keys:
            return True
        try:
            told = await asyncio.to_thread(
                finding_already_told, str(finding_key), lookback_days=ALREADY_TOLD_LOOKBACK_DAYS
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("endogenous_outreach_already_told_failed key=%s err=%s", finding_key, exc)
            return False
        return bool(told)

    async def offer_message(
        self,
        *,
        text: str,
        correlation_id: str,
        tag: str,
        model: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        skip_schedule_gates: bool = False,
        skip_rate_gates: bool = False,
        provenance: Optional[Dict[str, Any]] = None,
        record_appendix: Optional[str] = None,
        require_why_juniper: bool = False,
        finding_key: Optional[str] = None,
        cap_exempt: bool = False,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Deliver a message ANOTHER loop composed, through this module's gates.

        ``session_id`` (2026-11-13, intentions Prime takes on): deliver into this chat thread instead of the
        newest connected socket's session (``_active_session_id``). The carry turn of a promise answers in the
        thread where the promise was made. Every gate below still applies. None: unchanged behavior.

        Door policy (2026-11-10, ``scripts/outreach_door_policy.py``):
        ``require_why_juniper`` (curiosity, readings): the text must end with a
        ``Why Juniper:`` line; it is stripped, recorded as ``why_juniper``, and a
        missing/empty one is recorded as ``no_why_juniper`` and not sent. Office
        visits, Juniper-triggered sends and the strain report leave it False.
        ``finding_key``: the source finding's stable id (e.g. ``curiosity_run:<id>``);
        a ``sent`` row already naming it is recorded as ``already_told`` and not sent.
        ``cap_exempt`` (a send Juniper asked for: ``meta.door_policy='asked_by_juniper'``): the
        daily cap does not hold it and it does not count (attention_pacing.CAP_EXEMPT_DOOR_POLICIES).

        ``skip_rate_gates`` (reading findings, office visits): see ``outreach_block_reason``.
        Every send here counts on ``_sent_today`` (one attention budget, 2026-11-10). ``provenance`` (an
        ``outreach_provenance.v1`` capsule) rides on the delivered message so a
        follow-up turn can say where it came from. ``record_appendix`` is stored
        record text (not generated) delivered after Orion's message, e.g. the
        summary of an article Orion read: the PASS / ungrounded-signal checks read
        only Orion's own words, so a source quoting an internal-signal name cannot
        get Orion's message refused.

        The curiosity loop (`scripts/curiosity_investigation.py`) uses this when
        Orion, inside an investigation turn, decides a finding is worth saying
        unprompted.

        Schedule gates (quiet hours, cooldown) protect the *background* endogenous
        tick. Door-A passes ``skip_schedule_gates=True`` (2026-09-22): a finished
        curiosity run that asked to share is not held for the clock.
        ``turn_in_flight``, ``disabled`` and (since 2026-11-10, one attention
        budget) the daily cap still apply, and its send counts on ``_sent_today``.

        The closed-vocabulary grounding guard (2026-09-08 -- see module
        docstring's "CLOSED-VOCABULARY GROUNDING GUARD" section) is ALSO not
        optional here: this caller composes text via its own separate LLM
        call, entirely outside `_generate()`, so nothing else in this module
        checks it for a fabricated internal-signal claim before this method
        runs. Grounded against a FRESH trigger-evaluator read taken inside
        this call, not `self._last_tension_reason` (that field belongs to the
        periodic tick and can be stale by the time this is called).

        Returns the same status-dict shape `maybe_outreach` does, and records a
        decision-log row identically, so an operator sees one outreach history
        rather than two.

        ``meta`` (2026-09-22): caller-owned keys copied into EVERY decision row
        this call records -- sent or not -- so a row can be joined back to its
        origin without recomputing the caller's correlation key (the curiosity
        loop passes `run_id` and `line`). Core keys always win over it. Every
        row this method records also carries ``correlation_id`` for the same
        reason; before this, only the `sent` row did.
        """
        extra: Dict[str, Any] = {**dict(meta or {}), "correlation_id": correlation_id}
        if finding_key:
            extra["finding_key"] = str(finding_key)
        body = str(text or "").strip()
        if not body:
            return self._record(
                {**extra, "outreach": False, "reason": "empty_generation", "source": tag},
                forced=False,
            )
        if is_pass_response(body):
            # Orion wrote the message and concluded it was not worth sending.
            # A real answer, and the composition prompt says so explicitly.
            return self._record(
                {**extra, "outreach": False, "reason": "orion_passed", "source": tag,
                 "pass_shape": pass_shape(body)},
                forced=False,
            )
        if require_why_juniper:
            body, why_juniper = split_why_juniper(body)
            if body and is_pass_response(body):
                # "... PASS" then a Why Juniper line: the line hid the trailing PASS (review finding).
                return self._record(
                    {**extra, "outreach": False, "reason": "orion_passed", "source": tag,
                     "pass_shape": pass_shape(body)},
                    forced=False,
                )
            if not why_juniper or not body:
                return self._record(
                    {**extra, "outreach": False, "reason": NO_WHY_JUNIPER_REASON, "source": tag},
                    forced=False,
                )
            extra["why_juniper"] = why_juniper
        if finding_key and await self.already_told(finding_key):
            return self._record(
                {**extra, "outreach": False, "reason": ALREADY_TOLD_REASON, "source": tag},
                forced=False,
            )
        if self._send_lock.locked():
            return self._record(
                {**extra, "outreach": False, "reason": "already_sending", "source": tag},
                forced=False,
            )
        # Recover the shared count on every door: the daily cap holds for every
        # door, and every send here counts on it (one attention budget, 2026-11-10).
        await self._recover_sent_today()
        if skip_rate_gates and not skip_schedule_gates:
            await self.refresh_human_gates()
        async with self._send_lock:
            inputs = self._gate_inputs()
            blocked = outreach_block_reason(
                replace(inputs, daily_cap=-1) if cap_exempt else inputs,
                skip_schedule_gates=skip_schedule_gates,
                skip_rate_gates=skip_rate_gates,
            )
            if blocked:
                return self._record(
                    {**extra, "outreach": False, "reason": blocked, "source": tag},
                    forced=False,
                )
            # Closed-vocabulary grounding guard (2026-09-08) -- see module
            # docstring's "CLOSED-VOCABULARY GROUNDING GUARD" section. This
            # loop composes its own text entirely outside `_generate()`
            # (`curiosity_investigation.py`'s own LLM call), so without this
            # check a fabricated internal-signal claim in a curiosity
            # finding would sail straight through -- the exact failure shape
            # the guard was built for, via the other delivery door. A FRESH
            # evaluator read, not `self._last_tension_reason`: that field
            # belongs to the periodic tick and can be stale by the time an
            # arbitrary investigation calls this.
            tension_reason = await self._fetch_fresh_tension_reason()
            offending_terms = self._named_ungrounded_terms(body, tension_reason, correlation_id)
            if offending_terms:
                return self._record(
                    {
                        **extra,
                        "outreach": False,
                        "reason": "named_ungrounded_signal",
                        "source": tag,
                        "offending_terms": offending_terms,
                    },
                    forced=False,
                    tension_reason=tension_reason,
                )
            session_id = str(session_id) if session_id else self._active_session_id()
            appendix = str(record_appendix or "").strip()
            delivered = f"{body}\n\n{appendix}" if appendix else body
            await self._deliver(
                text=delivered,
                session_id=session_id,
                correlation_id=correlation_id,
                model=model,
                source_tag=tag,
                provenance=provenance,
            )
            self._last_outreach_at = time.time()
            if finding_key:
                # Process-local mirror: the sent row is written on a daemon thread and may lag.
                self._told_keys.add(str(finding_key))
            # One attention budget (2026-11-10): every door's send counts on the daily cap, except a
            # send Juniper asked for.
            if not cap_exempt:
                self._sent_today += 1
            logger.info(
                "endogenous_outreach_sent corr=%s session=%s chars=%d sent_today=%d source=%s door_a=%s",
                correlation_id,
                session_id,
                len(delivered),
                self._sent_today,
                tag,
                skip_schedule_gates,
            )
            return self._record(
                {
                    **extra,
                    "outreach": True,
                    "reason": "sent",
                    "source": tag,
                    "correlation_id": correlation_id,
                    "session_id": session_id,
                    "chars": len(delivered),
                },
                forced=False,
            )

    def _record(
        self,
        result: Dict[str, Any],
        *,
        forced: bool,
        tension_reason: Optional[Any] = None,
        grounding: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        result["at"] = datetime.now(timezone.utc).isoformat()
        if grounding is not None:
            result["grounding"] = dict(grounding)
        economy = _TICK_ECONOMY.get()
        if economy and "economy" not in result:
            result["economy"] = dict(economy)
        self._last_result = result
        # Durable trail for every decision cycle, not just the ones that
        # ship -- see endogenous_outreach_decisions.py's own module
        # docstring for why: `self._last_result`/`logger.warning` are both
        # wiped on container restart, which is exactly what made the
        # 2026-08-22 "why hasn't Orion reached out" investigation unable to
        # tell "Orion keeps legitimately PASSing" apart from "generation is
        # silently failing" after the fact. Best-effort, fire-and-forget --
        # see that module's own contract; a decision-log failure must never
        # affect this tick's real outcome, which has already been decided
        # by the time this method runs.
        try:
            from scripts.endogenous_outreach_decisions import record_decision

            record_decision(
                result,
                tension_reason=tension_reason,
                forced=forced,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("endogenous_outreach_decision_hook_failed err=%s", exc)
        return result

    async def _gather_context(
        self,
        session_id: Optional[str],
        daydream: Any = _NOT_PEEKED,
    ) -> OutreachContext:
        """Read grounding signals off the main loop; failures degrade to empty.

        ``daydream``: when the fire gate already peeked it (no-tension path), pass it so this tick
        does not read ``reverie_visual_chain`` twice. Left out means "fetch here".

        Door policy (2026-11-10): no worldview-prior or substrate-curiosity read here any more --
        both are the investigate line's material, which does not reach Juniper unasked.
        """

        async def _safe(fn, *args):
            try:
                return await asyncio.to_thread(fn, *args)
            except Exception as exc:  # noqa: BLE001
                logger.warning("endogenous_outreach_context_read_failed fn=%s err=%s", fn.__name__, exc)
                return None

        # Concurrent, not sequential (review finding, 2026-08-25): independent
        # DB reads, each already dispatched via asyncio.to_thread inside `_safe`.
        if daydream is _NOT_PEEKED:
            turns, embodied_presence, daydream = await asyncio.gather(
                _safe(_fetch_recent_turns, session_id),
                _safe(_fetch_embodied_presence),
                _safe(_fetch_current_daydream),
            )
        else:
            turns, embodied_presence = await asyncio.gather(
                _safe(_fetch_recent_turns, session_id),
                _safe(_fetch_embodied_presence),
            )

        # Concurrent: both are bounded and never raise. With the choice point on, the personality
        # cue is not read: it rode into the prompt as free material with no subject in the ledger,
        # and that is how the tick sent the same "graph first" habit 3 times on 2026-11-11..12.
        # Rev 3 retires the cue; Orion's tendencies come back through Prime's tending line.
        (situation, situation_status), personality = await asyncio.gather(
            _read_situation(self._bus),
            read_personality_cue(self.durable_runs_url,
                                 enabled=self.personality_cue_enabled and not self.choice_enabled),
        )
        if situation_status != "ok":
            logger.warning("endogenous_outreach_situation_unavailable status=%s", situation_status)
        logger.info("endogenous_outreach_personality_cue %s", cue_status(personality))

        presence = None
        try:
            from scripts.hub_presence import presence_snapshot

            presence = presence_snapshot()
        except Exception as exc:  # noqa: BLE001
            logger.warning("endogenous_outreach_presence_failed err=%s", exc)

        return OutreachContext(
            curiosity_summaries=[],
            curiosity_content_ids=[],
            recent_turns=list(turns or []),
            presence=presence,
            situation=situation,
            situation_status=situation_status,
            personality_cue=personality.text,
            personality_cue_ids=list(personality.disposition_ids),
            personality_cue_skip=personality.skip_reason,
            # Set by _should_roll() just before this is called; None on a
            # forced (force=True) debug trigger, which never calls it.
            tension_reason=self._last_tension_reason,
            embodied_presence=embodied_presence,
            daydream=daydream,
            daydream_id=daydream_content_id(daydream[1]) if daydream else "",
        )

    async def _picture_before_generate(
        self, ctx: OutreachContext, topics: Sequence[Any], prompt: str, correlation_id: str,
    ) -> Tuple[Any, str, Dict[str, Any], bool, bool]:
        """Look when the daydream is the only subject. Otherwise leave the picture for the pick.

        Returns ``(frame, prompt, gen_extra, shown, looked)``. A re-post is on the decision
        log before this returns, so the wait inside ``_generate`` cannot lose the cap.
        """
        frame = None
        gen_extra: Dict[str, Any] = {}
        shown = False
        looked = False
        if not self.daydream_image:
            return frame, prompt, gen_extra, shown, looked
        sole = _sole_daydream_topic(topics)
        only_material = (not topics) and _daydream_is_only_material(ctx)
        if sole is None and not only_material:
            return frame, prompt, gen_extra, shown, looked
        looked = True
        age_sec, _caption, sha = _daydream_painting(ctx, sole)
        frame = await self._look_daydream(sha, age_sec, allow_repost=True, correlation_id=correlation_id)
        if frame is not None and frame.ref:
            from scripts.daydream_frame import SEEING_NOTE

            prompt = prompt.rstrip() + "\n\n" + SEEING_NOTE
            gen_extra = {"attachments": [frame.ref]}
            shown = True
        return frame, prompt, gen_extra, shown, looked

    async def _picture_after_pick(
        self, *, frame: Any, shown: bool, looked_before: bool, ctx: OutreachContext,
        topics: Sequence[Any], chosen_topic: Any, prompt: str, text: str, why_juniper: str,
        gen_debug: Dict[str, Any], correlation_id: str, retrieval_query: Optional[str],
        tension_reason: Optional[Any], compose_started_at: float, session_id: str,
    ) -> Dict[str, Any]:
        """Delivery is already certain. Look once if this tick has not, then use, keep, or drop.

        A failed rewrite keeps the first text and leaves the picture off that message. Juniper
        speaking during the rewrite drops the send. The frame comes back either way, so the
        decision row still records a re-post. ``missing`` and ``repost_refused`` go on the
        message so a later reader can see the picture was not there. A rewrite that staging
        dropped is recorded ``unseen``, not ``live``. A kept or dropped send that never
        put the file on the message is ``not_shown``.
        """
        rewrote = False
        if (
            _sending_daydream(chosen_topic, topics, ctx)
            and self.daydream_image
            and not shown
            and not looked_before
            and (frame is None or getattr(frame, "state", "") == "faded")
        ):
            age_sec, _caption, sha = _daydream_painting(ctx, chosen_topic)
            if sha:
                looked = await self._look_daydream(
                    sha, age_sec, allow_repost=True, correlation_id=correlation_id,
                )
                if looked is not None:
                    frame = looked
                if frame is not None and frame.ref:
                    outcome = await self._compose_seen(
                        prompt, session_id, frame.ref,
                        retrieval_query=retrieval_query, topics=topics, chosen_topic=chosen_topic,
                        ctx=ctx, tension_reason=tension_reason, compose_started_at=compose_started_at,
                    )
                    if outcome["kind"] == "drop":
                        return {
                            "drop": True, "reason": outcome["reason"],
                            "debug": outcome.get("debug") or gen_debug, "frame": frame,
                            "picture_generate": "not_shown",
                        }
                    if outcome["kind"] == "use":
                        text = outcome["text"]
                        why_juniper = outcome["why"]
                        gen_debug = outcome["debug"]
                        correlation_id = outcome["correlation_id"]
                        prompt = outcome["prompt"]
                        frame = _frame_if_unstaged(frame, gen_debug)
                        shown = True
                        rewrote = True
        message_attach = None
        if frame is not None and _sending_daydream(chosen_topic, topics, ctx):
            if shown or frame.state in UNSHOWN_RECORD_STATES:
                message_attach = frame.message()
        # What Juniper sees. Not the same fact as message_attach (what Orion was shown): the
        # picture is in the permanent store even when this turn could not look at it.
        show_juniper = None
        if self.daydream_image and _sending_daydream(chosen_topic, topics, ctx):
            from scripts.chat_pictures import daydream_picture

            _age, caption, sha = _daydream_painting(ctx, chosen_topic)
            show_juniper = daydream_picture(sha, caption)
        picture_generate = None
        sending = frame is not None and _sending_daydream(chosen_topic, topics, ctx)
        if sending and shown:
            picture_generate = (
                "unseen" if not frame.ref else "rewrite" if rewrote else "first"
            )
        elif sending and frame.ref and frame.state in LEFT_OUT_STATES:
            # Looked, and the cap may already be burned. This message does not carry the file.
            picture_generate = "not_shown"
        return {
            "drop": False, "text": text, "why": why_juniper, "debug": gen_debug,
            "correlation_id": correlation_id, "prompt": prompt,
            "message_attach": message_attach, "frame": frame,
            "picture_generate": picture_generate, "show_juniper": show_juniper,
        }

    async def _look_daydream(
        self, sha: str, age_sec: float, *, allow_repost: bool, correlation_id: str,
    ):
        """Resolve off the event loop. A re-post is committed before this returns."""
        frame = await asyncio.to_thread(
            self._safe_daydream_frame, sha, age_sec, allow_repost=allow_repost,
        )
        if frame is not None and frame.state == "reposted":
            await self._commit_repost(frame, correlation_id)
        return frame

    async def _commit_repost(self, frame: Any, correlation_id: str) -> None:
        """The once-ever cap, written before the generate that can take minutes.

        ``finish`` still writes the outcome later. This row exists so a restart during
        that wait cannot post the same sha again. A dark log does not block the message.
        """
        from scripts.endogenous_outreach_decisions import decision_log_enabled, record_decision_now

        if not decision_log_enabled():
            return
        attach = frame.decision(correlation_id)
        if not attach:
            return
        payload = {
            "outreach": False,
            "reason": "daydream_repost_committed",
            "correlation_id": str(correlation_id or ""),
            "attach": attach,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        ok = await asyncio.to_thread(record_decision_now, payload)
        if not ok:
            logger.warning(
                "endogenous_outreach_repost_commit_failed sha=%s", str(frame.sha256)[:12],
            )

    def _safe_daydream_frame(self, sha: str, age_sec: float, *, allow_repost: bool):
        """One frame, or None. A store failure is None: the text still goes out."""
        if not self.daydream_image or not sha:
            return None
        try:
            frame = self._look_up_daydream_frame(sha, age_sec, allow_repost=allow_repost)
        except Exception as exc:  # noqa: BLE001 -- attaching must never block the tick
            logger.warning("endogenous_outreach_daydream_frame_failed sha=%s err=%s", sha[:12], exc)
            return None
        if frame is not None:
            logger.info(
                "endogenous_outreach_daydream_frame sha=%s state=%s repost=%s",
                sha[:12], frame.state, allow_repost,
            )
        return frame

    def _look_up_daydream_frame(self, sha: str, age_sec: float, *, allow_repost: bool):
        from scripts.daydream_frame import live_frame_io, resolve_daydream_frame

        io = live_frame_io()
        return resolve_daydream_frame(
            sha256=sha, age_sec=age_sec, enabled=True, now=datetime.now(timezone.utc),
            percept_get=io.percept_get, load_bytes=io.load_bytes,
            already_reposted=io.already_reposted,
            repost=io.repost if allow_repost else None, base_url=io.base_url,
        )

    async def _compose_seen(
        self, prompt: str, session_id: str, ref: Dict[str, Any], *,
        retrieval_query: Optional[str], topics: Sequence[Any], chosen_topic: Any,
        ctx: OutreachContext, tension_reason: Optional[Any], compose_started_at: float,
    ) -> Dict[str, Any]:
        """Write the message again with the picture attached.

        ``kind`` is ``use`` (replace the text), ``keep`` (the first text stands; a re-post
        still counts), or ``drop`` (Juniper's moment changed during this generate).
        """
        from scripts.daydream_frame import ALREADY_CHOSEN_NOTE, SEEING_NOTE
        from scripts.outreach_choice import parse_pick

        seen_prompt = prompt.rstrip() + "\n\n" + SEEING_NOTE + "\n" + ALREADY_CHOSEN_NOTE
        correlation_id = str(uuid4())
        raw, debug = await self._generate(
            seen_prompt, session_id, correlation_id,
            **({"retrieval_query": retrieval_query} if retrieval_query else {}),
            payload_extras={"attachments": [ref]},
        )
        correlation_id = str(debug.get("correlation_id") or correlation_id)
        raw = str(raw or "").strip()
        if not raw:
            return {"kind": "keep", "debug": debug}
        if topics:
            pick = parse_pick(raw, len(topics), is_pass=is_pass_response)
            if pick.kind in ("declined", "invalid"):
                return {"kind": "keep", "debug": debug}
            if pick.kind == "chosen" and getattr(topics[pick.index], "kind", "") != "daydream":
                return {"kind": "keep", "debug": debug}
            body = pick.body if pick.kind == "chosen" else raw
        elif is_pass_response(raw):
            return {"kind": "keep", "debug": debug}
        else:
            body = raw
        body, why = split_why_juniper(body)
        if not body or not why or is_pass_response(body):
            return {"kind": "keep", "debug": debug}
        offending = self._named_ungrounded_terms(
            body, tension_reason, correlation_id,
            context_texts=list(ctx.open_prior_previews) + list(ctx.curiosity_summaries)
            + ([chosen_topic.option_text] if chosen_topic is not None else []),
        )
        if offending:
            return {"kind": "keep", "debug": debug}
        if self.arousal_reader is not None:
            await self.arousal_reader.refresh(self._bus)
        blocked = outreach_block_reason(self._gate_inputs())
        # Her speaking drops the send: the first text would answer a conversation that moved.
        # A later quiet hour, arousal hold, or cap does not. That text already passed those
        # gates, and failing the rewrite must not throw it away.
        spoke = False
        try:
            spoke = bool(await asyncio.to_thread(_juniper_spoke_since, compose_started_at))
        except Exception as exc:  # noqa: BLE001
            logger.warning("endogenous_outreach_spoke_since_read_failed err=%s", exc)
        if spoke or blocked in {"juniper_spoke", "recent_chat"}:
            return {"kind": "drop", "reason": "juniper_spoke" if spoke else blocked, "debug": debug}
        if blocked:
            logger.info(
                "endogenous_outreach_rewrite_kept_first_text corr=%s reason=%s",
                correlation_id, blocked,
            )
            return {"kind": "keep", "debug": debug}
        return {
            "kind": "use", "text": body, "why": why, "debug": debug,
            "correlation_id": correlation_id, "prompt": seen_prompt,
        }

    async def _generate(
        self, prompt: str, session_id: str, correlation_id: str,
        retrieval_query: Optional[str] = None, lane: str = "agent_first",
        payload_extras: Optional[Dict[str, Any]] = None,
        cockpit_sink: Optional[Callable[[List[Dict[str, Any]]], Awaitable[None]]] = None,
        timeout_sec: Optional[float] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Real unified-turn generation -- see module docstring's "THROUGH THE
        REAL UNIFIED TURN, NOT A LOOKALIKE" section. Returns ("", debug) on
        any failure, defer, or degraded run -- same "never fabricate, silence
        over a false positive" contract the old direct-call path used,
        fed by the real pipeline's own richer frame-typed failure signals
        instead of a bare ok/error boolean.

        AGENT-LANE FIRST, BOUNDED, CHAT FALLBACK (2026-09-08). See module
        docstring's "AGENT LANE FOR OUTREACH'S OWN DELIVERY, BOUNDED
        FALLBACK" section for the decision this implements. The first
        attempt asks for the agent-lane GPU worker (both the
        HarnessGovernorClient.run() dispatch queue and stance_react's own
        gateway route -- see orion.hub.turn_orchestrator's
        resolved_fcc_model_label/stance_req.llm_route), bounded by the
        short `self.agent_lane_timeout_sec`. That lane is a single slot
        curiosity's own investigations can hold for up to ~40 minutes, so a
        SHORT budget matters.

        Fallback fires on ANY empty-text outcome from the first attempt, not
        only a literal timeout (widened per 2026-09-08 review: a narrower
        "only retry on timeout" condition would have left context_overflow,
        error_shaped_text, and raw dispatch exceptions -- all newly
        REACHABLE failure shapes because this is the first time outreach's
        own turn ever touches the agent lane at all -- undelivered for the
        whole tick even though the identical prompt might succeed on chat).
        A Thought defer (`no_final_frame`) is retried too. A refuse is NOT:
        since 2026-12-26 stance is asked, so a refuse is Orion's own no, and
        asking again on another lane would be fishing for a yes.

        On a literal timeout specifically (and ONLY then -- see
        `_cancel_abandoned_attempt`'s own docstring for exactly what this
        does and does NOT cover), the abandoned attempt is cancelled
        best-effort. Every fallback path runs on a FRESH correlation_id --
        so a stale reply arriving on the abandoned attempt's own reply
        channel later is simply orphaned, not delivered as a duplicate
        (nothing keeps listening on that channel; see ThoughtClient.react/
        HarnessGovernorClient.run's own bus-RPC reply-channel handling) --
        with no route override (falls through to the existing chat-lane
        default) and the module's full `self.timeout_sec` budget. Worst
        case (agent lane exhausts its full budget with no reply, THEN chat
        also exhausts its full budget) is roughly
        `agent_lane_timeout_sec + timeout_sec` -- ~510s at today's defaults,
        not the ~300s single-attempt ceiling this module had before. The
        message is never silently dropped: only a fully-failed SECOND
        attempt ends this tick without delivering.
        """
        if self._bus is None:
            return "", {"error": "no_bus"}

        from orion.llm.routes import AGENT_ROUTE_FCC_MODEL_LABEL

        if lane == "chat":
            text, debug = await self._attempt_unified_turn(
                prompt=prompt,
                session_id=session_id,
                correlation_id=correlation_id,
                fcc_model_label=None,
                timeout_sec=self.timeout_sec if timeout_sec is None else float(timeout_sec),
                retrieval_query=retrieval_query,
                **({"payload_extras": payload_extras} if payload_extras else {}),
                **({"cockpit_sink": cockpit_sink} if cockpit_sink is not None else {}),
            )
            debug["lane"] = "chat"
            debug["correlation_id"] = correlation_id
            return text, debug

        text, debug = await self._attempt_unified_turn(
            prompt=prompt,
            session_id=session_id,
            correlation_id=correlation_id,
            fcc_model_label=AGENT_ROUTE_FCC_MODEL_LABEL,
            timeout_sec=self.agent_lane_timeout_sec,
            retrieval_query=retrieval_query,
            # A daydream frame has to ride this attempt too. The chat branch already
            # forwarded extras; the agent attempt was dropping them, so the picture
            # never reached the lane that writes the message.
            **({"payload_extras": payload_extras} if payload_extras else {}),
        )
        debug["lane"] = "agent"
        debug["correlation_id"] = correlation_id
        if text or orion_refused(debug):
            return text, debug

        agent_lane_error = debug.get("error")
        logger.info(
            "endogenous_outreach_agent_lane_attempt_failed_fallback_to_chat corr=%s "
            "agent_lane_error=%s agent_lane_timeout_sec=%s",
            correlation_id,
            agent_lane_error,
            self.agent_lane_timeout_sec,
        )
        if agent_lane_error == "timeout":
            # Only a literal timeout means the attempt could plausibly still
            # be running/queued somewhere -- every other failure shape here
            # (context_overflow, error_shaped_text, no_final_frame, a raw
            # exception) means execute_unified_turn already returned, so
            # there is nothing left in flight to cancel.
            await self._cancel_abandoned_attempt(correlation_id)

        fallback_correlation_id = str(uuid4())
        fb_text, fb_debug = await self._attempt_unified_turn(
            prompt=prompt,
            session_id=session_id,
            correlation_id=fallback_correlation_id,
            fcc_model_label=None,
            timeout_sec=self.timeout_sec,
            retrieval_query=retrieval_query,
            **({"payload_extras": payload_extras} if payload_extras else {}),
        )
        fb_debug["lane"] = "chat_fallback"
        fb_debug["correlation_id"] = fallback_correlation_id
        fb_debug["agent_lane_timeout"] = agent_lane_error == "timeout"
        fb_debug["agent_lane_error"] = agent_lane_error
        fb_debug["abandoned_correlation_id"] = correlation_id
        return fb_text, fb_debug

    async def _cancel_abandoned_attempt(self, correlation_id: str) -> None:
        """Best-effort release of an agent-lane attempt this module has
        stopped waiting on. Called ONLY on a literal timeout (see
        `_generate`'s own call site) -- every other failure shape means
        execute_unified_turn already returned, so there is nothing in
        flight left to cancel.

        WHAT THIS ACTUALLY COVERS (corrected 2026-09-08 review; the original
        version of this docstring overclaimed). HarnessGovernorClient.cancel()
        publishes to the harness governor's own cancel channel
        (orion-harness-governor's cancel_listener), which only affects a run
        that has ALREADY reached HarnessGovernorClient.run()'s dispatch --
        i.e. AFTER stance_react has already completed. It is safe to call
        whether or not the run ever reached that point (fire-and-forget; a
        correlation_id nobody is tracking is simply a no-op), and orion.
        harness.fcc_motor's own pending-cancel path tolerates a
        correlation_id that never spawns a process. If the abandoned
        attempt WAS already queued or running past stance_react on the
        single-slot agent lane, this frees that slot.

        WHAT THIS DOES NOT COVER: stance_react itself is the FIRST step of
        execute_unified_turn and runs on orion-thought, a separate service
        from orion-harness-governor -- confirmed live (2026-09-08 review):
        orion-thought's bus_listener.py has no cancel-channel consumer at
        all. So if the abandoned attempt is still stuck INSIDE
        ThoughtClient.react()'s own RPC wait when this fires (the most
        likely place for a busy single-slot agent lane to actually block,
        since it is the pipeline's first LLM call), this cancel has no
        effect on it -- the abandoned stance_react request keeps running/
        queuing on the agent lane to completion server-side, this module's
        own `asyncio.wait_for` giving up on it notwithstanding. A real fix
        needs a cancel path orion-thought actually listens to; not built
        here (see PR report's Risks/concerns). Until then, a tick that
        times out on the agent lane can leave one more orphaned stance_react
        request parked on that lane -- worth watching for repeated,
        back-to-back agent-lane timeouts in production logs.
        """
        try:
            from scripts.harness_governor_client import HarnessGovernorClient

            await HarnessGovernorClient(self._harness_rpc_bus or self._bus).cancel(
                correlation_id=correlation_id, reason="outreach_agent_lane_timeout"
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "endogenous_outreach_agent_lane_cancel_failed corr=%s", correlation_id, exc_info=True
            )

    async def _attempt_unified_turn(
        self,
        *,
        prompt: str,
        session_id: str,
        correlation_id: str,
        fcc_model_label: Optional[str],
        timeout_sec: float,
        retrieval_query: Optional[str] = None,
        payload_extras: Optional[Dict[str, Any]] = None,
        cockpit_sink: Optional[Callable[[List[Dict[str, Any]]], Awaitable[None]]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """One execute_unified_turn attempt. Returns ("", debug) on any
        failure, defer, timeout, or degraded run -- see _generate()'s own
        docstring for how its two callers (agent-lane first attempt,
        chat-lane fallback) use this."""
        from orion.hub.turn_orchestrator import execute_unified_turn

        request_payload: Dict[str, Any] = {
            # no_write: this module's own _deliver() below is the sole
            # persistence path (proper OUTREACH_TAG/client_meta) -- see
            # module docstring for why the governor's own persistence step
            # is suppressed rather than reused.
            "no_write": True,
            "source": OUTREACH_TAG,
        }
        if fcc_model_label:
            request_payload["fcc_model_label"] = fcc_model_label
        if payload_extras:
            # compose()'s optional extras (attachments, gpu_lease, source); no_write always stays.
            request_payload.update({k: v for k, v in payload_extras.items() if k != "no_write"})

        started = time.monotonic()
        try:
            frames = await asyncio.wait_for(
                execute_unified_turn(
                    bus=self._bus,
                    correlation_id=correlation_id,
                    session_id=session_id,
                    user_message=prompt,
                    retrieval_query=retrieval_query,
                    payload=request_payload,
                    continuity_messages=None,
                    harness_rpc_bus=self._harness_rpc_bus or self._bus,
                    harness_step_relay=None,
                    harness_step_queue=None,
                    **({"cockpit_sink": cockpit_sink} if cockpit_sink is not None else {}),
                ),
                timeout=timeout_sec,
            )
        except (TimeoutError, asyncio.TimeoutError):
            return "", {"error": "timeout", "timeout_sec": timeout_sec}
        except Exception as exc:  # noqa: BLE001
            logger.warning("endogenous_outreach_generate_failed corr=%s err=%s", correlation_id, exc)
            return "", {"error": type(exc).__name__, "detail": str(exc)[:240]}

        elapsed = round(time.monotonic() - started, 3)
        final_frame = next(
            (f for f in frames if isinstance(f, dict) and f.get("type") == "final"), None
        )
        if final_frame is None:
            # turn_error / turn_deferred / turn_degraded / anything else --
            # the real pipeline declined or failed this turn. Thought
            # deferring/refusing an unsolicited nudge is a legitimate,
            # expected outcome here, not an error to alarm on.
            other = frames[-1] if frames else {}
            other_type = other.get("type") if isinstance(other, dict) else None
            detail = ""
            if isinstance(other, dict):
                detail = str(other.get("error") or other.get("reason") or "")[:240]
            refused = refused_error(other)
            return "", {
                "error": "no_final_frame" if refused is None else refused[:240],
                "frame_type": other_type,
                "detail": detail,
                "elapsed_sec": elapsed,
            }

        text = str(final_frame.get("llm_response") or "").strip()

        if final_frame.get("context_overflow"):
            return "", {"error": "context_overflow", "elapsed_sec": elapsed}

        # Backstop only, same convention as before (AGENTS.md §0A) -- the
        # real pipeline has its own context_overflow detection (checked
        # above), but this stays as defense in depth for any other
        # upstream failure that reports itself purely in the text.
        if looks_like_error_text(text):
            logger.warning(
                "endogenous_outreach_error_shaped_text corr=%s text=%r",
                correlation_id,
                text[:200],
            )
            return "", {"error": "error_shaped_text", "elapsed_sec": elapsed}

        debug = {
            "elapsed_sec": elapsed,
            "final_len": len(text),
            "harness_grounding_status": final_frame.get("harness_grounding_status"),
            # The identity that produced this response -- turn_orchestrator's
            # _success_frames now exposes it on the final frame (it was always
            # known at request time, just never surfaced to a caller that
            # doesn't go through _publish_unified_turn_chat_history's own
            # persistence, which this module suppresses via no_write=True).
            "fcc_model_label": final_frame.get("fcc_model_label"),
            # The motor leg's own seconds (the governor's), for a caller that times a turn by stage.
            "harness_fcc_elapsed_sec": final_frame.get("harness_fcc_elapsed_sec"),
            # How many attachments the turn really staged (None: it carried none).
            "staged_attachment_count": final_frame.get("staged_attachment_count"),
        }
        return text, debug

    # -- delivery ----------------------------------------------------------

    async def _deliver(
        self,
        *,
        text: str,
        session_id: str,
        correlation_id: str,
        model: Optional[str] = None,
        source_tag: Optional[str] = None,
        unsolicited: bool = True,
        tags: Optional[List[str]] = None,
        notification_title: Optional[str] = None,
        notification_type: Optional[str] = None,
        provenance: Optional[Dict[str, Any]] = None,
        meta_extra: Optional[Dict[str, Any]] = None,
        pictures: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """``pictures``: display records (``chat_pictures``) for the live bubble and the stored row."""
        message_id = str(uuid4())
        if pictures:
            meta_extra = {**dict(meta_extra or {}), "attachments": list(pictures)}
        self._push_to_sockets(
            text=text,
            session_id=session_id,
            correlation_id=correlation_id,
            message_id=message_id,
            provenance=provenance,
            extra={"attachments": list(pictures)} if pictures else None,
        )
        await self._publish_history(
            text=text,
            session_id=session_id,
            correlation_id=correlation_id,
            message_id=message_id,
            model=model,
            source_tag=source_tag,
            unsolicited=unsolicited,
            tags=tags,
            provenance=provenance,
            meta_extra=meta_extra,
        )
        await self._publish_notification(
            text=text,
            session_id=session_id,
            correlation_id=correlation_id,
            message_id=message_id,
            tags=tags,
            notification_title=notification_title,
            notification_type=notification_type,
        )
        # Act ledger (rung 2): an unsolicited message is a say/ask act that expects
        # Juniper to answer; orion-sql-writer closes it from chat_history_log.
        # Solicited deliveries (collapse-mirror replies, the debug route) are replies
        # to Juniper, not outreach, and must not train the outreach belief.
        if not unsolicited:
            return
        from scripts.act_emit import publish_outreach_act

        await publish_outreach_act(
            self._bus,
            text=text,
            message_id=message_id,
            correlation_id=correlation_id,
            session_id=session_id,
            source_tag=source_tag,
        )

    async def record_in_thread(self, *, text: str, session_id: str, correlation_id: str, source_tag: str,
                               meta: Optional[Dict[str, Any]] = None) -> bool:
        """Write one message of Orion's into ONE chat thread's history and nothing else: no socket push, no
        notification, no outreach act, and it does not count on the daily cap. For a reply that must be in the
        thread when Juniper opens it even though the live send was held (intentions Prime takes on: the carry
        turn's reply when quiet hours, the cap or the economy held the ping). False when nothing would be
        published (no bus, or PUBLISH_CHAT_HISTORY_LOG off). True means PUBLISHED, not stored: publish_chat_history
        logs and swallows a failed publish, so the caller checks for the chat_history_log row itself."""
        from scripts.chat_history import build_chat_history_envelope, publish_chat_history

        if not self._bus or not getattr(self._bus, "enabled", False):
            return False
        try:
            from scripts.chat_history import settings as _history_settings

            if not getattr(_history_settings, "PUBLISH_CHAT_HISTORY_LOG", True):
                return False
        except ImportError:
            pass
        client_meta: Dict[str, Any] = {"unsolicited": True, "source": str(source_tag), "delivered_live": False,
                                       **dict(meta or {})}
        env = build_chat_history_envelope(
            content=text, role="assistant", session_id=session_id, correlation_id=correlation_id, speaker="Orion",
            tags=[OUTREACH_TAG, source_tag], message_id=str(uuid4()), client_meta=client_meta,
        )
        await publish_chat_history(self._bus, [env])
        return True

    def juniper_session_id(self, exclude_prefixes: Sequence[str] = ("retro-guest-",)) -> str:
        """The newest connected socket's session that is not a guest's (the game page uses
        ``retro-guest-<sitting id>`` for a player who has not said they are Juniper), else the fallback."""
        for entry in reversed(list(self._connections.values())):
            sid = str(entry.get("session_id") or "")
            if sid and not any(sid.startswith(p) for p in exclude_prefixes):
                return sid
        return self.fallback_session_id

    async def deliver_line(
        self,
        *,
        text: str,
        correlation_id: str,
        source_tag: str,
        claim: Callable[[], Awaitable[bool]],
        session_id: Optional[str] = None,
        model: Optional[str] = None,
        push_extra: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Deliver a line Orion says to a person who plays (game company patch 3, scripts/retro_commentary.py).

        Not ``offer_message``: a line is for the person at the screen. It sends no notification, opens no
        outreach act (the caller opens ``hub.retro_commentary say``), does not count on the daily cap and skips
        the schedule and rate gates (the body economy is the line's rate control; Juniper's word on quiet hours
        while a sitting is open, 2026-11-16). Two guards stay: the closed-vocabulary grounding guard, and
        ``claim``: an awaitable the caller supplies that moves the line's own row from running to delivered and
        returns False when that row was already marked yielded (Juniper spoke). It runs under the send lock,
        immediately before the push, so a yielded line is never said even when its draft finished afterwards.
        Every outcome writes one decision row through ``_record`` (source ``source_tag``)."""
        extra: Dict[str, Any] = {**dict(meta or {}), "correlation_id": correlation_id}
        body = str(text or "").strip()
        if not body:
            return self._record({**extra, "outreach": False, "reason": "empty_generation", "source": source_tag},
                                forced=False)
        tension_reason = await self._fetch_fresh_tension_reason()
        offending = self._named_ungrounded_terms(body, tension_reason, correlation_id)
        if offending:
            return self._record({**extra, "outreach": False, "reason": "named_ungrounded_signal",
                                 "source": source_tag, "offending_terms": offending},
                                forced=False, tension_reason=tension_reason)
        async with self._send_lock:
            if not await claim():
                return self._record({**extra, "outreach": False, "reason": "yielded", "source": source_tag},
                                    forced=False)
            sid = str(session_id) if session_id else self.juniper_session_id()
            message_id = str(uuid4())
            self._push_to_sockets(text=body, session_id=sid, correlation_id=correlation_id, message_id=message_id,
                                  extra={**dict(push_extra or {}), "source": source_tag})
            await self._publish_history(text=body, session_id=sid, correlation_id=correlation_id,
                                        message_id=message_id, model=model, source_tag=source_tag,
                                        meta_extra=dict(push_extra or {}))
            logger.info("endogenous_outreach_line_sent corr=%s session=%s chars=%d source=%s",
                        correlation_id, sid, len(body), source_tag)
            return self._record({**extra, "outreach": True, "reason": "sent", "source": source_tag,
                                 "session_id": sid, "message_id": message_id, "chars": len(body)}, forced=False)

    def _push_to_sockets(
        self,
        *,
        text: str,
        session_id: str,
        correlation_id: str,
        message_id: str,
        provenance: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Fan out to live sockets. Deliberately omits ``state`` and the
        recall/routing debug keys so an outreach bubble cannot stomp the panels
        showing the last real turn. ``extra``: caller keys (a game line's ``source``, ``retro_sitting_id``,
        ``line_id``); the core keys always win."""
        payload = {**dict(extra or {}),
            "kind": OUTREACH_KIND,
            "llm_response": text,
            "mode": "orion",
            "correlation_id": correlation_id,
            "message_id": message_id,
            "session_id": session_id,
        }
        if provenance:
            payload["outreach_provenance"] = dict(provenance)
        for connection_id, entry in list(self._connections.items()):
            queue = entry.get("queue")
            if queue is None:
                continue
            try:
                queue.put_nowait(dict(payload))
            except asyncio.QueueFull:
                logger.warning("endogenous_outreach_queue_full connection=%s", connection_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("endogenous_outreach_push_failed connection=%s err=%s", connection_id, exc)

    async def _publish_history(
        self,
        *,
        text: str,
        session_id: str,
        correlation_id: str,
        message_id: str,
        model: Optional[str] = None,
        source_tag: Optional[str] = None,
        unsolicited: bool = True,
        tags: Optional[List[str]] = None,
        provenance: Optional[Dict[str, Any]] = None,
        meta_extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        try:
            from scripts.chat_history import build_chat_history_envelope, publish_chat_history

            # `model` is turn_orchestrator's `fcc_model_label` (e.g.
            # "MODEL_SONNET"), threaded from `_success_frames`'s final frame
            # through `_generate`'s debug dict -- the real identity that
            # produced this response, known at request time and previously
            # dropped on the floor between there and here. `speaker="Orion"`
            # stays as the persona label regardless; `model` is the separate,
            # additive `response_identity`/served-model field (see
            # worker.py::_ensure_chat_history_from_message, which prefers
            # `model` over `speaker` when both are present).
            if tags is None:
                # OUTREACH_TAG always for endogenous path, so every unsolicited
                # message stays findable through one tag; source_tag is ADDITIVE.
                history_tags = [OUTREACH_TAG] if not source_tag else [OUTREACH_TAG, source_tag]
            else:
                history_tags = list(tags)
            client_meta: Dict[str, Any] = {"unsolicited": True} if unsolicited else {}
            if source_tag:
                # `tags` is not a chat_history_log column; the row's own
                # client_meta is the only place a reader of that table can
                # learn WHICH loop produced this unsolicited message. The
                # reply stamp (`outreach_provenance.reply_stamp_for_session`)
                # copies it into `in_reply_to_source` on Juniper's next turn.
                client_meta["source"] = str(source_tag)
            if provenance:
                client_meta["outreach_provenance"] = dict(provenance)
            if meta_extra:
                client_meta = {**dict(meta_extra), **client_meta}
            if client_meta.get("attachments"):
                # The tray finds this row again by message id (scripts/chat_pictures.py).
                client_meta["message_id"] = message_id
            env = build_chat_history_envelope(
                content=text,
                role="assistant",
                session_id=session_id,
                correlation_id=correlation_id,
                speaker="Orion",
                model=model,
                tags=history_tags,
                message_id=message_id,
                client_meta=client_meta,
            )
            await publish_chat_history(self._bus, [env])
        except Exception as exc:  # noqa: BLE001
            logger.warning("endogenous_outreach_history_failed corr=%s err=%s", correlation_id, exc)

    async def _publish_notification(
        self,
        *,
        text: str,
        session_id: str,
        correlation_id: str,
        message_id: str,
        tags: Optional[List[str]] = None,
        notification_title: Optional[str] = None,
        notification_type: Optional[str] = None,
    ) -> None:
        resolved_type = notification_type or OUTREACH_TAG
        notify_tags = list(tags) if tags is not None else [OUTREACH_TAG]
        title = notification_title or "Orion reached out"
        if resolved_type == OUTREACH_TAG:
            # Durable path: orion-notify writes a notify_requests row keyed by
            # this message_id (the same id as the chat_message row) and
            # publishes the live in-app event itself. The row stays open until
            # Juniper dismisses it in the tray, across Hub restarts.
            if await self._persist_outreach_via_notify(
                text=text,
                session_id=session_id,
                correlation_id=correlation_id,
                message_id=message_id,
                tags=notify_tags,
                title=title,
            ):
                return
        if not self._bus:
            return
        try:
            notification = HubNotificationEvent(
                notification_id=uuid4(),
                created_at=datetime.now(timezone.utc),
                severity="info",
                event_kind=OUTREACH_EVENT_KIND,
                source_service="orion-hub",
                title=title,
                body_text=text,
                tags=notify_tags,
                correlation_id=correlation_id,
                session_id=session_id,
                message_id=UUID(message_id),
                notification_type=resolved_type,
            )
            env = BaseEnvelope(
                kind="notify.in_app.v1",
                source=_source_ref(),
                correlation_id=correlation_id,
                payload=notification.model_dump(mode="json"),
            )
            await self._bus.publish(self.notify_channel, env)
        except Exception as exc:  # noqa: BLE001
            logger.warning("endogenous_outreach_notify_failed corr=%s err=%s", correlation_id, exc)

    async def _persist_outreach_via_notify(
        self,
        *,
        text: str,
        session_id: str,
        correlation_id: str,
        message_id: str,
        tags: List[str],
        title: str,
    ) -> bool:
        """Send one outreach message through orion-notify's /chat/message.

        Returns True only when orion-notify accepted it. Then orion-notify owns
        both the durable row and the live in-app event, so the caller must not
        publish a second in-app event. Returns False when no client is wired or
        the call failed; the caller then falls back to the old direct publish,
        so the live tray still gets the message (just not durably).
        """
        client = self.notify_client
        if client is None:
            return False
        durable_tags = list(tags)
        if OUTREACH_TAG not in durable_tags:
            # The tray asks orion-notify for open rows by this tag.
            durable_tags.append(OUTREACH_TAG)
        preview = text if len(text) <= 280 else text[:279] + "\u2026"
        try:
            accepted = await asyncio.to_thread(
                client.chat_message,
                session_id=session_id,
                preview_text=preview,
                full_text=text,
                title=title,
                severity="info",
                require_read_receipt=True,
                tags=durable_tags,
                source_service="orion-hub",
                correlation_id=correlation_id,
                message_id=UUID(message_id),
                notification_type=OUTREACH_TAG,
            )
        except Exception as exc:  # noqa: BLE001 -- NotifyClient never raises; a fake or a bug might
            logger.warning("endogenous_outreach_durable_notify_failed corr=%s err=%s", correlation_id, exc)
            return False
        if not getattr(accepted, "ok", False):
            logger.warning(
                "endogenous_outreach_durable_notify_failed corr=%s detail=%s -- falling back to direct in-app publish",
                correlation_id,
                getattr(accepted, "detail", None),
            )
            return False
        logger.info(
            "endogenous_outreach_durable_notify_ok corr=%s message_id=%s notification_id=%s",
            correlation_id,
            message_id,
            getattr(accepted, "notification_id", None),
        )
        return True
