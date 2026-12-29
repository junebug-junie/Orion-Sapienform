"""One shape for everything that can compete for Orion's attention.

Spec: docs/superpowers/specs/2026-10-07-orion-self-calibration-design.md,
section "A. The attention seam" (PR #2528, approved 2026-10-07 / 2026-10-10).

A candidate is either ``internal`` (the body: a substrate node's prediction
error) or ``external`` (the world: chat activity, camera surprise). Both carry
the SAME unusualness reading -- ``PredictionErrorMagnitudeV1``, reused as-is:
the current value's percentile against that source's own 7-day history, a
band, a trend and an explicit ``insufficient_history``. Because every source
is scored against its own normal, internal and external candidates are on one
scale and no exchange rate between them is needed.

``absent`` is separate from the reading on purpose: a source that cannot
measure right now (camera frames stale, chat log unreadable, a body node that
has not reported for half an hour) is NOT a calm source, and must never be
ranked as one. The ranking rule lives in ``orion.attention.world_first``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from orion.schemas.attention_frame import PredictionErrorMagnitudeV1

AttentionSourceKindV1 = Literal["internal", "external"]

# World sources. Kept in this light schema module so thin consumers (reverie
# proposals) can recognise a world target without importing the ranking code.
WORLD_CHAT_SOURCE_ID = "world:chat"
WORLD_READING_SOURCE_ID = "world:reading"
# Someone plays a game on Orion's Retro service (game company patch 4, spec
# docs/superpowers/specs/2026-11-16-game-company-watch-and-commentary-design.md section 7). Built by
# orion.attention.world_first.play_candidate from retro_sitting; eligible only while Orion watches.
WORLD_PLAY_SOURCE_ID = "world:play"
# What an organ made of a thought that won attention (orion/attention/reactions.py). Not the world, and not the body.
REACTION_SOURCE_ID = "thought:reaction"
# Armed car session. A hold beside the turn-toward contest, not a candidate in it.
# orion.substrate.world_body_hold is the only writer. world_first does not build it.
WORLD_BODY_SOURCE_ID = "world:body"
PERCEPTION_NODE_ID = "node:substrate.perception"
WORLD_SOURCE_PREFIX = "world:"

# Camera surprise for the outdoor walkway camera (2026-10-15). A separate node
# so a busy street never overwrites the room cameras' reading in
# PERCEPTION_NODE_ID. Underscore, not a dot: the metric registry builds URNs as
# "<node>.<channel>", so a dotted suffix would be ambiguous.
PERCEPTION_WALKWAY_NODE_ID = "node:substrate.perception_walkway"

# Per-consumer fences: substrate nodes that are written and recorded (graph
# node, receipt, prediction-error history) but kept out of one cognition
# candidate builder. Endogenous curiosity, the substrate attention broadcast and
# the attention runtime's world-first candidates each pick up ANY
# node:substrate.* node carrying prediction_error, so "not this consumer yet"
# needs an explicit fence. Removing an id from a set is the go-live decision for
# that node in that consumer, made after its live-data sanity check (AGENTS.md
# metric quality gate, step 4).
#
# The walkway camera node, 2026-10-15: curiosity reads it (Juniper's decision;
# gate record in docs/superpowers/pr-reports/2026-10-15-walkway-street-into-mind-pr.md).
# It stays fenced from every attention path that does NOT judge bands (the
# broadcast's salience signals). The world-first contests admit it only under
# ATTENTION_MIN_BAND_BY_NODE_ID below.
NO_ATTENTION_CONSUMER_NODE_IDS: frozenset[str] = frozenset({PERCEPTION_WALKWAY_NODE_ID})

# Street EVENTS (doorbell ring, graded cross-camera handoffs), 2026-10-20:
# docs/superpowers/specs/2026-10-20-street-continuity-handoff-design.md
# section 6, Juniper's rule in PR #2763 (answer 7). Written by
# orion-substrate-runtime from orion:vision:street:events through the gate in
# orion/substrate/street_attention.py. Admitted to attention (deliberately NOT
# in NO_ATTENTION_CONSUMER_NODE_IDS: its value comes from gated events, not
# pixels) and labelled as the outside world (is_world_source_id). Fenced from
# endogenous curiosity until Juniper decides that consumer after live data, the
# same go-live rule the walkway node followed. Rollback: add it to
# NO_ATTENTION_CONSUMER_NODE_IDS, or SUBSTRATE_STREET_ATTENTION_ENABLED=false.
STREET_NODE_ID = "node:substrate.street"

# Room arrival (someone walked in and stayed), 2026-12-07 / issue #4537:
# docs/superpowers/specs/2026-11-03-room-arrival-attention-event-design.md.
# Written by orion-substrate-runtime from orion:vision:room:events through
# orion/substrate/room_attention.py. World source; fenced from curiosity until
# a later go-live decision (same rule as the street node).
ROOM_ARRIVAL_NODE_ID = "node:substrate.room_arrival"

# Juniper poking around Hub (browse / page open), not only chat turns.
# Built by orion.attention.world_first.hub_candidate from substrate_hub_presence
# browse freshness. External world source like world:chat.
WORLD_HUB_SOURCE_ID = "world:hub"

# Walkway rhythm forecast surprise (PE retire design rev 4, item 5; Juniper 2026-11-24): how surprised the
# rhythm forecast was by who did or didn't appear. Written by orion/substrate/prediction_street_rhythm.py
# (the id string lives here so this module stays free of orion.substrate imports). A WORLD node (below).
STREET_RHYTHM_NODE_ID = "node:prediction.street_rhythm"

# SHADOW GATE. A shadow node is written, sampled into the history table and shown on /health and the
# glossary, but it does not compete in the attention contests (world_first_fenced, so it cannot win, author
# a goal or reach Prime, which takes its concerns from attention) and cannot seed curiosity
# (NO_CURIOSITY_CONSUMER_NODE_IDS). street_rhythm goes live only after its 7-day calm check passes:
#   services/orion-prediction/evals/run_street_rhythm_calm_eval.py --days 7 --check
# Going live is this one line: STREET_RHYTHM_SHADOW = False (one constant, read by every consumer in every
# service, so attention and curiosity cannot drift apart the way per-service env flags could).
STREET_RHYTHM_SHADOW: bool = True
SHADOW_NODE_IDS: frozenset[str] = frozenset({STREET_RHYTHM_NODE_ID} if STREET_RHYTHM_SHADOW else ())

NO_CURIOSITY_CONSUMER_NODE_IDS: frozenset[str] = frozenset({STREET_NODE_ID, ROOM_ARRIVAL_NODE_ID}) | SHADOW_NODE_IDS

# Per-node band floor for the world-first contests (2026-10-21, Juniper's
# option D). A node listed here competes as a candidate, but is eligible only at
# or above this band FOR ITSELF (its own 7-day window, judged on the mid-rank
# percentile so ceiling ties at 1.0 can reach it). Walkway: only its p99+ tail
# ("unusual"). Replay of live readings 2026-10-17..21: 35.9% of its p99+
# readings fell within 2.5 min of a person/dog/bike/stroller motion story,
# against 7.2% for any reading, while its p90-p99 band was at chance (6.2%).
# Overrides NO_ATTENTION_CONSUMER_NODE_IDS for those two contests only.
# Known limit (old score): a 1.0 reading reached mid-rank p99 only while fewer
# than ~2% of the window sat at the 1.0 ceiling (live 1.5% on 2026-10-21).
# 2026-11-24 (PE retire Patch 3): the walkway's value is now camera scene change
# in nats (orion/substrate/scene_change.py), a calibrated rank with no ceiling
# pile-up (replay max 3.93 against the 4.67 cap), so the p99+ floor is reachable
# without the mid-rank trick. Its window is current-scale rows only, so the
# walkway (and the room camera) read insufficient_history in the contests until
# 200 new rows exist: about 13 h at one row per ~4 min sampler pass, after the
# scorer's first-deploy warm-up of 4 h -- about 17 h in all. Re-measure the
# walkway win rate on scale = 'v2' rows
# (services/orion-substrate-runtime/evals/run_scene_change_calm_eval.py).
# Rollback: delete the entry (the fence above then applies everywhere again).
# Record: docs/superpowers/pr-reports/2026-10-21-camera-surprise-honest-input-pr.md.
ATTENTION_MIN_BAND_BY_NODE_ID: dict[str, str] = {PERCEPTION_WALKWAY_NODE_ID: "unusual"}

# Family A room joint surprise (#3575; Juniper's #3580 decision, 2026-11-17): office eCO2, PM2.5,
# lux and humidity (sound once #3581 fixes the meter) forecast together, scored as one joint miss. Their causes are people,
# windows, time of day and weather, so the node is WORLD: it can author a goal that permits the
# readonly fetch/recall acts (requires_world_goal) and the body-only gates skip it. Office temp
# stays body (node:prediction.body_joint) until family C measures Orion's share of it.
# Written by orion/substrate/prediction_joint_surprise.py; the id string lives here so this
# module stays free of orion.substrate imports.
ROOM_JOINT_NODE_ID = "node:prediction.room_joint"

# Substrate nodes that measure the outside world, not Orion's body. The
# walkway is an outdoor camera, so it is world (2026-10-21): external sources
# are absent after 180 s without a reading (longer for a slower writer:
# orion.attention.world_first.EXTERNAL_MAX_AGE_SEC_BY_NODE), and the body-only
# self-signal gates (equilibrium episodes, hourly outcomes) do not read it. The
# street node (doorbell rings, cross-camera handoffs) and the room joint are world too, and so is the
# walkway rhythm forecast surprise (people and vehicles on the street).
_WORLD_NODE_IDS: frozenset[str] = frozenset(
    {
        PERCEPTION_NODE_ID,
        PERCEPTION_WALKWAY_NODE_ID,
        STREET_NODE_ID,
        ROOM_ARRIVAL_NODE_ID,
        ROOM_JOINT_NODE_ID,
        STREET_RHYTHM_NODE_ID,
    }
)


def world_first_fenced(node_id: str) -> bool:
    """True when the world-first contests must not build a candidate for
    ``node_id``: fenced from attention and not admitted under a band floor, or
    a retired prediction-error node (its stored value is not a reading), or a
    shadow node (``SHADOW_NODE_IDS``: written, not yet allowed to compete)."""
    # Lazy: orion.substrate's package init is heavy, and every caller of this
    # function (attention broadcast, attention-runtime) already loaded it.
    from orion.substrate.prediction_error_freshness import is_retired_prediction_error_node

    if is_retired_prediction_error_node(node_id):
        return True
    if node_id in SHADOW_NODE_IDS:
        return True
    return node_id in NO_ATTENTION_CONSUMER_NODE_IDS and node_id not in ATTENTION_MIN_BAND_BY_NODE_ID


def is_world_source_id(source_id: str | None) -> bool:
    """True for an external (world) source id: chat, camera surprise (room and
    walkway), street events, or any future ``world:*`` source. Everything else is the body."""
    sid = str(source_id or "")
    return sid.startswith(WORLD_SOURCE_PREFIX) or sid in _WORLD_NODE_IDS


# Polarity comes from the semantic layer (orion.metrics.semantics.
# derived_channel_polarity), never invented per candidate. None = the layer
# declares no direction (e.g. a trigger, whose value is "it fired").
AttentionPolarityV1 = Literal["higher_is_better", "higher_is_worse"]


class AttentionCandidateV1(BaseModel):
    """One source's bid for attention this tick, with its own sense of scale."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["attention.candidate.v1"] = "attention.candidate.v1"
    candidate_id: str
    # What is being attended to: a substrate node id (``node:substrate.*``) or
    # a world source id (``world:chat``).
    source_id: str
    source_kind: AttentionSourceKindV1
    label: str
    unusualness: PredictionErrorMagnitudeV1
    # Mid-rank percentile (share below + half the share equal) in the RAW
    # value direction, when the builder had the history. Ranking key only:
    # eligibility uses unusualness.percentile_now (strict-below) so an
    # all-zero history with a current 0 still reads as rest.
    rank_percentile: float | None = Field(default=None, ge=0.0, le=1.0)
    observed_at: datetime | None = None
    # Silence is not calm: True when the source could not measure this tick.
    absent: bool = False
    absent_reason: str | None = None
    # From the semantic layer (glossary value_kind / derived polarity), copied
    # here so a stored frame says why a candidate was or was not eligible.
    value_kind: str | None = None
    polarity: AttentionPolarityV1 | None = None
    # Set when the semantic layer says this source is EVENT-WRITTEN: one
    # reading per event, carried forward unchanged until the next event
    # (orion.attention.world_first.prediction_error_is_event_written). The
    # reading is news for this many seconds after the event that wrote it
    # (its unusualness.age_sec), then stops competing even though the carried
    # value is unchanged. None = a level read every tick, or decay disabled.
    event_window_sec: float | None = Field(default=None, gt=0.0)
    # Set for an INTERNAL source the semantic layer marks as read every tick
    # (was biometrics, retired 2026-11-18: orion.attention.world_first.
    # node_prediction_error_continuous). Such a source is high for itself ~10%
    # of the time by construction, so it competes only when it has been hot for
    # more than orion.attention.sustained.SUSTAIN_DWELL_SEC of the trailing
    # ``sustain_window_sec`` and is hot now. ``hot_dwell_sec`` is that dwell,
    # measured over the source's own readings. Both None = the rule does not
    # apply (not a per-tick body source, no history, or
    # ATTENTION_SUSTAINED_BODY_ENABLED=false): today's verdict exactly.
    sustain_window_sec: float | None = Field(default=None, gt=0.0)
    hot_dwell_sec: float | None = Field(default=None, ge=0.0)
    evidence_refs: list[str] = Field(default_factory=list)
    # What the source actually saw, not just that it fired (spec
    # docs/superpowers/specs/2026-10-16-attention-world-candidates-design.md,
    # "What the winner carries downstream"). Carried by the substrate broadcast
    # into the winning signal's provenance["world_evidence"], which reverie
    # renders. Never part of ranking, never in the debug trace. world:chat:
    # Juniper's latest message (orion.attention.world_first.chat_candidate).
    # Additive and optional: built and consumed in-process, never deserialized
    # from another service.
    evidence: dict[str, Any] | None = None
    # Set by a builder whose source is MEASURED (so it is not absent and its reading still shows) but
    # which may not compete this tick, with the reason. world:play: Orion is not watching the sitting
    # (no open sitting, the watch is off, or no stored look note in the last 3 minutes). judge_candidate
    # reads it after the history check, so the value, percentile and band are still traced. None = no gate.
    not_eligible_reason: str | None = None
    # Hunger (world:play only, 2026-11-25): set by a builder whose source competes on how long attention has
    # gone without it, not on how busy it is for its own week. ``hunger`` is the pull, 0..1
    # (orion.physiology.appetite.intensity over ``hunger_unfed_sec``); ``hunger_unfed_sec`` is the time since
    # attention last went to the source in this sitting (or since the sitting began). judge_candidate makes
    # such a candidate eligible and ranks it by ``hunger``; a builder sets it only while the source may
    # compete (Orion is watching). Both None = the band rule, exactly as before. In-process only.
    hunger: float | None = Field(default=None, ge=0.0, le=1.0)
    hunger_unfed_sec: float | None = Field(default=None, ge=0.0)
