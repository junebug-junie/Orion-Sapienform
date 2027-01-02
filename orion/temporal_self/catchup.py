"""Prime's catch-up: the episodes Prime has not been shown yet, in the order they were lived. Pure.

Spec: docs/superpowers/specs/2026-12-11-prime-wake-nod-design.md, patch 1.

Beside Orion's now (orion/temporal_self/now.py), not instead of it. The now is a glance: at most 2 rows per organ, the
strongest first. The catch-up is a stretch: every finished episode once, oldest lived first, at most CATCHUP_FRAME_BEATS
per thought, with the time between them and what Orion's senses recorded in that time.

Every ``TemporalSourceKind`` is in exactly one of three sets: EPISODE_KINDS (one row is one beat), SENSING_KINDS
(counted inside the gap it falls in, never listed) and EXCLUDED_KINDS (neither). tests/test_catchup.py fails on a kind
in none or in two, so a new kind is never quietly turned into a number. ``curiosity_run`` is the one split: a run that
moved or formed something is a beat, any other run is sensing (``is_episode``). The feeling kinds depend on a switch
(``kinds_for``, ``sensing_for``).

What is unread is decided by event id, never by time: orion-durable-runs marks a row ``closed`` when a closed
``prime_catchup`` read listed it and the row has not been rewritten since. Closing 12 beats never skips the 13th.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Optional, Sequence

from orion.schemas.temporal_self import (
    CATCHUP_FRAME_BEATS,
    CatchupEpisodeV1,
    CatchupGapV1,
    CatchupLatestV1,
    TemporalCatchupV1,
)
from orion.temporal_self.now import keep_latest_review_per_pr, magnitude, now_label

EPISODE_KINDS: frozenset[str] = frozenset({
    "memory_episode", "curiosity_run", "reading_turn", "street_event", "orion_want", "visual_run", "dream_day",
    "reverie_question", "intention_close", "embodied_action", "embodied_body_event", "body_change_review", "day_letter",
    "embodied_roam",  # one ended free roam of the car (spec 2026-12-25)
    "project_step", "chat_turn", "goal_episode", "retro_play", "office_session", "room_arrival", "personality_choice",
    "experiment_result", "finding_bet", "replica_thought",
    # Added after the design (rest mode, 2026-12-15): a host of Orion's going to rest, waking, or awake again. A rare
    # body event Orion lived, like embodied_body_event; not a reading of a sensor.
    "rest_transition",
    # Stage D (issue #5158): the explorers found something, and it came on the agenda.
    "exploration_finding",
    # A chore moment Orion lived: offered, refused, taken, a draft pull request, a block, or a merge.
    "chore",
    # The same for a fix picked from a daily letter.
    "letter_chore",
    # Juniper turned one of Orion's cameras off or on: something she did to Orion's senses, not a sensor reading.
    "camera_switch",
    # A camera answered a question Prime asked. Prime is shown it first in its next thought; this keeps it in the order it was lived.
    "camera_answer",
    # One sitting in which Orion chose what to read, test or tell Juniper, and the weekly measure of how linked the organs were
    # (one row a week). Both were held back until the attention winner test closed on 2026-12-24.
    "choice_sitting", "integration_measure",
    # A guess of Orion's own came due: what they expected from their picture of what is going on, and what came of it.
    "expectation_result",
    # A camera's name for somebody reached Orion in a turn, or Juniper said such a name was wrong. Rare, once per person and visit.
    "name_told", "name_correction",
    # Juniper said who somebody was that no camera could name. At most ten a sitting.
    "who_told",
    # Understanding Step 1b: what Orion makes of recent events changed. Written only while its switch is on.
    "understanding_version",
    # Something Orion took up on purpose: opened, gone on with, paused, starved, ended. A record of the now, never an offer to Prime.
    "pursuit_moment",
    # Map and ways: one experience when a way is born, rewritten, or rested (not one per use).
    "way_moment",
    # Feeling Patch 2: one budgeted feeling transition is a beat Prime can be shown.
    "feeling_transition",
    # A finished wonder sitting. Rare, and something Orion lived.
    "wonder_sitting",
    # A day on which Orion looked back at things they did. That they did, never what they said.
    "look_back_day",
    # A feeling change that won attention and reached a run or a chat (``is_episode``). Only while noticing is on (``kinds_for``).
    "feeling_noticed",
    # A belief, finding or concept of Orion's that changed. That it changed, never the words.
    "mind_change",
    # What Orion said about somebody they opened: that they met them, that they matter, that they are let go.
    "someone_moment",
    # One event of a with-you ask: opened, replied, answered, withdrawn, or the pin moved.
    "with_you_ask",
})
SENSING_KINDS: frozenset[str] = frozenset({
    "vision_percept", "attention_row", "attention_loop_raised", "attention_loop_verdict", "body_binding",
    "presence_transition", "hub_browse", "gpu_wait", "action_outcome", "dream_cycle", "dream_hypothesis",
    "prediction_surprise", "visual_deferral", "metacog_observation", "arousal_transition", "faculty_status_changed",
    "field_dominance_run", "consolidation_window_close", "retro_look",
})
# prime_thought is this reader itself. reverie_chain and expectation_verdict are retired. rhythm_measure is a census.
# autopilot_turn stands beside nearly every chat_turn, and the chat_turn is on the page already.
EXCLUDED_KINDS: frozenset[str] = frozenset({
    "prime_thought", "reverie_chain", "expectation_verdict", "rhythm_measure", "autopilot_turn",
    "feeling_rollup_lane_failed",
})

# Kinds a reader must say it knows (``?knows=``) before they are on its page. The page is validated as a whole, so one kind an older
# orion-mind does not know would cost Prime the whole catch-up. Held back, it stays unread (unread is by event id) and comes once the
# reader is new. A new episode kind goes in here too.
ASKED_FOR_KINDS: frozenset[str] = frozenset({"who_told", "feeling_noticed", "mind_change", "someone_moment", "with_you_ask"})

# FEELING_NOTICED_ENABLED, which orion-durable-runs passes in as ``feelings_noticed``. On: the noticed feeling is the line, and the change
# behind it is only counted in the gap. Off: the change is the line, as before, and no noticed feeling is listed.
FEELING_CHANGE, FEELING_NOTICED = "feeling_transition", "feeling_noticed"

SPLIT_KIND = "curiosity_run"
MIN_GAP_SEC = 1


def kinds_for(knows: Optional[str], *, feelings_noticed: bool = False) -> frozenset[str]:
    """The episode kinds on the page of a reader that says it knows ``knows`` (comma-separated; None: an older reader)."""
    left_out = FEELING_CHANGE if feelings_noticed else FEELING_NOTICED
    return EPISODE_KINDS - (ASKED_FOR_KINDS - {k.strip() for k in (knows or "").split(",")}) - {left_out}


def sensing_for(*, feelings_noticed: bool = False) -> frozenset[str]:
    """The kinds counted in the gaps."""
    return SENSING_KINDS | {FEELING_CHANGE} if feelings_noticed else SENSING_KINDS


def is_episode(row: Mapping[str, Any]) -> bool:
    kind = str(row.get("source_kind") or "")
    if kind not in EPISODE_KINDS:
        return False
    if kind == FEELING_NOTICED:  # a win that nobody met is stored and never listed
        return bool((row.get("payload") or {}).get("reached"))
    if kind == FEELING_CHANGE:  # stored without a daily limit, to be counted. Noticing can be off again: a month of them would fill the list
        return (row.get("payload") or {}).get("no_daily_limit") is not True
    return kind != SPLIT_KIND or (magnitude("curiosity_moved_formed", row) or 0.0) > 0


@dataclass(frozen=True)
class StretchPlan:
    """``frame``: the rows this read shows, oldest lived first. ``remaining``: unread rows past them. ``latest``: the
    latest-lived unread row. ``lived_shown``: the latest lived time an earlier thought was already shown."""

    frame: list[Mapping[str, Any]]
    remaining: int
    latest: Optional[Mapping[str, Any]]
    lived_shown: Optional[datetime]


def plan_stretch(rows: Sequence[Mapping[str, Any]], *, lived_shown: Optional[datetime] = None,
                 limit: int = CATCHUP_FRAME_BEATS) -> StretchPlan:
    """``rows``: event_id, source_kind, occurred_at, ingested_at, ``closed``, and a ``payload`` with at least n_moved,
    n_formed, pr_number, round_index, reached and no_daily_limit. Review rows must include the closed ones: rounds of one pull request collapse
    to the latest over read and unread together, so an earlier round never surfaces once a later one was shown."""
    kept = keep_latest_review_per_pr([r for r in rows if is_episode(r)])
    unread = sorted((r for r in kept if not r.get("closed")), key=lambda r: (r["occurred_at"], str(r["event_id"])))
    limit = max(0, min(int(limit), CATCHUP_FRAME_BEATS))
    return StretchPlan(frame=unread[:limit], remaining=max(0, len(unread) - limit),
                       latest=unread[-1] if unread else None, lived_shown=lived_shown)


def gap_spans(plan: StretchPlan, as_of: datetime) -> list[tuple[datetime, datetime]]:
    """The spans to count sensing rows in, oldest first: from the last beat an earlier thought was shown to the first
    of these, between neighbours, and after the last one up to ``as_of``. No span after the last one while unread
    episodes remain: the next unread beat is there, and the thought that shows it gets that gap."""
    ats = [r["occurred_at"] for r in plan.frame]
    if not ats:
        return []
    if plan.lived_shown is not None and plan.lived_shown < ats[0]:
        ats.insert(0, plan.lived_shown)
    if plan.remaining == 0 and as_of > ats[-1]:
        ats.append(as_of)
    return [(a, b) for a, b in zip(ats, ats[1:]) if (b - a).total_seconds() >= MIN_GAP_SEC]


def _is_revised(row: Mapping[str, Any]) -> bool:
    sup = (row.get("payload") or {}).get("supersedes")
    return isinstance(sup, list) and bool(sup)


def _late(i: int, frame: Sequence[Mapping[str, Any]], lived_shown: Optional[datetime]) -> bool:
    """Stored after a beat that was lived later: one in this frame, or one an earlier thought was shown."""
    row = frame[i]
    if lived_shown is not None and lived_shown > row["occurred_at"]:
        return True
    return any(o["occurred_at"] > row["occurred_at"] and o["ingested_at"] < row["ingested_at"] for o in frame[i + 1:])


def build_catchup(
    plan: StretchPlan,
    full: Mapping[str, Mapping[str, Any]],
    counts: Mapping[tuple[datetime, datetime], Mapping[str, Any]],
    *,
    since: datetime,
    as_of: datetime,
    shown_id: Optional[str] = None,
) -> TemporalCatchupV1:
    """``full``: event_id -> the stored row (label, verdict, payload, source_ref). ``counts``: span ->
    ``{"sensing": {kind: n}, "already_read": n, "last_sensing": datetime | None}``.

    The span after the last episode ends at the latest sensing row in it, not at the clock, and is left out when there
    is none: a quiet tick never adds "nothing happened for 15 seconds"."""
    episodes: list[CatchupEpisodeV1] = []
    for i, r in enumerate(plan.frame):
        eid = str(r["event_id"])
        row = full.get(eid) or r
        payload = row.get("payload") or {}
        revised = _is_revised(row)
        episodes.append(CatchupEpisodeV1(
            episode_id=eid, at=r["occurred_at"], source_kind=r["source_kind"], source_ref=str(row.get("source_ref") or ""),
            text=now_label(str(r["source_kind"]), row.get("label"), row.get("verdict"), payload),
            # A rewrite moves ingested_at, so a revised beat would always look late: it says revised instead.
            late=not revised and _late(i, plan.frame, plan.lived_shown), revised=revised))
    gaps: list[CatchupGapV1] = []
    last_at = plan.frame[-1]["occurred_at"] if plan.frame else None
    for a, b in gap_spans(plan, as_of):
        got = counts.get((a, b)) or {}
        sensing = {str(k): int(n) for k, n in sorted((got.get("sensing") or {}).items()) if int(n) > 0}
        if a == last_at:  # the trailing span
            end = got.get("last_sensing")
            if not sensing or end is None:
                continue
            b = end
        seconds = int((b - a).total_seconds())
        if seconds < MIN_GAP_SEC:
            continue
        gaps.append(CatchupGapV1(from_at=a, to_at=b, seconds=seconds, sensing=sensing,
                                 already_read=int(got.get("already_read") or 0)))
    latest = None
    if plan.latest is not None:
        latest = CatchupLatestV1(episode_id=str(plan.latest["event_id"]), at=plan.latest["occurred_at"],
                                 source_kind=plan.latest["source_kind"])
    return TemporalCatchupV1(shown_id=shown_id, since=since, as_of=as_of, episodes=episodes, gaps=gaps,
                             remaining=plan.remaining, latest=latest)


__all__ = [
    "ASKED_FOR_KINDS",
    "EPISODE_KINDS",
    "EXCLUDED_KINDS",
    "SENSING_KINDS",
    "SPLIT_KIND",
    "StretchPlan",
    "build_catchup",
    "gap_spans",
    "is_episode",
    "kinds_for",
    "plan_stretch",
    "sensing_for",
]
