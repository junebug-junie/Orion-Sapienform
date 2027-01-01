"""The chronology reducer: broadcast ticks + events in, arcs out. Pure, no I/O, no LLM.

Contract (Temporal Self spec rev 4, "The reducer contract"):

* ``fold(state, ticks, events, cfg)`` merges both streams into ONE order --
  ``(available_at, stream_rank, ref)`` -- where ``available_at`` is the latest timestamp an
  item carries (a process event is emitted only once complete, so it becomes available at
  its end). Same inputs + same watermarks => byte-identical state. Items sorting at or
  before ``state.last_key`` were already folded and are skipped, so re-folding is a no-op.
* ``advance_clock(state, now, cfg)`` declares that nothing strictly before ``now`` will arrive:
  it expires suspended arcs, suspends a silent attention lane, and closes any day that
  ended. The driver must call it only with its read watermark (rows are read up to it).
* Closed days queue in ``state.pending_closed_days``; ``drain_closed_days`` hands them out.
* Ticks and events for one watermark MUST go through ONE ``fold`` call. The spec's separate
  ``fold_broadcast_ticks``/``fold_events`` were not built: called one after the other, the
  second call would skip everything at or before the first call's last key.

Identity is an exact reference, never a label or an embedding (rule 6): returns are
counted on ``subject_ref`` equality within one lane. Every arc carries the refs that built
it (``evidence_refs``, ``<source_table>:<pk>``), and only refs whose own row names the same
subject are evidence. Subject-less events bind by time (rule 7) or, for reverie attention
rows, by correlation id (rule 8); a process arc that completes later binds the buffered
context that happened inside it.

Lanes and their rules are in ``LANE_RULES`` below; the numbers behind K and R are in the PR
report (docs/superpowers/pr-reports/2026-10-10-temporal-self-chronology-reducer-pr.md).
"""

from __future__ import annotations

import hashlib
import statistics
from bisect import insort
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Sequence

from orion.schemas.temporal_self import (
    CONTEXT_CAP,
    EVIDENCE_CAP,
    PERCEPT_CAP,
    SEGMENTS_CAP,
    ArcAttentionSummaryV1,
    ArcBindingV1,
    ArcSegmentV1,
    ArcSummaryV1,
    ExpectationRefV1,
    TemporalSelfArcV1,
    TemporalSelfContextItemV1,
    TemporalSelfDayV1,
    TemporalSelfEventV1,
    TemporalSelfStateV1,
)
from orion.pursuit.words import PURSUIT_WORDS_NOTES
from orion.temporal_self.broadcast import BroadcastTickView
from orion.temporal_self.day import DEFAULT_TZ, as_utc, day_id_for, day_window
from orion.temporal_self.sources import LABEL_MAX, VISIT_REF_PREFIX, clip, merge_street_labels

INTERRUPTIONS_CAP = 64
DAY_LIST_CAP = 256
CORRELATION_CAP = 256
TICK_REFS_CAP = 64
# The gap bar follows the broadcast's own pace (#3400): the newest intervals the bar is read from
# (31 is about an hour at the live 137 s), and how many are needed before they are used. Two,
# because an attention arc needs arc_min_ticks (3) ticks to open: after a cold start the pace is
# known by the time there is an arc a gap could suspend.
TICK_INTERVALS_CAP = 31
TICK_INTERVALS_MIN = 2

# Lanes whose open arc is exclusive: a new subject suspends the current one (rule 3).
EXCLUSIVE_LANES = ("attention", "interoception", "conversation")
# Process arcs are born closed from one completed event.
PROCESS_KINDS = {
    "curiosity_run": "curiosity",
    # reverie_chain / expectation_verdict: history only; no producer since 2026-11-24 (reveries that ask).
    # Kept so an older day re-reduces to the same arcs. reverie_question is an experience only: no arc.
    "reverie_chain": "reverie",
    "visual_run": "imagery",
    "dream_cycle": "sleep",
    # Orion plays Zelda (section F): one finished Retro session.
    "retro_play": "play",
    # Episodes from the street (PR #2763 item 1): one notable outside event, capped per day.
    "street_event": "street",
}
# embodied_body_event: body car Phase 4 (spec 2026-12-08 section 4.3, parent section 15.1).
# embodied_roam and admitted Orion embodied_action fold into roam arcs; non-Orion / rejected embodied_action
# rows (and all embodied_roam/embodied_action when expanded_arcs_enabled=False) still buffer via _buffer().
CONTEXT_KINDS = {"metacog_observation", "memory_episode", "vision_percept", "attention_row", "embodied_body_event"}
CONSTRAINT_KINDS = {"visual_deferral", "gpu_wait"}
SELF_CHANGE_KINDS = {"action_outcome", "expectation_verdict"}

# Authoritative active-kind dispatch maps matching ``_fold_event`` below (excluding retired reverie_chain /
# expectation_verdict). Cross-checked against ``config/integration/organs.yaml`` ``chronology:`` by Rule 10
# of ``scripts/check_integration_seam.py`` so the registry and reducer cannot drift apart.
ARC_SOURCE_KINDS: dict[str, str] = {
    "arousal_transition": "strain",
    "attention_loop_raised": "concern",
    "attention_loop_verdict": "concern",
    "body_binding": "binding",
    "body_change_review": "review",
    "chat_turn": "conversation",
    "chore": "carry",
    "curiosity_run": "curiosity",
    "dream_cycle": "sleep",
    "embodied_action": "roam",
    "embodied_roam": "roam",
    "faculty_status_changed": "faculty",
    "field_dominance_run": "interoception",
    "intention_close": "carry",
    "letter_chore": "carry",
    "office_session": "company",
    "presence_transition": "company",
    "project_step": "carry",
    "pursuit_moment": "pursuit",
    "retro_look": "play",
    "retro_play": "play",
    "street_event": "street",
    "visual_run": "imagery",
}

# Explicit allowlists for chore / letter_chore verdicts that represent work Orion actually carried.
# Refusals (refused, verify_refused), bare offers (offered, verify_offered), nothing_to_fix, unclear,
# still_broken, blocked, and never_ran stay out of "Carried work" (Orion PR #6015 review, round 1).
CARRY_CHORE_VERDICTS = frozenset({"taken", "review", "done"})
CARRY_LETTER_CHORE_VERDICTS = frozenset({"taken", "review", "done", "verify_taken", "verified_fixed"})
# Dedicated merge gap for consecutive admitted Orion car-drive commands (decoupled from
# ReducerConfig.return_window_sec / TEMPORAL_SELF_RETURN_WINDOW_MIN so attention tuning never
# silently shifts Orion's car outing count; Orion PR #6015 review, round 3).
ROAM_DRIVE_MERGE_GAP_SEC = 1800.0
FOLDED_SOURCE_KINDS: dict[str, str] = {
    **{k: "context" for k in CONTEXT_KINDS},
    "consolidation_window_close": "context",
    **{k: "constraint" for k in CONSTRAINT_KINDS},
    "action_outcome": "expectation",
    "dream_hypothesis": "expectation",
    "expectation_result": "expectation",
}


@dataclass(frozen=True)
class ReducerConfig:
    tz_name: str = DEFAULT_TZ
    # K: consecutive broadcast ticks for a subject to open/resume an attention arc, and
    # consecutive no-winner ticks to suspend one. 3 ticks ~ 110 s at the live ~37 s cadence.
    arc_min_ticks: int = 3
    # R: a suspended arc may resume within this window, else it closes. 30 min, measured.
    return_window_sec: float = 1800.0
    # The gap bar: two broadcast rows further apart than this are a hole in the log, not attention.
    # The bar is tick_gap_median_factor times the median of the newest tick intervals
    # (``tick_gap_sec``), never above return_window_sec and never below max_tick_gap_sec, which also stands in until
    # TICK_INTERVALS_MIN intervals were seen. A fixed 180 s was set when the broadcast ticked at a
    # median 37 s (p99 64 s, 10-10). It ticks at a median 137 s now (p99 213 s, 11-14), so ordinary
    # jitter crossed 180 s 83 times that day and each crossing suspended the active arc (#3400).
    max_tick_gap_sec: float = 180.0
    tick_gap_median_factor: float = 3.0
    # Same bar the dream service uses for "Juniper has been quiet" (DREAM_IDLE_MINUTES=45).
    conversation_idle_sec: float = 2700.0
    # A conversation suspends after 45 min idle, so its return window must be longer than
    # that or it could never return. The spec's default R (180 min) is kept for this lane.
    conversation_return_window_sec: float = 10800.0
    # A pause between two runs of the same target longer than this is a break (a return).
    # It is judged when the next run arrives: S2 writes a run only when it ENDS, so a long
    # run in progress is invisible until then, and an open interoception arc means "the
    # last completed focus", not "focus right now".
    interoception_gap_sec: float = 180.0
    # How long subject-less context waits for a process arc that completes later.
    context_buffer_sec: float = 6 * 3600.0
    # A single interoception segment longer than this is flagged as a possible stuck reading.
    stuck_segment_sec: float = 4 * 3600.0
    # Rule 1's "broadcast winner unchanged all day" warning needs at least this many winners.
    unchanged_winner_min_ticks: int = 100
    # Company (seam S1): vision-window writes a same-state keepalive row every
    # VISION_PRESENCE_KEEPALIVE_SEC (600 s) while someone is present. An open company arc with
    # no row for 2.5x that means the producer died without writing ``unknown`` (kill -9, OOM,
    # host crash): closed source_stale at its last row, so "someone has been here" is never
    # asserted past the evidence. 2.5x tolerates one lost keepalive plus write/read lag.
    company_stale_sec: float = 1500.0
    # Strain (strain loop part 1): regulation writes a keepalive row every STRAIN_KEEPALIVE_SEC
    # (1800 s) while strained. An open strain arc with no row for 2.5x that means the closing row
    # was lost, the producer died, or the kind stopped being read (flag off): closed source_stale
    # at its last row, so "strained since" is never asserted past the evidence.
    strain_stale_sec: float = 4500.0
    # Binding (felt state): the physiology node writes a keepalive row every BINDING_KEEPALIVE_SEC
    # (1800 s) while a constraint binds, and nothing while it reads no_reading. No row for 2.5x
    # that closes the arc source_stale at its last row (an unread constraint, a dead producer, the
    # flag off), so "binding since" is never asserted past the evidence.
    binding_stale_sec: float = 4500.0
    # Street (PR #2763 item 1): at most this many street arcs per local day, first come first kept;
    # the rest are never folded (the chronicle logs them per window). 0 admits none. Live 72 h to
    # 2026-10-23: 25 events passed (7 to 10 a day), so 12 binds only on an unusually busy day.
    street_arcs_per_day: int = 12
    # One visit (follow-up to PR #2876): a doorbell ring and a story this close in time are the same
    # visit and share one street arc. 84 s is the handoff loop's own bound for a walk from the walkway
    # camera to the door: config/vision_topology.yaml approach_door prior_sec [3, 30] plus its late
    # margin 2 x (30 - 3) (orion-sql-writer vision_handoff.py); test_street_arcs.py reads the yaml.
    street_visit_gap_sec: float = 84.0
    # Faculty (self-monitor organ patch 2): the self_monitor node writes a keepalive row every
    # FACULTY_KEEPALIVE_SEC (12 h, orion/self_monitor/host.py) while a notable status holds. An open
    # faculty arc with no row for 2.5x that means the organ stopped (flag off, crash): closed
    # source_stale at its last row, so "broken since" is never asserted past the evidence.
    faculty_stale_sec: float = 2.5 * 12 * 3600.0
    # Pursuit: one that rests (paused or starved) this long with no pick-up closes as return_window_expired, at its last row. 14 days is
    # the pursuit design's own review time. One that waits never goes stale: the wait is Orion's stored choice, however far off, and
    # the store is insert-only in this same database, so there is no producer whose silence could mean anything.
    pursuit_rest_sec: float = 14 * 86400.0
    # Rollback switch (TEMPORAL_SELF_EXPANDED_ARCS_ENABLED): when False, review/roam/carry arcs and
    # expectation_result folding stop immediately and embodied_roam/embodied_action fall back to _buffer().
    expanded_arcs_enabled: bool = True


LANE_RULES = {
    "attention": "broadcast winner source_refs[0]; K ticks open/resume; K no-winner ticks suspend",
    "interoception": "field_dominance_run target_id; run qualifies at tick_count >= min_streak_at_run",
    "conversation": "chat_turn session_id; idle 45 min suspends; resume within R",
    "concern": "chat-scope attention_loop_raised loop_id; closes on attention_loop_verdict; spans days",
    "curiosity": "one completed curiosity run",
    "reverie": "one reverie chain with >= 1 thought",
    "imagery": "one visual reverie chain",
    "sleep": "one completed dream cycle",
    "play": ("one finished Retro session (retro_play_sessions); label = its deterministic summary. A person's "
             "sitting (subject retro_sitting:<id>) opens at its first settled checked_holds look (retro_look), "
             "later looks refresh it (label = newest look; evidence keeps the first and last look only, the "
             "looks between are counted in evidence_overflow), and its human_play retro_play row closes it "
             "(process_ended, label = the row's); a look after that adds to the counts and never reopens it"),
    "street": ("one notable outside visit (street_event: a spot-check-gated motion story, a doorbell ring, "
               "or a handoff with p < 0.05); events the handoff loop linked, or a ring and a story within "
               "street_visit_gap_sec, share one arc; label starts 'Outside (<camera>)'; nothing binds to it "
               "by time; at most street_arcs_per_day a day"),
    "company": ("presence_transition presence_id (room camera); opens on present, recent is the grace "
                "period, same-state keepalives only refresh; closes on absent (process_ended, at the last "
                "sighting), unknown / a producer restart / no row for company_stale_sec (source_stale); "
                "label only when identity was confirmed, or from the visit's final office_session row "
                "(who, probably, and what they did) once the arc is closed; spans days"),
    "strain": ("arousal_transition (the regulation step's own rows); opens on strained, cause rows add to "
               "the label, keepalives (every 30 min) only refresh; closes on idle/engaged (process_ended) or "
               "unknown (source_stale); a strained row with a new episode start, a not-strained row after an "
               "outage, or no row for strain_stale_sec closes it at its last row (source_stale); spans days"),
    "binding": ("body_binding (the physiology node's own rows), one arc per constraint, several open at once; "
                "opens on onset (bound >= 240 s), change/keepalive rows refresh bind state and level; closes on "
                "release (slack >= 240 s, process_ended at the first slack reading); a row from a new episode or "
                "no row for binding_stale_sec closes it at its last row (source_stale); nothing binds to it by "
                "time; spans days"),
    "faculty": ("faculty_status_changed (the self_monitor node's own rows); one arc per faculty per stretch "
                "in a notable held status (broken, unreliable, miscalibrated); keepalives (every 12 h) only "
                "refresh; a change to another notable status closes it and opens the next (process_ended); "
                "a change to reliable/unknown closes it (process_ended); no row for faculty_stale_sec closes "
                "it at its last row (source_stale); nothing binds to it by time; spans days"),
    "pursuit": ("pursuit_moment (this service's own rows), one arc per pursuit, several at once; opens on opened (or on "
                "picked_up / waiting when none is open); paused or starved suspends it, picked_up or waiting resumes it; "
                "finished, let_go or stopped closes it (process_ended); resting pursuit_rest_sec with no pick-up closes it at "
                "its last row (return_window_expired); waiting never goes stale; its moments are points, so it carries no "
                "dwell; label = Orion's words and what is known about them; an ending that lands late still closes it; nothing binds "
                "to it by time; spans days"),
    "review": ("body_change_review (written PR review briefs); one closed arc per pr:<n> per day, merging same-day rounds "
               "safely even when available_at arrives out of order; nothing binds to it by time"),
    "roam": ("embodied_roam (one outing per lease_id per day, merging same-lease restarts into segments[]) and admitted Orion "
             "embodied_action drives (source=orion, status!=rejected, merging same-body commands within ROAM_DRIVE_MERGE_GAP_SEC "
             "into one outing); born closed (process_ended); human/rejected drives stay buffered as context"),
    "carry": ("produced intention_close, produced project_step (merged per project:<project_id> within the day), and carried "
              "chore / letter_chore verdicts (allowlist: taken/review/done, plus verify_taken/verified_fixed for letter_chore; "
              "refusals, offers, not_produced, nothing_to_fix, unclear, and still_broken are skipped); intention_close is born "
              "closed with no 4 h stuck-segment warning; nothing binds to it by time"),
}


# --------------------------------------------------------------------------- helpers


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def arc_id_for(day_id: str, kind: str, subject_ref: str, first_ref: str) -> str:
    raw = f"{day_id}|{kind}|{subject_ref}|{first_ref}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _secs(a: datetime, b: datetime) -> float:
    return (b - a).total_seconds()


def _return_window(kind: str, cfg: "ReducerConfig") -> float:
    return cfg.conversation_return_window_sec if kind == "conversation" else cfg.return_window_sec


def tick_gap_sec(state: TemporalSelfStateV1, cfg: "ReducerConfig") -> float:
    """How far apart two broadcast rows may be before the stretch between them is a gap."""
    recent = state.tick_recent_intervals_sec
    if len(recent) < TICK_INTERVALS_MIN:
        return cfg.max_tick_gap_sec
    # Never above the return window: a pace that keeps slowing must not raise the bar for good,
    # and a silence that long closes a suspended arc anyway.
    return min(cfg.return_window_sec,
               max(cfg.max_tick_gap_sec, cfg.tick_gap_median_factor * statistics.median(recent)))


def _add_capped(items: list[str], value: str, cap: int) -> bool:
    """Append if new and under cap. Returns False when the cap dropped it."""
    if value in items:
        return True
    if len(items) >= cap:
        return False
    items.append(value)
    return True


def _add_evidence(arc: TemporalSelfArcV1, ref: str) -> None:
    if ref in arc.evidence_refs:
        return
    if len(arc.evidence_refs) >= EVIDENCE_CAP:
        arc.evidence_overflow += 1
    else:
        arc.evidence_refs.append(ref)


def _add_context(arc: TemporalSelfArcV1, event_id: str) -> None:
    if event_id in arc.context_event_ids:
        return
    if len(arc.context_event_ids) >= CONTEXT_CAP:
        arc.context_overflow += 1
    else:
        arc.context_event_ids.append(event_id)


# Kinds whose row is written well after it ends: the adapter puts the write time in
# ``payload.available_at``. Street stories (median 49 s, p99 20 min on 10-23), office sessions
# (final VISION_OFFICE_SESSIONS_SETTLE_SEC, 660 s, after the visit ended) and episode memories
# (distilled 0.5 to 97 h after the moment they are about, 11-05 to 11-13; #3400). A memory is
# ordered by when it was written and still binds by ``occurred_at``, the moment it is about.
# A play row of a person's sitting ends at the last button press and is written when the 5-minute
# gap is noticed (orion-hub scripts/retro_sitting.py), or later by its recovery.
# Body car rows (Phase 4) reach Athena through the Pi's outbox: a row can be stored minutes to hours after the
# Pi observed it (a Redis gap, ack backoff up to 1 h), so they are ordered by sql-writer's stored_at.
# A review brief (code-review body-change Patch 3) is ordered by when its SQL mirror row turned written: a retried
# run passes the ledger's first written_at back, so the mirror can land after it.
# A finding is ordered by when its agenda item was first stored: it can wait on the list for as long as Prime is off.
# A version of the standing picture is dated when its run read the events, and stored after its wait for a model seat.
# An integration measure is ordered by when its row was stored: a run that finished while the database was away stores later.
# A told name is ordered by when its turn's own record was stored: only that shows a model read the brief. A name correction that was
# taken back moves to that time, and so does what Juniper said about a "Who is this?" card.
AVAILABLE_AT_KINDS = frozenset({"street_event", "office_session", "memory_episode", "retro_play",
                                "embodied_action", "embodied_body_event", "embodied_roam",
                                "body_change_review", "exploration_finding", "integration_measure", "choice_sitting",
                                "name_told", "name_correction", "who_told", "autopilot_turn",
                                "understanding_version", "someone_moment"})


def event_available_at(e: TemporalSelfEventV1) -> datetime:
    """When the event could first be read: its end (a process event is emitted once complete), or
    later when the adapter says the row was written later (``payload.available_at``, the
    ``AVAILABLE_AT_KINDS`` only). Ordering by the write time is what lets a row written after the
    chronicle's read lag still fold, never arrive late."""
    base = e.ended_at or e.occurred_at
    written = e.payload.get("available_at") if e.source_kind in AVAILABLE_AT_KINDS else None
    if written:
        try:
            t = as_utc(written)
        except (TypeError, ValueError):
            t = None
        if t is not None and t > base:
            return t
    return base


_event_available_at = event_available_at


def _ref(e: TemporalSelfEventV1) -> str:
    return f"{e.source_table}:{e.source_ref}"


# --------------------------------------------------------------------------- arc lifecycle


def _suspend(state: TemporalSelfStateV1, arc: TemporalSelfArcV1, by: str | None, *, gap: bool = False) -> None:
    """``gap`` marks a hole in the broadcast log (``tick_gap_sec``): coming back from it is not a return."""
    if arc.status != "open":
        return
    arc.status = "suspended"
    arc.suspended_by_gap = gap
    if by and not _add_capped(arc.interruptions, by, INTERRUPTIONS_CAP):
        arc.interruptions_overflow += 1
    if state.active.get(arc.kind) == arc.arc_id:
        del state.active[arc.kind]


def _add_segment(arc: TemporalSelfArcV1, began: datetime, ended: datetime) -> None:
    """Append a segment; past the cap, fold the newest into its neighbour (counted)."""
    arc.segments.append(ArcSegmentV1(began_at=began, ended_at=ended))
    if len(arc.segments) > SEGMENTS_CAP:
        last = arc.segments.pop()
        arc.segments[-1].ended_at = max(arc.segments[-1].ended_at, last.ended_at)
        arc.segments_merged += 1


def _close(arc: TemporalSelfArcV1, reason: str, at: datetime) -> None:
    arc.status = "closed"
    arc.closed_reason = reason  # type: ignore[assignment]
    arc.ended_at = max(at, arc.began_at)


def _find_resumable(
    state: TemporalSelfStateV1, kind: str, subject: str, at: datetime, cfg: ReducerConfig
) -> TemporalSelfArcV1 | None:
    best = None
    for arc in state.arcs.values():
        if (
            arc.kind == kind
            and arc.subject_ref == subject
            and arc.status != "closed"
            and arc.day_id == state.day_id
            and _secs(arc.last_seen_at, at) <= _return_window(kind, cfg)
        ):
            if best is None or arc.last_seen_at > best.last_seen_at:
                best = arc
    return best


def _open_or_resume(
    state: TemporalSelfStateV1,
    cfg: ReducerConfig,
    *,
    kind: str,
    subject: str,
    label: str,
    began: datetime,
    now: datetime,
    evidence: Sequence[str],
    exclusive: bool = True,
) -> TemporalSelfArcV1:
    """Start a segment [began, now] for ``subject``: resume within R, else a new arc."""
    current = state.arcs.get(state.active.get(kind, "")) if exclusive else None
    target = _find_resumable(state, kind, subject, began, cfg)
    if target is not None and target is current:
        # Same subject still active after a pause the caller decided was a break.
        _suspend(state, target, by=None)
    if target is not None:
        if current is not None and current is not target:
            _suspend(state, current, by=target.arc_id)
        target.status = "open"
        if target.suspended_by_gap:
            target.source_gap_resumes += 1
        else:
            target.attention_returns += 1
        target.suspended_by_gap = False
        _add_segment(target, began, now)
        target.cumulative_dwell_sec += max(0.0, _secs(began, now))
        target.last_seen_at = now
        if label and not target.subject_label:
            target.subject_label = label
        for ref in evidence:
            _add_evidence(target, ref)
        arc = target
    else:
        assert state.day_id is not None
        arc_id = arc_id_for(state.day_id, kind, subject, evidence[0] if evidence else subject)
        carry = state.carry.pop(f"{kind}|{subject}", None)
        carried = None
        if carry and _secs(datetime.fromisoformat(carry["last_seen"]), began) <= _return_window(kind, cfg):
            carried = carry["arc_id"]
        arc = TemporalSelfArcV1(
            arc_id=arc_id, day_id=state.day_id, kind=kind, subject_ref=subject,  # type: ignore[arg-type]
            subject_label=label, began_at=began, last_seen_at=now, status="open",
            segments=[ArcSegmentV1(began_at=began, ended_at=now)],
            cumulative_dwell_sec=max(0.0, _secs(began, now)),
            carried_from_previous_day=carried is not None, carried_from_arc_id=carried,
        )
        for ref in evidence:
            _add_evidence(arc, ref)
        if current is not None:
            _suspend(state, current, by=arc_id)
        state.arcs[arc_id] = arc
    if exclusive:
        state.active[kind] = arc.arc_id
        # Real attention now happened in this lane: an arc parked by a recorder gap that
        # comes back later was interrupted, so its return counts.
        for other in state.arcs.values():
            if other.kind == kind and other is not arc and other.suspended_by_gap:
                other.suspended_by_gap = False
    _retro_bind(state, arc, began, now)
    return arc


def _extend(arc: TemporalSelfArcV1, now: datetime, ref: str | None, *, accrue: bool) -> None:
    if accrue and arc.segments:
        seg = arc.segments[-1]
        arc.cumulative_dwell_sec += max(0.0, _secs(seg.ended_at, now))
        seg.ended_at = now
    elif arc.segments:
        _add_segment(arc, now, now)
    arc.last_seen_at = now
    if ref:
        _add_evidence(arc, ref)


# --------------------------------------------------------------------------- binding

# Kinds whose OPEN arc covers time up to "now" (the stretch is ongoing between observations).
# Interoception runs and process arcs cover only their recorded segments; concern arcs are
# threads, not stretches of time, so nothing binds to them by time.
_FORWARD_KINDS = {"attention", "conversation"}


def _forward_reach(state: TemporalSelfStateV1, arc: TemporalSelfArcV1, cfg: "ReducerConfig") -> float:
    # How far past its last observation an open arc still covers time. Bounded so that a hole in
    # the log never binds context to an arc nobody observed, however late it is noticed.
    return tick_gap_sec(state, cfg) if arc.kind == "attention" else cfg.conversation_idle_sec


# Arcs that are threads or facts about the room, not stretches of Orion's own process: nothing
# binds to them by time.
# A street arc is a fact about the outside world: room percepts and Orion's own attention rows in
# the same seconds are not about it.
_NO_CONTEXT_KINDS = {"concern", "company", "strain", "street", "binding", "faculty", "pursuit", "review", "carry"}


def _covers(state: TemporalSelfStateV1, arc: TemporalSelfArcV1, at: datetime, cfg: "ReducerConfig") -> bool:
    if arc.kind in _NO_CONTEXT_KINDS or at < arc.began_at:
        return False
    if (
        arc.status == "open" and arc.kind in _FORWARD_KINDS and arc.segments
        and at >= arc.segments[-1].began_at and _secs(arc.last_seen_at, at) <= _forward_reach(state, arc, cfg)
        # An attention arc reaches forward only while its subject won the latest tick. Once
        # another subject (or none) wins, those minutes belong to whoever opens next, so the
        # same context is never credited to two attention arcs.
        and (arc.kind != "attention" or state.tick_prev_ref == arc.subject_ref)
    ):
        return True
    return any(s.began_at <= at <= s.ended_at for s in arc.segments)


def _by_ref(item: TemporalSelfContextItemV1) -> bool:
    # Rule 8: reverie attention rows attach to their chain by correlation id, never by time.
    return item.source_kind == "attention_row" and item.process == "reverie"


def _bindable(state: TemporalSelfStateV1, arc: TemporalSelfArcV1, item: TemporalSelfContextItemV1, cfg: "ReducerConfig") -> bool:
    if _by_ref(item):
        return arc.kind == "reverie" and item.correlation_id in state.arc_correlations.get(arc.arc_id, [])
    return _covers(state, arc, item.at, cfg)


def _bind_item(arc: TemporalSelfArcV1, item: TemporalSelfContextItemV1) -> None:
    if arc.arc_id in item.bound_arc_ids:
        return
    item.bound_arc_ids.append(arc.arc_id)
    kind = item.source_kind
    if kind == "attention_row":
        summary = arc.attention or ArcAttentionSummaryV1()
        lane = item.process or "unknown"
        summary.rows_by_lane[lane] = summary.rows_by_lane.get(lane, 0) + 1
        if item.reason:
            words = summary.reasons_by_lane.setdefault(lane, [])
            if item.reason not in words and len(words) < 16:
                words.append(item.reason)
                words.sort()
        arc.attention = summary
    elif kind == "vision_percept":
        for ent in item.entities:
            if ent not in arc.percept_entities and len(arc.percept_entities) < PERCEPT_CAP:
                arc.percept_entities.append(ent)
        arc.percept_entities.sort()
        _add_context(arc, item.event_id)
    elif item.constraint:
        if not _add_capped(arc.constraint_event_ids, item.event_id, CONTEXT_CAP):
            arc.constraint_overflow += 1
    elif kind in SELF_CHANGE_KINDS:
        if not _add_capped(arc.expectation_event_ids, item.event_id, CONTEXT_CAP):
            arc.expectation_overflow += 1
    else:
        _add_context(arc, item.event_id)


def _bind_new_item(state: TemporalSelfStateV1, item: TemporalSelfContextItemV1, cfg: "ReducerConfig") -> None:
    for arc in state.arcs.values():
        if arc.day_id == state.day_id and _bindable(state, arc, item, cfg):
            _bind_item(arc, item)


def _retro_bind(state: TemporalSelfStateV1, arc: TemporalSelfArcV1, began: datetime, until: datetime) -> None:
    """Bind buffered items inside newly covered time [began, until). Items at ``until``
    itself sort after this arc's own item and bind on arrival."""
    for item in state.context_buffer:
        if _by_ref(item):
            if arc.kind == "reverie" and item.correlation_id in state.arc_correlations.get(arc.arc_id, []):
                _bind_item(arc, item)
        elif arc.kind not in _NO_CONTEXT_KINDS and began <= item.at < until:
            _bind_item(arc, item)


_DAY_CONTEXT_KINDS = {"metacog_observation", "memory_episode", "chat_turn", "embodied_body_event"}


def _flush_buffer(state: TemporalSelfStateV1, before: datetime | None, cfg: "ReducerConfig") -> None:
    """Drop buffered items older than ``before`` (all when None). Context events that no arc
    took land in the day-level context list (rule 7: "or in the day when none is open")."""
    # The buffer is kept in occurred_at order (``_buffer``): if the oldest is still inside the
    # horizon, nothing is due.
    if before is not None and (not state.context_buffer or state.context_buffer[0].at >= before):
        return
    # Everything in the buffer was folded into the current day (``_roll_day`` empties it), so an
    # unbound item joins the current day. An episode memory written today about an earlier,
    # closed day joins today, the day it was remembered (#3584); its row keeps ``occurred_at``,
    # the moment it is about. That closed day is not rewritten. Nothing is dropped here.
    keep: list[TemporalSelfContextItemV1] = []
    for item in state.context_buffer:
        if before is not None and item.at >= before:
            keep.append(item)
            continue
        if item.source_kind in _DAY_CONTEXT_KINDS and not item.bound_arc_ids:
            _add_day_context(state, item.event_id)
    state.context_buffer = keep


def _add_day_context(state: TemporalSelfStateV1, event_id: str) -> None:
    """Canonical (sorted, smallest kept, overflow counted) so the list does not depend on
    how the fold was chunked."""
    if event_id in state.day_context_event_ids:
        return
    state.day_context_event_ids.append(event_id)
    state.day_context_event_ids.sort()
    if len(state.day_context_event_ids) > DAY_LIST_CAP:
        state.day_context_event_ids.pop()
        state.day_context_overflow += 1


# --------------------------------------------------------------------------- per-item folds


def _fold_tick(state: TemporalSelfStateV1, tick: BroadcastTickView, cfg: ReducerConfig) -> None:
    t = tick.generated_at
    log_ref = f"substrate_attention_broadcast_log:{tick.log_id}"
    active = state.arcs.get(state.active.get("attention", ""))
    if state.tick_prev_at is not None:
        interval = _secs(state.tick_prev_at, t)
        # Judged against the pace seen BEFORE this interval, which then joins the window. A real
        # hole joins it too: a median ignores a few, and leaving them out would make every
        # interval a gap for good after a lasting change of pace.
        if interval > tick_gap_sec(state, cfg):
            state.tick_source_gaps_today += 1
            if active is not None:
                _suspend(state, active, by=None, gap=True)
                active = None
            _reset_candidate(state)
            state.tick_prev_ref = None
        state.tick_recent_intervals_sec = [*state.tick_recent_intervals_sec, round(interval, 3)][-TICK_INTERVALS_CAP:]
    state.tick_count_today += 1
    if tick.ref is not None:
        state.tick_winner_count_today += 1
        _add_capped(state.tick_winner_refs_today, tick.ref, TICK_REFS_CAP)

    if active is not None and tick.ref == active.subject_ref:
        _extend(active, t, log_ref, accrue=state.tick_prev_ref == active.subject_ref)
        _reset_candidate(state)
    else:
        is_none = tick.ref is None
        if state.tick_candidate_count and state.tick_candidate_ref == tick.ref and state.tick_candidate_is_none == is_none:
            state.tick_candidate_count += 1
            if not is_none:
                state.tick_candidate_log_ids.append(log_ref)
        else:
            state.tick_candidate_ref = tick.ref
            state.tick_candidate_is_none = is_none
            state.tick_candidate_count = 1
            state.tick_candidate_first_at = t
            state.tick_candidate_log_ids = [] if is_none else [log_ref]
        if state.tick_candidate_count >= cfg.arc_min_ticks:
            if is_none:
                if active is not None:
                    _suspend(state, active, by=None)
            else:
                assert state.tick_candidate_first_at is not None
                _open_or_resume(
                    state, cfg, kind="attention", subject=tick.ref, label=tick.label,  # type: ignore[arg-type]
                    began=state.tick_candidate_first_at, now=t, evidence=list(state.tick_candidate_log_ids),
                )
            _reset_candidate(state)
    state.tick_prev_at = t
    state.tick_prev_ref = tick.ref


def _reset_candidate(state: TemporalSelfStateV1) -> None:
    state.tick_candidate_ref = None
    state.tick_candidate_is_none = False
    state.tick_candidate_count = 0
    state.tick_candidate_first_at = None
    state.tick_candidate_log_ids = []


def _fold_dominance_run(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> None:
    ticks = int(e.payload.get("tick_count") or 0)
    bar = int(e.payload.get("min_streak_at_run") or 1)
    if ticks < bar or e.subject_ref is None:
        return  # a run below the live minimum streak is flicker, not focus
    start, end = e.occurred_at, e.ended_at or e.occurred_at
    active = state.arcs.get(state.active.get("interoception", ""))
    if active is not None and active.subject_ref == e.subject_ref and _secs(active.last_seen_at, start) <= cfg.interoception_gap_sec:
        active.segments.append(ArcSegmentV1(began_at=start, ended_at=end))
        active.cumulative_dwell_sec += max(0.0, _secs(start, end))
        active.last_seen_at = end
        _add_evidence(active, _ref(e))
        _retro_bind(state, active, start, end)
        arc = active
    else:
        arc = _open_or_resume(
            state, cfg, kind="interoception", subject=e.subject_ref, label=e.label,
            began=start, now=end, evidence=[_ref(e)],
        )
    if _secs(start, end) > cfg.stuck_segment_sec:
        _add_capped(arc.warnings, "single run longer than 4 h: may be a stuck reading", 8)


def _fold_chat_turn(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> None:
    if e.subject_ref is None:
        _buffer(state, e, cfg)  # Orion's own row: context by time, never a conversation
        return
    t = e.occurred_at
    active = state.arcs.get(state.active.get("conversation", ""))
    if active is not None and active.subject_ref == e.subject_ref and _secs(active.last_seen_at, t) <= cfg.conversation_idle_sec:
        _extend(active, t, _ref(e), accrue=True)
        arc = active
    else:
        arc = _open_or_resume(
            state, cfg, kind="conversation", subject=e.subject_ref, label="",
            began=t, now=t, evidence=[_ref(e)],
        )
    arc.privacy_class = "juniper_chat"  # subject is Juniper's session
    if e.correlation_id and not _add_capped(state.arc_correlations.setdefault(arc.arc_id, []), e.correlation_id, CORRELATION_CAP):
        state.correlation_overflow += 1


def _concern_arc(state: TemporalSelfStateV1, loop_id: str) -> TemporalSelfArcV1 | None:
    for arc in state.arcs.values():
        if arc.kind == "concern" and arc.subject_ref == loop_id and arc.status != "closed":
            return arc
    return None


def _fold_loop_raised(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> None:
    assert e.subject_ref is not None
    t = e.occurred_at
    arc = _concern_arc(state, e.subject_ref)
    if arc is None:
        assert state.day_id is not None
        arc = TemporalSelfArcV1(
            arc_id=arc_id_for(state.day_id, "concern", e.subject_ref, _ref(e)), day_id=state.day_id,
            kind="concern", subject_ref=e.subject_ref, subject_label=e.label, began_at=t,
            last_seen_at=t, status="open", segments=[ArcSegmentV1(began_at=t, ended_at=t)],
            privacy_class=e.privacy_class,  # the label is cut from the raising turn's text
        )
        state.arcs[arc.arc_id] = arc
        _add_evidence(arc, _ref(e))
        return
    # A raise is a point, so a concern arc carries no dwell; returns count raises that
    # come back after a quiet stretch (the conversation idle bar).
    if _secs(arc.last_seen_at, t) > cfg.conversation_idle_sec:
        arc.attention_returns += 1
    _extend(arc, t, _ref(e), accrue=False)
    if e.label and not arc.subject_label:
        arc.subject_label = e.label


def _fold_loop_verdict(state: TemporalSelfStateV1, e: TemporalSelfEventV1) -> None:
    assert e.subject_ref is not None
    arc = _concern_arc(state, e.subject_ref)
    if arc is None:
        return  # a verdict for a loop never raised in chat (e.g. reverie scope): no arc
    _add_evidence(arc, _ref(e))
    arc.last_seen_at = max(arc.last_seen_at, e.occurred_at)
    _close(arc, "verdict", e.occurred_at)


def _company_arc(state: TemporalSelfStateV1, subject: str) -> TemporalSelfArcV1 | None:
    for arc in state.arcs.values():
        if arc.kind == "company" and arc.subject_ref == subject and arc.status == "open":
            return arc
    return None


def _end_company(state: TemporalSelfStateV1, arc: TemporalSelfArcV1, reason: str, at: datetime) -> None:
    _close(arc, reason, at)
    if state.active.get("company") == arc.arc_id:
        # Closing one camera's stretch must not say nobody is there while the other still sees someone.
        del state.active["company"]
        _point_at_company(state)


def _point_at_company(state: TemporalSelfStateV1) -> None:
    """Two room cameras (the office, the laptop on her desk) can each hold an open arc for one person.
    The stretch that began first speaks, so "since 18:00" does not turn into "since 19:40", or flip
    between the cameras, each time one of them sees her again. Both carried over midnight start together:
    the one already speaking goes on."""
    still = [a for a in state.arcs.values() if a.kind == "company" and a.status == "open"]
    if still:
        speaking = state.active.get("company")
        state.active["company"] = min(still, key=lambda a: (a.began_at, a.arc_id != speaking, a.arc_id)).arc_id


def _fold_presence(state: TemporalSelfStateV1, e: TemporalSelfEventV1) -> None:  # noqa: C901
    """Company: someone at the room camera. The subject is the camera (presence_id), never a
    person; the enrolled label rides along only on rows whose identity was confirmed."""
    assert e.subject_ref is not None and state.day_id is not None
    to_state = e.payload.get("to_state")
    t = e.occurred_at
    ref = _ref(e)
    arc = _company_arc(state, e.subject_ref)
    from_state = e.payload.get("from_state")
    if from_state is not None and from_state == to_state:
        # A keepalive (or a mid-stretch identity confirmation): refreshes an open arc, never
        # opens or splits one. With no open arc (it timed out, or its opening row was lost)
        # there is no stretch whose start is known, so nothing is claimed.
        if arc is None:
            return
        _extend(arc, max(t, arc.last_seen_at), ref, accrue=True)
        if e.payload.get("identity_confirmed") and e.label and not arc.subject_label:
            arc.subject_label = e.label
        return
    if arc is not None and from_state in (None, "absent", "unknown"):
        # The row that should have closed this arc never arrived (a producer restart writes
        # from_state NULL; a lost write leaves absent/unknown as the prior state). Nothing was
        # observed after the arc's last row, so it ends there, never across the gap.
        _end_company(state, arc, "process_ended" if from_state == "absent" else "source_stale", arc.last_seen_at)
        arc = None
    if to_state == "present":
        if arc is None:
            arc = TemporalSelfArcV1(
                arc_id=arc_id_for(state.day_id, "company", e.subject_ref, ref), day_id=state.day_id,
                kind="company", subject_ref=e.subject_ref, began_at=t, last_seen_at=t, status="open",
                segments=[ArcSegmentV1(began_at=t, ended_at=t)],
            )
            _add_evidence(arc, ref)
            state.arcs[arc.arc_id] = arc
        else:
            _extend(arc, t, ref, accrue=True)
        _point_at_company(state)
        if e.payload.get("identity_confirmed") and e.label and not arc.subject_label:
            arc.subject_label = e.label
    elif arc is None:
        return  # recent/absent/unknown with no open stretch: nothing to extend or close
    elif to_state == "recent":
        _extend(arc, t, ref, accrue=True)  # the grace period: not seen since t, arc stays open
    elif to_state == "absent":
        _add_evidence(arc, ref)
        if e.payload.get("from_state") == "recent":
            # Absent is stamped when the grace ran out; the person left at the recent row.
            _end_company(state, arc, "process_ended", arc.last_seen_at)
        else:
            _extend(arc, t, None, accrue=True)
            _end_company(state, arc, "process_ended", t)
    elif to_state == "unknown":
        _extend(arc, t, ref, accrue=True)  # t is the last observation before the camera went dark
        _end_company(state, arc, "source_stale", t)


OFFICE_SESSION_REF = "vision_office_session:"


def _overlap_sec(a0: datetime, a1: datetime, b0: datetime, b1: datetime) -> float:
    return (min(a1, b1) - max(a0, b0)).total_seconds()


def _fold_office_session(state: TemporalSelfStateV1, e: TemporalSelfEventV1) -> None:
    """An office visit's final row labels today's CLOSED company arc of the same camera that overlaps
    it most (a session and its arc are built from the same presence rows, so they cover the same
    stretch). The label says who probably was there and what they did; an identity the presence row
    confirmed keeps its name, the session adds the activities. The ref goes in ``related_refs``
    (the session is not a presence row). No overlapping closed arc (the visit became final after
    midnight, or its arc was never opened): nothing changes."""
    start, end = e.occurred_at, e.ended_at or e.occurred_at
    best: TemporalSelfArcV1 | None = None
    best_key: tuple[float, datetime] | None = None
    for arc in state.arcs.values():
        if arc.kind != "company" or arc.subject_ref != e.subject_ref or arc.status != "closed":
            continue
        ov = _overlap_sec(arc.began_at, arc.ended_at or arc.last_seen_at, start, end)
        if ov < 0 or (ov == 0 and end > start):
            continue  # an arc that only touches the visit is another stretch
        key = (ov, arc.began_at)
        if best_key is None or key > best_key:
            best, best_key = arc, key
    if best is None:
        return
    ref = _ref(e)
    if ref in best.related_refs:
        return
    # The arc's label so far came only from a confirmed presence row (no earlier session labelled it).
    confirmed = bool(best.subject_label) and not any(r.startswith(OFFICE_SESSION_REF) for r in best.related_refs)
    best.related_refs.append(ref)
    activities = str(e.payload.get("activities") or "")
    place = str(e.payload.get("place") or "")
    if confirmed and place:
        # A face match the presence row confirmed beats the camera prior: keep that name (never
        # downgraded to "probably"), add anyone the session did not know, and what happened.
        name = best.subject_label.strip()
        who = name[:1].upper() + name[1:]
        try:
            unknown = int(e.payload.get("unknown_people") or 0)
        except (TypeError, ValueError):
            unknown = 0
        if unknown:
            who += " and " + ("someone I don't know" if unknown == 1 else f"{unknown} people I don't know")
        best.subject_label = clip(f"{who} in {place}: {activities}" if activities else f"{who} in {place}")
    else:
        best.subject_label = e.label


def _strain_arc(state: TemporalSelfStateV1) -> TemporalSelfArcV1 | None:
    for arc in state.arcs.values():
        if arc.kind == "strain" and arc.status == "open":
            return arc
    return None


def _end_strain(state: TemporalSelfStateV1, arc: TemporalSelfArcV1, reason: str, at: datetime) -> None:
    _close(arc, reason, at)
    if state.active.get("strain") == arc.arc_id:
        del state.active["strain"]


def _add_causes(arc: TemporalSelfArcV1, causes: list[str]) -> None:
    """The label is every strain cause seen in the episode, in the order each joined."""
    have = [c for c in arc.subject_label.split("+") if c]
    arc.subject_label = "+".join(have + [c for c in causes if c not in have])


def _fold_strain(state: TemporalSelfStateV1, e: TemporalSelfEventV1) -> None:
    """Strain: one arc per strain episode. Regulation writes a row only on a level change or when a
    cause joins an episode (no keepalive), so an open arc's last row can be hours old: it is still
    strained until a row says otherwise. Every row runs in the same durable-runs step as the
    chronicle, and a dead input reads ``unknown``, which closes the arc."""
    assert state.day_id is not None
    to_level = e.payload.get("to")
    t = e.occurred_at
    ref = _ref(e)
    since = as_utc(e.payload.get("since")) or t
    arc = _strain_arc(state)
    if to_level == "strained":
        if arc is not None and arc.episode_began_at is not None and arc.episode_began_at != since:
            # A new episode start while one was open: the regulation step restarted it (its last
            # reading was too old to carry). The gap was not observed, so the old arc ends at its
            # last row, never across the gap.
            _end_strain(state, arc, "source_stale", arc.last_seen_at)
            arc = None
        if arc is None:
            arc = TemporalSelfArcV1(
                arc_id=arc_id_for(state.day_id, "strain", e.subject_ref or "orion:arousal", ref), day_id=state.day_id,
                kind="strain", subject_ref=e.subject_ref or "orion:arousal", began_at=t, last_seen_at=t,
                status="open", segments=[ArcSegmentV1(began_at=t, ended_at=t)], episode_began_at=min(since, t),
            )
            _add_evidence(arc, ref)
            state.arcs[arc.arc_id] = arc
        else:
            _extend(arc, max(t, arc.last_seen_at), ref, accrue=True)
        _add_causes(arc, list(e.payload.get("causes") or []))
        arc.causes_now = list(e.payload.get("causes") or [])  # every strained row carries them
        state.active["strain"] = arc.arc_id
        return
    if arc is None:
        return  # not strained, nothing open: no arc
    if e.payload.get("gap"):
        # Regulation came back after an outage reading not-strained: when the strain ended in the
        # gap was not observed, so the arc ends at its last row.
        _add_evidence(arc, ref)
        _end_strain(state, arc, "source_stale", arc.last_seen_at)
        return
    _extend(arc, max(t, arc.last_seen_at), ref, accrue=True)
    _end_strain(state, arc, "process_ended" if to_level in ("idle", "engaged") else "source_stale", t)


def binding_active_key(subject_ref: str) -> str:
    """``state.active`` / ``frame.active_by_kind`` key of a constraint's open binding arc:
    ``binding:<constraint>`` (one per constraint, several at once)."""
    return "binding:" + subject_ref.removeprefix("orion:body:")


def _binding_arc(state: TemporalSelfStateV1, subject_ref: str) -> TemporalSelfArcV1 | None:
    for arc in state.arcs.values():
        if arc.kind == "binding" and arc.status == "open" and arc.subject_ref == subject_ref:
            return arc
    return None


def _end_binding(state: TemporalSelfStateV1, arc: TemporalSelfArcV1, reason: str, at: datetime) -> None:
    _close(arc, reason, at)
    key = binding_active_key(arc.subject_ref)
    if state.active.get(key) == arc.arc_id:
        del state.active[key]


def _fold_binding(state: TemporalSelfStateV1, e: TemporalSelfEventV1) -> None:
    """Binding (felt state): one arc per constraint episode. The physiology node writes an onset row
    once the constraint's price has read bound for 240 s, a change row when its bound state changes,
    a keepalive every 30 min while bound, and a release row once it has read slack for 240 s. A
    no_reading writes nothing: the stale timeout closes the arc at its last row."""
    assert state.day_id is not None and e.subject_ref is not None
    p = e.payload
    t = e.occurred_at
    ref = _ref(e)
    began = as_utc(p.get("began_at")) or t
    arc = _binding_arc(state, e.subject_ref)
    if arc is not None and arc.episode_began_at is not None and arc.episode_began_at != min(began, t):
        # A row from another episode while one is open: the producer restarted the episode (its own
        # stale reset, or a lost release). The gap was not observed, so the old arc ends at its
        # last row, never across the gap.
        _end_binding(state, arc, "source_stale", arc.last_seen_at)
        arc = None
    if p.get("row") == "release":
        if arc is None:
            return  # nothing open for this constraint (a lost onset, or already stale-closed)
        if p.get("after_gap"):
            # Slack after an unread stretch: when it stopped binding inside the gap was not seen,
            # so the arc ends at its last bound row.
            _add_evidence(arc, ref)
            _end_binding(state, arc, "source_stale", arc.last_seen_at)
            return
        # Never before the open segment's start (a release just after midnight on a carried arc).
        end = max(arc.last_seen_at, min(as_utc(p.get("slack_since")) or t, t),
                  arc.segments[-1].began_at if arc.segments else arc.began_at)
        _extend(arc, end, ref, accrue=True)
        _end_binding(state, arc, "process_ended", end)
        if arc.binding is not None:
            arc.binding.released = True
        return
    if arc is None:
        arc = TemporalSelfArcV1(
            arc_id=arc_id_for(state.day_id, "binding", e.subject_ref, ref), day_id=state.day_id,
            kind="binding", subject_ref=e.subject_ref, subject_label=str(p.get("constraint") or e.label),
            began_at=t, last_seen_at=t, status="open", segments=[ArcSegmentV1(began_at=t, ended_at=t)],
            episode_began_at=min(began, t),
        )
        _add_evidence(arc, ref)
        state.arcs[arc.arc_id] = arc
    else:
        # After an unread stretch (no_reading, a reading gap) a new segment starts: the gap is
        # never counted as binding time.
        _extend(arc, max(t, arc.last_seen_at), ref, accrue=not p.get("after_gap"))
    arc.binding = ArcBindingV1(
        constraint=str(p.get("constraint") or e.label), bind_state=p["bind_state"], unit=p.get("unit"),
        level=p.get("level"), line=p.get("line"), price=p.get("price"), ceiling=p.get("ceiling"),
        self_spent=bool(p.get("self_spent")), why=str(p.get("why") or ""),
    )
    state.active[binding_active_key(e.subject_ref)] = arc.arc_id


FACULTY_ARC_STATUSES = frozenset({"broken", "unreliable", "miscalibrated"})


def faculty_status_of(arc: TemporalSelfArcV1 | ArcSummaryV1) -> str:
    """A faculty arc's status: the label is ``<faculty> <status>``."""
    return arc.subject_label.rsplit(" ", 1)[-1] if " " in arc.subject_label else ""


def _faculty_arc(state: TemporalSelfStateV1, subject_ref: str) -> TemporalSelfArcV1 | None:
    for arc in state.arcs.values():
        if arc.kind == "faculty" and arc.status == "open" and arc.subject_ref == subject_ref:
            return arc
    return None


def _fold_faculty(state: TemporalSelfStateV1, e: TemporalSelfEventV1) -> None:
    """Faculty: one arc per stretch a faculty spends in a notable held status. The self_monitor node
    writes a row on every held status change and a keepalive every 12 h while a notable status holds,
    so an open arc's last row is at most ~13 h old while the organ runs."""
    assert state.day_id is not None and e.subject_ref is not None
    faculty = str(e.payload.get("faculty") or e.label or "")
    to_status = str(e.payload.get("to") or "")
    t = e.occurred_at
    ref = _ref(e)
    since = as_utc(e.payload.get("since")) or t
    arc = _faculty_arc(state, e.subject_ref)
    if arc is not None and faculty_status_of(arc) != to_status:
        # The status moved on (to another notable status, or back to reliable/unknown): the stretch ends.
        _extend(arc, max(t, arc.last_seen_at), ref, accrue=True)
        _close(arc, "process_ended", max(t, arc.last_seen_at))
        arc = None
    if to_status not in FACULTY_ARC_STATUSES:
        return
    if arc is None:
        arc = TemporalSelfArcV1(
            arc_id=arc_id_for(state.day_id, "faculty", e.subject_ref, ref), day_id=state.day_id, kind="faculty",
            subject_ref=e.subject_ref, subject_label=clip(f"{faculty} {to_status}"), began_at=t,
            last_seen_at=t, status="open", segments=[ArcSegmentV1(began_at=t, ended_at=t)],
            episode_began_at=min(since, t),
        )
        _add_evidence(arc, ref)
        state.arcs[arc.arc_id] = arc
        return
    _extend(arc, max(t, arc.last_seen_at), ref, accrue=True)


PURSUIT_ENDS = frozenset({"finished", "let_go", "stopped"})
PURSUIT_RESTS = frozenset({"paused", "starved"})
PURSUIT_GOES_ON = frozenset({"opened", "picked_up", "waiting"})
PURSUIT_NO_WORDS = "a pursuit, open its trail to read its words"     # a moment stored before 2026-12-28 can hold none


def _pursuit_label(e: TemporalSelfEventV1) -> str:
    """How the first turn was judged never changes, and each later moment carries it: the newest one is right."""
    note = PURSUIT_WORDS_NOTES.get(str(e.payload.get("words_mark")), PURSUIT_WORDS_NOTES["unchecked"])
    note = f" ({note})" if note else ""
    return clip(e.payload.get("words") or PURSUIT_NO_WORDS, LABEL_MAX - len(note)) + note


def _fold_pursuit(state: TemporalSelfStateV1, e: TemporalSelfEventV1) -> None:
    """Pursuit: one arc from the moment Orion took it up until they finished it, let it go, or it was stopped.

    The arc's label is what Orion took up, in their words, and then what is known about those words (sources.PURSUIT_WORDS_NOTES). It is
    read for days with no mark on its reader, so the note is code's and stands last, where no word of the pursuit can cut it off."""
    assert state.day_id is not None
    verdict, ref = str(e.payload.get("verdict") or ""), _ref(e)
    subject = f"pursuit:{e.payload.get('pursuit_id')}"
    arc = next((a for a in state.arcs.values() if a.kind == "pursuit" and a.subject_ref == subject and a.status != "closed"), None)
    t = e.occurred_at if arc is None else max(e.occurred_at, arc.last_seen_at)
    if arc is None:
        if verdict not in PURSUIT_GOES_ON:
            return  # its beginning was never folded, and it is not going on: no arc
        arc = TemporalSelfArcV1(
            arc_id=arc_id_for(state.day_id, "pursuit", subject, ref), day_id=state.day_id, kind="pursuit", subject_ref=subject,
            subject_label=PURSUIT_NO_WORDS, began_at=t, last_seen_at=t, status="open",
            segments=[ArcSegmentV1(began_at=t, ended_at=t)], privacy_class=e.privacy_class,
        )
        state.arcs[arc.arc_id] = arc
        _add_evidence(arc, ref)
    else:
        _extend(arc, t, ref, accrue=False)
    arc.subject_label = _pursuit_label(e)
    if verdict in PURSUIT_ENDS:
        _close(arc, "process_ended", t)
    elif verdict in PURSUIT_RESTS:
        arc.status = "suspended"
    elif verdict in PURSUIT_GOES_ON and arc.status == "suspended":
        arc.status = "open"
        arc.attention_returns += 1


def _close_late_pursuit(state: TemporalSelfStateV1, e: TemporalSelfEventV1) -> None:
    """An ending that lands after its time was read. Late rows are not folded, but nothing else closes the arc of a pursuit that waits,
    and an ending is final in the store. So it closes the arc that is still going, whenever it lands. A re-read finds none and does nothing."""
    if e.source_kind != "pursuit_moment" or e.verdict not in PURSUIT_ENDS:
        return
    subject = f"pursuit:{e.payload.get('pursuit_id')}"
    for arc in state.arcs.values():
        if arc.kind == "pursuit" and arc.subject_ref == subject and arc.status != "closed":
            arc.subject_label = _pursuit_label(e)
            _add_evidence(arc, _ref(e))
            _close(arc, "process_ended", max(e.occurred_at, arc.last_seen_at))


def _fold_process(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> None:
    kind = PROCESS_KINDS[e.source_kind]
    assert state.day_id is not None and e.subject_ref is not None
    start, end = e.occurred_at, e.ended_at or e.occurred_at
    evidence = [_ref(e)]
    if e.source_kind == "reverie_chain":
        evidence += [f"substrate_reverie_thought:{tid}" for tid in e.payload.get("thought_ids") or []]
    arc_id = arc_id_for(state.day_id, kind, e.subject_ref, evidence[0])
    if arc_id in state.arcs:
        return
    if kind == "street":
        visit = _street_visit(state, e, cfg)
        if visit is not None:
            _merge_street(visit, e)  # the same visit: no new arc, no daily slot spent
            return
    if kind == "street" and sum(
            1 for a in state.arcs.values() if a.kind == "street" and a.day_id == state.day_id) >= cfg.street_arcs_per_day:
        return  # over the daily street cap: never folded (the chronicle logs the count per window)
    arc = TemporalSelfArcV1(
        arc_id=arc_id, day_id=state.day_id, kind=kind, subject_ref=e.subject_ref,  # type: ignore[arg-type]
        subject_label=e.label, began_at=start, last_seen_at=end, status="open",
        segments=[ArcSegmentV1(began_at=start, ended_at=end)],
        cumulative_dwell_sec=max(0.0, _secs(start, end)), related_refs=list(e.related_refs),
    )
    for ref in evidence:
        _add_evidence(arc, ref)
    if _secs(start, end) > cfg.stuck_segment_sec:
        arc.warnings.append("process longer than 4 h: its start column may predate a stall or retry")
    state.arcs[arc_id] = arc
    if e.source_kind == "reverie_chain":
        state.arc_correlations[arc_id] = list(e.related_refs)[:CORRELATION_CAP]
    for event_id in state.awaiting_arc.pop(f"{kind}|{e.subject_ref}", []):
        if not _add_capped(arc.expectation_event_ids, event_id, CONTEXT_CAP):
            arc.expectation_overflow += 1
    # Bind what happened inside the process, inclusive of its end, then close it.
    _retro_bind(state, arc, start, end + timedelta(microseconds=1))
    _close(arc, "process_ended", end)


# --------------------------------------------------------------------------- a person's sitting

LOOK_TABLE = "retro_watch_look"


def _sitting_arc(state: TemporalSelfStateV1, subject_ref: str) -> TemporalSelfArcV1 | None:
    """Today's play arc of one sitting: the open one, else the one its sitting row closed."""
    found = None
    for arc in state.arcs.values():
        if arc.kind == "play" and arc.subject_ref == subject_ref and arc.day_id == state.day_id:
            if arc.status == "open":
                return arc
            if arc.closed_reason == "process_ended":
                found = arc
    return found


def _add_look(arc: TemporalSelfArcV1, ref: str) -> None:
    """Keep the first and the newest look only, so a 4-hour sitting with 200 looks stays one small
    arc (spec rev 4 section 8). A look replaced here is counted in ``evidence_overflow``: the number
    of looks is the look refs kept plus that count."""
    if ref in arc.evidence_refs:
        return
    looks = [i for i, r in enumerate(arc.evidence_refs) if r.startswith(LOOK_TABLE + ":")]
    if len(looks) < 2:
        _add_evidence(arc, ref)
        return
    arc.evidence_refs[looks[-1]] = ref
    arc.evidence_overflow += 1


def _fold_look(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> None:
    """A settled checked_holds look (sources.retro_look): opens the sitting's play arc, or refreshes
    the open one. Its label is the newest look ("Saw on the game screen: ..."), so a reader of the arc
    still says it is a look. A look settled after the sitting row closed the arc only adds to its
    counts: a finished sitting is never reopened."""
    assert state.day_id is not None and e.subject_ref is not None
    t, ref = e.occurred_at, _ref(e)
    arc = _sitting_arc(state, e.subject_ref)
    if arc is None:
        carry = state.carry.pop(f"play|{e.subject_ref}", None)
        arc = TemporalSelfArcV1(
            arc_id=arc_id_for(state.day_id, "play", e.subject_ref, ref), day_id=state.day_id, kind="play",
            subject_ref=e.subject_ref, subject_label=e.label, began_at=t, last_seen_at=t, status="open",
            segments=[ArcSegmentV1(began_at=t, ended_at=t)],
            carried_from_previous_day=carry is not None, carried_from_arc_id=carry["arc_id"] if carry else None,
        )
        _add_look(arc, ref)
        state.arcs[arc.arc_id] = arc
        _retro_bind(state, arc, t, t + timedelta(microseconds=1))
        return
    _add_look(arc, ref)
    if arc.status != "open":
        return
    if t > arc.last_seen_at:
        began = arc.last_seen_at
        _extend(arc, t, None, accrue=True)
        _retro_bind(state, arc, began, t + timedelta(microseconds=1))
    arc.subject_label = e.label


def _close_sitting(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> bool:
    """A person's sitting row (retro_play, kind human_play) closes the play arc its looks opened,
    taking the row's label (who played, how long, how many notes) and the sitting's whole interval.
    False when no look opened one today: the row is then one born-closed process arc, as before."""
    if e.source_kind != "retro_play" or e.payload.get("kind") != "human_play" or e.subject_ref is None:
        return False
    arc = _sitting_arc(state, e.subject_ref)
    if arc is None:
        return False
    ref = _ref(e)
    if arc.status != "open":
        return True  # already closed by this row (a refold) or by an earlier row of the same sitting
    start = min(e.occurred_at, arc.began_at)
    end = max(e.ended_at or e.occurred_at, arc.last_seen_at)
    arc.began_at = start
    arc.segments = [ArcSegmentV1(began_at=start, ended_at=end)]
    arc.cumulative_dwell_sec = max(0.0, _secs(start, end))
    arc.last_seen_at = end
    arc.subject_label = e.label
    arc.related_refs = list(e.related_refs)
    if ref not in arc.evidence_refs:
        # The sitting row goes first in the evidence, before the first and last look.
        if len(arc.evidence_refs) >= EVIDENCE_CAP:
            arc.evidence_refs.pop()
            arc.evidence_overflow += 1
        arc.evidence_refs.insert(0, ref)
    if _secs(start, end) > cfg.stuck_segment_sec:
        arc.warnings.append("process longer than 4 h: its start column may predate a stall or retry")
    for event_id in state.awaiting_arc.pop(f"play|{e.subject_ref}", []):
        if not _add_capped(arc.expectation_event_ids, event_id, CONTEXT_CAP):
            arc.expectation_overflow += 1
    _retro_bind(state, arc, start, end + timedelta(microseconds=1))
    _close(arc, "process_ended", end)
    return True


def _visit_refs(refs: Iterable[str]) -> set[str]:
    return {r for r in refs if r.startswith(VISIT_REF_PREFIX)}


def _street_visit(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> TemporalSelfArcV1 | None:
    """Today's street arc ``e`` belongs to as the same visit (sources.py, "one visit"), else None.

    Linked: ``e`` and the arc share a ``street:`` ref (one names the other's subject, or both name the
    same story), at any distance in the day. Timed: a ring at most ``street_visit_gap_sec`` from one of
    the arc's stories, or a story that close to one of the arc's rings, measured part to part (a street
    arc's ``segments[i]`` is the interval of ``evidence_refs[i]``), so a busy street never chains
    story after story onto one ring. A story never joins by time an arc that already holds a story
    (two unlinked stories never merge, even through a ring). A link beats time; then the nearest,
    then the arc id, so the pick never depends on dict order. An event linked to two visit arcs
    joins the first by that order; the two arcs stay separate."""
    own = _visit_refs(e.related_refs) | {e.subject_ref or ""}
    other = {"doorbell_ring": "vision_motion_story:", "motion_story": "vision_events:"}.get(
        str(e.payload.get("origin") or ""))
    start, end = e.occurred_at, e.ended_at or e.occurred_at
    best: tuple[int, float, str] | None = None
    pick = None
    for arc in state.arcs.values():
        if arc.kind != "street" or arc.day_id != state.day_id or _ref(e) in arc.evidence_refs:
            continue
        if own & (_visit_refs(arc.related_refs) | {arc.subject_ref}):
            key = (0, 0.0, arc.arc_id)
        elif other is not None:
            if e.payload.get("origin") == "motion_story" and any(
                    r.startswith("vision_motion_story:") for r in arc.evidence_refs):
                # The arc already holds a story this one is not linked to: two stories never
                # merge on time alone, not even through a ring between them (review finding).
                continue
            gaps = [max(0.0, _secs(s.ended_at or s.began_at, start), _secs(end, s.began_at))
                    for ref, s in zip(arc.evidence_refs, arc.segments) if ref.startswith(other)]
            if not gaps or min(gaps) > cfg.street_visit_gap_sec:
                continue
            key = (1, min(gaps), arc.arc_id)
        else:
            continue
        if best is None or key < best:
            best, pick = key, arc
    return pick


def _merge_street(arc: TemporalSelfArcV1, e: TemporalSelfEventV1) -> None:
    """Fold ``e`` into its visit's arc: its evidence and its interval as a pair (``segments[i]`` is
    ``evidence_refs[i]``'s interval, in fold order), its refs, and its words. Dwell is the union of
    the parts. The arc stays closed (process_ended)."""
    start, end = e.occurred_at, e.ended_at or e.occurred_at
    if len(arc.evidence_refs) >= min(EVIDENCE_CAP, SEGMENTS_CAP):
        arc.evidence_overflow += 1  # never reached live (a visit is a handful of rows); keeps the pairs aligned
        return
    arc.subject_label = (merge_street_labels(e.label, arc.subject_label) if start < arc.began_at
                         else merge_street_labels(arc.subject_label, e.label))
    arc.evidence_refs.append(_ref(e))
    arc.segments.append(ArcSegmentV1(began_at=start, ended_at=end))
    union, cur = 0.0, None
    for s0, s1 in sorted((s.began_at, s.ended_at or s.began_at) for s in arc.segments):
        if cur is not None and s0 <= cur[1]:
            cur[1] = max(cur[1], s1)
            continue
        if cur is not None:
            union += _secs(cur[0], cur[1])
        cur = [s0, s1]
    arc.cumulative_dwell_sec = union + (_secs(cur[0], cur[1]) if cur else 0.0)
    arc.began_at = min(arc.began_at, start)
    arc.last_seen_at = max(arc.last_seen_at, end)
    arc.ended_at = max(arc.ended_at or end, end)
    for r in [e.subject_ref or "", *e.related_refs]:
        if r and r not in arc.related_refs and len(arc.related_refs) < CORRELATION_CAP:
            arc.related_refs.append(r)


def _attach_by_ref(state: TemporalSelfStateV1, kind: str, e: TemporalSelfEventV1) -> None:
    """Attach ``e`` to the ``kind`` arc whose subject is one of its related refs; if that arc
    does not exist yet, park the link until it does (``_fold_process`` claims it)."""
    found = False
    for arc in state.arcs.values():
        if arc.kind == kind and arc.subject_ref in e.related_refs:
            if not _add_capped(arc.expectation_event_ids, e.event_id, CONTEXT_CAP):
                arc.expectation_overflow += 1
            found = True
    if not found:
        for ref in e.related_refs:
            _add_capped(state.awaiting_arc.setdefault(f"{kind}|{ref}", []), e.event_id, CONTEXT_CAP)


def _merge_event_into_arc(arc: TemporalSelfArcV1, e: TemporalSelfEventV1) -> TemporalSelfArcV1:
    """Merge one event's span, evidence, label, and related_refs into an existing closed same-day arc."""
    start, end = e.occurred_at, e.ended_at or e.occurred_at
    ref = _ref(e)
    if ref in arc.evidence_refs:
        return arc
    prev_end = arc.ended_at or arc.last_seen_at
    arc.began_at = min(arc.began_at, start)
    arc.ended_at = max(prev_end, end)
    arc.last_seen_at = max(arc.last_seen_at, end)
    if end > prev_end:
        arc.subject_label = e.label
    if len(arc.segments) < SEGMENTS_CAP:
        arc.segments.append(ArcSegmentV1(began_at=start, ended_at=end))
    else:
        arc.segments_merged += 1
    union, cur = 0.0, None
    for s0, s1 in sorted((s.began_at, s.ended_at or s.began_at) for s in arc.segments):
        if cur is not None and s0 <= cur[1]:
            cur[1] = max(cur[1], s1)
            continue
        if cur is not None:
            union += _secs(cur[0], cur[1])
        cur = [s0, s1]
    arc.cumulative_dwell_sec = union + (_secs(cur[0], cur[1]) if cur else 0.0)
    arc.attention_returns += 1
    _add_evidence(arc, ref)
    for r in e.related_refs:
        if r and r not in arc.related_refs and len(arc.related_refs) < CORRELATION_CAP:
            arc.related_refs.append(r)
    return arc


def _merge_day_closed_arc(
    state: TemporalSelfStateV1,
    e: TemporalSelfEventV1,
    *,
    kind: str,
    subject: str,
) -> TemporalSelfArcV1:
    """Create or merge into one closed per-subject arc for the current local day (used by ``review``,
    per-lease ``roam``, and carried ``chore`` / ``letter_chore`` under ``carry``). Safe under out-of-order ``available_at`` arrivals."""
    assert state.day_id is not None
    start, end = e.occurred_at, e.ended_at or e.occurred_at
    ref = _ref(e)
    arc = next(
        (a for a in state.arcs.values() if a.day_id == state.day_id and a.kind == kind and a.subject_ref == subject),
        None,
    )
    if arc is None:
        arc = TemporalSelfArcV1(
            arc_id=arc_id_for(state.day_id, kind, subject, ref),
            day_id=state.day_id,
            kind=kind,  # type: ignore[arg-type]
            subject_ref=subject,
            subject_label=e.label,
            began_at=start,
            ended_at=end,
            last_seen_at=end,
            status="closed",
            closed_reason="process_ended",
            segments=[ArcSegmentV1(began_at=start, ended_at=end)],
            cumulative_dwell_sec=max(0.0, _secs(start, end)),
            related_refs=list(e.related_refs)[:CORRELATION_CAP],
            privacy_class=e.privacy_class,
        )
        _add_evidence(arc, ref)
        state.arcs[arc.arc_id] = arc
        return arc
    return _merge_event_into_arc(arc, e)


def _fold_review(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> None:
    if not cfg.expanded_arcs_enabled:
        return
    pr_num = e.payload.get("pr_number")
    subject = (
        e.subject_ref
        if e.subject_ref and e.subject_ref.startswith("pr:")
        else ("pr:" + str(pr_num) if pr_num is not None else e.event_id)
    )
    _merge_day_closed_arc(state, e, kind="review", subject=subject)


def _fold_roam(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> None:
    if not cfg.expanded_arcs_enabled:
        _buffer(state, e, cfg)
        return
    if e.source_kind == "embodied_action":
        if e.payload.get("source") != "orion" or e.payload.get("status") == "rejected":
            _buffer(state, e, cfg)
            return
    assert state.day_id is not None
    start, end = e.occurred_at, e.ended_at or e.occurred_at
    if e.source_kind == "embodied_roam":
        # One outing per lease_id per day: multiple stuck/RC-takeover restarts under one lease
        # fold into one roam arc's segments[] instead of inflating the outing count.
        lease_id = str(e.payload.get("lease_id") or "").strip()
        if lease_id:
            subject = "roam:" + lease_id
        elif e.subject_ref and e.subject_ref.startswith("roam:"):
            subject = e.subject_ref
        else:
            subject = "roam:" + str(e.payload.get("roam_id") or e.source_ref)
        arc = _merge_day_closed_arc(state, e, kind="roam", subject=subject)
        _retro_bind(state, arc, start, end + timedelta(microseconds=1))
        return
    # Admitted Orion embodied_action commands: merge same-body commands within ROAM_DRIVE_MERGE_GAP_SEC
    # (30 min, decoupled from attention return_window_sec) into one car-drive outing.
    body_ref = "body:" + str(e.payload.get("body_id") or "orion-body")
    window = timedelta(seconds=ROAM_DRIVE_MERGE_GAP_SEC)
    existing = max(
        (
            a for a in state.arcs.values()
            if a.day_id == state.day_id
            and a.kind == "roam"
            and a.subject_ref.startswith("body_drive:")
            and (body_ref in a.related_refs or not any(r.startswith("body:") for r in a.related_refs))
            and a.began_at - window <= end
            and start <= (a.ended_at or a.last_seen_at) + window
        ),
        key=lambda a: (a.ended_at or a.last_seen_at, a.arc_id),
        default=None,
    )
    if existing is not None:
        _merge_event_into_arc(existing, e)
        _retro_bind(state, existing, start, end + timedelta(microseconds=1))
        return
    ref = _ref(e)
    subject = (
        e.subject_ref
        if e.subject_ref and e.subject_ref.startswith("body_drive:")
        else ("body_drive:" + str(e.source_ref))
    )
    arc_id = arc_id_for(state.day_id, "roam", subject, ref)
    if arc_id in state.arcs:
        return
    arc = TemporalSelfArcV1(
        arc_id=arc_id, day_id=state.day_id, kind="roam", subject_ref=subject,
        subject_label=e.label, began_at=start, last_seen_at=end, status="open",
        segments=[ArcSegmentV1(began_at=start, ended_at=end)],
        cumulative_dwell_sec=max(0.0, _secs(start, end)), related_refs=list(e.related_refs)[:CORRELATION_CAP],
    )
    _add_evidence(arc, ref)
    state.arcs[arc_id] = arc
    _retro_bind(state, arc, start, end + timedelta(microseconds=1))
    _close(arc, "process_ended", end)


def _fold_carry(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> None:
    if not cfg.expanded_arcs_enabled:
        return
    assert state.day_id is not None
    if e.source_kind == "chore":
        if e.verdict not in CARRY_CHORE_VERDICTS:
            return
        issue = e.payload.get("issue")
        subject = (
            e.subject_ref
            if e.subject_ref and e.subject_ref.startswith("chore:")
            else ("chore:" + str(int(issue)) if issue is not None else e.event_id)
        )
        _merge_day_closed_arc(state, e, kind="carry", subject=subject)
        return
    if e.source_kind == "letter_chore":
        if e.verdict not in CARRY_LETTER_CHORE_VERDICTS:
            return
        day = e.payload.get("day")
        subject = (
            e.subject_ref
            if e.subject_ref and e.subject_ref.startswith("letter_chore:")
            else ("letter_chore:" + str(day) if day else e.event_id)
        )
        _merge_day_closed_arc(state, e, kind="carry", subject=subject)
        return
    if e.verdict != "produced":
        return  # failed / not_produced intention or project steps stay out of "Carried work"
    if e.source_kind == "project_step":
        proj = str(e.payload.get("project_id") or "").strip()
        subject = (
            "project:" + proj
            if proj
            else (
                e.subject_ref
                if e.subject_ref and e.subject_ref.startswith(("project:", "project_step:"))
                else ("project_step:" + str(e.source_ref))
            )
        )
        _merge_day_closed_arc(state, e, kind="carry", subject=subject)
        return
    start, end = e.occurred_at, e.ended_at or e.occurred_at
    ref = _ref(e)
    concern = e.payload.get("concern_id")
    subject = (
        e.subject_ref
        if e.subject_ref and e.subject_ref.startswith("intention:")
        else ("intention:" + str(concern) if concern else e.event_id)
    )
    arc_id = arc_id_for(state.day_id, "carry", subject, ref)
    if arc_id in state.arcs:
        return
    # No 4 h stuck_segment_sec warning: an expired take-act legitimately spans 72 h.
    arc = TemporalSelfArcV1(
        arc_id=arc_id, day_id=state.day_id, kind="carry", subject_ref=subject,
        subject_label=e.label, began_at=start, ended_at=end, last_seen_at=end,
        status="closed", closed_reason="process_ended",
        segments=[ArcSegmentV1(began_at=start, ended_at=end)],
        cumulative_dwell_sec=max(0.0, _secs(start, end)), related_refs=list(e.related_refs)[:CORRELATION_CAP],
        privacy_class=e.privacy_class,
    )
    _add_evidence(arc, ref)
    state.arcs[arc_id] = arc


def _fold_expectation(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> None:
    if e.source_kind == "dream_hypothesis":
        expires = e.payload.get("expires_at")
        state.expectations[e.event_id] = ExpectationRefV1(
            event_id=e.event_id, source_kind=e.source_kind, committed_at=e.occurred_at,
            expires_at=datetime.fromisoformat(expires) if expires else None,
        )
        _attach_by_ref(state, "sleep", e)
        return
    if e.source_kind == "expectation_result":
        if not cfg.expanded_arcs_enabled or e.payload.get("act_id") is not None:
            return  # act-linked expectations are already counted via action_outcome
        opened = as_utc(e.payload.get("opened_at"))
        state.expectations[e.event_id] = ExpectationRefV1(
            event_id=e.event_id, source_kind=e.source_kind,
            committed_at=opened or e.occurred_at,
            resolved_at=e.occurred_at, verdict=e.verdict,
        )
        # Never added to self_change_event_ids: temporal_core.py renders expectations_resolved_today cleanly by
        # source_kind/verdict, while self_change_event_ids is graded by _upheld() for acts only.
        return
    if e.source_kind == "expectation_verdict":
        committed = e.payload.get("committed_at")
        state.expectations[e.event_id] = ExpectationRefV1(
            event_id=e.event_id, source_kind=e.source_kind,
            committed_at=datetime.fromisoformat(committed) if committed else e.occurred_at,
            resolved_at=e.occurred_at, verdict=e.verdict,
        )
        # Late evidence attaches by reference and never reopens a closed arc.
        _attach_by_ref(state, "reverie", e)
    elif e.source_kind == "action_outcome":
        state.expectations[e.event_id] = ExpectationRefV1(
            event_id=e.event_id, source_kind=e.source_kind, committed_at=e.occurred_at,
            resolved_at=e.occurred_at, verdict=e.verdict,
        )
    # "unscored" is the reverie scorer's own word for "no verdict reached": it stays in the
    # resolved expectations, but it is not a change in Orion (251 of 256 on 10-09 were it).
    if e.verdict == "unscored":
        return
    if not _add_capped(state.self_change_event_ids, e.event_id, DAY_LIST_CAP):
        state.self_change_overflow += 1


def _fold_consolidation_close(state: TemporalSelfStateV1, e: TemporalSelfEventV1) -> None:
    refs = set(e.related_refs)
    bound = False
    for arc in state.arcs.values():
        if arc.kind == "conversation" and refs.intersection(state.arc_correlations.get(arc.arc_id, [])):
            _add_context(arc, e.event_id)
            bound = True
    if not bound:
        _add_day_context(state, e.event_id)


def _buffer(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> None:
    item = TemporalSelfContextItemV1(
        event_id=e.event_id, at=e.occurred_at, source_kind=e.source_kind,
        correlation_id=e.correlation_id, process=e.payload.get("process"),
        reason=e.payload.get("reason") if e.source_kind == "attention_row" else None,
        entities=list(e.payload.get("entities") or []), constraint=e.source_kind in CONSTRAINT_KINDS,
    )
    _bind_new_item(state, item, cfg)
    # Kept in ``at`` order (``_flush_buffer`` reads the oldest first). An episode memory is folded
    # when it lands, hours after the moment it is about, so it does not always go last.
    insort(state.context_buffer, item, key=lambda i: i.at)


def _fold_event(state: TemporalSelfStateV1, e: TemporalSelfEventV1, cfg: ReducerConfig) -> None:
    k = e.source_kind
    if k == "chat_turn":
        _fold_chat_turn(state, e, cfg)
    elif k == "field_dominance_run":
        _fold_dominance_run(state, e, cfg)
    elif k == "attention_loop_raised":
        _fold_loop_raised(state, e, cfg)
    elif k == "attention_loop_verdict":
        _fold_loop_verdict(state, e)
    elif k == "retro_look":
        _fold_look(state, e, cfg)
    elif k in PROCESS_KINDS:
        if not _close_sitting(state, e, cfg):
            _fold_process(state, e, cfg)
    elif k == "consolidation_window_close":
        _fold_consolidation_close(state, e)
    elif k == "presence_transition":
        _fold_presence(state, e)
    elif k == "arousal_transition":
        _fold_strain(state, e)
    elif k == "body_binding":
        _fold_binding(state, e)
    elif k == "faculty_status_changed":
        _fold_faculty(state, e)
    elif k == "pursuit_moment":
        _fold_pursuit(state, e)
    elif k == "body_change_review":
        _fold_review(state, e, cfg)
    elif k in ("embodied_roam", "embodied_action"):
        _fold_roam(state, e, cfg)
    elif k in ("intention_close", "project_step", "chore", "letter_chore"):
        _fold_carry(state, e, cfg)
    elif k == "office_session":
        _fold_office_session(state, e)
    elif k in ("dream_hypothesis", "expectation_verdict", "action_outcome", "expectation_result"):
        _fold_expectation(state, e, cfg)
        if k == "action_outcome":
            _buffer(state, e, cfg)
    elif k in CONSTRAINT_KINDS:
        if not _add_capped(state.constraint_event_ids, e.event_id, DAY_LIST_CAP):
            state.constraint_overflow += 1
        _buffer(state, e, cfg)
    elif k in CONTEXT_KINDS:
        _buffer(state, e, cfg)


# --------------------------------------------------------------------------- clock and days


def _expire(state: TemporalSelfStateV1, at: datetime, cfg: ReducerConfig) -> None:
    """Time-driven transitions, applied identically by ``fold`` (at each item), by
    ``advance_clock`` and at midnight, so where a chunk boundary falls never matters."""
    active = state.arcs.get(state.active.get("attention", ""))
    if active is not None and state.tick_prev_at is not None and _secs(state.tick_prev_at, at) > tick_gap_sec(state, cfg):
        _suspend(state, active, by=None, gap=True)  # the broadcast log went silent
    for arc in state.arcs.values():
        if arc.status == "closed":
            continue
        if arc.kind == "conversation" and arc.status == "open" and _secs(arc.last_seen_at, at) > cfg.conversation_idle_sec:
            _suspend(state, arc, by=None)
        if arc.kind in EXCLUSIVE_LANES and arc.status == "suspended" and _secs(arc.last_seen_at, at) > _return_window(arc.kind, cfg):
            _close(arc, "return_window_expired", arc.last_seen_at)
        if arc.kind == "company" and arc.status == "open" and _secs(arc.last_seen_at, at) > cfg.company_stale_sec:
            _end_company(state, arc, "source_stale", arc.last_seen_at)  # no keepalive: producer gone
        if arc.kind == "strain" and arc.status == "open" and _secs(arc.last_seen_at, at) > cfg.strain_stale_sec:
            _end_strain(state, arc, "source_stale", arc.last_seen_at)  # no keepalive: no evidence past it
        if arc.kind == "binding" and arc.status == "open" and _secs(arc.last_seen_at, at) > cfg.binding_stale_sec:
            _end_binding(state, arc, "source_stale", arc.last_seen_at)  # unread or producer gone
        if arc.kind == "faculty" and arc.status == "open" and _secs(arc.last_seen_at, at) > cfg.faculty_stale_sec:
            _close(arc, "source_stale", arc.last_seen_at)  # the organ stopped writing keepalives
        if arc.kind == "pursuit" and arc.status == "suspended" and _secs(arc.last_seen_at, at) > cfg.pursuit_rest_sec:
            _close(arc, "return_window_expired", arc.last_seen_at)  # rested and was never picked up


def _roll_day(state: TemporalSelfStateV1, cfg: ReducerConfig) -> None:
    from orion.temporal_self.frame import build_frame  # local: frame imports this module

    assert state.day_id is not None
    old_day = state.day_id
    _, day_end = day_window(old_day, cfg.tz_name)
    carried: list[str] = []
    continuations: list[TemporalSelfArcV1] = []
    next_day = day_id_for(day_end, cfg.tz_name)
    _flush_buffer(state, before=None, cfg=cfg)
    # The final frame is the day as of the instant before midnight: what was active then.
    frame = build_frame(state, day_end, cfg)
    for arc in list(state.arcs.values()):
        if arc.day_id != old_day or arc.status == "closed":
            continue
        last_row_at, resting = arc.last_seen_at, arc.status
        if arc.kind in ("company", "strain", "binding", "faculty") and arc.status == "open":
            # Still open at midnight (the stale timeout already ran at day_end): going on.
            _extend(arc, max(day_end, arc.last_seen_at), None, accrue=True)
        _close(arc, "day_boundary", arc.last_seen_at)
        carried.append(arc.arc_id)
        if arc.kind == "company":
            continuations.append(TemporalSelfArcV1(
                arc_id=arc_id_for(next_day, "company", arc.subject_ref, arc.arc_id), day_id=next_day,
                kind="company", subject_ref=arc.subject_ref, subject_label=arc.subject_label,
                # last_seen keeps the real last row, so the stale timeout keeps counting from it.
                began_at=day_end, last_seen_at=last_row_at, status="open",
                segments=[ArcSegmentV1(began_at=day_end, ended_at=day_end)],
                carried_from_previous_day=True, carried_from_arc_id=arc.arc_id,
            ))
        elif arc.kind == "strain":
            continuations.append(TemporalSelfArcV1(
                arc_id=arc_id_for(next_day, "strain", arc.subject_ref, arc.arc_id), day_id=next_day,
                kind="strain", subject_ref=arc.subject_ref, subject_label=arc.subject_label,
                # last_seen keeps the real last row, so the stale timeout keeps counting from it.
                began_at=day_end, last_seen_at=last_row_at, status="open",
                segments=[ArcSegmentV1(began_at=day_end, ended_at=day_end)],
                carried_from_previous_day=True, carried_from_arc_id=arc.arc_id,
                episode_began_at=arc.episode_began_at,
                causes_now=None if arc.causes_now is None else list(arc.causes_now),
            ))
        elif arc.kind == "binding":
            continuations.append(TemporalSelfArcV1(
                arc_id=arc_id_for(next_day, "binding", arc.subject_ref, arc.arc_id), day_id=next_day,
                kind="binding", subject_ref=arc.subject_ref, subject_label=arc.subject_label,
                # last_seen keeps the real last row, so the stale timeout keeps counting from it.
                began_at=day_end, last_seen_at=last_row_at, status="open",
                segments=[ArcSegmentV1(began_at=day_end, ended_at=day_end)],
                carried_from_previous_day=True, carried_from_arc_id=arc.arc_id,
                episode_began_at=arc.episode_began_at,
                binding=None if arc.binding is None else arc.binding.model_copy(),
            ))
        elif arc.kind == "faculty":
            continuations.append(TemporalSelfArcV1(
                arc_id=arc_id_for(next_day, "faculty", arc.subject_ref, arc.arc_id), day_id=next_day,
                kind="faculty", subject_ref=arc.subject_ref, subject_label=arc.subject_label,
                # last_seen keeps the real last row, so the stale timeout keeps counting from it.
                began_at=day_end, last_seen_at=last_row_at, status="open",
                segments=[ArcSegmentV1(began_at=day_end, ended_at=day_end)],
                carried_from_previous_day=True, carried_from_arc_id=arc.arc_id,
                episode_began_at=arc.episode_began_at,
            ))
        elif arc.kind == "concern":
            cont = TemporalSelfArcV1(
                arc_id=arc_id_for(next_day, "concern", arc.subject_ref, arc.arc_id), day_id=next_day,
                kind="concern", subject_ref=arc.subject_ref, subject_label=arc.subject_label,
                # last_seen keeps the real last raise, so a return is measured from it.
                began_at=day_end, last_seen_at=arc.last_seen_at, status="open",
                segments=[ArcSegmentV1(began_at=day_end, ended_at=day_end)],
                carried_from_previous_day=True, carried_from_arc_id=arc.arc_id,
                privacy_class=arc.privacy_class,
            )
            continuations.append(cont)
        elif arc.kind == "pursuit":
            continuations.append(TemporalSelfArcV1(
                arc_id=arc_id_for(next_day, "pursuit", arc.subject_ref, arc.arc_id), day_id=next_day,
                kind="pursuit", subject_ref=arc.subject_ref, subject_label=arc.subject_label,
                # last_seen keeps the real last row, so the time it has rested keeps counting from it.
                began_at=day_end, last_seen_at=last_row_at, status=resting,
                segments=[ArcSegmentV1(began_at=day_end, ended_at=day_end)],
                carried_from_previous_day=True, carried_from_arc_id=arc.arc_id, privacy_class=arc.privacy_class,
            ))
        else:
            state.carry[f"{arc.kind}|{arc.subject_ref}"] = {"arc_id": arc.arc_id, "last_seen": arc.last_seen_at.isoformat()}
    speaking = state.active.get("company")
    state.active = {(binding_active_key(c.subject_ref) if c.kind == "binding" else c.kind): c.arc_id
                    for c in continuations if c.kind in ("company", "strain", "binding")}
    for c in continuations:
        if c.kind == "company" and c.carried_from_arc_id == speaking:
            state.active["company"] = c.arc_id  # two cameras: the one that spoke before midnight still does
    day_arcs = sorted((a for a in state.arcs.values() if a.day_id == old_day), key=lambda a: (a.began_at, a.arc_id))
    state.pending_closed_days.append(
        TemporalSelfDayV1(day_id=old_day, closed_at=day_end, frame=frame, arcs=[a.model_copy(deep=True) for a in day_arcs])
    )
    # Start the next day.
    state.arcs = {c.arc_id: c for c in continuations}
    state.arc_correlations = {}
    state.day_id = next_day
    state.entered_day_with = sorted(carried)
    state.carry = {
        k: v for k, v in state.carry.items()
        if _secs(datetime.fromisoformat(v["last_seen"]), day_end) <= _return_window(k.split("|", 1)[0], cfg)
    }
    _reset_candidate(state)
    state.tick_count_today = 0
    state.tick_winner_count_today = 0
    state.tick_source_gaps_today = 0
    state.tick_winner_refs_today = []
    state.day_context_event_ids = []
    state.day_context_overflow = 0
    state.self_change_event_ids = []
    state.constraint_event_ids = []
    state.self_change_overflow = 0
    state.constraint_overflow = 0
    state.skipped_today = 0
    # A parked hypothesis waits for a cycle that completes seconds later, possibly after
    # midnight; reverie links to a previous day's chain can never be claimed, so drop them.
    state.awaiting_arc = {k: v for k, v in state.awaiting_arc.items() if k.startswith("sleep|")}
    state.expectations = {
        k: v for k, v in state.expectations.items()
        if v.resolved_at is None and (v.expires_at is None or v.expires_at > day_end)
    }


def _roll_to(state: TemporalSelfStateV1, at: datetime, cfg: ReducerConfig) -> None:
    if state.day_id is None:
        state.day_id = day_id_for(at, cfg.tz_name)
        return
    while day_id_for(at, cfg.tz_name) > state.day_id:
        _expire(state, day_window(state.day_id, cfg.tz_name)[1], cfg)
        _roll_day(state, cfg)


# --------------------------------------------------------------------------- public API


def initial_state() -> TemporalSelfStateV1:
    return TemporalSelfStateV1()


def _key(at: datetime, rank: int, ref: str) -> list[str]:
    return [_iso(at), str(rank), ref]


def fold(
    state: TemporalSelfStateV1,
    ticks: Iterable[BroadcastTickView] = (),
    events: Iterable[TemporalSelfEventV1] = (),
    cfg: ReducerConfig = ReducerConfig(),
) -> TemporalSelfStateV1:
    """Fold broadcast ticks and events into a NEW state (the input is not mutated)."""
    s = state.model_copy(deep=True)
    items: list[tuple[list[str], datetime, object]] = []
    for tick in ticks:
        items.append((_key(tick.generated_at, 0, tick.log_id), tick.generated_at, tick))
    for e in events:
        at = _event_available_at(e)
        items.append((_key(at, 1, e.event_id), at, e))
    items.sort(key=lambda x: x[0])
    for key, at, item in items:
        if s.last_key and key <= s.last_key:
            s.skipped_today += 1  # a re-read or a late row: counted, never folded
            if isinstance(item, TemporalSelfEventV1):
                _close_late_pursuit(s, item)  # the one thing a late row still does
            continue
        _roll_to(s, at, cfg)
        _expire(s, at, cfg)
        _flush_buffer(s, before=at - timedelta(seconds=cfg.context_buffer_sec), cfg=cfg)
        if isinstance(item, BroadcastTickView):
            _fold_tick(s, item, cfg)
            s.cursors["broadcast_tick"] = f"{key[0]}|{item.log_id}"
        else:
            assert isinstance(item, TemporalSelfEventV1)
            _fold_event(s, item, cfg)
            s.cursors[item.source_kind] = f"{key[0]}|{item.source_ref}"
        s.last_key = key
        s.watermark = at
    return s


def advance_clock(state: TemporalSelfStateV1, now: datetime, cfg: ReducerConfig = ReducerConfig()) -> TemporalSelfStateV1:
    """Declare that nothing strictly before ``now`` will arrive; expire, roll days.

    ``now`` must be the driver's read watermark. Rows stamped before it that are written
    later are dropped as late (the driver should read with a small lag)."""
    s = state.model_copy(deep=True)
    now = now.astimezone(timezone.utc)
    if s.watermark is not None and now < s.watermark:
        return s
    _roll_to(s, now, cfg)
    _expire(s, now, cfg)
    _flush_buffer(s, before=now - timedelta(seconds=cfg.context_buffer_sec), cfg=cfg)
    s.watermark = now
    # Strictly before now is in the past; an item stamped exactly ``now`` may still arrive
    # (rank "" sorts before every real rank). Never move the key backwards: an item already
    # folded at ``now`` must not be folded again.
    s.last_key = max(s.last_key, [_iso(now), "", ""]) if s.last_key else [_iso(now), "", ""]
    return s


def close_day(state: TemporalSelfStateV1, day_id: str, cfg: ReducerConfig = ReducerConfig()) -> tuple[TemporalSelfStateV1, TemporalSelfDayV1 | None]:
    """Close ``day_id`` at its local midnight (if not already) and return it."""
    _, end = day_window(day_id, cfg.tz_name)
    s = advance_clock(state, end, cfg)
    s, days = drain_closed_days(s)
    match = [d for d in days if d.day_id == day_id]
    # Days other than the requested one stay queued for the driver.
    s.pending_closed_days = [d for d in days if d.day_id != day_id]
    return s, (match[0] if match else None)


def drain_closed_days(state: TemporalSelfStateV1) -> tuple[TemporalSelfStateV1, list[TemporalSelfDayV1]]:
    s = state.model_copy(deep=True)
    days, s.pending_closed_days = s.pending_closed_days, []
    return s, days
