"""Orion's now: the few most salient experiences of other organs since a reader last looked. Pure.

Spec: docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md, Part A (A2-A5).

* An **experience** is one ``temporal_self_event`` row. Its **organ** comes from the organ registry
  (``config/integration/organs.yaml``); its **salience** is the share of the same source kind's events
  in the 30 days before it that were strictly smaller, by the kind's declared magnitude
  (``MAGNITUDE_RULES``; the rule itself is ``orion.physiology.event_wants.source_salience``). Under 20
  past events, or a kind with no magnitude: salience is None, never 0. Use never feeds salience.
* ``build_now`` picks at most ``max_items`` items (default NOW_DEFAULT_MAX_ITEMS, the served cap, 32 since Feeling Patch 2; never past NOW_MAX_ITEMS, 32 since #5637, so every organ can keep a seat even with 3 pins) and records the cap it used in ``max_items``, at most 2 per organ, never the reader's own organ. Fair ranking (#3783):
  every organ gets a seat before any gets a second; inside an organ every kind's best row comes before any kind's
  second; then salience (an unscored row stands at 0.5, its expected place in its own history, never 0), fewer rows
  of the kind in the window, newest. Rows about what the reader holds (``held`` refs, exact id match) come first.
* ``record_use`` checks a reader's cites against what it was shown (the rule of
  ``orion/temporal_self/citations.py``: only a shown id counts; anything else is removed and counted)
  and returns the rows to store. At most 3 count per run.
* ``use_rate`` is the integration metric: the share of experiences a different organ cited, validly,
  within 24 h; and the organs whose experiences another organ used ("closed organs").

No I/O (the package rule, tests/test_sources.py): ``orion.integration.organs.load_organs`` reads the
registry file and orion-durable-runs reads rows and stores what this returns.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, get_args

from orion.act_consequence import apply_magnitude_rules, now_pin_cap
from orion.curiosity.value import ARM_SELF_INQUIRY
from orion.embodiment.roam.experience import ROAM_CUT_REASONS
from orion.physiology.event_wants import MIN_SOURCE_HISTORY, SOURCE_HISTORY, source_salience
from orion.schemas.temporal_self import (
    ARC_CITE_MARK,
    ARC_USE_MAX_EVENTS,
    NOW_HELD_REFS_CAP,
    NOW_LABEL_MAX,
    NOW_MAX_CITES,
    NOW_MAX_HELD_REFS,
    NOW_DEFAULT_MAX_ITEMS,
    NOW_MAX_ITEMS,
    NOW_MAX_PER_ORGAN,
    NOW_RELATED_REFS_CAP,
    ArcUseResultV1,
    ExperienceUseRateV1,
    ExperienceUseResultV1,
    ExperienceUseRowV1,
    OrganUseV1,
    TemporalNowItemV1,
    TemporalNowV1,
    TemporalSourceKind,
    coerce_temporal_now,  # re-export; definition lives in schemas (thin readers)
)

logger = logging.getLogger(__name__)

# A related ref longer than this is not an id (stored consolidation_window_close rows hold whole chat turns, #4752);
# it is left out of the item, never cut. Real refs: reading URLs run to ~225 chars, act object_refs are cut at 300.
NOW_REF_MAX = 512
# Organs whose cites code picks from the list (field_goals, projects). Such a cite says nothing about what drew a reader.
CODE_CITED_ORGANS = frozenset({"field_goals", "projects"})
# Reads no model chooses from: those, and play, which shows its first 3 rows.
NO_CHOICE_ORGANS = CODE_CITED_ORGANS | {"play"}
NOW_MAX_PINNED = 3  # a need's content rows a reader may pin into its now (build_now ``pinned``)
USE_WINDOW = timedelta(hours=24)  # a use counts for the metric when cited within 24 h of the event
EXPERIENCE_PREFIX = "experience:"

__all__ = [
    "MAGNITUDE_RULES",
    "NOW_MAX_HELD",
    "NOW_MAX_HELD_REFS",
    "NOW_MAX_PINNED",
    "MIN_SOURCE_HISTORY",
    "SOURCE_HISTORY",
    "ArcEvents",
    "OrganRegistry",
    "arc_events",
    "arc_shown_id",
    "stance_reader_organ",
    "build_now",
    "held_lookup",
    "held_ref_keys",
    "held_refs_of",
    "keep_latest_review_per_pr",
    "magnitude",
    "now_label",
    "parse_organs",
    "record_arc_use",
    "record_use",
    "salience_of",
    "stored_payload_surprise",
    "use_rate",
]


# --------------------------------------------------------------------------- the registry


@dataclass(frozen=True)
class OrganRegistry:
    """``config/integration/organs.yaml``, parsed. ``organ_of`` maps a source kind to its one organ."""

    organs: tuple[str, ...]
    organ_of: Mapping[str, str]
    magnitude_rule: Mapping[str, str]  # source kind -> MAGNITUDE_RULES key
    raw: Mapping[str, Any] = field(default_factory=dict)
    # Hub turn workflow label key -> organ (each organ's stance_workflows; integration patch 7d, stance_reader_organ)
    stance_workflow_organ: Mapping[str, str] = field(default_factory=dict)

    def kinds_of(self, organ: str) -> list[str]:
        return sorted(k for k, o in self.organ_of.items() if o == organ)


def parse_organs(doc: Mapping[str, Any]) -> OrganRegistry:
    """Validate and index the registry. Raises ValueError on a kind claimed twice, an unknown kind, or
    a magnitude rule that does not exist or names a kind of another organ."""
    organs = (doc or {}).get("organs")
    if not isinstance(organs, Mapping) or not organs:
        raise ValueError("organs.yaml: top-level 'organs' map is missing or empty")
    known_kinds = set(get_args(TemporalSourceKind))
    organ_of: dict[str, str] = {}
    rule_of: dict[str, str] = {}
    stance_of: dict[str, str] = {}
    for name, spec in organs.items():
        spec = spec or {}
        kinds = spec.get("temporal_sources") or []
        if not isinstance(kinds, list):
            raise ValueError(f"organs.yaml: {name}.temporal_sources must be a list")
        for k in kinds:
            if k not in known_kinds:
                raise ValueError(f"organs.yaml: {name} claims {k!r}, not a TemporalSourceKind")
            if k in organ_of:
                raise ValueError(f"organs.yaml: {k!r} is claimed by both {organ_of[k]} and {name}")
            organ_of[k] = str(name)
        for k, rule in (spec.get("salience_magnitude") or {}).items():
            if k not in kinds:
                raise ValueError(f"organs.yaml: {name}.salience_magnitude names {k!r}, not one of its temporal_sources")
            if rule not in MAGNITUDE_RULES:
                raise ValueError(f"organs.yaml: {name}.salience_magnitude.{k} = {rule!r} is not a rule in now.MAGNITUDE_RULES")
            rule_of[k] = str(rule)
        keys = spec.get("stance_workflows") or []
        if not isinstance(keys, list) or not all(isinstance(k, str) and k.strip() for k in keys):
            raise ValueError(f"organs.yaml: {name}.stance_workflows must be a list of workflow labels")
        for k in keys:
            if k in stance_of:
                raise ValueError(f"organs.yaml: stance workflow {k!r} is claimed by both {stance_of[k]} and {name}")
            stance_of[k] = str(name)
    # Yaml may list action_outcome: surprise_nats. Ranking stays age-order until the switch is on.
    rule_of = apply_magnitude_rules(rule_of)
    return OrganRegistry(organs=tuple(str(o) for o in organs), organ_of=organ_of, magnitude_rule=rule_of,
                         raw=dict(organs), stance_workflow_organ=stance_of)


# --------------------------------------------------------------------------- magnitude and salience
# A rule reads one STORED row shape: ``payload`` is temporal_self_event.payload_json (the event's
# payload plus ``ended_at``/``privacy_class``), ``verdict`` and ``surprise_nats`` are its columns. The
# chronicle scores a new event with the same shape (temporal_self_store.stored_payload), so history
# read back from the table and a new event are measured by one function.


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _len(v: Any) -> Optional[float]:
    return float(len(v)) if isinstance(v, list) else None


def _visit_seconds(row: Mapping[str, Any]) -> Optional[float]:
    payload = row.get("payload") or {}
    end, start = payload.get("ended_at"), row.get("occurred_at")
    if not end or start is None:
        return None
    try:
        end_dt = end if isinstance(end, datetime) else datetime.fromisoformat(str(end))
        return max(0.0, (end_dt - start).total_seconds())
    except (TypeError, ValueError):
        return None


def _sum_present(*vals: Any) -> Optional[float]:
    nums = [n for n in (_num(v) for v in vals) if n is not None]
    return float(sum(nums)) if nums else None


_SEVERITY = {"degraded": 1.0, "critical": 2.0}


# Body car magnitudes (action_outcome_magnitude, body_event_magnitude): HAND-SET ranks, UNVERIFIED against any
# outcome. Inert until a kind has 20 past events (salience is NULL before that), and the car has far fewer today.
# Revisit at body car Phase 6, when Cortex first acts on a physical goal and real outcomes exist (Orion round 3 on
# PR #4763). link_restored has the same magnitude as link_lost (Orion's review of PR #4797, question 7): with none it
# sorts NULLS LAST in NOW_CANDIDATES_SQL and a felt link_lost could be shown without its answer.
def _action_outcome_magnitude(p: Mapping[str, Any]) -> Optional[float]:
    status = str(p.get("status") or "")
    if status in ("stopped_by_safety", "interrupted_manual_takeover"):
        return 3.0
    if status in ("failed", "timeout", "rejected"):
        return 2.0
    if p.get("motion_observed") is not None and p.get("witness_reason") == "witnessed":
        return 1.0
    # Phase 6 (D4): Orion's own admitted move is an experience even unwitnessed, so it has a magnitude and never
    # sorts NULLS LAST in NOW_CANDIDATES_SQL. It ranks BELOW a camera-witnessed drive (Orion's review of PR #4941,
    # question 3): until the witness is calibrated the only evidence is the command path reporting on itself, and
    # status unknown means the runtime never saw the output applied. HAND-SET like the rest of this rule;
    # UNVERIFIED against outcomes (0 Orion moves stored on 2026-12-10).
    if p.get("source") == "orion" and status in ("completed", "unknown"):
        return 0.5
    return None


def _body_event_magnitude(p: Mapping[str, Any]) -> Optional[float]:
    kind = str(p.get("kind") or "")
    if kind in ("fault", "session_opened") or (kind == "control_changed" and p.get("to_value") == "E_STOP"):
        return 3.0
    if kind == "control_changed" and p.get("to_value") == "RC_CONTROL":
        return 2.0
    if kind in ("link_lost", "link_restored"):
        return 1.0
    return None

def _roam_magnitude(p: Mapping[str, Any]) -> Optional[float]:
    """An ended roam. HAND-SET, UNVERIFIED (0 roams stored on 2026-12-25); inert under 20 past events.
    Cut short by the body (fault, e-stop, lost link, blind camera, RC takeover) 3, got stuck at least once 2,
    any other roam whose motors ran 1. A roam whose motors never ran has no magnitude."""
    if str(p.get("ended_reason") or "") in ROAM_CUT_REASONS:
        return 3.0
    if _num(p.get("stuck_count")):
        return 2.0
    share = _num(p.get("driven_share"))
    return 1.0 if share else None


MAGNITUDE_RULES: dict[str, Callable[[Mapping[str, Any]], Optional[float]]] = {
    # dream: hypotheses the cycle formed (dream_cycle.hypothesis_count)
    "dream_hypothesis_count": lambda r: _num((r.get("payload") or {}).get("hypothesis_count")),
    # curiosity: priors the run moved plus priors it formed (curiosity_run_outcomes)
    "curiosity_moved_formed": lambda r: _sum_present((r.get("payload") or {}).get("n_moved"),
                                                     (r.get("payload") or {}).get("n_formed")),
    # camera: how long one office visit lasted (vision_office_session started_at .. ended_at)
    "visit_seconds": _visit_seconds,
    # play: how long one Retro session lasted, in minutes (retro_play_sessions.duration_sec: a person's
    # sitting, a co-play handoff or a solo leisure session). A count of time, so rest is a true zero.
    "sitting_minutes": lambda r: (lambda sec: sec / 60.0 if sec is not None else None)(
        _num((r.get("payload") or {}).get("duration_sec"))),
    # body: how long a background GPU lease waited (gpu_pool_events.waited_ms)
    "waited_ms": lambda r: _num((r.get("payload") or {}).get("waited_ms")),
    # metacognition: degraded 1, critical 2 (orion_metacog.severity; only those two are emitted)
    "metacog_severity": lambda r: _SEVERITY.get(str(r.get("verdict") or "")),
    # metacognition: broadcast ticks one node held dominance (field_dominance_run.tick_count)
    "dominance_ticks": lambda r: _num((r.get("payload") or {}).get("tick_count")),
    # a real prediction's surprisal: the act ledger's close (grammar_acts / substrate_action_outcomes)
    # or an exceedance forecast's -ln P(observed). The column, else the payload copy.
    "surprise_nats": lambda r: _num(r.get("surprise_nats")) if _num(r.get("surprise_nats")) is not None
    else _num((r.get("payload") or {}).get("surprise_nats")),
    # prediction: a finished randomised experiment's |estimate| / SE of its primary outcome
    # (sources.experiment_result). A clear effect is more notable than a null; z does not drift with age.
    "effect_z": lambda r: (lambda z: abs(z) if z is not None else None)(_num((r.get("payload") or {}).get("effect_z"))),
    # body car (Phase 4 spec section 4.3): ranks body rows only against each other (salience is per kind).
    # HAND-SET, UNVERIFIED, inert under 20 past events; revisit at Phase 6 (see _action_outcome_magnitude).
    # embodied_action: safety stop or takeover 3, failure / timeout / gate refusal of an Orion action 2, witnessed 1,
    # Orion's own unwitnessed move 0.5.
    "action_outcome_magnitude": lambda r: _action_outcome_magnitude(r.get("payload") or {}),
    # embodied_body_event: fault (incl. a faulted power-on) or E_STOP 3, RC takeover 2, link_lost / link_restored 1.
    "body_event_magnitude": lambda r: _body_event_magnitude(r.get("payload") or {}),
    # embodied_roam: cut short by the body 3, stuck at least once 2, motors ran 1.
    "roam_magnitude": lambda r: _roam_magnitude(r.get("payload") or {}),
}


def magnitude(rule: Optional[str], row: Mapping[str, Any]) -> Optional[float]:
    """The declared magnitude of one stored-shape row, or None (no rule, or the field is missing)."""
    if not rule:
        return None
    fn = MAGNITUDE_RULES.get(rule)
    return fn(row) if fn is not None else None


def stored_payload_surprise(payload: Mapping[str, Any]) -> Optional[float]:
    """``surprise_nats`` for the column: only where the source carried a real prediction's surprisal."""
    return _num((payload or {}).get("surprise_nats"))


def salience_of(mag: Optional[float], at: datetime, history: Iterable[tuple[datetime, float]]) -> Optional[float]:
    """``source_salience`` against the same kind's magnitudes in the 30 days strictly before ``at``."""
    if mag is None:
        return None
    lo = at - SOURCE_HISTORY
    return source_salience(mag, [m for t, m in history if lo <= t < at])


# --------------------------------------------------------------------------- labels

# The same words as sources.WANT_ACTION_WORDS (tests/test_orion_want_source.py checks it).
_WANT_WORDS = {"spoke": "I want", "changed": "I changed a want to", "dropped": "I let go of wanting", "held": "I am holding a want",
               "rested": "I put a want back", "waiting": "I made a plan for a want", "met": "A want of mine came true",
               "trying": "I am trying for a want", "still_open": "I tried, and this want is still open"}

_TEMPLATES: dict[str, Callable[[Mapping[str, Any]], str]] = {
    # Never the experiment arm (#3458): the three-arm curiosity test (#3183) and the dream/control hypothesis
    # test are blinded, and the now is read by Prime, every chat turn's Prime block and the roundup. The arm
    # stays in the stored payload for the analysis scripts only. self_inquiry is a line, not an offer arm.
    "curiosity_run": lambda p: (f"{'self-inquiry run' if p.get('arm') == ARM_SELF_INQUIRY else 'curiosity run'}: "
                                f"tested {p.get('n_tested')}, moved {p.get('n_moved')}, formed {p.get('n_formed')}"),
    "dream_cycle": lambda p: (f"dream cycle: {p.get('hypothesis_count')} hypotheses from "
                              f"{p.get('replay_count')} replayed items"),
    "dream_hypothesis": lambda p: "dream hypothesis",
    "gpu_wait": lambda p: f"{p.get('holder') or 'a background lease'} waited {_num(p.get('waited_ms')) or 0:.0f} ms for a GPU",
    "action_outcome": lambda p: (f"act outcome {p.get('target_id')} ({p.get('dispatch_kind')})"
                                 + (f", act_id {p['act_id']}" if p.get("act_id") else "")
                                 + _act_surprise_unit(p)),
    "vision_percept": lambda p: "saw " + ", ".join(str(x) for x in (p.get("entities") or [])[:6]),
    "metacog_observation": lambda p: f"metacog trigger {p.get('trigger_kind')}",
    "presence_transition": lambda p: f"room presence {p.get('from_state')} -> {p.get('to_state')}",
    "room_arrival": lambda p: f"room arrival on {p.get('stream_id') or 'cam0'}",
    "rest_transition": lambda p: f"{p.get('host')} {p.get('from')} -> {p.get('to')}",
    # Used only when a stored finding has an empty label, which the adapter never writes.
    "exploration_finding": lambda p: f"a finding of the explorers ({p.get('finding_id') or 'its id is missing'})",
    "hub_browse": lambda p: (f"Hub browse ({p['path']})" if p.get("path") else "Hub browse"),
    "chore": lambda p: (f"{p.get('verdict') or 'chore'} issue #{p.get('issue')}"
                        if p.get("issue") is not None else "a chore"),
    "letter_chore": lambda p: f"{str(p.get('verdict') or 'moment').replace('_', ' ')} of a fix from the daily letter of {p.get('day') or 'an unknown day'}",
    "camera_switch": lambda p: f"camera {p.get('stream_id') or '(unnamed)'} was turned {p.get('state') or 'off or on'}",
    "camera_answer": lambda p: f"{p.get('camera') or 'a'} camera: {p.get('answer') or 'the answer is missing'}",
    "memory_episode": lambda p: f"memory episode ({p.get('purpose') or 'no purpose'})",
    "consolidation_window_close": lambda p: f"memory window closed ({p.get('close_reason')})",
    "chat_turn": lambda p: f"chat turn by {p.get('speaker') or 'unknown'}" + _attach_words(p) + _shown_words(p),
    # Used only when a stored row has an empty label, which the adapter never writes. Counts and the end, never a word that was said.
    "autopilot_turn": lambda p: f"on autopilot beside a chat turn that ended as {'unknown' if p.get('end_inferred') else p.get('turn_end') or 'unknown'}",
    "attention_row": lambda p: f"attention: {p.get('process')} {p.get('reason') or ''}".rstrip(),
    "visual_deferral": lambda p: f"painting deferred ({p.get('reason') or p.get('thermal_state') or 'no reason'})",
    "field_dominance_run": lambda p: f"held attention for {p.get('tick_count')} ticks",
    # Integration patch 7a: used only when a stored row carries no label of its own.
    "intention_close": lambda p: f"intention {p['concern_id']} closed" if p.get("concern_id") else "an intention closed",
    "day_letter": lambda p: (f"wrote the letter for {p.get('letter_date')}, carrying "
                             f"{len(p.get('threads') or [])} threads"),
    "personality_choice": lambda p: ("Prime declined every option" if p.get("declined_all")
                                     else f"Prime chose one of {p['alternatives']} options"
                                     if isinstance(p.get("alternatives"), int) else "Prime made a choice"),
    "choice_sitting": lambda p: (f"declined every option in one {p.get('lane') or 'unnamed'} sitting" if p.get("declined_all")
                                 else f"chose {p.get('picked') or 'something'} in one {p.get('lane') or 'unnamed'} sitting"),
    # Used only when a stored version has an empty label, which the adapter never writes. Counts, never a claim.
    "understanding_version": lambda p: (f"the standing picture changed: {p['claims']} claims" if p.get("claims") is not None
                                        else "the standing picture changed"),
    # Used only when a stored row has an empty label, which the adapter never writes.
    "look_back_day": lambda p: f"looked back at {len(p.get('act_ids') or [])} earlier acts",
    "wonder_sitting": lambda p: f"a wonder sitting ended as {p.get('outcome') or 'unknown'}",
    # Swing B slice 2: used only when a stored project step carries no label of its own.
    "project_step": lambda p: f"project {p['project_id']} step" if p.get("project_id") else "a project step",
    # Body car Phase 4: used only when a stored row carries no label of its own. Never "moved" without a witness.
    "embodied_action": lambda p: (f"car drive {p.get('status') or 'ended'}, "
                                  + ("motion witnessed" if p.get("motion_observed") and p.get("witness_reason") == "witnessed"
                                     else "witness saw no motion" if p.get("motion_observed") is False
                                     and p.get("witness_reason") == "witnessed" else "motion not observed")),
    "embodied_body_event": lambda p: f"car {str(p.get('kind') or 'change').replace('_', ' ')}"
                                     + (f" -> {p['to_value']}" if p.get("to_value") else ""),
    # Free roam: used only when a stored row carries no label of its own. Says only how it ended.
    # Used only when a stored moment has an empty label, which its adapter never makes.
    "pursuit_moment": lambda p: f"pursuit {p.get('pursuit_id') or '(no id)'} {str(p.get('verdict') or 'moment').replace('_', ' ')}",
    "way_moment": lambda p: f"way [[{p.get('slug') or '(no slug)'}]] {str(p.get('verdict') or 'moment').replace('_', ' ')}",
    "embodied_roam": lambda p: "car roam " + (f"ended: {str(p['ended_reason']).replace('_', ' ')}"
                                              if p.get("ended_reason") else "with no end recorded"),
    # Swing A: used only when a stored finding bet carries no label of its own.
    "finding_bet": lambda p: (f"finding bet at {float(p['stated_p']):.0%}" if p.get("stated_p") is not None
                              else "a finding bet"),
    # Expecting: used only when a stored guess carries no label of its own.
    "expectation_result": lambda p: (f"a guess of mine at {float(p['stated_p']):.0%}, answered" if p.get("stated_p") is not None
                                     else "a guess of mine, answered"),
    # Body-change Patch 3: used only when a stored brief event carries no label of its own. Never "noticed".
    "body_change_review": lambda p: (f"reviewed PR #{p['pr_number']}" if p.get("pr_number") is not None
                                     else "reviewed a PR"),
    # Issue #4693: used only when a stored want event has an empty label, which the orion_want adapter never
    # writes (it refuses a row with no words). Even then it carries Orion's words from the payload, never an id.
    "orion_want": lambda p: (f"{_WANT_WORDS.get(str(p.get('action')), 'I want')}: {p['words']}" if p.get("words")
                             else "a want whose words this row does not hold"),
    # Used only when a stored row has an empty label, which the adapter never writes. Never a name.
    "someone_moment": lambda p: f"something I said about somebody: {str(p.get('action') or 'an act').replace('_', ' ')}",
    "with_you_ask": lambda p: f"with-you {str(p.get('act') or 'event').replace('_', ' ')}",
    "feeling_noticed": lambda p: f"feeling noticed: {p.get('kind') or 'a change'}",
    # Used only when a stored row has an empty label, which the adapter never writes.
    "mind_change": lambda p: "a change of mind",
    # Feeling Patch 1: continuous coordinates + factual causes only; never quadrant region words.
    "feeling_transition": lambda p: _feeling_transition_template(p),
    # Issue #5646: a diagnostic that the daily rollup lane failed. Kept out of every now.
    "feeling_rollup_lane_failed": lambda p: f"feeling rollup lane failed on {p.get('day_id') or 'an unrecorded day'}",
}


# Kinds kept out of GET /temporal-self/now. Feeling Patch 2 emptied this set of feeling_transition.
# feeling_rollup_lane_failed stays here: it is a diagnostic for a quiet day, not a feeling, and
# Feeling already uses its two seats for feeling_transition and feeling_noticed.
# Imported by services/orion-durable-runs/app/main.py and checked in lockstep
# with catchup, explorer SKIP_KINDS, and organs.yaml by tests/test_feeling_shadow_isolation.py.
SHADOW_NOW_EXCLUDED_KINDS: frozenset[str] = frozenset({"feeling_rollup_lane_failed"})

# Kinds one reader is not shown yet; every other reader of the now sees them.
#   curiosity  while the 14-day "Who am I now?" trial (issue #5679) runs: that sitting's prompt showed curiosity's now, and it must see
#              the same kinds of material on every day. So a kind that starts during the trial goes here too. All of them are the
#              trial's to lift. Since Rev 11 the sitting is a story without curiosity's now, so the trial may not need this any more.
#              scripts/post_self_now_gate_changes.py says to lift it when the trial passes, and once more if the issue closes first.
#   play       its now goes into the game-comment prompt, and a guest can be the one playing: people's names stay out of it.
# The holds for the attention winner test (prime, dream, memory, reverie) ended when that test closed on 2026-12-24.
HELD_FROM_READERS: dict[str, frozenset[str]] = {
    "curiosity": frozenset({"choice_sitting", "integration_measure", "expectation_result", "name_told", "name_correction",
                            "who_told", "camera_answer", "understanding_version", "pursuit_moment", "feeling_transition",
                            "way_moment", "wonder_sitting", "look_back_day", "autopilot_turn", "feeling_noticed", "someone_moment",
                            "feeling_rollup_lane_failed", "mind_change", "with_you_ask"}),
    "play": frozenset({"name_told", "name_correction", "who_told", "someone_moment", "with_you_ask"}),
}


_FEELING_ALLOWED_KINDS = frozenset({"onset", "escalation", "valence_up", "valence_shift", "stagnation", "recovered"})
_FEELING_BANNED_REGION_WORDS = frozenset({"settled", "energized", "low_energy", "tense", "neutral"})
_FEELING_BANNED_REGION_RE = re.compile(
    r"(?<![a-z])(?:" + "|".join(sorted(_FEELING_BANNED_REGION_WORDS)) + r")(?![a-z])",
    re.IGNORECASE,
)


def _feeling_transition_template(p: Mapping[str, Any]) -> str:
    raw_kind = str(p.get("kind") or "").strip().lower()
    kind = raw_kind if raw_kind in _FEELING_ALLOWED_KINDS else "shift"
    val = _num(p.get("valence"))
    act = _num(p.get("activation"))
    val_str = "no reading" if val is None else f"{val:+.2f}"
    act_str = "no reading" if act is None else f"{act:.2f}"
    causes: list[str] = []
    for raw_c in (p.get("causes") or []):
        c = str(raw_c or "").strip()
        if not c:
            continue
        if _FEELING_BANNED_REGION_RE.search(c):
            continue
        causes.append(c)
        if len(causes) >= 3:
            break
    cause_bit = f" ({', '.join(causes)})" if causes else ""
    return f"feeling {kind}: valence={val_str}, activation={act_str}{cause_bit}"


def _act_surprise_unit(p: Mapping[str, Any]) -> str:
    """What an act outcome's surprise number is (Orion's review of #4103, questions 5 and 7), so a reader of the now
    never sees KL rows and surprisal rows side by side unlabeled. 'surprisal': -ln of the chance the act ledger stamped
    at open, not a chance Orion chose. Its basis: Juniper's usual reply rate for that hour when the row carries
    ``base_rate`` (outreach, orion/grammar/reply_base_rate.py), else the pooled estimate for that kind of act
    (``posterior_n``: its count after this close; 1 or less is a cold start). Anything else with a number (absent kind =
    a row written before the switch, or the cooling act) is the KL of a belief update. No number: no clause. Kept
    short: the label is cut at NOW_LABEL_MAX and the verdict is appended after it."""
    if p.get("surprise_nats") is None:
        return ""
    if p.get("surprise_kind") != "surprisal":
        return "; surprise = KL of a belief update"
    n = p.get("posterior_n")
    if p.get("base_rate") is not None:
        basis = " (her usual reply rate this hour)"
    elif isinstance(n, int) and not isinstance(n, bool):
        basis = " (cold start)" if n <= 1 else f" (pooled, n={n})"
    else:
        basis = ""
    return f"; surprise = -ln chance{basis}"


def _attach_words(p: Mapping[str, Any]) -> str:
    """A chat row's picture, by short hash and state word. The adapter already allowlisted both."""
    a = p.get("attach")
    if not isinstance(a, Mapping) or not a.get("sha256") or not a.get("state"):
        return ""
    return f", with picture {str(a['sha256'])[:12]} ({a['state']})"


def _shown_words(p: Mapping[str, Any]) -> str:
    """The pictures Orion put on this message for Juniper, by short hash. Nothing when none is recorded:
    a missing key is "not recorded" (rows before 2026-12-23), so the label never says she got none.
    One row holds a prompt and Orion's reply to it, and the pictures are always the reply's: on a row that
    someone else began, say so, or the line reads as if they sent it."""
    shown = p.get("shown_to_juniper")
    shas = [str(i["sha256"])[:12] for i in shown if isinstance(i, Mapping) and i.get("sha256")] \
        if isinstance(shown, (list, tuple)) else []
    if not shas:
        return ""
    verb = "sent" if str(p.get("speaker") or "").startswith("orion") else "Orion's reply showed"
    return f", {verb} Juniper picture{'s' if len(shas) > 1 else ''} {', '.join(shas)}"


def now_label(source_kind: str, label: Optional[str], verdict: Optional[str], payload: Mapping[str, Any]) -> str:
    """A code-written label of at most 200 characters: the row's own label when it has one (prefixed by
    its kind's word), else a template over the row's own fields. Never model prose added here."""
    # Feeling Patch 1 contract (spec 2026-12-21): feeling_transition labels ALWAYS render from
    # structured coordinates and causes via _feeling_transition_template, never trusting raw row
    # label text, so quadrant region words can never enter any prompt surface.
    if source_kind == "feeling_transition":
        own = ""
    else:
        own = " ".join(str(label or "").split())
    if own:
        text = f"{source_kind.replace('_', ' ')}: {own}"
    else:
        tmpl = _TEMPLATES.get(source_kind)
        try:
            text = tmpl(payload or {}) if tmpl else source_kind.replace("_", " ")
        except Exception:  # noqa: BLE001 - a malformed payload falls back to the kind's word
            text = source_kind.replace("_", " ")
    if verdict and source_kind != "feeling_transition" and str(verdict) not in text:
        text = f"{text} [{verdict}]"
    # The store rewrote this row (embodied_action or choice_sitting, temporal_self_store.INSERT_EVENT_SQL) and kept the old words
    # in payload.supersedes: say it is a revision of an experience already shown, not a second one.
    sup = (payload or {}).get("supersedes")
    if isinstance(sup, list) and sup:
        text = f"revised: {text}"
    text = " ".join(text.split())
    return text if len(text) <= NOW_LABEL_MAX else text[: NOW_LABEL_MAX - 1] + "…"


# --------------------------------------------------------------------------- the now


# Held-concern relevance (#3783). A reader passes the refs of what it holds (Prime: each concern's event_ref,
# ``arc:<arc_id>`` and ``prime_concern:<concern_id>``). A row is about a held ref when one of its own ids equals one
# of the ref's keys. Exact id equality only: no text, no word list.
NOW_MAX_HELD = 3  # held-concern rows that rank first (more of them compete as ordinary rows)
NOW_MAX_LINKED = 3  # rows a stored link ties to what the reader is about (orion/way_round/seats.py), after the held ones
LED_HELD, LED_LINKED = 2, 1
HELD_TAIL_MIN = 12  # a ref's last ":" segment is a key only when at least this long (no "2026-11-23"-size ids)
ARC_REF_PREFIX = "arc:"


def held_ref_keys(ref: str) -> set[str]:
    """The ids one held ref matches: the ref itself, the ref without a ``#fragment`` (a letter thread or a dream's
    concern names a part of one event), and its last ``:`` segment when that is a long id, not a path
    (``world_pulse_read_seed:reading:<uuid>`` -> ``<uuid>``, the reading turn's correlation id)."""
    r = str(ref or "").strip()
    if not r:
        return set()
    base = r.split("#", 1)[0]
    keys = {r, base} - {""}
    tail = base.rsplit(":", 1)[-1]
    if tail != base and len(tail) >= HELD_TAIL_MIN and "/" not in tail:
        keys.add(tail)
    return keys


_NOT_AN_ID = {"", "None", "null"}  # a source that wrote str(None) stored no id


def row_ids(c: Mapping[str, Any]) -> set[str]:
    """A candidate row's own ids: its event id, source ref, correlation id, subject ref and related refs."""
    ids = {str(c.get(k) or "").strip() for k in ("event_id", "source_ref", "correlation_id", "subject_ref")}
    ids.update(str(r).strip() for r in (c.get("related_refs") or []))
    return ids - _NOT_AN_ID


# A match is DIRECT when a row id equals the ref, the ref without its #fragment, or its tail id; it is through an
# ARC SUBJECT when it equals the subject of a held arc. Arc subjects are often broad (``orion:body:energy`` had 40
# rows in a day), so a direct match always wins a held seat over a subject match.
TIER_DIRECT, TIER_ARC_SUBJECT = 0, 1


def held_lookup(held: Sequence[str],
                arc_subjects: Optional[Mapping[str, str]] = None) -> dict[str, list[tuple[str, int]]]:
    """key -> [(held ref, tier)], in the reader's order. ``arc_subjects``: arc_id -> the arc's subject_ref, so an
    ``arc:<id>`` ref also matches every row on that arc's subject (the caller reads the arc table; this stays pure)."""
    out: dict[str, list[tuple[str, int]]] = {}

    def add(key: str, ref: str, tier: int) -> None:
        hits = out.setdefault(key, [])
        if all(r != ref for r, _ in hits):
            hits.append((ref, tier))

    for ref in list(dict.fromkeys(str(h).strip() for h in held if str(h or "").strip()))[:NOW_MAX_HELD_REFS]:
        for k in held_ref_keys(ref):
            add(k, ref, TIER_DIRECT)
        if ref.startswith(ARC_REF_PREFIX):
            subject = str((arc_subjects or {}).get(ref[len(ARC_REF_PREFIX):]) or "").strip()
            if subject not in _NOT_AN_ID:
                add(subject, ref, TIER_ARC_SUBJECT)
    return out


def _held_hits(c: Mapping[str, Any], lookup: Mapping[str, list[tuple[str, int]]]) -> dict[str, int]:
    """held ref -> its best (lowest) tier for this row."""
    hits: dict[str, int] = {}
    for i in row_ids(c):
        for ref, tier in lookup.get(i, ()):
            hits[ref] = min(tier, hits.get(ref, tier))
    return hits


def held_refs_of(c: Mapping[str, Any], lookup: Mapping[str, list[tuple[str, int]]]) -> list[str]:
    """The held refs one row is about, in the reader's order, or []."""
    if not lookup:
        return []
    hits = _held_hits(c, lookup)
    order = list(dict.fromkeys(ref for refs in lookup.values() for ref, _ in refs))
    return sorted(hits, key=order.index)


def held_tier(c: Mapping[str, Any], lookup: Mapping[str, list[tuple[str, int]]]) -> Optional[int]:
    """The row's strongest match (TIER_DIRECT or TIER_ARC_SUBJECT), or None when it is about nothing held."""
    hits = _held_hits(c, lookup) if lookup else {}
    return min(hits.values()) if hits else None


def _recency(c: Mapping[str, Any]) -> float:
    """When the row became news: ``ranked_at`` (NOW_CANDIDATES_SQL; a revised row's revision time, issue #4788) when
    the caller gave one, else occurred_at."""
    t = c.get("ranked_at") or c["occurred_at"]
    return t.timestamp()


def _revised(c: Mapping[str, Any]) -> bool:
    """The store rewrote this row (payload.supersedes, a non-empty list; embodied_action, choice_sitting, name_correction or who_told, issue #4788).
    A candidate is only offered when its ingested_at is after the reader's ``since``, and a revision moves ingested_at,
    so a revised candidate's latest revision is inside the reader's window: for a reader whose cursor moves, one it
    has not seen. A reader that re-reads an old window (no cursor move) sees it lead its kind again, like every row
    in that window keeps its place. NOW_CANDIDATES_SQL tests the same non-empty list."""
    sup = (c.get("payload") or {}).get("supersedes")
    return isinstance(sup, list) and bool(sup)


def _review_payload(row: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = row.get("payload")
    if isinstance(payload, Mapping):
        return payload
    payload = row.get("payload_json")
    return payload if isinstance(payload, Mapping) else {}


def _review_round(payload: Mapping[str, Any]) -> int:
    raw = payload.get("round_index")
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw.isdigit():
        return int(raw)
    return 0


def _review_pr(payload: Mapping[str, Any]) -> str:
    raw = payload.get("pr_number")
    if raw is None or isinstance(raw, bool):
        return ""
    return str(raw).strip()


def _review_newer(row: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """True when ``row`` is a later review round than ``other`` (issue #4876 option D).

    Later means a higher round_index, then a later occurred_at, then a greater event_id.
    """
    left = _review_payload(row)
    right = _review_payload(other)
    if _review_round(left) != _review_round(right):
        return _review_round(left) > _review_round(right)
    left_at = row.get("occurred_at")
    right_at = other.get("occurred_at")
    if isinstance(left_at, datetime) and isinstance(right_at, datetime) and left_at != right_at:
        return left_at > right_at
    return str(row.get("event_id") or "") > str(other.get("event_id") or "")


def keep_latest_review_per_pr(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Issue #4876 option D. Among body_change_review rows, keep the latest round per pr_number.

    Latest is the highest round_index, then the later occurred_at, then the greater event_id.
    A review row with no pr_number is kept. Every other kind passes through. Earlier rounds stay
    stored; this only decides which rows may sit in the now. Call it on the windowed candidates,
    before the per-kind cut, so kind_total is the collapsed count.
    """
    best: dict[str, int] = {}
    drop: set[int] = set()
    for i, row in enumerate(rows):
        if str(row.get("source_kind") or "") != "body_change_review":
            continue
        pr = _review_pr(_review_payload(row))
        if not pr:
            continue
        prev = best.get(pr)
        if prev is None:
            best[pr] = i
            continue
        if _review_newer(row, rows[prev]):
            drop.add(prev)
            best[pr] = i
        else:
            drop.add(i)
    if not drop:
        return list(rows)
    return [row for i, row in enumerate(rows) if i not in drop]


def _kind_key(c: Mapping[str, Any]) -> tuple:
    """Order inside ONE source kind: a revised row first (PR #4797 review, question 4: a late witness on an old drive
    must not lose its place under NOW_MAX_PER_ORGAN to newer drives with a higher first-store salience), then salience
    high to low where the kind scores it, then newest (``_recency``). Salience is only ever compared with the same
    kind's salience (it is a place in that kind's own history). NOW_CANDIDATES_SQL uses the same order."""
    sal = c.get("salience")
    return (0 if _revised(c) else 1, 0 if sal is not None else 1, -(sal or 0.0), -_recency(c), str(c["event_id"]))


UNSCORED_STANDING = 0.5  # an unscored row's expected place in its own kind's history (module docstring of _fair_order)


def _standing(c: Mapping[str, Any]) -> float:
    sal = c.get("salience")
    return float(sal) if sal is not None else UNSCORED_STANDING


def _fair_order(pool: Sequence[Mapping[str, Any]], registry: OrganRegistry,
                held: Mapping[str, list[tuple[str, int]]],
                max_per_organ: int, linked: Sequence[str] = ()) -> list[tuple[Mapping[str, Any], int, int]]:
    """(row, its place among its organ's rows, LED_HELD, LED_LINKED or 0), best first.

    ``linked`` (The way round, part 6b): event ids that a stored link ties to what the reader is about, best first. At most
    NOW_MAX_LINKED of them come after the held rows and before the rest, under the same organ cap.

    Fair ranking (#3783): no kind loses because it has no salience score.

    1. Rows about a held ref come first, at most NOW_MAX_HELD of them: direct matches before arc-subject matches,
       then newest. A held seat is only spent on a row its organ's cap lets through.
    2. Every organ gets a seat before any organ gets a second (``place``), so an organ whose kinds have no magnitude
       (reading, chat, memory, painting, reverie) is never crowded out by organs whose kinds do.
    3. Inside an organ, every kind's best row comes before any kind's second row.
    4. Between rows at the same step: standing high to low, then the kind with fewer rows in the window (a busy
       kind's row is not news because the kind is busy: the relative-rate rule), then newest. Standing is the
       row's salience, its place in its OWN kind's 30-day history; an unscored row stands at 0.5, the expected
       place of a row drawn from its own history (a percentile is uniform under no information). It is never 0:
       a top-decile gpu_wait still goes before it, a prediction surprise at 0.00 (the smallest of its kind) after.
       The item still shows salience None."""
    by_kind: dict[str, list[Mapping[str, Any]]] = {}
    for c in pool:
        by_kind.setdefault(str(c["source_kind"]), []).append(c)
    kind_rank: dict[str, int] = {}
    kind_count: dict[str, int] = {}
    for kind, rows in by_kind.items():
        totals = [int(r["kind_total"]) for r in rows if isinstance(r.get("kind_total"), int)]
        kind_count[kind] = max(totals) if totals else len(rows)
        for i, r in enumerate(sorted(rows, key=_kind_key)):
            kind_rank[str(r["event_id"])] = i
    led: dict[str, int] = {str(c["event_id"]): 0 for c in pool}
    tiers = {str(c["event_id"]): held_tier(c, held) for c in pool}
    held_per_organ: dict[str, int] = {}
    seats = 0
    for c in sorted((c for c in pool if tiers[str(c["event_id"])] is not None),
                    key=lambda r: (tiers[str(r["event_id"])], -r["occurred_at"].timestamp(), str(r["event_id"]))):
        organ = registry.organ_of[c["source_kind"]]
        if seats >= NOW_MAX_HELD:
            break
        if held_per_organ.get(organ, 0) < max_per_organ:  # held rows lead their organ, so this is their place
            held_per_organ[organ] = held_per_organ.get(organ, 0) + 1
            led[str(c["event_id"])] = LED_HELD
            seats += 1
    organ_by_id = {str(c["event_id"]): registry.organ_of[c["source_kind"]] for c in pool}
    linked_seats = 0
    for eid in linked:
        if linked_seats >= NOW_MAX_LINKED:
            break
        organ = organ_by_id.get(eid)
        if organ is not None and not led[eid] and held_per_organ.get(organ, 0) < max_per_organ:
            held_per_organ[organ] = held_per_organ.get(organ, 0) + 1
            led[eid] = LED_LINKED
            linked_seats += 1

    def key(c: Mapping[str, Any]) -> tuple:
        eid = str(c["event_id"])
        return (-led[eid], kind_rank[eid], -_standing(c), kind_count[str(c["source_kind"])],
                -_recency(c), eid)

    by_organ: dict[str, list[Mapping[str, Any]]] = {}
    for c in sorted(pool, key=key):
        by_organ.setdefault(registry.organ_of[c["source_kind"]], []).append(c)
    placed = [(c, place, led[str(c["event_id"])]) for rows in by_organ.values() for place, c in enumerate(rows)]
    placed.sort(key=lambda t: (-t[2], t[1], *key(t[0])[1:]))
    return placed


def build_now(
    candidates: Sequence[Mapping[str, Any]],
    reader_organ: str,
    *,
    since: datetime,
    as_of: datetime,
    shown_id: str,
    registry: OrganRegistry,
    reader_run_ref: Optional[str] = None,
    max_items: int = NOW_DEFAULT_MAX_ITEMS,
    max_per_organ: int = NOW_MAX_PER_ORGAN,
    candidates_total: Optional[int] = None,
    pinned: Sequence[Mapping[str, Any]] = (),
    held: Sequence[str] = (),
    arc_subjects: Optional[Mapping[str, str]] = None,
    shuffle: Optional[Callable[[list], None]] = None,
    placed: Optional[dict[str, list[str]]] = None,
    linked: Optional[Mapping[str, Sequence[str]]] = None,
    about_seats: Optional[dict[str, list[str]]] = None,
) -> TemporalNowV1:
    """Pick the now from candidate rows (stored shape: event_id, source_kind, occurred_at, label, verdict,
    payload, related_refs, salience, surprise_nats; optional source_ref, correlation_id, subject_ref, kind_total).
    ``candidates_total``: how many rows the caller's query matched before its own per-kind cut (defaults to
    ``len(candidates)``). The order is ``_fair_order``'s.

    ``pinned`` (Prime hunger, integration Part B): rows the reader is about to show anyway as a need's content
    (at most ``NOW_MAX_PINNED``, other organs only, same row shape), so a cite of one is valid against this shown
    row. They come first, outside the per-organ cap, and take slots from the total cap.

    ``held`` (#3783): refs of what the reader holds (Prime's concerns). A row whose own ids match one ranks first
    (inside the organ cap) and its item names the refs (``held_refs``). No ``held``: no item carries the field.

    ``shuffle`` (issue #5155, A7; ``random.shuffle``'s shape): reorders the shown rows that are neither pinned nor there
    for a held ref, among their own places. It runs after both cuts, so the same rows are shown either way. Nothing in
    the returned now says it ran. ``placed``, when given, is filled with the pinned and the held event ids.

    ``linked`` (orion.way_round.seats.linked_rows): event id -> the things the row is about, best first; the rows must be among the
    candidates. The ones that get a seat this way carry ``about_refs``, count as held for ``shuffle`` and ``placed``, and fill
    ``about_seats`` when it is given. None: no item carries the field."""
    if reader_organ not in registry.organs:
        raise ValueError(f"unknown organ {reader_organ!r}; registered: {', '.join(registry.organs)}")
    max_items = max(0, min(int(max_items), NOW_MAX_ITEMS))
    served_cap = max_items
    max_per_organ = max(1, int(max_per_organ))
    lookup = held_lookup(held, arc_subjects)
    unregistered = sorted({str(c["source_kind"]) for c in candidates if c["source_kind"] not in registry.organ_of})
    pins: list[Mapping[str, Any]] = []
    for c in pinned:
        if (c["source_kind"] in registry.organ_of and registry.organ_of[c["source_kind"]] != reader_organ
                and str(c["event_id"]) not in {str(p["event_id"]) for p in pins}
                and len(pins) < now_pin_cap(organ=reader_organ)):
            pins.append(c)
    pin_ids = {str(p["event_id"]) for p in pins}
    max_items = max(0, max_items - len(pins))
    pool: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for c in candidates:
        eid = str(c["event_id"])
        if (c["source_kind"] in registry.organ_of and registry.organ_of[c["source_kind"]] != reader_organ
                and eid not in pin_ids and eid not in seen):
            seen.add(eid)
            pool.append(c)
    # The organ cap first (over every candidate), then the total cap over what is left: both counts
    # are then independent of where the cut falls.
    ordered = _fair_order(pool, registry, lookup, max_per_organ, tuple(linked or ()))
    within = [c for c, place, _ in ordered if place < max_per_organ]
    picked = within[:max_items]
    for_held = {str(c["event_id"]) for c, _, led in ordered if led}
    by_link = {str(c["event_id"]) for c, _, led in ordered if led == LED_LINKED}
    if about_seats is not None:
        about_seats.update({e: list(linked[e]) for c in picked if (e := str(c["event_id"])) in by_link})
    if placed is not None:
        placed["pinned"] = [str(p["event_id"]) for p in pins]
        placed["held"] = [str(c["event_id"]) for c in picked if str(c["event_id"]) in for_held]
    if shuffle is not None:
        free = [i for i, c in enumerate(picked) if str(c["event_id"]) not in for_held]
        rows = [picked[i] for i in free]
        shuffle(rows)
        for i, c in zip(free, rows):
            picked[i] = c
    dropped_organ, dropped_total = len(pool) - len(within), len(within) - len(picked)

    def item(c: Mapping[str, Any]) -> TemporalNowItemV1:
        return TemporalNowItemV1(
            event_id=str(c["event_id"]), organ=registry.organ_of[c["source_kind"]], source_kind=c["source_kind"],
            label=now_label(c["source_kind"], c.get("label"), c.get("verdict"), c.get("payload") or {}),
            occurred_at=c["occurred_at"], salience=c.get("salience"), surprise_nats=_num(c.get("surprise_nats")),
            related_refs=[str(r) for r in (c.get("related_refs") or [])
                          if len(str(r)) <= NOW_REF_MAX][:NOW_RELATED_REFS_CAP],
            held_refs=held_refs_of(c, lookup)[:NOW_HELD_REFS_CAP],
            about_refs=list(linked[str(c["event_id"])])[:NOW_HELD_REFS_CAP] if str(c["event_id"]) in by_link else [],
        )

    items = [item(c) for c in [*pins, *picked]]
    total = len(pool) if candidates_total is None else int(candidates_total)
    return TemporalNowV1(
        shown_id=shown_id, reader_organ=reader_organ, reader_run_ref=reader_run_ref, since=since, as_of=as_of,
        items=items, candidates=total, dropped_by_organ_cap=dropped_organ, dropped_by_total_cap=dropped_total,
        unregistered_kinds=unregistered, max_items=served_cap or None,
    )


# --------------------------------------------------------------------------- cites


def normalize_cite(cite: Any) -> str:
    s = str(cite or "").strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    return s[len(EXPERIENCE_PREFIX):] if s.startswith(EXPERIENCE_PREFIX) else s


def use_id(shown_id: str, event_id: str) -> str:
    return hashlib.sha256(f"{shown_id}|{event_id}".encode()).hexdigest()[:24]


_ACT_ID_RE = re.compile(r"^act_[0-9a-f]{8,}$")


def _stored_citing_act(citing_ref: str, citing_act_id: Optional[str]) -> Optional[str]:
    """The citing act to store beside ``citing_ref`` (issue #5591): the bare act id, or None when the caller named
    none or code wrote the cite (a ``|`` mark). A malformed id raises."""
    if not citing_act_id or "|" in str(citing_ref or ""):
        return None
    aid = str(citing_act_id).strip()
    if aid.startswith("act:"):
        aid = aid[4:].strip()
    if not _ACT_ID_RE.fullmatch(aid):
        raise ValueError(f"citing_act_id must match act_<hex>, got {citing_act_id!r}")
    return aid


def record_use(
    *,
    shown_id: str,
    reader_organ: str,
    shown_event_ids: Iterable[str],
    cites: Iterable[Any],
    citing_ref: str,
    cited_at: datetime,
    max_cites: int = NOW_MAX_CITES,
    already_used: Iterable[str] = (),
    citing_act_id: Optional[str] = None,
) -> ExperienceUseResultV1:
    """Check cites against the shown row. A cite not in the shown list is dropped and counted
    (``rejected_not_shown``); valid cites past ``max_cites`` are dropped and counted
    (``rejected_over_cap``). Duplicates count once. The citing organ is the one that was shown.

    The cap is per shown row, not per call: ``already_used`` (event ids already stored for this shown
    row) count against it, and re-sending one of them stores nothing new.

    ``citing_act_id`` (the citing run's act) is stored in its own field and never replaces ``citing_ref``: the field
    goal verdict and the experience graph match on the run's ref. Ignored on a code-marked cite."""
    ref = str(citing_ref or "").strip()
    act = _stored_citing_act(ref, citing_act_id)
    kept, not_shown, over_cap = _check_cites(shown_event_ids, cites, max_cites, already_used)
    uses = [ExperienceUseRowV1(use_id=use_id(shown_id, eid), event_id=eid, citing_organ=reader_organ,
                               citing_ref=ref, shown_id=shown_id, cited_at=cited_at, citing_act_id=act) for eid in kept]
    return ExperienceUseResultV1(shown_id=shown_id, citing_organ=reader_organ, uses=uses,
                                 rejected_not_shown=not_shown, rejected_over_cap=over_cap)


def _check_cites(shown_event_ids: Iterable[str], cites: Iterable[Any], max_cites: int,
                 already_used: Iterable[str]) -> tuple[list[str], list[str], list[str]]:
    """record_use's rule, shared with record_arc_use: (kept ids in order, not shown, over the cap)."""
    shown = set(shown_event_ids)
    stored = set(already_used)
    max_cites = max(0, max_cites - len(stored))
    seen: set[str] = set(stored)
    kept: list[str] = []
    not_shown: list[str] = []
    over_cap: list[str] = []
    for raw in cites:
        eid = normalize_cite(raw)
        if not eid or eid in seen:
            continue
        seen.add(eid)
        if eid not in shown:
            not_shown.append(eid)
        elif len(kept) >= max_cites:
            over_cap.append(eid)
        else:
            kept.append(eid)
    return kept, not_shown, over_cap


# --------------------------------------------------------------------------- arc cites (integration patch 7d)
# Spec: docs/superpowers/specs/2026-11-25-chat-stance-cites-into-experience-use-design.md. An arc of Orion's day is
# not an experience; the experiences behind it are the temporal_self_event rows whose
# ``source_table || ':' || source_ref`` equals one of the arc's ``evidence_refs`` exactly. Other refs (a binding arc's
# physiology keepalive refs, an attention arc's broadcast log refs) name no experience and are ignored.


@dataclass(frozen=True)
class ArcEvents:
    """``order``: (event_id, arc_id), round robin across arcs in the order given, newest first inside each arc; an
    event behind two arcs is listed once, under the first arc that reaches it. ``event_ids``: the same ids in that
    order. ``without_events``: arcs with no matching event (or unknown arcs), in the order given."""

    order: list[tuple[str, str]]
    without_events: list[str]

    @property
    def event_ids(self) -> list[str]:
        return [e for e, _ in self.order]


def arc_events(arcs: Sequence[tuple[str, Sequence[str]]],
               events: Mapping[str, tuple[str, datetime]]) -> ArcEvents:
    """``arcs``: (arc_id, evidence_refs) in cite order. ``events``: ``"<source_table>:<source_ref>"`` -> (event_id,
    occurred_at) for every event row that matched. Pure: exact match only, no cap (the caller's record step caps)."""
    per_arc: list[tuple[str, list[str]]] = []
    without: list[str] = []
    seen_arcs: set[str] = set()
    for arc_id, refs in arcs:
        if arc_id in seen_arcs:
            continue
        seen_arcs.add(arc_id)
        hits: dict[str, datetime] = {}
        for ref in refs or ():
            hit = events.get(str(ref))
            if hit is not None:
                hits[hit[0]] = hit[1]
        if not hits:
            without.append(arc_id)
            continue
        ranked = sorted(hits, key=lambda e: (-hits[e].timestamp(), e))
        per_arc.append((arc_id, ranked))
    # Each round, every arc gives its newest event not taken yet (an event an earlier arc already gave is skipped,
    # so a shared event never costs an arc its turn).
    order: list[tuple[str, str]] = []
    taken: set[str] = set()
    pos = [0] * len(per_arc)
    while True:
        moved = False
        for i, (arc_id, ids) in enumerate(per_arc):
            while pos[i] < len(ids) and ids[pos[i]] in taken:
                pos[i] += 1
            if pos[i] < len(ids):
                taken.add(ids[pos[i]])
                order.append((ids[pos[i]], arc_id))
                pos[i] += 1
                moved = True
        if not moved:
            break
    return ArcEvents(order=order, without_events=without)


# Which organ cites when a stance decision cites an arc: the turn's own organ. The stance runs on every unified turn
# (live week of 2026-11-24: 1,677 decisions; 263 Hub chat turns, the rest readings, curiosity runs, field notes,
# reminiscences, day letters, roundups), so labelling every arc cite "chat" would credit chat with other organs'
# reading. The map lives in config/integration/organs.yaml (each organ's stance_workflows), parsed into
# OrganRegistry.stance_workflow_organ, so the file that says what each organ does also says which turns' cites are its.


def stance_reader_organ(turn_workflow: Optional[str], workflow_organ: Mapping[str, str]) -> Optional[str]:
    """The organ a stance decision belongs to, from its turn's workflow label and the registry's
    ``stance_workflow_organ``; None when no key matches (the caller refuses rather than guessing "chat"). A key matches
    the whole label, the part before ":" (consult_orion_turn:t3), or a prefix followed by "_"
    (world_pulse_read_stage2); the longest matching key wins, so curiosity_self_sense_eval beats curiosity."""
    label = str(turn_workflow or "").strip()
    if not label:
        return None
    head = label.split(":", 1)[0]
    best: Optional[tuple[int, str]] = None
    for key, organ in workflow_organ.items():
        if label == key or head == key or head.startswith(key + "_"):
            if best is None or len(key) > best[0]:
                best = (len(key), organ)
    return best[1] if best else None


def arc_shown_id(reader_run_ref: str) -> str:
    """One shown row per decision, keyed on the decision alone: a retried post lands on the same row even if the turn's
    workflow was re-attributed to another organ in between (the first organ written stays; no second set of uses)."""
    return hashlib.sha256(f"arc|{reader_run_ref}".encode()).hexdigest()[:32]


def record_arc_use(
    *,
    shown_id: str,
    reader_organ: str,
    shown_event_ids: Iterable[str],
    cited: ArcEvents,
    decision_ref: str,
    cited_at: datetime,
    already_used: Iterable[str] = (),
    max_events: int = ARC_USE_MAX_EVENTS,
) -> ArcUseResultV1:
    """record_use's rule over the events behind the cited arcs: only an id of the shown row counts, duplicates once, at
    most ``max_events`` per shown row (across calls). Each use's ``citing_ref`` is ``<decision_ref>|arc:<arc_id>``."""
    shown = list(shown_event_ids)
    via = dict((e, a) for e, a in reversed(cited.order))  # first arc wins
    kept, not_shown, over_cap = _check_cites(shown, cited.event_ids, max_events, already_used)
    uses = [ExperienceUseRowV1(use_id=use_id(shown_id, eid), event_id=eid, citing_organ=reader_organ,
                               citing_ref=f"{decision_ref}{ARC_CITE_MARK}{via[eid]}"[:300], shown_id=shown_id,
                               cited_at=cited_at) for eid in kept]
    return ArcUseResultV1(shown_id=shown_id, citing_organ=reader_organ, shown_events=len(set(shown)), uses=uses,
                          arcs_without_events=list(cited.without_events), rejected_not_shown=not_shown,
                          rejected_over_cap=over_cap)


# --------------------------------------------------------------------------- the integration metric


def use_rate(
    kind_counts: Mapping[str, int],
    uses: Iterable[tuple[str, str, str]],
    *,
    window_start: datetime,
    window_end: datetime,
    registry: OrganRegistry,
    cites_made: Optional[Mapping[str, int]] = None,
) -> ExperienceUseRateV1:
    """``kind_counts``: experiences recorded in the window, per source kind. ``uses``: (event_id,
    source_kind, citing_organ) for valid cites of those experiences within 24 h (the caller's query
    applies the 24 h rule). A use by the event's own organ never counts. ``cites_made``: valid cites
    each organ made in the window (for the per-organ line; not part of the rate)."""
    per_organ_exp: dict[str, int] = {o: 0 for o in registry.organs}
    unregistered: dict[str, int] = {}
    for kind, n in kind_counts.items():
        organ = registry.organ_of.get(kind)
        if organ is None:
            unregistered[kind] = unregistered.get(kind, 0) + int(n)
        else:
            per_organ_exp[organ] += int(n)
    used: dict[str, set[str]] = {o: set() for o in registry.organs}
    for event_id, kind, citing in uses:
        organ = registry.organ_of.get(kind)
        if organ is None or citing == organ:
            continue
        used[organ].add(event_id)
    organs = []
    for o in registry.organs:
        n, u = per_organ_exp[o], len(used[o])
        organs.append(OrganUseV1(organ=o, experiences=n, used_by_other=u,
                                 cites_made=int((cites_made or {}).get(o, 0)),
                                 rate=(u / n) if n else None))
    total = sum(per_organ_exp.values())
    total_used = sum(len(v) for v in used.values())
    return ExperienceUseRateV1(
        window_start=window_start, window_end=window_end, experiences=total, used_by_other=total_used,
        rate=(total_used / total) if total else None,
        closed_organs=[o for o in registry.organs if used[o]], registered_organs=len(registry.organs),
        organs=organs, unregistered_kinds=unregistered,
    )
