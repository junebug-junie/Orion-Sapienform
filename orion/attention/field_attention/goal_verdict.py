"""Goal episodes get a verdict; repeated failure discounts the goal (act consequence bets, Patch 2, #3953).

Spec: docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md, "Patch 2". Pure: no I/O except reading
the act -> target map (config/goals/act_targets.yaml).

A goal EPISODE is a run of Orion wanting one field target (orion-sql-writer ``field_goal_episode``). Acts SERVE it
when the map says their (verb, actor) serves that target and they opened while it held. When every serving act has
settled, the episode gets a verdict:

* ``completed``: a serving act closed with outcome 1.
* ``failed``: acts served it and none got outcome 1.
* ``void``: every graded serving act fell in a window where Juniper rarely replies (her reply base rate for the
  act's own opening time and horizon, ``orion/grammar/reply_base_rate.py``, below ``VOID_REPLY_BASE_RATE``), or
  no serving act was graded at all. "She was asleep" is not "my acts failed".
* no verdict: no act served it.

The verdict lives on the episode row and in its ``goal_episode`` experience ONLY. It is never written to
``FieldGoalProvenanceV1.proposal_status``: goal_context drops non-active states, so a verdict there would remove
the want instead of discounting it.

The discount is a STATE per target, not a rolling window (a window oscillates: lower priority -> fewer acts ->
no verdicts -> window empties -> priority returns). Rules (Juniper's defaults, 2026-11-25; a prior, tunable):

* Set when the last ``DISCOUNT_RUN`` (3) non-void verdicts within ``DISCOUNT_WINDOW`` (14 d) all failed: the failed
  share of the non-void verdicts in that window, clamped to [``DISCOUNT_MIN``, ``DISCOUNT_MAX``] = [0.2, 0.8].
  The 0.8 cap keeps 20% of the priority, so some acts still flow and a recovery can be seen.
* Cleared (0) by one ``completed``.
* Halved once per full ``DISCOUNT_HALF_LIFE`` (72 h) with no non-void episode, so a goal that cannot be served is
  not starved forever.
* A ``void`` verdict changes nothing: it carries the state forward and does not restart the 72 h clock.

The state is ordered by when each episode ENDED, never by when its verdict was written: a verdict waits for its
slowest act (a chat reply settles in 30 min, an outreach act in 10 h), so an old episode often gets its verdict after
newer ones. ``replay_discount_states`` replays a target's verdicts in episode order, and the clock is the episode's end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
ACT_TARGETS_PATH = REPO_ROOT / "config" / "goals" / "act_targets.yaml"

COMPLETED, FAILED, VOID = "completed", "failed", "void"
VERDICTS = (COMPLETED, FAILED, VOID)
NON_VOID = (COMPLETED, FAILED)

# Same rule as orion-sql-writer app/field_goal_episode.py GOAL_EPISODE_GAP (a test keeps them equal): a want that
# goes quiet this long is over. The goal producer uses it to tell a new episode from a continuing one.
EPISODE_GAP = timedelta(minutes=10)

# An act whose window Juniper replies in on fewer than 1 day in 10 cannot fail for lack of a reply. Measured
# 2026-11-26 and 2026-12-01 (PR report): at the 1,800 s chat-reply horizon her rate is about 0.02 overnight
# (03-09 h Denver) and about 0.09-0.12 around midday; at the 10 h outreach horizon it never drops below 0.22. The
# hours are NOT coded: the rate is computed per act from her own chat history, so the mask moves when her habits do.
VOID_REPLY_BASE_RATE = 0.1
# The only signal with a reply base rate today (orion/grammar/reply_base_rate.py BASE_RATE_SIGNAL).
REPLY_SIGNAL = "juniper_replied"

DISCOUNT_RUN = 3
DISCOUNT_WINDOW = timedelta(days=14)
DISCOUNT_MIN = 0.2
DISCOUNT_MAX = 0.8
DISCOUNT_HALF_LIFE = timedelta(hours=72)
# When the discount store cannot be read, the producer holds the last good values frozen for at most one half-life,
# then applies nothing until a read works (Orion r4 on #4106): the 72 h decay is the only escape for a target nothing
# can measure, so a dead store must not switch it off for longer than the decay itself would take.
STALE_HOLD_MAX = DISCOUNT_HALF_LIFE

# The grading rule's version, stored on every verdict (field_goal_episode.verdict_rule). Bump it whenever
# grade_episode or the void cut changes what a verdict means (#4172 would). Verdicts are written once and never
# re-graded, so the discount replay (orion-sql-writer app/field_goal_verdict.py restate_target) and the goal
# producer's discount read use only rows of the CURRENT rule: a rule change restarts the stored evidence instead of
# mixing two rules in one 14-day window (Orion's review of #4106, round 3). The replay eval re-grades history with the
# code's rule, so its flip counter is never mixed.
GOAL_VERDICT_RULE = "v1"

# SHADOW (moved here from orion/substrate/attention/goal_context.py so the grader can record it on each verdict).
# The goal producer stamps a target's failure_discount and the sql-writer stores the would-be discount on every
# goal-episode verdict, but attention does not use it yet. Flip to False only through a reviewed PR that quotes one
# live run of services/orion-sql-writer/evals/goal_episode_verdict_replay.py showing every flip condition PASS. A code
# constant, not an env key, so shadow and live can never be mixed by a stale .env. While on, each verdict says
# "shadow" on the trail (orion/temporal_self/sources.py goal_episode), so "failed" never reads as acted on.
GOAL_FAILURE_DISCOUNT_SHADOW = True


@dataclass(frozen=True)
class ActTarget:
    target_id: str
    verb: str
    actors: frozenset[str]
    now_evidence_kinds: tuple[str, ...] = ()


def parse_act_targets(doc: Mapping[str, Any]) -> dict[str, ActTarget]:
    """The map, validated. A malformed entry raises: a silent skip would leave a goal with no verdict."""
    out: dict[str, ActTarget] = {}
    for target_id, spec in ((doc or {}).get("targets") or {}).items():
        if not isinstance(spec, Mapping):
            raise ValueError(f"act target {target_id!r}: expected a mapping")
        verb = str(spec.get("verb") or "").strip()
        actors = [str(a).strip() for a in (spec.get("actors") or []) if str(a).strip()]
        if not verb or not actors:
            raise ValueError(f"act target {target_id!r}: needs a verb and at least one actor")
        kinds = tuple(str(k).strip() for k in (spec.get("now_evidence_kinds") or []) if str(k).strip())
        out[str(target_id)] = ActTarget(target_id=str(target_id), verb=verb, actors=frozenset(actors),
                                        now_evidence_kinds=kinds)
    return out


def load_act_targets(path: Optional[Path] = None) -> dict[str, ActTarget]:
    import yaml

    p = Path(path) if path is not None else ACT_TARGETS_PATH
    return parse_act_targets(yaml.safe_load(p.read_text()) or {})


@dataclass(frozen=True)
class ServingAct:
    act_id: str
    closed: bool
    outcome_value: Optional[float]
    # Juniper's reply base rate for this act's own opening time and horizon; None = no rate (another signal, or
    # under 7 days of history). Only read for graded acts of the reply signal once no act has landed.
    reply_base_rate: Optional[float] = None


@dataclass(frozen=True)
class EpisodeVerdict:
    verdict: str
    reason: str
    acts_n: int
    acts_used_n: int


def _hit(a: ServingAct) -> bool:
    return a.closed and a.outcome_value is not None and a.outcome_value >= 1.0


def grade_episode(acts: Sequence[ServingAct], *,
                  void_rate: float = VOID_REPLY_BASE_RATE) -> Optional[EpisodeVerdict]:
    """The episode's verdict, or None (no act served it, or a serving act is still open and none has landed).

    ``void_rate`` exists for the replay eval's sensitivity check (how many verdicts flip if the cut moves). The
    grader always uses ``VOID_REPLY_BASE_RATE``, a code constant: moving the cut is a reviewed PR that quotes the flip count."""
    if not acts:
        return None
    used = sum(1 for a in acts if _hit(a))
    if used:
        return EpisodeVerdict(COMPLETED, "an act landed", len(acts), used)
    if any(not a.closed for a in acts):
        return None
    graded = [a for a in acts if a.outcome_value is not None]
    if not graded:
        return EpisodeVerdict(VOID, "no serving act could be graded", len(acts), 0)
    if all(a.reply_base_rate is not None and a.reply_base_rate < void_rate for a in graded):
        return EpisodeVerdict(VOID, "Juniper is rarely there at that hour", len(acts), 0)
    return EpisodeVerdict(FAILED, "no serving act landed", len(acts), 0)


def _aware(ts: datetime) -> datetime:
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)


def effective_discount(stored: Optional[float], ended_at: Optional[datetime], now: datetime) -> float:
    """The stored state, halved once per full DISCOUNT_HALF_LIFE since the end of the episode that holds it."""
    if not stored or stored <= 0 or ended_at is None:
        return 0.0
    age = _aware(now) - _aware(ended_at)
    halvings = max(0, math.floor(age / DISCOUNT_HALF_LIFE))
    return float(min(DISCOUNT_MAX, stored) * (0.5 ** halvings))


def next_discount(new_verdict: str, non_void_history: Iterable[tuple[str, datetime]], *,
                  prev_discount: Optional[float], prev_at: Optional[datetime], now: datetime) -> float:
    """The target's discount right after the episode that ended at ``now`` got ``new_verdict``.

    ``non_void_history``: (verdict, episode end) of the target's non-void verdicts up to this episode, INCLUDING it
    when it is non-void. ``prev_discount`` / ``prev_at``: the state after the previous non-void episode, and its end."""
    carried = effective_discount(prev_discount, prev_at, now)
    if new_verdict == COMPLETED:
        return 0.0
    if new_verdict != FAILED:
        return carried
    lo = _aware(now) - DISCOUNT_WINDOW
    recent = sorted((v for v in non_void_history if v[0] in NON_VOID and _aware(v[1]) >= lo),
                    key=lambda v: _aware(v[1]))
    last = recent[-DISCOUNT_RUN:]
    if len(last) == DISCOUNT_RUN and all(v[0] == FAILED for v in last):
        share = sum(1 for v in recent if v[0] == FAILED) / len(recent)
        return float(min(DISCOUNT_MAX, max(DISCOUNT_MIN, share)))
    return carried


def replay_discount_states(verdicts: Sequence[tuple[str, datetime]]) -> list[float]:
    """The state after each episode, in the order given (sort by episode end first). ``verdicts``: (verdict, end)."""
    states: list[float] = []
    history: list[tuple[str, datetime]] = []
    prev: Optional[tuple[float, datetime]] = None  # state after the previous non-void episode, and its end
    for verdict, ended in verdicts:
        if verdict in NON_VOID:
            history.append((verdict, ended))
        state = next_discount(verdict, history, prev_discount=prev[0] if prev else None,
                              prev_at=prev[1] if prev else None, now=ended)
        states.append(state)
        if verdict in NON_VOID:
            prev = (state, ended)
    return states
