"""Pure policy and state machine for Hecate project sessions (spec 2026-12-16 section 5, part 3).

No I/O and no ambient clock. All state and deadlines live on ``OrionProjectSessionV1``
(persisted in ``orion_project_session``), so restarts of ``orion-mind`` or
``orion-durable-runs`` never lose the 180-minute end time, the 15-minute closing clock,
or the 15-minute stale-heat clock.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

import yaml

from orion.autonomy.thermal_gate import ThermalState, thermal_state
from orion.rest_mode.state import QUIET_AFTER
from orion.schemas.orion_project_session import (
    HecateHeatVerdictV1,
    HecateSessionBudgetV1,
    HecateSessionConfigV1,
    OrionProjectSessionV1,
    WokenBy,
)
from orion.schemas.rest_mode import RestModeStateV1

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "projects" / "hecate_sessions.yaml"
HECATE_HOST = "hecate"
HECATE_LANE = "agent-deep"
_ACTIVE_LEASE_STATUSES = frozenset({"granted", "recalling", "queued", "running", "retry_wait"})
_NEGATIVE_HECATE_RE = re.compile(
    r"^(?:no|none|false|n/?a|never|maybe|unsure|uncertain|later|tbd|unknown|unlikely|"
    r"not|don'?t|doesn'?t|does\s+not|probably\s+not|without\s+hecate|"
    r"local(?:\s+only|\s+agent)?|(?:athena|circe)\s+only)\b",
    re.IGNORECASE,
)
_POSITIVE_HECATE_RE = re.compile(
    r"^(?:yes|y|true|needed|needs\s+hecate|requires\s+hecate|use\s+hecate)\b"
    r"|\b(?:hecate|agent-deep|big\s+model|deep\s+model|70b)\b",
    re.IGNORECASE,
)
_NEGATED_BODY_RE = re.compile(
    r"\b(?:no|not|never|without|don'?t|doesn'?t|unlikely|maybe|later|unsure)\b",
    re.IGNORECASE,
)
_NEXT_STEP_HEADING_RE = re.compile(r"^#{1,6}\s+next\s+steps?\b(.*)$", re.IGNORECASE | re.MULTILINE)
_ANY_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_EMPTY_NEXT_STEP_RE = re.compile(
    r"^(?:\(?none\)?|n/?a|nothing|done|complete|completed|finished|-+)$",
    re.IGNORECASE,
)


_CONTAINER_CONFIG_PATH = Path("/app/config/projects/hecate_sessions.yaml")


def resolve_config_path(path: Optional[Path | str] = None) -> Path:
    """Find the session limits file in the container image or the repo checkout.

    Settings default to ``/app/config/projects/hecate_sessions.yaml`` (the image
    copy). Tests and a host checkout have the same file at ``DEFAULT_CONFIG_PATH``.
    Any other missing path still fails.
    """
    given = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if given.is_file():
        return given
    if given == _CONTAINER_CONFIG_PATH and DEFAULT_CONFIG_PATH.is_file():
        return DEFAULT_CONFIG_PATH
    raise FileNotFoundError(given)


def load_config(path: Optional[Path | str] = None) -> HecateSessionConfigV1:
    """Load the single Hecate session limits config file."""
    target = resolve_config_path(path)
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return HecateSessionConfigV1.model_validate(raw)


def needs_hecate_flag(text: Optional[str]) -> bool:
    """True when an idea card's ``needs_hecate`` answer explicitly says the project needs hecate.

    Free-text hedging or non-committal prose (e.g. ``"not now"``, ``"maybe later"``,
    ``"probably not"``) returns False instead of silently opening a hecate session.
    """
    cleaned = " ".join(str(text or "").split()).strip()
    if not cleaned:
        return False
    if _NEGATIVE_HECATE_RE.match(cleaned) is not None:
        return False
    if _POSITIVE_HECATE_RE.search(cleaned) is None:
        return False
    # If the answer leads with "yes"/"true", accept even if the explanation mentions "not"
    # (e.g. "yes — circe is not big enough"). Otherwise reject negated mentions like
    # "we do not need hecate".
    if re.match(r"^(?:yes|y|true)\b", cleaned, re.IGNORECASE):
        return True
    return _NEGATED_BODY_RE.search(cleaned) is None


def plan_has_next_step(plan_text: Optional[str]) -> bool:
    """Whether ``PLAN.md`` still names a next step.

    Missing plan returns True so the first step can write ``PLAN.md`` alongside work.
    An explicit ``## Next step`` section that is empty or says ``none`` / ``done`` returns False.
    """
    if plan_text is None or not plan_text.strip():
        return True
    match = _NEXT_STEP_HEADING_RE.search(plan_text)
    if match is None:
        return True
    rest = plan_text[match.end():]
    next_heading = _ANY_HEADING_RE.search(rest)
    section = rest[:next_heading.start()] if next_heading is not None else rest
    lines = [
        line.strip().lstrip("-*• ").strip()
        for line in section.splitlines()
        if line.strip()
    ]
    if not lines:
        inline = (match.group(1) or "").strip()
        if inline.startswith(":"):
            inline = inline[1:].strip()
        elif inline.startswith(("-", "—", "–")):
            inline = inline[1:].strip()
        else:
            inline = ""
        if not inline:
            return False
        lines = [inline]
    if len(lines) == 1:
        cleaned_item = lines[0].strip("`*_.! ")
        if not cleaned_item or _EMPTY_NEXT_STEP_RE.match(cleaned_item):
            return False
    return True


def session_duration_minutes(session: OrionProjectSessionV1, *, now: datetime) -> float:
    """Minutes counted for one session: from wake (or ready) to shutdown/end/now."""
    start = session.woke_at or session.ready_at
    if start is None:
        return 0.0
    end = session.shutdown_at or session.ended_at or now
    if end <= start:
        return 0.0
    return (end - start).total_seconds() / 60.0


def compute_weekly_budget(
    sessions: Sequence[OrionProjectSessionV1],
    *,
    now: datetime,
    cfg: HecateSessionConfigV1,
) -> HecateSessionBudgetV1:
    """Count sessions and minutes used in the trailing ``cfg.window_days`` window."""
    cutoff = now - timedelta(days=cfg.window_days)
    counted = [
        s for s in sessions
        if s.end_reason != "refused"
        and not (s.end_reason == "wake_failed" and s.ready_at is None)
        and (s.woke_at or s.asked_at) >= cutoff
    ]
    sessions_used = len(counted)
    minutes_used = sum(session_duration_minutes(s, now=now) for s in counted)
    minutes_max = float(cfg.max_sessions_per_window * cfg.max_session_minutes)
    return HecateSessionBudgetV1(
        sessions_used=sessions_used,
        sessions_max=cfg.max_sessions_per_window,
        sessions_left=max(0, cfg.max_sessions_per_window - sessions_used),
        minutes_used=round(minutes_used, 2),
        minutes_max=minutes_max,
        minutes_left=round(max(0.0, minutes_max - minutes_used), 2),
        window_days=cfg.window_days,
    )


def budget_refusal(budget: HecateSessionBudgetV1, cfg: HecateSessionConfigV1) -> Optional[str]:
    """Plain refusal naming the exact number that caused it, or None when allowed."""
    if budget.sessions_used >= cfg.max_sessions_per_window:
        return (
            f"hecate session refused: {budget.sessions_used}/{cfg.max_sessions_per_window} "
            f"sessions already used in the last {cfg.window_days} days"
        )
    if budget.minutes_left <= 0.0:
        return (
            f"hecate session refused: {budget.minutes_used:.0f}/{budget.minutes_max:.0f} "
            f"minutes already used in the last {cfg.window_days} days"
        )
    return None


def format_budget_line(budget: HecateSessionBudgetV1) -> str:
    """One plain sentence for the choosing-turn prompt."""
    hours_left = budget.minutes_left / 60.0
    hours_max = budget.minutes_max / 60.0
    return (
        f"Hecate allowance left in the last {budget.window_days} days: "
        f"{budget.sessions_left} of {budget.sessions_max} sessions, "
        f"{hours_left:.1f} of {hours_max:.1f} hours ({budget.minutes_left:.0f} min)."
    )


def is_quiet_hours(now: datetime, cfg: HecateSessionConfigV1) -> bool:
    """True when ``now`` falls inside Juniper's quiet hours (default 22:00-07:00 America/Denver)."""
    start, end = int(cfg.quiet_hours_start), int(cfg.quiet_hours_end)
    if start == end:
        return False
    local_hour = now.astimezone(ZoneInfo(cfg.quiet_hours_tz)).hour
    if start > end:
        return local_hour >= start or local_hour < end
    return start <= local_hour < end


def notify_channels_for(now: datetime, cfg: HecateSessionConfigV1) -> list[str]:
    """Notification channels for a hecate session notice: suppress email during quiet hours."""
    if is_quiet_hours(now, cfg):
        return ["in_app"]
    return ["in_app", "email"]


def wake_failed_refusal(
    sessions: Sequence[OrionProjectSessionV1],
    *,
    concern_id: str,
    now: datetime,
    cfg: HecateSessionConfigV1,
) -> Optional[str]:
    """Refuse a new session when wake already failed for this concern or within the cooldown window.

    Prevents Prime's 60-second ``unavailable`` retry loop from repeatedly opening sessions and
    emailing Juniper when hecate stays powered off.
    """
    cid = (concern_id or "").strip()
    if cid:
        for s in sessions:
            if s.end_reason == "wake_failed" and s.concern_id == cid:
                return (
                    f"hecate session refused: wake already failed for concern {cid} "
                    f"(session {s.session_id}); not paging Juniper again"
                )
    if cfg.wake_failed_cooldown_minutes > 0:
        cooldown_cutoff = now - timedelta(minutes=cfg.wake_failed_cooldown_minutes)
        recent_fail = [
            s for s in sessions
            if s.end_reason == "wake_failed" and (s.ended_at or s.asked_at) >= cooldown_cutoff
        ]
        if recent_fail:
            newest = max(recent_fail, key=lambda s: s.ended_at or s.asked_at)
            ref_at = newest.ended_at or newest.asked_at
            mins_ago = max(0, int((now - ref_at).total_seconds() // 60))
            return (
                f"hecate session refused: previous wake failed {mins_ago} min ago "
                f"(session {newest.session_id}, cooldown {cfg.wake_failed_cooldown_minutes} min)"
            )
    return None


def _finite(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def check_start_heat(
    *,
    temp_c: Optional[float],
    age_sec: Optional[float],
    previous_state: ThermalState = "normal",
    now: datetime,
    cfg: HecateSessionConfigV1,
) -> tuple[bool, HecateHeatVerdictV1]:
    """Strict thermal start gate for hecate sessions.

    Unlike ``orion.autonomy.thermal_gate.thermal_state`` (which allows GPU work on a missing or
    stale reading), a hecate session refuses missing, stale (>300 s), or unknown-age readings.
    Hot (>=32 C) stays refused until the cabinet cools to <=30.5 C (hysteresis).
    """
    t = _finite(temp_c)
    age = _finite(age_sec)
    if t is None:
        return False, HecateHeatVerdictV1(
            state="unknown",
            reason="no_cabinet_reading",
            degraded=True,
            temp_c=None,
            age_sec=age,
            at=now,
        )
    if age is None:
        return False, HecateHeatVerdictV1(
            state="unknown",
            reason="cabinet_reading_age_unknown",
            degraded=True,
            temp_c=t,
            age_sec=None,
            at=now,
        )
    if age > cfg.max_reading_age_sec:
        return False, HecateHeatVerdictV1(
            state="unknown",
            reason=f"cabinet_reading_stale_{age:.0f}s_limit_{cfg.max_reading_age_sec:.0f}s",
            degraded=True,
            temp_c=t,
            age_sec=age,
            at=now,
        )
    verdict = thermal_state(
        temp_c=t,
        age_sec=age,
        previous_state=previous_state,
        hot_c=cfg.hot_c,
        hot_rearm_c=cfg.hot_rearm_c,
        max_age_sec=cfg.max_reading_age_sec,
    )
    hv = HecateHeatVerdictV1(
        state=verdict.state,
        reason=verdict.reason,
        degraded=verdict.degraded,
        temp_c=verdict.temp_c,
        age_sec=verdict.age_sec,
        at=now,
    )
    if verdict.degraded or not verdict.allows_gpu_work:
        return False, hv
    return True, hv


@dataclass(frozen=True)
class RunningHeatDecision:
    allow_new_step: bool
    must_end: bool
    end_reason: Optional[str]
    stale_since: Optional[datetime]
    verdict: Optional[HecateHeatVerdictV1]


def check_running_heat(
    *,
    temp_c: Optional[float],
    age_sec: Optional[float],
    stale_since: Optional[datetime],
    now: datetime,
    cfg: HecateSessionConfigV1,
) -> RunningHeatDecision:
    """Thermal check for an active running session.

    - Fresh reading >= critical_c (34 C): ends session immediately (``heat_critical``).
    - Missing, unknown-age, or stale (>300 s) reading: blocks any new step, starts/keeps
      ``stale_since``, and ends the session after ``heat_stale_end_minutes`` (15 min).
    """
    t = _finite(temp_c)
    age = _finite(age_sec)
    is_fresh = t is not None and age is not None and age <= cfg.max_reading_age_sec
    if is_fresh:
        assert t is not None and age is not None
        if t >= cfg.critical_c:
            return RunningHeatDecision(
                allow_new_step=False,
                must_end=True,
                end_reason="heat_critical",
                stale_since=None,
                verdict=HecateHeatVerdictV1(
                    state="critical",
                    reason=f"cabinet_at_{t:.1f}c_critical_threshold_{cfg.critical_c:.1f}c",
                    degraded=False,
                    temp_c=t,
                    age_sec=age,
                    at=now,
                ),
            )
        return RunningHeatDecision(
            allow_new_step=True,
            must_end=False,
            end_reason=None,
            stale_since=None,
            verdict=None,
        )

    if t is None:
        reason = "no_cabinet_reading"
    elif age is None:
        reason = "cabinet_reading_age_unknown"
    else:
        reason = f"cabinet_reading_stale_{age:.0f}s_limit_{cfg.max_reading_age_sec:.0f}s"

    started = stale_since or now
    verdict = HecateHeatVerdictV1(
        state="unknown",
        reason=reason,
        degraded=True,
        temp_c=t,
        age_sec=age,
        at=now,
    )
    if now - started >= timedelta(minutes=cfg.heat_stale_end_minutes):
        return RunningHeatDecision(
            allow_new_step=False,
            must_end=True,
            end_reason="heat_stale",
            stale_since=started,
            verdict=verdict,
        )
    return RunningHeatDecision(
        allow_new_step=False,
        must_end=False,
        end_reason=None,
        stale_since=started,
        verdict=verdict,
    )


def classify_woken_by(
    rest_state: Optional[RestModeStateV1],
    *,
    power_cmd_sent: bool = False,
    was_off_before_cmd: bool = False,
) -> WokenBy:
    """Who woke hecate.

    ``session`` ONLY when the management board reported hecate off just before this session
    sent its own power command and the board accepted it (part 4).
    ``juniper`` when the rest record holds her wake request.
    Anything else is ``unknown``. Only ``session`` may ever shut hecate down.
    """
    if power_cmd_sent and was_off_before_cmd:
        return "session"
    if rest_state is not None:
        entry = rest_state.hosts.get(HECATE_HOST)
        if entry is not None and entry.status == "waking" and entry.by == "juniper":
            return "juniper"
        # If Juniper asked to wake hecate and its heartbeat then marked it awake, the latest
        # transition to waking before awake still carries by="juniper".
        for tr in reversed(rest_state.transitions):
            if tr.host != HECATE_HOST:
                continue
            if tr.to_status == "waking" and tr.by == "juniper":
                return "juniper"
            if tr.to_status == "resting":
                break
    return "unknown"


def other_agent_deep_leases(
    pool_state: Optional[Mapping[str, Any]],
    *,
    session_lease_ids: set[str],
) -> list[dict[str, Any]]:
    """Every active lease on ``agent-deep`` that is not this session's, including older ones."""
    if not isinstance(pool_state, Mapping):
        return []
    out: list[dict[str, Any]] = []
    for lease in pool_state.get("leases") or ():
        if not isinstance(lease, Mapping):
            continue
        role = str(lease.get("role") or "").strip()
        work_class = str(lease.get("work_class") or "").strip()
        if role != HECATE_LANE and work_class != HECATE_LANE:
            continue
        status = str(lease.get("status") or "").strip().lower()
        if status not in _ACTIVE_LEASE_STATUSES:
            continue
        lid = str(lease.get("lease_id") or "").strip()
        if lid and lid in session_lease_ids:
            continue
        out.append({
            "lease_id": lid,
            "role": role or work_class,
            "status": status,
            "holder": str(lease.get("holder") or ""),
            "priority": str(lease.get("priority") or ""),
            "created_at": str(lease.get("created_at") or ""),
        })
    return out


ActionKind = Literal[
    "probe_model",
    "dispatch_step",
    "mark_resting",
    "clear_resting",
    "shutdown_hecate",
    "notify_juniper",
]


@dataclass(frozen=True)
class SessionAction:
    kind: ActionKind
    detail: str = ""


@dataclass(frozen=True)
class SessionObservation:
    """All external facts observed on one tick of ``orion-durable-runs``."""

    hecate_heartbeat_at: Optional[datetime] = None
    model_ready: bool = False
    cabinet_temp_c: Optional[float] = None
    cabinet_age_sec: Optional[float] = None
    closet_temp_c: Optional[float] = None
    rest_state: Optional[RestModeStateV1] = None
    pool_state: Optional[Mapping[str, Any]] = None
    hecate_marked_resting: bool = False
    active_step_running: bool = False
    project_status: str = "active"
    plan_has_next_step: bool = True
    # Part 4 only: always False in Part 3.
    power_cmd_sent: bool = False
    was_off_before_cmd: bool = False


def _with_temp_peaks(
    session: OrionProjectSessionV1,
    obs: SessionObservation,
    cfg: HecateSessionConfigV1,
) -> dict[str, Any]:
    """Update peak cabinet temp and closet start/peak temp. Never writes 0 when unread."""
    updates: dict[str, Any] = {}
    cab = _finite(obs.cabinet_temp_c)
    age = _finite(obs.cabinet_age_sec)
    if cab is not None and age is not None and age <= cfg.max_reading_age_sec:
        if session.peak_cabinet_temp_c is None or cab > session.peak_cabinet_temp_c:
            updates["peak_cabinet_temp_c"] = cab
    closet = _finite(obs.closet_temp_c)
    if closet is not None:
        if session.closet_temp_start_c is None:
            updates["closet_temp_start_c"] = closet
        if session.closet_temp_peak_c is None or closet > session.closet_temp_peak_c:
            updates["closet_temp_peak_c"] = closet
    return updates


def advance_session(
    session: OrionProjectSessionV1,
    obs: SessionObservation,
    *,
    now: datetime,
    cfg: HecateSessionConfigV1,
) -> tuple[OrionProjectSessionV1, list[SessionAction]]:
    """Advance one Hecate session by one tick. Pure: returns (new_session, actions)."""
    if session.state == "ended":
        return session, []

    actions: list[SessionAction] = []
    upd: dict[str, Any] = _with_temp_peaks(session, obs, cfg)
    upd["updated_at"] = now

    if session.state == "asked":
        hb = obs.hecate_heartbeat_at
        is_up = hb is not None and (hb >= session.asked_at or (now - hb) < QUIET_AFTER)
        if is_up:
            assert hb is not None
            woke_at = hb if hb >= session.asked_at else now
            woken_by = classify_woken_by(
                obs.rest_state,
                power_cmd_sent=obs.power_cmd_sent,
                was_off_before_cmd=obs.was_off_before_cmd,
            )
            upd.update(
                state="waking",
                woke_at=woke_at,
                woke_source="power_command" if (obs.power_cmd_sent and obs.was_off_before_cmd) else "heartbeat",
                end_by=woke_at + timedelta(minutes=cfg.max_session_minutes),
                woken_by=woken_by,
            )
            if obs.model_ready:
                upd.update(state="running", ready_at=now)
            else:
                actions.append(SessionAction("probe_model", "check agent-deep model readiness"))
            return session.model_copy(update=upd), actions

        if now - session.asked_at >= timedelta(minutes=cfg.wake_grace_minutes):
            upd.update(state="ended", ended_at=now, end_reason="wake_failed")
            actions.append(SessionAction(
                "notify_juniper",
                f"hecate session {session.session_id} for {session.project_id} ended: "
                f"no heartbeat within {cfg.wake_grace_minutes} min",
            ))
            return session.model_copy(update=upd), actions

        return session.model_copy(update=upd), actions

    if session.state == "waking":
        if obs.model_ready:
            upd.update(state="running", ready_at=now)
            return session.model_copy(update=upd), actions
        ref_t = session.woke_at or session.asked_at
        if now - ref_t >= timedelta(minutes=cfg.wake_grace_minutes):
            upd.update(state="ended", ended_at=now, end_reason="wake_failed")
            actions.append(SessionAction(
                "notify_juniper",
                f"hecate session {session.session_id} for {session.project_id} ended: "
                f"agent-deep did not answer within {cfg.wake_grace_minutes} min",
            ))
            return session.model_copy(update=upd), actions
        actions.append(SessionAction("probe_model", "check agent-deep model readiness"))
        return session.model_copy(update=upd), actions

    if session.state == "running":
        heat = check_running_heat(
            temp_c=obs.cabinet_temp_c,
            age_sec=obs.cabinet_age_sec,
            stale_since=session.heat_stale_since,
            now=now,
            cfg=cfg,
        )
        upd["heat_stale_since"] = heat.stale_since
        if heat.verdict is not None:
            upd["heat_verdict"] = heat.verdict.model_dump(mode="json")
        if heat.must_end:
            upd.update(state="closing", closing_at=now, end_reason=heat.end_reason)
            return session.model_copy(update=upd), actions

        if session.end_by is not None and now >= session.end_by:
            upd.update(state="closing", closing_at=now, end_reason="time_limit")
            return session.model_copy(update=upd), actions

        if obs.active_step_running:
            return session.model_copy(update=upd), actions

        if obs.project_status != "active":
            upd.update(state="closing", closing_at=now, end_reason="finished")
            return session.model_copy(update=upd), actions

        if not obs.plan_has_next_step:
            upd.update(state="closing", closing_at=now, end_reason="no_next_step")
            return session.model_copy(update=upd), actions

        woke_ref = session.woke_at or session.asked_at
        step_cutoff = woke_ref + timedelta(minutes=cfg.step_cutoff_minutes)
        if now >= step_cutoff:
            upd.update(state="closing", closing_at=now, end_reason="time_limit")
            return session.model_copy(update=upd), actions

        if heat.allow_new_step:
            actions.append(SessionAction("dispatch_step", f"dispatch next step for {session.project_id}"))
        return session.model_copy(update=upd), actions

    # state == "closing"
    closing_at = session.closing_at or now
    upd["closing_at"] = closing_at
    other = other_agent_deep_leases(obs.pool_state, session_lease_ids=set(session.active_lease_ids))

    if session.woken_by != "session":
        prev_leases = dict(session.leases_seen or {})
        upd.update(
            leases_seen={
                **prev_leases,
                "checked_at": now.isoformat(),
                "decision": "no_shutdown_not_woken_by_session",
                "woken_by": session.woken_by,
                "active_step_running": obs.active_step_running,
                "other_leases": other,
            },
            state="ended",
            ended_at=now,
        )
        still_running_note = (
            " Note: a project step is still finishing on agent-deep — wait for it before powering off."
            if obs.active_step_running
            else ""
        )
        actions.append(SessionAction(
            "notify_juniper",
            f"hecate session {session.session_id} for {session.project_id} ended "
            f"({session.end_reason or 'done'}, steps={session.steps_run}, woken_by={session.woken_by}). "
            f"Hecate was left on for Juniper to power off.{still_running_note}",
        ))
        return session.model_copy(update=upd), actions

    # woken_by == "session" (Part 4 shutdown path, guarded & tested here in Part 3).
    if not obs.hecate_marked_resting:
        actions.append(SessionAction("mark_resting", "mark hecate resting before lease check"))
        return session.model_copy(update=upd), actions

    if obs.active_step_running:
        prev_leases = dict(session.leases_seen or {})
        if now - closing_at >= timedelta(minutes=cfg.close_lease_wait_minutes):
            upd.update(
                leases_seen={
                    **prev_leases,
                    "checked_at": now.isoformat(),
                    "decision": "kept_on_active_step_still_running",
                    "active_step_running": True,
                    "other_leases": other,
                },
                state="ended",
                ended_at=now,
                end_reason="other_lease_kept_on",
            )
            actions.append(SessionAction("clear_resting", "remove resting mark; project step still running"))
            actions.append(SessionAction(
                "notify_juniper",
                f"hecate session {session.session_id} left hecate on: its own project step is still "
                f"running after {cfg.close_lease_wait_minutes} min closing wait.",
            ))
            return session.model_copy(update=upd), actions
        upd["leases_seen"] = {
            **prev_leases,
            "checked_at": now.isoformat(),
            "decision": "waiting_for_active_step",
            "active_step_running": True,
            "other_leases": other,
        }
        return session.model_copy(update=upd), actions

    if obs.pool_state is None:
        # Cannot prove nobody else is using hecate when pool state is unread.
        prev_leases = dict(session.leases_seen or {})
        upd["leases_seen"] = {
            **prev_leases,
            "checked_at": now.isoformat(),
            "decision": "pool_state_unread",
            "other_leases": [],
        }
        if now - closing_at >= timedelta(minutes=cfg.close_lease_wait_minutes):
            actions.append(SessionAction("clear_resting", "pool state unread past close wait; leave hecate on"))
            actions.append(SessionAction(
                "notify_juniper",
                f"hecate session {session.session_id} could not read GPU pool state for "
                f"{cfg.close_lease_wait_minutes} min; hecate stayed on.",
            ))
            upd.update(state="ended", ended_at=now, end_reason="pool_unread_kept_on")
        return session.model_copy(update=upd), actions

    if other:
        prev_leases = dict(session.leases_seen or {})
        if now - closing_at >= timedelta(minutes=cfg.close_lease_wait_minutes):
            upd.update(
                leases_seen={
                    **prev_leases,
                    "checked_at": now.isoformat(),
                    "decision": "kept_on_other_lease",
                    "other_leases": other,
                },
                state="ended",
                ended_at=now,
                end_reason="other_lease_kept_on",
            )
            actions.append(SessionAction("clear_resting", "remove resting mark; another lease still running"))
            actions.append(SessionAction(
                "notify_juniper",
                f"hecate session {session.session_id} left hecate on: "
                f"{len(other)} other lease(s) still running on agent-deep after "
                f"{cfg.close_lease_wait_minutes} min.",
            ))
            return session.model_copy(update=upd), actions

        upd["leases_seen"] = {
            "checked_at": now.isoformat(),
            "decision": "waiting_for_other_lease",
            "other_leases": other,
        }
        return session.model_copy(update=upd), actions

    upd.update(
        leases_seen={
            "checked_at": now.isoformat(),
            "decision": "shutdown_allowed",
            "other_leases": [],
        },
        shutdown_at=now,
        ended_at=now,
        state="ended",
    )
    actions.append(SessionAction("shutdown_hecate", f"shut down hecate for session {session.session_id}"))
    return session.model_copy(update=upd), actions


__all__ = [
    "ActionKind",
    "DEFAULT_CONFIG_PATH",
    "HECATE_HOST",
    "HECATE_LANE",
    "RunningHeatDecision",
    "SessionAction",
    "SessionObservation",
    "advance_session",
    "budget_refusal",
    "check_running_heat",
    "check_start_heat",
    "classify_woken_by",
    "compute_weekly_budget",
    "format_budget_line",
    "is_quiet_hours",
    "load_config",
    "needs_hecate_flag",
    "notify_channels_for",
    "other_agent_deep_leases",
    "plan_has_next_step",
    "resolve_config_path",
    "session_duration_minutes",
    "wake_failed_refusal",
]
