"""Gate tests for Hecate project sessions (spec 2026-12-16 section 5, acceptance checks 7, 9, 10)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.projects.hecate_session import (
    DEFAULT_CONFIG_PATH,
    SessionObservation,
    advance_session,
    budget_refusal,
    check_running_heat,
    check_start_heat,
    classify_woken_by,
    compute_weekly_budget,
    format_budget_line,
    is_quiet_hours,
    load_config,
    needs_hecate_flag,
    notify_channels_for,
    other_agent_deep_leases,
    plan_has_next_step,
    resolve_config_path,
    wake_failed_refusal,
)
from orion.rest_mode.state import observe_heartbeats, request_wake, set_status
from orion.schemas.orion_project_session import HecateSessionConfigV1, OrionProjectSessionV1
from orion.schemas.rest_mode import RestModeStateV1

T0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)


def _cfg() -> HecateSessionConfigV1:
    return load_config(DEFAULT_CONFIG_PATH)


def _session(**kw) -> OrionProjectSessionV1:
    base = dict(
        session_id="hsess_000000000001",
        project_id="proj_cd9565849021",
        concern_id="a1b2c3d4e5f60708",
        correlation_id="corr-1",
        state="asked",
        asked_at=T0,
        updated_at=T0,
    )
    base.update(kw)
    return OrionProjectSessionV1(**base)


def test_missing_container_config_path_falls_back_to_the_repo_file():
    missing = "/app/config/projects/hecate_sessions.yaml"
    assert resolve_config_path(missing) == DEFAULT_CONFIG_PATH
    cfg = load_config(missing)
    assert cfg.max_sessions_per_window == 3


def test_a_missing_custom_config_path_still_fails():
    missing = "/tmp/hecate_sessions_does_not_exist.yaml"
    with pytest.raises(FileNotFoundError, match="hecate_sessions_does_not_exist"):
        resolve_config_path(missing)


def test_real_config_file_matches_spec_limits():
    cfg = _cfg()
    assert cfg.max_sessions_per_window == 3
    assert cfg.window_days == 7
    assert cfg.max_session_minutes == 180
    assert cfg.step_cutoff_minutes == 150
    assert cfg.close_lease_wait_minutes == 15
    assert cfg.max_reading_age_sec == 300.0
    assert cfg.hot_c == 32.0
    assert cfg.hot_rearm_c == 30.5
    assert cfg.critical_c == 34.0
    assert cfg.heat_stale_end_minutes == 15


def test_needs_hecate_flag():
    assert needs_hecate_flag("yes — needs 70B reasoning") is True
    assert needs_hecate_flag("yes — circe is not big enough") is True
    assert needs_hecate_flag("70B model for multi-file synthesis") is True
    assert needs_hecate_flag("needs hecate for long synthesis") is True
    assert needs_hecate_flag("now needs hecate") is True
    assert needs_hecate_flag("note: needs 70B on hecate") is True
    assert needs_hecate_flag("no") is False
    assert needs_hecate_flag("No — small scripts only") is False
    assert needs_hecate_flag("none") is False
    assert needs_hecate_flag("not needed for this") is False
    assert needs_hecate_flag("not now") is False
    assert needs_hecate_flag("maybe later") is False
    assert needs_hecate_flag("probably not") is False
    assert needs_hecate_flag("unsure") is False
    assert needs_hecate_flag("local agent is fine") is False
    assert needs_hecate_flag("we do not need hecate") is False
    assert needs_hecate_flag("") is False
    assert needs_hecate_flag(None) is False


def test_plan_has_next_step():
    assert plan_has_next_step(None) is True
    assert plan_has_next_step("") is True
    assert plan_has_next_step("# Plan\n## Next step\nAdd the parser tests\n") is True
    assert plan_has_next_step("# Plan\n## Next steps\n- Add the parser tests\n") is True
    assert plan_has_next_step("# Plan\n## Next step: Add the parser tests\n") is True
    assert plan_has_next_step("# Plan\n## Next step: none\n") is False
    assert plan_has_next_step("# Plan\n## Next step\n`none`\n") is False
    assert plan_has_next_step("# Plan\n## Next step\nnone.\n") is False
    assert plan_has_next_step("# Plan\n## Next step\n(none)\n## Open questions\nfoo\n") is False
    assert plan_has_next_step("# Plan\n## Next steps\nnone\n## Open questions\nfoo\n") is False
    assert plan_has_next_step("# Plan\n## Next step\n- done\n") is False
    assert plan_has_next_step("# Plan\n## Next step\n\n## Done\nAll done\n") is False


def test_closing_never_shuts_down_while_own_step_is_still_running():
    cfg = _cfg()
    s = _session(
        state="closing",
        asked_at=T0,
        woke_at=T0,
        ready_at=T0 + 2 * MIN,
        closing_at=T0 + 180 * MIN,
        woken_by="session",
        end_reason="time_limit",
    )
    # Marked resting, no other leases, but our own step is still running -> must NOT shut down.
    s1, actions1 = advance_session(
        s,
        SessionObservation(
            hecate_marked_resting=True,
            pool_state={"leases": []},
            active_step_running=True,
        ),
        now=T0 + 185 * MIN,
        cfg=cfg,
    )
    assert s1.state == "closing"
    assert [a.kind for a in actions1] == []
    assert (s1.leases_seen or {}).get("decision") == "waiting_for_active_step"

    # Past the 15-minute close grace with own step still running -> leave hecate on, clear resting, notify Juniper.
    s2, actions2 = advance_session(
        s1,
        SessionObservation(
            hecate_marked_resting=True,
            pool_state={"leases": []},
            active_step_running=True,
        ),
        now=T0 + 195 * MIN,
        cfg=cfg,
    )
    assert s2.state == "ended"
    assert s2.shutdown_at is None
    assert "shutdown_hecate" not in [a.kind for a in actions2]
    assert "clear_resting" in [a.kind for a in actions2]
    assert "notify_juniper" in [a.kind for a in actions2]


def test_wake_failed_before_ready_does_not_burn_weekly_budget():
    cfg = _cfg()
    wake_failed = _session(
        session_id="hsess_wakefail0001",
        state="ended",
        asked_at=T0 - timedelta(hours=2),
        woke_at=None,
        ready_at=None,
        ended_at=T0 - timedelta(hours=1, minutes=40),
        end_reason="wake_failed",
    )
    other_lease = _session(
        session_id="hsess_otherlease01",
        state="ended",
        asked_at=T0 - timedelta(days=1),
        woke_at=T0 - timedelta(days=1),
        ready_at=T0 - timedelta(days=1) + timedelta(minutes=2),
        ended_at=T0 - timedelta(days=1) + timedelta(minutes=60),
        end_reason="other_lease_kept_on",
    )
    pool_unread = _session(
        session_id="hsess_poolunread01",
        state="ended",
        asked_at=T0 - timedelta(days=2),
        woke_at=T0 - timedelta(days=2),
        ready_at=T0 - timedelta(days=2) + timedelta(minutes=2),
        ended_at=T0 - timedelta(days=2) + timedelta(minutes=45),
        end_reason="pool_unread_kept_on",
    )
    budget = compute_weekly_budget([wake_failed, other_lease, pool_unread], now=T0, cfg=cfg)
    assert budget.sessions_used == 2
    assert budget.sessions_left == 1
    assert budget.minutes_used == pytest.approx(105.0)


def test_quiet_hours_and_wake_failed_cooldown_bound_juniper_emails():
    cfg = _cfg()
    # 2026-12-20 06:00 UTC = 23:00 MST (America/Denver) -> quiet hours.
    night = datetime(2026, 12, 20, 6, 0, tzinfo=timezone.utc)
    # 2026-12-20 18:00 UTC = 11:00 MST (America/Denver) -> daytime.
    day = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    assert is_quiet_hours(night, cfg) is True
    assert notify_channels_for(night, cfg) == ["in_app"]
    assert is_quiet_hours(day, cfg) is False
    assert notify_channels_for(day, cfg) == ["in_app", "email"]

    wf = _session(
        session_id="hsess_wf0000000001",
        concern_id="c_same",
        state="ended",
        asked_at=day - timedelta(minutes=30),
        ended_at=day - timedelta(minutes=10),
        end_reason="wake_failed",
    )
    # Same concern is always refused even after cooldown.
    r_same = wake_failed_refusal([wf], concern_id="c_same", now=day + timedelta(hours=12), cfg=cfg)
    assert r_same is not None and "c_same" in r_same
    # Different concern inside 360-minute cooldown is refused.
    r_cool = wake_failed_refusal([wf], concern_id="c_other", now=day, cfg=cfg)
    assert r_cool is not None and "360 min" in r_cool
    # Different concern after 360-minute cooldown is allowed again.
    assert wake_failed_refusal([wf], concern_id="c_other", now=day + timedelta(hours=7), cfg=cfg) is None


# --- Acceptance check 7: 4th session in 7 days refused; 180 min end; survives restart; other lease wins ---

def test_fourth_session_in_7_days_is_refused_with_exact_number():
    cfg = _cfg()
    sessions = [
        _session(
            session_id=f"hsess_00000000000{i}",
            state="ended",
            asked_at=T0 - timedelta(days=i),
            woke_at=T0 - timedelta(days=i),
            ended_at=T0 - timedelta(days=i) + timedelta(minutes=60),
            end_reason="finished",
        )
        for i in (1, 3, 6)
    ]
    budget = compute_weekly_budget(sessions, now=T0, cfg=cfg)
    assert budget.sessions_used == 3
    assert budget.sessions_left == 0
    assert budget.minutes_used == 180.0
    refusal = budget_refusal(budget, cfg)
    assert refusal is not None
    assert "3/3" in refusal
    assert "7 days" in refusal
    assert "0 of 3 sessions" in format_budget_line(budget)

    # A session older than 7 days falls out of the window.
    old = _session(
        session_id="hsess_old000000001",
        state="ended",
        asked_at=T0 - timedelta(days=8),
        woke_at=T0 - timedelta(days=8),
        ended_at=T0 - timedelta(days=8) + timedelta(minutes=120),
        end_reason="finished",
    )
    b2 = compute_weekly_budget([old, *sessions[:2]], now=T0, cfg=cfg)
    assert b2.sessions_used == 2
    assert b2.sessions_left == 1
    assert budget_refusal(b2, cfg) is None


def test_session_stops_new_steps_at_150_min_and_ends_at_180_min_across_restarts():
    cfg = _cfg()
    # Wake + ready at T0.
    s = _session(state="running", asked_at=T0, woke_at=T0, ready_at=T0, end_by=T0 + 180 * MIN, woken_by="juniper")
    # At minute 149: new step dispatched.
    s1, actions = advance_session(
        s,
        SessionObservation(cabinet_temp_c=27.0, cabinet_age_sec=10.0, active_step_running=False),
        now=T0 + 149 * MIN,
        cfg=cfg,
    )
    assert [a.kind for a in actions] == ["dispatch_step"]
    assert s1.state == "running"

    # Simulate durable-runs restart: reload session purely from serialized JSON.
    reloaded = OrionProjectSessionV1.model_validate_json(s1.model_dump_json())

    # At minute 150 with no active step: no new step starts, moves to closing.
    s2, actions = advance_session(
        reloaded,
        SessionObservation(cabinet_temp_c=27.5, cabinet_age_sec=10.0, active_step_running=False),
        now=T0 + 150 * MIN,
        cfg=cfg,
    )
    assert s2.state == "closing"
    assert s2.end_reason == "time_limit"
    assert actions == []

    # If a step was still running at minute 150, it is allowed to finish until minute 180.
    s_busy, actions = advance_session(
        reloaded,
        SessionObservation(cabinet_temp_c=27.5, cabinet_age_sec=10.0, active_step_running=True),
        now=T0 + 160 * MIN,
        cfg=cfg,
    )
    assert s_busy.state == "running"
    assert actions == []

    # At minute 180, even with an active step, the session moves to closing.
    s_end, _ = advance_session(
        s_busy,
        SessionObservation(cabinet_temp_c=27.5, cabinet_age_sec=10.0, active_step_running=True),
        now=T0 + 180 * MIN,
        cfg=cfg,
    )
    assert s_end.state == "closing"
    assert s_end.end_reason == "time_limit"


def test_other_lease_on_agent_deep_keeps_hecate_on_past_180_min_and_survives_restart():
    cfg = _cfg()
    closing_at = T0 + 175 * MIN
    s = _session(
        state="closing",
        asked_at=T0,
        woke_at=T0,
        ready_at=T0,
        end_by=T0 + 180 * MIN,
        closing_at=closing_at,
        woken_by="session",
        active_lease_ids=["lease-ours"],
        end_reason="time_limit",
    )
    pool_with_other = {
        "leases": [
            {"lease_id": "lease-ours", "role": "agent-deep", "status": "granted", "holder": "durable:run-1"},
            {"lease_id": "lease-juniper", "role": "agent-deep", "status": "granted", "holder": "hub:chat",
             "created_at": (T0 - 10 * MIN).isoformat()},
        ]
    }
    # First tick in closing: marks hecate resting.
    s1, a1 = advance_session(
        s,
        SessionObservation(pool_state=pool_with_other, hecate_marked_resting=False),
        now=T0 + 176 * MIN,
        cfg=cfg,
    )
    assert [a.kind for a in a1] == ["mark_resting"]
    assert s1.state == "closing"

    # Restart durable-runs during closing: closing_at is preserved in DB.
    reloaded = OrionProjectSessionV1.model_validate_json(s1.model_dump_json())

    # Past minute 180 (at minute 185, 10 min into closing): other lease still running -> hecate stays on!
    s2, a2 = advance_session(
        reloaded,
        SessionObservation(pool_state=pool_with_other, hecate_marked_resting=True),
        now=T0 + 185 * MIN,
        cfg=cfg,
    )
    assert s2.state == "closing"
    assert s2.shutdown_at is None
    assert "shutdown_hecate" not in [a.kind for a in a2]
    assert s2.leases_seen["decision"] == "waiting_for_other_lease"
    assert [l["lease_id"] for l in s2.leases_seen["other_leases"]] == ["lease-juniper"]

    # After 15 min in closing (at minute 190): hecate stays on, resting mark removed, Juniper told.
    s3, a3 = advance_session(
        s2,
        SessionObservation(pool_state=pool_with_other, hecate_marked_resting=True),
        now=closing_at + 15 * MIN,
        cfg=cfg,
    )
    assert s3.state == "ended"
    assert s3.shutdown_at is None
    assert s3.end_reason == "other_lease_kept_on"
    assert s3.leases_seen["decision"] == "kept_on_other_lease"
    assert [a.kind for a in a3] == ["clear_resting", "notify_juniper"]


# --- Acceptance check 9: never shut down unless woken_by == "session" ---

@pytest.mark.parametrize("woken_by", ["juniper", "unknown"])
def test_never_shuts_down_when_woken_by_juniper_or_unknown(woken_by: str):
    cfg = _cfg()
    s = _session(
        state="closing",
        asked_at=T0,
        woke_at=T0,
        ready_at=T0,
        end_by=T0 + 180 * MIN,
        closing_at=T0 + 60 * MIN,
        woken_by=woken_by,
        end_reason="no_next_step",
    )
    s_end, actions = advance_session(
        s,
        SessionObservation(pool_state={"leases": []}, hecate_marked_resting=False),
        now=T0 + 61 * MIN,
        cfg=cfg,
    )
    assert s_end.state == "ended"
    assert s_end.shutdown_at is None
    assert [a.kind for a in actions] == ["notify_juniper"]
    assert s_end.leases_seen["decision"] == "no_shutdown_not_woken_by_session"


def test_classify_woken_by_covers_juniper_unknown_and_already_on():
    # Juniper's wake request in rest mode -> "juniper"
    st = set_status(RestModeStateV1(), "hecate", "resting", now=T0, by="juniper")
    st = request_wake(st, "hecate", now=T0 + 5 * MIN, by="juniper")
    assert classify_woken_by(st, power_cmd_sent=False, was_off_before_cmd=False) == "juniper"

    # After heartbeat wakes it, transition history still attributes wake to juniper.
    st_awake = observe_heartbeats(st, {"hecate": T0 + 7 * MIN}, now=T0 + 7 * MIN)
    assert classify_woken_by(st_awake, power_cmd_sent=False, was_off_before_cmd=False) == "juniper"

    # No rest wake record -> "unknown"
    assert classify_woken_by(RestModeStateV1(), power_cmd_sent=False, was_off_before_cmd=False) == "unknown"

    # Power command sent when hecate was ALREADY ON -> NOT "session"!
    assert classify_woken_by(RestModeStateV1(), power_cmd_sent=True, was_off_before_cmd=False) == "unknown"

    # Only when board said off just before our own power command -> "session"
    assert classify_woken_by(RestModeStateV1(), power_cmd_sent=True, was_off_before_cmd=True) == "session"


# --- Acceptance check 10: no fresh cabinet reading refuses start, stops new step, ends after 15 min ---

def test_start_heat_refuses_missing_stale_unknown_age_and_hot_with_hysteresis():
    cfg = _cfg()
    # Missing reading -> refused, degraded=True
    ok, v = check_start_heat(temp_c=None, age_sec=None, now=T0, cfg=cfg)
    assert not ok and v.degraded and v.state == "unknown"

    # Unknown age -> refused, degraded=True
    ok, v = check_start_heat(temp_c=26.0, age_sec=None, now=T0, cfg=cfg)
    assert not ok and v.degraded and v.reason == "cabinet_reading_age_unknown"

    # Stale > 300s -> refused, degraded=True
    ok, v = check_start_heat(temp_c=26.0, age_sec=301.0, now=T0, cfg=cfg)
    assert not ok and v.degraded and "301s" in v.reason

    # Hot at 32.0 C -> refused
    ok, v = check_start_heat(temp_c=32.0, age_sec=10.0, now=T0, cfg=cfg)
    assert not ok and not v.degraded and v.state == "hot"

    # Hysteresis: 31.0 C after hot stays refused until <= 30.5 C
    ok, v = check_start_heat(temp_c=31.0, age_sec=10.0, previous_state="hot", now=T0, cfg=cfg)
    assert not ok and v.state == "hot"

    # Cooled to 30.5 C -> allowed!
    ok, v = check_start_heat(temp_c=30.5, age_sec=10.0, previous_state="hot", now=T0, cfg=cfg)
    assert ok and v.state != "hot"


def test_running_session_missing_reading_blocks_new_steps_and_ends_after_15_min():
    cfg = _cfg()
    s = _session(state="running", asked_at=T0, woke_at=T0, ready_at=T0, end_by=T0 + 180 * MIN, woken_by="juniper")

    # Minute 10: no reading -> no new step, heat_stale_since stamped, peak stays None (never 0)
    s1, a1 = advance_session(
        s,
        SessionObservation(cabinet_temp_c=None, cabinet_age_sec=None, active_step_running=False),
        now=T0 + 10 * MIN,
        cfg=cfg,
    )
    assert s1.state == "running"
    assert a1 == []
    assert s1.heat_stale_since == T0 + 10 * MIN
    assert s1.peak_cabinet_temp_c is None
    assert s1.heat_verdict["degraded"] is True

    # Minute 24 (14 min stale): still no new step, not ended yet.
    s2, a2 = advance_session(
        s1,
        SessionObservation(cabinet_temp_c=28.0, cabinet_age_sec=400.0, active_step_running=False),
        now=T0 + 24 * MIN,
        cfg=cfg,
    )
    assert s2.state == "running"
    assert a2 == []

    # Minute 25 (15 min stale): ends session (moves to closing with heat_stale).
    s3, _ = advance_session(
        s2,
        SessionObservation(cabinet_temp_c=None, cabinet_age_sec=None, active_step_running=False),
        now=T0 + 25 * MIN,
        cfg=cfg,
    )
    assert s3.state == "closing"
    assert s3.end_reason == "heat_stale"
    assert s3.peak_cabinet_temp_c is None


def test_running_session_ends_at_34c_critical_and_tracks_peaks():
    cfg = _cfg()
    s = _session(state="running", asked_at=T0, woke_at=T0, ready_at=T0, end_by=T0 + 180 * MIN, woken_by="juniper")
    s1, a1 = advance_session(
        s,
        SessionObservation(cabinet_temp_c=31.2, cabinet_age_sec=20.0, closet_temp_c=29.5, active_step_running=False),
        now=T0 + 5 * MIN,
        cfg=cfg,
    )
    assert s1.peak_cabinet_temp_c == 31.2
    assert s1.closet_temp_start_c == 29.5
    assert s1.closet_temp_peak_c == 29.5
    assert [a.kind for a in a1] == ["dispatch_step"]

    s2, _ = advance_session(
        s1,
        SessionObservation(cabinet_temp_c=34.0, cabinet_age_sec=15.0, closet_temp_c=33.8, active_step_running=True),
        now=T0 + 20 * MIN,
        cfg=cfg,
    )
    assert s2.state == "closing"
    assert s2.end_reason == "heat_critical"
    assert s2.peak_cabinet_temp_c == 34.0
    assert s2.closet_temp_start_c == 29.5
    assert s2.closet_temp_peak_c == 33.8
    assert s2.heat_verdict["state"] == "critical"
