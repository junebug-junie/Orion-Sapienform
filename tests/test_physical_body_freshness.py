"""Freshness rule for PhysicalBodyStateV1 readers (issue #4606)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.embodiment.physical_body_freshness import (
    LIVE_MAX_AGE_S,
    UNREACHABLE_AGE_S,
    classify,
    newer,
    project,
)
from orion.schemas.physical_body import PhysicalBodyLeafV1, PhysicalBodyStateV1

T0 = datetime(2026, 12, 8, 4, 0, tzinfo=timezone.utc)


def _state(at: datetime) -> PhysicalBodyStateV1:
    obs = lambda: PhysicalBodyLeafV1(availability="observed", observed_at=at, source="t", value={"x": 1})
    nf = lambda: PhysicalBodyLeafV1(availability="not_fitted", source="atlas")
    return PhysicalBodyStateV1(
        event_id="e", observed_at=at, control_mode="SAFE_IDLE", command_owner="none",
        pi=obs(), uno=obs(), serial=obs(), motor_driver=obs(), battery=nf(), e_stop=nf(),
    )


def test_never_published_is_not_calm():
    status, age = classify(None, now=T0)
    assert status == "never_published" and age is None
    assert project(None, now=T0)["state"] is None


def test_live_stale_unreachable_boundaries():
    s = _state(T0)
    assert classify(s, now=T0 + timedelta(seconds=LIVE_MAX_AGE_S))[0] == "live"
    assert classify(s, now=T0 + timedelta(seconds=LIVE_MAX_AGE_S + 0.1))[0] == "stale"
    assert classify(s, now=T0 + timedelta(seconds=UNREACHABLE_AGE_S + 0.1))[0] == "unreachable"


def test_project_ages_measured_leaves_keeps_values_and_not_fitted():
    view = project(_state(T0), now=T0 + timedelta(seconds=30))
    st = view["state"]
    assert view["status"] == "stale"
    assert st["uno"]["availability"] == "stale" and st["uno"]["value"] == {"x": 1}
    assert st["battery"]["availability"] == "not_fitted"
    far = project(_state(T0), now=T0 + timedelta(seconds=600))["state"]
    assert far["serial"]["availability"] == "unreachable"


def test_pi_clock_ahead_cannot_keep_silent_body_live():
    ahead = _state(T0 + timedelta(seconds=300))  # Pi clock 5 min fast
    rx = T0
    assert classify(ahead, now=T0 + timedelta(seconds=30), last_received_at=rx)[0] == "stale"
    assert classify(ahead, now=T0 + timedelta(seconds=30))[0] == "live"  # the old, wrong reading


def test_backlog_replay_of_old_state_is_not_live():
    """After an outage the Pi releases queued rows; an hour-old state that
    arrives now must not read live."""
    old = _state(T0)
    now = T0 + timedelta(hours=1)
    assert classify(old, now=now, last_received_at=now)[0] == "unreachable"
    recent = _state(now - timedelta(seconds=2))
    assert classify(recent, now=now, last_received_at=now)[0] == "live"


def test_projection_shows_both_ages_so_clock_offset_is_visible():
    from orion.embodiment.physical_body_freshness import project

    now = T0 + timedelta(seconds=40)
    # Pi clock 40 s behind: observed_at looks 40 s old on arrival.
    out = project(_state(T0), now=now, last_received_at=now)
    assert out["received_age_s"] == 0 and out["observed_age_s"] == 40
    assert out["status"] == "live"  # 40 s - 30 s skew tolerance = 10 s <= 12 s


def test_newer_orders_by_observed_at_not_arrival():
    a, b = _state(T0 + timedelta(seconds=5)), _state(T0)
    assert newer(None, b)
    assert not newer(a, b), "late outbox replay of an older state must not replace a newer one"
    assert newer(b, a)
