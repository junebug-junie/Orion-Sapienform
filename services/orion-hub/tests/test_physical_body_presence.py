"""Hub reader of the physical body channels (issues #4569, #4606)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts import physical_body_presence as pbp

T0 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)


def _leaf(availability: str, at: datetime) -> dict:
    return {
        "availability": availability,
        "observed_at": at.isoformat() if availability == "observed" else None,
        "source": "test",
        "reason": None if availability == "observed" else availability,
    }


def _state(at: datetime, event_id: str = "evt", mode: str = "SAFE_IDLE", owner: str = "none") -> dict:
    return {
        "kind": "physical_body.state.v1",
        "event_id": event_id,
        "observed_at": at.isoformat(),
        "control_mode": mode,
        "command_owner": owner,
        "pi": _leaf("observed", at),
        "uno": _leaf("observed", at),
        "serial": _leaf("observed", at),
        "motor_driver": _leaf("observed", at),
        "battery": _leaf("not_fitted", at),
        "e_stop": _leaf("not_fitted", at),
    }


def _outcome(action_id: str, status: str, reason: str = "r") -> dict:
    out = {
        "action_id": action_id,
        "correlation_id": f"c-{action_id}",
        "status": status,
        "reason": reason,
        "observed_at": T0.isoformat(),
    }
    if status in ("completed", "applied"):
        out["applied_left"] = 120
        out["applied_right"] = 120
    return out


def test_never_published_before_any_state() -> None:
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)
    snap = cache.snapshot(now=T0)
    assert snap["status"] == "never_published"
    assert snap["state"] is None
    assert snap["age_s"] is None
    assert snap["outcomes"] == []
    assert snap["received_count"] == 0


def test_keeps_newest_by_observed_at_when_older_arrives_later() -> None:
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)
    assert cache.ingest_state(_state(T0, "new", mode="RC_CONTROL", owner="physical_rc"))
    # Outbox replay: an older state arrives after the newer one.
    assert cache.ingest_state(_state(T0 - timedelta(seconds=30), "old"))
    assert cache.state is not None and cache.state.event_id == "new"
    snap = cache.snapshot(now=T0 + timedelta(seconds=1))
    assert snap["status"] == "live"
    assert snap["state"]["control_mode"] == "RC_CONTROL"
    assert snap["received_count"] == 2


def test_stale_then_unreachable_as_the_state_ages() -> None:
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)
    cache.ingest_state(_state(T0))
    assert cache.snapshot(now=T0 + timedelta(seconds=5))["status"] == "live"
    stale = cache.snapshot(now=T0 + timedelta(seconds=30))
    assert stale["status"] == "stale"
    assert stale["state"]["uno"]["availability"] == "stale"
    assert stale["state"]["battery"]["availability"] == "not_fitted"
    gone = cache.snapshot(now=T0 + timedelta(seconds=600))
    assert gone["status"] == "unreachable"
    assert gone["state"]["serial"]["availability"] == "unreachable"
    # Last values are kept, not zeroed.
    assert gone["state"]["control_mode"] == "SAFE_IDLE"


def test_invalid_payloads_are_counted_and_dropped() -> None:
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)
    bad = _state(T0)
    bad["control_mode"] = "FLYING"
    assert cache.ingest_state(bad) is False
    assert cache.ingest_state("not a dict") is False
    assert cache.ingest_outcome({"action_id": "a"}) is False
    # completed without applied speeds is not success.
    no_speed = _outcome("a1", "completed")
    no_speed.pop("applied_left")
    no_speed.pop("applied_right")
    assert cache.ingest_outcome(no_speed) is False
    snap = cache.snapshot(now=T0)
    assert snap["status"] == "never_published"
    assert snap["outcomes"] == []
    assert snap["invalid_count"] == 4
    assert snap["received_count"] == 4


def test_outcomes_dedupe_by_action_and_status_newest_first() -> None:
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)
    cache.ingest_outcome(_outcome("a1", "accepted"))
    cache.ingest_outcome(_outcome("a1", "accepted"))  # replay duplicate
    cache.ingest_outcome(_outcome("a1", "completed"))
    cache.ingest_outcome(_outcome("a2", "interrupted_manual_takeover"))
    outs = cache.snapshot(now=T0)["outcomes"]
    assert [(o["action_id"], o["status"]) for o in outs] == [
        ("a2", "interrupted_manual_takeover"),
        ("a1", "completed"),
        ("a1", "accepted"),
    ]


def test_outcome_ring_is_bounded() -> None:
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)
    for i in range(30):
        cache.ingest_outcome(_outcome(f"a{i}", "accepted"))
    outs = cache.snapshot(now=T0)["outcomes"]
    assert len(outs) == pbp.OUTCOME_RING_MAX
    assert outs[0]["action_id"] == "a29"


def test_bus_handler_routes_by_channel_and_counts_bad_envelopes() -> None:
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)

    class _Codec:
        def decode(self, data):
            if data == "garbage":
                return SimpleNamespace(ok=False, envelope=None)
            return SimpleNamespace(ok=True, envelope=SimpleNamespace(kind=data[0], payload=data[1]))

    cache._bus = SimpleNamespace(codec=_Codec())
    cache._handle_message(
        {"channel": pbp.STATE_CHANNEL.encode(), "data": ("physical_body.state.v1", _state(T0))}
    )
    cache._handle_message(
        {"channel": pbp.OUTCOME_CHANNEL, "data": ("physical_body.outcome.v1", _outcome("a1", "rejected"))}
    )
    cache._handle_message({"channel": pbp.STATE_CHANNEL, "data": "garbage"})
    snap = cache.snapshot(now=T0)
    assert snap["status"] == "live"
    assert snap["outcomes"][0]["status"] == "rejected"
    assert snap["invalid_count"] == 1
    assert snap["received_count"] == 3


def test_route_returns_projection(monkeypatch) -> None:
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)
    monkeypatch.setattr(pbp, "physical_body_presence", cache)
    app = FastAPI()
    app.include_router(pbp.router)
    client = TestClient(app)

    body = client.get("/api/physical-body/state").json()
    assert body["status"] == "never_published"
    assert body["state"] is None
    assert body["outcomes"] == []

    now = T0  # same clock as the cache
    cache.ingest_state(_state(now, "evt-live"))
    cache.ingest_outcome(_outcome("a1", "stopped_by_safety"))
    body = client.get("/api/physical-body/state").json()
    assert body["status"] == "live"
    assert body["state"]["event_id"] == "evt-live"
    assert body["live_max_age_s"] == 12.0
    assert body["outcomes"][0]["status"] == "stopped_by_safety"
    assert body["received_count"] == 2
    assert body["invalid_count"] == 0


def test_pi_clock_ahead_does_not_keep_silent_body_live() -> None:
    """Liveness uses the Hub's receive clock, not the Pi's observed_at."""
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)
    assert cache.ingest_state(_state(T0 + timedelta(seconds=600), "fast-clock"))
    assert cache.snapshot(now=T0 + timedelta(seconds=30))["status"] == "stale"


# --- Phase 6 (body car command mode) ------------------------------------------------------------
def test_state_with_an_orion_session_is_kept_and_projected() -> None:
    """The Hub validates state with extra="forbid": it must know orion_session before the runtime sends it."""
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)
    state = _state(T0)
    state["orion_session"] = {
        "lease_id": "session:juniper:abc", "who": "juniper", "status": "live",
        "armed_at": (T0 - timedelta(minutes=1)).isoformat(), "live_at": T0.isoformat(),
        "expires_at": (T0 + timedelta(minutes=14)).isoformat(), "moves_used": 2, "moves_max": 10,
    }
    assert cache.ingest_state(state)
    sess = cache.snapshot(now=T0 + timedelta(seconds=1))["state"]["orion_session"]
    assert (sess["status"], sess["moves_used"], sess["moves_max"]) == ("live", 2, 10)
    assert cache.snapshot(now=T0)["invalid_count"] == 0


def test_the_witness_follow_up_fills_the_row_already_in_the_ring() -> None:
    """The runtime sends the terminal outcome, then the camera witness under the same action_id, status and
    reason. The ring used to drop the second as a repeat, so body.inspect never saw a witness."""
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)
    cache.ingest_outcome(_outcome("orion-1", "completed"))
    follow = {**_outcome("orion-1", "completed"), "witness_reason": "uncalibrated",
              "witness": {"before_sha256": "aa", "after_sha256": "bb"}}
    assert cache.ingest_outcome(follow)
    assert cache.ingest_outcome(_outcome("orion-1", "completed"))  # a late replay of the first row
    outs = cache.snapshot(now=T0)["outcomes"]
    assert len(outs) == 1
    assert outs[0]["witness_reason"] == "uncalibrated" and outs[0]["witness"]["after_sha256"] == "bb"


def test_the_ring_keeps_bulky_phase6_fields_out_of_the_projection() -> None:
    """body.inspect passes the last 3 outcomes into a turn. An RC demonstration's 600 samples and the
    grammar acts stay in the stored row, not in the ring."""
    cache = pbp.PhysicalBodyPresenceCache(clock=lambda: T0)
    demo = {**_outcome("rc-session:juniper:abc-1", "completed", "rc_demonstration"), "source": "rc",
            "demo_kind": "drive", "applied_trace": [[i * 50, 40, 40] for i in range(600)],
            "trace_truncated": False, "human_label": "moved", "label_by": "juniper"}
    assert cache.ingest_outcome(demo)
    row = cache.snapshot(now=T0)["outcomes"][0]
    assert "applied_trace" not in row and "traverse_acts" not in row
    assert row["applied_trace_samples"] == 600 and row["human_label"] == "moved" and row["demo_kind"] == "drive"
    plain = cache.ingest_outcome(_outcome("a9", "accepted")) and cache.snapshot(now=T0)["outcomes"][0]
    assert "applied_trace_samples" not in plain
