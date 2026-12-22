"""body.inspect (body car Phase 3 spec §3.4, acceptance check 3)."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone

from orion.embodiment import body_inspect as bi
from orion.embodiment import physical_body_freshness as freshness
from orion.schemas.physical_body import PhysicalBodyStateV1

HUB = "http://hub:8080"
T0 = datetime(2026, 12, 8, 20, 0, tzinfo=timezone.utc)


def _leaf(avail, at=T0, **kw):
    d = {"availability": avail, "source": "test", **kw}
    if avail in ("observed", "stale", "unreachable"):
        d["observed_at"] = at
    return d


def _state() -> PhysicalBodyStateV1:
    return PhysicalBodyStateV1(
        event_id="pbs-1",
        observed_at=T0,
        control_mode="RC_CONTROL",
        command_owner="physical_rc",
        pi=_leaf("observed"),
        uno=_leaf("observed"),
        serial=_leaf("observed"),
        motor_driver=_leaf("observed"),
        battery=_leaf("not_fitted"),
        e_stop=_leaf("not_fitted"),
    )


def _projection(age_s: float) -> dict:
    now = T0 + timedelta(seconds=age_s)
    out = freshness.project(_state(), now=now, last_received_at=T0)
    out["outcomes"] = [
        {"action_id": f"a{i}", "status": "completed", "reason": "ttl"} for i in range(5)
    ]
    out["invalid_count"] = 0
    out["received_count"] = 9
    return out


def test_fields_pass_through_unchanged():
    proj = _projection(3.0)
    before = copy.deepcopy(proj)
    out = bi.build_result(proj, hub_base_url=HUB)
    assert proj == before  # input not mutated
    assert out["status"] == proj["status"] == "live"
    for k in ("age_s", "observed_age_s", "received_age_s"):
        assert out[k] == proj[k]
    assert out["control_mode"] == "RC_CONTROL" and out["command_owner"] == "physical_rc"
    for name in ("pi", "uno", "serial", "motor_driver", "battery", "e_stop"):
        assert out["leaves"][name] == proj["state"][name]
    assert out["outcomes"] == proj["outcomes"][:3]
    assert out["frame"] is None


def test_unreachable_summary_is_deterministic():
    out = bi.build_result(_projection(85.0), hub_base_url=HUB)
    assert out["status"] == "unreachable"
    assert out["summary"].startswith("body unreachable, last seen 85 s ago; mode RC_CONTROL owner physical_rc")
    assert "battery not fitted" in out["summary"] and "e_stop not fitted" in out["summary"]
    assert "uno unreachable" in out["summary"]
    assert out["summary"] == bi.build_result(_projection(85.0), hub_base_url=HUB)["summary"]


def test_hub_failure_is_hub_unreachable_never_live():
    def boom(url, timeout):
        raise OSError("connection refused")

    out = bi.inspect(hub_base_url=HUB, look=True, get=boom)
    assert out["status"] == "hub_unreachable"
    assert "connection refused" in out["reason"]
    assert out["leaves"] == {} and out["outcomes"] == []
    assert out["summary"] == "hub unreachable, body state unknown"


def test_never_published_reads_as_never_published():
    proj = freshness.project(None, now=T0)
    proj["outcomes"] = []
    out = bi.build_result(proj, hub_base_url=HUB)
    assert out["status"] == "never_published" and out["leaves"] == {}
    assert out["summary"] == "body never published since the Hub started"


def test_look_adds_the_body_frame_pointer():
    calls = []
    sha = "b" * 64

    def get(url, timeout):
        calls.append(url)
        if url.endswith(bi.STATE_PATH):
            return _projection(2.0)
        return {"available": True, "stream_id": "orion-body", "sha256": sha, "frame_id": sha,
                "age_sec": 4.2, "stale": False}

    out = bi.inspect(hub_base_url=HUB + "/", look=True, get=get)
    assert calls == [f"{HUB}/api/physical-body/state", f"{HUB}/api/vision/frames/latest?stream_id=orion-body"]
    assert out["frame"]["sha256"] == sha
    assert out["frame"]["url"] == f"{HUB}/api/vision/frames/latest/image?stream_id=orion-body"
    assert out["summary"].endswith("camera frame 4 s old")


def test_look_frame_failure_keeps_body_status():
    def get(url, timeout):
        if url.endswith(bi.STATE_PATH):
            return _projection(2.0)
        raise TimeoutError("slow")

    out = bi.inspect(hub_base_url=HUB, look=True, get=get)
    assert out["status"] == "live"
    assert out["frame"]["available"] is False and "slow" in out["frame"]["reason"]


def test_no_frame_yet_is_said_plainly():
    out = bi.build_result(_projection(2.0), hub_base_url=HUB, look=True,
                          frame_meta={"available": False, "reason": "no_frame_seen_yet"})
    assert out["summary"].endswith("no camera frame (no_frame_seen_yet)")


def test_parse_look():
    assert bi.parse_look(True) and bi.parse_look("true") and bi.parse_look("1")
    assert not bi.parse_look(None) and not bi.parse_look("false") and not bi.parse_look(False)


# --- Phase 6: the session lease shows in the read ------------------------------------------------
def _proj_with_session(body="live", **session):
    base = {"lease_id": "session:juniper:abc", "who": "juniper", "status": "live", "moves_used": 3,
            "moves_max": 10, "ended_reason": None}
    return {"status": body, "age_s": 1.0, "observed_age_s": 1.0, "received_age_s": 1.0,
            "state": {"control_mode": "SAFE_IDLE", "command_owner": "none", "orion_session": {**base, **session}},
            "outcomes": []}


def test_a_live_session_shows_moves_left():
    from orion.embodiment import body_inspect as bi

    out = bi.build_result(_proj_with_session(), hub_base_url="http://hub")
    assert out["session"]["lease_id"] == "session:juniper:abc"
    assert "session live, 7 moves left" in out["summary"]


def test_an_ended_session_says_why_and_a_stale_body_never_reads_live():
    from orion.embodiment import body_inspect as bi

    ended = bi.build_result(_proj_with_session(status="ended", ended_reason="rc_takeover"), hub_base_url="http://hub")
    assert "session ended (rc_takeover)" in ended["summary"]
    stale = bi.build_result(_proj_with_session(body="stale"), hub_base_url="http://hub")
    assert "session unknown (body state not live)" in stale["summary"] and "session live" not in stale["summary"]
    pending = bi.build_result(_proj_with_session(status="pending_rc_proof"), hub_base_url="http://hub")
    assert "session waiting for RC proof" in pending["summary"]


def test_no_session_adds_no_words():
    from orion.embodiment import body_inspect as bi

    proj = _proj_with_session()
    proj["state"]["orion_session"] = None
    out = bi.build_result(proj, hub_base_url="http://hub")
    assert out["session"] is None and "session" not in out["summary"]
    assert bi.build_result(None, hub_base_url="http://hub", hub_error="x")["session"] is None
