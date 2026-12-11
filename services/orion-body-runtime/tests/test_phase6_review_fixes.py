"""Regression tests for the Phase 6 code review of the Pi runtime (2026-12-10).

Each test replays one reviewed break through the same loop the daemon runs: Runtime + the REAL firmware core
(obp_sim) + a fake clock.
"""

from __future__ import annotations

import pytest

from app.bus import decode_action_request
from app.motion_gate import MotionRequest
from app.session import SessionConfig
from p6 import Rig
from sim import build_sim


@pytest.fixture(scope="session")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim_p6_review"))


@pytest.fixture
def rig(sim_exe):
    r = Rig(sim_exe)
    yield r
    r.kill()


def lone_surrogate_request(rig: Rig, lease_id: str, field: str = "action_id") -> bytes:
    """A request whose text holds half of a UTF-16 pair, as a JSON escape. json.loads accepts it, pydantic
    accepts it as a str, and SQLite then raises UnicodeEncodeError on it."""
    raw = rig.wire(lease_id, action_id="AAAA", why="BBBB").decode()
    esc = chr(92) + "ud800"
    marker = '"AAAA"' if field == "action_id" else '"BBBB"'
    assert marker in raw
    return raw.replace(marker, '"x' + esc + 'y"').encode()


def daemon_step(rt):
    """What run_forever does around one step: an exception fails the command in flight."""
    try:
        rt.step(read_timeout=0)
        return None
    except Exception as exc:  # noqa: BLE001
        if rt.pending:
            rt._finish("failed", f"runtime_error: {type(exc).__name__}")
        return exc


# ------------------------------------------------------------------ 1. one bad bus message
@pytest.mark.parametrize("field", ["action_id", "why"])
def test_a_request_with_unstorable_text_is_dropped_and_the_move_in_flight_and_session_live_on(rig, field):
    ls = rig.go_live()
    verdict, action_id = rig.ask(ls.lease_id, duration_ms=1000)
    assert verdict == "admitted"
    rig.run(0.2)
    assert rig.rt.pending is not None
    rig.rt.enqueue_action_request(lone_surrogate_request(rig, ls.lease_id, field))
    rig.clock.advance(0.05)
    assert daemon_step(rig.rt) is None, "the bad message must not leave step()"
    assert rig.rt.pending is not None and ls.status == "live"
    rig.finish_move()
    statuses = [o["status"] for o in rig.outcomes(action_id)]
    assert statuses[-1] == "completed" and "failed" not in statuses
    assert ls.status == "live"
    answered = {o["action_id"] for o in rig.outcomes() if o["source"] == "orion"}
    assert answered == {action_id}, "the bad one got no answer"


def test_a_bad_bus_message_does_not_fail_an_attended_nudge(rig):
    rig.boot()
    done = []
    adm = rig.rt.request_motion(MotionRequest(source="attended_operator", action_id="n1", left=40, right=40,
                                              ttl_ms=800, correlation_id="c1", who="j", i_am_present=True),
                                on_done=done.append)
    assert adm.ok
    rig.run(0.2)
    rig.rt.enqueue_action_request(lone_surrogate_request(rig, "no-such-lease"))
    rig.clock.advance(0.05)
    assert daemon_step(rig.rt) is None
    rig.run(1.5)
    assert done and done[0]["status"] == "completed"


def test_a_handler_that_raises_is_counted_and_the_rest_of_the_step_still_runs(rig):
    """Belt and braces: whatever the handler raises, the drain drops that one message and goes on."""
    ls = rig.go_live()
    real, seen = rig.rt._handle_action_request, []

    def boom(raw):
        seen.append(raw)
        if len(seen) == 1:
            raise RuntimeError("anything")
        return real(raw)

    rig.rt._handle_action_request = boom
    rig.rt.enqueue_action_request(b"first")
    rig.rt.enqueue_action_request(rig.wire(ls.lease_id, action_id="orion-second"))
    rig.clock.advance(0.05)
    rig.rt.step(read_timeout=0)
    assert rig.rt.requests_bad == 1 and len(seen) == 2
    assert rig.rt.pending is not None and rig.rt.pending.req.action_id == "orion-second"


def test_a_deeply_nested_request_is_not_a_request():
    raw = b'{"payload": {"a": ' + b"[" * 200000 + b"]" * 200000 + b"}}"
    assert decode_action_request(raw) == (None, None)


# ------------------------------------------------------------------ 2. --end stops Orion's move
def test_operator_end_stops_an_orion_move_in_flight(rig):
    ls = rig.go_live()
    verdict, action_id = rig.ask(ls.lease_id, duration_ms=1000)
    assert verdict == "admitted"
    rig.run(0.2)
    assert rig.rt.tracker.telemetry.mode == "pi", "the move is running"
    written = len(rig.tr.raw_written)
    res = rig.rt._session_op("end", {"who": "juniper"})
    assert res["status"] == "ok" and res["ended_reason"] == "ended_by_operator"
    assert rig.rt.pending is None
    assert any(line.startswith("s") for line in rig.tr.raw_written[written:]), rig.tr.raw_written[written:]
    rig.run(0.15)
    t = rig.rt.tracker.telemetry
    assert (t.mode, t.left, t.right) == ("stop", 0, 0), "the wheels stop with the session, not at the TTL"
    last = rig.outcomes(action_id)[-1]
    assert (last["status"], last["reason"]) == ("failed", "session_ended_by_operator")
    # The first reason stands: the stopped move does not turn the end into trouble:failed.
    assert (ls.status, ls.ended_reason) == ("ended", "ended_by_operator")
    assert [s["change_to"] for s in rig.session_ended_rows()] == ["ended_by_operator"]


def test_operator_end_leaves_an_attended_nudge_alone(rig):
    """A nudge is Juniper's own command with its own presence flag; ending the session does not fail it."""
    ls = rig.go_live()
    done = []
    adm = rig.rt.request_motion(MotionRequest(source="attended_operator", action_id="n2", left=40, right=40,
                                              ttl_ms=600, correlation_id="c2", who="j", i_am_present=True),
                                on_done=done.append)
    assert adm.ok
    rig.run(0.1)
    assert rig.rt._session_op("end", {})["status"] == "ok"
    rig.run(1.5)
    assert done and done[0]["status"] == "completed" and ls.ended_reason == "ended_by_operator"


def test_arm_is_refused_while_a_command_is_in_flight(rig):
    ls = rig.go_live(minutes=1)
    rig.run(60 - (rig.clock.mono() - ls.armed_mono) - 0.3)
    verdict, action_id = rig.ask(ls.lease_id, duration_ms=1000)
    assert verdict == "admitted"
    rig.run(0.2)
    rig.rt.end_session("expired")  # any end that leaves the move running to its own outcome
    assert rig.rt.pending is not None
    assert rig.arm() == {"status": "rejected", "reason": "command_in_flight"}
    rig.finish_move()
    assert rig.arm()["status"] == "ok"


# ------------------------------------------------------------------ 3. arm while the sticks are held
def test_arm_is_refused_while_an_older_rc_drive_is_still_open(rig):
    first = rig.go_live()
    rig.tr.set_rc(0, 60)
    rig.run(0.3)
    assert rig.rt.demo is not None
    rig.rt.end_session("ended_by_operator")
    assert rig.arm() == {"status": "rejected", "reason": "rc_sticks_in_use"}
    rig.tr.set_rc(0, 0)
    rig.run(0.2)
    assert rig.rt.demo is None
    second = rig.arm()
    assert second["status"] == "ok"
    rig.rc_drive()
    assert rig.rt.lease.status == "live"
    rc_rows = {(o["demo_kind"], o["orion_session_id"]) for o in rig.outcomes() if o["source"] == "rc"}
    # The held drive stays with the first lease; the new lease has its own arm_proof row.
    assert ("drive", first.lease_id) in rc_rows and ("arm_proof", second["lease_id"]) in rc_rows
    assert ("drive", second["lease_id"]) not in rc_rows


# ------------------------------------------------------------------ 4. env numbers
@pytest.mark.parametrize("raw", ["inf", "-inf", "nan", "1e400", "0.5", "0"])
def test_a_limit_that_is_not_a_usable_whole_number_falls_back_to_the_default_and_says_so(raw):
    logs: list[str] = []
    cfg = SessionConfig.from_env({"ORION_BODY_SESSION_MAX_MIN": raw, "ORION_BODY_SESSION_MAX_MOVES": raw,
                                  "ORION_BODY_RC_FRESH_S": "inf", "ORION_BODY_SESSION_IDLE_S": "nan"},
                                 log=logs.append)
    assert (cfg.max_minutes, cfg.max_moves) == (30, 20)
    assert (cfg.idle_s, cfg.rc_fresh_s) == (300.0, 300.0)
    for key in ("ORION_BODY_SESSION_MAX_MIN", "ORION_BODY_SESSION_MAX_MOVES", "ORION_BODY_RC_FRESH_S",
                "ORION_BODY_SESSION_IDLE_S"):
        assert any(key in m for m in logs), key


def test_a_fractional_limit_above_one_is_cut_to_a_whole_number():
    cfg = SessionConfig.from_env({"ORION_BODY_SESSION_MAX_MIN": "20.9", "ORION_BODY_SESSION_MAX_MOVES": "5"})
    assert (cfg.max_minutes, cfg.max_moves) == (20, 5)
