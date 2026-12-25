"""Phase 2 safety proofs: runtime + REAL firmware core (via obp_sim).

Exit criteria (architecture v2 section 21, Phase 2):
- stale/replayed commands cannot cause motion;
- serial reconnect does not replay old motion;
- disconnected network / Redis does not prevent local stop;
plus section 22 hardware/control cases that are testable without the car.
"""

from __future__ import annotations

import json

import pytest

from app.bus import OUTCOME_CHANNEL, STATE_CHANNEL
from app.motion_gate import MotionRequest
from app.runtime import Runtime
from app.store import BodyStore
from sim import Clock, FakePublisher, SimTransport, build_sim


@pytest.fixture(scope="session")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim"))


@pytest.fixture
def rig(sim_exe):
    clock = Clock()
    tr = SimTransport(sim_exe, clock)
    pub = FakePublisher()
    rt = Runtime(transport=tr, store=BodyStore(":memory:"), publisher=pub, port="/dev/ttyUSB0",
                 wall=clock.wall, mono=clock.mono, node="test-hermes")
    yield clock, tr, pub, rt
    tr.kill()


def run(clock, rt, seconds: float, dt: float = 0.05) -> None:
    n = int(round(seconds / dt))
    for _ in range(n):
        clock.advance(dt)
        rt.step(read_timeout=0)


def boot(clock, rt):
    run(clock, rt, 0.3)
    assert rt.tracker.link_ready, "hello should open the session after boot"


def req(**kw) -> MotionRequest:
    base = dict(source="attended_operator", action_id="a-1", left=40, right=40, ttl_ms=300,
                correlation_id="c-1", who="tester", i_am_present=True)
    base.update(kw)
    return MotionRequest(**base)


def outcomes(rt, pub):
    rt.pump_once()
    return [json.loads(b)["payload"] for ch, b in pub.sent if ch == OUTCOME_CHANNEL]


def states(rt, pub):
    rt.pump_once()
    return [json.loads(b)["payload"] for ch, b in pub.sent if ch == STATE_CHANNEL]


def test_no_motion_before_session_open(rig):
    clock, tr, pub, rt = rig
    adm = rt.request_motion(req())  # runtime has not opened the port yet
    assert not adm.ok and adm.reason == "link_not_ready"
    # Firmware refuses too: a well-formed command for the right session,
    # sent before any hello, is refused.
    tr.open()
    replies = tr.inject("m 1a2b3c4d 1 x 40 40 300")
    assert any("nak m 1 x no_session" in r for r in replies)
    assert replies[-1].startswith("t mode=stop")


def test_happy_path_accepted_applied_completed(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    done = []
    assert rt.request_motion(req(), on_done=done.append).ok
    run(clock, rt, 0.1)
    assert rt.tracker.telemetry.mode == "pi"
    snap = rt.tracker.snapshot(clock.wall(), clock.mono())
    assert (snap.control_mode, snap.command_owner) == ("HUB_MANUAL", "hub_lease")
    assert snap.active_action_id == "a-1"
    run(clock, rt, 0.8)
    assert done and done[0]["status"] == "completed"
    assert rt.tracker.telemetry.mode == "stop"
    got = [o["status"] for o in outcomes(rt, pub)]
    assert got == ["accepted", "applied", "completed"]
    final = outcomes(rt, pub)[-1]
    assert final["applied_left"] == 40 and "who:tester" in final["evidence_refs"]
    from orion.schemas.physical_body import COMPLETED_NO_ENCODERS_REASON
    assert final["reason"] == COMPLETED_NO_ENCODERS_REASON, "must not claim observed motion"
    assert rt.store.action_status("a-1") == "completed"


def test_command_expires_at_ttl_in_firmware(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    rt.request_motion(req(ttl_ms=200))
    run(clock, rt, 0.1)
    assert rt.tracker.telemetry.mode == "pi"
    run(clock, rt, 0.15)  # past 200 ms TTL, before runtime settle
    assert rt.tracker.telemetry.mode == "stop"


def test_replayed_command_cannot_move(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    rt.request_motion(req())
    run(clock, rt, 1.0)
    sent = [l for l in tr.raw_written if l.startswith("m ")]
    assert len(sent) == 1
    replies = tr.inject(sent[0])  # exact byte replay of an accepted command
    assert any(r.startswith("nak m") and r.endswith("replay") for r in replies)
    assert replies[-1].startswith("t mode=stop")


def test_duplicate_action_id_refused_by_runtime(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    rt.request_motion(req())
    run(clock, rt, 1.0)
    before = [o["status"] for o in outcomes(rt, pub)]
    adm = rt.request_motion(req())
    assert not adm.ok and adm.reason == "duplicate_action_id:completed"
    assert len([l for l in tr.raw_written if l.startswith("m ")]) == 1
    # The refusal must not publish under the original action_id.
    assert [o["status"] for o in outcomes(rt, pub)] == before


def test_uno_reboot_mid_command_fails_and_old_command_is_dead(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    done = []
    rt.request_motion(req(ttl_ms=1000), on_done=done.append)
    run(clock, rt, 0.1)
    old = [l for l in tr.raw_written if l.startswith("m ")][0]
    tr._send_raw("#reboot 7e7e7e7e")
    run(clock, rt, 0.1)
    assert done and done[0]["status"] == "failed" and done[0]["reason"] == "uno_rebooted"
    replies = tr.inject(old)
    assert any(r.endswith("session") for r in replies), replies
    assert replies[-1].startswith("t mode=stop")


def test_serial_disconnect_mid_command_never_resends(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    done = []
    rt.request_motion(req(ttl_ms=1000), on_done=done.append)
    run(clock, rt, 0.1)
    tr.unplug()
    run(clock, rt, 0.1)
    assert done[0]["status"] == "failed" and done[0]["reason"].startswith("serial_disconnect")
    snap = rt.tracker.snapshot(clock.wall(), clock.mono())
    assert snap.serial.availability == "unreachable"
    tr.replug()
    run(clock, rt, 3.0)  # backoff + reopen + new session hello
    assert rt.tracker.link_ready
    assert len([l for l in tr.raw_written if l.startswith("m ")]) == 1, "reconnect must not resend motion"
    assert rt.tracker.telemetry.mode == "stop"


def test_rc_takeover_interrupts_command(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    done = []
    rt.request_motion(req(ttl_ms=1000), on_done=done.append)
    run(clock, rt, 0.1)
    tr.set_rc(0, 60)
    run(clock, rt, 0.1)
    assert done[0]["status"] == "interrupted_manual_takeover"
    assert rt.tracker.telemetry.mode == "rc"
    snap = rt.tracker.snapshot(clock.wall(), clock.mono())
    assert (snap.control_mode, snap.command_owner) == ("RC_CONTROL", "physical_rc")


def test_rc_active_refuses_new_motion(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    tr.set_rc(30, 0)
    run(clock, rt, 0.1)
    adm = rt.request_motion(req())
    assert not adm.ok and adm.reason == "rc_owns_motors"


def test_stale_telemetry_refuses_motion(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    clock.advance(0.8)  # no reads -> telemetry ages
    adm = rt.request_motion(req())
    assert not adm.ok and adm.reason == "telemetry_stale"


def test_out_of_range_refused_not_clamped(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    # The sim runs firmware v2.1: the cap is 255, and the runtime read it from the hello reply.
    assert rt.speed_cap() == 255
    assert rt.request_motion(req(left=256)).reason == "range"
    assert rt.request_motion(req(action_id="a-0", right=-300)).reason == "range"
    assert rt.request_motion(req(action_id="a-2", ttl_ms=20)).reason == "range"
    replies = tr.inject("m 00000000 99 x 400 0 200")
    assert any(r.startswith("nak m 99 x") for r in replies)


def test_orion_motion_needs_the_live_session_lease(rig):
    """Phase 6: the session lease replaced the blank-store dedupe rule. A blank store holds no lease, so the
    gate refuses Orion motion whatever the network does (tests/test_session_lease.py has the lifecycle)."""
    clock, tr, pub, rt = rig
    pub.up = False
    boot(clock, rt)
    r = req(source="orion", action_id="o-1", i_am_present=False)
    assert rt.request_motion(r).reason == "no_orion_lease"
    r = req(source="orion", action_id="o-2", orion_lease_id="session:juniper:dead")
    assert rt.request_motion(r).reason == "lease_unknown"
    armed = rt.arm_session(who="juniper", minutes=15, moves=10, i_am_present=True)
    r = req(source="orion", action_id="o-3", orion_lease_id=armed["lease_id"])
    assert rt.request_motion(r).reason == "lease_unknown", "armed but no RC proof yet: not live"
    assert not [l for l in tr.raw_written if l.startswith("m ")]


def test_operator_must_be_present(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    assert rt.request_motion(req(i_am_present=False)).reason == "operator_not_present"


def test_bus_down_does_not_block_local_stop(rig):
    clock, tr, pub, rt = rig
    pub.up = False
    boot(clock, rt)
    done = []
    rt.request_motion(req(), on_done=done.append)
    run(clock, rt, 1.0)
    assert done[0]["status"] == "completed"
    assert rt.tracker.telemetry.mode == "stop"
    assert rt.store.unsent_count() > 0, "events wait in the outbox"
    pub.up = True
    while rt.pump_once():
        pass
    assert rt.store.unsent_count() == 0
    statuses = [o["status"] for o in outcomes(rt, pub)]
    assert statuses == ["accepted", "applied", "completed"], "outbox replays in order"


def test_state_published_with_honest_leaves(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    run(clock, rt, 0.5)
    s = states(rt, pub)[-1]
    assert s["battery"]["availability"] == "not_fitted"
    assert "2026-12-11" in s["battery"]["reason"]
    assert s["e_stop"]["availability"] == "not_fitted"
    assert s["uno"]["availability"] == "observed"
    assert s["uno"]["value"]["firmware"] == "v2.1"
    assert s["serial"]["value"]["ready"] is True
    assert (s["control_mode"], s["command_owner"]) == ("SAFE_IDLE", "none")


def test_unplugged_at_start_reports_unknown_then_recovers(rig):
    clock, tr, pub, rt = rig
    tr.unplug()
    run(clock, rt, 0.3)
    s = states(rt, pub)[-1]
    assert s["serial"]["availability"] == "unknown"
    assert s["uno"]["availability"] == "unknown"
    tr.replug()
    run(clock, rt, 3.0)
    assert rt.tracker.link_ready


def test_uno_goes_quiet_marks_stale_not_zero(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    clock.advance(2.0)
    snap = rt.tracker.snapshot(clock.wall(), clock.mono())
    assert snap.uno.availability == "stale"
    assert snap.motor_driver.availability == "stale"
    assert snap.uno.observed_at is not None


def test_shutdown_fails_in_flight_and_sends_stop(rig):
    clock, tr, pub, rt = rig
    boot(clock, rt)
    done = []
    rt.request_motion(req(ttl_ms=1000), on_done=done.append)
    run(clock, rt, 0.1)
    rt.shutdown()
    assert done[0]["status"] == "failed" and done[0]["reason"] == "runtime_shutdown"
    assert tr.raw_written[-1] == "stop"


def test_run_forever_exits_on_stop_event(rig):
    import threading

    clock, tr, pub, rt = rig
    stop = threading.Event()
    th = threading.Thread(target=rt.run_forever, args=(stop,))
    th.start()
    stop.set()
    th.join(timeout=5)
    assert not th.is_alive()
    assert not rt.tracker.link_open


def test_estop_engage_stops_rotates_session_and_needs_rc_rearm(sim_exe):
    clock = Clock()
    tr = SimTransport(sim_exe, clock, fitted=True)
    pub = FakePublisher()
    rt = Runtime(transport=tr, store=BodyStore(":memory:"), publisher=pub, port="/dev/ttyUSB0",
                 wall=clock.wall, mono=clock.mono, node="t")
    try:
        boot(clock, rt)
        done = []
        rt.request_motion(req(ttl_ms=1000), on_done=done.append)
        run(clock, rt, 0.1)
        old = [l for l in tr.raw_written if l.startswith("m ")][0]
        tr.set_estop(True)
        run(clock, rt, 0.1)
        assert done[0]["status"] == "stopped_by_safety"
        assert rt.tracker.telemetry.mode == "estop"
        # Atlas still says not_fitted, so the bus state must not claim E_STOP.
        snap = rt.tracker.snapshot(clock.wall(), clock.mono())
        assert snap.control_mode != "E_STOP" and snap.e_stop.availability == "not_fitted"
        assert rt.request_motion(req(action_id="a-2")).ok is False
        # Twist-release while RC sticks are held: still no drive until centred.
        tr.set_rc(0, 80)
        tr.set_estop(False)
        run(clock, rt, 0.2)
        assert rt.tracker.telemetry.mode == "stop"
        tr.set_rc(0, 0)
        run(clock, rt, 0.1)
        tr.set_rc(0, 80)
        run(clock, rt, 0.1)
        assert rt.tracker.telemetry.mode == "rc"
        replies = tr.inject(old)
        assert any(r.startswith("nak m") for r in replies)
    finally:
        tr.kill()
