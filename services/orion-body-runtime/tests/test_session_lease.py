"""Phase 6 session lease (spec 6.1; acceptance check 2).

Runtime + REAL firmware core (obp_sim) + fake clock. Every test walks the lifecycle: arm -> pending_rc_proof
-> live -> (something) -> ended, and checks the lease never comes back.
"""

from __future__ import annotations

import pytest

from app.session import ENDED_REASONS, IDLE_S_CAP, RC_PROOF_WINDOW_S, SessionConfig, clean_who
from app.store import BodyStore
from p6 import Rig
from sim import build_sim


@pytest.fixture(scope="session")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim_p6_lease"))


@pytest.fixture
def rig(sim_exe):
    r = Rig(sim_exe)
    yield r
    r.kill()


def ended_row(r: Rig) -> dict:
    rows = r.session_ended_rows()
    assert len(rows) == 1, [(s["change_kind"], s["change_to"]) for s in rows]
    return rows[0]


def assert_ended(r: Rig, lease_id: str, reason: str) -> dict:
    """The lease is ended with this reason in memory, in the store and on the bus (ONE session_ended row)."""
    ls = r.rt.lease
    assert (ls.lease_id, ls.status, ls.ended_reason) == (lease_id, "ended", reason)
    assert reason in ENDED_REASONS
    stored = r.store.lease(lease_id)
    assert (stored["status"], stored["ended_reason"]) == ("ended", reason)
    row = ended_row(r)
    assert row["change_to"] == reason
    assert row["change_detail"] == {"lease_id": lease_id, "who": ls.who, "moves_used": ls.moves_used,
                                    "moves_max": ls.moves_max}
    assert row["orion_session"]["lease_id"] == lease_id and row["orion_session"]["status"] == "ended"
    assert row["orion_session"]["ended_reason"] == reason
    return row


# ------------------------------------------------------------------ arm and the RC proof
def test_arm_stays_pending_until_rc_then_rest_under_one_uno_session(rig):
    rig.boot()
    assert rig.rt.lease is None and rig.rt.tracker.snapshot(rig.clock.wall(), rig.clock.mono()).orion_session is None
    res = rig.arm(minutes=15, moves=10)
    assert res["status"] == "ok" and res["lease_id"].startswith("session:juniper:")
    ls = rig.rt.lease
    assert ls.status == "pending_rc_proof" and ls.uno_session == rig.rt.tracker.hello.session
    assert rig.store.lease(ls.lease_id)["status"] == "pending_rc_proof", "the lease is in the SQLite store"
    rig.run(2.0)  # telemetry at rest only: no proof
    assert ls.status == "pending_rc_proof"
    # A pending lease is not one Orion may use.
    verdict, _ = rig.ask(ls.lease_id)
    assert verdict == "admission:lease_unknown"
    rig.tr.set_rc(0, 60)
    rig.run(0.2)
    assert rig.rt.tracker.telemetry.mode == "rc"
    assert ls.status == "pending_rc_proof", "mode=rc alone is half the proof"
    rig.tr.set_rc(0, 0)
    rig.run(0.1)
    assert rig.rt.tracker.telemetry.mode == "stop"
    assert ls.status == "live" and ls.live_wall is not None
    assert rig.store.lease(ls.lease_id)["status"] == "live"
    shown = [s["orion_session"] for s in rig.states() if s["orion_session"]]
    assert [s["status"] for s in shown][0] == "pending_rc_proof" and shown[-1]["status"] == "live"
    assert shown[-1]["lease_id"] == ls.lease_id and shown[-1]["moves_max"] == 10 and shown[-1]["moves_used"] == 0
    assert shown[-1]["who"] == "juniper" and shown[-1]["live_at"] and shown[-1]["ended_reason"] is None
    assert not rig.session_ended_rows()


def test_rest_line_before_any_rc_line_is_not_the_proof(rig):
    """The order matters: mode=rc first, then the rest line. Rest lines alone never make it live."""
    rig.boot()
    rig.arm()
    rig.tr.set_rc(0, 0)  # transmitter on, sticks centred
    rig.run(5.0)
    assert rig.rt.lease.status == "pending_rc_proof"


@pytest.mark.parametrize("sticks_held", [False, True])
def test_arm_fails_after_60s_without_the_proof(rig, sticks_held):
    rig.boot()
    lease_id = rig.arm()["lease_id"]
    if sticks_held:
        rig.tr.set_rc(0, 60)  # mode=rc the whole time, never a rest line
    rig.run(RC_PROOF_WINDOW_S - 1.0, dt=0.25)
    assert rig.rt.lease.status == "pending_rc_proof"
    rig.run(1.5, dt=0.25)
    assert_ended(rig, lease_id, "rc_proof_missing")
    # Never revives: a full RC proof after the window changes nothing.
    rig.rc_drive()
    rig.rc_drive()
    assert rig.rt.lease.status == "ended" and rig.rt.lease.ended_reason == "rc_proof_missing"
    verdict, _ = rig.ask(lease_id)
    assert verdict == "admission:lease_ended"


def test_uno_reboot_during_the_proof_fails_the_arm(rig):
    rig.boot()
    lease_id = rig.arm()["lease_id"]
    rig.tr.set_rc(0, 60)
    rig.run(0.2)
    rig.tr._send_raw("#reboot 7e7e7e7e")
    rig.tr.set_rc(0, 0)
    rig.run(0.5)
    assert_ended(rig, lease_id, "uno_session_changed")
    rig.rc_drive()  # a wiggle under the NEW Uno session proves nothing for the old lease
    assert rig.rt.lease.status == "ended"


def test_estop_latched_during_the_proof_fails_the_arm(sim_exe):
    r = Rig(sim_exe, fitted=True)
    try:
        r.boot()
        lease_id = r.arm()["lease_id"]
        r.tr.set_estop(True)
        r.run(0.2)
        assert r.rt.tracker.telemetry.estop == "latched"
        assert_ended(r, lease_id, "estop")
    finally:
        r.kill()


# ------------------------------------------------------------------ arm refusals
def test_command_disabled_refuses_arm(sim_exe):
    r = Rig(sim_exe, cfg=SessionConfig(enabled=False))
    try:
        r.boot()
        res = r.arm()
        assert res == {"status": "rejected", "reason": "orion_command_disabled"}
        assert r.rt.lease is None and r.store.lease_count() == 0
        r.rc_drive()
        assert r.rt.lease is None, "an RC wiggle never arms anything by itself"
    finally:
        r.kill()


def test_arm_refusals(rig):
    assert rig.arm()["reason"] == "link_not_ready", "no Uno session yet: nothing to bind the proof to"
    rig.boot()
    assert rig.rt.arm_session(who="juniper", minutes=15, moves=10, i_am_present=False)["reason"] == "operator_not_present"
    assert rig.arm(minutes=31)["reason"] == "minutes_out_of_range"
    assert rig.arm(minutes=0)["reason"] == "minutes_out_of_range"
    assert rig.arm(moves=21)["reason"] == "moves_out_of_range"
    assert rig.arm(moves=0)["reason"] == "moves_out_of_range"
    assert rig.rt.lease is None
    assert rig.arm(minutes=30, moves=20)["status"] == "ok", "the caps themselves are allowed"
    assert rig.arm()["reason"] == "session_already_armed"
    rig.clock.advance(0.8)  # the Uno went quiet
    rig.rt.end_session("ended_by_operator")
    assert rig.arm()["reason"] == "telemetry_stale"


def test_session_config_from_env():
    logs = []
    assert SessionConfig.from_env({}, log=logs.append) == SessionConfig(True, 30, 20, 600.0, 600.0)
    cfg = SessionConfig.from_env({"ORION_BODY_ORION_COMMAND_ENABLED": "0", "ORION_BODY_SESSION_MAX_MIN": "20",
                                  "ORION_BODY_SESSION_MAX_MOVES": "5", "ORION_BODY_SESSION_IDLE_S": "900",
                                  "ORION_BODY_RC_FRESH_S": "120"}, log=logs.append)
    assert cfg == SessionConfig(False, 20, 5, IDLE_S_CAP, 120.0), "idle is capped at 600 s"
    assert any("ORION_BODY_SESSION_IDLE_S" in m for m in logs), "the cap is said out loud"
    junk = SessionConfig.from_env({"ORION_BODY_SESSION_IDLE_S": "soon", "ORION_BODY_RC_FRESH_S": "-1"}, log=logs.append)
    assert (junk.idle_s, junk.rc_fresh_s) == (600.0, 600.0)
    assert clean_who("june bug:1") == "june_bug_1" and clean_who("") == "unknown"


# ------------------------------------------------------------------ ends
def test_operator_end_and_a_new_arm_is_a_new_lease(rig):
    first = rig.go_live()
    assert rig.rt.end_session("ended_by_operator") is True
    assert_ended(rig, first.lease_id, "ended_by_operator")
    assert rig.rt.end_session("ended_by_operator") is False, "nothing left to end"
    second = rig.arm()
    assert second["status"] == "ok" and second["lease_id"] != first.lease_id
    rig.rc_drive()
    assert rig.rt.lease.status == "live" and rig.rt.lease.lease_id == second["lease_id"]
    rig.run(3.1)
    # The old lease id stays dead; the store still knows how it ended.
    verdict, _ = rig.ask(first.lease_id)
    assert verdict == "admission:lease_ended"
    assert rig.store.lease(first.lease_id)["ended_reason"] == "ended_by_operator"


def test_expiry_ends_the_lease(rig):
    ls = rig.go_live(minutes=1)
    rig.run(50.0, dt=0.25)
    assert ls.status == "live"
    rig.run(8.0, dt=0.25)
    assert_ended(rig, ls.lease_id, "expired")
    verdict, _ = rig.ask(ls.lease_id)
    assert verdict == "admission:lease_expired"


def test_idle_ends_after_10_min_with_no_request_and_no_rc(rig):
    ls = rig.go_live(minutes=30)  # longer than the 3 idle windows below, so idle (not expiry) ends it
    rig.run(590.0, dt=0.25)
    assert ls.status == "live", "590 s since the session went live"
    rig.rc_drive()  # RC activity: the idle clock starts again
    rig.run(280.0, dt=0.25)  # inside ORION_BODY_RC_FRESH_S, so the ask below is admitted
    assert ls.status == "live", "280 s since the last RC activity"
    verdict, _ = rig.ask(ls.lease_id)  # an Orion request also restarts it
    assert verdict == "admitted"
    rig.finish_move()
    rig.run(590.0, dt=0.25)
    assert ls.status == "live", "under 10 min since the Orion request"
    rig.run(12.0, dt=0.25)
    assert_ended(rig, ls.lease_id, "idle")


def test_budget_ends_the_lease_when_the_last_move_is_done(rig):
    ls = rig.go_live(moves=2)
    for n in (1, 2):
        verdict, _ = rig.ask(ls.lease_id)
        assert verdict == "admitted"
        assert ls.moves_used == n
        rig.finish_move()
        rig.run(3.1)
    assert_ended(rig, ls.lease_id, "moves_used")
    before = len(rig.motor_lines())
    verdict, _ = rig.ask(ls.lease_id)
    assert verdict == "admission:lease_moves_used" and len(rig.motor_lines()) == before == 2


def test_link_loss_ends_the_lease(rig):
    ls = rig.go_live()
    rig.tr.unplug()
    rig.run(0.2)
    assert_ended(rig, ls.lease_id, "link_lost")
    rig.tr.replug()
    rig.run(3.0)
    assert rig.rt.tracker.link_ready and ls.status == "ended", "the link coming back does not revive it"


def test_uno_session_change_ends_the_lease(rig):
    ls = rig.go_live()
    rig.tr._send_raw("#reboot 7e7e7e7e")
    rig.run(0.5)
    assert_ended(rig, ls.lease_id, "uno_session_changed")


def test_estop_ends_the_lease(sim_exe):
    r = Rig(sim_exe, fitted=True)
    try:
        ls = r.go_live()
        r.tr.set_estop(True)
        r.run(0.2)
        assert_ended(r, ls.lease_id, "estop")
        r.tr.set_estop(False)
        r.run(0.5)
        assert ls.status == "ended"
    finally:
        r.kill()


# ------------------------------------------------------------------ RC: takeover, or just a drive
def test_rc_wins_takeover_during_an_orion_move(rig):
    """Acceptance check 4, against the real firmware rules: an Orion command is running, the RC sticks
    move, the Uno is in mode rc at its next step, the command ends interrupted_manual_takeover and the
    session ends."""
    ls = rig.go_live()
    verdict, action_id = rig.ask(ls.lease_id, duration_ms=1000)
    assert verdict == "admitted"
    rig.run(0.1)
    assert rig.rt.tracker.telemetry.mode == "pi"
    snap = rig.rt.tracker.snapshot(rig.clock.wall(), rig.clock.mono())
    assert (snap.control_mode, snap.command_owner, snap.active_action_id) == ("ORION_COMMAND", "orion_cortex", action_id)
    rig.tr.set_rc(0, 60)
    rig.clock.advance(0.05)
    rig.rt.step(read_timeout=0)  # ONE firmware step
    assert rig.rt.tracker.telemetry.mode == "rc", "RC clears the Pi command at the next step"
    assert (rig.rt.tracker.telemetry.left, rig.rt.tracker.telemetry.right) == (60, 60), "the sticks drive, not Orion"
    assert rig.rt.pending is None
    statuses = [o["status"] for o in rig.outcomes(action_id)]
    assert {s for s in statuses if s not in ("accepted", "applied")} == {"interrupted_manual_takeover"}
    assert_ended(rig, ls.lease_id, "rc_takeover")
    rig.tr.set_rc(0, 0)
    rig.run(0.2)
    verdict, _ = rig.ask(ls.lease_id)
    assert verdict == "admission:lease_ended"
    # The takeover drive is still recorded as a demonstration (spec 6.4).
    demos = [o for o in rig.outcomes() if o["source"] == "rc" and o["demo_kind"] == "drive"]
    assert demos and demos[0]["status"] == "completed" and demos[0]["orion_session_id"] == ls.lease_id


def test_rc_within_3s_after_an_orion_move_is_a_takeover(rig):
    ls = rig.go_live()
    verdict, action_id = rig.ask(ls.lease_id, duration_ms=300)
    assert verdict == "admitted"
    rig.finish_move(1.0)
    assert rig.outcomes(action_id)[-1]["status"] == "completed" and ls.status == "live"
    rig.run(1.5)  # 2.5 s after the move ended
    rig.rc_drive()
    assert_ended(rig, ls.lease_id, "rc_takeover")


def test_rc_between_orion_moves_keeps_the_session_and_refreshes_rc(rig):
    ls = rig.go_live()
    verdict, _ = rig.ask(ls.lease_id)
    assert verdict == "admitted"
    rig.finish_move(1.0)
    rig.run(3.0)  # more than 3 s after the move ended
    before = ls.last_rc_mono
    rig.rc_drive(1.0)
    assert ls.status == "live", "RC outside the takeover window is a demonstration, not a takeover"
    assert ls.last_rc_mono > before, "and it refreshes RC freshness"
    rig.run(3.1)
    verdict, _ = rig.ask(ls.lease_id)
    assert verdict == "admitted" and ls.moves_used == 2
    rig.finish_move()
    assert not rig.session_ended_rows()


def test_orion_move_more_than_5_min_after_rc_is_refused_stale_and_the_session_lives(sim_exe):
    r = Rig(sim_exe, cfg=SessionConfig(idle_s=600.0, rc_fresh_s=300.0))
    try:
        ls = r.go_live()
        r.run(250.0, dt=0.25)
        verdict, ok_id = r.ask(ls.lease_id)
        assert verdict == "admitted", "inside 5 min of the arm proof no extra stick move is needed"
        r.finish_move()
        r.run(60.0, dt=0.25)  # now ~315 s since the last mode=rc line
        verdict, stale_id = r.ask(ls.lease_id)
        assert verdict == "admission:rc_proof_stale"
        out = r.outcomes(stale_id)
        assert len(out) == 1 and out[0]["status"] == "rejected" and out[0]["retry_after_s"] == 3.0
        assert out[0]["traverse_acts"] is None
        assert ls.status == "live" and ls.moves_used == 1, "no move spent, session still live"
        assert len(r.motor_lines()) == 1
        r.rc_drive()  # Juniper moves the sticks once
        verdict, soon_id = r.ask(ls.lease_id)
        assert verdict == "admission:too_soon", "at once after the stick move: the 3 s gap applies"
        assert 0 < r.outcomes(soon_id)[0]["retry_after_s"] <= 3.0
        r.run(3.1)
        verdict, _ = r.ask(ls.lease_id)
        assert verdict == "admitted" and ls.moves_used == 2
        r.finish_move()
        assert not r.session_ended_rows()
    finally:
        r.kill()


# ------------------------------------------------------------------ restart and the store
def test_restart_ends_a_stored_live_lease_and_a_blank_store_holds_none(sim_exe, tmp_path):
    path = tmp_path / "body.sqlite"
    r1 = Rig(sim_exe, store=BodyStore(path))
    try:
        ls = r1.go_live()
        lease_id = ls.lease_id
        r1.store.close()  # the process dies: no shutdown, no end row
    finally:
        r1.kill()
    r2 = Rig(sim_exe, store=BodyStore(path))
    try:
        assert_ended(r2, lease_id, "runtime_restart")
        r2.boot()
        r2.rc_drive()
        assert r2.rt.lease.status == "ended", "an RC wiggle after the restart does not revive it"
        verdict, _ = r2.ask(lease_id)
        assert verdict == "admission:lease_ended"
        assert not r2.motor_lines()
    finally:
        r2.kill()
    r3 = Rig(sim_exe)  # a blank store (new SD card)
    try:
        r3.boot()
        assert r3.rt.lease is None and r3.store.lease_count() == 0
        assert r3.rt.tracker.snapshot(r3.clock.wall(), r3.clock.mono()).orion_session is None
        verdict, action_id = r3.ask(lease_id)
        assert verdict == "admission:lease_unknown", "a lease id the Pi does not hold"
        assert r3.outcomes(action_id)[0]["reason"] == "admission:lease_unknown" and not r3.motor_lines()
        assert not r3.session_ended_rows()
    finally:
        r3.kill()


def test_clean_shutdown_ends_the_lease(rig):
    ls = rig.go_live()
    rig.rt.shutdown()
    assert_ended(rig, ls.lease_id, "runtime_restart")


def test_session_ended_row_waits_for_a_durable_ack(sim_exe):
    r = Rig(sim_exe, require_durable_ack=True)
    try:
        ls = r.go_live()
        r.rt.end_session("ended_by_operator")
        row = assert_ended(r, ls.lease_id, "ended_by_operator")
        assert r.store.is_acked(row["event_id"]) is False, "stored by sql-writer or republished, like any change row"
    finally:
        r.kill()


def test_state_shows_rc_teach_only_for_a_drive_inside_a_session(rig):
    rig.boot()
    rig.rc_drive(0.5)  # no session: plain RC
    rig.run(0.5)
    modes = {s["control_mode"] for s in rig.states()}
    assert "RC_CONTROL" in modes and "RC_TEACH" not in modes
    rig.arm()
    rig.tr.set_rc(0, 60)
    rig.run(0.5)
    snap = rig.rt.tracker.snapshot(rig.clock.wall(), rig.clock.mono())
    assert (snap.control_mode, snap.command_owner) == ("RC_TEACH", "physical_rc")
    rig.tr.set_rc(0, 0)
    rig.run(0.5)
    changes = [(s["change_from"], s["change_to"]) for s in rig.states() if s["change_kind"] == "control_changed"]
    assert ("SAFE_IDLE", "RC_TEACH") in changes and ("RC_TEACH", "SAFE_IDLE") in changes
