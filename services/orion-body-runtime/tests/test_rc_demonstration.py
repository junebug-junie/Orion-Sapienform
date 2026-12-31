"""Phase 6 RC demonstrations (spec 6.4; acceptance checks 6e runtime half, 7).

Runtime + REAL firmware core (obp_sim): the sticks move, the Uno reports mode=rc with the applied output,
and the runtime stores the drive as one row with its trace.
"""

from __future__ import annotations

import pytest

from app.motion_gate import MotionRequest
from app.session import DEMO_TRACE_CAP_S, Demo
from orion.schemas.physical_body import APPLIED_TRACE_MAX_SAMPLES, PhysicalBodyOutcomeV1
from p6 import Rig
from sim import build_sim


@pytest.fixture(scope="session")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim_p6_demo"))


@pytest.fixture
def rig(sim_exe):
    r = Rig(sim_exe)
    yield r
    r.kill()


def demo_rows(r: Rig, kind: str | None = "drive") -> list[dict]:
    """One row per demonstration: the witness follow-up when there is one, else the terminal row."""
    by_id: dict[str, dict] = {}
    for o in r.outcomes():
        if o["source"] == "rc" and (kind is None or o["demo_kind"] == kind):
            by_id[o["action_id"]] = o
    return list(by_id.values())


def test_rc_drive_in_a_session_is_one_row_with_its_trace(rig):
    ls = rig.go_live()
    rig.rc_drive(1.0, steer=10, throttle=50)
    rig.run(0.5)
    rows = demo_rows(rig)
    assert len(rows) == 1
    d = rows[0]
    assert d["action_id"] == f"rc-{ls.lease_id}-2", "the arm-proof wiggle was demonstration 1"
    assert (d["source"], d["who"], d["status"], d["reason"]) == ("rc", "juniper", "completed", "rc_demonstration")
    assert d["demo_kind"] == "drive" and d["orion_session_id"] == ls.lease_id
    assert d["human_label"] is None and d["label_by"] is None, "no label given: NULL, never inferred"
    assert d["traverse_acts"] is None and d["why"] is None and d["requested_left"] is None
    trace = d["applied_trace"]
    assert d["trace_truncated"] is False and 15 <= len(trace) <= 25
    assert all(len(row) == 3 for row in trace)
    assert trace[0] == [0, 60, 40], "t_ms from the first rc sample; left = throttle + steer, right = throttle - steer"
    assert all(row[1:] == [60, 40] for row in trace[:-1])
    assert trace[-1][1:] == [0, 0], "the last sample is the Uno back at rest"
    steps = [b[0] - a[0] for a, b in zip(trace, trace[1:])]
    assert min(steps) > 0 and max(steps) <= 100, "steady rate, in order"
    assert (d["applied_left"], d["applied_right"]) == (60, 40), "the last RC output the Uno reported"
    # The witness pair is asked for the whole drive: first rc sample to last.
    w = [x for x in rig.fake.witnesses() if x["action_id"] == d["action_id"]][0]
    assert w["ended_at"] - w["applied_at"] == pytest.approx(0.95, abs=0.06)
    assert w["applied_at"] < w["ended_at"] < rig.clock.wall(), "first/last rc sample: both past, never a plan"
    assert d["witness_reason"] == "uncalibrated" and d["witness"]["anchor"] == "rc_first_sample"
    # A demonstration is Juniper's act: it spends no Orion move and stays out of the action dedupe table.
    assert ls.moves_used == 0 and rig.store.action_status(d["action_id"]) is None
    assert all(PhysicalBodyOutcomeV1.model_validate(o) for o in rig.outcomes() if o["source"] == "rc")


def test_arm_proof_wiggle_is_stored_as_arm_proof(rig):
    ls = rig.go_live()
    proof = demo_rows(rig, "arm_proof")
    assert len(proof) == 1 and proof[0]["action_id"] == f"rc-{ls.lease_id}-1"
    assert proof[0]["status"] == "completed" and proof[0]["applied_trace"] and proof[0]["human_label"] is None
    assert not demo_rows(rig, "drive")


def test_no_demonstration_outside_an_armed_session(rig):
    rig.boot()
    rig.rc_drive(1.0)
    assert not demo_rows(rig, None) and not rig.fake.pins()
    ls = rig.go_live()
    rig.rt.end_session("ended_by_operator")
    rig.rc_drive(1.0)
    assert [d["demo_kind"] for d in demo_rows(rig, None)] == ["arm_proof"], "nothing after the session ended"
    assert ls.status == "ended"


def test_label_goes_to_the_next_demonstration_only(rig):
    ls = rig.go_live()
    assert rig.rt.set_label("moved", "juniper")["status"] == "ok"
    rig.rc_drive(0.5)
    rig.run(0.3)
    rig.rc_drive(0.5)
    rig.run(0.3)
    first, second = demo_rows(rig)
    assert (first["human_label"], first["label_by"]) == ("moved", "juniper")
    assert (second["human_label"], second["label_by"]) == (None, None), "one label, one drive"
    assert ls.moves_used == 0


def test_label_set_before_the_proof_waits_for_the_first_real_drive(rig):
    rig.boot()
    assert rig.rt.set_label("moved", "juniper") == {"status": "rejected", "reason": "no_session"}
    rig.arm()
    assert rig.rt.set_label("wheels_up", None)["label_by"] == "juniper", "label_by defaults to who armed"
    rig.rc_drive()  # the arm proof
    assert rig.rt.lease.status == "live"
    rig.run(0.3)
    rig.rc_drive(0.5)
    rig.run(0.3)
    assert demo_rows(rig, "arm_proof")[0]["human_label"] is None, "an arm-proof row never enters the fit"
    assert demo_rows(rig)[0]["human_label"] == "wheels_up"


@pytest.mark.parametrize("label,ok", [("moved", True), ("not_moved", True), ("wheels_up", True),
                                      ("confounder:lamp", True), ("confounder:", False), ("fast", False),
                                      (7, False), (None, False)])
def test_label_words(rig, label, ok):
    rig.go_live()
    res = rig.rt.set_label(label, "juniper")
    assert (res["status"] == "ok") is ok
    if not ok:
        assert res["reason"] == "bad_label"


def test_label_also_goes_to_the_next_nudge_and_never_to_an_orion_move(rig):
    ls = rig.go_live()
    rig.rt.set_label("not_moved", "juniper")
    verdict, action_id = rig.ask(ls.lease_id)  # Orion's move does not take Juniper's label
    assert verdict == "admitted"
    rig.finish_move()
    assert all(o["human_label"] is None for o in rig.outcomes(action_id))
    rig.run(3.1)
    done = []
    rig.rt.request_motion(MotionRequest(source="attended_operator", action_id="attended-1", left=40, right=40,
                                        ttl_ms=300, correlation_id="c-1", who="juniper", i_am_present=True),
                          on_done=done.append)
    rig.finish_move()
    outs = rig.outcomes("attended-1")
    assert done[0]["status"] == "completed"
    assert {(o["human_label"], o["label_by"]) for o in outs} == {("not_moved", "juniper")}
    rig.rc_drive(0.5)
    rig.run(0.3)
    assert demo_rows(rig)[-1]["human_label"] is None, "the nudge used the label up"


def test_a_label_not_used_in_time_is_dropped_so_it_cannot_land_on_a_later_stick_move(rig):
    """Orion's review of PR #4941, round 2: a labeled row enters the calibration fit, and that fit unlocks
    effort medium. A label typed and then forgotten must not bind to a stick move minutes later."""
    from app.session import LABEL_TTL_S
    rig.go_live()
    res = rig.rt.set_label("moved", "juniper")
    assert res["expires_in_s"] == LABEL_TTL_S
    rig.run(LABEL_TTL_S - 5.0)
    assert rig.rt._pending_label() == ("moved", "juniper"), "still waiting inside its lifetime"
    rig.run(6.0)
    rig.rc_drive(0.5)
    rig.run(0.3)
    assert demo_rows(rig)[-1]["human_label"] is None, "the late drive is unlabeled, so it stays out of the fit"
    assert rig.rt._label is None
    rig.rt.set_label("not_moved", "juniper")  # a fresh label starts a fresh clock
    rig.rc_drive(0.5)
    rig.run(0.3)
    assert demo_rows(rig)[-1]["human_label"] == "not_moved"


def test_label_does_not_leak_into_the_next_session(rig):
    rig.go_live()
    rig.rt.set_label("moved", "juniper")
    rig.rt.end_session("ended_by_operator")
    rig.arm()
    rig.rc_drive()
    rig.run(0.3)
    rig.rc_drive(0.5)
    rig.run(0.3)
    assert demo_rows(rig)[-1]["human_label"] is None


def test_unlabeled_freshness_stick_move_spends_no_move_and_carries_no_label(rig):
    """Acceptance check 6e, runtime half: the stick move that refreshes RC freshness is an ordinary
    demonstration. It never spends moves_used and has human_label NULL, so the calibration fit (which
    reads only labeled rows) never sees it."""
    ls = rig.go_live()
    verdict, _ = rig.ask(ls.lease_id)
    assert verdict == "admitted"
    rig.finish_move()
    rig.run(3.1)
    before = ls.last_rc_mono
    for _ in range(3):
        rig.rc_drive(0.3)
        rig.run(0.3)
    rows = demo_rows(rig)
    assert len(rows) == 3 and all(d["human_label"] is None and d["trace_truncated"] is False for d in rows)
    assert ls.moves_used == 1 and ls.last_rc_mono > before and ls.status == "live"
    assert len({d["action_id"] for d in rows}) == 3


def test_trace_is_cut_at_30s_and_each_demonstration_has_its_own_cap(rig):
    ls = rig.go_live()
    rig.rc_drive(DEMO_TRACE_CAP_S + 2.0, dt=0.1)
    rig.run(0.5)
    rig.rc_drive(0.5)
    rig.run(0.5)
    long_drive, short_drive = demo_rows(rig)
    assert long_drive["trace_truncated"] is True
    assert long_drive["applied_trace"][-1][0] <= DEMO_TRACE_CAP_S * 1000, "nothing past 30 s is kept"
    assert 295 <= len(long_drive["applied_trace"]) <= 301
    assert long_drive["applied_trace"][-1][1:] == [60, 60], "a cut trace does not end on a made-up rest sample"
    w = [x for x in rig.fake.witnesses() if x["action_id"] == long_drive["action_id"]][0]
    assert w["ended_at"] - w["applied_at"] > DEMO_TRACE_CAP_S, "the witness still covers the whole drive"
    assert short_drive["trace_truncated"] is False and short_drive["applied_trace"][0][0] == 0
    assert ls.status == "live"


def test_trace_never_passes_the_schema_cap_at_a_fast_telemetry_rate():
    d = Demo(action_id="rc-x-1", lease_id="x", who="j", kind="drive", uno_session="1a2b3c4d", correlation_id="c",
             start_wall=0.0, start_mono=0.0, last_wall=0.0, last_mono=0.0)
    for n in range(2000):  # 100 Hz for 20 s: the sample cap hits before the 30 s cap
        d.add_rc_sample(50, 50, n * 0.01, n * 0.01)
    d.add_rest_sample(0, 0, 20.0)
    assert d.truncated is True and len(d.trace) == APPLIED_TRACE_MAX_SAMPLES - 1
    assert d.last_mono == pytest.approx(19.99), "the drive's end is still tracked after the cut"
    PhysicalBodyOutcomeV1(action_id="rc-x-1", correlation_id="c", status="completed", reason="rc_demonstration",
                          applied_left=50, applied_right=50, applied_trace=d.trace, trace_truncated=True)


def test_link_loss_mid_drive_keeps_the_partial_trace(rig):
    ls = rig.go_live()
    rig.tr.set_rc(0, 60)
    rig.run(0.5)
    rig.tr.unplug()
    rig.run(0.2)
    rows = demo_rows(rig)
    assert len(rows) == 1
    d = rows[0]
    assert (d["status"], d["reason"], d["source"]) == ("failed", "serial_disconnect", "rc")
    assert len(d["applied_trace"]) >= 8 and all(row[1:] == [60, 60] for row in d["applied_trace"])
    assert (ls.status, ls.ended_reason) == ("ended", "link_lost")


def test_a_drive_that_goes_quiet_is_closed_as_failed(rig):
    rig.go_live()
    rig.tr.set_rc(0, 60)
    rig.run(0.5)
    real_read = rig.tr.read_lines
    rig.tr.read_lines = lambda timeout_s: []  # the port stays open, the Uno says nothing
    rig.run(2.5)
    rig.tr.read_lines = real_read
    d = demo_rows(rig)[0]
    assert (d["status"], d["reason"]) == ("failed", "telemetry_lost") and d["applied_trace"]
