"""Phase 6 Orion move admission on the Pi (spec 6.3; acceptance checks 1, 5 runtime half, 6b, 6f).

Runtime + REAL firmware core (obp_sim) + fake clock + fake Retina. A request is the bytes orion-cortex-exec
would publish; the verdict is made on the control loop.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

from app.bus import ACTION_REQUEST_CHANNEL, RequestListener
from app.motion_gate import MotionRequest
from app.runtime import REQUEST_QUEUE_MAX
from app.session import SessionConfig
from orion.grammar.acts import stable_act_id
from orion.schemas.physical_body import ADMISSION_REASON_PREFIX, COMPLETED_NO_ENCODERS_REASON
from p6 import NeverAppliedSim, NoAckSim, Rig
from sim import build_sim

WHY = "I want to see what is past the chair leg"


@pytest.fixture(scope="session")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim_p6_admit"))


@pytest.fixture
def rig(sim_exe):
    r = Rig(sim_exe)
    yield r
    r.kill()


# ------------------------------------------------------------------ admitted
def test_admitted_move_runs_once_and_every_row_names_orion(rig, capsys):
    ls = rig.go_live()
    verdict, action_id = rig.ask(ls.lease_id, motion="spin_left", effort="low", duration_ms=400, why=WHY)
    assert verdict == "admitted" and action_id.startswith("orion-")
    assert rig.motor_lines()[-1].endswith(" -110 110 400"), "speeds from the table, ttl_ms == duration_ms"
    assert ls.moves_used == 1 and rig.store.lease(ls.lease_id)["moves_used"] == 1
    rig.run(0.1)
    snap = rig.rt.tracker.snapshot(rig.clock.wall(), rig.clock.mono())
    assert (snap.control_mode, snap.command_owner) == ("ORION_COMMAND", "orion_cortex")
    assert snap.orion_session.moves_used == 1
    rig.finish_move()
    outs = rig.outcomes(action_id)
    assert [o["status"] for o in outs] == ["accepted", "applied", "completed", "completed"]
    for o in outs:
        assert (o["source"], o["who"], o["orion_session_id"], o["why"]) == ("orion", "orion", ls.lease_id, WHY)
        assert (o["requested_left"], o["requested_right"], o["requested_ttl_ms"]) == (-110, 110, 400)
        assert o["retry_after_s"] is None and o["human_label"] is None and o["demo_kind"] is None
    final = outs[-1]
    assert final["reason"] == COMPLETED_NO_ENCODERS_REASON
    assert (final["applied_left"], final["applied_right"]) == (-110, 110)
    assert final["witness_reason"] == "uncalibrated" and final["motion_observed"] is None
    assert rig.store.action_status(action_id) == "completed"
    assert ls.status == "live", "a completed move nobody witnessed does not end the lease"
    assert f"motion admitted action_id={action_id}" in capsys.readouterr().out


def test_first_outcome_carries_both_traverse_acts_and_only_the_first(rig):
    """Acceptance check 5, runtime half."""
    ls = rig.go_live()
    verdict, action_id = rig.ask(ls.lease_id)
    assert verdict == "admitted"
    rig.finish_move()
    outs = rig.outcomes(action_id)
    acts = outs[0]["traverse_acts"]
    assert outs[0]["status"] == "accepted" and len(acts) == 2
    assert acts[0]["act_id"] == stable_act_id("orion-body-runtime", "traverse", action_id)
    assert acts[1]["act_id"] == stable_act_id("orion-body-runtime", "traverse", f"{action_id}:motion_witnessed")
    assert [a["expect"]["signal_id"] for a in acts] == ["motor_applied", "motion_witnessed"]
    assert {a["actor"] for a in acts} == {"orion-body-runtime"} and {a["verb"] for a in acts} == {"traverse"}
    assert {a["object_ref"] for a in acts} == {f"embodied_action:{action_id}"}
    assert all(o["traverse_acts"] is None for o in outs[1:]), "later rows of the same action open nothing"


def test_attended_nudge_opens_no_act_and_spends_no_orion_move(rig):
    ls = rig.go_live()
    done = []
    nudge = MotionRequest(source="attended_operator", action_id="attended-1", left=40, right=40, ttl_ms=300,
                          correlation_id="c-1", who="juniper", i_am_present=True)
    assert rig.rt.request_motion(nudge, on_done=done.append).ok
    rig.finish_move()
    outs = rig.outcomes("attended-1")
    assert done[0]["status"] == "completed" and all(o["traverse_acts"] is None and o["why"] is None for o in outs)
    assert {o["orion_session_id"] for o in outs} == {ls.lease_id}, "a nudge inside a session names the session"
    assert ls.moves_used == 0


def test_one_orion_move_at_a_time(rig):
    ls = rig.go_live()
    verdict, first = rig.ask(ls.lease_id, duration_ms=1000)
    assert verdict == "admitted"
    rig.run(0.2)
    verdict, second = rig.ask(ls.lease_id)
    assert verdict == "gate:busy"
    out = rig.outcomes(second)
    assert len(out) == 1 and out[0]["status"] == "rejected" and out[0]["reason"] == "gate:busy"
    assert out[0]["traverse_acts"] is None and out[0]["source"] == "orion"
    assert ls.moves_used == 1 and len(rig.motor_lines()) == 1, "a gate refusal spends no move"
    rig.finish_move()
    assert rig.outcomes(first)[-1]["status"] == "completed"


def test_gate_refusal_of_an_orion_request_keeps_the_gate_prefix(rig):
    ls = rig.go_live()
    rig.clock.advance(0.8)  # the Uno went quiet: admission passes, the gate does not
    verdict, action_id = rig.ask(ls.lease_id)
    assert verdict == "gate:telemetry_stale"
    out = rig.outcomes(action_id)[0]
    assert out["reason"] == "gate:telemetry_stale" and not out["reason"].startswith(ADMISSION_REASON_PREFIX)
    assert out["traverse_acts"] is None and ls.moves_used == 0 and not rig.motor_lines()


def test_medium_is_allowed_only_when_retina_reports_a_threshold(rig):
    ls = rig.go_live()
    verdict, refused = rig.ask(ls.lease_id, effort="medium")
    assert verdict == "admission:effort_not_allowed"
    assert rig.rt.tracker.camera.value["witness_calibrated"] is False
    rig.fake.health["witness_threshold"] = 0.35  # Juniper set ORION_BODY_WITNESS_MIN_STRENGTH on Retina
    rig.link.poll_once()
    rig.run(0.3)
    assert rig.rt.tracker.camera.value["witness_calibrated"] is True
    assert rig.states()[-1]["camera"]["value"]["witness_calibrated"] is True, "the verb reads it from state"
    verdict, action_id = rig.ask(ls.lease_id, effort="medium", motion="back")
    assert verdict == "admitted"
    assert rig.motor_lines()[-1].endswith(" -150 -150 300")
    rig.finish_move()
    assert rig.outcomes(refused)[0]["requested_left"] == 150, "the refused row still names the table cell asked for"


# ------------------------------------------------------------------ refusals before the gate
def _stale(r, ls):
    return r.ask(ls.lease_id, age_s=6.0)


def _from_the_future(r, ls):
    return r.ask(ls.lease_id, age_s=-6.0)


def _unknown(r, ls):
    return r.ask("session:juniper:0000000000000000000000000000dead")


def _ended(r, ls):
    r.rt.end_session("ended_by_operator")
    return r.ask(ls.lease_id)


def _expired(r, ls):
    r.run(57.0, dt=0.25)  # the lease was armed for 1 min
    return r.ask(ls.lease_id)


def _moves_used(r, ls):
    ls.moves_used = ls.moves_max  # the budget is spent, the lease not yet ended
    return r.ask(ls.lease_id)


def _rc_stale(r, ls):
    ls.last_rc_mono -= r.rt.cfg.rc_fresh_s + 1.0
    return r.ask(ls.lease_id)


def _too_soon_after_sticks(r, ls):
    r.rc_drive()
    return r.ask(ls.lease_id)


def _too_soon_after_a_move(r, ls):
    verdict, _ = r.ask(ls.lease_id)
    assert verdict == "admitted"
    r.finish_move(1.0)
    r.run(1.0)
    return r.ask(ls.lease_id)


def _medium(r, ls):
    return r.ask(ls.lease_id, effort="medium")


REFUSALS = [
    ("request_stale", _stale, False), ("request_stale", _from_the_future, False),
    ("lease_unknown", _unknown, False), ("lease_ended", _ended, False), ("lease_expired", _expired, False),
    ("lease_moves_used", _moves_used, False), ("rc_proof_stale", _rc_stale, True),
    ("too_soon", _too_soon_after_sticks, True), ("too_soon", _too_soon_after_a_move, True),
    ("effort_not_allowed", _medium, False),
]


@pytest.mark.parametrize("word,scenario,has_retry", REFUSALS, ids=[f"{w}:{f.__name__}" for w, f, _ in REFUSALS])
def test_each_admission_refusal_spends_nothing(sim_exe, word, scenario, has_retry):
    """Acceptance check 1: every refusal before the gate carries the admission: prefix, spends no move,
    opens no act and sends nothing to the Uno; too_soon and rc_proof_stale carry retry_after_s."""
    r = Rig(sim_exe, cfg=SessionConfig(idle_s=600.0))
    try:
        ls = r.go_live(minutes=1)
        asked_lease = ls.lease_id
        verdict, action_id = scenario(r, ls)
        assert verdict == f"admission:{word}"
        out = r.outcomes(action_id)
        assert len(out) == 1, "one rejected row, nothing else"
        o = out[0]
        assert o["status"] == "rejected" and o["reason"] == ADMISSION_REASON_PREFIX + word
        assert (o["source"], o["who"], o["why"]) == ("orion", "orion", WHY)
        assert o["traverse_acts"] is None and o["applied_left"] is None and o["command_id"] is None
        assert o["requested_ttl_ms"] == 300 and abs(o["requested_left"]) in (110, 150)
        assert o["witness_reason"] == "gate_refused" and o["motion_observed"] is None
        if word == "lease_unknown":
            assert o["orion_session_id"] != asked_lease
        else:
            assert o["orion_session_id"] == asked_lease
        if has_retry:
            assert 0 < o["retry_after_s"] <= 3.0
        else:
            assert o["retry_after_s"] is None
        spent = 1 if scenario is _too_soon_after_a_move else 0
        if scenario is not _moves_used:
            assert ls.moves_used == spent
        assert len(r.motor_lines()) == spent, "a refused request never reaches the Uno"
        assert r.store.action_status(action_id) == "rejected"
        if word in ("rc_proof_stale", "too_soon", "effort_not_allowed", "request_stale", "lease_unknown"):
            assert ls.status == "live", "the refusal does not end the session"
    finally:
        r.kill()


def test_a_repeated_action_id_publishes_nothing_new(rig):
    ls = rig.go_live()
    verdict, action_id = rig.ask(ls.lease_id)
    assert verdict == "admitted"
    rig.finish_move()
    rig.run(3.1)
    before = rig.outcomes(action_id)
    verdict, _ = rig.ask(ls.lease_id, action_id=action_id)
    assert verdict == "duplicate_action_id"
    assert rig.outcomes(action_id) == before and len(rig.motor_lines()) == 1 and ls.moves_used == 1


# ------------------------------------------------------------------ invalid payloads (6b)
REMOVED_FIELDS = {"max_speed": 80, "timeout_ms": 5000, "stop_conditions": ["obstacle"], "goal_ref": "door",
                  "state_ref": "pbs-1", "deadline_at": "2026-12-09T00:00:00Z", "expected_outcome_ref": "x"}


@pytest.mark.parametrize("field", sorted(REMOVED_FIELDS))
def test_payload_with_a_removed_field_is_answered_request_invalid(rig, field):
    ls = rig.go_live()
    verdict, action_id = rig.ask(ls.lease_id, extra={field: REMOVED_FIELDS[field]})
    assert verdict == "admission:request_invalid"
    out = rig.outcomes(action_id)
    assert len(out) == 1 and out[0]["status"] == "rejected" and out[0]["reason"] == "admission:request_invalid"
    assert out[0]["source"] == "orion" and out[0]["orion_session_id"] == ls.lease_id and out[0]["why"] == WHY
    assert out[0]["traverse_acts"] is None and out[0]["requested_left"] is None
    assert ls.moves_used == 0 and not rig.motor_lines() and ls.status == "live"


@pytest.mark.parametrize("extra", [{"duration_ms": 1500}, {"duration_ms": 100}, {"motion": "strafe"},
                                   {"effort": "high"}, {"why": ""}, {"skill": "dance"}, {"body_id": "other-body"},
                                   {"left": 120, "right": 120}])
def test_out_of_contract_requests_are_request_invalid(rig, extra):
    ls = rig.go_live()
    verdict, action_id = rig.ask(ls.lease_id, extra=extra)
    assert verdict == "admission:request_invalid"
    assert rig.outcomes(action_id)[0]["reason"] == "admission:request_invalid" and not rig.motor_lines()


def test_invalid_payload_without_an_action_id_only_logs(rig, capsys):
    ls = rig.go_live()
    before = len(rig.outcomes())
    assert rig.rt._handle_action_request(rig.wire(ls.lease_id, drop=("action_id",))) is None
    assert rig.rt._handle_action_request(b"not json") is None
    assert rig.rt._handle_action_request(b'{"payload": 7}') is None
    assert len(rig.outcomes()) == before and not rig.motor_lines() and ls.status == "live"
    out = capsys.readouterr().out
    assert "no readable action_id" in out and "not a JSON envelope" in out


# ------------------------------------------------------------------ the bus path: listener queues, loop decides
def test_request_listener_only_queues_and_the_control_loop_decides(rig, monkeypatch):
    ls = rig.go_live()
    wire = rig.wire(ls.lease_id, action_id="orion-bus-1")
    stop = threading.Event()
    subscribed = []

    class _PubSub:
        def __init__(self):
            self.queue = [{"type": "subscribe", "data": 1}, {"type": "message", "data": wire}]

        def subscribe(self, ch):
            subscribed.append(ch)

        def get_message(self, timeout=1.0):
            if self.queue:
                return self.queue.pop(0)
            stop.set()
            return None

        def close(self):
            pass

    class _Redis:
        @classmethod
        def from_url(cls, url, **kw):
            return cls()

        def pubsub(self, **kw):
            return _PubSub()

    monkeypatch.setitem(sys.modules, "redis", types.SimpleNamespace(Redis=_Redis))
    listener = RequestListener("redis://fake:6379/0", rig.rt.enqueue_action_request, log=lambda m: None)
    listener.run(stop)
    assert subscribed == [ACTION_REQUEST_CHANNEL] == ["orion:physical_body:action_request"]
    assert listener.received == 1
    assert not rig.motor_lines() and rig.rt.pending is None, "the listener thread decided nothing"
    assert not rig.outcomes("orion-bus-1")
    rig.run(0.05)  # one control-loop step drains the queue
    assert len(rig.motor_lines()) == 1 and rig.rt.pending.req.action_id == "orion-bus-1"
    rig.finish_move()
    assert rig.outcomes("orion-bus-1")[-1]["status"] == "completed"


def test_request_flood_is_dropped_not_queued_without_bound(rig, capsys):
    ls = rig.go_live()
    for n in range(REQUEST_QUEUE_MAX + 3):
        rig.rt.enqueue_action_request(rig.wire(ls.lease_id, action_id=f"orion-flood-{n}"))
    assert rig.rt.requests_dropped == 3
    assert "action request dropped" in capsys.readouterr().out
    rig.run(0.05)
    assert len(rig.motor_lines()) == 1, "one move at a time, whatever arrives"
    rig.finish_move()


# ------------------------------------------------------------------ trouble end (6f)
@pytest.mark.parametrize("transport,status,reason", [(NoAckSim, "failed", "no_ack_from_uno"),
                                                     (NeverAppliedSim, "timeout", None)])
def test_failed_or_timeout_orion_move_ends_the_lease(sim_exe, transport, status, reason):
    r = Rig(sim_exe, transport_cls=transport)
    try:
        ls = r.go_live()
        verdict, action_id = r.ask(ls.lease_id)
        assert verdict == "admitted"
        r.finish_move()
        final = r.outcomes(action_id)[-1]
        assert final["status"] == status and (reason is None or final["reason"] == reason)
        assert (ls.status, ls.ended_reason) == ("ended", f"trouble:{status}")
        rows = r.session_ended_rows()
        assert len(rows) == 1 and rows[0]["change_to"] == f"trouble:{status}"
        assert rows[0]["change_detail"] == {"lease_id": ls.lease_id, "who": "juniper", "moves_used": 1, "moves_max": 10}
        r.run(3.1)
        verdict, next_id = r.ask(ls.lease_id)
        assert verdict == "admission:lease_ended", "Juniper re-arms after trouble"
        assert r.outcomes(next_id)[0]["traverse_acts"] is None
    finally:
        r.kill()


def test_failed_attended_nudge_does_not_end_the_lease(sim_exe):
    r = Rig(sim_exe, transport_cls=NoAckSim)
    try:
        ls = r.go_live()
        done = []
        r.rt.request_motion(MotionRequest(source="attended_operator", action_id="attended-9", left=40, right=40,
                                          ttl_ms=300, correlation_id="c", who="juniper", i_am_present=True),
                            on_done=done.append)
        r.finish_move()
        assert done[0]["status"] == "failed" and ls.status == "live", "only an Orion outcome is Orion's trouble"
    finally:
        r.kill()


def test_cable_pulled_mid_move_reads_link_lost_not_trouble(rig):
    """Unit half of live check 11b: the row is failed serial_disconnect, the session ends link_lost."""
    ls = rig.go_live()
    verdict, action_id = rig.ask(ls.lease_id, duration_ms=1000)
    assert verdict == "admitted"
    rig.run(0.2)
    rig.tr.unplug()
    rig.run(0.2)
    final = rig.outcomes(action_id)[-1]
    assert final["status"] == "failed" and final["reason"].startswith("serial_disconnect")
    assert (ls.status, ls.ended_reason) == ("ended", "link_lost")
    assert [s["change_to"] for s in rig.session_ended_rows()] == ["link_lost"]


def test_completed_move_with_no_witness_verdict_keeps_the_lease(rig):
    ls = rig.go_live()
    for answer in ({"witness_reason": "uncalibrated", "motion_observed": None},
                   {"witness_reason": "late_pair", "motion_observed": None, "missing": "before_pin_expired"},
                   {"witness_reason": "witnessed", "motion_observed": False}):
        rig.fake.answer = answer
        verdict, action_id = rig.ask(ls.lease_id)
        assert verdict == "admitted"
        rig.finish_move()
        final = rig.outcomes(action_id)[-1]
        assert final["status"] == "completed" and final["witness_reason"] == answer["witness_reason"]
        assert ls.status == "live", "the rule reads status words only, never the witness"
        rig.run(3.1)
    assert ls.moves_used == 3 and not rig.session_ended_rows()


# ------------------------------------------------------------------ Retina pin
def test_orion_move_and_rc_start_each_pin_a_before_frame(rig):
    ls = rig.go_live()
    arm_pin = rig.fake.pins()
    assert [p["kind"] for p in arm_pin] == ["rc"] and arm_pin[0]["duration_ms"] is None
    assert arm_pin[0]["action_id"] == f"rc-{ls.lease_id}-1"
    verdict, action_id = rig.ask(ls.lease_id, duration_ms=500)
    assert verdict == "admitted"
    assert len(rig.fake.pins()) == 1, "pinned when the Uno shows it applied, not when it is sent"
    rig.finish_move()
    pin = rig.fake.pins()[-1]
    assert pin["action_id"] == action_id and pin["kind"] == "orion" and pin["duration_ms"] == 500
    witness = [w for w in rig.fake.witnesses() if w["action_id"] == action_id][0]
    assert pin["at"] == witness["applied_at"], "the pin names the same instant the witness call does"
    order = [c[1].rsplit("/", 1)[-1] for c in rig.fake.calls if c[2] and c[2].get("action_id") == action_id]
    assert order == ["pin", "witness"], "the pin lands before the witness asks for its frame"


def test_a_failed_pin_never_blocks_the_move_or_its_outcome(rig, capsys):
    ls = rig.go_live()
    rig.fake.pin_down = True
    verdict, action_id = rig.ask(ls.lease_id)
    assert verdict == "admitted"
    rig.finish_move()
    assert rig.outcomes(action_id)[-1]["status"] == "completed" and ls.status == "live"
    assert "witness pin not kept" in capsys.readouterr().out


def test_no_pin_and_no_witness_when_the_camera_is_not_wired(sim_exe):
    r = Rig(sim_exe, retina=False)
    try:
        ls = r.go_live()
        verdict, action_id = r.ask(ls.lease_id)
        assert verdict == "admitted"
        r.finish_move()
        outs = r.outcomes(action_id)
        assert [o["status"] for o in outs] == ["accepted", "applied", "completed"]
        assert outs[-1]["witness_reason"] is None
        verdict, _ = r.ask(ls.lease_id, effort="medium")
        assert verdict == "admission:too_soon"
        r.run(3.1)
        verdict, _ = r.ask(ls.lease_id, effort="medium")
        assert verdict == "admission:effort_not_allowed", "no camera leaf reads uncalibrated"
    finally:
        r.kill()


# ------------------------------------------------------------------ the Pi image has pydantic and redis only
def test_runtime_imports_without_sqlalchemy():
    """The runtime builds the traverse acts itself (orion.grammar.body_act_build). The Pi image has no
    sqlalchemy, so the import chain must not need it."""
    service = Path(__file__).resolve().parents[1]
    repo = Path(__file__).resolve().parents[3]
    code = ("import sys; sys.modules['sqlalchemy'] = None\n"
            "import app.runtime, app.cli, app.session, app.motion_table\n"
            "from orion.grammar.body_act_build import build_traverse_acts\n"
            "assert len(build_traverse_acts('orion-x')) == 2\n"
            "assert not [m for m in sys.modules if m.startswith('sqlalchemy.')]\n"
            "print('pure')")
    res = subprocess.run([sys.executable, "-c", code], cwd=service, capture_output=True, text=True,
                         env={"PYTHONPATH": f"{service}:{repo}", "PATH": "/usr/bin:/bin"})
    assert res.returncode == 0 and "pure" in res.stdout, res.stderr[-800:]


def test_outcome_json_is_what_the_schema_accepts(rig):
    from orion.schemas.physical_body import PhysicalBodyOutcomeV1

    ls = rig.go_live()
    verdict, action_id = rig.ask(ls.lease_id)
    rig.finish_move()
    refused, refused_id = rig.ask(ls.lease_id)
    assert (verdict, refused) == ("admitted", "admission:too_soon")
    for o in rig.outcomes(action_id) + rig.outcomes(refused_id):
        PhysicalBodyOutcomeV1.model_validate(json.loads(json.dumps(o)))
