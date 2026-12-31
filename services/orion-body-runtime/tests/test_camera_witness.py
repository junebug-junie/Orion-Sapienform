"""Camera leaf + motion witness wiring (body car Phase 3 spec §3.1, §3.3;
acceptance check 2).

Runtime + REAL firmware core (obp_sim) + a fake Retina (no camera, no network):
- the camera leaf comes from Retina's health (observed / stale / unreachable /
  expected_offline), never from config;
- a late pair, a down Retina, a crashed witness thread and a camera off by
  policy all give motion_observed null, never false;
- the witness call is local HTTP, never an outbox row;
- the terminal outcome is always emitted, even when Retina is down.
"""

from __future__ import annotations

import json
import threading

import pytest

from app.bus import OUTCOME_CHANNEL, STATE_CHANNEL
from app.motion_gate import MotionRequest
from app.retina_link import RetinaLink, interpret_witness
from app.runtime import Runtime
from app.store import BodyStore
from sim import Clock, FakePublisher, SimTransport, build_sim

C920_STREAM0 = "HD Pro Webcam C920 at usb-0000:01:00.0-1.3, high speed : USB Audio\n\nCapture:\n  Status: Stop\n"


class FakeRetina:
    """Stands in for orion-body-retina's local HTTP. Records every call."""

    def __init__(self) -> None:
        self.health = {"enabled": True, "ring_last_frame_age_s": 0.2, "ring_frames": 15, "fps": 5.0}
        self.answer: dict = {"witness_reason": "uncalibrated", "motion_observed": None,
                             "peak_dx": 0, "peak_dy": 0, "peak_shift_px": 0.0, "peak_strength": 0.9}
        self.down = False
        self.calls: list[tuple[str, str, dict | None]] = []
        self.gate: threading.Event | None = None

    def __call__(self, method, url, body, timeout):
        self.calls.append((method, url, body))
        if self.down:
            raise ConnectionRefusedError("retina not listening")
        if url.endswith("/health"):
            return dict(self.health)
        if self.gate is not None:
            self.gate.wait(5.0)
        return dict(self.answer)

    def witness_calls(self):
        return [c for c in self.calls if c[1].endswith("/witness")]


@pytest.fixture(scope="session")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim"))


def _rig(sim_exe, *, camera_enabled=True, proc_asound_root=None):
    clock = Clock()
    tr = SimTransport(sim_exe, clock)
    pub = FakePublisher()
    fake = FakeRetina()
    link = RetinaLink("http://orion-body-retina:8000", camera_enabled=camera_enabled, http=fake, mono=clock.mono)
    rt = Runtime(transport=tr, store=BodyStore(":memory:"), publisher=pub, port="/dev/ttyUSB0",
                 wall=clock.wall, mono=clock.mono, node="test-hermes", require_durable_ack=False,
                 retina=link, proc_asound_root=proc_asound_root)
    return clock, tr, pub, rt, fake, link


@pytest.fixture
def rig(sim_exe):
    r = _rig(sim_exe)
    yield r
    r[1].kill()


def run(clock, rt, seconds: float, dt: float = 0.05) -> None:
    for _ in range(int(round(seconds / dt))):
        clock.advance(dt)
        rt.step(read_timeout=0)


def req(**kw) -> MotionRequest:
    base = dict(source="attended_operator", action_id="a-1", left=40, right=40, ttl_ms=300,
                correlation_id="c-1", who="tester", i_am_present=True)
    base.update(kw)
    return MotionRequest(**base)


def drive(clock, rt, **kw):
    run(clock, rt, 0.3)
    assert rt.tracker.link_ready
    assert rt.request_motion(req(**kw)).ok
    run(clock, rt, 1.0)
    assert rt.wait_witnesses(5.0)


def outcomes(rt, pub):
    rt.pump_once()
    return [json.loads(b)["payload"] for ch, b in pub.sent if ch == OUTCOME_CHANNEL]


def terminal(rt, pub, status="completed"):
    """The outcome carrying the witness. When Retina is called, the terminal outcome goes out first with no
    witness, and the witness follows as a second outcome with the same status and observed_at."""
    outs = [o for o in outcomes(rt, pub) if o["status"] == status]
    assert 1 <= len(outs) <= 2, outcomes(rt, pub)
    if len(outs) == 2:
        first, follow = outs
        assert first["witness_reason"] is None and first["motion_observed"] is None
        assert first["observed_at"] == follow["observed_at"]
    return outs[-1]


# ------------------------------------------------------------------ witness
def test_uncalibrated_pair_attaches_numbers_and_null(rig):
    clock, tr, pub, rt, fake, link = rig
    drive(clock, rt)
    out = terminal(rt, pub)
    assert out["witness_reason"] == "uncalibrated" and out["motion_observed"] is None
    assert out["witness"]["peak_strength"] == 0.9 and out["witness"]["anchor"] == "applied_at"
    (_, _, body), = fake.witness_calls()
    assert body["action_id"] == "a-1"
    # before cutoff = the applied time on the runtime's clock; ended after it
    assert body["applied_at"] == out["witness"]["anchor_at"] and body["ended_at"] > body["applied_at"]
    # The outcome's time is the drive's end, not when the witness answered.
    from datetime import datetime
    assert datetime.fromisoformat(out["observed_at"]).timestamp() == pytest.approx(body["ended_at"])


def test_the_pair_sent_to_retina_is_all_past_never_a_planned_end(rig):
    """Retina's clock guard (PR #6083) compares these two stamps against its own frame
    clock, so both must stamp things that had already happened when /witness went out. A
    planned end — applied_at + ttl_ms — would sit in the future, prove a lagging Retina
    that does not exist, and refuse a drive that really moved."""
    clock, tr, pub, rt, fake, link = rig
    drive(clock, rt, ttl_ms=300)
    (_, _, body), = fake.witness_calls()
    assert body["applied_at"] < body["ended_at"] <= clock.wall()
    assert clock.wall() - body["applied_at"] <= 1.5, "both stamps are this drive, not a plan for one"
    # This drive runs under a hub lease, and only an Orion-sourced move pins its before
    # frame (`if pd.req.source == "orion"`, runtime.py:322), so no /witness/pin goes out
    # here: Retina takes the before frame from the ring. That is the drive with no estimate
    # of its own — the one the guard answers `late_pair` / `missing=no_estimate` for.
    assert [c for c in fake.calls if c[1].endswith("/witness/pin")] == []


def test_witnessed_true_is_attached(rig):
    clock, tr, pub, rt, fake, link = rig
    fake.answer = {"witness_reason": "witnessed", "motion_observed": True, "peak_dx": 4, "peak_dy": 0,
                   "before_sha256": "a" * 64, "after_sha256": "b" * 64}
    drive(clock, rt)
    out = terminal(rt, pub)
    assert out["witness_reason"] == "witnessed" and out["motion_observed"] is True
    assert out["witness"]["before_sha256"] == "a" * 64


def test_late_pair_is_null_never_false(rig):
    clock, tr, pub, rt, fake, link = rig
    # Even if Retina wrongly sent false with late_pair, the runtime keeps null.
    fake.answer = {"witness_reason": "late_pair", "motion_observed": False, "missing": "after"}
    drive(clock, rt)
    out = terminal(rt, pub)
    assert out["witness_reason"] == "late_pair" and out["motion_observed"] is None


def test_retina_down_gives_device_down_and_outcome_still_emitted(rig):
    clock, tr, pub, rt, fake, link = rig
    fake.down = True
    drive(clock, rt)
    out = terminal(rt, pub)
    assert out["witness_reason"] == "device_down" and out["motion_observed"] is None
    assert "retina not listening" in out["witness"]["error"]


def test_crashed_witness_thread_still_emits_terminal_outcome(rig, monkeypatch):
    clock, tr, pub, rt, fake, link = rig

    def boom(*a, **k):
        raise RuntimeError("thread blew up")

    monkeypatch.setattr(link, "witness", boom)
    drive(clock, rt)
    out = terminal(rt, pub)
    assert out["witness_reason"] == "device_down" and out["motion_observed"] is None
    assert "thread blew up" in out["witness"]["error"]


def test_unknown_reason_from_retina_reads_device_down():
    assert interpret_witness({"witness_reason": "vibes", "motion_observed": True})[:2] == ("device_down", None)
    assert interpret_witness("nope")[:2] == ("device_down", None)
    # "witnessed" with no real bool verdict is a broken answer: downgraded, never kept as witnessed.
    assert interpret_witness({"witness_reason": "witnessed", "motion_observed": "yes"})[:2] == ("device_down", None)
    assert interpret_witness({"witness_reason": "witnessed"})[:2] == ("device_down", None)
    assert interpret_witness({"witness_reason": "weak_pair", "motion_observed": False})[:2] == ("weak_pair", None)


def test_weak_pair_from_retina_is_null_motion(rig):
    clock, tr, pub, rt, fake, link = rig
    fake.answer = {"witness_reason": "weak_pair", "motion_observed": None, "peak_strength": 0.04}
    drive(clock, rt)
    out = terminal(rt, pub)
    assert out["witness_reason"] == "weak_pair" and out["motion_observed"] is None


def test_camera_off_by_policy_is_policy_off_with_no_call(sim_exe):
    clock, tr, pub, rt, fake, link = _rig(sim_exe, camera_enabled=False)
    try:
        drive(clock, rt)
        out = terminal(rt, pub)
        assert out["witness_reason"] == "policy_off" and out["motion_observed"] is None
        assert fake.calls == []
    finally:
        tr.kill()


def test_retina_reporting_camera_off_is_policy_off(rig):
    clock, tr, pub, rt, fake, link = rig
    fake.health = {"enabled": False, "ring_last_frame_age_s": None, "ring_frames": 0, "fps": 5.0}
    link.poll_once()
    drive(clock, rt)
    assert terminal(rt, pub)["witness_reason"] == "policy_off"
    assert fake.witness_calls() == []


def test_gate_refusal_is_gate_refused_with_no_call(rig):
    clock, tr, pub, rt, fake, link = rig
    adm = rt.request_motion(req())  # link not open yet
    assert not adm.ok
    out = terminal(rt, pub, "rejected")
    assert out["witness_reason"] == "gate_refused" and out["motion_observed"] is None
    assert fake.witness_calls() == []


def test_witness_call_creates_no_outbox_row(rig):
    clock, tr, pub, rt, fake, link = rig
    fake.gate = threading.Event()  # hold Retina's answer
    run(clock, rt, 0.3)
    assert rt.request_motion(req()).ok
    run(clock, rt, 1.0)
    rows_during = [(r.event_id, r.channel) for r in rt.store.pending(1000)]
    assert len(fake.witness_calls()) == 1
    # While the witness call is in flight the terminal outcome is ALREADY in the outbox (Orion review 2 on
    # PR #4763): a power cut now loses only the witness, never the drive. It carries no witness fields.
    assert ("pbo-a-1-completed", OUTCOME_CHANNEL) in rows_during
    assert not any(eid.endswith("-witness") for eid, _ in rows_during)
    assert all(ch in (OUTCOME_CHANNEL, STATE_CHANNEL) for _, ch in rows_during)
    early = json.loads(next(r.body for r in rt.store.pending(1000) if r.event_id == "pbo-a-1-completed"))
    assert early["payload"]["witness_reason"] is None and early["payload"]["motion_observed"] is None
    fake.gate.set()
    assert rt.wait_witnesses(5.0)
    rows_after = [(r.event_id, r.channel) for r in rt.store.pending(1000)]
    new = [r for r in rows_after if r not in rows_during]
    # Exactly one new row: the witness follow-up, with its own outbox id. The control loop did not run
    # in between, so no state row could have been added.
    assert new == [("pbo-a-1-completed-witness", OUTCOME_CHANNEL)]
    late = json.loads(next(r.body for r in rt.store.pending(1000) if r.event_id == "pbo-a-1-completed-witness"))
    assert late["payload"]["witness_reason"] == "uncalibrated"
    assert late["payload"]["observed_at"] == early["payload"]["observed_at"]
    assert late["trace"]["outbox_event_id"] == "pbo-a-1-completed-witness"
    assert early["trace"]["outbox_event_id"] == "pbo-a-1-completed"


def test_shutdown_during_witness_keeps_the_terminal_row(rig):
    """Retina never answers and the daemon stops: the terminal outcome is still durable in the outbox."""
    clock, tr, pub, rt, fake, link = rig
    fake.gate = threading.Event()  # never set before shutdown
    run(clock, rt, 0.3)
    assert rt.request_motion(req()).ok
    run(clock, rt, 1.0)
    assert rt.wait_witnesses(0.05) is False, "witness still in flight"
    ids = {r.event_id for r in rt.store.pending(1000)}
    assert "pbo-a-1-completed" in ids and "pbo-a-1-completed-witness" not in ids
    assert rt.store.action_status("a-1") == "completed"
    fake.gate.set()
    assert rt.wait_witnesses(5.0)


# ------------------------------------------------------------- camera leaf
def _camera(rt, pub):
    rt._last_snap = -1e9
    rt._publish_cadence()
    return rt.tracker.snapshot(rt.wall(), rt.mono()).camera


def test_camera_leaf_observed_from_retina_health(rig):
    clock, tr, pub, rt, fake, link = rig
    link.poll_once()
    assert _camera(rt, pub).availability == "observed"


def test_a_camera_leaf_flip_logs_one_line(rig, capsys):
    """PR #4797 review round 2, question 9: a flip writes no durable row yet (issue #4799), so the runtime logs one
    line per availability change, and nothing while the availability holds."""
    clock, tr, pub, rt, fake, link = rig
    link.poll_once()
    _camera(rt, pub)
    clock.advance(0.5)
    _camera(rt, pub)
    fake.down = True
    clock.advance(61.0)                       # past CAMERA_POLL_MAX_AGE_S and the one-line-a-minute limit
    link.poll_once()
    assert _camera(rt, pub).availability == "unreachable"
    _camera(rt, pub)
    flips = [ln for ln in capsys.readouterr().out.splitlines() if "camera leaf" in ln]
    assert len(flips) == 2, flips
    assert "camera leaf unset -> observed" in flips[0]
    assert "camera leaf observed -> unreachable: retina health last answered" in flips[1]


def test_a_flapping_camera_logs_at_most_one_flip_line_a_minute(rig, capsys):
    """Review of the flip log: a camera alternating 1.9 s / 2.1 s frame ages crosses observed/stale every poll.
    One line a minute, and the next line counts the flips it skipped."""
    from app.runtime import CAMERA_FLIP_LOG_EVERY_S
    clock, tr, pub, rt, fake, link = rig
    for i in range(30):                       # 60 s of 2 s polls, flipping each time
        fake.health = dict(fake.health, ring_last_frame_age_s=1.9 if i % 2 == 0 else 2.1)
        link.poll_once()
        _camera(rt, pub)
        clock.advance(2.0)
    clock.advance(CAMERA_FLIP_LOG_EVERY_S)
    fake.health = dict(fake.health, ring_last_frame_age_s=1.9)   # the last loop poll left it stale
    link.poll_once()
    _camera(rt, pub)
    flips = [ln for ln in capsys.readouterr().out.splitlines() if "camera leaf" in ln]
    assert len(flips) == 2, flips
    assert "earlier flips not logged" in flips[1]


def test_camera_leaf_stays_observed_between_polls(rig):
    """Issue #4790: Retina said 0.2 s; 1.9 s later (just before the next 2 s poll) the leaf must
    still read observed. Adding the poll age gave 2.1 s and a stale flip on a live ring."""
    clock, tr, pub, rt, fake, link = rig
    link.poll_once()
    clock.advance(1.9)
    leaf = _camera(rt, pub)
    assert leaf.availability == "observed"
    assert leaf.value["ring_last_frame_age_s"] == 0.2


def test_camera_leaf_never_flaps_over_ten_minutes_of_live_ring(rig):
    """The issue's check: car idle, ring running, polls every 2 s, leaf read every 0.5 s ->
    observed the whole time, and no change event (no embodied_body_event row) from the camera."""
    from app.body_state import change_events
    clock, tr, pub, rt, fake, link = rig
    seen = set()
    prev = None
    kinds = []
    for i in range(1200):  # 600 s at 0.5 s
        if i % 4 == 0:
            fake.health = dict(fake.health, ring_last_frame_age_s=0.01 + (i % 3) * 0.1)
            link.poll_once()
        clock.advance(0.5)
        rt._refresh_senses()
        snap = rt.tracker.snapshot(rt.wall(), rt.mono())
        seen.add(snap.camera.availability)
        if prev is not None:
            kinds += [e["kind"] for e in change_events(prev, snap)]
        prev = snap
    assert seen == {"observed"}
    assert kinds == []


def test_camera_leaf_unreachable_when_polls_stop_answering(rig):
    """A cached answer older than 10 s means Retina is not answering: unreachable, not stale."""
    clock, tr, pub, rt, fake, link = rig
    link.poll_once()
    clock.advance(10.5)  # no poll since
    leaf = _camera(rt, pub)
    assert leaf.availability == "unreachable" and "last answered" in leaf.reason


def test_two_missed_polls_keep_the_camera_observed(rig):
    """PR #4797 review, question 4: a good poll, then two failed polls at the worst-case cycle (2 s wait +
    1 s timeout each): the camera stays observed until the third poll. A third failure in a row reads
    unreachable and names the poll error."""
    clock, tr, pub, rt, fake, link = rig
    link.poll_once()  # good, at t0
    fake.down = True
    for _ in range(2):
        clock.advance(3.0)
        link.poll_once()  # fails; the last good answer is kept
        assert _camera(rt, pub).availability == "observed"
    clock.advance(3.0)  # t0 + 9 s: the third poll is due and has not landed yet
    assert _camera(rt, pub).availability == "observed"
    link.poll_once()  # third failure in a row
    clock.advance(1.5)  # t0 + 10.5 s
    leaf = _camera(rt, pub)
    assert leaf.availability == "unreachable"
    assert "last answered" in leaf.reason and "last poll error" in leaf.reason
    fake.down = False
    link.poll_once()  # Retina answers again
    assert _camera(rt, pub).availability == "observed"


def test_camera_flip_is_a_state_publish_never_a_change_row(rig):
    """Camera availability is in signature() (a flip publishes the state now) but never in
    change_events(): a camera flip writes no embodied_body_event row."""
    from app.body_state import change_events, signature
    clock, tr, pub, rt, fake, link = rig
    link.poll_once()
    rt._refresh_senses()
    a = rt.tracker.snapshot(rt.wall(), rt.mono())
    fake.health = dict(fake.health, ring_last_frame_age_s=10.0)
    link.poll_once()
    rt._refresh_senses()
    b = rt.tracker.snapshot(rt.wall(), rt.mono())
    assert (a.camera.availability, b.camera.availability) == ("observed", "stale")
    assert signature(a) != signature(b)
    assert change_events(a, b) == []


def test_camera_leaf_unreachable_when_retina_down(rig):
    clock, tr, pub, rt, fake, link = rig
    fake.down = True
    link.poll_once()
    assert _camera(rt, pub).availability == "unreachable"


def test_camera_leaf_unreachable_before_first_poll(rig):
    clock, tr, pub, rt, fake, link = rig
    # Config says enabled; no health yet. Config is not evidence.
    assert _camera(rt, pub).availability == "unreachable"


def test_camera_leaf_expected_offline_by_policy(sim_exe):
    clock, tr, pub, rt, fake, link = _rig(sim_exe, camera_enabled=False)
    try:
        link.poll_once()
        leaf = _camera(rt, pub)
        assert leaf.availability == "expected_offline" and leaf.observed_at is None
        assert fake.calls == []  # policy off: Retina is never asked
    finally:
        tr.kill()


def test_camera_and_audio_leaves_are_published_in_state(sim_exe, tmp_path):
    card = tmp_path / "card1"
    card.mkdir()
    (card / "stream0").write_text(C920_STREAM0)
    clock, tr, pub, rt, fake, link = _rig(sim_exe, proc_asound_root=str(tmp_path))
    try:
        link.poll_once()
        run(clock, rt, 0.3)
        rt.pump_once()
        st = [json.loads(b)["payload"] for ch, b in pub.sent if ch == STATE_CHANNEL][-1]
        assert st["camera"]["availability"] == "observed"
        assert st["audio"]["availability"] == "observed"
    finally:
        tr.kill()


def test_health_poll_never_runs_on_the_control_loop(rig):
    clock, tr, pub, rt, fake, link = rig
    run(clock, rt, 0.5)
    # step() only reads the cached health; no HTTP happened without poll_once/start.
    assert fake.calls == []
