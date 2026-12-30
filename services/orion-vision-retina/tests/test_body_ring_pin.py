"""Pinned before frames for the body ring (body car Phase 6 spec 6.4 "Ring
length (issue #4791)", acceptance checks 6c and 12) and the pre/post
calibration rule. Fake frames, fake clock, no camera, no network, no sleep."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import body_ring
from app.body_ring import BodyRingService, FrameRing, create_app, pin_age_s

TEST_THRESHOLD = 0.3  # test calibration only; the live threshold waits on issue #4744
FPS = 5.0
STEP = 1.0 / FPS


def _scene(seed: int = 1, h: int = 540, w: int = 700) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(h, w)))
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    f *= 1.0 / (1.0 + (np.hypot(kx, ky) / 0.02) ** 2)
    s = np.real(np.fft.ifft2(f))
    s = (s - s.min()) / (s.max() - s.min())
    return (20.0 + 120.0 * s).astype(np.uint8)


BIG = _scene()
STILL = np.dstack([BIG[30:510, 30:670]] * 3)   # 640x480 BGR
MOVED = np.dstack([BIG[30:510, 46:686]] * 3)   # the view shifted 16 px (4 px at 160x120)


class Rig:
    """A camera on a fake clock: run_to(t) pushes one frame every 0.2 s up to t
    and sets the clock to t. The scene shows STILL until `moved_from`, MOVED after."""

    def __init__(self, start: float = 999.0, *, threshold=None, enabled=True, moved_from: float = float("inf")):
        self.t = start
        self.k = 0                       # frames pushed so far; frame k has ts start + k * STEP
        self.start = start
        self.moved_from = moved_from
        self.ring = FrameRing(seconds=3.0, fps=FPS)
        self.svc = BodyRingService(enabled=enabled, ring=self.ring, strength_threshold=threshold,
                                   clock=lambda: self.t, sleep=self._sleep)
        self.ring.push(start, STILL)

    def _sleep(self, s: float) -> None:
        self.t += s

    def run_to(self, t: float) -> "Rig":
        while True:
            ts = round(self.start + (self.k + 1) * STEP, 6)
            if ts > t + 1e-9:
                break
            self.k += 1
            self.ring.push(ts, MOVED if ts >= self.moved_from else STILL)
        self.t = t
        return self

    def pin(self, action_id: str, kind: str, duration_ms=None, at=None) -> dict:
        return self.svc.pin(action_id, self.t if at is None else at, kind, duration_ms)

    def pins(self) -> int:
        return self.svc.health()["pins"]


# ------------------------------------------------------------------ pin ages
def test_pin_age_rc_60s_orion_duration_plus_5s_at_most_6s():
    assert pin_age_s("rc", None) == 60.0 and pin_age_s("rc", 200) == 60.0
    assert pin_age_s("orion", 200) == pytest.approx(5.2)
    assert pin_age_s("orion", 1000) == 6.0
    assert pin_age_s("orion", 30_000) == 6.0      # never longer than 6 s
    assert pin_age_s("orion", None) == 6.0


# ------------------------------------------------- acceptance check 12 (unit)
def test_a_5s_rc_drive_with_a_pin_gets_a_real_pair_not_late_pair():
    # RC starts at 1000.0 and ends at 1005.0. The ring holds 3 s.
    rig = Rig(moved_from=1000.2).run_to(1000.0)
    assert rig.pin("rc-lease-1", "rc") == {"pinned": True}
    rig.run_to(1005.6)
    assert rig.ring.snapshot()[0].ts > 1000.0     # the before frame has left the ring
    answer, frames = rig.svc.witness("rc-lease-1", applied_at=1000.0, ended_at=1005.0)
    assert answer["witness_reason"] == "uncalibrated"          # a real pair; no threshold set yet
    assert answer["before_source"] == "pin"
    assert answer["before_ts"] == pytest.approx(1000.0)        # newest ring frame at or before "at"
    assert answer["after_ts"] == pytest.approx(1005.4)         # first frame >= ended_at + 0.3
    assert abs(answer["peak_dx"]) == 4 and answer["peak_dy"] == 0
    assert len(frames) == 2 and {f.action_id for f in frames} == {"rc-lease-1"}


def test_the_same_5s_drive_without_a_pin_is_late_pair():
    # The control for the test above: the pin is what makes the pair.
    rig = Rig(moved_from=1000.2).run_to(1005.6)
    answer, frames = rig.svc.witness("rc-lease-1", applied_at=1000.0, ended_at=1005.0)
    assert answer["witness_reason"] == "late_pair" and answer["missing"] == "before"
    assert frames == []


def test_a_calibrated_5s_rc_drive_reads_witnessed_moved():
    rig = Rig(threshold=TEST_THRESHOLD, moved_from=1000.2).run_to(1000.0)
    rig.pin("rc-lease-2", "rc")
    rig.run_to(1005.6)
    answer, _ = rig.svc.witness("rc-lease-2", 1000.0, 1005.0)
    assert answer["witness_reason"] == "witnessed" and answer["motion_observed"] is True


# -------------------------------------------------------- acceptance check 6c
def test_two_action_ids_pinned_3s_apart_keep_two_frames():
    # An Orion move at 1000.0, an RC drive 3 s later. Two pins, two keys.
    rig = Rig(moved_from=1001.0).run_to(1000.0)
    assert rig.pin("orion-a", "orion", 1000)["pinned"] is True
    rig.run_to(1003.0)
    assert rig.pin("rc-lease-1", "rc")["pinned"] is True
    assert rig.pins() == 2
    rig.run_to(1004.0)
    a, _ = rig.svc.witness("orion-a", 1000.0, 1001.0)          # its late witness call
    assert a["before_source"] == "pin" and a["before_ts"] == pytest.approx(1000.0)
    assert abs(a["peak_dx"]) == 4                              # STILL before, MOVED after
    assert rig.pins() == 1                                     # the RC pin is untouched
    rig.run_to(1009.0)
    b, _ = rig.svc.witness("rc-lease-1", 1003.0, 1008.0)
    assert b["before_source"] == "pin" and b["before_ts"] == pytest.approx(1003.0)
    assert b["before_sha256"] != a["before_sha256"]            # neither overwrote the other
    assert b["peak_dx"] == 0                                   # MOVED before, MOVED after
    assert rig.pins() == 0


def test_an_rc_pin_never_evicts_an_orion_pin_within_its_age():
    rig = Rig().run_to(1000.0)
    for i in range(4):                                         # four Orion pins, all inside their age
        assert rig.pin(f"orion-{i}", "orion", 1000)["pinned"] is True
        rig.run_to(1000.0 + 0.4 * (i + 1))
    assert rig.pins() == 4
    assert rig.pin("rc-lease-1", "rc") == {"pinned": False, "reason": "slots_full"}
    assert rig.pins() == 4
    rig.run_to(1003.0)
    for i in range(4):                                         # every Orion pin is still there
        answer, _ = rig.svc.witness(f"orion-{i}", 1000.0 + 0.4 * i, 1001.0 + 0.4 * i)
        assert answer["before_source"] == "pin", i
    # The refused RC pin left nothing behind: its witness uses the ring as before Phase 6.
    # A fresh zero-skew sibling estimate lets it reach the verdict; without any estimate
    # bracketing the drive the witness refuses (missing=no_estimate) instead of guessing.
    assert rig.pin("clock-sibling", "rc")["pinned"] is True
    answer, _ = rig.svc.witness("rc-lease-1", 1001.6, 1002.0)
    assert answer["before_source"] == "ring"


def test_a_new_rc_pin_takes_the_oldest_rc_slot_not_an_orion_one():
    rig = Rig().run_to(1000.0)
    order = [("rc-1", "rc"), ("orion-1", "orion"), ("rc-2", "rc"), ("orion-2", "orion")]
    for i, (aid, kind) in enumerate(order):
        assert rig.pin(aid, kind, 1000 if kind == "orion" else None)["pinned"] is True
        rig.run_to(1000.0 + 0.4 * (i + 1))
    assert rig.pin("rc-3", "rc") == {"pinned": True}
    assert [p.action_id for p in rig.svc.pins.live(rig.t)] == ["orion-1", "rc-2", "orion-2", "rc-3"]
    answer, frames = rig.svc.witness("rc-1", 1000.0, 1001.0)
    assert answer == {"witness_reason": "late_pair", "motion_observed": None, "missing": "before_pin_evicted"}
    assert frames == []


def test_an_orion_pin_with_no_witness_call_expires_at_duration_plus_5s():
    rig = Rig().run_to(1000.0)
    assert rig.pin("orion-a", "orion", 500)["pinned"] is True  # age 0.5 + 5 = 5.5 s
    rig.run_to(1005.4)
    assert rig.pins() == 1
    rig.run_to(1005.6)
    assert rig.pins() == 0
    answer, frames = rig.svc.witness("orion-a", 1000.0, 1000.5)
    assert answer == {"witness_reason": "late_pair", "motion_observed": None, "missing": "before_pin_expired"}
    assert frames == []
    # The reason is told once. A second call for that action is a plain ring miss.
    again, _ = rig.svc.witness("orion-a", 1000.0, 1000.5)
    assert again["witness_reason"] == "late_pair" and again["missing"] == "before"


def test_orion_pins_every_3s_with_no_witness_calls_never_fill_the_map():
    rig = Rig().run_to(1000.0)
    seen = []
    for i in range(4):                                         # t, t+3 s, t+6 s, t+9 s
        rig.run_to(1000.0 + 3.0 * i)
        assert rig.pin(f"orion-{i}", "orion", 1000)["pinned"] is True
        seen.append(rig.pins())
    assert seen == [1, 2, 2, 2] and max(seen) < body_ring.PIN_SLOTS
    assert [p.action_id for p in rig.svc.pins.live(rig.t)] == ["orion-2", "orion-3"]


def test_full_map_gives_up_expired_then_oldest_rc_then_aged_orion():
    rig = Rig().run_to(1000.0)
    rig.pin("rc-old", "rc")
    rig.run_to(1000.4)
    rig.pin("rc-new", "rc")
    rig.run_to(1000.8)
    rig.pin("orion-short", "orion", 200)                       # expires at 1006.0
    rig.run_to(1005.0)
    rig.pin("orion-long", "orion", 1000)                       # expires at 1011.0
    assert rig.pins() == 4

    # 1. An expired pin goes first, though rc-old is older.
    rig.run_to(1006.2)
    assert rig.pin("n1", "rc") == {"pinned": True}
    assert [p.action_id for p in rig.svc.pins.live(rig.t)] == ["rc-old", "rc-new", "orion-long", "n1"]
    assert rig.svc.witness("orion-short", 1000.8, 1001.0)[0]["missing"] == "before_pin_expired"

    # 2. Nothing expired: the oldest RC pin goes, then the next oldest.
    rig.run_to(1006.4)
    assert rig.pin("n2", "orion", 1000) == {"pinned": True}
    assert rig.svc.witness("rc-old", 1000.0, 1006.0)[0]["missing"] == "before_pin_evicted"
    rig.run_to(1006.6)
    assert rig.pin("n3", "orion", 1000) == {"pinned": True}
    rig.run_to(1006.8)
    assert rig.pin("n4", "orion", 1000) == {"pinned": True}
    assert [p.action_id for p in rig.svc.pins.live(rig.t)] == ["orion-long", "n2", "n3", "n4"]

    # 3. Only Orion pins inside their age are left: nobody gives up a slot.
    rig.run_to(1007.0)
    assert rig.pin("n5", "rc") == {"pinned": False, "reason": "slots_full"}
    assert rig.pin("n6", "orion", 1000) == {"pinned": False, "reason": "slots_full"}
    # ... until the oldest Orion pin is past its age.
    rig.run_to(1011.0)
    assert rig.pin("n7", "rc") == {"pinned": True}
    assert [p.action_id for p in rig.svc.pins.live(rig.t)] == ["n2", "n3", "n4", "n7"]
    assert rig.svc.witness("orion-long", 1005.0, 1006.0)[0]["missing"] == "before_pin_expired"


def test_an_rc_pin_expires_after_60s():
    rig = Rig().run_to(1000.0)
    rig.pin("rc-lease-9", "rc")
    rig.run_to(1059.8)
    assert rig.pins() == 1
    rig.run_to(1060.0)
    assert rig.pins() == 0
    assert rig.svc.witness("rc-lease-9", 1000.0, 1059.0)[0]["missing"] == "before_pin_expired"


def test_the_witness_call_itself_finds_an_expired_pin_with_no_health_or_pin_call_between():
    # Nothing else touches the pin map between the pin and its late witness call: the witness call
    # must do the age check on its own (the runtime's health poll is not what frees a pin).
    rig = Rig(moved_from=1000.2).run_to(1000.0)
    assert rig.pin("orion-a", "orion", 1000)["pinned"] is True
    rig.run_to(1006.0)                                         # 1 s + 5 s: at the age, to the tick
    answer, frames = rig.svc.witness("orion-a", 1000.0, 1001.0)
    assert answer == {"witness_reason": "late_pair", "motion_observed": None, "missing": "before_pin_expired"}
    assert frames == []
    rc = Rig(moved_from=1000.2).run_to(1000.0)
    assert rc.pin("rc-lease-1", "rc")["pinned"] is True
    rc.run_to(1060.4)
    assert rc.svc.witness("rc-lease-1", 1000.0, 1060.0)[0]["missing"] == "before_pin_expired"


def test_one_tick_before_its_age_the_pin_is_still_used():
    # The control for the test above: 0.2 s earlier the same call gets the pinned pair.
    rig = Rig(moved_from=1000.2).run_to(1000.0)
    rig.pin("orion-a", "orion", 1000)
    rig.run_to(1005.8)
    answer, _ = rig.svc.witness("orion-a", 1000.0, 1001.0)
    assert answer["before_source"] == "pin" and answer["witness_reason"] == "uncalibrated"


def test_pin_age_counts_from_the_pin_call_not_from_at():
    # The pin call arrives 0.9 s after "at". The age (6 s) runs from the call: 1001.0 + 6 = 1007.0.
    rig = Rig().run_to(1001.0)
    assert rig.pin("orion-a", "orion", 1000, at=1000.1)["pinned"] is True
    rig.run_to(1006.8)
    assert rig.pins() == 1                                     # from "at" it would be gone at 1006.1
    rig.run_to(1007.0)
    assert rig.pins() == 0


# ------------------------------------------------------------ pin life cycle
def test_a_witness_call_frees_its_own_pin_and_a_second_pin_keeps_the_first_frame():
    rig = Rig(moved_from=1000.2).run_to(1000.0)
    assert rig.pin("orion-a", "orion", 600)["pinned"] is True
    rig.run_to(1000.6)
    assert rig.pin("orion-a", "orion", 600) == {"pinned": True}   # a repeated pin call
    assert rig.pins() == 1
    rig.run_to(1001.2)
    answer, _ = rig.svc.witness("orion-a", 1000.0, 1000.6)
    assert answer["before_source"] == "pin" and answer["before_ts"] == pytest.approx(1000.0)
    assert rig.pins() == 0


def test_the_pin_holds_the_newest_frame_at_or_before_at_even_when_the_call_is_late():
    rig = Rig().run_to(1001.0)                                 # the pin call arrives 1 s after "at"
    assert rig.pin("orion-a", "orion", 1000, at=1000.1)["pinned"] is True
    assert rig.svc.pins.live(rig.t)[0].frame.ts == pytest.approx(1000.0)


def test_a_pin_is_refused_when_off_down_or_past_the_ring_and_leaves_nothing():
    off = Rig(enabled=False).run_to(1000.0)
    assert off.pin("a", "rc") == {"pinned": False, "reason": "policy_off"}
    down = Rig().run_to(1000.0)
    down.t = 1003.0                                            # no frame for 3 s
    assert down.pin("a", "rc") == {"pinned": False, "reason": "device_down"}
    late = Rig().run_to(1010.0)                                # "at" left the 3 s ring long ago
    assert late.pin("a", "rc", at=1000.0) == {"pinned": False, "reason": "no_before_frame"}
    assert late.pins() == 0
    with pytest.raises(ValueError):
        late.svc.pin("a", 1010.0, "juniper")


def test_a_pin_is_refused_when_the_ring_has_a_gap_of_more_than_1s_before_at():
    # The camera dropped out from 1000.0 to 1001.8. A frame from before the gap is not a before frame.
    rig = Rig().run_to(1000.0)
    rig.ring.push(1001.8, STILL)
    rig.ring.push(1002.0, STILL)
    rig.t = 1002.0
    assert rig.pin("orion-a", "orion", 1000, at=1001.7) == {"pinned": False, "reason": "no_before_frame"}
    assert rig.pins() == 0
    assert rig.pin("orion-b", "orion", 1000, at=1000.9) == {"pinned": True}   # 0.9 s after a frame: kept
    assert rig.svc.pins.live(rig.t)[0].frame.ts == pytest.approx(1000.0)


def test_a_witness_with_no_pin_uses_the_ring_as_before():
    rig = Rig(moved_from=1000.2).run_to(1001.4)
    assert rig.pin("clock-sibling", "rc")["pinned"] is True   # zero-skew estimate: the verdict needs one
    answer, _ = rig.svc.witness("a-1", applied_at=1000.0, ended_at=1000.5)
    assert answer["before_source"] == "ring"
    assert answer["before_ts"] == pytest.approx(999.8)         # newest frame older than applied_at
    assert answer["after_ts"] == pytest.approx(1000.8)


# ------------------------------------------- health: witness_threshold (seam 6)
def test_health_reports_witness_threshold_null_until_calibrated():
    assert Rig().run_to(1000.0).svc.health()["witness_threshold"] is None
    h = Rig(threshold=0.42).run_to(1000.0).svc.health()
    assert h["witness_threshold"] == 0.42
    assert h["pins"] == 0 and h["pin_slots"] == 4


# -------------------------------- pre/post calibration: no answer is re-scored
def test_a_witness_answered_before_the_threshold_was_set_stays_uncalibrated():
    rig = Rig(moved_from=1000.2).run_to(1000.0)                # no threshold: uncalibrated
    rig.pin("orion-before", "orion", 500)
    rig.run_to(1001.4)
    before, _ = rig.svc.witness("orion-before", 1000.0, 1000.5)
    assert before["witness_reason"] == "uncalibrated" and before["motion_observed"] is None
    assert before["threshold"] is None
    assert before["peak_strength"] > 0 and before["peak_shift_px"] >= 2   # the numbers are still reported
    stored = copy.deepcopy(before)                             # what the runtime sent on to the table

    rig.svc.strength_threshold = TEST_THRESHOLD                # Juniper sets ORION_BODY_WITNESS_MIN_STRENGTH
    assert rig.svc.health()["witness_threshold"] == TEST_THRESHOLD
    rig.moved_from = 1004.2                                    # back on the first view, then the next move at 1004.2
    rig.run_to(1004.0)
    rig.pin("orion-after", "orion", 500)
    rig.run_to(1005.4)
    after, _ = rig.svc.witness("orion-after", 1004.0, 1004.5)
    assert after["witness_reason"] == "witnessed" and after["threshold"] == TEST_THRESHOLD
    assert after["motion_observed"] is True

    # The earlier answer is what it was: nothing re-scores it, and Retina keeps
    # nothing of that action to re-score (its pin is gone, the ring moved on).
    assert before == stored
    assert rig.pins() == 0
    again, frames = rig.svc.witness("orion-before", 1000.0, 1000.5)
    assert again["witness_reason"] == "late_pair" and again["motion_observed"] is None and frames == []


def test_a_weak_pair_after_calibration_still_carries_the_threshold_and_the_scores():
    # Acceptance check 13b reads witness->>'threshold' and witness_reason from the stored row. A calibrated
    # answer that gives no verdict (weak_pair) carries both, and the scores, like a witnessed one.
    rig = Rig(threshold=0.99).run_to(1000.0)
    rig.pin("orion-weak", "orion", 500)
    noise = np.random.default_rng(5).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    for i in range(1, 8):
        rig.ring.push(round(1000.0 + i * STEP, 6), noise)
    rig.t = 1001.4
    answer, frames = rig.svc.witness("orion-weak", 1000.0, 1000.5)
    assert answer["witness_reason"] == "weak_pair" and answer["motion_observed"] is None
    assert answer["threshold"] == 0.99 and answer["before_source"] == "pin"
    assert 0 <= answer["peak_strength"] < 0.99 and "peak_shift_px" in answer
    assert len(frames) == 2


# ---------------------------------------------------------------- endpoints
class Sink:
    def __init__(self):
        self.announced = []

    def upload(self, data: bytes) -> str:
        import hashlib

        return hashlib.sha256(data).hexdigest()

    async def announce(self, ptr) -> None:
        self.announced.append(ptr)


def test_endpoints_pin_then_witness_uses_the_pin():
    rig = Rig(moved_from=1000.2).run_to(1000.0)
    sink = Sink()
    with TestClient(create_app(rig.svc, upload=sink.upload, announce=sink.announce)) as c:
        assert "witness_threshold" in c.get("/health").json()
        r = c.post("/witness/pin", json={"action_id": "rc-lease-1", "at": 1000.0, "kind": "rc", "duration_ms": None})
        assert r.status_code == 200 and r.json() == {"pinned": True}
        assert c.get("/health").json()["pins"] == 1
        rig.run_to(1005.6)
        w = c.post("/witness", json={"action_id": "rc-lease-1", "applied_at": 1000.0, "ended_at": 1005.0}).json()
        assert w["witness_reason"] == "uncalibrated" and w["before_source"] == "pin" and w["upload"] == "queued"
        assert c.get("/health").json()["pins"] == 0


def test_pin_endpoint_passes_duration_ms_on_so_a_short_move_frees_its_pin_sooner():
    # {action_id, at, kind, duration_ms}: a 200 ms move's pin lives 5.2 s, not the 6 s of a pin with no duration.
    rig = Rig().run_to(1000.0)
    sink = Sink()
    with TestClient(create_app(rig.svc, upload=sink.upload, announce=sink.announce)) as c:
        body = {"action_id": "orion-a", "at": 1000.0, "kind": "orion", "duration_ms": 200}
        assert c.post("/witness/pin", json=body).json() == {"pinned": True}
        assert c.post("/witness/pin", json=dict(body, action_id="orion-b", duration_ms=None)).json() == {"pinned": True}
        rig.run_to(1005.0)
        assert c.get("/health").json()["pins"] == 2
        rig.run_to(1005.4)
        assert [p.action_id for p in rig.svc.pins.live(rig.t)] == ["orion-b"]
        w = c.post("/witness", json={"action_id": "orion-a", "applied_at": 1000.0, "ended_at": 1000.2}).json()
        assert w == {"witness_reason": "late_pair", "motion_observed": None, "missing": "before_pin_expired"}
        # A refused pin is a 200 with the reason, not an HTTP error: the runtime logs it and uses the ring.
        r = c.post("/witness/pin", json={"action_id": "late", "at": 990.0, "kind": "rc", "duration_ms": None})
        assert r.status_code == 200 and r.json() == {"pinned": False, "reason": "no_before_frame"}


@pytest.mark.parametrize("body", [
    {"at": 1000.0, "kind": "rc"},                                          # no action_id
    {"action_id": "a", "kind": "rc"},                                      # no at
    {"action_id": "a", "at": 1000.0},                                      # no kind
    {"action_id": "a", "at": 1000.0, "kind": "juniper"},                   # unknown kind
    {"action_id": " ", "at": 1000.0, "kind": "rc"},                        # blank action_id
    {"action_id": "a", "at": "soon", "kind": "orion"},
    {"action_id": "a", "at": 1000.0, "kind": "orion", "duration_ms": "500"},
    {"action_id": "a", "at": 1000.0, "kind": "orion", "duration_ms": True},
    {"action_id": "a", "at": 1000.0, "kind": "orion", "duration_ms": -1},
    ["not", "an", "object"],
])
def test_pin_endpoint_refuses_a_bad_body_and_pins_nothing(body):
    rig = Rig().run_to(1000.0)
    sink = Sink()
    with TestClient(create_app(rig.svc, upload=sink.upload, announce=sink.announce)) as c:
        assert c.post("/witness/pin", json=body).status_code == 400
    assert rig.pins() == 0
