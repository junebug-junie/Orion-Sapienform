"""Camera and audio leaves (body car Phase 3 spec §3.1, D1; acceptance check 2)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app import senses

NOW = datetime(2026, 12, 8, 20, 5, tzinfo=timezone.utc)

C920_STREAM0 = """HD Pro Webcam C920 at usb-0000:01:00.0-1.3, high speed : USB Audio

Capture:
  Status: Stop
  Interface 3
    Altset 1
    Format: S16_LE
    Channels: 2
    Endpoint: 0x83 (3 IN) (ASYNC)
    Rates: 16000
"""

PLAYBACK_ONLY_STREAM0 = """Some USB DAC at usb-0000:01:00.0-1.4, full speed : USB Audio

Playback:
  Status: Stop
  Interface 1
"""


def _card(root: Path, n: int, stream0: str | None) -> None:
    d = root / f"card{n}"
    d.mkdir(parents=True)
    if stream0 is not None:
        (d / "stream0").write_text(stream0)


def test_audio_observed_with_c920_capture(tmp_path):
    _card(tmp_path, 0, None)  # bcm2835 headphones: no stream0
    _card(tmp_path, 1, C920_STREAM0)
    leaf = senses.audio_leaf(tmp_path, now=NOW)
    assert leaf.availability == "observed" and leaf.observed_at == NOW
    assert leaf.value["cards"][0]["card"] == "card1"
    assert leaf.value["cards"][0]["name"] == "HD Pro Webcam C920"
    assert leaf.value["capture"] is True
    assert leaf.value["playback"] is False
    assert leaf.value["playback_cards"] == []


def test_audio_observed_when_usb_playback_is_present(tmp_path):
    _card(tmp_path, 0, None)  # bcm2835 headphones: no stream0, not the speaker
    _card(tmp_path, 4, PLAYBACK_ONLY_STREAM0)
    leaf = senses.audio_leaf(tmp_path, now=NOW)
    assert leaf.availability == "observed"
    assert leaf.value["capture"] is False
    assert leaf.value["playback"] is True
    assert leaf.value["cards"] == []
    assert leaf.value["playback_cards"][0]["card"] == "card4"
    assert leaf.value["playback_cards"][0]["name"] == "Some USB DAC"


def test_audio_reports_mic_and_speaker_together(tmp_path):
    _card(tmp_path, 1, C920_STREAM0)
    _card(tmp_path, 4, PLAYBACK_ONLY_STREAM0)
    leaf = senses.audio_leaf(tmp_path, now=NOW)
    assert leaf.value["capture"] is True and leaf.value["playback"] is True
    assert [row["card"] for row in leaf.value["cards"]] == ["card1"]
    assert [row["card"] for row in leaf.value["playback_cards"]] == ["card4"]


def test_audio_unreachable_when_proc_asound_missing(tmp_path):
    leaf = senses.audio_leaf(tmp_path / "nope", now=NOW)
    assert leaf.availability == "unreachable"


def test_audio_never_runs_arecord(tmp_path, monkeypatch):
    import subprocess

    def boom(*a, **k):
        raise AssertionError("audio_leaf must not run a subprocess")

    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    _card(tmp_path, 1, C920_STREAM0)
    assert senses.audio_leaf(tmp_path, now=NOW).availability == "observed"


@pytest.mark.parametrize(
    "age,expected",
    [(0.0, "observed"), (1.9, "observed"), (2.0, "stale"), (29.9, "stale"), (30.0, "unreachable"), (85.0, "unreachable")],
)
def test_camera_leaf_by_ring_frame_age(age, expected):
    leaf = senses.camera_leaf({"ring_last_frame_age_s": age}, True, now=NOW)
    assert leaf.availability == expected
    assert leaf.observed_at == NOW - timedelta(seconds=age)


def test_camera_age_is_retinas_own_not_plus_poll_age():
    """Issue #4790: Retina said 0.01 s at a poll 1.99 s ago -> observed (was stale at 2.0)."""
    leaf = senses.camera_leaf({"ring_last_frame_age_s": 0.01, "poll_age_s": 1.99}, True, now=NOW)
    assert leaf.availability == "observed"
    assert leaf.value == {"ring_last_frame_age_s": 0.01, "poll_age_s": 1.99, "witness_calibrated": False}
    assert leaf.observed_at == NOW - timedelta(seconds=2.0)


def test_camera_leaf_carries_clock_skew_when_retina_reports_it():
    """The body-ring clock-skew guard: the newest pin-time offset and its age ride the
    leaf so a permanently skewed clock is visible on state, not only in a warning log."""
    health = {"ring_last_frame_age_s": 0.2, "clock_skew_s": -0.412, "clock_skew_age_s": 12.0}
    leaf = senses.camera_leaf(health, True, now=NOW)
    assert leaf.value["clock_skew_s"] == -0.412 and leaf.value["clock_skew_age_s"] == 12.0


def test_camera_leaf_clock_skew_null_until_measured():
    health = {"ring_last_frame_age_s": 0.2, "clock_skew_s": None, "clock_skew_age_s": None}
    leaf = senses.camera_leaf(health, True, now=NOW)
    assert leaf.value["clock_skew_s"] is None and leaf.value["clock_skew_age_s"] is None


def test_camera_leaf_clock_skew_absent_from_an_older_retina_reads_absent():
    leaf = senses.camera_leaf({"ring_last_frame_age_s": 0.2}, True, now=NOW)
    assert "clock_skew_s" not in leaf.value and "clock_skew_age_s" not in leaf.value


def test_camera_leaf_clock_skew_garbage_reads_none_never_a_number():
    health = {"ring_last_frame_age_s": 0.2, "clock_skew_s": "skew?", "clock_skew_age_s": True}
    leaf = senses.camera_leaf(health, True, now=NOW)
    assert leaf.value["clock_skew_s"] is None and leaf.value["clock_skew_age_s"] is None


def test_camera_leaf_skew_number_must_be_finite():
    """inf / NaN would ride the leaf into body state and out to Postgres as a number no
    comparison behaves sanely on."""
    health = {"ring_last_frame_age_s": 0.2, "clock_skew_s": float("inf"),
              "clock_skew_min_abs_s": float("nan")}
    leaf = senses.camera_leaf(health, True, now=NOW)
    assert leaf.value["clock_skew_s"] is None and leaf.value["clock_skew_min_abs_s"] is None


def test_camera_leaf_carries_the_skew_spread_that_separates_a_slow_pin_from_a_skew():
    """The estimate is one-way (offset + request latency), so a single over-limit sample
    cannot tell a skewed clock from a jammed pin call. The spread can: latency varies
    call to call, an offset does not."""
    health = {"ring_last_frame_age_s": 0.2, "clock_skew_s": 0.5, "clock_skew_age_s": 1.0,
              "clock_skew_min_abs_s": 0.04, "clock_skew_max_abs_s": 0.5}
    leaf = senses.camera_leaf(health, True, now=NOW)
    assert leaf.value["clock_skew_min_abs_s"] == 0.04
    assert leaf.value["clock_skew_max_abs_s"] == 0.5


def test_camera_leaf_carries_clock_refusal_counts_verbatim():
    """From inside the motion record a clock guard that refuses every drive looks exactly
    like a car that never moved, so Retina counts its refusals and the leaf copies them.
    An empty dict is a real answer (nothing refused); None means not reported."""
    health = {"ring_last_frame_age_s": 0.2, "clock_refusals": {"clock_skew": 3, "clock_lag": 1}}
    assert senses.camera_leaf(health, True, now=NOW).value["clock_refusals"] == {"clock_skew": 3, "clock_lag": 1}
    assert senses.camera_leaf({**health, "clock_refusals": {}}, True, now=NOW).value["clock_refusals"] == {}
    assert senses.camera_leaf({**health, "clock_refusals": None}, True, now=NOW).value["clock_refusals"] is None
    assert senses.camera_leaf({**health, "clock_refusals": ["nope"]}, True, now=NOW).value["clock_refusals"] is None
    assert "clock_refusals" not in senses.camera_leaf({"ring_last_frame_age_s": 0.2}, True, now=NOW).value


def test_camera_leaf_drops_unusable_refusal_counts_and_keeps_the_rest():
    health = {"ring_last_frame_age_s": 0.2,
              "clock_refusals": {"clock_lag": -1, "before_order": True, "clock_skew": 2}}
    leaf = senses.camera_leaf(health, True, now=NOW)
    assert leaf.value["clock_refusals"] == {"clock_skew": 2}


@pytest.mark.parametrize("poll_age,expected", [(5.0, "observed"), (9.0, "observed"), (10.0, "observed"),
                                               (10.01, "unreachable"), (60.0, "unreachable"),
                                               (float("inf"), "unreachable"), (float("nan"), "unreachable")])
def test_camera_unreachable_when_the_poll_is_old(poll_age, expected):
    leaf = senses.camera_leaf({"ring_last_frame_age_s": 0.1, "poll_age_s": poll_age}, True, now=NOW)
    assert leaf.availability == expected


def test_poll_max_age_tolerates_two_missed_polls():
    """PR #4797 review, question 4: a good poll, two failed polls, and the third poll's worst-case landing all fit
    under the limit (3 cycles of wait + timeout), so a live Retina never reads unreachable on two misses."""
    from app.retina_link import HEALTH_POLL_S, HEALTH_TIMEOUT_S
    assert senses.CAMERA_POLL_MAX_AGE_S > 3 * (HEALTH_POLL_S + HEALTH_TIMEOUT_S)


def test_unreachable_reason_names_the_poll_error():
    leaf = senses.camera_leaf({"ring_last_frame_age_s": 0.1, "poll_age_s": 12.0, "poll_error": "TimeoutError: t"},
                              True, now=NOW)
    assert leaf.availability == "unreachable" and "last poll error: TimeoutError: t" in leaf.reason


def test_camera_unreachable_when_retina_does_not_answer():
    leaf = senses.camera_leaf(None, True, now=NOW)
    assert leaf.availability == "unreachable" and "did not answer" in leaf.reason


def test_camera_unreachable_when_ring_empty():
    assert senses.camera_leaf({"status": "ok"}, True, now=NOW).availability == "unreachable"
    assert senses.camera_leaf({"last_frame_age_s": None}, True, now=NOW).availability == "unreachable"


def test_camera_off_by_policy_is_expected_offline_and_ageless():
    leaf = senses.camera_leaf({"ring_last_frame_age_s": 0.1}, False, now=NOW)
    assert leaf.availability == "expected_offline" and leaf.observed_at is None


def test_camera_leaf_never_reads_config_as_observed():
    # Enabled with no health is not "observed": config alone proves nothing.
    assert senses.camera_leaf(None, True, now=NOW).availability != "observed"


# ------------------------------------------------------------------ Phase 6: witness_calibrated (seam 6)
@pytest.mark.parametrize("threshold,calibrated", [(0.35, True), (1, True), (0.0, True), (None, False),
                                                  ("0.35", False), (True, False), (float("nan"), False)])
def test_witness_calibrated_only_from_a_real_threshold(threshold, calibrated):
    """True only when Retina's health reports a number in witness_threshold. The Cortex verb and the
    runtime both refuse effort=medium on anything else."""
    health = {"ring_last_frame_age_s": 0.2, "witness_threshold": threshold}
    assert senses.witness_calibrated(health) is calibrated
    for age in (0.2, 5.0, 45.0):  # observed, stale, unreachable-by-frame-age: all built from a fresh answer
        leaf = senses.camera_leaf(dict(health, ring_last_frame_age_s=age), True, now=NOW)
        assert leaf.value["witness_calibrated"] is calibrated


def test_no_fresh_retina_answer_never_reads_calibrated():
    assert senses.witness_calibrated(None) is False
    assert senses.witness_calibrated({"ring_last_frame_age_s": 0.2}) is False, "key absent (older Retina)"
    calibrated = {"ring_last_frame_age_s": 0.2, "witness_threshold": 0.35}
    for leaf in (senses.camera_leaf(None, True, now=NOW),
                 senses.camera_leaf(calibrated, False, now=NOW),                       # camera off by policy
                 senses.camera_leaf(dict(calibrated, poll_age_s=60.0), True, now=NOW),  # Retina stopped answering
                 senses.camera_leaf({"witness_threshold": 0.35}, True, now=NOW)):      # ring empty
        assert "witness_calibrated" not in (leaf.value or {}), "absent reads uncalibrated"
