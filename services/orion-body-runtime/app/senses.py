"""Camera and audio leaves for PhysicalBodyStateV1 (body car Phase 3 spec §3.1, D1).

Pure functions. The runtime calls them on each state snapshot; nothing here
publishes, opens a device, or runs a subprocess.

- audio_leaf: the C920 mic and a USB speaker, read from /proc/asound.
  Never runs `arecord`: as user hermes (not in the `audio` group)
  `arecord -l` prints "no soundcards found", which produced the false
  not_fitted on 2026-12-05. The Pi headphone jack and HDMI are not the speaker.
- camera_leaf: from Retina's local health on Hermes (age of the newest
  in-memory ring frame), never from config and never from uploads.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from orion.schemas.physical_body import PhysicalBodyLeafV1

AUDIO_SOURCE = "proc_asound"
CAMERA_SOURCE = "retina_local_health"

# Camera leaf ages (spec §3.1): a ring frame within 2 s is observed; 2-30 s
# is stale; 30 s or more (or no answer from Retina) is unreachable.
# The age is the one Retina reported at poll time. The runtime polls every 2 s,
# so adding the time since the poll put a live ring near the 2 s line and the
# leaf flipped observed/stale (issue #4790). The poll's own age is judged
# apart: an answer older than CAMERA_POLL_MAX_AGE_S means Retina is not
# answering (the poll thread is stuck or polls keep failing), so unreachable.
# CAMERA_POLL_MAX_AGE_S tolerates two missed polls (Orion's review of PR #4797,
# question 4). One cycle is HEALTH_POLL_S (2 s wait) + HEALTH_TIMEOUT_S (1 s
# worst-case request) = 3 s. A good poll lands at t0; two failed polls end by
# t0 + 6 s; the third poll lands by t0 + 9 s. 10 s is above that, and a third
# failure in a row (age past 10 s) reads unreachable. A failed poll keeps the
# last good answer (RetinaLink.poll_once). So "observed" can describe a frame
# up to 2 s + 10 s old in the worst case; observed_at always carries the true
# frame time (now - poll age - frame age). A leaf flip writes no durable row
# (issue #4799); the state publish carries the reason, with the poll error.
CAMERA_OBSERVED_MAX_AGE_S = 2.0
CAMERA_UNREACHABLE_AGE_S = 30.0
CAMERA_POLL_MAX_AGE_S = 10.0

# Health keys Retina may report for the newest ring frame age, in seconds.
_CAMERA_AGE_KEYS = ("ring_last_frame_age_s", "last_frame_age_s")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _read(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _usb_stream_cards(root: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """USB-Audio cards split into capture and playback.

    Only USB-Audio cards have a stream0 file. Its first line names the device.
    A line "Capture:" or "Playback:" starts that section. The Pi headphone
    jack and HDMI cards have no stream0, so they are not the speaker.
    """
    capture: list[dict[str, str]] = []
    playback: list[dict[str, str]] = []
    try:
        cards = sorted(p for p in root.glob("card[0-9]*") if p.is_dir())
    except OSError:
        return capture, playback
    for card in cards:
        text = _read(card / "stream0")
        if not text:
            continue
        lines = text.splitlines()
        has_capture = any(line.strip() == "Capture:" for line in lines)
        has_playback = any(line.strip() == "Playback:" for line in lines)
        if not has_capture and not has_playback:
            continue
        first = lines[0].strip() if lines else ""
        name = first.split(" at ", 1)[0].strip() or card.name
        row = {"card": card.name, "name": name, "stream": str(card / "stream0")}
        if has_capture:
            capture.append(row)
        if has_playback:
            playback.append(row)
    return capture, playback


def audio_leaf(
    proc_asound_root: str | Path = "/proc/asound",
    now: Optional[datetime] = None,
) -> PhysicalBodyLeafV1:
    """observed when a USB-Audio card has a Capture or Playback section.

    unreachable when /proc/asound is missing, unreadable, or has neither.
    playback is true only when a USB stream0 has a Playback section.
    """

    t = now or _utcnow()
    root = Path(proc_asound_root)
    capture, playback = _usb_stream_cards(root)
    if capture or playback:
        return PhysicalBodyLeafV1(
            availability="observed",
            observed_at=t,
            source=AUDIO_SOURCE,
            value={
                "cards": capture,
                "playback_cards": playback,
                "capture": bool(capture),
                "playback": bool(playback),
            },
        )
    return PhysicalBodyLeafV1(
        availability="unreachable",
        observed_at=t,
        source=AUDIO_SOURCE,
        reason=f"no USB-Audio card with a Capture or Playback section under {root}",
    )


def _frame_age_s(health: Mapping[str, Any]) -> Optional[float]:
    for key in _CAMERA_AGE_KEYS:
        raw = health.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            age = float(raw)
        except (TypeError, ValueError):
            continue
        if age == age and age >= 0.0:  # not NaN
            return age
    return None


def _poll_age_s(health: Mapping[str, Any]) -> float:
    """Seconds since Retina gave this answer (0 when the caller did not say)."""
    raw = health.get("poll_age_s")
    if raw is None or isinstance(raw, bool):
        return 0.0
    try:
        age = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(age):
        return float("inf")  # unreadable as a time: treat the answer as too old
    return age if age > 0.0 else 0.0


def witness_calibrated(health: Optional[Mapping[str, Any]]) -> bool:
    """True only when Retina's health reports a real witness threshold (Phase 6 seam: "witness_threshold",
    a float once ORION_BODY_WITNESS_MIN_STRENGTH is set from the labeled pairs, issue #4744; else null).
    Absent, null, a bool or a non-number all read uncalibrated."""
    if health is None:
        return False
    raw = health.get("witness_threshold")
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return False
    return math.isfinite(raw)


def clock_refusal_counts(raw: Any) -> Optional[dict[str, int]]:
    """Retina's clock-guard refusal counts, copied honestly: a dict of non-negative ints,
    or None when Retina reported something that is not counts. An empty dict is a real
    answer (the guards have refused nothing); None means not reported. Both differ from
    a car that never moved: this counts drives refused for a named clock reason."""
    if not isinstance(raw, dict):
        return None
    return {str(k): v for k, v in raw.items()
            if isinstance(v, int) and not isinstance(v, bool) and v >= 0}


def camera_leaf(
    health: Optional[Mapping[str, Any]],
    enabled: bool,
    now: Optional[datetime] = None,
) -> PhysicalBodyLeafV1:
    """Camera leaf from Retina's local health dict.

    enabled False (ORION_BODY_CAMERA_ENABLED=0) -> expected_offline, ageless,
    so a camera off on purpose never reads as broken. health None (Retina did
    not answer), a poll older than CAMERA_POLL_MAX_AGE_S (health["poll_age_s"],
    set by RetinaLink.health) or no ring frame age -> unreachable. Otherwise by
    the newest ring frame age Retina reported at poll time: < 2 s observed,
    2-30 s stale, >= 30 s unreachable.
    """

    t = now or _utcnow()
    if not enabled:
        return PhysicalBodyLeafV1(
            availability="expected_offline",
            source=CAMERA_SOURCE,
            reason="camera off by policy (ORION_BODY_CAMERA_ENABLED=0)",
        )
    if health is None:
        return PhysicalBodyLeafV1(
            availability="unreachable",
            observed_at=t,
            source=CAMERA_SOURCE,
            reason="retina local health did not answer",
        )
    poll_age = _poll_age_s(health)
    if poll_age > CAMERA_POLL_MAX_AGE_S:
        finite = math.isfinite(poll_age)
        return PhysicalBodyLeafV1(
            availability="unreachable",
            observed_at=t - timedelta(seconds=poll_age) if finite else t,
            source=CAMERA_SOURCE,
            reason=(f"retina health last answered {poll_age:.1f}s ago" if finite
                    else "retina health poll age unreadable")
            + (f"; last poll error: {health['poll_error']}" if health.get("poll_error") else ""),
            value={"poll_age_s": round(poll_age, 3)} if finite else None,
        )
    age = _frame_age_s(health)
    if age is None:
        return PhysicalBodyLeafV1(
            availability="unreachable",
            observed_at=t,
            source=CAMERA_SOURCE,
            reason="retina health has no ring frame age (ring empty)",
        )
    last_frame_at = t - timedelta(seconds=poll_age + age)
    # witness_calibrated rides every leaf built from a fresh Retina answer. The Cortex verb and the runtime's
    # admission both read it to refuse effort=medium while the witness is uncalibrated (Phase 6 D3). A leaf
    # with no fresh answer carries no key: absent reads uncalibrated.
    value = {"ring_last_frame_age_s": round(age, 3), "poll_age_s": round(poll_age, 3),
             "witness_calibrated": witness_calibrated(health)}
    # The clock-skew estimate rides along when Retina reports it (body-ring guard): a
    # permanently skewed clock must not read as a car that never moves, so the newest
    # pin-time offset, its age, the spread across recent pins and the guards' refusal
    # counts reach the state leaf instead of only a warning log. None = Retina has
    # never measured one. Absent from an older Retina: absent reads "not reported",
    # never zero. `clock_refusals` is the key that answers "am I blind to my own motion
    # right now" — a nonzero count is drives refused by a clock guard, not wheels that
    # stayed still; `clock_skew_min_abs_s` near zero with `clock_skew_max_abs_s` over
    # the limit means slow pin calls, while a min over the limit is a real offset.
    for key in ("clock_skew_s", "clock_skew_age_s", "clock_skew_min_abs_s", "clock_skew_max_abs_s"):
        if key in health:
            raw = health.get(key)
            value[key] = (round(raw, 3) if isinstance(raw, (int, float))
                          and not isinstance(raw, bool) and math.isfinite(raw) else None)
    if "clock_refusals" in health:
        value["clock_refusals"] = clock_refusal_counts(health.get("clock_refusals"))
    if age < CAMERA_OBSERVED_MAX_AGE_S:
        return PhysicalBodyLeafV1(
            availability="observed", observed_at=last_frame_at, source=CAMERA_SOURCE, value=value
        )
    if age < CAMERA_UNREACHABLE_AGE_S:
        return PhysicalBodyLeafV1(
            availability="stale",
            observed_at=last_frame_at,
            source=CAMERA_SOURCE,
            reason=f"last ring frame {age:.1f}s old",
            value=value,
        )
    return PhysicalBodyLeafV1(
        availability="unreachable",
        observed_at=last_frame_at,
        source=CAMERA_SOURCE,
        reason=f"no ring frame for {age:.0f}s",
        value=value,
    )
