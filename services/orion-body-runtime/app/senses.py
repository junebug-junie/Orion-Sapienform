"""Camera and audio leaves for PhysicalBodyStateV1 (body car Phase 3 spec §3.1, D1).

Pure functions. The runtime calls them on each state snapshot; nothing here
publishes, opens a device, or runs a subprocess.

- audio_leaf: the C920 mic, read from /proc/asound. Never runs `arecord`:
  as user hermes (not in the `audio` group) `arecord -l` prints "no
  soundcards found", which produced the false not_fitted on 2026-12-05.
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


def _usb_capture_cards(root: Path) -> list[dict[str, str]]:
    """USB-Audio cards whose stream0 has a Capture section.

    Only USB-Audio cards have a stream0 file; its first line names the device
    ("HD Pro Webcam C920 at usb-..., high speed : USB Audio") and a line
    "Capture:" starts the capture section. Playback-only cards have no
    "Capture:" line.
    """
    found: list[dict[str, str]] = []
    try:
        cards = sorted(p for p in root.glob("card[0-9]*") if p.is_dir())
    except OSError:
        return found
    for card in cards:
        text = _read(card / "stream0")
        if not text:
            continue
        lines = text.splitlines()
        if not any(line.strip() == "Capture:" for line in lines):
            continue
        first = lines[0].strip() if lines else ""
        name = first.split(" at ", 1)[0].strip() or card.name
        found.append({"card": card.name, "name": name, "stream": str(card / "stream0")})
    return found


def audio_leaf(
    proc_asound_root: str | Path = "/proc/asound",
    now: Optional[datetime] = None,
) -> PhysicalBodyLeafV1:
    """observed when a USB-Audio card with a Capture section is present,
    unreachable otherwise (including /proc/asound missing or unreadable)."""

    t = now or _utcnow()
    root = Path(proc_asound_root)
    cards = _usb_capture_cards(root)
    if cards:
        return PhysicalBodyLeafV1(
            availability="observed",
            observed_at=t,
            source=AUDIO_SOURCE,
            value={"cards": cards, "capture": True, "playback": False},
        )
    return PhysicalBodyLeafV1(
        availability="unreachable",
        observed_at=t,
        source=AUDIO_SOURCE,
        reason=f"no USB-Audio card with a Capture section under {root}",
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
