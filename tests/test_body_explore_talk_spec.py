"""The explore-and-talk design stays the lump Juniper locked on 2026-12-11.

A turn can take five minutes, so the written gap is five minutes of quiet after
she hears the reply. A 180 second clock is the gap she rejected.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "docs/superpowers/specs/2026-12-11-body-car-explore-talk-spec.md"
PARENT = ROOT / "docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md"
PHASE3 = ROOT / "docs/superpowers/specs/2026-12-08-body-car-phase3-perception-spec.md"
WIRING = ROOT / "docs/hardware/orion-body-wiring.md"

HEADINGS = (
    "## Arsonist summary",
    "## Current architecture",
    "## Missing questions",
    "## Proposed schema / API changes",
    "## Files likely to touch",
    "## Non-goals",
    "## Acceptance checks",
    "## Recommended next patch",
)


def test_spec_uses_design_headings_and_the_locked_gap() -> None:
    text = SPEC.read_text(encoding="utf-8")
    for heading in HEADINGS:
        assert heading in text
    assert "HUB_EXPLORE_TALK_ENABLED" in text
    assert "default off" in text
    assert "HUB_EXPLORE_TALK_QUIET_SEC" in text
    assert "default 300" in text
    assert "180 second gap is rejected" in text
    assert "five minutes" in text
    assert "orion:stt:intake" in text
    assert "orion:tts:intake" in text
    assert "does not publish" in text
    assert "orion-whisper-tts" in text
    assert "ORION_BODY_SESSION_IDLE_S" in text
    assert "orion_session" in text
    assert "fails closed" in text
    assert "#5034" in text
    assert "#5035" in text
    assert "#5031" in text
    assert "issue #4966" in text
    assert "audio_origin=car" in text
    assert "does not register the car socket" in text
    assert "her current browser thread" in text
    assert "#4768" in text
    assert "drive_window" in text
    assert "inspect_look" in text
    assert "speaker_fitted" in text
    assert "Hub owns it" in text
    assert "Jieli Technology" in text
    assert "speech bridge" in text
    assert "stays unbuilt" in text
    assert "wake word" in text
    assert "never drives" in text or "does not start a motor" in text


def test_parent_phase3_and_wiring_point_at_the_spec() -> None:
    name = "2026-12-11-body-car-explore-talk-spec.md"
    parent = PARENT.read_text(encoding="utf-8")
    audio = parent.split("### 8.2 Audio", 1)[1].split("## 9.", 1)[0]
    assert name in audio
    assert "five minutes of quiet" in audio
    assert name in PHASE3.read_text(encoding="utf-8")
    wiring = WIRING.read_text(encoding="utf-8")
    assert name in wiring
    assert "Jieli Technology USB Composite Device" in wiring
    assert "/proc/asound/card4/stream0" in wiring
    assert "That report is not a measurement" in wiring
    assert "The speech bridge is not built" in wiring
    assert "Speaker: none" not in wiring
