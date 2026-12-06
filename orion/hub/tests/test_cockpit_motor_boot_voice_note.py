"""Voice mirror (spec rev 5): the motor_boot trace says what the turn did with the voice note."""
from __future__ import annotations

from types import SimpleNamespace

from orion.hub.cockpit_emit import emit_motor_boot_hop
from orion.hub.turn_orchestrator import _motor_boot_voice_note, _voice_note_status


def test_motor_boot_records_the_voice_note_status() -> None:
    for status in ("v11", "absent", "stale:31.0d", "off"):
        hop = emit_motor_boot_hop("corr-v", prompt="WHO YOU ARE", voice_note=status)["hop"]
        assert hop["stage"] == "motor_boot"
        assert hop["raw"]["voice_note"] == status and hop["summary"]["voice_note"] == status
        assert hop["raw"]["voice_note_source"] == "hub_capsule"  # Orion r2 Q3: says whose copy
        assert hop["raw"]["prompt"] == "WHO YOU ARE"


def test_no_capsule_status_leaves_the_hop_as_before() -> None:
    hop = emit_motor_boot_hop("corr-v2", prompt="p")["hop"]
    assert "voice_note" not in hop["raw"] and "voice_note_source" not in hop["raw"]
    assert hop["raw"]["assembled_by"] == "hub_pre_dispatch"


def test_status_comes_from_the_thought_capsule() -> None:
    thought = SimpleNamespace(grounding_capsule=SimpleNamespace(provenance={"voice_note": "stale:31.0d"}))
    assert _voice_note_status(thought) == "stale:31.0d"
    assert _voice_note_status(SimpleNamespace(grounding_capsule=None)) is None
    assert _voice_note_status(SimpleNamespace(grounding_capsule=SimpleNamespace(provenance={}))) is None


def test_an_empty_sighting_prompt_is_never_credited_with_a_note_version() -> None:
    """Orion's review of PR #4346, Q2: the sighting build failed, so the prompt is empty."""
    thought = SimpleNamespace(grounding_capsule=SimpleNamespace(provenance={"voice_note": "v11"}))
    assert _motor_boot_voice_note(thought, "") == "prompt_failed"
    assert _motor_boot_voice_note(thought, "WHO YOU ARE ...") == "v11"
    assert _motor_boot_voice_note(SimpleNamespace(grounding_capsule=None), "") is None
