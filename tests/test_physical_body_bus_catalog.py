"""Bus catalog pins for orion:physical_body:state (Phase 1 vs Phase 2 gate).

Phase 1 may keep consumer_services=["*"] (issue #4569) only while no live
publisher exists. The moment service code publishes that channel, consumers
must be named — this test fails the Phase 2 PR if * is left in place.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CHANNELS_YAML = ROOT / "orion" / "bus" / "channels.yaml"
CHANNEL = "orion:physical_body:state"
PUBLISH_SCAN_ROOTS = (
    ROOT / "services" / "orion-body-runtime",
    ROOT / "services" / "orion-hub",
    ROOT / "services" / "orion-sql-writer",
)


def _channel_entry() -> dict:
    doc = yaml.safe_load(CHANNELS_YAML.read_text(encoding="utf-8"))
    for entry in doc.get("channels") or []:
        if entry.get("name") == CHANNEL:
            return entry
    raise AssertionError(f"missing channel catalog entry for {CHANNEL!r}")


def _service_code_publishes_channel() -> bool:
    """True if checked services reference the channel name in .py sources."""
    needle = CHANNEL.encode("utf-8")
    for root in PUBLISH_SCAN_ROOTS:
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            if "tests" in path.parts:
                continue
            try:
                if needle in path.read_bytes():
                    return True
            except OSError:
                continue
    return False


def test_substrate_runtime_reads_body_state_and_is_named() -> None:
    consumers = list(_channel_entry().get("consumer_services") or [])
    assert "orion-substrate-runtime" in consumers
    assert "orion-gpu-pool" in consumers
    assert "*" not in consumers


def test_physical_body_state_channel_registered() -> None:
    entry = _channel_entry()
    assert entry["schema_id"] == "PhysicalBodyStateV1"
    assert entry["producer_services"] == ["orion-body-runtime"]
    assert entry["stability"] == "experimental"


def test_star_consumers_forbidden_once_publisher_exists() -> None:
    """Forces issue #4569 before first live publish (Phase 2 PR gate)."""
    entry = _channel_entry()
    consumers = list(entry.get("consumer_services") or [])
    publishes = _service_code_publishes_channel()
    if publishes:
        assert consumers != ["*"], (
            f"{CHANNEL} has a service publisher but consumer_services is still "
            '["*"] — replace with named subscribers (issue #4569) in the same '
            "Phase 2 patch as first live publish"
        )
        assert "*" not in consumers, (
            f"{CHANNEL} must not keep '*' once a publisher exists (issue #4569)"
        )
    else:
        # Phase 1: * is allowed only while nothing publishes.
        assert consumers == ["*"]
