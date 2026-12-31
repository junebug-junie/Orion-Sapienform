"""Pin decided path across host_reach, compose, and cli constant (no PyYAML)."""

from pathlib import Path

from app import cli

REPO = Path(__file__).resolve().parents[3]
COMPOSE = REPO / "services/orion-body-runtime/docker-compose.yml"
HOST_REACH = REPO / "config/integration/host_reach.yaml"
KEY = "services/orion-body-runtime/docker-compose.yml:orion-body-runtime"


def test_decided_serial_path_pinned_three_ways():
    assert cli.DECIDED_SERIAL_PORT == "/dev/ttyUSB0"

    compose_text = COMPOSE.read_text()
    assert "devices:" in compose_text
    assert "- /dev/ttyUSB0:/dev/ttyUSB0" in compose_text
    # Explore-talk audio (spec 2026-12-11): arecord/aplay run in this container.
    assert "- /dev/snd:/dev/snd" in compose_text
    assert "ORION_BODY_SERIAL_PORT: /dev/ttyUSB0" in compose_text
    assert "${ORION_BODY_SERIAL_PORT" not in compose_text
    # Explore-talk switch is pinned fail-closed in compose; the measured audio
    # values stay per-host (.env only) because card numbers move on replug.
    assert "ORION_BODY_TALK_ENABLED: ${ORION_BODY_TALK_ENABLED:-false}" in compose_text

    reach = HOST_REACH.read_text()
    assert KEY in reach
    # One devices reason names both host paths, sorted (compose_reach._qualify).
    assert "devices:/dev/snd,/dev/ttyUSB0" in reach
    # The devices entry ALONE must read decided + ref #5092 — window cut at the
    # next entry key, so a neighbouring decided entry can't carry the pin.
    idx = reach.index(KEY)
    entry = reach[reach.index("devices:/dev/snd,/dev/ttyUSB0", idx) : reach.index("mount:/proc/asound", idx)]
    assert "status: decided" in entry
    assert "ref: '#5092'" in entry or 'ref: "#5092"' in entry
    assert "#4485" in entry
