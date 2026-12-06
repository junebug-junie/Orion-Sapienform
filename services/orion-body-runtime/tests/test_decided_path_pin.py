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
    assert "ORION_BODY_SERIAL_PORT: /dev/ttyUSB0" in compose_text
    assert "${ORION_BODY_SERIAL_PORT" not in compose_text

    reach = HOST_REACH.read_text()
    assert KEY in reach
    assert "devices:/dev/ttyUSB0" in reach
    # Same stanza: decided + ref #4485 for the body-runtime devices entry.
    idx = reach.index(KEY)
    stanza = reach[idx : idx + 600]
    assert "devices:/dev/ttyUSB0" in stanza
    assert "status: decided" in stanza
    assert "ref: '#4485'" in stanza or 'ref: "#4485"' in stanza
