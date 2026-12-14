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

    reach = HOST_REACH.read_text()
    assert KEY in reach
    # One devices reason names both host paths, sorted (compose_reach._qualify).
    assert "devices:/dev/snd,/dev/ttyUSB0" in reach
    # Same stanza: decided + ref #5092 (the /dev/snd decision; its why records #4485).
    idx = reach.index(KEY)
    stanza = reach[idx : idx + 900]
    assert "devices:/dev/snd,/dev/ttyUSB0" in stanza
    assert "status: decided" in stanza
    assert "ref: '#5092'" in stanza or 'ref: "#5092"' in stanza
    assert "#4485" in stanza
