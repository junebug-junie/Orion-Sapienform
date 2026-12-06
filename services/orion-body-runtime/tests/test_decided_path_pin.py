"""Pin decided path across host_reach, compose, and cli constant."""

from pathlib import Path

import yaml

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

    registry = yaml.safe_load(HOST_REACH.read_text())
    entry = registry["services"][KEY]["devices:/dev/ttyUSB0"]
    assert entry["status"] == "decided"
    assert entry["ref"] == "#4485"
    assert "devices:/dev/ttyUSB0" in registry["services"][KEY]
