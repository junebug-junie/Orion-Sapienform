"""This service's compose file lists env vars one by one (no blanket
`env_file:`), so a key in .env_example that is missing from compose silently
never reaches the container (2026-07-21 live gap with FIELD_CHANNEL_ANOMALY_*).

The mood-arc anomaly scorer and the field-channel corpus writer were retired
2026-12-02 (#4310). Their keys must stay gone from every config surface.
"""
from __future__ import annotations

from pathlib import Path

import yaml

SERVICE_ROOT = Path(__file__).resolve().parents[1]

_RETIRED_ENV_KEYS = (
    "FIELD_CHANNEL_ANOMALY_ENABLED",
    "FIELD_CHANNEL_ANOMALY_MODELS_ROOT",
    "FIELD_CHANNEL_ANOMALY_CHECK_INTERVAL_SEC",
    "FIELD_CHANNEL_ANOMALY_THRESHOLD_MULTIPLIER",
    "FIELD_CHANNEL_ANOMALY_STARTUP_GRACE_SEC",
    "CHANNEL_FIELD_CHANNEL_ANOMALY_SCORE",
    "FIELD_CHANNEL_CORPUS_PATH",
    "CORPUS_SINK_MAX_BYTES",
    "CORPUS_SINK_ROTATED_KEEP",
)


def _compose_environment_list() -> list[str]:
    compose = yaml.safe_load((SERVICE_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    return compose["services"]["field-digester"]["environment"]


def test_retired_mood_arc_keys_are_gone_everywhere() -> None:
    surfaces = {
        "docker-compose.yml": (SERVICE_ROOT / "docker-compose.yml").read_text(encoding="utf-8"),
        ".env_example": (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8"),
        "app/settings.py": (SERVICE_ROOT / "app" / "settings.py").read_text(encoding="utf-8"),
    }
    for name, text in surfaces.items():
        for key in _RETIRED_ENV_KEYS:
            assert key not in text, f"retired key {key} is back in {name}"


def test_retired_scorer_modules_are_gone() -> None:
    assert not (SERVICE_ROOT / "app" / "anomaly_scorer.py").exists()
    assert not (SERVICE_ROOT / "app" / "anomaly_bus_publish.py").exists()


_COMPOSE_ONLY_KEYS = frozenset(
    {
        # Used only for docker-compose's own port mapping (ports:), never
        # passed as a container env var -- see docker-compose.yml.
        "FIELD_DIGESTER_PORT",
    }
)


def test_env_example_and_compose_do_not_drift_for_any_key() -> None:
    """Every KEY= line in
    .env_example should have a same-named entry in docker-compose.yml's
    environment: list, since this service's compose file lists vars
    individually rather than using env_file:."""
    env_example_keys = set()
    for line in (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        env_example_keys.add(line.split("=", 1)[0])

    compose_keys = set()
    for entry in _compose_environment_list():
        key = entry.split("=", 1)[0]
        compose_keys.add(key)

    missing = env_example_keys - compose_keys - _COMPOSE_ONLY_KEYS
    assert not missing, (
        f"Keys in .env_example with no docker-compose.yml environment: "
        f"passthrough (will never reach the container): {sorted(missing)}"
    )
