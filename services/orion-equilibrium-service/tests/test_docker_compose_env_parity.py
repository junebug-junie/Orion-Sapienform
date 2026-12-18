"""This service's compose file lists env vars one by one (no blanket
`env_file:`), so a key in .env_example missing from compose silently never
reaches the container (2026-07-21 live gap with the telemetry-anomaly keys).

The telemetry-anomaly metacog trigger retired 2026-12-02 with its producer,
the mood-arc anomaly scorer (#4310). Its keys must stay gone.
"""
from __future__ import annotations

from pathlib import Path

import yaml

SERVICE_ROOT = Path(__file__).resolve().parents[1]

_RETIRED_KEY_FRAGMENTS = (
    "CHANNEL_FIELD_CHANNEL_ANOMALY_SCORE",
    "EQUILIBRIUM_METACOG_TELEMETRY_ANOMALY_",
)

# Keys present in .env_example that are intentionally NOT container env vars
# (compose-only interpolation, host-side config, etc).
# EQUILIBRIUM_SERVICE_PG_DSN is host interpolation. Compose copies it into
# EQUILIBRIUM_METACOG_GENERATIVE_POSTGRES_URI. The app does not read this key.
_COMPOSE_ONLY_KEYS: frozenset[str] = frozenset({"EQUILIBRIUM_SERVICE_PG_DSN"})


def _compose_environment_list() -> list[str]:
    compose = yaml.safe_load((SERVICE_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    return compose["services"]["equilibrium-service"]["environment"]


def test_retired_telemetry_anomaly_keys_are_gone_everywhere() -> None:
    for name in ("docker-compose.yml", ".env_example", "app/settings.py"):
        text = (SERVICE_ROOT / name).read_text(encoding="utf-8")
        for fragment in _RETIRED_KEY_FRAGMENTS:
            assert fragment not in text, f"retired key {fragment} is back in {name}"

def test_env_example_and_compose_do_not_drift_for_any_key() -> None:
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
