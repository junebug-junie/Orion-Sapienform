"""The harness example is the operator contract for the reference shelf.

Chat and curiosity run `orion.dig library` inside this container. The code
default when the key is absent stays off. The example is what turns it on.
"""
from __future__ import annotations

from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / ".env_example"


def _keys() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in EXAMPLE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def test_reference_library_example_is_on() -> None:
    keys = _keys()
    assert keys["REFERENCE_LIBRARY_ENABLED"] == "1"
    assert keys["REFERENCE_LIBRARY_ROOT"] == "/mnt/orion-fcc/reference-library"
    assert keys["REFERENCE_LIBRARY_DSN"] == ""
