"""The collector must not rename every span to the gateway."""
from __future__ import annotations

from pathlib import Path


def test_collector_does_not_upsert_service_name() -> None:
    text = (Path(__file__).resolve().parents[1] / "otel" / "collector-config.yaml").read_text(encoding="utf-8")
    assert "key: service.name" not in text
    assert "action: upsert" not in text
    assert text.count("processors: [memory_limiter, batch]") == 2
