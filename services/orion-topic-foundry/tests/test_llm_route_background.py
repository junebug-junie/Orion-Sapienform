"""Topic foundry's LLM calls are background work (#4217): unset, the gateway default `quick` ran
them at system (3,994 calls / 465 GPU-min in the 7 days to 12-02)."""
from __future__ import annotations

from pathlib import Path

from app.settings import Settings

ROOT = Path(__file__).resolve().parents[3]


def test_default_route_is_background(monkeypatch):
    monkeypatch.delenv("TOPIC_FOUNDRY_LLM_BUS_ROUTE", raising=False)
    assert Settings().topic_foundry_llm_bus_route == "quick_background"


def test_env_example_names_the_background_route():
    text = (ROOT / "services" / "orion-topic-foundry" / ".env_example").read_text()
    assert "TOPIC_FOUNDRY_LLM_BUS_ROUTE=quick_background" in text.splitlines()


def test_the_route_is_background_in_the_pool_config():
    import yaml

    routes = yaml.safe_load((ROOT / "config" / "gpu_pool.yaml").read_text())["routes"]
    assert routes["quick_background"]["priority"] == "background"
