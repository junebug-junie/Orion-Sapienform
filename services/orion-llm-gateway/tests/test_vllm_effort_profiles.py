"""Every vLLM profile states its effort map, checked against the model it runs today."""
from pathlib import Path

import pytest
import yaml

from app.profiles import LLMProfile

PROFILES = yaml.safe_load(
    (Path(__file__).resolve().parents[3] / "config/llm_profiles.yaml").read_text(encoding="utf-8"))["profiles"]
VLLM = sorted(name for name, data in PROFILES.items() if data["backend"] == "vllm")


def test_there_are_vllm_profiles_to_check():
    assert "deep.thinker.v1" in VLLM


@pytest.mark.parametrize("name", VLLM)
def test_vllm_profile_effort_was_checked_for_its_current_model(name):
    """hecate swaps models by editing deep.thinker.v1 in place, so a stale map must fail here."""
    profile = LLMProfile(name=name, **PROFILES[name])
    assert profile.effort is not None, f"{name}: add effort.checked_for and effort.aliases (may be empty)"
    assert profile.effort.checked_for == profile.model_id, (
        f"{name}: model_id changed; render the new chat template with each effort level, then update effort")


def test_deep_thinker_maps_what_claude_code_sends():
    assert LLMProfile(name="d", **PROFILES["deep.thinker.v1"]).effort.aliases == {"high": "xhigh", "max": "xhigh"}
