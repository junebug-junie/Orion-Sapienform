"""Every vLLM profile states its effort map, checked against the model it runs today."""
import importlib
from pathlib import Path

import pytest
import yaml

from app import vllm_effort
from app.profiles import LLMProfile
from app.settings import settings

PROFILES_PATH = Path(__file__).resolve().parents[3] / "config/llm_profiles.yaml"
PROFILES = yaml.safe_load(PROFILES_PATH.read_text(encoding="utf-8"))["profiles"]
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


def test_shipped_file_translates_what_claude_code_sends(monkeypatch):
    """The gateway's own loader, the shipped file and the translation, with nothing faked."""
    monkeypatch.setattr(settings, "llm_profiles_config_path", PROFILES_PATH)
    monkeypatch.setattr(vllm_effort, "_registry", settings.load_profile_registry())
    sent = {"output_config": {"effort": "high"}}
    assert vllm_effort.with_supported_effort(sent, "deep.thinker.v1") == {"output_config": {"effort": "xhigh"}}
    assert vllm_effort.with_supported_effort(sent, "glm-5.3-flash-exl3-hecate") == sent


def test_missing_profiles_file_is_loud_at_startup(monkeypatch, caplog):
    monkeypatch.setattr(settings, "llm_profiles_config_path", None)
    with caplog.at_level("ERROR"):
        importlib.reload(vllm_effort)
    assert "vllm_effort_no_profiles" in caplog.text
