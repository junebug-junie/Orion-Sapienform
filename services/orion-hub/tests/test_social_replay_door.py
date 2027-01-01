"""The replay harness (orion/social/scenario_replay.py) drives the real CallSyne bridge. Its door is shut by default since
2026-12-31, and then every scenario met a closed bridge: 0 of 23 passed, and no check on a pull request saw it."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = """
from orion.social.scenario_replay import SocialScenarioReplayHarness, load_scenarios
result = SocialScenarioReplayHarness().run_scenario(load_scenarios(only=["direct-peer-question-multi-peer"])[0])
print("PASSED" if result.passed else result.model_dump_json())
"""


def test_a_replayed_message_gets_through_the_bridge():
    channels = {name: "x" for name in ("CHANNEL_VOICE_TRANSCRIPT", "CHANNEL_VOICE_LLM", "CHANNEL_VOICE_TTS",
                                       "CHANNEL_COLLAPSE_INTAKE", "CHANNEL_COLLAPSE_TRIAGE")}
    env = {**os.environ, **channels, "PYTHONPATH": f"{ROOT / 'services/orion-hub'}:{ROOT}"}
    env.pop("SOCIAL_BRIDGE_ENABLED", None)
    done = subprocess.run([sys.executable, "-c", CODE], cwd=ROOT / "services/orion-hub", env=env, capture_output=True, text=True)
    assert done.stdout.strip().endswith("PASSED"), done.stdout[-600:] + done.stderr[-600:]
