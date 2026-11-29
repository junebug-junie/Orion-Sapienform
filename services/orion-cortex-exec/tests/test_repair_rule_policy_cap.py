"""The repair rule must survive the real injection path (10-line, 140-char policy cap), not just the YAML."""
from __future__ import annotations

from app.executor import _inject_identity_context
from app.grounding_capsule import build_grounding_capsule
from orion.harness.prefix import _format_grounding_self_block

RULE = ("If Juniper says she lost you, restate the same claim another way with one concrete example. "
        "Only then; never simplify ahead of time.")


def test_repair_rule_reaches_the_prompt_whole_after_the_policy_cap() -> None:
    ctx = {"personality_file": "orion/cognition/personality/orion_identity.yaml"}
    _inject_identity_context(ctx)
    assert RULE in ctx["response_policy_summary"]  # not truncated at 140 chars
    text = "\n".join(_format_grounding_self_block(build_grounding_capsule(ctx, pcr_ran=False)))
    assert text.index(RULE) > text.index("RESPONSE POLICY")
    assert "never simplify ahead of time" in text


def test_repair_rule_fits_the_policy_line_limit() -> None:
    assert len(RULE) <= 140
