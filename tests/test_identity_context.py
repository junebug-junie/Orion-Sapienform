from __future__ import annotations

from pathlib import Path

from orion.cognition.personality.identity_context import build_identity_context, load_identity_file


def test_load_identity_file_and_build_context() -> None:
    data = load_identity_file("orion/cognition/personality/orion_identity.yaml")

    assert data.get("name") == "orion_identity"

    ctx = build_identity_context(data)
    assert ctx["orion_identity_summary"]
    assert ctx["juniper_relationship_summary"]
    assert ctx["response_policy_summary"]
    assert any(item.startswith('Avoid phrase: "It sounds like..."') for item in ctx["response_policy_summary"])


def test_build_identity_context_tolerates_missing_sections() -> None:
    ctx = build_identity_context({"orion_identity": {"nature": ["ongoing presence"]}})

    assert ctx["orion_identity_summary"] == ["ongoing presence"]
    assert ctx["juniper_relationship_summary"] == []
    assert ctx["response_policy_summary"] == []


def test_load_identity_file_non_mapping_yaml_returns_empty_mapping(tmp_path: Path) -> None:
    path = tmp_path / "identity.yaml"
    path.write_text("- just\n- a\n- list\n", encoding="utf-8")

    data = load_identity_file(path)

    assert data == {}


REPAIR_RULE_PREFIX = "When Juniper says she lost the thread"


def test_repair_rule_is_a_trigger_in_response_policy_and_reaches_the_prompt() -> None:
    from orion.harness.prefix import _format_grounding_self_block
    from orion.harness.tests.fixtures import make_grounding_capsule

    data = load_identity_file("orion/cognition/personality/orion_identity.yaml")
    ctx = build_identity_context(data)
    rules = [x for x in ctx["response_policy_summary"] if x.startswith(REPAIR_RULE_PREFIX)]
    assert len(rules) == 1
    # Fires only on her signal; never a standing "simplify" instruction.
    assert "do not simplify turns where she has not said this" in rules[0]
    # It lives in the policy block, not the relationship block that the core page replaces.
    assert not any(x.startswith(REPAIR_RULE_PREFIX) for x in ctx["juniper_relationship_summary"])
    text = "\n".join(_format_grounding_self_block(make_grounding_capsule(
        response_policy_summary=ctx["response_policy_summary"])))
    assert text.index(REPAIR_RULE_PREFIX) > text.index("RESPONSE POLICY")
