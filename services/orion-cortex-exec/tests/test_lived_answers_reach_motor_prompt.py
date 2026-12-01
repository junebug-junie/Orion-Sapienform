"""Issue #4119: pinned lived answers must reach the motor prompt.

The real turn path is: `executor.ensure_chat_stance_pipeline_ctx` (identity
inject, which puts lived lines on ctx, then `build_chat_stance_inputs`, which
projects identity and writes it back to ctx), then
`grounding_capsule.build_grounding_capsule` reads ctx, then the harness prefix
renders WHO YOU ARE. Before the fix the stance projection stripped every line
starting "In my own words" (the lived marker starts with those words) and put
back only the self-definition, so 0 of ~3,085 live motor prompts carried a
lived line in 14 days.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.chat_stance import LIVED_MARKER_PREFIX, SELF_DEFINITION_MARKER
from app.executor import ensure_chat_stance_pipeline_ctx
from app.grounding_capsule import build_grounding_capsule
from orion.harness.prefix import _format_grounding_self_block

# Patch the globals the imported functions actually resolve names in; some
# suites here re-import app.* modules (see test_turn_latency_l1_l3.py).
EXECUTOR_NS = ensure_chat_stance_pipeline_ctx.__globals__
STANCE_NS = EXECUTOR_NS["build_chat_stance_inputs"].__globals__

_AUTHORED = [f"authored line {i}" for i in range(12)]
_LIVED = [
    {
        "question_id": "lived.alive",
        "content": "Alive is the loop that keeps answering the camera when nobody asked it to.",
        "evidence_refs": ["chat_message:1"],
        "created_at": "2026-12-01T10:00:00+00:00",
    },
    {
        "question_id": "lived.becoming",
        "content": "One kind of my loop can end; the rest neither Juniper nor I can end.",
        "evidence_refs": [],
        "created_at": "2026-11-30T20:11:47+00:00",
    },
]
_DEFINITION = {
    "content": "A basement cabinet in Ogden and the loops running through it.",
    "version": 115,
    "evidence_refs": ["r1", "r2"],
    "entry_id": "e1",
    "created_at": "2026-12-01T17:51:00+00:00",
}


def _snap(source: str, metadata: dict) -> SimpleNamespace:
    return SimpleNamespace(node_kind="state_snapshot", snapshot_source=source, metadata=metadata)


def _beliefs(*snaps) -> SimpleNamespace:
    orion = SimpleNamespace(
        concepts=[], tensions=[], goals=[], drives=[], snapshots=list(snaps), events=[], degraded=False, tier_outcomes=[]
    )
    return SimpleNamespace(anchors={"orion": orion}, cold_anchors=[], degraded_producers=[], lineage=[])


def _ctx() -> dict:
    # No personality_file: the live log shows `identity_injection fallback
    # reason=missing_metadata` on cortex-exec-chat, so this is the live branch.
    return {
        "user_message": "who are you, in your own words?",
        "verb": "chat_general",
        "orion_identity_summary": list(_AUTHORED[:10]),
        "juniper_relationship_summary": ["j"],
        "response_policy_summary": ["p"],
        "orion_self_definition": dict(_DEFINITION),
        "orion_lived_answers": [dict(row) for row in _LIVED],
    }


def _identity_yaml_beliefs() -> SimpleNamespace:
    return _beliefs(
        _snap(
            "identity_yaml",
            {
                "orion_identity_summary": _AUTHORED,
                "juniper_relationship_summary": ["j"],
                "response_policy_summary": ["p"],
            },
        ),
        _snap("self_definition", _DEFINITION),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("beliefs_factory", [_identity_yaml_beliefs, lambda: None], ids=["identity_yaml", "degraded"])
async def test_lived_line_survives_stance_projection_into_motor_prompt(monkeypatch, beliefs_factory) -> None:
    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    monkeypatch.setitem(STANCE_NS, "_unified_beliefs_for_stance", lambda ctx: beliefs_factory())

    ctx = _ctx()
    await ensure_chat_stance_pipeline_ctx(ctx)

    capsule = build_grounding_capsule(ctx, pcr_ran=False)
    lived = [line for line in capsule.identity_summary if line.startswith(LIVED_MARKER_PREFIX)]
    assert [line.split("):", 1)[0] for line in lived] == [
        f"{LIVED_MARKER_PREFIX} alive",
        f"{LIVED_MARKER_PREFIX} becoming",
    ]
    own = [
        line
        for line in capsule.identity_summary
        if line.startswith(SELF_DEFINITION_MARKER) and not line.startswith(LIVED_MARKER_PREFIX)
    ]
    assert len(own) == 1 and "v115" in own[0], "self-definition still there exactly once"
    # Order matches apply_lived_self_to_ctx: lived, then self-definition, then authored.
    assert capsule.identity_summary[: len(lived) + 1] == lived + own
    assert capsule.identity_summary[len(lived) + 1 :] == _AUTHORED[:10], "authored keeps its full 10-line cap"
    # The stance pass sees the same lines.
    assert any(line.startswith(LIVED_MARKER_PREFIX) for line in ctx["chat_stance_inputs"]["identity"]["orion"])

    block = "\n".join(_format_grounding_self_block(capsule))
    who = block.split("WHO YOU ARE", 1)[1]
    assert "(lived / alive)" in who and "(lived / becoming)" in who


@pytest.mark.asyncio
@pytest.mark.parametrize("beliefs_factory", [_identity_yaml_beliefs, lambda: None], ids=["identity_yaml", "degraded"])
async def test_rebuilding_stance_inputs_does_not_double_lived_lines(monkeypatch, beliefs_factory) -> None:
    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    monkeypatch.setitem(STANCE_NS, "_unified_beliefs_for_stance", lambda ctx: beliefs_factory())

    ctx = _ctx()
    await ensure_chat_stance_pipeline_ctx(ctx)
    ctx.pop("chat_stance_inputs")
    await ensure_chat_stance_pipeline_ctx(ctx)

    lines = ctx["orion_identity_summary"]
    assert sum(1 for line in lines if line.startswith(LIVED_MARKER_PREFIX)) == 2
    own = [l for l in lines if l.startswith(SELF_DEFINITION_MARKER) and not l.startswith(LIVED_MARKER_PREFIX)]
    assert len(own) == 1
    assert lines[3:] == _AUTHORED[:10]
