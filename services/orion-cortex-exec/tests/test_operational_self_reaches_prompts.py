"""The live operational self-state in the chat prompt and the stance prompt (evolving self, Patch 6)."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from jinja2 import Environment
from jinja2.meta import find_undeclared_variables

from app.grounding_capsule import build_grounding_capsule, context_provenance_for_ctx
from orion.harness.prefix import _format_grounding_self_block
from orion.schemas.context_provenance import CONTEXT_PROVENANCE_REGISTRY
from orion.schemas.thought import GroundingCapsuleV1
from orion.self_state import operational
from orion.self_state.operational import OPERATIONAL_SELF_CTX_KEY, build_state, disabled_state, operational_lines

REPO = Path(__file__).resolve().parents[3]
DEFINITION = "In my own words, written during my own self-inquiry (v149, 2026-12-22, 3 evidence refs): I keep receipts."


def _payload(state=None, **kw):
    now = datetime.now(timezone.utc)
    state = state or build_state(
        now=now, monitor_rows=[], transition_rows=[], watermark_rows=[], rest_rows=[], car_link_rows=[], car_last_rows=[], pool_state=None,
        host_rows=[{"node": "athena", "last_seen": now - timedelta(minutes=1)}])
    return {"state": state.model_dump(mode="json"), "reason": "fresh", **kw}


def _ctx(payload):
    return {"orion_identity_summary": [DEFINITION], OPERATIONAL_SELF_CTX_KEY: payload}


def test_chat_prints_it_under_its_own_heading_and_leaves_my_own_words_alone():
    payload = _payload()
    capsule = build_grounding_capsule(_ctx(payload), pcr_ran=False)
    # Over the wire, as cortex-exec -> thought -> Hub -> governor.
    capsule = GroundingCapsuleV1.model_validate(capsule.model_dump(mode="json"))
    assert capsule.identity_summary == [DEFINITION]
    assert capsule.provenance["operational_self"] == {"reason": "fresh", "computed_at": payload["state"]["computed_at"]}
    lines = _format_grounding_self_block(capsule)
    head = next(i for i, l in enumerate(lines) if l.startswith("HOW I AM RUNNING (measured by code at "))
    assert lines.index(f"- {DEFINITION}") < head
    assert "- Machines that sent me a reading in the last 7 days: athena up." in lines[head:]
    assert lines[head:].index("- (If I use one of these, I use it exactly as shown and say it was measured.)") > 1
    assert "- Not known: my self-monitor record does not exist (absent)." in lines[head:]


def test_no_snapshot_is_said_in_chat_and_the_switch_off_says_nothing(monkeypatch):
    text = "\n".join(_format_grounding_self_block(build_grounding_capsule(
        _ctx({"state": None, "reason": "absent"}), pcr_ran=False)))
    assert "- Not known: my live self-state record does not exist (absent)." in text
    monkeypatch.setattr(operational, "_fetch_raw", lambda: disabled_state(datetime.now(timezone.utc)).model_dump_json())
    operational.reset_operational_cache_for_tests()
    ctx = _ctx(operational.read_operational_payload())
    operational.reset_operational_cache_for_tests()
    off = build_grounding_capsule(ctx, pcr_ran=False)
    assert OPERATIONAL_SELF_CTX_KEY not in context_provenance_for_ctx(ctx)   # so no "live" hazard from it either
    assert off.operational_self == [] and off.provenance["operational_self"] == {"reason": "off"}
    before = build_grounding_capsule({"orion_identity_summary": [DEFINITION]}, pcr_ran=False)
    assert before.provenance["operational_self"] == {"reason": "not_read"}
    assert _format_grounding_self_block(off) == _format_grounding_self_block(before)


def test_the_stance_prompt_prints_it_beside_my_track_record():
    source, env = (REPO / "orion/cognition/prompts/stance_react.j2").read_text(), Environment()
    empty = {name: {} for name in find_undeclared_variables(env.parse(source))}

    def render(**kw):
        return env.from_string(source).render({**empty, **kw})

    lines = operational_lines(_payload(), track_record=False)
    shown = render(chat_stance_inputs={"operational_lines": lines}, self_track_record="My guesses miss.")
    assert shown.index("HOW I AM RUNNING") < shown.index("MY TRACK RECORD")
    assert "athena up." in shown and 'A "Not known" line is about a record' in shown
    assert "HOW I AM RUNNING" not in render(chat_stance_inputs={"operational_lines": []})


def test_the_stance_prompt_says_how_much_is_covered_once():
    source, env = (REPO / "orion/cognition/prompts/stance_react.j2").read_text(), Environment()
    empty = {name: {} for name in find_undeclared_variables(env.parse(source))}
    inputs = {"operational_lines": operational_lines(_payload(), track_record=False),
              "operational_faculty_lines": ["- FACULTIES"], "operational_coverage_lines": ["- COVERAGE"]}
    for cue, there, gone in ((None, "- FACULTIES", "- COVERAGE"), ("My guesses miss.", "- COVERAGE", "- FACULTIES")):
        text = env.from_string(source).render({**empty, "self_track_record": cue, "chat_stance_inputs": inputs})
        assert there in text and gone not in text


@pytest.mark.parametrize("cue", [None, "My guesses miss."])
@pytest.mark.parametrize("ahead", [False, True])
def test_the_live_stance_prompt_has_one_voice_about_my_faculties(monkeypatch, cue, ahead):
    """Through ``build_chat_stance_inputs`` and the real template: orion-thought's MY TRACK RECORD when it sent one,
    else this copy, never both. ``ahead``: built by stance_prepare before the cue exists, as most live turns are."""
    from app import chat_stance
    from app.stance_prepare import _snapshot, apply_ctx_delta, compute_ctx_delta

    async def _none(*_a, **_k):
        return None

    monkeypatch.setattr(chat_stance, "_publish_chat_stance_belief", _none)
    request = {"user_message": "hello", **({"self_track_record": cue} if cue else {})}
    ctx = {"user_message": "hello"} if ahead else request
    before = _snapshot(ctx)
    ctx[OPERATIONAL_SELF_CTX_KEY] = _payload()
    asyncio.run(chat_stance.build_chat_stance_inputs(ctx))
    if ahead:
        apply_ctx_delta(request, compute_ctx_delta(before, ctx))
    source, env = (REPO / "orion/cognition/prompts/stance_react.j2").read_text(), Environment()
    empty = {name: {} for name in find_undeclared_variables(env.parse(source))}
    text = env.from_string(source).render({**empty, "self_track_record": None, **request})
    assert "HOW I AM RUNNING (measured by code at " in text and "athena up." in text
    assert ("my self-monitor record does not exist (absent)" in text) is (cue is None)
    assert ("MY TRACK RECORD (advisory" in text) is (cue is not None)


def test_the_ctx_key_is_classified():
    assert CONTEXT_PROVENANCE_REGISTRY[OPERATIONAL_SELF_CTX_KEY].source_kind == "live_runtime_projection"
