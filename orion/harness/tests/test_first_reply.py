"""What Orion already said to a message before the full turn: the motor reads it, and the judge says if it still stands."""
from __future__ import annotations

import json

import pytest

from orion.harness.finalize import (
    FIRST_REPLY_FIELDS, build_finalize_reflect_context, finalize_reflect_json_schema, finalize_reflect_model_fields,
    maybe_quick_lane_verdict, run_finalize_reflection,
)
from orion.harness.prompt_build import build_harness_prompt
from orion.harness.tests.fixtures import make_appraisal, make_repair_overlay, make_thought
from orion.harness.tests.test_finalize_reflect_judge_contract import GOOD_JUDGEMENT, _render

FIRST = "Bench two, I think."


def _prompt(**kw) -> str:
    return build_harness_prompt(thought=make_thought(), user_message="which bench?", repair_overlay=make_repair_overlay(), **kw)


def test_the_motor_reads_what_it_already_said():
    said = _prompt(first_reply=FIRST)
    assert f"<first_reply>\n{FIRST}\n</first_reply>" in said
    assert said.index("which bench?") < said.index(FIRST)
    assert "<first_reply>" not in _prompt() and _prompt() == _prompt(first_reply=None)


def test_the_judge_is_asked_only_behind_a_first_reply():
    assert not set(FIRST_REPLY_FIELDS) & set(finalize_reflect_model_fields())
    assert not set(FIRST_REPLY_FIELDS) & set(finalize_reflect_json_schema()["properties"])
    schema = finalize_reflect_json_schema(first_reply=True)
    for name in FIRST_REPLY_FIELDS:
        assert schema["properties"][name] == {"type": "boolean"} and name in schema["required"]
    base = dict(correlation_id="c", draft_text="Bench one.", thought=make_thought(), substrate_appraisal=make_appraisal(),
                repair_overlay=make_repair_overlay(), user_message="which bench?")
    asked = _render(build_finalize_reflect_context(**base, first_reply=FIRST))
    assert FIRST in asked and "- revises_first_reply: boolean" in asked
    assert "revises_first_reply" not in _render(build_finalize_reflect_context(**base))


def test_a_calm_turn_still_goes_to_the_judge_behind_a_first_reply():
    calm = dict(substrate_appraisal=make_appraisal(surprise_level=0.0), thought=make_thought(),
                repair_overlay=make_repair_overlay(), correlation_id="c", draft_text="Bench one.", user_message="which bench?")
    import inspect
    calm = {k: v for k, v in calm.items() if k in inspect.signature(maybe_quick_lane_verdict).parameters}
    assert maybe_quick_lane_verdict(**calm) is not None
    assert maybe_quick_lane_verdict(**calm, first_reply=FIRST) is None


@pytest.mark.parametrize("answer,first,kept", [
    (True, FIRST, True), (False, FIRST, False),
    ("maybe", FIRST, None),    # not a yes or no: not known
    (True, None, None),        # nobody asked
])
@pytest.mark.asyncio
async def test_only_the_judges_own_yes_or_no_is_kept(answer, first, kept):
    async def judge(_req):
        return {"final_text": json.dumps({**GOOD_JUDGEMENT, "revises_first_reply": answer})}

    reflection, _, _ = await run_finalize_reflection(
        correlation_id="c", draft_text="Bench one.", thought=make_thought(repair_pressure_level=0.9),
        substrate_appraisal=make_appraisal(surprise_level=0.5), repair_overlay=make_repair_overlay(),
        user_message="which bench?", cortex_client=judge, first_reply=first)
    assert reflection.reflection_source == "substrate_informed_pass"
    assert reflection.revises_first_reply is kept


@pytest.mark.parametrize("revises,adds", [(True, True), (False, False)])
@pytest.mark.asyncio
async def test_a_correction_is_never_the_silent_note(revises, adds):
    """A reply with adds_to_first_reply false is not spoken. One that takes something back always is."""
    async def judge(_req):
        return {"final_text": json.dumps({**GOOD_JUDGEMENT, "revises_first_reply": revises, "adds_to_first_reply": False})}

    reflection, _, _ = await run_finalize_reflection(
        correlation_id="c", draft_text="Bench one.", thought=make_thought(repair_pressure_level=0.9),
        substrate_appraisal=make_appraisal(surprise_level=0.5), repair_overlay=make_repair_overlay(),
        user_message="which bench?", cortex_client=judge, first_reply=FIRST)
    assert reflection.adds_to_first_reply is adds
