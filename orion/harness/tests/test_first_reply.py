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
from orion.schemas.harness_finalize import HARNESS_EARLIER_LINES_MAX, HarnessEarlierLineV1, HarnessRunRequestV1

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


# ---- a promise on autopilot is not free (2026-12-30-quick-ack-repair-design.md) ----------------------------------------

EARLIER = [HarnessEarlierLineV1(line="I will remind you at four.", said_at="2026-12-30T17:00:00Z", turn_end=end, her_message=her, settled=settled)
           for end, her, settled in (("stopped", "the bins,\n please", None), ("answered", None, "open"))]


def test_the_motor_is_told_the_rule_for_what_it_said_and_for_what_was_left_from_before():
    said = _prompt(first_reply=FIRST)
    assert "do it, take it on in your own words, or take it back. Saying nothing about it is not allowed." in said
    told = _prompt(earlier_lines=EARLIER)
    assert 'to her message "the bins, please", you said: "I will remind you at four." Juniper stopped that turn' in told
    assert "You answered. The check of that answer said that something of this line still stands." in told
    assert told.index("which bench?") < told.index("<earlier_lines>") and "Saying nothing about a promise is not allowed" in told
    assert "<earlier_lines>" not in said and _prompt(earlier_lines=[]) == _prompt()


@pytest.mark.parametrize("known, says, never", [
    (dict(turn_end="answered", settled="unseen"), "You answered. That answer was written without knowing of this line.", "still stands"),
    (dict(turn_end="answered", settled="unknown"), "was not checked", "still stands"),
    (dict(turn_end="stopped", settled="told_open"), "Juniper stopped that turn, so no answer came. A later reply of yours was told of it, and the check", "You answered"),
    (dict(turn_end="failed", settled="told_unknown"), "whether that settled it was not checked", "still stands"),
    (dict(turn_end="failed", end_inferred=True), "how that turn ended is not known", "That turn failed"),
])
def test_an_earlier_line_says_only_what_is_known_about_it(known, says, never):
    """Orion's second review: no sentence about a reply that no judge decided."""
    from orion.harness.prefix import earlier_lines_text
    text = earlier_lines_text([HarnessEarlierLineV1(line="I will remind you.", said_at="2026-12-30T17:00:00Z", **known)])
    assert says in text and never not in text


def test_every_copy_of_the_ends_and_of_the_settled_words_agrees_with_the_table():
    """A declined turn is an answer, so its line never comes back; every other end has words for the motor."""
    import re
    from pathlib import Path
    from typing import get_args
    from orion.harness.prefix import _EARLIER_LINE_ENDS, _EARLIER_LINE_SETTLED
    from orion.temporal_self.sources import AUTOPILOT_ENDS
    ddl = (Path(__file__).resolve().parents[3] / "services/orion-sql-db/manual_migration_chat_autopilot_line_v1.sql").read_text()
    allowed = {c: set(re.findall(r"'(\w+)'", re.search(rf"check \({c} in \(([^)]*)\)\)", ddl)[1])) for c in ("turn_end", "settled")}
    fields = HarnessEarlierLineV1.model_fields
    assert set(AUTOPILOT_ENDS) == allowed["turn_end"]
    assert set(_EARLIER_LINE_ENDS) == set(get_args(fields["turn_end"].annotation)) == allowed["turn_end"] - {"declined"}
    words = {w for arg in get_args(fields["settled"].annotation) for w in get_args(arg)}
    assert set(_EARLIER_LINE_SETTLED) == words == allowed["settled"] - {"reply", "told_later"}


def test_the_judge_reads_the_earlier_lines_so_that_taking_one_back_is_grounded():
    base = dict(correlation_id="c", draft_text="No reminder is set.", thought=make_thought(), substrate_appraisal=make_appraisal(),
                repair_overlay=make_repair_overlay(), user_message="which bench?")
    asked = _render(build_finalize_reflect_context(**base, earlier_lines=EARLIER))
    assert "EARLIER LINES" in asked and "I will remind you at four." in asked and "settles_first_reply" not in asked
    assert "- settles_earlier_lines: boolean" in asked and "Orion was told to settle these" in asked
    assert "EARLIER LINES" not in _render(build_finalize_reflect_context(**base))


@pytest.mark.parametrize("settles, earlier, first, kept, adds", [
    (True, [], FIRST, True, False),
    (False, [], FIRST, False, True),        # something still stands: never the small note
    ("maybe", [], FIRST, None, False),
    (True, EARLIER, FIRST, True, True),     # it settles a line from before: hers to read
    (False, [], None, None, None),
])
@pytest.mark.asyncio
async def test_the_judge_says_if_anything_of_the_first_reply_still_stands(settles, earlier, first, kept, adds):
    async def judge(_req):
        return {"final_text": json.dumps({**GOOD_JUDGEMENT, "revises_first_reply": False, "settles_first_reply": settles,
                                          "adds_to_first_reply": False})}

    reflection, _, _ = await run_finalize_reflection(
        correlation_id="c", draft_text="Bench one.", thought=make_thought(repair_pressure_level=0.9),
        substrate_appraisal=make_appraisal(surprise_level=0.5), repair_overlay=make_repair_overlay(),
        user_message="which bench?", cortex_client=judge, first_reply=first, earlier_lines=earlier)
    assert (reflection.settles_first_reply, reflection.adds_to_first_reply) == (kept, adds)


@pytest.mark.parametrize("answer, earlier, kept", [(True, EARLIER, True), (False, EARLIER, False), ("maybe", EARLIER, None), (True, [], None)])
@pytest.mark.asyncio
async def test_the_judge_says_if_the_lines_from_before_are_settled_also_on_a_calm_turn(answer, earlier, kept):
    asked = []

    async def judge(req):
        asked.append(req.context["structured_output_schema"]["required"])
        return {"final_text": json.dumps({**GOOD_JUDGEMENT, "settles_earlier_lines": answer})}

    reflection, _, _ = await run_finalize_reflection(
        correlation_id="c", draft_text="Bench one.", thought=make_thought(), substrate_appraisal=make_appraisal(surprise_level=0.0),
        repair_overlay=make_repair_overlay(), user_message="which bench?", cortex_client=judge, earlier_lines=earlier)
    assert reflection.settles_earlier_lines is kept
    assert ["settles_earlier_lines" in keys for keys in asked] == ([True] if earlier else [])


def test_the_request_takes_no_more_lines_than_hub_sends():
    from pydantic import ValidationError

    from orion.schemas.cognition.answer_contract import AnswerContract
    from orion.schemas.context_exec import ContextExecPermissionV1

    base = dict(correlation_id="c", thought_event=make_thought(), user_message="hi", permissions=ContextExecPermissionV1(),
                answer_contract=AnswerContract())
    assert HarnessRunRequestV1(**base).earlier_lines == []
    assert len(HarnessRunRequestV1(**base, earlier_lines=EARLIER[:1] * HARNESS_EARLIER_LINES_MAX).earlier_lines) == HARNESS_EARLIER_LINES_MAX
    with pytest.raises(ValidationError):
        HarnessRunRequestV1(**base, earlier_lines=EARLIER[:1] * (HARNESS_EARLIER_LINES_MAX + 1))
