"""Build the harness motor prompt. Pure: starts no process.

Split out of orion/harness/runner.py (safe-sandbox Swing C, issue #4407) so the Hub can build the
prompt without importing runner.py, which imports fcc_motor.py (the module that starts claude).
runner.py imports build_harness_prompt back, so runner.build_harness_prompt keeps working.
"""
from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from orion.common_ground.fence import Fence, is_fenced
from orion.common_ground.prompt import fenced_prompt
from orion.gpu_pool.placement import ServingPlacement
from orion.harness.attachment_staging import describe_for_prompt
from orion.harness.prefix import compile_harness_prefix, harness_motor_instruction
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.harness_finalize import HarnessEarlierLineV1, HarnessRepairOverlayV1
from orion.schemas.listener import AtTheDoorV1, ListenerV1
from orion.schemas.pre_turn_appraisal import TurnWindowMessageV1
from orion.schemas.thought import ThoughtEventV1


def build_harness_prompt(
    *,
    thought: ThoughtEventV1,
    user_message: str,
    repair_overlay: HarnessRepairOverlayV1,
    answer_contract: AnswerContract | None = None,
    workspace: str | None = None,
    prior_tool_fetch_names: list[str] | None = None,
    attachments: list[Any] | None = None,
    serving_placement: ServingPlacement | None = None,
    recent_turns: list[TurnWindowMessageV1] | None = None,
    situation_prompt_fragment: str | None = None,
    reading_binding: Any = None,
    reading_only: bool = False,
    wonder_binding: dict[str, Any] | None = None,
    working_notes_block: str | None = None,
    map_reminder_block: str | None = None,
    prime_block: str | None = None,
    first_reply: str | None = None,
    earlier_lines: Sequence[HarnessEarlierLineV1] = (),
    listener: ListenerV1 | None = None,
    at_the_door: AtTheDoorV1 | None = None,
) -> str:
    if is_fenced(listener):
        # Only these can reach the prompt, whatever the caller passed.
        fence = Fence(listener, "prompt", thought.correlation_id)
        out = fenced_prompt(
            listener=listener, thought=thought, user_message=user_message,
            situation=fence.keep("prompt:situation_prompt_fragment", situation_prompt_fragment),
            recent_turns=fence.keep("prompt:recent_turns", recent_turns, []) or [],
            first_reply=fence.keep("prompt:first_reply", first_reply), at_the_door=fence.keep("prompt:at_the_door", at_the_door))
        for name, value in (("working_notes_block", working_notes_block), ("map_reminder_block", map_reminder_block),
                            ("prime_block", prime_block), ("earlier_lines", earlier_lines), ("attachments", attachments),
                            ("prior_tool_fetch_names", prior_tool_fetch_names), ("serving_placement", serving_placement)):
            fence.keep(f"prompt:{name}", value)
        fence.log()
        return out
    prefix = compile_harness_prefix(
        thought,
        repair_overlay=repair_overlay,
        user_message=user_message,
        answer_contract=answer_contract,
        workspace=workspace or os.environ.get("HARNESS_FCC_WORKSPACE"),
        prior_tool_fetch_names=prior_tool_fetch_names,
        serving_placement=serving_placement,
        recent_turns=recent_turns,
        situation_prompt_fragment=situation_prompt_fragment,
        reading_binding=reading_binding,
        reading_only=reading_only,
        wonder_binding=wonder_binding,
        working_notes_block=working_notes_block,
        map_reminder_block=map_reminder_block,
        prime_block=prime_block,
        first_reply=first_reply,
        earlier_lines=earlier_lines,
    )
    if wonder_binding is not None:
        return prefix
    instruction = harness_motor_instruction(
        thought=thought,
        answer_contract=answer_contract,
    )
    # Appended last so it sits closest to the instruction, and only when there
    # is something to say -- a text-only turn's prompt is unchanged byte for
    # byte, which is what keeps this safe for every existing turn.
    attachment_block = describe_for_prompt(attachments or [])
    if user_message.strip():
        return f"{prefix}\n\n{instruction}{attachment_block}"
    return f"{prefix}{attachment_block}"
