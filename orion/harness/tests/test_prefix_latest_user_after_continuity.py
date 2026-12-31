"""Epic 4 acceptance: the live user message stays visible in the motor prefix, after the
continuity digest and the recent-turn history, however much prior Orion text those carry."""
from __future__ import annotations

from datetime import datetime, timezone

from orion.harness.prefix import compile_harness_prefix
from orion.harness.tests.fixtures import make_grounding_capsule, make_thought
from orion.schemas.harness_finalize import HarnessRepairOverlayV1
from orion.schemas.pre_turn_appraisal import TurnWindowMessageV1


def test_user_message_renders_after_continuity_and_recent_turns() -> None:
    orion_essay = "Orion: " + "A long earlier reflection about the cabinet. " * 60
    digest = "[Recent thread — continuity only]\nRecent context:\n- [sql_chat:chat_history_log] " + orion_essay
    capsule = make_grounding_capsule(continuity_digest=digest, memory_digest=digest)
    thought = make_thought(grounding_capsule=capsule)
    recent = [
        TurnWindowMessageV1(role="user", content="tell me about the cabinet"),
        TurnWindowMessageV1(role="assistant", content=orion_essay),
    ]
    ask = "stop explaining and just tell me if the fan stalled"
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message=ask,
        recent_turns=recent,
        now=datetime(2026, 12, 8, 3, 0, tzinfo=timezone.utc),
    )
    at_user = prompt.index(f"User message: {ask}")
    assert prompt.index("[Recent thread — continuity only]") < at_user
    assert prompt.index("RECENT CONVERSATION") < at_user
    assert prompt.count(ask) == 1
