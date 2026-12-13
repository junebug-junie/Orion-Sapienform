from __future__ import annotations

from orion.substrate.appraisal.turn_window import build_turn_window


def test_build_turn_window_includes_assistant_messages() -> None:
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
        {"role": "user", "content": "be specific"},
    ]
    window = build_turn_window(messages, max_turns=8)
    roles = [m.role for m in window]
    assert roles == ["user", "assistant", "user"]


def test_build_turn_window_caps_at_max_turns() -> None:
    messages = [{"role": "user", "content": f"msg-{i}"} for i in range(20)]
    window = build_turn_window(messages, max_turns=4)
    assert len(window) == 4
    assert window[-1].content == "msg-19"


def test_build_turn_window_skips_empty_and_unknown_roles() -> None:
    messages = [
        {"role": "user", "content": "ok"},
        {"role": "tool", "content": "ignored"},
        {"role": "assistant", "content": "   "},
        {"role": "assistant", "content": "visible"},
    ]
    window = build_turn_window(messages, max_turns=8)
    assert len(window) == 2
    assert window[0].role == "user"
    assert window[1].content == "visible"


def test_build_turn_window_carries_other_chat_only_on_the_harness_path() -> None:
    """The blend mark rides the unified harness path (keep_timestamps=True)
    only; the appraisal call site keeps its byte-identical window. Acceptance
    9's window half: the legacy chat dicts never get the key, so building
    LLMMessage from build_continuity_messages output stays valid."""
    messages = [
        {"role": "user", "content": "hia", "ts": "2026-12-13T01:24:50+00:00"},
        {"role": "user", "content": "hospital", "ts": "2026-12-13T10:10:00+00:00", "other_chat": True},
    ]
    harness = build_turn_window(messages, max_turns=8, keep_timestamps=True)
    assert [m.other_chat for m in harness] == [None, True]

    appraisal = build_turn_window(messages)
    assert all(m.other_chat is None for m in appraisal)
    assert "other_chat" not in appraisal[1].model_dump()
