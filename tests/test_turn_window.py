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


def test_build_turn_window_carries_other_chat_on_every_path() -> None:
    """The blend mark rides every path, not just the harness one. The pre-turn
    appraisal reads this same window and its output sets expectations for the
    turn, so another chat's words must not arrive there unmarked (review Q3).

    Byte-identical is preserved where it matters: with no marked input the
    serialized window has no other_chat key at all, so every existing
    extra="forbid" consumer sees today's payload."""
    messages = [
        {"role": "user", "content": "hia", "ts": "2026-12-13T01:24:50+00:00"},
        {"role": "user", "content": "the new router is up", "ts": "2026-12-13T10:10:00+00:00", "other_chat": True},
    ]
    harness = build_turn_window(messages, max_turns=8, keep_timestamps=True)
    assert [m.other_chat for m in harness] == [None, True]

    appraisal = build_turn_window(messages)
    assert [m.other_chat for m in appraisal] == [None, True], (
        "the appraisal window keeps provenance: its content is already blended"
    )
    assert "other_chat" not in appraisal[0].model_dump(), "unmarked lines serialize as today"

    # Flag off / no marks anywhere: the whole window serializes unchanged.
    plain = build_turn_window([{"role": "user", "content": "hia"}])
    assert all(m.other_chat is None for m in plain)
    assert "other_chat" not in plain[0].model_dump()
