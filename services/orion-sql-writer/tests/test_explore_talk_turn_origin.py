"""Explore-talk review fixes: a missing turn_origin column drops the stamp,
not the turn, and a clock line is Orion's turn even when the prompt is set.
"""
from app import worker
from app.models.aitown_chat_history_log import AitownChatHistoryLogSQL
from app.models.chat_history_log import ChatHistoryLogSQL


def test_missing_column_omits_the_stamp_and_keeps_the_turn():
    worker.set_chat_turn_origin_ready(chat=False, town=False)
    try:
        out = worker.omit_unready_turn_origin(
            ChatHistoryLogSQL, {"prompt": "hi", "turn_origin": "typed"}
        )
        assert out["prompt"] == "hi"
        assert "turn_origin" not in out
        town = worker.omit_unready_turn_origin(
            AitownChatHistoryLogSQL, {"prompt": "town", "turn_origin": "typed"}
        )
        assert "turn_origin" not in town
    finally:
        worker.set_chat_turn_origin_ready(chat=False, town=False)


def test_ready_column_keeps_the_stamp():
    worker.set_chat_turn_origin_ready(chat=True, town=False)
    try:
        out = worker.omit_unready_turn_origin(
            ChatHistoryLogSQL, {"turn_origin": "car_voice"}
        )
        assert out["turn_origin"] == "car_voice"
        town = worker.omit_unready_turn_origin(
            AitownChatHistoryLogSQL, {"turn_origin": "car_voice"}
        )
        assert "turn_origin" not in town
    finally:
        worker.set_chat_turn_origin_ready(chat=False, town=False)


def test_clock_line_is_orion_even_when_the_prompt_is_the_instruction():
    assert worker._memory_turn_initiator(
        "Quiet at the car. Say one short thing.", None, "car_clock"
    ) == "orion"
    assert worker._memory_turn_initiator("hello", None, None) == "juniper"
    assert worker._memory_turn_initiator(
        "hello", {"room_claude": {"prompt": "x"}}, "car_clock"
    ) is None
