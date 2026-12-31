"""Explore-talk review fixes: a missing turn_origin column drops the stamp,
not the turn, and a clock line is Orion's turn even when the prompt is set.
"""
import pytest

from app import worker
from app.models.aitown_chat_history_log import AitownChatHistoryLogSQL
from app.models.chat_history_log import ChatHistoryLogSQL


STAMPS = {"turn_origin": "car_voice", "speaker": "juniper", "speaker_basis": "assumed", "door": "car"}


@pytest.fixture(autouse=True)
def _reset():
    yield
    worker.set_chat_columns_ready(chat=(), town=())


def test_missing_column_omits_the_stamp_and_keeps_the_turn():
    worker.set_chat_columns_ready(chat=(), town=())
    for model in (ChatHistoryLogSQL, AitownChatHistoryLogSQL):
        assert worker.omit_unready_chat_columns(model, {"prompt": "hi", **STAMPS}) == {"prompt": "hi"}


def test_ready_columns_keep_their_stamps_and_the_town_mirror_never_gets_a_speaker():
    worker.set_chat_columns_ready(chat=("id", *STAMPS), town=("id", "turn_origin"))
    assert worker.omit_unready_chat_columns(ChatHistoryLogSQL, {"prompt": "hi", **STAMPS}) == {"prompt": "hi", **STAMPS}
    assert worker.omit_unready_chat_columns(AitownChatHistoryLogSQL, {"prompt": "hi", **STAMPS}) == {
        "prompt": "hi", "turn_origin": "car_voice"}


def test_clock_line_is_orion_even_when_the_prompt_is_the_instruction():
    assert worker._memory_turn_initiator(
        "Quiet at the car. Say one short thing.", None, "car_clock"
    ) == "orion"
    assert worker._memory_turn_initiator("hello", None, None) == "juniper"
    assert worker._memory_turn_initiator(
        "hello", {"room_claude": {"prompt": "x"}}, "car_clock"
    ) is None


@pytest.mark.parametrize("speaker, opened_by", [
    (None, "juniper"), ("juniper", "juniper"), ("unknown", "someone_else"), ("orion", "orion")])
def test_a_prompt_is_junipers_only_when_the_row_does_not_name_somebody_else(speaker, opened_by):
    assert worker._memory_turn_initiator("hello", None, None, speaker) == opened_by


def test_a_blank_prompt_that_nobody_asked_for_is_still_not_memory():
    assert worker._memory_turn_initiator("", {}, None, "orion") is None
