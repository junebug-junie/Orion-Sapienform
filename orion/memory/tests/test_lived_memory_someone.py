"""A someone_said memory says so wherever recall shows it. Invented rows only."""
from __future__ import annotations

import pytest

from orion.memory import lived_memory as lm


@pytest.mark.parametrize("voice", [None, "juniper_said", "orion_thought", "someone_said"])
def test_recall_text_says_when_somebody_else_said_it(voice):
    rec = lm.record_from_row(lm.KIND_EPISODE, {"record_id": "m", "purpose": "happened", "text": "A boat is for sale.", "voice": voice})
    says_so = "Someone told me this, and I do not know that it was Juniper: "
    assert rec.text == (says_so if voice == "someone_said" else "") + "A boat is for sale."


def test_every_episode_read_brings_the_voice():
    for sql in (lm.EPISODE_SQL, lm.EPISODE_ENDED_SQL, lm.EPISODE_VALID_AT_SQL, lm.EPISODE_VALID_DURING_SQL):
        assert "m.voice AS voice" in sql
