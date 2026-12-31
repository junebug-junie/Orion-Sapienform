"""The name to print beside a stored chat row's prompt: Juniper only when the words are known to be hers.

The rule is orion/schemas/said.py. ``row`` holds ``speaker``, ``speaker_basis`` and ``door`` of chat_history_log; without them it is
an old row, and hers."""

from __future__ import annotations

from typing import Any, Mapping

from orion.schemas.said import SPEAKER_ORION, words_are_junipers

JUNIPER = "Juniper"
ORION = "Orion"     # Orion spoke first: the prompt is an instruction, nobody's words
SOMEONE_AT_THE_CAR = "Someone at the car"
SOMEONE = "Someone (not known to be Juniper)"


def chat_asker(row: Mapping[str, Any]) -> str:
    speaker, door = row.get("speaker"), row.get("door")
    if words_are_junipers(speaker=speaker, speaker_basis=row.get("speaker_basis"), door=door):
        return JUNIPER
    if speaker == SPEAKER_ORION:
        return ORION
    return SOMEONE_AT_THE_CAR if door == "car" else SOMEONE
