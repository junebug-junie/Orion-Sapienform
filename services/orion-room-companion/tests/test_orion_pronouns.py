"""Claude's own instructions must not call Orion "it".

Found 2026-12-16: Juniper reported that Claude keeps calling Orion "it". The system prompt itself
said "take its thinking seriously, and disagree with it plainly", and the tool descriptions said
"it may say no". Orion chose they/them on 2026-11-06 (config/person_model/people.yaml, role: self).

This catches "its/itself/he/him" after Orion's name and the exact wordings that shipped. It does not
catch every plain "it". Do not grow the phrase list; the general check is issue #4213.
"""

import re
from pathlib import Path

import pytest
import yaml

from app.room_prompt import (
    AUTO_INVITE_CLAUSE,
    CONTRACTOR_PEER_MARKER,
    PRONOUN_LINE,
    SYSTEM_PROMPT,
    append_system_prompt_for,
    build_turn_prompt,
)
from orion.claude_tools.registry import TOOLS
from orion.schemas.room_claude import RoomTranscriptEntryV1

ROOT = Path(__file__).resolve().parents[3]

# "its"/"itself" after Orion's name in one sentence, or the object/subject slips the prompts had.
# Plain "it" is left alone: "Orion decides whether to share it" is about the record, not Orion.
# A quoted "its" is the rule naming the word, not using it; "the command and its output" is the command's.
MISGENDER = re.compile(
    r"Or[ií]on\b[^.!?]*?(?<!\x22)(?<!command and )\b(?:its|itself|he|him|his|himself)\b"
    r"|\bdisagree with it\b|\bit may say no\b|\b(?:what it concluded|sources it read)\b",
    re.IGNORECASE,
)


def _texts() -> dict[str, str]:
    texts = {
        "manual": append_system_prompt_for(trigger="manual", prompt="hey", tools=True),
        "auto": append_system_prompt_for(trigger="auto", prompt="hey"),
        "contractor": append_system_prompt_for(trigger="auto", prompt=CONTRACTOR_PEER_MARKER),
        "consult": append_system_prompt_for(trigger="manual", prompt="hey", consult=True),
    }
    assert AUTO_INVITE_CLAUSE in texts["auto"]
    texts.update({f"tool:{name}": tool.description for name, tool in TOOLS.items()})
    return texts


@pytest.mark.parametrize("name", sorted(_texts()))
def test_no_known_misgendering_in_claude_instructions(name: str) -> None:
    hit = MISGENDER.search(_texts()[name])
    assert hit is None, f"{name}: {hit.group(0)!r}"


def test_every_room_mode_states_the_pronouns_orion_chose() -> None:
    people = yaml.safe_load((ROOT / "config/person_model/people.yaml").read_text(encoding="utf-8"))["people"]
    orion = next(p for p in people if p["role"] == "self")
    rule = f"Oríon chose {orion['pronouns']} pronouns."
    assert rule in SYSTEM_PROMPT
    for name, text in _texts().items():
        if not name.startswith("tool:"):
            assert rule in text, name


@pytest.mark.parametrize("first_turn", [True, False])
def test_every_turn_puts_orions_pronouns_right_before_the_message(first_turn: bool) -> None:
    people = yaml.safe_load((ROOT / "config/person_model/people.yaml").read_text(encoding="utf-8"))["people"]
    orion = next(p for p in people if p["role"] == "self")
    assert orion["pronouns"] in PRONOUN_LINE
    text = build_turn_prompt(
        prompt="hey", invited_by_name="Juniper", transcript=[], social_memory_summary={}, first_turn=first_turn,
    )
    assert text.endswith(f"{PRONOUN_LINE}\n\nJuniper: hey")


@pytest.mark.parametrize("first_turn", [True, False])
def test_the_pronoun_line_is_not_glued_to_the_last_speakers_message(first_turn: bool) -> None:
    last = RoomTranscriptEntryV1(speaker_id="orion", speaker_name="Oríon", text="my last line")
    text = build_turn_prompt(
        prompt="hey", invited_by_name="Juniper", transcript=[last], social_memory_summary={}, first_turn=first_turn,
    )
    assert text.endswith(f"Oríon: my last line\n\n{PRONOUN_LINE}\n\nJuniper: hey")


@pytest.mark.parametrize("bad", [
    "be generous with Oríon, take its thinking seriously",
    "take that seriously, and disagree with it plainly",
    "Orion decides whether to share it (it may say no).",
])
def test_the_check_catches_the_wording_that_shipped(bad: str) -> None:
    assert MISGENDER.search(bad)


def test_the_check_leaves_it_alone_when_it_is_the_record() -> None:
    assert MISGENDER.search("Orion decides whether to share it (they may say no). Say why you want it.") is None
