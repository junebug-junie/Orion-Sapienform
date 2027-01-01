"""Is it true that somebody just said who they are? The stance reads the message and says so (ThoughtEventV1.spoken_name): whose name it
is, whether the words deny it, and the words. Code takes it only when the speaker gave the name as their own, did not deny it, and the
words were said, in that order, with the name in them. There is no list of phrases. How well the stance reads this is measured with
orion/common_ground/evals/run_spoken_name_eval.py."""

from __future__ import annotations

import unicodedata
from typing import Optional

from orion.schemas.listener import SpokenNameV1
from orion.schemas.said import SPEAKER_JUNIPER

NAME_MAX_WORDS = 4
_APOSTROPHES = {"'", chr(0x2019), chr(0x2BC)}


def _words(text: str) -> list[str]:
    """Case, punctuation and spacing do not count: speech has none of them. An apostrophe joins, anything else parts."""
    plain = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(c if c.isalnum() or unicodedata.category(c).startswith("M") else "" if c in _APOSTROPHES else " " for c in plain).split()


def _holds(whole: list[str], part: list[str]) -> bool:
    return bool(part) and any(whole[i:i + len(part)] == part for i in range(len(whole) - len(part) + 1))


def shown_name(name: str) -> Optional[str]:
    """The name as a person reads it, on one line. None when it is not one."""
    text = " ".join(str(name or "").split()).strip(" .,!?;:")
    return text if len(text) <= 80 and 0 < len(_words(text)) <= NAME_MAX_WORDS else None


def said_name(claim: Optional[SpokenNameV1], transcript: str) -> Optional[str]:
    """The name, when the claim holds against what was said. Else None."""
    if claim is None or claim.introduces != "themself" or claim.denied:
        return None
    words = _words(claim.words)
    if not _holds(_words(transcript), words) or not _holds(words, _words(claim.name)):
        return None
    return shown_name(claim.name)


def car_speaker(name: str) -> str:
    """The speaker id of somebody who said this name at the car. It is that name at the car and nothing more: no person record, no
    camera name, no voice."""
    plain = "_".join(_words(name))
    return SPEAKER_JUNIPER if plain == SPEAKER_JUNIPER else f"car:{plain}"


__all__ = ["car_speaker", "said_name", "shown_name"]
