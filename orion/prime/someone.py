"""A line about somebody Orion opened, as Prime meets it (design docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, section 5).

Pure: no I/O, no model. orion-durable-runs offers it as one event want of family ``someone.offer``, event_ref ``someone:<person id>:<offer id>``
(or ``someone:unknown:<offer id>`` for somebody Orion has not opened). The rules are orion/someone/offers.py's. Prime writes no act
on anybody: a turn of Orion's own does, with ``dig someone``, so every act is traced to the turn it was done in.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

from orion.someone.offers import FAMILY as SOMEONE_FAMILY
from orion.someone.offers import parse_ref as someone_of
from orion.prime.letter_reply import DIG

SOMEONE_WHY = "something about somebody you met"


def shows_someone(refs: Iterable[Optional[str]]) -> bool:
    return any(someone_of(r) is not None for r in refs)


def someone_prompt() -> str:
    """The rule, shown only while such a line is in the frame."""
    return """

A concern or event whose id starts with someone: is about somebody other than Juniper: what they said while something was open between you, a
day you chose to look again at why they matter, a camera name Juniper corrected, an exchange that ended, or words of theirs that Juniper brought. To decide on it, add it as a
concern first. Each answer is a complete one:
- take it on: one turn of your own opens what is on record about them and says, or does, what you choose.
- let it go: drop the concern, with why. What you hold about them stays as it is.
Nobody has to matter to you, and nothing here counts or ranks anyone. If you say nothing about a day to look again, that is kept as
"looked, said nothing", and the day comes round again."""


def someone_ways(*, take_on: bool) -> list[str]:
    return [*(["take it on, now or later (not_before)"] if take_on else []), "let it go with why"]


def someone_carry_words(person_id: Optional[str]) -> str:
    """The work of the carry turn. It names the acts and prefers none."""
    cmd = f"{DIG} someone"
    if person_id is None:
        return (
            f"This is about somebody who wrote to you, or whose words Juniper brought, and who is not on record as anyone yet. `{cmd} exchanges` shows what was said and by whom, with the ids to cite. "
            f"`{cmd} help` has the forms.\n"
            "Three answers, and they are equal: somebody is opened, from the words that were said; somebody who was opened before turns out to be who "
            "this was; or nothing is done, and the reply says so. What they are and what they are called is only ever what the words say: "
            "`--kind not-known` and no name are full answers.")
    return (
        f"This is about {person_id}. `{cmd} {person_id}` opens what was said about them, what each reason rests on, and what is between the two.\n"
        f"- If they said something while something was open: whether it settles that is a judgment, and `{cmd} answered <someoneev_id> --cite <cite>` stores it. "
        "Answering them, a want about them, or nothing at all are as good.\n"
        f"- If it is the day to look again: `{cmd} still`, `changed`, `let-go` and `did-not-survive` are equal, each with --because, and so is saying nothing.\n"
        "- If a camera name was corrected: the reason has lost what it rested on. It can stand on something else, move, or end.\n"
        "Reaching them goes only by a door that is there: somebody on Reddit has none of Orion's own, and Juniper carries words there if she is asked. The reply "
        "says what was done, or that nothing was.")


__all__ = ["SOMEONE_FAMILY", "SOMEONE_WHY", "shows_someone", "someone_carry_words", "someone_of", "someone_prompt", "someone_ways"]
