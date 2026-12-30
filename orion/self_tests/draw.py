"""Who may lose what, and the draw.

Starts are taken in blocks of eight inside one stratum: the kind of run, and what such a run may lose in the tests that are
open. In a block each open test takes one start. The others are as usual. The places are random, so nobody can say which start
is next. At most two tests are open, so a block never takes more than two of its eight starts.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, fields
from typing import Iterable, Optional, Sequence

BLOCK = 8
MAX_OPEN = 2
NOTES = "notes"   # what the kickoff shows of Orion's own earlier writing
FEED = "feed"     # "What your other organs lived since your last run"
SECTIONS = (NOTES, FEED)
KINDS = ("investigate", "self_inquiry")


@dataclass(frozen=True)
class RunFacts:
    """What is known of a run before the draw. Every field is needed: a caller that does not know one must not draw."""

    kind: str
    # Such a run loses nothing at all.
    from_juniper: bool
    urgent: bool
    forced: bool
    trial_question: bool      # "Who am I now?", the body question and the anatomy question, while the trial of issue #5679 runs
    # Such a run never loses its notes.
    queued_focus: bool
    juniper_answer: bool
    correction: bool
    consult_result: bool
    carried_question: bool
    naming_voice_or_showing: bool


LOSES_NOTHING = ("from_juniper", "urgent", "forced", "trial_question")
KEEPS_NOTES = ("queued_focus", "juniper_answer", "correction", "consult_result", "carried_question", "naming_voice_or_showing")


def may_lose(facts: RunFacts) -> frozenset[str]:
    """The sections this run may lose. Decided before the draw, from the facts alone."""
    for f in fields(facts):
        if f.name != "kind" and not isinstance(getattr(facts, f.name), bool):
            raise TypeError(f"{f.name} must be True or False, and is {getattr(facts, f.name)!r}")
    if facts.kind not in KINDS or any(getattr(facts, name) for name in LOSES_NOTHING):
        return frozenset()
    if any(getattr(facts, name) for name in KEEPS_NOTES):
        return frozenset({FEED})
    return frozenset({NOTES, FEED})


def in_play(allowed: Iterable[str], open_sections: Iterable[str]) -> tuple[str, ...]:
    """What this start can lose today: what it may lose, of the sections with an open test. Sorted."""
    opened = set(open_sections)
    if len(opened) > MAX_OPEN:
        raise ValueError(f"{len(opened)} tests are open, and at most {MAX_OPEN} may be")
    return tuple(sorted(set(allowed) & opened))


def stratum(kind: str, sections: Sequence[str]) -> str:
    return f"{kind}:{'+'.join(sorted(sections))}"


def next_loss(block_so_far: Sequence[Optional[str]], sections: Sequence[str], rng: Optional[random.Random] = None) -> Optional[str]:
    """What the next start of this block loses. None: it is as usual.

    ``block_so_far``: what each earlier start of the block lost. Picking one of the block's unused places at random, each time,
    gives every order of the eight the same chance. So no order is written down before it is used."""
    if not sections:
        raise ValueError("a start that can lose nothing does not draw")
    if len(set(sections)) != len(sections) or len(sections) > MAX_OPEN:
        raise ValueError(f"not a set of at most {MAX_OPEN} sections: {sections}")
    places: list[Optional[str]] = [*sections, *[None] * (BLOCK - len(sections))]
    for lost in block_so_far:
        places.remove(lost)      # ValueError: this block does not belong to these sections
    if not places:
        raise ValueError("the block is full")
    return (rng or random.SystemRandom()).choice(places)
