"""The prompt of a pursuit turn that started by itself. Pure. The trail's own words stay quoted (orion/pursuit/trail.py)."""

from __future__ import annotations

from orion.pursuit.trail import MARKED_TRAIL, choice_words
from orion.pursuit.want_answer import answer_words
from orion.schemas.orion_pursuit import PURSUIT_TRAIL_PLACEHOLDER, OrionPursuitTurnV1, OrionPursuitV1


def turn_prompt(pursuit: OrionPursuitV1, claim: OrionPursuitTurnV1, trail: str, *, marked: bool, in_row: int, in_row_max: int, today: int,
                today_max: int, again: bool = False) -> str:
    out = ["This turn started by itself, because of a choice you stored in a pursuit. Nobody else asked for it.",
           f"You chose: {choice_words(claim.next_kind, None if claim.next_kind != 'at' else claim.due_at, claim.wait_ref)}."]
    if again:
        out.append("An earlier try at this turn was cut off before you stored a choice. What it put on the trail is there.")
    out += [f"It is turn {in_row} of at most {in_row_max} in a row for this pursuit, and {today} of at most {today_max} today for all of them.", "", trail, "",
            f"You hold {pursuit.pursuit_id} in this turn. Put steps on the trail with dig pursue note.",
            "Before the turn ends, say what is next: dig pursue next --now, --at, --wait, --finish or --let-go, with --because. "
            "With no choice it is paused, and nothing starts it again. Letting go is a full ending."]
    if pursuit.want_id:
        out.append(f"If this turn finishes it or lets it go, and your want {pursuit.want_id} has no answer since the pursuit opened, the want is asked about too. "
                   + answer_words(pursuit.want_id))
    if marked:
        # The mark is said here too: an earlier try can have taken in outside content and left no word of it on the trail.
        out.append(f"{MARKED_TRAIL.format(pursuit.pursuit_id)}: part of what this turn starts from was written after outside content. So this turn cannot write to GitHub or open another pursuit.")
    return "\n".join(out)


def fill(prompt: str, text: str) -> str:
    """Put the trail in the place kept for it. The LAST one: what a cut-short attempt found comes before the prompt, and could quote the words."""
    before, found, after = prompt.rpartition(PURSUIT_TRAIL_PLACEHOLDER)
    if not found:
        raise ValueError("the prompt has no place for the trail")
    return before + text + after


__all__ = ["fill", "turn_prompt"]
