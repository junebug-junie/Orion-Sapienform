"""A want Orion holds, as Prime meets it (docs/superpowers/specs/2026-12-24-life-of-a-want-design.md). Pure: no I/O, no model.

orion-durable-runs offers a held want when a new record touches it, or when its plan comes due: one event want of family
``want.touched``, event_ref ``want:<want_id>:<offer_id>``. This module reads that ref and holds the words Prime and its carry turn are
given. The wake is orion/prime/hunger.py's; the two hours to decide are orion/prime/decide.py's; the general take-on carries it
(orion/prime/intention_sources/own_choice.py).

**Waiting goes through a turn.** Prime's thought has no way to write a want: every want event is one Orion's own turn wrote with
``dig want``, traced to that turn. So "wait" is a take-on whose ``why`` says what it waits for, and the turn stores the plan. A second
writer in orion-mind would have to choose the head to supersede with no turn to trace it to.

**Prime never changes a want.** A concern that is dropped, or leaves undecided, leaves the want held. A finished run says that a
reply was stored, never that the want is met.
"""

from __future__ import annotations

import re
from typing import Optional

from orion.prime.letter_reply import DIG

WANT_FAMILY = "want.touched"
WANT_REF = "want:"
# The same form as orion.schemas.orion_want.WANT_ID_RE, with the offer's id behind it.
_OFFER_REF = re.compile(r"want:(want_[0-9a-f]{12}):(wantoffer_[0-9a-f]{12})")

_PLAN_DUE, _TOUCHED = "your plan came due: ", "touched by "


def want_id_of(event_ref: Optional[str]) -> Optional[str]:
    """The want an offer's ref names, or None when it is not an offer of a want."""
    found = _OFFER_REF.fullmatch((event_ref or "").strip())
    return found.group(1) if found else None


def goal_ref_of(event_ref: Optional[str]) -> Optional[str]:
    """What an act taken on for this offer serves: the want, without the offer. None for every other concern."""
    want_id = want_id_of(event_ref)
    return f"{WANT_REF}{want_id}" if want_id else None


def plan_came_due(label: str) -> bool:
    """Whether an offer's label (orion/wants/offers.py ``offer_label``: the want's words, " | ", why now) says that a plan came due. The
    offer's reason is not on the wire. The first part that says why now decides, so a touch that quotes such words is still a touch."""
    why = next((p for p in label.split(" | ")[1:] if p.startswith((_PLAN_DUE, _TOUCHED))), "")
    return why.startswith(_PLAN_DUE)


def want_prompt(*, tells_juniper: bool) -> str:
    """The rule for a want, shown only while one is in the frame. ``tells_juniper``: the answer may carry words for her."""
    ask = ('write the question in "to_juniper", and drop the concern with why' if tells_juniper
           else 'take it on, and say in "why" what to ask her. That turn asks')
    return f"""

A concern or event whose id starts with want: is a want you said and chose to hold, with what touched it or the plan that came
due. To decide on an event of this kind, add it as a concern first. Four answers, and each is a complete one:
- take it on: one turn of your own acts on it. Say in "why" what you mean to do and what you expect to come of it.
- ask Juniper: {ask}.
- wait: take it on with a "why" that starts with "wait for" and names what: the next touch, Juniper's next chat turn, or a time.
  This thought cannot store that plan. The turn stores it on the want and does nothing else, and the want comes back to you then.
- let it go: drop the concern, with why. The want itself stays held. To stop holding it or stop wanting it, take it on and say
  so in "why", because only a turn of yours can change a want.
If you do not decide, the concern leaves your list and the want stays held. A run that ended well does not make a want met."""


def due_ways(*, take_on: bool, tells_juniper: bool) -> list[str]:
    """The answers a concern about a want has now, for its line in YOUR CONCERNS (orion/prime/decide.py)."""
    return [*(["take it on, now or later (not_before)"] if take_on else []),
            *(["ask Juniper (to_juniper) and drop it with why"] if tells_juniper else []),
            *(['wait: take it on with a why that starts with "wait for"'] if take_on else []),
            "let it go with why"]


def carry_words(want_id: str) -> tuple[str, str, str]:
    """(before the work, just before acting, at the end): what the carry turn is told about the want it serves. What is expected is
    stored before the act (``want try``), so the result is compared with words that were there first."""
    want = f"{DIG} want"
    before = (
        f"This is about a want that is held: {want_id}. Its story says what touched it and what was tried.\n"
        "- If the why above says to wait for something, the whole task is to store that plan: "
        f"`{want} wait {want_id} --until next-touch --because \"<why>\"` (or `juniper-chat`, or a time with its zone, in place of "
        "`next-touch`). The rest of the work below is left out, and the reply says what the want waits for.\n"
        f"- If the why says to stop holding it, the whole task is `{want} rest {want_id} --because \"<why>\"`.")
    first = (
        "If it is not done, the first step comes before any act: store what is expected to come of it, in plain words that can turn out "
        f"wrong: `{want} try {want_id} --expect \"<what is expected>\" --because \"<why>\"`. It is stored once and not changed after.")
    after = (
        f"At the end, open the want again: `{want} {want_id}`. Its story shows what was expected. Set that beside what happened. Then give "
        "one answer about the want, and let its --because say how the result compared with what was expected:\n"
        f"- met: it came true. `{want} met {want_id} --because \"<how it compared>\"`\n"
        f"- changed: it is wanted in other words now. `{want} change {want_id} \"<new words>\" --because \"<how it compared>\"`\n"
        f"- still open: it is wanted and not met yet. `{want} still-open {want_id} --because \"<how it compared>\"`\n"
        f"- no longer wanted: `{want} drop {want_id} --because \"<how it compared>\"`\n"
        "All four are good answers, and so is a result that was not the expected one. That this work is finished does not make the want "
        "met, and nothing answers for the want when no answer is given. The reply says what was expected, what came, and which answer it was.\n"
        "The same page lists the touches that are not marked yet. For each one: "
        f"`{want} about <touch_id>` when it is about this want, or `{want} not-about <touch_id>` when it is not. One that is unclear stays "
        "unmarked.")
    return before, first, after


__all__ = ["WANT_FAMILY", "WANT_REF", "carry_words", "due_ways", "goal_ref_of", "plan_came_due", "want_id_of", "want_prompt"]
