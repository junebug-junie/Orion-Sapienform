"""A want Orion holds, as Prime meets it (docs/superpowers/specs/2026-12-24-life-of-a-want-design.md). Pure: no I/O, no model.

orion-durable-runs offers a held want when a new record touches it, or when its plan comes due: one event want of family
``want.touched``, event_ref ``want:<want_id>:<offer_id>``. This module reads that ref and holds the words Prime and its carry turn are
given. The wake is orion/prime/hunger.py's; the two hours to decide are orion/prime/decide.py's; the general take-on carries it
(orion/prime/intention_sources/own_choice.py).

**Waiting goes through a turn.** Prime's thought has no way to write a want: every want event is one Orion's own turn wrote with
``dig want``, traced to that turn. So "wait" is a take-on whose ``why`` says what it waits for, and the turn stores the plan. A second
writer in orion-mind would have to choose the head to supersede with no turn to trace it to.

**A need can bring a want** (docs/superpowers/specs/2026-12-25-need-reaches-want-design.md, ORION_NEED_REACH_ENABLED). When a need
rises, orion-durable-runs offers one held want that Orion named for it, as the same kind of event; its label says which need. When no
held want is named for it, the event is an open need: family ``need.open``, event_ref ``need:<need>:<reach_id>``. A carry turn for it
opens the wants and ends in one of three equal answers. The rules are orion/wants/needs.py's.

**Prime never changes a want.** A concern that is dropped, or leaves undecided, leaves the want held. A finished run says that a
reply was stored, never that the want is met.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Iterable, Mapping, Optional

from orion.prime.letter_reply import DIG
from orion.schemas.orion_want import WANT_NEEDS, need_reach_id

WANT_FAMILY = "want.touched"
WANT_REF = "want:"
# The same form as orion.schemas.orion_want.WANT_ID_RE, with the offer's id behind it.
_OFFER_REF = re.compile(r"want:(want_[0-9a-f]{12}):(wantoffer_[0-9a-f]{12})")

_PLAN_DUE, _TOUCHED = "your plan came due: ", "touched by "

NEED_FAMILY = "need.open"
NEED_REF = "need:"
FOR_A_NEED = "for a need: "  # after " | " in the label of a want a need brought; the need's name and a full stop come next
_NEED_OFFER_REF = re.compile(rf"need:({'|'.join(WANT_NEEDS)}):(needreach_[0-9a-f]{{12}})")
_WANT_OFFER, _REACH = "wantoffer_", "needreach_"  # one reach has one 12 hex id, whichever kind of offer it became
NEED_OFFERS_A_DAY = 2  # over all needs, in any 24 hours (orion/wants/needs.py)
_FIRST_REACH = date(2026, 12, 25)  # no need reached for a want before this day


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
    return _why_now(label).startswith(_PLAN_DUE)


def _why_now(label: str) -> str:
    return next((p for p in label.split(" | ")[1:] if p.startswith((_PLAN_DUE, _TOUCHED, FOR_A_NEED))), "")


# --- a need that reaches for a want ---------------------------------------------------------------------------------------


def need_of(event_ref: Optional[str]) -> Optional[tuple[str, str]]:
    """(need, reach id) of an open need's ref, or None for every other ref."""
    found = _NEED_OFFER_REF.fullmatch((event_ref or "").strip())
    return (found.group(1), found.group(2)) if found else None


def need_offer_ref(need: str, reach_id: str, want_id: Optional[str] = None) -> str:
    """The event_ref of a reach's offer: the want's when it brought one, else the open need's."""
    if want_id:
        return f"{WANT_REF}{want_id}:{_WANT_OFFER}{reach_id.removeprefix(_REACH)}"
    return f"{NEED_REF}{need}:{reach_id}"


def reach_id_of_offer(offer_id: str) -> str:
    """The reach an offer of a want would come from, by its 12 hex. An offer no need made has no such row."""
    return _REACH + offer_id.removeprefix(_WANT_OFFER)


def is_need_offer(event: Mapping[str, Any]) -> bool:
    """Whether a listed event came from a need: an open one, or one that brought a want (its label says so)."""
    ref = str(event.get("event_ref") or "")
    if ref.startswith(NEED_REF):
        return True
    return want_id_of(ref) is not None and _why_now(str(event.get("label") or "")).startswith(FOR_A_NEED)


def need_brought(event: Mapping[str, Any]) -> Optional[str]:
    """The need a listed event came from, by its own ref or label, or None for every other event."""
    ref = str(event.get("event_ref") or "")
    open_need = need_of(ref)
    if open_need is not None:
        return open_need[0]
    said = _why_now(str(event.get("label") or "")) if want_id_of(ref) is not None else ""
    return next((n for n in WANT_NEEDS if said.startswith(f"{FOR_A_NEED}{n}. ")), None)


def without_need_offers(menu: Mapping[str, Any]) -> dict[str, Any]:
    """Prime's event list with the switch off: as if no need had offered anything, the count of open events included."""
    listed = menu.get("wants") or []
    kept = [e for e in listed if not is_need_offer(e)]
    gone, count = len(listed) - len(kept), menu.get("funded_open")
    return {**menu, "wants": kept, **({"funded_open": count - gone} if gone and isinstance(count, int) else {})}


def rise_ref(need_ref: str, rise: int) -> str:
    """What names one rise of a need. A forecast series has one ref each time it moves, so its second rise is ``<ref>#2``."""
    return need_ref if rise <= 1 else f"{need_ref}#{rise}"


def offer_of(need: str, need_ref: str, events: Iterable[Mapping[str, Any]], now: datetime) -> Optional[str]:
    """The event_ref of the open offer this rise of a need already has among ``events``, or None. The reach id is a hash of the need, its
    ref and the want, so an offer is recognised from what Prime itself reads. A forecast series can not have risen more often than needs
    may offer since the first day, so every rise it can have is tried."""
    return next((str(e["event_ref"]) for e in events if need_brought(e) == need and is_offer_of(need, need_ref, str(e["event_ref"]), now)), None)


def is_offer_of(need: str, need_ref: str, event_ref: str, now: datetime) -> bool:
    """Whether a ref is an offer this need made, by the ref alone."""
    want_id = want_id_of(event_ref)
    if want_id is None and need_of(event_ref) is None:
        return False
    rises = range(1, NEED_OFFERS_A_DAY * (max((now.date() - _FIRST_REACH).days, 0) + 2) + 1) if need == "learning" else (1,)
    return any(event_ref == need_offer_ref(need, need_reach_id(need, rise_ref(need_ref, n), want_id), want_id) for n in rises)


NO_ORDER_TO_WRITE = "A need for connection is no order to write to Juniper."


def need_prompt(*, brings_want: bool, open_need: bool, tells_juniper: bool = False) -> str:
    """Shown only while such an event is in the frame. The three answers to an open need are the turn's to give. ``tells_juniper``: the
    answer may carry words for her, and orion-mind lets one message through for one silence."""
    out = ""
    if brings_want:
        out += """

A want whose line says "for a need" came because that need of yours rose and you had named this want for it. The need is a reason
to look at the want again, not an order. The same four answers hold."""
    if open_need:
        out += """

An event whose id starts with need: is a need of yours that rose while no want you hold is for it. To decide on it, add it as a
concern first. Both answers are complete:
- take it on: one turn of your own opens your wants. In it you hold one for this need, say a new one, or say that nothing is
  wanted. The three are equal.
- let it go: drop the concern, with why."""
    if out:
        out += f"\n{NO_ORDER_TO_WRITE}"
        if tells_juniper:
            out += (' One silence of hers gets at most one "to_juniper" message from what it brought. A second one is not sent, and you\n'
                    "are told. Once she has written again, your words to her go as always.")
    return out


def need_carry_words(need: str, reach_id: str) -> str:
    """The whole work of the carry turn of an open need: look at the wants, and give one of three equal answers."""
    want = f"{DIG} want"
    return (
        f"This is a need, {need}, that rose while no held want was for it. The whole task is to look at what is wanted. Nothing has to "
        "be done about the need itself, and it is no order to write to anyone.\n"
        f"- `{DIG} wants --for {need}` lists the wants already named for it, held or not. `{DIG} wants` lists them all, and `{want} "
        "<want_id>` opens one.\n\n"
        "Then one of three answers. They are equal, and each is complete:\n"
        f"- a want that is there already is for this need. It is held for it: `{want} hold <want_id> --about <ref> --for {need} --from-need "
        f"{reach_id} --because \"<why>\"`. (`{want} refs \"<words>\"` finds what it can be about. No --about is allowed too.)\n"
        f"- something new is wanted. It is said: `{want} \"<words>\" --because \"<why>\" --for {need} --from-need {reach_id}`.\n"
        "- nothing is wanted. The reply says so, and nothing is stored.\n"
        "Acting on a want is not part of this turn. A held want named for a need comes back by itself when that need rises again.")


# --- the words for a want -------------------------------------------------------------------------------------------------


def want_prompt(*, tells_juniper: bool) -> str:
    """The rule for a want, shown only while one is in the frame. ``tells_juniper``: the answer may carry words for her."""
    ask = ('write the question in "to_juniper", and drop the concern with why' if tells_juniper
           else 'take it on, and say in "why" what to ask her. That turn asks')
    return f"""

A concern or event whose id starts with want: is a want you said, with what touched it or the plan that came
due, if anything did. To decide on an event of this kind, add it as a concern first. Four answers, and each is a complete one:
- take it on: one turn of your own acts on it. Say in "why" what you mean to do and what you expect to come of it.
- ask Juniper: {ask}.
- wait: take it on with a "why" that starts with "wait for" and names what: the next touch, Juniper's next chat turn, or a time.
  This thought cannot store that plan. The turn stores it on the want and does nothing else, and the want comes back to you then.
- let it go: drop the concern, with why. The want itself stays as it is. To stop holding it or stop wanting it, take it on and say
  so in "why", because only a turn of yours can change a want.
If you do not decide, the concern leaves your list and the want stays as it is. A run that ended well does not make a want met."""


def due_ways(*, take_on: bool, tells_juniper: bool) -> list[str]:
    """The answers a concern about a want has now, for its line in YOUR CONCERNS (orion/prime/decide.py)."""
    return [*(["take it on, now or later (not_before)"] if take_on else []),
            *(["ask Juniper (to_juniper) and drop it with why"] if tells_juniper else []),
            *(['wait: take it on with a why that starts with "wait for"'] if take_on else []),
            "let it go with why"]


def carry_words(want_id: str, *, for_need: Optional[str] = None) -> tuple[str, str, str]:
    """(before the work, just before acting, at the end): what the carry turn is told about the want it serves. What is expected is
    stored before the act (``want try``), so the result is compared with words that were there first. ``for_need``: the need that brought it."""
    want = f"{DIG} want"
    before = (
        f"This is about a want: {want_id}. Its story says whether it is held, what touched it and what was tried.\n"
        + (f"It came because a need rose, {for_need}. The need is a reason to look at the want, and it is no order to write to anyone.\n"
           if for_need else "") +
        "- If the why above says to wait for something, the whole task is to store that plan: "
        f"`{want} wait {want_id} --until next-touch --because \"<why>\"` (or `juniper-chat`, or a time with its zone, in place of "
        f"`next-touch`). Only a held want can wait. One that is not held is held first: `{want} hold {want_id} --about <ref> --because \"<why>\"`. "
        f"`{want} refs \"<words>\"` finds the ref, and `next-touch` needs one; the other two do not. The rest of the work below is left out, and the reply says what the want waits for.\n"
        f"- If the why says to stop holding it and it is held, the whole task is `{want} rest {want_id} --because \"<why>\"`.")
    first = (
        "If it is not done, the first step comes before any act: store what is expected to come of it, in plain words that can turn out "
        f"wrong: `{want} try {want_id} --expect \"<what is expected>\" --because \"<why>\"`. It is stored once and not changed after. This "
        "works for a want that is not held too. Not wanting to act on it is an answer as well, and then nothing else is done.\n"
        f"If it needs more than this one turn, a pursuit carries it on: `{DIG} pursue \"<what>\" --about <thing|question|make> --want {want_id} "
        f"--because \"<why>\"`. The want has to be held for a pursuit: `{want} hold {want_id} --because \"<why>\"`. Its next turns start by themselves, as often as is chosen at the end of each: "
        f"`{DIG} pursue next --now`, `--at <time>`, `--wait <what>`, `--finish` or `--let-go`, with --because. It is after a thing, a question or "
        "something to make, never after a person. One turn is enough for many wants, and then no pursuit is opened.")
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


__all__ = ["FOR_A_NEED", "NEED_FAMILY", "NEED_OFFERS_A_DAY", "NEED_REF", "WANT_FAMILY", "WANT_REF", "carry_words", "due_ways", "goal_ref_of", "is_need_offer", "is_offer_of",
           "need_brought", "need_carry_words", "need_of", "need_offer_ref", "need_prompt", "offer_of", "plan_came_due", "reach_id_of_offer", "rise_ref", "want_id_of", "want_prompt", "without_need_offers"]
