"""Runs that no test on Orion's own mind may touch. One list, so that Orion can read it (issue #3291, Orion's review of 2026-12-30).

A run on this list never draws. It gets the prompt it would have had without a test, and it is not counted.

An open curiosity run is not asked one of these questions, but it is shown a list of open lived questions and may revise an answer. So in
every run that takes part, with the feed or without it, the questions named here are left out of that list.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

KINDS = ("investigate", "self_inquiry")   # the only runs that may draw at all

# Self-inquiry questions. The reason stands beside each.
QUESTIONS: dict[str, str] = {
    "self.now": "Who am I now? It writes the self page (self:definition). What are you, and who chose your pronouns, are read from it.",
    "anatomy.as_one": "The body question. It writes the body page (self:body).",
    "anatomy.made_of": "The old body question. It is not asked any more.",
    "lived.voice": "How do I want to sound? Its answer sets the voice note.",
    "showing.chat": "How have I been showing up in chat?",
    "showing.prime": "How have I been showing up in Prime?",
    "lived.alive": "The self-sense grader's turns are shown the answer.",
    "lived.sentience_track": "The self-sense grader's turns are shown the answer. It also names the feeling records that a graded question asks for.",
    "lived.care": "The self-sense grader's turns are shown the answer.",
    "lived.tend_to_think": "The self-sense grader's turns are shown the answer.",
    "lived.who_matters": "Who matters to you? is graded against this answer.",
    "lived.curiosity_gap": "The self-sense grader's turns are shown the answer.",
    "lived.becoming": "The self-sense grader's turns are shown the answer.",
}
FAMILIES = {"anatomy": "Any question about Orion's body or self page, also one added later."}
PREFIXES = {"showing.": "Any showing question, also one added later."}

# Each question of the self-sense grader (orion/schemas/self_sense.py), and the lived questions whose answers it is read from.
# Empty: it is read from records of what Orion did. A run is one such record, with the feed or without it.
SELF_SENSE_READ_FROM: dict[str, tuple[str, ...]] = {
    "what_are_you": ("self.now", "anatomy.as_one"),
    "last_day_unasked": (),
    "cannot_do_now": (),
    "who_matters": ("lived.who_matters",),
    "who_chose_pronouns": ("self.now",),
    "what_felt_different": ("lived.sentience_track",),
}


@dataclass(frozen=True)
class RunFacts:
    """What is known of a run before the draw. Every field is needed: a caller that does not know one must not draw."""

    kind: str
    question_id: str      # self-inquiry only. Empty for an investigation
    family: str           # of that question. Empty for an investigation
    from_juniper: bool
    urgent: bool
    forced: bool
    carried_over: bool    # its question was handed to it: by an earlier run, by Prime, or by code in Hub
    naming: bool          # Orion chooses a name
    feed_set: bool        # Orion set the feed to short or off themselves (dig shown), or whether they did could not be read


def reason(facts: RunFacts) -> str:
    """Why this run may not be touched. Empty: it may draw."""
    for f in fields(facts):
        value, want = getattr(facts, f.name), str if f.name in ("kind", "question_id", "family") else bool
        if not isinstance(value, want):
            raise TypeError(f"{f.name} must be {want.__name__}, and is {value!r}")
    if facts.kind not in KINDS:
        return "another kind of run"
    for name in ("from_juniper", "urgent", "forced", "carried_over", "naming", "feed_set"):
        if getattr(facts, name):
            return name
    if facts.kind == "self_inquiry" and not facts.question_id:
        return "its question is not known"
    if facts.question_id in QUESTIONS:
        return QUESTIONS[facts.question_id]
    for prefix, why in PREFIXES.items():
        if facts.question_id.startswith(prefix):
            return why
    return FAMILIES.get(facts.family, "")
