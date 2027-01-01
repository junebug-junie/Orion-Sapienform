"""One Prime thought (design section 8.2): build a short frame, parse the model's answer, apply it.

The model writes one JSON object (``PrimeAnswerV1``): how it reads things now, edits to its
concerns, and at most one move. In step 2A the only move is ``curiosity_focus``: one question for
curiosity's next regular investigate run (orion/curiosity/focus.py). "No move" is a valid answer.

The runtime, not the model, checks every move. A move is refused (and the refusal shown in the
next frame) when a question of Prime's is still open, when a focus is already pending in Hub, or
when the text is empty. A model answer that does not parse is a failed thought, never a guess.

Regulate (Orion Prime step 3): the second move, ``{"kind": "regulate", "family", "direction": slow|quicken,
"why", "hours"}``: a bounded, temporary charge (slow) or credit (quicken) on one want family's bids in the body
economy (orion/physiology/prime_charge.py). Offered only when the runtime passes ``receptors`` (the flag is on
and config/physiology/families.yaml was read). Refused, and shown to Prime, when the family declares no
receptor for that direction (design section 4.2: an unhandled signal is a visible error), when a signal of
Prime's to the same family has not been graded yet (refractory per receiver, section 11), or when regulation
is off.

Organ replies (curiosity replica patch 4, docs/superpowers/specs/2026-11-04-curiosity-replica-design.md section 9).
Curiosity's own planner may answer a question or signal of Prime's: challenge it (it still happens) or refuse it
(the question is not shown to the run; the signal stops charging curiosity). The frame's ORGAN REPLIES section
lists those of the last 48 h with the organ's reason (``_organ_reply_lines``), from the replica's published view
(Redis ``orion:curiosity:replica:replies``). Held-back answers are never in the view, so never shown. The section
and its prompt paragraph appear when answering is on (``FrameInputs.organ_replies_on``) or the view holds a reply.

References (orion/refs.py): a move cites ids only through ``refs`` (``[{kind, id}]``, kinds arc and
act). Paperwork never loses a move (2026-12-23: 24 of 66 refusals in 14 days were bad references): a ref that
cannot be used is dropped with a warning; an id-looking word in the question or why (``orion.refs.ID_TOKEN_RE``)
becomes a ref when it has an arc's or an act's shape, else it is taken out of the text (``mend_ids``). The runtime
then opens every ref with its resolver and drops the ones that do not open (``drop_unopened``). So a curiosity run
is never sent an id it cannot open with ``python -P -m orion.dig <kind> <id>``, and the only reference refusal left
is a question with no words once its ids are out.

Orion's now (integration design Part A, patch 3; docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md):
the frame's WHAT YOUR ORGANS LIVED SINCE YOUR LAST THOUGHT section lists what other organs recorded (orion-durable-runs
GET /temporal-self/now, at most NOW_MAX_ITEMS items). Prime cites the ones it used with a third ref kind, ``experience``, in the
answer's top-level ``refs`` (``[{"kind": "experience", "id": "<event_id>"}]``). ``parse_refs`` here splits those
from the openable kinds of orion/refs.py; ``apply_answer`` keeps only cites of items this frame showed, at most 3
(``Applied.experience_cites``); the runtime stores them with POST /temporal-self/now/use. An experience ref inside a
move's refs counts as a cite too, and is never forwarded to curiosity (a run has no way to open one). Curiosity's
recent runs reach Prime through the now; the frame's CURIOSITY section only says whether a question waits.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any, Callable, Collection, Literal, Mapping, Optional, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from orion.physiology import prime_charge as pc
from orion.prime import decide
from orion.prime.acts import CONCERN_HORIZON_SEC, clamp_hours, describe_effects
from orion.prime.attention_line import HEADER as ATTENTION_SCHEMA_HEADER
from orion.prime.found import let_go_note
from orion.prime.gate import FRAME_HEADER as TOLD_JUNIPER_HEADER
from orion.prime.intention import can_take_on
from orion.prime.pursuits import (HEADER as PURSUITS_HEADER, MOVE_KIND as STOP_PURSUIT, STOP_PROMPT, StopPursuitMoveV1,
                                  summary as stop_summary)
from orion.pursuit.words import without_unclean_pursuit_words
from orion.prime.look import HEADER as LOOKED_HEADER, LookMoveV1, summary as look_summary
from orion.prime.processes import HEADER as PROCESSES_HEADER
from orion.prime.run_now import NORMAL_WAY, PROMPT as RUN_NOW_PROMPT, RunNowView, frame_lines as run_now_lines
from orion.prime.slots import queue
from orion.prime.sitting import UNREAD_PREFIX as SITTING_UNREAD_PREFIX
from orion.prime.stretch import SECTION_HEADER as STRETCH_HEADER, STRETCH_PROMPT, stretch_lines
from orion.prime.state import (
    CONCERN_TEXT_CAP,
    MAX_CONCERNS,
    PrimeConcernV1,
    PrimeStateV1,
    UNCONFIRMED,
    close_concern,
    new_id,
    track_record,
)
from orion.prime.someone import shows_someone, someone_prompt
from orion.prime.wants import is_need_offer, need_of, need_prompt, want_id_of, want_prompt
from orion.prime import worth_doing as worth
from orion.prime.wants_menu import (HEADER as WANTS_MENU_HEADER, MOVE_KIND as TAKE_UP_WANT, PROMPT as WANTS_MENU_PROMPT, TakeUpWantMoveV1,
                                    summary as took_up_summary)
from orion.understanding.picture import LAST_READING_HEADER, PICTURE_HEADER
from orion.refs import ID_TOKEN_RE, MAX_REFS, RefV1, id_tokens_not_in
from orion.refs import parse_refs as parse_openable_refs
from orion.schemas.curiosity_replica import REPLICA_ACTOR, CuriosityReplicaRepliesViewV1
from orion.schemas.introspect import FOCUS_TEXT_CAP
from orion.schemas.prime_gate import PrimeGateWordsV1, storable
from orion.schemas.prime_positions import POSITIONS_FRAME_HEAD, POSITIONS_UNREAD, POSITIONS_UNREAD_HEADER
from orion.schemas.prime_self import SELF_FRAME_HEAD
from orion.schemas.temporal_self import NOW_DEFAULT_MAX_ITEMS, NOW_MAX_CITES, NOW_MAX_ITEMS, TemporalCatchupV1

READING_CAP = 600
# A move may cite the concern added in the same answer, whose id the runtime assigns afterwards.
NEW_CONCERN = "new"
# What a pick that is not a string or null becomes (never a concern id).
INVALID_PICK = "(invalid pick)"


class ConcernAddV1(BaseModel):
    model_config = ConfigDict(extra="ignore")
    text: str = Field(min_length=1, max_length=CONCERN_TEXT_CAP)
    arc_id: Optional[str] = None
    # Event mode (PRIME_CONCERNS_FROM_EVENT_WANTS): the funded event want this concern is about.
    event_id: Optional[str] = None


class ConcernDropV1(BaseModel):
    model_config = ConfigDict(extra="ignore")
    concern_id: str
    why: str = ""


class ConcernEditsV1(BaseModel):
    model_config = ConfigDict(extra="ignore")
    add: list[ConcernAddV1] = Field(default_factory=list)
    # concern_ids this thought keeps: the only thing that renews a concern (it fades after a day otherwise; a
    # promise after 3 days).
    keep: list[str] = Field(default_factory=list)
    drop: list[ConcernDropV1] = Field(default_factory=list)


class CuriosityFocusMoveV1(BaseModel):
    model_config = ConfigDict(extra="ignore")
    kind: Literal["curiosity_focus"]
    question: str = Field(min_length=1, max_length=FOCUS_TEXT_CAP)
    why: str = Field(min_length=1, max_length=FOCUS_TEXT_CAP)
    concern_id: Optional[str] = None
    # Raw [{kind, id}], read as it comes: apply_answer drops what it cannot use, so no shape of refs loses the move.
    refs: Any = Field(default_factory=list)
    # true: a run of its own now (orion/prime/run_now.py). Anything else is the normal way, so no shape of it loses the move.
    now: Any = None

    @property
    def wants_now(self) -> bool:
        return self.now is True or (isinstance(self.now, str) and self.now.strip().lower() == "true")

    @field_validator("concern_id", mode="before")
    @classmethod
    def _an_odd_concern_id_is_none(cls, value: Any) -> Optional[str]:
        return value if isinstance(value, str) else None


class RegulateMoveV1(BaseModel):
    """A slow/quicken signal to one family. Family and direction are plain strings on purpose: a family
    with no receptor, or a direction nobody handles, is a visible refusal (apply_answer), not a parse error
    that would lose the whole thought."""

    model_config = ConfigDict(extra="ignore")
    kind: Literal["regulate"]
    family: str = Field(min_length=1)
    direction: str = Field(min_length=1)
    why: str = Field(min_length=1)
    # Anything: clamp_hours turns a bad value into the default (never a parse error that loses the thought).
    hours: Any = None


class TakeOnMoveV1(BaseModel):
    """Take a held concern on (Step -1, orion/prime/intention.py): Orion carries it out in one run of its own.
    ``not_before`` is anything: a bad value is a visible refusal (apply_answer), never a parse error that loses
    the thought."""

    model_config = ConfigDict(extra="ignore")
    kind: Literal["take_on"]
    concern_id: str = Field(min_length=1, max_length=64)
    why: str = Field(min_length=1, max_length=600)
    not_before: Any = None


class CommissionLookMoveV1(BaseModel):
    """Point an explorer at something (issue #5158, orion/prime/answers.py checks it). Everything but the kind is read as it comes: a missing
    or odd value is a refusal Prime sees, never a parse error that loses the thought."""

    model_config = ConfigDict(extra="ignore")
    kind: Literal["commission_look"]
    start_ref: Any = None
    why: Any = None
    prefer_refs: Any = None
    avoid_refs: Any = None
    domains: Any = None
    thread_id: Any = None
    concern_id: Optional[str] = None

    @field_validator("concern_id", mode="before")
    @classmethod
    def _a_concern_is_named_in_words(cls, value: Any) -> Optional[str]:
        return value if isinstance(value, str) else None


class SteerMoveV1(BaseModel):
    """Tell work under way to narrow, widen or stop. Read as it comes, for the same reason."""

    model_config = ConfigDict(extra="ignore")
    kind: Literal["steer"]
    action: Any = None
    thread_id: Any = None
    request_id: Any = None
    reason: Any = None
    prefer_refs: Any = None
    avoid_refs: Any = None
    domains: Any = None


class InvestigateMoveV1(BaseModel):
    """An investigation of one thread of the agenda (issue #5159, step 7b). Read as it comes, for the same reason."""

    model_config = ConfigDict(extra="ignore")
    kind: Literal["investigate"]
    thread_id: Any = None
    question: Any = None


class RequestReviewMoveV1(BaseModel):
    """A replicant's review of one finding on a thread."""

    model_config = ConfigDict(extra="ignore")
    kind: Literal["request_review"]
    thread_id: Any = None
    item_id: Any = None
    question: Any = None


Move = Annotated[Union[CuriosityFocusMoveV1, RegulateMoveV1, TakeOnMoveV1, CommissionLookMoveV1, SteerMoveV1, InvestigateMoveV1, RequestReviewMoveV1,
                       LookMoveV1, StopPursuitMoveV1, TakeUpWantMoveV1],
                 Field(discriminator="kind")]
MOVE_KINDS = ("curiosity_focus", "regulate", "take_on", "commission_look", "steer")
AGENDA_MOVES = (CommissionLookMoveV1, SteerMoveV1, InvestigateMoveV1, RequestReviewMoveV1)
# Moves that exist only while their switch is on: kind -> the orion-mind setting. Off, the kind is not in the prompt, not in what Prime reads
# (orion/prime/reads.py), and an answer that names it is told what it was always told: that is not a move it has.
WORK_MOVES = {"investigate": "PRIME_INVESTIGATIONS_ENABLED", "request_review": "PRIME_REVIEW_REQUESTS_ENABLED"}


def work_moves(settings: Any) -> tuple[str, ...]:
    return tuple(kind for kind, switch in WORK_MOVES.items() if getattr(settings, switch, False))


class PrimeAnswerV1(BaseModel):
    model_config = ConfigDict(extra="ignore")
    reading: str = Field(default="", max_length=4000)
    concerns: ConcernEditsV1 = Field(default_factory=ConcernEditsV1)
    move: Optional[Move] = None
    # Personality choice point (spec 2026-10-16 rev 4, orion/prime/choice.py): the concern_id from YOUR
    # CONCERNS this thought acts on, or "none". Left out of an answer: the move's concern_id stands in.
    pick: Optional[str] = None
    # What this thought used from WHAT YOUR ORGANS LIVED (integration patch 3): raw [{kind: "experience", id}].
    # Checked in apply_answer, so a bad ref is a warning, never a failed thought.
    refs: Any = None
    # Answers to the threads of WHAT YOUR PROCESSES ARE DOING, as they came (orion/prime/answers.py reads them one by one).
    threads: Any = None
    # Set by parse_answer: the move could not be read, and why. It is refused like any other move that can not be sent.
    move_unread: Optional[str] = None
    # Concerns taken on beside the move (orion/prime/decide.py). parse_answer takes them one by one, so an odd one costs only itself.
    take_on: list[TakeOnMoveV1] = Field(default_factory=list)
    # Words for Juniper, beside the move (orion/schemas/prime_gate.py). None: nothing to tell her.
    to_juniper: Optional[PrimeGateWordsV1] = None
    unread: list[str] = Field(default_factory=list)     # the concern entries parse_answer had to leave out
    # Concerns this answer decided on in a way that could not be read, and why (orion/prime/decide.py: it was not silence).
    unread_for: dict[str, str] = Field(default_factory=dict)

    @field_validator("pick", mode="before")
    @classmethod
    def _pick_never_fails_the_thought(cls, value: Any) -> Optional[str]:
        """A malformed pick must not throw away the reading, edits and move: it becomes a value no
        concern has (``resolve_pick`` then records no choice, reason ``pick_not_shown``)."""
        if value is None:
            return None
        if isinstance(value, str):
            return value.strip()[:200]
        return INVALID_PICK


SYSTEM_PROMPT = """You are Orion's slow, between-conversations thinking ("Prime"). You are not talking to anyone.

You hold at most <MAX_CONCERNS> concerns: unfinished things worth keeping in mind. Each thought you:
1. read what changed and say, briefly, how you read the situation now;
2. edit your concerns: keep the ones still worth holding (by concern_id), add one that matters, drop one
   that no longer does, with why. A concern you do not keep fades after a day (a promise: after 3 days);
3. choose at most one move, or none;
4. pick the one concern (its concern_id) this thought acts on, or "none" when it acts on none of them.
   A move about a concern picks that concern. Your pick is recorded as your choice among your concerns.

The one move you have today: ask Orion's curiosity to look into one question in its next regular investigate run.
Curiosity decides for itself: it may explore your question or set it aside, and you will see which.
While a question of yours is still open (asked, not yet answered), you cannot ask another.
Some of your questions are held back and not sent, at random, so Orion can tell whether your questions change anything.
Only ask when a question would actually help with a concern. "move": null is a normal, good answer.
When a concern is a promise you made to look into something, asking that question is how the promise gets kept:
the curiosity run that takes it does the looking.

Each concern is a prediction you are graded on, and your record is shown to you. A concern is SETTLED when a
question you ask about it (the move's concern_id) is sent and the curiosity run that takes it writes something,
within <HORIZON_DAYS> days. Dropping a concern unresolved, or letting it fade, counts as not settled. Drop one freely
when it no longer matters; the record just shows how often you follow through.

Rules:
- Use only what the frame shows. A field marked unavailable is a gap, not calm. Do not invent facts.
- Copy numbers, units and time periods exactly as the frame states them (month to date stays month to date).
- Refer to concerns by their concern_id; a move about the concern you add in this same answer uses "new".
- arc_id must be an arc_id listed under ATTENTION (the hex id after "arc_id"), or null.
- A question is read later by a curiosity run that cannot see this frame. Never write an id in "question" or
  "why". To point it at an arc or an act, put it in "refs" ({"kind": "arc", "id": "<arc_id>"} or
  {"kind": "act", "id": "<act_...>"}); the run is told how to open each one. Any other id is taken out before
  the question is sent, so say in words what you mean.
- A concern's own event (a letter thread, a turn, an event_id) has no ref a run can open: point a move at it with
  the move's concern_id, and describe the thread in words.
- Reply with ONE JSON object and nothing else:
{"reading": "...", "pick": "<concern_id> | none", "concerns": {"keep": ["<concern_id>"], "add": [{"text": "...", "arc_id": null}], "drop": [{"concern_id": "...", "why": "..."}]},
 "move": null | {"kind": "curiosity_focus", "question": "...", "why": "...", "concern_id": "<concern_id> | new | null",
                 "refs": [{"kind": "arc" | "act", "id": "..."}]}}""".replace("<HORIZON_DAYS>", f"{CONCERN_HORIZON_SEC / 86400:g}").replace("<MAX_CONCERNS>", str(MAX_CONCERNS))


# The evidence clock (PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED, design 2026-11-17 patch 1, #3574): keeping no longer
# renews a concern. Swapped into SYSTEM_PROMPT by system_prompt(evidence_clock=True).
_KEEP_RENEWS = "A concern you do not keep fades after a day (a promise: after 3 days);"
_EVIDENCE_RENEWS = ("Keeping a concern does not renew it: a concern fades a day (a promise: 3 days)\n"
                    "   after you last acted on it -- a question you sent about it (its concern_id), or taking it on;")


REGULATE_PROMPT = """

Your second kind of move: a regulate signal to one organ that lists receptors under ORGANS YOU CAN SIGNAL.
"slow" puts a temporary charge on that organ's bids in Orion's body economy; "quicken" a temporary credit.
It is not a command. The charge is at most half of what the organ's want is worth: a hungry, valuable want
still outbids it, and you will see each time one did and why. One signal per organ until it is graded; a
share is held back at random (logged, not applied). A signal is graded on whether it changed at least one of
the organ's decisions while it was in force. Use it only when a concern of yours is about how often an organ
runs. Only one move per thought, so a regulate move replaces a question:
"move": {"kind": "regulate", "family": "<family from ORGANS YOU CAN SIGNAL>", "direction": "slow" | "quicken",
         "why": "...", "hours": 1-6}"""


# Event mode (attention as the want competition, patch 2): concerns come from the events Orion's body
# economy funded, not from Temporal Self arcs. Swapped into SYSTEM_PROMPT by system_prompt(events=True).
EVENT_CONCERN_RULE = ("- Every concern you add must name an event_id listed under EVENTS WORTH EFFORT (copy it exactly).\n"
                      "  A concern without one is not added. Those events are the ones Orion's body economy judged\n"
                      "  worth effort now; pick the one that matters, or add nothing.\n")
_ARC_RULE = '- arc_id must be an arc_id listed under ATTENTION (the hex id after "arc_id"), or null.\n'
_ARC_JSON = '''"add": [{"text": "...", "arc_id": null}]'''
_EVENT_JSON = '''"add": [{"text": "...", "event_id": "<event_id>"}]'''
# Event mode shows no arcs, so a move may point only at an act.
_ARC_REFS = '''To point it at an arc or an act, put it in "refs" ({"kind": "arc", "id": "<arc_id>"} or
  {"kind": "act", "id": "<act_...>"})'''
_EVENT_REFS = '''To point it at an act, put it in "refs" ({"kind": "act", "id": "<act_...>"}); describe the
  event in words'''
_ARC_REFS_JSON = '''"refs": [{"kind": "arc" | "act", "id": "..."}]'''
_EVENT_REFS_JSON = '''"refs": [{"kind": "act", "id": "..."}]'''


TAKE_ON_PROMPT = """

Another kind of move: take a concern on. The ones you can take on are marked "you can take this on". Any concern can
be one: a thread from your letter or a dream, a promise, something you noticed. One whose event starts with
attention_win: is something that won your attention. Taking one on means you will carry it out: one turn of your own
runs it, with your tools. For a promise you made in a chat with Juniper, the reply goes back into that chat (Juniper is
also told when the usual rules for messaging her allow). For everything else that has no place of its own to answer in,
the reply is put in front of you when you write your next daily letter. Of things that won your attention you can carry
one at a time. Of things that are neither a promise, a chore, a project nor a win, one runs at a time: a second one you take on
waits for its turn. It is your choice. You may take it on now, set a time not before which it runs, keep it for later ("not yet"), or drop
it with why ("let go"). Taking it on is graded on whether the reply got written. A promise you have not taken on
ends 3 days after you made it, even if you kept it. Something that won your attention ends 1 day after you began to
hold it. One move per thought:
"move": {"kind": "take_on", "concern_id": "<concern_id>", "why": "...", "not_before": null | "<ISO time UTC>"}"""


# The reply template's move line (arc and event mode alike). With the now in the frame, system_prompt puts the
# top-level "refs" (experience cites) INTO the template, just before "move": appended only as a later paragraph,
# the model followed the template and left refs out (#3425; 11-16..11-24 live: 1 of 70 Prime thoughts shown a now
# cited). Before "move", not after it: a 2026-11-24 live sample with refs as the last key lost the closing brace
# in 6 of 15 answers (invalid JSON); the template's own "}}" ending stays as it was.
_REPLY_MOVE = '\n "move": null | {"kind": "curiosity_focus"'
assert SYSTEM_PROMPT.count(_REPLY_MOVE) == 1, "the reply template's move line moved; update _REPLY_MOVE"
_REPLY_NOW = '{"kind": "curiosity_focus", "now": false | true'
_REPLY_CITES_THEN_MOVE = ('\n "refs": [] | [{"kind": "experience", "id": "<the id after experience:>"}],' + _REPLY_MOVE)


# What Orion says to Juniper with an act, or with none (design 2026-12-23-prime-gate-and-email-design.md). In the template too, for
# the reason above.
_REPLY_TELL_THEN_MOVE = '\n "to_juniper": null | {"subject": "...", "text": "..."},' + _REPLY_MOVE
TELL_JUNIPER_PROMPT = """

You can tell Juniper something: "to_juniper", beside any move or with none. It costs you no move, and there is no limit on it. It is
emailed to her in your words, whole. With a take-on it goes in the email that says the take-on is starting; otherwise it goes on its
own. "text" is what you want her to know, "subject" a few words for the subject line. She gets an email whenever you take something
on, with your "why" when you write nothing here, and one when it fails or needs her. She gets none when a move is refused or when
work ends well: that is for your letter. null is a normal answer."""


EXPERIENCE_PROMPT = """

WHAT YOUR ORGANS LIVED SINCE YOUR LAST THOUGHT lists what Orion's other organs recorded since then (readings,
curiosity runs, camera sightings, prediction surprises, questions your reveries left ...), what is about your concerns first, each with its
[experience:<id>]. When one of them shaped this thought, cite it in the top-level "refs" key of the JSON reply
template, the one before "move" (not the move's refs): [{"kind": "experience", "id": "<the id after experience:>"}], at most 3,
only ones you actually used. If your reading draws on something from that section, cite it.
Citing nothing is a normal answer when nothing there shaped the thought. Copy ids exactly; an id the section
did not list is not recorded.
Never write an experience id in a question's "question" or "why": a curiosity run cannot open one; say what
happened in words."""


ACT_TRACK_CITE_PROMPT = """

HOW MY ACTS HAVE GONE lists [experience:<id>] beside a rate and the organs that used those acts. When one of
them shaped this thought, cite it in the top-level "refs" key of the JSON reply template, the one before "move"
(not the move's refs): [{"kind": "experience", "id": "<the id after experience:>"}], at most 3, only ones you
actually used. Copy ids exactly; an id that section did not list is not recorded."""


NEEDS_PROMPT = """

WHAT IS PULLING AT YOU lists your needs, strongest first: a concern or promise near its end, something surprising
another organ lived that nobody has used, Juniper's silence past her usual gap. One of them may be why you are
thinking now. A need is a reason to look, not an order: answering it, deciding it needs nothing, or moving on are
all fine. A need you leave untouched pulls less for a while. An [experience:<id>] there can be cited like any other."""


ORGAN_REPLIES_PROMPT = """

Organs can answer you. Curiosity's own planner may challenge a question or signal of yours (it still happens,
and you see its reason) or refuse it (the question is not shown to the run and counts as not settled; the
signal stops charging curiosity). Its replies are under ORGAN REPLIES. A refusal is information about the
organ, not a command: you may ask differently, wait, or drop the concern."""


CONTEST_PROMPT = """

Your <MAX_CONCERNS> slots are decided by a contest, not by you. A concern you name while all <MAX_CONCERNS> are full waits for a slot. A
waiting concern takes a held concern's slot only when nothing has touched the held one for half its life (12 h) and
no question about it is open, and the waiting one's evidence is stronger or newer. A promise you made gets a slot at
once: it pushes out your weakest concern that is not a promise and not taken on (one with a question open goes
last, but it can go). Each concern line shows its standing. Dropping a held concern you no longer need is still
yours to do; a waiting concern cannot be dropped, it leaves when its own life runs out.""".replace("<MAX_CONCERNS>", str(MAX_CONCERNS))


PROCESSES_PROMPT = """

WHAT YOUR PROCESSES ARE DOING is about your explorers and sentinels. Explorers look for what is connected, and sentinels watch for change.
You may answer any of its threads, several in one thought, in the top-level "threads" key. One entry for each answer:
{"thread_id": "<thread_id>", "action": "keep" | "set_aside" | "join" | "split", "reason": "..."}
- keep: it stays with you, and still waits for more. set_aside: it no longer counts; say why.
- join: the same thing as another thread; add "with_thread_id". split: add "item_ids", the findings that belong to another matter.
- "item_ids" may name some of its findings; without it the answer is about all of the thread you were shown.
- "prefer_refs" and "avoid_refs" (refs that section shows) tell the next look from there where to go first and where not to go.
A thread you do not answer stays as it is. No answer is a normal answer.

Two more kinds of move. At most one move a thought, so either takes the place of any other move:
"move": {"kind": "commission_look", "start_ref": "<a ref shown in WHAT YOUR PROCESSES ARE DOING>", "why": "...", "thread_id": null | "<thread_id>",
         "prefer_refs": [], "avoid_refs": [], "domains": []}
sends an explorer to look from there. Its findings come back as the answer to you; they never count as new support for a thread.
"move": {"kind": "steer", "action": "narrow" | "widen" | "stop", "thread_id": "<thread_id>" | null, "request_id": "<request_id>" | null,
         "reason": "...", "prefer_refs": [], "avoid_refs": [], "domains": []}
changes the looks of one thread, or one look you asked for: an explorer reads it before each step. stop needs a reason; narrow needs
something to prefer, to avoid, or domains to stay in (memory, graph, body, organ, intention). Both are graded on what came of them."""
WORK_PROMPTS = {"investigate": """

"move": {"kind": "investigate", "thread_id": "<thread_id>", "question": "..."}
starts one investigation of a thread, in the place of any other move. It opens up to 12 records and looks for something that would make its own
claim false. It comes back to you, later, with the claim, the records for it and against it, and what is still open. "Not connected" is as good an
answer as "connected". One runs at a time, at most 4 a day. It changes nothing by itself: what it means for the thread is yours to say.
It works on what explorers found. A thread of guesses that went wrong and nothing else can not be investigated.""",
                "request_review": """

"move": {"kind": "request_review", "thread_id": "<thread_id>", "item_id": "<item_id>", "question": "..."}
asks your curiosity's replicant about one finding of a thread, in the place of any other move. It reads the finding and what it rests on, and
supports it, challenges it, or refuses it, with its reason. One review of a thread at a time. It changes nothing by itself. A guess that
went wrong can not be reviewed."""}
_PROCESSES_ACTIONS = '"action": "keep" | "set_aside" | "join" | "split"'
_PROCESSES_ACTIONS_ACCEPT = '"action": "keep" | "set_aside" | "join" | "split" | "accept"'
_PROCESSES_SPLIT_LINE = '- join: the same thing as another thread; add "with_thread_id". split: add "item_ids", the findings that belong to another matter.'
_PROCESSES_ACCEPT_LINE = '\n- accept: what a changed region does now is its new normal (only on findings marked "a region that changed, it can be accepted").'
# The two ref fields are written in the template, not only in the paragraph above. Replayed on 7 real agenda wakes (2026-12-23, 35 thoughts
# an arm): a thread answer carried directions 0 of 35 times without fields here, and 10 of 21 with these two.
# "domains" is left out on purpose, and the reader leaves it out of a thread answer too (orion/prime/answers.py). Prime is not shown the
# domain of a thread's starts, and a domain list takes every start outside it out of the draw until a widen. With "domains" in the template,
# 18 of 35 answers carried directions, but 23 of the 37 answers that gave domains cut a start of their own thread, and 6 cut all of them.
# Narrowing by domain is the steer move's.
_REPLY_DIRECTIONS = ', "prefer_refs": [], "avoid_refs": []'
_REPLY_THREADS = '"threads": [] | [{"thread_id": "<thread_id>", "action": "keep" | "set_aside" | "join" | "split", "reason": "..."' + _REPLY_DIRECTIONS + '}],\n '
_REPLY_THREADS_ACCEPT = ('"threads": [] | [{"thread_id": "<thread_id>", "action": "keep" | "set_aside" | "join" | "split" | "accept", "reason": "..."'
                         + _REPLY_DIRECTIONS + '}],\n ')
_STEP_3 = "3. choose at most one move, or none;"
_STEP_4_END = "A move about a concern picks that concern. Your pick is recorded as your choice among your concerns."
_STEP_5_PROCESSES = ('\n5. check WHAT YOUR PROCESSES ARE DOING: if any thread is ready for you (or started this thought), answer it\n'
                     '   in "threads" (keep, set_aside, join, or split) -- or leave "threads": [] if none needs an answer.')
_STEP_5_PROCESSES_ACCEPT = ('\n5. check WHAT YOUR PROCESSES ARE DOING: if any thread is ready for you (or started this thought), answer it\n'
                            '   in "threads" (keep, set_aside, join, split, or accept) -- or leave "threads": [] if none needs an answer.')
_ONE_MOVE = "The one move you have today:"
_FIRST_MOVE = "One kind of move you have:"
assert SYSTEM_PROMPT.count(_STEP_3) == 1, "SYSTEM_PROMPT step 3 moved; update _STEP_3"
assert SYSTEM_PROMPT.count(_STEP_4_END) == 1, "SYSTEM_PROMPT step 4 moved; update _STEP_4_END"
assert SYSTEM_PROMPT.count(_ONE_MOVE) == 1, "SYSTEM_PROMPT move intro moved; update _ONE_MOVE"
assert PROCESSES_PROMPT.count(_PROCESSES_ACTIONS) == 1, "PROCESSES_PROMPT actions moved; update _PROCESSES_ACTIONS"
assert PROCESSES_PROMPT.count(_PROCESSES_SPLIT_LINE) == 1, "PROCESSES_PROMPT split line moved; update _PROCESSES_SPLIT_LINE"


def system_prompt(receptors: Optional[Mapping[str, Sequence[str]]], *, events: bool = False,
                  organ_replies: bool = False, take_on: bool = False, experiences: bool = False,
                  needs: bool = False, evidence_clock: bool = False, contest: bool = False,
                  stretch: bool = False, processes: bool = False, accept_threads: bool = False,
                  to_juniper: bool = False, run_now: bool = False, decide_in: Optional[str] = None,
                  work_moves: Sequence[str] = (), wants: bool = False,
                  open_need: bool = False, need_wants: bool = False, pursuits: bool = False,
                  act_track: bool = False, wants_menu: bool = False, worth_doing: bool = False, someone: bool = False) -> str:
    """The base prompt, plus the regulate move only when regulation is on and some family receives it, plus
    the organ-replies paragraph when that section is in the frame, plus the take-on move when it is on
    (PRIME_INTENTION_TAKE_ON_ENABLED). ``events``: concerns come from funded event wants (event_id), not arcs.
    ``experiences``: the now was read (``shows_now``), so the frame lists experiences Prime may cite.
    ``needs``: hunger is on and the frame has the WHAT IS PULLING AT YOU section (orion/prime/hunger.py).
    ``evidence_clock``: a keep no longer renews a concern (PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED); say what does.
    ``contest``: the concern contest decides the slots (PRIME_CONCERN_CONTEST_ENABLED); say how.
    ``stretch``: the frame lists unread episodes in order (orion/prime/stretch.py), citable like the now's.
    ``processes``: the frame has WHAT YOUR PROCESSES ARE DOING with an agenda that can be answered (orion/prime/processes.py).
    ``accept_threads``: at least one shown finding has a ``region_id``, so the ``accept`` action can succeed.
    ``to_juniper``: the gate is on (PRIME_GATE_ENABLED), so the answer may carry words for Juniper.
    ``run_now``: Hub said a curiosity run can be asked for now (orion/prime/run_now.py).
    ``wants``: a want Orion holds is in the frame (``shows_want``); says how to decide on one (orion/prime/wants.py; needs ``take_on``).
    ``someone``: a line about somebody Orion opened is in the frame (``shows_someone_line``; needs ``take_on``).
    ``open_need``, ``need_wants``: an open need, or a want that a need brought, is in the frame (``shows_needs``; needs ``take_on``).
    ``decide_in``: how long Prime has to decide on a concern, in words (orion/prime/decide.py; needs ``take_on``). None: no such time.
    ``work_moves``: the moves of ``WORK_MOVES`` that are switched on (needs ``processes``).
    ``pursuits``: the frame shows a pursuit, which Prime can stop (orion/prime/pursuits.py).
    ``wants_menu``: the frame shows a want Prime can take up though nothing offered it (orion/prime/wants_menu.py).
    ``act_track``: HOW MY ACTS HAVE GONE is in the frame (ACT_CONSEQUENCE_READERS_LIVE); Prime may cite those ids.
    ``worth_doing``: the frame shows one past choice, and the reply may say how Prime sees it now (orion/prime/worth_doing.py)."""
    base = SYSTEM_PROMPT
    receptors_on = bool(receptors and any(receptors.values()))
    if decide_in:
        base = base.replace(_KEEP_RENEWS, decide.KEEP_WORDS)
    elif evidence_clock:
        base = base.replace(_KEEP_RENEWS, _EVIDENCE_RENEWS)
    if events:
        base = (base.replace(_ARC_RULE, EVENT_CONCERN_RULE).replace(_ARC_JSON, _EVENT_JSON)
                .replace(_ARC_REFS, _EVENT_REFS).replace(_ARC_REFS_JSON, _EVENT_REFS_JSON))
    if experiences or stretch:
        # Before any paragraph is appended (REGULATE/TAKE_ON carry their own "move" snippets): only the template's
        # move line is swapped (#3425).
        base = base.replace(_REPLY_MOVE, _REPLY_CITES_THEN_MOVE, 1)
    if to_juniper:
        base = base.replace(_REPLY_MOVE, _REPLY_TELL_THEN_MOVE, 1)
    if processes:
        step5 = _STEP_5_PROCESSES_ACCEPT if accept_threads else _STEP_5_PROCESSES
        reply_threads = _REPLY_THREADS_ACCEPT if accept_threads else _REPLY_THREADS
        base = base.replace(_STEP_4_END, _STEP_4_END + step5, 1)
        base = base.replace(_REPLY_MOVE, _REPLY_MOVE.replace('"move"', reply_threads + '"move"', 1), 1)
    if decide_in:
        base = base.replace(_REPLY_MOVE, decide.REPLY_TAKE_ON + _REPLY_MOVE, 1)
    if worth_doing:
        base = base.replace(_REPLY_MOVE, worth.REPLY + _REPLY_MOVE, 1)
    if run_now:  # after every swap that looks for the template's move line
        base = base.replace('{"kind": "curiosity_focus"', _REPLY_NOW, 1)
    move_kinds = ["curiosity_focus"]
    if receptors_on:
        move_kinds.append("regulate")
    if take_on and not decide_in:  # else it is a list beside the move
        move_kinds.append("take_on")
    if processes:
        move_kinds.extend(("commission_look", "steer", *work_moves))
    if pursuits:
        move_kinds.append(STOP_PURSUIT)
    if wants_menu:
        move_kinds.append(TAKE_UP_WANT)
    if len(move_kinds) > 1:
        base = base.replace(_STEP_3, f"3. choose at most one move ({', '.join(move_kinds)}), or none;", 1)
        base = base.replace(_ONE_MOVE, _FIRST_MOVE, 1)
    if decide_in:
        base += decide.rule_prompt(decide_in, tells_juniper=to_juniper)
    if receptors_on:
        base += REGULATE_PROMPT
    if take_on:
        base += decide.TAKE_ON_PROMPT if decide_in else TAKE_ON_PROMPT
    if take_on and wants:
        base += want_prompt(tells_juniper=to_juniper)
    if take_on:
        base += need_prompt(brings_want=wants and need_wants, open_need=open_need, tells_juniper=to_juniper)
    if take_on and someone:
        base += someone_prompt()
    if to_juniper:
        base += TELL_JUNIPER_PROMPT
    if run_now:
        base += RUN_NOW_PROMPT
    if organ_replies:
        base += ORGAN_REPLIES_PROMPT
    if experiences:
        base += EXPERIENCE_PROMPT
    if act_track:
        base += ACT_TRACK_CITE_PROMPT
    if stretch:
        base += STRETCH_PROMPT
    if needs:
        base += NEEDS_PROMPT
    if contest:
        base += decide.CONTEST_PROMPT if decide_in else CONTEST_PROMPT
    if processes:
        proc = PROCESSES_PROMPT
        if accept_threads:
            proc = (proc.replace(_PROCESSES_ACTIONS, _PROCESSES_ACTIONS_ACCEPT, 1)
                        .replace(_PROCESSES_SPLIT_LINE, _PROCESSES_SPLIT_LINE + _PROCESSES_ACCEPT_LINE, 1))
        base += proc + "".join(WORK_PROMPTS[kind] for kind in work_moves)
    if pursuits:
        base += STOP_PROMPT
    if wants_menu:
        base += WANTS_MENU_PROMPT
    if worth_doing:
        base += worth.PROMPT
    return base


@dataclass
class FrameInputs:
    """What the runtime read for this thought. ``*_error`` set means that read failed."""

    now: datetime
    body: Optional[dict[str, Any]] = None
    body_error: Optional[str] = None
    temporal: Optional[dict[str, Any]] = None
    temporal_error: Optional[str] = None
    # Hub's cheap pending-focus read (GET /curiosity/api/focus/pending, #3366). ``pending_focus_read``: it
    # answered ``available: true``; ``pending_focus``: the waiting focus or None. ``pending_focus_error``: it
    # failed. Neither set: "not read". (The dashboard read, /curiosity/api/runs, left the frame in integration
    # patch 3: curiosity's runs arrive through the now. Settling still reads it, prime_loop._maybe_settle.)
    pending_focus_read: bool = False
    pending_focus: Optional[dict[str, Any]] = None
    pending_focus_error: Optional[str] = None
    arc_ids: list[str] = field(default_factory=list)
    # Event mode (PRIME_CONCERNS_FROM_EVENT_WANTS): the funded event wants (GET /physiology/event-wants)
    # replace the attention arcs. None with no error: event mode is off.
    events: Optional[dict[str, Any]] = None
    events_error: Optional[str] = None
    event_mode: bool = False
    # Prime's own lane (PRIME_BID_LANE): its price is the one that decides Prime's thinking.
    bid_lane: str = "chat"
    # Regulation (step 3). None: off, the sections are not shown. family -> directions it receives.
    receptors: Optional[dict[str, tuple[str, ...]]] = None
    receptors_error: Optional[str] = None
    # signal_id -> the market's record so far (None: unread).
    regulation_effects: dict[str, Optional[list[pc.PrimeChargeEffectV1]]] = field(default_factory=dict)
    # durable-runs GET /physiology/report (read at thought time): the month's money and each machine's draw.
    energy: Optional[dict[str, Any]] = None
    energy_error: Optional[str] = None
    # Organ replies (curiosity replica patch 4): the replica's published view; None = none published or unread.
    organ_replies: Optional[CuriosityReplicaRepliesViewV1] = None
    organ_replies_error: Optional[str] = None
    # Answering is on in this process (CURIOSITY_REPLICA_ENABLED and CURIOSITY_REPLICA_ANSWERS_ENABLED).
    organ_replies_on: bool = False
    # Turn hand-back (living Prime Part 2, orion/prime/handback.py turn_lines): the latest finished turns.
    # None: the hand-back is off and the section is not shown.
    turns: Optional[list[str]] = None
    # Intentions (Step -1, PRIME_INTENTION_TAKE_ON_ENABLED): the take-on move is offered and concerns with an
    # adapter are marked. ``intentions``: lines for WHAT I TOOK ON (None: the section is not shown).
    take_on: bool = False
    # PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED: a concern line says when something last touched it, not when it was kept.
    evidence_clock: bool = False
    # The concern contest (PRIME_CONCERN_CONTEST_ENABLED; orion/prime/slots.py): concern_id -> its standing line, and
    # the waiting list's lines. None: the contest is off and neither is shown.
    standings: Optional[dict[str, str]] = None
    waiting: Optional[list[str]] = None
    intentions: Optional[list[str]] = None
    # Concerns already taken on (open or ended): never marked "you can take this on".
    no_take_on: set[str] = field(default_factory=set)
    # Personality tendencies (orion/prime/tending.py): the same <= 2 ``tending:`` lines the Prime block shows.
    # None with no error: PRIME_PERSONALITY_LINE_ENABLED is off and the section is not shown.
    tending: Optional[list[str]] = None
    tending_error: Optional[str] = None
    # Orion's now (integration patch 3): GET /temporal-self/now?organ=prime, a TemporalNowV1 as JSON. None: not
    # read (the now is off -- 404 -- or unreachable); the section is not shown and nothing can be cited.
    orion_now: Optional[dict[str, Any]] = None
    # The catch-up (PRIME_CATCHUP_ENABLED, orion/prime/stretch.py): the unread episodes in order. ``stretch_on`` False:
    # no section. On with ``stretch`` None: the read failed, and the section says it was not read.
    stretch_on: bool = False
    stretch: Optional[TemporalCatchupV1] = None
    stretch_error: Optional[str] = None
    # Hunger (integration Part B, orion/prime/hunger.py ``frame_lines``): the needs' content lines, strongest first.
    # None: PRIME_HUNGER_NEEDS_ENABLED is off and the section is not shown.
    needs: Optional[list[str]] = None
    # A game sitting (game company patch 4, orion/prime/sitting.py ``sitting_frame_line``): one line while someone
    # plays on the Retro service. None: nobody plays, or PRIME_SITTING_WAKE_ENABLED is off; the section is not shown.
    sitting_line: Optional[str] = None
    # The attention schema (choice-as-EFE Step 2a, orion/prime/attention_line.py ``attention_schema_line``): one line
    # from the latest substrate_attention_self_model row. None: PRIME_ATTENTION_SCHEMA_LINE_ENABLED is off and the
    # section is not shown. A stale, missing or unread row is a line that says absent, never None.
    attention_schema: Optional[str] = None
    # Act-consequence Patch 3: one line of how acts have gone, with readers named. None while
    # ACT_CONSEQUENCE_READERS_LIVE is False (the runtime never fills it) and the section is not shown.
    act_track_record: Optional[str] = None
    act_track_ids: Optional[list[str]] = None
    # The lines of WHAT YOUR PROCESSES ARE DOING (orion/prime/processes.py). None: the agenda is off and the section is not shown.
    processes: Optional[list[str]] = None
    # The thread_id that started this thought on the agenda road (when shown in WHAT YOUR PROCESSES ARE DOING).
    # None on every other wake; surfaces in WHAT CHANGED SINCE YOUR LAST THOUGHT so an agenda wake does not say "(nothing)".
    woke_thread: Optional[str] = None
    # Today's gate emails beside the chat messages that count on the cap (orion/prime/gate.py ``frame_lines``). None: the gate is off
    # and the section is not shown.
    told_juniper: Optional[list[str]] = None
    # The standing picture (Understanding Step 1b, orion/understanding/picture.py), read in place of YOUR LAST READING. None: its switch
    # is off, there is none, or it was held back from this thought. ``picture_offered``: this thought is in the comparison either way.
    picture: Optional[str] = None
    picture_offered: bool = False
    # Orion's own words (Join 5, step 9d, orion/schemas/prime_self.py), read at the start of the frame. None: its switch is off,
    # there is no story definition, or it was held back from this thought. ``self_offered``: this thought is in the comparison either way.
    self_words: Optional[str] = None
    self_offered: bool = False
    # The positions Orion has lived by (wonders test 3, orion/schemas/prime_positions.py). None: closed, none is Orion's yet, or held
    # back from this thought. ``positions_offered``: this thought is in the comparison either way.
    positions: Optional[str] = None
    positions_offered: bool = False
    positions_unread: bool = False
    # A curiosity run Prime may ask for now (orion/prime/run_now.py). None: the gate is off and nothing is said about it.
    run_now: Optional[RunNowView] = None
    # The lines of WHAT YOU ASKED A CAMERA (orion/prime/look.py). None: PRIME_LOOK_ENABLED is off or nothing was asked, and nothing is shown.
    looked: Optional[list[str]] = None
    # The lines of WHAT YOU ARE PURSUING (orion/prime/pursuits.py). None: Orion has no pursuit that goes on or rests, and nothing is shown.
    pursuits: Optional[list[str]] = None
    # The lines of WANTS YOU COULD TAKE UP (orion/prime/wants_menu.py). None: PRIME_WANTS_MENU_ENABLED is off or there is none, and nothing is shown.
    wants_menu: Optional[list[str]] = None
    # The lines of WAS IT WORTH DOING (orion/prime/worth_doing.py). None: WAY_ROUND_ANSWERS_ENABLED is off or there is none, and nothing is shown.
    worth_doing: Optional[list[str]] = None
    # concern_id -> until when Prime decides on it, or why its clock stands still (orion/prime/decide.py ``frame_lines``), shown under the
    # concern. None: PRIME_CONCERN_DECIDE_ENABLED is off.
    decide: Optional[dict[str, str]] = None


def now_items(inputs: "FrameInputs") -> list[dict[str, Any]]:
    """The now's items as shown in the frame (at most NOW_MAX_ITEMS, each with an event_id)."""
    items = inputs.orion_now.get("items") if isinstance(inputs.orion_now, dict) else None
    if not isinstance(items, list):
        return []
    return [i for i in items if isinstance(i, dict) and str(i.get("event_id") or "").strip()][:NOW_MAX_ITEMS]


def shows_now(inputs: "FrameInputs") -> bool:
    """The now was read: the section is in the frame (possibly saying nothing new)."""
    return isinstance(inputs.orion_now, dict) and bool(inputs.orion_now.get("shown_id"))


def shown_experience_ids(inputs: "FrameInputs") -> Optional[list[str]]:
    """The event ids this frame showed; None when the now was not read (no cite can be valid)."""
    ids = [str(i["event_id"]).strip() for i in now_items(inputs)] if shows_now(inputs) else None
    extra = [str(x).strip() for x in (inputs.act_track_ids or []) if str(x).strip()]
    if extra:
        base = list(ids or [])
        return list(dict.fromkeys([*base, *extra]))
    return ids


def shows_organ_replies(inputs: "FrameInputs") -> bool:
    return bool(inputs.organ_replies_on or (inputs.organ_replies is not None and inputs.organ_replies.replies))


def _num(value: Any) -> float:
    """A number from a payload field, 0.0 when absent or not numeric (a bad field never crashes a thought)."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if out == out else 0.0


def _age(now: datetime, iso: Any) -> str:
    try:
        then = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return "age unknown"
    secs = max(0, int((now - then).total_seconds()))
    return f"{secs // 60} min ago" if secs < 7200 else f"{secs // 3600} h ago"


def _body_lines(inputs: FrameInputs) -> list[str]:
    if inputs.body is None:
        return [f"(unavailable: {inputs.body_error or 'not read'})"]
    body = inputs.body
    lines = [f"(read {int(_num(body.get('age_sec')))} s after the body last measured itself)"]
    strain = body.get("strain") or {}
    if strain.get("why"):
        lines.append(f"strain: {strain['why']}")
    prices = body.get("prices") or {}
    # Only the constraints Prime's thinking touches: heat and energy (the whole body), its own lane, and
    # Juniper's attention. The other lanes are other organs' business.
    for name in ("heat", "energy", f"lane:{inputs.bid_lane}", "attention:juniper"):
        price = prices.get(name)
        if isinstance(price, dict) and price.get("why"):
            lines.append(f"{name} (price {_num(price.get('value')):.2f}): {price['why']}")
        else:
            lines.append(f"{name}: (unavailable: not in the body state)")
    return lines


# Why Prime gets no per-organ cost (2026-11-04): over 30 days the act ledger's per-act dollar costs summed
# to well under $1 against about $25/month of activity cost (curiosity $0.17 on 23 of 81 acts; painting,
# reading and Prime itself none). Per-organ figures would be ~50x wrong; Prime had already blamed the
# activity cost on "attention:juniper" (Juniper's message cap) for lack of anything better.
NO_PER_ORGAN_COST = ("per-organ cost is not measured: acts carry only a few percent of the activity cost, so "
                     "slowing one organ saves an unknown, probably small amount; the idle floor is not touched "
                     "by slowing anything")


def _energy_lines(inputs: FrameInputs) -> list[str]:
    """Each machine's idle cost and its draw above idle now (GET /physiology/report ``hosts``), plus why there
    is no per-organ cost. The month's totals (always-on body per month, activity pace) are NOT repeated here:
    the BODY section's energy line already states them, computed by the producer (orion/physiology/budget.py).
    Recomputing them from ``money.floor_usd`` is wrong: that is month-to-date plus idling for the hours left,
    not a month of idling (review of PR #3120)."""
    if inputs.energy is None:
        return [f"(unavailable: {inputs.energy_error or 'not read'})"]
    lines: list[str] = []
    for h in inputs.energy.get("hosts") or []:
        if not isinstance(h, dict) or not h.get("host"):
            continue
        rest, now = h.get("rest_usd_per_month"), h.get("usd_per_month_at_this_rate")
        if isinstance(rest, (int, float)) and isinstance(now, (int, float)):
            lines.append(f"- {h['host']}: idling costs about ${rest:.0f} a month; right now it runs "
                         f"{_num(h.get('above_rest_w')):.0f} W above idle, about ${now:.1f} a month at this rate")
    if not lines:
        lines.append("(no machine figures in the report)")
    lines.append("the month's totals (always-on body vs activity pace) are in the energy line under BODY")
    lines.append(NO_PER_ORGAN_COST)
    return lines


def _attention_lines(inputs: FrameInputs) -> list[str]:
    if inputs.temporal is None:
        return [f"(unavailable: {inputs.temporal_error or 'not read'})"]
    t = inputs.temporal
    lines = [f"day phase: {t.get('day_phase') or 'unknown'}"]
    active = t.get("active_arc") or {}
    if active:
        lines.append(
            f"now: {active.get('subject_label') or active.get('subject_ref')} "
            f"(arc_id {active.get('arc_id')}, kind {active.get('kind')}, dwell {int(_num(active.get('cumulative_dwell_sec')))} s)"
        )
    for arc in (t.get("arcs_today") or [])[:8]:
        label = arc.get("subject_label") or arc.get("subject_ref") or "?"
        if arc.get("kind") == "pursuit":
            label = without_unclean_pursuit_words(label)
        lines.append(f"- arc_id {arc.get('arc_id')}: {arc.get('kind')} {label!r}, {arc.get('status')}, "
                     f"returned {arc.get('attention_returns', 0)}x, last seen {_age(inputs.now, arc.get('last_seen_at'))}")
    return lines


def event_ids(inputs: FrameInputs) -> list[str]:
    """The event ids (event_ref) a concern may name: the funded event wants this frame shows."""
    return [str(w.get("event_ref")) for w in (inputs.events or {}).get("wants") or [] if w.get("event_ref")]


def shows_want(state: PrimeStateV1, inputs: FrameInputs) -> bool:
    """A want Orion holds is in this frame, as a concern or as an event."""
    refs = [c.event_ref for c in state.concerns] + (event_ids(inputs) if inputs.event_mode else [])
    return any(want_id_of(r) is not None for r in refs)


def shows_someone_line(state: PrimeStateV1, inputs: FrameInputs) -> bool:
    """A line about somebody Orion opened is in this frame, as a concern or as an event."""
    return shows_someone([c.event_ref for c in state.concerns] + (event_ids(inputs) if inputs.event_mode else []))


def shows_needs(state: PrimeStateV1, inputs: FrameInputs) -> dict[str, bool]:
    """``system_prompt``'s two words about needs that reach for a want (orion/prime/wants.py): is an open one in this frame, as a concern or
    as an event, and has one brought a want (or did a silence bring one that is a concern now)."""
    listed = ((inputs.events or {}).get("wants") or []) if inputs.event_mode else []
    refs = [c.event_ref for c in state.concerns] + [str(w.get("event_ref")) for w in listed]
    return {"open_need": any(need_of(r) is not None for r in refs),
            "need_wants": (any(is_need_offer(w) and want_id_of(w.get("event_ref")) is not None for w in listed)
                           or any(want_id_of(c.event_ref) is not None and c.event_ref in state.needs.silence_offers for c in state.concerns))}


def _event_lines(inputs: FrameInputs) -> list[str]:
    if inputs.events is None:
        return [f"(unavailable: {inputs.events_error or 'not read'})"]
    wants = inputs.events.get("wants") or []
    if not wants:
        return ["(none: nothing the body economy funded is open now)"]
    lines = []
    for w in wants:
        sal = w.get("salience")
        unusual = f"how unusual {_num(sal):.2f}" if sal is not None else "how unusual unknown"
        lines.append(f"- event_id {w.get('event_ref')}: {w.get('label') or '(no words recorded)'} "
                     f"({w.get('family')}; {unusual}; market value {_num(w.get('net')):.2f}; "
                     f"funded {_age(inputs.now, w.get('decided_at'))})")
    funded = inputs.events.get("funded_open")
    if isinstance(funded, int) and funded > len(wants):
        lines.append(f"({funded - len(wants)} more funded events not shown)")
    return lines


TAKE_ON_MARK = "you can take this on"


def _offers_take_on(c: PrimeConcernV1, *, take_on: bool, no_take_on: frozenset[str]) -> bool:
    return take_on and c.graded != "settled" and c.concern_id not in no_take_on and can_take_on(c)


def _curiosity_lines(inputs: FrameInputs, state: Optional[PrimeStateV1] = None) -> list[str]:
    """Whether a question waits for curiosity's next run, from the cheap read only (#3366); the gap when it
    failed, so the frame and the move check agree. Curiosity's runs arrive through the now (patch 3).
    When a question would be refused (apply_answer's own rules), this says so BEFORE the thought spends its one
    move on it: live 12-09..12-23, 21 of 66 refused moves were questions with nowhere to go."""
    if inputs.pending_focus_error:
        line = f"(whether a focus is waiting for the next run is unknown: {inputs.pending_focus_error})"
        blocked: Optional[str] = "whether one is waiting could not be read"
    elif not inputs.pending_focus_read:
        line, blocked = "(unavailable: whether a focus is waiting was not read)", "whether one is waiting was not read"
    elif isinstance(inputs.pending_focus, dict):
        pending = inputs.pending_focus
        line = f"a focus is already waiting for the next run ({pending.get('origin')}): {pending.get('question')!r}"
        blocked = "that one takes the next run"
    else:
        line, blocked = "no focus is waiting for the next run", None
    view, nominations = inputs.run_now, state.open_nominations if state is not None else []
    # One that only waits for its own run is not in the way: the next question takes its place.
    other_open = any(view is None or n.focus_id not in view.waiting for n in nominations)
    now_lines = [] if view is None else run_now_lines(view, questions={n.focus_id: n.question for n in nominations}, other_open=other_open,
                                                      slot_free=blocked is None)
    if other_open:
        blocked = "a question of yours is still open"
    if blocked is None:
        return [line, *now_lines]
    can = f"You cannot send a question now: {blocked}. A curiosity_focus move would not be sent."
    if view is not None and not view.closed and not nominations:
        can = f"You cannot send a question {NORMAL_WAY}: {blocked}. One you ask for now would leave that one where it is."
    if state is not None and any(_offers_take_on(c, take_on=inputs.take_on, no_take_on=frozenset(inputs.no_take_on))
                                 for c in state.concerns):
        can += f' A concern marked "{TAKE_ON_MARK}" can be taken on instead (take_on).'
    return [line, can, *now_lines]


def _num_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


NOW_LINE_REFS = 3  # related refs shown per item (the item carries up to 8)


def held_now_refs(state: PrimeStateV1) -> list[str]:
    """What Prime holds, as refs for GET /temporal-self/now?held=... (#3783): each held concern's event_ref, its arc
    (``arc:<id>``) and its own id (``prime_concern:<id>``). Waiting concerns are not held. Exact ids only."""
    from orion.temporal_self.now import NOW_MAX_HELD_REFS

    refs: list[str] = []
    for c in state.concerns:
        for r in (c.event_ref, f"arc:{c.arc_id}" if c.arc_id else None, f"prime_concern:{c.concern_id}"):
            if r and r not in refs:
                refs.append(r)
    return refs[:NOW_MAX_HELD_REFS]


def about_now_refs(state: PrimeStateV1) -> list[str]:
    """What Prime's concerns are about, as refs for GET /temporal-self/now?about=... (The way round, part 6b): beliefs, wants and pursuits.
    Never a claim of the standing picture: Prime is not shown that picture on some of its thoughts, and must not learn of it here."""
    from orion.way_round.seats import CLAIM, about_ref

    refs = [about_ref(c.event_ref) for c in state.concerns]
    return [r for r in dict.fromkeys(refs) if r and not r.startswith(CLAIM)]


def _held_concern_ids(item: dict[str, Any], state: Optional[PrimeStateV1]) -> list[str]:
    """The held concerns an item's ``held_refs`` point at (by the same refs ``held_now_refs`` sent)."""
    refs = {str(r) for r in (item.get("held_refs") or []) if r}
    if not refs or state is None:
        return []
    return [c.concern_id for c in state.concerns
            if refs & {c.event_ref or "", f"arc:{c.arc_id}" if c.arc_id else "", f"prime_concern:{c.concern_id}"}]


def _now_lines(inputs: FrameInputs, state: Optional[PrimeStateV1] = None) -> list[str]:
    """One line per experience: its id to cite, organ, age, label, salience and surprise when known, refs, and the
    held concern it is about (#3783: such items come first)."""
    lines: list[str] = []
    for item in now_items(inputs):
        sal, nats = _num_or_none(item.get("salience")), _num_or_none(item.get("surprise_nats"))
        scores = [f"salience {sal:.2f}" if sal is not None else "salience unknown"]
        if nats is not None:
            scores.append(f"surprise {nats:.2f} nats")
        label = " ".join(str(item.get("label") or "").split()) or f"({item.get('source_kind') or 'no label'})"
        if item.get("source_kind") == "pursuit_moment":
            label = without_unclean_pursuit_words(label)
        refs = [str(r) for r in (item.get("related_refs") or []) if r][:NOW_LINE_REFS]
        about = _held_concern_ids(item, state)
        linked = [str(r) for r in (item.get("about_refs") or []) if r]
        lines.append(f"- [experience:{str(item['event_id']).strip()}] {item.get('organ') or '?'} "
                     f"{_age(inputs.now, item.get('occurred_at'))}: {label} ({'; '.join(scores)})"
                     + (f" refs {', '.join(refs)}" if refs else "")
                     + (f" -- ABOUT YOUR CONCERN {', '.join(about)}" if about else "")
                     + (f" -- it happened to something of yours: {', '.join(linked)}" if linked else ""))
    if not lines:
        return ["(nothing new from the other organs since your last thought)"]
    dropped_organ = int(_num((inputs.orion_now or {}).get("dropped_by_organ_cap")))
    dropped_total = int(_num((inputs.orion_now or {}).get("dropped_by_total_cap")))
    raw = (inputs.orion_now or {}).get("items")
    cut_here = max(0, len(raw) - NOW_MAX_ITEMS) if isinstance(raw, list) else 0  # now_items keeps NOW_MAX_ITEMS
    dropped = dropped_organ + dropped_total + cut_here
    if dropped > 0:
        # The cap the server cut this now to (TemporalNowV1.max_items, PR #5640). A server built before that field
        # is gone since 2026-12-22, so the default is only a fallback.
        served = int(_num((inputs.orion_now or {}).get("max_items")))
        effective_cap = NOW_MAX_ITEMS if cut_here else (served if served > 0 else NOW_DEFAULT_MAX_ITEMS)
        lines.append(f"({dropped} more were recorded and not shown: at most 2 per organ, {effective_cap} in all)")
    return lines


def _concern_line(c: PrimeConcernV1, now: datetime, *, take_on: bool = False,
                  no_take_on: frozenset[str] = frozenset(), evidence_clock: bool = False,
                  standing: Optional[str] = None, decide_line: Optional[str] = None) -> str:
    graded = {"settled": "; already settled", "lapsed": "; lapsed, no longer graded"}.get(c.graded or "", "")
    if _offers_take_on(c, take_on=take_on, no_take_on=no_take_on):
        graded += f"; {TAKE_ON_MARK}"
    ref = c.event_ref or ""
    about = (f"from turn {ref[len('turn:'):]}" if ref.startswith("turn:")
             else f"event {ref}" if ref else f"arc {c.arc_id or 'none'}")
    line = (f"- concern_id {c.concern_id}: {c.text} ({about}, held since "
            f"{_age(now, c.opened_at.isoformat())}, {'last touched' if evidence_clock else 'last kept'} "
            f"{_age(now, c.last_evidence_at.isoformat())}{graded})")
    if decide_line:
        line += f"\n  {decide_line}"
    if standing:
        # The concern contest (orion/prime/slots.py standing_lines): its score and whether it can lose its slot.
        line += f"\n  {standing}"
    # A promise concern's own sentence (orion/prime/handback.py promise_text): only here, never in the Prime block.
    return f"{line}\n  PROMISE: {c.promise_text}" if c.promise_text else line


def _regulation_lines(state: PrimeStateV1, inputs: FrameInputs) -> list[str]:
    if inputs.receptors_error:
        return [f"(unavailable: {inputs.receptors_error}; you cannot signal any organ now)"]
    lines = [f"- {fam}: {', '.join(dirs)}" for fam, dirs in sorted((inputs.receptors or {}).items()) if dirs]
    if not lines:
        lines = ["(no organ declares a receptor)"]
    lines.append("Your signals not yet graded:")
    if not state.open_regulations:
        lines.append("(none)")
    for fam, rest in sorted(state.regulation_rest_until.items()):
        if rest > inputs.now:
            lines.append(f"- {fam} rests from your signals until {rest.strftime('%H:%MZ')}")
    for r in state.open_regulations:
        arm = "held back as a control, not applied" if r.arm == "control" else "applied"
        effects = inputs.regulation_effects.get(r.signal_id)
        seen = ("(the market's record was not read)" if effects is None else describe_effects(r, effects))
        lines.append(f"- {r.direction} to {r.family} ({arm}), in force until {r.expires_at.strftime('%H:%MZ')}: {seen}")
    return lines


ORGAN_REPLIES_WINDOW_H = 48
# The replica writes its view on every 15 s save; older than this, it has probably stopped.
ORGAN_REPLIES_STALE_SEC = 900.0


def _organ_reply_lines(state: PrimeStateV1, inputs: FrameInputs) -> list[str]:
    """Challenges and refusals of Prime's acts in the last 48 h, with the organ's reason. Held-back ones are
    never in the view. A view that could not be read, or was never published, is a gap, not calm."""
    if inputs.organ_replies_error:
        return [f"(unavailable: {inputs.organ_replies_error})"]
    view = inputs.organ_replies
    if view is None:
        return [f"(unavailable: {REPLICA_ACTOR} has published no replies view)"]
    asked = {n.act_id: n.question for n in state.open_nominations}
    lines = []
    age = (inputs.now - view.as_of).total_seconds()
    if age > ORGAN_REPLIES_STALE_SEC:
        lines.append(f"(the organ's view was last written {_age(inputs.now, view.as_of.isoformat())}: "
                     f"{REPLICA_ACTOR} may not be running, so a recent reply may be missing)")
    for r in sorted(view.replies, key=lambda r: r.at, reverse=True):
        if (inputs.now - r.at).total_seconds() > ORGAN_REPLIES_WINDOW_H * 3600:
            continue
        what = "question" if r.target_kind == "focus" else "signal"
        about = asked.get(r.prime_act_id) or r.about
        did = ("refused it: the question was not shown to the run" if r.stance == "refuse" and r.target_kind == "focus"
               else "refused it: the charge no longer applies" if r.stance == "refuse"
               else "challenged it (it still went ahead)")
        lines.append(f"- {_age(inputs.now, r.at.isoformat())}, {REPLICA_ACTOR} {did}; your {what} "
                     f"{about[:160]!r} (act {r.prime_act_id}). Its reason: {r.reason}")
    if not any(line.startswith("- ") for line in lines):
        lines.append(f"(no challenge or refusal from an organ in the last {ORGAN_REPLIES_WINDOW_H} h)")
    return lines


TENDING_NONE_YET = "(none yet: no tendency rests on 10 weighted choices)"


def _tending_lines(inputs: FrameInputs) -> list[str]:
    if inputs.tending_error:
        return [f"(unavailable: {inputs.tending_error})"]
    return [f"- {line}" for line in inputs.tending or []] or [TENDING_NONE_YET]


def frame_sections(state: PrimeStateV1, inputs: FrameInputs) -> list[str]:
    """The frame's sections, each starting with its header line (orion/prime/reads.py names them)."""
    changes = [f"- {c.text}" for c in state.pending_changes]
    if inputs.woke_thread:
        changes.append(f"- explorer thread {inputs.woke_thread} became ready and started this thought "
                       "(see WHAT YOUR PROCESSES ARE DOING -> THREADS FORMING)")
    sections = [
        *([f"{SELF_FRAME_HEAD}:\n{inputs.self_words}"] if inputs.self_words else []),
        *([f"{POSITIONS_FRAME_HEAD}:\n{inputs.positions}"] if inputs.positions else
          [f"{POSITIONS_UNREAD_HEADER}:\n{POSITIONS_UNREAD}"] if inputs.positions_unread else []),
        *([f"{LOOKED_HEADER} (one still picture each: what it showed then, not what is there now):\n" + "\n".join(inputs.looked)] if inputs.looked else []),
        "WHAT CHANGED SINCE YOUR LAST THOUGHT:\n" + ("\n".join(changes) or "(nothing)"),
        *([STRETCH_HEADER + "\n" + "\n".join(stretch_lines(inputs.stretch, inputs.stretch_error))]
          if inputs.stretch_on else []),
        *(["WHAT IS PULLING AT YOU (your needs, strongest first):\n" + "\n".join(inputs.needs)]
          if inputs.needs is not None else []),
        "YOUR CONCERNS:\n" + ("\n".join(_concern_line(c, inputs.now, take_on=inputs.take_on,
                                                       no_take_on=frozenset(inputs.no_take_on),
                                                       evidence_clock=inputs.evidence_clock,
                                                       standing=(inputs.standings or {}).get(c.concern_id),
                                                       decide_line=(inputs.decide or {}).get(c.concern_id))
                                         for c in state.concerns) or "(none)"),
        *([decide.WAITING_HEAD + "\n".join(inputs.waiting)] if inputs.waiting is not None and inputs.decide is not None else
          ["WAITING FOR A SLOT (they take a slot when one frees, or when a concern of yours has been quiet for half "
           "its life and loses the contest; a promise takes one at once unless every slot holds a promise or "
           "something you took on):\n" + "\n".join(inputs.waiting)] if inputs.waiting is not None else []),
        "HOW YOUR CONCERNS HAVE ENDED:\n" + track_record(state),
        *([PROCESSES_HEADER + ":\n" + "\n".join(inputs.processes)] if inputs.processes is not None else []),
        (f"{PICTURE_HEADER}:\n{inputs.picture}" if inputs.picture else
         f"{LAST_READING_HEADER}:\n" + (state.last_reading or "(none yet)")),
        "WHAT HAPPENED TO YOUR EARLIER MOVES:\n" + ("\n".join(f"- {o}" for o in state.recent_outcomes) or "(none yet)"),
        *(["WHAT YOU TOOK ON (concerns you chose to carry out):\n" + "\n".join(inputs.intentions)]
          if inputs.intentions is not None else []),
        *([f"{PURSUITS_HEADER} (taken up on purpose in a turn; its turns do the work):\n" + "\n".join(inputs.pursuits)] if inputs.pursuits else []),
        *([f"{WANTS_MENU_HEADER} (said by you, still open, and offered by nothing):\n" + "\n".join(inputs.wants_menu)] if inputs.wants_menu else []),
        *([f"{worth.HEADER} (one concern you took up before):\n" + "\n".join(inputs.worth_doing)] if inputs.worth_doing else []),
        *(["TURNS THAT HANDED BACK TO YOU (finished chat, curiosity, consult and letter turns, newest first):\n"
           + "\n".join(inputs.turns)] if inputs.turns is not None else []),
        "QUESTIONS YOU ASKED THAT ARE STILL OPEN:\n" + ("\n".join(
            f"- {n.question!r} (asked {_age(inputs.now, n.opened_at.isoformat())}"
            f"{'; held back as a control, not sent' if n.arm == 'control' else ''})"
            for n in state.open_nominations) or "(none)"),
        ("EVENTS WORTH EFFORT (funded by Orion's body economy, highest value first):\n" + "\n".join(_event_lines(inputs))
         if inputs.event_mode else "ATTENTION (Temporal Self, today):\n" + "\n".join(_attention_lines(inputs))),
        "BODY:\n" + "\n".join(_body_lines(inputs)),
        "ENERGY MONEY:\n" + "\n".join(_energy_lines(inputs)),
        "CURIOSITY (whether a question waits for its next run):\n" + "\n".join(_curiosity_lines(inputs, state)),
    ]
    if inputs.attention_schema is not None:
        sections.append(ATTENTION_SCHEMA_HEADER + "\n" + inputs.attention_schema)
    if inputs.act_track_record:
        from orion.act_consequence import TRACK_HEADER
        sections.append(TRACK_HEADER + "\n" + inputs.act_track_record)
    if inputs.told_juniper is not None:
        sections.append(TOLD_JUNIPER_HEADER + ":\n" + "\n".join(inputs.told_juniper))
    if inputs.sitting_line:
        # An unread sitting is not an open one: it gets its own header (review finding).
        head = ("GAME SITTING (unknown):" if inputs.sitting_line.startswith(SITTING_UNREAD_PREFIX)
                else "A GAME SITTING IS OPEN (a person plays on your Retro service; the play is theirs):")
        sections.append(head + "\n" + inputs.sitting_line)
    if shows_now(inputs):
        sections.append("WHAT YOUR ORGANS LIVED SINCE YOUR LAST THOUGHT (other organs; what is about your concerns "
                        "first; cite the ones you use):\n"
                        + "\n".join(_now_lines(inputs, state)))
    if inputs.receptors is not None or inputs.receptors_error:
        sections.append("ORGANS YOU CAN SIGNAL (family: directions it handles):\n"
                        + "\n".join(_regulation_lines(state, inputs)))
    if inputs.tending is not None or inputs.tending_error:
        sections.append("WHAT YOU TEND TO CHOOSE (from your past choices; a record, not an instruction):\n"
                        + "\n".join(_tending_lines(inputs)))
    if shows_organ_replies(inputs):
        sections.append(f"ORGAN REPLIES (last {ORGAN_REPLIES_WINDOW_H} h, newest first):\n"
                        + "\n".join(_organ_reply_lines(state, inputs)))
    return sections


def build_frame(state: PrimeStateV1, inputs: FrameInputs) -> str:
    """The user prompt: a few thousand characters, every section marked with its freshness."""
    return f"Now: {inputs.now.isoformat()}\n\n" + "\n\n".join(frame_sections(state, inputs))


def _readable_concerns(raw: Any) -> tuple[dict[str, list[Any]], list[str]]:
    """(the concern edits that could be read, what could not be). One odd entry does not lose the thought or its other answers."""
    if raw is None:
        return {}, []
    if not isinstance(raw, dict):
        return {}, [f"the concerns could not be read: {str(raw)[:60]!r}"]
    out: dict[str, list[Any]] = {}
    problems = []
    for key, model in (("add", ConcernAddV1), ("keep", None), ("drop", ConcernDropV1)):
        given = raw.get(key)
        for x in [] if given is None else given if isinstance(given, list) else [given]:
            if model is ConcernDropV1 and isinstance(x, str):
                x = {"concern_id": x}
            if model is ConcernDropV1 and isinstance(x, dict) and not isinstance(x.get("why", ""), str):
                x = {**x, "why": ""}   # which concern it is about can be read, and that it has no why is said
            if model is None and isinstance(x, dict):
                x = x.get("concern_id")
            try:
                entry = TypeAdapter(model or str).validate_python(x)
            except ValidationError:
                problems.append(f"one entry of concerns.{key} could not be read: {str(x)[:60]!r}")
            else:
                out.setdefault(key, []).append(entry)
    return out, problems


_ANSWER_KEYS = frozenset({"reading", "concerns", "move", "pick", "refs", "threads", "to_juniper", "take_on"})
SUBJECT_CAP = 300


def _all_storable(value: Any) -> Any:
    """The whole answer in text that can be saved. Half an emoji anywhere in it would fail every later save of Prime's state."""
    if isinstance(value, str):
        return storable(value)
    if isinstance(value, list):
        return [_all_storable(v) for v in value]
    return {_all_storable(k): _all_storable(v) for k, v in value.items()} if isinstance(value, dict) else value


def _readable_words(raw: Any) -> tuple[Optional[dict[str, Any]], list[str]]:
    """(the words for Juniper or None, what could not be read). Odd words never lose the thought, and are never lost in silence."""
    if isinstance(raw, str):
        raw = {"text": raw} if raw.strip() and raw.strip().lower() not in ("none", "null") else None
    if raw is None:
        return None, []
    text = raw.get("text") if isinstance(raw, dict) else None
    if not isinstance(raw, dict) or not (text is None or isinstance(text, str)):
        return None, [f"what you wrote to Juniper could not be read, so it was not sent: {str(raw)[:120]!r}"]
    subject = raw.get("subject") if isinstance(raw.get("subject"), str) else ""
    return {"subject": subject.strip()[:SUBJECT_CAP] or None, "text": text or ""}, []


def _unwrapped(parsed: dict[str, Any]) -> dict[str, Any]:
    """The model sometimes puts its whole answer under one key of its own. Only when nothing at the top is ours, and exactly one thing in it is."""
    if _ANSWER_KEYS & set(parsed):
        return parsed
    inside = [v for v in parsed.values() if isinstance(v, dict) and {"reading", "concerns"} & set(v)]
    return inside[0] if len(inside) == 1 else parsed


def _readable_move(raw: Any, offered: Sequence[str] = ()) -> tuple[Any, Optional[str]]:
    """(the move or None, why it could not be read). One odd move does not lose the reading, the concerns and the other answers."""
    if raw is None or (raw.get("kind") if isinstance(raw, dict) else raw) in ("none", "null"):
        return None, None
    if not isinstance(raw, dict) or raw.get("kind") not in (*MOVE_KINDS, *offered):
        kind = raw.get("kind") if isinstance(raw, dict) else raw
        return None, f"{str(kind)[:60]!r} is not a move you have"
    try:
        return TypeAdapter(Move).validate_python(raw).model_dump(), None
    except ValidationError as exc:
        bad = ", ".join(sorted({str(e["loc"][-1]) for e in exc.errors()}))
        return None, f"the {raw['kind']} move could not be read ({bad[:100]})"


def _concern_of(raw: Any) -> Optional[str]:
    cid = raw.get("concern_id") if isinstance(raw, dict) else raw
    return cid.strip()[:64] or None if isinstance(cid, str) else None


def _readable_take_ons(raw: Any) -> tuple[list[dict[str, Any]], list[str], dict[str, str]]:
    """(the take-ons beside the move, what could not be read, the same by concern). One concern is taken on once."""
    if raw is None or raw in ("none", "null", ""):
        return [], [], {}
    out: dict[str, dict[str, Any]] = {}
    problems, by_concern = [], {}
    for x in raw if isinstance(raw, list) else [raw]:
        try:
            m = TakeOnMoveV1.model_validate({**x, "kind": "take_on"} if isinstance(x, dict) else x)
        except ValidationError as exc:
            bad = ", ".join(sorted({str((e["loc"] or ("it",))[-1]) for e in exc.errors()}))
            problems.append(f"one entry of take_on could not be read ({bad[:60]}): {str(x)[:60]!r}")
            if _concern_of(x):
                by_concern[_concern_of(x)] = f"the take-on could not be read ({bad[:60]})"
        else:
            out.setdefault(m.concern_id, m.model_dump())
    return list(out.values()), problems, by_concern


def parse_answer(parsed: Optional[dict[str, Any]], offered: Sequence[str] = ()) -> tuple[Optional[PrimeAnswerV1], Optional[str]]:
    """``offered``: the moves of ``WORK_MOVES`` this thought had."""
    if not isinstance(parsed, dict):
        return None, "no_json_object"
    parsed = _unwrapped(_all_storable(parsed))
    move, unread = _readable_move(parsed.get("move"), offered)
    concerns, problems = _readable_concerns(parsed.get("concerns"))
    words, words_problems = _readable_words(parsed.get("to_juniper"))
    problems += words_problems
    take_ons, take_on_problems, unread_for = _readable_take_ons(parsed.get("take_on"))
    if unread and isinstance(parsed.get("move"), dict) and _concern_of(parsed["move"]):
        unread_for[_concern_of(parsed["move"])] = unread
    problems += take_on_problems
    reading = parsed.get("reading") if isinstance(parsed.get("reading"), str) else ""
    if (unread or problems) and not (reading.strip() or concerns or move or words or take_ons or parsed.get("threads")):
        return None, f"invalid_answer: {'; '.join([*([unread] if unread else []), *problems])[:200]}, and it says nothing else"
    parsed = {**parsed, "reading": reading[:4000], "concerns": concerns, "move": move, "move_unread": unread, "unread": problems, "to_juniper": words,
              "take_on": take_ons, "unread_for": unread_for}
    try:
        return PrimeAnswerV1.model_validate(parsed), None
    except ValidationError as exc:
        return None, f"invalid_answer: {str(exc)[:200]}"


@dataclass
class Applied:
    state: PrimeStateV1
    added: list[str]
    dropped: list[str]
    kept: list[str]
    warnings: list[str]
    move: Optional[Union[CuriosityFocusMoveV1, RegulateMoveV1, TakeOnMoveV1, CommissionLookMoveV1, SteerMoveV1, InvestigateMoveV1, RequestReviewMoveV1,
                         LookMoveV1, StopPursuitMoveV1, TakeUpWantMoveV1]]
    move_refusal: Optional[str]
    # The refusal is about how the move was written (a bad id, an unreadable move), not about what it asks. Not a gate: no record.
    move_malformed: bool = field(default=False, kw_only=True)
    # An investigation or a review that was sent, and no answer said that it started. The note says so, and the day record then waits for the act.
    move_unconfirmed: bool = field(default=False, kw_only=True)
    # The move's references, checked for shape; the runtime still resolves each before sending.
    refs: list[RefV1] = field(default_factory=list)
    # Event ids of experiences this thought cited that the frame showed (at most NOW_MAX_CITES, in cite order).
    experience_cites: list[str] = field(default_factory=list)
    # Experience ids the answer cited that this frame did not show (dropped, never recorded). Named early in the
    # act note: 2026-11-20 one cite was dropped and the 500-char note cut the warning before its id (#3425).
    experience_unshown: list[str] = field(default_factory=list)
    # True when the now was not read this thought (every cite is unchecked rather than unshown).
    experience_unread: bool = False
    # Taken on beside the move, and (concern_id, why not) for one that could not go. The runtime fills both.
    also_taken: list[TakeOnMoveV1] = field(default_factory=list)
    also_refused: list[tuple[str, str]] = field(default_factory=list)
    # The concern the one move is about, also when the move was refused (a question can name it through its refs).
    about: Optional[str] = field(default=None, kw_only=True)
    # The want the move took up from WANTS YOU COULD TAKE UP. The move is a take-on of its concern by then (app/prime_wants_side.py).
    took_up: Optional[str] = field(default=None, kw_only=True)


EXPERIENCE_KIND = "experience"


def parse_refs(raw: Any) -> tuple[list[RefV1], list[str], list[str]]:
    """(openable refs, experience cites, plain-words problems). ``experience`` refs (``{"kind": "experience",
    "id": <event_id>}``) are split off first: they name a row of Orion's now and are recorded with
    POST /temporal-self/now/use, never opened by a curiosity run. Everything else goes to orion/refs.py's
    parse_refs (kinds arc and act, the move's refs)."""
    if raw in (None, []):
        return [], [], []
    if not isinstance(raw, list):
        return [], [], ["refs must be a list of {kind, id}"]
    rest, cites, exp_problems = _split_experience(raw)
    refs, more = parse_openable_refs(rest)
    return refs, cites, exp_problems + more


def _split_experience(raw: list[Any]) -> tuple[list[Any], list[str], list[str]]:
    """(non-experience items, experience cites, experience-ref problems)."""
    rest: list[Any] = []
    cites: list[str] = []
    problems: list[str] = []
    for item in raw:
        if isinstance(item, Mapping) and item.get("kind") == EXPERIENCE_KIND:
            eid = item.get("id")
            eid = eid.strip() if isinstance(eid, str) else ""
            if eid.startswith(f"{EXPERIENCE_KIND}:"):
                eid = eid[len(EXPERIENCE_KIND) + 1:].strip()
            if not eid or len(eid) > 400 or set(item) - {"kind", "id"}:
                problems.append(f"experience ref {json.dumps(item, default=str)[:120]} is not usable "
                                "(write {\"kind\": \"experience\", \"id\": \"<id>\"})")
            elif eid not in cites:
                cites.append(eid)
        else:
            rest.append(item)
    return rest, cites, problems


_TURN_REF_ALIASES = ("harness_turn_trace:",)


def _concern_names(concerns: Sequence[PrimeConcernV1]) -> tuple[dict[str, str], dict[str, str]]:
    """Every exact way a ref can name a held concern -> its concern_id. First the full names: its event_ref, its own id
    (bare or ``prime_concern:<id>``). Then the short ones: its event_ref without the prefix (``<uuid>`` for
    ``turn:<uuid>``), and a turn's trace row (``harness_turn_trace:<uuid>``). A short one two concerns share names neither."""
    names: dict[str, str] = {}
    short: dict[str, set[str]] = {}
    for c in concerns:
        names[c.concern_id] = names[f"prime_concern:{c.concern_id}"] = c.concern_id
        prefix, sep, tail = (c.event_ref or "").partition(":")
        if c.event_ref:
            names[c.event_ref] = c.concern_id
        if sep and tail:
            for key in (tail, *(alias + tail for alias in _TURN_REF_ALIASES if prefix == "turn")):
                short.setdefault(key, set()).add(c.concern_id)
    return names, {key: next(iter(ids)) for key, ids in short.items() if len(ids) == 1}


def _split_concern_refs(raw: list[Any], concerns: Sequence[PrimeConcernV1]) -> tuple[list[Any], list[str]]:
    """(other items, concern_ids): a ref that names a held concern (``_concern_names``: a letter thread
    ``orion_day_letter:<date>#thread<i>``, a ``turn:`` ref with or without its prefix, a funded event) is not something
    a curiosity run can open. Split off whatever kind it was written as (11-16 Prime wrote one as an act, #3609). A
    short name never takes a ref that has an arc's or an act's own shape: that one may open."""
    names, short = _concern_names(concerns)
    rest: list[Any] = []
    named: list[str] = []
    for item in raw:
        rid = item.get("id") if isinstance(item, Mapping) else None
        rid = rid.strip() if isinstance(rid, str) else ""
        cid = names.get(rid)
        if cid is None and not parse_openable_refs([item])[0]:
            cid = short.get(rid.split("#", 1)[0] if rid.startswith(_TURN_REF_ALIASES) else rid)
        if cid is None:
            rest.append(item)
        elif cid not in named:
            named.append(cid)
    return rest, named


def _usable_refs(raw: Any, concerns: Sequence[PrimeConcernV1]) -> tuple[list[RefV1], list[str], list[str], list[str]]:
    """(refs a run can be sent, experience cites, concern_ids named, what was dropped and why). Never a refusal: one bad
    entry costs only itself. Experience cites are read first: a cite of the event a held concern is about is a cite."""
    if raw is None:
        return [], [], [], []
    if isinstance(raw, Mapping):
        raw = [raw]
    if not isinstance(raw, list):
        return [], [], [], [f"refs is not a list of {{kind, id}}: {str(raw)[:60]!r}"]
    rest, cites, problems = _split_experience(raw)
    rest, named = _split_concern_refs(rest, concerns)
    refs: list[RefV1] = []
    for item in rest:
        got, bad = parse_openable_refs([item])
        problems += bad
        for ref in got:
            if ref in refs:
                continue
            if len(refs) >= MAX_REFS:
                problems.append(f"at most {MAX_REFS} refs; {ref.kind} {ref.id} left out")
            else:
                refs.append(ref)
    return refs, cites, named, problems


_OPENERS, _CLOSERS = "([{<\"'`", ")]}>\"'`"
_BRACKETS = dict(zip(")]}>", "([{<"))
_GONE = "\x00"   # stands where an id was, until the text around it is closed up
_GONE_LIST = re.compile(_GONE + r"[\s,;]*(?:(?:and|or)\s+)?" + _GONE)
_GONE_PAIR = re.compile(r"[(\[{<\"'`][\s,;:]*" + _GONE + r"[\s,;:]*[)\]}>\"'`]")
_GONE_BEFORE_CLOSE = re.compile(r"\s*" + _GONE + r"(?=[,.;:?!)\]}>\"'`])")
_GONE_AFTER_OPEN = re.compile(r"(?<=[(\[{])" + _GONE + r"\s*")
_WORD = re.compile(r"[^\W\d_]{2,}")


def _without_core(word: str) -> str:
    """One word that holds an unwanted id: only the brackets, quotes and end marks around it stay. What is glued to the
    id (``turn:``, a URL, ``#promises_made[0]``) means nothing without it."""
    start, end = 0, len(word)
    while start < end and word[start] in _OPENERS:
        start += 1
    while end > start and (word[end - 1] in ",.;:?!" or (
            word[end - 1] in _CLOSERS and _BRACKETS.get(word[end - 1], _GONE) not in word[start:end])):
        end -= 1
    return word[:start] + _GONE + word[end:]


def without_ids(text: str, tokens: Sequence[str]) -> str:
    """``text`` with every word that holds an id-looking token of ``tokens`` (lower case) taken out, along with a pair of
    brackets or quotes that leaves empty, and the spaces around it. Text that holds none comes back unchanged. Works word
    by word, so it takes linear time and leaves no part of an id behind."""
    gone = set(tokens)
    words = re.split(r"(\s+)", text)
    hit = [i for i, w in enumerate(words) if any(m.group(1).lower() in gone for m in ID_TOKEN_RE.finditer(w))]
    if not hit:
        return text
    for i in hit:
        words[i] = _without_core(words[i])
    said = "".join(words)
    before = None
    while before != said:
        before = said
        said = _GONE_PAIR.sub(_GONE, _GONE_LIST.sub(_GONE, said))
    said = _GONE_AFTER_OPEN.sub("", _GONE_BEFORE_CLOSE.sub("", said))
    return re.sub(r"\s*" + _GONE + r"\s*", " ", said).strip()


NO_WORDS_LEFT = "the question has no words left once the ids a curiosity run cannot open are taken out"


def _strip_move_ids(move: CuriosityFocusMoveV1, tokens: Sequence[str]) -> tuple[CuriosityFocusMoveV1, Optional[str]]:
    """(the move with ``tokens`` out of its question and why, a refusal when no question is left)."""
    question, why = without_ids(move.question, tokens), without_ids(move.why, tokens)
    # One word is what is left of "arc <id>?": a label, not a question. An untouched question is never judged.
    if not question.strip() or (question != move.question and len(_WORD.findall(question)) < 2):
        return move, NO_WORDS_LEFT
    if not why.strip() or (why != move.why and not _WORD.search(why)):
        why = question  # the reason was only an id; the question itself is the honest rest of it
    return move.model_copy(update={"question": question, "why": why}), None


def mend_ids(move: CuriosityFocusMoveV1, refs: list[RefV1], *, not_openable: frozenset[str] = frozenset()
             ) -> tuple[CuriosityFocusMoveV1, list[RefV1], list[str], Optional[str]]:
    """(move, refs, warnings, refusal). An id in the text that is not in ``refs`` becomes a ref when it has an arc's or
    an act's shape (the runtime still opens it before sending); any other id is taken out of the text.
    ``not_openable``: ids of that shape known to be something else (Prime's own concerns)."""
    refs, strays, warnings = list(refs), [], []
    for token in id_tokens_not_in(f"{move.question}\n{move.why}", refs):
        ref = None if token in not_openable or len(refs) >= MAX_REFS else next(
            (got[0] for kind in ("arc", "act") if (got := parse_openable_refs([{"kind": kind, "id": token}])[0])), None)
        if ref is None:
            strays.append(token)
        else:
            refs.append(ref)
            warnings.append(f"{ref.kind} {ref.id} was only in the text; put in refs")
    if not strays:
        return move, refs, warnings, NO_WORDS_LEFT if not move.question.strip() else None
    move, refusal = _strip_move_ids(move, strays)
    if refusal is None:
        warnings.append(f"took {', '.join(strays[:3])} out of the text: a curiosity run cannot open an id it reads there")
    return move, refs, warnings, refusal


def drop_unopened(move: CuriosityFocusMoveV1, refs: list[RefV1], unopened: Sequence[RefV1]
                  ) -> tuple[CuriosityFocusMoveV1, list[RefV1], Optional[str]]:
    """(move, refs, refusal) once the runtime tried to open every ref: the ones that did not open leave refs and text."""
    gone = {r.id.lower() for r in unopened}
    move, refusal = _strip_move_ids(move, sorted(gone))
    return move, [r for r in refs if r.id.lower() not in gone], refusal


def shown_cites(cites: Sequence[str], shown: Optional[Sequence[str]]) -> tuple[list[str], list[str]]:
    """(cites to record, warnings): only ids the frame showed, in cite order, at most NOW_MAX_CITES."""
    if not cites:
        return [], []
    if shown is None:
        return [], [f"{len(cites)} experience cite(s) ignored: the now was not read this thought"]
    allowed = set(shown)
    kept = [c for c in cites if c in allowed]
    unknown = [c for c in cites if c not in allowed]
    warnings = []
    if unknown:
        warnings.append(f"experience cite(s) not shown in this frame, not recorded: {', '.join(u[:80] for u in unknown[:3])}")
    if len(kept) > NOW_MAX_CITES:
        warnings.append(f"cited {len(kept)} experiences; only the first {NOW_MAX_CITES} are recorded")
    return kept[:NOW_MAX_CITES], warnings


def regulate_refusal(move: RegulateMoveV1, state: PrimeStateV1,
                     receptors: Optional[Mapping[str, Sequence[str]]], now: datetime) -> Optional[str]:
    """Why a regulate move cannot go, or None. Never silently dropped: the reason is shown to Prime."""
    if receptors is None:
        return "regulation is off or the organs' receptors could not be read; no signal was sent"
    if move.direction not in pc.DIRECTIONS:
        return f"direction {move.direction[:40]!r} is not a signal any organ handles (slow or quicken)"
    if move.family not in receptors or not receptors.get(move.family):
        return (f"{move.family[:120]} declares no receptors, so nothing would handle the signal; "
                f"organs that do: {', '.join(sorted(f for f, d in receptors.items() if d)) or 'none'}")
    if move.direction not in receptors[move.family]:
        return f"{move.family} handles {', '.join(receptors[move.family])}, not {move.direction}"
    open_one = next((r for r in state.open_regulations if r.family == move.family), None)
    if open_one is not None:
        return (f"my {open_one.direction} signal to {move.family} is not graded yet (in force until "
                f"{open_one.expires_at.strftime('%H:%MZ')}, graded after); one signal per organ at a time")
    rest = state.regulation_rest_until.get(move.family)
    if rest is not None and now < rest:
        return (f"{move.family} rests from my signals until {rest.strftime('%H:%MZ')} (as long as my last "
                "signal to it lasted): my charge may hold an organ at most half the time")
    return None


def _want_salience(listed: Mapping[str, Any]) -> Optional[float]:
    """A listed event want's own-source salience (0..1), or None (unscored, never 0)."""
    value = listed.get("salience")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value) if 0.0 <= value <= 1.0 else None


def _clip_why(why: str) -> str:
    return why if len(why) <= 120 else why[:119].rstrip() + "…"  # the mark: the daily letter shows this reason


def apply_answer(
    state: PrimeStateV1, answer: PrimeAnswerV1, *, now: datetime, arc_ids: list[str], focus_pending: Optional[bool],
    receptors: Optional[Mapping[str, Sequence[str]]] = None, event_ids: Optional[list[str]] = None,
    event_wants: Optional[Mapping[str, Mapping[str, Any]]] = None,
    take_on_check: Optional[Callable[[TakeOnMoveV1, PrimeStateV1], Optional[str]]] = None,
    focus_unread: Optional[str] = None,
    shown_experience: Optional[Sequence[str]] = None,
    evidence_clock: bool = False,
    contest: bool = False,
    agenda_move_check: Optional[Callable[[Union[CommissionLookMoveV1, SteerMoveV1, InvestigateMoveV1, RequestReviewMoveV1]], Optional[str]]] = None,
    run_now_closed: Optional[str] = "it is not offered",
    waits_for_now: frozenset[str] = frozenset(),
) -> Applied:
    """Concern edits, then the move check. Never trusts an id the frame did not show.
    ``receptors``: family -> directions it receives; None = regulation off (a regulate move is refused).
    ``event_ids``: event mode is on; a new concern must name one of these funded events (else not added).
    ``event_wants``: event_ref -> its listed want (``orion.prime.choice.listed_wants``); a new concern records
    the want's family and ``care_promoted`` (personality rev 4 choice point).

    ``take_on_check(move, state after the concern edits)``: why a take-on cannot go, or None; None as the
    argument = taking on is off (a take_on move is refused, and shown).

    ``agenda_move_check(move)``: the same for commission_look, steer, investigate and request_review (orion/prime/answers.py). None: the agenda could not be read.

    ``focus_pending``: None = unknown, and an ask move is refused (never fail open). ``focus_unread``: the
    refusal sentence for that case when the runtime knows why (a timed-out read says "timed out", #3366).

    ``run_now_closed``: why a question with ``now`` cannot have a run of its own, None when it can. Such a question needs no free slot.
    ``waits_for_now``: focus ids of open questions no run has yet. A question sent the normal way takes their place.

    ``shown_experience``: the event ids this frame showed under WHAT YOUR ORGANS LIVED (None: the now was not
    read). Experience cites (the answer's top-level refs, and any inside a move's refs) are kept only when shown,
    at most NOW_MAX_CITES; the rest are warnings. A bad cite never refuses the move or fails the thought.

    ``evidence_clock`` (PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED, #3574): a keep is recorded (``Applied.kept``) but no
    longer renews ``last_evidence_at``. Only real evidence does, and the runtime applies it after the move is
    actually sent (orion/prime/state.py ``touch_concern``): a refused move renews nothing. Off: a keep renews.

    ``contest`` (PRIME_CONCERN_CONTEST_ENABLED, design 2026-11-17 patch 2): a concern Prime adds while every slot
    is full waits for a slot (``state.waiting``) instead of being refused; the contest decides on the tick. An event
    concern records its want's own ``salience`` as ``evidence_salience`` (its contest score)."""
    warnings: list[str] = list(answer.unread)
    concerns = list(state.concerns)
    by_id = {c.concern_id for c in concerns}
    dropped: list[str] = []
    for drop in answer.concerns.drop:
        gone = next((c for c in concerns if c.concern_id == drop.concern_id), None)
        if gone is None:
            # Unknown, or listed twice in one answer (the first drop already removed it).
            if drop.concern_id not in by_id:
                warnings.append(f"drop of unknown concern {drop.concern_id!r} ignored")
            continue
        state = close_concern(state, gone, end="dropped", now=now,
                              note=let_go_note(drop.why))
        concerns = [c for c in concerns if c.concern_id != drop.concern_id]
        dropped.append(f"{drop.concern_id} ({_clip_why(drop.why) or 'no reason given'})")
    kept_ids = set(answer.concerns.keep) & {c.concern_id for c in concerns}
    for cid in set(answer.concerns.keep) - {c.concern_id for c in concerns}:
        warnings.append(f"keep of unknown concern {cid!r} ignored")
    if not evidence_clock:
        concerns = [c.model_copy(update={"last_evidence_at": now}) if c.concern_id in kept_ids else c
                    for c in concerns]
    added: list[str] = []
    waiting = list(state.waiting)
    for add in answer.concerns.add:
        full = len(concerns) >= MAX_CONCERNS
        if full and not contest:
            warnings.append(f"concern not added, already holding {MAX_CONCERNS}: {add.text[:80]!r}")
            continue
        if event_ids is not None:
            if add.event_id not in event_ids:
                warnings.append(f"concern not added, it names no funded event shown in the frame "
                                f"(event_id {add.event_id!r}): {add.text[:80]!r}")
                continue
            if any(c.event_ref == add.event_id for c in [*concerns, *waiting]):
                warnings.append(f"concern not added, a concern already holds event {add.event_id!r}: {add.text[:80]!r}")
                continue
            listed = (event_wants or {}).get(add.event_id) or {}
            family = str(listed.get("family") or "").strip()[:200] or None
            promoted = listed.get("care_promoted") if isinstance(listed.get("care_promoted"), bool) else None
            concern = PrimeConcernV1(concern_id=new_id(), text=add.text, event_ref=add.event_id, opened_at=now,
                                     last_evidence_at=now, event_family=family, event_care_promoted=promoted,
                                     evidence_salience=_want_salience(listed))
        else:
            arc_id = add.arc_id if add.arc_id in arc_ids else None
            if add.arc_id and arc_id is None:
                warnings.append(f"arc_id {add.arc_id!r} was not in the frame; concern kept without an arc")
            concern = PrimeConcernV1(concern_id=new_id(), text=add.text, arc_id=arc_id, opened_at=now,
                                     last_evidence_at=now)
        if full:
            # The concern contest (PRIME_CONCERN_CONTEST_ENABLED): a concern Prime names with every slot full waits
            # for a slot (orion/prime/slots.py) and competes for one on the next tick. Q4: Prime named it.
            waiting.append(concern)
            warnings.append(f"concern {concern.concern_id} waits for a slot, already holding {MAX_CONCERNS}: "
                            f"{add.text[:80]!r}")
            continue
        concerns.append(concern)
        added.append(concern.concern_id)

    top_refs, cited, ref_problems = parse_refs(answer.refs)
    if ref_problems:
        warnings.append("refs: " + "; ".join(ref_problems)[:300])
    if top_refs:
        warnings.append(f"top-level refs only record experiences; {len(top_refs)} arc/act ref(s) ignored "
                        "(a move's refs carry those)")
    move, refusal, refs = answer.move, answer.move_unread, []
    malformed = refusal is not None
    if isinstance(move, (InvestigateMoveV1, RequestReviewMoveV1)):
        refusal = "your agenda could not be read, so no thread can be worked on" if agenda_move_check is None else agenda_move_check(move)
    elif isinstance(move, (CommissionLookMoveV1, SteerMoveV1)):
        refusal = "your agenda could not be read, so no explorer can be asked" if agenda_move_check is None else agenda_move_check(move)
    elif isinstance(move, TakeOnMoveV1):
        edited = state.model_copy(update={"concerns": concerns})
        malformed = move.concern_id not in {c.concern_id for c in concerns}
        refusal = ("taking a concern on is switched off" if take_on_check is None
                   else take_on_check(move, edited))
        if refusal is None:
            move = move.model_copy(update={"why": move.why[:600]})
    elif isinstance(move, (LookMoveV1, StopPursuitMoveV1)):
        pass  # checked where it is sent (services/orion-mind/app/prime_look_side.py, prime_pursuit_side.py)
    elif isinstance(move, RegulateMoveV1):
        refusal = regulate_refusal(move, state, receptors, now)
        if refusal is None:
            move = move.model_copy(update={"hours": clamp_hours(move.hours), "why": move.why[:600]})
    elif move is not None:
        # Paperwork never loses the move: every reference problem below is a warning.
        refs, move_cites, concern_refs, ref_problems = _usable_refs(move.refs, concerns)
        if ref_problems:
            warnings.append("move refs dropped: " + "; ".join(ref_problems)[:300])
        cited.extend(c for c in move_cites if c not in cited)
        if concern_refs:
            # A held concern's event (a letter thread, a turn, a funded event) has no openable ref: the move's
            # concern_id is how a move points at it (#3609). Unambiguous -> the move takes that concern_id.
            agrees = move.concern_id in (None, concern_refs[0]) or (
                move.concern_id == NEW_CONCERN and concern_refs[0] in added)
            if len(concern_refs) > 1 or not agrees:
                warnings.append(f"move refs name concern {', '.join(sorted(concern_refs))}; kept the move's own "
                                f"concern_id {move.concern_id!r}")
                concern_refs = []
            else:
                move = move.model_copy(update={"concern_id": concern_refs[0]})
        own_ids = frozenset(c.concern_id for c in (*concerns, *waiting, *state.concerns, *state.concern_record))
        cited_ids = frozenset(t for c in move_cites for t in id_tokens_not_in(c, []))
        move, refs, mended, refusal = mend_ids(move, refs, not_openable=own_ids | cited_ids)
        warnings.extend(mended)
        if refusal is not None:
            malformed = True
        elif any(move.wants_now or n.focus_id not in waits_for_now for n in state.open_nominations):
            refusal = "one of my questions to curiosity is still open"
        elif move.wants_now:
            if run_now_closed:
                refusal = f"a curiosity run now is not open: {run_now_closed}" + (
                    f". The question can still be queued {NORMAL_WAY}" if focus_pending is False else "")
        elif focus_pending is None:
            refusal = focus_unread or "could not read whether curiosity already has a focus waiting"
        elif focus_pending:
            refusal = "curiosity already has a focus waiting for its next run"
        if refusal is None and move.concern_id == NEW_CONCERN:
            move = move.model_copy(update={"concern_id": added[0] if added else None})
            if not added:
                warnings.append('move cites "new" but no concern was added; kept without it')
        if refusal is None and move.concern_id and move.concern_id not in {c.concern_id for c in concerns}:
            warnings.append(f"move cites unknown concern {move.concern_id!r}; kept without it")
            move = move.model_copy(update={"concern_id": None})
        if refusal is None and concern_refs:
            warnings.append(f"move refs named the event of concern {concern_refs[0]}; used it as the move's "
                            "concern_id (a concern's event has no openable ref)")
    new_state = state.model_copy(update={
        "concerns": concerns,
        "last_reading": answer.reading[:READING_CAP],
        "pending_changes": [],
        "pending_dropped": 0,
        "last_thought_at": now,
        "thoughts_total": state.thoughts_total + 1,
    })
    for concern in waiting[len(state.waiting):]:
        new_state = queue(new_state, concern, now=now)
    experience_cites, cite_warnings = shown_cites(cited, shown_experience)
    warnings.extend(cite_warnings)
    allowed = set(shown_experience or ())
    unshown = [c for c in cited if c not in allowed]
    return Applied(new_state, added, dropped, sorted(kept_ids), warnings, None if refusal else move, refusal,
                   [] if refusal else refs, experience_cites, unshown, shown_experience is None and bool(cited),
                   move_malformed=malformed and refusal is not None, about=getattr(move, "concern_id", None))


WOKE_NOTE_CAP = 160
NOTE_CHARS = 500                                     # what orion/grammar/acts.py keeps of an act's note
WOKE_CHARS = len("woke: ") + WOKE_NOTE_CAP + 3       # what stands before this note in it


def woke_note(changes: list[str]) -> str:
    """Why the thought woke, first on the act's close note so the 500-char note cap never cuts it.
    Lets the wake mix be measured from the ledger instead of inferred (2026-11-04)."""
    text = "; ".join(" ".join(c.split()) for c in changes) or "nothing pending"
    return "woke: " + (text if len(text) <= WOKE_NOTE_CAP else text[:WOKE_NOTE_CAP - 3] + "...")


def _take_on_note(m: TakeOnMoveV1, words: int, *, when: bool = True) -> str:
    later = f" not before {m.not_before}" if m.not_before and when else ""
    return f"move take_on {m.concern_id}{later}: {m.why[:words]!r}"


def summary_note(applied: Applied, *, now_use: Optional[str] = None, slots: Optional[tuple[int, int]] = None,
                 now_refs: Optional[tuple[int, Optional[int]]] = None, wins: Collection[str] = ()) -> str:
    """The thought act's close note: what the thought changed (concerns are never edited silently). ``wins``: concerns that won attention."""
    # Most important first: the act note is cut at 500 chars (orion/grammar/acts.py) after a ~170-char
    # "woke:" prefix, so the move goes before the unbounded drop reasons and warnings.
    parts = [f"concerns +{len(applied.added)} -{len(applied.dropped)} kept {len(applied.kept)}"]
    if slots is not None:  # (held, waiting) as this thought found them; scripts/prime_slot_census.py reads it
        parts.append(f"held={slots[0]} waiting={slots[1]}")
    if now_refs is not None and now_refs[0]:  # refs of held concerns sent with the now read / how many the now used
        parts.append(f"now_refs={now_refs[0]}/{'none' if now_refs[1] is None else now_refs[1]}")
    if applied.experience_unshown:
        # Next, before the move (a refusal or refs list has no cap), so the 500-char cut keeps the id (#3425).
        label = "cite(s) unchecked, the now was not read" if applied.experience_unread else "cite(s) not shown"
        parts.append(f"{len(applied.experience_unshown)} {label}: "
                     + ", ".join(u[:60] for u in applied.experience_unshown[:2]))
    # Before the move, whose words have no small cap: each is an act a reader of this note looks for (orion/attention/win_report.py).
    # With many, every one fits before the cut, and what won attention has its words first: that reader needs them.
    taken = [*applied.also_taken, *([applied.move] if isinstance(applied.move, TakeOnMoveV1) else [])]
    if applied.took_up:       # short, and the live reading of the list of wants finds a take-up by it: the cut must not reach it
        parts.append(took_up_summary(applied.took_up))
    many = len(applied.also_taken) > 2
    if many:
        room = NOTE_CHARS - WOKE_CHARS - len(" | ".join(parts)) - sum(len(_take_on_note(m, 0, when=False)) + 3 for m in taken)
        lead = [m for m in taken if m.concern_id in wins]
        words = max(0, room // len(lead or taken) - 4)
        parts.extend(_take_on_note(m, words if m in lead or not lead else 0, when=False) for m in [*lead, *(m for m in taken if m not in lead)])
    else:
        parts.extend(_take_on_note(m, 40) for m in applied.also_taken)
    if isinstance(applied.move, RegulateMoveV1):
        m = applied.move
        parts.append(f"move regulate {m.direction} {m.family} for {m.hours:g} h: {m.why[:120]!r}")
    elif isinstance(applied.move, TakeOnMoveV1):
        parts.extend([] if many else [_take_on_note(applied.move, 120)])
    elif isinstance(applied.move, CommissionLookMoveV1):
        parts.append(f"move commission_look from {str(applied.move.start_ref)[:120]}: {str(applied.move.why)[:120]!r}")
    elif isinstance(applied.move, SteerMoveV1):
        m = applied.move
        parts.append(f"move steer {m.action} {str(m.thread_id or m.request_id)[:60]}: {str(m.reason or '')[:120]!r}")
    elif isinstance(applied.move, LookMoveV1):
        parts.append(look_summary(applied.move))
    elif isinstance(applied.move, StopPursuitMoveV1):
        parts.append(stop_summary(applied.move))
    elif isinstance(applied.move, (InvestigateMoveV1, RequestReviewMoveV1)):
        m = applied.move
        item = f" item {str(m.item_id)[:60]}" if isinstance(m, RequestReviewMoveV1) else ""
        parts.append(f"move {m.kind}{UNCONFIRMED if applied.move_unconfirmed else ''} thread {str(m.thread_id)[:60]}{item}: {str(m.question or '')[:120]!r}")
    elif applied.move is not None:
        cites = f" refs {', '.join(f'{r.kind}:{r.id}' for r in applied.refs)}" if applied.refs else ""
        parts.append(f"move curiosity_focus {applied.move.question[:120]!r}{cites}" + (", a run now" if applied.move.wants_now else ""))
    elif applied.move_refusal:
        parts.append(f"move refused: {applied.move_refusal}")
    else:
        parts.append("no move")
    parts.extend(f"take-on of {cid} refused: {why[:80]}" for cid, why in applied.also_refused)
    if applied.experience_cites:
        parts.append(f"proposed {len(applied.experience_cites)} experience cite(s)"
                     + (f", now_use {now_use}" if now_use else ""))
    if applied.dropped:
        parts.append("dropped " + "; ".join(applied.dropped))
    if applied.warnings:
        parts.append("warnings: " + "; ".join(applied.warnings))
    return " | ".join(parts)


def answer_json(answer: PrimeAnswerV1) -> str:
    return json.dumps(answer.model_dump(mode="json"), ensure_ascii=False)
