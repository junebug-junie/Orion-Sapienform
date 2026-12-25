"""Prime can look: one question to one camera, answered from one still picture (docs/superpowers/specs/2026-12-25-prime-looks-design.md).

The rules, without any I/O. orion-mind (app/prime_look_side.py) asks and remembers. The cortex verb carries the question
(orion/prime/look_verb.py). orion-vision-council shows the newest picture and the question to the chat model (app/prime_look.py).
orion-durable-runs stores a real answer as one experience of the camera organ (kind ``camera_answer``).

Two promises these rules keep:

* What comes back says when the picture was taken, and that it is one still picture. An old picture is never shown to the model as now.
* An empty, cut-off or placeholder reply is a failure. "I can not tell from this picture" is an answer.

PRIME_LOOK_ENABLED ships false: a new move changes what Prime reads, and turning it on is Juniper's yes.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Collection, Literal, Mapping, NamedTuple, Optional, Sequence

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from orion.grammar.acts import build_act
from orion.grammar.output_used_families import act_signal_for
from orion.schemas.grammar import ActV1
from orion.schemas.prime_look import (ANSWER_CAP, EXPECT_CAP, QUESTION_CAP, REAL_ANSWERS, REASON_CAP, WHY_CAP, CameraAnswerV1, LookStatus,
                                      PrimeLookAskV1, PrimeLookResultV1)

MOVE_KIND = "look"
ACTOR = "prime"
COMPONENT = "prime.look"
OBJECT_PREFIX = "camera:"

# The experience (orion/temporal_self/sources.py).
KIND = "camera_answer"
EVENT_PREFIX = f"{KIND}:"
SOURCE_TABLE = "prime_look"

# The cameras Prime can ask, by the word it uses -> the stream its pictures are saved under. Only cameras whose pictures reach the folder
# orion-vision-council reads. The doorbell and the laptop save none there (none on 2026-12-25), so the prompt says they can not be asked.
CAMERAS: dict[str, str] = {"office": "cam0", "walkway": "walkway"}
ABOUT = {"office": "the office in the house", "walkway": "the path outside the house"}
NOT_ASKED = "the doorbell and the laptop"

MAX_PICTURE_AGE_SEC = 30.0      # both cameras save two pictures a second: an older newest one means the camera stopped
MAX_PICTURE_AHEAD_SEC = 3.0     # clocks differ a little. A picture dated later than that says nothing about when it was taken
STATE_KEY = "orion:prime:looks"
KEEP = timedelta(hours=48)      # longer than the 24 h the daily limit looks back
STORE_AFTER_SEC = (0, 60, 300, 1800, 7200)     # when an answer is offered to orion-durable-runs, counted from when it came
SHOWN_FOR = timedelta(hours=12)  # an answer no thought got to in that time is no longer news about now
HEADER = "WHAT YOU ASKED A CAMERA"


class LookMoveV1(BaseModel):
    """Read as it comes: an odd or missing value is a refusal Prime sees, never a parse error that loses the thought."""

    model_config = ConfigDict(extra="ignore")
    kind: Literal["look"] = MOVE_KIND
    camera: Any = None
    question: Any = None
    why: Any = None
    expect: Any = None
    concern_id: Optional[str] = None

    @field_validator("concern_id", mode="before")
    @classmethod
    def _an_odd_concern_id_is_none(cls, value: Any) -> Optional[str]:
        return value if isinstance(value, str) else None


class PrimeLookV1(BaseModel):
    """One look, from the moment it was asked until a thought has read what came of it."""

    model_config = ConfigDict(extra="ignore")
    look_id: str
    camera: str
    stream_id: str                  # kept with the look: the camera list can change while an answer waits to be stored
    question: str
    why: str
    expect: Optional[str] = None
    concern_id: Optional[str] = None
    thought_id: str
    thought_act_id: Optional[str] = None
    asked_at: AwareDatetime
    # None: no answer yet.
    status: Optional[LookStatus] = None
    answer: Optional[str] = None
    reason: Optional[str] = None
    picture_at: Optional[AwareDatetime] = None
    ended_at: Optional[AwareDatetime] = None
    act_opened: bool = False        # its act went out. False after a restart: it may never have been opened, so it is opened then
    act_closed: bool = False
    stored: bool = False            # orion-durable-runs has the experience
    store_tries: int = 0
    told: bool = False              # the loop was called for this answer
    read_at: Optional[AwareDatetime] = None  # a thought that showed it reached the model

    @property
    def open(self) -> bool:
        return self.status is None

    @property
    def event_id(self) -> str:
        return EVENT_PREFIX + self.look_id


class PrimeLooksStateV1(BaseModel):
    model_config = ConfigDict(extra="ignore")
    looks: list[PrimeLookV1] = Field(default_factory=list)

    def get(self, look_id: str) -> Optional[PrimeLookV1]:
        return next((k for k in self.looks if k.look_id == look_id), None)

    def put(self, look: PrimeLookV1, now: datetime) -> "PrimeLooksStateV1":
        kept = [k for k in self.looks if k.look_id != look.look_id and (k.open or now - k.asked_at < KEEP)]
        return PrimeLooksStateV1(looks=[*kept, look])


# --- what Prime wrote ---------------------------------------------------------------------------------------------------------------


def _words(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def clip(text: str, cap: int) -> str:
    """Cut at a word, and say that it was cut."""
    if len(text) <= cap:
        return text
    head = text[:cap - 1]
    return (head.rsplit(" ", 1)[0] if " " in head[cap // 2:] else head).rstrip(" ,;:") + "…"


def lift(raw_move: Any) -> Optional[LookMoveV1]:
    """The look in a thought's raw ``move``, or None when the move is another one."""
    if isinstance(raw_move, str) and raw_move.strip().lower() == MOVE_KIND:
        return LookMoveV1()
    if isinstance(raw_move, dict) and raw_move.get("kind") == MOVE_KIND:
        return LookMoveV1.model_validate({**raw_move, "kind": MOVE_KIND})
    return None


def look_id_of(thought_id: str) -> str:
    """One look a thought, so the thought names it: the same thought can never ask twice."""
    return "look_" + hashlib.sha256(f"prime.look|{thought_id}".encode()).hexdigest()[:16]


def move_problem(move: LookMoveV1) -> Optional[str]:
    """Why this look can not be sent as it is written, or None."""
    camera = _words(move.camera).lower()
    if camera not in CAMERAS:
        can = " or ".join(CAMERAS)
        return f"no camera was named; say {can}" if not camera else f"there is no camera {camera[:40]!r} you can ask; say {can}"
    question = _words(move.question)
    if not re.search(r"\w", question):
        return "the look has no question"
    if len(question) > QUESTION_CAP:
        return f"the question is {len(question)} characters long; a look takes one question of at most {QUESTION_CAP}"
    if not _words(move.why):
        return "the look does not say why"
    return None


def refusal(state: PrimeLooksStateV1, now: datetime, *, limit: int) -> Optional[str]:
    """Why no look can be asked for now, whatever it asks, or None."""
    if any(k.open for k in state.looks):
        return "your last look has not come back yet"
    used = sum(now - k.asked_at < timedelta(hours=24) for k in state.looks)
    if used >= limit:
        return f"you have asked for {used} look{'' if used == 1 else 's'} in the last 24 hours, and the limit is {limit}"
    return None


def pool_refusal(pool: Any) -> Optional[str]:
    """Why the GPU pool has no room for a look now, from its own state. A pool that does not answer is not a pool with room."""
    if not isinstance(pool, Mapping) or not isinstance(pool.get("shed"), Mapping) or not isinstance(pool.get("queue_depth"), Mapping):
        return "the GPU pool did not say whether it has room for a look"
    blocked = pool["shed"].get("blocked")
    if isinstance(blocked, Mapping) and blocked.get("system"):
        return f"the GPU pool is holding back work like this now ({str(blocked['system'])[:60]})"
    waiting = pool["queue_depth"].get("chat")
    if isinstance(waiting, int) and waiting > 0:
        return f"the model that looks at pictures is full now ({waiting} waiting for it)"
    return None


def new_look(move: LookMoveV1, *, thought_id: str, thought_act_id: Optional[str], now: datetime, concern_id: Optional[str]) -> PrimeLookV1:
    """A look that passed ``move_problem``."""
    camera = _words(move.camera).lower()
    return PrimeLookV1(look_id=look_id_of(thought_id), camera=camera, stream_id=CAMERAS[camera], question=_words(move.question),
                       why=clip(_words(move.why), WHY_CAP), expect=clip(_words(move.expect), EXPECT_CAP) or None, concern_id=concern_id,
                       thought_id=thought_id, thought_act_id=thought_act_id, asked_at=now)


def concern_of(move: LookMoveV1, *, held: Collection[str], added: Sequence[str]) -> Optional[str]:
    """The concern it is for. One that is not held is left out: that never loses the look."""
    cid = (move.concern_id or "").strip()
    return (added[0] if added else None) if cid == "new" else cid if cid in held else None


def ask_of(look: PrimeLookV1, *, answer_within_sec: float) -> PrimeLookAskV1:
    return PrimeLookAskV1(look_id=look.look_id, camera=look.camera, question=look.question, asked_at=look.asked_at,
                          answer_within_sec=answer_within_sec)


# --- the act ------------------------------------------------------------------------------------------------------------------------

BASIS = ("artifact_produced = the picture answered the question. 0 when the picture could not tell, when no picture was new enough, when it failed, "
         "and when no answer came in time. The close note says which")


def look_act(look: PrimeLookV1, *, horizon_sec: float) -> ActV1:
    return build_act(actor=ACTOR, verb="look", key=look.look_id, **act_signal_for("look", ACTOR, horizon_sec=horizon_sec, basis=BASIS),
                     object_ref=OBJECT_PREFIX + look.camera, parent_act_id=look.thought_act_id,
                     goal_ref=f"prime_concern:{look.concern_id}" if look.concern_id else None)


# Nobody could see how it was, so it is no wrong guess either: ``void:`` keeps it out of every grade (see is_void_note). How often it
# happens is counted from the experiences.
CANNOT_TELL_NOTE = "void:cannot_tell the picture did not show enough (censored, not graded)"


def close_note(look: PrimeLookV1) -> str:
    """``failed:`` first when it was not a picture's fault, so the self-monitor counts it as broken and not as a wrong guess. What was seen is not
    in it: that is kept once, as the experience the note names. An answer that could not be stored says so: the ledger is where a lost one shows."""
    if look.status in REAL_ANSWERS and not look.stored:
        return f"failed: the camera answered ({look.status}) but the answer was not stored after {look.store_tries} tries (it would be {look.event_id})"
    if look.status == "answered":
        return f"answered: see {look.event_id}" + (f" (expected: {look.expect})" if look.expect else "")
    if look.status == "cannot_tell":
        return f"{CANNOT_TELL_NOTE}: see {look.event_id}"
    head = {"no_picture": "failed: no fresh picture", "refused": "failed: refused", "unknown": "failed: unknown, no answer in time"}.get(
        look.status or "unknown", "failed")
    return f"{head}: {look.reason or 'no reason was given'}"[:500]


def horizon_sec(timeout_sec: float, extra_sec: float) -> float:
    """How long the ledger leaves a look's act open. The act waits for its answer to be stored, so this must outlast the last try: an act the
    ledger closes itself counts as a wrong guess."""
    return timeout_sec + STORE_AFTER_SEC[-1] + extra_sec


def still_storing(look: PrimeLookV1) -> bool:
    """A real answer that is not stored yet and has tries left: too early to say what came of the look."""
    return look.status in REAL_ANSWERS and not look.stored and look.store_tries < len(STORE_AFTER_SEC)


def ended(look: PrimeLookV1, result: PrimeLookResultV1, now: datetime) -> PrimeLookV1:
    return look.model_copy(update={"status": result.status, "answer": result.answer, "reason": result.reason, "picture_at": result.picture_at,
                                   "ended_at": now})


def unknown(look_id: str, reason: str) -> PrimeLookResultV1:
    return PrimeLookResultV1(look_id=look_id, status="unknown", reason=reason[:REASON_CAP])


def store_due(look: PrimeLookV1, now: datetime) -> bool:
    return (not look.stored and look.status in REAL_ANSWERS and look.ended_at is not None and look.store_tries < len(STORE_AFTER_SEC)
            and (now - look.ended_at).total_seconds() >= STORE_AFTER_SEC[look.store_tries])


# --- what the model is asked, and what it said ----------------------------------------------------------------------------------------


def model_prompt(question: str, *, camera: str, picture_at: datetime) -> str:
    """The question goes last and marked, so its words can not pass for rules."""
    return f"""This is one still picture from the {camera} camera. It was taken at {picture_at.astimezone(timezone.utc):%Y-%m-%d %H:%M:%S} UTC.

Answer the question below from what can be seen in this picture. Start your reply with one of these two, and nothing before it:
ANSWER: and then the answer, in one to three short plain sentences.
CANNOT TELL: and then, in one sentence, why this picture does not show enough to answer. Never write that you can not tell after ANSWER:.
- Say only what the picture shows. Do not guess about what is outside it, what happened before it, or what comes next.
- Do not say or guess who a person is, even when the question asks. Say "a person".

Question: {question}"""


# The reply says itself which of the two it is. A list of ways to say "I do not know" would never be whole, and every one it missed would count
# as an answer.
_START = re.compile(r"^[\s*_#>\"'`]*(answer|can\s?not\s+tell)[*_\s]*(?::[*_\s]*|$)", re.IGNORECASE)
# The one slip that is read for what it is: the marker's own words straight after ANSWER, alone or with "from this picture" behind them ("I can
# not tell the two mugs apart" is an answer). Any other wording there ("it is not clear") counts as an answer. That is a known limit of the
# count only: Prime reads the words themselves.
_MARKER_AGAIN = re.compile(r"^(?:i\s+)?can\s?not\s+tell(?=\s*(?:[.,;!]|$)|\s+from\b)", re.IGNORECASE)
# What a model writes when it writes nothing. "None", "no" and "0" are not here: they answer "how many".
_NOTHING = frozenset({"n/a", "na", "null", "nil", "undefined", "answer", "the answer", "your answer", "no response", "no answer", "text",
                      "string", "placeholder", "todo", "tbd", "lorem ipsum"})


class Said(NamedTuple):
    status: Literal["answered", "cannot_tell", "failed"]
    words: str                      # the answer, or why it failed


def read_reply(text: Any, *, finish_reason: Optional[str] = None) -> Said:
    """What the reply is. The words of a reply that is no answer are not repeated: a reason goes to logs."""
    from orion.cognition.cortex_payload_extract import strip_inline_think

    words = " ".join(strip_inline_think(text if isinstance(text, str) else "").split())
    if finish_reason == "length":
        return Said("failed", "the model's answer was cut off")
    if not re.search(r"\w", words):
        return Said("failed", "the model said nothing")
    said = None
    while m := _START.match(words):         # "ANSWER: CANNOT TELL: ..." is the second
        said, words = m.group(1).lower(), words[m.end():].strip()
    if said is None:
        return Said("failed", "the model did not say whether it was an answer (a reply starts with ANSWER: or CANNOT TELL:)")
    if said != "answer" or _MARKER_AGAIN.match(words):
        return Said("cannot_tell", clip(words if re.search(r"\w", words) else "the picture does not show enough to answer", ANSWER_CAP))
    if not re.search(r"\w", words):
        return Said("failed", "the model started an answer and gave none")
    if words.lower().strip(" .!\"'*_`") in _NOTHING or re.fullmatch(r"<[^<>]*>|\[[^\[\]]*\]|\{[^{}]*\}", words):
        return Said("failed", "the model wrote a placeholder")
    return Said("answered", clip(words, ANSWER_CAP))


# --- the experience ---------------------------------------------------------------------------------------------------------------------


def experience_of(look: PrimeLookV1) -> Optional[CameraAnswerV1]:
    """None for a look that has no real answer: a failure is not an experience."""
    if look.status not in REAL_ANSWERS or not look.answer or look.picture_at is None or look.ended_at is None:
        return None
    return CameraAnswerV1(look_id=look.look_id, camera=look.camera, stream_id=look.stream_id, question=look.question, expected=look.expect,
                          status=look.status, answer=look.answer, picture_at=look.picture_at, asked_at=look.asked_at, answered_at=look.ended_at,
                          thought_id=look.thought_id, concern_id=look.concern_id)


def label(answer: CameraAnswerV1) -> str:
    """One line for any reader, under the now's 200 characters. What was seen goes before the question: the end is what gets cut."""
    seen = clip(answer.answer, 95) if answer.status == "answered" else f"could not tell. {clip(answer.answer, 79)}"
    return (f"{answer.camera} camera, one still picture at {answer.picture_at.astimezone(timezone.utc):%H:%M} UTC: {seen} "
            f"(asked: {clip(answer.question, 45)})")


# --- what Prime is shown ------------------------------------------------------------------------------------------------------------------

_STEP_3 = "3. choose at most one move, or none;"
_STEP_3_LIST = re.compile(r"(3\. choose at most one move \([^)\n]*)(\), or none;)")
_ONE_MOVE = "The one move you have today:"
_FIRST_MOVE = "One kind of move you have:"


def move_prompt(limit: int) -> str:
    where = " ".join(f"{name}: {ABOUT[name]}." for name in CAMERAS)
    return f"""

Another kind of move: look. You ask a camera one question. The newest picture from it is shown to your chat model with your question, and what it
says comes back to you in a later thought, under {HEADER}, with an [experience:<id>] you can cite.
At most one move a thought, so a look takes the place of any other move:
"move": {{"kind": "look", "camera": {' | '.join(f'"{name}"' for name in CAMERAS)}, "question": "...", "why": "...", "expect": null | "...", "concern_id": "<concern_id>" | "new" | null}}
- The cameras you can ask. {where} You can not ask {NOT_ASKED}: no picture of theirs is kept here.
- It is one still picture from about the moment you ask. It shows no movement and no sound, and nothing of before or after.
- Ask about things and places: what is there, where, how many, open or shut, on or off. It does not say who a person is.
- "expect" is what you think the answer will be, when you have a guess. You see it again beside the answer.
- "Can not tell from this picture" is a real answer. No answer in time is unknown, and it is not asked again for you.
- One look at a time, and at most {limit} in 24 hours. Not looking is a normal choice."""


def with_look_move(prompt: str, *, limit: int) -> str:
    """The thought's prompt with this move in it. Only called while the switch is on, so the prompt without it stays as it is to the byte."""
    if _STEP_3 in prompt:
        prompt = prompt.replace(_STEP_3, f"3. choose at most one move (curiosity_focus, {MOVE_KIND}), or none;", 1).replace(_ONE_MOVE, _FIRST_MOVE, 1)
    else:
        prompt = _STEP_3_LIST.sub(rf"\1, {MOVE_KIND}\2", prompt, count=1)
    return prompt + move_prompt(limit)


def _ago(then: datetime, now: datetime) -> str:
    minutes = max(0, round((now - then).total_seconds() / 60))
    return "just now" if minutes == 0 else f"{minutes} min ago" if minutes < 120 else f"{minutes / 60:.0f} h ago"


def settling(look: PrimeLookV1) -> bool:
    """A real answer that is not stored and has not failed to store twice: too early to show it. Its act waits longer (``still_storing``)."""
    return look.status in REAL_ANSWERS and not look.stored and look.store_tries < 2


def unread(state: PrimeLooksStateV1, now: datetime) -> list[PrimeLookV1]:
    """Looks that came back and no thought has read, oldest first. An answer that is not stored yet waits for one more try, about a minute, so that
    the thought that reads it can cite it."""
    return sorted((k for k in state.looks if not k.open and not settling(k) and k.read_at is None and k.ended_at and now - k.ended_at < SHOWN_FOR),
                  key=lambda k: k.ended_at)


def pins(state: PrimeLooksStateV1, now: datetime) -> list[str]:
    """The experiences the next thought's now must hold, so that they can be cited."""
    return [k.event_id for k in unread(state, now) if k.stored]


def frame_lines(state: PrimeLooksStateV1, now: datetime, *, citable: Collection[str] = ()) -> list[str]:
    """The lines of WHAT YOU ASKED A CAMERA. Empty: nothing came back and nothing is on its way, and the section is not shown."""
    out = []
    for k in unread(state, now):
        about = f", for concern {k.concern_id}" if k.concern_id else ""
        if k.status in REAL_ANSWERS and k.picture_at is not None:
            tag = f"[experience:{k.event_id}] " if k.event_id in citable else ""
            seen = f"The picture showed: {k.answer}" if k.status == "answered" else f"It could not tell from this picture: {k.answer}"
            out.append(f"- {tag}{k.camera} camera, one still picture taken {k.picture_at.astimezone(timezone.utc):%Y-%m-%d %H:%M:%S} UTC "
                       f"({_ago(k.picture_at, now)}){about}. You asked: {k.question!r}. {seen}"
                       + (f" You expected: {k.expect!r}." if k.expect else "") + ("" if tag else " (It has no id you can cite.)"))
        else:
            what = {"no_picture": "There was no fresh picture", "failed": "It failed", "refused": "It was refused",
                    "unknown": "No answer came in time, so this is unknown"}.get(k.status or "", "It failed")
            out.append(f"- {k.camera} camera{about}. You asked: {k.question!r}. {what}: {k.reason or 'no reason was given'}. It is not asked again for you.")
    out.extend(f"- {k.camera} camera. You asked: {k.question!r} ({_ago(k.asked_at, now)}). No answer yet." for k in state.looks if k.open)
    return out


def summary(move: LookMoveV1) -> str:
    """For the thought's own close note."""
    return f"move {MOVE_KIND} {_words(move.camera).lower()[:20]}: {_words(move.question)[:160]!r}"


def came_back(look: PrimeLookV1) -> str:
    """The line under what changed. What was seen stands in its own section."""
    end = "answered" if look.status == "answered" else "could not tell"
    return f"my question to the {look.camera} camera came back: {end} (see {HEADER})"


__all__ = ["ACTOR", "CAMERAS", "COMPONENT", "EVENT_PREFIX", "HEADER", "KIND", "LookMoveV1", "MAX_PICTURE_AGE_SEC", "MAX_PICTURE_AHEAD_SEC", "MOVE_KIND", "OBJECT_PREFIX",
           "PrimeLookV1", "PrimeLooksStateV1", "SOURCE_TABLE", "STATE_KEY", "STORE_AFTER_SEC", "Said", "ask_of", "came_back", "clip", "close_note",
           "concern_of", "ended", "experience_of", "frame_lines", "label", "lift", "look_act", "look_id_of", "model_prompt", "move_problem",
           "horizon_sec", "move_prompt", "new_look", "pins", "pool_refusal", "read_reply", "refusal", "settling", "still_storing", "store_due", "summary", "unknown", "unread", "with_look_move"]
