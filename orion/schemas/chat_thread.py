"""Conversation threads: one subject followed through every message that touches it.

Design: docs/superpowers/specs/2026-12-24-conversation-threads-design.md. The fields a later correction needs in order
to become a training example come from section 1 of the untangler design (docs/superpowers/specs/2026-12-25-thread-
untangler-design.md): they cannot be rebuilt once the turn is over.

Tables: services/orion-sql-db/manual_migration_chat_threads_v1.sql, one column for each field here. The keeper in
orion-memory-consolidation writes them through ``orion/memory/threads/store.py``.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

Side = Literal["juniper", "orion"]
OwedBy = Literal["juniper", "orion", "other"]
MadeBy = Literal["keeper", "night", "orion", "code"]
RightPlace = Literal["thread", "new", "none", "unsure"]
MoveKind = Literal["opens", "adds", "asks", "answers", "proposes", "decides", "happens", "doubts",
                   "cut", "cut_cause", "join", "split", "stands", "settle", "reopen", "let_go", "again", "changed"]
# waiting: refused by the GPU pool, and not a try. missed: 72 hours went by and nobody ever read it
KeepOutcome = Literal["kept", "nothing", "failed", "waiting", "missed"]
NightOutcome = Literal["done", "partly_read", "failed", "not_run"]  # not_run: it had not started by the end of its hours
OutageReason = Literal["no_receipt", "block_unread", "not_kept", "too_hot"]

TALK_KINDS = ("opens", "adds", "asks", "answers", "proposes", "decides", "happens", "doubts")
FIX_KINDS = ("cut", "cut_cause", "join", "split", "stands", "settle", "reopen", "let_go", "again", "changed")
NEEDS_NO_MESSAGE = ("again", "changed", "settle", "reopen")
MAX_STORY_SENTENCES = 6
MAX_GIST_SENTENCES = 2


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatThreadV1(_Model):
    """A thread's first name. Everything else about it is folded from its moves."""

    thread_id: UUID
    title: str = Field(min_length=1)
    opened_turn: str = Field(min_length=1)
    created_at: datetime


class ThreadMoveV1(_Model):
    """One thing that one part of a message did to one thread. Only ever added."""

    move_id: UUID
    seq: Optional[int] = None                 # the order it was saved in. The table gives it; the replay counts
    thread_id: Optional[UUID] = None          # empty only on Orion's "I looked, and this belongs to no thread"
    kind: MoveKind
    # On cut, join, split and stands: the message named as the evidence. On place, and on the copy that a cut makes: where the words are from
    turn_id: Optional[str] = None
    side: Optional[Side] = None
    quote: Optional[str] = None
    owed_by: Optional[OwedBy] = None
    closes: Optional[bool] = None
    responds_to: Optional[UUID] = None        # the move this answers, decides, doubts, cuts, moves or stands by
    other_move: Optional[UUID] = None
    other_turn: Optional[str] = None
    other_thread: Optional[UUID] = None
    source_ref: Optional[str] = None
    because: Optional[str] = None
    made_by: MadeBy
    by_model: Optional[str] = None            # the model that answered, not the one asked for. Empty on Orion's rows: read it by made_in_turn
    made_in_turn: Optional[str] = None
    fix_id: Optional[UUID] = None             # one for each fix command, on every row it writes
    right_place: Optional[RightPlace] = None  # on a cut: where that part does belong
    # The doubt that led to this fix. Empty: not known at the time. Her doubt in the same exchange is saved after the fix, so look for a
    # doubts move on made_in_turn's message before calling it "Orion noticed alone"
    prompted_by: Optional[UUID] = None
    read_turns: Optional[list[str]] = None    # the messages the dig had shown Orion before the fix. []: none. None: the list could not be read
    said_at: datetime                         # of a fix: when it was made. Of its copies: when the words were said
    created_at: datetime

    @model_validator(mode="after")
    def _shape(self) -> "ThreadMoveV1":
        k = self.kind
        if self.thread_id is None and not (self.made_by == "orion" and k == "stands" and self.right_place == "none"):
            raise ValueError("only Orion saying that a part belongs to no thread may have no thread")
        if self.turn_id is None and self.source_ref is None and k not in NEEDS_NO_MESSAGE:
            raise ValueError(f"{k} names no message and no record")
        if (self.owed_by is not None) != (k in ("asks", "proposes")):
            raise ValueError("asks and proposes say who owes the reply, and nothing else does")
        if (self.closes is not None) != (k == "happens"):
            raise ValueError("happens says whether it closes the matter, and nothing else does")
        if self.closes and self.made_by == "code":
            raise ValueError("a result that code found never closes a thread")
        if k in TALK_KINDS and self.source_ref is None and not (self.quote and self.side):
            raise ValueError(f"{k} carries the exact words and whose they are")
        # A yes whose question could not be found is kept as "decides" with no link. It pays nothing.
        if k in ("answers", "cut", "split") and self.responds_to is None and self.source_ref is None:
            raise ValueError(f"{k} names the move it is about")
        if k == "cut_cause" and not (self.responds_to and self.other_move):
            raise ValueError("cut_cause names both moves")
        if k in ("join", "split") and self.other_thread is None:
            raise ValueError(f"{k} names the other thread")
        if self.right_place is not None and not (k == "cut" or (k == "split" and self.right_place == "new")
                                                 or (k == "stands" and self.right_place == "none" and self.thread_id is None)):
            raise ValueError("only a cut or a split says where the part belongs")
        if k == "cut" and self.right_place is None:
            raise ValueError("a cut says where the part belongs. unsure is allowed")
        if self.right_place == "thread" and self.other_thread is None or k == "cut" and self.right_place in ("none", "unsure") and self.other_thread is not None:
            raise ValueError("a cut names the other thread when the part belongs to one")
        if self.made_by == "orion" and self.fix_id is None:
            raise ValueError("a fix carries the id of its command")
        if self.made_by == "orion" and not (self.made_in_turn and (self.because or "").strip()):
            raise ValueError("a fix carries the turn it was made in and Orion's reason")
        if self.made_by != "orion" and self.fix_id is not None:
            raise ValueError("only Orion makes a fix")
        return self


class ThreadFixV1(_Model):
    """One ``recollect fix`` command, as the dig publishes it. All of it is saved, or none."""

    fix_id: UUID
    new_thread: Optional[ChatThreadV1] = None
    moves: list[ThreadMoveV1] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_command(self) -> "ThreadFixV1":
        if any(m.fix_id != self.fix_id or m.made_by != "orion" for m in self.moves):
            raise ValueError("every row of a fix is Orion's and carries its id")
        if len({m.made_in_turn for m in self.moves}) != 1:
            raise ValueError("a fix is made in one turn")
        if len({m.move_id for m in self.moves}) != len(self.moves):
            raise ValueError("two rows of a fix are the same row")
        if self.new_thread is not None and not any(self.new_thread.thread_id in (m.thread_id, m.other_thread) for m in self.moves):
            raise ValueError("the new thread is used by none of the moves")
        return self


class MessageRefV1(_Model):
    id: str = Field(min_length=1)
    side: Side


class CauseV1(_Model):
    from_move: UUID
    to_move: UUID
    quote: Optional[str] = None    # empty: nobody said it, so the sentence is Orion's own reading


class StorySentenceV1(_Model):
    id: str
    text: str = Field(min_length=1)
    messages: list[MessageRefV1] = Field(min_length=1)
    basis: Literal["said", "orion_reading"]
    cause: Optional[CauseV1] = None

    @model_validator(mode="after")
    def _a_cause_needs_words(self) -> "StorySentenceV1":
        if self.cause is not None and not self.cause.quote and self.basis != "orion_reading":
            raise ValueError("a cause with no quote is Orion's own reading")
        return self


class ThreadTellingV1(_Model):
    """One telling. "What changed" is not here: Orion writes it, as a ``changed`` move."""

    thread_id: UUID
    version: int = Field(ge=1)
    title: str = Field(min_length=1)
    gist: str = Field(min_length=1)
    story: list[StorySentenceV1] = Field(min_length=1, max_length=MAX_STORY_SENTENCES)
    why_now: Literal["first", "came_back", "corrected", "orion_asked"]
    model: Optional[str] = None
    prompt_version: Optional[str] = None
    run_id: Optional[str] = None
    created_at: datetime


class FoundThreadV1(_Model):
    """An older thread the search offered."""

    thread_id: UUID
    rank: int = Field(ge=1)
    score: float


class KeeperShownV1(_Model):
    """What the keeper was looking at, by id. With the moves up to ``seen_through_seq`` the prompt can be built again."""

    now: Optional[datetime] = None                                 # the clock its "2 hours ago" was counted from
    tellings: dict[UUID, int] = Field(default_factory=dict)        # which telling of a thread the search read
    recent_turns: list[str] = Field(default_factory=list)
    # The hashes of her half and Orion's in each of those, as they were read. A half that was not saved yet has none.
    recent_halves: dict[str, tuple[Optional[str], Optional[str]]] = Field(default_factory=dict)
    open_threads: list[UUID] = Field(default_factory=list)
    older_threads: list[FoundThreadV1] = Field(default_factory=list)
    seen_through_seq: int = 0


class LeftOutV1(_Model):
    open_threads: list[UUID] = Field(default_factory=list)
    older_threads: list[UUID] = Field(default_factory=list)


class DroppedV1(_Model):
    """What the model offered and code refused, whole."""

    reason: str = Field(min_length=1)
    offered: Any = None


class ThreadKeepV1(_Model):
    """One row for every turn looked at and read of it, so "nothing to say" is not the same as "did not run".
    ``raw_answer`` and ``dropped`` hold chat words: private, like the chat."""

    turn_id: str = Field(min_length=1)
    read_no: int = Field(default=1, ge=1, le=2)      # 2: Orion's reply was saved after the first read
    outcome: KeepOutcome
    attempts: int = Field(ge=0)                      # real tries. A call the pool refused is not one
    refused: int = Field(default=0, ge=0)            # calls the pool refused
    last_refusal: Optional[str] = None
    asked_at: Optional[datetime] = None              # the last time it was asked or refused
    shown: Optional[KeeperShownV1] = None
    input_sha256: Optional[str] = None
    juniper_sha256: Optional[str] = None             # of the half that was read. A half with no text has none
    orion_sha256: Optional[str] = None
    raw_answer: Optional[str] = None
    dropped: list[DroppedV1] = Field(default_factory=list)
    left_out: LeftOutV1 = Field(default_factory=LeftOutV1)
    model: Optional[str] = None                      # the one that answered, never the one asked for
    prompt_version: Optional[str] = None
    latency_ms: int = Field(default=0, ge=0)
    finished_at: Optional[datetime] = None

    @model_validator(mode="after")
    def _finished_or_waiting(self) -> "ThreadKeepV1":
        if (self.outcome == "waiting") != (self.finished_at is None):
            raise ValueError("a row is finished unless it is waiting")
        if self.outcome not in ("waiting", "missed") and not (self.attempts and self.shown and self.input_sha256 and self.prompt_version):
            raise ValueError("a finished row says what was asked, and how often")
        if self.outcome == "waiting" and not self.refused:
            raise ValueError("only a refused turn waits")
        return self


class CheckedMoveV1(_Model):
    """One "does this belong here?" with its answer, yes as well as no."""

    move_id: UUID
    thread_id: UUID
    belongs: bool
    by_model: Optional[str] = None


class ThreadNightV1(_Model):
    """One row for each day looked back over."""

    day: date
    outcome: NightOutcome
    turns_read: int = 0
    turns_skipped: int = 0
    moves_added: int = 0
    joins: int = 0
    joins_doubted: int = 0
    told: int = 0
    waiting: int = 0          # over the limit of the night, for the next one
    untold: int = 0           # asked for and refused, or not read. They wait too
    checked: list[CheckedMoveV1] = Field(default_factory=list)
    refused: list[DroppedV1] = Field(default_factory=list)      # chat words, private like the chat. On not_run: why
    model: Optional[str] = None
    prompt_version: str
    latency_ms: int = Field(ge=0)
    finished_at: datetime


class ThreadOutageV1(_Model):
    """One time that threads stopped working. Counts and times, never words from a chat. One is open at a time."""

    outage_id: UUID
    reason: OutageReason
    started_at: datetime
    detail: dict[str, Any] = Field(default_factory=dict)
    notified_at: Optional[datetime] = None
    notice_id: Optional[str] = None
    notify_tries: int = Field(default=0, ge=0)
    closed_at: Optional[datetime] = None
    recovery_notified_at: Optional[datetime] = None

    @model_validator(mode="after")
    def _in_order(self) -> "ThreadOutageV1":
        if self.closed_at is not None and self.closed_at < self.started_at:
            raise ValueError("an outage closes after it starts")
        if self.recovery_notified_at is not None and (self.closed_at is None or self.notified_at is None):
            raise ValueError("'works again' is said only after the outage was told and has closed")
        return self


__all__ = [name for name in dir() if name.endswith("V1")] + ["FIX_KINDS", "TALK_KINDS", "MAX_STORY_SENTENCES", "MAX_GIST_SENTENCES"]
