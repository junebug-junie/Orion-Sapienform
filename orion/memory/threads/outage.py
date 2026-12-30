"""When conversation threads have stopped working. Pure: no database, no clock of its own, and no words from a chat.

Design: docs/superpowers/specs/2026-12-24-conversation-threads-design.md, section 4, "Who hears that it broke". The reader is
services/orion-durable-runs/app/chat_threads_watch.py. It lists the messages from the saved chat, never from the keeper's own rows, so a keeper
that was never woken is found too.

| Reason | When |
|---|---|
| ``no_receipt`` | The Hub sent a block with each of Juniper's last 6 answered messages, none was a list that Orion could read, and at least half have no receipt: the block did not reach the prompt |
| ``block_unread`` | The same, and most have a receipt that says the threads could not be read |
| ``not_kept`` | A message of the last 72 hours has gone 2 hours without being sorted, and the keeper is not being refused |
| ``too_hot`` | The keeper is being refused, and a message has waited 12 hours |

A turn that failed three times is finished: the keeper did look, and the block's first line counts it. So it is no outage here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence

from orion.schemas.chat_thread import OutageReason

LAST_ANSWERED = 6
KEEP_BACK = timedelta(hours=72)          # how far back the keeper's own catch-up goes
KEEP_WITHIN = timedelta(hours=2)
REFUSED_LATELY = timedelta(minutes=30)
WAIT_AT_MOST = timedelta(hours=12)
LONG_AGO = datetime.min.replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class Receipt:
    """What one run's stored record says about the block. A run that failed or was refused has none of these."""

    sha256: Optional[str] = None
    health: Optional[str] = None
    # What the Hub said it did: sent, off, or not_hers. None: a Hub or a governor from before the threads. Only "sent" can have been lost.
    hub: Optional[str] = "sent"


@dataclass(frozen=True)
class KeepRow:
    """The keeper's rows for one message, all reads together."""

    finished_at: Optional[datetime] = None      # kept, nothing, or failed for good. Never missed: nobody read that one, so it proves nothing good
    missed: bool = False                        # 72 hours went by and nobody read it. It is lost
    refused_at: Optional[datetime] = None       # the last time the GPU pool refused it, while it still waits


@dataclass(frozen=True)
class MessageProof:
    turn_id: str
    said_at: datetime
    has_reply: bool
    receipts: Sequence[Receipt] = ()
    keep: Optional[KeepRow] = None
    asked: bool = True                   # Juniper wrote it. A message Orion sent unasked is sorted, and gets no block


@dataclass(frozen=True)
class Watch:
    """Which parts are on, and from when each is judged. A part that is off is no outage, and neither is what was said before it was on."""

    keep: bool = True
    block: bool = True
    keep_from: datetime = LONG_AGO
    block_from: datetime = LONG_AGO


@dataclass(frozen=True)
class Outage:
    reason: OutageReason
    first_said_at: datetime              # the oldest message it touches
    messages: int


def _answered(messages: Sequence[MessageProof], watch: Watch) -> list[MessageProof]:
    """Juniper's answered messages with a stored run, oldest first. One that the Hub took for another's says nothing, and is passed over."""
    return sorted((m for m in messages if m.asked and m.has_reply and m.said_at >= watch.block_from and any(r.hub != "not_hers" for r in m.receipts)),
                  key=lambda m: m.said_at)


def _was_sent(m: MessageProof) -> bool:
    return any(r.hub == "sent" for r in m.receipts)


def _has_receipt(m: MessageProof) -> bool:
    return any(r.sha256 is not None for r in m.receipts)


def _was_read(m: MessageProof) -> bool:
    return any(r.sha256 is not None and r.health != "unread" for r in m.receipts)


def judge(messages: Sequence[MessageProof], now: datetime, watch: Watch = Watch()) -> Optional[Outage]:
    """The first rule that is true, in the order of the table above."""
    if watch.block:
        last = _answered(messages, watch)[-LAST_ANSWERED:]
        # All six, so that a Hub that was switched off or rolled back since is not judged by the runs from before.
        if len(last) == LAST_ANSWERED and all(_was_sent(m) for m in last):
            if not any(_was_read(m) for m in last):      # named after what most of them say
                lost = sum(not _has_receipt(m) for m in last)
                return Outage("no_receipt" if 2 * lost >= len(last) else "block_unread", last[0].said_at, len(last))
    if watch.keep:
        late = [m for m in messages if m.said_at >= max(watch.keep_from, now - KEEP_BACK) and now - m.said_at >= KEEP_WITHIN
                and not (m.keep and m.keep.finished_at)]
        # The keeper goes oldest first and stops at a refusal, so one refused message explains why the ones behind it have no row at all.
        if any(m.keep and m.keep.refused_at and now - m.keep.refused_at <= REFUSED_LATELY for m in messages):
            late = [m for m in late if now - m.said_at >= WAIT_AT_MOST]
            reason: OutageReason = "too_hot"
        else:
            reason = "not_kept"
        if late:
            return Outage(reason, min(m.said_at for m in late), len(late))
    return None


def lost_for_good(messages: Sequence[MessageProof], since: datetime) -> int:
    """How many messages said from ``since`` on were never read, and never will be."""
    return sum(bool(m.keep and m.keep.missed) and m.said_at >= since for m in messages)


def works_again(reason: OutageReason, messages: Sequence[MessageProof], since: datetime) -> bool:
    """Whether something went right after ``since``. No rule being true is not that: unsorted messages also pass 72 hours and are looked at no more."""
    if reason in ("not_kept", "too_hot"):
        return any(m.keep and m.keep.finished_at and m.keep.finished_at > since for m in messages)
    good = _has_receipt if reason == "no_receipt" else _was_read
    return any(good(m) for m in _answered(messages, Watch(block_from=since)))


__all__ = ["KEEP_BACK", "KEEP_WITHIN", "KeepRow", "LAST_ANSWERED", "MessageProof", "Outage", "REFUSED_LATELY", "Receipt", "WAIT_AT_MOST", "Watch", "judge", "lost_for_good", "works_again"]
