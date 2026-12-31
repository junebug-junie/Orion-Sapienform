"""Which of Orion's pictures a running turn opened, and which it asked to show Juniper (issue #5432).

``execute_unified_turn`` registers a turn just before it calls the governor and ends it when that call
returns. Between the two, Hub's ``daydream_pictures`` responder looks the turn up by its correlation id
(the tool binding's ``parent_trace_id``), so a picture can only be opened for a turn that is running.

It lives in memory. Hub is one process and a turn dies with it, so there is nothing to keep after a restart, with one
exception: a durable chat message can take several attempts, and Orion was told a picture shown in the first one is on
the reply. ``earlier`` and ``on_show`` carry those from attempt to attempt; the places are then counted per message.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

# The tool's own limit. HUB_CHAT_ATTACHMENT_MAX_PER_TURN is a different one: it limits what a message brings in
# (Juniper's uploads), and changing it does not change this. Nothing cuts this list later, so a picture recorded
# as shown is on the final frame. orion/temporal_self/sources.py MAX_SHOWN_PICTURES must not be lower.
MAX_OPENED_PER_TURN = 4


@dataclass(eq=False)
class PictureTurn:
    correlation_id: str
    can_show: bool = False
    from_juniper: bool = False  # Juniper wrote this chat message; record_correction reads it (she alone can agree)
    message_id: str = ""  # the id her message is saved under; on a durable message, not the attempt's correlation id
    active: bool = True
    staged: bool = False  # a file was, or is being, written for this turn
    opened: list[str] = field(default_factory=list)
    shown: list[dict[str, str]] = field(default_factory=list)
    on_show: Callable[[list[dict[str, str]]], None] | None = None  # gets every picture shown so far

    def reserve(self, sha256: str) -> bool:
        """Take one of the turn's places before any slow work. The same picture again is free."""
        if sha256 in self.opened:
            return True
        if len(self.opened) >= MAX_OPENED_PER_TURN:
            return False
        self.opened.append(sha256)
        return True

    def release(self, sha256: str) -> None:
        if sha256 in self.opened:
            self.opened.remove(sha256)

    def show(self, picture: dict[str, str]) -> None:
        if all(p["sha256"] != picture["sha256"] for p in self.shown):
            self.shown.append(dict(picture))
            if self.on_show is not None:
                self.on_show([dict(p) for p in self.shown])


_TURNS: dict[str, PictureTurn] = {}


def begin(correlation_id: str, *, can_show: bool, from_juniper: bool = False, message_id: str | None = None,
          earlier: Sequence[dict[str, str]] = (), on_show: Callable[[list[dict[str, str]]], None] | None = None) -> PictureTurn:
    turn = PictureTurn(correlation_id=correlation_id, can_show=can_show, from_juniper=from_juniper, on_show=on_show,
                       message_id=message_id or correlation_id, opened=[p["sha256"] for p in earlier], shown=[dict(p) for p in earlier])
    _TURNS[correlation_id] = turn
    return turn


def running(correlation_id: str | None) -> PictureTurn | None:
    return _TURNS.get(str(correlation_id or ""))


def message_id_for(correlation_id: str | None) -> str | None:
    """The id to store for "the chat this was said in". A retry has a new correlation id and the same message."""
    turn = running(correlation_id)
    return turn.message_id if turn is not None else (correlation_id or None)


def end(turn: PictureTurn) -> None:
    turn.active = False
    if _TURNS.get(turn.correlation_id) is turn:
        del _TURNS[turn.correlation_id]
