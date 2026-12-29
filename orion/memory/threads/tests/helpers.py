"""Invented moves."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid5

from orion.memory.threads.fold import move_id_for
from orion.schemas.chat_thread import ChatThreadV1, ThreadMoveV1

NS = UUID("11111111-2222-4333-8444-555555555555")
DAY = datetime(2026, 3, 2, 16, 0, tzinfo=timezone.utc)       # 9:00 in Denver


def tid(name: str) -> UUID:
    return uuid5(NS, name)


def at(hours: float = 0, days: float = 0) -> datetime:
    return DAY + timedelta(days=days, hours=hours)


def thread(name: str, title: str = "", when: datetime = DAY) -> ChatThreadV1:
    return ChatThreadV1(thread_id=tid(name), title=title or name, opened_turn="t0", created_at=when)


def move(kind: str, name: str | None, when: datetime, turn: str | None = "t0", quote: str | None = "words", side: str | None = "juniper",
         **kw) -> ThreadMoveV1:
    thread_id = tid(name) if name else None
    extra = {k: kw.get(k) for k in ("fix_id", "responds_to", "other_move", "other_thread")}
    if kind == "happens":
        kw.setdefault("closes", False)
    kw.setdefault("made_by", "keeper")
    return ThreadMoveV1(move_id=move_id_for(turn, side, kind, quote, thread_id, **extra), turn_id=turn, side=side, kind=kind, quote=quote,
                        thread_id=thread_id, said_at=when, created_at=when, **kw)


def fix(kind: str, name: str | None, when: datetime, turn: str | None = "t0", n: int = 0, **kw) -> ThreadMoveV1:
    kw.setdefault("fix_id", uuid5(NS, f"fix-{n}"))
    if kind == "cut":
        kw.setdefault("right_place", "unsure")
    kw.setdefault("made_by", "orion")
    if kw["made_by"] == "orion":
        kw.setdefault("because", "I looked")
        kw.setdefault("made_in_turn", "orion-turn")
    else:
        kw["fix_id"] = None
    return move(kind, name, when, turn, kw.pop("quote", None), kw.pop("side", None), **kw)
