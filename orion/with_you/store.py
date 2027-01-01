"""Pin, same-ask, and try rules for a with-you ask. Pure in memory; Hub's writer follows the same rules.

Design: docs/superpowers/specs/2026-12-25-with-you-ask-and-try-design.md.
Which try is open is ``open_try()`` in orion/wants/story.py, never a SQL shortcut.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional
from uuid import uuid4

from orion.wants.story import open_try

MAX_WAITING = 3
PIN_WAIT = timedelta(days=7)
SOURCE_KINDS = frozenset({"want", "project", "chat", "other"})
DECISIONS = frozenset({"yes", "no", "no_because"})
CLOSED_NO = frozenset({"no", "no_because"})


class StoreError(ValueError):
    pass


def new_ask_id() -> str:
    return f"with_{uuid4().hex[:12]}"


def new_event_id() -> str:
    return f"withev_{uuid4().hex[:12]}"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class MemoryStore:
    """One process's copy of the two tables. Tests use this; Hub's Postgres store keeps the same rules."""

    def __init__(
        self,
        *,
        sources: Optional[dict[tuple[str, str], Optional[str]]] = None,
        want_events: Optional[dict[str, list[dict[str, Any]]]] = None,
        clock: Callable[[], datetime] = _now,
    ) -> None:
        self.sources = dict(sources or {})
        self.want_events = {k: list(v) for k, v in (want_events or {}).items()}
        self.want_events_error: Optional[str] = None
        self.clock = clock
        self.asks: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []

    def get(self, ask_id: str) -> dict[str, Any]:
        row = self.asks.get(ask_id)
        if row is None:
            raise StoreError(f"no with-you ask {ask_id}")
        return deepcopy(row)

    def waiting(self) -> list[dict[str, Any]]:
        rows = [deepcopy(r) for r in self.asks.values() if r["status"] == "waiting"]
        rows.sort(key=lambda r: (r["opened_at"], r["ask_id"]))
        return rows

    def pinned(self) -> Optional[dict[str, Any]]:
        held = [r for r in self.asks.values() if r["status"] == "waiting" and r["pin_held"]]
        return deepcopy(held[0]) if held else None

    def events_of(self, ask_id: str) -> list[dict[str, Any]]:
        return [deepcopy(e) for e in self.events if e["ask_id"] == ask_id]

    def untold(self) -> list[dict[str, Any]]:
        out = []
        for e in self.events:
            if e.get("told_at") is None:
                row = self.asks[e["ask_id"]]
                out.append({**deepcopy(e), "want_id": row.get("want_id"), "try_event_id": row.get("try_event_id"),
                            "status": row.get("status")})
        return out

    def mark_told(self, event_ids: list[str], *, corr: str) -> None:
        wanted = set(event_ids)
        now = self.clock()
        for e in self.events:
            if e["event_id"] in wanted and e.get("told_at") is None:
                e["told_at"] = now
                e["told_corr"] = corr

    def for_want(self, want_id: str) -> Optional[dict[str, Any]]:
        for row in self.asks.values():
            if row["status"] == "waiting" and row.get("want_id") == want_id:
                return deepcopy(row)
        return None

    def standing_noes(self) -> list[dict[str, Any]]:
        latest: dict[tuple, dict[str, Any]] = {}
        closed = [r for r in self.asks.values() if r["status"] != "waiting"]
        closed.sort(key=lambda r: (r.get("answered_at") or r["opened_at"], r["ask_id"]))
        for row in closed:
            latest[self._same_key(row)] = row
        return [deepcopy(r) for r in latest.values() if r["status"] in CLOSED_NO]

    def open(
        self,
        *,
        words: str,
        why_juniper: str,
        source_kind: str,
        source_ref: str,
        opened_corr: str,
        enabled: bool = True,
        want_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if not enabled:
            raise StoreError("with-you is switched off (ORION_WITH_YOU_ENABLED=false). No new ask.")
        words, why_juniper = words.strip(), why_juniper.strip()
        if not words or not why_juniper:
            raise StoreError("an ask needs the thing you want to do, and why it needs her")
        if not opened_corr:
            raise StoreError("an ask opens from a full turn")
        if source_kind not in SOURCE_KINDS:
            raise StoreError(f"source kind is want, project, chat or other, not {source_kind!r}")
        if (source_kind, source_ref) not in self.sources:
            raise StoreError(f"no source {source_ref}: the record is not on file. Not opened.")
        known = self.sources[(source_kind, source_ref)]
        if source_kind == "want":
            if not source_ref.startswith("want:") or (known and source_ref != f"want:{known}"):
                raise StoreError("a want source is want:<id>")
            want_id = known or source_ref.split(":", 1)[1]
        elif known:
            # The source record names the want. A different --want must not skip a standing no.
            want_id = known
        else:
            want_id = want_id or known
        if want_id and want_id in self.want_events and not self.want_events[want_id]:
            raise StoreError(f"no want {want_id}: the record is not on file. Not opened.")
        try_event_id = self._open_try_id(want_id)
        waiting = [r for r in self.asks.values() if r["status"] == "waiting"]
        same = [r for r in waiting if self._same(r, source_kind, source_ref, want_id)]
        if same:
            raise StoreError(f"that ask is already waiting ({same[0]['ask_id']}). Not opened.")
        blocked = self._standing_no(source_kind, source_ref, want_id)
        if blocked:
            reason = blocked.get("decision_reason") or "no"
            raise StoreError(f"she said no ({blocked['ask_id']}: {reason}). That no still stands. Not opened.")
        if len(waiting) >= MAX_WAITING:
            ids = ", ".join(r["ask_id"] for r in sorted(waiting, key=lambda r: r["opened_at"]))
            raise StoreError(f"three with-you asks are already waiting ({ids}). Not opened.")
        self.tick_clock(enabled=enabled)
        now = self.clock()
        ask_id = new_ask_id()
        row = {
            "ask_id": ask_id, "words": words, "why_juniper": why_juniper,
            "source_kind": source_kind, "source_ref": source_ref, "want_id": want_id,
            "try_event_id": try_event_id, "opened_corr": opened_corr, "status": "waiting",
            "reply_text": None, "reply_at": None, "pin_held": False, "pin_clock_at": None,
            "pin_lost_at": None, "pin_stale_at": None, "decision_reason": None,
            "opened_at": now, "answered_at": None,
        }
        self.asks[ask_id] = row
        self._event(row, "opened", words=words, at=now)
        held = self.pinned()
        if held is None:
            self._give_pin(row, now)
        elif held.get("pin_stale_at") is not None:
            self._move_pin(held["ask_id"], row, now)
        return deepcopy(row)

    def reply(self, ask_id: str, text: str) -> dict[str, Any]:
        row = self._waiting(ask_id)
        text = (text or "").strip()
        if not text:
            raise StoreError("a reply needs words")
        now = self.clock()
        row["reply_text"] = text
        row["reply_at"] = now
        if row["pin_held"]:
            row["pin_clock_at"] = now
            row["pin_stale_at"] = None
        self._event(row, "replied", words=text, at=now)
        return deepcopy(row)

    def decide(self, ask_id: str, *, decision: str, reason: Optional[str], enabled: bool = True) -> dict[str, Any]:
        row = self._waiting(ask_id)
        if decision not in DECISIONS:
            raise StoreError("decision is yes, no, or no_because")
        reason = (reason or "").strip() or None
        if decision == "no_because" and not reason:
            raise StoreError("no_because_needs_a_reason")
        now = self.clock()
        row["status"] = decision
        row["decision_reason"] = reason
        row["answered_at"] = now
        self._free_pin(row)
        self._event(row, "answered", words=reason, decision=decision, at=now)
        self._pin_next(now)
        self.tick_clock(enabled=enabled)
        return deepcopy(row)

    def withdraw(self, ask_id: str, *, opened_corr: str, enabled: bool = True) -> dict[str, Any]:
        row = self._waiting(ask_id)
        now = self.clock()
        row["status"] = "withdrawn"
        row["answered_at"] = now
        self._free_pin(row)
        self._event(row, "withdrawn", at=now)
        self._pin_next(now)
        self.tick_clock(enabled=enabled)
        return deepcopy(row)

    def tick_clock(self, *, enabled: bool) -> None:
        held = next((r for r in self.asks.values() if r["status"] == "waiting" and r["pin_held"]), None)
        if held is None:
            return
        now = self.clock()
        if not enabled:
            held["pin_clock_at"] = now
            held["pin_stale_at"] = None
            return
        started = held.get("pin_clock_at")
        if started is None or now - started < PIN_WAIT:
            return
        others = [r for r in self.asks.values() if r["status"] == "waiting" and r["ask_id"] != held["ask_id"]]
        if others:
            nxt = self._next_ask(exclude=held["ask_id"])
            if nxt is not None:
                self._move_pin(held["ask_id"], nxt, now)
            return
        if held.get("pin_stale_at") is None:
            held["pin_stale_at"] = now
            self._event(held, "pin_stale", words="seven days passed and this is still the only waiting ask", at=now)

    def _open_try_id(self, want_id: Optional[str]) -> Optional[str]:
        if not want_id:
            return None
        if self.want_events_error:
            raise StoreError(self.want_events_error)
        events = self.want_events.get(want_id)
        if events is None and want_id in self.want_events:
            events = []
        if events is None:
            events = self.want_events.get(want_id, [])
        tried = open_try(events or [])
        return str(tried["event_id"]) if tried else None

    def _waiting(self, ask_id: str) -> dict[str, Any]:
        row = self.asks.get(ask_id)
        if row is None or row["status"] != "waiting":
            raise StoreError(f"no waiting with-you ask {ask_id}")
        return row

    def _same(self, row: dict[str, Any], kind: str, ref: str, want_id: Optional[str]) -> bool:
        if row["source_kind"] == kind and row["source_ref"] == ref:
            return True
        return bool(want_id) and row.get("want_id") == want_id

    def _same_key(self, row: dict[str, Any]) -> tuple:
        if row.get("want_id"):
            return ("want", row["want_id"])
        return (row["source_kind"], row["source_ref"])

    def _standing_no(self, kind: str, ref: str, want_id: Optional[str]) -> Optional[dict[str, Any]]:
        closed = [r for r in self.asks.values() if r["status"] != "waiting" and self._same(r, kind, ref, want_id)]
        if not closed:
            return None
        closed.sort(key=lambda r: (r.get("answered_at") or r["opened_at"], r["ask_id"]))
        latest = closed[-1]
        return latest if latest["status"] in CLOSED_NO else None

    def _event(self, row: dict[str, Any], act: str, *, words: Optional[str] = None,
               decision: Optional[str] = None, at: Optional[datetime] = None) -> dict[str, Any]:
        ev = {
            "event_id": new_event_id(), "ask_id": row["ask_id"], "act": act,
            "decision": decision, "words": words, "at": at or self.clock(),
            "told_at": None, "told_corr": None,
        }
        self.events.append(ev)
        return ev

    def _give_pin(self, row: dict[str, Any], now: datetime) -> None:
        row["pin_held"] = True
        row["pin_clock_at"] = now
        row["pin_lost_at"] = None
        row["pin_stale_at"] = None

    def _free_pin(self, row: dict[str, Any]) -> None:
        row["pin_held"] = False
        row["pin_clock_at"] = None
        row["pin_stale_at"] = None

    def _move_pin(self, old_id: str, new_row: dict[str, Any], now: datetime) -> None:
        old = self.asks[old_id]
        old["pin_held"] = False
        old["pin_clock_at"] = None
        old["pin_stale_at"] = None
        old["pin_lost_at"] = now
        self._event(old, "pin_lost", words="the pin moved to another waiting ask", at=now)
        self._give_pin(new_row, now)

    def _next_ask(self, *, exclude: Optional[str] = None) -> Optional[dict[str, Any]]:
        waiting = [r for r in self.asks.values() if r["status"] == "waiting" and r["ask_id"] != exclude]
        never = [r for r in waiting if r.get("pin_lost_at") is None]
        if never:
            never.sort(key=lambda r: (r["opened_at"], r["ask_id"]))
            return never[0]
        lost = [r for r in waiting if r.get("pin_lost_at") is not None]
        if not lost:
            return None
        lost.sort(key=lambda r: (r["pin_lost_at"], r["ask_id"]))
        return lost[0]

    def _pin_next(self, now: datetime) -> None:
        if any(r["status"] == "waiting" and r["pin_held"] for r in self.asks.values()):
            return
        nxt = self._next_ask()
        if nxt is not None:
            self._give_pin(nxt, now)
