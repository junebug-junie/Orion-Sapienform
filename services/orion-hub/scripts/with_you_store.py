"""Hub's writer for with-you asks. Same rules as MemoryStore; Postgres holds the two tables."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from orion.wants.story import open_try
from orion.with_you.store import MemoryStore, StoreError

logger = logging.getLogger("orion-hub.with_you")

LOCK_KEY = 812_633_101  # advisory lock: one writer of the pin
MIGRATION = "services/orion-sql-db/manual_migration_orion_with_you_v1.sql"

ASK_COLS = (
    "ask_id, words, why_juniper, source_kind, source_ref, want_id, try_event_id, opened_corr, status, "
    "reply_text, reply_at, pin_held, pin_clock_at, pin_lost_at, pin_stale_at, decision_reason, opened_at, answered_at"
)
EVENT_COLS = "event_id, ask_id, act, decision, words, at, told_at, told_corr"


def _row(record) -> dict[str, Any]:
    return dict(record) if record is not None else {}


def try_state_now(
    want_id: Optional[str],
    events: Optional[list[dict[str, Any]]],
    *,
    unread: bool,
    try_event_id: Optional[str] = None,
) -> Optional[str]:
    """open, answered, replaced, or unread. None when the ask named no try."""
    if not try_event_id:
        return None
    if unread:
        return "unread"
    tried = open_try(events or [])
    if tried and str(tried.get("event_id")) == str(try_event_id):
        return "open"
    if tried:
        return "replaced"
    return "answered"


def want_state_now(events: Optional[list[dict[str, Any]]]) -> Optional[str]:
    """met, dropped, or changed when that is the want's latest act. None while the want is still open."""
    if not events:
        return None
    latest = sorted(events, key=lambda e: (str(e.get("stored_at") or e.get("at") or ""), str(e.get("event_id") or "")))[-1]
    action = str(latest.get("action") or "")
    return action if action in ("met", "dropped", "changed") else None


def try_open_now(
    want_id: Optional[str],
    events: Optional[list[dict[str, Any]]],
    *,
    unread: bool,
    try_event_id: Optional[str] = None,
) -> Optional[bool]:
    """True only when open_try() still names the try this ask stored. None when the events could not be read."""
    state = try_state_now(want_id, events, unread=unread, try_event_id=try_event_id)
    if state is None:
        return False if not unread else None
    if state == "unread":
        return None
    return state == "open"


class PostgresStore:
    def __init__(self, pool: Any) -> None:
        self.pool = pool

    async def with_store(self, fn):
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK_KEY)
                store = await self._load(conn)
                result = fn(store)
                await self._persist(conn, store)
                return result

    async def get_card(self, ask_id: str) -> dict[str, Any]:
        store = await self._snapshot()
        row = store.get(ask_id)
        return await self._card(row)

    async def waiting_cards(self) -> list[dict[str, Any]]:
        store = await self._snapshot()
        return [await self._card(row) for row in store.waiting()]

    async def for_want(self, want_id: str) -> Optional[dict[str, Any]]:
        store = await self._snapshot()
        row = store.for_want(want_id)
        return await self._card(row) if row else None

    async def standing_noes(self) -> list[dict[str, Any]]:
        store = await self._snapshot()
        return store.standing_noes()

    async def untold(self) -> list[dict[str, Any]]:
        store = await self._snapshot()
        return store.untold()

    async def mark_told(self, event_ids: list[str], *, corr: str) -> None:
        await self.with_store(lambda store: store.mark_told(event_ids, corr=corr))

    async def open(self, **kwargs) -> dict[str, Any]:
        async def go(conn):
            store = await self._load(conn)
            await self._fill_sources(conn, store, kwargs.get("source_kind"), kwargs.get("source_ref"), kwargs.get("want_id"))
            row = store.open(**kwargs)
            await self._persist(conn, store)
            return row

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK_KEY)
                row = await go(conn)
        return await self._card(row)

    async def reply(self, ask_id: str, text: str) -> dict[str, Any]:
        row = await self.with_store(lambda store: store.reply(ask_id, text))
        return await self._card(row)

    async def decide(self, ask_id: str, *, decision: str, reason: Optional[str], enabled: bool = True) -> dict[str, Any]:
        row = await self.with_store(
            lambda store: store.decide(ask_id, decision=decision, reason=reason, enabled=enabled)
        )
        return await self._card(row)

    async def withdraw(self, ask_id: str, *, opened_corr: str, enabled: bool = True) -> dict[str, Any]:
        row = await self.with_store(lambda store: store.withdraw(ask_id, opened_corr=opened_corr, enabled=enabled))
        return await self._card(row)

    async def tick_clock(self, *, enabled: bool) -> None:
        await self.with_store(lambda store: store.tick_clock(enabled=enabled))

    async def _snapshot(self) -> MemoryStore:
        async with self.pool.acquire() as conn:
            return await self._load(conn)

    async def _load(self, conn) -> MemoryStore:
        store = MemoryStore()
        try:
            asks = await conn.fetch(f"SELECT {ASK_COLS} FROM orion_with_you")
            events = await conn.fetch(f"SELECT {EVENT_COLS} FROM orion_with_you_event ORDER BY at, event_id")
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"the with-you tables could not be read ({exc})") from exc
        for record in asks:
            row = _row(record)
            store.asks[row["ask_id"]] = row
        store.events = [_row(e) for e in events]
        return store

    async def _persist(self, conn, store: MemoryStore) -> None:
        # Unique pin index: at most one pin_held=true. Clear first so a pin move cannot collide mid-write.
        # Unchanged rows stay untouched: the minute tick loads both tables, and a no-op tick must not
        # rewrite the insert-only event rows.
        old_asks = {r["ask_id"]: _row(r) for r in await conn.fetch(f"SELECT {ASK_COLS} FROM orion_with_you")}
        old_events = {r["event_id"]: _row(r) for r in await conn.fetch(f"SELECT {EVENT_COLS} FROM orion_with_you_event")}
        ask_keys = [k.strip() for k in ASK_COLS.split(",")]
        changed_asks = [
            row for row in store.asks.values()
            if any(old_asks.get(row["ask_id"], {}).get(k) != row.get(k) for k in ask_keys)
        ]
        pin_moved = any(
            bool(old_asks.get(row["ask_id"], {}).get("pin_held")) != bool(row.get("pin_held"))
            for row in store.asks.values()
        )
        if pin_moved:
            await conn.execute("UPDATE orion_with_you SET pin_held = false WHERE pin_held = true")
            changed_asks = list(store.asks.values())
        for row in changed_asks:
            await conn.execute(
                """
                INSERT INTO orion_with_you (
                    ask_id, words, why_juniper, source_kind, source_ref, want_id, try_event_id, opened_corr, status,
                    reply_text, reply_at, pin_held, pin_clock_at, pin_lost_at, pin_stale_at, decision_reason, opened_at, answered_at
                ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)
                ON CONFLICT (ask_id) DO UPDATE SET
                    words = EXCLUDED.words, why_juniper = EXCLUDED.why_juniper, source_kind = EXCLUDED.source_kind,
                    source_ref = EXCLUDED.source_ref, want_id = EXCLUDED.want_id, try_event_id = EXCLUDED.try_event_id,
                    opened_corr = EXCLUDED.opened_corr, status = EXCLUDED.status, reply_text = EXCLUDED.reply_text,
                    reply_at = EXCLUDED.reply_at, pin_held = EXCLUDED.pin_held, pin_clock_at = EXCLUDED.pin_clock_at,
                    pin_lost_at = EXCLUDED.pin_lost_at, pin_stale_at = EXCLUDED.pin_stale_at,
                    decision_reason = EXCLUDED.decision_reason, opened_at = EXCLUDED.opened_at, answered_at = EXCLUDED.answered_at
                """,
                row["ask_id"], row["words"], row["why_juniper"], row["source_kind"], row["source_ref"],
                row.get("want_id"), row.get("try_event_id"), row["opened_corr"], row["status"],
                row.get("reply_text"), row.get("reply_at"), row["pin_held"], row.get("pin_clock_at"),
                row.get("pin_lost_at"), row.get("pin_stale_at"), row.get("decision_reason"),
                row["opened_at"], row.get("answered_at"),
            )
        for ev in store.events:
            old = old_events.get(ev["event_id"])
            if old is None:
                await conn.execute(
                    """
                    INSERT INTO orion_with_you_event (event_id, ask_id, act, decision, words, at, told_at, told_corr)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
                    """,
                    ev["event_id"], ev["ask_id"], ev["act"], ev.get("decision"), ev.get("words"), ev["at"],
                    ev.get("told_at"), ev.get("told_corr"),
                )
            elif old.get("told_at") != ev.get("told_at") or old.get("told_corr") != ev.get("told_corr"):
                await conn.execute(
                    "UPDATE orion_with_you_event SET told_at = $2, told_corr = $3 WHERE event_id = $1",
                    ev["event_id"], ev.get("told_at"), ev.get("told_corr"),
                )

    async def _fill_sources(self, conn, store: MemoryStore, kind: str, ref: str, want_id: Optional[str]) -> None:
        found, copied = await self._lookup_source(conn, kind, ref)
        if found:
            store.sources[(kind, ref)] = copied
        want = copied or want_id
        if want:
            try:
                rows = await conn.fetch(
                    "SELECT event_id, action, status, at, stored_at, expect, want_id FROM orion_want_event WHERE want_id = $1",
                    want,
                )
                store.want_events[want] = [dict(r) for r in rows]
            except Exception as exc:  # noqa: BLE001
                store.want_events_error = f"want events could not be read ({exc})"

    async def _lookup_source(self, conn, kind: str, ref: str) -> tuple[bool, Optional[str]]:
        try:
            if kind == "want":
                want_id = ref.split(":", 1)[1] if ref.startswith("want:") else ref
                row = await conn.fetchrow("SELECT want_id FROM orion_want_event WHERE want_id = $1 LIMIT 1", want_id)
                return (row is not None, want_id if row else None)
            if kind == "project":
                project_id = ref.split(":", 1)[1] if ref.startswith("project:") else ref
                row = await conn.fetchrow(
                    "SELECT project_id, from_want_id FROM orion_project WHERE project_id = $1", project_id)
                copied = None
                if row is not None:
                    copied = str(row["from_want_id"] or "").strip() or None
                return (row is not None, copied)
            if kind == "chat":
                corr = ref.split(":", 1)[1] if ref.startswith("chat:") else ref
                row = await conn.fetchrow(
                    "SELECT correlation_id FROM chat_history_log WHERE correlation_id = $1 LIMIT 1", corr)
                if row is not None:
                    return (True, None)
                # Chat history is written at turn end. The turn that is running now is still a real chat source.
                from orion.hub import live_turns

                if live_turns.lookup(corr, max_age_s=live_turns.LONGEST_TURN_S):
                    return (True, None)
                return (False, None)
            if kind == "other":
                named = ref.split(":", 1)[1] if ref.startswith("other:") else ref
                named = (named or "").strip()
                if not named:
                    return (False, None)
                row = await conn.fetchrow(
                    """
                    SELECT 1 AS ok FROM episode_memory_referent WHERE referent_key = $1
                    UNION ALL
                    SELECT 1 FROM temporal_self_event WHERE subject_ref = $1 OR event_id = $1
                    UNION ALL
                    SELECT 1 FROM grammar_acts WHERE act_id = $1
                    UNION ALL
                    SELECT 1 FROM episode_memory WHERE episode_id = $1
                    LIMIT 1
                    """,
                    named,
                )
                return (row is not None, None)
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"the source record could not be read ({exc})") from exc
        return (False, None)

    async def _card(self, row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        for key, value in list(out.items()):
            if hasattr(value, "isoformat"):
                out[key] = value.isoformat()
        want_id = row.get("want_id")
        unread = False
        events: list[dict[str, Any]] = []
        if want_id:
            try:
                async with self.pool.acquire() as conn:
                    fetched = await conn.fetch(
                        "SELECT event_id, action, status, at, stored_at FROM orion_want_event WHERE want_id = $1",
                        want_id,
                    )
                    events = [dict(r) for r in fetched]
            except Exception:
                unread = True
        state = try_state_now(want_id, events, unread=unread, try_event_id=row.get("try_event_id"))
        out["try_state"] = state
        out["try_open"] = None if state == "unread" else state == "open"
        if unread:
            out["try_unread"] = True
        elif want_id:
            closed = want_state_now(events)
            if closed:
                out["want_state"] = closed
        return out
