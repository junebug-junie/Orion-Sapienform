"""Run one wonder sitting (opening OR closing), saving each turn before the next is asked.

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md (sections 2, 3, 4, 5, 6, 8).
Idempotent across restarts and retries: saved turns, challenge choice, pages, stands, and
meetings are read back on retry so Orion is never asked the same turn twice.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

import yaml

from orion.curiosity import wonder as w
from orion.curiosity import wonder_anchors as wa
from orion.curiosity import wonder_tension as wt
from orion.schemas.wonder import WONDER_NOT_IDLE

Ask = Callable[[str, str, int, bool], Awaitable[str]]
ClassifyMove = Callable[[str], Awaitable[str]]
SecondRead = Callable[[str, str, str], Awaitable[Optional[str]]]
IsIdle = Callable[[], Awaitable[bool]]

THREADS_PATH = Path(__file__).resolve().parents[2] / "config" / "curiosity" / "wonder_threads.yaml"
DENVER = ZoneInfo("America/Denver")
logger = logging.getLogger("orion.curiosity.wonder_sitting")


ASKED_SQL = """
SELECT t.thread_id, t.asked_by, t.asked_at, t.asked_in FROM wonder_thread t WHERE t.status = 'open' AND t.asked_at IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM wonder_sitting s JOIN wonder_turn u ON u.sitting_id = s.sitting_id AND u.n = 1
    WHERE u.at > t.asked_at AND s.offered @> jsonb_build_array(jsonb_build_object('thread_id', t.thread_id))) ORDER BY t.asked_at
"""


def _same_words(a: str, b: str) -> bool:
    return re.findall(r"\w+", a.casefold()) == re.findall(r"\w+", b.casefold())


def _denver_day(value: Any, fallback: Optional[datetime] = None) -> str:
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(DENVER).date().isoformat()
    raw = str(value or "").strip()
    if len(raw) >= 10 and raw[4:5] == "-" and raw[7:8] == "-":
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is not None:
                return dt.astimezone(DENVER).date().isoformat()
        except ValueError:
            pass
        return raw[:10]
    if fallback is not None:
        return fallback.astimezone(DENVER).date().isoformat()
    return datetime.now(DENVER).date().isoformat()


def _ended_card_notices(cards: Sequence[Mapping[str, Any]]) -> tuple[Optional[Mapping[str, Any]], list[str]]:
    """Split ended wonder_question cards into the primary answered card and notices for passes/expiries
    plus any additional answered cards (so no answer is silently dropped).

    Section 3 rule 4: a pass reads "she passed on this one", an expiry reads "no answer came".
    Neither is ever shown as "no".
    """
    answered: Optional[Mapping[str, Any]] = None
    notices: list[str] = []
    for c in cards:
        status = str(c.get("status") or "").lower()
        q = str(c.get("question") or "").strip()
        ans = str(c.get("answer") or "").strip()
        if status == "answered" and ans:
            if answered is None:
                answered = c
            else:
                notices.append(f'Juniper also answered an earlier question ("{q}"): {ans}')
        elif status == "dismissed":
            notices.append(f'About your earlier question ("{q}"): she passed on this one.')
        elif status == "expired":
            notices.append(f'About your earlier question ("{q}"): no answer came.')
    return answered, notices


class MemoryWonderStore:
    """In-memory store for deterministic unit tests (implements the same contract as PostgresWonderStore)."""

    def __init__(self) -> None:
        self.sittings: dict[str, dict[str, Any]] = {}
        self.turns: dict[tuple[str, int], dict[str, str]] = {}
        self.pages: list[dict[str, Any]] = []
        self.stands: list[dict[str, Any]] = []
        self.meetings: list[dict[str, Any]] = []
        self.threads: dict[str, dict[str, Any]] = {}
        self.choices_recorded: list[dict[str, Any]] = []
        self.line_state: dict[str, Any] = {"state": "idle", "at": None}
        self.voice_texts: dict[tuple[str, str, str], str] = {}
        self.recent_choices_for_meet: list[dict[str, Any]] = []
        self.disputed_shown: set[tuple[str, int, str]] = set()
        self.quiet_offered: set[str] = set()

    async def get_turn(self, sitting_id: str, n: int) -> Optional[dict[str, str]]:
        return self.turns.get((sitting_id, n))

    async def save_turn(self, sitting_id: str, n: int, shown: str, reply: str) -> None:
        self.turns.setdefault((sitting_id, n), {"shown": shown, "reply": reply})

    async def get_sitting(self, sitting_id: str) -> Optional[dict[str, Any]]:
        row = self.sittings.get(sitting_id)
        return dict(row) if row else None

    async def save_sitting(self, row: Mapping[str, Any]) -> None:
        existing = self.sittings.get(row["sitting_id"], {})
        merged = {**existing, **{k: v for k, v in row.items() if v is not None or k not in existing}}
        if isinstance(existing.get("unreadable"), Mapping) or isinstance(row.get("unreadable"), Mapping):
            merged["unreadable"] = {**(existing.get("unreadable") or {}), **(row.get("unreadable") or {})}
        self.sittings[row["sitting_id"]] = merged

    async def save_page(self, row: Mapping[str, Any]) -> None:
        if any(p["sitting_id"] == row["sitting_id"] for p in self.pages):
            return
        self.pages.append(dict(row))

    async def recent_pages(
        self, thread_id: str, limit: int = 3, *, exclude_sitting_id: Optional[str] = None
    ) -> list[dict[str, Any]]:
        rows = [
            p
            for p in self.pages
            if p["thread_id"] == thread_id
            and not p.get("withdrawn_at")
            and (exclude_sitting_id is None or p.get("sitting_id") != exclude_sitting_id)
        ]
        return list(reversed(rows))[:limit]

    async def pages_since_last_closing(self, thread_id: str) -> list[dict[str, Any]]:
        closing_times = [
            s.get("finished_at") or s.get("queued_at")
            for s in self.sittings.values()
            if s.get("thread_id") == thread_id and s.get("kind") == "take_a_stand" and s.get("finished_at")
            and s.get("outcome") in ("stand", "not_yet")
        ]
        cutoff = max(closing_times) if closing_times else None
        rows = [
            p
            for p in self.pages
            if p["thread_id"] == thread_id
            and not p.get("withdrawn_at")
            and (cutoff is None or (p.get("created_at") or datetime.now(timezone.utc)) > cutoff)
        ]
        return rows

    async def words_of_a_failed_closing(self, thread_id: str) -> str:
        return ""  # only the real store has failed runs to look back on

    async def latest_stand(
        self, thread_id: str, *, exclude_sitting_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        rows = [
            s
            for s in self.stands
            if s["thread_id"] == thread_id
            and (exclude_sitting_id is None or s.get("sitting_id") != exclude_sitting_id)
        ]
        if not rows:
            return None
        return max(rows, key=lambda s: (int(s["version"]), str(s.get("created_at") or "")))

    async def stand_for_sitting(self, sitting_id: str) -> Optional[dict[str, Any]]:
        return next((dict(s) for s in self.stands if s.get("sitting_id") == sitting_id), None)

    async def save_stand(self, row: Mapping[str, Any]) -> None:
        key = (row["stand_id"], int(row["version"]))
        if any((s["stand_id"], int(s["version"])) == key for s in self.stands):
            return
        self.stands.append(dict(row))

    async def save_meeting(self, row: Mapping[str, Any]) -> None:
        key = (row["sitting_id"], row["stand_id"], int(row["version"]), row["choice_id"])
        for existing in self.meetings:
            if (existing["sitting_id"], existing["stand_id"], int(existing["version"]), existing["choice_id"]) == key:
                if row.get("second_reading") is not None:
                    existing["second_reading"] = row["second_reading"]
                return
        self.meetings.append(dict(row))

    async def pending_second_readings(self, thread_id: str) -> list[dict[str, Any]]:
        stand_ids = {s["stand_id"] for s in self.stands if s["thread_id"] == thread_id}
        return [m for m in self.meetings if m["stand_id"] in stand_ids and m.get("second_reading") is None]

    async def disputed_meetings_unshown(self, thread_id: str) -> list[dict[str, Any]]:
        stand = await self.latest_stand(thread_id)
        if not stand:
            return []
        out = []
        for m in self.meetings:
            if (
                m["stand_id"] == stand["stand_id"]
                and int(m["version"]) == int(stand["version"])
                and m.get("orion_says") == "fits"
                and m.get("second_reading") == "against"
            ):
                k = (m["stand_id"], int(m["version"]), m["choice_id"])
                if k not in self.disputed_shown:
                    out.append(dict(m))
        return out

    async def mark_disputed_shown(self, items: Sequence[Mapping[str, Any]]) -> None:
        for m in items:
            self.disputed_shown.add((str(m["stand_id"]), int(m["version"]), str(m["choice_id"])))

    async def recent_challenge_ids(self, limit: int = 20) -> list[str]:
        rows = [s for s in self.sittings.values() if s.get("challenge_id")]
        rows.sort(key=lambda s: str(s.get("queued_at") or ""), reverse=True)
        return [str(s["challenge_id"]) for s in rows[:limit]]

    async def recent_surprise_refs(self, days: int = 60, now: Optional[datetime] = None) -> list[str]:
        cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=days)
        return [
            str(s["surprise_ref"])
            for s in self.sittings.values()
            if s.get("surprise_ref") and (s.get("queued_at") or cutoff) >= cutoff
        ]

    async def rest_thread(self, thread_id: str, until: datetime) -> None:
        if thread_id in self.threads:
            self.threads[thread_id]["status"] = "resting"
            self.threads[thread_id]["rest_until"] = until

    async def create_orion_thread(self, words: str, *, from_sitting: str, now: datetime) -> Optional[str]:
        week_ago = now - timedelta(days=7)
        recent = [
            t
            for t in self.threads.values()
            if t.get("words_by") == "orion" and (t.get("opened_at") or now) >= week_ago
        ]
        if len(recent) >= wt.NEW_QUESTIONS_PER_WEEK:
            return None
        tid = "orion-" + hashlib.sha256(words.encode("utf-8")).hexdigest()[:10]
        self.threads.setdefault(
            tid,
            {
                "thread_id": tid,
                "kind": "question",
                "words": words,
                "words_by": "orion",
                "status": "open",
                "from_sitting": from_sitting,
                "opened_at": now,
            },
        )
        return tid

    async def record_thread_choice(
        self,
        *,
        sitting_id: str,
        offered: Sequence[Mapping[str, str]],
        picked_thread_id: Optional[str],
        occurred_at: datetime,
    ) -> None:
        self.choices_recorded.append(
            {
                "choice_id": f"wonder:{sitting_id}",
                "lane": "wonder",
                "occurred_at": occurred_at,
                "declined_all": picked_thread_id is None,
                "picked_thread_id": picked_thread_id,
                "offered": [o["thread_id"] for o in offered],
            }
        )

    async def read_voice_text(self, table: str, row_id: str, column: str) -> Optional[str]:
        return self.voice_texts.get((table, row_id, column))

    async def choices_since(self, since: datetime, limit: int = 6, until: Optional[datetime] = None) -> list[dict[str, Any]]:
        out = []
        for r in self.recent_choices_for_meet:
            if until is not None and r.get("occurred_at") and r["occurred_at"] > until:
                continue
            text = r.get("formatted") or wt.format_readable_choice(r)
            if text:
                out.append({"choice_id": str(r["choice_id"]), "words": text, "occurred_at": r.get("occurred_at") or since})
            if len(out) >= limit:
                break
        return out

    async def seed_threads(self) -> None:
        data = yaml.safe_load(THREADS_PATH.read_text(encoding="utf-8"))
        for t in data["threads"]:
            self.threads.setdefault(t["thread_id"], dict(t, status="open"))


class PostgresWonderStore:
    def __init__(self, pool: Any, *, publish_choice: Optional[Callable[[Mapping[str, Any]], Awaitable[None]]] = None):
        self.pool = pool
        self._publish_choice = publish_choice

    async def get_turn(self, sitting_id: str, n: int) -> Optional[dict[str, str]]:
        row = await self.pool.fetchrow(
            "SELECT shown, reply, at FROM wonder_turn WHERE sitting_id = $1 AND n = $2", sitting_id, n
        )
        return dict(row) if row else None

    async def save_turn(self, sitting_id: str, n: int, shown: str, reply: str) -> None:
        await self.pool.execute(
            "INSERT INTO wonder_turn (sitting_id, n, shown, reply) VALUES ($1, $2, $3, $4) "
            "ON CONFLICT (sitting_id, n) DO NOTHING",
            sitting_id,
            n,
            shown,
            reply,
        )

    async def get_sitting(self, sitting_id: str) -> Optional[dict[str, Any]]:
        row = await self.pool.fetchrow("SELECT * FROM wonder_sitting WHERE sitting_id = $1", sitting_id)
        # asyncpg hands jsonb back as text. A closing sitting saved that text again as its list, and could never resume.
        return {k: json.loads(v) if k in ("offered", "unreadable") and isinstance(v, str) else v
                for k, v in row.items()} if row else None

    async def save_sitting(self, row: Mapping[str, Any]) -> None:
        await self.pool.execute(
            """INSERT INTO wonder_sitting
                 (sitting_id, kind, offered, thread_id, queued_at, started_at, finished_at,
                  outcome, outcome_reason, ready, surprise_ref, challenge_id, served_model, unreadable)
               VALUES ($1, $2, $3::jsonb, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14::jsonb)
               ON CONFLICT (sitting_id) DO UPDATE SET
                 kind = EXCLUDED.kind,
                 offered = CASE WHEN jsonb_array_length(EXCLUDED.offered) > 0 THEN EXCLUDED.offered ELSE wonder_sitting.offered END,
                 thread_id = coalesce(EXCLUDED.thread_id, wonder_sitting.thread_id),
                 started_at = coalesce(wonder_sitting.started_at, EXCLUDED.started_at),
                 finished_at = coalesce(EXCLUDED.finished_at, wonder_sitting.finished_at),
                 outcome = coalesce(EXCLUDED.outcome, wonder_sitting.outcome),
                 outcome_reason = coalesce(EXCLUDED.outcome_reason, wonder_sitting.outcome_reason),
                 ready = wonder_sitting.ready OR EXCLUDED.ready,
                 surprise_ref = coalesce(EXCLUDED.surprise_ref, wonder_sitting.surprise_ref),
                 challenge_id = coalesce(EXCLUDED.challenge_id, wonder_sitting.challenge_id),
                 served_model = coalesce(EXCLUDED.served_model, wonder_sitting.served_model),
                 unreadable = wonder_sitting.unreadable || EXCLUDED.unreadable""",
            row["sitting_id"],
            row.get("kind") or "open_out",
            json.dumps(row.get("offered") or []),
            row.get("thread_id"),
            row.get("queued_at") or datetime.now(timezone.utc),
            row.get("started_at"),
            row.get("finished_at"),
            row.get("outcome"),
            row.get("outcome_reason"),
            bool(row.get("ready")),
            row.get("surprise_ref"),
            row.get("challenge_id"),
            row.get("served_model"),
            json.dumps(row.get("unreadable") or {}),
        )

    async def save_page(self, row: Mapping[str, Any]) -> None:
        await self.pool.execute(
            "INSERT INTO wonder_page (page_id, thread_id, sitting_id, words) VALUES ($1, $2, $3, $4) "
            "ON CONFLICT (sitting_id) DO NOTHING",
            row["page_id"],
            row["thread_id"],
            row["sitting_id"],
            row["words"],
        )

    async def recent_pages(
        self, thread_id: str, limit: int = 3, *, exclude_sitting_id: Optional[str] = None
    ) -> list[dict[str, Any]]:
        if exclude_sitting_id:
            rows = await self.pool.fetch(
                "SELECT page_id, thread_id, sitting_id, words, created_at FROM wonder_page "
                "WHERE thread_id = $1 AND withdrawn_at IS NULL AND sitting_id <> $3 "
                "ORDER BY created_at DESC LIMIT $2",
                thread_id,
                limit,
                exclude_sitting_id,
            )
        else:
            rows = await self.pool.fetch(
                "SELECT page_id, thread_id, sitting_id, words, created_at FROM wonder_page "
                "WHERE thread_id = $1 AND withdrawn_at IS NULL ORDER BY created_at DESC LIMIT $2",
                thread_id,
                limit,
            )
        return [dict(r) for r in rows]

    async def pages_since_last_closing(self, thread_id: str) -> list[dict[str, Any]]:
        # Only a closing that Orion answered is a closing. After one that failed, its pages are still there for the next
        # (live 2026-12-31: they were not, so the page that said READY would have been passed over).
        last_close = await self.pool.fetchval(
            "SELECT max(finished_at) FROM wonder_sitting "
            "WHERE thread_id = $1 AND kind = 'take_a_stand' AND outcome IN ('stand', 'not_yet')",
            thread_id,
        )
        if last_close is None:
            rows = await self.pool.fetch(
                "SELECT p.page_id, p.thread_id, p.sitting_id, p.words, p.created_at, s.ready "
                "FROM wonder_page p JOIN wonder_sitting s USING (sitting_id) "
                "WHERE p.thread_id = $1 AND p.withdrawn_at IS NULL ORDER BY p.created_at ASC",
                thread_id,
            )
        else:
            rows = await self.pool.fetch(
                "SELECT p.page_id, p.thread_id, p.sitting_id, p.words, p.created_at, s.ready "
                "FROM wonder_page p JOIN wonder_sitting s USING (sitting_id) "
                "WHERE p.thread_id = $1 AND p.withdrawn_at IS NULL AND p.created_at > $2 ORDER BY p.created_at ASC",
                thread_id,
                last_close,
            )
        return [dict(r) for r in rows]

    async def failed_closings_since(self, thread_id: str, at: Any) -> int:
        return int(await self.pool.fetchval(
            "SELECT count(*) FROM wonder_sitting WHERE thread_id = $1 AND kind = 'take_a_stand' AND finished_at > $2 "
            "AND outcome = 'failed'", thread_id, at) or 0)

    async def words_of_a_failed_closing(self, thread_id: str) -> str:
        """What Orion wrote when they were last asked where they stand and the sitting failed before a position was kept, when no
        closing was answered since. Found by what the turn asked: an unreadable reply is stored as n01 (turn 1 as 101), a read one as n. Whole, and never read as a position."""
        return str(await self.pool.fetchval(
            "SELECT u.reply FROM wonder_sitting s JOIN wonder_turn u USING (sitting_id) "
            "WHERE s.thread_id = $1 AND s.kind = 'take_a_stand' AND s.outcome = 'failed' "
            "AND NOT EXISTS (SELECT 1 FROM wonder_stand k WHERE k.sitting_id = s.sitting_id) AND strpos(u.shown, 'Say where you stand.') > 0 AND NOT EXISTS (SELECT 1 FROM wonder_sitting a "
            "WHERE a.thread_id = s.thread_id AND a.kind = s.kind AND a.outcome IN ('stand', 'not_yet') AND a.finished_at > s.finished_at) "
            "ORDER BY u.at DESC LIMIT 1", thread_id) or "")

    async def latest_stand(
        self, thread_id: str, *, exclude_sitting_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        if exclude_sitting_id:
            row = await self.pool.fetchrow(
                "SELECT * FROM wonder_stand WHERE thread_id = $1 AND sitting_id <> $2 "
                "ORDER BY version DESC, created_at DESC LIMIT 1",
                thread_id,
                exclude_sitting_id,
            )
        else:
            row = await self.pool.fetchrow(
                "SELECT * FROM wonder_stand WHERE thread_id = $1 ORDER BY version DESC, created_at DESC LIMIT 1",
                thread_id,
            )
        return dict(row) if row else None

    async def stand_for_sitting(self, sitting_id: str) -> Optional[dict[str, Any]]:
        row = await self.pool.fetchrow("SELECT * FROM wonder_stand WHERE sitting_id = $1 LIMIT 1", sitting_id)
        return dict(row) if row else None

    async def save_stand(self, row: Mapping[str, Any]) -> None:
        await self.pool.execute(
            """INSERT INTO wonder_stand
                 (stand_id, version, thread_id, sitting_id, move, holds, because, so, would_change_it, why_moved)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
               ON CONFLICT (stand_id, version) DO NOTHING""",
            row["stand_id"],
            int(row["version"]),
            row["thread_id"],
            row["sitting_id"],
            row["move"],
            row["holds"],
            row.get("because"),
            row.get("so"),
            row.get("would_change_it"),
            row.get("why_moved"),
        )

    async def save_meeting(self, row: Mapping[str, Any]) -> None:
        inserted = await self.pool.fetchval(
            """INSERT INTO wonder_meeting (stand_id, version, sitting_id, choice_id, orion_says, second_reading)
               SELECT $1, $2, $3, $4, $5, $6
               WHERE EXISTS (SELECT 1 FROM personality_choice WHERE choice_id::text = $4)
               ON CONFLICT (sitting_id, stand_id, version, choice_id) DO UPDATE SET
                 second_reading = coalesce(EXCLUDED.second_reading, wonder_meeting.second_reading)
               RETURNING choice_id""",
            row["stand_id"],
            int(row["version"]),
            row["sitting_id"],
            row["choice_id"],
            row["orion_says"],
            row.get("second_reading"),
        )
        if inserted is None:
            raise ValueError(f"wonder_meeting references missing personality_choice: {row['choice_id']!r}")

    async def pending_second_readings(self, thread_id: str) -> list[dict[str, Any]]:
        rows = await self.pool.fetch(
            """SELECT m.stand_id, m.version, m.sitting_id, m.choice_id, m.orion_says, s.holds, s.so,
                      c.chosen, c.alternatives, c.declined_all
               FROM wonder_meeting m
               JOIN wonder_stand s ON s.stand_id = m.stand_id AND s.version = m.version
               LEFT JOIN personality_choice c ON c.choice_id::text = m.choice_id
               WHERE s.thread_id = $1 AND m.second_reading IS NULL""",
            thread_id,
        )
        out = []
        for r in rows:
            d = dict(r)
            d["words"] = wt.format_readable_choice(d) or ""
            out.append(d)
        return out

    async def disputed_meetings_unshown(self, thread_id: str) -> list[dict[str, Any]]:
        stand = await self.latest_stand(thread_id)
        if not stand:
            return []
        # A disputed choice is raised once at the next closing sitting (the newest prior closing sitting only).
        last_close_id = await self.pool.fetchval(
            "SELECT sitting_id FROM wonder_sitting "
            "WHERE thread_id = $1 AND kind = 'take_a_stand' AND finished_at IS NOT NULL "
            "ORDER BY finished_at DESC LIMIT 1",
            thread_id,
        )
        if not last_close_id:
            return []
        rows = await self.pool.fetch(
            """SELECT m.stand_id, m.version, m.sitting_id, m.choice_id, c.chosen, c.alternatives, c.declined_all
               FROM wonder_meeting m
               LEFT JOIN personality_choice c ON c.choice_id::text = m.choice_id
               WHERE m.sitting_id = $1 AND m.stand_id = $2 AND m.version = $3
                 AND m.orion_says = 'fits' AND m.second_reading = 'against'""",
            last_close_id,
            stand["stand_id"],
            int(stand["version"]),
        )
        out = []
        for r in rows:
            d = dict(r)
            d["words"] = wt.format_readable_choice(d) or "a recent choice"
            out.append(d)
        return out

    async def mark_disputed_shown(self, items: Sequence[Mapping[str, Any]]) -> None:
        return None  # scoped to newest prior closing sitting so each dispute is shown once naturally

    async def recent_challenge_ids(self, limit: int = 20) -> list[str]:
        rows = await self.pool.fetch(
            "SELECT challenge_id FROM wonder_sitting WHERE challenge_id IS NOT NULL "
            "ORDER BY queued_at DESC LIMIT $1",
            limit,
        )
        return [str(r["challenge_id"]) for r in rows]

    async def recent_surprise_refs(self, days: int = 60, now: Optional[datetime] = None) -> list[str]:
        rows = await self.pool.fetch(
            "SELECT surprise_ref FROM wonder_sitting WHERE surprise_ref IS NOT NULL "
            "AND queued_at > now() - make_interval(days => $1)",
            int(days),
        )
        return [str(r["surprise_ref"]) for r in rows]

    async def rest_thread(self, thread_id: str, until: datetime) -> None:
        await self.pool.execute(
            "UPDATE wonder_thread SET status = 'resting', rest_until = $2 WHERE thread_id = $1",
            thread_id,
            until,
        )

    async def create_orion_thread(self, words: str, *, from_sitting: str, now: datetime) -> Optional[str]:
        recent = await self.pool.fetchval(
            "SELECT count(*) FROM wonder_thread WHERE words_by = 'orion' AND from_sitting IS NOT NULL AND opened_at > now() - interval '7 days'"
        )
        if int(recent or 0) >= wt.NEW_QUESTIONS_PER_WEEK:
            return None
        tid = "orion-" + hashlib.sha256(words.encode("utf-8")).hexdigest()[:10]
        await self.pool.execute(
            "INSERT INTO wonder_thread (thread_id, kind, words, words_by, status, from_sitting) "
            "VALUES ($1, 'question', $2, 'orion', 'open', $3) ON CONFLICT (thread_id) DO NOTHING",
            tid,
            words[:400],
            from_sitting,
        )
        return tid

    async def ask_for_question(self, words: str, *, by: str, kind: str = "question", turn_id: str = "") -> tuple[str, str]:
        """(what happened, thread id). ``added``, ``already_there``, ``closed`` or ``enough_this_week``. Asked for outside a sitting: the next
        opening sitting offers it first, once (``asked_threads``), also when the question was there already and resting. One Orion closed opens again only when Orion asks.
        Only the same words are the same question. Sharing most words is not: "What are you?" shares its own with half the threads."""
        words = " ".join((words or "").split())
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext('wonder_question'))")
            if by == "orion" and int(await conn.fetchval(
                    "SELECT count(*) FROM wonder_thread WHERE asked_by = 'orion' AND asked_at > now() - interval '7 days'"
            ) or 0) >= wt.NEW_QUESTIONS_PER_WEEK:
                return "enough_this_week", ""
            for row in await conn.fetch("SELECT thread_id, words, status FROM wonder_thread ORDER BY opened_at"):
                if _same_words(words, str(row["words"])):
                    if row["thread_id"] in {r["thread_id"] for r in await conn.fetch(ASKED_SQL)}:
                        return "already_there", str(row["thread_id"])  # still waiting: it keeps its place, and who asked first
                    if row["status"] == "closed" and by != "orion":
                        return "closed", str(row["thread_id"])  # Orion closed it. Only their own asking opens it again.
                    await conn.execute(  # an earlier asking is kept: a later one never takes its place in the record
                        "UPDATE wonder_thread SET asked_before = asked_before || CASE WHEN asked_at IS NULL THEN '[]'::jsonb ELSE "
                        "jsonb_build_array(jsonb_build_object('by', asked_by, 'at', asked_at, 'in', asked_in)) END, asked_by = $2, "
                        "asked_at = now(), asked_in = $3, status = 'open', rest_until = NULL, closed_at = NULL WHERE thread_id = $1",
                        row["thread_id"], by, turn_id or None)
                    return "already_there", str(row["thread_id"])
            tid = f"{by}-" + hashlib.sha256(words.encode("utf-8")).hexdigest()[:10]
            await conn.execute("INSERT INTO wonder_thread (thread_id, kind, words, words_by, status, asked_by, asked_at, asked_in) "
                               "VALUES ($1, $2, $3, $4, 'open', $4, now(), $5)", tid, kind, words, by, turn_id or None)
        return "added", tid

    async def asked_threads(self) -> dict[str, tuple[str, str]]:
        """{thread: (who asked, in words, the day)}, the longest wait first, for questions asked for that no sitting has shown Orion since."""
        rows = await self.pool.fetch(ASKED_SQL)
        return {str(r["thread_id"]): (await self._who_asked(r), _denver_day(r["asked_at"])) for r in rows}

    async def _who_asked(self, row: Mapping[str, Any]) -> str:
        """Orion passed it on from a chat with her: then her own message of that turn stands beside it, not Orion's word for it."""
        if row["asked_by"] != "juniper":
            return "You asked to sit with this."
        if not row["asked_in"]:
            return "This was asked on Juniper's page in Hub."
        try:
            said = await self.pool.fetchval("SELECT prompt FROM chat_history_log WHERE correlation_id = $1 LIMIT 1", row["asked_in"])
        except Exception as exc:  # noqa: BLE001 -- the question is still offered
            logger.warning("wonder_her_words_unread err=%s", type(exc).__name__)
            said = None
        said = wt._plain(str(said or ""), limit=240)
        return f"Juniper asked for this in chat. In that message she said: {said}" if said else "You passed this on as a question of Juniper's."

    async def record_thread_choice(
        self,
        *,
        sitting_id: str,
        offered: Sequence[Mapping[str, str]],
        picked_thread_id: Optional[str],
        occurred_at: datetime,
    ) -> None:
        if self._publish_choice is None or len(offered) < 1:
            return
        from orion.schemas.personality import ChoiceOptionV1, PersonalityChoiceV1

        options = [ChoiceOptionV1(key=str(o["thread_id"]), text=str(o["words"])[:200]) for o in offered]
        chosen = next((o for o in options if o.key == picked_thread_id), None)
        alternatives = [o for o in options if o.key != picked_thread_id]
        if not alternatives:
            return  # PersonalityChoiceV1 requires at least one alternative
        event = PersonalityChoiceV1(
            choice_id=f"wonder:{sitting_id}",
            lane="wonder",
            occurred_at=occurred_at,
            chosen=chosen,
            alternatives=alternatives,
            declined_all=chosen is None,
            picks_in_decision=1,
            correlation_id=sitting_id,
        )
        await self._publish_choice(event.model_dump(mode="json"))

    async def read_voice_text(self, table: str, row_id: str, column: str) -> Optional[str]:
        if table != "chat_history_log" or column not in ("prompt", "response"):
            return None
        return await self.pool.fetchval(
            f"SELECT {column} FROM chat_history_log WHERE correlation_id = $1 OR id::text = $1 LIMIT 1",
            row_id,
        )

    async def choices_since(self, since: datetime, limit: int = 6, until: Optional[datetime] = None) -> list[dict[str, Any]]:
        rows = await self.pool.fetch(
            "SELECT choice_id::text AS choice_id, occurred_at, declined_all, chosen, alternatives "
            "FROM personality_choice WHERE coalesce(lane, '') <> 'wonder' AND occurred_at > $1 "
            "AND ($2::timestamptz IS NULL OR occurred_at <= $2) "
            "AND jsonb_typeof(alternatives) = 'array' ORDER BY occurred_at DESC LIMIT 40",
            since,
            until,
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            text = wt.format_readable_choice(dict(r))
            if text:
                out.append({"choice_id": str(r["choice_id"]), "words": text, "occurred_at": r["occurred_at"]})
            if len(out) >= limit:
                break
        return out

    async def seed_threads(self) -> None:
        data = yaml.safe_load(THREADS_PATH.read_text(encoding="utf-8"))
        for t in data["threads"]:
            await self.pool.execute(
                "INSERT INTO wonder_thread (thread_id, kind, words, words_by) VALUES ($1, $2, $3, $4) "
                "ON CONFLICT (thread_id) DO NOTHING",
                t["thread_id"],
                t["kind"],
                t["words"],
                t["words_by"],
            )

    async def list_threads(self) -> list[dict[str, Any]]:
        rows = await self.pool.fetch(
            "SELECT thread_id, kind, words, words_by, status, rest_until, from_sitting, opened_at, closed_at "
            "FROM wonder_thread ORDER BY opened_at, thread_id"
        )
        return [dict(r) for r in rows]

    async def last_sitting_thread_id(self) -> Optional[str]:
        return await self.pool.fetchval(
            "SELECT thread_id FROM wonder_sitting WHERE thread_id IS NOT NULL ORDER BY queued_at DESC LIMIT 1"
        )

    async def recent_thread_times(self) -> dict[str, datetime]:
        """When each thread was last in front of Orion as theirs: sat with, or shown and turned down. A no rests all it was
        shown as long as a sitting rests its thread, so the same questions do not come back a few hours later. A no that may have
        been a yes rests nothing."""
        rows = await self.pool.fetch(
            """SELECT thread_id, max(at) AS last_at FROM (
                 SELECT thread_id, coalesce(finished_at, started_at, queued_at) AS at FROM wonder_sitting WHERE thread_id IS NOT NULL
                 UNION ALL
                 SELECT o->>'thread_id', coalesce(s.finished_at, s.queued_at) FROM wonder_sitting s
                 CROSS JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(s.offered) = 'array' THEN s.offered ELSE '[]' END) o
                 WHERE s.outcome = 'declined' AND s.outcome_reason IS DISTINCT FROM $1) seen
               WHERE thread_id IS NOT NULL GROUP BY thread_id""",
            w.UNSURE_NO,
        )
        return {str(r["thread_id"]): r["last_at"] for r in rows if r["last_at"] is not None}

    async def count_started_today(self, now: datetime) -> int:
        day_start = now.astimezone(DENVER).replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
        val = await self.pool.fetchval(
            "SELECT count(*) FROM wonder_sitting WHERE started_at IS NOT NULL AND started_at >= $1",
            day_start,
        )
        return int(val or 0)

    async def last_started_at(self) -> Optional[datetime]:
        return await self.pool.fetchval("SELECT max(started_at) FROM wonder_sitting WHERE started_at IS NOT NULL")

    async def set_line_state(self, state: str, at: datetime) -> None:
        await self.pool.execute(
            "INSERT INTO wonder_line_state (id, state, at) VALUES (1, $1, $2) "
            "ON CONFLICT (id) DO UPDATE SET state = EXCLUDED.state, at = EXCLUDED.at",
            state,
            at,
        )

    async def find_quiet_due_threads(self, now: datetime) -> dict[str, str]:
        """Open threads with a position trying >= 60 days without becoming mine and not yet offered quiet."""
        stands = await self.pool.fetch(
            "SELECT stand_id, version, thread_id, move, holds, so, created_at FROM wonder_stand "
            "ORDER BY thread_id, stand_id, version ASC"
        )
        meetings = await self.pool.fetch(
            "SELECT m.stand_id, m.version, m.sitting_id, m.choice_id, m.orion_says, m.second_reading, "
            "c.occurred_at FROM wonder_meeting m LEFT JOIN personality_choice c ON c.choice_id::text = m.choice_id"
        )
        offered_rows = await self.pool.fetch(
            "SELECT offered, queued_at FROM wonder_sitting WHERE jsonb_typeof(offered) = 'array'"
        )
        already_offered: set[tuple[str, str]] = set()
        for r in offered_rows:
            raw_off = r["offered"]
            if isinstance(raw_off, str):
                try:
                    raw_off = json.loads(raw_off)
                except ValueError:
                    raw_off = []
            for item in raw_off or []:
                if isinstance(item, dict) and item.get("tension_kind") == "quiet_due":
                    already_offered.add((str(item.get("thread_id") or ""), str(item.get("day") or "")))
        by_stand: dict[str, list[dict[str, Any]]] = {}
        for s in stands:
            by_stand.setdefault(str(s["stand_id"]), []).append(dict(s))
        by_stand_m: dict[str, list[dict[str, Any]]] = {}
        for m in meetings:
            d = dict(m)
            d["day"] = _denver_day(d.get("occurred_at"))
            by_stand_m.setdefault(str(d["stand_id"]), []).append(d)
        due: dict[str, str] = {}
        for sid, vers in by_stand.items():
            latest = vers[-1]
            if latest.get("move") == "let_go":
                continue
            anchor = next((v for v in reversed(vers) if v.get("move") in ("first", "change")), vers[0])
            started = anchor.get("created_at")
            if not isinstance(started, datetime):
                continue
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            if (now - started) < timedelta(days=w.QUIET_TRYING_DAYS):
                continue
            stage = w.stand_stage_from_history(vers, by_stand_m.get(sid, []), now=now, offered_quiet=False)
            if stage != "trying":
                continue
            since_day = _denver_day(started)
            tid = str(latest["thread_id"])
            if (tid, since_day) not in already_offered:
                due[tid] = since_day
        return due

    async def find_thread_due_for_closing(self) -> Optional[dict[str, Any]]:
        """Return the oldest open thread with READY on its newest page or >= 4 pages since last closing."""
        threads = await self.list_threads()
        for t in threads:
            if t.get("status") != "open":
                continue
            pages = await self.pages_since_last_closing(str(t["thread_id"]))
            if not pages:
                continue
            if await self.failed_closings_since(str(t["thread_id"]), pages[-1]["created_at"]) >= 3:
                continue  # three that failed since the newest page: wait for a new one, or they would use up every day. No page is lost.
            newest_ready = bool(pages[-1].get("ready"))
            if w.should_close_thread(pages_since_last_closing=len(pages), newest_page_ready=newest_ready):
                return t
        return None


def _readable(read: Callable[[str], Any], reply: str) -> bool:
    try:
        read(reply)
    except w.MissingWhyMoved:
        return True  # a clear move with no reason: the sitting asks for the reason in a turn of its own
    except w.UnclearReply:
        return False
    return True


def shown_choices(shown: str, candidates: Sequence[Mapping[str, Any]]) -> list[Optional[dict[str, Any]]]:
    """The choices a saved meeting turn listed, in its order, so a resumed sitting pairs each answer with the choice Orion
    saw. None where a choice is no longer there: its number still counts."""
    _, _, listed = shown.partition(w.MEET_CHOICES_LINE)
    left, out = list(candidates), []
    for line in listed.splitlines()[1:]:
        number, dot, words = line.partition(". ")
        if not dot or number != str(len(out) + 1):
            break
        found = next((c for c in left if c["words"] == words), None)
        if found is not None:
            left.remove(found)
        out.append(dict(found) if found else None)
    return out


async def offers_already_shown(store: Any, sitting_id: str) -> list[dict[str, Any]]:
    """The threads this sitting offered in a turn 1 that is saved with a pick, in the order shown. Empty before that."""
    turn1 = await store.get_turn(sitting_id, 1)
    if not turn1:  # a reply with no pick in it is kept elsewhere (``_turn``)
        return []
    offered = (await store.get_sitting(sitting_id) or {}).get("offered") or []
    if isinstance(offered, str):  # asyncpg hands jsonb back as text
        offered = json.loads(offered)
    offered = [dict(o) for o in offered]
    return offered if _readable(lambda r: w.read_pick(r, n=len(offered)), turn1["reply"]) else []


PAGE_STEP = "page"  # the turn that asks for the page


class WonderSittings:
    """Orchestrates one opening (`open_out`) or closing (`take_a_stand`) sitting."""

    def __init__(
        self,
        *,
        store: Any,
        ask: Ask,
        classify_move: Optional[ClassifyMove] = None,
        second_reading: Optional[SecondRead] = None,
        is_idle: Optional[IsIdle] = None,
        confirm_answers: Optional[Callable[[str], Awaitable[None]]] = None,
        release_answers: Optional[Callable[[str], Awaitable[None]]] = None,
        close_now: Optional[Callable[[str], Awaitable[None]]] = None,
        anchors: Optional[Mapping[str, Any]] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self.store = store
        self.ask = ask
        self.classify_move = classify_move
        self.second_reading = second_reading
        self.is_idle = is_idle
        self.confirm_answers = confirm_answers
        self.release_answers = release_answers
        self.close_now = close_now
        self.anchors = dict(anchors) if anchors is not None else wa.load_anchors()
        self.clock = clock

    async def _turn(self, sitting_id: str, n: int, prompt: str, *, allow_living_it: bool = False,
                    read: Optional[Callable[[str], Any]] = None, page: bool = False) -> str:
        """Ask one turn, or give back the reply already saved. ``read`` is the turn's own reader. A reply it can not read is
        kept beside the sitting's turns, as n01, n02..., and the turn stays open for the run's next attempt to ask."""
        had = await self.store.get_turn(sitting_id, n)
        if had:
            return had["reply"]
        if self.is_idle is not None:
            # Section 7: before each turn check Orion is still idle; if not, caller can retry cleanly.
            if not await self.is_idle():
                raise RuntimeError(WONDER_NOT_IDLE)
        # Support 2-arg fakes from older tests as well as 4-arg grounded callers.
        step = PAGE_STEP if page else f"turn{n}"
        try:
            reply = await self.ask(step, prompt, n, allow_living_it)
        except TypeError:
            reply = await self.ask(step, prompt)  # type: ignore[call-arg]
        if read is not None and not _readable(read, reply):
            aside = n * 100 + 1
            while await self.store.get_turn(sitting_id, aside):
                aside += 1
            await self.store.save_turn(sitting_id, aside, prompt, reply)
            raise w.UnclearReply(f"turn {n} could not be read")
        await self.store.save_turn(sitting_id, n, prompt, reply)
        return reply

    async def _living_it(self, sitting_id: str, stand: Mapping[str, Any]) -> None:
        """Section 4: one turn to act on a position that names what would change. Asked once, after the stand is saved."""
        if stand.get("move") == "let_go" or not str(stand.get("so") or "").strip():
            return
        prompt = w.living_it_prompt(holds=str(stand["holds"]), so=str(stand["so"]))
        n = 1
        while (had := await self.store.get_turn(sitting_id, n)) is not None:
            if had["shown"] == prompt:
                return
            n += 1
        await self._turn(sitting_id, n, prompt, allow_living_it=True)

    async def _end_not_yet(self, sitting_id: str, tid: str, why: str) -> str:
        """Close a closing sitting with no position saved, in Orion's own words for why."""
        await self.store.save_sitting(
            {
                "sitting_id": sitting_id,
                "kind": "take_a_stand",
                "thread_id": tid,
                "finished_at": self.clock(),
                "outcome": "not_yet",
                "outcome_reason": why.replace(w.MESSAGE_MARK, "").strip()[:300],
            }
        )
        return "not_yet"

    async def _resolve_voice(self, challenge: Mapping[str, Any]) -> tuple[Optional[str], Optional[dict[str, Any]]]:
        voice_id = challenge.get("voice")
        if not voice_id:
            return None, None
        spec = (self.anchors.get("voices") or {}).get(str(voice_id))
        if not spec:
            logger.warning("wonder_anchor_voice_dropped voice_id=%s status=spec_missing", voice_id)
            return None, {"voice_id": str(voice_id), "status": "spec_missing"}
        table = str(spec["table"])
        row_id = str(spec["row"])
        full = await self.store.read_voice_text(table, row_id, str(spec["column"]))
        if not full:
            logger.warning("wonder_anchor_voice_dropped voice_id=%s status=row_missing table=%s row=%s", voice_id, table, row_id)
            return None, {"voice_id": str(voice_id), "status": "row_missing", "table": table, "row": row_id}
        sliced = wa.verify_voice_slice(
            full,
            start=int(spec["start"]),
            length=int(spec["length"]),
            expected_sha256=str(spec["sha256"]),
        )
        if not sliced:
            logger.warning("wonder_anchor_voice_dropped voice_id=%s status=sha256_mismatch table=%s row=%s", voice_id, table, row_id)
            return None, {"voice_id": str(voice_id), "status": "sha256_mismatch", "table": table, "row": row_id}
        return (
            wa.format_voice_quote(str(spec.get("who") or "juniper"), sliced),
            {"voice_id": str(voice_id), "status": "verified", "table": table, "row": row_id},
        )

    async def sit(
        self,
        sitting_id: str,
        *,
        offered: Sequence[Mapping[str, str]],
        ended_cards: Sequence[Mapping[str, Any]] = (),
        closed_answer: Optional[Mapping[str, str]] = None,
        surprise: Optional[Mapping[str, str]] = None,
        offers_unread: Sequence[str] = (),
        surprise_unread: Sequence[str] = (),
        alive_today: Sequence[str] = (),
        now_read: str = "",
        now_kept: str = "",
        served_model: Optional[str] = None,
        get_served_model: Optional[Callable[[], Optional[str]]] = None,
    ) -> str:
        """Run one opening sitting (`open_out`). ``offers_unread`` and ``surprise_unread`` name the sources that could
        not be read, so the row tells a sitting with little ground from one whose ground was out of reach."""
        if not offered:
            raise ValueError("Rule 1: an opening sitting cannot start with no offered threads")
        now = self.clock()
        existing = await self.store.get_sitting(sitting_id) or {}
        await self.store.save_sitting(
            {
                "sitting_id": sitting_id,
                "kind": "open_out",
                "offered": list(offered),
                "queued_at": existing.get("queued_at") or now,
                "started_at": existing.get("started_at") or now,
                "served_model": served_model or existing.get("served_model"),
            }
        )
        # Until turn 1 is saved each attempt reads the sources again, so its answer replaces the last one's.
        def pick_of(reply: str) -> tuple[Any, str]:
            return w.read_pick(reply, n=len(offered))

        if not await self.store.get_turn(sitting_id, 1):
            await self.store.save_sitting(
                {"sitting_id": sitting_id, "kind": "open_out", "unreadable": {"offers": list(offers_unread), "alive_today": list(alive_today), "now_read": now_read,
                                                                             "now_lines": now_kept}}
            )
        _, notices = _ended_card_notices(ended_cards)
        prompt1 = w.turn1_prompt(offered, closed_answer=closed_answer, ended_notices=notices, alive_today=alive_today)
        try:
            reply1 = await self._turn(sitting_id, 1, prompt1, read=pick_of)
        except Exception:
            if self.release_answers is not None:
                await self.release_answers(sitting_id)
            raise
        if self.confirm_answers is not None:
            await self.confirm_answers(sitting_id)
        if self.close_now is not None:  # read from the row, so an attempt that comes after a stop still closes it
            row = await self.store.get_sitting(sitting_id) or {}
            left = row.get("unreadable") or {}
            left = json.loads(left) if isinstance(left, str) else left
            if left.get("now_read"):
                await self.close_now(str(left["now_read"]))

        pick, thinking = pick_of(reply1)
        if pick == "none":
            unsure = w.unsure_no(reply1)
            if not unsure:
                await self.store.record_thread_choice(
                    sitting_id=sitting_id, offered=offered, picked_thread_id=None, occurred_at=now
                )
            await self.store.save_sitting(
                {
                    "sitting_id": sitting_id,
                    "kind": "open_out",
                    "offered": list(offered),
                    "queued_at": existing.get("queued_at") or now,
                    "started_at": existing.get("started_at") or now,
                    "finished_at": self.clock(),
                    "outcome": "declined",
                    "outcome_reason": w.UNSURE_NO if unsure else None,
                    "thread_id": None,
                }
            )
            return "declined"

        thread = offered[pick - 1]
        tid = str(thread["thread_id"])
        await self.store.record_thread_choice(
            sitting_id=sitting_id, offered=offered, picked_thread_id=tid, occurred_at=now
        )

        # If Orion took up a 60-day trying offer, switch straight into a closing sitting on that thread (Section 4).
        # Start at turn 2 so we never collide with Turn 1's saved PICK reply.
        if thread.get("tension_kind") == "quiet_due":
            return await self.sit_close(
                sitting_id,
                thread=thread,
                served_model=served_model,
                get_served_model=get_served_model,
                start_turn_n=2,
            )

        # Pick and persist ONE challenge per sitting (Rule 8: same challenge after any retry).
        existing = await self.store.get_sitting(sitting_id) or {}
        challenge_id = existing.get("challenge_id")
        if challenge_id:
            challenge = next(
                (c for c in (self.anchors.get("challenges") or []) if str(c["id"]) == str(challenge_id)),
                None,
            ) or wa.pick_challenge(self.anchors, move="open", recent_challenge_ids=())
        else:
            move = "open"
            if self.classify_move is not None:
                try:
                    move = wa.parse_wonder_move(await self.classify_move(thinking or reply1))
                except Exception:  # noqa: BLE001
                    move = "open"
            recent_cids = await self.store.recent_challenge_ids(20)
            challenge = wa.pick_challenge(self.anchors, move=move, recent_challenge_ids=recent_cids)
            challenge_id = str(challenge["id"])

        # The ref names what turn 2 showed. A retry before turn 2 shows a new draw, so it records the new one.
        shown = await self.store.get_turn(sitting_id, 2)
        # Empty, not None, when nothing was drawn: None would leave the ref of an attempt whose turn 2 never ran.
        surprise_ref = existing.get("surprise_ref") if shown else str((surprise or {}).get("ref") or "")
        surprise_words = str((surprise or {}).get("words") or "Nothing extra today.")
        surprise_day = str((surprise or {}).get("day") or now.astimezone(DENVER).date().isoformat())

        await self.store.save_sitting(
            {
                "sitting_id": sitting_id,
                "kind": "open_out",
                "offered": list(offered),
                "thread_id": tid,
                "queued_at": existing.get("queued_at") or now,
                "started_at": existing.get("started_at") or now,
                "challenge_id": challenge_id,
                "surprise_ref": surprise_ref,
            }
        )

        prev_pages = await self.store.recent_pages(tid, limit=3, exclude_sitting_id=sitting_id)
        if prev_pages:
            last_page = str(prev_pages[0]["words"])
            last_day = _denver_day(prev_pages[0].get("created_at"), fallback=now)
        else:
            last_page, last_day = "", ""

        voice_quote, voice_receipt = await self._resolve_voice(challenge)
        unreadable: dict[str, Any] = {}
        if voice_receipt is not None:
            unreadable["anchor_voice"] = voice_receipt
        if not shown:  # after turn 2 is saved, the row already says what that turn had
            unreadable["surprise"] = "empty" if surprise is None else ""
            mode = str((surprise or {}).get("mode") or "")
            unreadable["surprise_mode"] = mode  # how it was picked, on every row: vector_band is the design's own way
            unreadable["surprise_sources"] = list(surprise_unread)
            # Empty over a value a failed attempt left, else nothing to say.
            kept = existing.get("unreadable") or {}
            kept = json.loads(kept) if isinstance(kept, str) else kept
            unreadable = {k: v for k, v in unreadable.items() if v or kept.get(k)}
        if unreadable:
            await self.store.save_sitting(
                {
                    "sitting_id": sitting_id,
                    "kind": "open_out",
                    "offered": list(offered),
                    "thread_id": tid,
                    "queued_at": existing.get("queued_at") or now,
                    "started_at": existing.get("started_at") or now,
                    "challenge_id": challenge_id,
                    "surprise_ref": surprise_ref,
                    "unreadable": unreadable,
                }
            )
        words, said = str(thread["words"]), reply1
        prompt2 = w.turn2_prompt(
            thread_words=words,
            said=said,
            last_page=last_page,
            last_day=last_day,
            surprise=surprise_words,
            surprise_day=surprise_day,
            voice=voice_quote,
            challenge=str(challenge["words"]),
        )
        reply2 = await self._turn(sitting_id, 2, prompt2)

        prompt3 = w.turn3_prompt(thread_words=words, said=(said, reply2))
        reply3 = await self._turn(sitting_id, 3, prompt3, read=w.read_page, page=True)
        page, ready, new_q = w.read_page(reply3)
        if not w.may_save(kind="open_out", what="page"):
            raise RuntimeError("Rule 4 violation: opening sitting may only save a page")
        await self.store.save_page(
            {
                "page_id": f"page-{sitting_id}",
                "thread_id": tid,
                "sitting_id": sitting_id,
                "words": page,
                "created_at": self.clock(),
                "ready": ready,
            }
        )
        if w.is_near_duplicate_page(page, [str(p["words"]) for p in prev_pages]):
            await self.store.rest_thread(tid, self.clock() + timedelta(days=w.NEAR_DUPLICATE_REST_DAYS))
        if new_q:
            await self.store.create_orion_thread(new_q, from_sitting=sitting_id, now=self.clock())

        final_model = (get_served_model() if get_served_model else None) or served_model
        await self.store.save_sitting(
            {
                "sitting_id": sitting_id,
                "kind": "open_out",
                "offered": list(offered),
                "thread_id": tid,
                "queued_at": existing.get("queued_at") or now,
                "started_at": existing.get("started_at") or now,
                "finished_at": self.clock(),
                "outcome": "page",
                "ready": ready,
                # More than one message: Orion reached for a hand in the middle of the page, and all of it was kept.
                # page_left_out: which end of a page over its length was dropped, how much, and how it began.
                "unreadable": {**({"page_messages": reply3.count(w.MESSAGE_MARK) + 1} if w.MESSAGE_MARK in reply3 else {}),
                               **({"page_left_out": left_out} if (left_out := w.page_left_out(reply3)) else {})},
                "challenge_id": challenge_id,
                "surprise_ref": surprise_ref,
                "served_model": final_model,
            }
        )
        return "page"

    async def sit_close(
        self,
        sitting_id: str,
        *,
        thread: Mapping[str, Any],
        served_model: Optional[str] = None,
        get_served_model: Optional[Callable[[], Optional[str]]] = None,
        start_turn_n: int = 1,
    ) -> str:
        """Run one closing sitting (`take_a_stand`), including meeting a prior position and second reading."""
        now = self.clock()
        tid = str(thread["thread_id"])
        existing = await self.store.get_sitting(sitting_id) or {}
        await self.store.save_sitting(
            {
                "sitting_id": sitting_id,
                "kind": "take_a_stand",
                "offered": existing.get("offered") or [{"thread_id": tid, "words": str(thread["words"])}],
                "thread_id": tid,
                "queued_at": existing.get("queued_at") or now,
                "started_at": existing.get("started_at") or now,
                "served_model": served_model or existing.get("served_model"),
            }
        )

        # Retry any earlier failed second readings for this thread first (Section 4).
        if self.second_reading is not None:
            for pending in await self.store.pending_second_readings(tid):
                choice_prose = str(pending.get("words") or "").strip()
                if not choice_prose:
                    continue
                try:
                    verdict = wa.parse_second_reading(
                        await self.second_reading(
                            str(pending.get("holds") or ""),
                            str(pending.get("so") or ""),
                            choice_prose,
                        )
                    )
                except Exception:  # noqa: BLE001
                    verdict = None
                if verdict is not None:
                    await self.store.save_meeting({**pending, "second_reading": verdict})

        # A resumed sitting whose stand is saved has only its last turn left. That turn gets one more try; the position is
        # already Orion's, so a second fault ends the sitting as the stand it is, and says so.
        already_saved = await self.store.stand_for_sitting(sitting_id)
        if already_saved is not None:
            missed = None
            try:
                await self._living_it(sitting_id, already_saved)
            except Exception as exc:  # noqa: BLE001
                if str(exc) == WONDER_NOT_IDLE:
                    raise
                logger.warning("wonder_living_it_missed sitting=%s err=%s", sitting_id, type(exc).__name__)
                missed = "the turn to act on it could not be held"
            await self.store.save_sitting(
                {
                    "sitting_id": sitting_id,
                    "kind": "take_a_stand",
                    "thread_id": tid,
                    "finished_at": self.clock(),
                    "outcome": "stand",
                    "outcome_reason": missed,
                }
            )
            return "stand"

        prior = await self.store.latest_stand(tid, exclude_sitting_id=sitting_id)
        turn_n = int(start_turn_n)

        # Meeting a prior position happens only in a closing sitting (Section 2 & 4).
        if prior and prior.get("move") != "let_go":
            since = prior.get("created_at") or (now - timedelta(days=30))
            asked = await self.store.get_turn(sitting_id, turn_n)
            choices: list[Optional[dict[str, Any]]] = await self.store.choices_since(
                since, limit=40 if asked else 6, until=(asked or {}).get("at"))
            disputed = await self.store.disputed_meetings_unshown(tid)
            if asked:  # resumed: only what that turn showed, whatever has happened since
                met = asked["shown"].startswith(w.meet_prompt(
                    holds=str(prior["holds"]), so=str(prior.get("so") or ""),
                    day=_denver_day(prior.get("created_at"), fallback=now), choices=[]))
                choices = shown_choices(asked["shown"], choices) if met else []
                disputed = [d for d in disputed if met and str(d.get("words") or "") in asked["shown"]]
                if met and not choices and not disputed:
                    turn_n += 1  # it held only a disputed choice, which has since been counted as shown
            if choices or disputed:
                p_day = _denver_day(prior.get("created_at"), fallback=now)
                m_prompt = asked["shown"] if asked else w.meet_prompt(
                    holds=str(prior["holds"]),
                    so=str(prior.get("so") or ""),
                    day=p_day,
                    choices=[c["words"] for c in choices],
                    disputed=[str(d.get("words") or "") for d in disputed],
                )
                m_reply = await self._turn(sitting_id, turn_n, m_prompt,
                                           read=(lambda r: w.read_meeting(r, len(choices))) if choices else None)
                turn_n += 1
                if disputed:
                    await self.store.mark_disputed_shown(disputed)
                if not choices and w.said_no(m_reply):
                    return await self._end_not_yet(sitting_id, tid, m_reply)
                if choices:
                    answers = w.read_meeting(m_reply, len(choices))
                    if answers is None:  # a no: nothing more is asked in this sitting
                        return await self._end_not_yet(sitting_id, tid, m_reply)
                    for ch, ans in zip(choices, answers):
                        if ch is None:
                            continue
                        sr: Optional[str] = None
                        if self.second_reading is not None:
                            try:
                                sr = wa.parse_second_reading(
                                    await self.second_reading(str(prior["holds"]), str(prior.get("so") or ""), ch["words"])
                                )
                            except Exception:  # noqa: BLE001
                                sr = None
                        await self.store.save_meeting(
                            {
                                "stand_id": prior["stand_id"],
                                "version": int(prior["version"]),
                                "sitting_id": sitting_id,
                                "choice_id": ch["choice_id"],
                                "orion_says": ans,
                                "second_reading": sr,
                                "day": _denver_day(ch.get("occurred_at"), fallback=now),
                            }
                        )

        pages = await self.store.pages_since_last_closing(tid)
        page_texts = [str(p["words"]) for p in pages] or ["(No new pages since the last closing.)"]
        s_prompt = w.stand_prompt(
            n_words=len(pages),
            thread_words=str(thread["words"]),
            pages=page_texts,
            prior=prior if (prior and prior.get("move") != "let_go") else None,
        )
        if lost := w.last_message(await self.store.words_of_a_failed_closing(tid)):
            s_prompt = s_prompt.replace(f"\n\n{w.SAY_WHERE}", f"\n\n{w.LOST_WORDS}\n{lost}\n\n{w.SAY_WHERE}", 1)
        has_prior = bool(prior and prior.get("move") != "let_go")
        s_reply = await self._turn(sitting_id, turn_n, s_prompt, read=lambda r: w.read_stand(r, has_prior=has_prior))
        turn_n += 1
        try:
            parsed = w.read_stand(s_reply, has_prior=has_prior)
        except w.MissingWhyMoved as exc:
            # Rule 6 acceptance check: change or let_go without a reason comes back once, then ends as not_yet.
            move_hint = "let_go" if "let_go" in str(exc) else "change"
            retry_reply = await self._turn(sitting_id, turn_n, w.why_moved_prompt(move_hint))
            turn_n += 1
            if w.refused(retry_reply):
                parsed = {"move": "not_yet", "why": retry_reply.strip()}
            else:
                try:
                    parsed = w.read_stand(retry_reply, has_prior=has_prior)
                except w.MissingWhyMoved:
                    parsed = {"move": "not_yet", "why": "no reason given for moving position"}
                except w.UnclearReply:
                    # Orion answered directly with the reason for the original move.
                    reason = w.last_message(retry_reply)
                    if reason:
                        # Re-parse original reply while attaching the supplied reason.
                        orig_move = "let_go" if move_hint == "let_go" else "change"
                        parsed = {
                            "move": orig_move,
                            "holds": w._field(w.last_message(s_reply), "HOLD") or (str(prior["holds"]) if prior else ""),
                            "because": w._field(w.last_message(s_reply), "BECAUSE"),
                            "so": w._field(w.last_message(s_reply), "SO"),
                            "would_change_it": w._field(w.last_message(s_reply), "WOULD CHANGE IT"),
                            "why_moved": reason,
                        }
                    else:
                        parsed = {"move": "not_yet", "why": "no reason given for moving position"}

        if parsed["move"] == "not_yet":
            return await self._end_not_yet(sitting_id, tid, str(parsed.get("why") or ""))

        if not w.may_save(kind="take_a_stand", what="stand"):
            raise RuntimeError("Rule 4 violation: closing sitting may only save a stand")

        if has_prior and prior is not None:
            stand_id = str(prior["stand_id"])
            version = int(prior["version"]) + 1
        else:
            stand_id = f"stand-{tid}-{sitting_id}"
            version = 1

        stand = {
            "stand_id": stand_id,
            "version": version,
            "thread_id": tid,
            "sitting_id": sitting_id,
            "move": parsed["move"],
            "holds": parsed["holds"] or (str(prior["holds"]) if prior else ""),
            "because": parsed.get("because"),
            "so": parsed.get("so"),
            "would_change_it": parsed.get("would_change_it"),
            "why_moved": parsed.get("why_moved"),
            "created_at": self.clock(),
        }
        # Named with the position: the turn after it can run on another seat, and test 2 asks who wrote the position.
        wrote_it = (get_served_model() if get_served_model else None) or served_model
        await self.store.save_sitting({"sitting_id": sitting_id, "kind": "take_a_stand", "thread_id": tid, "served_model": wrote_it})
        await self.store.save_stand(stand)

        # Optional "Living it" turn (Section 4): only if Orion took/kept/changed a stand with a non-empty SO.
        await self._living_it(sitting_id, stand)

        await self.store.save_sitting(
            {
                "sitting_id": sitting_id,
                "kind": "take_a_stand",
                "thread_id": tid,
                "finished_at": self.clock(),
                "outcome": "stand",
            }
        )
        return "stand"
