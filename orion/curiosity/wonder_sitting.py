"""Run one wonder sitting, saving each turn before the next is asked."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

import yaml

from orion.curiosity import wonder as w

Ask = Callable[[str, str], Awaitable[str]]
THREADS_PATH = Path(__file__).resolve().parents[2] / "config" / "curiosity" / "wonder_threads.yaml"


class MemoryWonderStore:
    def __init__(self) -> None:
        self.sittings: dict[str, dict[str, Any]] = {}
        self.turns: dict[tuple[str, int], dict[str, str]] = {}
        self.pages: list[dict[str, Any]] = []
        self.stands: list[dict[str, Any]] = []
        self.threads: dict[str, dict[str, Any]] = {}

    async def get_turn(self, sitting_id: str, n: int) -> Optional[dict[str, str]]:
        return self.turns.get((sitting_id, n))

    async def save_turn(self, sitting_id: str, n: int, shown: str, reply: str) -> None:
        self.turns[(sitting_id, n)] = {"shown": shown, "reply": reply}

    async def save_sitting(self, row: Mapping[str, Any]) -> None:
        self.sittings[row["sitting_id"]] = dict(row)

    async def save_page(self, row: Mapping[str, Any]) -> None:
        self.pages.append(dict(row))

    async def seed_threads(self) -> None:
        data = yaml.safe_load(THREADS_PATH.read_text(encoding="utf-8"))
        for t in data["threads"]:
            self.threads.setdefault(t["thread_id"], dict(t, status="open"))


class PostgresWonderStore:
    def __init__(self, pool: Any):
        self.pool = pool

    async def get_turn(self, sitting_id: str, n: int) -> Optional[dict[str, str]]:
        row = await self.pool.fetchrow(
            "SELECT shown, reply FROM wonder_turn WHERE sitting_id = $1 AND n = $2", sitting_id, n
        )
        return dict(row) if row else None

    async def save_turn(self, sitting_id: str, n: int, shown: str, reply: str) -> None:
        await self.pool.execute(
            "INSERT INTO wonder_turn (sitting_id, n, shown, reply) VALUES ($1, $2, $3, $4) "
            "ON CONFLICT (sitting_id, n) DO NOTHING",
            sitting_id, n, shown, reply,
        )

    async def save_sitting(self, row: Mapping[str, Any]) -> None:
        await self.pool.execute(
            """INSERT INTO wonder_sitting (sitting_id, kind, offered, thread_id, queued_at, started_at, finished_at, outcome, ready)
               VALUES ($1, $2, $3::jsonb, $4, $5, $6, $7, $8, $9)
               ON CONFLICT (sitting_id) DO UPDATE SET
                 thread_id = EXCLUDED.thread_id, started_at = EXCLUDED.started_at,
                 finished_at = EXCLUDED.finished_at, outcome = EXCLUDED.outcome, ready = EXCLUDED.ready""",
            row["sitting_id"], row.get("kind") or "open_out", json.dumps(row.get("offered") or []),
            row.get("thread_id"), row.get("queued_at"), row.get("started_at"), row.get("finished_at"),
            row.get("outcome"), bool(row.get("ready")),
        )

    async def save_page(self, row: Mapping[str, Any]) -> None:
        await self.pool.execute(
            "INSERT INTO wonder_page (page_id, thread_id, sitting_id, words) VALUES ($1, $2, $3, $4) "
            "ON CONFLICT (sitting_id) DO NOTHING",
            row["page_id"], row["thread_id"], row["sitting_id"], row["words"],
        )

    async def seed_threads(self) -> None:
        data = yaml.safe_load(THREADS_PATH.read_text(encoding="utf-8"))
        for t in data["threads"]:
            await self.pool.execute(
                "INSERT INTO wonder_thread (thread_id, kind, words, words_by) VALUES ($1, $2, $3, $4) "
                "ON CONFLICT (thread_id) DO NOTHING",
                t["thread_id"], t["kind"], t["words"], t["words_by"],
            )

    async def offer_threads(self, n: int = 3) -> list[dict[str, str]]:
        rows = await self.pool.fetch(
            "SELECT thread_id, words FROM wonder_thread WHERE status = 'open' ORDER BY opened_at LIMIT $1", n
        )
        out = []
        for r in rows:
            tension = await self.pool.fetchrow(
                "SELECT words, created_at FROM wonder_page WHERE thread_id = $1 AND withdrawn_at IS NULL "
                "ORDER BY created_at DESC LIMIT 1",
                r["thread_id"],
            )
            if tension:
                words, day = tension["words"][:240], str(tension["created_at"])[:10]
            else:
                words, day = "Nothing of yours has been set beside this yet.", datetime.now(timezone.utc).date().isoformat()
            out.append({"thread_id": r["thread_id"], "words": r["words"], "tension": words, "day": day})
        return out


class WonderSittings:
    def __init__(self, *, store: Any, ask: Ask, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self.store, self.ask, self.clock = store, ask, clock

    async def _turn(self, sitting_id: str, n: int, prompt: str) -> str:
        had = await self.store.get_turn(sitting_id, n)
        if had:
            return had["reply"]
        reply = await self.ask(f"turn{n}", prompt)
        await self.store.save_turn(sitting_id, n, prompt, reply)
        return reply

    async def sit(self, sitting_id: str, *, offered: Sequence[Mapping[str, str]],
                  last_page: str = "", last_day: str = "", surprise: str = "Nothing extra today.",
                  surprise_day: str = "", challenge: str = "What did you leave out?") -> str:
        now = self.clock()
        await self.store.save_sitting({
            "sitting_id": sitting_id, "kind": "open_out", "offered": list(offered),
            "queued_at": now, "started_at": now, "outcome": None,
        })
        prompt1 = w.wonder_prefix(place="here", when=now.date().isoformat(), holding="") + "\n\n" + w.turn1_prompt(offered)
        reply1 = await self._turn(sitting_id, 1, prompt1)
        pick, thinking = w.read_pick(reply1, n=len(offered))
        if pick == "none":
            await self.store.save_sitting({
                "sitting_id": sitting_id, "kind": "open_out", "offered": list(offered),
                "queued_at": now, "started_at": now, "finished_at": self.clock(),
                "outcome": "declined", "thread_id": None,
            })
            return "declined"
        thread = offered[pick - 1]
        prompt2 = w.turn2_prompt(
            last_page=last_page or thinking or "(nothing yet)",
            last_day=last_day or now.date().isoformat(),
            surprise=surprise, surprise_day=surprise_day or now.date().isoformat(),
            voice=None, challenge=challenge,
        )
        await self._turn(sitting_id, 2, prompt2)
        reply3 = await self._turn(sitting_id, 3, w.turn3_prompt())
        page, ready, _new = w.read_page(reply3)
        if not w.may_save(kind="open_out", what="page"):
            raise RuntimeError("opening sitting cannot save a page")
        await self.store.save_page({
            "page_id": f"page-{sitting_id}", "thread_id": thread["thread_id"],
            "sitting_id": sitting_id, "words": page, "ready": ready,
        })
        await self.store.save_sitting({
            "sitting_id": sitting_id, "kind": "open_out", "offered": list(offered),
            "thread_id": thread["thread_id"], "queued_at": now, "started_at": now,
            "finished_at": self.clock(), "outcome": "page", "ready": ready,
        })
        return "page"
