"""The place memory's table (body_place) and the fitted speed table (body_roam_motion_model).

orion-body-roam is the only writer of both (config/integration/postgres_table_writers.yaml), under its own
role orion_body_roam. The tables come from services/orion-sql-db/manual_migration_body_roam_v1.sql.

With no database URL, or a database that cannot be reached, the store says so (available False, why) and the
planner keeps its places in memory. A database that was down at start is tried again (keep_opening) until it
answers. Then the stored places join the ones in memory, and the ones made meanwhile are stored. Nothing is
written elsewhere in their place.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any, Awaitable, Callable, Optional

from orion.embodiment.roam import learn
from orion.embodiment.roam.places import Place, PlaceMemory

logger = logging.getLogger("orion-body-roam.place_store")

LOAD_PLACES_SQL = (
    "SELECT place_id, first_seen_at, last_seen_at, visits, caption, sample_look_sha256, embedding, embedding_model "
    "FROM body_place"
)
UPSERT_PLACE_SQL = (
    "INSERT INTO body_place (place_id, first_seen_at, last_seen_at, visits, caption, sample_look_sha256, "
    "embedding, embedding_model) "
    "VALUES (:place_id, :first_seen_at, :last_seen_at, :visits, :caption, :sample_look_sha256, "
    "CAST(:embedding AS jsonb), :embedding_model) "
    "ON CONFLICT (place_id) DO UPDATE SET last_seen_at = EXCLUDED.last_seen_at, visits = EXCLUDED.visits, "
    "caption = EXCLUDED.caption, sample_look_sha256 = EXCLUDED.sample_look_sha256, "
    "embedding = EXCLUDED.embedding"
)
FITTED_BY = "orion-body-roam"
# Tries after a failed start: 5 s, 10 s, 20 s ... then every 5 minutes.
RETRY_FIRST_S, RETRY_MAX_S = 5.0, 300.0
# One save runs at a time. The planner stops waiting after its own limit; the thread behind it must end too.
SAVE_STATEMENT_TIMEOUT_MS = 2000
SAVE_TURN_WAIT_S = 1.0


class PlaceStore:
    def __init__(self, dsn: str) -> None:
        self.dsn = (dsn or "").strip()
        self.engine: Any = None
        self._saving = threading.Lock()
        self.late_saves_ok = self.late_saves_failed = 0  # saves of the places made while it was down, once it came up
        self.why_down: Optional[str] = None if self.dsn else "no database URL (BODY_ROAM_PG_DSN is empty)"

    @property
    def available(self) -> bool:
        return self.engine is not None and self.why_down is None

    def connect(self) -> None:
        if not self.dsn:
            return
        from sqlalchemy import create_engine, text

        engine = None
        try:
            engine = create_engine(self.dsn, pool_pre_ping=True, pool_size=2, max_overflow=2,
                                   connect_args={"application_name": "orion-body-roam", "connect_timeout": 5})
            with engine.connect() as conn:
                conn.execute(text("SELECT 1 FROM body_place LIMIT 1"))
        except Exception as exc:  # noqa: BLE001 - said in /health; the planner runs with memory-only places
            self.why_down = f"{type(exc).__name__}: {str(exc)[:160]}"
            logger.warning("place_store_down why=%s", self.why_down)
            if engine is not None:
                engine.dispose()
            return
        self.engine, self.why_down = engine, None

    def open(self) -> Optional[list[Place]]:
        """Connect and read the stored places. None when either failed (why_down says which)."""
        self.connect()
        if not self.available:
            return None
        try:
            return self.load_places()
        except Exception as exc:  # noqa: BLE001 - said in /health, tried again by keep_opening
            self.why_down = f"{type(exc).__name__}: {str(exc)[:160]}"
            logger.warning("place_store_down why=%s", self.why_down)
            self.engine.dispose()
            self.engine = None
            return None

    def close(self) -> None:
        if self.engine is not None:
            self.engine.dispose()

    def load_places(self) -> list[Place]:
        from sqlalchemy import text

        with self.engine.connect() as conn:
            rows = conn.execute(text(LOAD_PLACES_SQL)).mappings().all()
        out: list[Place] = []
        for r in rows:
            emb = r["embedding"]
            emb = json.loads(emb) if isinstance(emb, (str, bytes)) else emb
            if not isinstance(emb, list) or not emb:
                logger.warning("place_skipped place_id=%s why=no_embedding", r["place_id"])
                continue
            out.append(Place(place_id=r["place_id"], first_seen_at=r["first_seen_at"], last_seen_at=r["last_seen_at"],
                             visits=int(r["visits"]), caption=r["caption"],
                             sample_look_sha256=r["sample_look_sha256"], embedding=tuple(float(x) for x in emb),
                             embedding_model=r["embedding_model"]))
        return out

    def save_place(self, place: Place) -> None:
        from sqlalchemy import text

        if not self._saving.acquire(timeout=SAVE_TURN_WAIT_S):
            raise RuntimeError("the save before this one has not finished")
        try:
            with self.engine.begin() as conn:
                conn.execute(text(f"SET LOCAL statement_timeout = {SAVE_STATEMENT_TIMEOUT_MS}"))
                conn.execute(text(UPSERT_PLACE_SQL), {
                    "place_id": place.place_id, "first_seen_at": place.first_seen_at,
                    "last_seen_at": place.last_seen_at, "visits": place.visits, "caption": place.caption,
                    "sample_look_sha256": place.sample_look_sha256, "embedding": json.dumps(list(place.embedding)),
                    "embedding_model": place.embedding_model,
                })
        finally:
            self._saving.release()

    def learn(self) -> str:
        """Fit the speed table from every stored segment and store it. Returns the printed table."""
        with self.engine.begin() as conn:
            _, _, out = learn.learn_once(conn, store=True, fitted_by=FITTED_BY)
        return out


async def keep_opening(store: PlaceStore, memory: PlaceMemory, *,
                       sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
    """After a failed start: try the database again until it answers, then put the two sets of places together.
    With no database URL there is nothing to try."""
    if not store.dsn:
        return
    delay = RETRY_FIRST_S
    while True:
        await sleep(delay)
        stored = await asyncio.to_thread(store.open)
        if stored is not None:
            break
        delay = min(delay * 2, RETRY_MAX_S)
    unsaved = memory.remember(stored)
    logger.info("place_store_up stored=%s made_while_down=%s", len(stored), len(unsaved))
    for place in unsaved:
        try:
            # The planner may have visited it again since: save what memory holds now.
            await asyncio.to_thread(store.save_place, memory.get(place.place_id) or place)
            store.late_saves_ok += 1
        except Exception as exc:  # noqa: BLE001 - stored on its next visit
            store.late_saves_failed += 1
            logger.warning("roam_place_not_saved place_id=%s err=%s", place.place_id, type(exc).__name__)
