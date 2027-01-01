"""The house map's SQL: what a start reads, the routes, and forgetting a place.

Tables: services/orion-sql-db/manual_migration_body_house_map_v1.sql. orion-body-roam writes them as orion_body_roam. It
also blanks the columns of a forgotten look in body_roam_decision, which orion-sql-writer owns
(config/integration/postgres_table_writers.yaml names the columns).

Every function takes the engine of PlaceStore and blocks: call it in a thread.
"""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from statistics import median
from typing import Any, Optional, Sequence

from orion.embodiment.roam.house_map import rebuild
from orion.embodiment.roam.options import BLURRED_WORDS
from orion.embodiment.roam.places import PLACE_DISTANCE_THRESHOLD_MEASURED, cosine_distance
from orion.schemas.physical_body_roam import BodyPlaceReachV1

from app.map_keeper import LIVE, MapUse, Refusal, Stored
from app.place_store import PlaceStore

logger = logging.getLogger("orion-body-roam.map_store")

WRITE_TIMEOUT_MS = 30_000
READ_TIMEOUT_MS = 30_000
ASK_TIMEOUT_MS = 2_000
# A row keeps its picture address after the picture is gone. Older than this, no picture is left (percept store: 50 h).
PICTURE_MAX_AGE_H = 51

REFUSED_SQL = "SELECT refusal_id, embedding, embedding_model FROM body_place_refused"
# Only roams the map wrote in. Never the embeddings: the routes do not need them.
MAP_ROAMS = "(SELECT DISTINCT roam_id FROM body_roam_decision WHERE place_sure IS NOT NULL)"
LOOKS_SQL = ("SELECT decision_id, roam_id, look_taken_at, place_id, place_sure, "
             f"position('{BLURRED_WORDS}' IN CAST(options AS text)) > 0 AS blurred, map_state FROM body_roam_decision "
             f"WHERE look_taken_at IS NOT NULL AND roam_id IN {MAP_ROAMS} ORDER BY decided_at, decision_id")
SEGMENTS_SQL = ("SELECT roam_id, started_at, ended_at, trace, events FROM embodied_roam_segment "
                f"WHERE roam_id IN {MAP_ROAMS} ORDER BY started_at, seq_no")
# A forgotten look keeps embedding_model, so its driving time still counts.
USE_SQL = (
    "SELECT (SELECT coalesce(sum(extract(epoch FROM ended_at - started_at)), 0) / 60.0 FROM embodied_roam_segment "
    "WHERE roam_id IN (SELECT DISTINCT roam_id FROM body_roam_decision WHERE embedding_model IS NOT NULL)) AS minutes, "
    "(SELECT min(decided_at) FROM body_roam_decision WHERE embedding_model IS NOT NULL) AS first_look_at, "
    # What the gate can score, at most: from each look that names a place to the next look of its roam.
    "(SELECT coalesce(sum(extract(epoch FROM next_at - look_taken_at)), 0) / 60.0 FROM (SELECT place_id, embedding_model, "
    "look_taken_at, lead(look_taken_at) OVER (PARTITION BY roam_id ORDER BY look_taken_at) AS next_at "
    "FROM body_roam_decision WHERE look_taken_at IS NOT NULL) l WHERE place_id IS NOT NULL AND embedding_model IS NOT NULL) "
    "AS with_a_place")
UPSERT_ROUTE_SQL = (
    "INSERT INTO body_place_route (map_version, from_place, did, did_from, to_place, tries, troubles, seconds_p50, last_at) "
    "VALUES (:map_version, :from_place, :did, :did_from, :to_place, :tries, :troubles, :seconds_p50, :last_at) "
    "ON CONFLICT (map_version, from_place, did, did_from, to_place) DO UPDATE SET tries = EXCLUDED.tries, "
    "troubles = EXCLUDED.troubles, seconds_p50 = EXCLUDED.seconds_p50, last_at = EXCLUDED.last_at")

# The look keeps when it was, how long each stage took, and which way was chosen. It loses what it was of.
BLANK_LOOKS_SQL = (
    "UPDATE body_roam_decision SET look_embedding = NULL, look_sha256 = NULL, caption = NULL, place_id = NULL, "
    "place_is_new = NULL, belief = NULL, place_sure = NULL, route_guess = NULL, options = (SELECT coalesce(jsonb_agg("
    "o || CAST('{\"things\": [], \"summary\": \"forgotten\", \"novelty\": null, \"holds_target\": false}' AS jsonb) "
    "ORDER BY n), CAST('[]' AS jsonb)) FROM jsonb_array_elements(options) WITH ORDINALITY AS t(o, n)) WHERE place_id = :id")
FORGET_SQL = (
    "UPDATE body_roam_decision SET belief = belief - CAST(:id AS text) WHERE jsonb_exists(belief, :id)",
    "UPDATE body_roam_decision SET route_guess = NULL WHERE position(CAST(to_json(CAST(:id AS text)) AS text) IN CAST(route_guess AS text)) > 0",
    "DELETE FROM body_place_route WHERE from_place = :id OR to_place = :id",
    "DELETE FROM body_place WHERE place_id = :id",
)


@dataclass(frozen=True)
class PlaceHolds:
    """What is stored about one place."""
    looks: int
    routes: int
    since: Optional[datetime]
    pictures: tuple[str, ...]      # addresses young enough that the picture may still be there
    embedding: Optional[tuple[float, ...]]
    embedding_model: Optional[str]
    other_routes: int = 0          # learned routes that do not touch the place. They are worked out again after it goes


def _json(v: Any) -> Any:
    return json.loads(v) if isinstance(v, (str, bytes)) else v


class MapStore:
    def __init__(self, store: PlaceStore) -> None:
        self.store = store

    def _engine(self) -> Any:
        if not self.store.available:
            raise RuntimeError(f"place store down: {self.store.why_down}")
        return self.store.engine

    def _read(self, conn: Any) -> None:
        from sqlalchemy import text

        conn.execute(text(f"SET LOCAL statement_timeout = {READ_TIMEOUT_MS}"))

    # ------------------------------------------------------------ a start
    def open(self) -> Optional[Stored]:
        """Connect and read everything the map needs, or None (the store's why_down says why). The refusals are part of
        it: a planner that cannot read them must not remember places."""
        places = self.store.open()
        if places is None:
            return None
        try:
            stored = self.read()
        except Exception as exc:  # noqa: BLE001 - said in /health, tried again by keep_opening
            self.store.drop(exc)
            return None
        stored.places = places
        return stored

    def read(self) -> Stored:
        from sqlalchemy import text

        with self._engine().begin() as conn:
            self._read(conn)
            refused = [Refusal(r["refusal_id"], tuple(float(x) for x in _json(r["embedding"])), r["embedding_model"])
                       for r in conn.execute(text(REFUSED_SQL)).mappings()]
            looks = [dict(r) for r in conn.execute(text(LOOKS_SQL)).mappings()]
            segments = [{**r, "trace": _json(r["trace"]), "events": _json(r["events"])}
                        for r in conn.execute(text(SEGMENTS_SQL)).mappings()]
        # Here, in the thread, and after the transaction: an hour of driving takes seconds.
        return Stored(refusals=refused, looks=looks, segments=segments, routes=rebuild(looks, segments))

    def decisions_stored(self, decision_ids: Sequence[str]) -> set[str]:
        """Which of these decision rows are in the database."""
        from sqlalchemy import bindparam, text

        with self._engine().begin() as conn:
            conn.execute(text(f"SET LOCAL statement_timeout = {ASK_TIMEOUT_MS}"))
            asked = text("SELECT decision_id FROM body_roam_decision WHERE decision_id IN :ids").bindparams(
                bindparam("ids", expanding=True))
            return {r[0] for r in conn.execute(asked, {"ids": list(decision_ids)})}

    def use(self) -> MapUse:
        from sqlalchemy import text

        with self._engine().begin() as conn:
            self._read(conn)
            r = conn.execute(text(USE_SQL)).mappings().one()
        return MapUse(minutes=float(r["minutes"]), first_look_at=r["first_look_at"], with_a_place=float(r["with_a_place"]))

    # ------------------------------------------------------------ routes
    def save_routes(self, rows: Sequence[dict[str, Any]], *, replace: bool = False) -> None:
        """Store these routes. replace: they are all there is, and every other live one goes."""
        from sqlalchemy import text

        with self._engine().begin() as conn:
            conn.execute(text(f"SET LOCAL statement_timeout = {WRITE_TIMEOUT_MS}"))
            if replace:
                conn.execute(text("DELETE FROM body_place_route WHERE map_version = :v"), {"v": LIVE})
            if rows:
                conn.execute(text(UPSERT_ROUTE_SQL), list(rows))

    # ------------------------------------------------------------ forgetting
    def holds(self, place_id: str) -> Optional[PlaceHolds]:
        """What is stored about a place, or None when nothing is."""
        from sqlalchemy import text

        with self._engine().begin() as conn:
            self._read(conn)
            place = conn.execute(text("SELECT first_seen_at, sample_look_sha256, embedding, embedding_model FROM body_place "
                                      "WHERE place_id = :id"), {"id": place_id}).mappings().first()
            looks = conn.execute(text("SELECT count(*) AS n, min(decided_at) AS since FROM body_roam_decision "
                                      "WHERE place_id = :id"), {"id": place_id}).mappings().one()
            routes = conn.execute(text("SELECT count(*) FROM body_place_route WHERE from_place = :id OR to_place = :id"),
                                  {"id": place_id}).scalar_one()
            others = conn.execute(text("SELECT count(*) FROM body_place_route WHERE map_version = :v AND from_place <> :id "
                                       "AND to_place <> :id"), {"id": place_id, "v": LIVE}).scalar_one()
            shas = [r[0] for r in conn.execute(text(
                "SELECT DISTINCT look_sha256 FROM body_roam_decision WHERE place_id = :id AND look_sha256 IS NOT NULL "
                f"AND decided_at > now() - interval '{PICTURE_MAX_AGE_H} hours'"), {"id": place_id})]
        if place is None and not looks["n"] and not routes:
            return None
        if place is not None and place["sample_look_sha256"] and place["sample_look_sha256"] not in shas:
            shas.append(place["sample_look_sha256"])
        since = min((t for t in (looks["since"], place["first_seen_at"] if place is not None else None) if t is not None),
                    default=None)
        return PlaceHolds(looks=int(looks["n"]), routes=int(routes), since=since, pictures=tuple(shas),
                          embedding=tuple(float(x) for x in _json(place["embedding"])) if place is not None else None,
                          embedding_model=place["embedding_model"] if place is not None else None, other_routes=int(others))

    def reach(self, place_id: str, embedding: Sequence[float], model: str, threshold: float) -> BodyPlaceReachV1:
        """What a refusal of this embedding would cover. An old look has no embedding of its own: the middle of its
        place stands in for it."""
        from sqlalchemy import text

        def unlike(vec: Any, made_by: Optional[str]) -> Optional[float]:
            vec = _json(vec)
            return cosine_distance(vec, embedding) if vec and made_by == model and len(vec) == len(embedding) else None

        total = by_middle = unknown = inside_looks = outside = 0
        stand_ins: set[str] = set()
        own: list[float] = []
        with self._engine().connect().execution_options(stream_results=True, yield_per=200) as conn:
            middles = {r["place_id"]: unlike(r["embedding"], r["embedding_model"]) for r in conn.execute(
                text("SELECT place_id, embedding, embedding_model FROM body_place")).mappings()}
            inside = {p for p, d in middles.items() if p != place_id and d is not None and d <= threshold}
            for r in conn.execute(text("SELECT place_id, look_embedding, embedding_model FROM body_roam_decision "
                                       "WHERE place_id IS NOT NULL")).mappings():
                total += 1
                inside_looks += r["place_id"] in inside
                d = unlike(r["look_embedding"], r["embedding_model"])
                if d is not None:
                    own += [d] if d <= threshold else []
                    continue
                d = middles.get(r["place_id"])
                unknown += d is None
                by_middle += d is not None and d <= threshold
                outside += d is not None and d > threshold
                if d is None or d <= threshold:
                    stand_ins.add(r["place_id"])
        return BodyPlaceReachV1(
            looks_total=total, looks_caught=len(own) + by_middle, caught_by_middle=by_middle, looks_not_compared=unknown,
            outside_by_middle=outside, stand_in_places=sorted(stand_ins)[:40],
            places_total=len(middles.keys() - {place_id}), places_inside=len(inside), places_inside_looks=inside_looks,
            unlike_median=max(0.0, median(own)) if own else None, unlike_max=max(0.0, *own) if own else None,
            cut_off=threshold, cut_off_measured=PLACE_DISTANCE_THRESHOLD_MEASURED)

    def forget(self, place_id: str, *, pictures: int, refuse: Optional[tuple[Sequence[float], str]] = None,
               refusal_id: Optional[str] = None, forgotten_id: Optional[str] = None) -> tuple[int, int, Optional[str]]:
        """Everything about a place goes, in one transaction, and one row says that it happened. refuse: also keep this
        (embedding, model) so that the car can recognise the place and keep nothing. refusal_id and forgotten_id: the ids
        of the two rows, chosen by the caller, who can then ask for them when the commit was not confirmed. Returns looks, routes, refusal id."""
        from sqlalchemy import text

        refusal_id = (refusal_id or f"refusal-{uuid.uuid4().hex[:12]}") if refuse is not None else None
        with self._engine().begin() as conn:
            conn.execute(text(f"SET LOCAL statement_timeout = {WRITE_TIMEOUT_MS}"))
            looks = conn.execute(text(BLANK_LOOKS_SQL), {"id": place_id}).rowcount
            belief, guess, route, place = (conn.execute(text(q), {"id": place_id}).rowcount for q in FORGET_SQL)
            conn.execute(text("INSERT INTO body_place_forgotten (forgotten_id, looks, routes, pictures, refused) "
                              "VALUES (:i, :l, :r, :p, :f)"),
                         {"i": forgotten_id or f"forgot-{uuid.uuid4().hex[:12]}", "l": looks, "r": route, "p": pictures,
                          "f": refuse is not None})
            if refuse is not None:
                conn.execute(text("INSERT INTO body_place_refused (refusal_id, embedding, embedding_model) "
                                  "VALUES (:i, CAST(:e AS jsonb), :m)"),
                             {"i": refusal_id, "e": json.dumps(list(refuse[0])), "m": refuse[1]})
        logger.info("place_forgotten looks=%s routes=%s places=%s beliefs=%s guesses=%s refused=%s", looks, route, place,
                    belief, guess, refuse is not None)
        return looks, route, refusal_id

    def has_refusal(self, refusal_id: str) -> bool:
        from sqlalchemy import text

        with self._engine().begin() as conn:
            self._read(conn)
            return conn.execute(text("SELECT 1 FROM body_place_refused WHERE refusal_id = :i"),
                                {"i": refusal_id}).first() is not None

    def has_receipt(self, forgotten_id: str) -> bool:
        from sqlalchemy import text

        with self._engine().begin() as conn:
            self._read(conn)
            return conn.execute(text("SELECT 1 FROM body_place_forgotten WHERE forgotten_id = :i"),
                                {"i": forgotten_id}).first() is not None

    def unrefuse(self, refusal_id: str) -> bool:
        from sqlalchemy import text

        with self._engine().begin() as conn:
            conn.execute(text(f"SET LOCAL statement_timeout = {WRITE_TIMEOUT_MS}"))
            return conn.execute(text("DELETE FROM body_place_refused WHERE refusal_id = :i"), {"i": refusal_id}).rowcount > 0
