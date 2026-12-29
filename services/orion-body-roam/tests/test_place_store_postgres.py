"""The place store and the speed-table fit on real Postgres, logged in as the service's own role.

The tables come from the real migration file and the grants from the real role file, so a missing grant fails here
and not at deploy. Opt-in: set BODY_ROAM_TEST_ADMIN_DSN to a superuser URL of a DISPOSABLE database (this test makes
the tables in public and the role orion_body_roam there, and drops both at the end).
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ADMIN = os.getenv("BODY_ROAM_TEST_ADMIN_DSN")
pytestmark = pytest.mark.skipif(not ADMIN, reason="disposable BODY_ROAM_TEST_ADMIN_DSN required")

REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services/orion-sql-db/manual_migration_body_roam_v1.sql"
ROLLBACK = REPO / "services/orion-sql-db/manual_migration_body_roam_v1_rollback.sql"
MAP_MIGRATION = REPO / "services/orion-sql-db/manual_migration_body_house_map_v1.sql"
MAP_ROLLBACK = REPO / "services/orion-sql-db/manual_migration_body_house_map_v1_rollback.sql"
ROLE_FILE = REPO / "scripts/sql/2026-12-11_create_role_orion_body_roam.sql"
T0 = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
PASSWORD = "test-only"


def _statements(path: Path) -> list[str]:
    body = "\n".join(line for line in path.read_text().splitlines() if not line.strip().startswith("--"))
    return [s for s in body.split(";") if s.strip()]


def _grants() -> list[str]:
    """The plain GRANT and REVOKE lines of the role file (its CREATE ROLE block needs psql variables)."""
    return [line.strip() for line in ROLE_FILE.read_text().splitlines() if line.startswith(("GRANT ", "REVOKE "))]


@pytest.fixture
def role_dsn():
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    admin = create_engine(ADMIN)
    db = make_url(ADMIN).database
    with admin.begin() as conn:
        for stmt in _statements(MIGRATION) + _statements(MAP_MIGRATION):
            conn.execute(text(stmt))
        conn.execute(text(f"CREATE ROLE orion_body_roam LOGIN PASSWORD '{PASSWORD}'"))
        for grant in _grants():
            conn.execute(text(re.sub(r"ON DATABASE \S+", f'ON DATABASE "{db}"', grant)))
    try:
        yield make_url(ADMIN).set(username="orion_body_roam", password=PASSWORD).render_as_string(hide_password=False), admin
    finally:
        with admin.begin() as conn:
            for stmt in _statements(MAP_ROLLBACK) + _statements(ROLLBACK):
                conn.execute(text(stmt))
            conn.execute(text("DROP OWNED BY orion_body_roam"))
            conn.execute(text("DROP ROLE orion_body_roam"))
        admin.dispose()


def test_the_role_file_grants_what_the_service_does(role_dsn):
    from sqlalchemy import text

    from app.place_store import PlaceStore
    from orion.embodiment.roam.places import PlaceMemory

    dsn, admin = role_dsn
    assert _grants(), "the role file has no GRANT lines"
    store = PlaceStore(dsn)
    store.connect()
    assert store.available, store.why_down
    assert store.load_places() == []

    # A place is saved, seen again, and comes back after a restart.
    memory = PlaceMemory(threshold=0.25)
    first = memory.observe([1.0, 0.0, 0.0], model="siglip-test", at=T0, caption="a hallway", look_sha256="ab" * 32)
    store.save_place(first.place)
    again = memory.observe([0.99, 0.05, 0.0], model="siglip-test", at=T0 + timedelta(seconds=3), caption="the hallway",
                           look_sha256="cd" * 32)
    assert again.place.place_id == first.place.place_id and not again.is_new
    store.save_place(again.place)
    other = memory.observe([0.0, 1.0, 0.0], model="siglip-test", at=T0 + timedelta(seconds=6), look_sha256="ef" * 32)
    store.save_place(other.place)
    loaded = {p.place_id: p for p in PlaceStore_reload(dsn)}
    assert set(loaded) == {first.place.place_id, other.place.place_id}
    assert loaded[first.place.place_id].visits == 2 and loaded[first.place.place_id].first_seen_at == T0
    assert PlaceMemory(loaded.values(), threshold=0.25).novelty([1.0, 0.0, 0.0], "siglip-test") < 0.01

    # The fit reads the stored segments and stores one table. sql-writer wrote the segment (here: the admin).
    with admin.begin() as conn:
        conn.execute(text(
            "INSERT INTO embodied_roam_segment (segment_id, roam_id, lease_id, seq_no, started_by, intent, started_at,"
            " ended_at, speed_ceiling, trace, events, driven_share, shift_px_total)"
            " VALUES ('s1', 'r1', 'window:juniper:1', 0, 'juniper', 'look around', :a, :b, 180, CAST(:t AS jsonb),"
            " '[]'::jsonb, 1.0, 24.0)"),
            {"a": T0, "b": T0 + timedelta(seconds=8),
             "t": json.dumps([[t * 1000, 150, 150, 80, 30, 1] for t in range(9)])})
    table = store.learn()
    assert "129-160" in table and "3.00" in table  # the speed bin of the one segment, 3 px of shift a second
    with admin.connect() as conn:
        rows = conn.execute(text("SELECT fitted_by, segments, samples, bins FROM body_roam_motion_model")).mappings().all()
    assert len(rows) == 1 and rows[0]["fitted_by"] == "orion-body-roam" and rows[0]["segments"] == 1
    assert rows[0]["samples"] > 0 and rows[0]["bins"]

    # What the role may NOT do: write the tables sql-writer owns.
    from sqlalchemy.exc import ProgrammingError

    with pytest.raises(ProgrammingError, match="permission denied"):
        with store.engine.begin() as conn:
            conn.execute(text("DELETE FROM embodied_roam_segment"))
    store.close()


def PlaceStore_reload(dsn: str):
    from app.place_store import PlaceStore

    fresh = PlaceStore(dsn)
    fresh.connect()
    try:
        return fresh.load_places()
    finally:
        fresh.close()


def _decision(conn, n, place, *, vec, roam="r1", **over):
    from sqlalchemy import text

    row = dict(id=f"d{n}", roam=roam, at=T0 + timedelta(seconds=3 * n), sha=f"{n:02x}" * 32, cap=f"view {n}", place=place,
               vec=json.dumps(vec), model="m", belief=json.dumps({place: 0.9, "place-b": 0.1}), sure=True, state="writing",
               guess=json.dumps({"left": {"way": "left", "next": [["place-b", 0.5], ["NEW", 0.5]]}}),
               options=json.dumps([{"option_id": "left", "summary": "sees sofa", "things": ["sofa"], "free": 0.5},
                                   {"option_id": "hold", "summary": "stop", "things": []}])) | over
    conn.execute(text(
        "INSERT INTO body_roam_decision (decision_id, roam_id, decided_at, intent, look_sha256, look_taken_at, caption,"
        " place_id, options, chosen_by, outcome, look_embedding, embedding_model, belief, place_sure, route_guess, map_state)"
        " VALUES (:id, :roam, :at, 'look around', :sha, :at, :cap, :place, CAST(:options AS jsonb), 'kev', 'chose',"
        " CAST(:vec AS jsonb), :model, CAST(:belief AS jsonb), :sure, CAST(:guess AS jsonb), :state)"), row)


def test_the_map_is_read_written_and_a_place_is_forgotten_and_refused(role_dsn):
    """As the service's own role. After a refusal, no table holds the place, its captions, addresses or embedding."""
    from sqlalchemy import text

    from app.map_keeper import MapKeeper, route_rows
    from app.map_store import MapStore
    from app.place_store import PlaceStore
    from orion.embodiment.roam.places import Place, PlaceMemory

    dsn, admin = role_dsn
    store = PlaceStore(dsn)
    maps = MapStore(store)
    assert maps.open() is not None, store.why_down
    use = maps.use()
    assert (use.minutes, use.first_look_at) == (0.0, None)
    a, b = [1.0, 0.0, 0.25], [0.0, 1.0, 0.0]
    for pid, vec in (("place-a", a), ("place-b", b)):
        store.save_place(Place(pid, T0, T0, 2, f"{pid} caption", "ee" * 32, tuple(vec), "m"))
    with admin.begin() as conn:
        for n, (pid, vec) in enumerate([("place-a", a), ("place-b", b), ("place-a", a), ("place-b", b)]):
            _decision(conn, n, pid, vec=vec)
        conn.execute(text("UPDATE body_roam_decision SET belief = '{\"place-b\": 0.9, \"place-a\": 0.1}', route_guess ="
                          " '{\"left\": {\"way\": \"left\", \"next\": [[\"place-a\", 0.5]]}}' WHERE decision_id = 'd3'"))
        conn.execute(text(
            "INSERT INTO embodied_roam_segment (segment_id, roam_id, lease_id, seq_no, started_by, intent, started_at,"
            " ended_at, speed_ceiling, trace, events, driven_share, shift_px_total) VALUES ('s1', 'r1', 'w', 0, 'juniper',"
            " 'look around', :a, :b, 180, CAST(:t AS jsonb), '[]'::jsonb, 1.0, 24.0)"),
            {"a": T0, "b": T0 + timedelta(seconds=12), "t": json.dumps([[t * 1000, 60, 160, 80, 30, 0] for t in range(13)])})
    use = maps.use()
    assert (round(use.minutes, 2), use.first_look_at) == (0.2, T0)
    assert round(use.with_a_place * 60) == 9  # four looks, 3 s apart: nothing says how long the last one lasted

    keeper = MapKeeper(places=PlaceMemory(), known=False)
    keeper.load(maps.open())
    rows = route_rows(keeper.routes)
    assert {(r["from_place"], r["did"], r["to_place"]): r["tries"] for r in rows} == {
        ("place-a", "left", "place-b"): 2, ("place-b", "left", "place-a"): 1}
    maps.save_routes(rows, replace=True)
    maps.save_routes(rows)

    holds = maps.holds("place-a")
    assert (holds.looks, holds.routes, holds.since) == (2, 2, T0) and "ee" * 32 in holds.pictures
    assert maps.holds("place-x") is None
    assert maps.decisions_stored(["d0", "d3", "never"]) == {"d0", "d3"}
    reach = maps.reach("place-a", holds.embedding, "m", 0.25)
    assert (reach.looks_caught, reach.looks_total, reach.caught_by_middle, reach.looks_not_compared) == (2, 4, 0, 0)
    assert (reach.places_inside, reach.places_total, reach.places_inside_looks) == (0, 1, 0)
    assert reach.unlike_max < 1e-6 and reach.cut_off == 0.25 and reach.cut_off_measured is False
    looks, routes, refusal = maps.forget("place-a", pictures=1, refuse=(holds.embedding, holds.embedding_model),
                                         refusal_id="refusal-asked-for", forgotten_id="forgot-chosen")
    assert maps.has_receipt("forgot-chosen") and not maps.has_receipt("forgot-other")
    assert refusal == "refusal-asked-for" and (looks, routes) == (2, 2) and maps.has_refusal(refusal)
    assert maps.holds("place-a") is None and maps.holds("place-b").looks == 2
    with admin.connect() as conn:
        everything = {t: conn.execute(text(f"SELECT coalesce(string_agg(to_jsonb(x)::text, ' '), '') FROM {t} x")).scalar_one()
                      for t in ("body_roam_decision", "body_place", "body_place_route", "body_place_forgotten",
                                "body_place_refused")}
        gone = conn.execute(text("SELECT options, embedding_model, place_sure FROM body_roam_decision WHERE decision_id = 'd0'")).one()
    for word in ("place-a", "view 0", "view 2", "00" * 32, "02" * 32):
        assert not [t for t, body in everything.items() if word in body], word
    assert [t for t, body in everything.items() if "0.25" in body] == ["body_place_refused"]
    assert [o["things"] for o in gone[0]] == [[], []] and [o["option_id"] for o in gone[0]] == ["left", "hold"]
    assert {o["summary"] for o in gone[0]} == {"forgotten"}
    assert gone[0][0]["free"] == 0.5 and gone[1] == "m" and gone[2] is None
    # The driving time still counts, and nothing brings the place back.
    assert maps.use().minutes == use.minutes
    assert round(maps.use().with_a_place * 60) == 3  # but the gate can only score what still names a place
    stored = maps.open()
    assert [r.refusal_id for r in stored.refusals] == [refusal] and [p.place_id for p in stored.places] == ["place-b"]
    again = MapKeeper(places=PlaceMemory(), known=False)
    again.load(stored)
    assert again.routes.rows == {} and again.refused(a, "m") is True and again.refused(b, "m") is False
    assert maps.unrefuse(refusal) is True and maps.unrefuse(refusal) is False
    store.close()


def test_a_refusal_names_its_whole_reach_with_old_looks_too(role_dsn):
    """Looks from before the map kept no embedding. Each is counted by the middle of its place, or as not known."""
    from sqlalchemy import text

    from app.map_store import MapStore
    from app.place_store import PlaceStore
    from orion.embodiment.roam.places import Place

    def at(unlike):
        near = 1.0 - unlike
        return [near, (1.0 - near ** 2) ** 0.5, 0.0]

    dsn, admin = role_dsn
    with admin.begin() as conn:
        conn.execute(text("DELETE FROM body_roam_decision"))
        conn.execute(text("DELETE FROM body_place"))
    store = PlaceStore(dsn)
    maps = MapStore(store)
    assert maps.open() is not None, store.why_down
    for pid, unlike, model in (("big", 0.0, "m"), ("inside", 0.24, "m"), ("outside", 0.26, "m"), ("other", 0.0, "old-model")):
        store.save_place(Place(pid, T0, T0, 2, None, None, tuple(at(unlike)), model))
    with admin.begin() as conn:
        rows = [("big", None), ("big", None), ("inside", None), ("outside", None), ("other", None), ("gone", None),
                ("big", 0.0), ("big", 0.1), ("inside", 0.2), ("inside", 0.3)]
        for n, (pid, unlike) in enumerate(rows):
            _decision(conn, 100 + n, pid, vec=at(unlike or 0.0), roam="r-reach")
            if unlike is None:
                conn.execute(text("UPDATE body_roam_decision SET look_embedding = NULL, embedding_model = NULL "
                                  "WHERE decision_id = :i"), {"i": f"d{100 + n}"})
        conn.execute(text("UPDATE body_roam_decision SET map_state = NULL WHERE look_embedding IS NULL"))
        conn.execute(text("UPDATE body_roam_decision SET map_state = 'ended' WHERE decision_id = 'd101'"))
    reach = maps.reach("big", at(0.0), "m", 0.25)
    assert (reach.looks_total, reach.looks_caught, reach.caught_by_middle, reach.looks_not_compared) == (10, 6, 3, 2)
    assert (reach.places_total, reach.places_inside, reach.places_inside_looks) == (3, 1, 3)
    assert (reach.outside_by_middle, reach.stand_in_places) == (1, ["big", "gone", "inside", "other"])
    assert (round(reach.unlike_median, 3), round(reach.unlike_max, 3)) == (0.1, 0.2)
    # A place first seen after the map's end is counted by its middle, like an old one. Forgetting gates on that count.
    with admin.begin() as conn:
        conn.execute(text("DELETE FROM body_roam_decision WHERE decision_id <> 'd101'"))
    assert maps.reach("big", at(0.0), "m", 0.25).caught_by_middle == 1
    with admin.begin() as conn:
        conn.execute(text("UPDATE body_roam_decision SET look_embedding = CAST('[1.0, 0.0, 0.0]' AS jsonb), embedding_model = 'm'"))
    reach = maps.reach("big", at(0.0), "m", 0.25)
    assert (reach.looks_caught, reach.caught_by_middle, reach.looks_not_compared) == (1, 0, 0)
    store.close()


def test_forgetting_one_place_keeps_every_route_of_the_others(role_dsn):
    """The routes are worked out again from the stored rows and then replace the stored ones (Orion's question, PR #6030)."""
    import asyncio

    from sqlalchemy import text

    from app.forgetting import Forgetting
    from app.map_keeper import MapKeeper, route_rows
    from app.map_store import MapStore
    from app.place_store import PlaceStore
    from orion.embodiment.roam.places import Place, PlaceMemory
    from orion.schemas.physical_body_roam import BodyPlaceRequestV1

    dsn, admin = role_dsn
    vec = {"place-a": [1.0, 0.0, 0.0], "place-b": [0.0, 1.0, 0.0], "place-c": [0.0, 0.0, 1.0]}
    store = PlaceStore(dsn)
    maps = MapStore(store)
    assert maps.open() is not None, store.why_down
    for pid, v in vec.items():
        store.save_place(Place(pid, T0, T0, 2, None, None, tuple(v), "m"))
    # r1 passes through a between b and c. r2 never sees a. r3 saw nothing but a, so no look of it names a place later.
    with admin.begin() as conn:
        conn.execute(text("DELETE FROM body_roam_decision"))
        conn.execute(text("DELETE FROM embodied_roam_segment"))
        for r, seen in (("r1", "bcabc"), ("r2", "bcbc"), ("r3", "aa")):
            for n, p in enumerate(seen):
                _decision(conn, n, f"place-{p}", vec=vec[f"place-{p}"], roam=r, id=f"{r}-{n}")
            conn.execute(text(
                "INSERT INTO embodied_roam_segment (segment_id, roam_id, lease_id, seq_no, started_by, intent, started_at,"
                " ended_at, speed_ceiling, trace, events, driven_share, shift_px_total) VALUES (:s, :s, 'w', 0, 'juniper',"
                " 'look around', :a, :b, 180, CAST(:t AS jsonb), '[]'::jsonb, 1.0, 24.0)"),
                {"s": r, "a": T0, "b": T0 + timedelta(seconds=15), "t": json.dumps([[t * 1000, 60, 160, 80, 30, 0] for t in range(16)])})
    keeper = MapKeeper(places=PlaceMemory(), known=False)
    keeper.load(maps.open())
    maps.save_routes(route_rows(keeper.routes), replace=True)

    def stored():
        with admin.connect() as conn:
            return {tuple(r) for r in conn.execute(text("SELECT from_place, did, to_place, tries FROM body_place_route"))}

    before = stored()
    others = {r for r in before if "place-a" not in (r[0], r[2])}
    assert others == {("place-b", "left", "place-c", 4), ("place-c", "left", "place-b", 1)} and others != before

    async def yes(*_):
        return True

    async def none(*_):
        return 0

    async def go():
        f = Forgetting(keeper=keeper, store=maps, picture_there=yes, drop_picture=none, bets=none,
                       since_roam_s=lambda: 1000.0, db_lock=asyncio.Lock())
        ask = dict(request_id="q", correlation_id="c", op="forget", target_id="place-a")
        code = (await f.answer(BodyPlaceRequestV1(**ask))).code
        return await f.answer(BodyPlaceRequestV1(**ask, code=code))

    keeper.routes.rows.clear()  # what memory held before does not matter
    assert asyncio.run(go()).done
    assert stored() == others
    store.close()


def test_a_planner_that_cannot_read_the_refusals_is_down(role_dsn):
    from sqlalchemy import text

    from app.map_store import MapStore
    from app.place_store import PlaceStore

    dsn, admin = role_dsn
    with admin.begin() as conn:
        conn.execute(text("REVOKE SELECT ON body_place_refused FROM orion_body_roam"))
    store = PlaceStore(dsn)
    assert MapStore(store).open() is None and not store.available and "body_place_refused" in store.why_down


def test_an_unreachable_database_is_said_and_does_not_raise():
    from app.place_store import PlaceStore

    store = PlaceStore("postgresql://nobody:x@127.0.0.1:1/none")
    store.connect()
    assert not store.available and store.why_down
    empty = PlaceStore("")
    empty.connect()
    assert not empty.available and "BODY_ROAM_PG_DSN" in empty.why_down
