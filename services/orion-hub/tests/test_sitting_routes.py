"""The sitting (scripts/sitting_routes.py): what is picked, that the page stays blind, answers, corrections, the result.

Pure checks first, then the REAL routes against a throwaway Postgres with the real migrations (set
ORION_MEMORY_EPISODE_TEST_DATABASE_URL, the admin DSN of a throwaway server; each test creates and drops its own
database). Synthetic rows only.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import sys
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import sitting_routes as sr  # noqa: E402

ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
SQL = REPO_ROOT / "services" / "orion-sql-db"
MIGRATIONS = [SQL / f"manual_migration_{f}.sql" for f in (
    "walkway_camera_v1", "walkway_privacy_v2", "vision_confirm_asks_v1", "vision_ask_names_v1", "person_record_v1",
    "person_merge_v1", "vision_office_session_v1", "vision_visit_belief_v1", "sitting_pictures_v1")]
BEFORE_PICTURES = MIGRATIONS[:-1]
needs_pg = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
T0 = datetime(2026, 12, 20, 4, 12, tzinfo=timezone.utc)      # 9:12 PM on the 19th in Denver


def thumb(n: int) -> str:
    return f"thumb:{n:064x}"


# --- pure ----------------------------------------------------------------------------------------------

def test_the_page_and_routes_are_on_the_hub_and_open_from_its_own_tile() -> None:
    main = (HUB_ROOT / "scripts" / "main.py").read_text()
    assert "from scripts.sitting_routes import router as sitting_router" in main and "app.include_router(sitting_router)" in main
    index = (HUB_ROOT / "templates" / "index.html").read_text()
    assert index.index('id="peopleCard"') < index.index('id="sittingCard"') < index.index('data-hub-pop-open="hubPopSitting"')
    assert 'id="hubPopSitting" class="hub-pop"' in index and 'src="/static/js/sitting.js?v={{HUB_UI_ASSET_VERSION}}"' in index
    page = (HUB_ROOT / "templates" / "sitting.html").read_text()
    for html in (index, page):      # one style for both
        assert 'href="/static/css/sitting.css?v={{HUB_UI_ASSET_VERSION}}"' in html
    assert "<style" not in page and (HUB_ROOT / "static/css/sitting.css").is_file()
    assert 'src="/static/js/sitting.js?v={{HUB_UI_ASSET_VERSION}}"' in page and (HUB_ROOT / "static/js/sitting.js").is_file()


def _rows(camera: str, person: str, n: int, clue: str = "face") -> list[dict]:
    return [{"id": f"{camera}/{person}/{clue}{i}", "stream_id": camera, "person_label": person, "top_clue": clue} for i in range(n)]


def _cameras(got) -> dict:
    return dict(Counter(g.split("/")[0] for g in got))


def test_beliefs_are_capped_per_person_whatever_the_spelling() -> None:
    rows = _rows("carbon", "Ana", 500) + _rows("carbon", "ana ", 500) + [r for i in range(8) for r in _rows("carbon", f"P{i}", 40)]
    got = sr.pick_beliefs(rows, random.Random(1))
    people = Counter(g.split("/")[1].strip().lower() for g in got)
    assert len(got) == len(set(got)) == 70 and max(people.values()) <= 10 and len(people) == 9     # everybody gets a turn
    assert sr.pick_beliefs(rows, random.Random(2)) != got


def test_cameras_that_can_reach_twenty_do_and_the_next_sitting_fills_the_others() -> None:
    cams = ("carbon", "walkway", "doorbell", "cam0")
    rows = [r for c in cams for i in range(12) for r in _rows(c, f"P{i}", 9)]
    first = _cameras(sr.pick_beliefs(rows, random.Random(1)))
    assert sum(first.values()) == 70 and sorted(first.values())[1] >= 20        # three of the four can pass now
    short = min(first, key=first.get)
    checks = [{"clue": "face", "stream_id": c, "said_label": f"P{i % 8}", "verdict": "right"} for c in cams if c != short for i in range(20)]
    then = _cameras(sr.pick_beliefs(rows, random.Random(2), checks))
    assert then[short] >= 20


def test_a_camera_that_cannot_reach_twenty_waits_and_enlarged_faces_come_last() -> None:
    rows = [r for i in range(9) for r in _rows("carbon", f"P{i}", 9)] + _rows("walkway", "Bo", 30)
    assert _cameras(sr.pick_beliefs(rows, random.Random(1)))["walkway"] == 10
    small = [r for i in range(9) for r in _rows("walkway", f"Q{i}", 9, "face_enlarged")]
    got = sr.pick_beliefs(rows + small, random.Random(1))
    assert len(got) == 70 and sum("enlarged" in g for g in got) == 20           # enough of them to be judged, and no more


def test_the_picker_counts_like_the_gate_so_a_regular_cannot_use_up_the_sitting() -> None:
    """One regular with many visits, and a few others with one each: the regular's visits past ten add nothing at that camera."""
    from orion.vision.belief_gate import gate

    checks: list[dict] = []
    for sitting in range(4):
        rows = _rows("carbon", "Ana", 40) + [r for i in range(8) for r in _rows("carbon", f"P{i}", 2)]
        got = sr.pick_beliefs(rows, random.Random(sitting), checks)
        checks += [{"clue": "face", "stream_id": "carbon", "said_label": g.split("/")[1], "verdict": "right"} for g in got]
        assert sum(c["said_label"] == "Ana" for c in checks) == 10
    assert gate(checks)[("face", "carbon")].checked == len(checks)      # nothing she checked was for nothing


def test_ten_at_one_camera_still_leaves_room_at_another() -> None:
    checks = [{"clue": "face", "stream_id": "carbon", "said_label": "Ana", "verdict": "right"}] * 10
    assert len(sr.pick_beliefs(_rows("carbon", "Ana", 30) + _rows("walkway", "Ana ", 5), random.Random(1), checks)) == 5


def test_a_short_supply_gives_what_there_is() -> None:
    assert len(sr.pick_beliefs(_rows("walkway", "Ana", 30) + _rows("doorbell", "Bo", 3), random.Random(1))) == 13
    assert sr.pick_beliefs([], random.Random(1)) == []
    assert len(sr.pick_joined(_rows("walkway", "Ana", 7), random.Random(1))) == 7
    assert len(sr.pick_joined(_rows("walkway", "Ana", 90), random.Random(1))) == 30


def test_the_time_is_denver_time() -> None:
    assert sr._when(T0) == "Saturday 19 December, 9:12 PM"
    assert sr._when(datetime(2026, 7, 1, 6, 5, tzinfo=timezone.utc)) == "Wednesday 1 July, 12:05 AM"


def test_sitting_js_cases_pass_under_node() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not on PATH -- sitting.test.js was NOT executed")
    got = subprocess.run([node, "--test", "--test-reporter=tap", str(HUB_ROOT / "static/js/sitting.test.js")],
                         capture_output=True, text=True, timeout=60)
    assert got.returncode == 0 and "# fail 0" in got.stdout and "# pass 8" in got.stdout, got.stdout + got.stderr


# --- real Postgres -------------------------------------------------------------------------------------

def _run(body, migrations=MIGRATIONS):
    async def _go():
        import asyncpg
        import httpx
        from fastapi import FastAPI

        name = f"sitting_{uuid.uuid4().hex[:10]}"
        admin = await asyncpg.connect(ADMIN_DSN)
        await admin.execute(f'CREATE DATABASE "{name}"')
        pool = await asyncpg.create_pool(dsn=ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}", min_size=1, max_size=4)
        try:
            for f in migrations:
                await pool.execute(f.read_text())
            # manual_migration_vision_split_v1.sql, without its CONCURRENTLY index
            await pool.execute("ALTER TABLE vision_crop_observation ADD COLUMN IF NOT EXISTS individual_id TEXT")
            app = FastAPI()
            app.include_router(sr.router)
            app.state.memory_pg_pool = pool
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub") as client:
                await body(pool, client)
        finally:
            await pool.close()
            await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            await admin.close()

    asyncio.run(_go())


_N = iter(range(1, 10 ** 6))


async def _crop(pool, *, at, stream="walkway", face=True, picture=True, individual=None) -> str:
    n = next(_N)
    await pool.execute(
        "INSERT INTO vision_crop_observation (crop_id, observation_id, stream_id, observed_at, label, score, box_xyxy, thumb_ref, "
        "face_thumb_ref, face_embedding, individual_id) VALUES ($1, $1, $2, $3, 'person', 0.9, '{0,0,1,1}', $4, $5, $6, $7)",
        f"crop{n}", stream, at, thumb(n * 2) if picture else None, thumb(n * 2 + 1) if picture and face else None,
        [1.0, 0.0] if face else None, individual)
    return f"crop{n}"


async def _belief(pool, person, *, at=T0, stream="walkway", kind="known", shadow=True, revoked=None, crops=None, clue="face",
                  model="face-belief-v2", decided=None, clues=None) -> str:
    crops = crops if crops is not None else [await _crop(pool, at=at, stream=stream)]
    bid = f"v{next(_N)}#0"
    await pool.execute(
        "INSERT INTO vision_visit_belief (belief_id, visit_id, visit_kind, stream_id, crop_ids, answer_kind, person_label, top_clue, "
        "model_version, shadow, started_at, ended_at, decided_at, revoked_at, clues) VALUES ($1, $1, 'story', $2, $3, $4, $5, $6, $7, $8, "
        "$9, $9, coalesce($11, now()), $10, $12::jsonb)", bid, stream, crops, kind, person, clue, model, shadow, at, revoked, decided,
        json.dumps(clues or {}))
    return bid


async def _named_group(pool, iid, name, *, stream="walkway", kind="person") -> None:
    await pool.execute(
        "INSERT INTO vision_individual (individual_id, stream_id, kind, centroid, first_seen_at, last_seen_at, label, labeled_at) "
        "VALUES ($1, $2, $3, '{1,0}', $4, $4, $5, $4)", iid, stream, kind, T0, name)


async def _sighting(pool, iid, *, at, faces=(False,), stream="walkway", **flags) -> list[str]:
    crops = [await _crop(pool, at=at + timedelta(seconds=i), face=f, individual=iid, stream=stream) for i, f in enumerate(faces)]
    await pool.execute(
        "INSERT INTO vision_individual_sighting (sighting_id, individual_id, stream_id, started_at, ended_at, stationary, zone_no_embed) "
        "VALUES ($1, $2, $3, $4, $5, $6, $7)", f"s{next(_N)}", iid, stream, at, at + timedelta(seconds=len(faces)),
        flags.get("stationary", False), flags.get("zone_no_embed", False))
    return crops


async def _people(pool) -> None:
    await pool.execute("INSERT INTO person (person_id, display_name, role, status, merged_into) VALUES "
                       "('p-ana', 'Ana', 'other', 'active', NULL), ('p-bo', 'Bo', 'other', 'active', NULL), "
                       "('p-annie', 'Annie', 'other', 'active', 'p-ana'), ('p-van', 'Parcel van', 'other', 'not_a_person', NULL), "
                       "('p-dog', 'Rex', 'animal', 'active', NULL), ('p-orion', 'Orion', 'self', 'active', NULL)")


async def _start(client) -> dict:
    r = await client.post("/api/sitting/start")
    assert r.status_code == 200, r.text
    return r.json()


@needs_pg
def test_only_named_unchecked_visits_with_a_picture_are_picked() -> None:
    async def body(pool, client):
        good = await _belief(pool, "Ana")
        await _belief(pool, "Ana", kind="unclear", clue=None)
        await _belief(pool, "Ana", revoked=T0)
        await _belief(pool, "Ana", crops=[await _crop(pool, at=T0, picture=False)])
        await _belief(pool, "Ana", crops=["deleted"])
        state = (await client.get("/api/sitting")).json()
        assert state.pop("last_looked") == sr._when(await pool.fetchval("SELECT max(decided_at) FROM vision_visit_belief"))
        assert state == {"ok": True, "open": None, "ready": 1, "named_visits": 1, "goal": 60, "last_sitting": None, "who": 0,
                         "gate": {"clue": "Face", "checked": 0, "needed": 60, "wrong": 0, "allowed": 1, "passed": False,
                                  "could": 1, "could_people": 1, "people_needed": 8}}
        assert await pool.fetchval("SELECT count(*) FROM vision_belief_check") == 0       # looking writes nothing
        got = await _start(client)
        row = dict(await pool.fetchrow("SELECT * FROM vision_belief_check"))
        assert (row["belief_id"], row["source"], row["clue"], row["said_label"], row["was_told"], row["model_version"], row["seen_at"],
                row["verdict"]) == (good, "belief", "face", "Ana", False, "face-belief-v2", T0, None)
        assert row["crop_ids"] == await pool.fetchval("SELECT crop_ids FROM vision_visit_belief WHERE belief_id = $1", good)
        # Checked once is checked for good.
        await client.post(f"/api/sitting/checks/{got['cards'][0]['check_id']}/answer", json={"verdict": "right"})
        r = await client.post("/api/sitting/start")
        assert (r.status_code, r.json()["detail"]) == (409, "nothing_to_check")

    _run(body)


@needs_pg
def test_a_visit_still_going_on_or_named_from_saved_copies_is_not_picked() -> None:
    async def body(pool, client):
        now = datetime.now(timezone.utc)
        for sid, last in (("open", now), ("over", now - timedelta(hours=1))):
            bid = await _belief(pool, "Ana", at=now - timedelta(hours=2), stream="carbon")
            await pool.execute("UPDATE vision_visit_belief SET visit_id = $1 WHERE belief_id = $2", sid, bid)
            await pool.execute("INSERT INTO vision_office_session (session_id, stream_id, status, started_at, last_seen_at) "
                               "VALUES ($1, 'carbon', 'open', $2, $3)", sid, now - timedelta(hours=3), last)
        await _belief(pool, "Ana", at=now - timedelta(minutes=5))
        # Over for days, but decided half way: the writer stopped before the visit had been over for 30 minutes.
        await _belief(pool, "Ana", decided=T0 + timedelta(minutes=10))
        bid = await _belief(pool, "Ana", stream="carbon", decided=T0 + timedelta(minutes=40))
        await pool.execute("UPDATE vision_visit_belief SET visit_id = 'long' WHERE belief_id = $1", bid)
        await pool.execute("INSERT INTO vision_office_session (session_id, stream_id, status, started_at, last_seen_at) "
                           "VALUES ('long', 'carbon', 'open', $1, $2)", T0, T0 + timedelta(hours=1))
        await _belief(pool, "Ana", clue="face_saved")
        await _start(client)
        assert await pool.fetch("SELECT b.visit_id FROM vision_belief_check JOIN vision_visit_belief b USING (belief_id)") == [("over",)]

    _run(body)


@needs_pg
def test_a_body_card_is_never_from_a_day_without_a_named_one() -> None:
    async def body(pool, client):
        await _people(pool)
        await _named_group(pool, "g-bo", "Bo")
        for hour in (1, 5, 9, 27):              # Denver: 10 PM on the 19th, 2 AM and 6 AM on the 20th, midnight of the 21st
            await _sighting(pool, "g-bo", at=T0 + timedelta(hours=hour))
        await _belief(pool, "Ana", at=T0 + timedelta(hours=6))              # one named visit is a whole day, not one moment
        await _start(client)
        rows = await pool.fetch("SELECT seen_at FROM vision_belief_check WHERE source = 'body_join' ORDER BY seen_at")
        assert [r["seen_at"] for r in rows] == [T0 + timedelta(hours=5), T0 + timedelta(hours=9)]

    _run(body)


def test_the_days_end_before_a_visit_that_may_still_go_on() -> None:
    assert sr.whole_days([T0], T0 + timedelta(hours=1))[1] == T0 + timedelta(minutes=30)


@needs_pg
def test_two_names_she_merged_are_one_person_to_the_picker_and_the_result() -> None:
    async def body(pool, client):
        await _people(pool)                                                  # Annie was merged into Ana
        for i in range(60):
            await pool.execute(
                "INSERT INTO vision_belief_check (check_id, sitting_id, source, stream_id, clue, said_label, was_told, model_version, "
                "seen_at, picked_at, verdict, answered_at) VALUES ($1, 'old', 'belief', 'walkway', 'face', $2, false, 'face-belief-v2', $3, $3, 'right', $3)",
                f"old{i}", ("Ana", "Annie", *(f"P{n}" for n in range(6)))[i % 8], T0)
        for name in ("Ana", "Annie", "Bo"):
            for i in range(3):
                await _belief(pool, name, at=T0 + timedelta(minutes=i))
        got = await _start(client)
        assert sorted(c["name"] for c in got["cards"]) == ["Bo"] * 3         # Ana has her ten already
        for c in got["cards"]:
            await client.post(f"/api/sitting/checks/{c['check_id']}/answer", json={"verdict": "unsure"})
        (cam,) = (await client.get(f"/api/sitting/{got['sitting_id']}/result")).json()["cameras"]
        assert not cam["passed"] and "7 of 8 people" in cam["why"]

    _run(body)


@needs_pg
def test_going_on_with_a_finished_sitting_never_picks_a_new_one() -> None:
    async def body(pool, client):
        await _belief(pool, "Ana")
        got = await _start(client)
        cid = got["cards"][0]["check_id"]
        await client.post(f"/api/sitting/checks/{cid}/answer", json={"verdict": "right"})
        await _belief(pool, "Ana", at=T0 + timedelta(hours=1))
        again = (await client.post("/api/sitting/start", json={"sitting_id": got["sitting_id"]})).json()
        assert (again["sitting_id"], again["answered"], again["last_answered"]) == (got["sitting_id"], 1, cid)
        assert [c["answered"] for c in again["cards"]] == [True]
        assert await pool.fetchval("SELECT count(*) FROM vision_belief_check") == 1
        r = await client.post("/api/sitting/start", json={"sitting_id": "nope"})
        assert (r.status_code, r.json()["detail"]) == (404, "sitting_not_found")
        assert (await _start(client))["sitting_id"] != got["sitting_id"]     # "Start" still makes the next one

    _run(body)


@needs_pg
def test_todays_rule_gives_only_visits_a_body_look_named(monkeypatch) -> None:
    monkeypatch.setattr(sr, "BODY_JOIN_DAYS", timedelta(days=36500))         # no named visit here to take the days from

    async def body(pool, client):
        await _people(pool)
        await _named_group(pool, "g-ana", "Ana")
        await _named_group(pool, "g-zelda", "Zelda Quux")                               # no person row: a "no" would tell Orion the name
        await _sighting(pool, "g-zelda", at=T0 + timedelta(hours=1))
        await _named_group(pool, "g-dog", "Rex", kind="dog")
        await _named_group(pool, "g-none", None)
        hour = timedelta(hours=1)
        joined = await _sighting(pool, "g-ana", at=T0 + hour, faces=(False, True))      # opened by the body, a face came later
        await _sighting(pool, "g-ana", at=T0 - hour)                                    # before she named the group
        await _sighting(pool, "g-ana", at=T0 + 2 * hour, faces=(True, False))           # opened by the face
        await _sighting(pool, "g-ana", at=T0 + 3 * hour, stationary=True)
        await _sighting(pool, "g-ana", at=T0 + 4 * hour, zone_no_embed=True)
        judged = await _sighting(pool, "g-ana", at=T0 + 5 * hour)
        await pool.execute("INSERT INTO vision_ask_picture_verdict (ask_id, image_ref, picture_index, individual_id, verdict, crop_id, "
                           "answered_at) VALUES ('a', 'x', 0, 'g-ana', 'same', $1, $2)", judged[0], T0)
        await _sighting(pool, "g-dog", at=T0 + hour)
        await _sighting(pool, "g-none", at=T0 + hour)
        await _named_group(pool, "g-bo", "Bo")
        await pool.execute("UPDATE vision_individual SET labeled_at = '2026-09-01' WHERE individual_id = 'g-bo'")
        await _sighting(pool, "g-bo", at=datetime(2026, 10, 15, 12, tzinfo=timezone.utc))      # joined by the rule before BODY_RULE_SINCE
        got = await _start(client)
        row = dict(await pool.fetchrow("SELECT * FROM vision_belief_check"))
        assert got["total"] == 1
        assert (row["source"], row["individual_id"], row["belief_id"], row["clue"], row["said_label"], row["was_told"], row["crop_ids"],
                row["model_version"]) == ("body_join", "g-ana", None, "body_join", "Ana", True, joined, "body-join-v1")
        await client.post(f"/api/sitting/checks/{row['check_id']}/answer", json={"verdict": "right"})
        # The same visit is not offered again, not even after a late picture moved its start.
        await _crop(pool, at=T0 + hour - timedelta(seconds=5), face=False, individual="g-ana")
        await pool.execute("UPDATE vision_individual_sighting SET started_at = $1 WHERE started_at = $2",
                           T0 + hour - timedelta(seconds=5), T0 + hour)
        assert (await client.get("/api/sitting")).json()["ready"] == 0

    _run(body)


@needs_pg
def test_the_page_cannot_tell_the_two_kinds_of_card_apart() -> None:
    async def body(pool, client):
        await _people(pool)
        for i in range(6):
            await _belief(pool, "Ana", at=T0 + timedelta(hours=1.5 * i))
        await _named_group(pool, "g-bo", "Bo")
        for i in range(1, 7):
            await _sighting(pool, "g-bo", at=T0 + timedelta(hours=i))
        got = await _start(client)
        assert got["total"] == 12
        assert {frozenset(c) for c in got["cards"]} == {frozenset(("check_id", "camera", "when", "name", "pictures", "answered"))}
        text = json.dumps(got)
        for tell in ("body", "belief", "source", "clue", "shadow", "told", "model", "individual", "g-bo", "stream"):
            assert tell not in text, tell
        assert all(re.fullmatch(r"[0-9a-f]{32}", c["check_id"]) for c in got["cards"])
        # The order she sees mixes the two (12 random ids: sorted apart once in 462 runs per side).
        order = [c["name"] for c in got["cards"]]
        assert [c["check_id"] for c in got["cards"]] == sorted(c["check_id"] for c in got["cards"])
        assert sorted(order) == ["Ana"] * 6 + ["Bo"] * 6
        assert got["people"] == [{"person_id": "p-ana", "name": "Ana"}, {"person_id": "p-bo", "name": "Bo"}]
        # An answer tells nothing either, and neither does the result before the end.
        r = (await client.post(f"/api/sitting/checks/{got['cards'][0]['check_id']}/answer", json={"verdict": "right"})).json()
        assert set(r) == {"ok", "sitting_id", "total", "answered", "last_answered", "answered_ids", "people"} and r["people"] == got["people"]
        assert r["answered_ids"] == [got["cards"][0]["check_id"]]
        r = await client.get(f"/api/sitting/{got['sitting_id']}/result")
        assert (r.status_code, r.json()["detail"]) == (409, "sitting_not_finished")

    _run(body)


@needs_pg
def test_pictures_are_faces_first_and_spread_over_the_visit() -> None:
    async def body(pool, client):
        faces = [await _crop(pool, at=T0 + timedelta(minutes=i)) for i in range(20)]
        bodies = [await _crop(pool, at=T0 + timedelta(minutes=i), face=False) for i in range(20)]
        await _belief(pool, "Ana", crops=faces)
        await _belief(pool, "Bo", crops=bodies)
        await _belief(pool, "Cy", crops=[x for pair in zip(faces, bodies) for x in pair])
        cards = {c["name"]: c["pictures"] for c in (await _start(client))["cards"]}
        refs = {r["crop_id"]: r for r in await pool.fetch("SELECT crop_id, thumb_ref, face_thumb_ref FROM vision_crop_observation")}
        # A close-up and the whole figure of one crop are one picture.
        assert cards["Ana"] == [{"crop_id": faces[i], "refs": [refs[faces[i]]["face_thumb_ref"], refs[faces[i]]["thumb_ref"]]}
                                for i in (0, 4, 7, 10, 14, 17)]
        assert cards["Bo"] == [{"crop_id": bodies[i], "refs": [refs[bodies[i]]["thumb_ref"]]} for i in (0, 4, 7, 10, 14, 17)]
        assert [p["crop_id"] for p in cards["Cy"]] == [faces[i] for i in (0, 5, 10, 15)] + [bodies[i] for i in (0, 10)]

    _run(body)


@needs_pg
def test_a_sitting_is_resumed_and_a_double_tap_makes_only_one() -> None:
    async def body(pool, client):
        for i in range(4):
            await _belief(pool, "Ana", at=T0 + timedelta(minutes=i))
        await asyncio.gather(*(pool.fetchval("SELECT pg_sleep(0.05)") for _ in range(4)))      # four open connections: a real race
        a, *others = await asyncio.gather(*(client.post("/api/sitting/start") for _ in range(4)))
        assert {r.json()["sitting_id"] for r in others} == {a.json()["sitting_id"]}
        assert await pool.fetchval("SELECT count(*) FROM vision_belief_check") == 4
        first = a.json()["cards"][0]["check_id"]
        await client.post(f"/api/sitting/checks/{first}/answer", json={"verdict": "unsure"})
        await _belief(pool, "Bo")                                             # new visits wait for the next sitting
        state = (await client.get("/api/sitting")).json()["open"]
        assert state == {"sitting_id": a.json()["sitting_id"], "total": 4, "answered": 1, "last_answered": first}
        again = await _start(client)
        assert [c["check_id"] for c in again["cards"]] == [c["check_id"] for c in a.json()["cards"]]
        assert [c["answered"] for c in again["cards"]] == [True, False, False, False]

    _run(body)


@needs_pg
def test_answers_corrections_and_undo() -> None:
    async def body(pool, client):
        await _people(pool)
        await _belief(pool, "Ana", shadow=False)
        cid = (await _start(client))["cards"][0]["check_id"]

        async def answer(verdict, **who):
            return await client.post(f"/api/sitting/checks/{cid}/answer", json={"verdict": verdict, "who": who or None})

        async def change(verdict, **who):
            await client.post(f"/api/sitting/checks/{cid}/undo")
            return await answer(verdict, **who)

        async def check():
            return tuple(await pool.fetchrow("SELECT verdict, true_label, answered_at IS NOT NULL FROM vision_belief_check"))

        async def corrections(live=True):
            return [tuple(r) for r in await pool.fetch("SELECT check_id, said_label, true_label, was_told, seen_at, stream_id FROM "
                                                       "vision_name_correction WHERE (withdrawn_at IS NULL) = $1", live)]

        assert (await answer("right")).json()["answered"] == 1
        assert await check() == ("right", "Ana", True) and await corrections() == []

        assert (await change("wrong", kind="known", person_id="p-bo")).status_code == 200
        at = await pool.fetchval("SELECT answered_at FROM vision_belief_check")
        assert await check() == ("wrong", "Bo", True)
        assert await corrections() == [(cid, "Ana", "Bo", True, T0, "walkway")]
        await answer("wrong", kind="known", person_id="p-bo")                # the same answer twice
        assert await corrections() == [(cid, "Ana", "Bo", True, T0, "walkway")] and await corrections(False) == []
        assert await pool.fetchval("SELECT answered_at FROM vision_belief_check") == at

        await change("wrong", kind="stranger")
        assert await check() == ("wrong", None, True)
        assert [c[2] for c in await corrections()] == [None] and [c[2] for c in await corrections(False)] == ["Bo"]

        await change("right")                                                # changed her mind
        assert await corrections() == [] and len(await corrections(False)) == 2

        await change("wrong", kind="known", person_id="p-bo")
        assert (await client.post(f"/api/sitting/checks/{cid}/undo")).json()["answered"] == 0
        assert await check() == (None, None, False) and await corrections() == []
        assert (await client.post(f"/api/sitting/checks/{cid}/undo")).status_code == 200     # twice: nothing more happens
        assert await answer("unsure") and await check() == ("unsure", None, True) and await corrections() == []

    _run(body)


@needs_pg
def test_a_typed_name_makes_a_person_and_reaches_orion(caplog) -> None:
    """The row is the one a camera card would make, so naming them on a camera later joins it (orion/person_model/record.py)."""
    from orion.person_model.record import minted_person_id
    from orion.situational.face_names import corrections_line
    from scripts import people_routes

    async def body(pool, client):
        await _people(pool)
        for i in range(2):
            await _belief(pool, "Ana", shadow=False, at=T0 + timedelta(minutes=i))
        one, two = (c["check_id"] for c in (await _start(client))["cards"])

        async def typed(cid, name):
            await client.post(f"/api/sitting/checks/{cid}/undo")
            r = await client.post(f"/api/sitting/checks/{cid}/answer", json={"verdict": "wrong", "who": {"kind": "other", "name": name}})
            assert r.status_code == 200, r.text
            told = await pool.fetchval("SELECT true_label FROM vision_name_correction WHERE check_id = $1 AND withdrawn_at IS NULL", cid)
            assert await pool.fetchval("SELECT true_label FROM vision_belief_check WHERE check_id = $1", cid) is not None
            return told, [p["name"] for p in r.json()["people"]]

        async def shown():
            return [r["display_name"] for r in await pool.fetch(people_routes._LIST_SQL.format(said=people_routes.said_in_a_sitting(True)), 50)]

        assert await typed(one, "  Zelda   Quux ") == ("Zelda Quux", ["Ana", "Bo", "Zelda Quux"])
        row = await pool.fetchrow("SELECT person_id, role, status FROM person WHERE display_name = 'Zelda Quux'")
        assert tuple(row) == (minted_person_id("zelda quux"), "other", "active") and "Zelda Quux" in await shown()
        read = await pool.fetch("SELECT said_label, true_label, stream_id, seen_at FROM vision_name_correction WHERE withdrawn_at IS NULL")
        assert "took somebody for Ana. Juniper says it was Zelda Quux" in corrections_line(read, T0, timezone.utc)
        # The same person again, other spelling: one row, and the name as it is in the list.
        assert (await typed(two, "zelda quüx"))[0] == "Zelda Quux"
        assert await pool.fetchval("SELECT count(*) FROM person WHERE display_name ILIKE 'zelda%'") == 1
        # Taken back everywhere: nobody is offered a typo. Typed again, they are back.
        for cid in (one, two):
            await client.post(f"/api/sitting/checks/{cid}/undo")
        assert "Zelda Quux" not in [p["name"] for p in (await client.post("/api/sitting/start")).json()["people"]] + await shown()
        assert await typed(one, "Zelda Quux") == ("Zelda Quux", ["Ana", "Bo", "Zelda Quux"])
        assert "Zelda" not in caplog.text
        # Typing somebody who is in the list is the same as picking them.
        assert (await typed(one, "bo"))[0] == "Bo"
        # A row no list shows, with an accent: she reads the name back as that row has it.
        await pool.execute("INSERT INTO person (person_id, display_name) VALUES ('person-x', 'Zoë')")
        told, listed = await typed(one, "Zoe")
        assert told == "Zoë" and "Zoë" in listed and "Zoë" in await shown()

    caplog.set_level("INFO")
    _run(body)


@needs_pg
@pytest.mark.parametrize("name, hidden", [
    ("zelda quux", "Zelda"), ("Zelda quux", "Zelda"), ("mail carrier", "Mail"), ("Orion", "Orion"),
    ("Quillon (Zelda)", "Zelda"), ("Quillon's sister Zelda", "Zelda"), ("Vantreese, Zelda", "Zelda"), ("Quillon with Zelda", "Zelda"),
    ("Rex", "Rex"), ("Xander Quux", "Xander"), ("Marlow", "Marlow")])       # a pet; marked not a person; a row in small letters
def test_a_name_the_github_check_would_not_know_stays_on_her_answer(name, hidden) -> None:
    from orion.memory.mesh_edge import PERSON_NAMES_SQL
    from orion.privacy.public_text import holds_name, name_hashes

    async def body(pool, client):
        await _people(pool)
        await pool.execute("INSERT INTO person (person_id, display_name, status) VALUES ('x1', 'Xander Quux', 'not_a_person'), "
                           "('person-x2', 'marlow', 'active')")
        await _belief(pool, "Ana", shadow=False)
        cid = (await _start(client))["cards"][0]["check_id"]
        before = await pool.fetchval("SELECT count(*) FROM person")
        r = await client.post(f"/api/sitting/checks/{cid}/answer", json={"verdict": "wrong", "who": {"kind": "other", "name": name}})
        assert r.status_code == 200 and [p["name"] for p in r.json()["people"]] == ["Ana", "Bo"]
        assert (await pool.fetchval("SELECT true_label FROM vision_belief_check")).lower() == name.lower()
        knows = name_hashes(r["text"] for r in await pool.fetch(PERSON_NAMES_SQL))
        assert not holds_name(f"I saw {hidden} today", set(), knows)          # so Orion must not read it
        assert await pool.fetchval("SELECT true_label FROM vision_name_correction") is None
        assert await pool.fetchval("SELECT count(*) FROM person") == before

    _run(body)


@needs_pg
def test_a_refused_name_leaves_no_person_behind() -> None:
    async def body(pool, client):
        await _belief(pool, "Zelda Quux")                                    # a name with no person row
        cid = (await _start(client))["cards"][0]["check_id"]
        r = await client.post(f"/api/sitting/checks/{cid}/answer", json={"verdict": "wrong", "who": {"kind": "other", "name": "Zelda Quux"}})
        assert (r.status_code, r.json()["detail"]) == (422, "that_is_who_orion_said")
        assert await pool.fetchval("SELECT count(*) FROM person") == 0

    _run(body)


@needs_pg
def test_an_answer_that_makes_no_sense_is_refused_and_changes_nothing() -> None:
    async def body(pool, client):
        await _people(pool)
        await _belief(pool, "Annie")                                         # another name of Ana
        cid = (await _start(client))["cards"][0]["check_id"]
        for who, detail in ((None, "who_missing"), ({"kind": "known", "person_id": "p-ana"}, "that_is_who_orion_said"),
                            ({"kind": "other", "name": "annie"}, "that_is_who_orion_said"),
                            ({"kind": "other", "name": "  "}, "name_empty"), ({"kind": "other", "name": "x" * 121}, "name_too_long"),
                            ({"kind": "known", "person_id": "p-van"}, "person_not_known"),
                            ({"kind": "known", "person_id": "p-dog"}, "person_not_known")):
            r = await client.post(f"/api/sitting/checks/{cid}/answer", json={"verdict": "wrong", "who": who})
            assert (r.status_code, r.json()["detail"]) == (422, detail)
        assert (await client.post("/api/sitting/checks/nope/answer", json={"verdict": "right"})).status_code == 404
        assert await pool.fetchval("SELECT count(verdict) FROM vision_belief_check") == 0
        assert await pool.fetchval("SELECT count(*) FROM vision_name_correction") == 0

    _run(body)


@needs_pg
def test_the_result_counts_this_sitting_and_asks_the_real_gate_about_all_of_them() -> None:
    async def body(pool, client):
        # 40 visits checked right before, 20 of each camera, over 8 people; and 25 of an old model that must not count.
        for i in range(40):
            await pool.execute(
                "INSERT INTO vision_belief_check (check_id, sitting_id, source, stream_id, clue, said_label, was_told, model_version, "
                "seen_at, picked_at, verdict, answered_at) VALUES ($1, 'old', 'belief', $2, 'face', $3, false, 'face-belief-v2', $4, $4, 'right', $4)",
                f"old{i}", ("walkway", "doorbell")[i % 2], f"P{i % 8}", T0)
            if i < 25:
                await pool.execute(
                    "INSERT INTO vision_belief_check (check_id, sitting_id, source, stream_id, clue, said_label, was_told, model_version, "
                    "seen_at, picked_at, verdict, answered_at) VALUES ($1, 'older', 'belief', 'walkway', 'face', 'X', false, 'm0', $2, $2, "
                    "'wrong', $2)", f"older{i}", T0)
        for i in range(24):
            await _belief(pool, f"Q{i}", stream="walkway" if i < 21 else "cam0", at=T0 + timedelta(minutes=i))
        await _people(pool)
        await _named_group(pool, "g-bo", "Bo")
        await _sighting(pool, "g-bo", at=T0 + timedelta(minutes=10))
        s = await _start(client)
        kinds = {r["check_id"]: (r["source"], r["stream_id"]) for r in await pool.fetch(
            "SELECT check_id, source, stream_id FROM vision_belief_check WHERE sitting_id = $1", s["sitting_id"])}
        assert len(kinds) == 25
        for cid, (source, stream) in kinds.items():
            verdict = "wrong" if source == "body_join" else "unsure" if stream == "cam0" else "right"
            await client.post(f"/api/sitting/checks/{cid}/answer", json={"verdict": verdict, "who": {"kind": "stranger"}})
        got = (await client.get(f"/api/sitting/{s['sitting_id']}/result")).json()
        by = {c["camera"]: c for c in got["cameras"]}
        assert set(by) == {"Walkway", "Front door", "Office"}
        assert (by["Walkway"]["right"], by["Walkway"]["wrong"], by["Walkway"]["passed"]) == (21, 0, True)
        assert (by["Front door"]["right"], by["Front door"]["passed"]) == (0, True)
        assert by["Office"] == {"camera": "Office", "clue": "Face", "right": 0, "wrong": 0, "unsure": 3, "passed": False,
                                "why": "no yes or no yet"}
        assert got["today"] == [{"camera": "Walkway", "clue": "Body only", "right": 0, "wrong": 1, "unsure": 0}]
        assert (await client.get("/api/sitting")).json()["last_sitting"] == s["sitting_id"]
        assert (await client.get("/api/sitting/nope/result")).status_code == 404

    _run(body)


@needs_pg
def test_missing_tables_are_said_not_a_crash() -> None:
    async def body(pool, client):
        for r in (await client.get("/api/sitting"), await client.post("/api/sitting/start"),
                  await client.post("/api/sitting/checks/x/answer", json={"verdict": "right"}), await client.get("/api/sitting/x/result")):
            assert (r.status_code, r.json()["detail"]) == (503, "ask_schema_missing")

    _run(body, migrations=MIGRATIONS[:-2])


@needs_pg
def test_a_missing_grant_is_said_not_a_crash() -> None:
    async def body(pool, client):
        role = f"r_{uuid.uuid4().hex[:8]}"
        await pool.execute(f"CREATE ROLE {role}")
        try:
            real = pool.acquire
            class As:                                    # noqa: E306 -- every connection the routes get is that role
                def __init__(self):
                    self.ctx = real()

                async def __aenter__(self):
                    self.conn = await self.ctx.__aenter__()
                    await self.conn.execute(f"SET ROLE {role}")
                    return self.conn

                async def __aexit__(self, *a):
                    await self.conn.execute("RESET ROLE")
                    return await self.ctx.__aexit__(*a)

            client._transport.app.state.memory_pg_pool = type("P", (), {"acquire": staticmethod(As)})()
            r = await client.get("/api/sitting")
            assert (r.status_code, r.json()["detail"]) == (503, "sitting_no_access")
        finally:
            await pool.execute(f"DROP ROLE {role}")

    _run(body)


# --- "Who is this?", and one name per picture ------------------------------------------------------------

async def _unnamed(pool, *, best=0.4, nearest="Ana", kind="unclear", **more) -> str:
    return await _belief(pool, None, kind=kind, clue=None, clues={"best": best, "nearest": nearest}, **more)


async def _answer(client, cid, verdict, **more):
    return await client.post(f"/api/sitting/checks/{cid}/answer", json={"verdict": verdict, **more})


async def _has_answer(pool) -> bool:
    """Looking again is for a card with an answer only. For tests with one "Who is this?" card."""
    return await pool.fetchval("SELECT answer IS NOT NULL FROM vision_who_card")


async def _afresh(client, cid, verdict, **more):
    """Another answer than the one the card has: undo first, as the page does."""
    await client.post(f"/api/sitting/checks/{cid}/undo")
    return await _answer(client, cid, verdict, **more)


def _each(card, *kinds) -> dict:
    """One answer per picture: a kind, a person id of the list, or a typed name with a "+" before it."""
    def one(k):
        return {"kind": "known", "person_id": k} if k.startswith("p-") else {"kind": "other", "name": k[1:]} if k[0] == "+" else {"kind": k}
    assert len(card["pictures"]) == len(kinds)
    return {"pictures": [{"crop_id": p["crop_id"], **one(k)} for p, k in zip(card["pictures"], kinds)]}


async def _gate_sees_finished(pool, sitting_id) -> bool:
    return await pool.fetchval("SELECT count(*) = count(verdict) FROM vision_belief_check WHERE sitting_id = $1", sitting_id)


def test_who_cards_take_turns_over_cameras_and_new_people_come_first() -> None:
    rows = [{"id": f"{cam}/{who}/{i}", "stream_id": cam, "nearest": who} for cam, who, n in
            (("walkway", "Ana", 30), ("walkway", "Bo", 3), ("doorbell", "Ana", 2), ("doorbell", None, 2)) for i in range(n)]
    got = sr.pick_who(rows, random.Random(1), ["ana ", "Ana", "Ana"])
    assert len(got) == len(set(got)) == 10
    assert _cameras(got) == {"walkway": 6, "doorbell": 4}
    assert [g.split("/")[1] for g in got if g.startswith("walkway")][:3] == ["Bo"] * 3      # she named Ana three times already
    assert sr.pick_who(rows[:4], random.Random(1)) and sr.pick_who([], random.Random(1)) == []


@needs_pg
def test_only_unnamed_visits_worth_asking_about_are_picked_and_never_twice() -> None:
    async def body(pool, client):
        near = await _unnamed(pool, best=0.35)
        far = await _unnamed(pool, kind="familiar", best=0.1, nearest=None, stream="cam0")
        await _unnamed(pool, best=0.34)
        await _unnamed(pool, best=None)
        await _belief(pool, None, kind="new", clue=None, clues={"best": 0.5})
        await _unnamed(pool, revoked=T0)
        await _unnamed(pool, model="m0", decided=T0 + timedelta(hours=1))
        await _unnamed(pool, decided=T0 + timedelta(minutes=10))                 # decided half way
        await _unnamed(pool, crops=[await _crop(pool, at=T0, picture=False)])
        shared, judged = await _crop(pool, at=T0), await _crop(pool, at=T0)
        await _belief(pool, "Ana", crops=[shared])
        await _unnamed(pool, crops=[shared])                                     # its picture is on a card with a name already
        await _unnamed(pool, crops=[judged])
        await pool.execute("INSERT INTO vision_ask_picture_verdict (ask_id, image_ref, picture_index, individual_id, verdict, crop_id, "
                           "answered_at) VALUES ('a', 'x', 0, 'g', 'same', $1, $2)", judged, T0)
        state = (await client.get("/api/sitting")).json()
        assert (state["ready"], state["who"]) == (1, 3)                          # up to: the shared one is not known yet
        assert await pool.fetchval("SELECT count(*) FROM vision_who_card") == 0
        got = await _start(client)
        rows = {r["belief_id"]: r for r in await pool.fetch("SELECT * FROM vision_who_card")}
        assert {b: (r["why"], r["nearest_label"], r["stream_id"], r["seen_at"], r["answer"]) for b, r in rows.items()} == {
            near: ("near_miss", "Ana", "walkway", T0, None), far: ("familiar", None, "cam0", T0, None)}
        for c in got["cards"]:
            await _answer(client, c["check_id"], "unsure")
        r = await client.post("/api/sitting/start")
        assert (r.status_code, r.json()["detail"]) == (409, "nothing_to_check")

    _run(body)


@needs_pg
def test_who_cards_come_last_show_no_name_and_the_gate_does_not_wait_for_them() -> None:
    async def body(pool, client):
        await _people(pool)
        for i in range(5):
            await _belief(pool, "Bo", at=T0 + timedelta(hours=i))
            await _unnamed(pool, at=T0 + timedelta(hours=i), nearest="Nearest Quux")
        got = await _start(client)
        assert [c.get("who", False) for c in got["cards"]] == [False] * 5 + [True] * 5 and got["total"] == 10
        for c in got["cards"][5:]:
            assert set(c) == {"check_id", "who", "camera", "when", "pictures", "answered"}
        for tell in ("Nearest", "near_miss", "0.4", "best"):
            assert tell not in json.dumps(got)
        sid = got["sitting_id"]
        for c in got["cards"][:5]:
            assert not await _gate_sees_finished(pool, sid)
            r = await _answer(client, c["check_id"], "right")
        assert r.json()["answered"] == 5 and await _gate_sees_finished(pool, sid)
        assert (await client.get("/api/sitting")).json()["open"]["answered"] == 5        # the page is not finished
        assert (await client.get(f"/api/sitting/{sid}/result")).json()["detail"] == "sitting_not_finished"
        who = [c["check_id"] for c in got["cards"][5:]]
        await _answer(client, who[0], "who", who={"kind": "known", "person_id": "p-ana"})
        await _answer(client, who[1], "who", who={"kind": "stranger"})
        await _answer(client, who[2], "who", who={"kind": "other", "name": "Zelda Quux"})
        await _answer(client, who[3], "who", who={"kind": "other", "name": "mail carrier"})
        r = await _answer(client, who[4], "unsure")
        assert "Zelda Quux" in [p["name"] for p in r.json()["people"]] and set(r.json()["answered_ids"]) == {c["check_id"] for c in got["cards"]}
        assert [tuple(await pool.fetchrow("SELECT answer, true_label, answered_at IS NOT NULL FROM vision_who_card WHERE card_id = $1", c))
                for c in who] == [("named", "Ana", True), ("stranger", None, True), ("named", "Zelda Quux", True),
                                  ("named", "mail carrier", True), ("unsure", None, True)]
        assert await pool.fetchval("SELECT count(*) FROM person WHERE display_name ILIKE '%carrier%'") == 0
        assert await pool.fetchval("SELECT count(*) FROM vision_name_correction") == 0   # no name was said
        end = (await client.get(f"/api/sitting/{sid}/result")).json()
        assert end["who"] == {"named": 3, "stranger": 1, "mixed": 0, "unsure": 1} and end["look_again"] == [who[4]]
        assert [(c["right"], c["wrong"], c["unsure"]) for c in end["cameras"]] == [(5, 0, 0)]
        # Undo of one: the gate still sees a finished sitting, the page does not.
        assert (await client.post(f"/api/sitting/checks/{who[2]}/undo")).json()["answered"] == 9
        assert await _gate_sees_finished(pool, sid)
        assert "Zelda Quux" not in [p["name"] for p in (await _start(client))["people"]]

    _run(body)


@needs_pg
def test_a_sitting_of_who_cards_alone_works_from_start_to_end() -> None:
    async def body(pool, client):
        await _unnamed(pool)
        state = (await client.get("/api/sitting")).json()
        assert (state["ready"], state["who"], state["open"]) == (0, 1, None)
        got, twin = [r.json() for r in await asyncio.gather(*(client.post("/api/sitting/start") for _ in range(2)))]
        assert got["cards"] == twin["cards"] and await pool.fetchval("SELECT count(*) FROM vision_who_card") == 1
        await _answer(client, got["cards"][0]["check_id"], "who", who={"kind": "stranger"})
        end = (await client.get(f"/api/sitting/{got['sitting_id']}/result")).json()
        assert (end["total"], end["cameras"], end["today"], end["who"]["stranger"], end["look_again"]) == (1, [], [], 1, [])
        assert (await client.get("/api/sitting")).json()["last_sitting"] == got["sitting_id"]

    _run(body)


@needs_pg
def test_one_name_per_picture_and_what_it_makes_of_the_card() -> None:
    async def body(pool, client):
        await _people(pool)
        crops = [await _crop(pool, at=T0 + timedelta(minutes=i)) for i in range(9)]       # six of them are shown
        await _belief(pool, "Annie", shadow=False, crops=crops)                           # Annie is Ana
        (card,) = (await _start(client))["cards"]
        cid = card["check_id"]

        async def now():
            check = tuple(await pool.fetchrow("SELECT verdict, true_label FROM vision_belief_check"))
            told = [r[0] for r in await pool.fetch("SELECT true_label FROM vision_name_correction WHERE withdrawn_at IS NULL")]
            rows = await pool.fetch("SELECT crop_id, answer, true_label FROM vision_picture_answer WHERE card_id = $1 ORDER BY crop_id", cid)
            assert {r["crop_id"] for r in rows} <= {p["crop_id"] for p in card["pictures"]}   # none for a picture she was not shown
            by = {r["crop_id"]: (r["answer"], r["true_label"]) for r in rows}
            return check, told, [by[p["crop_id"]] for p in card["pictures"] if p["crop_id"] in by]

        # Somebody on it is the one Orion said: neither right nor wrong. Every way to say that name is that name.
        r = await _answer(client, cid, "mixed", **_each(card, "said", "p-ana", "+annie", "p-bo", "stranger", "unsure"))
        assert r.status_code == 200, r.text
        assert await now() == (("unsure", None), [], [("named", "Annie")] * 3 + [("named", "Bo"), ("stranger", None), ("unsure", None)])
        # Nobody is, and they are different people.
        await client.post(f"/api/sitting/checks/{cid}/undo")          # one that says "can't tell" is answered afresh only after undo
        await _answer(client, cid, "mixed", **_each(card, "p-bo", "p-bo", "p-bo", "p-bo", "p-bo", "stranger"))
        assert await now() == (("wrong", None), [None], [("named", "Bo")] * 5 + [("stranger", None)])
        # Nobody is, and it is one person on all of them.
        await _afresh(client, cid, "mixed", **_each(card, *["p-bo"] * 6))
        assert await now() == (("wrong", "Bo"), ["Bo"], [("named", "Bo")] * 6)
        n = await pool.fetchval("SELECT count(*) FROM vision_name_correction")
        await _answer(client, cid, "mixed", **_each(card, *["p-bo"] * 6))                 # the same twice
        assert await pool.fetchval("SELECT count(*) FROM vision_name_correction") == n
        # One she cannot tell could be the one Orion said: no correction.
        await _afresh(client, cid, "mixed", **_each(card, *["p-bo"] * 5, "unsure"))
        assert await now() == (("unsure", None), [], [("named", "Bo")] * 5 + [("unsure", None)])
        # A name Orion may not read: on her rows, not in the correction.
        await client.post(f"/api/sitting/checks/{cid}/undo")
        await _answer(client, cid, "mixed", **_each(card, *["+mail carrier"] * 6))
        assert await now() == (("wrong", "mail carrier"), [None], [("named", "mail carrier")] * 6)
        # A new name makes a person, one, and the page offers them, also when no correction names them.
        r = await _afresh(client, cid, "mixed", **_each(card, "said", *["+Zelda Quux"] * 5))
        assert "Zelda Quux" in [p["name"] for p in r.json()["people"]]
        assert await pool.fetchval("SELECT count(*) FROM person WHERE display_name = 'Zelda Quux'") == 1
        # Undo, and a plain answer, take the pictures' answers with them.
        assert (await client.post(f"/api/sitting/checks/{cid}/undo")).json()["answered"] == 0
        assert await now() == ((None, None), [], [])
        await _answer(client, cid, "mixed", **_each(card, "said", *["p-bo"] * 5))
        assert await now() == (("unsure", None), [], [("named", "Annie")] + [("named", "Bo")] * 5)
        await client.post(f"/api/sitting/checks/{cid}/undo")
        await _answer(client, cid, "mixed", **_each(card, *["p-bo"] * 6))
        await _afresh(client, cid, "right")
        assert await now() == (("right", "Annie"), [], [])
        await _afresh(client, cid, "mixed", **_each(card, *["unsure"] * 6))               # the same as "can't tell"
        assert await now() == (("unsure", None), [], [])

    _run(body)


@needs_pg
def test_the_people_page_shows_somebody_named_on_one_picture_only() -> None:
    from scripts import people_routes

    async def body(pool, client):
        await _belief(pool, "Ana", crops=[await _crop(pool, at=T0 + timedelta(minutes=i)) for i in range(2)])
        (card,) = (await _start(client))["cards"]
        await _answer(client, card["check_id"], "mixed", **_each(card, "said", "+Zelda Quux"))
        sql = people_routes._LIST_SQL.format(said=people_routes.said_in_a_sitting(await people_routes.picture_answers_ready(pool)))
        assert [r["display_name"] for r in await pool.fetch(sql, 50)] == ["Zelda Quux"]

    _run(body)


@needs_pg
def test_pictures_of_a_who_card_and_undo() -> None:
    async def body(pool, client):
        await _people(pool)
        await _unnamed(pool, crops=[await _crop(pool, at=T0 + timedelta(minutes=i)) for i in range(2)])
        (card,) = (await _start(client))["cards"]
        cid = card["check_id"]
        await _answer(client, cid, "mixed", **_each(card, "p-ana", "unsure"))
        assert tuple(await pool.fetchrow("SELECT answer, true_label FROM vision_who_card")) == ("mixed", None)
        assert await pool.fetch("SELECT answer, true_label FROM vision_picture_answer ORDER BY answer") == [("named", "Ana"), ("unsure", None)]
        assert (await client.get(f"/api/sitting/{await _start_id(pool)}/result")).json()["look_again"] == []
        await client.post(f"/api/sitting/checks/{cid}/undo")
        assert tuple(await pool.fetchrow("SELECT answer, true_label, answered_at FROM vision_who_card")) == (None, None, None)
        assert await pool.fetchval("SELECT count(*) FROM vision_picture_answer") == 0

    _run(body)


async def _told(pool) -> list[tuple]:
    return [tuple(r) for r in await pool.fetch(
        "SELECT answer, names, other_people, withdrawn_at IS NULL FROM vision_who_told ORDER BY told_at, withdrawn_at NULLS LAST")]


@needs_pg
def test_a_who_card_tells_orion_who_it_was_and_never_a_name_orion_may_not_read(caplog) -> None:
    async def body(pool, client):
        await _people(pool)
        bid = await _unnamed(pool, stream="doorbell")
        (card,) = (await _start(client))["cards"]
        cid = card["check_id"]

        async def said(verdict="who", **who):
            """The live row after this answer. Every other one is taken back."""
            r = await _answer(client, cid, verdict, again=await _has_answer(pool), **({"who": who} if who else {}))
            assert r.status_code == 200, r.text
            live = [r[:3] for r in await _told(pool) if r[3]]
            assert len(live) <= 1
            return live[0] if live else None

        assert await said(kind="known", person_id="p-ana") == ("named", ["Ana"], False)
        row = await pool.fetchrow("SELECT * FROM vision_who_told")
        assert (row["card_id"], row["belief_id"], row["stream_id"], row["seen_at"]) == (cid, bid, "doorbell", T0)
        before = await pool.fetch("SELECT * FROM vision_who_told")
        await said(kind="known", person_id="p-ana")                                       # the same twice
        await said(kind="other", name="annie")                                            # and the same person, typed
        assert await pool.fetch("SELECT * FROM vision_who_told") == before
        assert await said(kind="known", person_id="p-bo") == ("named", ["Bo"], False)     # a changed answer
        assert [r[1:] for r in await _told(pool)] == [(["Ana"], False, False), (["Bo"], False, True)]
        assert await said(kind="other", name="Kit Marlow") == ("named", ["Kit Marlow"], False)
        assert await said(kind="other", name="mail carrier") == ("named", [], True)
        n = len(await _told(pool))
        assert await said(kind="other", name="postie by van") == ("named", [], True) and len(await _told(pool)) == n     # it tells the same
        assert await said(kind="stranger") == ("stranger", [], True)
        assert await said("unsure") is None
        assert await said(kind="known", person_id="p-bo") == ("named", ["Bo"], False)
        assert (await client.post(f"/api/sitting/checks/{cid}/undo")).status_code == 200
        rows = await _told(pool)
        assert not [r for r in rows if r[3]] and len(rows) == 6                           # taken back, none deleted
        everything = json.dumps([dict(r) for r in await pool.fetch("SELECT * FROM vision_who_told")], default=str) + caplog.text
        for word in ("mail", "carrier", "postie", "van"):
            assert word not in everything
        assert "Kit Marlow" not in caplog.text

    with caplog.at_level("INFO"):
        _run(body)


@needs_pg
@pytest.mark.parametrize("pictures, told", [
    (("p-ana", "p-ana", "p-ana"), ("named", ["Ana"], False)),
    (("p-bo", "p-ana", "p-ana"), ("mixed", ["Bo", "Ana"], False)),
    (("p-bo", "stranger", "p-bo"), ("mixed", ["Bo"], True)),
    (("+mail carrier", "p-ana", "p-ana"), ("mixed", ["Ana"], True)),
    (("+mail carrier", "+Mail Carrier", "+mail carrier"), ("named", ["Mail Carrier"], False)),
    (("+mail carrier", "+mail carrier", "+mail carrier"), ("named", [], True)),
    (("+mail carrier", "stranger", "stranger"), ("mixed", [], True)),
    (("stranger", "stranger", "stranger"), ("stranger", [], True)),
    (("p-ana", "unsure", "p-ana"), ("mixed", ["Ana"], False)),
    (("unsure", "unsure", "unsure"), None)])
def test_what_a_card_answered_picture_by_picture_tells_orion(pictures, told) -> None:
    async def body(pool, client):
        await _people(pool)
        await _unnamed(pool, crops=[await _crop(pool, at=T0 + timedelta(minutes=i)) for i in range(3)])
        (card,) = (await _start(client))["cards"]
        answer = _each(card, *pictures)
        for sent in (answer["pictures"][::-1], answer["pictures"]):                       # the order of the card, not of the message
            assert (await _answer(client, card["check_id"], "mixed", again=await _has_answer(pool), pictures=sent)).status_code == 200
        assert await _told(pool) == ([(*told, True)] if told else [])
        if len(set(pictures)) == 1 and pictures[0] == "p-ana":                            # one answer for the whole card says the same
            await _answer(client, card["check_id"], "who", again=True, who={"kind": "known", "person_id": "p-ana"})
            assert await _told(pool) == [(*told, True)]
        assert (await client.post(f"/api/sitting/checks/{card['check_id']}/undo")).status_code == 200
        assert not [r for r in await _told(pool) if r[3]]

    _run(body)


@needs_pg
def test_a_card_with_a_name_tells_orion_nothing_here() -> None:
    """It has the correction already."""
    async def body(pool, client):
        await _people(pool)
        await _belief(pool, "Ana", crops=[await _crop(pool, at=T0 + timedelta(minutes=i)) for i in range(2)])
        (card,) = (await _start(client))["cards"]
        for verdict, more in (("wrong", {"who": {"kind": "known", "person_id": "p-bo"}}), ("unsure", {}),
                              ("wrong", {"who": {"kind": "known", "person_id": "p-bo"}}), ("mixed", _each(card, "p-bo", "stranger"))):
            assert (await _afresh(client, card["check_id"], verdict, **more)).status_code == 200
        assert await pool.fetchval("SELECT count(*) FROM vision_name_correction") == 3 and await _told(pool) == []

    _run(body)


async def _start_id(pool) -> str:
    return await pool.fetchval("SELECT sitting_id FROM vision_who_card")


@needs_pg
def test_picture_answers_that_do_not_fit_the_card_change_nothing() -> None:
    async def body(pool, client):
        await _people(pool)
        for name in ("Ana", "Bo"):
            await _belief(pool, name, crops=[await _crop(pool, at=T0 + timedelta(minutes=i)) for i in range(8)])
        await _unnamed(pool, at=T0 + timedelta(hours=1))
        a, b, w = (await _start(client))["cards"]
        full = _each(a, "+Zelda Quux", *["said"] * 5)["pictures"]
        hidden = (set(await pool.fetchval("SELECT crop_ids FROM vision_belief_check WHERE check_id = $1", a["check_id"]))
                  - {p["crop_id"] for p in a["pictures"]}).pop()
        for card, verdict, more, detail in (
                (a, "mixed", {}, "every_picture_needs_an_answer"),
                (a, "mixed", {"pictures": full[:5]}, "every_picture_needs_an_answer"),
                (a, "mixed", {"pictures": full[:5] + [{"crop_id": b["pictures"][0]["crop_id"], "kind": "said"}]}, "picture_not_on_this_card"),
                (a, "mixed", {"pictures": full[:5] + [{"crop_id": hidden, "kind": "said"}]}, "picture_not_on_this_card"),
                (a, "mixed", {"pictures": full[:5] + [full[0]]}, "picture_not_on_this_card"),
                (a, "mixed", _each(a, "+Zelda Quux", "p-van", *["said"] * 4), "person_not_known"),
                (a, "who", {"who": {"kind": "stranger"}}, "this_card_has_a_name"),
                (w, "right", {}, "no_name_was_said"), (w, "wrong", {"who": {"kind": "stranger"}}, "no_name_was_said"),
                (w, "who", {}, "who_missing"), (w, "mixed", _each(w, "said"), "no_name_was_said")):
            r = await _answer(client, card["check_id"], verdict, **more)
            assert (r.status_code, r.json()["detail"]) == (422, detail)
        for table, column in (("vision_belief_check", "verdict"), ("vision_who_card", "answer"), ("vision_picture_answer", "answer")):
            assert await pool.fetchval(f"SELECT count({column}) FROM {table}") == 0
        assert await pool.fetchval("SELECT count(*) FROM person WHERE display_name = 'Zelda Quux'") == 0     # nor a person from a refused answer

    _run(body)


@needs_pg
def test_looking_again_teaches_faces_and_changes_no_count() -> None:
    async def body(pool, client):
        await _people(pool)
        for i in range(4):
            await _belief(pool, "Annie", at=T0 + timedelta(minutes=i), shadow=False,              # Annie is Ana
                          crops=[await _crop(pool, at=T0 + timedelta(seconds=n)) for n in range(8)])
        await _unnamed(pool, at=T0 + timedelta(hours=1))
        got = await _start(client)
        one, two, three, last, who = got["cards"]
        url = f"/api/sitting/{got['sitting_id']}/result"
        await _answer(client, one["check_id"], "unsure")
        await _answer(client, two["check_id"], "right")
        await _answer(client, three["check_id"], "mixed", **_each(three, "said", *["p-bo"] * 5))  # she answered that one
        await _answer(client, who["check_id"], "unsure")
        await _answer(client, last["check_id"], "unsure")
        end = (await client.get(url)).json()
        assert end["look_again"] == sorted([one["check_id"], last["check_id"], who["check_id"]])
        cid, checks = one["check_id"], await pool.fetch("SELECT * FROM vision_belief_check ORDER BY check_id")

        async def now(**answer):
            r = await _answer(client, cid, again=True, **answer)
            assert r.status_code == 200, r.text
            assert await pool.fetch("SELECT * FROM vision_belief_check ORDER BY check_id") == checks      # not one column of one card
            rows = {r["crop_id"]: (r["answer"], r["true_label"]) for r in
                    await pool.fetch("SELECT * FROM vision_picture_answer WHERE card_id = $1", cid)}
            assert set(rows) in (set(), {p["crop_id"] for p in one["pictures"]})                          # the shown ones, or none
            told = [r[0] for r in await pool.fetch("SELECT true_label FROM vision_name_correction WHERE withdrawn_at IS NULL")]
            return [rows[p["crop_id"]] for p in one["pictures"] if rows], told

        assert await now(verdict="unsure") == ([], [])
        assert await now(verdict="right") == ([("named", "Annie")] * 6, [])
        assert cid not in (await client.get(url)).json()["look_again"]
        assert await now(verdict="wrong", who={"kind": "known", "person_id": "p-bo"}) == ([("named", "Bo")] * 6, ["Bo"])
        n = await pool.fetchval("SELECT count(*) FROM vision_name_correction")
        await now(verdict="wrong", who={"kind": "known", "person_id": "p-bo"})                            # twice is once
        assert await pool.fetchval("SELECT count(*) FROM vision_name_correction") == n
        assert await now(verdict="wrong", who={"kind": "stranger"}) == ([("stranger", None)] * 6, [None])
        assert await now(verdict="wrong", who={"kind": "other", "name": "mail carrier"}) == ([("named", "mail carrier")] * 6, [None])
        assert await now(verdict="mixed", **_each(one, "said", *["p-bo"] * 5)) == ([("named", "Annie")] + [("named", "Bo")] * 5, [])
        assert await now(verdict="mixed", **_each(one, "stranger", *["p-bo"] * 5)) == ([("stranger", None)] + [("named", "Bo")] * 5, [None])
        assert await now(verdict="mixed", **_each(one, "unsure", *["p-bo"] * 5)) == ([("unsure", None)] + [("named", "Bo")] * 5, [])
        assert await now(verdict="unsure") == ([], [])                                                    # she takes that back
        r = await _answer(client, cid, "wrong", who={"kind": "known", "person_id": "p-ana"})
        assert (r.status_code, r.json()["detail"]) == (422, "that_is_who_orion_said")
        # Undo of such an answer gives the "can't tell" back, not an open card.
        await now(verdict="wrong", who={"kind": "stranger"})
        assert (await client.post(f"/api/sitting/checks/{cid}/undo")).json()["answered"] == 5
        assert await now(verdict="unsure") == ([], [])
        assert (await client.get(url)).json() == end
        # A "Who is this?" card is no part of the score: it is just answered again.
        await _answer(client, who["check_id"], "who", again=True, who={"kind": "stranger"})
        assert (await client.get(url)).json()["who"]["stranger"] == 1
        # Undo of the last answer, right after the end, works as before: the card is open, and what she says then counts.
        assert (await client.post(f"/api/sitting/checks/{last['check_id']}/undo")).json()["answered"] == 4
        await _answer(client, last["check_id"], "right")
        assert (await client.get(url)).json()["cameras"][0]["right"] == 2

    _run(body)


@needs_pg
def test_a_yes_after_the_end_cannot_push_a_camera_over_the_gate() -> None:
    """19 right at a camera and one "can't tell": she has seen "19 of 20", so a yes now is not blind."""
    async def body(pool, client):
        for i in range(59):                                                  # 40 at another camera, 19 here, eight people
            await pool.execute(
                "INSERT INTO vision_belief_check (check_id, sitting_id, source, stream_id, clue, said_label, was_told, model_version, "
                "seen_at, picked_at, verdict, answered_at) VALUES ($1, 'old', 'belief', $2, 'face', $3, false, 'face-belief-v2', $4, $4, 'right', $4)",
                f"old{i}", "walkway" if i < 19 else "doorbell", f"P{i % 8}", T0)
        await _belief(pool, "Ana")
        got = await _start(client)
        cid, url = got["cards"][0]["check_id"], f"/api/sitting/{got['sitting_id']}/result"

        async def walkway():
            return [(c["passed"], c["right"], c["unsure"]) for c in (await client.get(url)).json()["cameras"] if c["camera"] == "Walkway"]

        await _answer(client, cid, "unsure")
        assert await walkway() == [(False, 0, 1)]
        assert (await _answer(client, cid, "right", again=True)).status_code == 200
        assert await walkway() == [(False, 0, 1)]
        assert await pool.fetch("SELECT answer, true_label FROM vision_picture_answer") == [("named", "Ana")]
        # The same yes counts when it was her answer in the sitting.
        for _ in range(2):
            await client.post(f"/api/sitting/checks/{cid}/undo")
        await _answer(client, cid, "right")
        assert await walkway() == [(True, 1, 0)]

    _run(body)


@needs_pg
def test_a_card_whose_pictures_are_gone_is_not_offered_again() -> None:
    async def body(pool, client):
        await _belief(pool, "Ana")
        got = await _start(client)
        cid = got["cards"][0]["check_id"]
        await _answer(client, cid, "unsure")
        await pool.execute("DELETE FROM vision_crop_observation")
        assert (await client.get(f"/api/sitting/{got['sitting_id']}/result")).json()["look_again"] == []
        r = await _answer(client, cid, "right")
        assert (r.status_code, r.json()["detail"]) == (422, "every_picture_needs_an_answer")

    _run(body)


@needs_pg
def test_another_answer_to_an_answered_card_is_refused_and_changes_nothing(caplog) -> None:
    """An old tab, or the phone and the laptop at once (Orion's review of PR #6069). These answers decide whether a camera may say a name."""
    async def body(pool, client):
        await _people(pool)
        crops = [await _crop(pool, at=T0 + timedelta(minutes=i)) for i in range(2)]
        await _belief(pool, "Ana", shadow=False, crops=crops)
        await _unnamed(pool, at=T0 + timedelta(hours=1), crops=[await _crop(pool, at=T0) for _ in range(2)])
        check, who = (await _start(client))["cards"]
        bo, new = {"who": {"kind": "known", "person_id": "p-bo"}}, {"who": {"kind": "other", "name": "Zelda Quux"}}
        tables = ("vision_belief_check", "vision_who_card", "vision_picture_answer", "vision_name_correction", "vision_who_told", "person")

        async def everything():
            return [sorted(map(str, await pool.fetch(f"SELECT * FROM {t}"))) for t in tables]

        checks = [("right", {}), ("unsure", {}), ("wrong", bo), ("mixed", _each(check, "said", "p-bo")), ("wrong", new)]
        whos = [("who", bo), ("unsure", {}), ("mixed", _each(who, "p-ana", "p-bo")), ("who", new)]
        for card, answers in ((check, checks), (who, whos)):
            for first in answers[:-1]:
                assert (await _answer(client, card["check_id"], first[0], **first[1])).status_code == 200
                before = await everything()
                for verdict, more in answers:
                    r = await _answer(client, card["check_id"], verdict, **more)
                    same = (verdict, more) == first
                    assert (r.status_code, r.json().get("detail")) == ((200, None) if same else (409, "already_answered")), (first, verdict)
                    assert await everything() == before
                assert (await client.post(f"/api/sitting/checks/{card['check_id']}/undo")).json()["ok"]
        # "Look again" is no way round it on a card that has a verdict.
        await _answer(client, check["check_id"], "right")
        assert (await _answer(client, check["check_id"], "wrong", again=True, **bo)).status_code == 409
        # Nor on one that was undone elsewhere: she has seen the counts, and now it would count.
        for card, verdict in ((check, "right"), (who, "unsure")):
            await client.post(f"/api/sitting/checks/{card['check_id']}/undo")
            before = await everything()
            r = await _answer(client, card["check_id"], verdict, again=True)
            assert (r.status_code, r.json()["detail"]) == (409, "card_is_open_again") and await everything() == before

    with caplog.at_level("INFO"):
        _run(body)
    # Every refusal leaves a line Orion can read, and no name is in it.
    assert "before=right asked=wrong again=True reason=already_answered" in caplog.text
    assert "before=None asked=right again=True reason=card_is_open_again" in caplog.text
    assert not [w for w in ("Zelda", "Ana", "p-bo") if w in caplog.text]


@needs_pg
def test_a_visit_an_ended_rule_named_is_not_offered() -> None:
    """The writer may not have run since the rule changed: her answer on such a card would count for nothing, and the visit would be used up."""
    async def body(pool, client):
        await _belief(pool, "Ana")
        await _belief(pool, "Bo", kind="unclear", clue=None)
        await pool.execute("UPDATE vision_visit_belief SET model_version = 'face-belief-v1'")
        assert (await client.get("/api/sitting")).json()["ready"] == 0
        r = await client.post("/api/sitting/start")
        assert (r.status_code, r.json()["detail"]) == (409, "nothing_to_check")
        assert await pool.fetchval("SELECT count(*) FROM vision_belief_check") == 0

    _run(body)


@needs_pg
def test_the_state_says_how_far_the_gate_is_and_gives_up_as_a_whole(monkeypatch) -> None:
    async def body(pool, client):
        for i in range(14):                                                  # 12 of one person (10 count), two wrong
            await pool.execute(
                "INSERT INTO vision_belief_check (check_id, sitting_id, source, stream_id, clue, said_label, was_told, model_version, "
                "seen_at, picked_at, verdict, answered_at) VALUES ($1, 'old', 'belief', 'walkway', 'face', $2, false, 'face-belief-v2', $3, $3, $4, $3)",
                f"old{i}", "P" if i < 12 else f"Q{i}", T0, "right" if i < 12 else "wrong")
        await _belief(pool, "Ana")
        far = {"clue": "Face", "checked": 12, "needed": 60, "wrong": 2, "allowed": 1, "passed": False}
        # One more of somebody new, and one of the person who is full already.
        await _belief(pool, "P", at=T0 + timedelta(days=2))
        assert (await client.get("/api/sitting")).json()["gate"] == {**far, "could": 13, "could_people": 4, "people_needed": 8}
        await pool.execute("DELETE FROM vision_visit_belief WHERE person_label = 'P'")
        cid = (await _start(client))["cards"][0]["check_id"]
        state = (await client.get("/api/sitting")).json()
        assert state["open"] and state["gate"] == far                        # also while a sitting is open
        await _answer(client, cid, "right")
        await _belief(pool, "Ana", at=T0 + timedelta(days=1))

        async def stalled(conn):
            await asyncio.sleep(5)

        monkeypatch.setattr(sr, "PICK_TIMEOUT_SEC", 0.2)
        monkeypatch.setattr(sr, "_pick", stalled)
        r = await client.get("/api/sitting")
        assert (r.status_code, r.json()["detail"]) == (503, "ask_store_unavailable")

    _run(body)


@needs_pg
def test_two_devices_answer_one_card_at_once_and_one_whole_answer_stays() -> None:
    async def body(pool, client):
        await _people(pool)
        await _belief(pool, "Ana", crops=[await _crop(pool, at=T0 + timedelta(minutes=i)) for i in range(3)])
        (card,) = (await _start(client))["cards"]
        await asyncio.gather(*(pool.fetchval("SELECT pg_sleep(0.05)") for _ in range(4)))
        for _ in range(5):
            rs = await asyncio.gather(_answer(client, card["check_id"], "mixed", **_each(card, "said", "p-bo", "p-bo")),
                                      _answer(client, card["check_id"], "mixed", **_each(card, "p-bo", "p-bo", "p-bo")),
                                      _answer(client, card["check_id"], "right"))
            assert sorted(r.status_code for r in rs) == [200, 409, 409]      # the first one stays, the others are told so
            verdict = await pool.fetchval("SELECT verdict FROM vision_belief_check")
            rows = [r[0] for r in await pool.fetch("SELECT true_label FROM vision_picture_answer ORDER BY true_label")]
            assert rows == {"unsure": ["Ana", "Bo", "Bo"], "wrong": ["Bo"] * 3, "right": []}[verdict]
            assert await pool.fetchval("SELECT count(*) FROM vision_name_correction WHERE withdrawn_at IS NULL") == (rows == ["Bo"] * 3)
            for _ in range(2):                                               # the first can take back only the pictures' answers
                await client.post(f"/api/sitting/checks/{card['check_id']}/undo")

    _run(body)


@needs_pg
def test_without_the_new_tables_everything_works_as_before() -> None:
    async def body(pool, client):
        await _people(pool)
        await _belief(pool, "Ana", crops=[await _crop(pool, at=T0), await _crop(pool, at=T0)])
        await _unnamed(pool, at=T0 + timedelta(hours=1))
        assert "who" not in (await client.get("/api/sitting")).json()
        got = await _start(client)
        assert got["by_picture"] is False and len(got["cards"]) == 1
        cid = got["cards"][0]["check_id"]
        r = await _answer(client, cid, "mixed", **_each(got["cards"][0], "said", "p-bo"))
        assert (r.status_code, r.json()["detail"]) == (503, "ask_schema_missing")
        assert (await _answer(client, "nope", "right")).status_code == 404
        await _answer(client, cid, "wrong", who={"kind": "other", "name": "Zelda Quux"})
        assert (await client.post(f"/api/sitting/checks/{cid}/undo")).json()["answered"] == 0
        await _answer(client, cid, "unsure")
        end = (await client.get(f"/api/sitting/{got['sitting_id']}/result")).json()
        assert "who" not in end and "look_again" not in end and end["cameras"][0]["unsure"] == 1

    _run(body, migrations=BEFORE_PICTURES)


@needs_pg
def test_the_hub_needs_exactly_these_rights_on_the_new_tables() -> None:
    """The real routes as a role that has them and nothing more; one missing means the page works as before the tables."""
    async def body(pool, client):
        await _people(pool)
        role = f"r_{uuid.uuid4().hex[:8]}"
        await pool.execute(f"CREATE ROLE {role}")
        try:
            await pool.execute(f"GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO {role}")
            await pool.execute(f"REVOKE ALL ON vision_who_card, vision_picture_answer, vision_who_told FROM {role}")
            real = pool.acquire

            class As:
                def __init__(self):
                    self.ctx = real()

                async def __aenter__(self):
                    self.conn = await self.ctx.__aenter__()
                    await self.conn.execute(f"SET ROLE {role}")
                    return self.conn

                async def __aexit__(self, *a):
                    await self.conn.execute("RESET ROLE")
                    return await self.ctx.__aexit__(*a)

            client._transport.app.state.memory_pg_pool = type("P", (), {"acquire": staticmethod(As)})()
            await _unnamed(pool, crops=[await _crop(pool, at=T0), await _crop(pool, at=T0)])
            assert "who" not in (await client.get("/api/sitting")).json()
            await pool.execute(f"GRANT SELECT, INSERT, UPDATE ON vision_who_card TO {role}")
            assert "who" not in (await client.get("/api/sitting")).json()
            await pool.execute(f"GRANT SELECT, INSERT, DELETE ON vision_picture_answer TO {role}")
            assert "who" not in (await client.get("/api/sitting")).json()
            await pool.execute(f"GRANT SELECT, INSERT, UPDATE ON vision_who_told TO {role}")
            (card,) = (await _start(client))["cards"]
            for pictures in (("p-ana", "p-bo"), ("p-bo", "p-ana")):
                assert (await _answer(client, card["check_id"], "mixed", again=await _has_answer(pool), **_each(card, *pictures))).status_code == 200
            assert (await client.post(f"/api/sitting/checks/{card['check_id']}/undo")).status_code == 200
        finally:
            await pool.execute(f"DROP OWNED BY {role}")
            await pool.execute(f"DROP ROLE {role}")

    _run(body)
