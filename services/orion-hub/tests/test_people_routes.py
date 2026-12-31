"""People Orion knows: Hub routes and panel (2026-10-22, scripts/people_routes.py, static/js/people.js).

Pure checks first, then the REAL routes against a throwaway Postgres with the real
migrations (set ORION_MEMORY_EPISODE_TEST_DATABASE_URL, the admin DSN of a throwaway
server; each test creates and drops its own database). Synthetic rows only.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import people_routes as pr  # noqa: E402

ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
SQL = REPO_ROOT / "services" / "orion-sql-db"
MIGRATIONS = [SQL / f"manual_migration_{f}.sql" for f in (
    "walkway_camera_v1", "walkway_privacy_v2", "vision_confirm_asks_v1", "vision_ask_names_v1",
    "vision_person_album_v1", "person_record_v1", "person_merge_v1", "vision_motion_story_v1", "vision_visit_belief_v1", "orion_someone_v1")]
needs_pg = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
JS = HUB_ROOT / "static" / "js" / "people.js"
THUMB = "ab" * 32


def test_routes_are_mounted_on_the_hub_app() -> None:
    main = (HUB_ROOT / "scripts" / "main.py").read_text()
    assert "from scripts.people_routes import router as people_router" in main
    assert "app.include_router(people_router)" in main
    assert {r.path for r in pr.router.routes} == {
        "/api/people", "/api/people/{person_id}/facts", "/api/people/{person_id}/facts/{fact_id}/remove",
        "/api/people/{person_id}/status", "/api/people/{person_id}/same-as"}


def test_template_mounts_the_panel_under_orion_is_asking_and_loads_the_script() -> None:
    html = (HUB_ROOT / "templates" / "index.html").read_text()
    assert html.index('id="ekgDrawer"') < html.index('id="visionAsksCard"') < html.index('id="peopleCard"')
    assert html.index('id="peopleStatus"') < html.index('id="peopleList"')
    assert '<script src="/static/js/people.js?v={{HUB_UI_ASSET_VERSION}}" defer></script>' in html


def _node(expr: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = f"const api = require({json.dumps(str(JS))}); process.stdout.write(JSON.stringify({expr}));"
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_panel_helpers() -> None:
    got = _node(f"""[
      api.thumbUrl("thumb:{THUMB}"), api.thumbUrl("thumb:../etc"), api.thumbUrl(null),
      api.seenLine({{days: 0}}), api.seenLine({{days: 1}}), api.seenLine({{days: 4}}),
      api.statusLine([]), api.statusLine([{{status: "active"}}, {{status: "not_a_person"}}]),
      api.request("add-fact", "p/1", {{category: "age", value: "  ten "}}),
      api.request("remove-fact", "p1", {{fact_id: "f 1"}}),
      api.request("status", "p1", {{status: "not_a_person"}}),
      api.request("same-as", "p1", {{into: "p2"}}),
      api.request("same-as", "p1", {{into: ""}}),
      api.seenLine({{role: "animal", days: 0}}), api.seenLine({{role: "animal", days: 1}}),
      api.statusLine([{{status: "active"}}, {{status: "active"}}, {{status: "active", role: "animal"}}]),
      api.statusLine([{{status: "active", role: "animal"}}])
    ]""")
    assert got == [
        f"/api/vision/crop-thumbs/{THUMB}", "", "",
        "Not seen on camera", "Seen on camera on 1 day", "Seen on camera on 4 days",
        "Orion does not know anyone by name yet.", "Orion knows 1 person by name.",
        {"url": "/api/people/p%2F1/facts", "body": {"category": "age", "value": "ten"}},
        {"url": "/api/people/p1/facts/f%201/remove", "body": {}},
        {"url": "/api/people/p1/status", "body": {"status": "not_a_person"}},
        {"url": "/api/people/p1/same-as", "body": {"into": "p2"}},
        {"url": "/api/people/p1/same-as", "body": {"into": None}},
        "No camera sighting you confirmed", "You named this animal on camera on 1 day",
        "Orion knows 2 people and 1 animal by name.", "Orion knows 1 animal by name.",
    ]


# --- real Postgres -------------------------------------------------------------------------------------

def _run(body, published=None):
    async def _go():
        import asyncpg
        import httpx
        from fastapi import FastAPI

        name = f"people_{uuid.uuid4().hex[:10]}"
        admin = await asyncpg.connect(ADMIN_DSN)
        await admin.execute(f'CREATE DATABASE "{name}"')
        await admin.close()
        pool = await asyncpg.create_pool(dsn=ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}", min_size=1, max_size=3)
        try:
            for f in MIGRATIONS:
                if "motion_story" not in f.name:
                    await pool.execute(f.read_text())
                    continue
                for st in re.sub(r"--[^\n]*", "", f.read_text()).split(";"):   # CONCURRENTLY: one at a time
                    if st.strip():
                        await pool.execute(st)
            app = FastAPI()
            app.include_router(pr.router)
            app.state.memory_pg_pool = pool
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub") as client:
                await body(pool, client)
        finally:
            await pool.close()
            admin = await asyncpg.connect(ADMIN_DSN)
            await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            await admin.close()

    async def _pub(event):
        (published if published is not None else []).append(event)
        return True

    orig = pr.ask_routes._publish_answered
    pr.ask_routes._publish_answered = _pub
    try:
        asyncio.run(_go())
    finally:
        pr.ask_routes._publish_answered = orig


async def _world(pool) -> None:
    await pool.execute("INSERT INTO person (person_id, display_name, role) VALUES "
                       "('p-sam', 'Sam', 'other'), ('p-ups', 'Parcel van', 'other'), ('p-typo', 'Smа', 'other'), "
                       "('r-you', 'Alex', 'interlocutor'), ('r-self', 'Orion', 'self')")
    for iid, days in (("sam-1", 4), ("sam-2", 2), ("you-1", 1)):
        await pool.execute(
            "INSERT INTO vision_individual (individual_id, stream_id, kind, centroid, centroid_n, first_seen_at, "
            "last_seen_at, sighting_count, distinct_days, label) VALUES ($1, 'walkway', 'person', '{1,0}', 1, "
            "now(), now(), $2, $2, 'x')", iid, days)
    # The cluster's own newest picture is never shown (a cluster can hold two people);
    # the picture she named Sam on a "who is this?" card is.
    await pool.execute(
        "INSERT INTO vision_individual_sighting (sighting_id, individual_id, stream_id, started_at, ended_at, "
        "dwell_sec, observation_count, thumb_ref) VALUES ('s1', 'sam-1', 'walkway', now(), now(), 0, 1, $1)",
        "thumb:" + "cd" * 32)
    await pool.execute("UPDATE vision_individual SET label = 'Sam' WHERE individual_id = 'sam-1'")
    await pool.execute(
        "INSERT INTO orion_ask (ask_id, question, source_kind, source_ref, status, answer, answered_at, created_at, "
        "image_ref, image_refs) VALUES ('who-sam', 'Who is this?', 'vision_individual', 'sam-1', 'answered', "
        "'sam', now(), now(), $1, $2::jsonb)", f"thumb:{THUMB}", json.dumps([f"thumb:{THUMB}", "thumb:" + "ef" * 32]))
    await pool.execute("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) "
                       "VALUES ('l5', 'p-ups', 'vision_individual', 'ups-1', 'camera_name')")
    for lid, pid, kind, ref in (("l1", "p-sam", "vision_individual", "sam-1"), ("l2", "p-sam", "vision_individual", "sam-2"),
                                ("l3", "p-sam", "vision_belonging", "bike"), ("l4", "r-you", "vision_individual", "you-1")):
        await pool.execute("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) "
                           "VALUES ($1, $2, $3, $4, 'camera_name')", lid, pid, kind, ref)
    await pool.execute("INSERT INTO person_fact (fact_id, person_id, category, value_text, voice) VALUES "
                       "('f1', 'p-sam', 'relationship', 'my neighbor', 'ask_answer')")
    await pool.execute(
        "INSERT INTO orion_ask (ask_id, question, source_kind, source_ref, status, created_at, expires_at) VALUES "
        "('ask-ups', 'Who is Parcel van to you?', 'person_fact', 'p-ups|relationship', 'open', now(), "
        "now() + interval '1 day')")


@needs_pg
def test_list_shows_people_most_seen_first_without_orion() -> None:
    async def body(pool, client):
        await _world(pool)
        r = (await client.get("/api/people")).json()
        assert [p["name"] for p in r["people"]] == ["Sam", "Alex", "Parcel van"]
        sam = r["people"][0]
        assert (sam["clusters"], sam["belongings"], sam["days"], sam["image_ref"]) == (2, 1, 6, f"thumb:{THUMB}")
        assert [(f["label"], f["value"]) for f in sam["facts"]] == [("Relationship", "my neighbor")]
        assert r["people"][2]["open_question"] == {"ask_id": "ask-ups", "question": "Who is Parcel van to you?"}
        # Each card's menu holds only what that card may hold (2026-12-17).
        menus = {p["name"]: [c["key"] for c in p["categories"]] for p in r["people"]}
        assert sam["categories"][0] == {"key": "relationship", "label": "Relationship"}
        assert "sexuality" in menus["Alex"] and "sexuality" not in menus["Sam"] + menus["Parcel van"]
        assert not any("animal_kind" in m for m in menus.values())
    _run(body)


@needs_pg
def test_add_and_remove_a_fact() -> None:
    async def body(pool, client):
        await _world(pool)
        r = await client.post("/api/people/p-sam/facts", json={"category": "age", "value": "  about   ten "})
        assert r.status_code == 200
        fid = r.json()["fact_id"]
        assert await pool.fetchrow("SELECT category, value_text, voice FROM person_fact WHERE fact_id=$1", fid) == (
            "age", "about ten", "hub_edit")
        assert (await client.post("/api/people/p-sam/facts", json={"category": "shoe", "value": "x"})).status_code == 422
        assert (await client.post("/api/people/nobody/facts", json={"category": "age", "value": "x"})).status_code == 404
        assert (await client.post("/api/people/r-self/facts", json={"category": "age", "value": "x"})).status_code == 404
        assert (await client.post(f"/api/people/p-sam/facts/{fid}/remove")).status_code == 200
        assert (await client.post(f"/api/people/p-sam/facts/{fid}/remove")).status_code == 404
        assert (await client.post("/api/people/r-you/facts/f1/remove")).status_code == 404   # not their fact
        facts = (await client.get("/api/people")).json()["people"][0]["facts"]
        assert [f["fact_id"] for f in facts] == ["f1"]
    _run(body)


@needs_pg
def test_not_a_person_closes_its_question_and_sinks_to_the_bottom() -> None:
    published: list = []

    async def body(pool, client):
        await _world(pool)
        r = (await client.post("/api/people/p-ups/status", json={"status": "not_a_person"})).json()
        assert r["closed_asks"] == ["ask-ups"]
        assert await pool.fetchval("SELECT status FROM orion_ask WHERE ask_id='ask-ups'") == "dismissed"
        people = (await client.get("/api/people")).json()["people"]
        assert people[-1]["name"] == "Parcel van" and people[-1]["status"] == "not_a_person"
        assert people[-1]["open_question"] is None
        assert (await client.post("/api/people/p-ups/status", json={"status": "active"})).status_code == 200
        assert (await client.post("/api/people/p-ups/status", json={"status": "gone"})).status_code == 422
    _run(body, published)
    assert [(e.ask_id, e.status, e.source_kind) for e in published] == [("ask-ups", "dismissed", "person_fact")]


@needs_pg
def test_same_person_joins_two_names_moves_facts_and_closes_the_question() -> None:
    """2026-10-29, live: a first name and a full name were two people; she answered
    "How do you know <full name>?" and was then asked about the first name."""
    published: list = []

    async def body(pool, client):
        await _world(pool)
        await pool.execute("INSERT INTO person (person_id, display_name, role) VALUES ('p-sam2', 'Sam Lee', 'other')")
        await pool.execute("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) "
                           "VALUES ('l9', 'p-sam2', 'vision_individual', 'sam-9', 'camera_name')")
        await pool.execute(
            "INSERT INTO orion_ask (ask_id, question, source_kind, source_ref, status, created_at, expires_at) VALUES "
            "('ask-sam2', 'How do you know Sam Lee?', 'person_fact', 'p-sam2|relationship', 'open', now(), "
            "now() + interval '1 day'), ('ask-sam', 'Pronouns for Sam?', 'person_fact', 'p-sam|pronouns', 'open', "
            "now(), now() + interval '1 day')")
        r = (await client.post("/api/people/p-sam2/same-as", json={"into": "p-sam"})).json()
        # Its facts move (none here), its open question closes; the kept person's
        # relationship is already answered, so that question would close too.
        assert (r["into"], r["facts_moved"], r["closed_asks"]) == ("p-sam", 0, ["ask-sam2"])
        people = (await client.get("/api/people")).json()["people"]
        assert [p["name"] for p in people].count("Sam Lee") == 0
        sam = next(p for p in people if p["person_id"] == "p-sam")
        assert sam["also_called"] == [{"person_id": "p-sam2", "name": "Sam Lee"}]
        assert sam["open_question"]["ask_id"] == "ask-sam"
        # A fact typed on a joined name lands on the person kept.
        fid = (await client.post("/api/people/p-sam2/facts", json={"category": "age", "value": "ten"})).json()["fact_id"]
        assert await pool.fetchval("SELECT person_id FROM person_fact WHERE fact_id = $1", fid) == "p-sam"
        # Refused: itself, an unknown person, Orion, or a name already joined to someone.
        assert (await client.post("/api/people/p-sam/same-as", json={"into": "p-sam"})).status_code == 422
        assert (await client.post("/api/people/p-sam/same-as", json={"into": "nobody"})).status_code == 404
        assert (await client.post("/api/people/p-sam/same-as", json={"into": "r-self"})).status_code == 404
        r = await client.post("/api/people/r-you/same-as", json={"into": "p-sam"})
        assert r.status_code == 422 and r.json()["detail"] == "interlocutor_is_kept"   # her own card is kept
        r = await client.post("/api/people/p-ups/same-as", json={"into": "p-sam2"})
        assert r.status_code == 422 and r.json()["detail"] == "into_is_merged"
        # Hers was folded under another name before that was a rule: that name can not be moved, and take her with it.
        await pool.execute("UPDATE person SET merged_into = 'p-ups' WHERE person_id = 'r-you'")
        r = await client.post("/api/people/p-ups/same-as", json={"into": "p-sam"})
        assert r.status_code == 422 and r.json()["detail"] == "interlocutor_is_kept"
        await pool.execute("UPDATE person SET merged_into = NULL WHERE person_id = 'r-you'")
        await pool.execute("UPDATE person SET status = 'not_a_person' WHERE person_id = 'p-typo'")
        r = await client.post("/api/people/p-ups/same-as", json={"into": "p-typo"})
        assert r.status_code == 422 and r.json()["detail"] == "into_is_not_a_person"
        # Joining the kept person into someone else carries the earlier name along.
        assert (await client.post("/api/people/p-sam/same-as", json={"into": "r-you"})).status_code == 200
        assert dict(await pool.fetch("SELECT person_id, merged_into FROM person WHERE person_id IN ('p-sam', 'p-sam2')")) == {
            "p-sam": "r-you", "p-sam2": "r-you"}
        assert await pool.fetchval("SELECT count(*) FROM person_fact WHERE person_id = 'r-you'") == 2
        # Undo: the name is its own person again.
        assert (await client.post("/api/people/p-sam2/same-as", json={"into": None})).status_code == 200
        assert await pool.fetchval("SELECT merged_into FROM person WHERE person_id = 'p-sam2'") is None
    _run(body, published)
    assert [e.ask_id for e in published][:1] == ["ask-sam2"]


async def _orion_says(pool, eid, a, b, action="apart", because="their voices are not the same", **more) -> None:
    row = {"event_id": eid, "person_id": a, "other_person_id": b, "action": action, "because": because, **more}
    await pool.execute(f"INSERT INTO orion_someone_event ({', '.join(row)}, at) VALUES ({', '.join(f'${i + 1}' for i in range(len(row)))}, now())", *row.values())


@needs_pg
def test_undo_frees_the_name_with_its_facts_and_whoever_was_joined_to_that_name() -> None:
    """Review of PR #6116, 10: Undo freed only the one row, and left its facts behind."""
    async def body(pool, client):
        await _world(pool)
        await pool.execute("INSERT INTO person (person_id, display_name) VALUES ('p-a', 'Ann'), ('p-b', 'Annie'), ('p-c', 'Anna')")
        await pool.execute("INSERT INTO person_fact (fact_id, person_id, category, value_text, voice) VALUES ('fb', 'p-b', 'age', 'ten', 'hub_edit'), "
                           "('fa', 'p-a', 'age', 'forty', 'hub_edit')")
        merged = lambda: pool.fetch("SELECT person_id, merged_into FROM person WHERE person_id IN ('p-a', 'p-b', 'p-c')")  # noqa: E731
        assert (await client.post("/api/people/p-c/same-as", json={"into": "p-b"})).status_code == 200
        r = await client.post("/api/people/p-b/same-as", json={"into": "p-a"})
        assert r.json()["facts_moved"] == 1 and dict(await merged()) == {"p-a": None, "p-b": "p-a", "p-c": "p-a"}
        assert (await client.post("/api/people/p-c/same-as", json={"into": "p-sam"})).json()["detail"] == "is_joined_already"
        assert (await client.post("/api/people/p-b/same-as", json={"into": None})).status_code == 200
        assert dict(await merged()) == {"p-a": None, "p-b": None, "p-c": "p-b"}
        assert dict(await pool.fetch("SELECT fact_id, person_id FROM person_fact WHERE fact_id IN ('fa', 'fb')")) == {"fa": "p-a", "fb": "p-b"}
        # Her newer word is over her older one, and a name can be taken out from the middle of a group alone.
        assert (await client.post("/api/people/p-b/same-as", json={"into": "p-a"})).status_code == 200
        assert (await client.post("/api/people/p-c/same-as", json={"into": None})).status_code == 200
        assert dict(await merged()) == {"p-a": None, "p-b": "p-a", "p-c": None}
    _run(body)


@needs_pg
def test_orions_two_people_stands_and_juniper_reads_why() -> None:
    """Review of PR #6116, 7 and 10."""
    async def body(pool, client):
        await _world(pool)
        await pool.execute("INSERT INTO person (person_id, display_name) VALUES ('p-b', 'Bram')")
        await pool.execute("INSERT INTO person_fact (fact_id, person_id, category, value_text, voice) VALUES ('fb', 'p-b', 'age', 'ten', 'hub_edit')")
        assert (await client.post("/api/people/p-b/same-as", json={"into": "p-sam"})).status_code == 200
        # As orion-sql-writer stores it (services/orion-sql-writer/tests/test_orion_someone_pg.py runs that half).
        await _orion_says(pool, "e1", "p-sam", "p-b")
        await pool.execute("UPDATE person SET merged_into = NULL WHERE person_id = 'p-b'")
        await pool.execute("UPDATE person_fact SET person_id = 'p-b' WHERE fact_id = 'fb'")
        got = (await client.get("/api/people")).json()
        cards = {p["person_id"]: p for p in got["people"]}
        (note,) = cards["p-sam"]["orion_says_two"]
        assert note == cards["p-b"]["orion_says_two"][0] and got["joins_read"] is True
        assert (note["name"], note["other"], note["because"], note["facts"]) == ("Bram", "Sam", "their voices are not the same", ["Age: ten"])
        r = await client.post("/api/people/p-b/same-as", json={"into": "p-sam"})   # and it is not joined again over Orion's word
        assert r.status_code == 409 and r.json()["detail"]["because"] == "their voices are not the same"
        assert await pool.fetchval("SELECT merged_into FROM person WHERE person_id = 'p-b'") is None
        assert (await client.post("/api/people/p-b/same-as", json={"into": None})).status_code == 200   # she has read it
        assert not any(p["orion_says_two"] for p in (await client.get("/api/people")).json()["people"])
    _run(body)


@needs_pg
def test_a_road_that_orion_said_is_not_theirs_refuses_the_join_too_and_who_orion_joined_is_seen() -> None:
    async def body(pool, client):
        await _world(pool)
        await pool.execute("INSERT INTO person (person_id, display_name, status, said_name, merged_into) VALUES ('m-1', '', 'met', 'Moss', 'p-sam'), "
                           "('m-2', '', 'met', NULL, NULL)")
        await pool.execute("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) VALUES ('h1', 'm-2', 'handle', 'reddit:x', 'orion')")
        await pool.execute("INSERT INTO person_fact (fact_id, person_id, category, value_text, voice) VALUES ('fm', 'm-1', 'age', 'old', 'hub_edit')")
        await _orion_says(pool, "e0", "m-1", "p-sam", action="same")
        await _orion_says(pool, "e1", "p-sam", None, road_kind="handle", road_ref="reddit:x")
        assert (await client.post("/api/people/m-2/same-as", json={"into": "p-sam"})).status_code == 409
        sam = next(p for p in (await client.get("/api/people")).json()["people"] if p["person_id"] == "p-sam")
        assert sam["also_called"] == [{"person_id": "m-1", "name": "Moss", "by_orion": True}] and "old" in [f["value"] for f in sam["facts"]]
        assert (await client.post("/api/people/p-sam/facts/fm/remove")).status_code == 200
        assert (await client.post("/api/people/m-1/same-as", json={"into": None})).status_code == 200   # Juniper can say that they are two
        assert await pool.fetchval("SELECT merged_into FROM person WHERE person_id = 'm-1'") is None
    _run(body)


@needs_pg
def test_the_page_says_when_it_could_not_look_up_what_orion_took_apart() -> None:
    async def body(pool, client):
        await _world(pool)
        await pool.execute("DROP TABLE person_join")
        got = (await client.get("/api/people")).json()
        assert got["joins_read"] is False and len(got["people"]) == 3
    _run(body)


def test_words_about_two_that_orion_took_apart() -> None:
    note = {"name": "Bram", "other": "Sam", "because": "two voices", "facts": ["Age: ten"], "facts_known": True}
    got = _node(f"""[api.twoLine({json.dumps(note)}), api.twoLine({json.dumps({**note, "facts": [], "facts_known": False})}),
      api.refusal({{detail: {{code: "orion_said_two_people", because: "two voices"}}}}), api.refusal(null)]""")
    assert got == [
        'You joined Bram and Sam. Orion says they are two people: "two voices". What you had said about Bram is on their own card again: Age: ten.',
        'You joined Bram and Sam. Orion says they are two people: "two voices". What you had said about Bram before the join may still be on the card of Sam.',
        'Not joined. Orion says they are two people: "two voices".', "That did not save. Please try again."]


async def _animals(pool) -> None:
    await _world(pool)
    await pool.execute("INSERT INTO person (person_id, display_name, role, merged_into) VALUES "
                       "('r-dog', 'Biscuit', 'animal', NULL), ('r-dog-old', 'Rusty', 'animal', 'r-dog'), "
                       "('r-cat', 'Miso', 'animal', NULL)")


async def _story(pool, sid: str, started: str) -> None:
    from datetime import datetime

    await pool.execute("INSERT INTO vision_motion_story (story_id, stream_id, kind, started_at) "
                       "VALUES ($1, 'walkway', 'dog', $2)", sid, datetime.fromisoformat(started))


async def _said(pool, aid: str, sid: str, cluster: str, action: str, name, minute: int, *, via="motion_story",
                image="ab") -> None:
    from datetime import datetime, timezone

    await pool.execute(
        "INSERT INTO orion_ask (ask_id, question, source_kind, source_ref, status, answered_at, created_at, "
        "answer_detail, image_ref) VALUES ($1, 'q', 'vision_individual', $2, 'answered', $3, $3, $4::jsonb, $5)",
        aid, cluster, datetime(2026, 12, 1, 12, minute, tzinfo=timezone.utc),
        json.dumps({"via": via, "story_id": sid, "action": action, "name": name}), f"thumb:{image * 32}")


@needs_pg
def test_an_animals_days_are_only_stories_where_she_named_it() -> None:
    async def body(pool, client):
        await _animals(pool)
        # 03:00 and 08:00 UTC are two Denver days (Nov 30 and Dec 1).
        for sid, at in (("st1", "2026-12-01T03:00:00+00:00"), ("st2", "2026-12-01T08:00:00+00:00"),
                        ("st3", "2026-12-01T09:00:00+00:00"), ("st4", "2026-12-05T18:00:00+00:00"),
                        ("st5", "2026-12-06T18:00:00+00:00"), ("st6", "2026-12-07T18:00:00+00:00")):
            await _story(pool, sid, at)
        await _said(pool, "n1", "st1", "d1", "name", "biscuit ", 1, image="11")
        await _said(pool, "n2", "st2", "d1", "confirm", "Rusty", 2, image="22")        # the earlier name
        await _said(pool, "n3", "st3", "d2", "someone_else", "Biscuit", 3, image="33")  # same Denver day as st2
        await _said(pool, "n4a", "st4", "d1", "name", "Biscuit", 4)
        await _said(pool, "n4b", "st4", "d1", "someone_else", None, 5)                  # she took it back
        await _said(pool, "n5", "st5", "d1", "unsure", "Biscuit", 6)
        await _said(pool, "n6", "st6", "d1", "name", "Biscuit", 7, via="card")          # not a story answer
        await _story(pool, "st7", "2026-12-08T18:00:00+00:00")
        await _said(pool, "n7", "st7", "sam-2", "confirm", "Biscuit", 8)                # a person with the same name
        await pool.execute("INSERT INTO vision_individual (individual_id, stream_id, kind, centroid, centroid_n, "
                           "first_seen_at, last_seen_at, sighting_count, distinct_days, label) VALUES "
                           "('bike-1', 'walkway', 'bicycle', '{1,0}', 1, now(), now(), 1, 1, 'Biscuit')")
        await _story(pool, "st8", "2026-12-09T18:00:00+00:00")
        await _said(pool, "n8", "st8", "bike-1", "name", "Biscuit", 9)                  # a bicycle with the same name
        people = {p["name"]: p for p in (await client.get("/api/people")).json()["people"]}
        dog, cat = people["Biscuit"], people["Miso"]
        assert (dog["role"], dog["days"], dog["last_seen_at"], dog["image_ref"]) == (
            "animal", 2, "2026-12-01T09:00:00+00:00", "thumb:" + "33" * 32)
        assert dog["also_called"] == [{"person_id": "r-dog-old", "name": "Rusty"}]
        assert dog["categories"][0] == {"key": "animal_kind", "label": "Animal kind"}
        assert "Rusty" not in people
        # An animal she never named on camera is still on the list.
        assert (cat["days"], cat["last_seen_at"], cat["image_ref"]) == (0, None, None)
        assert people["Sam"]["days"] == 6
    _run(body)


@needs_pg
def test_a_card_refuses_what_it_may_not_hold_and_an_animal_is_never_joined_to_a_person() -> None:
    async def body(pool, client):
        await _animals(pool)

        async def add(pid, category):
            r = await client.post(f"/api/people/{pid}/facts", json={"category": category, "value": "x"})
            return r.status_code, r.json().get("detail")

        assert await add("p-sam", "sexuality") == (422, "category_not_for_them")
        assert await add("r-dog", "sexuality") == (422, "category_not_for_them")
        assert await add("r-dog-old", "gender") == (422, "category_not_for_them")
        assert await add("p-sam", "animal_kind") == (422, "category_not_for_them")
        assert (await add("r-you", "sexuality"))[0] == 200
        assert (await add("r-dog-old", "animal_kind"))[0] == 200
        # A name joined to the interlocutor's card counts as that card, not as its own role.
        await pool.execute("INSERT INTO person (person_id, display_name, role, merged_into) "
                           "VALUES ('p-nick', 'Nick Name', 'other', 'r-you')")
        assert (await add("p-nick", "goals"))[0] == 200
        assert (await add("p-nick", "sexuality"))[0] == 200
        rows = await pool.fetch("SELECT person_id, category FROM person_fact WHERE voice = 'hub_edit'")
        assert sorted({tuple(r) for r in rows}) == [
            ("r-dog", "animal_kind"), ("r-you", "goals"), ("r-you", "sexuality")]
        for one, other in (("p-sam", "r-dog"), ("r-dog", "p-sam")):
            r = await client.post(f"/api/people/{one}/same-as", json={"into": other})
            assert (r.status_code, r.json()["detail"]) == (422, "animal_and_person")
        assert (await client.post("/api/people/r-cat/same-as", json={"into": "r-dog"})).status_code == 200
    _run(body)
