"""Looking at and deleting saved pictures from Hub (issue #5753, scripts/saved_pictures_routes.py).

Pure checks first, then the REAL routes against a throwaway Postgres with the real migrations (set
ORION_MEMORY_EPISODE_TEST_DATABASE_URL, the admin DSN of a throwaway server; each test creates and drops
its own database). The bus is a fake that carries real envelopes. Made-up names only.
"""

from __future__ import annotations

import asyncio
import json
import os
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

from orion.core.bus.async_service import RpcNoListener  # noqa: E402
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef  # noqa: E402
from orion.core.bus.codec import OrionCodec  # noqa: E402
from orion.schemas import vision as v  # noqa: E402
from scripts import saved_pictures_routes as sp  # noqa: E402

ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
SQL = REPO_ROOT / "services" / "orion-sql-db"
MIGRATIONS = [SQL / f"manual_migration_{f}.sql" for f in (
    "walkway_camera_v1", "walkway_privacy_v2", "vision_confirm_asks_v1", "vision_ask_names_v1",
    "vision_person_album_v1", "person_record_v1", "person_merge_v1")]
needs_pg = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
JS = HUB_ROOT / "static" / "js" / "saved-pictures.js"
THUMB = "ab" * 32
HUB = {"X-Requested-With": "orion-hub"}


def test_routes_are_mounted_and_the_page_loads_the_script() -> None:
    main = (HUB_ROOT / "scripts" / "main.py").read_text()
    assert "app.include_router(saved_pictures_router)" in main
    html = (HUB_ROOT / "templates" / "index.html").read_text()
    # Before people.js, which uses it, and inside the card that shows people.
    assert html.index("/static/js/saved-pictures.js") < html.index("/static/js/people.js")
    assert html.index('id="peopleCard"') < html.index('id="unnamedPeople"') < html.index('id="peopleList"')


def test_hub_never_writes_these_tables_and_its_picture_mount_is_read_only() -> None:
    src = (HUB_ROOT / "scripts" / "saved_pictures_routes.py").read_text()
    assert not any(w in src for w in ("DELETE FROM", "UPDATE vision", "UPDATE orion_ask", ".unlink("))
    compose = (HUB_ROOT / "docker-compose.yml").read_text()
    assert "/crop_thumbs}:${HUB_VISION_CROP_THUMB_DIR:-/mnt/telemetry/orion-vision-host/crop_thumbs}:ro" in compose


def _node(expr: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = f"const api = require({json.dumps(str(JS))}); process.stdout.write(JSON.stringify({expr}));"
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_the_words_she_reads() -> None:
    ask, told = _node("""[api.confirmText("Marlow", {pictures: 4, face_vectors: 1, crops: 3, unmatched: 2}, "person"),
      api.doneText({pictures_deleted: 4, face_vectors_deleted: 1, warnings: ["older_pictures_not_matched:2"]})]""")
    assert all("2 older pictures from the same moments stay" in t for t in (ask, told))
    one, everyone, done, shared = _node("""[
      api.confirmText("this picture", {pictures: 2, face_vectors: 1, crops: 1}, "crop"),
      api.confirmText("Marlow", {pictures: 40, face_vectors: 12, crops: 31}, "person"),
      api.doneText({pictures_deleted: 40, face_vectors_deleted: 12, pictures_kept_shared: 0}),
      api.doneText({pictures_deleted: 1, face_vectors_deleted: 0, pictures_kept_shared: 1})]""")
    assert "2 picture files and 1 face vector will go" in one and "cannot be undone" in one
    assert "everything saved of Marlow" in everyone and "40 picture files and 12 face vectors" in everyone
    assert "cannot be undone" in everyone
    assert done == "Deleted: 40 picture files and 12 face vectors."
    assert "1 file stays because another saved picture uses it" in shared


def test_more_deleted_than_she_confirmed_is_said() -> None:
    more, same = _node("""[7, 5].map((went) => api.doneText(
      {crops_deleted: went, pictures_deleted: went, face_vectors_deleted: 0}, {crops: 5}))""")
    assert "That is 2 more sightings than the count you saw." in more
    assert "than the count you saw" not in same


@pytest.mark.parametrize("error", [
    "saved_pictures_delete_no_answer_yet", "saved_pictures_delete_not_running", "busy", "not_found",
    "picture_files_not_deleted:no_confirmation:TimeoutError", "rows_not_deleted:OperationalError", "missing_grant:x", "",
    "failed:OperationalError", "saved_pictures_delete_reply_undecodable", "status 500"])
def test_no_failure_reads_as_deleted(error) -> None:
    text = _node(f"api.errorText({json.dumps(error)})")
    if error.startswith(("failed:", "status 5")) or error.endswith("undecodable"):
        assert "cannot say" in text and "ot deleted" not in text      # nobody knows, so neither is claimed
    assert not text.startswith("Deleted") and any(w in text for w in ("ot deleted", "ot finished", "cannot say", "nothing saved"))


# --- real Postgres --------------------------------------------------------------------------------------


class FakeBus:
    enabled = True
    codec = OrionCodec()

    def __init__(self, reply=None, error=None) -> None:
        self.reply, self.error, self.sent = reply, error, []

    async def rpc_request(self, channel, env, *, reply_channel, timeout_sec, health_label, require_listener):
        assert channel == v.SAVED_PICTURES_DELETE_CHANNEL and require_listener
        assert env.reply_to == reply_channel and reply_channel.startswith(v.SAVED_PICTURES_DELETE_REPLY_PREFIX)
        self.sent.append(v.VisionSavedPicturesDeleteV1.model_validate(env.payload))
        if self.error:
            raise self.error
        return {"data": self.codec.encode(BaseEnvelope(
            kind=v.SAVED_PICTURES_DELETE_RESULT_KIND, source=ServiceRef(name="orion-sql-writer", version="t"),
            payload=self.reply))}


def _client(pool=None):
    import httpx
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(sp.router)
    app.state.memory_pg_pool = pool
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub")


def _delete(monkeypatch, bus, body, headers=HUB):
    monkeypatch.setattr(sp, "_rpc_bus", lambda: bus)

    async def go():
        async with _client() as c:
            return await c.post("/api/saved-pictures/delete", json=body, headers=headers)
    return asyncio.run(go())


def test_delete_relays_only_what_the_writer_confirmed(monkeypatch) -> None:
    good = v.VisionSavedPicturesDeleteResultV1(ok=True, crops_deleted=3, pictures_deleted=5).model_dump(mode="json")
    bus = FakeBus(good)
    r = _delete(monkeypatch, bus, {"scope": "person", "id": "p-1"})
    assert r.status_code == 200 and r.json()["ok"] is True and r.json()["pictures_deleted"] == 5
    assert (bus.sent[0].scope, bus.sent[0].target_id) == ("person", "p-1")
    bad = v.VisionSavedPicturesDeleteResultV1(ok=False, error="busy").model_dump(mode="json")
    r = _delete(monkeypatch, FakeBus(bad), {"scope": "crop", "id": "c"})
    assert r.json()["ok"] is False and r.json()["error"] == "busy"


@pytest.mark.parametrize("bus, status, detail", [
    (FakeBus(error=RpcNoListener("x")), 503, "saved_pictures_delete_not_running"),
    (FakeBus(error=asyncio.TimeoutError()), 504, "saved_pictures_delete_no_answer_yet"),
    (FakeBus({"deleted": True}), 502, "saved_pictures_delete_reply_undecodable")])
def test_no_answer_is_never_ok(monkeypatch, bus, status, detail) -> None:
    r = _delete(monkeypatch, bus, {"scope": "crop", "id": "c"})
    assert (r.status_code, r.json()["detail"]) == (status, detail)


def test_another_page_cannot_send_it(monkeypatch) -> None:
    bus = FakeBus()
    assert _delete(monkeypatch, bus, {"scope": "crop", "id": "c"}, headers={}).status_code == 403
    assert _delete(monkeypatch, bus, {"scope": "everything", "id": "c"}).status_code == 422
    assert bus.sent == []


@needs_pg
def test_lists_counts_and_unnamed_people_by_camera(monkeypatch) -> None:
    import asyncpg

    async def go():
        name = f"saved_{uuid.uuid4().hex[:10]}"
        admin = await asyncpg.connect(ADMIN_DSN)
        await admin.execute(f'CREATE DATABASE "{name}"')
        pool = await asyncpg.create_pool(dsn=ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}", min_size=1, max_size=2)
        try:
            for f in MIGRATIONS:
                await pool.execute(f.read_text())
            # manual_migration_vision_split_v1.sql; the file also builds indexes CONCURRENTLY, not needed here.
            await pool.execute("ALTER TABLE vision_crop_observation ADD COLUMN IF NOT EXISTS individual_id TEXT")
            for iid, stream, kind, label in (("a", "cam0", "person", "Marlow"), ("bike", "cam0", "bicycle", "Marlow's bike"),
                                             ("u1", "carbon", "person", None), ("u2", "walkway", "person", " "),
                                             ("dog", "walkway", "dog", None)):
                await pool.execute(
                    "INSERT INTO vision_individual (individual_id, stream_id, kind, centroid, first_seen_at, last_seen_at, "
                    "label) VALUES ($1, $2, $3, '{1,0}', now(), now(), $4)", iid, stream, kind, label)
                await pool.execute(
                    "INSERT INTO vision_individual_sighting (sighting_id, individual_id, stream_id, started_at, ended_at, "
                    "thumb_ref) VALUES ('s-' || $1, $1, $2, now(), now(), $3)", iid, stream, f"thumb:{THUMB}")
            for n in range(sp.PAGE + 1):
                await pool.execute(
                    "INSERT INTO vision_crop_observation (crop_id, observation_id, stream_id, observed_at, label, score, "
                    "box_xyxy, thumb_ref, face_embedding, individual_id) VALUES ($1, $1, 'cam0', now() - $2 * interval "
                    "'1 minute', 'person', 0.9, '{0,0,1,1}', $3, $4, 'a')", f"c{n:03d}", n, f"thumb:{n:064x}",
                    [1.0] if n < 5 else None)
            # Kept pictures: of someone pruned long ago, and one that names nobody.
            for cid, stream, iid in (("g", "carbon", "ghost"), ("loose", "walkway", None)):
                await pool.execute(
                    "INSERT INTO vision_crop_observation (crop_id, observation_id, stream_id, observed_at, label, score, "
                    "box_xyxy, thumb_ref, individual_id) VALUES ($1, $1, $2, now() - interval '99 days', 'person', 0.9, "
                    "'{0,0,1,1}', $3, $4)", cid, stream, f"thumb:{'c' * 64}", iid)
            await pool.execute("INSERT INTO person (person_id, display_name) VALUES ('p', 'Marlow')")
            for kind, ref in (("vision_individual", "a"), ("vision_belonging", "bike")):
                await pool.execute("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) "
                                   "VALUES ($1, 'p', $1, $2, 'camera_name')", kind, ref)
            async with _client(pool) as c:
                r = (await c.get("/api/saved-pictures", params={"scope": "person", "id": "p"})).json()
                assert r["counts"] == {"crops": sp.PAGE + 1, "pictures": sp.PAGE + 2, "face_vectors": 5, "individuals": 1,
                                       "unmatched": 0}
                assert len(r["crops"]) == sp.PAGE and r["next"]["id"] == f"c{sp.PAGE - 1:03d}"
                assert r["crops"][0]["crop_id"] == "c000" and r["crops"][0]["face_vector"] is True
                assert [b["individual_id"] for b in r["belongings"]] == ["bike"]
                # Five of the first page are deleted before "Show more": the next page still misses nobody.
                await pool.execute("DELETE FROM vision_crop_observation WHERE crop_id < 'c005'")
                r = (await c.get("/api/saved-pictures", params={"scope": "person", "id": "p", "after_at": r["next"]["at"],
                                                                "after_id": r["next"]["id"]})).json()
                assert [x["crop_id"] for x in r["crops"]] == [f"c{sp.PAGE:03d}"] and r["next"] is None
                r = (await c.get("/api/saved-pictures/count", params={"scope": "crop", "id": "c006"})).json()
                assert r["counts"] == {"crops": 1, "pictures": 1, "face_vectors": 0, "individuals": 0, "unmatched": 0}
                r = (await c.get("/api/saved-pictures/unnamed")).json()
                assert r["cameras"] == [{"camera": "carbon", "people": 2, "unsorted": 0},
                                        {"camera": "walkway", "people": 1, "unsorted": 1}]
                assert {p["individual_id"] for p in r["people"]} == {"u1", "u2", "ghost"}
                assert [p["image_ref"] for p in r["people"] if p["individual_id"] == "ghost"] == [f"thumb:{'c' * 64}"]
                r = (await c.get("/api/saved-pictures", params={"scope": "unsorted", "id": "walkway"})).json()
                assert [x["crop_id"] for x in r["crops"]] == ["loose"] and r["counts"]["crops"] == 1
                r = (await c.get("/api/saved-pictures/unnamed", params={"camera": "carbon"})).json()
                assert [p["individual_id"] for p in r["people"]] == ["u1", "ghost"] and r["next"] is None
                monkeypatch.setattr(sp, "PAGE", 1)
                seen, params = [], {}
                for _ in range(3):
                    r = (await c.get("/api/saved-pictures/unnamed", params=params)).json()
                    seen += [p["individual_id"] for p in r["people"]]
                    params = {"after_at": r["next"]["at"], "after_id": r["next"]["id"]}
                assert sorted(seen) == ["ghost", "u1", "u2"]
        finally:
            await pool.close()
            await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            await admin.close()

    asyncio.run(go())
