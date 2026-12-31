"""Deleting saved pictures of people (issue #5753): the whole path against a REAL Postgres and real files.

Runs only when ``ORION_TEST_PG_URI`` points at a throwaway database -- it TRUNCATEs the walkway tables --
with the migrations listed in .github/workflows/orion-sql-writer-tests.yml ("visual confirmation asks")
applied. The names are made up.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
for p in (str(REPO), str(SERVICE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import vision_saved_delete as vsd  # noqa: E402
from app import vision_saved_delete_loop as vsl  # noqa: E402
from app.vision_split import mean_unit  # noqa: E402
from app.vision_story_strip import PENDING, crop_key, frame_key  # noqa: E402

PG = os.getenv("ORION_TEST_PG_URI", "")
needs_pg = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
NOW = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
FACE_A, FACE_B, BODY_A, BODY_B = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.6, 0.8]


# --- pure ------------------------------------------------------------------------------------------------


def test_expiry_setting_a_typo_never_deletes() -> None:
    assert vsl.parse_expiry_days("carbon=30") == {"carbon": 30.0}
    assert vsl.parse_expiry_days("carbon=30, porch = 14") == {"carbon": 30.0, "porch": 14.0}
    assert vsl.parse_expiry_days("") == {}
    assert vsl.parse_expiry_days("carbon, =30, porch=soon, cam0=-1, cam1=nan, cam2=0") == {}


def test_only_the_laptop_expires_by_default() -> None:
    from app.settings import Settings

    assert Settings.model_fields["vision_unnamed_person_expiry_days"].default == "carbon=30"
    env = (SERVICE / ".env_example").read_text()
    assert "\nVISION_UNNAMED_PERSON_EXPIRY_DAYS=carbon=30\n" in env


def test_scrub_keeps_positions_and_drops_averages() -> None:
    ref = "thumb:" + "a" * 64
    doc = {"source": {"label": "Marlow", "centroid": [1], "face_centroid": [2]}, "pictures": ["x", ref], "by": {ref: "same"}}
    out = vsd.scrub(doc, {ref}, drop_vectors=True)
    assert out["source"] == {"label": "Marlow", "centroid": None, "face_centroid": None}
    assert out["pictures"] == ["x", vsd.tombstone(ref)] and out["by"] == {vsd.tombstone(ref): "same"}
    assert "a" * 12 not in json.dumps(out)


def test_spans_merge_per_camera() -> None:
    t = NOW
    s = timedelta(seconds=1)
    assert vsd.merge_spans([("b", t, t + s), ("a", t, t + 2 * s), ("a", t + s, t + 3 * s)]) == [
        ("a", t, t + 3 * s), ("b", t, t + s)]


# --- a small world -----------------------------------------------------------------------------------------


class World:
    def __init__(self, engine, tmp: Path) -> None:
        self.engine = engine
        self.thumbs = tmp / "thumbs"
        self.strips = tmp / "strips"
        self.thumbs.mkdir()
        (self.strips / PENDING).mkdir(parents=True)
        self.asked: list = []
        self.fail: str | None = None

    # the file owner: really unlinks, like orion-vision-host
    def owner(self, refs, spans):
        self.asked.append((list(refs), list(spans)))
        if self.fail:
            return vsd.FilesReply(ok=False, error=self.fail)
        for r in refs:
            (self.thumbs / f"{r[6:]}.jpg").unlink(missing_ok=True)
        return vsd.FilesReply(ok=True)

    def pic(self, name: str) -> str:
        h = hashlib.sha256(name.encode()).hexdigest()
        (self.thumbs / f"{h}.jpg").write_bytes(name.encode())
        return f"thumb:{h}"

    def on_disk(self, ref: str) -> bool:
        return (self.thumbs / f"{ref[6:]}.jpg").exists()

    def x(self, sql: str, **p):
        from sqlalchemy import text

        with self.engine.begin() as conn:
            r = conn.execute(text(sql), p)
            return r.fetchall() if r.returns_rows else r.rowcount

    def one(self, sql: str, **p):
        rows = self.x(sql, **p)
        return rows[0] if rows else None

    def individual(self, iid, *, label=None, stream="cam0", kind="person", bodies=(), faces=(), n=None):
        self.x("INSERT INTO vision_individual (individual_id, stream_id, kind, centroid, centroid_n, first_seen_at, "
               "last_seen_at, sighting_count, distinct_days, label, face_centroid, face_n) VALUES (:i, :s, :k, :c, :n, "
               ":t, :t, 1, 1, :l, :f, :fn)", i=iid, s=stream, k=kind, c=mean_unit(bodies) or [], n=n or len(bodies),
               t=NOW, l=label, f=mean_unit(faces), fn=len(faces))

    def crop(self, cid, iid, at, *, stream="cam0", label="person", body=BODY_A, face=None, thumb=None, face_thumb=None):
        self.x("INSERT INTO vision_crop_observation (crop_id, observation_id, stream_id, observed_at, label, score, "
               "box_xyxy, embedding, embedding_ref, thumb_ref, face_embedding, face_thumb_ref, individual_id) VALUES "
               "(:c, :c, :s, :t, :l, 0.9, '{0,0,10,10}', :e, 'emb:' || :c, :th, :f, :ft, :i)", c=cid, s=stream, t=at,
               l=label, e=body, th=thumb, f=face, ft=face_thumb, i=iid)

    def sighting(self, sid, iid, start, end, *, stream="cam0", thumb=None, face_thumb=None, crop=None, n=1):
        self.x("INSERT INTO vision_individual_sighting (sighting_id, individual_id, stream_id, started_at, ended_at, "
               "observation_count, thumb_ref, face_thumb_ref, evidence_ref, embedding_ref) VALUES (:s, :i, :st, :a, :b, "
               ":n, :t, :f, 'crop:' || :c, 'emb:' || :c)", s=sid, i=iid, st=stream, a=start, b=end, n=n, t=thumb,
               f=face_thumb, c=crop)

    def person(self, pid, name, *individuals):
        self.x("INSERT INTO person (person_id, display_name) VALUES (:p, :n)", p=pid, n=name)
        for i in individuals:
            self.x("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) VALUES "
                   "(:l, :p, 'vision_individual', :i, 'camera_name')", l=uuid.uuid4().hex, p=pid, i=i)

    def exemplar(self, cid, label, *, polarity=1, source="cluster_label", revoked=None):
        self.x("INSERT INTO vision_person_exemplar (exemplar_id, person_label, crop_id, polarity, source, revoked_at) "
               "VALUES (:e, :l, :c, :p, :s, :r)", e=uuid.uuid4().hex, l=label, c=cid, p=polarity, s=source, r=revoked)

    def ask(self, aid, ref, images, *, kind="vision_individual", status="answered", answer=None, detail=None):
        self.x("INSERT INTO orion_ask (ask_id, question, image_ref, image_refs, status, answer, answer_detail, "
               "source_kind, source_ref, answered_at, applied_at) VALUES (:a, 'Who is this?', :i, CAST(:j AS jsonb), :s, "
               ":an, CAST(:d AS jsonb), :k, :r, :t, :t)", a=aid, i=images[0] if images else None, j=json.dumps(images),
               s=status, an=answer, d=json.dumps(detail) if detail else None, k=kind, r=ref,
               t=None if status == "open" else NOW)

    def delete(self, scope, target):
        return vsd.delete_saved(self.engine, lambda c: vsd.resolve_targets(c, scope, target), delete_files=self.owner,
                                strip_dir=str(self.strips), now=NOW, lock_wait_sec=1.0,
                                asked_by="hub", scope=scope, target=target)

    def receipts(self):
        return self.x("SELECT asked_by, scope, target_id, streams, first_day, last_day, crops, pictures, face_vectors, status, "
                      "error, finished_at IS NOT NULL AS closed FROM vision_saved_delete_receipt ORDER BY started_at")

    def dump(self) -> str:
        """Every row of every table that can hold a picture or an average, as text."""
        tables = ("vision_crop_observation", "vision_individual", "vision_individual_sighting", "orion_ask",
                  "vision_ask_picture_verdict", "vision_individual_split", "vision_individual_reanchor",
                  "vision_office_session", "vision_motion_story")
        return "\n".join(str(r[0]) for t in tables for r in self.x(f"SELECT to_jsonb(t)::text FROM {t} t"))


@pytest.fixture()
def world(tmp_path):
    from sqlalchemy import create_engine, text

    engine = create_engine(PG)
    with engine.begin() as conn:
        conn.execute(text(
            "TRUNCATE orion_ask, vision_individual_pair_verdict, vision_individual_sighting, vision_individual, "
            "vision_ask_picture_verdict, vision_crop_observation, vision_individual_split, vision_individual_reanchor, "
            "vision_office_session, vision_motion_story, vision_person_exemplar, vision_person_attribution, "
            "person_link, person_fact, person, vision_saved_delete_receipt CASCADE"))
    yield World(engine, tmp_path)
    engine.dispose()


def two_people(w: World) -> SimpleNamespace:
    """Marlow (named, two crops a minute apart in one visit) and Tamsin (named, one crop)."""
    t = NOW - timedelta(hours=2)
    p = {k: w.pic(k) for k in ("a1", "a2", "fa1", "fa2", "b1", "fb1")}
    w.individual("ind-a", label="Marlow", bodies=[BODY_A, BODY_B], faces=[FACE_A, FACE_B])
    w.crop("a1", "ind-a", t, body=BODY_A, face=FACE_A, thumb=p["a1"], face_thumb=p["fa1"])
    w.crop("a2", "ind-a", t + timedelta(minutes=1), body=BODY_B, face=FACE_B, thumb=p["a2"], face_thumb=p["fa2"])
    w.sighting("s-a", "ind-a", t, t + timedelta(minutes=1), thumb=p["a2"], face_thumb=p["fa2"], crop="a2", n=2)
    w.individual("ind-b", label="Tamsin", bodies=[BODY_B], faces=[FACE_B])
    w.crop("b1", "ind-b", t, body=BODY_B, face=FACE_B, thumb=p["b1"], face_thumb=p["fb1"])
    w.sighting("s-b", "ind-b", t, t, thumb=p["b1"], face_thumb=p["fb1"], crop="b1")
    w.person("per-a", "Marlow", "ind-a")
    w.person("per-b", "Tamsin", "ind-b")
    for c, l in (("a1", "Marlow"), ("a2", "Marlow"), ("b1", "Tamsin")):
        w.exemplar(c, l)
    return SimpleNamespace(t=t, **p)


@needs_pg
def test_delete_one_crop_removes_files_row_and_every_trace(world) -> None:
    p = two_people(world)
    out = world.delete("crop", "a2")
    assert out.ok and (out.crops_deleted, out.pictures_deleted, out.face_vectors_deleted) == (1, 2, 1)
    assert not world.on_disk(p.a2) and not world.on_disk(p.fa2)
    assert world.on_disk(p.a1) and world.on_disk(p.fa1)
    assert world.x("SELECT crop_id FROM vision_crop_observation ORDER BY 1") == [("a1",), ("b1",)]
    # The averages are those of the crop that stays; the visit shows it instead.
    c, n, f, fn = world.one("SELECT centroid, centroid_n, face_centroid, face_n FROM vision_individual WHERE individual_id='ind-a'")
    assert (n, fn) == (1, 1) and c == pytest.approx(BODY_A, abs=1e-5) and f == pytest.approx(FACE_A, abs=1e-5)
    assert world.one("SELECT thumb_ref, face_thumb_ref, evidence_ref, embedding_ref FROM vision_individual_sighting "
                     "WHERE sighting_id='s-a'") == (p.a1, p.fa1, "crop:a1", "emb:a1")
    assert world.x("SELECT crop_id FROM vision_person_exemplar WHERE revoked_at IS NULL ORDER BY 1") == [("a1",), ("b1",)]
    assert p.a2 not in world.dump() and p.fa2 not in world.dump()
    # Frames are asked for by camera and moment, only around that crop.
    ((_, spans),) = world.asked
    at = p.t + timedelta(minutes=1)
    assert spans == [("cam0", at - vsd.CROP_SPAN, at + vsd.CROP_SPAN)]


@needs_pg
def test_delete_everything_of_a_person_empties_them_and_nobody_else(world) -> None:
    p = two_people(world)
    # Old copies: an answered card, her picture answer, a split record, a re-anchor record, an office session.
    world.ask("k1", "ind-a", [p.fa1, p.a1], answer="Marlow", detail={"pictures": {p.fa1: "same"}})
    world.x("INSERT INTO vision_ask_picture_verdict (ask_id, image_ref, picture_index, individual_id, verdict, name, crop_id, "
            "answered_at) VALUES ('k1', :r, 0, 'ind-a', 'same', 'Marlow', 'a1', now())", r=p.fa1)
    whole = json.dumps({"source": {"individual_id": "ind-a", "centroid": BODY_A, "face_centroid": FACE_A},
                        "sightings": [{"thumb_ref": p.a1}]})
    world.x("INSERT INTO vision_individual_split (split_id, source_individual_id, ask_id, group_key, status, before, after) "
            "VALUES ('sp', 'ind-a', 'k1', '', 'split', CAST(:b AS jsonb), CAST(:b AS jsonb))", b=whole)
    cen = json.dumps({"centroid": BODY_A, "centroid_n": 2})
    world.x("INSERT INTO vision_individual_reanchor (reanchor_id, run_id, individual_id, action, rule, crop_ids, before, after) "
            "VALUES ('r', 'r', 'ind-a', 'undo', 'x', '[]', CAST(:c AS jsonb), CAST(:c AS jsonb))", c=cen)
    world.x("INSERT INTO vision_office_session (session_id, stream_id, started_at, last_seen_at, image_refs) VALUES "
            "('o', 'cam0', :t, :t, CAST(:i AS jsonb))", t=p.t, i=json.dumps([p.a2, p.b1]))
    world.x("INSERT INTO vision_person_attribution (individual_id, person_label, channel, score, band, model_version, "
            "decided_at) VALUES ('other', 'Marlow', 'face', 0.7, 'unsure', 'v', now())")

    out = world.delete("person", "per-a")

    assert out.ok and (out.crops_deleted, out.pictures_deleted, out.face_vectors_deleted) == (2, 4, 2)
    assert (out.individuals_deleted, out.individuals_emptied) == (0, 1)
    assert [world.on_disk(x) for x in (p.a1, p.a2, p.fa1, p.fa2, p.b1, p.fb1)] == [False] * 4 + [True] * 2
    left = world.dump()
    for ref in (p.a1, p.a2, p.fa1, p.fa2):
        assert ref not in left
    assert world.one("SELECT label, centroid, centroid_n, face_centroid, face_n FROM vision_individual "
                     "WHERE individual_id='ind-a'") == ("Marlow", [], 0, None, 0)
    split = world.one("SELECT before->'source', after->'source' FROM vision_individual_split")
    assert all(s["centroid"] is None and s["face_centroid"] is None for s in split)
    assert world.one("SELECT before->'centroid', after->'centroid' FROM vision_individual_reanchor") == ([], [])
    assert world.one("SELECT image_refs FROM vision_office_session") == ([p.b1],)
    # Her answer is still there, without the picture; positions on the card are kept.
    assert world.one("SELECT verdict, crop_id, image_ref FROM vision_ask_picture_verdict") == ("same", None, vsd.tombstone(p.fa1))
    assert world.one("SELECT image_refs, answer FROM orion_ask WHERE ask_id='k1'") == (
        [vsd.tombstone(p.fa1), vsd.tombstone(p.a1)], "Marlow")
    assert world.one("SELECT revoked_at IS NOT NULL FROM vision_person_attribution") == (True,)
    # The other person is untouched.
    assert world.one("SELECT centroid_n, face_n FROM vision_individual WHERE individual_id='ind-b'") == (1, 1)
    assert world.x("SELECT crop_id FROM vision_person_exemplar WHERE revoked_at IS NULL") == [("b1",)]


@needs_pg
def test_a_file_another_crop_uses_stays_until_that_crop_goes(world) -> None:
    p = two_people(world)
    # Same bytes, same file: b1's body picture is a1's.
    world.x("UPDATE vision_crop_observation SET thumb_ref = :r WHERE crop_id = 'b1'", r=p.a1)
    world.x("UPDATE vision_individual_sighting SET thumb_ref = :r WHERE sighting_id = 's-b'", r=p.a1)
    out = world.delete("person", "per-a")
    assert out.ok and out.pictures_kept_shared == 1 and out.pictures_deleted == 3
    assert world.on_disk(p.a1)
    assert world.one("SELECT thumb_ref FROM vision_individual_sighting WHERE sighting_id='s-b'") == (p.a1,)
    assert world.one("SELECT thumb_ref FROM vision_individual_sighting WHERE sighting_id='s-a'") == (None,)
    out = world.delete("crop", "b1")
    assert out.ok and out.pictures_kept_shared == 0
    assert not world.on_disk(p.a1)


@needs_pg
def test_nothing_changes_in_the_database_when_the_files_are_not_confirmed(world) -> None:
    p = two_people(world)
    before = world.dump()
    world.fail = "no_confirmation:TimeoutError"
    out = world.delete("person", "per-a")
    assert not out.ok and out.error == "picture_files_not_deleted:no_confirmation:TimeoutError"
    assert out.crops_deleted == 0 and world.dump() == before
    # The same request works once the file owner is back, even though some files are already gone.
    world.fail = None
    (world.thumbs / f"{p.a1[6:]}.jpg").unlink()
    assert world.delete("person", "per-a").ok
    assert world.delete("crop", "a1").error == "not_found"


@needs_pg
def test_a_database_failure_after_the_files_is_reported_and_can_be_retried(world, monkeypatch) -> None:
    two_people(world)
    real = vsd._scrub_asks
    monkeypatch.setattr(vsd, "_scrub_asks", lambda *a: 1 / 0)
    before = world.dump()
    out = world.delete("person", "per-a")
    assert not out.ok and out.error == "rows_not_deleted:ZeroDivisionError" and world.dump() == before
    monkeypatch.setattr(vsd, "_scrub_asks", real)
    assert world.delete("person", "per-a").ok


@needs_pg
def test_a_missing_grant_stops_it_before_any_file_goes(world) -> None:
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    p = two_people(world)
    role = f"t_{uuid.uuid4().hex[:8]}"
    with world.engine.begin() as conn:
        conn.execute(text(f"CREATE ROLE {role} LOGIN PASSWORD 'x'"))
        conn.execute(text(f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {role}"))
        conn.execute(text(f"REVOKE UPDATE ON vision_ask_picture_verdict FROM {role}"))
    limited = create_engine(make_url(PG).set(username=role, password="x"))
    try:
        def attempt():
            return vsd.delete_saved(limited, lambda c: vsd.resolve_targets(c, "crop", "a1"), delete_files=world.owner,
                                    asked_by="hub", scope="crop", target="a1")

        out = attempt()
        assert not out.ok and out.error == "missing_grant:vision_ask_picture_verdict"
        world.x(f"GRANT UPDATE ON vision_ask_picture_verdict TO {role}")
        world.x(f"REVOKE INSERT ON vision_saved_delete_receipt FROM {role}")
        assert attempt().error == "missing_grant:vision_saved_delete_receipt"
        assert world.asked == [] and world.on_disk(p.a1) and world.receipts() == []
    finally:
        limited.dispose()
        with world.engine.begin() as conn:
            conn.execute(text(f"DROP OWNED BY {role}"))
            conn.execute(text(f"DROP ROLE {role}"))


@needs_pg
def test_it_waits_for_the_reducer_and_says_busy(world) -> None:
    from sqlalchemy import text

    from app.vision_individuals import INDIVIDUALS_LOCK_KEY
    from app.vision_motion_loop import MOTION_LOCK_KEY

    p = two_people(world)
    for key in (INDIVIDUALS_LOCK_KEY, MOTION_LOCK_KEY):
        with world.engine.connect() as other:
            other.execute(text("SELECT pg_advisory_lock(:k)"), {"k": key})
            assert world.delete("crop", "a1").error == "busy"
            # It let go of the first lock when the second was busy: the reducer must not stop for good.
            assert other.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": INDIVIDUALS_LOCK_KEY}).scalar()
            other.execute(text("SELECT pg_advisory_unlock_all()"))
    assert world.on_disk(p.a1)
    assert world.delete("crop", "a1").ok


@needs_pg
def test_story_pictures_of_the_moment_go_too(world) -> None:
    p = two_people(world)
    sid = "f" * 32
    d = world.strips / sid
    d.mkdir()
    for n in ("crop_0.jpg", "crop_1.jpg", "frame.jpg"):
        (d / n).write_bytes(b"x")
    pend = world.strips / PENDING
    (pend / f"{crop_key('a1')}.jpg").write_bytes(b"x")
    (pend / f"{frame_key('cam0', p.t)}.jpg").write_bytes(b"x")
    ev = [{"crop_id": "a1", "t": p.t.isoformat(), "individual_id": "ind-a", "thumb": p.a1[6:]},
          {"crop_id": "zz", "t": (p.t + timedelta(seconds=30)).isoformat(), "individual_id": "x", "thumb": "e" * 64}]
    strip = {"version": 1, "crops": [{"crop_id": "a1", "t": ev[0]["t"], "file": "crop_0.jpg"},
                                     {"crop_id": "zz", "t": ev[1]["t"], "file": "crop_1.jpg"}],
             # Filed under another crop, taken a second after a1: she is in it.
             "frame": {"file": "frame.jpg", "t": (p.t + timedelta(seconds=1)).isoformat(), "crop_id": "zz"}}
    world.x("INSERT INTO vision_motion_story (story_id, stream_id, crop_ids, evidence, evidence_strip) VALUES (:s, 'cam0', "
            "'{a1,zz}', CAST(:e AS jsonb), CAST(:st AS jsonb))", s=sid, e=json.dumps(ev), st=json.dumps(strip))
    out = world.delete("crop", "a1")
    assert out.ok and out.story_pictures_deleted == 4
    assert sorted(f.name for f in d.iterdir()) == ["crop_1.jpg"] and list(pend.iterdir()) == []
    got_ev, got = world.one("SELECT evidence, evidence_strip FROM vision_motion_story")
    assert [e["thumb"] for e in got_ev] == [None, "e" * 64]
    assert got["crops"][0] == {"crop_id": "a1", "t": ev[0]["t"], "missing": "deleted"} and got["frame"] is None
    assert got["crops"][1]["file"] == "crop_1.jpg"


@needs_pg
def test_open_cards_about_someone_deleted_are_withdrawn(world) -> None:
    p = two_people(world)
    q = world.pic("u1")
    world.individual("ind-u", bodies=[BODY_A])
    world.crop("u1", "ind-u", p.t, thumb=q)
    world.sighting("s-u", "ind-u", p.t, p.t, thumb=q, crop="u1")
    world.ask("who", "ind-u", [q], status="open")
    world.ask("pair", "ind-b|ind-u", [p.fb1, q], kind="vision_same_individual", status="open")
    world.ask("other", "ind-b", [p.fb1], status="open")
    out = world.delete("individual", "ind-u")
    assert out.ok and out.individuals_deleted == 1
    assert world.one("SELECT count(*) FROM vision_individual WHERE individual_id='ind-u'") == (0,)
    assert world.one("SELECT count(*) FROM vision_individual_sighting WHERE individual_id='ind-u'") == (0,)
    assert dict(tuple(r) for r in world.x("SELECT ask_id, status FROM orion_ask")) == {
        "who": "expired", "pair": "expired", "other": "open"}
    assert q not in world.dump()


@needs_pg
def test_an_old_crop_with_no_group_is_found_through_the_visit(world) -> None:
    p = two_people(world)
    world.x("UPDATE vision_crop_observation SET individual_id = NULL WHERE crop_id = 'a2'")
    world.x("DELETE FROM vision_person_exemplar")
    out = world.delete("individual", "ind-a")
    assert out.ok and out.crops_deleted == 2 and not world.on_disk(p.a2)


@needs_pg
def test_a_picture_she_confirmed_in_another_group_goes_with_the_person(world) -> None:
    p = two_people(world)
    world.individual("mixed", bodies=[BODY_A, BODY_B])
    m1, m2 = world.pic("m1"), world.pic("m2")
    world.crop("m1", "mixed", p.t, body=BODY_A, thumb=m1)
    world.crop("m2", "mixed", p.t, body=BODY_B, thumb=m2)
    world.exemplar("m1", "marlow", source="confirm_pick_yes")
    world.exemplar("m2", "Marlow", polarity=-1, source="confirm_pick_no")
    out = world.delete("person", "per-a")
    assert out.ok and out.crops_deleted == 3
    assert not world.on_disk(m1) and world.on_disk(m2)
    c, n = world.one("SELECT centroid, centroid_n FROM vision_individual WHERE individual_id='mixed'")
    assert n == 1 and c == pytest.approx(BODY_B, abs=1e-5)


@needs_pg
def test_the_count_shown_before_is_what_goes(world) -> None:
    from orion.person_model.saved_pictures import counts_sql

    two_people(world)
    for scope, target in (("crop", "b1"), ("individual", "ind-a"), ("person", "per-b")):
        shown = world.one(counts_sql(scope, ":id"), id=target)
        out = world.delete(scope, target)
        assert (shown.crops, shown.pictures, shown.face_vectors) == (
            out.crops_deleted, out.pictures_deleted, out.face_vectors_deleted), scope
        if scope == "crop":
            world.x("TRUNCATE vision_crop_observation, vision_individual, vision_individual_sighting, "
                    "vision_person_exemplar, person_link, person CASCADE")
            two_people(world)


# --- found by the code review of this change ---------------------------------------------------------------


@needs_pg
def test_deleting_one_picture_keeps_the_older_ones_reachable(world) -> None:
    """Old crops name no group. With only them left, the individual is not "empty"."""
    p = two_people(world)
    world.x("UPDATE vision_crop_observation SET individual_id = NULL WHERE crop_id = 'a1'")
    world.x("UPDATE vision_individual_sighting SET started_at = started_at - interval '1 hour', "
            "ended_at = ended_at - interval '1 hour' WHERE sighting_id = 's-b'")      # nobody else was there
    assert world.delete("crop", "a2").ok
    assert world.on_disk(p.a1)
    assert world.one("SELECT centroid_n, face_n FROM vision_individual WHERE individual_id='ind-a'") == (1, 1)
    assert world.one("SELECT thumb_ref, evidence_ref FROM vision_individual_sighting WHERE sighting_id='s-a'") == (
        p.a1, "crop:a1")
    out = world.delete("individual", "ind-a")
    assert out.ok and out.crops_deleted == 1 and not world.on_disk(p.a1)


@needs_pg
def test_someone_unnamed_stays_while_an_old_picture_may_be_theirs(world) -> None:
    p = two_people(world)
    world.x("UPDATE vision_individual SET label = NULL WHERE individual_id = 'ind-a'")
    world.x("UPDATE vision_crop_observation SET individual_id = NULL WHERE crop_id = 'a1'")      # Tamsin was there too
    assert world.delete("crop", "a2").ok
    assert world.on_disk(p.a1)
    assert world.one("SELECT centroid_n FROM vision_individual WHERE individual_id='ind-a'") == (1,)
    assert world.one("SELECT count(*) FROM vision_individual_sighting WHERE individual_id='ind-a'") == (1,)


@needs_pg
def test_every_old_crop_of_a_visit_goes_and_an_unclear_one_is_reported(world) -> None:
    from orion.person_model.saved_pictures import counts_sql

    p = two_people(world)
    alone, both = world.pic("alone"), world.pic("both")
    world.crop("alone", None, p.t + timedelta(seconds=30), thumb=alone, face=FACE_A)     # only Marlow was there
    world.crop("both", None, p.t, thumb=both, face=FACE_A)                               # Tamsin was there too
    assert world.one(counts_sql("person", ":id"), id="per-a").unmatched == 1
    out = world.delete("person", "per-a")
    assert out.ok and out.crops_deleted == 3 and out.warnings == ["older_pictures_not_matched:1"]
    assert not world.on_disk(alone) and world.on_disk(both)


@needs_pg
def test_an_old_crop_leaves_the_average_too(world) -> None:
    two_people(world)
    world.x("UPDATE vision_crop_observation SET individual_id = NULL WHERE crop_id = 'a2'")
    assert world.delete("crop", "a2").ok
    c, n = world.one("SELECT centroid, centroid_n FROM vision_individual WHERE individual_id='ind-a'")
    assert n == 1 and c == pytest.approx(BODY_A, abs=1e-5)


@needs_pg
def test_her_answer_about_another_picture_of_the_visit_stays(world) -> None:
    p = two_people(world)
    # The visit's evidence is its last crop, a2; the face it shows is a1's.
    world.x("UPDATE vision_individual_sighting SET face_thumb_ref = :r WHERE sighting_id='s-a'", r=p.fa1)
    world.ask("k", "ind-a", [p.fa1], answer="Marlow")
    world.ask("open", "ind-a", [p.fa1], status="open")
    world.x("INSERT INTO vision_ask_picture_verdict (ask_id, image_ref, picture_index, individual_id, verdict, crop_id, "
            "answered_at) VALUES ('k', :r, 0, 'ind-a', 'same', 'a1', now())", r=p.fa1)
    out = world.delete("crop", "a2")
    assert out.ok and out.pictures_kept_shared == 0 and world.on_disk(p.fa1)
    assert world.one("SELECT crop_id, image_ref FROM vision_ask_picture_verdict") == ("a1", p.fa1)
    assert world.one("SELECT image_refs FROM orion_ask WHERE ask_id='k'") == ([p.fa1],)
    assert world.one("SELECT status FROM orion_ask WHERE ask_id='open'") == ("open",)
    assert world.one("SELECT face_thumb_ref FROM vision_individual_sighting WHERE sighting_id='s-a'") == (p.fa1,)


@needs_pg
def test_frames_go_only_around_the_deleted_crops_never_for_a_whole_visit(world) -> None:
    t = NOW - timedelta(days=40)
    world.individual("u", bodies=[BODY_A, BODY_A])
    for cid, at in (("u1", t), ("u2", t + timedelta(hours=3))):
        world.crop(cid, "u", at, thumb=world.pic(cid))
    world.sighting("s-u", "u", t, t + timedelta(hours=3), crop="u2")
    assert world.delete("individual", "u").ok
    ((_, spans),) = world.asked
    assert len(spans) == 2 and all(b - a <= 2 * vsd.CROP_SPAN for _, a, b in spans)


@needs_pg
def test_the_whole_scene_picture_in_someone_elses_story_goes(world) -> None:
    p = two_people(world)
    for sid, at in (("e" * 32, p.t + timedelta(seconds=1)), ("d" * 32, p.t + timedelta(seconds=40))):
        (world.strips / sid).mkdir()
        for n in ("crop_0.jpg", "frame.jpg"):
            (world.strips / sid / n).write_bytes(b"x")
        strip = {"version": 1, "crops": [{"crop_id": "b1", "t": p.t.isoformat(), "file": "crop_0.jpg"}],
                 "frame": {"file": "frame.jpg", "t": at.isoformat(), "crop_id": "b1"}}
        world.x("INSERT INTO vision_motion_story (story_id, stream_id, started_at, ended_at, crop_ids, evidence, "
                "evidence_strip) VALUES (:s, 'cam0', :a, :b, '{b1}', '[]', CAST(:st AS jsonb))", s=sid, a=p.t,
                b=p.t + timedelta(seconds=45), st=json.dumps(strip))
    assert world.delete("crop", "a1").ok
    left = {f"{f.parent.name[0]}/{f.name}" for f in world.strips.glob("?" * 32 + "/*")}
    assert left == {"e/crop_0.jpg", "d/crop_0.jpg", "d/frame.jpg"}


@needs_pg
def test_a_waiting_story_card_answer_forgets_the_crop(world) -> None:
    two_people(world)
    pics = [{"image_ref": f"crop:{c}", "crop_id": c, "verdict": "same", "index": i} for i, c in enumerate(("a1", "a2"))]
    world.ask("story", "ind-a", [], answer="yes", detail={"story_id": "x", "pictures": pics})
    assert world.delete("crop", "a2").ok
    got = world.one("SELECT answer_detail->'pictures' FROM orion_ask WHERE ask_id='story'")[0]
    assert got[0] == pics[0] and got[1]["crop_id"] is None and got[1]["image_ref"] == vsd.tombstone("crop:a2")


@needs_pg
def test_losing_the_lock_leaves_the_rows_and_says_so(world, monkeypatch) -> None:
    two_people(world)
    real = world.owner

    def owner(refs, spans):
        world.x("SELECT pg_terminate_backend(pid) FROM pg_locks WHERE locktype='advisory' AND pid <> pg_backend_pid()")
        return real(refs, spans)

    monkeypatch.setattr(world, "owner", owner)
    out = world.delete("crop", "a1")
    assert not out.ok and out.error == "rows_not_deleted:lock_lost"
    assert world.one("SELECT count(*) FROM vision_crop_observation WHERE crop_id='a1'") == (1,)
    monkeypatch.setattr(world, "owner", real)
    assert world.delete("crop", "a1").ok


@needs_pg
def test_two_people_with_one_name_do_not_lose_each_others_examples(world) -> None:
    p = two_people(world)
    world.person("per-c", "marlow")
    world.individual("mixed", bodies=[BODY_A])
    m1 = world.pic("m1")
    world.crop("m1", "mixed", p.t, body=BODY_A, thumb=m1)
    world.exemplar("m1", "Marlow", source="confirm_pick_yes")
    assert world.delete("person", "per-a").crops_deleted == 2 and world.on_disk(m1)


@needs_pg
def test_what_a_pruned_visit_said_is_not_lost(world) -> None:
    """Visits go after 90 days, person pictures stay: whose they are must not be forgotten, or kept quiet."""
    from orion.person_model.saved_pictures import counts_sql

    from app import vision_individuals as vi

    p = two_people(world)
    old = NOW - timedelta(days=100)
    o1 = world.pic("o1")
    world.crop("o1", None, old, thumb=o1, face=FACE_A)
    world.sighting("s-old", "ind-a", old, old, crop="o1")
    world.sighting("s-new-format", "ind-b", old + timedelta(hours=1), old + timedelta(hours=1))
    world.individual("u", bodies=[BODY_A])
    world.crop("u-old", None, old + timedelta(hours=2))
    world.sighting("s-u", "u", old + timedelta(hours=2), old + timedelta(hours=2), crop="u-old")
    world.x("UPDATE vision_individual SET first_seen_at = :t, last_seen_at = :t WHERE individual_id = 'u'", t=old)
    with world.engine.begin() as conn:
        vi._prune(conn, NOW, vi.IndividualsConfig(), {})
    assert {r[0] for r in world.x("SELECT sighting_id FROM vision_individual_sighting")} == {"s-a", "s-b", "s-old", "s-u"}
    assert world.one("SELECT count(*) FROM vision_individual WHERE individual_id='u'") == (1,)
    # Already lost: the picture from their time is at least reported.
    world.x("DELETE FROM vision_individual_sighting WHERE sighting_id = 's-old'")
    world.x("UPDATE vision_individual SET first_seen_at = :t WHERE individual_id = 'ind-a'", t=old)
    assert world.one(counts_sql("person", ":id"), id="per-a").unmatched == 1
    out = world.delete("person", "per-a")
    assert out.ok and out.warnings == ["older_pictures_not_matched:1"] and world.on_disk(o1)


@needs_pg
def test_someone_already_pruned_can_still_be_deleted(world) -> None:
    p = two_people(world)
    g = world.pic("g")
    world.crop("g1", "ghost", p.t, thumb=g)
    out = world.delete("individual", "ghost")
    assert out.ok and out.crops_deleted == 1 and not world.on_disk(g)


@needs_pg
def test_deleting_one_of_two_does_not_hand_the_unclear_picture_to_the_other(world) -> None:
    from orion.person_model.saved_pictures import counts_sql

    p = two_people(world)
    world.x("UPDATE vision_individual SET label = NULL WHERE individual_id = 'ind-a'")
    world.crop("both", None, p.t, thumb=world.pic("both"))
    out = world.delete("individual", "ind-a")
    assert out.ok and (out.individuals_deleted, out.individuals_emptied) == (0, 1)
    got = world.one(counts_sql("individual", ":id"), id="ind-b")
    assert (got.crops, got.unmatched) == (1, 1)


@needs_pg
def test_two_groups_of_one_person_at_one_moment_are_one_person(world) -> None:
    p = two_people(world)
    world.individual("ind-a2", label="Marlow", bodies=[BODY_A])
    world.sighting("s-a2", "ind-a2", p.t + timedelta(seconds=20), p.t + timedelta(seconds=50))
    world.x("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by) VALUES "
            "('l2', 'per-a', 'vision_individual', 'ind-a2', 'camera_name')")
    x = world.pic("x")
    world.crop("x", None, p.t + timedelta(seconds=30), thumb=x)
    out = world.delete("person", "per-a")
    assert out.ok and out.crops_deleted == 3 and out.warnings == [] and not world.on_disk(x)


@needs_pg
def test_an_earlier_split_forgets_a_crop_that_moved_on(world) -> None:
    p = two_people(world)
    doc = json.dumps({"source": {"centroid": BODY_A, "face_centroid": FACE_A}, "sightings": [{"thumb_ref": p.a1}]})
    world.x("INSERT INTO vision_individual_split (split_id, source_individual_id, new_individual_id, ask_id, group_key, "
            "status, moved, before) VALUES ('sp', 'root', 'mid', 'k', '', 'split', '[{\"crop_id\": \"a1\"}]', "
            "CAST(:d AS jsonb))", d=doc)
    assert world.delete("crop", "a1").ok
    b = world.one("SELECT before FROM vision_individual_split")[0]
    assert b == {"source": {"centroid": None, "face_centroid": None}, "sightings": [{"thumb_ref": vsd.tombstone(p.a1)}]}


@needs_pg
def test_no_story_folder_is_not_success(world) -> None:
    p = two_people(world)
    strip = {"version": 1, "crops": [{"crop_id": "a1", "t": p.t.isoformat(), "file": "crop_0.jpg"}], "frame": None}
    world.x("INSERT INTO vision_motion_story (story_id, stream_id, crop_ids, evidence, evidence_strip) VALUES (:s, 'cam0', "
            "'{a1}', '[]', CAST(:st AS jsonb))", s="f" * 32, st=json.dumps(strip))
    out = vsd.delete_saved(world.engine, lambda c: vsd.resolve_targets(c, "crop", "a1"), delete_files=world.owner,
                           strip_dir="", now=NOW, asked_by="hub", scope="crop", target="a1")
    assert not out.ok and out.error == "story_pictures_folder_unavailable"


@needs_pg
def test_a_big_group_subtracts_instead_of_reading_every_vector(world, monkeypatch) -> None:
    two_people(world)
    monkeypatch.setattr(vsd, "RECOMPUTE_MAX", 0)
    read = []
    real = vsd._vectors
    monkeypatch.setattr(vsd, "_vectors", lambda conn, col, ids: read.extend(ids) or real(conn, col, ids))
    assert world.delete("crop", "a2").ok
    assert set(read) == {"a2"}
    assert world.one("SELECT centroid_n, face_n FROM vision_individual WHERE individual_id='ind-a'") == (1, 1)


# --- the receipt -------------------------------------------------------------------------------------------


@needs_pg
def test_a_delete_leaves_a_receipt_with_no_picture_on_it(world) -> None:
    p = two_people(world)
    assert world.delete("person", "per-a").ok
    (r,) = world.receipts()
    assert (r.asked_by, r.scope, r.target_id, r.streams) == ("hub", "person", "per-a", ["cam0"])
    assert (r.first_day, r.last_day) == (p.t.date(), p.t.date())      # days, never a time of day
    assert (r.crops, r.pictures, r.face_vectors, r.status, r.error, r.closed) == (2, 4, 2, "done", None, True)
    raw = str(world.one("SELECT to_jsonb(t)::text FROM vision_saved_delete_receipt t")[0])
    assert "thumb:" not in raw and "Marlow" not in raw and "a1" not in raw.replace(world.one(
        "SELECT receipt_id FROM vision_saved_delete_receipt")[0], "")


@needs_pg
def test_the_receipt_is_there_before_any_file_goes_and_says_when_it_was_not_done(world, monkeypatch) -> None:
    two_people(world)
    seen = []
    real = world.owner
    monkeypatch.setattr(world, "owner", lambda *a: seen.append([r.status for r in world.receipts()]) or real(*a))
    world.fail = "refused"
    assert not world.delete("crop", "a1").ok
    assert seen == [["started"]]
    (r,) = world.receipts()
    assert (r.status, r.error, r.crops, r.closed) == ("not_done", "picture_files_not_deleted:refused", 0, True)

    # The rows fail after the files: the receipt's own 'done' goes back with them.
    world.fail = None
    with monkeypatch.context() as m:
        m.setattr(vsd, "_scrub_asks", lambda *a: 1 / 0)
        assert not world.delete("crop", "a1").ok
    assert [r.status for r in world.receipts()] == ["not_done", "not_done"]
    assert world.receipts()[1].error == "rows_not_deleted:ZeroDivisionError"

    # Something nobody expected still closes it, and still reaches the caller.
    monkeypatch.setattr(world, "owner", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        world.delete("crop", "a1")
    assert world.receipts()[2].error == "failed:ZeroDivisionError"
    monkeypatch.setattr(world, "owner", real)
    assert world.delete("crop", "a1").ok
    assert world.receipts()[3].status == "done"


@needs_pg
def test_a_writer_that_dies_part_way_leaves_the_receipt_open_and_the_rows_there(world, monkeypatch) -> None:
    two_people(world)

    class Killed(BaseException):
        """Not an Exception: nothing in the code gets to tidy up, as when the process is killed."""

    def owner(*a):
        raise Killed

    monkeypatch.setattr(world, "owner", owner)
    with pytest.raises(Killed):
        world.delete("crop", "a1")
    assert [(r.status, r.closed) for r in world.receipts()] == [("started", False)]
    assert world.one("SELECT count(*) FROM vision_crop_observation WHERE crop_id='a1'") == (1,)


@needs_pg
def test_no_receipt_no_delete(world, monkeypatch) -> None:
    p = two_people(world)
    world.x("ALTER TABLE vision_saved_delete_receipt RENAME TO vision_saved_delete_receipt_gone")
    try:
        assert world.delete("crop", "a1").error == "missing_table:vision_saved_delete_receipt"
    finally:
        world.x("ALTER TABLE vision_saved_delete_receipt_gone RENAME TO vision_saved_delete_receipt")
    # The table is there but the row is refused (here: a caller the table does not know).
    out = vsd.delete_saved(world.engine, lambda c: vsd.resolve_targets(c, "crop", "a1"), delete_files=world.owner,
                           strip_dir=str(world.strips), now=NOW, asked_by="nobody", scope="crop", target="a1")
    assert not out.ok and out.error.startswith("receipt_not_written:")
    assert world.asked == [] and world.on_disk(p.a1) and world.receipts() == []


# --- expiry ------------------------------------------------------------------------------------------------


@needs_pg
def test_only_unnamed_people_on_a_listed_camera_expire(world) -> None:
    old, young = NOW - timedelta(days=31), NOW - timedelta(days=29)
    pics = {}

    def add(cid, iid, at, stream, label="person"):
        pics[cid] = world.pic(cid)
        world.crop(cid, iid, at, stream=stream, thumb=pics[cid], label=label)

    world.individual("stranger", stream="carbon", bodies=[BODY_A])
    add("stranger-old", "stranger", old, "carbon")
    world.sighting("s1", "stranger", old, old, stream="carbon", thumb=pics["stranger-old"], crop="stranger-old")
    world.individual("regular", stream="carbon", bodies=[BODY_A, BODY_B])
    add("regular-old", "regular", old, "carbon")
    add("regular-young", "regular", young, "carbon")
    add("loose-old", None, old, "carbon")
    add("not-marlow", None, old, "carbon")
    world.exemplar("not-marlow", "Marlow", polarity=-1, source="confirm_pick_no")
    add("maybe-named", None, old - timedelta(days=1), "carbon")
    world.individual("named", stream="carbon", label="Marlow", bodies=[BODY_A])
    add("named-old", "named", old, "carbon")
    world.sighting("s-n", "named", old - timedelta(days=1), old - timedelta(days=1), stream="carbon", crop="named-old")
    world.individual("example", stream="carbon", bodies=[BODY_A, BODY_A])
    add("example-old", "example", old, "carbon")
    world.exemplar("example-old", "Marlow", source="confirm_pick_yes")
    add("sitting-yes", None, old, "carbon")
    world.exemplar("sitting-yes", "Marlow", source="visit_right")      # her yes to a whole visit: still 30 days
    add("was-example", "example", old, "carbon")
    world.exemplar("was-example", "Marlow", revoked=NOW)
    world.individual("walker", stream="walkway", bodies=[BODY_A])
    add("walker-old", "walker", old, "walkway")
    add("dog-old", None, old, "carbon", label="dog")
    # No label, but linked to a person: known. Once the link is taken back, not known.
    world.individual("linked", stream="carbon", bodies=[BODY_A])
    add("linked-old", "linked", old, "carbon")
    world.individual("unlinked", stream="carbon", bodies=[BODY_A])
    add("unlinked-old", "unlinked", old, "carbon")
    world.person("per-x", "Tamsin", "linked", "unlinked")
    world.x("UPDATE person_link SET revoked_at = :t WHERE source_ref = 'unlinked'", t=NOW)
    # A picture in no group, taken during the linked person's visit, may be theirs.
    then = old - timedelta(days=2)
    world.sighting("s-l", "linked", then, then, stream="carbon", crop="linked-old")
    add("maybe-linked", None, then, "carbon")

    d = vsl.SavedPicturesDeleter(engine=world.engine, bus=None, rpc_bus=None, service=None,
                                 strip_dir=str(world.strips), files_timeout_sec=1)
    d.delete_files = world.owner
    assert asyncio.run(d.expire({}, now=NOW)) == [] and world.asked == []
    (out,) = asyncio.run(d.expire({"carbon": 30.0}, now=NOW))
    assert out.ok
    left = {r[0] for r in world.x("SELECT crop_id FROM vision_crop_observation")}
    assert left == {"regular-young", "named-old", "example-old", "walker-old", "dog-old", "maybe-named", "linked-old", "maybe-linked"}
    assert {c for c in pics if world.on_disk(pics[c])} == left
    assert {r[0] for r in world.x("SELECT individual_id FROM vision_individual")} == {
        "regular", "named", "example", "walker", "linked"}
    (r,) = world.receipts()
    assert (r.asked_by, r.scope, r.target_id, r.status, r.crops) == ("expiry", "camera", "carbon", "done", out.crops_deleted)
    assert world.one("SELECT centroid_n FROM vision_individual WHERE individual_id='regular'") == (1,)
    assert asyncio.run(d.expire({"carbon": 30.0}, now=NOW)) == []


@needs_pg
def test_a_day_of_pictures_falls_due_together_and_never_early(world) -> None:
    """The receipt's own time must not say when somebody stood there 30 days ago."""
    day = datetime(2026, 11, 23, tzinfo=timezone.utc)
    for cid, at in (("morning", day + timedelta(hours=1)), ("evening", day + timedelta(hours=23))):
        world.crop(cid, None, at, stream="carbon", thumb=world.pic(cid))

    def due(now):
        with world.engine.connect() as conn:
            return set(vsd.unnamed_expired(conn, "carbon", 30.0, now, 200))

    assert due(day + timedelta(days=30, hours=23, minutes=59)) == set()
    assert due(day + timedelta(days=31)) == {"morning", "evening"}


@needs_pg
def test_an_outage_is_one_receipt_an_hour(world) -> None:
    world.crop("loose", None, NOW - timedelta(days=40), stream="carbon", thumb=world.pic("loose"))
    d = vsl.SavedPicturesDeleter(engine=world.engine, bus=None, rpc_bus=None, service=None,
                                 strip_dir=str(world.strips), files_timeout_sec=1)
    d.delete_files = world.owner
    world.fail = "no_confirmation:TimeoutError"
    for minutes in (0, 5, 55):
        asyncio.run(d.expire({"carbon": 30.0}, now=NOW + timedelta(minutes=minutes)))
    assert [r.status for r in world.receipts()] == ["not_done"]
    world.fail = None
    (out,) = asyncio.run(d.expire({"carbon": 30.0}, now=NOW + timedelta(minutes=60)))
    assert out.ok and [r.status for r in world.receipts()] == ["not_done", "done"]


@needs_pg
def test_a_backlog_goes_oldest_first_one_batch_a_pass_and_busy_only_skips_that_pass(world, monkeypatch) -> None:
    from sqlalchemy import text

    from app.vision_individuals import INDIVIDUALS_LOCK_KEY

    monkeypatch.setattr(vsl, "EXPIRY_BATCH", 2)
    monkeypatch.setattr(vsl, "EXPIRY_LOCK_WAIT_SEC", 0.0)
    for n in range(5):
        world.crop(f"c{n}", None, NOW - timedelta(days=40 - n), stream="carbon", thumb=world.pic(f"c{n}"))
    d = vsl.SavedPicturesDeleter(engine=world.engine, bus=None, rpc_bus=None, service=None,
                                 strip_dir=str(world.strips), files_timeout_sec=1)
    d.delete_files = world.owner

    def tick(minutes: int):
        out = asyncio.run(d.expire({"carbon": 30.0}, now=NOW + timedelta(minutes=minutes)))
        return out, {r[0] for r in world.x("SELECT crop_id FROM vision_crop_observation")}

    assert tick(0)[1] == {"c2", "c3", "c4"}
    with world.engine.connect() as reader:
        reader.execute(text("SELECT pg_advisory_lock(:k)"), {"k": INDIVIDUALS_LOCK_KEY})
        (out,), left = tick(5)
        reader.execute(text("SELECT pg_advisory_unlock_all()"))
    assert out.error == "busy" and left == {"c2", "c3", "c4"} and len(world.receipts()) == 1
    assert tick(10)[1] == {"c4"}        # five minutes later, not an hour
    assert tick(15)[1] == set()
    assert tick(20)[0] == []


# --- over the bus -------------------------------------------------------------------------------------------


@needs_pg
def test_request_to_reply_with_the_real_contracts(world) -> None:
    """The listener's own code: decode, ask the file owner, delete, reply. A fake bus carries real envelopes."""
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.core.bus.codec import OrionCodec
    from orion.schemas import vision as v

    p = two_people(world)
    svc = ServiceRef(name="orion-sql-writer", version="t")
    sent = []

    class Bus:
        codec = OrionCodec()
        heard = True

        async def publish(self, channel, env):
            sent.append((channel, env))

        async def rpc_request(self, channel, env, *, reply_channel, timeout_sec, require_listener):
            assert channel == v.PICTURE_FILES_DELETE_CHANNEL and require_listener and env.reply_to == reply_channel
            if not self.heard:
                raise ConnectionError("no listener")
            req = v.VisionPictureFilesDeleteV1.model_validate(env.payload)
            world.owner(req.refs, req.face_frames)
            res = v.VisionPictureFilesDeleteResultV1(ok=True, deleted=len(req.refs), face_frames_deleted=len(req.face_frames))
            return {"data": self.codec.encode(BaseEnvelope(kind=v.PICTURE_FILES_DELETE_RESULT_KIND, source=svc,
                                                           payload=res.model_dump(mode="json")))}

    bus = Bus()
    d = vsl.SavedPicturesDeleter(engine=world.engine, bus=bus, rpc_bus=bus, service=svc, strip_dir=str(world.strips),
                                 files_timeout_sec=2)

    def ask(scope, target):
        env = BaseEnvelope(kind=v.SAVED_PICTURES_DELETE_KIND, source=svc, correlation_id=uuid.uuid4(),
                           reply_to=v.SAVED_PICTURES_DELETE_REPLY_PREFIX + "1", payload={"scope": scope, "target_id": target})
        asyncio.run(d.on_request({"data": bus.codec.encode(env)}))
        channel, reply = sent.pop()
        assert channel == v.SAVED_PICTURES_DELETE_REPLY_PREFIX + "1" and not sent
        payload = reply.payload if isinstance(reply.payload, dict) else reply.payload.model_dump()
        return v.VisionSavedPicturesDeleteResultV1.model_validate(payload)

    bus.heard = False
    out = ask("person", "per-a")
    assert not out.ok and "no_confirmation" in out.error and world.on_disk(p.a1)
    bus.heard = True
    out = ask("person", "per-a")
    assert out.ok and out.crops_deleted == 2 and out.face_frames_deleted == 2 and not world.on_disk(p.a1)
    assert ask("everything", "per-a").error.startswith("failed:")
    assert [(r.asked_by, r.scope, r.target_id, r.status) for r in world.receipts()] == [
        ("hub", "person", "per-a", "not_done"), ("hub", "person", "per-a", "done")]


@needs_pg
def test_people_with_no_name_neither_block_a_persons_pictures_nor_get_anybodys(world):
    """Somebody Orion opened has an empty display_name. Several of them are not "two people with one name"."""
    from sqlalchemy import text

    from orion.person_model.pictures import confirmed_pictures_sql
    from orion.person_model.saved_pictures import counts_sql

    two_people(world)
    world.exemplar("b1", "Marlow", source="confirm_pick_yes")

    def crops(pid):
        with world.engine.connect() as c:
            return c.execute(text(counts_sql("person", ":id")), {"id": pid}).mappings().one()["crops"]

    before = crops("per-a"), crops("per-b")
    assert before[0] == 3
    world.x("INSERT INTO person (person_id, display_name, status) VALUES ('met-1', '', 'met'), ('met-2', '', 'met')")
    assert (crops("per-a"), crops("per-b")) == before and crops("met-1") == crops("met-2") == 0
    world.x("DELETE FROM person WHERE person_id = 'met-2'")
    world.exemplar("a1", "", source="confirm_pick_yes")     # an example with an empty label is nobody's
    assert crops("met-1") == 0 and not world.x(confirmed_pictures_sql(":ids"), ids=["met-1"])
