"""Office sessions against a REAL Postgres: the session row, the timeline, the "Who is this?" ask.

Runs only when ``ORION_TEST_PG_URI`` points at a throwaway database -- it TRUNCATEs the walkway
tables -- with the walkway migrations plus vision_presence_transition_v1, vision_scene_inventory and
vision_office_session_v1 applied, e.g.:

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55499:5432 postgres:16-alpine
    for f in walkway_camera_v1 walkway_privacy_v2 vision_confirm_asks_v1 vision_ask_names_v1 vision_split_v1 \\
             vision_osnet_shadow_v1 vision_person_album_v1 vision_person_basis_v1 vision_scene_inventory \\
             vision_presence_transition_v1 vision_office_session_v1; do
      docker exec -i pg psql -U postgres < services/orion-sql-db/manual_migration_$f.sql; done
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55499/postgres pytest tests/test_vision_office_sessions_pg.py

vision_events is created by sql-writer's ORM at boot; the fixture creates it the same way.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
for p in (str(REPO), str(SERVICE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import vision_individuals as vi  # noqa: E402
from app import vision_office_sessions as vos  # noqa: E402

PG = os.getenv("ORION_TEST_PG_URI", "")
needs_pg = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")

T0 = datetime(2026, 11, 5, 1, 24, 7, tzinfo=timezone.utc)
PRIOR = {"cam0": {"Juniper": 0.97, "Sibling": 0.01}}
CFG = vos.OfficeSessionsConfig(streams=("cam0",), settle_sec=660.0, ask_daily_cap=4)
ICFG = vi.IndividualsConfig()


def at(sec: float) -> datetime:
    return T0 + timedelta(seconds=sec)


@pytest.fixture()
def pg():
    from sqlalchemy import create_engine, text

    from app.models.vision_event import VisionEventSQL

    engine = create_engine(PG)
    VisionEventSQL.__table__.create(engine, checkfirst=True)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE vision_events ADD COLUMN IF NOT EXISTS stream_id text"))
        conn.execute(text("TRUNCATE orion_ask, vision_individual_sighting, vision_individual, vision_crop_observation, "
                          "vision_person_exemplar, vision_person_attribution, vision_presence_transition, "
                          "vision_scene_inventory, vision_events, vision_office_session CASCADE"))
    yield engine
    engine.dispose()


def presence(conn, rows) -> None:
    from sqlalchemy import text

    for n, (to, frm, sec) in enumerate(rows):
        conn.execute(text("INSERT INTO vision_presence_transition (transition_id, presence_id, from_state, to_state, "
                          "occurred_at) VALUES (:i, 'cam0', :f, :t, :o)"),
                     {"i": f"tr{int(sec)}-{n}", "f": frm, "t": to, "o": at(sec)})


def record(conn, iid: str, secs, *, guess="Juniper", basis="prior", score=0.7, label=None, thumb=True) -> None:
    from sqlalchemy import text

    conn.execute(text(
        "INSERT INTO vision_individual (individual_id, stream_id, kind, centroid, first_seen_at, last_seen_at, "
        "sighting_count, distinct_days, label) VALUES (:i, 'cam0', 'person', '{1,0}', :a, :b, :n, 1, :l)"),
        {"i": iid, "a": at(secs[0][0]), "b": at(secs[-1][1]), "n": len(secs), "l": label})
    for j, (a, b) in enumerate(secs):
        conn.execute(text(
            "INSERT INTO vision_individual_sighting (sighting_id, individual_id, stream_id, started_at, ended_at, "
            "thumb_ref) VALUES (:s, :i, 'cam0', :a, :b, :t)"),
            {"s": f"{iid}-s{j}", "i": iid, "a": at(a), "b": at(b), "t": f"thumb:{iid}{j}" if thumb else None})
    if guess:
        conn.execute(text(
            "INSERT INTO vision_person_attribution (individual_id, person_label, channel, score, band, model_version, "
            "decided_at, basis) VALUES (:i, :p, 'body', :s, 'unsure', 'm', :t, :b)"),
            {"i": iid, "p": guess, "s": score, "t": at(secs[-1][1] + 5), "b": basis})


def caption(conn, eid: str, sec: float, text_: str, *, kind: str = "camera_caption") -> None:
    from sqlalchemy import text

    conn.execute(text(
        "INSERT INTO vision_events (event_id, event_type, narrative, entities, evidence_refs, created_at, stream_id) "
        "VALUES (:e, :k, :n, '[]', CAST(:r AS jsonb), :c, 'cam0')"),
        {"e": eid, "k": kind, "n": text_, "r": json.dumps([f"frame_ts:{at(sec).isoformat()}"]), "c": at(sec + 8)})


def counts(conn, sec: float, people: int) -> None:
    from sqlalchemy import text

    conn.execute(text(
        "INSERT INTO vision_scene_inventory (window_id, stream_id, observed_at, window_start_ts, window_end_ts, counts) "
        "VALUES (:w, 'cam0', :o, :a, :b, CAST(:c AS jsonb))"),
        {"w": f"w{sec}", "o": at(sec), "a": at(sec - 5).timestamp(), "b": at(sec).timestamp(),
         "c": json.dumps({"person": people, "desk": 2})})


def run(pg, now, **kw):
    with pg.begin() as conn:
        return vos.run_office_sessions(conn, now, kw.pop("cfg", CFG), ICFG, PRIOR)


def sessions(pg):
    from sqlalchemy import text

    with pg.connect() as conn:
        return [dict(r._mapping) for r in conn.execute(text("SELECT * FROM vision_office_session ORDER BY started_at"))]


def asks(pg):
    from sqlalchemy import text

    with pg.connect() as conn:
        return [dict(r._mapping) for r in conn.execute(text("SELECT * FROM orion_ask ORDER BY created_at"))]


def juniper_visit(conn, *, peak: int = 1) -> None:
    presence(conn, [("absent", None, -600), ("present", "absent", 0), ("recent", "present", 441),
                    ("absent", "recent", 551)])
    record(conn, "r1", [(-20, 5), (170, 200)], score=0.71)
    record(conn, "r2", [(20, 90)], score=0.68)
    record(conn, "r3", [(240, 300)], score=0.55)
    caption(conn, "c1", -19, "The person in the image is standing in a room, looking at a box on the floor.")
    caption(conn, "c2", 23, "The person in the image is sitting at a desk, opening a box.")
    caption(conn, "c3", 60, "The person in the image is sitting at a desk, opening a box.")
    caption(conn, "c4", 167, "The person in the image is reaching into a cabinet.")
    caption(conn, "v1", 100, "A table, two doors and a person are detected.", kind="visual_observation")
    for sec in range(0, 440, 30):
        counts(conn, sec, 1)
    if peak > 1:
        counts(conn, 260, peak)
        counts(conn, 275, peak)   # two windows: one crowded frame alone is not a second person


@needs_pg
def test_one_visit_is_one_final_session_with_who_and_timeline(pg) -> None:
    with pg.begin() as conn:
        juniper_visit(conn)
    s, opened = run(pg, at(441 + 661))
    assert s["office_sessions_written"] == 1 and s["office_sessions_closed"] == 1 and opened == []
    (row,) = sessions(pg)
    assert row["status"] == "closed" and row["ended_at"] == at(441) and row["end_reason"] == "left"
    assert row["who_text"] == "Juniper (probably)" and row["unknown_people"] == 0
    assert [e["text"] for e in row["timeline"]] == [
        "standing in a room, looking at a box on the floor", "sitting at a desk, opening a box",
        "reaching into a cabinet"]
    assert row["timeline"][1]["repeats"] == 2
    assert row["label"] == ("Juniper (probably) in the office: standing in a room, looking at a box on the floor; "
                            "sitting at a desk, opening a box; reaching into a cabinet")
    assert sorted(row["individual_ids"]) == ["r1", "r2", "r3"] and row["image_refs"]
    assert asks(pg) == []
    # A final row is never rewritten.
    from sqlalchemy import text

    with pg.begin() as conn:
        conn.execute(text("UPDATE vision_person_attribution SET person_label = 'Neighbor', basis = 'evidence'"))
    run(pg, at(441 + 2000))
    assert sessions(pg)[0]["who_text"] == "Juniper (probably)"


@needs_pg
def test_open_then_settling_then_final(pg) -> None:
    with pg.begin() as conn:
        juniper_visit(conn)
    run(pg, at(200))     # mid-visit: only the rows before 'recent' exist in reality, all here is fine
    (row,) = sessions(pg)
    run(pg, at(441 + 100))   # ended, not settled yet
    assert sessions(pg)[0]["status"] == "open" and sessions(pg)[0]["closed_at"] is None
    run(pg, at(441 + 700))
    assert sessions(pg)[0]["status"] == "closed" and sessions(pg)[0]["closed_at"] == at(441 + 700)


@needs_pg
def test_two_people_in_view_open_one_who_is_this_card_right_away(pg) -> None:
    with pg.begin() as conn:
        juniper_visit(conn, peak=2)
    s, opened = run(pg, at(300))   # still in the office: the card opens now, not after the visit
    assert s["office_asks_opened"] == 1
    (ask,) = asks(pg)
    # The record seen while two people were in view (r3 at 240-300 s), least like Juniper.
    assert ask["source_kind"] == "vision_individual" and ask["source_ref"] == "r3" and ask["status"] == "open"
    assert vos.OFFICE_RULE_REF in ask["evidence_refs"]
    assert ask["question"].startswith("I think someone I don't recognize is in the office since 18:24.")
    assert "Also there: Juniper (probably)." in ask["question"]
    assert ask["image_refs"] == ["thumb:r30"]
    (row,) = sessions(pg)
    assert row["ask_id"] == ask["ask_id"] and row["unknown_people"] == 1
    assert row["who_text"] == "Juniper (probably) and someone I don't know"
    # One card per session: later passes and the final pass open nothing more.
    run(pg, at(441 + 700))
    assert len(asks(pg)) == 1 and sessions(pg)[0]["status"] == "closed"
    # The street rule's daily cap does not count it.
    from sqlalchemy import text

    with pg.connect() as conn:
        n = conn.execute(text(vi.ASKED_TODAY_SQL), {"d": at(-3600), "face": json.dumps([vi.FACE_RULE_REF])}).scalar()
    assert n == 0


@needs_pg
def test_daily_cap_cooldown_and_no_picture_no_ask(pg) -> None:
    with pg.begin() as conn:
        juniper_visit(conn, peak=2)
    run(pg, at(300), cfg=vos.OfficeSessionsConfig(streams=("cam0",), ask_daily_cap=0))
    assert asks(pg) == []   # cap 0 = none
    from sqlalchemy import text

    with pg.begin() as conn:
        conn.execute(text("UPDATE vision_individual_sighting SET thumb_ref = NULL"))
    run(pg, at(310))
    assert asks(pg) == []   # no picture, no ask; it stays a candidate
    with pg.begin() as conn:
        conn.execute(text("UPDATE vision_individual_sighting SET thumb_ref = 'thumb:' || sighting_id"))
        # Juniper already answered a card about r3: never asked again; the next candidate is.
        conn.execute(text("INSERT INTO orion_ask (ask_id, asked_of, question, evidence_refs, status, created_at, "
                          "source_kind, source_ref) VALUES ('old', 'juniper', 'q', '[]', 'answered', :t, "
                          "'vision_individual', 'r3')"), {"t": at(-86400 * 2)})
    run(pg, at(320))
    new = [a for a in asks(pg) if a["ask_id"] != "old"]
    assert [a["source_ref"] for a in new] == ["r2"]   # r1/r2 were not in the crowded window; r2 scores lower


@needs_pg
def test_missing_table_raises_migration_missing(pg) -> None:
    from sqlalchemy import text

    with pg.begin() as conn:
        conn.execute(text("ALTER TABLE vision_office_session RENAME TO vision_office_session_away"))
    try:
        with pytest.raises(vos.MigrationMissing):
            run(pg, at(0))
    finally:
        with pg.begin() as conn:
            conn.execute(text("ALTER TABLE vision_office_session_away RENAME TO vision_office_session"))


@needs_pg
def test_stale_individual_stationary_flag_does_not_drop_a_visit(pg) -> None:
    """#3614 review: on a room camera an individual's flag is its state as of
    its newest crop. Juniper sat still past the hold (flag True), then left;
    until she is seen again the flag is stale. Her moving sighting must still
    count; only a sighting flagged stationary itself is a prop."""
    from sqlalchemy import text

    with pg.begin() as conn:
        record(conn, "jun", [(0, 600)])
        record(conn, "pile", [(0, 600)], guess=None)
        conn.execute(text("UPDATE vision_individual SET stationary = true"))
        conn.execute(text("UPDATE vision_individual_sighting SET stationary = true WHERE individual_id = 'pile'"))
        records, props, sightings = vos._records(conn, "cam0", at(0), at(600))
    assert [r.individual_id for r in records] == ["jun"]
    assert props == 1 and "jun" in sightings and "pile" not in sightings


@needs_pg
def test_someone_else_at_the_laptop_is_recorded_but_opens_no_card(pg) -> None:
    """The laptop (carbon): the visit says someone unknown was there, and no opener makes a card."""
    from dataclasses import replace
    from zoneinfo import ZoneInfo

    from sqlalchemy import text

    with pg.begin() as conn:
        juniper_visit(conn, peak=2)
        for table, col in (("vision_presence_transition", "presence_id"), ("vision_individual", "stream_id"),
                           ("vision_individual_sighting", "stream_id"), ("vision_events", "stream_id"),
                           ("vision_scene_inventory", "stream_id")):
            conn.execute(text(f"UPDATE {table} SET {col} = 'carbon'"))
        conn.execute(text("UPDATE vision_individual SET sighting_count = 40, distinct_days = 9, face_n = 30, "
                          "face_centroid = '{1,0}'"))
    with pg.begin() as conn:
        s, opened = vos.run_office_sessions(conn, at(441 + 661), replace(CFG, streams=("carbon",)), ICFG,
                                            {"carbon": {"Juniper": 0.9}})
    (row,) = sessions(pg)
    assert row["unknown_people"] == 1 and row["who_text"] == "Juniper (probably) and someone I don't know"
    assert row["label"].startswith("Juniper (probably) and someone I don't know in front of the laptop: ")
    assert opened == [] and s["office_asks_opened"] == 0
    icfg = replace(ICFG, ask_min_sightings=1, ask_min_days=1)
    with pg.begin() as conn:
        assert vi._open_asks(conn, at(1200), ZoneInfo("America/Denver"), icfg) == []
    assert asks(pg) == []
    # The same rows on the office camera do open cards, so the silence above is the laptop's rule.
    with pg.begin() as conn:
        conn.execute(text("UPDATE vision_individual SET stream_id = 'cam0'"))
        assert vi._open_asks(conn, at(1200), ZoneInfo("America/Denver"), icfg)


@needs_pg
@pytest.mark.parametrize("opener", ["_open_face_asks", "_open_sighting_asks", "_open_person_confirm_asks"])
def test_each_openers_own_sql_leaves_out_people_at_the_laptop(pg, monkeypatch, opener) -> None:
    """Each opener's candidate SQL drops the laptop's people by itself: the refusal in open_camera_ask is
    replaced here, so it cannot hide a missing filter. The office run proves the rows do qualify."""
    from dataclasses import replace
    from zoneinfo import ZoneInfo

    from sqlalchemy import text

    from app import ask_bind

    reached: list[str] = []
    monkeypatch.setattr(ask_bind, "open_camera_ask", lambda conn, ask, **kw: reached.append(ask.source_ref))
    with pg.begin() as conn:
        juniper_visit(conn)
        conn.execute(text("UPDATE vision_individual SET sighting_count = 40, distinct_days = 9, face_n = 30, "
                          "face_centroid = '{1,0}'"))
        conn.execute(text("UPDATE vision_person_attribution SET band = 'unsure'"))
        conn.execute(text("UPDATE vision_individual_sighting SET face_thumb_ref = "
                          "'thumb:' || md5(sighting_id) || md5(sighting_id || 'f')"))
    icfg = replace(ICFG, ask_min_sightings=1, ask_min_days=1)
    for stream, qualifies in (("carbon", False), ("cam0", True)):
        reached.clear()
        with pg.begin() as conn:
            conn.execute(text("UPDATE vision_individual SET stream_id = :s"), {"s": stream})
            getattr(vi, opener)(conn, at(1200), ZoneInfo("America/Denver"), icfg)
        assert bool(reached) is qualifies, (stream, reached)
    if opener == "_open_face_asks":   # its two queries: "same person?" pairs and "who is this?"
        assert {"|" in ref for ref in reached} == {True, False}, reached


# --------------------------------------------------------------------------- the visit's faces (visit_faces.py)


def face(axis: int, tilt: float = 0.0) -> str:
    v = [0.0] * 8
    v[axis], v[7] = 1.0, tilt
    return "{" + ",".join(map(str, v)) + "}"


def crop(conn, cid: str, sec: float, vec, *, stream: str = "cam0", iid=None, label: str = "person") -> None:
    from sqlalchemy import text

    conn.execute(text(
        "INSERT INTO vision_crop_observation (crop_id, observation_id, stream_id, camera_id, artifact_id, observed_at, "
        "label, score, box_xyxy, embedding_ref, embedding, face_embedding, individual_id) VALUES (:c, :c, :s, :s, :c, :o, "
        ":l, 0.9, '{0,0,1,1}', :c, '{1,0}', CAST(:f AS real[]), :i)"),
        {"c": cid, "s": stream, "o": at(sec), "l": label, "f": vec, "i": iid})


def label_face(conn, cid: str, person: str, polarity: int = 1, vec=None) -> None:
    from sqlalchemy import text

    if vec is not None:
        crop(conn, cid, -40 * 86400, vec, stream="doorbell", iid=f"g-{cid}")
    conn.execute(text("INSERT INTO vision_person_exemplar (exemplar_id, person_label, crop_id, polarity, source, added_at) "
                      "VALUES (:e, :p, :c, :pol, 'confirm_yes', :t)"),
                 {"e": f"{person}-{cid}-{polarity}", "p": person, "c": cid, "pol": polarity, "t": at(-86400)})


def two_albums(conn) -> None:
    for i in range(6):
        label_face(conn, f"j{i}", "Juniper", vec=face(0))
        label_face(conn, f"s{i}", "Sibling", vec=face(1))


@needs_pg
def test_the_visits_faces_name_her_and_a_label_taken_back_counts_at_once(pg) -> None:
    from sqlalchemy import text

    with pg.begin() as conn:
        juniper_visit(conn)
        two_albums(conn)
        for i in range(10):
            crop(conn, f"v{i}", 20 + i * 5, face(0))
        crop(conn, "before", -4000, face(1))          # somebody else, before the visit: not its face
        crop(conn, "laptop", 30, face(1), stream="carbon")
        crop(conn, "mug", 31, face(1), label="cup")
    run(pg, at(200))
    row = sessions(pg)[0]
    assert row["who_text"] == "Juniper (from the face)" and row["unknown_people"] == 0
    assert row["label"].startswith("Juniper (from the face) in the office: ")
    assert row["who"]["face"]["verdict"] == "fits" and row["who"]["face"]["faces"] == 10
    with pg.begin() as conn:
        conn.execute(text("UPDATE vision_person_exemplar SET revoked_at = now() WHERE person_label = 'Juniper'"))
    run(pg, at(260))
    assert sessions(pg)[0]["who_text"] == "Juniper (probably)"
    with pg.begin() as conn:
        conn.execute(text("UPDATE vision_person_exemplar SET revoked_at = NULL"))
        for i in range(6):
            label_face(conn, f"j{i}", "juniper", polarity=-1)   # refused, in another casing: a refusal wins
    run(pg, at(320))
    assert sessions(pg)[0]["who_text"] == "Juniper (probably)"


@needs_pg
def test_someone_elses_face_at_the_laptop_stops_the_guess_and_opens_no_card(pg) -> None:
    from dataclasses import replace

    from sqlalchemy import text

    with pg.begin() as conn:
        juniper_visit(conn)
        two_albums(conn)
        for i in range(10):
            crop(conn, f"v{i}", 20 + i * 5, face(1))
        for table, col in (("vision_presence_transition", "presence_id"), ("vision_individual", "stream_id"),
                           ("vision_individual_sighting", "stream_id"), ("vision_events", "stream_id"),
                           ("vision_scene_inventory", "stream_id")):
            conn.execute(text(f"UPDATE {table} SET {col} = 'carbon'"))
        conn.execute(text("UPDATE vision_crop_observation SET stream_id = 'carbon' WHERE crop_id LIKE 'v%'"))
    with pg.begin() as conn:
        _, opened = vos.run_office_sessions(conn, at(200), replace(CFG, streams=("carbon",)), ICFG,
                                            {"carbon": {"Juniper": 0.9}})
    row = sessions(pg)[0]
    assert row["who_text"] == "someone I don't know" and "Sibling" not in json.dumps(row["who"])
    assert row["who"]["unknown_reason"] == "face" or "face" in row["who"]["unknown_reason"]
    assert opened == [] and asks(pg) == []


@needs_pg
def test_a_long_visit_reads_a_bounded_spread_of_its_faces(pg) -> None:
    from app import visit_faces as vf

    with pg.begin() as conn:
        for i in range(500):
            crop(conn, f"v{i}", i * 10, face(0))
        faces, last = vf.visit_faces(conn, "cam0", at(-60), at(6000))
        recent, _ = vf.visit_faces(conn, "cam0", at(4990 - 600), at(4990))
    assert len(faces) <= vf.MAX_FACES and last == at(4990)
    nums = sorted(int(c.crop_id[1:]) for c in faces)
    assert nums[0] < 20 and nums[-1] == 499
    assert min(int(c.crop_id[1:]) for c in recent) == 499 - 60 and len(recent) <= vf.MAX_FACES


@needs_pg
def test_a_failed_face_read_keeps_the_guess_and_the_visit(pg, monkeypatch) -> None:
    from app import visit_faces as vf

    monkeypatch.setattr(vf, "VISIT_FACES_SQL", "SELECT nope FROM nowhere")
    with pg.begin() as conn:
        juniper_visit(conn)
    run(pg, at(200))
    (row,) = sessions(pg)
    assert row["who_text"] == "Juniper (probably)" and "face" not in row["who"]


@needs_pg
def test_now_is_the_last_ten_minutes_not_the_visits_worst_window(pg) -> None:
    """Two people an hour ago, one face that is not hers now: now says so, the visit keeps its own count."""
    with pg.begin() as conn:
        presence(conn, [("absent", None, -600), ("present", "absent", 0)] +
                 [("present", "present", s) for s in range(600, 3601, 600)])
        two_albums(conn)
        for sec, n in ((60, 2), (66, 2), (3500, 1), (3560, 1)):
            counts(conn, sec, n)
        for i in range(10):
            crop(conn, f"v{i}", 3100 + i * 40, face(1))
    run(pg, at(3600))
    who = sessions(pg)[0]["who"]
    assert who["peak_people"] == 2 and who["text"] == "Juniper (probably) and someone I don't know"
    assert who["now"]["peak_people"] == 1 and who["now"]["text"] == "someone I don't know"
    assert who["now"]["face"]["verdict"] == "misfit"


@needs_pg
def test_a_name_covers_now_only_while_that_record_is_seen(pg) -> None:
    from sqlalchemy import text

    with pg.begin() as conn:
        presence(conn, [("absent", None, -600), ("present", "absent", 0), ("present", "present", 600),
                        ("present", "present", 1200)])
        record(conn, "r1", [(20, 300)], label="Juniper", guess=None)
    run(pg, at(800))
    who = sessions(pg)[0]["who"]
    assert who["now"]["text"] == who["text"] == "Juniper"
    run(pg, at(1300))
    who = sessions(pg)[0]["who"]
    assert who["text"] == "Juniper" and who["now"]["text"] == "Juniper (probably)"


@needs_pg
def test_a_held_verdict_ends_when_the_full_bar_is_not_reached_again(pg, monkeypatch) -> None:
    """Somebody who looks like her must not keep her name: a dip is held for five minutes, not for hours."""
    from app import visit_faces as vf

    with pg.begin() as conn:
        presence(conn, [("absent", None, -600), ("present", "absent", 0), ("present", "present", 600)])
        two_albums(conn)
        for i in range(90):
            crop(conn, f"v{i}", 10 + i * 10, face(0))
    said, held = {}, {}
    for sec in range(120, 841, 60):
        if sec == 240:
            monkeypatch.setattr(vf, "scores", lambda *_a, **_k: (0.58, -0.05))
        run(pg, at(sec))
        now = sessions(pg)[0]["who"]["now"]["face"]
        said[sec], held[sec] = now["verdict"], now["held"]
    assert said[180] == "fits" and said[240] == said[480] == "fits"      # full bar last reached at 180
    assert said[540] == said[600] == said[840] == "unsure"
    assert not held[180] and held[240] and held[480] and not held[540]   # the row says which "fits" was only held


@needs_pg
def test_her_name_does_not_cover_the_next_person_in_the_chair(pg) -> None:
    with pg.begin() as conn:
        presence(conn, [("absent", None, -600), ("present", "absent", 0), ("present", "present", 600)])
        two_albums(conn)
        record(conn, "r1", [(20, 100)], label="Juniper", guess=None)
        for i in range(10):
            crop(conn, f"v{i}", 300 + i * 25, face(1))
    run(pg, at(560))
    who = sessions(pg)[0]["who"]
    assert who["text"].startswith("Juniper") and who["now"]["text"] == "someone I don't know"


@needs_pg
def test_three_faces_are_enough_to_take_a_bare_name_back(pg) -> None:
    """The office has never had the eight faces a misfit needs. A few of somebody else's still end "Juniper"."""
    with pg.begin() as conn:
        presence(conn, [("absent", None, -600), ("present", "absent", 0), ("present", "present", 600)])
        two_albums(conn)
        record(conn, "r1", [(20, 100)], label="Juniper", guess=None)
        for i in range(4):
            crop(conn, f"v{i}", 460 + i * 20, face(1))
    run(pg, at(560))
    now = sessions(pg)[0]["who"]["now"]
    assert now["face"]["verdict"] == "unsure" and now["text"] == "Juniper (probably)"


@needs_pg
def test_faces_that_are_not_hers_do_not_take_somebody_elses_name_and_say_juniper(pg) -> None:
    with pg.begin() as conn:
        presence(conn, [("absent", None, -600), ("present", "absent", 0), ("present", "present", 600)])
        two_albums(conn)
        record(conn, "r1", [(20, 400)], label="Sibling", guess=None)
        for i in range(4):
            crop(conn, f"v{i}", 460 + i * 20, face(1))
    run(pg, at(560))
    assert sessions(pg)[0]["who"]["now"]["text"] == "Sibling"


@needs_pg
@pytest.mark.parametrize("live, kept", [("fits", "Juniper (from the face)"), ("unsure", "Juniper (probably)")])
def test_the_kept_row_never_says_more_than_a_minute_of_the_visit_did(pg, monkeypatch, live, kept) -> None:
    """Every minute said "(probably)", but the whole visit's average fits: the closed row says "(probably)" too."""
    from app import visit_faces as vf

    with pg.begin() as conn:
        juniper_visit(conn)
        two_albums(conn)
        for i in range(10):
            crop(conn, f"v{i}", 20 + i * 5, face(0))
    if live == "unsure":
        monkeypatch.setattr(vf, "read_now", lambda *_a, **_k: vf.FaceRead(vf.UNSURE, 10, 0.58, -0.02, newest=0.5, newest_lead=-0.05))
    run(pg, at(120))
    run(pg, at(5000))
    (row,) = sessions(pg)
    assert row["status"] == "closed" and row["who"]["face"]["verdict"] == "fits" and "face_misfit_seen" not in row["who"]
    assert row["who_text"] == kept and row["who"].get("face_fit_seen", False) is (live == "fits")


@needs_pg
def test_a_lookalike_in_the_chair_at_the_end_is_not_kept_as_her_visit(pg, monkeypatch) -> None:
    """The newest faces score 0.48 for her, but somebody else in the album matches them far better."""
    from app import visit_faces as vf

    with pg.begin() as conn:
        juniper_visit(conn)
        two_albums(conn)
        for i in range(10):
            crop(conn, f"a{i}", 20 + i * 5, face(0))
        for i in range(5):
            crop(conn, f"b{i}", 200 + i * 5, face(1))
    real = vf.scores
    monkeypatch.setattr(vf, "scores", lambda faces, *a, **k: (0.48, -0.30) if all(c.crop_id[0] == "b" for c in faces)
                        else real(faces, *a, **k))
    run(pg, at(230))
    assert sessions(pg)[0]["who"]["now"]["face"]["newest_lead"] == -0.3
    run(pg, at(5000))
    (row,) = sessions(pg)
    assert row["status"] == "closed" and row["who"]["face"]["verdict"] == "fits" and row["who_text"] == "Juniper (probably)"


@needs_pg
def test_each_change_of_the_face_verdict_is_kept_and_the_closed_row_has_no_now(pg) -> None:
    with pg.begin() as conn:
        juniper_visit(conn)
        two_albums(conn)
        for i in range(10):
            crop(conn, f"a{i}", 20 + i * 5, face(0))
    run(pg, at(60))
    run(pg, at(120))
    with pg.begin() as conn:
        for i in range(5):
            crop(conn, f"b{i}", 200 + i * 5, face(1))        # somebody else takes the chair
    run(pg, at(230))
    who = sessions(pg)[0]["who"]
    assert [c["verdict"] for c in who["face_changes"]] == ["fits", "unsure"]
    assert who["now"]["text"] == "Juniper (probably)" and who["now"]["face"]["newest"] < 0.5
    run(pg, at(5000))
    (row,) = sessions(pg)
    assert row["status"] == "closed" and "now" not in row["who"]
    # Ten of fifteen faces are hers, so the average fits. Somebody else sat there too: the kept row may not say "from the face".
    assert row["who"]["face"]["verdict"] == "fits" and row["who"]["face_misfit_seen"] is True
    assert row["who_text"] == "Juniper (probably)"
    assert [c["verdict"] for c in row["who"]["face_changes"]] == ["fits", "unsure"]
