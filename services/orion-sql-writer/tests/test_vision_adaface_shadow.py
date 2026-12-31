"""AdaFace shadow face vector, writer side (2026-12-23).

docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md, step 1. Stored on the crop row and
read by nothing live. Row rules, the migration's auto-apply safety, and one test that carries a vector from the camera
host's object through the window to the row. Then the write, Orion's grant and the live export on a REAL Postgres
(``ORION_TEST_PG_URI``, a throwaway database: it TRUNCATEs the walkway tables). The migrations it needs are listed
in .github/workflows/orion-sql-writer-tests.yml, "Run visual confirmation asks Postgres tests".
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
for p in (str(SERVICE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import vision_crop_persist as vcp  # noqa: E402
from orion.schemas.vision import VisionCropObservationV1  # noqa: E402
from orion.vision.zones import Zone  # noqa: E402

MIGRATION = REPO / "services/orion-sql-db/manual_migration_vision_adaface_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-23_grant_orion_readonly_face_supply.sql"
WALK = Zone(name="walkway", polygon=((0.0, 0.35), (1.0, 0.35), (1.0, 1.0), (0.0, 1.0)), embed=True)
NOEMBED = Zone(name="patio", polygon=((0.0, 0.7), (0.35, 0.7), (0.35, 1.0), (0.0, 1.0)), embed=False)
MODEL = "adaface_ir101_webface12m:5pt-flipsum-fullframe-v1:2ea535a43877"
NOW = datetime(2026, 12, 23, 19, 0, tzinfo=timezone.utc)
FIELDS = ("adaface_embedding", "adaface_model_id", "adaface_norm", "adaface_face_px", "adaface_face_prob")


def _vec(*head, dim=512):
    v = np.array(list(head) + [0.0] * (dim - len(head)))
    return (v / np.linalg.norm(v)).tolist()


def _crop(box=(400, 400, 500, 700), *, face=(1.0,), **over):
    crop = {"label": "person", "score": 0.9, "box_xyxy": list(box), "embedding": _vec(1.0, dim=1152)}
    if face is not None:
        crop |= {"adaface_embedding": _vec(*face), "adaface_model_id": MODEL, "adaface_norm": 21.5,
                 "adaface_face_px": 33.0, "adaface_face_prob": 0.98}
    return crop | over


def _obs(crops, *, oid="obs-1", t=NOW, stream="walkway"):
    return VisionCropObservationV1(observation_id=oid, stream_id=stream, observed_at=t,
                                   frame_width=1000, frame_height=1000, crops=crops)


# --- writer rows ------------------------------------------------------------------------------


def test_rows_carry_all_five_fields_and_the_insert_names_them() -> None:
    (row,) = vcp.build_crop_rows(_obs([_crop()]), [WALK])
    assert row["adaface_embedding"][0] == 1.0 and len(row["adaface_embedding"]) == 512
    assert [row[k] for k in FIELDS[1:]] == [MODEL, 21.5, 33.0, 0.98]
    assert all(f":{k}" in vcp._INSERT_SQL for k in row)


@pytest.mark.parametrize("box, zones, crop", [
    ((100, 750, 200, 950), [NOEMBED, WALK], {}),                             # in a zone that keeps nothing
    ((300, 500, 500, 900), [NOEMBED, WALK], {}),                             # only touches it
    ((400, 400, 500, 700), None, {}),                                        # zones unknown
    ((400, 400, 500, 700), [WALK], {"adaface_norm": None}),                  # a vector without its quality
    ((400, 400, 500, 700), [WALK], {"adaface_model_id": None}),
    ((400, 400, 500, 700), [WALK], {"adaface_embedding": [1.0, 0.0]}),       # not an AdaFace vector
], ids=["no-embed zone", "overlap", "zones unknown", "no norm", "no model id", "wrong length"])
def test_all_five_or_none(box, zones, crop) -> None:
    (row,) = vcp.build_crop_rows(_obs([_crop(box, **crop)]), zones)
    assert [row[k] for k in FIELDS] == [None] * 5


def test_looked_and_found_no_face_keeps_the_model_id_alone() -> None:
    (row,) = vcp.build_crop_rows(_obs([_crop(face=None, adaface_model_id=MODEL)]), [WALK])
    assert [row[k] for k in FIELDS] == [None, MODEL, None, None, None]


def test_a_failed_look_is_stored_as_failed() -> None:
    (row,) = vcp.build_crop_rows(_obs([_crop(face=None, adaface_model_id=f"failed:{MODEL}")]), [WALK])
    assert [row[k] for k in FIELDS] == [None, f"failed:{MODEL}", None, None, None]


def test_an_older_camera_host_writes_nulls() -> None:
    (row,) = vcp.build_crop_rows(_obs([_crop(face=None)]), [WALK])
    assert [row[k] for k in FIELDS] == [None] * 5 and row["embedding"] is not None


def test_from_the_camera_hosts_object_to_the_row() -> None:
    """The three services each copy the fields one by one, so a missed one is lost without an error."""
    for alias, service in (("vision_host_app", "orion-vision-host"), ("vision_window_app", "orion-vision-window")):
        pkg = types.ModuleType(alias)
        pkg.__path__ = [str(REPO / "services" / service / "app")]
        sys.modules[alias] = pkg
    host = importlib.import_module("vision_host_app.crop_embeddings")
    shadow = importlib.import_module("vision_host_app.adaface_shadow")
    artifacts = importlib.import_module("vision_host_app.artifacts")
    models = importlib.import_module("vision_host_app.models")
    window = importlib.import_module("vision_window_app.main")
    from PIL import Image

    assert shadow.MODEL_ID == MODEL and host.ADAFACE_KEYS == FIELDS
    objs = [{"label": "person", "score": 0.9, "box_xyxy": [400.0, 400.0, 500.0, 700.0]},
            {"label": "dog", "score": 0.9, "box_xyxy": [600.0, 500.0, 700.0, 700.0]}]
    host.attach_crop_embeddings(
        objs, Image.new("RGB", (1000, 1000)), params={}, embed_fn=lambda c: np.ones((len(c), 4), np.float32),
        request={"want_crop_embeddings": True, "want_crop_faces": True, "stream_id": "walkway"},
        zones_by_stream={"walkway": [WALK]}, model_id="m", embed_profile="p", min_score=0.3,
        adaface_fn=lambda c: [shadow.AdafaceHit(_vec(0.6, 0.8), 21.5, 33.0, 0.98)] * len(c), adaface_model_id=shadow.MODEL_ID)
    payload = artifacts.build_artifact_payload(models.VisionResult(
        corr_id="c", task_type="retina_fast", device="cpu", inputs={"stream_id": "walkway", "frame_ts": NOW.timestamp()},
        artifacts={"objects": objs, "frame_width": 1000, "frame_height": 1000}))
    sent = json.loads(json.dumps(window._crop_payload(window.build_crop_observation(payload))))
    assert not set(FIELDS) & set(sent["crops"][1])                           # empty: the key is not sent at all
    person, dog = vcp.build_crop_rows(VisionCropObservationV1.model_validate(sent), [WALK])
    assert person["adaface_embedding"][:2] == pytest.approx([0.6, 0.8])
    assert [person[k] for k in FIELDS[1:]] == [MODEL, 21.5, 33.0, 0.98]
    assert [dog[k] for k in FIELDS] == [None] * 5


# --- migration --------------------------------------------------------------------------------


def test_migration_would_be_applied_after_a_pull() -> None:
    from orion import sql_migration_drift as d

    text = MIGRATION.read_text()
    assert d.auto_apply_refusals(text, {"vision_crop_observation"}) == [] and not d.transaction_incompatible(text)
    assert d.parse_required_by(text).services == ("orion-sql-writer",)
    stmts = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("--")]
    assert [s.split()[8] for s in stmts] == list(FIELDS)
    assert all(s.startswith("ALTER TABLE vision_crop_observation ADD COLUMN IF NOT EXISTS ") for s in stmts)
    assert not any("NOT NULL" in s.upper() or "DEFAULT" in s.upper() for s in stmts)
    spec = importlib.util.spec_from_file_location("apply_post_pull_migrations", REPO / "scripts/apply_post_pull_migrations.py")
    ap = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("apply_post_pull_migrations", ap)
    spec.loader.exec_module(ap)
    item = ap.classify(f"services/orion-sql-db/{MIGRATION.name}", text,
                       d.FileResult(name=MIGRATION.name, in_window=True, changed_at=NOW, status="MISSING"),
                       {"vision_crop_observation"})
    assert item.action == "apply", item.reason


# --- real Postgres ----------------------------------------------------------------------------

PG = os.getenv("ORION_TEST_PG_URI", "")
needs_pg = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")


@pytest.fixture()
def pg():
    from sqlalchemy import create_engine, text

    engine = create_engine(PG)
    wipe = text("TRUNCATE orion_ask, vision_ask_picture_verdict, vision_crop_observation, vision_individual, "
                "vision_person_exemplar, vision_person_model_eval CASCADE")
    with engine.begin() as conn:
        conn.execute(wipe)
    yield engine
    with engine.begin() as conn:
        conn.execute(wipe)
    engine.dispose()


def _write(engine, obs, group=None) -> None:
    from sqlalchemy import text

    with engine.begin() as conn:
        conn.execute(text(vcp._INSERT_SQL), vcp.build_crop_rows(obs, [WALK]))
        if group:
            conn.execute(text("UPDATE vision_crop_observation SET individual_id = :g WHERE observation_id = :o"),
                         {"g": group, "o": obs.observation_id})


@needs_pg
def test_the_five_columns_round_trip(pg) -> None:
    from sqlalchemy import text

    _write(pg, _obs([_crop(face=(0.6, 0.8)), _crop((600, 400, 700, 700), face=None)]))
    with pg.connect() as conn:
        rows = conn.execute(text(f"SELECT {', '.join(FIELDS)} FROM vision_crop_observation ORDER BY crop_id")).fetchall()
    assert len(rows[0][0]) == 512 and rows[0][0][:2] == pytest.approx([0.6, 0.8])
    assert rows[0][1] == MODEL and list(rows[0][2:]) == pytest.approx([21.5, 33.0, 0.98])
    assert list(rows[1]) == [None] * 5


@needs_pg
def test_orions_grant_opens_the_counts_and_no_vector_or_picture(pg) -> None:
    import psycopg2

    _write(pg, _obs([_crop()]))
    conn = psycopg2.connect(PG)
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'")
    if cur.fetchone() is None:
        cur.execute("CREATE ROLE orion_readonly")
    cur.execute("REVOKE ALL ON vision_crop_observation, vision_person_model_eval FROM orion_readonly")
    try:
        for _ in range(2):                                                   # idempotent
            cur.execute(GRANT.read_text())
        cur.execute("SELECT attname FROM pg_attribute WHERE attrelid = 'vision_crop_observation'::regclass AND attnum > 0 "
                    "AND NOT attisdropped AND has_column_privilege('orion_readonly', attrelid, attnum, 'SELECT')")
        assert {r[0] for r in cur.fetchall()} == {"crop_id", "stream_id", "observed_at", "label", "face_score", *FIELDS[1:]}
        cur.execute("SET ROLE orion_readonly")
        cur.execute("SELECT stream_id, count(*), count(face_score), count(adaface_model_id), avg(adaface_norm) "
                    "FROM vision_crop_observation WHERE label = 'person' GROUP BY 1")
        assert cur.fetchall() == [("walkway", 1, 0, 1, 21.5)]
        cur.execute("SELECT run_id, metrics FROM vision_person_model_eval")
        for closed in ("adaface_embedding", "face_embedding", "face_thumb_ref", "thumb_ref", "box_xyxy", "*"):
            with pytest.raises(psycopg2.errors.InsufficientPrivilege):
                cur.execute(f"SELECT {closed} FROM vision_crop_observation")
    finally:
        cur.execute("RESET ROLE")
        cur.execute("REVOKE ALL ON vision_crop_observation, vision_person_model_eval FROM orion_readonly")
        conn.close()


def _trial(name: str):
    spec = importlib.util.spec_from_file_location(f"face_trial_{name}", SERVICE / "evals/face_model_trial" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_pg
def test_live_export_and_score_on_real_rows(pg, tmp_path, monkeypatch, capsys) -> None:
    """Two album people and three real strangers, from the database to the printed bar."""
    from sqlalchemy import text

    export, score = _trial("export"), _trial("open_set")
    # Each person is two groups, one per day: a pair the live grouping already joined is not scored.
    people = {"alder": ("Alder", (1.0, 0.0)), "alder2": ("Alder", (1.0, 0.1)), "cora": ("Cora", (0.0, 1.0)), "cora2": ("Cora", (0.1, 1.0))}
    strangers = {"s1": (0.0, 0.1, 1.0), "s2": (0.2, 0.0, 1.0), "s3": (0.0, 0.0, 1.0)}
    refused = {"no": (1.0, 0.0, 0.1), "old-no": (1.0, 0.1, 0.1)}              # Juniper said neither is Alder
    with pg.begin() as conn:
        for group, label in [*((g, n) for g, (n, _) in people.items()), *((g, None) for g in (*strangers, *refused))]:
            conn.execute(text("INSERT INTO vision_individual (individual_id, stream_id, kind, centroid, first_seen_at, last_seen_at, "
                              "label) VALUES (:g, 'walkway', 'person', '{1}', :t, :t, :l)"), {"g": group, "t": NOW, "l": label})
        conn.execute(text("INSERT INTO vision_person_exemplar (exemplar_id, person_label, crop_id, polarity, source) "
                          "VALUES ('e', 'Alder', 'obs-no-0:0', -1, 'confirm_no'), ('f', 'Alder', 'obs-back:0', -1, 'confirm_no')"))
    faces = {g: v for g, (_, v) in people.items()} | strangers | refused
    for day in range(2):
        for group, face in faces.items():
            _write(pg, _obs([_crop(face=face, face_embedding=_vec(*face), face_score=0.99)], oid=f"obs-{group}-{day}",
                            t=NOW - timedelta(days=day)), group)
    _write(pg, _obs([_crop(face=None)], oid="obs-no-face"), "s1")            # no face at all: left out
    _write(pg, _obs([_crop(face=None)], oid="obs-back", t=NOW - timedelta(days=9)), "old-no")   # the "no" was about their back
    seen = {"face_embedding": _vec(0.0, 0.0, 1.0), "face_score": 0.99}
    _write(pg, _obs([_crop(face=None, adaface_model_id=MODEL, **seen)], oid="obs-only-old"), "s3")
    _write(pg, _obs([_crop(face=None, **seen)], oid="obs-model-off"), "s3")   # AdaFace was off: fair to neither, left out
    _write(pg, _obs([_crop(face=None, adaface_model_id=f"failed:{MODEL}")], oid="obs-crashed"), "s3")
    _write(pg, _obs([_crop(adaface_model_id="older-recipe")], oid="obs-old", t=NOW - timedelta(days=9)), "s1")

    pictures, bundle = tmp_path / "thumbs", tmp_path / "bundle"
    pictures.mkdir()
    (pictures / "x.jpg").write_bytes(b"x")
    monkeypatch.setattr(export, "THUMBS", pictures)
    monkeypatch.setenv("DSN", PG)
    monkeypatch.setattr(sys, "argv", ["export.py", str(bundle), "--live"])
    bundle.mkdir()
    np.savez(bundle / "ada_saved.npz", qual=np.zeros(3))                     # from an earlier export of other rows
    assert export.main() == 0 and not (bundle / "ada_saved.npz").exists()
    meta = json.loads((bundle / "meta.json").read_text())
    assert meta["live"] is True and f"live vectors from {MODEL}" in capsys.readouterr().out
    assert sorted((m["p"], m["ind"]) for m in meta["meta"]) == sorted(
        [(0, "alder"), (0, "alder2"), (1, "cora"), (1, "cora2"), (-1, "s1"), (-1, "s2"), (-1, "s3")] * 2 + [(-1, "s3")])
    assert "Alder" not in json.dumps(meta) and {m["px"] for m in meta["meta"]} == {33.0, None}

    out = tmp_path / "live.json"
    monkeypatch.setattr(sys, "argv", ["open_set.py", str(bundle), "--live", "--json", str(out)])
    assert score.main() == 0
    got = json.loads(out.read_text())
    keys = ("person_crops", "looked", "adaface_faces", "facenet_faces", "failed", "off")
    assert [tuple(c[k] for k in keys) for c in got["coverage"]] == [(9, 9, 9, 9, 0, 0), (13, 10, 9, 10, 1, 2)]
    first = NOW.date() - timedelta(days=1)
    clock = export.clock(got["coverage"], first + timedelta(days=27))
    assert clock["cameras"] == {"walkway": {"counted_days": 1, "ready": False}}   # 10 of 13 is under 90%
    assert clock["ends_on"] == str(first + timedelta(days=28)) and clock["past_end"] is False
    assert export.clock(got["coverage"], first + timedelta(days=28))["past_end"] is True and export.clock([], first) == {}
    assert got["unread"]["walkway"] == {"crops": 15, "facenet": 0, "adaface": 1, "body": 0}   # a face only facenet found
    c = got["clues"]["adaface"]["0.05"]["walkway"]
    assert (c["strangers"], c["known_visits"], c["right"], c["wrong"]) == (3, 8, 8, 0)
    assert 0.1 < c["bar"] < 0.3 and not any(g in out.read_text() for g in ('"s1"', '"s2"', '"s3"'))


@needs_pg
def test_live_export_before_the_first_vector_says_so(pg, tmp_path, monkeypatch, capsys) -> None:
    export = _trial("export")
    (tmp_path / "x.jpg").write_bytes(b"x")
    monkeypatch.setattr(export, "THUMBS", tmp_path)
    monkeypatch.setenv("DSN", PG)
    monkeypatch.setattr(sys, "argv", ["export.py", str(tmp_path / "bundle"), "--live"])
    assert export.main() == 2 and "no live AdaFace vectors yet" in capsys.readouterr().out
