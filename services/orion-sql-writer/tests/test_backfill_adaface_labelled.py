"""scripts/backfill_adaface_labelled.py: which rows it picks, that a dry run writes nothing, what --apply writes, and the undo.

The database part runs only when ``ORION_TEST_PG_URI`` points at a throwaway Postgres. It works in its own schema.
"""
from __future__ import annotations

import importlib.util
import json
import os
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/backfill_adaface_labelled.py"
spec = importlib.util.spec_from_file_location("backfill_adaface_labelled", SCRIPT)
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)

PG = os.getenv("ORION_TEST_PG_URI", "")
needs_pg = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
PLAIN = "adaface_ir101_webface12m:5pt-flipsum-fullframe-v1:2ea535a43877"


def test_the_id_is_the_contract_one_and_names_the_hosts_weights() -> None:
    host = (bf.REPO / "services/orion-vision-host/app/adaface_shadow.py").read_text()
    assert bf.MODEL_ID == "adaface_ir101_webface12m:5pt-flipsum-savedcopy-v1:2ea535a43877"
    assert f'"model.safetensors": "{bf.MODEL_ID.rsplit(":", 1)[1]}' in host


def test_embed_answers_every_picture_and_one_bad_file_costs_only_itself(tmp_path) -> None:
    Image = pytest.importorskip("PIL.Image")
    for name, colour in (("a.jpg", 10), ("c.jpg", 200)):
        Image.new("L", (40, 40), colour).save(tmp_path / name)
    (tmp_path / "b.jpg").write_text("not a picture")
    (tmp_path / "pictures.json").write_text(json.dumps(["a.jpg", "b.jpg", "c.jpg", "gone.jpg"]))
    hit = SimpleNamespace(vector=[1.0, 0.0], norm=20.123456, face_px=61.26, face_prob=0.98765)
    model = SimpleNamespace(embed_faces=lambda ims: [hit if ims[0].getpixel((0, 0)) > 100 else None])
    a, b, c, d = bf.embed(tmp_path, tmp_path, model)
    assert a == {"face": False} and set(b) == set(d) == {"error"}
    assert c == {"vector": [1.0, 0.0], "norm": 20.1235, "px": 61.3, "prob": 0.9877}
    assert "read pictures 100% eta=0s rows=4/4" in (tmp_path / "progress.log").read_text()


# --- the database --------------------------------------------------------------------------------------------

# crop, camera, label, has a face picture, has a vector already, the id before
CROPS = [("yes", "doorbell", "person", True, False, None), ("yes-looked", "carbon", "person", True, False, PLAIN),
         ("has-live-vector", "carbon", "person", True, True, PLAIN), ("no-picture", "carbon", "person", False, False, None),
         ("revoked", "walkway", "person", True, False, None), ("refused", "walkway", "person", True, False, None),
         ("nobody", "walkway", "person", True, False, None), ("nobody-cam0", "cam0", "person", True, False, None),
         ("dog", "walkway", "dog", True, False, None), ("file-gone", "doorbell", "person", True, False, None)]
LABELS = [("yes", 1, False), ("yes", 1, True), ("yes-looked", 1, False), ("has-live-vector", 1, False), ("no-picture", 1, False),
          ("revoked", 1, True), ("refused", -1, False), ("file-gone", 1, False)]


@pytest.fixture
def world(tmp_path):
    from sqlalchemy import create_engine, text

    schema = f"bf_{uuid.uuid4().hex[:10]}"
    engine = create_engine(PG, connect_args={"options": f"-csearch_path={schema}"})
    with engine.begin() as c:
        c.execute(text(f"CREATE SCHEMA {schema}"))
        c.execute(text("CREATE TABLE vision_crop_observation (crop_id text PRIMARY KEY, stream_id text, label text, observed_at timestamptz DEFAULT now(), "
                       "face_thumb_ref text, adaface_embedding real[], adaface_model_id text, adaface_norm real, adaface_face_px real, adaface_face_prob real)"))
        c.execute(text("CREATE TABLE vision_person_exemplar (crop_id text, polarity smallint, revoked_at timestamptz)"))
        for crop, cam, label, pic, vec, before in CROPS:
            c.execute(text("INSERT INTO vision_crop_observation (crop_id, stream_id, label, face_thumb_ref, adaface_embedding, adaface_model_id) "
                           "VALUES (:c, :s, :l, :r, :v, :m)"),
                      {"c": crop, "s": cam, "l": label, "r": f"thumb:{crop}" if pic else None, "v": [0.5] if vec else None, "m": before})
            if pic and crop != "file-gone":
                (tmp_path / f"{crop}.jpg").touch()
        for crop, polarity, revoked in LABELS:
            c.execute(text("INSERT INTO vision_person_exemplar VALUES (:c, :p, CASE WHEN :r THEN now() END)"), {"c": crop, "p": polarity, "r": revoked})

    def table() -> dict:
        with engine.connect() as c:
            return {r[0]: tuple(r[1:]) for r in c.execute(text(
                "SELECT crop_id, adaface_embedding, adaface_model_id, adaface_norm, adaface_face_px, adaface_face_prob FROM vision_crop_observation"))}

    yield SimpleNamespace(engine=engine, thumbs=tmp_path, job=tmp_path / "job", table=table, text=text)
    with engine.begin() as c:
        c.execute(text(f"DROP SCHEMA {schema} CASCADE"))
    engine.dispose()


def _face(job) -> list:
    return [{"vector": [0.6, 0.8], "norm": 21.5, "px": 70.0, "prob": 0.99} for _ in json.loads((job / "pictures.json").read_text())]


def _picked(w, scope, streams=()) -> list:
    seen = []
    bf.run(w.engine, scope, list(streams), False, w.job, w.thumbs, lambda job: seen.extend(json.loads((job / "pictures.json").read_text())) or _face(job))
    return sorted(s.removesuffix(".jpg") for s in seen)


@needs_pg
@pytest.mark.parametrize("scope, streams, want", [
    ("labelled", (), ["yes", "yes-looked"]),
    ("labelled", ("doorbell",), ["yes"]),
    ("unlabelled", (), ["nobody", "nobody-cam0", "revoked"]),       # a refused picture has a live label that speaks about it
    ("unlabelled", ("walkway",), ["nobody", "revoked"])])
def test_each_scope_picks_its_own_rows_and_a_dry_run_writes_nothing(world, capsys, scope, streams, want) -> None:
    before = world.table()
    assert _picked(world, scope, streams) == want
    assert world.table() == before
    report = (world.job / "report.md").read_text()
    assert "DRY RUN, nothing written" in report and "- labelled: 3 (carbon 1, doorbell 2)" in report
    assert "- unlabelled: 3 (cam0 1, walkway 2)" in report
    assert capsys.readouterr().out.startswith(bf.NEEDS_YES) is (scope == "unlabelled")


@needs_pg
def test_apply_fills_only_the_empty_rows_and_undo_puts_back_what_was_there(world) -> None:
    before = world.table()

    def embedder(job):
        # While the pictures are read, the camera host stores its own vector for one of them.
        with world.engine.begin() as c:
            c.execute(world.text("UPDATE vision_crop_observation SET adaface_embedding = ARRAY[9], adaface_model_id = 'live' WHERE crop_id = 'nobody'"))
        return [{"error": "broken"} if n.startswith("revoked") else a
                for n, a in zip(json.loads((job / "pictures.json").read_text()), _face(job))]

    assert bf.run(world.engine, "unlabelled", [], True, world.job, world.thumbs, embedder) == 1
    after = world.table()
    assert after["nobody-cam0"] == (pytest.approx([0.6, 0.8]), bf.MODEL_ID, 21.5, 70.0, pytest.approx(0.99))
    assert after["nobody"][:2] == ([9.0], "live") and after["revoked"] == before["revoked"]
    report = (world.job / "report.md").read_text()
    assert "Verdict: CHECK" in report and "- rows written: 1, left alone because they changed meanwhile: 1" in report and "- errors: 1" in report

    assert bf.run(world.engine, "labelled", [], True, world.thumbs / "job2", world.thumbs, _face) == 0
    assert world.table()["yes-looked"][1] == bf.MODEL_ID and world.table()["file-gone"] == before["file-gone"]
    assert "picture file missing: 1" in (world.thumbs / "job2/report.md").read_text()
    with world.engine.begin() as c:
        for job in (world.job, world.thumbs / "job2"):
            c.exec_driver_sql((job / "undo.sql").read_text())
    undone = world.table()
    assert undone.pop("nobody")[1] == "live"                       # the live vector is not ours to undo
    assert undone == {k: v for k, v in before.items() if k != "nobody"}     # "looked, no face" is back too


@needs_pg
def test_a_run_that_dies_keeps_what_it_wrote_and_its_folder_is_private(world, monkeypatch) -> None:
    monkeypatch.setattr(bf, "CHUNK", 1)
    before = world.table()
    calls = []

    def embedder(job):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("timeout")
        return _face(job)

    with pytest.raises(RuntimeError, match="timeout"):
        bf.run(world.engine, "labelled", [], True, world.job, world.thumbs, embedder)
    assert world.job.stat().st_mode & 0o777 == 0o700
    done = {k for k, v in world.table().items() if v != before[k]}
    assert len(done) == 1
    assert bf.run(world.engine, "labelled", [], True, world.thumbs / "job2", world.thumbs, _face) == 0
    assert {k for k, v in world.table().items() if v != before[k]} == {"yes", "yes-looked"}
    with world.engine.begin() as c:
        for job in (world.job, world.thumbs / "job2"):
            c.exec_driver_sql((job / "undo.sql").read_text())
    assert world.table() == before


def test_the_vectors_do_not_stay_in_the_folder(tmp_path, monkeypatch) -> None:
    def docker(*a, **k):
        (tmp_path / "vectors.json").write_text('[{"vector": [1.0]}]')

    monkeypatch.setattr(bf.subprocess, "run", docker)
    assert bf.embed_in_host_image(tmp_path) == [{"vector": [1.0]}]
    assert not (tmp_path / "vectors.json").exists()


@needs_pg
def test_a_wrong_picture_folder_stops_before_anything_is_written(world, tmp_path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert bf.run(world.engine, "labelled", [], True, world.job, empty, _face) == 2
    assert not world.job.exists()
