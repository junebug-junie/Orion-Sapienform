#!/usr/bin/env python3
"""Step 1 of the face model trial: labelled crops and their stored vectors -> a local bundle.

READ ONLY on the database. Writes <bundle>/meta.json and <bundle>/vec.npz. The bundle holds
picture paths and face vectors of real people: keep it on the host, never commit it. People are
stored as numbers, not names.

    DSN=postgresql://... python3 evals/face_model_trial/export.py <bundle dir> [--live]

--live: crops AdaFace looked at that have a face vector of either model, named or not. Crops it did not look at (off, no
graphics memory) are left out for both models and counted in "coverage", per camera and day. Then the
strangers are real: groups in no album. ada.npz is written here too, from the database. A group is left out when it has a
label, or when any label speaks about any of its pictures, old or new, with or without a face.

Run it on athena, from services/orion-sql-writer: it needs the vision host's picture folder. Use the
orion_sql_writer role, which can read every table below; the transaction is read only. orion_readonly cannot run
it. It is denied vision_crop_observation, vision_individual_sighting, vision_ask_picture_verdict,
vision_person_exemplar and person_link (checked 2026-12-23).
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from sqlalchemy import create_engine, text

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[4])]
from app import vision_person_model as pm  # noqa: E402

THUMBS = Path(os.environ.get("VISION_CROP_THUMB_DIR", "/mnt/telemetry/orion-vision-host/crop_thumbs"))
COLUMNS = {"body": 5, "face": 6}
QUERY = text("SELECT crop_id, stream_id, observed_at, individual_id, face_thumb_ref, embedding, face_embedding "
             "FROM vision_crop_observation WHERE crop_id = ANY(:ids)")

# One recipe at a time: vectors and lengths from two model ids are never compared. The newest plain look is used.
# A face only one model found stays in, so neither model's misses are hidden. A crop that carries another recipe's vector (the head
# enlarged, or a saved copy read later) was looked at too, and the plain look found no face in it.
PLAIN, OTHER_RECIPES = "5pt-flipsum-fullframe-v1", ("5pt-flipsum-fullframe-headx3-v1", "5pt-flipsum-savedcopy-v1")
LIVE_MODEL = text(f"SELECT adaface_model_id FROM vision_crop_observation WHERE split_part(adaface_model_id, ':', 2) = '{PLAIN}' AND adaface_embedding IS NOT NULL "
                  "ORDER BY observed_at DESC LIMIT 1")
TOUCHED_GROUPS = text("SELECT DISTINCT individual_id FROM vision_crop_observation "
                      "WHERE crop_id = ANY(:ids) AND individual_id IS NOT NULL")
LIVE_QUERY = text("SELECT c.crop_id, c.stream_id, c.observed_at, c.individual_id, c.face_thumb_ref, c.embedding, c.face_embedding, "
                  "CASE WHEN c.adaface_model_id = :model THEN c.adaface_embedding END, CASE WHEN c.adaface_model_id = :model THEN c.adaface_norm END, "
                  "CASE WHEN c.adaface_model_id = :model THEN c.adaface_face_px END, i.label "
                  "FROM vision_crop_observation c LEFT JOIN vision_individual i USING (individual_id) "
                  "WHERE c.adaface_model_id = ANY(:looks) AND (c.face_embedding IS NOT NULL OR (c.adaface_model_id = :model AND c.adaface_embedding IS NOT NULL))")
# The clock and the yield: per camera and day, person crops since the model's first look, how many it looked at, faces found.
COVERAGE = text("SELECT stream_id, CAST((observed_at AT TIME ZONE :tz)::date AS text), count(*), count(*) FILTER (WHERE adaface_model_id = ANY(:looks)), "
                "count(*) FILTER (WHERE adaface_model_id = :model AND adaface_embedding IS NOT NULL), "
                "count(*) FILTER (WHERE adaface_model_id = ANY(:looks) AND face_embedding IS NOT NULL), "
                "count(*) FILTER (WHERE adaface_model_id = 'failed:' || :model), count(*) FILTER (WHERE adaface_model_id IS NULL) "
                "FROM vision_crop_observation WHERE label = 'person' "
                "AND observed_at >= (SELECT min(observed_at) FROM vision_crop_observation WHERE adaface_model_id = :model) "
                "GROUP BY 1, 2 ORDER BY 1, 2")

# desired_exemplars leaves out the answers to "Is this X?" cards (confirm_no and friends), which live only here.
CARD_ANSWERS = text("SELECT person_label, crop_id, polarity FROM vision_person_exemplar "
                    "WHERE revoked_at IS NULL AND NOT (source = ANY(:s))")


def looks(model: str) -> list:
    """Every id a crop can carry after the plain look with this model."""
    return [model] + [model.replace(PLAIN, r) for r in OTHER_RECIPES]


def labels(conn, tz: ZoneInfo) -> list:
    """Every label the live album would hold now: the rebuilt sources plus the card answers."""
    rebuilt, _ = pm.desired_exemplars(conn, tz)
    cards = conn.execute(CARD_ANSWERS, {"s": list(pm.RECONCILED_SOURCES)}).fetchall()
    return list(rebuilt) + [{"person": p, "crop_id": c, "polarity": int(pol)} for p, c, pol in cards]


def _stack(rows: list, col: int) -> np.ndarray:
    dim = next((len(r[col]) for r in rows if r[col] is not None), 1)
    return np.array([r[col] if r[col] is not None else [np.nan] * dim for r in rows], dtype=np.float32)


def album_people(exemplars: list, not_people: set) -> tuple:
    """(crop id -> person, how many crops carried two names). As in the live album, a picture
    Juniper said is not X is never X. The live album can hold one crop under two names. Nobody
    knows which is true, so the trial drops it."""
    key = lambda r: (r["person"].strip().casefold(), r["crop_id"])  # noqa: E731
    refused = {key(r) for r in exemplars if r["polarity"] == -1}
    names: dict = {}
    for r in exemplars:
        if r["polarity"] == 1 and key(r) not in refused and key(r)[0] not in not_people:
            names.setdefault(r["crop_id"], {}).setdefault(key(r)[0], r["person"].strip())
    one = {crop: next(iter(n.values())) for crop, n in names.items() if len(n) == 1}
    return one, len(names) - len(one)


def face_file(ref, files: dict):
    """The saved picture for a stored reference, or None. None is normal when there is no
    reference: the host saves at most one face picture per camera every 10 seconds."""
    return files.get(ref.split(":")[-1]) if ref else None


CLOCK_DAYS, CLOCK_LOOKED, RUN_DAYS = 14, 0.9, 28


def clock(coverage: list, today: date) -> dict:
    """Per camera: days that count (AdaFace looked at 90% of the person crops) of the 14 needed. A day with no person
    crop has no row and does not count. The run ends 28 calendar days after the first look, ready or not (README)."""
    if not coverage:
        return {}
    days: dict = {}
    for c in coverage:
        days.setdefault(c["cam"], 0)
        days[c["cam"]] += c["looked"] >= CLOCK_LOOKED * c["person_crops"]
    ends = date.fromisoformat(min(c["day"] for c in coverage)) + timedelta(days=RUN_DAYS)
    return {"ends_on": ends.isoformat(), "past_end": today >= ends,
            "cameras": {cam: {"counted_days": n, "ready": n >= CLOCK_DAYS} for cam, n in sorted(days.items())}}


def live_rows(rows: list, person: dict, touched_groups: set) -> list:
    """Album pictures, plus groups that are in no album and carry no label: the real strangers.
    ``touched_groups``: groups holding any picture a label speaks about, so a refused visitor is not a stranger."""
    known_groups = touched_groups | {r[3] for r in rows if r[3] and r[10]}
    return [r for r in rows if r[0] in person or (r[3] and r[3] not in known_groups)]


def main() -> int:
    live = "--live" in sys.argv
    if live:
        sys.argv.remove("--live")
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    files = {p.stem: str(p) for p in THUMBS.rglob("*") if p.is_file()}
    if not files:
        print(f"no pictures under {THUMBS}: set VISION_CROP_THUMB_DIR to the vision host's crop_thumbs folder")
        return 2
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    tz = ZoneInfo(pm.PersonModelConfig().local_tz)
    rows: list = []
    coverage: list = []
    with create_engine(os.environ["DSN"]).connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        said = labels(conn, tz)
        person, two_names = album_people(said, pm.not_a_person_names(conn))
        if live:
            model = conn.execute(LIVE_MODEL).scalar()
            print(f"live vectors from {model}")
            asked = sorted({r["crop_id"] for r in said})
            touched = {g for i in range(0, len(asked), 1000)
                       for (g,) in conn.execute(TOUCHED_GROUPS, {"ids": asked[i:i + 1000]})}
            coverage = [dict(zip(("cam", "day", "person_crops", "looked", "adaface_faces", "facenet_faces", "failed", "off"), r))
                        for r in conn.execute(COVERAGE, {"model": model, "looks": looks(model or ""), "tz": pm.PersonModelConfig().local_tz})]
            for c in coverage:
                print("coverage", c)
            print("clock", clock(coverage, datetime.now(tz).date()))
            rows = live_rows(conn.execute(LIVE_QUERY, {"model": model, "looks": looks(model or "")}).fetchall(), person, touched)
        ids = [] if live else list(person)
        for i in range(0, len(ids), 1000):
            rows += conn.execute(QUERY, {"ids": ids[i:i + 1000]}).fetchall()
    if not rows:
        print("no live AdaFace vectors yet" if live else "no labelled crops")
        return 2
    code = {name: i for i, name in enumerate(sorted(set(person.values())))}
    meta = [{"p": code[person[r[0]]] if r[0] in person else -1, "cam": r[1], "day": r[2].astimezone(tz).date().isoformat(), "ind": r[3],
             "fref": bool(r[4]), "fthumb": face_file(r[4], files),
             **({"px": r[9]} if live else {})} for r in rows]
    np.savez(out / "vec.npz", **{k: _stack(rows, c) for k, c in COLUMNS.items()})
    (out / "ada_saved.npz").unlink(missing_ok=True)   # embed.py made it for the rows of an earlier export
    if live:
        np.savez(out / "ada.npz", emb=_stack(rows, 7), qual=np.array([r[8] if r[8] is not None else np.nan for r in rows], np.float32))
    (out / "meta.json").write_text(json.dumps({"meta": meta, "live": live, "coverage": coverage}))
    found, lost = (sum(m["fref"] and (m["fthumb"] is None) is gone for m in meta) for gone in (False, True))
    print(f"{len(meta)} crops, {len(code)} people, {found} face pictures; {two_names} crops dropped for carrying two names; "
          f"{lost} face pictures named in the database but not on disk")
    if lost and not found:
        print(f"none of the named pictures are under {THUMBS}: wrong folder")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
