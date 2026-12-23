#!/usr/bin/env python3
"""Step 1 of the face model trial: labelled crops and their stored vectors -> a local bundle.

READ ONLY on the database. Writes <bundle>/meta.json and <bundle>/vec.npz. The bundle holds
picture paths and face vectors of real people: keep it on the host, never commit it. People are
stored as numbers, not names.

    DSN=postgresql://... python3 evals/face_model_trial/export.py <bundle dir>

Run it on athena, from services/orion-sql-writer: it needs the vision host's picture folder. Use the
orion_sql_writer role, which can read every table below; the transaction is read only. orion_readonly cannot run
it. It is denied vision_crop_observation, vision_individual_sighting, vision_ask_picture_verdict,
vision_person_exemplar and person_link (checked 2026-12-23).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from sqlalchemy import create_engine, text

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[4])]
from app import vision_person_model as pm  # noqa: E402

THUMBS = Path(os.environ.get("VISION_CROP_THUMB_DIR", "/mnt/telemetry/orion-vision-host/crop_thumbs"))
COLUMNS = {"body": 5, "face": 6}
QUERY = text("SELECT crop_id, camera_id, observed_at, individual_id, face_thumb_ref, embedding, face_embedding "
             "FROM vision_crop_observation WHERE crop_id = ANY(:ids)")

# desired_exemplars leaves out the answers to "Is this X?" cards (confirm_no and friends), which live only here.
CARD_ANSWERS = text("SELECT person_label, crop_id, polarity FROM vision_person_exemplar "
                    "WHERE revoked_at IS NULL AND NOT (source = ANY(:s))")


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


def main() -> int:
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
    with create_engine(os.environ["DSN"]).connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        person, two_names = album_people(labels(conn, tz), pm.not_a_person_names(conn))
        ids = list(person)
        for i in range(0, len(ids), 1000):
            rows += conn.execute(QUERY, {"ids": ids[i:i + 1000]}).fetchall()
    if not rows:
        print("no labelled crops")
        return 2
    code = {name: i for i, name in enumerate(sorted(set(person.values())))}
    meta = [{"p": code[person[r[0]]], "cam": r[1], "day": r[2].astimezone(tz).date().isoformat(), "ind": r[3],
             "fref": bool(r[4]), "fthumb": face_file(r[4], files)} for r in rows]
    np.savez(out / "vec.npz", **{k: _stack(rows, c) for k, c in COLUMNS.items()})
    (out / "meta.json").write_text(json.dumps({"meta": meta}))
    found, lost = (sum(m["fref"] and (m["fthumb"] is None) is gone for m in meta) for gone in (False, True))
    print(f"{len(meta)} crops, {len(code)} people, {found} face pictures; {two_names} crops dropped for carrying two names; "
          f"{lost} face pictures named in the database but not on disk")
    if lost and not found:
        print(f"none of the named pictures are under {THUMBS}: wrong folder")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
