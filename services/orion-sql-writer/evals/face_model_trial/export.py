#!/usr/bin/env python3
"""Step 1 of the face model trial: labelled crops and their stored vectors -> a local bundle.

READ ONLY on the database. Writes <bundle>/meta.json and <bundle>/vec.npz. The bundle holds
picture paths and face vectors of real people: keep it on the host, never commit it. People are
stored as numbers, not names.

    DSN=postgresql://... python3 evals/face_model_trial/export.py <bundle dir>

The role in DSN must be able to read vision_crop_observation (orion_readonly has no grant on it).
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


def _stack(rows: list, col: int) -> np.ndarray:
    dim = next((len(r[col]) for r in rows if r[col] is not None), 1)
    return np.array([r[col] if r[col] is not None else [np.nan] * dim for r in rows], dtype=np.float32)


def album_people(exemplars: list, not_people: set) -> dict:
    """crop id -> person. As in the live album, a picture Juniper said is not X is never X."""
    key = lambda r: (r["person"].strip().casefold(), r["crop_id"])  # noqa: E731
    refused = {key(r) for r in exemplars if r["polarity"] == -1}
    return {r["crop_id"]: r["person"] for r in exemplars
            if r["polarity"] == 1 and key(r) not in refused and key(r)[0] not in not_people}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    tz = ZoneInfo(pm.PersonModelConfig().local_tz)
    rows: list = []
    with create_engine(os.environ["DSN"]).connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        exemplars, _ = pm.desired_exemplars(conn, tz)
        not_people = pm.not_a_person_names(conn)
        person = album_people(exemplars, not_people)
        ids = list(person)
        for i in range(0, len(ids), 1000):
            rows += conn.execute(QUERY, {"ids": ids[i:i + 1000]}).fetchall()
    if not rows:
        print("no labelled crops")
        return 2
    files = {p.stem: str(p) for p in THUMBS.rglob("*") if p.is_file()}
    code = {name: i for i, name in enumerate(sorted(set(person.values())))}
    meta = [{"p": code[person[r[0]]], "cam": r[1], "day": r[2].astimezone(tz).date().isoformat(), "ind": r[3],
             "fthumb": files.get(r[4].split(":")[-1]) if r[4] else None} for r in rows]
    np.savez(out / "vec.npz", **{k: _stack(rows, c) for k, c in COLUMNS.items()})
    (out / "meta.json").write_text(json.dumps({"meta": meta}))
    print(f"{len(meta)} crops, {len(code)} people, {sum(m['fthumb'] is not None for m in meta)} face pictures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
