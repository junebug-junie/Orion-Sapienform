#!/usr/bin/env python3
"""AdaFace vectors for saved face pictures, so the albums exist today and not in weeks (.agents/wiki/backfills.md).

    DSN=postgresql://... python3 services/orion-sql-writer/scripts/backfill_adaface_labelled.py [--scope labelled|unlabelled] [--stream walkway]
    ... --apply        # writes; without it nothing in the database changes

Which rows: person crops with a saved face picture and no AdaFace vector.
  labelled     Juniper said who it is (a vision_person_exemplar row with polarity 1 that is not revoked). She said yes to
               this on 2026-12-24, once a trial looks right.
  unlabelled   no live label speaks about the picture. Past visits for her to check. Needs its own yes from Juniper.

What it does: lists the rows, saves what is there now, reads the pictures with the camera host's own code
(services/orion-vision-host/app/adaface_shadow.py, in the orion-vision-host image, on the processor, no network), and with
--apply fills the five empty adaface_* columns. No label changes, and a row that got a live vector meanwhile is left alone.
The vector's id is MODEL_ID: a saved 160 px copy, so adaface_face_px is in pixels of that copy.

Run it on athena from the primary checkout's .venv, as orion_sql_writer (export the login as DSN, never type it as an argument).
It reads and writes CHUNK pictures at a time: a run that dies keeps the chunks it wrote, and the next run takes up the rest.
Each run has its own folder /tmp/adaface-savedcopy-<scope>-<time>/, readable by its owner only. The vectors themselves are deleted
from it at the end: the delete button for a person's pictures does not reach this folder. It holds snapshot.csv, progress.log, before_after.csv, report.md,
undo.sql. A dry run reads every picture too, so its counts are what --apply would write. About half a second a picture.

Downstream: orion-sql-writer's visit beliefs (app/vision_belief.py) read these vectors. Labelled ones join the albums. Unlabelled
ones let past visits be decided. So run labelled first. Undoing the vectors does not undo beliefs already decided from them.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
THUMBS = Path(os.environ.get("VISION_CROP_THUMB_DIR", "/mnt/telemetry/orion-vision-host/crop_thumbs"))
IMAGE = "orion-vision-host-vision-host"
WEIGHTS = "/app/models/adaface"
MODEL_ID = "adaface_ir101_webface12m:5pt-flipsum-savedcopy-v1:2ea535a43877"
CHUNK = 2_000               # about 20 minutes of pictures
MAX_ROWS = 100_000          # backfills.md: past this, stop and ask Juniper
SCOPES = ("labelled", "unlabelled")
NEEDS_YES = "The unlabelled pictures need their own yes from Juniper. Her yes to the labelled ones does not cover them."

_SAID = "EXISTS (SELECT 1 FROM vision_person_exemplar e WHERE e.crop_id = c.crop_id AND e.revoked_at IS NULL{})"
_SCOPE_SQL = {"labelled": _SAID.format(" AND e.polarity = 1"), "unlabelled": "NOT " + _SAID.format("")}
PLAN_SQL = ("SELECT c.crop_id, c.stream_id, c.observed_at, c.face_thumb_ref, c.adaface_model_id FROM vision_crop_observation c "
            "WHERE c.label = 'person' AND c.face_thumb_ref IS NOT NULL AND c.adaface_embedding IS NULL AND {} "
            "ORDER BY c.observed_at, c.crop_id")
UPDATE_SQL = ("UPDATE vision_crop_observation SET adaface_embedding = :vector, adaface_model_id = :model, adaface_norm = :norm, "
              "adaface_face_px = :px, adaface_face_prob = :prob "
              "WHERE crop_id = :crop_id AND face_thumb_ref = :ref AND adaface_embedding IS NULL")


def plan(conn, scope: str) -> list[dict]:
    from sqlalchemy import text

    return [dict(r) for r in conn.execute(text(PLAN_SQL.format(_SCOPE_SQL[scope]))).mappings()]


def picture(ref: str) -> str:
    """The file name for a stored reference (``thumb:<sha256>``; ThumbStore in orion-vision-host)."""
    return ref.split(":", 1)[1] + ".jpg"


def progress(job: Path, title: str, done: int, total: int, started: float, errors: int, anomalies: str = "none") -> None:
    rate = done / max(time.monotonic() - started, 1e-6)
    line = (f"{title} {100 * done // max(total, 1)}% eta={(total - done) / rate if rate else 0:.0f}s rows={done}/{total} "
            f"rate={rate:.1f}/s errors={errors} anomalies={anomalies}")
    with (job / "progress.log").open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


# ---------------------------------------------------------------- in the camera host's image


def embed(job: Path, thumbs: Path, model) -> list[dict]:
    """One answer per picture in <job>/pictures.json: a vector with its numbers, {"face": false}, or {"error": why}."""
    from PIL import Image

    names, out, started = json.loads((job / "pictures.json").read_text()), [], time.monotonic()
    for name in names:
        try:
            with Image.open(thumbs / name) as im:
                hit = model.embed_faces([im])[0]
            out.append({"face": False} if hit is None else {
                "vector": hit.vector, "norm": round(hit.norm, 4), "px": round(hit.face_px, 1), "prob": round(hit.face_prob, 4)})
        except Exception as exc:
            out.append({"error": f"{type(exc).__name__}: {exc}"[:200]})
        if len(out) % 25 == 0 or len(out) == len(names):
            progress(job, "read pictures", len(out), len(names), started, sum("error" in o for o in out))
    return out


def embed_main(job: Path) -> int:
    sys.path[:0] = [str(REPO / "services/orion-vision-host"), str(REPO)]
    from app.adaface_shadow import PINNED, load_adaface

    if MODEL_ID.rsplit(":", 1)[1] != PINNED["model.safetensors"][:12]:
        raise SystemExit("the camera host has other AdaFace weights than MODEL_ID says: this needs a new recipe id")
    out = embed(job, Path("/thumbs"), load_adaface(Path(WEIGHTS), "cpu"))
    (job / "vectors.json").write_text(json.dumps(out))
    return 0


def embed_in_host_image(job: Path) -> list[dict]:
    subprocess.run(["timeout", "14400", "docker", "run", "--rm", "--init", "--network", "none", "--cpus", "8", "-e", "OMP_NUM_THREADS=8",
                    "--user", f"{os.getuid()}:{os.getgid()}", "-e", "PYTHONDONTWRITEBYTECODE=1",
                    "-v", f"{REPO}:/repo:ro", "-v", f"{THUMBS}:/thumbs:ro", "-v", f"{job}:/job", "--entrypoint", "python3", IMAGE,
                    f"/repo/{HERE.relative_to(REPO)}", "--embed", "/job"], check=True)
    try:
        return json.loads((job / "vectors.json").read_text())
    finally:
        (job / "vectors.json").unlink(missing_ok=True)


# ---------------------------------------------------------------- the job


def write_csv(path: Path, header: list, rows: list) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def undo_sql(rows: list[dict]) -> str:
    """Puts back what this run found: no vector, and the model id that was there ("looked, no face")."""
    def q(v) -> str:
        return "NULL::text" if v is None else "'" + str(v).replace("'", "''") + "'"

    values = ",\n  ".join(f"({q(r['crop_id'])}, {q(r['adaface_model_id'])})" for r in rows)
    return ("UPDATE vision_crop_observation c SET adaface_embedding = NULL, adaface_norm = NULL, adaface_face_px = NULL, "
            f"adaface_face_prob = NULL, adaface_model_id = v.before\nFROM (VALUES\n  {values}\n) AS v(crop_id, before)\n"
            f"WHERE c.crop_id = v.crop_id AND c.adaface_model_id = {q(MODEL_ID)};\n")


def apply(engine, job: Path, rows: list[dict], answers: list[dict]) -> int:
    """Fill the empty columns of one chunk, in one transaction. Returns how many rows changed."""
    from sqlalchemy import text

    todo = [(r, a) for r, a in zip(rows, answers) if "vector" in a]
    changed, started = 0, time.monotonic()
    with engine.begin() as conn:
        for n, (r, a) in enumerate(todo, 1):
            changed += conn.execute(text(UPDATE_SQL), {**a, "model": MODEL_ID, "crop_id": r["crop_id"], "ref": r["face_thumb_ref"]}).rowcount
            if n % 200 == 0 or n == len(todo):
                left = n - changed
                progress(job, "write rows", n, len(todo), started, 0, f"{left} rows changed by somebody else, left alone" if left else "none")
    return changed


def run(engine, scope: str, streams: list[str], do_apply: bool, job: Path, thumbs: Path, embedder=embed_in_host_image) -> int:
    from sqlalchemy import text

    if scope == "unlabelled":
        print(NEEDS_YES, flush=True)
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        waiting = {s: plan(conn, s) for s in SCOPES}
    listed = [r for r in waiting[scope] if not streams or r["stream_id"] in streams]
    if len(listed) > MAX_ROWS:
        print(f"STOP: {len(listed)} rows, over {MAX_ROWS}. Ask Juniper (.agents/wiki/backfills.md)")
        return 2
    rows = [r for r in listed if (thumbs / picture(r["face_thumb_ref"])).is_file()]
    if listed and not rows:
        print(f"none of the {len(listed)} pictures are under {thumbs}: wrong folder (VISION_CROP_THUMB_DIR)")
        return 2
    job.mkdir(parents=True, mode=0o700)
    print(f"tail -f {job}/progress.log", flush=True)
    write_csv(job / "snapshot.csv", ["crop_id", "stream_id", "observed_at", "face_thumb_ref", "adaface_model_id"],
              [[r["crop_id"], r["stream_id"], r["observed_at"], r["face_thumb_ref"], r["adaface_model_id"]] for r in rows])
    answers, changed = [], 0
    for at in range(0, len(rows), CHUNK):
        part = rows[at:at + CHUNK]
        print(f"pictures {at + 1} to {at + len(part)} of {len(rows)}", flush=True)
        (job / "pictures.json").write_text(json.dumps([picture(r["face_thumb_ref"]) for r in part]))
        got = embedder(job)
        if len(got) != len(part):
            raise RuntimeError(f"{len(got)} answers for {len(part)} pictures")
        if any("vector" in a for a in got):
            with (job / "undo.sql").open("a") as f:
                f.write(undo_sql([r for r, a in zip(part, got) if "vector" in a]))
        changed += apply(engine, job, part, got) if do_apply else 0
        answers += [{k: v for k, v in a.items() if k != "vector"} | ({"found": True} if "vector" in a else {}) for a in got]
    found, errors = [(r, a) for r, a in zip(rows, answers) if "found" in a], sum("error" in a for a in answers)
    write_csv(job / "before_after.csv", ["crop_id", "stream_id", "before_model_id", "after_model_id", "norm", "face_px", "face_prob"],
              [[r["crop_id"], r["stream_id"], r["adaface_model_id"], MODEL_ID, a["norm"], a["px"], a["prob"]] for r, a in found])

    def per_camera(rs) -> str:
        return ", ".join(f"{cam} {n}" for cam, n in sorted(Counter(r["stream_id"] for r in rs).items())) or "none"

    unwritten = len(found) - changed
    verdict = ("DRY RUN, nothing written" if not do_apply else
               "OK" if not errors and not unwritten else "CHECK: see errors and rows left alone")
    report = [f"# AdaFace vectors for saved face pictures: {scope}", "", f"Verdict: {verdict}", "",
              "Waiting before this run, the two scopes apart:", "",
              *(f"- {s}: {len(waiting[s])} ({per_camera(waiting[s])})" for s in SCOPES), "",
              f"This run: scope {scope}, cameras {', '.join(streams) or 'all'}", "",
              f"- rows listed: {len(listed)}, picture file missing: {len(listed) - len(rows)}",
              f"- a face found: {len(found)} ({per_camera([r for r, _ in found])}), of them 60 px or more: {sum(a['px'] >= 60 for _, a in found)}",
              f"- no face found, row unchanged: {len(rows) - len(found) - errors}", f"- errors: {errors}",
              f"- rows written: {changed}" + (f", left alone because they changed meanwhile: {unwritten}" if do_apply else ""),
              f"- another pass needed: {'yes, for the errors' if errors else 'no'}", "",
              "Before and after (first 5): " + ("; ".join(
                  f"{r['crop_id']} {r['adaface_model_id'] or 'no reading'} -> {a['px']} px, length {a['norm']}" for r, a in found[:5]) or "none"),
              "", f"Undo this run: {job}/undo.sql. Undo every run of both scopes: the same statement for all rows with "
              f"adaface_model_id = '{MODEL_ID}'.", *(["", NEEDS_YES] if scope == "unlabelled" else []),
              *(["", "Errors: " + "; ".join(sorted({a["error"] for a in answers if "error" in a})[:5])] if errors else []), "",
              f"Files: {', '.join(sorted({p.name for p in job.iterdir()} | {'report.md'}))} in {job}", ""]
    (job / "report.md").write_text("\n".join(report))
    print("\n".join(report))
    return 1 if do_apply and (errors or unwritten) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scope", choices=SCOPES, default="labelled")
    ap.add_argument("--stream", action="append", default=[], help="only this camera (may be given more than once)")
    ap.add_argument("--apply", action="store_true", help="write to the database (default: dry run)")
    ap.add_argument("--embed", type=Path, help=argparse.SUPPRESS)   # this script calls itself in the camera host's image
    a = ap.parse_args(argv)
    if a.embed:
        return embed_main(a.embed)
    if not os.environ.get("DSN"):
        ap.error("set DSN to the orion_sql_writer login")
    from sqlalchemy import create_engine

    job = Path(f"/tmp/adaface-savedcopy-{a.scope}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
    return run(create_engine(os.environ["DSN"]), a.scope, a.stream, a.apply, job, THUMBS)


if __name__ == "__main__":
    raise SystemExit(main())
