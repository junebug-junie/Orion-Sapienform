"""Do a visit's faces name the right person? Read-only; prints counts, never names.

    nice python services/orion-sql-writer/evals/run_visit_face_eval.py --dsn "$POSTGRES_URI" [--sweep]

A visit here is one named group of labelled face pictures on one camera on one local day (at least
MIN_FACES of them). Each is asked the live question, "is this the person the prior names?", against the
album with EVERY picture of that day left out, so a same-day look cannot answer for itself. Some of a
person's other days sit in the same group because the live system already matched them, partly with this
same face model. ``--ungrouped`` leaves those out too: the harsher count. Both are worth reading.

* own visits:     right = fits, wrong = misfit
* other people:   right = misfit, wrong = fits (they would be called that person)
* unnamed groups: passers-by at the outdoor cameras, same reading as other people
* laptop now:     faces nobody labelled. NOT truth. Shown apart, never used to pick a bar.

``--rooms`` replays the live reading instead: every visit of the last 30 days at the room cameras, minute by
minute, with the pictures of that day left out. How many visits have enough faces, how long each verdict
stood, how often it changed. Nobody labelled those minutes, so it says how OFTEN, not how RIGHT.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve()
for p in (HERE.parents[1], HERE.parents[3]):
    sys.path.insert(0, str(p))

from app import visit_faces as vf  # noqa: E402
from app.vision_person_model import PEOPLE_KINDS, Crop, unit  # noqa: E402
from orion.vision.room_visit import LOOK  # noqa: E402

UNNAMED_SQL = """
SELECT c.crop_id, c.individual_id, c.observed_at, c.stream_id, c.face_embedding FROM vision_crop_observation c
LEFT JOIN vision_individual i ON i.individual_id = c.individual_id
WHERE c.face_embedding IS NOT NULL AND c.individual_id IS NOT NULL AND i.label IS NULL AND c.stream_id = ANY(:st)
  AND NOT EXISTS (SELECT 1 FROM vision_person_exemplar e WHERE e.crop_id = c.crop_id AND e.revoked_at IS NULL)
ORDER BY c.observed_at DESC LIMIT 5000
"""
STREAMS_SQL = "SELECT crop_id, stream_id FROM vision_crop_observation WHERE crop_id = ANY(:i)"
LAPTOP_SQL = """
SELECT crop_id, observed_at, face_embedding FROM vision_crop_observation
WHERE stream_id = :s AND face_embedding IS NOT NULL ORDER BY observed_at DESC LIMIT 3000
"""


def held_out(album, day, groups=frozenset()):
    """The album without that day, and without the pictures the live system already grouped with the visit."""
    out = {}
    for person, sides in album.items():
        kept = {pol: [c for c in cs if c.day != day and c.cluster not in groups] for pol, cs in sides.items()}
        if kept.get(1):
            out[person] = kept
    return out


ROOM_VISITS_SQL = """
SELECT stream_id, started_at, COALESCE(ended_at, last_seen_at) AS ended_at FROM vision_office_session
WHERE stream_id = ANY(:st) AND started_at >= now() - interval '30 days' ORDER BY started_at
"""
ROOM_FACES_SQL = """
SELECT crop_id, observed_at, face_embedding FROM vision_crop_observation
WHERE stream_id = :s AND observed_at >= :lo AND observed_at <= :hi AND face_embedding IS NOT NULL AND label = ANY(:k)
ORDER BY observed_at DESC
"""


def spread(faces):
    """The same thinning as VISIT_FACES_SQL."""
    return faces[:: max(1, -(-len(faces) // vf.MAX_FACES))][: vf.MAX_FACES]


def rooms(conn, album, person, tz, streams) -> None:
    from sqlalchemy import text

    out = defaultdict(Counter)
    for stream, start, end in conn.execute(text(ROOM_VISITS_SQL), {"st": streams}).fetchall():
        end = min(end, datetime.now(timezone.utc))
        rows = [(at, Crop(cid, vf.VISIT_CLUSTER, "", {vf.FACE: unit(v)}, stream)) for cid, at, v in conn.execute(
            text(ROOM_FACES_SQL), {"s": stream, "lo": start - timedelta(minutes=1), "hi": end, "k": list(PEOPLE_KINDS)})]
        kept = held_out(album, start.astimezone(tz).date().isoformat())
        c, last, full_at, t = out[stream], None, None, start + timedelta(minutes=1)
        c["visits"] += 1
        c["3+ faces"] += len(rows) >= vf.MIN_FACES
        c["8+ faces"] += len(rows) >= vf.MISFIT_MIN_FACES
        whole = vf.read_visit(spread([f for _, f in rows]), person, kept).verdict
        c[f"visit {whole}"] += 1
        while t <= end + timedelta(minutes=1):
            now = [f for at, f in rows if t - LOOK <= at <= t]
            newest = [f for at, f in rows if t - vf.NEWEST <= at <= t]
            if len(newest) < vf.MIN_FACES:
                newest = [f for at, f in rows if t - vf.NEWEST_MAX <= at <= t]
            read = vf.read_now(spread(now), spread(newest), person, kept,
                               held=last == vf.FITS and full_at is not None and t - full_at <= vf.HOLD_FOR)
            full_at = t if read.full else full_at
            c[f"min {read.verdict}"] += 1
            c["changes"] += last is not None and last != read.verdict
            last, t = read.verdict, t + timedelta(minutes=1)
    cols = ["visits", "3+ faces", "8+ faces", "visit fits", "visit unsure", "visit misfit", "min fits", "min unsure",
            "min misfit", "changes"]
    print("room cameras, last 30 days (min = minutes a verdict stood; misfit counts only with one person in view)")
    print(f"{'camera':<8}" + "".join(f"{c:>14}" for c in cols))
    for stream in streams:
        print(f"{stream:<8}" + "".join(f"{out[stream][c]:>14}" for c in cols))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--person", default="Juniper")
    ap.add_argument("--laptop-stream", default="carbon")
    ap.add_argument("--tz", default="America/Denver")
    ap.add_argument("--ungrouped", action="store_true", help="also leave out pictures already grouped with the visit")
    ap.add_argument("--sweep", action="store_true", help="also print other bars")
    ap.add_argument("--rooms", action="store_true", help="replay the last 30 days at the room cameras")
    a = ap.parse_args()
    from sqlalchemy import create_engine, text

    tz = ZoneInfo(a.tz)
    eng = create_engine(a.dsn, connect_args={"options": "-c default_transaction_read_only=on -c statement_timeout=60000"})
    with eng.connect() as conn:
        album = vf.load_face_album(conn, tz)
        if a.rooms:
            rooms(conn, album, a.person, tz, ["cam0", a.laptop_stream])
            return 0
        ids = [c.crop_id for s in album.values() for c in s.get(1, [])]
        stream = dict(conn.execute(text(STREAMS_SQL), {"i": ids}).fetchall())
        unnamed = conn.execute(text(UNNAMED_SQL), {"st": ["doorbell", "walkway", "cam0"]}).fetchall()
        laptop = conn.execute(text(LAPTOP_SQL), {"s": a.laptop_stream}).fetchall()
    who = a.person.casefold()
    visits = []  # (kind, camera, faces, score, lead)
    groups = defaultdict(list)
    for person, sides in album.items():
        for c in sides.get(1, []):
            groups[(person, c.day, stream.get(c.crop_id, "?"))].append(c)
    for (person, day, cam), cs in groups.items():
        if len(cs) < vf.MIN_FACES:
            continue
        drop = {c.cluster for c in cs} if a.ungrouped else frozenset()
        s, lead = vf.scores(cs[: vf.MAX_FACES], a.person, held_out(album, day, drop))
        visits.append(("own" if person.casefold() == who else "other", cam, min(len(cs), vf.MAX_FACES), s, lead))
    ug = defaultdict(list)
    for cid, iid, at, cam, v in unnamed:
        day = at.astimezone(tz).date().isoformat()
        ug[(iid, day, cam)].append(Crop(cid, vf.VISIT_CLUSTER, day, {vf.FACE: unit(v)}, cam))
    for (_, day, cam), cs in ug.items():
        if len(cs) >= vf.MIN_FACES:
            visits.append(("unnamed", cam, min(len(cs), vf.MAX_FACES), *vf.scores(cs[: vf.MAX_FACES], a.person, held_out(album, day))))
    lg = defaultdict(list)
    for cid, at, v in laptop:
        lg[int(at.timestamp() // 600)].append(Crop(cid, vf.VISIT_CLUSTER, "", {vf.FACE: unit(v)}, a.laptop_stream))
    lap = [("laptop", a.laptop_stream, min(len(cs), vf.MAX_FACES), *vf.scores(cs[: vf.MAX_FACES], a.person, album)) for cs in lg.values()
           if len(cs) >= vf.MIN_FACES]

    def table(rows, fits_at, misfit_below):
        out = defaultdict(Counter)
        for kind, cam, n, s, lead in rows:
            out[(kind, cam)][vf.judge(s, lead, n, fits_at=fits_at, misfit_below=misfit_below)] += 1
            # Labelled visits hold few faces. The same reading as if each had enough of them to say "not her".
            enough = vf.judge(s, lead, max(n, vf.MISFIT_MIN_FACES), fits_at=fits_at, misfit_below=misfit_below)
            out[(kind, cam)]["misfit_if_enough"] += enough == vf.MISFIT
        return out

    mine = album.get(vf._person_key(album, a.person) or "", {})
    print(f"album faces: {len(mine.get(1, []))} yes, {len(mine.get(-1, []))} refused; "
          f"{sum(len(s.get(1, [])) >= vf.MIN_ALBUM_FACES for s in album.values()) - 1} other people compared")
    print(f"bars: fits >= {vf.FITS_AT}, misfit < {vf.MISFIT_BELOW} or behind by {vf.MISFIT_LEAD}, at least {vf.MIN_FACES} faces ({vf.MISFIT_MIN_FACES} for misfit)")
    print(f"{'group':<9}{'camera':<10}{'fits':>6}{'unsure':>8}{'misfit':>8}{'(if enough faces)':>19}")
    for (kind, cam), c in sorted(table(visits + lap, vf.FITS_AT, vf.MISFIT_BELOW).items()):
        print(f"{kind:<9}{cam:<10}{c['fits']:>6}{c['unsure']:>8}{c['misfit']:>8}{c['misfit_if_enough']:>19}")
    if a.sweep:
        for kind in ("own", "other", "unnamed", "laptop"):
            v = sorted(((round(s, 3), None if ld is None else round(ld, 3), n, cam) for k, cam, n, s, ld in visits + lap
                        if k == kind and s is not None), key=lambda r: r[0])
            print(kind, v)
        for f in (0.5, 0.55, 0.6, 0.65, 0.7):
            for m in (0.35, 0.4, 0.45, 0.5):
                t = defaultdict(Counter)
                for (kind, _), c in table(visits + lap, f, m).items():
                    t[kind].update(c)
                print(f"fits>={f} misfit<{m}", {k: (c["fits"], c["unsure"], c["misfit"]) for k, c in sorted(t.items())})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
