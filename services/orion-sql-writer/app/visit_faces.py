"""Is the person at a room camera who the camera's prior says? Asked of their own labelled pictures.

A room camera's prior ("this is Juniper's laptop") is a habit, not a look. This module looks: it
compares the FACES of one visit, several together, with the faces in that person's album
(``vision_person_exemplar``: pictures Juniper labelled). Three answers:

* ``fits``     the faces match that person's pictures, and nobody else's match better;
* ``misfit``   the faces are clearly not that person's: the prior may not name them;
* ``unsure``   anything between, or too few faces to say. The prior's "(probably)" stands.

Only the person the prior names is ever named here. A face that looks like somebody else in the album
is never given that name: it is "someone I don't know" at most.

Nothing is enrolled or stored. The album is read from the live table each pass, so a label added or
taken back counts from the next pass. The visit's faces are averaged into one, and that one is scored
with the person model's own rule (``vision_person_model.score_cluster``: mean top-k cosine to the album,
lowered when a picture Juniper refused is closer). The person model's own accept
bar cannot be used: it is fitted against every passer-by on the street and has never armed for anyone.
Here the question is much smaller, "is it the one person who is nearly always here?".

The bars were chosen with ``evals/run_visit_face_eval.py``, on other days than the album pictures used.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Dict, List, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from app.vision_person_model import Crop, PersonModelConfig, build_album, score_cluster, unit

logger = logging.getLogger("sql-writer.visit_faces")

FACE = "face"
FITS, MISFIT, UNSURE = "fits", "misfit", "unsure"
VISIT_CLUSTER = "visit"
# Fewer faces than this say nothing (one frame can catch a blur, a photo or a person on a screen).
MIN_FACES = 3
# The faces read per stretch: at most this many, spread over it. Faces seconds apart are one look; spread,
# they are many. Bounded however long the stretch is.
MAX_FACES = 40
# "Who is here now" also asks the newest minutes alone. Somebody who has just taken the chair is a small part
# of a ten-minute average: without this the average can keep her name on a chair she left.
# With under MIN_FACES faces in NEWEST the last NEWEST_MAX is asked; with too few there, nobody has seen her lately.
NEWEST = timedelta(minutes=2)
NEWEST_MAX = timedelta(minutes=5)
NEWEST_AT = 0.55
NEWEST_LEAD = -0.10
# A verdict of "fits" is held on a slightly lower bar than it was reached on, or a lead near zero flips the
# words from one minute to the next (22 times in 190 minutes on 2026-12-23, against 14 with the hold and the
# check of the newest minutes: ``run_visit_face_eval.py --rooms``).
# Held for this long after the full bar was last reached, no longer: somebody who looks like her must not keep her name.
HOLD_AT = 0.55
HOLD_LEAD = -0.06
HOLD_FOR = timedelta(minutes=5)
# Newest album faces kept per person. The largest album had 96 in December 2026.
ALBUM_FACES_PER_PERSON = 200
# A person with fewer face pictures than this is not compared: the best of two pictures is luck.
MIN_ALBUM_FACES = 5
# On held-out days (run_visit_face_eval.py, 2026-12-23): 5 of 8 of her own visits reach FITS_AT and 1 of 45
# visits by somebody else does. In the harsher count (pictures the live system had already grouped left
# out too) none of the 8 reaches FITS_AT with a lead. In both counts none of her own is a misfit: her
# lowest score is 0.449 and nobody else ever leads her by more than 0.09. Few visits: read them so.
FITS_AT = 0.60
MISFIT_BELOW = 0.40     # like nobody we know, least of all her
MISFIT_LEAD = 0.15      # or: somebody else in the album matches this much better
# "This is not her" takes a longer look than "this is her": it may open an office card.
MISFIT_MIN_FACES = 8


@dataclass(frozen=True)
class FaceRead:
    """What the visit's faces say about one person."""

    verdict: str
    faces: int
    score: Optional[float] = None
    lead: Optional[float] = None     # over the best other person in the album
    last_at: Optional[datetime] = None
    album: int = 0                   # labelled faces of that person it was compared with
    newest: Optional[float] = None   # score of the newest minutes alone (only read for "now")
    newest_lead: Optional[float] = None   # and how far those lead the best other person
    full: bool = False               # "fits" on the full bar, not held (only read for "now")


Album = Dict[str, Dict[int, List[Crop]]]


def _person_key(album: Mapping[str, object], person: str) -> Optional[str]:
    want = person.strip().casefold()
    return next((p for p in album if p.strip().casefold() == want), None)


def judge(score: Optional[float], lead: Optional[float], faces: int, *, fits_at: float = FITS_AT,
          misfit_below: float = MISFIT_BELOW, misfit_lead: float = MISFIT_LEAD) -> str:
    if score is None or faces < MIN_FACES:
        return UNSURE
    if score >= fits_at and lead is not None and lead > 0:   # no second person to compare with: not sure
        return FITS
    if faces >= MISFIT_MIN_FACES and (score < misfit_below or (lead is not None and lead < -misfit_lead)):
        return MISFIT
    return UNSURE


def clearly_not(verdict: Optional[str], newest: Optional[float], newest_lead: Optional[float]) -> bool:
    """The newest faces are clearly somebody else's. Three are enough here, where a ``misfit`` needs eight: this
    only ever takes a claim back (a bare name, a kept "(from the face)"). It never says "someone I don't know"
    and never opens a card."""
    return (verdict == MISFIT or (newest is not None and newest < MISFIT_BELOW)
            or (newest_lead is not None and newest_lead < -MISFIT_LEAD))


def pooled(faces: Sequence[Crop]) -> List[Crop]:
    """The visit's faces as ONE face: the mean of their vectors. A blurred or turned face moves it a little;
    on held-out days this told people apart better than scoring each face and taking the median."""
    return [Crop(VISIT_CLUSTER, VISIT_CLUSTER, "", {FACE: unit(np.mean([c.vecs[FACE] for c in faces], axis=0))})]


def scores(faces: Sequence[Crop], person: str, album: Album, cfg: PersonModelConfig = PersonModelConfig()
           ) -> "tuple[Optional[float], Optional[float]]":
    """(score for ``person``, how far it leads the best other person), None where it cannot be read."""
    key = _person_key(album, person)
    if key is None or len(album[key].get(1, [])) < MIN_ALBUM_FACES:
        return None, None
    look = pooled(faces)
    mine = score_cluster(look, key, FACE, album, cfg)
    if mine is None:
        return None, None
    others = [s for p, sides in album.items() if p != key and len(sides.get(1, [])) >= MIN_ALBUM_FACES
              for s in [score_cluster(look, p, FACE, album, cfg)] if s is not None]
    return mine, (mine - max(others)) if others else None


def read_visit(faces: Sequence[Crop], person: str, album: Album, last_at: Optional[datetime] = None) -> FaceRead:
    size = len(album.get(_person_key(album, person) or "", {}).get(1, []))
    if len(faces) < MIN_FACES:
        return FaceRead(UNSURE, len(faces), last_at=last_at, album=size)
    score, lead = scores(faces, person, album)
    return FaceRead(judge(score, lead, len(faces)), len(faces), score, lead, last_at, size)


def read_now(faces: Sequence[Crop], newest: Sequence[Crop], person: str, album: Album,
             last_at: Optional[datetime] = None, held: bool = False) -> FaceRead:
    """``read_visit`` for "who is here now". ``held``: "fits" reached the full bar in the last HOLD_FOR and has
    stood since, so a small dip keeps it. ``newest``: the newest faces alone. When they are too few, or do not
    look like the person, the average of the longer stretch is about somebody who may have left: never "fits"."""
    read = read_visit(faces, person, album, last_at)
    if read.score is None or read.lead is None:
        return read
    verdict = read.verdict
    full = verdict == FITS
    if held and verdict == UNSURE and read.score >= HOLD_AT and read.lead > HOLD_LEAD:
        verdict = FITS
    score = lead = None
    if len(newest) >= MIN_FACES:
        score, lead = scores(newest, person, album)
    if verdict == FITS and (score is None or score < NEWEST_AT or lead is None or lead <= NEWEST_LEAD):
        verdict = UNSURE
    return replace(read, verdict=verdict, newest=score, newest_lead=lead, full=full and verdict == FITS)


# --------------------------------------------------------------------------- database

VISIT_FACES_SQL = """
WITH f AS (
  SELECT crop_id, observed_at, row_number() OVER (ORDER BY observed_at DESC, crop_id) AS rn, count(*) OVER () AS n
  FROM vision_crop_observation
  WHERE stream_id = :s AND observed_at >= :lo AND observed_at <= :hi AND face_embedding IS NOT NULL
    AND label = ANY(:k)
)
SELECT c.crop_id, c.observed_at, c.face_embedding FROM f JOIN vision_crop_observation c USING (crop_id)
WHERE (f.rn - 1) % GREATEST(1, CAST(ceil(f.n / CAST(:cap AS float8)) AS int)) = 0
ORDER BY c.observed_at DESC LIMIT :cap
"""

# Newest faces first, capped per person and side. Only faces: the body vectors stay in the database.
ALBUM_SQL = """
SELECT person_label, crop_id, polarity, individual_id, observed_at, face_embedding FROM (
  SELECT e.person_label, e.crop_id, e.polarity, c.individual_id, c.observed_at, c.face_embedding,
         row_number() OVER (PARTITION BY lower(btrim(e.person_label)), e.polarity ORDER BY c.observed_at DESC, c.crop_id) AS rn
  FROM (SELECT DISTINCT person_label, crop_id, polarity FROM vision_person_exemplar WHERE revoked_at IS NULL) e
  JOIN vision_crop_observation c ON c.crop_id = e.crop_id
  WHERE c.face_embedding IS NOT NULL
) t WHERE rn <= :cap
"""


def visit_faces(conn, stream: str, lo: datetime, hi: datetime) -> "tuple[List[Crop], Optional[datetime]]":
    """(at most MAX_FACES faces spread over [lo, hi], newest first; when the newest was seen)."""
    from sqlalchemy import text

    from app.vision_person_model import PEOPLE_KINDS

    rows = conn.execute(text(VISIT_FACES_SQL), {"s": stream, "lo": lo, "hi": hi,
                                               "cap": MAX_FACES, "k": list(PEOPLE_KINDS)}).fetchall()
    return ([Crop(r[0], VISIT_CLUSTER, "", {FACE: unit(r[2])}, stream) for r in rows],
            max((r[1] for r in rows), default=None))


def load_face_album(conn, tz: ZoneInfo) -> Album:
    """Everyone's labelled faces, as the person model builds an album: a picture Juniper refused as X is
    never X, names that differ only in casing are one person."""
    from sqlalchemy import text

    rows = conn.execute(text(ALBUM_SQL), {"cap": ALBUM_FACES_PER_PERSON}).fetchall()
    crops = {r[1]: Crop(r[1], r[3] or f"orphan:{r[1]}", r[4].astimezone(tz).date().isoformat(), {FACE: unit(r[5])})
             for r in rows}
    return build_album([(r[0], r[1], int(r[2])) for r in rows], crops)
