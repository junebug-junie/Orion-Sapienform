"""One belief per person per camera visit: who was it, by their face, against everybody Juniper has labelled.

Design: docs/superpowers/specs/2026-12-24-recognize-anyone-build-contract.md

* A pass outdoors (``vision_motion_story``, one moving person) is one belief. A face seen anywhere in the pass names all of it.
* A room visit (``vision_office_session``) can hold several people: its faces are split into people first. Two faces in one
  frame are never the same person.
* The answer: ``known`` (over the bar and clearly ahead of everybody else), ``familiar`` (nobody labelled, but the same face
  as an unnamed visit on another day), ``new`` (a readable face like nobody's), ``unclear`` (anything else). No face, no name.

Clothes are not a clue here. Measured 2026-12-24 on 1,320 labelled visits: the closest same-day body match in the
strongest quarter (0.93 or more) is the wrong person 112 times in 330, and OSNet's strongest tenth 48 times in 133
(evals/face_model_trial/outfit.py).

Every belief is ``shadow`` until ``orion/vision/belief_gate.py`` says that clue has passed at that camera, counted from
Juniper's own checks. The gate is asked again each pass, for visits decided in that pass. A name that is no person row stays
silent too: the check that keeps private names off GitHub reads that table.

A silent belief nobody checked is decided again when the albums have grown (``album_version``), for LOOKBACK days. So a new
label, a backfill or an answer in the sitting also names visits from before it. A belief that was told or checked stays.

A picture that joined a group after Juniper named the group is a guess of the matcher, not her word. It teaches a face only when it looks
like that person's other pictures (``build_album``).
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from orion.vision import belief_gate
from orion.vision.belief_gate import CHECKS_SQL, gate, under_kept_names

logger = logging.getLogger("sql-writer.vision_belief")

MODEL_VERSION = "face-belief-v2"      # v1 (to 2026-12-30) also named from one small face
KNOWN, FAMILIAR, NEW, UNCLEAR = "known", "familiar", "new", "unclear"
FACE, FACE_ENLARGED = "face", "face_enlarged"
# Named from saved copies of old pictures (the backfill), not from what a camera sees live. A clue of its own that no sitting picks,
# so a live camera can never pass on them.
FACE_SAVED = "face_saved"
# On labelled visits, other days only (2026-12-24, evals/face_model_trial): at 0.50 with a lead of 0.05 it names 27 of 102 right,
# 1 wrong, and 1 of 124 when the person's own album is hidden. At 0.45: 45 right, 2 wrong, 4 of 124.
KNOWN_AT, KNOWN_LEAD = 0.50, 0.05
# Fewer faces than FEW, all of them smaller than FEW_MIN_PX, never give a name, however alike. Juniper's first two sittings: 2 of 18
# names wrong, both from one face of 25 and 27 px. Replayed on every labelled face (evals/face_model_trial/few_small_faces.py): one
# live face under 60 px named 1 right and 3 wrong of 30; larger ones and longer visits, none wrong.
FEW, FEW_MIN_PX = 3, 60.0
NEW_BELOW = 0.30          # under this it looks like nobody labelled
SAME_FACE_AT = 0.50       # an unnamed visit on another day with this much the same face
TOP_K = 3
MIN_ALBUM_FACES = 3
MIN_FACE_PROB = 0.80      # below it the finder's "faces" outdoors were hands and bags
SAVED_MIN_PX = 60         # a saved copy of a smaller face was never shown to agree with a live one
SPLIT_AT = 0.35           # two groups of faces in one room visit closer than this are one person
MIN_ROOM_FACES = 3        # a face or two in an hour is a blur or a picture on a screen
MAX_ROOM_FACES = 400      # spread over the visit
FAMILIAR_DAYS = 60
LOOKBACK = timedelta(days=14)
BATCH = 100               # of each kind per pass, newest first: the pass shares its loop with everything else about people
TOLD_WITHIN = timedelta(minutes=60)   # a name is told for this long (orion/situational/face_names.py NAMES_FOR); later it was never said

ENLARGED, SAVED = "headx3", "savedcopy"


@dataclass(frozen=True)
class Face:
    crop_id: str
    at: datetime
    vec: np.ndarray       # unit length
    px: float
    prob: float
    recipe: str = ""      # the middle part of adaface_model_id


@dataclass
class Album:
    """person -> face vectors, and the pictures Juniper said are not that person."""

    faces: Dict[str, List[Face]] = field(default_factory=dict)
    refused: Dict[str, List[Face]] = field(default_factory=dict)
    left_out: Dict[str, int] = field(default_factory=dict)      # guesses whose face did not agree (build_album)


@dataclass(frozen=True)
class Belief:
    answer: str
    person: Optional[str] = None
    clue: Optional[str] = None
    scores: Mapping[str, Any] = field(default_factory=dict)


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def usable(f: Face) -> bool:
    return f.prob >= MIN_FACE_PROB and (SAVED not in f.recipe or f.px >= SAVED_MIN_PX)


def split_people(faces: Sequence[Face], at: float = SPLIT_AT) -> List[List[Face]]:
    """Average-link grouping, largest group first. Two faces with the same moment were in one frame: never one person."""
    n = len(faces)
    if n == 0:
        return []
    sim = np.stack([f.vec for f in faces])
    sim = sim @ sim.T
    apart = np.array([[i != j and faces[i].at == faces[j].at for j in range(n)] for i in range(n)])
    sim[apart] = -np.inf
    np.fill_diagonal(sim, -np.inf)
    size, groups = np.ones(n), [[i] for i in range(n)]
    while True:
        i, j = divmod(int(sim.argmax()), n)
        if not sim[i, j] >= at:
            break
        # -inf in either row stays -inf: a group keeps every "not the same person" of its members
        row = (size[i] * sim[i] + size[j] * sim[j]) / (size[i] + size[j])
        row[i] = -np.inf
        sim[i], sim[:, i] = row, row
        sim[j], sim[:, j] = -np.inf, -np.inf
        size[i] += size[j]
        groups[i] += groups[j]
        groups[j] = []
    return sorted(([faces[k] for k in sorted(g)] for g in groups if g), key=lambda g: (-len(g), g[0].at))


def _top(vec: np.ndarray, faces: Sequence[Face], k: int) -> float:
    return float(np.mean(sorted((float(f.vec @ vec) for f in faces), reverse=True)[:k]))


def score_people(faces: Sequence[Face], album: Album) -> List[Tuple[str, float]]:
    """(person, mean of the best TOP_K cosines), best first. The visit's own pictures are left out of the album, and a person
    whose refused picture is closer than their own pictures is left out altogether."""
    mean, own = unit(np.mean([f.vec for f in faces], axis=0)), {f.crop_id for f in faces}
    out = []
    for person, pics in album.faces.items():
        pics = [f for f in pics if f.crop_id not in own]
        if len(pics) < MIN_ALBUM_FACES:
            continue
        s = _top(mean, pics, TOP_K)
        no = album.refused.get(person)
        if no and _top(mean, no, 1) > s:
            continue
        out.append((person, s))
    return sorted(out, key=lambda x: -x[1])


def decide(faces: Sequence[Face], album: Album, unnamed: Sequence[Tuple[Any, np.ndarray]] = (), day: Any = None) -> Belief:
    """``unnamed``: (local day, mean face) of earlier visits nobody could name."""
    if not faces:
        return Belief(UNCLEAR, scores={"why": "no readable face"})
    ranked = score_people(faces, album)
    if not ranked:
        return Belief(UNCLEAR, scores={"why": "no album to compare with"})
    clue = (FACE_SAVED if any(SAVED in f.recipe for f in faces) else
            FACE_ENLARGED if all(ENLARGED in f.recipe for f in faces) else FACE)
    (person, best), second = ranked[0], ranked[1][1] if len(ranked) > 1 else 0.0
    scores = {"best": round(best, 3), "lead": round(best - second, 3), "faces": len(faces), "nearest": person,
              "face_px": round(float(np.median([f.px for f in faces])), 1)}
    if best >= KNOWN_AT and best - second >= KNOWN_LEAD:
        if len(faces) < FEW and max(f.px for f in faces) < FEW_MIN_PX:
            return Belief(UNCLEAR, scores={**scores, "why": "looks like somebody known, but one or two small faces are not enough for a name"})
        return Belief(KNOWN, person, clue, scores=scores)
    if best >= NEW_BELOW:
        return Belief(UNCLEAR, scores={**scores, "why": "too close to somebody known to call it new, not close enough to name"})
    mean = unit(np.mean([f.vec for f in faces], axis=0))
    days = {d for d, v in unnamed if d != day and float(v @ mean) >= SAME_FACE_AT}
    if days:
        return Belief(FAMILIAR, clue=clue, scores={**scores, "other_days": len(days)})
    return Belief(NEW, clue=clue, scores=scores)


# ---------------------------------------------------------------- the database

_FACE_COLUMNS = "c.crop_id, c.observed_at, c.adaface_embedding, c.adaface_face_px, c.adaface_face_prob, split_part(c.adaface_model_id, ':', 2)"
_HAS_FACE = "c.adaface_embedding IS NOT NULL"


def _face(row: Sequence[Any]) -> Face:
    return Face(row[0], row[1], unit(np.asarray(row[2], dtype=np.float32)), float(row[3] or 0), float(row[4] or 0), row[5] or "")


def kept_names(conn) -> Dict[str, str]:
    """belief_gate.kept_names from the person table. Two names of one person would tie, and every visit of theirs would be unclear."""
    from sqlalchemy import text

    if conn.execute(text("SELECT to_regclass('person') IS NULL")).scalar():
        return {}
    return belief_gate.kept_names(tuple(r) for r in conn.execute(text(belief_gate.PEOPLE_SQL)))


def load_album(conn, not_people: FrozenSet[str]) -> Album:
    """Juniper's labelled pictures that have a face vector (``build_album``)."""
    from sqlalchemy import text

    # A guess: nobody said who this is. The picture joined a group after she had named the group.
    rows = conn.execute(text(f"SELECT e.person_label, e.polarity, coalesce(e.source = 'cluster_label' AND c.observed_at > i.labeled_at, false), "
                             f"{_FACE_COLUMNS} FROM vision_person_exemplar e JOIN vision_crop_observation c USING (crop_id) "
                             "LEFT JOIN vision_individual i ON i.individual_id = c.individual_id "
                             f"WHERE e.revoked_at IS NULL AND {_HAS_FACE}")).fetchall()
    return build_album(rows, kept_names(conn), not_people)


def build_album(rows: Sequence[Sequence[Any]], kept: Mapping[str, str], not_people: FrozenSet[str]) -> Album:
    """Rows: label, polarity, guess, then _FACE_COLUMNS, in any order. A picture under two names, or refused for its name, teaches
    nobody. One that is only a guess teaches when its face agrees with that person's other pictures, and those hold no guess."""
    from app.vision_person_model import canonical_names

    names = canonical_names(r[0] for r in rows)
    said: Dict[str, Dict[int, Dict[str, str]]] = defaultdict(lambda: {1: {}, -1: {}})     # crop -> yes / no -> label as written -> person
    vouched: Dict[str, set] = defaultdict(set)           # crop -> people with a yes that is no guess
    face: Dict[str, Face] = {}
    for label, polarity, guess, *rest in rows:
        written = label.strip().casefold()
        label = kept.get(written, label.strip())
        key = label.casefold()
        if key not in not_people:
            said[rest[0]][int(polarity)][written] = names.get(key, label)
            if polarity == 1 and not guess:
                vouched[rest[0]].add(names.get(key, label))
            face[rest[0]] = _face(rest)
    album, guesses = Album(), defaultdict(list)
    for crop_id, by in said.items():
        f = face[crop_id]
        if not usable(f):
            continue
        # "Not Annie, it was Ana", and later she merged the two: the no is about a name, not about the person.
        no = {p for w, p in by[-1].items() if w in by[1] or p not in by[1].values()}
        yes = set(by[1].values()) - no          # "not Ana, it was Bo": the group it sat in still says Ana
        if len(yes) == 1:
            person = next(iter(yes))
            (album.faces.setdefault(person, []) if person in vouched[crop_id] else guesses[person]).append(f)
        for person in no:
            album.refused.setdefault(person, []).append(f)
    for person, pics in guesses.items():
        seed = album.faces.get(person, [])
        # One picture of hers is enough: most of them are from another camera. Live 2026-12-29, somebody else's picture passes 7 times in
        # 1,372 (4 with the mean of three, which took two names away that she had called right).
        agree = [f for f in pics if seed and _top(f.vec, seed, 1) >= SAME_FACE_AT]
        if agree:
            album.faces[person] = seed + agree
        if len(agree) < len(pics):
            album.left_out[person] = len(pics) - len(agree)
    return album


def album_version(album: Album, kept: Mapping[str, str]) -> str:
    """Changes when somebody gets an album, when one doubles or halves, when a refused picture is added for somebody, when guesses are left
    out of one, or two names become one: not with every new picture, or every past visit would be decided again all day."""
    size = sorted([(p.casefold(), 1, len(f).bit_length()) for p, f in album.faces.items() if len(f) >= MIN_ALBUM_FACES]
                  + [(p.casefold(), -1, len(f).bit_length()) for p, f in album.refused.items()]
                  + [(p.casefold(), 0, n.bit_length()) for p, n in album.left_out.items()])
    return hashlib.md5(json.dumps([size, sorted(kept.items())]).encode()).hexdigest()[:12]


_unreadable: set = set()      # tables already said to be missing or closed, until they can be read


def may_read(conn, *tables: str) -> bool:
    """Are these tables there, and may this login read them? A no is logged once: asking them anyway would stop the whole pass."""
    from sqlalchemy import text

    no = [t for t in tables if not conn.execute(text(
        "SELECT coalesce(has_table_privilege(to_regclass(:t), 'SELECT'), false)"), {"t": t}).scalar()]
    if set(no) - _unreadable:
        logger.warning("sitting_tables_not_read missing_or_no_access=%s", ",".join(no))
    _unreadable.difference_update(tables)
    _unreadable.update(no)
    return not no


def _with_who_cards(conn, sql: str) -> str:
    """A "Who is this?" card (vision_who_card) holds a belief as a check does: what Juniper was asked about is not decided again.
    Its table may not be there yet."""
    if not may_read(conn, "vision_who_card"):
        return sql
    return sql.replace("FROM vision_belief_check k", "FROM (SELECT belief_id FROM vision_belief_check UNION ALL SELECT belief_id FROM vision_who_card) k")


@dataclass(frozen=True)
class Visit:
    visit_id: str
    kind: str             # 'story' | 'room'
    stream: str
    start: datetime
    end: datetime
    crop_ids: Tuple[str, ...] = ()


# A visit is decided again while it is young: a room visit grows, and a late picture can still join a pass. Later only when the
# albums changed, and never once it was told or picked for a sitting (vision_belief_check, or vision_who_card: _with_who_cards). The Hub picks only visits that are over (sitting_routes.py).
_SETTLED = """EXISTS (SELECT 1 FROM vision_visit_belief b WHERE b.visit_id = {visit}
                  AND ((b.model_version = :model AND b.decided_at > {end} + interval '30 minutes'
                        AND (NOT b.shadow OR b.clues->>'album' = :album))
                       OR EXISTS (SELECT 1 FROM vision_belief_check k WHERE k.belief_id = b.belief_id)))"""
_STORIES_SQL = f"""
SELECT s.story_id, s.stream_id, s.started_at, s.ended_at, s.crop_ids FROM vision_motion_story s
WHERE s.kind = 'person' AND s.ended_at > :since
  AND EXISTS (SELECT 1 FROM vision_crop_observation c WHERE c.crop_id = ANY(s.crop_ids) AND c.adaface_embedding IS NOT NULL)
  AND NOT {_SETTLED.format(visit="s.story_id", end="s.ended_at")}
ORDER BY s.ended_at DESC LIMIT :batch"""
_ROOMS_SQL = f"""
SELECT o.session_id, o.stream_id, o.started_at, coalesce(o.ended_at, o.last_seen_at) FROM vision_office_session o
WHERE coalesce(o.ended_at, o.last_seen_at) > :since
  AND EXISTS (SELECT 1 FROM vision_crop_observation c WHERE c.stream_id = o.stream_id AND c.label = 'person'
              AND c.observed_at BETWEEN o.started_at AND coalesce(o.ended_at, o.last_seen_at) AND c.adaface_embedding IS NOT NULL)
  AND NOT {_SETTLED.format(visit="o.session_id", end="coalesce(o.ended_at, o.last_seen_at)")}
ORDER BY o.started_at DESC LIMIT :batch"""


def visits_to_decide(conn, now: datetime, lookback: timedelta, album: str) -> List[Visit]:
    from sqlalchemy import text

    args = {"since": now - lookback, "model": MODEL_VERSION, "batch": BATCH, "album": album}
    stories, rooms = _with_who_cards(conn, _STORIES_SQL), _with_who_cards(conn, _ROOMS_SQL)
    return ([Visit(r[0], "story", r[1], r[2], r[3], tuple(r[4] or ())) for r in conn.execute(text(stories), args)]
            + [Visit(r[0], "room", r[1], r[2], r[3]) for r in conn.execute(text(rooms), args)])


def visit_people(conn, v: Visit) -> List[List[Face]]:
    """The visit's usable faces, one list per person. Always at least one list for a pass, even an empty one."""
    from sqlalchemy import text

    if v.kind == "story":
        rows = conn.execute(text(f"SELECT {_FACE_COLUMNS} FROM vision_crop_observation c WHERE c.crop_id = ANY(:ids) AND {_HAS_FACE} "
                                 "ORDER BY c.observed_at"), {"ids": list(v.crop_ids)}).fetchall()
        # a plain look, an enlarged one and a saved copy are different recipes with bars of their own: never averaged together
        faces = [f for f in map(_face, rows) if usable(f)]
        live = [f for f in faces if SAVED not in f.recipe]
        return [[f for f in live if ENLARGED not in f.recipe] or live or faces]
    rows = conn.execute(text(f"SELECT {_FACE_COLUMNS} FROM vision_crop_observation c WHERE c.stream_id = :s AND c.label = 'person' "
                             f"AND c.observed_at BETWEEN :lo AND :hi AND {_HAS_FACE} ORDER BY c.observed_at, c.crop_id"),
                        {"s": v.stream, "lo": v.start, "hi": v.end}).fetchall()
    plain = [f for f in map(_face, rows) if usable(f) and ENLARGED not in f.recipe]
    for faces in ([f for f in plain if SAVED not in f.recipe], [f for f in plain if SAVED in f.recipe]):
        if len(faces) > MAX_ROOM_FACES:
            faces = [faces[int(i)] for i in np.linspace(0, len(faces) - 1, MAX_ROOM_FACES)]
        people = [g for g in split_people(faces) if len(g) >= MIN_ROOM_FACES]
        if people:
            return people
    return [[]]


def unnamed_faces(conn, now: datetime, tz) -> List[Tuple[str, Any, np.ndarray]]:
    """(visit id, local day, mean face) of recent visits with a readable face and no name."""
    from sqlalchemy import text

    rows = conn.execute(text(
        f"SELECT b.belief_id, b.visit_id, b.started_at, {_FACE_COLUMNS} FROM vision_visit_belief b "
        "JOIN vision_crop_observation c ON c.crop_id = ANY(b.crop_ids) "
        f"WHERE b.answer_kind IN ('new', 'familiar') AND b.revoked_at IS NULL AND b.started_at > :since AND {_HAS_FACE}"),
        {"since": now - timedelta(days=FAMILIAR_DAYS)}).fetchall()
    by: Dict[str, list] = defaultdict(list)
    for belief_id, visit_id, started, *face in rows:
        by[belief_id].append((visit_id, started, _face(face).vec))
    return [(g[0][0], g[0][1].astimezone(tz).date(), unit(np.mean([x[2] for x in g], axis=0))) for g in by.values()]


_UPSERT = """
INSERT INTO vision_visit_belief (belief_id, visit_id, visit_kind, stream_id, crop_ids, faces, answer_kind, person_label,
    top_clue, clues, model_version, shadow, started_at, ended_at, decided_at)
VALUES (:id, :visit, :kind, :stream, :crops, :faces, :answer, :person, :clue, CAST(:clues AS jsonb), :model, :shadow,
    :start, :end, :now)
ON CONFLICT (belief_id) DO UPDATE SET crop_ids = EXCLUDED.crop_ids, faces = EXCLUDED.faces, answer_kind = EXCLUDED.answer_kind,
    person_label = EXCLUDED.person_label, top_clue = EXCLUDED.top_clue, clues = EXCLUDED.clues,
    model_version = EXCLUDED.model_version,
    -- a name that was told stays told, however late the visit is decided again
    shadow = EXCLUDED.shadow AND (vision_visit_belief.shadow OR vision_visit_belief.person_label IS DISTINCT FROM EXCLUDED.person_label),
    started_at = EXCLUDED.started_at, ended_at = EXCLUDED.ended_at,
    decided_at = EXCLUDED.decided_at, revoked_at = NULL
WHERE NOT EXISTS (SELECT 1 FROM vision_belief_check k WHERE k.belief_id = vision_visit_belief.belief_id)"""


def person_names(conn) -> FrozenSet[str]:
    """Every name in the person table, casefolded. Without the table: none, so nothing is told."""
    from sqlalchemy import text

    if conn.execute(text("SELECT to_regclass('person') IS NULL")).scalar():
        return frozenset()
    return frozenset(belief_gate.person_key(r[1]) for r in conn.execute(text(belief_gate.PEOPLE_SQL)))


def write_visit(conn, v: Visit, beliefs: Sequence[Tuple[Sequence[Face], Belief]], may_speak: FrozenSet[Tuple[str, str]], now: datetime,
                album: str = "", people: FrozenSet[str] = frozenset()) -> None:
    """A belief Juniper was shown is never changed under her: the row she checked is the row that was decided."""
    from sqlalchemy import text

    ids, upsert = [], _with_who_cards(conn, _UPSERT)
    for n, (faces, b) in enumerate(beliefs):
        ids.append(f"{v.visit_id}#{n}")
        conn.execute(text(upsert), {
            "id": ids[-1], "visit": v.visit_id, "kind": v.kind, "stream": v.stream, "crops": [f.crop_id for f in faces], "faces": len(faces),
            "answer": b.answer, "person": b.person, "clue": b.clue, "clues": json.dumps({**b.scores, "album": album}),
            "model": MODEL_VERSION, "shadow": ((b.clue, v.stream) not in may_speak or v.end < now - TOLD_WITHIN
                                               or (b.person is not None and belief_gate.person_key(b.person) not in people)),
            "start": faces[0].at if faces else v.start, "end": faces[-1].at if faces else v.end, "now": now})
    conn.execute(text("UPDATE vision_visit_belief SET revoked_at = :now WHERE visit_id = :v AND NOT (belief_id = ANY(:ids)) "
                      "AND revoked_at IS NULL"), {"now": now, "v": v.visit_id, "ids": ids})


def run_beliefs(conn, now: datetime, tz, lookback: timedelta = LOOKBACK) -> Dict[str, Any]:
    from sqlalchemy import text

    from app.vision_person_model import not_a_person_names

    if not conn.execute(text("SELECT to_regclass('vision_visit_belief') IS NOT NULL")).scalar():
        return {"beliefs": "skipped: apply services/orion-sql-db/manual_migration_vision_visit_belief_v1.sql"}
    album, kept = load_album(conn, not_a_person_names(conn)), kept_names(conn)
    version = album_version(album, kept)
    visits = visits_to_decide(conn, now, lookback, version)
    if not visits:
        return {"beliefs_visits": 0}
    checks = [dict(r._mapping) for r in conn.execute(text(CHECKS_SQL), {"model": MODEL_VERSION})]
    may_speak = frozenset(k for k, g in gate(under_kept_names(checks, kept)).items() if g.passed)
    people = person_names(conn)
    unnamed = unnamed_faces(conn, now, tz)
    said: Dict[str, int] = defaultdict(int)
    for v in sorted(visits, key=lambda x: x.start):
        others = [(d, vec) for visit_id, d, vec in unnamed if visit_id != v.visit_id]
        decided = [(faces, decide(faces, album, others, v.start.astimezone(tz).date())) for faces in visit_people(conn, v)]
        write_visit(conn, v, decided, may_speak, now, version, people)
        for faces, b in decided:
            said[b.answer] += 1
            said["name_without_a_person_row"] += b.person is not None and belief_gate.person_key(b.person) not in people
            if b.answer in (NEW, FAMILIAR):
                unnamed.append((v.visit_id, v.start.astimezone(tz).date(), unit(np.mean([f.vec for f in faces], axis=0))))
    return {"beliefs_visits": len(visits), "beliefs_people_in_album": sum(len(f) >= MIN_ALBUM_FACES for f in album.faces.values()),
            "beliefs_guesses_left_out": sum(album.left_out.values()),
            "beliefs_may_speak": sorted("/".join(k) for k in may_speak), **{f"beliefs_{k}": n for k, n in sorted(said.items())}}
