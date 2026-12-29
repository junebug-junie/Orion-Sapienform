"""Delete saved pictures of people, and the numbers made from them (issue #5753).

One path for all three callers: "delete this picture", "delete everything of this person" (Hub, over
the bus) and the per-camera expiry of people nobody named (app/vision_saved_delete_loop.py).

Order, and why:

1. Take the individuals and motion locks, so no reducer writes from rows it read before the delete.
2. Work out which files go. Files are named by their content, so one still used by a crop that stays
   is left alone.
3. Ask orion-vision-host, which owns the files, to remove them; remove the story pictures this service
   owns. Any "no" stops here with every row still in place, so the same request can be sent again.
4. In ONE transaction: delete the crop rows and take their pictures and vectors out of every other
   place that holds a copy.

A receipt (``vision_saved_delete_receipt``) is written before step 3 and closed with step 4: who asked, for
what, how many, from which day to which. No receipt possible, no delete. One left at 'started' is a delete that
died part way. It lists no picture and no time of day: either would rebuild when the person was there.

Files first, rows second: the rows are the only record of which files belong to whom. Deleting them
first would leave pictures on disk that nothing can ever find again.

What is left on purpose: the person's name and facts, when a NAMED individual was seen (its visits,
with no pictures), and which answers Juniper gave. An UNNAMED individual with nothing left is removed.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import md5
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.vision_split import reanchored_body, remove_from_centroid, row_in
from app.vision_story_strip import PENDING, STORY_ID_RE, crop_key, frame_key
from orion.person_model.saved_pictures import crops_sql, individuals_sql, loose_crops_sql, unmatched_sql
from orion.schemas.vision import VisionSavedPicturesDeleteResultV1

logger = logging.getLogger("sql-writer.vision_saved_delete")

DELETED_PREFIX = "deleted:"
# The camera frames kept from a moment: this close to a deleted crop. Never a whole visit, which can last
# hours and has other people's frames in it.
CROP_SPAN = timedelta(seconds=2)
# An average is recomputed from the stored vectors up to this many; above it the deleted ones are subtracted.
RECOMPUTE_MAX = 2000
VECTOR_CHUNK = 200
STRIP_FILE_RE = re.compile(r"crop_\d+\.jpg|frame\.jpg")
# Kinds whose crops are pruned after a few days while the running average stays: a dog's group can hold
# more than its stored crops. A person's crops are kept, so no stored crop left means nothing is left.
_PEOPLE = ("person",)

# Never the vectors themselves: a group can hold tens of thousands of crops.
_COLS = ("crop_id, stream_id, observed_at, individual_id, thumb_ref, face_thumb_ref, embedding_ref, "
         "embedding IS NOT NULL AS has_body, face_embedding IS NOT NULL AS has_face")

Span = Tuple[str, datetime, datetime]


@dataclass(frozen=True)
class FilesReply:
    ok: bool
    error: Optional[str] = None
    face_frames: int = 0


# (thumbnail refs, face-frame time spans) -> what the file owner confirmed.
DeleteFiles = Callable[[Sequence[str], Sequence[Span]], FilesReply]


class Refused(Exception):
    """Nothing in the database was changed. ``str(exc)`` is the reason shown to Juniper."""


@dataclass
class Targets:
    crop_ids: List[str]
    # Individuals to empty even when nothing of theirs is stored any more.
    individuals: List[str] = field(default_factory=list)
    # Old crops that may be theirs or someone else's: left alone, and said so.
    unmatched: int = 0


@dataclass
class Plan:
    crops: List[Any]
    group: Dict[str, str]                            # deleted crop -> its individual (old crops included)
    individuals: Dict[str, Any]                      # every affected individual's row
    empty: Set[str]                                  # affected individuals with nothing left
    keep: Set[str]                                   # those an old, unmatched crop may still belong to
    survivors: Dict[str, List[Any]]                  # individual -> crop rows that stay
    body_members: Dict[str, Set[str]]                # re-anchored individuals: crops in the body average
    refs: Set[str]                                   # every picture of the deleted crops
    unlink: Set[str]                                 # those no surviving row uses
    spans: List[Span]
    stories: List[str]
    strip_files: List[Path]
    tables: Set[str]
    _gone: Dict[Any, Set[str]] = field(default_factory=dict)

    @property
    def crop_ids(self) -> List[str]:
        return [r.crop_id for r in self.crops]

    def gone_for(self, individuals: Iterable[str]) -> Set[str]:
        """The pictures these individuals must not show any more: every unlinked one, and a shared one
        unless one of their own crops that stay still has it."""
        key = frozenset(i for i in individuals if i in self.individuals)
        if key not in self._gone:
            out = set(self.unlink)
            for i in key:
                out |= self.refs - {x for r in self.survivors[i] for x in (r.thumb_ref, r.face_thumb_ref)}
            self._gone[key] = out
        return self._gone[key]


# ---------------------------------------------------------------------------
# Pure
# ---------------------------------------------------------------------------


def tombstone(ref: str) -> str:
    """What replaces a deleted picture's ref where its position matters (answered cards)."""
    return DELETED_PREFIX + md5(ref.encode()).hexdigest()[:12]


class Moments:
    """Is a camera's moment inside one of the (merged) spans?"""

    def __init__(self, spans: Sequence[Span]) -> None:
        self.by: Dict[str, Tuple[List[datetime], List[datetime]]] = {}
        for s, a, b in spans:
            starts, ends = self.by.setdefault(s, ([], []))
            starts.append(a)
            ends.append(b)

    def __contains__(self, moment: Tuple[str, datetime]) -> bool:
        starts, ends = self.by.get(moment[0], ([], []))
        k = bisect_right(starts, moment[1]) - 1
        return k >= 0 and moment[1] <= ends[k]


def merge_spans(spans: Iterable[Span]) -> List[Span]:
    out: List[Span] = []
    for stream, start, end in sorted(spans):
        if out and out[-1][0] == stream and start <= out[-1][2]:
            out[-1] = (stream, out[-1][1], max(out[-1][2], end))
        else:
            out.append((stream, start, end))
    return out


def scrub(value: Any, refs: Set[str], *, drop_vectors: bool = False) -> Any:
    """A copy of a stored JSON value without the deleted refs (each becomes its tombstone; a ``crop_id``
    becomes null) and, with ``drop_vectors``, without any body or face average."""
    if isinstance(value, str):
        return tombstone(value) if value in refs else value
    if isinstance(value, list):
        return [scrub(v, refs, drop_vectors=drop_vectors) for v in value]
    if isinstance(value, dict):
        return {(tombstone(k) if k in refs else k): (
            None if (drop_vectors and k in ("centroid", "face_centroid"))
            or (k == "crop_id" and isinstance(v, str) and v in refs)
            else scrub(v, refs, drop_vectors=drop_vectors)) for k, v in value.items()}
    return value


def _json(v: Any) -> Any:
    return json.loads(v) if isinstance(v, str) else v


def _parse_t(v: Any) -> Optional[datetime]:
    try:
        d = v if isinstance(v, datetime) else datetime.fromisoformat(str(v))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------

_OPTIONAL_TABLES = (
    "vision_person_exemplar", "vision_person_attribution", "vision_ask_picture_verdict",
    "vision_individual_split", "vision_individual_reanchor", "vision_office_session", "vision_motion_story")
RECEIPT_TABLE = "vision_saved_delete_receipt"
_NEEDS_UPDATE = _OPTIONAL_TABLES + ("vision_individual", "vision_individual_sighting", "orion_ask", RECEIPT_TABLE)


def tables_ready(conn) -> Set[str]:
    """The tables that exist. Raises Refused when this login may not change one of them: found after the
    files are gone, a missing grant would leave rows that point at nothing."""
    from sqlalchemy import text

    have = {r[0] for r in conn.execute(text(
        "SELECT t FROM unnest(CAST(:t AS text[])) t WHERE to_regclass(t) IS NOT NULL"),
        {"t": list(_NEEDS_UPDATE)}).fetchall()}
    if RECEIPT_TABLE not in have:
        raise Refused(f"missing_table:{RECEIPT_TABLE}")
    denied = [r[0] for r in conn.execute(text(
        "SELECT t FROM unnest(CAST(:t AS text[])) t WHERE NOT has_table_privilege(t, 'UPDATE')"),
        {"t": sorted(have)}).fetchall()]
    denied += [r[0] for r in conn.execute(text(
        "SELECT t FROM unnest(CAST(:t AS text[])) t WHERE NOT has_table_privilege(t, 'DELETE')"),
        {"t": ["vision_crop_observation", "vision_individual"]}).fetchall()]
    if not conn.execute(text("SELECT has_table_privilege(:t, 'INSERT')"), {"t": RECEIPT_TABLE}).scalar():
        denied.append(RECEIPT_TABLE)
    if denied:
        raise Refused("missing_grant:" + ",".join(sorted(set(denied))))
    return have


def resolve_targets(conn, scope: str, target_id: str) -> Targets:
    from sqlalchemy import text

    crops = [r[0] for r in conn.execute(text(crops_sql(scope, ":id")), {"id": target_id}).fetchall()]
    inds = [r[0] for r in conn.execute(text(individuals_sql(scope, ":id")), {"id": target_id}).fetchall()]
    if not crops and not inds:
        raise Refused("not_found")
    unmatched = conn.execute(text(unmatched_sql(scope, ":id")), {"id": target_id}).scalar() if inds else 0
    return Targets(sorted(crops), sorted(inds), int(unmatched or 0))


# Named = a label on the individual, a live link to a person, or a live example for the crop. The link is a
# second guard: the person record takes back the link of a group with no label on its next pass, so a link
# alone does not keep pictures for long. Only people: other labels are pruned
# by VISION_CROP_RETENTION_DAYS already.
# On the laptop camera (``carbon``) nobody can be named while ``asks: false`` stands in config/vision_zones.yaml:
# every label, link and example starts from a card. So there these guards spare nothing and every person
# picture goes, Juniper's own too. They matter for a camera that opens cards.
UNNAMED_EXPIRED_SQL = """
SELECT c.crop_id FROM vision_crop_observation c
LEFT JOIN vision_individual i ON i.individual_id = c.individual_id
WHERE c.stream_id = :s AND c.label = 'person' AND c.observed_at < :cut
  AND coalesce(btrim(i.label), '') = ''
  AND NOT EXISTS (SELECT 1 FROM person_link l WHERE l.source_kind = 'vision_individual'
                  AND l.source_ref = c.individual_id AND l.revoked_at IS NULL)
  -- "Not Marlow" (polarity -1) names nobody. A yes in the sitting (visit_right) is about a whole visit, everybody's pictures
  -- of that hour included, and does not lengthen the days a picture is kept.
  AND NOT EXISTS (SELECT 1 FROM vision_person_exemplar e WHERE e.crop_id = c.crop_id AND e.polarity = 1
                  AND e.revoked_at IS NULL AND e.source <> 'visit_right')
  -- An old crop with no group, taken while someone named was there, may be theirs.
  AND NOT (c.individual_id IS NULL AND EXISTS (
      SELECT 1 FROM vision_individual_sighting s JOIN vision_individual n ON n.individual_id = s.individual_id
      WHERE s.stream_id = c.stream_id AND c.observed_at BETWEEN s.started_at - interval '1 minute'
        AND s.ended_at + interval '1 minute' AND n.kind = 'person' AND (coalesce(btrim(n.label), '') <> ''
          OR EXISTS (SELECT 1 FROM person_link nl WHERE nl.source_kind = 'vision_individual'
                     AND nl.source_ref = n.individual_id AND nl.revoked_at IS NULL))))
ORDER BY c.observed_at LIMIT :n
"""


def unnamed_expired(conn, stream_id: str, days: float, now: datetime, limit: int) -> List[str]:
    from sqlalchemy import text

    if days <= 0:
        return []
    # Whole UTC days: everything from one day falls due together, just after midnight. A limit to the second would
    # make each receipt's own time say when somebody stood there, ``days`` earlier.
    cut = (now - timedelta(days=days)).astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    return [r[0] for r in conn.execute(text(UNNAMED_EXPIRED_SQL), {
        "s": stream_id, "cut": cut, "n": limit}).fetchall()]


def make_plan(conn, targets: Targets, *, strip_dir: Optional[str]) -> Plan:
    from sqlalchemy import text

    tables = tables_ready(conn)
    crops = conn.execute(text(
        f"SELECT {_COLS} FROM vision_crop_observation WHERE crop_id = ANY(:c) ORDER BY observed_at"),
        {"c": targets.crop_ids}).fetchall()
    gone = {r.crop_id for r in crops}
    refs = {x for r in crops for x in (r.thumb_ref, r.face_thumb_ref) if x}

    group = {r.crop_id: r.individual_id for r in crops if r.individual_id}
    if len(group) < len(crops):         # from before crops recorded their group: their visit names it
        group.update({r[0]: r[1] for r in conn.execute(text(loose_crops_sql("c.crop_id = ANY(:c)")),
                                                       {"c": sorted(gone - set(group))}).fetchall()})
    individuals = {r.individual_id: r for r in conn.execute(text(
        "SELECT * FROM vision_individual WHERE individual_id = ANY(:i)"),
        {"i": sorted(set(targets.individuals) | set(group.values()))}).fetchall()}
    survivors: Dict[str, List[Any]] = {i: [] for i in individuals}
    loose = {r[0]: r[1] for r in conn.execute(text(loose_crops_sql("s.individual_id = ANY(:i)")),
                                              {"i": sorted(individuals)}).fetchall()}
    for r in conn.execute(text(
            f"SELECT {_COLS} FROM vision_crop_observation WHERE (individual_id = ANY(:i) OR crop_id = ANY(:l)) "
            "AND NOT (crop_id = ANY(:c)) ORDER BY observed_at, crop_id"),
            {"i": sorted(individuals), "l": sorted(loose), "c": sorted(gone)}).fetchall():
        survivors[r.individual_id or loose[r.crop_id]].append(r)
    removed_n = {i: sum(1 for r in crops if group.get(r.crop_id) == i and r.has_body) for i in individuals}
    empty = {i for i, row in individuals.items() if not survivors[i] and (
        i in targets.individuals or row.kind in _PEOPLE or int(row.centroid_n or 0) <= removed_n[i])}
    # An old crop may be theirs or someone else's: the individual and its visits stay, or the crop would
    # look like it can only be the other one's. Not asked for by name, they also keep their average.
    keep = {i for i in empty if conn.execute(text(unmatched_sql("individual", ":id")), {"id": i}).scalar()}
    empty -= keep - set(targets.individuals)
    keep &= empty

    # Read before the rows go: it dates each crop from its row.
    body_members: Dict[str, Set[str]] = {}
    for i in individuals:
        members = reanchored_body(conn, i, [r for r in crops if group.get(r.crop_id) == i] + survivors[i])
        if members is not None:
            body_members[i] = {r.crop_id for r in members}

    # --- pictures only a visit or a card of someone with nothing left still points at ---------------------
    for r in conn.execute(text(
            "SELECT thumb_ref, face_thumb_ref FROM vision_individual_sighting WHERE individual_id = ANY(:i)"),
            {"i": sorted(empty)}).fetchall():
        refs |= {x for x in r if x}
    if empty:
        for image_ref, image_refs in conn.execute(text(
                "SELECT image_ref, image_refs FROM orion_ask WHERE source_kind IN "
                "('vision_individual', 'vision_person_confirm') AND split_part(source_ref, '|', 1) = ANY(:i)"),
                {"i": sorted(empty)}).fetchall():
            refs |= {x for x in [image_ref, *(_json(image_refs) or [])] if isinstance(x, str)}
    refs = {x for x in refs if re.fullmatch(r"thumb:[0-9a-f]{64}", x)}

    # --- files another row still needs ----------------------------------------------------------------------
    arr = sorted(refs)
    shared: Set[str] = set()
    for r in conn.execute(text(
            "SELECT thumb_ref, face_thumb_ref FROM vision_crop_observation WHERE NOT (crop_id = ANY(:c)) "
            "AND (thumb_ref = ANY(:r) OR face_thumb_ref = ANY(:r)) "
            "UNION ALL SELECT thumb_ref, face_thumb_ref FROM vision_individual_sighting "
            "WHERE NOT (individual_id = ANY(:i)) AND NOT (coalesce(evidence_ref, '') = ANY(:e)) "
            "AND (thumb_ref = ANY(:r) OR face_thumb_ref = ANY(:r))"),
            {"c": sorted(gone), "r": arr, "i": sorted(individuals), "e": [f"crop:{c}" for c in gone]}).fetchall():
        shared |= {x for x in r if x in refs}

    spans = merge_spans((r.stream_id, r.observed_at - CROP_SPAN, r.observed_at + CROP_SPAN) for r in crops)
    stories, files = (_story_files(conn, crops, gone, empty, spans, strip_dir)
                      if "vision_motion_story" in tables else ([], []))
    return Plan(crops=list(crops), group=group, individuals=individuals, empty=empty, keep=keep,
                survivors=survivors, body_members=body_members, refs=refs, unlink=refs - shared, spans=spans,
                stories=stories, strip_files=files, tables=tables)


_STORIES_SQL = """
SELECT m.story_id FROM vision_motion_story m, unnest(m.crop_ids) x JOIN unnest(CAST(:c AS text[])) g(id) ON g.id = x
UNION SELECT story_id FROM vision_motion_story,
  jsonb_array_elements(CASE WHEN jsonb_typeof(evidence) = 'array' THEN evidence ELSE '[]'::jsonb END) e
WHERE e->>'individual_id' = ANY(:i)
"""
# Someone else's story at the same moment: its whole-scene picture shows the deleted person too.
_FRAMES_SQL = """
SELECT story_id, stream_id, evidence_strip->'frame'->>'t' AS taken FROM vision_motion_story
WHERE stream_id = :s AND jsonb_typeof(evidence_strip->'frame') = 'object'
  AND ended_at >= CAST(:a AS timestamptz) - interval '1 minute' AND started_at <= CAST(:b AS timestamptz) + interval '1 minute'
"""
_STORY_ROWS_SQL = "SELECT story_id, stream_id, evidence, evidence_strip FROM vision_motion_story WHERE story_id = ANY(:s)"


def _hits(entry: Dict[str, Any], gone: Set[str], empty: Set[str]) -> bool:
    return str(entry.get("crop_id")) in gone or entry.get("individual_id") in empty


def _strip_after(row, gone: Set[str], empty: Set[str], moments: Moments) -> Tuple[Any, Optional[dict], List[str]]:
    """(evidence, evidence_strip, file names to remove) for one story once the crops are deleted."""
    evidence = _json(row.evidence) or []
    ids = {str(e.get("crop_id")) for e in evidence if isinstance(e, dict) and _hits(e, gone, empty)} | gone
    new_ev = [{**e, "thumb": None} if isinstance(e, dict) and _hits(e, gone, empty) else e for e in evidence]
    strip = _json(row.evidence_strip)
    if not isinstance(strip, dict):
        return new_ev, strip, []
    names: List[str] = []
    crops_out = []
    for c in strip.get("crops") or []:
        if isinstance(c, dict) and str(c.get("crop_id")) in ids:
            if c.get("file"):
                names.append(str(c["file"]))
            c = {"crop_id": c.get("crop_id"), "t": c.get("t"), "missing": "deleted"}
        crops_out.append(c)
    frame = strip.get("frame")
    if isinstance(frame, dict):
        # The whole picture shows everyone who was there at that moment, not only the crop it is filed under.
        at = _parse_t(frame.get("t"))
        if str(frame.get("crop_id")) in ids or (at and (row.stream_id, at) in moments):
            names.append(str(frame.get("file") or "frame.jpg"))
            frame = None
    return new_ev, {**strip, "crops": crops_out, "frame": frame}, names


def _story_files(conn, crops, gone: Set[str], empty: Set[str], spans: Sequence[Span],
                 strip_dir: Optional[str]) -> Tuple[List[str], List[Path]]:
    from sqlalchemy import text

    moments = Moments(spans)
    ids = {r[0] for r in conn.execute(text(_STORIES_SQL), {"c": sorted(gone), "i": sorted(empty)}).fetchall()}
    for stream, (starts, ends) in moments.by.items():
        for r in conn.execute(text(_FRAMES_SQL), {"s": stream, "a": starts[0], "b": ends[-1]}).fetchall():
            at = _parse_t(r.taken)
            if at and (stream, at) in moments:
                ids.add(r.story_id)
    rows = conn.execute(text(_STORY_ROWS_SQL), {"s": sorted(ids)}).fetchall()
    # With no folder set the names still count: remove_story_files then refuses instead of claiming success.
    root = Path(strip_dir or "/nonexistent")
    files = [root / r.story_id / name for r in rows for name in _strip_after(r, gone, empty, moments)[2]
             if STORY_ID_RE.fullmatch(r.story_id) and STRIP_FILE_RE.fullmatch(name)]
    if strip_dir:
        for c in crops:
            key = crop_key(c.crop_id)
            files += [root / PENDING / f"{key}.jpg", root / PENDING / f"{key}.miss",
                      root / PENDING / f"{frame_key(c.stream_id, c.observed_at)}.jpg"]
    return [r.story_id for r in rows], files


def remove_story_files(files: Sequence[Path], strip_dir: Optional[str]) -> int:
    """Raises Refused when one cannot be removed, or the folder is not there to look in."""
    if not files:
        return 0
    if not strip_dir or not Path(strip_dir).is_dir():
        raise Refused("story_pictures_folder_unavailable")
    n = 0
    for f in files:
        try:
            f.unlink()
            n += f.suffix == ".jpg"
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise Refused(f"story_picture_not_deleted:{type(exc).__name__}") from exc
    return n


# ---------------------------------------------------------------------------
# Writes (one transaction, after the files are gone)
# ---------------------------------------------------------------------------


def apply_rows(conn, plan: Plan, now: datetime) -> Dict[str, int]:
    from sqlalchemy import text

    from app.vision_office_sessions import OFFICE_LOCK_KEY

    # An office session copies its pictures from the visits: without this it could write back what it read.
    conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": OFFICE_LOCK_KEY})
    ids, refs = plan.crop_ids, sorted(plan.unlink)
    for i in sorted(set(plan.individuals) - plan.empty):
        _recompute_centroids(conn, plan, i)         # reads the vectors, so before the rows go
    n_crops = conn.execute(text("DELETE FROM vision_crop_observation WHERE crop_id = ANY(:c)"), {"c": ids}).rowcount or 0
    if "vision_person_exemplar" in plan.tables:
        conn.execute(text("UPDATE vision_person_exemplar SET revoked_at = :t WHERE crop_id = ANY(:c) "
                          "AND revoked_at IS NULL"), {"t": now, "c": ids})

    unnamed_empty = sorted(i for i in plan.empty - plan.keep if not (plan.individuals[i].label or "").strip())
    named_empty = sorted(plan.empty - set(unnamed_empty))
    if named_empty:
        conn.execute(text(
            "UPDATE vision_individual SET centroid = '{}', centroid_n = 0, face_centroid = NULL, face_n = 0, "
            "updated_at = now() WHERE individual_id = ANY(:i)"), {"i": named_empty})
    _rewrite_sightings(conn, plan)
    if unnamed_empty:       # its visits go with it (ON DELETE CASCADE)
        conn.execute(text("DELETE FROM vision_individual WHERE individual_id = ANY(:i)"), {"i": unnamed_empty})
    if "vision_person_attribution" in plan.tables:
        _revoke_guesses(conn, plan, unnamed_empty, named_empty, now)
    _scrub_asks(conn, plan, now)
    if "vision_ask_picture_verdict" in plan.tables:
        _scrub_verdicts(conn, plan)
    _scrub_history(conn, plan)
    if "vision_office_session" in plan.tables:
        for sid, images in conn.execute(text(
                "SELECT session_id, image_refs FROM vision_office_session WHERE EXISTS (SELECT 1 FROM "
                "jsonb_array_elements_text(image_refs) x WHERE x = ANY(:r)) FOR UPDATE"), {"r": refs}).fetchall():
            conn.execute(text("UPDATE vision_office_session SET image_refs = CAST(:j AS jsonb) WHERE session_id = :s"),
                         {"j": json.dumps([x for x in _json(images) if x not in plan.unlink]), "s": sid})
    if plan.stories:
        gone, moments = set(ids), Moments(plan.spans)
        for r in conn.execute(text(_STORY_ROWS_SQL + " FOR UPDATE"), {"s": plan.stories}).fetchall():
            ev, strip, _ = _strip_after(r, gone, plan.empty, moments)
            conn.execute(text("UPDATE vision_motion_story SET evidence = CAST(:e AS jsonb), "
                              "evidence_strip = CAST(:s AS jsonb) WHERE story_id = :i"),
                         {"e": json.dumps(ev), "s": None if strip is None else json.dumps(strip), "i": r.story_id})
    return {"crops": n_crops, "deleted": len(unnamed_empty), "emptied": len(named_empty)}


def _vectors(conn, column: str, crop_ids: Sequence[str]) -> Iterable[List[float]]:
    """In small chunks: parsing thousands of vectors at once would hold up everything else in this process."""
    from sqlalchemy import text

    for k in range(0, len(crop_ids), VECTOR_CHUNK):
        for (v,) in conn.execute(text(f"SELECT {column} FROM vision_crop_observation WHERE crop_id = ANY(:c)"),
                                 {"c": list(crop_ids[k:k + VECTOR_CHUNK])}).fetchall():
            if v:
                yield v


def _mean(vectors: Iterable[Sequence[float]]) -> Optional[List[float]]:
    """vision_split.mean_unit, one vector at a time."""
    from app.vision_individuals import normalize

    acc: Optional[List[float]] = None
    for v in vectors:
        u = normalize(v)
        if acc is None:
            acc = list(u)
        elif len(u) == len(acc):
            acc = [a + b for a, b in zip(acc, u)]
    return None if acc is None else normalize(acc)


def _without(conn, column: str, centroid: Optional[Sequence[float]], n: int, out: List[str], stay: List[str]
             ) -> Tuple[Optional[List[float]], int]:
    """A running average of ``n`` vectors without those of ``out``. From the stored ones when they are all
    there; otherwise (some were pruned long ago, or there are very many) the deleted ones are subtracted."""
    if n != len(out) + len(stay) or len(stay) > RECOMPUTE_MAX:
        c = remove_from_centroid(list(centroid or []), n, list(_vectors(conn, column, out)))
        if c is not None:
            return c, n - len(out)
    return _mean(_vectors(conn, column, stay)), len(stay)


def _recompute_centroids(conn, plan: Plan, individual_id: str) -> None:
    from sqlalchemy import text

    row, stay = plan.individuals[individual_id], plan.survivors[individual_id]
    out = [r for r in plan.crops if plan.group.get(r.crop_id) == individual_id]
    body = plan.body_members.get(individual_id)      # re-anchored: only these crops are in the body average
    body_out, body_stay = ([r.crop_id for r in rows if r.has_body and (body is None or r.crop_id in body)]
                           for rows in (out, stay))
    face_out, face_stay = ([r.crop_id for r in rows if r.has_face] for rows in (out, stay))
    c, n, f, fn = list(row.centroid or []), int(row.centroid_n or 0), row.face_centroid, int(row.face_n or 0)
    if body_out:
        c, n = _without(conn, "embedding", c, n, body_out, body_stay)
    if face_out:
        f, fn = _without(conn, "face_embedding", f, fn, face_out, face_stay)
    conn.execute(text(
        "UPDATE vision_individual SET centroid = :c, centroid_n = :n, face_centroid = :f, face_n = :fn, "
        "updated_at = now() WHERE individual_id = :i"),
        {"c": c or [], "n": n if c else 0, "f": f, "fn": fn if f else 0, "i": individual_id})


def _rewrite_sightings(conn, plan: Plan) -> None:
    """A visit that showed a deleted picture shows the newest one left from that visit, or none."""
    from sqlalchemy import text

    ev = {f"crop:{c}" for c in plan.crop_ids}
    for s in conn.execute(text(
            "SELECT sighting_id, individual_id, started_at, ended_at, thumb_ref, face_thumb_ref, evidence_ref, "
            "embedding_ref FROM vision_individual_sighting WHERE evidence_ref = ANY(:e) OR (individual_id = ANY(:i) "
            "AND (thumb_ref = ANY(:r) OR face_thumb_ref = ANY(:r))) OR individual_id = ANY(:empty) FOR UPDATE"),
            {"e": sorted(ev), "i": sorted(plan.individuals), "r": sorted(plan.refs),
             "empty": sorted(plan.empty)}).fetchall():
        window = {"started_at": s.started_at, "ended_at": s.ended_at}
        stay = [r for r in plan.survivors.get(s.individual_id, []) if row_in(r, window)]
        th, fth, evidence, er = s.thumb_ref, s.face_thumb_ref, s.evidence_ref, s.embedding_ref
        gone = plan.gone_for([s.individual_id])
        if th in gone:
            th = next((r.thumb_ref for r in reversed(stay) if r.thumb_ref), None)
        if fth in gone:
            fth = next((r.face_thumb_ref for r in reversed(stay) if r.face_thumb_ref), None)
        if evidence in ev or s.individual_id in plan.empty:
            evidence, er = (f"crop:{stay[-1].crop_id}", stay[-1].embedding_ref) if stay else (None, None)
        conn.execute(text(
            "UPDATE vision_individual_sighting SET thumb_ref = :t, face_thumb_ref = :f, evidence_ref = :e, "
            "embedding_ref = :r, updated_at = now() WHERE sighting_id = :s"),
            {"t": th, "f": fth, "e": evidence, "r": er, "s": s.sighting_id})


def _revoke_guesses(conn, plan: Plan, unnamed_empty: List[str], named_empty: List[str], now: datetime) -> None:
    """Guesses about an individual that is gone, and "probably X" guesses once X has no pictures left."""
    from sqlalchemy import text

    from app.vision_individuals import _age_veto_clear

    sql = "UPDATE vision_person_attribution a SET revoked_at = :t" + _age_veto_clear(conn) + " WHERE revoked_at IS NULL "
    conn.execute(text(sql + "AND individual_id = ANY(:i)"), {"t": now, "i": unnamed_empty + named_empty})
    labels = sorted({(plan.individuals[i].label or "").strip().lower() for i in named_empty} - {""})
    if labels and "vision_person_exemplar" in plan.tables:
        conn.execute(text(
            sql + "AND lower(btrim(person_label)) = ANY(:l) AND NOT EXISTS (SELECT 1 FROM vision_person_exemplar e "
            "WHERE lower(btrim(e.person_label)) = lower(btrim(a.person_label)) AND e.polarity = 1 "
            "AND e.revoked_at IS NULL)"), {"t": now, "l": labels})


def _scrub_asks(conn, plan: Plan, now: datetime) -> None:
    from sqlalchemy import text

    crops = {x for c in plan.crop_ids for x in (c, f"crop:{c}")}     # a story card names its crop
    with_crops: Dict[int, Set[str]] = {}      # by identity: gone_for returns the same set for the same subjects
    for r in conn.execute(text(
            "SELECT ask_id, source_kind, source_ref, status, image_ref, image_refs, answer_detail FROM orion_ask "
            "WHERE image_ref LIKE 'thumb:%' OR image_refs::text LIKE '%thumb:%' OR answer_detail->'pictures' IS NOT NULL "
            "OR (status = 'open' AND source_kind LIKE 'vision_%') FOR UPDATE")).fetchall():
        images, detail = _json(r.image_refs) or [], _json(r.answer_detail)
        subjects = set(str(r.source_ref).split("|")) if str(r.source_kind).startswith("vision_") else set()
        about = subjects & plan.empty
        gone = plan.gone_for(subjects)
        if id(gone) not in with_crops:
            with_crops[id(gone)] = gone | crops
        if r.status == "open":
            left = [x for x in images if x not in gone]
            first = r.image_ref if r.image_ref not in gone else (left[0] if left else None)
            # A card about someone who is gone, or with no picture left to look at, cannot be answered.
            pair = r.source_kind == "vision_same_individual"
            lost = len(left) < len(images) or first != r.image_ref
            withdraw = bool(about) or (lost and (pair or not left))
            if not lost and not withdraw:
                continue
            conn.execute(text(
                "UPDATE orion_ask SET image_ref = :i, image_refs = CAST(:j AS jsonb)"
                + (", status = 'expired', answered_at = :t" if withdraw else "") + " WHERE ask_id = :a"),
                {"i": first, "j": json.dumps(left), "a": r.ask_id, "t": now} if withdraw else
                {"i": first, "j": json.dumps(left), "a": r.ask_id})
            continue
        new = (scrub(r.image_ref, gone), scrub(images, gone), scrub(detail, with_crops[id(gone)]))
        if new == (r.image_ref, images, detail):
            continue
        conn.execute(text(
            "UPDATE orion_ask SET image_ref = :i, image_refs = CAST(:j AS jsonb), answer_detail = CAST(:d AS jsonb) "
            "WHERE ask_id = :a"),
            {"i": new[0], "j": json.dumps(new[1]), "d": None if new[2] is None else json.dumps(new[2]), "a": r.ask_id})


def _scrub_verdicts(conn, plan: Plan) -> None:
    """Her answers stay (same / someone else); the picture they were about does not."""
    from sqlalchemy import text

    conn.execute(text("UPDATE vision_ask_picture_verdict SET crop_id = NULL WHERE crop_id = ANY(:c)"),
                 {"c": plan.crop_ids})
    sql = text("UPDATE vision_ask_picture_verdict SET crop_id = NULL, image_ref = :p || left(md5(image_ref), 12) "
               "WHERE image_ref = ANY(:r) AND (CAST(:i AS text) IS NULL OR individual_id = :i)")
    conn.execute(sql, {"p": DELETED_PREFIX, "i": None,
                       "r": sorted(plan.unlink | {f"crop:{c}" for c in plan.crop_ids})})
    if plan.refs - plan.unlink:
        for i in plan.individuals:
            conn.execute(sql, {"p": DELETED_PREFIX, "i": i, "r": sorted(plan.gone_for([i]))})


def _scrub_history(conn, plan: Plan) -> None:
    """Split and re-anchor records keep whole copies of individuals, averages included."""
    from sqlalchemy import text

    inds, gone = sorted(plan.individuals), plan.gone_for(plan.individuals)
    if "vision_individual_split" in plan.tables:
        for r in conn.execute(text(
                "SELECT split_id, before, after FROM vision_individual_split WHERE source_individual_id = ANY(:i) "
                "OR new_individual_id = ANY(:i) "
                # A crop can have moved on since: then the record is about two other individuals.
                "OR EXISTS (SELECT 1 FROM jsonb_array_elements(moved) m WHERE m->>'crop_id' = ANY(:c)) "
                "OR EXISTS (SELECT 1 FROM regexp_matches(coalesce(before::text, '') || coalesce(after::text, ''), "
                "'thumb:[0-9a-f]{64}', 'g') m WHERE m[1] = ANY(:r)) FOR UPDATE"),
                {"i": inds, "c": plan.crop_ids, "r": sorted(plan.unlink)}).fetchall():
            b, a = (scrub(_json(x), gone, drop_vectors=True) for x in (r.before, r.after))
            conn.execute(text("UPDATE vision_individual_split SET before = CAST(:b AS jsonb), after = CAST(:a AS jsonb) "
                              "WHERE split_id = :s"),
                         {"b": None if b is None else json.dumps(b), "a": None if a is None else json.dumps(a),
                          "s": r.split_id})
    if "vision_individual_reanchor" in plan.tables:
        conn.execute(text(
            "UPDATE vision_individual_reanchor SET before = jsonb_set(before, '{centroid}', '[]'), "
            "after = jsonb_set(after, '{centroid}', '[]') WHERE individual_id = ANY(:i) "
            "OR EXISTS (SELECT 1 FROM jsonb_array_elements_text(crop_ids) x WHERE x = ANY(:c))"),
            {"i": inds, "c": plan.crop_ids})


# ---------------------------------------------------------------------------
# The whole path
# ---------------------------------------------------------------------------


def _open_receipt(engine, plan: Plan, *, asked_by: str, scope: str, target: str) -> str:
    """Committed before any file is asked for. Raises Refused: a delete nobody could account for is not done."""
    from sqlalchemy import text

    receipt_id, at = uuid.uuid4().hex, [r.observed_at.astimezone(timezone.utc).date() for r in plan.crops]
    try:
        with engine.begin() as conn:
            conn.execute(text(
                f"INSERT INTO {RECEIPT_TABLE} (receipt_id, asked_by, scope, target_id, streams, first_day, last_day) "
                "VALUES (:r, :b, :s, :t, CAST(:st AS text[]), :a, :z)"),
                {"r": receipt_id, "b": asked_by, "s": scope, "t": target, "a": min(at, default=None),
                 "z": max(at, default=None), "st": sorted({r.stream_id for r in plan.crops})})
    except Exception as exc:
        logger.exception("saved_pictures_receipt_not_written")
        raise Refused(f"receipt_not_written:{type(exc).__name__}") from exc
    return receipt_id


def _close_receipt(conn, receipt_id: str, *, error: Optional[str] = None, crops: int = 0, pictures: int = 0,
                   face_vectors: int = 0) -> None:
    from sqlalchemy import text

    conn.execute(text(
        f"UPDATE {RECEIPT_TABLE} SET status = :s, error = :e, crops = :c, pictures = :p, face_vectors = :f, "
        "finished_at = clock_timestamp() WHERE receipt_id = :r AND status = 'started'"),
        {"s": "not_done" if error else "done", "e": error, "c": crops, "p": pictures, "f": face_vectors,
         "r": receipt_id})


def _receipt_not_done(engine, receipt_id: Optional[str], error: str) -> None:
    """Never raises: the reason still reaches Juniper, and the receipt stays 'started', which also means not done."""
    if receipt_id is None:
        return
    try:
        with engine.begin() as conn:
            _close_receipt(conn, receipt_id, error=error[:300])
    except Exception as exc:  # noqa: BLE001
        logger.warning("saved_pictures_receipt_left_open receipt=%s error=%s", receipt_id, exc)


def _take_locks(lock_conn, wait_sec: float) -> List[int]:
    """Same order everywhere: individuals, then motion. Raises Refused("busy")."""
    from sqlalchemy import text

    from app.vision_individuals import INDIVIDUALS_LOCK_KEY
    from app.vision_motion_loop import MOTION_LOCK_KEY

    deadline = time.monotonic() + wait_sec
    held: List[int] = []
    for key in (INDIVIDUALS_LOCK_KEY, MOTION_LOCK_KEY):
        while not lock_conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": key}).scalar():
            if time.monotonic() >= deadline:
                _drop_locks(lock_conn, held)
                raise Refused("busy")
            time.sleep(0.5)
        held.append(key)
    return held


def _drop_locks(lock_conn, held: Sequence[int]) -> None:
    """Never raises: what was deleted is deleted, and a lost connection has already let go."""
    from sqlalchemy import text

    try:
        for key in reversed(held):
            lock_conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": key})
    except Exception as exc:  # noqa: BLE001
        logger.warning("saved_pictures_unlock_failed error=%s", exc)
        lock_conn.invalidate()      # never back to the pool with a lock on it


def _still_locked(lock_conn, held: Sequence[int]) -> bool:
    from sqlalchemy import text

    try:
        return int(lock_conn.execute(text(
            "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND pid = pg_backend_pid() AND granted")
        ).scalar() or 0) >= len(held)
    except Exception as exc:  # noqa: BLE001
        logger.warning("saved_pictures_lock_lost error=%s", exc)
        return False


def delete_saved(engine, resolve: Callable[[Any], Targets], *, delete_files: DeleteFiles,
                 asked_by: str, scope: str, target: str, strip_dir: Optional[str] = None, now: Optional[datetime] = None,
                 lock_wait_sec: float = 60.0) -> VisionSavedPicturesDeleteResultV1:
    """Delete what ``resolve(conn)`` names. Never raises for an expected failure: ``ok`` false, a reason,
    and every row still there. ``asked_by`` / ``scope`` / ``target`` go on the receipt."""
    now = now or datetime.now(timezone.utc)
    lock_conn = engine.connect().execution_options(isolation_level="AUTOCOMMIT")
    held: List[int] = []
    receipt: Optional[str] = None
    try:
        held = _take_locks(lock_conn, lock_wait_sec)
        with engine.connect() as conn:
            targets = resolve(conn)
            plan = make_plan(conn, targets, strip_dir=strip_dir)
        receipt = _open_receipt(engine, plan, asked_by=asked_by, scope=scope, target=target)
        reply = FilesReply(ok=True)
        if plan.unlink or plan.spans:
            reply = delete_files(sorted(plan.unlink), plan.spans)
        if not reply.ok:
            raise Refused(f"picture_files_not_deleted:{reply.error or 'unknown'}")
        story_files = remove_story_files(plan.strip_files, strip_dir)
        # Removing thousands of files takes minutes. Without the locks a reducer may have changed the rows.
        if not _still_locked(lock_conn, held):
            raise Refused("rows_not_deleted:lock_lost")
        try:
            with engine.begin() as conn:
                done = apply_rows(conn, plan, now)
                _close_receipt(conn, receipt, crops=done["crops"], pictures=len(plan.unlink),
                               face_vectors=sum(1 for r in plan.crops if r.has_face))
        except Exception as exc:
            logger.exception("saved_pictures_rows_not_deleted")
            raise Refused(f"rows_not_deleted:{type(exc).__name__}") from exc
        out = VisionSavedPicturesDeleteResultV1(
            ok=True, crops_deleted=done["crops"], pictures_deleted=len(plan.unlink),
            pictures_kept_shared=len(plan.refs - plan.unlink),
            face_vectors_deleted=sum(1 for r in plan.crops if r.has_face), story_pictures_deleted=story_files,
            face_frames_deleted=reply.face_frames, individuals_deleted=done["deleted"],
            individuals_emptied=done["emptied"],
            warnings=[f"older_pictures_not_matched:{targets.unmatched}"] if targets.unmatched else [])
    except Refused as exc:
        _receipt_not_done(engine, receipt, str(exc))
        return VisionSavedPicturesDeleteResultV1(ok=False, error=str(exc)[:300])
    except Exception as exc:
        _receipt_not_done(engine, receipt, f"failed:{type(exc).__name__}")
        raise
    finally:
        _drop_locks(lock_conn, held)
        try:
            lock_conn.close()
        except Exception:  # noqa: BLE001
            pass
    logger.info("[SAVED_PICTURES] deleted %s", out.model_dump(exclude={"ok", "error", "warnings"}))
    return out


__all__ = ["DeleteFiles", "FilesReply", "Plan", "Refused", "Targets", "apply_rows", "delete_saved", "make_plan",
           "merge_spans", "resolve_targets", "scrub", "tombstone", "unnamed_expired"]
