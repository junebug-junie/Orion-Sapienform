"""What "everything saved of" one crop, one individual or one person means (issue #5753).

One set of SQL for both sides of a delete: orion-hub counts with it before the operator confirms, and
orion-sql-writer deletes with it. If the two disagreed, the confirm step would lie.

- crop: that one row of vision_crop_observation.
- individual: every crop in the camera's group, plus crops from before crops recorded their group
  (``individual_id`` NULL) that can only be theirs. Old crops that could be someone else's stay, and are
  counted (``unmatched``) so nobody is told that everything is gone.
- unsorted: old pictures on one camera that name nobody (Hub lists them; they are deleted one at a time).
- person: every group linked to the person (person_link, names merged into them included), plus every
  crop with a live "this is them" example (vision_person_exemplar) wherever it was sorted.
  Orion's guesses ("probably X") are not included: they are guesses. Things that belong to a person
  (their dog, their car) are their own groups and are deleted one at a time.
"""

from __future__ import annotations

_PERSON_IDS = "SELECT p.person_id FROM person p WHERE @ID@ IN (p.person_id, p.merged_into)"

_INDIVIDUALS = {
    "crop": "SELECT NULL::text WHERE false",
    # An unnamed one is pruned 90 days after its last visit, but its pictures stay and still name it.
    "individual": ("SELECT i.individual_id FROM vision_individual i WHERE i.individual_id = @ID@ "
                   "UNION SELECT c.individual_id FROM vision_crop_observation c WHERE c.individual_id = @ID@"),
    "unsorted": "SELECT NULL::text WHERE false",
    "person": (
        "SELECT i.individual_id FROM vision_individual i JOIN person_link l ON l.source_ref = i.individual_id "
        "WHERE l.source_kind = 'vision_individual' AND l.revoked_at IS NULL "
        f"AND l.person_id IN ({_PERSON_IDS})"),
}

# Crops from before crops recorded their group (2026-10-16), matched to the group they were sorted into:
# a visit points at the crop (its last crop, or the picture it shows), or theirs is the ONLY visit of that
# kind on that camera at that moment (every crop with a body vector was counted into some visit). One row
# per crop. A moment when two people were there stays unmatched: see unmatched_sql.
# (No visit lasts two days; the bound lets the index find the others at that moment.)
_DURING = "s.stream_id = c.stream_id AND c.observed_at BETWEEN s.started_at AND s.ended_at"
_LOOSE = (
    "SELECT DISTINCT ON (c.crop_id) c.crop_id, s.individual_id FROM vision_crop_observation c "
    "JOIN vision_individual_sighting s ON s.stream_id = c.stream_id "
    "AND c.observed_at BETWEEN s.started_at - interval '1 minute' AND s.ended_at + interval '1 minute' "
    "JOIN vision_individual i ON i.individual_id = s.individual_id AND i.kind = c.label "
    "WHERE c.individual_id IS NULL AND @WHERE@ AND (s.evidence_ref = 'crop:' || c.crop_id "
    "OR s.thumb_ref = c.thumb_ref OR s.face_thumb_ref = c.face_thumb_ref OR (c.embedding IS NOT NULL "
    "AND c.observed_at BETWEEN s.started_at AND s.ended_at AND NOT EXISTS (SELECT 1 FROM vision_individual_sighting o "
    "JOIN vision_individual oi ON oi.individual_id = o.individual_id AND oi.kind = c.label "
    "WHERE o.stream_id = c.stream_id AND @OTHER@ AND o.started_at >= c.observed_at - interval '2 days' "
    "AND c.observed_at BETWEEN o.started_at AND o.ended_at))) "
    "ORDER BY c.crop_id, (s.evidence_ref IS NOT DISTINCT FROM 'crop:' || c.crop_id) DESC, s.started_at DESC")


def loose_crops_sql(where: str, other: str = "o.individual_id <> s.individual_id") -> str:
    """Rows: crop_id, individual_id. ``where`` is SQL over ``c`` (the crop) and ``s`` (the visit);
    ``other`` says which visits ``o`` are someone else's."""
    return _LOOSE.replace("@WHERE@", where).replace("@OTHER@", other)


_OF_INDIVIDUALS = (
    "SELECT c.crop_id FROM vision_crop_observation c WHERE c.individual_id IN (@INDIVIDUALS@) "
    "UNION SELECT l.crop_id FROM (" + loose_crops_sql(
        # Two groups of the same person at one moment are still that person.
        "s.individual_id IN (@INDIVIDUALS@)", "o.individual_id NOT IN (@INDIVIDUALS@)") + ") l")

# Old crops of the same kind that may be theirs, but cannot be told apart from someone else's: taken while they
# were there, or in their time when no visit is left to say who was there (visits are pruned after 90 days).
_SAVED = ("c.individual_id IS NULL AND (c.thumb_ref IS NOT NULL OR c.embedding IS NOT NULL "
          "OR c.face_embedding IS NOT NULL)")
_UNMATCHED = (
    "SELECT count(*) FROM (SELECT c.crop_id FROM vision_crop_observation c "
    f"JOIN vision_individual_sighting s ON {_DURING} "
    "JOIN vision_individual i ON i.individual_id = s.individual_id AND i.kind = c.label "
    f"WHERE {_SAVED} AND s.individual_id IN (@INDIVIDUALS@) "
    "UNION SELECT c.crop_id FROM vision_individual i JOIN vision_crop_observation c ON c.stream_id = i.stream_id "
    "AND c.label = i.kind AND c.observed_at BETWEEN i.first_seen_at AND i.last_seen_at "
    f"WHERE {_SAVED} AND i.individual_id IN (@INDIVIDUALS@) AND NOT EXISTS ("
    "SELECT 1 FROM vision_individual_sighting s JOIN vision_individual si ON si.individual_id = s.individual_id "
    f"AND si.kind = c.label WHERE {_DURING} AND s.started_at >= c.observed_at - interval '2 days')) u "
    "WHERE u.crop_id NOT IN (@CROPS@)")

_CROPS = {
    "crop": "SELECT c.crop_id FROM vision_crop_observation c WHERE c.crop_id = @ID@",
    "individual": _OF_INDIVIDUALS,
    # Old pictures of people that name no individual, by camera: to look at and delete one at a time.
    "unsorted": f"SELECT c.crop_id FROM vision_crop_observation c WHERE c.stream_id = @ID@ AND c.label = 'person' AND {_SAVED}",
    "person": (
        _OF_INDIVIDUALS
        + " UNION SELECT c.crop_id FROM vision_person_exemplar e "
        "JOIN vision_crop_observation c ON c.crop_id = e.crop_id "
        "JOIN person p ON lower(btrim(p.display_name)) = lower(btrim(e.person_label)) AND p.role <> 'animal' "
        "WHERE e.polarity = 1 AND e.revoked_at IS NULL AND @ID@ IN (p.person_id, p.merged_into) "
        # Somebody Orion opened has an empty name: no example is ever theirs by it.
        "AND btrim(p.display_name) <> '' "
        # The example knows a name, not a person: two people with one name would lose each other's pictures.
        "AND NOT EXISTS (SELECT 1 FROM person q WHERE lower(btrim(q.display_name)) = lower(btrim(p.display_name)) "
        "AND q.role <> 'animal' AND coalesce(q.merged_into, q.person_id) <> coalesce(p.merged_into, p.person_id))"),
}


def individuals_sql(scope: str, param: str) -> str:
    """Rows: individual_id. ``param`` is the one bind parameter, e.g. ":id" or "$1"."""
    return _INDIVIDUALS[scope].replace("@ID@", param)


def crops_sql(scope: str, param: str) -> str:
    """Rows: crop_id."""
    return _CROPS[scope].replace("@INDIVIDUALS@", _INDIVIDUALS[scope]).replace("@ID@", param)


def unmatched_sql(scope: str, param: str, crops: str = "") -> str:
    """One number: old crops that stay because they cannot be matched to one person. ``crops``: SQL for the
    ids that go, when the caller has them already."""
    return (_UNMATCHED.replace("@CROPS@", crops or _CROPS[scope]).replace("@INDIVIDUALS@", _INDIVIDUALS[scope])
            .replace("@ID@", param))


def counts_sql(scope: str, param: str) -> str:
    """One row: crops, pictures (different image files), face_vectors, individuals, unmatched."""
    return (
        f"WITH ind AS ({individuals_sql(scope, param)}), crop AS (SELECT c.* FROM vision_crop_observation c "
        f"WHERE c.crop_id IN ({crops_sql(scope, param)})), refs AS ("
        "SELECT thumb_ref AS r FROM crop UNION SELECT face_thumb_ref FROM crop "
        "UNION SELECT s.thumb_ref FROM vision_individual_sighting s WHERE s.individual_id IN (SELECT * FROM ind) "
        "UNION SELECT s.face_thumb_ref FROM vision_individual_sighting s WHERE s.individual_id IN (SELECT * FROM ind)) "
        "SELECT (SELECT count(*) FROM crop) AS crops, "
        "(SELECT count(*) FROM refs WHERE r IS NOT NULL) AS pictures, "
        "(SELECT count(*) FROM crop WHERE face_embedding IS NOT NULL) AS face_vectors, "
        "(SELECT count(*) FROM ind) AS individuals, "
        f"({unmatched_sql(scope, param, 'SELECT crop_id FROM crop')}) AS unmatched")
