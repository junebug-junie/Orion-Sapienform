"""What "everything saved of" one crop, one individual or one person means (issue #5753).

One set of SQL for both sides of a delete: orion-hub counts with it before Juniper confirms, and
orion-sql-writer deletes with it. If the two disagreed, the confirm step would lie.

- crop: that one row of vision_crop_observation.
- individual: every crop in the camera's group, plus crops from before crops recorded their group
  (``individual_id`` NULL) that one of its visits points at.
- person: every group linked to the person (person_link, names merged into them included), plus every
  crop with a live "this is them" example (vision_person_exemplar) wherever it was sorted.
  Orion's guesses ("probably X") are not included: they are guesses. Things that belong to a person
  (their dog, their car) are their own groups and are deleted one at a time.
"""

from __future__ import annotations

_PERSON_IDS = "SELECT p.person_id FROM person p WHERE @ID@ IN (p.person_id, p.merged_into)"

_INDIVIDUALS = {
    "crop": "SELECT NULL::text WHERE false",
    "individual": "SELECT i.individual_id FROM vision_individual i WHERE i.individual_id = @ID@",
    "person": (
        "SELECT i.individual_id FROM vision_individual i JOIN person_link l ON l.source_ref = i.individual_id "
        "WHERE l.source_kind = 'vision_individual' AND l.revoked_at IS NULL "
        f"AND l.person_id IN ({_PERSON_IDS})"),
}

_OF_INDIVIDUALS = (
    "SELECT c.crop_id FROM vision_crop_observation c WHERE c.individual_id IN (@INDIVIDUALS@) "
    "UNION SELECT c.crop_id FROM vision_crop_observation c WHERE c.individual_id IS NULL AND ("
    + " OR ".join(
        f"c.{col} IN (SELECT {ref} FROM vision_individual_sighting s WHERE s.individual_id IN (@INDIVIDUALS@))"
        for col, ref in (("crop_id", "substr(s.evidence_ref, 6)"), ("thumb_ref", "s.thumb_ref"),
                         ("face_thumb_ref", "s.face_thumb_ref")))
    + ")")

_CROPS = {
    "crop": "SELECT c.crop_id FROM vision_crop_observation c WHERE c.crop_id = @ID@",
    "individual": _OF_INDIVIDUALS,
    "person": (
        _OF_INDIVIDUALS
        + " UNION SELECT c.crop_id FROM vision_person_exemplar e "
        "JOIN vision_crop_observation c ON c.crop_id = e.crop_id "
        "JOIN person p ON lower(btrim(p.display_name)) = lower(btrim(e.person_label)) AND p.role <> 'animal' "
        "WHERE e.polarity = 1 AND e.revoked_at IS NULL AND @ID@ IN (p.person_id, p.merged_into)"),
}


def individuals_sql(scope: str, param: str) -> str:
    """Rows: individual_id. ``param`` is the one bind parameter, e.g. ":id" or "$1"."""
    return _INDIVIDUALS[scope].replace("@ID@", param)


def crops_sql(scope: str, param: str) -> str:
    """Rows: crop_id."""
    return _CROPS[scope].replace("@INDIVIDUALS@", _INDIVIDUALS[scope]).replace("@ID@", param)


def counts_sql(scope: str, param: str) -> str:
    """One row: crops, pictures (different image files), face_vectors, individuals."""
    return (
        f"WITH ind AS ({individuals_sql(scope, param)}), crop AS (SELECT c.* FROM vision_crop_observation c "
        f"WHERE c.crop_id IN ({crops_sql(scope, param)})), refs AS ("
        "SELECT thumb_ref AS r FROM crop UNION SELECT face_thumb_ref FROM crop "
        "UNION SELECT s.thumb_ref FROM vision_individual_sighting s WHERE s.individual_id IN (SELECT * FROM ind) "
        "UNION SELECT s.face_thumb_ref FROM vision_individual_sighting s WHERE s.individual_id IN (SELECT * FROM ind)) "
        "SELECT (SELECT count(*) FROM crop) AS crops, "
        "(SELECT count(*) FROM refs WHERE r IS NOT NULL) AS pictures, "
        "(SELECT count(*) FROM crop WHERE face_embedding IS NOT NULL) AS face_vectors, "
        "(SELECT count(*) FROM ind) AS individuals")
