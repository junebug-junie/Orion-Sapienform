"""Code-review body-change Patch 5: dig sky opens a review brief and its experience.

Acceptance check 7: plain is non-empty and the gaps invariant holds (the dossier model refuses an empty trail
with empty gaps, and a blank plain).
Acceptance check 8: a code record does not say a body change was noticed.
"""
from __future__ import annotations

import pytest

from orion.sky_trail.refs import SkyRefUnknown
from orion.sky_trail.resolve import REVIEW_BRIEF_SQL, resolve
from orion.sky_trail.tests.fakes import NOW, FakeDb, rows

BRIEF = "rb:4781:1919c71bcf"
EVENT_ID = f"body_change_review:{BRIEF}"


def _event(**payload):
    base = {"pr_number": 4781, "brief_id": BRIEF, "has_impact": False, "organ_ids": [], "flags": {}}
    base.update(payload)
    return {"event_id": EVENT_ID, "at": NOW - 100, "source_kind": "body_change_review",
            "source_table": "body_change_review_event", "source_ref": BRIEF, "correlation_id": None,
            "subject_ref": None, "related_refs": [], "label": "Reviewed body change on PR #4781: code record",
            "verdict": "code_record", "payload_json": base, "salience": None}


def _go(ref, db):
    return resolve(ref, db, organ_of={"body_change_review": "memory"}, organs=("memory",), now=NOW)


def test_a_code_record_experience_names_the_brief_and_does_not_say_noticed():
    db = FakeDb([
        ("WHERE event_id = :id", rows(_event())),
        ("body_change_review_event", rows({"brief_id": BRIEF, "pr_number": 4781, "impact": None})),
    ])
    dossier = _go(f"experience:{EVENT_ID}", db)
    assert dossier.plain.strip()
    assert "code record" in dossier.plain and "noticed" not in dossier.plain
    assert any(hop.ref == f"review_brief:{BRIEF}" for hop in dossier.trail)
    assert dossier.trail or dossier.gaps


def test_review_brief_opens_the_mirror_and_points_at_the_field_note_command():
    db = FakeDb([
        ("body_change_review_event", rows({
            "brief_id": BRIEF, "pr_number": 4781, "impact": None, "status": "written",
            "body_map": [], "write_body_map": [{"organ_id": "organ:aaaaaaaaaa"}],
            "flags": {"atlas_gap": True},
        })),
    ])
    dossier = _go(f"review_brief:{BRIEF}", db)
    assert "code record" in dossier.plain and "noticed" not in dossier.plain
    assert "Organs (from changed files): organ:aaaaaaaaaa" in dossier.plain and "atlas_gap" in dossier.plain
    assert "dig field-note 4781" in dossier.plain and "dig review-brief" in dossier.plain
    assert any("no experience row" in gap for gap in dossier.gaps)
    assert dossier.plain.strip() and (dossier.trail or dossier.gaps)


def test_the_letter_cite_opens_the_same_brief():
    db = FakeDb([
        ("body_change_review_event", rows({
            "brief_id": BRIEF, "pr_number": 4781, "impact": None,
            "refused_impact": "the grasp changed",
            "refusal_reason": "every impact sentence carries a label",
            "body_map": [], "write_body_map": [{"organ_id": "organ:aaaaaaaaaa"}],
            "flags": {},
        })),
    ])
    dossier = _go(f"rb:{BRIEF.split(':', 1)[1]}", db)
    assert dossier.ref.startswith("rb:")
    assert "code record, impact refused: every impact sentence carries a label" in dossier.plain
    assert "noticed" not in dossier.plain
    assert "dig field-note 4781" in dossier.plain


def test_the_experience_names_a_refused_impact_and_its_reason():
    db = FakeDb([
        ("WHERE event_id = :id", rows(_event())),
        ("body_change_review_event", rows({
            "brief_id": BRIEF, "pr_number": 4781, "impact": None,
            "refused_impact": "the grasp changed",
            "refusal_reason": "every impact sentence carries a label",
        })),
    ])
    dossier = _go(f"experience:{EVENT_ID}", db)
    assert "code record, impact refused: every impact sentence carries a label" in dossier.plain
    assert "noticed" not in dossier.plain


def test_a_bad_review_brief_id_is_unknown_and_a_missing_row_is_a_dossier():
    with pytest.raises(SkyRefUnknown):
        _go("review_brief:not-a-brief", FakeDb([]))
    missing = _go(f"review_brief:{BRIEF}", FakeDb([]))
    assert "not found" in missing.title.lower()
    assert missing.plain.strip()


def test_the_review_brief_sql_reads_named_keys_and_both_body_maps():
    sql = " ".join(REVIEW_BRIEF_SQL.split())
    assert "body_map" in sql and "write_body_map" in sql
    assert "SELECT *" not in sql
