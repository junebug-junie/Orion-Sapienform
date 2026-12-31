"""A visit's faces against the labelled album: pure rules, and what they do to "who"."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
for p in (str(REPO), str(SERVICE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import visit_faces as vf  # noqa: E402
from app.vision_office_sessions import Record, still_here, who_of_session  # noqa: E402
from app.vision_person_model import Crop, unit  # noqa: E402

PRIOR = {"Juniper": 0.9}
AXIS = np.eye(8)


def crops(axis: int, n: int, *, off: int = 7, tilt: float = 0.0, tag: str = "a"):
    """n faces near one axis; ``tilt`` leans them toward another."""
    v = unit(AXIS[axis] + tilt * AXIS[off])
    return [Crop(f"{tag}{axis}-{i}", f"g{tag}{axis}", "2026-12-01", {vf.FACE: v}) for i in range(n)]


def album(**extra):
    return {"Juniper": {1: crops(0, 6)}, "Sibling": {1: crops(1, 6)}, **extra}


def seen(axis: int, n: int = 10, **kw):
    return crops(axis, n, tag="v", **kw)


def test_faces_like_the_labelled_pictures_fit():
    r = vf.read_visit(seen(0, 3), "juniper", album())
    assert r.verdict == vf.FITS and r.score == pytest.approx(1.0) and r.lead == pytest.approx(1.0)


def test_faces_like_somebody_else_are_a_misfit_and_name_nobody():
    r = vf.read_visit(seen(1), "Juniper", album())
    assert r.verdict == vf.MISFIT and not hasattr(r, "person")


def test_too_few_faces_say_nothing_and_a_misfit_needs_a_longer_look():
    assert vf.read_visit(seen(0, vf.MIN_FACES - 1), "Juniper", album()).verdict == vf.UNSURE
    assert vf.read_visit(seen(1, vf.MISFIT_MIN_FACES - 1), "Juniper", album()).verdict == vf.UNSURE
    assert vf.read_visit(seen(1, vf.MISFIT_MIN_FACES), "Juniper", album()).verdict == vf.MISFIT


def test_no_album_or_a_thin_one_is_unsure_never_a_misfit():
    assert vf.read_visit(seen(0), "Juniper", {}).verdict == vf.UNSURE
    assert vf.read_visit(seen(1), "Juniper", {"Juniper": {1: crops(0, vf.MIN_ALBUM_FACES - 1)}}).verdict == vf.UNSURE


@pytest.mark.parametrize("score, lead, want", [
    (0.60, 0.01, vf.FITS), (0.60, None, vf.UNSURE), (0.59, 0.30, vf.UNSURE),
    (0.80, 0.0, vf.UNSURE),              # as much like somebody else: not said to be her
    (0.39, 0.10, vf.MISFIT), (0.41, 0.0, vf.UNSURE),
    (0.55, -0.16, vf.MISFIT), (0.55, -0.14, vf.UNSURE), (None, None, vf.UNSURE)])
def test_bars(score, lead, want):
    assert vf.judge(score, lead, 20) == want


def test_a_refused_picture_that_is_closer_lowers_the_score():
    refused = {"Juniper": {1: crops(0, 6), -1: crops(0, 1, tilt=1.0, tag="no")}, "Sibling": {1: crops(1, 6)}}
    look = seen(0, tilt=1.0)
    assert vf.scores(look, "Juniper", refused)[0] < vf.scores(look, "Juniper", album())[0]


def test_nobody_to_compare_with_is_not_a_fit():
    alone = {"Juniper": {1: crops(0, 6)}, "Sibling": {1: crops(1, vf.MIN_ALBUM_FACES - 1)}}
    r = vf.read_visit(seen(0), "Juniper", alone)
    assert r.score == pytest.approx(1.0) and r.lead is None and r.verdict == vf.UNSURE and r.album == 6


# ---------------------------------------------------------------- "who is here now"


def test_somebody_who_just_took_the_chair_ends_the_name_though_the_average_still_fits():
    look, newest = seen(0, 30) + seen(1, 6), seen(1, 6)
    assert vf.read_visit(look, "Juniper", album()).verdict == vf.FITS
    for held in (False, True):
        r = vf.read_now(look, newest, "Juniper", album(), held=held)
        assert r.verdict == vf.UNSURE and r.newest == pytest.approx(0.0)
    assert vf.read_now(look, seen(0, 6), "Juniper", album()).verdict == vf.FITS
    # Nobody's face lately: whoever sits there looks away, and may not be her.
    r = vf.read_now(look, seen(0, vf.MIN_FACES - 1), "Juniper", album(), held=True)
    assert r.verdict == vf.UNSURE and not r.full


@pytest.mark.parametrize("score, lead, held, want", [
    (0.61, 0.01, False, vf.FITS), (0.61, -0.05, False, vf.UNSURE), (0.61, -0.05, True, vf.FITS),
    (0.56, 0.05, True, vf.FITS), (0.54, 0.05, True, vf.UNSURE), (0.61, -0.07, True, vf.UNSURE),
    (0.61, None, True, vf.UNSURE), (0.30, 0.05, True, vf.MISFIT)])
def test_a_verdict_is_held_over_a_small_dip_only(monkeypatch, score, lead, held, want):
    monkeypatch.setattr(vf, "scores", lambda *_a, **_k: (score, lead))
    r = vf.read_now(seen(0), seen(0, 3), "Juniper", album(), held=held)
    assert r.verdict == want and r.full == (want == vf.FITS and score >= vf.FITS_AT and lead > 0)


@pytest.mark.parametrize("verdict, newest, lead, want", [
    (vf.MISFIT, None, None, True), (vf.UNSURE, 0.39, 0.0, True), (vf.UNSURE, 0.48, -0.16, True),
    (vf.UNSURE, 0.41, -0.14, False), (vf.UNSURE, None, None, False), (None, None, None, False)])
def test_three_newest_faces_can_take_a_claim_back(verdict, newest, lead, want):
    assert vf.clearly_not(verdict, newest, lead) is want


def test_a_name_leaves_with_its_person():
    now = datetime(2026, 12, 23, 20, 0, tzinfo=timezone.utc)
    hers, other = Record("r1", label="Juniper"), Record("r2")
    seen_at = lambda **ago: {k: [("s", now - timedelta(minutes=30), now - timedelta(minutes=m))] for k, m in ago.items()}
    assert still_here([hers, other], seen_at(r1=1, r2=0), now, misfit=True, usual="Juniper") == [hers, other]
    assert still_here([hers, other], seen_at(r1=9, r2=0), now, misfit=False, usual="Juniper") == [other]
    assert still_here([hers], seen_at(r1=9), now, misfit=False, usual="Juniper") == [hers]        # nobody else came
    assert still_here([hers], seen_at(r1=9), now, misfit=True, usual="Juniper") == []
    # The faces were only compared with hers: they say nothing against somebody else's name.
    sibling = Record("r4", label="Sibling")
    assert still_here([sibling], seen_at(r4=9), now, misfit=True, usual="juniper") == [sibling]
    matched = Record("r3", guess="Juniper", band="accept")
    assert still_here([matched, other], seen_at(r3=9, r2=0), now, misfit=False, usual="Juniper") == [other]


# ---------------------------------------------------------------- what "who" says


def who(face, *, peak=1, records=(), **kw):
    return who_of_session(list(records), peak_people=peak, prior=PRIOR, face=face, **kw)


def test_the_face_replaces_the_guess_and_says_so():
    w = who(vf.FITS)
    assert w["text"] == "Juniper (from the face)" and w["people"][0]["basis"] == "face" and w["unknown"] == 0
    assert who(vf.UNSURE)["text"] == "Juniper (probably)"
    assert who_of_session([], peak_people=1, prior=PRIOR)["text"] == "Juniper (probably)"


def test_a_misfit_takes_the_guess_away_and_is_someone_unknown():
    for records in ((), (Record("r1", guess="Juniper", band="unsure", basis="prior"),), (Record("r1"),),
                    (Record("r1", guess="Juniper", band="unsure", basis="evidence"),)):
        w = who(vf.MISFIT, records=records)
        assert w["text"] == "someone I don't know" and w["unknown"] == 1 and "face" in w["unknown_reason"], records


def test_with_two_in_view_a_misfit_may_be_the_other_ones_face():
    assert who(vf.MISFIT, peak=2)["text"] == "Juniper (probably) and someone I don't know"
    assert who(vf.FITS, peak=2)["text"] == "Juniper (from the face) and someone I don't know"


def test_junipers_own_word_outranks_the_face():
    named = Record("r1", label="Juniper")
    assert who(vf.MISFIT, records=[named])["text"] == "Juniper"
    assert who(vf.FITS, records=[named])["text"] == "Juniper"
    not_her = Record("r1", ruled_out=frozenset({"juniper"}))
    assert who(vf.FITS, records=[not_her])["text"] == "someone I don't know"
    matched = Record("r1", guess="Juniper", band="accept")
    assert who(vf.MISFIT, records=[matched])["text"] == "Juniper (matched)"


def test_no_prior_no_name_from_a_face():
    assert who_of_session([], peak_people=1, prior={}, face=vf.FITS)["text"] == "someone I don't know"
