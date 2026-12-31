"""Person learning, Phase 1 (2026-10-20): albums from Juniper's answers,
learned accept/reject bars, "probably X" guesses.

Pure rules first. Then the cycle against a REAL Postgres with the walkway
migrations plus manual_migration_vision_person_album_v1.sql applied. That part
runs only when ``ORION_TEST_PG_URI`` points at a throwaway database -- it
TRUNCATEs the walkway tables -- e.g.:

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55499:5432 postgres:16-alpine
    for f in walkway_camera_v1 walkway_privacy_v2 vision_confirm_asks_v1 vision_ask_names_v1 \\
             vision_split_v1 vision_osnet_shadow_v1 vision_person_album_v1 vision_person_basis_v1 vision_person_age_veto_v1 person_record_v1; do
      docker exec -i pg psql -U postgres < services/orion-sql-db/manual_migration_$f.sql; done
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55499/postgres pytest tests/test_vision_person_model.py
"""
from __future__ import annotations

import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
for p in (str(SERVICE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import vision_person_model as pm  # noqa: E402

NOW = datetime(2026, 10, 20, 18, 0, tzinfo=timezone.utc)
ZONE = __import__("zoneinfo").ZoneInfo("America/Denver")
CFG = pm.PersonModelConfig()


def _vec(*xs: float, dim: int = 8) -> np.ndarray:
    return pm.unit(list(xs) + [0.0] * (dim - len(xs)))


def _crop(cid: str, cluster: str, day: str, body, face=None) -> pm.Crop:
    vecs = {"body": pm.unit(body)}
    if face is not None:
        vecs["face"] = pm.unit(face)
    return pm.Crop(cid, cluster, day, vecs)


def _person(name: str, axis: int, clusters: int, per: int = 3, spread: float = 0.05, seed: int = 0):
    """``clusters`` clusters on different days, each ``per`` crops near one axis."""
    rng = np.random.default_rng(seed + axis)
    out = []
    for k in range(clusters):
        for j in range(per):
            v = np.zeros(8)
            v[axis] = 1.0
            v += rng.normal(0, spread, 8)
            out.append(_crop(f"{name}-{k}-{j}", f"{name}-c{k}", f"2026-10-{k + 1:02d}", v))
    return out


def _street(n: int = 170, seed: int = 3) -> dict:
    """``n`` unnamed one-visit clusters pointing nowhere in particular. With 8
    people, alpha / 8 needs about 160 impostor clusters before a bar can arm."""
    rng = np.random.default_rng(seed)
    return {f"st{i}": [_crop(f"st{i}-{j}", f"st{i}", "2026-10-12", rng.normal(0, 1, 8)) for j in range(3)]
            for i in range(n)}


# --- conformal bars ----------------------------------------------------------------------------------


def test_accept_bar_needs_19_impostors() -> None:
    assert pm.conformal_accept_at([0.1] * 18, 0.05) is None
    imp = [i / 100 for i in range(19)]
    assert pm.conformal_accept_at(imp, 0.05) == max(imp)      # rank ceil(0.95 * 20) = 19
    imp = [i / 100 for i in range(39)]
    assert pm.conformal_accept_at(imp, 0.05) == sorted(imp)[37]  # rank ceil(0.95 * 40) = 38


def test_reject_bar_needs_19_genuine() -> None:
    assert pm.conformal_reject_below([0.9] * 18, 0.05) is None
    gen = [0.5 + i / 100 for i in range(19)]
    assert pm.conformal_reject_below(gen, 0.05) == min(gen)


def test_three_bands_never_two() -> None:
    bar = pm.Bar("Juniper", "body", accept_at=0.9, reject_below=0.5, n_genuine=19, n_impostor=19)
    assert pm.band(0.95, bar) == "accept"
    assert pm.band(0.9, bar) == "unsure"        # accept is strictly above the bound
    assert pm.band(0.7, bar) == "unsure"
    assert pm.band(0.4, bar) == "reject"
    open_bar = pm.Bar("Juniper", "body", None, None, 3, 3)
    assert {pm.band(s, open_bar) for s in (0.0, 0.5, 1.0)} == {"unsure"}   # no bars = ask only


# --- scores ------------------------------------------------------------------------------------------


def test_a_minus_one_exemplar_lowers_the_score_for_that_person() -> None:
    album = {"Juniper": {1: _person("j", 0, 3)}}
    stranger = [_crop(f"s{i}", "stranger", "2026-10-09", _vec(1, 0.6)) for i in range(3)]
    before = pm.score_cluster(stranger, "Juniper", "body", album, CFG)
    lookalike = [_crop(f"n{i}", "other", "2026-10-08", _vec(1, 0.6)) for i in range(3)]
    album["Juniper"][-1] = lookalike
    after = pm.score_cluster(stranger, "Juniper", "body", album, CFG)
    assert after < before


def test_a_cluster_never_scores_against_its_own_crops() -> None:
    own = _person("j", 0, 1)
    album = {"Juniper": {1: own}}
    assert pm.score_cluster(own, "Juniper", "body", album, CFG) is None


def test_genuine_scores_are_cross_day_only() -> None:
    """Two clusters on ONE day: no genuine score survives, so no accept band
    (a channel that only matches same-day clothes)."""
    same_day = [_crop(c.crop_id, c.cluster, "2026-10-01", c.vecs["body"]) for c in _person("j", 0, 2)]
    album = {"Juniper": {1: same_day}, **{f"p{i}": {1: _person(f"p{i}", i, 2)} for i in range(1, 6)}}
    fit = pm.fit_bar("Juniper", "body", album, CFG, _street())
    assert fit.genuine_crops == [] and fit.genuine_clusters == [] and len(fit.impostor_clusters) >= 19
    assert fit.bar.accept_at is None
    # Three clusters on three days do earn one.
    three_days = {**album, "Juniper": {1: _person("j", 0, 3)}}
    assert pm.fit_bar("Juniper", "body", three_days, CFG, _street()).bar.accept_at is not None


def test_a_bar_needs_three_held_out_visits_and_half_of_them_above() -> None:
    album = {"Juniper": {1: _person("j", 0, 2)}, **{f"p{i}": {1: _person(f"p{i}", i, 2)} for i in range(1, 6)}}
    assert pm.fit_bar("Juniper", "body", album, CFG, _street()).bar.accept_at is None   # 2 visits: not enough
    # 3 visits, but two look nothing like the third: fewer than half clear the bar.
    odd = [_crop(f"jo{k}-{j}", f"jo{k}", f"2026-10-0{k + 5}", _vec(*([0.0] * (k + 2)), 1.0)) for k in range(2)
           for j in range(3)]
    album["Juniper"][1] = _person("j", 0, 1) + odd
    assert pm.fit_bar("Juniper", "body", album, CFG, _street()).bar.accept_at is None


def test_a_well_separated_person_gets_an_accept_bar_and_strangers_do_not_pass() -> None:
    album = {"Juniper": {1: _person("j", 0, 4)}, **{f"p{i}": {1: _person(f"p{i}", i, 2)} for i in range(1, 8)}}
    new_visit = [_crop(f"jn{i}", "jnew", "2026-10-15", _vec(1, 0.02 * i)) for i in range(3)]
    stranger = [_crop(f"sn{i}", "snew", "2026-10-15", _vec(*([1.0] * 8))) for i in range(3)]  # near nobody
    # The two new clusters arrived after the last fit (they are not in its street).
    fit = pm.fit_bar("Juniper", "body", album, CFG, _street())
    assert fit.bar.accept_at is not None and len(fit.impostor_clusters) >= 19
    bars = pm.fit_all(album, CFG, _street())
    got = {g["individual_id"]: g for g in pm.attribute({"jnew": new_visit, "snew": stranger}, album, bars, {}, CFG)}
    assert got["jnew"]["person_label"] == "Juniper" and got["jnew"]["band"] == "accept"
    assert got.get("snew", {}).get("band") != "accept"


def test_the_street_raises_the_bar_named_people_alone_do_not() -> None:
    """Live 2026-10-20: calibrated only on other named people, ~9% of street
    clusters cleared a person's bar. Street look-alikes must raise it."""
    album = {"Juniper": {1: _person("j", 0, 4)}, **{f"p{i}": {1: _person(f"p{i}", i, 3)} for i in range(1, 8)}}
    lookalikes = {f"la{i}": [_crop(f"la{i}-{j}", f"la{i}", "2026-10-12", _vec(1, 0.35 + 0.01 * i, 0.1 * j))
                             for j in range(3)] for i in range(25)}
    plain = pm.fit_bar("Juniper", "body", album, CFG, _street()).bar.accept_at
    crowded = pm.fit_bar("Juniper", "body", album, CFG, {**_street(), **lookalikes}).bar.accept_at
    assert plain is not None and (crowded is None or crowded > plain)


def test_street_accepts_stay_near_alpha_over_people() -> None:
    """Review finding: the street is fitted on AND guessed on, so about
    alpha / people of it clears an armed bar. Here the street is all strangers."""
    album = {"Juniper": {1: _person("j", 0, 4)}, **{f"p{i}": {1: _person(f"p{i}", i, 3)} for i in range(1, 8)}}
    street = _street(400)
    bars = pm.fit_all(album, CFG, street)
    per_person: dict = {}
    for g in pm.attribute(street, album, bars, {}, CFG):
        if g["band"] == "accept":
            per_person[g["person_label"]] = per_person.get(g["person_label"], 0) + 1
    bound = len(street) * CFG.alpha / len(album)          # ~2.5 here
    assert all(n <= 2 * bound + 1 for n in per_person.values()), per_person
    # Below about 2 x people / alpha impostor clusters the bound is the street's
    # maximum and no street cluster can be accepted at all.
    small = _street(100)
    small_bars = pm.fit_all(album, CFG, small)
    assert not [g for g in pm.attribute(small, album, small_bars, {}, CFG) if g["band"] == "accept"]


def test_a_street_cluster_juniper_ruled_out_is_one_impostor_not_two() -> None:
    album = {"Juniper": {1: _person("j", 0, 3)}, "B": {1: _person("b", 1, 2)}}
    street = _street(20)
    album["Juniper"][-1] = street["st0"][:1]          # she said a crop of st0 is not Juniper
    fit = pm.fit_bar("Juniper", "body", album, CFG, street)
    assert len(fit.impostor_clusters) == 2 + 20         # B's 2 clusters + the street, st0 once


def test_accepted_for_two_people_is_downgraded_to_unsure() -> None:
    bars = {("A", "body"): pm.Bar("A", "body", 0.1, None, 19, 19), ("B", "body"): pm.Bar("B", "body", 0.1, None, 19, 19)}
    album = {"A": {1: _person("a", 0, 2)}, "B": {1: _person("b", 0, 2, seed=7)}}
    cl = [_crop("x", "x", "2026-10-09", _vec(1))]
    (g,) = pm.attribute({"x": cl}, album, bars, {}, CFG)
    assert g["band"] == "unsure"


def test_a_person_juniper_ruled_out_is_never_guessed() -> None:
    bars = {("A", "body"): pm.Bar("A", "body", 0.1, None, 19, 19)}
    album = {"A": {1: _person("a", 0, 2)}}
    cl = [_crop("x", "x", "2026-10-09", _vec(1))]
    assert pm.attribute({"x": cl}, album, bars, {"x": {"a"}}, CFG) == []   # blocks are casefolded


def test_face_channel_when_both_sides_have_faces_else_fallback() -> None:
    album = {"A": {1: [_crop("a", "ca", "2026-10-01", _vec(1), face=_vec(0, 1))]}}
    bars = {("A", "face"): pm.Bar("A", "face", 0.5, None, 19, 19), ("A", "body"): pm.Bar("A", "body", None, None, 0, 0)}
    with_face = [_crop("x", "x", "2026-10-02", _vec(1), face=_vec(0, 1))]
    no_face = [_crop("y", "y", "2026-10-02", _vec(1))]
    assert pm.pick_channel(with_face, "A", bars, album, CFG) == "face"
    assert pm.pick_channel(no_face, "A", bars, album, CFG) == "body"
    # A face bar that can never decide (too few impostors) does not shadow body.
    bars[("A", "face")] = pm.Bar("A", "face", None, None, 3, 8)
    assert pm.pick_channel(with_face, "A", bars, album, CFG) == "body"


# --- purity, names, album -----------------------------------------------------------------------------


def test_split_cosine_sees_two_people_in_one_cluster() -> None:
    one = [_vec(1, 0.01 * i) for i in range(6)]
    two = [_vec(1, 0.01 * i) for i in range(3)] + [_vec(0, 1, 0.01 * i) for i in range(3)]
    assert pm.split_cosine(one) > 0.99
    assert pm.split_cosine(two) < 0.1
    assert pm.split_cosine(one[:3]) is None          # too few crops to judge


def test_same_sighting_floor_is_a_low_percentile_of_within_sighting_pairs() -> None:
    groups = [[_vec(1, 0.1 * j) for j in range(5)] for _ in range(4)]
    floor = pm.same_sighting_floor(groups)
    assert floor is not None and 0.9 < floor < 1.0
    assert pm.same_sighting_floor([[_vec(1)]]) is None


def test_names_differing_only_in_case_are_one_person() -> None:
    assert pm.canonical_names(["Juniper", "juniper", "Juniper", " PersonA "]) == {"juniper": "Juniper", "persona": "PersonA"}


def test_a_not_x_written_under_another_casing_still_counts() -> None:
    crops = {"c1": _crop("c1", "k", "2026-10-01", _vec(1)), "c2": _crop("c2", "k", "2026-10-01", _vec(1))}
    album = pm.build_album([("Juniper", "c1", 1), ("Juniper", "c2", 1), ("juniper", "c2", -1)], crops)
    assert list(album) == ["Juniper"]
    assert [c.crop_id for c in album["Juniper"][1]] == ["c1"] and [c.crop_id for c in album["Juniper"][-1]] == ["c2"]


def test_is_this_x_question_counts_in_plain_english() -> None:
    from app import vision_individuals as vi

    assert vi.person_confirm_question(person="Juniper", sighting_count=1, distinct_days=1).endswith(
        "I have seen them 1 time over 1 day.")
    assert vi.person_confirm_question(person="Juniper", sighting_count=4, distinct_days=2).endswith(
        "I have seen them 4 times over 2 days.")


def test_a_crop_marked_not_x_is_never_in_xs_positive_album() -> None:
    crops = {"c1": _crop("c1", "k", "2026-10-01", _vec(1)), "c2": _crop("c2", "k", "2026-10-01", _vec(1))}
    album = pm.build_album([("A", "c1", 1), ("A", "c2", 1), ("A", "c2", -1), ("A", "gone", 1)], crops)
    assert [c.crop_id for c in album["A"][1]] == ["c1"]
    assert [c.crop_id for c in album["A"][-1]] == ["c2"]


def test_migration_declares_its_consumers_and_is_additive() -> None:
    sql = (REPO / "services/orion-sql-db/manual_migration_vision_person_album_v1.sql").read_text()
    assert sql.splitlines()[0] == "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer"
    body = "\n".join(line for line in sql.splitlines() if not line.startswith("--")).upper()
    assert "DROP" not in body and "DELETE" not in body and "UPDATE" not in body


# --- confirmed pictures teach the model (picture_same, 2026-11-24) ---------------------------------------

NAMES = {"juniper": "Juniper", "persona": "PersonA"}


def _v(crop, verdict, name="Juniper", label="Juniper", kind="person", ask="ask-1"):
    return (crop, ask, verdict, name, label, kind)


def test_a_same_picture_is_a_positive_for_the_groups_name() -> None:
    rows, st = pm.picture_same_exemplars([_v("c1", "same", name="juniper", label="juniper")], NAMES, set(), set())
    assert rows == [{"person": "Juniper", "crop_id": "c1", "polarity": 1, "source": "picture_same",
                     "ask_id": "ask-1"}]
    assert st["picture_same_positives"] == 1


def test_a_different_picture_is_never_a_positive_for_that_name() -> None:
    rows, _ = pm.picture_same_exemplars([_v("c1", "different")], NAMES, set(), set())
    assert rows == []
    # A picture she said "same" on once and "not Juniper" on elsewhere stays out.
    rows, st = pm.picture_same_exemplars([_v("c2", "same")], NAMES, set(), {("juniper", "c2")})
    assert rows == [] and st["picture_same_ruled_out"] == 1


def test_an_unsure_picture_is_ignored() -> None:
    rows, st = pm.picture_same_exemplars([_v("c1", "unsure", name=None)], NAMES, set(), set())
    assert rows == [] and st["picture_same_seen"] == 0


def test_a_picture_the_group_already_counts_is_not_counted_twice() -> None:
    rows, st = pm.picture_same_exemplars([_v("c1", "same"), _v("c3", "same", ask="ask-2"),
                                          _v("c3", "same", ask="ask-3")], NAMES, {("juniper", "c1")}, set())
    assert [(r["crop_id"], r["ask_id"]) for r in rows] == [("c3", "ask-2")]
    assert st["picture_same_already_counted"] == 2


def test_a_picture_now_in_a_group_with_another_name_teaches_nothing() -> None:
    rows, st = pm.picture_same_exemplars(
        [_v("c1", "same") + ("PersonA",), _v("c2", "same") + ("juniper",), _v("c3", "same") + (None,)],
        NAMES, set(), set())
    assert [r["crop_id"] for r in rows] == ["c2", "c3"] and st["picture_same_moved"] == 1


def test_a_renamed_group_or_a_non_person_group_teaches_nothing() -> None:
    rows, st = pm.picture_same_exemplars(
        [_v("c1", "same", name="PersonB", label="PersonC"), _v("c2", "same", name="Pet", label="Pet", kind="dog"),
         _v("c3", "same", label=None), _v("c4", "same", name=None, label="PersonA")], NAMES, set(), set())
    assert [(r["person"], r["crop_id"]) for r in rows] == [("PersonA", "c4")]
    assert st["picture_same_name_changed"] == 1 and st["picture_same_not_person"] == 2


def test_picture_same_positives_ship_on_and_the_flag_turns_them_off() -> None:
    from app.settings import Settings
    from app.vision_individuals_loop import person_model_config

    assert pm.PersonModelConfig().picture_same_positives is True
    assert person_model_config(Settings()).picture_same_positives is True
    off = person_model_config(Settings(VISION_PERSON_PICTURE_SAME_POSITIVES=False))
    assert off is not None and off.picture_same_positives is False
    # Always reconciled: flag off revokes the rows instead of leaving them behind.
    assert pm.PICTURE_SAME_SOURCE in pm.RECONCILED_SOURCES


def test_settings_ship_the_model_on_and_off_means_no_config() -> None:
    from app.settings import Settings
    from app.vision_individuals_loop import person_model_config

    cfg = person_model_config(Settings())
    assert cfg is not None and cfg.alpha == 0.05 and cfg.top_k == 3 and cfg.fallback_channel == "body"
    assert person_model_config(Settings(VISION_PERSON_MODEL_ENABLED=False)) is None


def test_eval_mcnemar_is_exact_and_two_sided() -> None:
    sys.path.insert(0, str(SERVICE / "evals"))
    from run_person_recognition_eval import auc, mcnemar_p

    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(6, 0) == pytest.approx(2 / 64)      # 2 * 0.5**6
    assert mcnemar_p(5, 0) > 0.05                       # 5 wins and no losses is not enough
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0 and auc([0.5], [0.5]) == 0.5


# --- alpha split over real people, longer face street (2026-11-03) ---------------------------------------


def _things(names, clusters: int = 2, seed: int = 11) -> dict:
    """Album labels that are not one person (a decoration, a role): random directions."""
    rng = np.random.default_rng(seed)
    return {n: {1: [_crop(f"{n}-{k}-{j}", f"{n}-c{k}", f"2026-10-{k + 1:02d}", rng.normal(0, 1, 8))
                    for k in range(clusters) for j in range(3)]} for n in names}


def test_not_a_person_labels_do_not_widen_the_alpha_split() -> None:
    """Live 2026-11-03: 16 album labels, 4 not one real person (a decoration, two
    delivery roles, a pair). Counting them made a bar need 319 impostor clusters, not 259."""
    people = {"Juniper": {1: _person("j", 0, 4)}, **{f"p{i}": {1: _person(f"p{i}", i, 2)} for i in range(1, 8)}}
    album = {**people, **_things(["skeleton", "Mail carrier", "UPS delivery", "A and B"])}
    not_people = frozenset({"skeleton", "mail carrier", "ups delivery", "a and b"})
    assert pm.people_count(album, CFG, not_people) == 8 and pm.people_count(album, CFG) == 12
    # 170 street + 7 x 2 people + 4 x 2 things = 192 impostor clusters: alpha / 12
    # needs 193 (no bar), alpha / 8 needs 192.
    split_all = pm.fit_bar("Juniper", "body", album, CFG, _street())
    split_people = pm.fit_bar("Juniper", "body", album, CFG, _street(), not_people)
    assert len(split_people.impostor_clusters) == 192
    assert split_all.bar.accept_at is None and split_people.bar.accept_at is not None
    # The things keep their albums and bars, and still count as impostors.
    bars = pm.fit_all(album, CFG, _street(), not_people=not_people)
    assert ("skeleton", "body") in bars and bars[("Juniper", "body")].accept_at is not None
    assert pm.people_count(album, CFG, frozenset({"SKELETON"})) == 12      # names arrive casefolded


def test_a_sitting_answer_on_an_unnamed_group_does_not_raise_that_persons_own_bar() -> None:
    """"Yes, that was A" (source visit_right) is about pictures in a group nobody has named: still street, and it looks like A."""
    mine = [_crop(f"m{j}", "unnamed", "2026-10-13", _vec(1)) for j in range(3)]
    album = {"A": {1: _person("a", 0, 4) + mine[:1]}, "B": {1: _person("b", 1, 2)}}
    street = _street()
    alone = pm.fit_bar("A", "body", album, CFG, street)
    beside = pm.fit_bar("A", "body", album, CFG, {**street, "unnamed": mine})
    assert alone.bar.accept_at is not None and beside.bar.accept_at == alone.bar.accept_at
    # For B it is still somebody else.
    assert len(pm.fit_bar("B", "body", album, CFG, {**street, "unnamed": mine}).impostor_clusters) > len(
        pm.fit_bar("B", "body", album, CFG, street).impostor_clusters)


def test_a_not_a_person_label_never_gets_an_accept_bar() -> None:
    """Review finding: "probably A and B" names known people. A label outside the
    split must not be able to accept, or the split no longer bounds false accepts."""
    album = {"A and B": {1: _person("ab", 0, 4)}, **{f"p{i}": {1: _person(f"p{i}", i, 2)} for i in range(1, 8)}}
    armed = pm.fit_bar("A and B", "body", album, CFG, _street())          # counted as a person: arms
    assert armed.bar.accept_at is not None
    fit = pm.fit_bar("A and B", "body", album, CFG, _street(), frozenset({"a and b"}))
    assert fit.bar.accept_at is None and fit.genuine_clusters    # still scored, still asked about
    bars = pm.fit_all(album, CFG, _street(), not_people=frozenset({"a and b"}))
    near = [_crop(f"n{i}", "near", "2026-10-15", _vec(1, 0.02 * i)) for i in range(3)]
    (g,) = pm.attribute({"near": near}, album, bars, {}, CFG)
    assert g["person_label"] == "A and B" and g["band"] == "unsure"


def test_split_people_only_off_is_the_old_split_over_every_label() -> None:
    people = {"Juniper": {1: _person("j", 0, 4)}, **{f"p{i}": {1: _person(f"p{i}", i, 2)} for i in range(1, 8)}}
    album = {**people, **_things(["skeleton", "Mail carrier", "UPS delivery", "A and B"])}
    off = pm.PersonModelConfig(alpha_split_people_only=False)
    not_people = frozenset({"skeleton", "mail carrier", "ups delivery", "a and b"})
    assert pm.people_count(album, off, not_people) == len(album)
    assert pm.fit_bar("Juniper", "body", album, off, _street(), not_people).bar.accept_at is None
    # Off: not_people is ignored entirely, bars equal the old call's.
    assert pm.fit_all(album, off, _street(), not_people=not_people) == pm.fit_all(album, off, _street())


def test_missing_person_tables_mean_everyone_counts_as_a_person() -> None:
    class _Conn:
        def execute(self, *_a, **_k):
            class _R:
                def scalar(self):
                    return True       # to_regclass(...) IS NULL
            return _R()
    assert pm.not_a_person_names(_Conn()) == frozenset()


def _faced(cid: str, cluster: str, day: str, v) -> pm.Crop:
    return _crop(cid, cluster, day, v, face=v)


def test_face_bars_calibrate_on_the_longer_street_body_bars_do_not() -> None:
    rng = np.random.default_rng(5)
    album = {"J": {1: [_faced(f"j{k}{i}", f"jc{k}", f"2026-10-0{k + 1}", _vec(1, 0.01 * i)) for k in range(3)
                       for i in range(3)]}}
    st = lambda pre, n: {f"{pre}{i}": [_faced(f"{pre}{i}-{j}", f"{pre}{i}", "2026-10-12",  # noqa: E731
                                              rng.normal(0, 1, 8)) for j in range(3)] for i in range(n)}
    street = st("now", 10)
    face_street = {**street, **st("old", 25)}
    bars = pm.fit_all(album, CFG, street, face_street)
    assert bars[("J", "face")].n_impostor == 35 and bars[("J", "body")].n_impostor == 10
    old = pm.fit_all(album, CFG, street)          # no face street = the guess street, as before
    assert old[("J", "face")].n_impostor == 10


def test_face_window_not_longer_means_one_street(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(pm, "unnamed_clusters", lambda conn, now, cfg, tz, days=None: calls.append(days) or {"a": []})
    street, face = pm.street_pools(None, NOW, pm.PersonModelConfig(face_candidate_days=30.0), ZONE)
    assert street is face and calls == [None]


def test_settings_ship_the_face_window_and_people_split_on() -> None:
    from app.settings import Settings
    from app.vision_individuals_loop import person_model_config

    cfg = person_model_config(Settings())
    assert cfg.face_candidate_days == 90.0 and cfg.face_candidate_days > cfg.candidate_days
    assert cfg.alpha_split_people_only is True
    off = person_model_config(Settings(VISION_PERSON_FACE_CANDIDATE_DAYS=30, VISION_PERSON_ALPHA_SPLIT_PEOPLE_ONLY=False))
    assert off.face_candidate_days == 30.0 and off.alpha_split_people_only is False
    # The face window is pointless past the prune of unnamed clusters.
    assert cfg.face_candidate_days <= Settings().vision_sighting_retention_days


# --- the cycle against real Postgres --------------------------------------------------------------------

PG = os.getenv("ORION_TEST_PG_URI", "")
needs_pg = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")


@pytest.fixture()
def pg():
    from sqlalchemy import create_engine, text

    engine = create_engine(PG)
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE orion_ask, vision_individual_pair_verdict, vision_individual_sighting, "
                          "vision_individual, vision_ask_picture_verdict, vision_crop_observation, "
                          "vision_person_exemplar, vision_person_bar, vision_person_attribution CASCADE"))
    yield engine
    engine.dispose()


def _add_cluster(conn, iid: str, label, vectors, day: int, *, copied: bool = False) -> None:
    from sqlalchemy import text

    t0 = NOW - timedelta(days=day)
    conn.execute(text(
        "INSERT INTO vision_individual (individual_id, stream_id, kind, centroid, centroid_n, first_seen_at, "
        "last_seen_at, sighting_count, distinct_days, label, label_ask_id, label_copied) "
        "VALUES (:i, 'walkway', 'person', :c, :n, :t, :t, 1, 1, :l, :a, :cp)"),
        {"i": iid, "c": [float(x) for x in vectors[0]], "n": len(vectors), "t": t0, "l": label,
         "a": f"ask-{iid}" if label else None, "cp": copied})
    for j, v in enumerate(vectors):
        conn.execute(text(
            "INSERT INTO vision_crop_observation (crop_id, observation_id, stream_id, observed_at, label, score, "
            "box_xyxy, embedding, individual_id) VALUES (:c, 'obs', 'walkway', :t, 'person', 0.9, '{0,0,1,1}', "
            ":e, :i)"), {"c": f"{iid}-{j}", "t": t0 + timedelta(seconds=j), "e": [float(x) for x in v], "i": iid})


def _world(conn) -> None:
    """Juniper on 4 days, 7 other named people on 2 days each, one unnamed
    cluster that looks like Juniper and one that looks like nobody."""
    rng = np.random.default_rng(1)

    def near(axis, n=3):
        out = []
        for _ in range(n):
            v = np.zeros(8)
            v[axis] = 1.0
            out.append(pm.unit(v + rng.normal(0, 0.05, 8)))
        return out

    for d in range(4):
        _add_cluster(conn, f"jun{d}", "Juniper", near(0), day=d + 2)
    for p in range(1, 8):
        for d in range(2):
            _add_cluster(conn, f"p{p}d{d}", f"Person{p}", near(p), day=d + 2)
    _add_cluster(conn, "unk-j", None, near(0), day=0)
    _add_cluster(conn, "unk-x", None, [pm.unit([1, 1, 1, 1, 1, 1, 1, 1])] * 3, day=0)
    for i in range(170):   # the street the accept bars are calibrated on
        _add_cluster(conn, f"st{i}", None, [pm.unit(rng.normal(0, 1, 8)) for _ in range(3)], day=1)


@needs_pg
def test_cycle_builds_albums_fits_bars_and_guesses(pg) -> None:
    from sqlalchemy import text

    with pg.begin() as conn:
        _world(conn)
        s = pm.run_person_model(conn, NOW, CFG)
    assert s["person_people"] == 8 and s["person_street_clusters"] == 172
    # The pass says how long it held person matching up, and that the batch scored everything.
    assert s["person_model_sec"] >= s["person_scoring_sec"] >= 0
    assert s["person_scores_batched"] > 0 and s["person_clusters_scored_alone"] == 0
    with pg.begin() as conn:
        n = conn.execute(text("SELECT count(*) FROM vision_person_exemplar WHERE revoked_at IS NULL")).scalar()
        assert n == 4 * 3 + 7 * 2 * 3
        bar = conn.execute(text("SELECT n_genuine, n_impostor FROM vision_person_bar "
                                "WHERE person_label='Juniper' AND channel='body'")).one()
        assert bar.n_impostor >= 160
        guesses = {r[0]: (r[1], r[2]) for r in conn.execute(text(
            "SELECT individual_id, person_label, band FROM vision_person_attribution WHERE revoked_at IS NULL"))}
    # The Juniper-like stranger's best guess is Juniper. It sits in the street the bar
    # is fitted on (~190 impostor clusters < 2 x people / alpha), so it is asked about, not accepted.
    assert guesses["unk-j"] == ("Juniper", "unsure")
    assert not [k for k, (_, b) in guesses.items() if b == "accept"]
    # A guess never names the cluster.
    with pg.begin() as conn:
        assert conn.execute(text("SELECT label FROM vision_individual WHERE individual_id='unk-j'")).scalar() is None


@needs_pg
def test_the_live_cycle_applies_the_uniform_veto_and_survives_its_failure(pg, monkeypatch) -> None:
    """Juniper stands in for a uniform wearer here. The Juniper-like stranger is in street clothes."""
    from dataclasses import replace

    from sqlalchemy import text

    monkeypatch.setattr(pm, "UNIFORM_MIN_DAYS", 2)
    monkeypatch.setattr(pm, "UNIFORM_MIN_REFERENCE", 4)
    monkeypatch.setattr(pm, "uniform_mean",
                        lambda crops: 0.01 if list(crops)[0].cluster[:2] in ("ju", "p1", "p2") else -0.06)

    def cycle(cfg, minutes):
        with pg.begin() as conn:
            s = pm.run_person_model(conn, NOW + timedelta(minutes=minutes), cfg)
            return s, {r[0]: r[1] for r in conn.execute(text(
                "SELECT individual_id, person_label FROM vision_person_attribution WHERE revoked_at IS NULL"))}

    with pg.begin() as conn:
        _world(conn)
    off, without = cycle(replace(CFG, uniform_veto_enabled=False), 0)
    assert without["unk-j"] == "Juniper" and off["person_uniform_vetoes"] == off["person_uniform_judged"] == 0
    on, with_it = cycle(CFG, 10)
    assert "unk-j" not in with_it and "person_uniform_veto_error" not in on
    assert on["person_uniform_vetoes"] == on["person_uniform_veto_dropped"] == len(without) - len(with_it) > 0
    assert on["person_uniform_judged"] >= on["person_uniform_vetoes"] and on["person_uniform_unread"] == 0
    assert set(with_it.values()).isdisjoint({"Juniper", "Person1", "Person2"})     # every wearer is ruled out
    assert all(without[k] == v for k, v in with_it.items())                        # no name ever changes

    def broken(crops):
        raise RuntimeError("text vectors are stale")

    monkeypatch.setattr(pm, "uniform_mean", broken)
    s, guesses = cycle(CFG, 20)
    assert guesses == without and s["person_uniform_veto_error"] == "text vectors are stale"

    # Every read empty (another body model): a quiet day and a blind rule must not look alike.
    monkeypatch.setattr(pm, "uniform_mean", lambda crops: None)
    s, guesses = cycle(CFG, 25)
    assert guesses == without and s["person_uniform_judged"] == s["person_uniform_vetoes"] == 0
    assert "no group could be read" in s["person_uniform_veto_error"]
    # One group from a new body model among old ones: no error yet, but it is counted.
    monkeypatch.setattr(pm, "uniform_mean", lambda crops: None if list(crops)[0].cluster == "unk-j" else -0.06)
    s, _guesses = cycle(CFG, 27)
    assert s["person_uniform_unread"] == 1 and "person_uniform_veto_error" not in s

    # A failing QUERY must not poison the transaction for the guesses after it.
    def broken_sql(conn):
        conn.execute(text("SELECT nothing FROM no_such_table"))

    monkeypatch.setattr(pm, "not_a_person_names", broken_sql)
    s, guesses = cycle(replace(CFG, alpha_split_people_only=False), 30)
    assert guesses == without and "no_such_table" in s["person_uniform_veto_error"]


@needs_pg
def test_a_rename_revokes_and_the_refit_moves(pg) -> None:
    from sqlalchemy import text

    with pg.begin() as conn:
        _world(conn)
        pm.run_person_model(conn, NOW, CFG)
        fitted = conn.execute(text("SELECT max(fitted_at) FROM vision_person_bar")).scalar()
    with pg.begin() as conn:
        again = pm.run_person_model(conn, NOW + timedelta(minutes=10), CFG)
        assert again["person_exemplars_added"] == 0 and again["person_exemplars_revoked"] == 0   # idempotent
        conn.execute(text("UPDATE vision_individual SET label='PersonA' WHERE individual_id='jun0'"))
        s = pm.run_person_model(conn, NOW + timedelta(minutes=20), CFG)
    assert s["person_exemplars_revoked"] == 3 and s["person_exemplars_added"] == 3
    with pg.begin() as conn:
        assert conn.execute(text("SELECT max(fitted_at) FROM vision_person_bar")).scalar() > fitted
        assert conn.execute(text("SELECT count(*) FROM vision_person_bar WHERE person_label='PersonA'")).scalar() >= 1


@needs_pg
def test_a_different_picture_rules_its_cluster_out(pg) -> None:
    """Juniper said a crop is not Juniper; once that crop sits in an unnamed
    cluster (a split moved it), the cluster is never guessed as Juniper."""
    from sqlalchemy import text

    with pg.begin() as conn:
        _world(conn)
        conn.execute(text("UPDATE vision_crop_observation SET individual_id='jun0' WHERE crop_id='unk-j-0'"))
        conn.execute(text(
            "INSERT INTO vision_ask_picture_verdict (ask_id, image_ref, picture_index, individual_id, verdict, "
            "crop_id, answered_at) VALUES ('ask-x', 'thumb:x', 0, 'jun0', 'different', 'unk-j-0', :t)"), {"t": NOW})
        conn.execute(text("UPDATE vision_crop_observation SET individual_id='unk-j' WHERE crop_id='unk-j-0'"))
        pm.run_person_model(conn, NOW, CFG)
        got = conn.execute(text("SELECT person_label FROM vision_person_attribution WHERE individual_id='unk-j' "
                                "AND revoked_at IS NULL")).scalar()
    assert got != "Juniper"


@needs_pg
def test_a_mixed_named_cluster_adds_nothing_to_the_album(pg) -> None:
    from sqlalchemy import text

    with pg.begin() as conn:
        _world(conn)
        # Sightings make the same-person floor learnable; one named cluster holds two people.
        for iid in ("jun1", "jun2", "jun3", "p1d0", "p2d0", "p3d0", "p4d0"):
            conn.execute(text(
                "INSERT INTO vision_individual_sighting (sighting_id, individual_id, stream_id, started_at, "
                "ended_at, dwell_sec, observation_count) SELECT 's-' || :i, :i, 'walkway', min(observed_at), "
                "max(observed_at), 0, count(*) FROM vision_crop_observation WHERE individual_id=:i"), {"i": iid})
        mixed = [_vec(1, 0.01 * i) for i in range(3)] + [_vec(0, 0, 0, 0, 0, 1, 0.01 * i) for i in range(3)]
        _add_cluster(conn, "mixed", "Juniper", mixed, day=9)
        s = pm.run_person_model(conn, NOW, CFG)
        n = conn.execute(text("SELECT count(*) FROM vision_person_exemplar e JOIN vision_crop_observation c "
                              "USING (crop_id) WHERE c.individual_id='mixed'")).scalar()
    assert s["person_impure_clusters"] == 1 and n == 0


def _verdict(conn, ask: str, crop: str, iid: str, verdict: str, name=None) -> None:
    from sqlalchemy import text

    conn.execute(text(
        "INSERT INTO vision_ask_picture_verdict (ask_id, image_ref, picture_index, individual_id, verdict, name, "
        "crop_id, answered_at) VALUES (:a, :r, 0, :i, :v, :n, :c, :t)"),
        {"a": ask, "r": f"crop:{crop}", "i": iid, "v": verdict, "n": name, "c": crop, "t": NOW})


@needs_pg
def test_confirmed_pictures_of_an_impure_group_teach_and_the_flag_takes_them_back(pg) -> None:
    from dataclasses import replace

    from sqlalchemy import text

    def album(conn):
        return {(r[0], r[1], r[2], r[3]) for r in conn.execute(text(
            "SELECT person_label, crop_id, polarity, source FROM vision_person_exemplar "
            "WHERE revoked_at IS NULL AND (crop_id LIKE 'mixed-%' OR crop_id = 'jun1-0')"))}

    with pg.begin() as conn:
        _world(conn)
        for iid in ("jun1", "jun2", "jun3", "p1d0", "p2d0", "p3d0", "p4d0"):
            conn.execute(text(
                "INSERT INTO vision_individual_sighting (sighting_id, individual_id, stream_id, started_at, "
                "ended_at, dwell_sec, observation_count) SELECT 's-' || :i, :i, 'walkway', min(observed_at), "
                "max(observed_at), 0, count(*) FROM vision_crop_observation WHERE individual_id=:i"), {"i": iid})
        mixed = [_vec(1, 0.01 * i) for i in range(3)] + [_vec(0, 0, 0, 0, 0, 1, 0.01 * i) for i in range(3)]
        _add_cluster(conn, "mixed", "Juniper", mixed, day=9)
        _verdict(conn, "ask-y", "mixed-0", "mixed", "same", "Juniper")     # "Yes, that's Juniper"
        _verdict(conn, "ask-y", "mixed-1", "mixed", "same", "Juniper")
        _verdict(conn, "ask-u", "mixed-2", "mixed", "unsure")
        _verdict(conn, "ask-n", "mixed-3", "mixed", "different")
        _verdict(conn, "ask-y2", "jun1-0", "jun1", "same", "Juniper")      # its pure group already counts it
        _verdict(conn, "ask-y3", "mixed-3", "mixed", "same", "JUNIPER")    # also said "not Juniper": stays out
        _verdict(conn, "ask-y4", "mixed-4", "mixed", "same", "juniper")    # already +1 from an Is-this-X yes
        conn.execute(text(
            "INSERT INTO vision_person_exemplar (exemplar_id, person_label, crop_id, polarity, source, ask_id) "
            "VALUES ('e-pick', 'juniper', 'mixed-4', 1, 'confirm_pick_yes', 'ask-p')"))
        s = pm.run_person_model(conn, NOW, CFG)
        got = album(conn)
    assert s["person_impure_clusters"] == 1 and s["person_picture_same_exemplars"] == 2
    assert got == {("Juniper", "mixed-0", 1, "picture_same"), ("Juniper", "mixed-1", 1, "picture_same"),
                   ("Juniper", "mixed-3", -1, "picture_different"), ("Juniper", "jun1-0", 1, "cluster_label"),
                   ("juniper", "mixed-4", 1, "confirm_pick_yes")}
    assert s["person_picture_same_exemplars"] == 2
    with pg.begin() as conn:
        assert pm.run_person_model(conn, NOW, CFG)["person_exemplars_added"] == 0     # idempotent
        # A confirmed picture that has left its group still teaches, in the group she confirmed
        # it in (one walk-past stays one group). Without that step an orphan is a group of one.
        conn.execute(text("UPDATE vision_crop_observation SET individual_id = NULL "
                          "WHERE crop_id IN ('mixed-1', 'mixed-4')"))
        album_now, _ = pm.load_album(conn, ZONE)
        assert {c.crop_id: c.cluster for c in album_now["Juniper"][1] if c.crop_id.startswith("mixed-")} == {
            "mixed-0": "mixed", "mixed-1": "mixed", "mixed-4": "mixed"}
        lone = pm.load_crops_by_id(conn, ["mixed-1"], ZONE)
        assert lone["mixed-1"].cluster == "orphan:mixed-1"
        off = pm.run_person_model(conn, NOW, replace(CFG, picture_same_positives=False))
        got = album(conn)
    assert off["person_exemplars_revoked"] == 2 and off["person_picture_same_exemplars"] == 0
    assert got == {("Juniper", "mixed-3", -1, "picture_different"), ("Juniper", "jun1-0", 1, "cluster_label"),
                   ("juniper", "mixed-4", 1, "confirm_pick_yes")}


@needs_pg
def test_her_newest_answer_on_a_picture_wins(pg) -> None:
    """Issue #3854, the live shape: "someone else" then, 22 seconds later, "yes, that's
    Juniper" on the same picture: a +1, no -1. The reverse order: a -1, no +1."""
    from sqlalchemy import text

    t0 = NOW - timedelta(minutes=5)

    def at(conn, ask, crop, iid, verdict, secs, name=None):
        conn.execute(text(
            "INSERT INTO vision_ask_picture_verdict (ask_id, image_ref, picture_index, individual_id, verdict, name, "
            "crop_id, answered_at) VALUES (:a, :r, 0, :i, :v, :n, :c, :t)"),
            {"a": ask, "r": f"crop:{crop}", "i": iid, "v": verdict, "n": name, "c": crop,
             "t": t0 + timedelta(seconds=secs)})

    with pg.begin() as conn:
        _world(conn)
        for iid in ("jun1", "jun2", "jun3", "p1d0", "p2d0", "p3d0", "p4d0"):
            conn.execute(text(
                "INSERT INTO vision_individual_sighting (sighting_id, individual_id, stream_id, started_at, "
                "ended_at, dwell_sec, observation_count) SELECT 's-' || :i, :i, 'walkway', min(observed_at), "
                "max(observed_at), 0, count(*) FROM vision_crop_observation WHERE individual_id=:i"), {"i": iid})
        mixed = [_vec(1, 0.01 * i) for i in range(3)] + [_vec(0, 0, 0, 0, 0, 1, 0.01 * i) for i in range(3)]
        _add_cluster(conn, "mixed", "Juniper", mixed, day=9)
        at(conn, "no-1", "mixed-0", "mixed", "different", 0)
        at(conn, "yes-1", "mixed-0", "mixed", "same", 22, "Juniper")
        at(conn, "yes-2", "mixed-1", "mixed", "same", 0, "Juniper")
        at(conn, "no-2", "mixed-1", "mixed", "different", 22)
        at(conn, "maybe", "mixed-1", "mixed", "unsure", 40)          # unsure never replaces a firm answer
        # "Same person" also means another group with the same name (any casing).
        conn.execute(text("UPDATE vision_individual SET label = 'JUNIPER' WHERE individual_id = 'jun3'"))
        at(conn, "no-3", "mixed-3", "mixed", "different", 0)
        at(conn, "yes-3", "mixed-3", "jun3", "same", 22, "Juniper")
        # Story cards, through the real write path: yes, no, then yes again. The third answer is
        # kept (it is the newest), not dropped as a repeat of the replaced first one.
        from app import vision_individuals as vi

        for k, (verdict, secs) in enumerate((("same", 0), ("different", 22), ("same", 44))):
            name = "Juniper" if verdict == "same" else None
            detail = {"pictures": [{"image_ref": "crop:mixed-2", "index": 0, "verdict": verdict,
                                    "crop_id": "mixed-2", "name": name}]}
            assert vi._record_pictures(conn, vi.picture_rows(f"story-{k}", "mixed", detail,
                                                             t0 + timedelta(seconds=secs)), story_card=True) == 1
        pm.run_person_model(conn, NOW, CFG)
        got = {(r[0], r[1], r[2]) for r in conn.execute(text(
            "SELECT crop_id, polarity, source FROM vision_person_exemplar WHERE revoked_at IS NULL "
            "AND crop_id IN ('mixed-0', 'mixed-1', 'mixed-2', 'mixed-3')"))}
    assert got == {("mixed-0", 1, "picture_same"), ("mixed-1", -1, "picture_different"),
                   ("mixed-2", 1, "picture_same"), ("mixed-3", 1, "picture_same")}


@needs_pg
def test_flag_off_writes_nothing(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    with pg.begin() as conn:
        _world(conn)
    vi.run_one_individuals_cycle(postgres_uri=PG, cfg=vi.IndividualsConfig(), zones_by_stream={},
                                 now=NOW, person_cfg=None)
    with pg.begin() as conn:
        for t in ("vision_person_exemplar", "vision_person_bar", "vision_person_attribution"):
            assert conn.execute(text(f"SELECT count(*) FROM {t}")).scalar() == 0
    summary, _ = vi.run_one_individuals_cycle(postgres_uri=PG, cfg=vi.IndividualsConfig(), zones_by_stream={},
                                              now=NOW, person_cfg=CFG)
    assert summary["person_people"] == 8


# --- "Is this <name>?" asks (2026-10-20) ----------------------------------------------------------------


def _thumb(conn, iid: str, day: int = 0, ref: str = "") -> None:
    """One non-stationary sighting with a picture, so an ask about ``iid`` can show it."""
    from sqlalchemy import text

    t = NOW - timedelta(days=day, minutes=5)
    conn.execute(text(
        "INSERT INTO vision_individual_sighting (sighting_id, individual_id, stream_id, started_at, ended_at, "
        "dwell_sec, observation_count, thumb_ref) VALUES (:s, :i, 'walkway', :t, :t, 0, 1, :th)"),
        {"s": f"s-{iid}", "i": iid, "t": t, "th": ref or "thumb:" + (iid.encode().hex() * 64)[:64]})


def _confirm_world(conn):
    from sqlalchemy import text

    _world(conn)
    pm.run_person_model(conn, NOW, CFG)
    _thumb(conn, "unk-j")
    conn.execute(text("UPDATE vision_individual SET sighting_count = 2 WHERE individual_id = 'unk-j'"))
    return {r[0]: r[1] for r in conn.execute(text(
        "SELECT individual_id, person_label FROM vision_person_attribution WHERE revoked_at IS NULL"))}


@needs_pg
def test_is_this_x_opens_for_the_best_unsure_guess_with_a_picture(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(ask_daily_cap=2, ask_face_min_faces=0)
    with pg.begin() as conn:
        guesses = _confirm_world(conn)
        assert guesses["unk-j"] == "Juniper"
        opened = vi._open_person_confirm_asks(conn, NOW, ZONE, cfg)
    # Only unk-j has a picture: the street clusters without one are skipped, never asked blank.
    assert [(a["source_kind"], a["source_ref"]) for a in opened] == [("vision_person_confirm", "unk-j|Juniper")]
    assert opened[0]["image_refs"] and opened[0]["question"].startswith("Is this Juniper?")
    with pg.begin() as conn:
        assert vi._open_person_confirm_asks(conn, NOW + timedelta(minutes=1), ZONE, cfg) == []   # already open
        day = vi.local_day_start(NOW, ZONE)
        slow = conn.execute(text(vi.ASKED_TODAY_SQL), {"d": day, "face": '["rule:face"]'}).scalar()
        own = conn.execute(text(vi.PERSON_CONFIRM_ASKED_TODAY_SQL), {"d": day}).scalar()
    assert (slow, own) == (0, 1)   # its own cap, not ORION_ASK_DAILY_CAP


@needs_pg
def test_is_this_x_still_asks_when_the_slow_rule_used_the_day(pg) -> None:
    """Regression 2026-10-22: the slow rule opens first and used the shared cap of 2
    every day, so "Is this <name>?" was never asked."""
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(ask_daily_cap=1, person_confirm_ask_daily_cap=1, ask_face_min_faces=0)
    with pg.begin() as conn:
        _confirm_world(conn)
        conn.execute(text(
            "INSERT INTO orion_ask (ask_id, question, source_kind, source_ref, created_at) "
            "VALUES ('ask-slow', 'q', 'vision_individual', 'someone', :t)"), {"t": NOW})
        assert [a["source_ref"] for a in vi._open_person_confirm_asks(conn, NOW, ZONE, cfg)] == ["unk-j|Juniper"]


@needs_pg
def test_is_this_x_stops_at_its_own_daily_cap(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(person_confirm_ask_daily_cap=1, ask_face_min_faces=0)
    with pg.begin() as conn:
        _confirm_world(conn)
        conn.execute(text(
            "INSERT INTO orion_ask (ask_id, question, source_kind, source_ref, status, created_at) "
            "VALUES ('ask-done', 'q', 'vision_person_confirm', 'other|Someone', 'answered', :t)"), {"t": NOW})
        assert vi._open_person_confirm_asks(conn, NOW, ZONE, cfg) == []
        assert len(vi._open_person_confirm_asks(conn, NOW + timedelta(days=1), ZONE, cfg)) == 1


@needs_pg
def test_yes_names_the_cluster_and_the_album_takes_it(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(ask_face_min_faces=0)
    with pg.begin() as conn:
        _confirm_world(conn)
        (ask,) = vi._open_person_confirm_asks(conn, NOW, ZONE, cfg)
        conn.execute(text("UPDATE orion_ask SET status='answered', answer='yes', answered_at=:t WHERE ask_id=:a"),
                     {"t": NOW, "a": ask["ask_id"]})
        vi._apply_answers(conn, NOW)
        row = conn.execute(text("SELECT label, label_ask_id, label_copied FROM vision_individual "
                                "WHERE individual_id='unk-j'")).one()
        assert (row.label, row.label_ask_id, row.label_copied) == ("Juniper", ask["ask_id"], False)
        pm.run_person_model(conn, NOW + timedelta(minutes=10), CFG)
        n = conn.execute(text("SELECT count(*) FROM vision_person_exemplar e JOIN vision_crop_observation c "
                              "USING (crop_id) WHERE c.individual_id='unk-j' AND e.polarity=1 "
                              "AND e.person_label='Juniper' AND e.revoked_at IS NULL")).scalar()
    assert n == 3


@needs_pg
def test_no_rules_the_name_out_for_that_cluster(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(ask_face_min_faces=0)
    with pg.begin() as conn:
        _confirm_world(conn)
        (ask,) = vi._open_person_confirm_asks(conn, NOW, ZONE, cfg)
        conn.execute(text("UPDATE orion_ask SET status='answered', answer='no', answered_at=:t WHERE ask_id=:a"),
                     {"t": NOW, "a": ask["ask_id"]})
        vi._apply_answers(conn, NOW)
        assert conn.execute(text("SELECT label FROM vision_individual WHERE individual_id='unk-j'")).scalar() is None
        negs = conn.execute(text("SELECT count(*) FROM vision_person_exemplar WHERE source='confirm_no' "
                                 "AND person_label='Juniper' AND polarity=-1")).scalar()
        assert negs == 3
        pm.run_person_model(conn, NOW + timedelta(minutes=10), CFG)
        # The answer survives reconciliation, and Orion stops guessing Juniper for it.
        assert conn.execute(text("SELECT count(*) FROM vision_person_exemplar WHERE source='confirm_no' "
                                 "AND revoked_at IS NULL")).scalar() == 3
        got = conn.execute(text("SELECT person_label FROM vision_person_attribution WHERE individual_id='unk-j' "
                                "AND revoked_at IS NULL")).scalar()
        assert got != "Juniper"
        # And never asks the same question again.
        later = vi._open_person_confirm_asks(conn, NOW + timedelta(days=1), ZONE, cfg)
        assert all(a["source_ref"] != "unk-j|Juniper" for a in later)


def _answer_confirm_by_picture(conn, verdicts):
    """Answer the open "Is this Juniper?" card about unk-j picture by picture:
    verdicts[k] for the crop unk-j-<k> (its thumbnail is the picture)."""
    import json

    from sqlalchemy import text

    from app import vision_individuals as vi

    (ask,) = vi._open_person_confirm_asks(conn, NOW, ZONE, vi.IndividualsConfig(ask_face_min_faces=0))
    pictures = []
    for k, v in enumerate(verdicts):
        ref = "thumb:" + f"{k:x}" * 64
        conn.execute(text("UPDATE vision_crop_observation SET thumb_ref=:r WHERE crop_id=:c"),
                     {"r": ref, "c": f"unk-j-{k}"})
        pictures.append({"image_ref": ref, "index": k, "verdict": v})
    answer = "yes" if "same" in verdicts else "no"
    conn.execute(text("UPDATE orion_ask SET status='answered', answer=:ans, answered_at=:t, "
                      "answer_detail=CAST(:d AS jsonb) WHERE ask_id=:a"),
                 {"ans": answer, "t": NOW, "a": ask["ask_id"], "d": json.dumps({"pictures": pictures})})
    vi._apply_answers(conn, NOW)
    return ask


@needs_pg
def test_one_picture_of_three_is_the_person(pg) -> None:
    """2026-10-23, Juniper: "one of the three is Emerald but I can't specify which".
    Mixed answers never name the cluster (it holds more than one person); each
    marked picture teaches its own crop, "not sure" teaches nothing."""
    from sqlalchemy import text

    with pg.begin() as conn:
        _confirm_world(conn)
        _answer_confirm_by_picture(conn, ["same", "different", "unsure"])
        assert conn.execute(text("SELECT label FROM vision_individual WHERE individual_id='unk-j'")).scalar() is None
        assert conn.execute(text("SELECT count(*) FROM vision_person_attribution WHERE individual_id='unk-j' "
                                 "AND person_label='Juniper' AND revoked_at IS NULL")).scalar() == 0
        pm.run_person_model(conn, NOW + timedelta(minutes=10), CFG)
        ex = conn.execute(text("SELECT crop_id, polarity, source FROM vision_person_exemplar "
                               "WHERE source LIKE 'confirm_pick%' AND revoked_at IS NULL ORDER BY crop_id")).fetchall()
        # Both survive the album's reconciliation.
        assert [tuple(r) for r in ex] == [("unk-j-0", 1, "confirm_pick_yes"), ("unk-j-1", -1, "confirm_pick_no")]


@needs_pg
def test_every_picture_is_the_person_still_names_the_cluster(pg) -> None:
    from sqlalchemy import text

    with pg.begin() as conn:
        _confirm_world(conn)
        ask = _answer_confirm_by_picture(conn, ["same", "same", "same"])
        assert conn.execute(text("SELECT label, label_ask_id FROM vision_individual "
                                 "WHERE individual_id='unk-j'")).one() == ("Juniper", ask["ask_id"])
        assert conn.execute(text("SELECT count(*) FROM vision_person_exemplar "
                                 "WHERE source LIKE 'confirm_pick%'")).scalar() == 0


@needs_pg
def test_cant_tell_is_a_dismissal_and_that_pair_is_not_asked_again(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(ask_face_min_faces=0)
    with pg.begin() as conn:
        _confirm_world(conn)
        (ask,) = vi._open_person_confirm_asks(conn, NOW, ZONE, cfg)
        conn.execute(text("UPDATE orion_ask SET status='dismissed' WHERE ask_id=:a"), {"a": ask["ask_id"]})
        later = vi._open_person_confirm_asks(conn, NOW + timedelta(days=2), ZONE, cfg)
    assert all(a["source_ref"] != "unk-j|Juniper" for a in later)


@needs_pg
def test_someone_seen_once_is_not_asked_about(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    with pg.begin() as conn:
        _confirm_world(conn)
        conn.execute(text("UPDATE vision_individual SET sighting_count = 1 WHERE individual_id = 'unk-j'"))
        assert vi._open_person_confirm_asks(conn, NOW, ZONE, vi.IndividualsConfig(ask_face_min_faces=0)) == []


@needs_pg
def test_a_name_given_elsewhere_closes_the_open_is_this_x_card(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(ask_face_min_faces=0)
    with pg.begin() as conn:
        _confirm_world(conn)
        (ask,) = vi._open_person_confirm_asks(conn, NOW, ZONE, cfg)
        # Juniper names unk-j on another card.
        conn.execute(text("INSERT INTO orion_ask (ask_id, question, source_kind, source_ref, status, answer, "
                          "answered_at, created_at) VALUES ('ask-who', 'q', 'vision_individual', 'unk-j', "
                          "'answered', 'Maeve', :t, :t)"), {"t": NOW})
        vi._apply_answers(conn, NOW)
        row = conn.execute(text("SELECT status, answer, applied_at IS NOT NULL FROM orion_ask WHERE ask_id=:a"),
                           {"a": ask["ask_id"]}).one()
        assert tuple(row) == ("answered", None, True)
        assert conn.execute(text("SELECT label FROM vision_individual WHERE individual_id='unk-j'")).scalar() == "Maeve"


@needs_pg
def test_an_open_is_this_x_card_keeps_the_slow_rule_off_that_individual(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(ask_face_min_faces=0, ask_min_sightings=2, ask_min_days=1, ask_daily_cap=3)
    with pg.begin() as conn:
        _confirm_world(conn)
        (ask,) = vi._open_person_confirm_asks(conn, NOW, ZONE, cfg)
        conn.execute(text("UPDATE vision_individual SET distinct_days = 2 WHERE individual_id = 'unk-j'"))
        conn.execute(text(
            "INSERT INTO vision_individual_sighting (sighting_id, individual_id, stream_id, started_at, ended_at, "
            "dwell_sec, observation_count, thumb_ref) VALUES ('s-unk-j-2', 'unk-j', 'walkway', :t, :t, 0, 1, "
            "'thumb:' || repeat('e', 64))"), {"t": NOW - timedelta(days=1)})
        opened = vi._open_sighting_asks(conn, NOW, ZONE, cfg)
    assert all(a["source_ref"] != "unk-j" for a in opened)


@needs_pg
def test_no_marks_only_the_crops_orion_guessed_on(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(ask_face_min_faces=0)
    with pg.begin() as conn:
        _confirm_world(conn)
        for j in range(3, 30):   # an older history of 27 more crops
            conn.execute(text(
                "INSERT INTO vision_crop_observation (crop_id, observation_id, stream_id, observed_at, label, score, "
                "box_xyxy, embedding, individual_id) SELECT 'unk-j-old' || :j, 'obs', 'walkway', :t, 'person', 0.9, "
                "'{0,0,1,1}', embedding, 'unk-j' FROM vision_crop_observation WHERE crop_id = 'unk-j-0'"),
                {"j": j, "t": NOW - timedelta(days=20, minutes=j)})
        (ask,) = vi._open_person_confirm_asks(conn, NOW, ZONE, cfg)
        conn.execute(text("UPDATE orion_ask SET status='answered', answer='no', answered_at=:t WHERE ask_id=:a"),
                     {"t": NOW, "a": ask["ask_id"]})
        vi._apply_answers(conn, NOW)
        n = conn.execute(text("SELECT count(*) FROM vision_person_exemplar WHERE source='confirm_no'")).scalar()
    assert n == pm.ATTRIBUTION_CROPS


@needs_pg
def test_face_street_reaches_back_further_than_the_guess_street(pg) -> None:
    with pg.begin() as conn:
        _add_cluster(conn, "recent", None, [_vec(1)], day=5)
        _add_cluster(conn, "old", None, [_vec(0, 1)], day=60)
        _add_cluster(conn, "ancient", None, [_vec(0, 0, 1)], day=120)
        street, face = pm.street_pools(conn, NOW, CFG, ZONE)
    assert set(street) == {"recent"} and set(face) == {"recent", "old"}


@needs_pg
def test_not_a_person_names_come_from_the_person_record(pg) -> None:
    from sqlalchemy import text

    with pg.begin() as conn:
        if conn.execute(text("SELECT to_regclass('person') IS NULL")).scalar():
            pytest.skip("manual_migration_person_record_v1.sql not applied")
        conn.execute(text("TRUNCATE person_fact, person_link, person CASCADE"))
        _add_cluster(conn, "deco", "Skeleton", [_vec(1)], day=1)
        _add_cluster(conn, "jun", "Juniper", [_vec(0, 1)], day=1)
        _add_cluster(conn, "gone", "Old name", [_vec(0, 0, 1)], day=1)
        _add_cluster(conn, "lag", "PersonT", [_vec(0, 0, 0, 1)], day=1)
        conn.execute(text(
            "INSERT INTO person (person_id, display_name, status) VALUES "
            "('p-deco', 'Halloween decor', 'not_a_person'), ('p-jun', 'Juniper', 'active'), "
            "('p-ups', 'UPS delivery', 'not_a_person'), ('p-ted', 'PersonT', 'active')"))
        # An animal's name is not a person's (2026-12-17), unless a real person carries it too.
        conn.execute(text("INSERT INTO person (person_id, display_name, role) VALUES ('p-dog', 'Biscuit', 'animal'), "
                          "('p-dog2', 'PersonT', 'animal')"))
        conn.execute(text(
            "INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by, revoked_at) VALUES "
            "('l1', 'p-deco', 'vision_individual', 'deco', 'camera_name', NULL), "
            "('l2', 'p-jun', 'vision_individual', 'jun', 'camera_name', NULL), "
            "('l3', 'p-deco', 'vision_individual', 'gone', 'camera_name', now()), "
            "('l4', 'p-deco', 'vision_individual', 'lag', 'camera_name', NULL)"))
        names = pm.not_a_person_names(conn)
        conn.execute(text("TRUNCATE person_fact, person_link, person CASCADE"))
    # The linked label (not just the row's own name) counts; a revoked link and a
    # name an active person also carries do not.
    assert names == frozenset({"halloween decor", "skeleton", "ups delivery", "biscuit"})


# --- camera priors (2026-11-04, the office camera: "99% of the time it is me in there") ---

import dataclasses as _dc

PRIORS = {"cam0": {"Juniper": 0.97, "Sibling": 0.01}}


def _on(stream: str, crops):
    return [_dc.replace(c, stream=stream) for c in crops]


def _office_world():
    """Juniper's and Sibling's albums are walkway crops; an office crop scores
    higher against Sibling's (clothes and light), as on her first office visit."""
    album = {
        "Juniper": {1: _on("walkway", [_crop("j1", "jc", "2026-10-01", _vec(1, 0.6))])},
        "Sibling": {1: _on("walkway", [_crop("s1", "sc", "2026-10-01", _vec(1, 0.1))])},
    }
    bars = {("Juniper", "body"): pm.Bar("Juniper", "body", None, None, 29, 1500),
            ("Sibling", "body"): pm.Bar("Sibling", "body", None, None, 272, 1500)}
    office = {"o1": _on("cam0", [_crop("o1a", "o1", "2026-11-05", _vec(1, 0.05))])}
    return album, bars, office


def test_office_guess_follows_the_prior_when_no_match_is_confident() -> None:
    album, bars, office = _office_world()
    (raw,) = pm.attribute(office, album, bars, {}, CFG)
    assert raw["person_label"] == "Sibling" and raw["basis"] == "evidence"   # what happened on 11-05
    (g,) = pm.attribute(office, album, bars, {}, CFG, priors=PRIORS)
    assert g["person_label"] == "Juniper" and g["band"] == "unsure" and g["basis"] == "prior"


def test_a_confident_match_beats_the_prior() -> None:
    album, bars, office = _office_world()
    bars[("Sibling", "body")] = pm.Bar("Sibling", "body", 0.5, None, 272, 1500)   # armed, and the crop clears it
    (g,) = pm.attribute(office, album, bars, {}, CFG, priors=PRIORS)
    assert g["person_label"] == "Sibling" and g["band"] == "accept" and g["basis"] == "evidence"


def test_an_outdoor_reject_bound_cannot_rule_her_out_in_the_office() -> None:
    album, bars, office = _office_world()
    bars[("Juniper", "body")] = pm.Bar("Juniper", "body", None, 0.99, 29, 1500)   # learned outdoors
    (g,) = pm.attribute(office, album, bars, {}, CFG, priors=PRIORS)
    assert g["person_label"] == "Juniper" and g["basis"] == "prior"
    # Once her album holds an office crop, the bound is in-camera and counts: she is
    # ruled out, and the guess falls back to the scores (the 1% prior names nobody).
    album["Juniper"][1].append(_on("cam0", [_crop("j2", "jo", "2026-11-05", _vec(0, 1))])[0])
    (g2,) = pm.attribute(office, album, bars, {}, CFG, priors=PRIORS)
    assert g2["person_label"] == "Sibling" and g2["basis"] == "evidence"


def test_prior_names_match_album_names_ignoring_case_and_other_cameras_are_unchanged() -> None:
    album, bars, office = _office_world()
    (g,) = pm.attribute(office, album, bars, {}, CFG, priors={"cam0": {"juniper ": 0.97}})
    assert g["person_label"] == "Juniper" and g["basis"] == "prior"
    walk = {"w1": _on("walkway", office["o1"])}
    (w,) = pm.attribute(walk, album, bars, {}, CFG, priors=PRIORS)
    assert w["person_label"] == "Sibling" and w["basis"] == "evidence"


def test_after_her_no_a_small_prior_never_names_the_guess() -> None:
    """Review finding: a "no" must not walk down the 1% names ("Is this <sibling>?")."""
    album, bars, office = _office_world()
    (g,) = pm.attribute(office, album, bars, {"o1": {"juniper"}}, CFG, priors=PRIORS)
    assert g["person_label"] == "Sibling" and g["basis"] == "evidence"   # the scores', as on any camera


def test_a_small_prior_relaxes_no_reject_and_a_misspelled_prior_changes_nothing() -> None:
    album, bars, office = _office_world()
    bars[("Sibling", "body")] = pm.Bar("Sibling", "body", None, 1.01, 272, 1500)   # rejects every crop
    bars[("Juniper", "body")] = pm.Bar("Juniper", "body", None, 0.99, 29, 1500)
    # Juniper ruled out: the 1% sibling's reject still counts, so there is no guess at all.
    assert pm.attribute(office, album, bars, {"o1": {"juniper"}}, CFG, priors=PRIORS) == []
    # A prior naming nobody in the album: the same guesses as with no prior.
    assert pm.attribute(office, album, bars, {}, CFG, priors={"cam0": {"Junper": 0.97}}) == \
        pm.attribute(office, album, bars, {}, CFG)


def test_camera_priors_file_example_and_local_first(tmp_path) -> None:
    from orion.person_model.camera_priors import load_camera_priors

    ex = tmp_path / "camera_priors.example.yaml"
    ex.write_text("streams:\n  cam0:\n    Juniper: 0.97\n")
    assert load_camera_priors(ex) == {"cam0": {"Juniper": 0.97}}
    bad = tmp_path / "bad.yaml"
    bad.write_text("streams:\n  cam0:\n    A: 0.8\n    B: 0.5\n")
    with pytest.raises(ValueError):
        load_camera_priors(bad)
    dup = tmp_path / "dup.yaml"
    dup.write_text("streams:\n  cam0:\n    Juniper: 0.5\n    juniper: 0.4\n")
    with pytest.raises(ValueError):
        load_camera_priors(dup)
    assert load_camera_priors(tmp_path / "missing.yaml") == {}


@needs_pg
def test_write_attributions_stores_basis_and_works_without_the_column(pg) -> None:
    from datetime import datetime, timezone

    from sqlalchemy import text

    now = datetime(2026, 11, 5, 2, 0, tzinfo=timezone.utc)
    g = {"individual_id": "o1", "person_label": "Juniper", "channel": "body", "score": 0.7, "band": "unsure",
         "basis": "prior"}
    with pg.begin() as conn:
        pm.write_attributions(conn, [g], now)
        assert conn.execute(text("SELECT basis FROM vision_person_attribution WHERE individual_id='o1'")).scalar() == "prior"
    with pg.begin() as conn:
        conn.execute(text("ALTER TABLE vision_person_attribution DROP COLUMN basis"))
        try:
            pm.write_attributions(conn, [{**g, "individual_id": "o2"}], now)   # before the migration: still lands
            assert conn.execute(text(
                "SELECT count(*) FROM vision_person_attribution WHERE individual_id='o2'")).scalar() == 1
        finally:
            conn.execute(text("ALTER TABLE vision_person_attribution ADD COLUMN IF NOT EXISTS basis text"))


@needs_pg
def test_office_prior_asks_rank_last_and_one_is_open_per_name(pg) -> None:
    """Review finding: one office visit splits into several records, each guessed
    Juniper by the camera prior. They must not take the day's asks: evidence
    guesses go first, and only one prior "Is this Juniper?" is open at a time."""
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(ask_daily_cap=6, ask_face_min_faces=0)
    with pg.begin() as conn:
        for iid in ("off-1", "off-2", "off-3", "walk-1"):
            _add_cluster(conn, iid, None, [_vec(1, 0.1)], 0)
            _thumb(conn, iid)
            conn.execute(text("UPDATE vision_individual SET sighting_count = 2 WHERE individual_id = :i"), {"i": iid})
        for iid, person, score, basis in (("off-1", "Juniper", 0.9, "prior"), ("off-2", "Juniper", 0.8, "prior"),
                                          ("off-3", "Juniper", 0.7, "prior"), ("walk-1", "Sibling", 0.5, "evidence")):
            conn.execute(text(
                "INSERT INTO vision_person_attribution (individual_id, person_label, channel, score, band, "
                "model_version, decided_at, basis) VALUES (:i, :p, 'body', :s, 'unsure', :v, :t, :b)"),
                {"i": iid, "p": person, "s": score, "v": pm.MODEL_VERSION, "t": NOW, "b": basis})
        opened = vi._open_person_confirm_asks(conn, NOW, ZONE, cfg)
    assert [a["source_ref"] for a in opened] == ["walk-1|Sibling", "off-1|Juniper"]
    assert "rule:camera_prior" in opened[1]["evidence_refs"] and "rule:camera_prior" not in opened[0]["evidence_refs"]
    with pg.begin() as conn:   # the next cycle: her office ask is still open, so no second one
        assert vi._open_person_confirm_asks(conn, NOW + timedelta(minutes=1), ZONE, cfg) == []


@needs_pg
def test_office_prior_asks_have_their_own_slots_when_the_walkway_used_the_shared_cap(pg) -> None:
    """2026-11-07: walkway guesses used all 6 shared "Is this X?" slots every day, so office
    (camera prior) guesses were never asked and her office album never grew."""
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(ask_daily_cap=6, ask_face_min_faces=0, person_confirm_ask_daily_cap=1,
                               person_confirm_prior_ask_daily_cap=2)
    with pg.begin() as conn:
        # An office ask already opened today (another name): it uses an office slot, never the shared one.
        conn.execute(text(
            "INSERT INTO orion_ask (ask_id, asked_of, question, evidence_refs, status, created_at, expires_at, "
            "source_kind, source_ref) VALUES ('ask-earlier', 'juniper', 'Is this X?', "
            "'[\"sighting:s0\", \"rule:camera_prior\"]'::jsonb, 'answered', :t, :e, 'vision_person_confirm', "
            "'off-old|Other')"), {"t": NOW - timedelta(minutes=5), "e": NOW + timedelta(days=7)})
        for iid in ("off-a", "walk-a", "walk-b"):
            _add_cluster(conn, iid, None, [_vec(1, 0.1)], 0)
            _thumb(conn, iid)
            conn.execute(text("UPDATE vision_individual SET sighting_count = 2 WHERE individual_id = :i"), {"i": iid})
        for iid, person, score, basis in (("walk-a", "Sibling", 0.9, "evidence"), ("walk-b", "Sibling2", 0.8, "evidence"),
                                          ("off-a", "Juniper", 0.4, "prior")):
            conn.execute(text(
                "INSERT INTO vision_person_attribution (individual_id, person_label, channel, score, band, "
                "model_version, decided_at, basis) VALUES (:i, :p, 'body', :s, 'unsure', :v, :t, :b)"),
                {"i": iid, "p": person, "s": score, "v": pm.MODEL_VERSION, "t": NOW, "b": basis})
        opened = vi._open_person_confirm_asks(conn, NOW, ZONE, cfg)
    # The shared slot goes to the best walkway guess (the earlier office ask did not use it); the
    # office guess gets its own slot anyway.
    assert sorted(a["source_ref"] for a in opened) == ["off-a|Juniper", "walk-a|Sibling"]
    with pg.begin() as conn:   # both lanes are used up for today
        assert vi._open_person_confirm_asks(conn, NOW + timedelta(minutes=1), ZONE, cfg) == []


@needs_pg
def test_a_zero_office_cap_never_asks_office_guesses(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    cfg = vi.IndividualsConfig(ask_daily_cap=6, ask_face_min_faces=0, person_confirm_ask_daily_cap=6,
                               person_confirm_prior_ask_daily_cap=0)
    with pg.begin() as conn:
        _add_cluster(conn, "off-z", None, [_vec(1, 0.1)], 0)
        _thumb(conn, "off-z")
        conn.execute(text("UPDATE vision_individual SET sighting_count = 2 WHERE individual_id = 'off-z'"))
        conn.execute(text(
            "INSERT INTO vision_person_attribution (individual_id, person_label, channel, score, band, "
            "model_version, decided_at, basis) VALUES ('off-z', 'Juniper', 'body', 0.4, 'unsure', :v, :t, 'prior')"),
            {"v": pm.MODEL_VERSION, "t": NOW})
        assert vi._open_person_confirm_asks(conn, NOW, ZONE, cfg) == []


# --- age-band veto (2026-11-13, docs/superpowers/specs/2026-11-13-person-age-band-soft-veto-design.md) ---

def _two_people():
    """A (child) and B (adult) both near the cluster; A scores higher."""
    bars = {("A", "body"): pm.Bar("A", "body", None, None, 19, 19),
            ("B", "body"): pm.Bar("B", "body", None, None, 19, 19)}
    album = {"A": {1: [_crop("a1", "ac", "2026-10-01", _vec(1, 0.05))]},
             "B": {1: [_crop("b1", "bc", "2026-10-01", _vec(1, 0.4))]}}
    cl = {"x": [_crop("x1", "x", "2026-10-09", _vec(1, 0.04))]}
    return album, bars, cl


def test_age_veto_removes_a_candidate_and_never_adds_one() -> None:
    album, bars, cl = _two_people()
    (off,) = pm.attribute(cl, album, bars, {}, CFG)
    assert off["person_label"] == "A" and "age_veto" not in off
    trace: dict = {}
    (on,) = pm.attribute(cl, album, bars, {}, CFG, person_bands={"a": "child", "b": "adult"},
                         cluster_bands={"x": "adult"}, veto_trace=trace)
    assert on["person_label"] == "B" and on["age_veto"] == ["A"] and trace == {"x": ["A"]}


def test_age_veto_without_a_band_changes_nothing() -> None:
    album, bars, cl = _two_people()
    base = pm.attribute(cl, album, bars, {}, CFG)
    # no cluster band; no stated band for the guessed person; matching bands
    for pb, cb in (({"a": "child"}, {}), ({"b": "adult"}, {"x": "adult"}), ({"a": "child"}, {"x": "child"})):
        trace: dict = {}
        assert pm.attribute(cl, album, bars, {}, CFG, person_bands=pb, cluster_bands=cb, veto_trace=trace) == base
        assert trace == {}


def test_age_veto_striking_everyone_leaves_no_guess_but_a_trace() -> None:
    album, bars, cl = _two_people()
    trace: dict = {}
    got = pm.attribute(cl, album, bars, {}, CFG, person_bands={"a": "child", "b": "child"},
                       cluster_bands={"x": "adult"}, veto_trace=trace)
    assert got == [] and trace == {"x": ["A", "B"]}


def test_age_veto_never_touches_a_camera_with_a_prior() -> None:
    album, bars, office = _office_world()
    base = pm.attribute(office, album, bars, {}, CFG, priors=PRIORS)
    trace: dict = {}
    got = pm.attribute(office, album, bars, {}, CFG, priors=PRIORS, person_bands={"juniper": "adult", "sibling": "adult"},
                       cluster_bands={"o1": "child"}, veto_trace=trace)
    assert got == base and got[0]["basis"] == "prior" and trace == {}


def test_cluster_age_bands_read_only_the_pinned_model(monkeypatch) -> None:
    from orion.vision import age_band as ab

    tv = ab.text_vectors()
    child = [_dc.replace(_crop(f"c{i}", "k", "2026-10-09", tv["child"]), body_model=ab.AGE_BAND_MODEL_ID) for i in range(2)]
    adult = [_dc.replace(_crop(f"d{i}", "g", "2026-10-09", tv["adult"]), body_model=ab.AGE_BAND_MODEL_ID) for i in range(2)]
    other = [_dc.replace(c, cluster="o", body_model="google/siglip2-so400m-patch14-384") for c in child]
    null = [_dc.replace(c, cluster="n", body_model="") for c in child]
    one = child[:1]
    assert pm.cluster_age_bands({"k": child, "g": adult, "o": other, "n": null, "one": one}) == {"k": "child", "g": "adult"}


def test_settings_ship_the_age_veto_on() -> None:
    from app.settings import Settings
    from app.vision_individuals_loop import person_model_config

    assert person_model_config(Settings()).age_veto_enabled is True
    assert person_model_config(Settings(VISION_PERSON_AGE_VETO_ENABLED=False)).age_veto_enabled is False
    env = (SERVICE / ".env_example").read_text()
    assert "\nVISION_PERSON_AGE_VETO_ENABLED=true\n" in env


def test_age_veto_migration_is_additive_and_auto_appliable() -> None:
    sql = (REPO / "services/orion-sql-db/manual_migration_vision_person_age_veto_v1.sql").read_text()
    assert sql.splitlines()[0] == "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer"
    body = "\n".join(line for line in sql.splitlines() if not line.startswith("--")).strip().upper()
    assert body == "ALTER TABLE VISION_PERSON_ATTRIBUTION ADD COLUMN IF NOT EXISTS AGE_VETO JSONB;"
    rb = (REPO / "services/orion-sql-db/manual_migration_vision_person_age_veto_v1_rollback.sql").read_text()
    assert "-- DESTRUCTIVE" in rb and "DROP COLUMN IF EXISTS age_veto" in rb


def test_eval_scores_both_arms_in_one_pass() -> None:
    sys.path.insert(0, str(SERVICE / "evals"))
    import run_person_recognition_eval as ev

    album, bars, _ = _two_people()
    # held-out A cluster that reads adult while A's stated band is child: the on arm strikes A.
    album = {"A": {1: _person("a", 0, 3)}, "B": {1: _person("b", 0, 3, seed=9)}}
    import unittest.mock as um
    with um.patch.object(pm, "cluster_age_bands", lambda cl: {c: "adult" for c in cl}):
        m = ev.evaluate(album, CFG, _street(5), None, frozenset(), {"a": "child"}, frozenset())
    v = m["age_veto"]
    assert v["enabled"] and set(v["on"]) == {"correct_accept", "wrong_accept", "unsure", "unsure_right_person",
                                              "reject", "no_album"}
    assert v["clusters_struck"] >= 1 and v["right_to_wrong"] + v["struck_right_top_guess"] >= 1
    assert m["gate_passed"] == (m["wrong_accept"] == 0 and v["on"]["wrong_accept"] == 0
                                and v["unsure_right_not_lower"])


def _eval_with_reads(monkeypatch, street_read: float):
    """B wears a uniform (0.02), A, C and D do not (-0.05); every picture of the street reads ``street_read``."""
    sys.path.insert(0, str(SERVICE / "evals"))
    from dataclasses import replace

    import run_person_recognition_eval as ev

    album = {n: {1: [replace(c, stream="walkway") for c in _person(n.lower(), i, 24, seed=i)]}
             for i, n in enumerate("ABCD")}
    street = {}                      # five strangers like nobody, and three who look like A
    for c in [c for cs in _street(5).values() for c in cs] + _person("like-a", 0, 3, seed=50):
        street.setdefault(c.cluster, []).append(replace(c, stream="walkway"))
    whose = {c.crop_id: n for n, pol in album.items() for c in pol[1]}
    monkeypatch.setattr(pm, "uniform_mean", lambda cs: {"B": 0.02, None: street_read}.get(
        whose.get(list(cs)[0].crop_id), -0.05))
    return ev, album, street


def test_eval_reports_the_uniform_arm_the_kinds_and_who_was_dropped(monkeypatch) -> None:
    ev, album, street = _eval_with_reads(monkeypatch, 0.03)
    m = ev.evaluate(album, CFG, street)
    u = m["uniform_veto"]
    assert set(u["on"]) == set(m["age_veto"]["on"]) and sum(
        u["on"][k] for k in ("correct_accept", "wrong_accept", "unsure", "reject", "no_album")) == m["clusters"]
    assert u["people"]["a"]["wears"] is False and u["people"]["b"]["wears"] is True
    assert u["people"]["b"]["median"] == 0.02
    # A uniform on the street speaks against everybody guessed there who does not wear one.
    guesses = {g["individual_id"]: g["person_label"] for g in pm.attribute(
        street, album, pm.fit_all(album, CFG, street, street, frozenset()), {}, CFG)}
    assert {s["individual_id"] for s in u["street"]} == {c for c, n in guesses.items() if n != "B"} != set()
    assert all(s["why"] == "in_uniform" and s["effect"] in ("dropped", "weakened") for s in u["street"])
    assert (u["street_groups"], u["street_unread"], u["street_guesses"]) == (len(street), 0, len(guesses))
    assert len(u["street"]) <= u["street_judged"] <= u["street_guesses"]
    # Blind is not the same as nothing to say.
    whose_read = pm.uniform_mean
    monkeypatch.setattr(pm, "uniform_mean", lambda cs: None if list(cs)[0].cluster in street else whose_read(cs))
    blind = ev.evaluate(album, CFG, street)["uniform_veto"]
    assert (blind["street_unread"], blind["street_judged"], blind["street"]) == (len(street), 0, [])
    assert blind["street_guesses"] == len(guesses)


def test_eval_uniform_arm_is_silent_on_a_camera_with_a_prior(monkeypatch) -> None:
    ev, album, street = _eval_with_reads(monkeypatch, 0.03)
    u = ev.evaluate(album, CFG, street, veto_exempt_streams=frozenset({"walkway"}))["uniform_veto"]
    assert u["street"] == [] and u["own_days_since"]["group_days"] == 0
    assert u["street_groups"] == u["street_guesses"] == u["street_judged"] == 0
    assert u["held_against_right_guess"] == u["held_against_wrong_guess"] == 0


def test_eval_leaves_out_a_name_juniper_already_ruled_out(monkeypatch) -> None:
    ev, album, street = _eval_with_reads(monkeypatch, 0.03)
    listed = {s["individual_id"]: s["name"] for s in ev.evaluate(album, CFG, street)["uniform_veto"]["street"]}
    ruled = {cid: {"a", "b", "c", "d"} for cid in listed}
    assert listed and ev.evaluate(album, CFG, street, blocked=ruled)["uniform_veto"]["street"] == []


def test_eval_keeps_its_row_when_the_uniform_read_fails(monkeypatch) -> None:
    ev, album, street = _eval_with_reads(monkeypatch, 0.03)
    whole = ev.evaluate(album, CFG, street)

    def broken(_crops):
        raise ValueError("text vectors are stale")

    monkeypatch.setattr(pm, "uniform_mean", broken)
    m = ev.evaluate(album, CFG, street)
    assert m["uniform_veto"] == {"error": "text vectors are stale"}
    assert all(m[k] == whole[k] for k in ("correct_accept", "wrong_accept", "unsure", "gate_passed", "age_veto"))


@pytest.mark.parametrize("part", ["uniform_bars", "uniform_spread", "uniform_own_days", "pm.uniform_kinds",
                                  "pm.uniform_bar", "pm.uniform_judged"])
def test_eval_keeps_its_row_when_any_part_of_the_uniform_report_fails(monkeypatch, part) -> None:
    ev, album, street = _eval_with_reads(monkeypatch, 0.03)
    whole = ev.evaluate(album, CFG, street)

    def broken(*_a, **_k):
        raise RuntimeError("no such luck")

    monkeypatch.setattr(pm if part.startswith("pm.") else ev, part.split(".")[-1], broken)
    m = ev.evaluate(album, CFG, street)
    assert m["uniform_veto"] == {"error": "no such luck"}
    assert all(m[k] == whole[k] for k in ("correct_accept", "wrong_accept", "unsure", "gate_passed", "age_veto"))


def test_five_own_days_on_a_camera_already_loosen_the_bar() -> None:
    others = [d for n in ("v", "w") for d in _group_days(n, "2026-11", [0.03] * 15)]
    mine = [("u", "walkway", f"2026-11-0{i}", v) for i, v in enumerate((-0.015, 0.01, 0.01, 0.01, 0.01), 1)]
    assert pm.uniform_bar("u", "walkway", others + mine)[1] < 0.0 < pm.uniform_bar("v", "walkway", others + mine)[1]
    # Four there and one elsewhere: they have a kind, and nothing of their own to go by on this camera.
    moved = mine[:4] + [("u", "doorbell", "2026-11-05", 0.01)]
    assert pm.uniform_bar("u", "walkway", others + moved)[1] == pytest.approx(0.03)


def _group_days(name: str, month: str, reads) -> list:
    return [(name, "walkway", f"{month}-{i // 3 + 1:02d}", v) for i, v in enumerate(reads)]


def test_the_rule_is_judged_on_album_days_after_it_was_tuned() -> None:
    sys.path.insert(0, str(SERVICE / "evals"))
    from run_person_recognition_eval import uniform_own_days

    old = [d for n in ("a", "b", "c") for d in _group_days(n, "2026-11", [-0.05] * 60)]
    assert uniform_own_days(old)["verdict"] == "too few days"          # nothing after the tuning
    calm = uniform_own_days(old + _group_days("a", "2027-01", [-0.05] * 50))
    assert (calm["group_days"], calm["held_against_right_person"], calm["verdict"]) == (50, 0, "ok")
    # A slow drift: every day reads a little more like a uniform. Judged with later days in the bar, a would
    # lift their own bar and this would read as nearly free.
    drift = uniform_own_days(old + _group_days("a", "2027-01", [-0.04 + i * 0.001 for i in range(50)]))
    assert drift["verdict"] == "costs too much" and drift["by_person"]["a"]["held_against"] > 25
    # Not judged on a camera with a prior: the rule never speaks there.
    assert uniform_own_days(old + _group_days("a", "2027-01", [0.0] * 50),
                            exempt_streams=frozenset({"walkway"}))["group_days"] == 0


def test_the_cost_verdict_survives_thousands_of_days_and_names_the_newest_kind() -> None:
    sys.path.insert(0, str(SERVICE / "evals"))
    from run_person_recognition_eval import uniform_own_days

    old = [(n, "walkway", f"2026-11-{i + 1:02d}", -0.05) for n in ("a", "b", "c") for i in range(20)]
    long = [("a", "walkway", f"20{27 + i // 336}-{i // 28 % 12 + 1:02d}-{i % 28 + 1:02d}", v)
            for i in range(350) for v in (-0.05, -0.05, -0.05, 0.0 if i % 3 == 0 else -0.05)]
    out = uniform_own_days(old + long)
    assert out["group_days"] == 1400 and out["verdict"] in ("ok", "costs too much")
    # Street clothes first, on the walkway; later a uniform, seen at the doorbell (which sorts before it).
    wearers = [(n, "doorbell", f"2026-11-{i + 1:02d}", 0.01) for n in ("v", "w") for i in range(20)]
    turned = ([("t", "walkway", f"2026-12-{i + 1:02d}", -0.05) for i in range(20)] + [("t", "walkway", "2026-12-26", -0.05)]
              + [("t", "doorbell", f"2027-{m:02d}-{i + 1:02d}", 0.01) for m in (1, 2) for i in range(25)])
    assert uniform_own_days(old + wearers + turned)["by_person"]["t"]["why"] == "no_uniform"


def test_one_badly_hurt_person_is_not_hidden_by_the_others() -> None:
    sys.path.insert(0, str(SERVICE / "evals"))
    from run_person_recognition_eval import uniform_own_days

    old = [d for n in ("a", "b", "c") for d in _group_days(n, "2026-11", [-0.05] * 60)]
    old += [d for n in ("u", "v", "w") for d in _group_days(n, "2026-11", [0.01] * 15)]
    many = [d for n in ("a", "b") for d in _group_days(n, "2027-01", [-0.05] * 80)]
    out = uniform_own_days(old + many + _group_days("u", "2027-01", [-0.05] * 3 + [-0.07] * 3 + [0.01] * 14))
    assert out["by_person"]["u"]["why"] == "no_uniform" and out["by_person"]["u"]["held_against"] == 6
    assert out["held_against_right_person"] / out["group_days"] < 0.05 and out["verdict"] == "costs too much"
    assert out["over_the_limit"] == ["u"]
    # Somebody the rule cannot speak about is not counted.
    assert "x" not in uniform_own_days(old + _group_days("x", "2027-01", [-0.025] * 30))["by_person"]


def test_the_report_names_the_days_each_bar_rests_on() -> None:
    sys.path.insert(0, str(SERVICE / "evals"))
    from run_person_recognition_eval import uniform_bars, uniform_spread

    days = [d for n, k in (("a", 30), ("b", 18), ("c", 6)) for d in _group_days(n, "2026-11", [-0.05] * k)]
    rows = {r["name"]: r for r in uniform_bars(days)}
    assert set(rows) == {"a", "b", "c"} and rows["a"]["reference_days"] == 24
    assert rows["a"]["reference_days_by_person"] == {"b": 18, "c": 6} and rows["a"]["own_days"] == 30
    assert rows["a"]["why"] == "in_uniform" and rows["a"]["bar"] == -0.05
    assert uniform_bars(days, frozenset({"walkway"})) == []
    # Somebody known only from the doorbell can still be judged on the walkway, so that bar is listed too.
    far = [("d", "doorbell", f"2026-11-0{i}", -0.05) for i in range(1, 7)]
    assert [r["own_days"] for r in uniform_bars(days + far) if r["name"] == "d" and r["camera"] == "walkway"] == [0]
    s = uniform_spread(_group_days("a", "2026-11", [0.0, 0.1]))["a"]["walkway"]
    assert (s["days"], s["low"], s["median"], s["high"]) == (2, 0.005, 0.05, 0.099)


def test_judged_counts_only_guesses_with_a_read_and_a_bar() -> None:
    days = [d for n in ("a", "b", "c") for d in _group_days(n, "2026-11", [-0.05] * 20)]
    guesses = [("x", "A"), ("y", "A"), ("z", "nobody"), ("w", "A")]
    where = {"x": "walkway", "y": "doorbell", "z": "walkway", "w": "walkway"}
    assert pm.uniform_judged(guesses, {"x": 0.0, "y": 0.0, "z": 0.0}, where, days) == 1
    assert pm.uniform_judged(guesses, {}, where, days) == 0


def test_uniform_kinds_claims_nothing_between_the_lines() -> None:
    days = [(n, "walkway", f"d{i}", v) for n, v in (("up", 0.0), ("mid", -0.025), ("down", -0.05)) for i in range(5)]
    assert {n: k["wears"] for n, k in pm.uniform_kinds(days + [("few", "walkway", "d", 0.0)]).items()} == {
        "up": True, "mid": None, "down": False}


@needs_pg
def test_write_attributions_age_veto_resets_and_clears_on_revoke(pg) -> None:
    import json as _json
    from datetime import datetime, timezone

    from sqlalchemy import text

    now = datetime(2026, 11, 13, 2, 0, tzinfo=timezone.utc)
    g = {"individual_id": "v1", "person_label": "B", "channel": "body", "score": 0.7, "band": "unsure",
         "basis": "evidence", "age_veto": ["A"]}
    q = "SELECT age_veto FROM vision_person_attribution WHERE individual_id='v1'"
    with pg.begin() as conn:
        conn.execute(text("ALTER TABLE vision_person_attribution ADD COLUMN IF NOT EXISTS age_veto jsonb"))
        pm.write_attributions(conn, [g], now)
        got = conn.execute(text(q)).scalar()
        got = _json.loads(got) if isinstance(got, str) else got
        assert got == {"struck": ["A"], "rule": "age_band_v1"}          # names only, no age read stored
        pm.write_attributions(conn, [{k: v for k, v in g.items() if k != "age_veto"}], now)
        assert conn.execute(text(q)).scalar() is None                   # a stale strike never stays
        pm.write_attributions(conn, [g], now)
        # revoked by another path (a confirm answer), then the next cycle clears it
        conn.execute(text("UPDATE vision_person_attribution SET revoked_at = :t WHERE individual_id='v1'"), {"t": now})
        pm.write_attributions(conn, [], now)
        assert conn.execute(text(q)).scalar() is None
    with pg.begin() as conn:
        conn.execute(text("ALTER TABLE vision_person_attribution DROP COLUMN age_veto"))
        try:
            pm.write_attributions(conn, [{**g, "individual_id": "v2"}], now)   # before the migration: still lands
            assert conn.execute(text(
                "SELECT count(*) FROM vision_person_attribution WHERE individual_id='v2'")).scalar() == 1
        finally:
            conn.execute(text("ALTER TABLE vision_person_attribution ADD COLUMN IF NOT EXISTS age_veto jsonb"))


@needs_pg
def test_person_age_bands_come_only_from_stated_answers(pg) -> None:
    from sqlalchemy import text

    with pg.begin() as conn:
        if conn.execute(text("SELECT to_regclass('person_fact') IS NULL")).scalar():
            pytest.skip("person_record_v1 not applied")
        conn.execute(text("TRUNCATE person, person_link, person_fact CASCADE"))
        for pid, name in (("p1", "Kid"), ("p2", "Grown"), ("p3", "NoAnswer"), ("p4", "Stale")):
            conn.execute(text("INSERT INTO person (person_id, display_name, role, status, created_at, updated_at) "
                              "VALUES (:p, :n, 'other', 'active', :t, :t)"), {"p": pid, "n": name, "t": NOW})
        for fid, pid, val, age_days in (("f1", "p1", "8 years old", 1), ("f2", "p2", "Adult, early 20s", 1),
                                        ("f3", "p4", "5 years old", 1000)):
            conn.execute(text("INSERT INTO person_fact (fact_id, person_id, category, value_text, voice, created_at) "
                              "VALUES (:f, :p, 'age', :v, 'ask_answer', :t)"),
                         {"f": fid, "p": pid, "v": val, "t": NOW - timedelta(days=age_days)})
        bands = pm.load_person_age_bands(conn, NOW, 730.0)
        assert bands == {"kid": "child", "grown": "adult"}
        if conn.execute(text("SELECT 1 FROM information_schema.columns WHERE table_name = 'person' "
                             "AND column_name = 'merged_into'")).scalar():
            # a name merged into a person with a stated age carries that band
            conn.execute(text("INSERT INTO person (person_id, display_name, role, status, created_at, updated_at, "
                              "merged_into) VALUES ('p5', 'Kiddo', 'other', 'active', :t, :t, 'p1')"), {"t": NOW})
            assert pm.load_person_age_bands(conn, NOW, 730.0)["kiddo"] == "child"
        # A dog of 5 is not a child: an animal gives no band (2026-12-17).
        conn.execute(text("INSERT INTO person (person_id, display_name, role, status, created_at, updated_at) "
                          "VALUES ('p6', 'Biscuit', 'animal', 'active', :t, :t)"), {"t": NOW})
        conn.execute(text("INSERT INTO person_fact (fact_id, person_id, category, value_text, voice, created_at) "
                          "VALUES ('f6', 'p6', 'age', '5 years old', 'ask_answer', :t)"), {"t": NOW})
        assert "biscuit" not in pm.load_person_age_bands(conn, NOW, 730.0)


def test_age_veto_never_promotes_a_double_accept_to_accept() -> None:
    bars = {("A", "body"): pm.Bar("A", "body", 0.1, None, 19, 19), ("B", "body"): pm.Bar("B", "body", 0.1, None, 19, 19)}
    album = {"A": {1: _person("a", 0, 2)}, "B": {1: _person("b", 0, 2, seed=7)}}
    cl = {"x": [_crop("x", "x", "2026-10-09", _vec(1))]}
    (off,) = pm.attribute(cl, album, bars, {}, CFG)
    assert off["band"] == "unsure"                                   # accepted for two people
    trace: dict = {}
    (on,) = pm.attribute(cl, album, bars, {}, CFG, person_bands={"a": "child"}, cluster_bands={"x": "adult"},
                         veto_trace=trace)
    assert on["person_label"] == "B" and on["band"] == "unsure" and trace == {"x": ["A"]}


def test_a_rejected_candidate_is_never_counted_as_struck() -> None:
    bars = {("A", "body"): pm.Bar("A", "body", None, 1.01, 19, 19), ("B", "body"): pm.Bar("B", "body", None, None, 19, 19)}
    album = {"A": {1: _person("a", 0, 2)}, "B": {1: _person("b", 0, 2, seed=7)}}
    cl = {"x": [_crop("x", "x", "2026-10-09", _vec(1))]}
    trace: dict = {}
    (g,) = pm.attribute(cl, album, bars, {}, CFG, person_bands={"a": "child"}, cluster_bands={"x": "adult"},
                        veto_trace=trace)
    assert g["person_label"] == "B" and trace == {} and "age_veto" not in g   # A was rejected, not struck


def test_veto_exempt_streams_match_attribute_rule() -> None:
    assert pm.veto_exempt_streams({"cam0": {"Juniper": 0.97}, "walkway": {}}) == frozenset({"cam0"})
    assert pm.veto_exempt_streams({}) == frozenset()


@needs_pg
def test_age_veto_fails_open_and_off_when_priors_are_broken(pg, monkeypatch) -> None:
    from sqlalchemy import text

    with pg.begin() as conn:
        _world(conn)

    def boom(*a, **k):
        raise RuntimeError("bands down")

    monkeypatch.setattr(pm, "load_person_age_bands", boom)
    with pg.begin() as conn:
        s = pm.run_person_model(conn, NOW, CFG)
        assert "bands down" in s["person_age_veto_error"] and s["person_guesses"] >= 1
        assert conn.execute(text("SELECT count(*) FROM vision_person_attribution WHERE revoked_at IS NULL")).scalar() >= 1
    monkeypatch.setattr(pm, "_camera_priors_checked", lambda: ({}, False))
    called = []
    monkeypatch.setattr(pm, "load_person_age_bands", lambda *a, **k: called.append(1) or {"juniper": "child"})
    with pg.begin() as conn:
        s = pm.run_person_model(conn, NOW + timedelta(minutes=10), CFG)
    assert called == [] and "priors" in s["person_age_veto_error"] and s["person_age_vetoes"] == 0


@needs_pg
def test_confirm_revokes_clear_the_age_veto_in_the_same_statement(pg) -> None:
    from sqlalchemy import text

    from app import vision_individuals as vi

    with pg.begin() as conn:
        conn.execute(text("ALTER TABLE vision_person_attribution ADD COLUMN IF NOT EXISTS age_veto jsonb"))
        assert vi._age_veto_clear(conn) == ", age_veto = NULL"
        conn.execute(text("ALTER TABLE vision_person_attribution DROP COLUMN age_veto"))
        try:
            assert vi._age_veto_clear(conn) == ""
        finally:
            conn.execute(text("ALTER TABLE vision_person_attribution ADD COLUMN IF NOT EXISTS age_veto jsonb"))


# --- clue veto (design 2026-11-24, patch 3) -----------------------------------------------------------

ALL = frozenset({"stroller", "dog"})


def test_clue_counts_use_passages_and_only_kinds_the_detector_was_boxing() -> None:
    obs = [("p1", frozenset({"stroller"}), ALL), ("p1", frozenset(), ALL),          # one passage, seen once
           ("p2", frozenset(), ALL),
           ("old", frozenset(), frozenset({"dog"}))]                               # before strollers were boxed
    assert pm.clue_counts(obs) == {"stroller": (1, 2), "dog": (0, 3)}


def test_clue_llr_is_negative_when_the_person_never_shows_the_clue() -> None:
    street = {"stroller": (26, 301)}
    regular = {"stroller": (0, 189)}
    llr = pm.clue_llr({"stroller": (1, 1)}, regular, street, 10)
    assert llr is not None and llr < -3.0
    assert pm.clue_llr({"stroller": (1, 1)}, {"stroller": (0, 5)}, street, 10) is None   # too few passages
    assert pm.clue_llr({"stroller": (0, 4)}, regular, street, 10) is None               # no clue shown
    # Once per cluster: seven stroller passages of one mixed cluster do not add up.
    assert pm.clue_llr({"stroller": (7, 57)}, regular, street, 10) == pytest.approx(llr)
    # Someone who does push a stroller, just less than the street: never near the cutoff.
    assert pm.clue_llr({"stroller": (7, 57)}, {"stroller": (2, 40)}, street, 10) > -1.0


def _clues(person_rates):
    return ({"x": {"stroller": (1, 1)}}, person_rates, {"stroller": (26, 301)})


def test_clue_veto_drops_the_question_and_never_changes_the_name() -> None:
    album, bars, cl = _two_people()
    (off,) = pm.attribute(cl, album, bars, {}, CFG)
    assert off["person_label"] == "A" and off["band"] == "unsure"
    trace: dict = {}
    # A is vetoed: no guess at all -- NOT "Is this B?" instead.
    assert pm.attribute(cl, album, bars, {}, CFG, clue_trace=trace,
                        clues=_clues({"A": {"stroller": (0, 189)}, "B": {"stroller": (20, 100)}})) == []
    assert set(trace["x"]) == {"A"}
    # Only B (not the guess) would be vetoed: the guess is untouched.
    assert pm.attribute(cl, album, bars, {}, CFG, clues=_clues({"B": {"stroller": (0, 189)}})) == [off]


def test_clue_veto_turns_an_accept_into_unsure_with_the_same_name() -> None:
    album, bars, cl = _two_people()
    bars = dict(bars)
    bars[("A", "body")] = pm.Bar("A", "body", 0.0, None, 19, 19)
    (off,) = pm.attribute(cl, album, bars, {}, CFG)
    assert (off["person_label"], off["band"]) == ("A", "accept")
    (on,) = pm.attribute(cl, album, bars, {}, CFG, clues=_clues({"A": {"stroller": (0, 189)}}))
    assert (on["person_label"], on["band"]) == ("A", "unsure") and set(on["clue_veto"]) == {"A"}


def test_clue_veto_never_promotes_the_other_of_two_accepts() -> None:
    album, bars, cl = _two_people()
    bars = {k: pm.Bar(b.person, b.channel, 0.0, None, 19, 19) for k, b in bars.items()}
    (off,) = pm.attribute(cl, album, bars, {}, CFG)
    assert off["band"] == "unsure"                       # accepted for two people
    for vetoed in ("A", "B"):
        got = pm.attribute(cl, album, bars, {}, CFG, clues=_clues({vetoed: {"stroller": (0, 189)}}))
        assert all(g["band"] != "accept" for g in got)
        assert all(g["person_label"] == off["person_label"] for g in got)


def test_clue_veto_changes_nothing_without_evidence_or_on_a_prior_camera() -> None:
    album, bars, cl = _two_people()
    base = pm.attribute(cl, album, bars, {}, CFG)
    for rates in ({"A": {"stroller": (0, 5)}}, {"A": {"stroller": (30, 100)}}, {}):
        assert pm.attribute(cl, album, bars, {}, CFG, clues=_clues(rates)) == base
    off_cfg = _dc.replace(CFG, clue_veto_llr=99.0)
    assert pm.attribute(cl, album, bars, {}, off_cfg, clues=_clues({"A": {"stroller": (0, 189)}})) == base
    album_o, bars_o, office = _office_world()
    base_o = pm.attribute(office, album_o, bars_o, {}, CFG, priors=PRIORS)
    cid = next(iter(office))
    every = {p: {"stroller": (0, 189)} for p in album_o}
    assert pm.attribute(office, album_o, bars_o, {}, CFG, priors=PRIORS,
                        clues=({cid: {"stroller": (3, 3)}}, every, {"stroller": (26, 301)})) == base_o


def test_settings_ship_the_clue_veto_on() -> None:
    from app.settings import Settings
    from app.vision_individuals_loop import person_model_config

    assert person_model_config(Settings()).clue_veto_enabled is True
    assert person_model_config(Settings(VISION_PERSON_CLUE_VETO_ENABLED=False)).clue_veto_enabled is False
    assert "\nVISION_PERSON_CLUE_VETO_ENABLED=true\n" in (SERVICE / ".env_example").read_text()


# --- uniform veto (design 2026-11-24, "Uniform or street clothes") ------------------------------------

def _days(name: str, values, stream: str = "walkway") -> list:
    return [(name, stream, f"2026-12-{i % 28 + 1:02d}", v) for i, v in enumerate(values)]


# Two drivers and two neighbors, 20 days each: drivers 0.000 to 0.019, neighbors -0.069 to -0.050.
_UP, _LOW = [i / 1000 for i in range(20)], [-0.069 + i / 1000 for i in range(20)]
WORLD = _days("driver one", _UP) + _days("driver two", _UP) + _days("neighbor one", _LOW) + _days("neighbor two", _LOW)


def test_uniform_against_reads_both_directions() -> None:
    a = _days("a", _UP)          # a wears a uniform in their album
    assert pm.uniform_against("A", "walkway", -0.05, WORLD + a) == "no_uniform"
    assert pm.uniform_against("A", "walkway", 0.01, WORLD + a) is None
    b = _days("a", _LOW)         # the same person in street clothes
    assert pm.uniform_against("A", "walkway", 0.01, WORLD + b) == "in_uniform"
    assert pm.uniform_against("A", "walkway", -0.06, WORLD + b) is None


def test_uniform_against_says_nothing_when_there_is_too_little_to_compare() -> None:
    a = _days("a", _UP)
    assert pm.uniform_against("A", "walkway", None, WORLD + a) is None                # no readable vector
    assert pm.uniform_against("A", "", -0.05, WORLD + a) is None                      # camera unknown
    assert pm.uniform_against("A", "doorbell", -0.05, WORLD + a) is None              # nobody known there
    assert pm.uniform_against("A", "walkway", -0.05, WORLD) is None                   # no album
    assert pm.uniform_against("A", "walkway", -0.05, WORLD + a[:4]) is None           # 4 album days
    only_one = [d for d in WORLD if d[0] != "driver two"]
    assert pm.uniform_against("A", "walkway", -0.05, only_one + a) is None            # one other wearer


def test_uniform_bar_never_cuts_what_is_normal_for_the_person_and_own_days_never_tighten_it() -> None:
    # 20 own days down to -0.040, half of them low: -0.035 is normal for them, though not for the other drivers.
    own = _days("a", [-0.040] * 9 + [0.01] * 11)
    assert pm.uniform_against("A", "walkway", -0.035, WORLD + own) is None
    assert pm.uniform_against("A", "walkway", -0.050, WORLD + own) == "no_uniform"
    # Too few of their days on THIS camera: the others' bar holds.
    few = _days("a", [-0.040, 0.01, 0.01, 0.01]) + _days("a", [0.01] * 6, stream="doorbell")
    assert pm.uniform_against("A", "walkway", -0.035, WORLD + few) == "no_uniform"
    # A very steady album does not make its own bar stricter than the others'.
    steady = _days("a", [0.019] * 20)
    assert pm.uniform_against("A", "walkway", 0.005, WORLD + steady) is None


def test_uniform_against_claims_nothing_about_somebody_between_the_two_kinds() -> None:
    between = _days("a", [-0.025] * 20)
    assert pm.uniform_against("A", "walkway", 0.05, WORLD + between) is None
    assert pm.uniform_against("A", "walkway", -0.09, WORLD + between) is None
    # Nor do they count as somebody to compare with: the drivers' bar needs two others.
    one_driver = [d for d in WORLD if d[0] != "driver two"]
    assert pm.uniform_against("driver one", "walkway", -0.09, one_driver + between) is None


def _uniform_crop(cid: str, cluster: str, day: str, key: str, stream: str = "walkway") -> pm.Crop:
    import json

    from orion.vision import uniform_read as ur

    v = pm.unit(json.loads(ur.TEXT_VECTORS_PATH.read_text())[key])
    return pm.Crop(cid, cluster, day, {"body": v}, stream, ur.UNIFORM_MODEL_ID)


def test_uniform_days_counts_a_group_once_a_day_and_leaves_out_things() -> None:
    album = {"A": {1: [_uniform_crop("1", "g", "2026-12-01", "uniform"), _uniform_crop("2", "g", "2026-12-01", "uniform"),
                       _uniform_crop("3", "g", "2026-12-02", "uniform")],
                   -1: [_uniform_crop("4", "h", "2026-12-03", "street_clothes")]},
             "Yard Skeleton": {1: [_uniform_crop("5", "s", "2026-12-01", "uniform")]}}
    got = pm.uniform_days(album, frozenset({"yard skeleton"}))
    assert [d[:3] for d in got] == [("a", "walkway", "2026-12-01"), ("a", "walkway", "2026-12-02")]
    assert all(d[3] > 0 for d in got)


def _on_walkway(clusters: dict) -> dict:
    return {k: [_dc.replace(c, stream="walkway") for c in cs] for k, cs in clusters.items()}


def test_uniform_veto_drops_the_question_and_never_asks_about_the_next_person() -> None:
    album, bars, cl = _two_people()
    cl = _on_walkway(cl)
    (off,) = pm.attribute(cl, album, bars, {}, CFG)
    assert (off["person_label"], off["band"]) == ("A", "unsure")
    trace: dict = {}
    assert pm.attribute(cl, album, bars, {}, CFG, uniforms=({"x": -0.06}, WORLD + _days("a", _UP)),
                        uniform_trace=trace) == []
    assert trace == {"x": ("A", "no_uniform")}
    # Only B, who is not the guess, would be ruled out: nothing changes.
    assert pm.attribute(cl, album, bars, {}, CFG, uniforms=({"x": -0.06}, WORLD + _days("b", _UP))) == [off]
    # Nothing to read on this group: nothing changes.
    assert pm.attribute(cl, album, bars, {}, CFG, uniforms=({}, WORLD + _days("a", _UP))) == [off]


def test_uniform_veto_turns_an_accept_into_unsure_with_the_same_name() -> None:
    album, bars, cl = _two_people()
    cl, bars = _on_walkway(cl), dict(bars)
    bars[("A", "body")] = pm.Bar("A", "body", 0.0, None, 19, 19)
    (on,) = pm.attribute(cl, album, bars, {}, CFG, uniforms=({"x": -0.06}, WORLD + _days("a", _UP)))
    assert (on["person_label"], on["band"], on["uniform_veto"]) == ("A", "unsure", "no_uniform")


def test_uniform_veto_beside_two_accepts_and_beside_the_clue_veto() -> None:
    album, bars, cl = _two_people()
    cl = _on_walkway(cl)
    against_a = ({"x": -0.06}, WORLD + _days("a", _UP))
    both = {k: pm.Bar(b.person, b.channel, 0.0, None, 19, 19) for k, b in bars.items()}
    assert pm.attribute(cl, album, both, {}, CFG)[0]["band"] == "unsure"          # accepted for two people
    assert pm.attribute(cl, album, both, {}, CFG, uniforms=against_a) == []        # so it was a question: dropped
    only_a = {**bars, ("A", "body"): pm.Bar("A", "body", 0.0, None, 19, 19)}
    trace: dict = {}
    (g,) = pm.attribute(cl, album, only_a, {}, CFG, uniforms=against_a, clue_trace=trace,
                        clues=_clues({"A": {"stroller": (0, 189)}}))
    assert (g["person_label"], g["band"], g["uniform_veto"]) == ("A", "unsure", "no_uniform") and "clue_veto" in g


def test_uniform_veto_is_off_on_a_camera_with_a_prior() -> None:
    album, bars, office = _office_world()
    base = pm.attribute(office, album, bars, {}, CFG, priors=PRIORS)
    cid, stream = next(iter(office)), pm.cluster_stream(next(iter(office.values())))
    world = [(n, stream, d, v) for n, _s, d, v in WORLD]
    everyone = [(p.casefold(), stream, d, v) for p in album for _n, _s, d, v in _days("x", _UP)]
    name = base[0]["person_label"]
    assert pm.uniform_against(name, stream, -0.06, world + everyone) == "no_uniform"   # it would speak
    assert pm.attribute(office, album, bars, {}, CFG, priors=PRIORS,
                        uniforms=({cid: -0.06}, world + everyone)) == base


def test_settings_ship_the_uniform_veto_on() -> None:
    from app.settings import Settings
    from app.vision_individuals_loop import person_model_config

    assert person_model_config(Settings()).uniform_veto_enabled is True
    assert person_model_config(Settings(VISION_PERSON_UNIFORM_VETO_ENABLED=False)).uniform_veto_enabled is False
    assert "\nVISION_PERSON_UNIFORM_VETO_ENABLED=true\n" in (SERVICE / ".env_example").read_text()


@needs_pg
def test_load_crop_clues_counts_a_kind_only_on_cameras_that_box_it(pg) -> None:
    """A camera that has not boxed strollers yet (the office; the doorbell before
    2026-11-24) must not count its passages as "no stroller"."""
    from sqlalchemy import text

    t0 = datetime(2026, 11, 20, 18, 0, tzinfo=timezone.utc)
    rows = [  # crop_id, stream, label, minutes after t0, box
        ("w-old", "walkway", "person", -60, [100, 100, 140, 200]),   # before the walkway's first stroller
        ("w-p", "walkway", "person", 0, [100, 100, 140, 200]),
        ("w-s", "walkway", "stroller", 0, [130, 150, 180, 200]),      # next to w-p, same frame
        ("w-far", "walkway", "person", 5, [100, 100, 140, 200]),
        ("w-s2", "walkway", "stroller", 5, [600, 150, 650, 200]),     # same frame, far away
        ("d-p", "doorbell", "person", 10, [100, 100, 140, 200]),      # doorbell never boxed a stroller
        ("d-dog", "doorbell", "dog", 10, [110, 160, 150, 200]),
    ]
    with pg.begin() as conn:
        for cid, stream, label, mins, box in rows:
            conn.execute(text(
                "INSERT INTO vision_crop_observation (crop_id, observation_id, stream_id, observed_at, label, box_xyxy, score) "
                "VALUES (:c, :c, :s, :t, :l, :b, 0.5)"),
                {"c": cid, "s": stream, "t": t0 + timedelta(minutes=mins), "l": label, "b": box})
    with pg.connect() as conn:
        got = pm.load_crop_clues(conn, ["w-old", "w-p", "w-far", "d-p"], ("stroller", "dog"))
    assert got["w-old"][1] == frozenset() and got["w-old"][2] == frozenset()
    assert got["w-p"][1] == {"stroller"} and got["w-p"][2] == {"stroller"}
    assert got["w-far"][1] == frozenset() and got["w-far"][2] == {"stroller"}
    assert got["d-p"][1] == {"dog"} and got["d-p"][2] == {"dog"}          # dog yes; stroller not eligible


# --- pictures she answered by themselves, and "Who is this?" cards --------------------------------------------------------


@pytest.fixture()
def sitting(pg):
    """Pictures m-0..m-3, all in a group she once named Zelda, three people in the list, and the real tables of the sitting."""
    from sqlalchemy import text

    wipe = text("TRUNCATE vision_belief_check, vision_name_correction, vision_who_card, vision_picture_answer, person CASCADE")
    with pg.begin() as conn:
        conn.exec_driver_sql((REPO / "services/orion-sql-db/manual_migration_sitting_pictures_v1.sql").read_text())
        conn.execute(wipe)
        _add_cluster(conn, "m", "Zelda", [_vec(1.0)] * 4, day=1)
        conn.execute(text("INSERT INTO person (person_id, display_name) VALUES ('a', 'Marlow'), ('b', 'Quillon'), ('c', 'Zelda')"))
    yield pg
    with pg.begin() as conn:
        conn.execute(wipe)


def _sitting_card(conn, verdict, crops, *, card="k", said="Marlow") -> None:
    from sqlalchemy import text

    conn.execute(text("INSERT INTO vision_belief_check (check_id, sitting_id, source, stream_id, clue, said_label, was_told, crop_ids, seen_at, "
                      "picked_at, verdict, answered_at) VALUES (:k, 's', 'belief', 'walkway', 'face', :s, false, :c, now(), now(), :v, now())"),
                 {"k": card, "s": said, "c": crops, "v": verdict})


def _picture_answer(conn, crop, answer, true=None, *, card="k", at=0) -> None:
    from sqlalchemy import text

    conn.execute(text("INSERT INTO vision_picture_answer (card_id, crop_id, answer, true_label, answered_at) VALUES (:k, :c, :a, :t, :at)"),
                 {"k": card, "c": crop, "a": answer, "t": true, "at": NOW + timedelta(seconds=at)})


def _taught(engine) -> dict:
    """picture -> {(person, yes or no)}, from her answers in the sitting."""
    out: dict = {}
    with engine.begin() as conn:
        for r in pm._visit_answer_rows(conn, {}):
            out.setdefault(r["crop_id"], set()).add((r["person"], r["polarity"]))
    return out


@needs_pg
def test_two_people_on_one_card_each_teach_their_own_pictures(sitting) -> None:
    with sitting.begin() as conn:
        _sitting_card(conn, "unsure", ["m-0", "m-1", "m-2", "m-3"])      # Marlow is on it, so the gate counts it neither way
        _picture_answer(conn, "m-0", "named", "Marlow")
        _picture_answer(conn, "m-1", "named", "Quillon")
        _picture_answer(conn, "m-2", "stranger")
        _picture_answer(conn, "m-3", "unsure")
    assert _taught(sitting) == {
        "m-0": {("Marlow", 1), ("Zelda", -1)},                           # the group's name loses too
        "m-1": {("Quillon", 1), ("Marlow", -1), ("Zelda", -1)},
        "m-2": {("Marlow", -1), ("Zelda", -1)}}
    with sitting.begin() as conn:                                        # and the older album holds that, not the group's name
        rows, _stats = pm.desired_exemplars(conn, ZONE)
        pm.reconcile_exemplars(conn, rows, NOW)
        album, _ = pm.load_album(conn, ZONE)
    assert {p: sorted(c.crop_id for c in pols.get(1, [])) for p, pols in album.items()} == {
        "Marlow": ["m-0"], "Quillon": ["m-1"], "Zelda": ["m-3"]}


@needs_pg
def test_a_picture_answer_beats_every_card_and_a_picture_she_was_not_shown_learns_nothing(sitting) -> None:
    from sqlalchemy import text

    with sitting.begin() as conn:
        _sitting_card(conn, "wrong", ["m-0", "m-1", "m-2"])              # m-2 is one picture too many for the card
        _picture_answer(conn, "m-0", "named", "Quillon")
        _picture_answer(conn, "m-1", "unsure")
        _sitting_card(conn, "right", ["m-0"], card="other")              # another card says all of it is Marlow
    assert _taught(sitting) == {"m-0": {("Quillon", 1), ("Marlow", -1), ("Zelda", -1)}}
    with sitting.begin() as conn:                                        # her newest answer about one picture
        _picture_answer(conn, "m-0", "named", "Marlow", card="other", at=5)
    assert _taught(sitting)["m-0"] == {("Marlow", 1), ("Zelda", -1)}
    with sitting.begin() as conn:                                        # taken back: a picture row left behind says nothing
        conn.execute(text("UPDATE vision_belief_check SET verdict = NULL"))
    assert _taught(sitting) == {}


@needs_pg
def test_a_typed_name_that_is_nobody_in_the_list_teaches_only_the_not(sitting) -> None:
    from sqlalchemy import text

    with sitting.begin() as conn:
        _sitting_card(conn, "wrong", ["m-0", "m-1", "m-2"])
        _picture_answer(conn, "m-0", "named", "mail carrier")
        _picture_answer(conn, "m-1", "named", "Quillon (Zelda)")
        _picture_answer(conn, "m-2", "named", "Tamsin")
    no = {("Marlow", -1), ("Zelda", -1)}
    assert _taught(sitting) == {"m-0": no, "m-1": no, "m-2": no}
    with sitting.begin() as conn:
        conn.execute(text("INSERT INTO person (person_id, display_name) VALUES ('t', 'Tamsin'), ('u', 'mail carrier')"))
    assert _taught(sitting) == {"m-0": no, "m-1": no, "m-2": no | {("Tamsin", 1)}}, "a description is no name, person row or not"


@needs_pg
def test_two_names_of_one_person_are_never_a_no_for_each_other(sitting) -> None:
    from sqlalchemy import text

    with sitting.begin() as conn:
        conn.execute(text("UPDATE person SET merged_into = 'b' WHERE person_id = 'c'"))      # Zelda is Quillon
        _sitting_card(conn, "wrong", ["m-0"])
        _picture_answer(conn, "m-0", "named", "Quillon")
    assert _taught(sitting) == {"m-0": {("Quillon", 1), ("Marlow", -1)}}


@needs_pg
def test_a_who_card_names_its_pictures_and_no_name_was_said(sitting) -> None:
    from sqlalchemy import text

    put = text("INSERT INTO vision_who_card (card_id, sitting_id, belief_id, stream_id, why, nearest_label, crop_ids, seen_at, picked_at, answer, "
               "true_label, answered_at) VALUES (:i, 's', :i, 'walkway', 'near_miss', 'Marlow', :c, now(), now(), :a, :t, now())")
    with sitting.begin() as conn:
        conn.execute(put, {"i": "w1", "c": ["m-0"], "a": "named", "t": "Quillon"})
        conn.execute(put, {"i": "w2", "c": ["m-1"], "a": "stranger", "t": None})
        conn.execute(put, {"i": "w3", "c": ["m-2", "m-3"], "a": "mixed", "t": None})
        _picture_answer(conn, "m-2", "named", "Quillon", card="w3")
    group = ("Zelda", -1)
    assert _taught(sitting) == {"m-0": {("Quillon", 1), group}, "m-1": {group}, "m-2": {("Quillon", 1), group}}, "nearest_label was never said"
    with sitting.begin() as conn:
        conn.execute(text("UPDATE vision_who_card SET answer = NULL, true_label = NULL"))
    assert _taught(sitting) == {}


@needs_pg
def test_the_sittings_answers_are_read_before_the_picture_tables_exist(sitting) -> None:
    from sqlalchemy import text

    with sitting.begin() as conn:
        _sitting_card(conn, "right", ["m-0"])
        undo = conn.begin_nested()
        conn.execute(text("DROP TABLE vision_picture_answer, vision_who_card"))
        got = [(r["person"], r["crop_id"], r["polarity"]) for r in pm._visit_answer_rows(conn, {})]
        undo.rollback()
    assert got == [("Marlow", "m-0", 1)]


@needs_pg
def test_look_again_leaves_the_card_unsure_and_its_pictures_still_teach(sitting) -> None:
    """In a finished sitting only the pictures get an answer: the verdict stays 'unsure', and the gate still counts nothing."""
    from sqlalchemy import text

    from orion.vision.belief_gate import CHECKS_SQL

    with sitting.begin() as conn:
        _sitting_card(conn, "unsure", ["m-0", "m-1", "m-2"])             # m-2 was not shown
        _picture_answer(conn, "m-0", "named", "Quillon")
        _picture_answer(conn, "m-1", "named", "Quillon")
        conn.execute(text("INSERT INTO vision_name_correction (correction_id, check_id, stream_id, said_label, true_label, was_told, seen_at, corrected_at) "
                          "VALUES ('n', 'k', 'walkway', 'Marlow', 'Quillon', false, now(), now())"))
        conn.execute(text("UPDATE vision_belief_check SET model_version = 'm'"))
        assert conn.execute(text(CHECKS_SQL), {"model": "m"}).fetchall() == []
    said = {("Quillon", 1), ("Marlow", -1), ("Zelda", -1)}
    assert _taught(sitting) == {"m-0": said, "m-1": said}


@needs_pg
def test_a_login_that_may_not_read_picture_answers_keeps_the_rest(sitting) -> None:
    from sqlalchemy import text

    with sitting.begin() as conn:
        _sitting_card(conn, "right", ["m-0"])
        undo = conn.begin_nested()
        conn.execute(text("CREATE ROLE pm_no_cards"))
        conn.execute(text("GRANT SELECT ON ALL TABLES IN SCHEMA public TO pm_no_cards"))
        conn.execute(text("REVOKE ALL ON vision_picture_answer FROM pm_no_cards"))
        conn.execute(text("SET LOCAL ROLE pm_no_cards"))
        got = [(r["person"], r["crop_id"], r["polarity"]) for r in pm._visit_answer_rows(conn, {})]
        undo.rollback()
    assert got == [("Marlow", "m-0", 1)]
