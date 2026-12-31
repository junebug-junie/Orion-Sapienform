"""One belief per person per visit (app/vision_belief.py). The last tests need ORION_TEST_PG_URI, a throwaway Postgres, with
walkway_camera_v1 ... vision_office_session_v1 (see test_vision_office_sessions_pg.py), vision_adaface_v1, vision_motion_v1 and
vision_visit_belief_v1 applied."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

SERVICE = Path(__file__).resolve().parents[1]
for p in (str(SERVICE.parents[1]), str(SERVICE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import vision_belief as vb  # noqa: E402

T0 = datetime(2026, 12, 24, 20, 0, tzinfo=timezone.utc)
TZ = ZoneInfo("America/Denver")
DIM = 512


def who(n: int) -> np.ndarray:
    v = np.zeros(DIM, np.float32)
    v[n] = 1.0
    return v


def look(person: int, k: int, near: float = 0.8, **kw) -> vb.Face:
    """A face of that person: this close to their centre, and unlike every other look of theirs in the rest."""
    v = near * who(person) + np.sqrt(1 - near ** 2) * who(100 + 40 * person + k % 40)
    return vb.Face(kw.pop("crop", f"c{person}-{k}"), kw.pop("at", T0 + timedelta(seconds=10 * k)), vb.unit(v), kw.pop("px", 90.0),
                   kw.pop("prob", 0.99), kw.pop("recipe", "5pt-flipsum-fullframe-v1"))


def album(*people: int) -> vb.Album:
    return vb.Album({f"p{n}": [look(n, k + 20, crop=f"album{n}-{k}") for k in range(5)] for n in people})


def test_two_people_in_one_room_visit_are_two_beliefs():
    faces = [look(1, k) for k in range(12)] + [look(2, k, at=T0 + timedelta(seconds=10 * k + 5)) for k in range(4)]
    groups = vb.split_people(faces)
    assert [len(g) for g in groups] == [12, 4]
    said = [vb.decide(g, album(1, 2, 3)) for g in groups]
    assert [(b.answer, b.person, b.clue) for b in said] == [("known", "p1", "face"), ("known", "p2", "face")]


def test_two_faces_in_one_frame_are_never_one_person_however_alike():
    faces = [look(1, 1, near=0.99, crop="a"), look(1, 2, near=0.99, crop="b", at=T0 + timedelta(seconds=10))]
    assert len(vb.split_people(faces)) == 2
    assert len(vb.split_people([faces[0], look(1, 2, near=0.99, crop="b", at=T0 + timedelta(seconds=99))])) == 1


def test_a_near_tie_and_a_weak_match_get_no_name():
    tie = vb.Face("x", T0, vb.unit(who(1) + who(2)), 90.0, 0.99)
    assert vb.decide([tie], album(1, 2)).answer == "unclear"
    weak = vb.Face("y", T0, vb.unit(0.45 * who(1) + 0.89 * who(9)), 90.0, 0.99)
    b = vb.decide([weak], album(1, 2))
    assert b.answer == "unclear" and b.person is None and b.scores["nearest"] == "p1"


@pytest.mark.parametrize("sizes, named", [
    ((27.2,), False), ((25.5,), False),             # Juniper called both of these wrong, 2026-12-28 and 2026-12-29
    ((59.9,), False), ((60.0,), True), ((89.2,), True), ((20.0, 45.0), False), ((20.0, 75.0), True), ((32.0, 32.0, 32.0), True)])
def test_one_or_two_small_faces_never_give_a_name(sizes, named):
    b = vb.decide([look(1, k, near=0.95, px=px) for k, px in enumerate(sizes)], album(1, 2))
    assert (b.answer, b.person) == (("known", "p1") if named else ("unclear", None))
    # Without a name it can still be a "Who is this?" card: the Hub reads these two.
    assert b.scores["nearest"] == "p1" and b.scores["best"] >= vb.KNOWN_AT
    assert ("not enough for a name" in b.scores.get("why", "")) is not named


def test_no_face_is_unclear_and_somebody_unknown_is_new_then_familiar():
    assert vb.decide([], album(1)).answer == "unclear"
    stranger = [look(7, 1)]
    assert vb.decide(stranger, album(1, 2)).answer == "new"
    seen = [("2026-12-20", look(7, 3).vec)]
    assert vb.decide(stranger, album(1, 2), seen, "2026-12-24").answer == "familiar"
    assert vb.decide(stranger, album(1, 2), seen, "2026-12-20").answer == "new", "the same day is one visit in two parts"


def test_a_refused_picture_that_is_closer_takes_the_name_away():
    al = album(1)
    al.refused["p1"] = [look(1, 1, crop="refused")]
    assert vb.decide([look(1, 1)], al).answer == "unclear"


def test_the_visits_own_pictures_do_not_vouch_for_it():
    mine = [look(1, k, crop=f"m{k}") for k in range(3)]
    assert vb.score_people(mine, vb.Album({"p1": mine})) == []


def test_only_enlarged_faces_make_the_enlarged_clue():
    small = [look(1, k, recipe="5pt-flipsum-fullframe-headx3-v1") for k in range(2)]
    assert vb.decide(small, album(1)).clue == "face_enlarged"
    assert vb.decide(small + [look(1, 5)], album(1)).clue == "face"


def test_a_name_from_saved_copies_is_never_the_live_clue():
    saved = [look(1, k, recipe="5pt-flipsum-savedcopy-v1") for k in range(2)]
    assert vb.decide(saved, album(1)).clue == "face_saved"
    assert vb.decide(saved + [look(1, 5)], album(1)).clue == "face_saved"


def test_a_small_saved_copy_and_a_doubtful_face_are_not_used():
    assert not vb.usable(look(1, 1, px=40.0, recipe="5pt-flipsum-savedcopy-v1"))
    assert vb.usable(look(1, 1, px=20.0)) and not vb.usable(look(1, 1, prob=0.7))


def album_rows(*said):
    """(face, guess[, name[, polarity]]) as load_album reads them."""
    out = []
    for f, guess, *rest in said:
        name, polarity = (rest + ["p1", 1][len(rest):])
        out.append((name, polarity, guess, f.crop_id, f.at, f.vec, f.px, f.prob, f.recipe))
    return out


def test_a_guess_teaches_only_what_agrees_with_her_own_pictures_in_any_order():
    import random

    named = [look(1, k, crop=f"said{k}") for k in range(3)]
    like = look(1, 9, crop="like")
    other = look(2, 1, crop="other")
    # Like the good guess (0.92), not like her own pictures (0.4): one guess never vouches for another.
    chain = vb.Face("chain", T0, vb.unit(0.5 * who(1) + np.sqrt(0.75) * who(100 + 40 + 9)), 90.0, 0.99)
    assert like.vec @ chain.vec > 0.9 and named[0].vec @ chain.vec < 0.45
    # Like one picture of hers (0.81) and none of the others (0.24): one is enough.
    one = vb.Face("one", T0, vb.unit(0.3 * who(1) + np.sqrt(0.91) * who(100 + 40 + 0)), 90.0, 0.99)
    assert named[0].vec @ one.vec > 0.8 and named[1].vec @ one.vec < 0.25
    # The same picture as a guess and as her yes in a sitting: her yes counts, whichever row comes first.
    both = look(4, 5, crop="both")
    rows = album_rows(*[(f, False) for f in named], (like, True), (other, True), (chain, True), (one, True), (both, True), (both, False),
                      (look(3, 1, crop="lone"), True, "p3"))
    seen = set()
    for seed in range(20):
        random.Random(seed).shuffle(rows)
        al = vb.build_album(rows, {}, frozenset())
        assert {p: {f.crop_id for f in pics} for p, pics in al.faces.items()} == {"p1": {"said0", "said1", "said2", "like", "one", "both"}}
        assert al.left_out == {"p1": 2, "p3": 1}, "nobody ever said who p3 is by a picture of their own"
        seen.add((vb.album_version(al, {}), str(vb.score_people([look(1, 30)], al))))
    assert len(seen) == 1


def test_the_album_version_changes_when_guesses_are_left_out():
    al = album(1)
    fewer = vb.Album(dict(al.faces), {}, {"p1": 1})
    assert vb.album_version(al, {}) != vb.album_version(fewer, {})
    more = vb.Album({"p1": al.faces["p1"] + [look(1, 60)]})
    assert vb.album_version(al, {}) == vb.album_version(more, {}), "one more picture decides nothing again"


# ---------------------------------------------------------------- against a real Postgres

PG = os.getenv("ORION_TEST_PG_URI", "")
needs_pg = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
MODEL = "adaface_ir101_webface12m:5pt-flipsum-fullframe-v1:2ea535a43877"


@pytest.fixture()
def conn():
    from sqlalchemy import create_engine, text

    engine = create_engine(PG)
    with engine.begin() as c:
        c.execute(text("TRUNCATE vision_visit_belief, vision_belief_check, vision_crop_observation, vision_person_exemplar, "
                       "vision_motion_story, vision_office_session CASCADE"))
        yield c
        c.execute(text("DELETE FROM person WHERE person_id LIKE 'vb-%'"))
    engine.dispose()


def crop(conn, f: vb.Face, stream="walkway") -> str:
    from sqlalchemy import text

    conn.execute(text("INSERT INTO vision_crop_observation (crop_id, observation_id, stream_id, observed_at, label, score, box_xyxy, adaface_embedding, "
                      "adaface_model_id, adaface_norm, adaface_face_px, adaface_face_prob) VALUES (:i, :i, :s, :t, 'person', 0.9, "
                      "ARRAY[0,0,100,300]::real[], :v, :m, 40, :px, :pr)"),
                 {"i": f.crop_id, "s": stream, "t": f.at, "v": [float(x) for x in f.vec], "m": MODEL, "px": f.px, "pr": f.prob})
    return f.crop_id


def label(conn, person: int, row: bool = True) -> None:
    """Pictures Juniper named, and the person row a name of hers makes (app/person_record.py)."""
    from sqlalchemy import text

    if row:
        conn.execute(text("INSERT INTO person (person_id, display_name) VALUES (:i, :n) ON CONFLICT DO NOTHING"), {"i": f"vb-{person}", "n": f"P{person} "})
    for k in range(4):
        cid = crop(conn, look(person, 20 + k, crop=f"album{person}-{k}", at=T0 - timedelta(days=30, minutes=k)))
        conn.execute(text("INSERT INTO vision_person_exemplar (exemplar_id, person_label, crop_id, polarity, source, added_at) "
                          "VALUES (:e, :p, :c, 1, 'label', :t)"), {"e": f"e{cid}", "p": f"p{person}", "c": cid, "t": T0})


def story(conn, sid: str, crops, start=T0) -> None:
    from sqlalchemy import text

    conn.execute(text("INSERT INTO vision_motion_story (story_id, stream_id, kind, started_at, ended_at, detection_count, used_detections, "
                      "edge_clipped_count, speed_class, published, clean, crop_ids, rules_version) VALUES (:i, 'walkway', 'person', :s, :e, 3, 3, 0, "
                      "'walking', true, true, :c, 1)"), {"i": sid, "s": start, "e": start + timedelta(seconds=30), "c": crops})


def rows(conn):
    from sqlalchemy import text

    return {r.belief_id: r for r in conn.execute(text("SELECT * FROM vision_visit_belief WHERE revoked_at IS NULL"))}


@needs_pg
def test_a_pass_gets_one_silent_belief_and_is_not_decided_forever(conn):
    label(conn, 1), label(conn, 2)
    story(conn, "s1", [crop(conn, look(1, k)) for k in range(2)])
    out = vb.run_beliefs(conn, T0 + timedelta(minutes=5), TZ)
    b = rows(conn)["s1#0"]
    assert out["beliefs_known"] == 1 and (b.answer_kind, b.person_label, b.top_clue, b.shadow) == ("known", "p1", "face", True)
    vb.run_beliefs(conn, T0 + timedelta(minutes=40), TZ)
    assert vb.run_beliefs(conn, T0 + timedelta(minutes=41), TZ) == {"beliefs_visits": 0}


@needs_pg
def test_a_new_rule_counts_from_zero_and_decides_old_visits_again(conn, monkeypatch):
    """v1 named from one small face, and 2 of its 18 checked names were wrong: its checks must not count for the rule after it."""
    from sqlalchemy import text

    assert vb.MODEL_VERSION == "face-belief-v2"
    label(conn, 1), label(conn, 2)
    story(conn, "small", [crop(conn, look(1, 1, px=27.0))])
    story(conn, "checked", [crop(conn, look(2, 1, px=27.0))])
    monkeypatch.setattr(vb, "MODEL_VERSION", "face-belief-v1"), monkeypatch.setattr(vb, "FEW", 0)
    vb.run_beliefs(conn, T0 + timedelta(minutes=40), TZ)
    assert {b.person_label for b in rows(conn).values()} == {"p1", "p2"}
    for n in range(60):
        conn.execute(text("INSERT INTO vision_belief_check (check_id, sitting_id, source, belief_id, stream_id, clue, said_label, was_told, "
                          "model_version, seen_at, picked_at, verdict, answered_at) VALUES (:i, 'sit', 'belief', :b, 'walkway', 'face', :p, false, "
                          "'face-belief-v1', now(), now(), 'right', now())"), {"i": f"k{n}", "b": "checked#0" if n == 0 else f"old{n}", "p": f"p{n % 8}"})
    monkeypatch.undo()
    out = vb.run_beliefs(conn, T0 + timedelta(minutes=50), TZ)
    got = rows(conn)
    assert out["beliefs_visits"] == 1 and out["beliefs_may_speak"] == []
    assert (got["small#0"].answer_kind, got["small#0"].person_label, got["small#0"].model_version) == ("unclear", None, "face-belief-v2")
    assert (got["checked#0"].person_label, got["checked#0"].model_version) == ("p2", "face-belief-v1"), "she checked that one: it stays"


@needs_pg
def test_a_passed_camera_speaks_and_a_checked_belief_never_changes(conn):
    from sqlalchemy import text

    label(conn, 1), label(conn, 2)
    story(conn, "s1", [crop(conn, look(1, 1))])
    vb.run_beliefs(conn, T0 + timedelta(minutes=1), TZ)
    ins = text("INSERT INTO vision_belief_check (check_id, sitting_id, source, belief_id, stream_id, clue, said_label, was_told, model_version, "
               "seen_at, picked_at, verdict, answered_at) VALUES (:i, 'sit', 'belief', :b, 'walkway', 'face', :p, false, :m, now(), now(), 'right', now())")
    for n in range(60):
        conn.execute(ins, {"i": f"k{n}", "b": "s1#0" if n == 0 else f"old{n}", "p": f"p{n % 8}", "m": vb.MODEL_VERSION})
    story(conn, "s2", [crop(conn, look(2, 1))], start=T0 + timedelta(minutes=2))
    out = vb.run_beliefs(conn, T0 + timedelta(minutes=5), TZ)
    got = rows(conn)
    assert out["beliefs_may_speak"] == ["face/walkway"]
    assert got["s2#0"].shadow is False
    assert got["s1#0"].shadow is True, "she checked that row: it stays as she saw it"


@needs_pg
def test_a_room_visit_holds_two_people_and_a_shrunk_one_is_revoked(conn):
    from sqlalchemy import text

    label(conn, 1), label(conn, 2)
    for f in [look(1, k) for k in range(6)] + [look(2, k, at=T0 + timedelta(seconds=10 * k + 5)) for k in range(4)]:
        crop(conn, f, stream="carbon")
    conn.execute(text("INSERT INTO vision_office_session (session_id, stream_id, status, started_at, last_seen_at) "
                      "VALUES ('r1', 'carbon', 'open', :s, :e)"), {"s": T0 - timedelta(minutes=1), "e": T0 + timedelta(minutes=5)})
    vb.run_beliefs(conn, T0 + timedelta(minutes=6), TZ)
    assert {b.person_label for b in rows(conn).values()} == {"p1", "p2"}
    conn.execute(text("DELETE FROM vision_crop_observation WHERE crop_id LIKE 'c2-%'"))
    vb.run_beliefs(conn, T0 + timedelta(minutes=7), TZ)
    assert {b.person_label for b in rows(conn).values()} == {"p1"}


@needs_pg
def test_a_live_look_is_used_before_a_saved_copy(conn):
    from sqlalchemy import text

    ids = [crop(conn, look(1, 1)), crop(conn, look(2, 2))]
    conn.execute(text("UPDATE vision_crop_observation SET adaface_model_id = replace(adaface_model_id, 'fullframe-v1', 'savedcopy-v1') WHERE crop_id = 'c2-2'"))
    visit = vb.Visit("s", "story", "walkway", T0, T0 + timedelta(minutes=1), tuple(ids))
    assert [[f.crop_id for f in g] for g in vb.visit_people(conn, visit)] == [["c1-1"]]
    assert [[f.crop_id for f in g] for g in vb.visit_people(conn, vb.Visit("s", "story", "walkway", T0, T0, ("c2-2",)))] == [["c2-2"]]


@needs_pg
def test_a_checked_visit_is_settled_however_early_it_was_picked(conn):
    label(conn, 1), label(conn, 2)
    story(conn, "s1", [crop(conn, look(1, 1))])
    vb.run_beliefs(conn, T0 + timedelta(minutes=5), TZ)
    _check(conn, "s1#0", "right")
    assert vb.run_beliefs(conn, T0 + timedelta(hours=9), TZ) == {"beliefs_visits": 0}


def sitting_tables(conn) -> None:
    """The real migration: vision_who_card and vision_picture_answer."""
    conn.exec_driver_sql((SERVICE.parents[1] / "services/orion-sql-db/manual_migration_sitting_pictures_v1.sql").read_text())


@needs_pg
def test_a_belief_on_a_who_card_is_not_decided_again_and_the_table_may_be_missing(conn):
    from sqlalchemy import text

    conn.execute(text("DROP TABLE IF EXISTS vision_who_card, vision_picture_answer"))
    late = T0 + timedelta(hours=9)
    story(conn, "s1", [crop(conn, look(3, 1))])
    story(conn, "s2", [crop(conn, look(3, 2))], start=T0 + timedelta(hours=1))
    label(conn, 1), label(conn, 2)
    assert vb.run_beliefs(conn, late, TZ)["beliefs_visits"] == 2
    assert {b.answer_kind for b in rows(conn).values()} == {"new"}
    sitting_tables(conn)
    conn.execute(text("INSERT INTO vision_who_card (card_id, sitting_id, belief_id, stream_id, why, seen_at, picked_at) "
                      "VALUES ('w', 'sit', 's1#0', 'walkway', 'near_miss', now(), now())"))
    label(conn, 3)                                        # the album grew: both would get a name now
    assert vb.run_beliefs(conn, late, TZ)["beliefs_visits"] == 1
    got = rows(conn)
    assert (got["s1#0"].answer_kind, got["s2#0"].person_label) == ("new", "p3")
    # Picked while the visit was being decided: the row she is asked about still stays.
    vb.write_visit(conn, vb.Visit("s1", "story", "walkway", T0, T0), [([look(3, 1)], vb.Belief("known", "p3", "face"))], frozenset(), late)
    assert rows(conn)["s1#0"].answer_kind == "new"
    conn.execute(text("DELETE FROM vision_who_card"))


@needs_pg
def test_a_login_that_may_not_read_the_who_cards_still_decides(conn, caplog):
    from sqlalchemy import text

    sitting_tables(conn)
    label(conn, 1), label(conn, 2)
    story(conn, "s1", [crop(conn, look(1, 1))])
    if not conn.execute(text("SELECT 1 FROM pg_roles WHERE rolname = 'vb_no_cards'")).scalar():
        conn.execute(text("CREATE ROLE vb_no_cards"))
    conn.execute(text("GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO vb_no_cards"))
    conn.execute(text("REVOKE ALL ON vision_who_card, vision_picture_answer FROM vb_no_cards"))
    vb._unreadable.clear()
    conn.execute(text("SET LOCAL ROLE vb_no_cards"))
    with caplog.at_level("WARNING"):
        assert vb.run_beliefs(conn, T0 + timedelta(minutes=1), TZ)["beliefs_known"] == 1
        vb.run_beliefs(conn, T0 + timedelta(minutes=2), TZ)
    assert [r.message for r in caplog.records] == ["sitting_tables_not_read missing_or_no_access=vision_who_card"]
    conn.execute(text("RESET ROLE"))
    conn.execute(text("DROP OWNED BY vb_no_cards"))
    conn.execute(text("DROP ROLE vb_no_cards"))


@needs_pg
def test_a_picture_that_joined_after_she_named_the_group_is_a_guess(conn):
    from sqlalchemy import text

    conn.execute(text("DELETE FROM vision_individual WHERE individual_id = 'vb-g'"))
    conn.execute(text("INSERT INTO vision_individual (individual_id, stream_id, kind, centroid, centroid_n, first_seen_at, last_seen_at, label, labeled_at) "
                      "VALUES ('vb-g', 'walkway', 'person', '{1,0}', 1, :t, :t, 'p1', :t)"), {"t": T0})
    before = [look(1, k, crop=f"before{k}", at=T0 - timedelta(minutes=k + 1)) for k in range(3)]
    after = [look(1, 9, crop="after-same", at=T0 + timedelta(minutes=1)), look(2, 9, crop="after-other", at=T0 + timedelta(minutes=2))]
    checked = look(4, 8, crop="after-said", at=T0 + timedelta(minutes=3))
    for f in [*before, *after, checked]:
        conn.execute(text("INSERT INTO vision_person_exemplar (exemplar_id, person_label, crop_id, polarity, source, added_at) "
                          "VALUES (:c, 'p1', :c, 1, 'cluster_label', now())"), {"c": crop(conn, f)})
    conn.execute(text("INSERT INTO vision_person_exemplar (exemplar_id, person_label, crop_id, polarity, source, added_at) "
                      "VALUES ('r', 'p1', 'after-said', 1, 'visit_right', now())"))
    conn.execute(text("UPDATE vision_crop_observation SET individual_id = 'vb-g'"))
    al = vb.load_album(conn, frozenset())
    assert {f.crop_id for f in al.faces["p1"]} == {"before0", "before1", "before2", "after-same", "after-said"}
    assert al.left_out == {"p1": 1}
    conn.execute(text("DELETE FROM vision_individual WHERE individual_id = 'vb-g'"))


@needs_pg
def test_a_name_that_is_no_person_row_is_never_told(conn, monkeypatch):
    from orion.vision.belief_gate import Gate

    monkeypatch.setattr(vb, "gate", lambda checks: {("face", "walkway"): Gate(20, 0, 8, True, "passed")})
    label(conn, 1), label(conn, 2, row=False)
    story(conn, "s1", [crop(conn, look(1, 1))])
    story(conn, "s2", [crop(conn, look(2, 1))])
    out = vb.run_beliefs(conn, T0 + timedelta(minutes=2), TZ)
    assert {k: (b.person_label, b.shadow) for k, b in rows(conn).items()} == {"s1#0": ("p1", False), "s2#0": ("p2", True)}
    assert out["beliefs_name_without_a_person_row"] == 1


@needs_pg
def test_the_lines_land_whole_in_the_brief_and_a_full_brief_cuts_later_lines_first(conn, monkeypatch):
    """Real rows, the real reader, the real brief."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from sqlalchemy import text

    from orion.schemas.situation import (ConversationPhaseContextV1, PerceptionContextV1, PlaceContextV1, ReverieContextV1,
                                         ReverieSnippetV1, SituationBriefV1, TimeContextV1)
    from orion.situational import context as situation
    from orion.situational.face_names import fetch_face_names
    from orion.vision.belief_gate import Gate

    monkeypatch.setattr(vb, "gate", lambda checks: {("face", "walkway"): Gate(20, 0, 8, True, "passed")})
    label(conn, 1), label(conn, 2), label(conn, 3, row=False)
    for n in (1, 2, 3):
        story(conn, f"s{n}", [crop(conn, look(n, 1))])
    now = T0 + timedelta(minutes=2)
    vb.run_beliefs(conn, now, TZ)
    conn.execute(text("INSERT INTO vision_name_correction (correction_id, check_id, stream_id, said_label, true_label, was_told, seen_at, corrected_at) "
                      "SELECT 'n', 'k', stream_id, person_label, 'p1', true, started_at, :now FROM vision_visit_belief WHERE belief_id = 's2#0'"), {"now": now})
    named = fetch_face_names(SimpleNamespace(connect=lambda: nullcontext(conn)), now=now, tz=TZ)
    conn.execute(text("DELETE FROM vision_name_correction"))
    names = "People your cameras knew by their face: p1 on the walkway, last seen 1:00 pm (from the face)."
    wrong = ("Names your cameras got wrong: at 1:00 pm on the walkway your cameras took somebody for p2. Juniper says it was p1. "
             "What you remember from those moments may carry the wrong name.")
    assert named[:2] == ((names, wrong), "names=1 corrections=1")          # p3 is no person row, p2 was wrong
    assert [(t["person_label"], t["belief_id"]) for t in named.told] == [("p1", "s1#0")]      # what name_told may later say was told

    brief = SituationBriefV1(
        generated_at=now, time=TimeContextV1.model_construct(time_of_day_label="afternoon", weekday="Thursday", timezone="America/Denver"),
        conversation_phase=ConversationPhaseContextV1.model_construct(phase_change="same", continuity_mode="ongoing"),
        place=PlaceContextV1(), perception=PerceptionContextV1(face_names=" ".join(named.lines)),
        reverie=ReverieContextV1(available=True, snippets=[ReverieSnippetV1(text="why " * 60)]))
    line = f"- {names} {wrong}\n"
    whole = situation._build_prompt_fragment(brief, 7200).compact_text
    assert whole.count(line) == 1 and "…" not in whole
    def status(cap):
        brief.diagnostics.provider_status["perception_face_names"] = named.status
        situation._note_cut_face_names(brief, situation._build_prompt_fragment(brief, cap))
        return brief.diagnostics.provider_status["perception_face_names"]

    assert status(7200) == "names=1 corrections=1"
    assert status(whole.index(line) + 40) == "names=1 corrections=1 cut", "rows read are not names that arrived"
    tight = situation._build_prompt_fragment(brief, whole.index(line) + len(line) + 60).compact_text
    assert line in tight and tight.count("…") == 1 and tight.index("…") > tight.index(line)


@needs_pg
def test_two_names_she_merged_are_one_album(conn):
    from sqlalchemy import text

    label(conn, 1), label(conn, 2)
    # p2's pictures are of the same face: before the merge the two names tie.
    conn.execute(text("UPDATE vision_crop_observation SET adaface_embedding = (SELECT adaface_embedding FROM vision_crop_observation WHERE crop_id = 'album1-0') "
                      "WHERE crop_id LIKE 'album%'"))
    undo = conn.begin_nested()             # the person table is other tests' too
    conn.execute(text("CREATE TABLE IF NOT EXISTS person (person_id text PRIMARY KEY, display_name text, role text, status text, merged_into text)"))
    conn.execute(text("TRUNCATE person CASCADE"))
    version = lambda: vb.album_version(vb.load_album(conn, frozenset()), vb.kept_names(conn))  # noqa: E731
    before = version()
    assert set(vb.load_album(conn, frozenset()).faces) == {"p1", "p2"}
    conn.execute(text("INSERT INTO person (person_id, display_name, role, status, merged_into) VALUES ('a', 'p1', 'other', 'active', NULL), "
                      "('b', 'P2', 'other', 'active', 'a')"))
    assert set(vb.load_album(conn, frozenset()).faces) == {"p1"} and version() != before
    conn.execute(text("INSERT INTO person (person_id, display_name, role, status) VALUES ('c', 'p2', 'other', 'active')"))
    assert vb.kept_names(conn) == {}, "somebody else still has that name"
    undo.rollback()


@needs_pg
def test_a_name_she_called_wrong_is_not_told_again(conn):
    from sqlalchemy import text

    from orion.situational.face_names import NAMES_SQL

    label(conn, 1), label(conn, 2)
    story(conn, "s1", [crop(conn, look(1, 1))])
    vb.run_beliefs(conn, T0 + timedelta(minutes=2), TZ)
    conn.execute(text("UPDATE vision_visit_belief SET shadow = false"))
    told = lambda: [r.person_label for r in conn.execute(NAMES_SQL, {"since": T0 - timedelta(hours=1), "now": T0 + timedelta(minutes=30)})]  # noqa: E731
    assert told() == ["p1"]
    conn.execute(text("INSERT INTO vision_name_correction (correction_id, check_id, stream_id, said_label, was_told, seen_at, corrected_at) "
                      "SELECT 'n', 'k', stream_id, person_label, true, started_at, now() FROM vision_visit_belief"))
    assert told() == []
    conn.execute(text("UPDATE vision_name_correction SET withdrawn_at = now()"))
    assert told() == ["p1"]
    conn.execute(text("DELETE FROM vision_name_correction"))


@needs_pg
def test_a_no_for_one_of_two_merged_names_does_not_turn_her_pictures_against_her(conn):
    from sqlalchemy import text

    label(conn, 1)
    undo = conn.begin_nested()             # the person table is other tests' too
    conn.execute(text("CREATE TABLE IF NOT EXISTS person (person_id text PRIMARY KEY, display_name text, role text, status text, merged_into text)"))
    conn.execute(text("TRUNCATE person CASCADE"))
    conn.execute(text("INSERT INTO vision_person_exemplar (exemplar_id, person_label, crop_id, polarity, source, added_at) "
                      "SELECT 'no-' || crop_id, 'p1x', crop_id, -1, 'visit_wrong', now() FROM vision_person_exemplar"))
    before = vb.load_album(conn, frozenset())
    assert set(before.faces) == {"p1"} and set(before.refused) == {"p1x"}
    conn.execute(text("INSERT INTO person (person_id, display_name, role, status, merged_into) VALUES ('a', 'p1', 'other', 'active', NULL), "
                      "('b', 'p1x', 'other', 'active', 'a')"))
    after = vb.load_album(conn, frozenset())
    assert len(after.faces["p1"]) == len(before.faces["p1"]) and after.refused == {}
    conn.execute(text("UPDATE vision_person_exemplar SET person_label = 'p1' WHERE polarity = -1"))
    assert set(vb.load_album(conn, frozenset()).refused) == {"p1"}, "yes and no under one name is still a no"
    undo.rollback()


@needs_pg
def test_the_writer_counts_two_merged_names_as_one_person(conn):
    from sqlalchemy import text

    for n in range(60):
        conn.execute(text("INSERT INTO vision_belief_check (check_id, sitting_id, source, stream_id, clue, said_label, was_told, model_version, seen_at, "
                          "picked_at, verdict, answered_at) VALUES (:i, 'sit', 'belief', 'walkway', 'face', :p, false, :m, now(), now(), 'right', now())"),
                     {"i": f"k{n}", "p": f"q{n % 8}", "m": vb.MODEL_VERSION})
    label(conn, 1), label(conn, 2)
    undo = conn.begin_nested()             # the person table is other tests' too
    conn.execute(text("CREATE TABLE IF NOT EXISTS person (person_id text PRIMARY KEY, display_name text, role text, status text, merged_into text)"))
    conn.execute(text("TRUNCATE person CASCADE"))
    story(conn, "s1", [crop(conn, look(1, 1))])
    assert vb.run_beliefs(conn, T0 + timedelta(minutes=2), TZ)["beliefs_may_speak"] == ["face/walkway"]
    conn.execute(text("INSERT INTO person (person_id, display_name, role, status, merged_into) VALUES ('a', 'q0', 'other', 'active', NULL), "
                      "('b', 'Q1', 'other', 'active', 'a')"))
    assert vb.run_beliefs(conn, T0 + timedelta(minutes=3), TZ)["beliefs_may_speak"] == []
    undo.rollback()


@needs_pg
def test_no_name_starts_in_the_middle_of_a_sitting(conn):
    from sqlalchemy import text

    from orion.vision.belief_gate import CHECKS_SQL, gate

    for n in range(61):
        conn.execute(text("INSERT INTO vision_belief_check (check_id, sitting_id, source, stream_id, clue, said_label, was_told, model_version, seen_at, "
                          "picked_at, verdict, answered_at) VALUES (:i, 'sit', 'belief', 'walkway', 'face', :p, false, 'm', now(), now(), :v, now())"),
                     {"i": f"k{n}", "p": f"p{n % 8}", "v": "right" if n < 60 else None})
    passed = lambda: [k for k, g in gate([dict(r._mapping) for r in conn.execute(text(CHECKS_SQL), {"model": "m"})]).items() if g.passed]  # noqa: E731
    assert passed() == []
    conn.execute(text("UPDATE vision_belief_check SET verdict = 'unsure' WHERE verdict IS NULL"))
    assert passed() == [("face", "walkway")]


def _check(conn, belief: str, verdict: str, true=None) -> None:
    """What the Hub's sitting writes for one card (services/orion-hub/scripts/sitting_routes.py)."""
    from sqlalchemy import text

    conn.execute(text("DELETE FROM vision_name_correction"))
    conn.execute(text("DELETE FROM vision_belief_check"))
    conn.execute(text("INSERT INTO vision_belief_check (check_id, sitting_id, source, belief_id, stream_id, clue, said_label, was_told, crop_ids, "
                      "model_version, seen_at, picked_at, verdict, true_label, answered_at) SELECT 'k', 'sit', 'belief', belief_id, stream_id, top_clue, "
                      "person_label, false, crop_ids, model_version, now(), now(), :v, :t, now() FROM vision_visit_belief WHERE belief_id = :b"),
                 {"b": belief, "v": verdict, "t": true})
    if verdict == "wrong":
        conn.execute(text("INSERT INTO vision_name_correction (correction_id, check_id, stream_id, said_label, true_label, was_told, seen_at, corrected_at) "
                          "SELECT 'n', check_id, stream_id, said_label, :t, false, now(), now() FROM vision_belief_check"),
                     {"t": None if true == "typed" else true})


@needs_pg
def test_her_answers_teach_the_album_and_taking_one_back_takes_the_pictures_back(conn):
    from sqlalchemy import text

    from app import vision_person_model as pm

    label(conn, 1), label(conn, 2)
    conn.execute(text("UPDATE vision_person_exemplar SET source = 'confirm_yes'"))        # not rebuilt from other tables
    mine = [crop(conn, look(1, k)) for k in range(2)]
    story(conn, "s1", mine)
    vb.run_beliefs(conn, T0 + timedelta(minutes=5), TZ)

    def taught():
        pm.reconcile_exemplars(conn, pm.desired_exemplars(conn, TZ)[0], T0)
        al = vb.load_album(conn, frozenset())
        return ({p for p, f in al.faces.items() if mine[0] in {x.crop_id for x in f}}, {p for p, f in al.refused.items() if mine[0] in {x.crop_id for x in f}})

    assert taught() == (set(), set())
    _check(conn, "s1#0", "right")
    assert taught() == ({"p1"}, set())
    _check(conn, "s1#0", "wrong", "p2")
    assert taught() == ({"p2"}, {"p1"})
    _check(conn, "s1#0", "wrong", "typed")
    assert taught() == (set(), {"p1"}), "a name she typed is not an album name"
    _check(conn, "s1#0", "unsure")
    assert taught() == (set(), set())


@needs_pg
def test_a_new_album_names_a_silent_past_visit_but_not_a_told_one(conn):
    from sqlalchemy import text

    label(conn, 1), label(conn, 2)
    story(conn, "s1", [crop(conn, look(3, 1))])
    story(conn, "s2", [crop(conn, look(3, 2))])
    late = T0 + timedelta(hours=2)
    vb.run_beliefs(conn, late, TZ)
    assert {b.answer_kind for b in rows(conn).values()} == {"new"}
    conn.execute(text("UPDATE vision_visit_belief SET shadow = false WHERE belief_id = 's2#0'"))
    assert vb.run_beliefs(conn, late, TZ) == {"beliefs_visits": 0}
    label(conn, 3)
    vb.run_beliefs(conn, late, TZ)
    got = rows(conn)
    assert (got["s1#0"].answer_kind, got["s1#0"].person_label, got["s1#0"].shadow) == ("known", "p3", True)
    assert got["s2#0"].answer_kind == "new"
    assert vb.run_beliefs(conn, late, TZ) == {"beliefs_visits": 0}


@needs_pg
def test_a_visit_decided_long_after_it_ended_was_never_told(conn, monkeypatch):
    from orion.situational.face_names import NAMES_FOR
    from orion.vision.belief_gate import Gate

    assert vb.TOLD_WITHIN == NAMES_FOR
    monkeypatch.setattr(vb, "gate", lambda checks: {("face", "walkway"): Gate(20, 0, 8, True, "passed")})
    label(conn, 1), label(conn, 2)
    story(conn, "s1", [crop(conn, look(1, 1))])
    story(conn, "s2", [crop(conn, look(1, 2))], start=T0 + timedelta(hours=3))
    vb.run_beliefs(conn, T0 + timedelta(hours=3, minutes=2), TZ)
    assert {k: b.shadow for k, b in rows(conn).items()} == {"s1#0": True, "s2#0": False}


@needs_pg
def test_the_weekly_count_reads_the_plain_look_and_knows_the_others_were_looked_at(conn):
    import importlib.util

    from sqlalchemy import text

    spec = importlib.util.spec_from_file_location("face_export", SERVICE / "evals/face_model_trial/export.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    for k, model in enumerate((MODEL, MODEL.replace("fullframe-v1", "fullframe-headx3-v1"), MODEL.replace("fullframe-v1", "savedcopy-v1"))):
        crop(conn, look(1, k))
        conn.execute(text("UPDATE vision_crop_observation SET adaface_model_id = :m, face_embedding = ARRAY[1,0] WHERE crop_id = :c"),
                     {"m": model, "c": f"c1-{k}"})
    model = conn.execute(ex.LIVE_MODEL).scalar()
    assert model == MODEL                                         # the enlarged one is newer
    args = {"model": model, "looks": ex.looks(model)}
    got = {r[0]: r[7] is not None for r in conn.execute(ex.LIVE_QUERY, args)}
    assert got == {"c1-0": True, "c1-1": False, "c1-2": False}
    (row,) = conn.execute(ex.COVERAGE, {**args, "tz": "America/Denver"}).fetchall()
    assert tuple(row)[2:] == (3, 3, 1, 3, 0, 0)


@needs_pg
def test_the_ladder_watch_sees_a_visit_nobody_wrote_down(conn):
    """orion/substrate_ladder_liveness.py asks for the ids and rows these writers make: a change here must turn that red, not blind."""
    from sqlalchemy import text

    from app.vision_office_sessions import build_spans
    from orion.substrate_ladder_liveness import BELIEFS_NEVER, BELIEFS_OWED_SQL, VISIT_WRITER_SQL

    def watch():
        return {name: tuple(conn.execute(text(sql)).one())[:2] for name, sql in VISIT_WRITER_SQL}

    conn.execute(text("TRUNCATE vision_presence_transition"))
    now = datetime.now(timezone.utc)
    assert watch() == {"rooms": (0, 0), "beliefs": (0, 0), "looks": (0, 0)}
    came = {"transition_id": "t1", "presence_id": "cam0", "from_state": "absent", "to_state": "present", "occurred_at": now - timedelta(hours=3)}
    put = text("INSERT INTO vision_presence_transition (transition_id, presence_id, from_state, to_state, occurred_at) "
               "VALUES (:transition_id, :presence_id, :from_state, :to_state, :occurred_at)")
    conn.execute(put, came)
    conn.execute(put, {**came, "transition_id": "t2", "occurred_at": now - timedelta(minutes=5)})   # too fresh to judge
    crop(conn, look(1, 1, crop="room", at=now - timedelta(hours=3)), stream="cam0")
    story(conn, "s1", [crop(conn, look(1, 2, crop="pass", at=now - timedelta(hours=2)))], start=now - timedelta(hours=2))
    story(conn, "s2", [], start=now - timedelta(hours=2))                                            # no face: nothing is owed
    assert watch() == {"rooms": (1, 1), "beliefs": (1, 1), "looks": (0, 0)}

    # The face model stops: no later visit has a face vector, so "beliefs" would stay quiet.
    conn.execute(text("UPDATE vision_crop_observation SET embedding = ARRAY[1,0]"))
    assert watch()["looks"] == (2, 0)
    conn.execute(text("UPDATE vision_crop_observation SET adaface_model_id = 'failed:x' WHERE crop_id = 'room'"))
    assert watch()["looks"] == (2, 0), "it works again since"
    # One in five fails and the newest one is fine: red, where a single miss is not.
    for k in range(25):
        crop(conn, look(1, 1, crop=f"some{k}", at=now - timedelta(hours=4, minutes=k)))
    conn.execute(text("UPDATE vision_crop_observation SET embedding = ARRAY[1,0]"))
    conn.execute(text("UPDATE vision_crop_observation SET adaface_model_id = 'failed:x' WHERE crop_id IN ('some0', 'some5', 'some10')"))
    assert watch()["looks"] == (27, 0), "four of 27, 'room' with them: too few to say"
    conn.execute(text("UPDATE vision_crop_observation SET adaface_model_id = 'failed:x' WHERE crop_id IN ('some15', 'some20')"))
    assert watch()["looks"] == (27, 6)
    conn.execute(text("DELETE FROM vision_crop_observation WHERE crop_id LIKE 'some%'"))
    conn.execute(text("UPDATE vision_crop_observation SET adaface_model_id = NULL WHERE crop_id = 'pass'"))
    assert watch()["looks"] == (2, 2)

    (span,) = build_spans([came], now=now)
    conn.execute(text("INSERT INTO vision_office_session (session_id, stream_id, status, started_at, last_seen_at) VALUES (:i, 'cam0', 'open', :t, :t)"),
                 {"i": span.session_id, "t": came["occurred_at"]})
    assert watch() == {"rooms": (1, 0), "beliefs": (2, 2), "looks": (2, 2)}
    # Nothing was ever written. A deploy for six hours, then a writer that does not work.
    owed = lambda: conn.execute(text(BELIEFS_OWED_SQL)).scalar()  # noqa: E731
    conn.execute(text("CREATE TEMP TABLE orion_ladder_watch_run (checked_at timestamptz, could_not_check text[]) ON COMMIT DROP"))
    said = text("INSERT INTO orion_ladder_watch_run VALUES (:t, ARRAY['postgres: x', :s])")
    assert not owed()
    conn.execute(said, {"t": now - timedelta(hours=1), "s": f"visit_writer:beliefs: 2 visits, and {BELIEFS_NEVER}: x"})
    conn.execute(said, {"t": now - timedelta(days=2), "s": 'visit_writer:beliefs: UndefinedTable: relation "vision_visit_belief" does not exist'})
    assert not owed(), "before the tables were made it was not owed either"
    conn.execute(text("UPDATE orion_ladder_watch_run SET checked_at = checked_at - interval '6 hours'"))
    assert owed()
    conn.execute(text("DELETE FROM orion_ladder_watch_run"))
    vb.run_beliefs(conn, now, TZ)
    assert owed(), "one row was written: from now on a visit without one is a loss"
    assert watch() == {"rooms": (1, 0), "beliefs": (2, 0), "looks": (2, 2)}, "one face is under the room's four: an 'unclear' row is still an answer"


@needs_pg
def test_orion_reads_the_beliefs_and_no_name_before_a_camera_passed(conn):
    from sqlalchemy import text
    from sqlalchemy.exc import ProgrammingError

    if not conn.execute(text("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'")).scalar():
        conn.execute(text("CREATE ROLE orion_readonly"))
    conn.execute(text("DROP VIEW IF EXISTS orion_scope.vision_visit_belief, orion_scope.vision_belief_check") if conn.execute(
        text("SELECT to_regnamespace('orion_scope') IS NOT NULL")).scalar() else text("SELECT 1"))
    sql = (SERVICE.parents[1] / "scripts/sql/2026-12-24_grant_orion_readonly_visit_belief.sql").read_text()
    for stmt in sql[sql.index("CREATE SCHEMA"):sql.index("COMMIT;")].split(";"):
        if stmt.strip():
            conn.execute(text(stmt.replace(":", "\\:")))
    label(conn, 1), label(conn, 2)
    story(conn, "s1", [crop(conn, look(1, 1))])
    story(conn, "s2", [crop(conn, look(2, 1))], start=T0 + timedelta(minutes=1))
    vb.run_beliefs(conn, T0 + timedelta(minutes=2), TZ)
    conn.execute(text("UPDATE vision_visit_belief SET shadow = false WHERE belief_id = 's2#0'"))
    conn.execute(text("INSERT INTO vision_belief_check (check_id, sitting_id, source, belief_id, stream_id, clue, said_label, was_told, seen_at, picked_at, verdict, true_label, model_version) "
                      "VALUES ('a', 's', 'belief', 'x', 'walkway', 'face', 'p1', false, now(), now(), NULL, NULL, :m), "
                      "('b', 's', 'belief', 'y', 'walkway', 'face', 'p1', false, now(), now(), 'unsure', NULL, :m), "
                      "('c', 's', 'belief', 's1#0', 'walkway', 'face', 'p1', false, now(), now(), 'wrong', 'typed', :m)"), {"m": vb.MODEL_VERSION})
    conn.execute(text("SET LOCAL ROLE orion_readonly"))
    got = {r.belief_id: r for r in conn.execute(text("SELECT * FROM orion_scope.vision_visit_belief"))}
    assert (got["s1#0"].answer_kind, got["s1#0"].person_label, got["s1#0"].was_told) == ("known", None, False)
    assert (got["s2#0"].person_label, got["s2#0"].was_told, got["s2#0"].called_wrong) == ("p2", True, False) and got["s1#0"].best > 0.5
    assert "p1" not in str(tuple(got["s1#0"])), "the nearest album is a name too"
    checks = {r.check_id: r for r in conn.execute(text("SELECT * FROM orion_scope.vision_belief_check"))}
    assert [checks[k].said_label for k in "abc"] == [None, None, "p1"] and "typed" not in str(list(checks.values()))
    assert [checks[k].seen_at is None for k in "abc"] == [True, False, False], "its time would tell which kind an open card is"
    assert set(checks["a"]._fields) == {"check_id", "sitting_id", "stream_id", "said_label", "verdict", "seen_at", "answered_at",
                                        "belief_id", "individual_id", "source", "clue", "model_version"}
    assert {(c.belief_id, c.individual_id, c.source, c.clue, c.model_version) for c in checks.values()} == {(None,) * 5}, "a sitting she is still in: they tell the kind of card"
    for closed in ("SELECT person_label FROM public.vision_visit_belief", "SELECT source FROM public.vision_belief_check"):
        with pytest.raises(ProgrammingError):
            with conn.begin_nested():
                conn.execute(text(closed))
    conn.execute(text("RESET ROLE"))
    conn.execute(text("UPDATE vision_belief_check SET verdict = 'unsure' WHERE verdict IS NULL"))
    conn.execute(text("SET LOCAL ROLE orion_readonly"))
    assert conn.execute(text("SELECT b.visit_id FROM orion_scope.vision_belief_check k JOIN orion_scope.vision_visit_belief b USING (belief_id) "
                             "WHERE k.check_id = 'c'")).scalar() == "s1", "from a correction (check_id) back to the visit"
    from orion.vision.belief_gate import CHECKS_SQL
    mine = CHECKS_SQL.replace("vision_belief_check", "orion_scope.vision_belief_check").replace("k.true_label, ", "")
    counted = [tuple(r) for r in conn.execute(text(mine), {"model": vb.MODEL_VERSION})]
    assert counted == [("face", "walkway", "p1", "wrong", vb.MODEL_VERSION)], "Orion counts the gate themselves"
    # The watch's own question, as Orion. What they may read of the pictures comes from the real grant file.
    from orion.substrate_ladder_liveness import VISIT_WRITER_SQL
    supply = (SERVICE.parents[1] / "scripts/sql/2026-12-23_grant_orion_readonly_face_supply.sql").read_text()
    conn.execute(text("RESET ROLE"))
    conn.execute(text(supply[supply.index("GRANT SELECT ("):supply.index(";", supply.index("GRANT SELECT ("))]))
    conn.execute(text("GRANT SELECT ON vision_motion_story, vision_office_session TO orion_readonly"))      # as they are live
    conn.execute(text("SET LOCAL ROLE orion_readonly"))
    conn.execute(text(dict(VISIT_WRITER_SQL)["beliefs"].replace("vision_visit_belief", "orion_scope.vision_visit_belief"))).one()
    conn.execute(text("RESET ROLE"))
    conn.execute(text("INSERT INTO vision_name_correction (correction_id, check_id, stream_id, said_label, was_told, seen_at, corrected_at) "
                      "SELECT 'n', 'k', stream_id, person_label, true, started_at, now() FROM vision_visit_belief WHERE belief_id = 's2#0'"))
    told = lambda: tuple(conn.execute(text("SELECT person_label, was_told, called_wrong FROM orion_scope.vision_visit_belief WHERE belief_id = 's2#0'")).one())  # noqa: E731
    assert told() == (None, True, True)
    conn.execute(text("UPDATE vision_name_correction SET withdrawn_at = now()"))
    assert told() == ("p2", True, False)
    conn.execute(text("DELETE FROM vision_name_correction"))
