"""The open-set face eval (evals/face_model_trial/open_set.py), on made-up vectors with a known answer."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parents[1] / "evals" / "face_model_trial"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"face_model_trial_{name}", _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load("open_set")


def _visits(facenet, person, cluster, day):
    x = np.array(facenet, float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return ev.Visits(np.array(person), np.array(cluster), np.array(day), {c: x for c in ev.CLUES})


def test_known_visit_matches_own_album_and_stranger_score_hides_it() -> None:
    v = _visits([[1, 0], [1, 0.1], [0, 1]], [0, 0, 1], ["a", "b", "c"], ["d1", "d2", "d3"])
    known, strangers = ev.scores(v, "facenet")
    assert [(k.person, k.right) for k in known] == [(0, True), (0, True)]   # person 1 has no other visit
    assert known[0].score > 0.99
    assert max(s.score for s in strangers) < 0.2                            # own album never counted


def test_same_day_and_same_cluster_pairs_are_not_evidence() -> None:
    same_day = _visits([[1, 0], [1, 0], [0, 1]], [0, 0, 1], ["a", "b", "c"], ["d1", "d1", "d2"])
    same_cluster = _visits([[1, 0], [1, 0], [0, 1]], [0, 0, 1], ["a", "a", "c"], ["d1", "d2", "d3"])
    assert ev.scores(same_day, "facenet")[0] == []
    assert ev.scores(same_cluster, "facenet")[0] == []
    assert len(ev.scores(same_cluster, "facenet", grouped=True)[0]) == 2     # "all pairs" keeps the clusterer's joins
    assert ev.true_pairs(same_cluster) == {"all": 1, "already_grouped": 1}


def test_bar_keeps_strangers_named_at_or_below_the_rate() -> None:
    s = [i / 100 for i in range(100)]
    for rate in (0.0, 0.01, 0.05, 0.1):
        assert sum(x > ev.bar_at(s, rate) for x in s) <= rate * len(s)
    assert ev.bar_at([], 0.05) == math.inf                                  # no strangers seen: name nobody


def test_crossfit_shows_a_lookalike_the_in_sample_bar_hides() -> None:
    """Person 9 scores high as a stranger. One bar for everyone is set on person 9 too and hides it."""
    strangers = [ev.Stranger(0.1, p) for p in range(5)] + [ev.Stranger(0.9, 9)]
    known = [ev.Known(0.8, True, 0), ev.Known(0.95, False, 1)]
    assert ev.tally(known, strangers, 0.0, crossfit=False)["strangers_named"] == 0
    fair = ev.tally(known, strangers, 0.0, crossfit=True)
    assert fair["strangers_named"] == 1 and fair["people_named_as_stranger"] == 1
    assert (fair["right"], fair["wrong"]) == (0, 1)


def test_build_visits_keeps_only_visits_every_clue_can_be_scored_on() -> None:
    meta = [{"p": 0, "ind": "a", "day": "d1"}, {"p": 0, "ind": "a", "day": "d1"},
            {"p": 1, "ind": None, "day": "d1"}, {"p": 2, "ind": None, "day": "d1"}]
    nan = [np.nan, np.nan]
    face = np.array([[2.0, 0], nan, nan, [0, 3.0]])
    body = np.array([[1.0, 0], [0, 1.0], [1.0, 0], [1.0, 0]])
    v = ev.build_visits(meta, face, face, body)
    assert v.person.tolist() == [0, 2]
    assert np.allclose(np.linalg.norm(v.vecs["body"], axis=1), 1)
    assert np.allclose(v.vecs["body"][0], [math.sqrt(0.5)] * 2)              # body: both crops of the visit
    assert v.vecs["facenet"][0].tolist() == [1, 0]                          # face: only the crop with a face


def test_a_face_adaface_cannot_read_is_counted_not_hidden() -> None:
    meta = [{"p": 0, "ind": "a", "day": "d1", "fthumb": "x.jpg"}, {"p": 1, "ind": "b", "day": "d1", "fthumb": None}]
    x = np.array([[1.0, 0], [1.0, 0]])
    v = ev.build_visits(meta, x, np.full((2, 2), np.nan), x)
    assert len(v.person) == 0 and v.no_adaface == 1


def test_a_picture_juniper_refused_is_never_that_person() -> None:
    rows = [{"person": "Ann", "crop_id": "1", "polarity": 1}, {"person": "ann ", "crop_id": "1", "polarity": -1},
            {"person": "Ann", "crop_id": "2", "polarity": 1}, {"person": "Wreath", "crop_id": "3", "polarity": 1}]
    assert _load("export").album_people(rows, {"wreath"}) == ({"2": "Ann"}, 0)


def test_a_no_on_an_is_this_card_removes_the_picture(monkeypatch) -> None:
    """The rebuilt album leaves card answers out, so the export must add them itself."""
    export = _load("export")
    monkeypatch.setattr(export.pm, "desired_exemplars", lambda conn, tz: (
        [{"person": "Ann", "crop_id": c, "polarity": 1} for c in ("1", "2")], {}))

    class Conn:
        def execute(self, stmt, params):
            assert "vision_person_exemplar" in str(stmt) and "cluster_label" in params["s"]
            return self

        def fetchall(self):
            return [("ann", "1", -1), ("Bea", "3", 1)]

    assert export.album_people(export.labels(Conn(), None), set()) == ({"2": "Ann", "3": "Bea"}, 0)


def test_a_picture_under_two_names_is_dropped_and_counted() -> None:
    rows = [{"person": "Ann", "crop_id": "1", "polarity": 1}, {"person": "Bea", "crop_id": "1", "polarity": 1},
            {"person": "Ann", "crop_id": "2", "polarity": 1}, {"person": "ann ", "crop_id": "2", "polarity": 1}]
    assert _load("export").album_people(rows, set()) == ({"2": "Ann"}, 1)


def test_export_stops_when_the_picture_folder_is_empty(tmp_path, monkeypatch, capsys) -> None:
    export = _load("export")
    monkeypatch.setattr(export, "THUMBS", tmp_path)
    monkeypatch.setattr(export.sys, "argv", ["export.py", str(tmp_path / "bundle")])
    monkeypatch.delenv("DSN", raising=False)                                # must stop before the database
    assert export.main() == 2
    assert "no pictures under" in capsys.readouterr().out
    assert not (tmp_path / "bundle").exists()


def test_every_labelled_visit_is_counted_once_in_the_losses() -> None:
    meta = [{"p": i, "ind": str(i), "day": "d1", "cam": "door", "fthumb": t}
            for i, t in enumerate((None, None, "a.jpg", "b.jpg", "c.jpg"))]
    ok, nan = [1.0, 0.0], [np.nan, np.nan]
    row = ev.losses(meta, np.array([nan, ok, ok, ok, ok]), np.array([nan, nan, nan, ok, ok]),
                    np.array([ok, ok, ok, nan, ok]))["door"]
    assert row.pop("labelled") == sum(row.values()) == 5
    assert set(row.values()) == {1}


def test_weighting_by_length_changes_only_adaface(tmp_path) -> None:
    (tmp_path / "meta.json").write_text(json.dumps({"meta": [
        {"p": 0, "ind": "a", "day": "d1", "cam": "door", "fthumb": "x.jpg"}] * 2}))
    x = np.array([[1.0, 0], [0, 1.0]])
    np.savez(tmp_path / "vec.npz", face=x, body=x)
    np.savez(tmp_path / "ada.npz", emb=x, qual=np.array([3.0, 1.0]))
    plain, _ = ev.load_bundle(tmp_path)
    heavy, _ = ev.load_bundle(tmp_path, weighted=True)
    assert np.allclose(plain.vecs["adaface"][0], [math.sqrt(0.5)] * 2)
    assert np.allclose(heavy.vecs["adaface"][0], np.array([3, 1]) / math.sqrt(10))
    assert np.allclose(heavy.vecs["facenet"], plain.vecs["facenet"])


def test_a_bad_camera_shows_in_the_split_and_the_split_adds_up() -> None:
    """All the strangers named are at one camera. The pooled count alone would not say so."""
    known = [ev.Known(0.8, True, 0, "door", True), ev.Known(0.8, True, 1, "walk", False), ev.Known(0.8, False, 2, "walk", True)]
    strangers = ([ev.Stranger(0.1, p, "door") for p in range(8)] + [ev.Stranger(0.1, 7, "walk")]
                 + [ev.Stranger(0.9, 9, "walk"), ev.Stranger(0.7, 8, "walk")])
    t = ev.tally(known, strangers, 0.1, crossfit=True)
    door, walk = t["by_camera"]["door"], t["by_camera"]["walk"]
    assert door["strangers_named"] == 0 and walk["strangers_named"] == t["strangers_named"] == 2
    assert (door["right_matched_on_same_camera"], walk["right_matched_on_same_camera"]) == (1, 0)
    for key in ("known_visits", "right", "wrong", "stranger_visits", "strangers_named"):
        assert door[key] + walk[key] == t[key]


def test_the_camera_follows_the_visit_into_the_score() -> None:
    meta = [{"p": p, "ind": f"c{n}", "day": f"d{n}", "cam": cam} for n, (p, cam) in enumerate(
        ((0, "door"), (0, "door"), (0, "walk"), (1, "walk")))]
    x = np.array([[1.0, 0], [1.0, 0.01], [1.0, 0.5], [0, 1.0]])
    known, strangers = ev.scores(ev.build_visits(meta, x, x, x), "facenet")
    assert [(k.cam, k.same_cam) for k in known] == [("door", True), ("door", True), ("walk", False)]
    assert [s.cam for s in strangers] == ["door", "door", "walk", "walk"]


def test_better_clue_wins_end_to_end() -> None:
    rng = np.random.RandomState(0)
    centre = rng.normal(size=(8, 32))
    person = np.repeat(np.arange(8), 6)
    sharp = centre[person] + 0.3 * rng.normal(size=(48, 32))
    noise = rng.normal(size=(48, 32))
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)  # noqa: E731
    v = ev.Visits(person, np.array([f"c{i}" for i in range(48)]), np.array([f"d{i}" for i in range(48)]),
                  {"facenet": unit(noise), "adaface": unit(sharp), "body": unit(noise)})
    clues = ev.report(v, rounds=50)["clues"]
    assert clues["adaface"]["right_person_first"] == 48
    assert clues["adaface"]["crossfit"]["0.05"]["right"] > 40
    assert clues["facenet"]["crossfit"]["0.05"]["right"] < 10


# --- live rows: real strangers ----------------------------------------------------------------


def _row(crop, group, label=None):
    """The columns of export.LIVE_QUERY. Only crop_id, individual_id and label are read here."""
    return (crop, "door", None, group, None, None, None, None, None, None, label)


def test_live_strangers_are_only_groups_no_label_speaks_about() -> None:
    rows = [_row("a", "g-album", "Ann"), _row("b", "g-album", "Ann"), _row("c", "g-refused"), _row("d", "g-refused"),
            _row("e", "g-two-names"), _row("f", "g-stranger"), _row("g", None), _row("h", "g-label-only", "Bea")]
    # The refused picture of g-old-no has no face, so it is not among the rows. Its group still is not a stranger.
    rows.append(_row("i", "g-old-no"))
    kept = _load("export").live_rows(rows, {"a": "Ann"}, {"g-album", "g-refused", "g-two-names", "g-old-no"})
    # b lost its name but its group is Ann's. c was refused, d is the same visitor. g joined no group.
    assert [r[0] for r in kept] == ["a", "f"]


def _live(rows):
    """(person or -1, group, day, camera, vector[, px]) rows -> meta, vectors."""
    meta = [{"p": r[0], "ind": r[1], "day": r[2], "cam": r[3], "px": r[5] if len(r) > 5 else 50} for r in rows]
    x = np.array([r[4] for r in rows], float)
    return meta, x / np.linalg.norm(x, axis=1, keepdims=True)


ALBUM = [(0, "ann1", "d1", "door", (1, 0, 0)), (0, "ann2", "d2", "door", (1, 0.1, 0)),
         (1, "bea1", "d1", "door", (0, 1, 0)), (1, "bea2", "d2", "door", (0.1, 1, 0))]


def test_one_group_is_one_stranger_however_often_it_came_by() -> None:
    meta, x = _live(ALBUM + [(-1, "s", f"d{n}", "door", (0.3, 0, 1)) for n in range(5)] + [(-1, "t", "d1", "door", (0, 0, 1))])
    door = ev.live_report(meta, x)["door"]
    assert door["strangers"] == 2 and [u["group"] for u in door["top_unnamed"]] == ["s", "t"]
    assert door["top_unnamed"][0]["looks_like"] == 0


def test_a_mix_up_between_album_people_is_wrong_and_never_a_stranger() -> None:
    twin = [(1, "bea3", "d3", "door", (1, 0.05, 0))]                         # Bea, who looks like Ann today
    meta, x = _live(ALBUM + twin + [(-1, "s", "d1", "door", (0, 0, 1))])
    door = ev.live_report(meta, x)["door"]
    assert (door["wrong"], door["strangers"], door["strangers_named"]) == (3, 1, 0)   # one stranger: no bar without them
    assert door["lookalikes_named"] >= 3                                     # and it counts as a lookalike


def test_the_bar_is_each_cameras_own_and_a_camera_with_no_strangers_names_nobody() -> None:
    walk = [(p, g + "w", d, "walk", v) for p, g, d, _, v in ALBUM]
    office = [(p, g + "o", d, "office", v) for p, g, d, _, v in ALBUM]
    meta, x = _live(ALBUM + walk + office + [(-1, "s", "d1", "door", (0, 0, 1)), (-1, "t", "d1", "walk", (1, 0, 0.01))])
    out = ev.live_report(meta, x)
    assert out["door"]["bar"] < 0.1 and out["door"]["right"] == 4
    assert out["walk"]["bar"] > 0.99 and out["walk"]["strangers"] == 1
    assert out["office"]["bar"] is None and out["office"]["right"] == 0 and out["office"]["known_visits"] == 4


def test_each_stranger_is_judged_by_a_bar_set_without_them() -> None:
    rows = [(-1, f"s{n}", "d1", "door", (n / 100, 0, 1)) for n in range(19)] + [(-1, "double", "d1", "door", (1, 0.05, 0))]
    meta, x = _live(ALBUM + rows)
    door = ev.live_report(meta, x, 0.01)["door"]
    assert door["bar"] > 0.99 and door["strangers_named"] == 1               # the bar set on them would hide them


def test_face_size_band_and_no_album_at_all() -> None:
    small = [(-1, "tiny", "d1", "door", (0, 0, 1), 22)]
    meta, x = _live(ALBUM + small)
    assert ev.live_report(meta, x, px=(20, 40)).get("door", {}).get("known_visits") == 0
    assert ev.live_report(meta, x, px=(40, 999))["door"]["strangers"] == 0
    assert ev.live_report(meta, x, px=(500, 999)) == {}


def test_norm_gap_uses_only_faces_measured_both_ways() -> None:
    nan = np.nan
    gap = ev.norm_gap(np.array([20.0, 22.0, nan, 30.0]), np.array([18.0, 21.0, 19.0, nan]))
    assert gap["pairs"] == 2 and gap["live_minus_saved_median"] == 1.5
    assert ev.norm_gap(np.array([nan]), np.array([1.0])) is None


def test_live_refuses_a_trial_bundle(tmp_path, monkeypatch, capsys) -> None:
    (tmp_path / "meta.json").write_text(json.dumps({"meta": []}))
    monkeypatch.setattr("sys.argv", ["open_set.py", str(tmp_path), "--live"])
    assert ev.main() == 2 and "not a live bundle" in capsys.readouterr().out


def test_live_json_holds_counts_and_no_group_ids(tmp_path, monkeypatch, capsys) -> None:
    meta, x = _live(ALBUM + [(-1, "group-77", "d1", "door", (0, 0, 1))])
    (tmp_path / "meta.json").write_text(json.dumps({"meta": meta, "live": True}))
    face = x.copy()
    face[0] = np.nan                                                         # a face only AdaFace could read
    np.savez(tmp_path / "vec.npz", face=face, body=x)
    np.savez(tmp_path / "ada.npz", emb=x, qual=np.full(len(x), 20.0))
    np.savez(tmp_path / "ada_saved.npz", emb=x, qual=np.full(len(x), 18.0))
    out = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", ["open_set.py", str(tmp_path), "--live", "--json", str(out)])
    assert ev.main() == 0
    assert "group-77" in capsys.readouterr().out and "group-77" not in out.read_text() and "ann1" not in out.read_text()
    got = json.loads(out.read_text())
    assert got["norm_gap"]["live_minus_saved_median"] == 2.0 and got["clues"]["adaface"]["0.05"]["door"]["strangers"] == 1
    assert got["unread"] == {"door": {"crops": 5, "facenet": 1, "adaface": 0, "body": 0}}
    known = lambda part, clue: got[part][clue]["0.05"]["door"]["known_visits"]  # noqa: E731
    assert known("clues", "adaface") == 4 and known("clues", "facenet") == 2
    assert known("clues_same_crops", "adaface") == known("clues_same_crops", "facenet") == 2   # compared on the same visits
