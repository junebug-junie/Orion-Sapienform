"""The batched scorer (app/vision_person_model.py, Scorer) gives the numbers of the plain rule.

2026-12-23: the nightly person-recognition eval used 14 days of processor time a
night, because every held-out cluster rescored every person against everybody.
Scorer keeps what a held-out cluster cannot change. That is only safe if no score
moves, so every list a bar is fitted on is compared with the plain rule written
out below, one crop at a time.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SERVICE = Path(__file__).resolve().parents[1]
for p in (str(SERVICE.parents[1]), str(SERVICE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import vision_person_model as pm  # noqa: E402

DIM = 6
CFG = pm.PersonModelConfig()


def _by_cluster(crops):
    out = {}
    for c in crops:
        out.setdefault(c.cluster, []).append(c)
    return out


def _plain(v, pos, neg, top_k):
    """One crop against lists of album vectors. None = nothing to compare with."""
    if not pos:
        return None
    sims = sorted((float(v @ p) for p in pos), reverse=True)
    top = sims[:top_k]
    score = sum(top) / len(top)
    return score - max(0.0, max(float(v @ n) for n in neg) - sims[0]) if neg else score


def _plain_group(crops, ch, pos, neg, top_k):
    names = {c.cluster for c in crops}
    got = [_plain(c.vecs[ch], [p.vecs[ch] for p in pos if ch in p.vecs and p.cluster not in names],
                  [n.vecs[ch] for n in neg if ch in n.vecs and n.cluster not in names], top_k)
           for c in crops if ch in c.vecs]
    return None if not got or got[0] is None else float(np.median(got))


def _plain_fit(person, ch, album, cfg, street):
    """(genuine crops, genuine clusters, impostor clusters), straight from the rule."""
    pos, neg = album[person].get(1, []), album[person].get(-1, [])
    has = [c for c in pos if ch in c.vecs]
    crops = [_plain(c.vecs[ch], [p.vecs[ch] for p in has if p.cluster != c.cluster and p.day != c.day],
                    [n.vecs[ch] for n in neg if ch in n.vecs and n.cluster != c.cluster], cfg.top_k) for c in has]
    own, clusters = _by_cluster(pos), []
    for cs in own.values():
        days = {c.day for c in cs}
        clusters.append(_plain_group(cs, ch, [p for p in pos if p.day not in days], neg, cfg.top_k))
    ruled = _by_cluster(neg)
    groups = list(_by_cluster(c for p, pols in album.items() if p != person for c in pols.get(1, [])).values())
    groups += list(ruled.values()) + [cs for cid, cs in street.items() if cid not in own and cid not in ruled]
    impostors = [_plain_group(cs, ch, pos, neg, cfg.top_k) for cs in groups]
    return tuple(sorted(s for s in x if s is not None) for x in (crops, clusters, impostors))


def _world(seed):
    """A small house: crops without a face or a body, a cluster over two days, a crop in
    two people's albums, "not them" crops from named and from street clusters."""
    rng = np.random.default_rng(seed)

    def crop(cid, cluster, day, axis):
        v = rng.normal(0, 0.6, DIM)
        v[axis] += 1.0
        vecs = {ch: pm.unit(v + rng.normal(0, 0.2, DIM)) for ch, share in
                (("body", 0.95), ("osnet", 0.8), ("face", 0.4)) if rng.random() < share}
        return pm.Crop(cid, cluster, f"2026-10-{day:02d}", vecs, "walkway")

    street = {f"s{k}": [crop(f"s{k}-{j}", f"s{k}", 1 + k % 9, k % DIM) for j in range(1 + k % 4)] for k in range(40)}
    album = {}
    for n in range(5):
        pos = []
        for k in range(1 + 2 * n):
            for j in range(int(rng.integers(1, 7))):
                pos.append(crop(f"p{n}-{k}-{j}", f"p{n}-c{k}", 1 + (k + (j == 5)) % 9, n))
        album[f"P{n}"] = {1: pos}
    everyone = [c for pols in album.values() for c in pols[1]]
    for n in range(1, 5):
        mine = {c.cluster for c in album[f"P{n}"][1]}
        pick = [everyone[i] for i in rng.choice(len(everyone), 6, replace=False)]
        album[f"P{n}"][-1] = [c for c in pick if c.cluster not in mine] + street[f"s{n}"][:1]
    album["P4"][1].append(album["P3"][1][0])
    album["P4"][1] += album["P4"][1][:2]            # listed twice: counts twice, as in the plain rule
    return album, {k: v for k, v in street.items() if int(k[1:]) < 25}, street


def _without(album, truth, cid):
    days = {c.day for c in album[truth][1] if c.cluster == cid}
    held = {p: {pol: [c for c in cs if c.cluster != cid and not (p == truth and c.day in days)]
                for pol, cs in pols.items()} for p, pols in album.items()}
    return {p: pols for p, pols in held.items() if pols.get(1)}


@pytest.mark.parametrize("seed, neighbours", [(1, 0), (2, 1), (1, 4), (2, 500)])
def test_every_score_equals_the_plain_rule_for_the_full_and_every_held_out_album(seed, neighbours) -> None:
    album, street, face_street = _world(seed)
    cfg = pm.PersonModelConfig()
    scorer = pm.Scorer(album, cfg, street, face_street, neighbours=neighbours)
    held_out = [(p, cid) for p in album for cid in _by_cluster(album[p][1])][::3]
    albums = [album] + [_without(album, p, cid) for p, cid in held_out] + [album]
    compared = 0
    for now in albums:
        for person in now:
            for ch in pm.CHANNELS:
                pool = face_street if ch == "face" else street
                want = _plain_fit(person, ch, now, cfg, pool)
                fit = pm.fit_bar(person, ch, now, cfg, pool, scorer=scorer)
                for a, b in zip(want, (fit.genuine_crops, fit.genuine_clusters, fit.impostor_clusters)):
                    assert len(a) == len(b)
                    np.testing.assert_allclose(sorted(b), a, rtol=0, atol=1e-9)
                    compared += len(a)
    assert compared > 5_000


def test_a_held_out_guess_is_the_same_with_and_without_the_shared_scorer() -> None:
    album, street, face_street = _world(5)
    cfg = pm.PersonModelConfig(alpha=0.6)          # loose, so accept bars arm
    scorer = pm.Scorer(album, cfg, street, face_street, neighbours=4)
    armed = 0
    for person in album:
        for cid, crops in _by_cluster(album[person][1]).items():
            held = _without(album, person, cid)
            shared = pm.fit_all(held, cfg, street, face_street, scorer=scorer)
            alone = pm.fit_all(held, cfg, street, face_street)
            assert shared.keys() == alone.keys()
            for key, bar in shared.items():
                assert vars(bar) == pytest.approx(vars(alone[key]), rel=0, abs=1e-9)
            armed += sum(b.accept_at is not None for b in shared.values())
            one, two = (pm.attribute({cid: crops}, held, bars, {}, cfg, scorer=s)
                        for bars, s in ((shared, scorer), (alone, None)))
            assert len(one) == len(two)
            for a, b in zip(one, two):
                assert a == pytest.approx(b, rel=0, abs=1e-9)
    assert armed > 0


def test_the_street_group_that_sets_the_bar_is_never_above_it() -> None:
    """accept_at IS one group's score. The fit computes it in a batch, a guess made with
    another scorer computes it alone: without the rounding the last bits differ, and
    that group can come out as "probably X"."""
    rng = np.random.default_rng(0)
    album = {"A": {1: [pm.Crop(f"a{k}", f"a{k}", f"2026-10-{k + 2:02d}", {"body": pm.unit(rng.normal(size=700))})
                       for k in range(9)]}}
    street = {f"s{k}": [pm.Crop(str(k), f"s{k}", "2026-10-01", {"body": pm.unit(rng.normal(size=700))})]
              for k in range(300)}
    batched = sorted(pm.fit_bar("A", "body", album, CFG, street).impostor_clusters)
    alone = sorted(pm.score_cluster(cs, "A", "body", album, CFG) for cs in street.values())
    np.testing.assert_allclose(batched, alone, rtol=0, atol=1e-9)
    same = sum(a == b for a, b in zip(batched, alone))
    assert same >= 299, f"only {same} of 300 scores are equal to the last bit"


def test_a_crop_without_the_channel_still_moves_its_clusters_days() -> None:
    """A cluster is held out with every day it was seen on, also a day only a body crop shows."""
    rng = np.random.default_rng(4)
    v = lambda: pm.unit(rng.normal(0.5, 1, DIM))  # noqa: E731
    body_only = pm.Crop("a2", "A", "2026-10-02", {"body": v()})
    crops = [pm.Crop("a1", "A", "2026-10-01", {"face": v()}), body_only,
             pm.Crop("b1", "B", "2026-10-02", {"face": v()}), pm.Crop("c1", "C", "2026-10-03", {"face": v()})]
    full, cut = {"X": {1: crops}}, {"X": {1: [c for c in crops if c is not body_only]}}
    scorer = pm.Scorer(full, CFG)
    before = pm.fit_bar("X", "face", full, CFG, scorer=scorer).genuine_clusters
    after = pm.fit_bar("X", "face", cut, CFG, scorer=scorer).genuine_clusters
    assert after == pm.fit_bar("X", "face", cut, CFG).genuine_clusters
    assert after != before


def test_holding_out_a_cluster_rescores_only_who_it_touches(monkeypatch) -> None:
    album, street, face_street = _world(3)
    for pols in album.values():
        pols.pop(-1, None)
    album["P4"][1] = [c for c in album["P4"][1] if c.crop_id.startswith("p4-")]     # nobody shares a crop
    scorer = pm.Scorer(album, CFG, street, face_street, neighbours=8)
    pm.fit_all(album, CFG, street, face_street, scorer=scorer)
    asked = []
    real = pm.Scorer._best
    monkeypatch.setattr(pm.Scorer, "_best", lambda self, st, person, *a: (asked.append(person), real(self, st, person, *a))[1])
    pm.fit_all(_without(album, "P2", "p2-c0"), CFG, street, face_street, scorer=scorer)
    assert set(asked) == {"P2"}


def _eval():
    sys.path.insert(0, str(SERVICE / "evals"))
    import run_person_recognition_eval as ev
    return ev


def test_the_eval_checks_every_held_out_group_against_the_plain_rule() -> None:
    album, street, face_street = _world(1)
    m = _eval().evaluate(album, CFG, street, face_street)["scorer"]
    assert m["self_check"]["ok"] and m["self_check"]["scores_compared"] > 40
    assert m["self_check"]["max_difference"] < 1e-9
    assert m["looked_up"] > 0 and m["clusters_alone"] == 0


def test_a_wrong_look_up_fails_the_eval_gate(monkeypatch) -> None:
    """The remembered neighbours are wrong by a hair: the guesses may not move, the gate must."""
    album, street, face_street = _world(1)
    real = pm.Scorer._nearest
    monkeypatch.setattr(pm.Scorer, "_nearest", lambda self, *a: (real(self, *a)[0], real(self, *a)[1] - 1e-6))
    m = _eval().evaluate(album, CFG, street, face_street)
    assert m["scorer"]["self_check"]["groups_off"] and not m["gate_passed"]


def _shifted_impostors(monkeypatch, by):
    """Only what the bars are made of is off, and only where the look-up is used:
    the held-out groups' own scores stay right."""
    real = pm.Scorer.impostors
    monkeypatch.setattr(pm.Scorer, "impostors", lambda self, *a: [
        s + (by if self.neighbours else 0.0) for s in real(self, *a)])


def test_the_eval_checks_what_the_bars_are_made_of(monkeypatch) -> None:
    album, street, face_street = _world(1)
    ev = _eval()
    bars = ev.evaluate(album, CFG, street, face_street)["scorer"]["self_check"]["bars"]
    plain, held = bars["full_album_plain_rule"], bars["held_out_full_products"]
    every_bar = sum(any(ch in c.vecs for c in pols[1]) for pols in album.values() for ch in pm.CHANNELS)
    assert bars["bars_off"] == [] and plain["bars"] == every_bar and held["bars"] > 10
    assert plain["scores_compared"] > 400 and held["scores_compared"] > 400
    assert max(plain["max_score_difference"], held["max_score_difference"]) < 1e-9

    _shifted_impostors(monkeypatch, 1e-6)
    m = ev.evaluate(album, CFG, street, face_street)
    check = m["scorer"]["self_check"]
    assert not check["groups_off"], "the check of the held-out groups alone does not see it"
    assert len(check["bars"]["bars_off"]) == plain["bars"] + held["bars"]
    assert not check["ok"] and not m["gate_passed"]


def test_a_rounding_step_in_a_bound_is_reported_and_does_not_fail_the_gate(monkeypatch) -> None:
    album, street, face_street = _world(1)
    cfg = pm.PersonModelConfig(alpha=0.6)          # loose, so an accept bound exists
    _shifted_impostors(monkeypatch, 1e-12)
    m = _eval().evaluate(album, cfg, street, face_street)["scorer"]["self_check"]
    assert m["ok"] and 5e-13 < m["bars"]["held_out_full_products"]["max_bound_difference"] < 5e-12


def test_a_missing_score_is_off_and_the_row_can_still_be_stored(monkeypatch) -> None:
    """jsonb refuses Infinity: the row that says what broke must not be the one that is lost."""
    album, street, face_street = _world(1)
    real = pm.Scorer.impostors
    monkeypatch.setattr(pm.Scorer, "impostors", lambda self, *a: real(self, *a)[1 if self.neighbours else 0:])
    m = _eval().evaluate(album, CFG, street, face_street)
    assert m["scorer"]["self_check"]["bars"]["bars_off"] and not m["gate_passed"]
    json.dumps(m, allow_nan=False)


def test_the_scorer_says_when_it_scores_a_cluster_alone() -> None:
    album, street, face_street = _world(1)
    scorer = pm.Scorer(album, CFG, street, face_street)
    pm.attribute(street, album, pm.fit_all(album, CFG, street, face_street, scorer=scorer), {}, CFG, scorer=scorer)
    assert scorer.counts["clusters_alone"] == 0 and scorer.counts["in_full"] > 0 and scorer.counts["looked_up"] == 0
    _, other_street, _ = _world(2)
    strange = next(cs for cs in other_street.values() if any("body" in c.vecs for c in cs))
    assert scorer.cluster_score(strange, "P1", "body", album) == pm.score_cluster(strange, "P1", "body", album, CFG)
    assert scorer.counts["clusters_alone"] == 1


def test_a_person_with_no_or_one_visit_gets_no_accept_bar_and_no_error() -> None:
    """Too little to learn from: empty score lists and an unarmed bar, never a crash."""
    album, street, face_street = _world(1)
    one = album["P1"][1][0].cluster
    album = {**album, "none": {1: []}, "only-not": {-1: album["P2"][1][:2]},
             "one-visit": {1: [c for c in album["P1"][1] if c.cluster == one]}}
    for neighbours in (0, 8):
        scorer = pm.Scorer(album, CFG, street, face_street, neighbours=neighbours)
        for person in ("none", "only-not", "one-visit"):
            for ch in pm.CHANNELS:
                fit = pm.fit_bar(person, ch, album, CFG, face_street if ch == "face" else street, scorer=scorer)
                assert fit.genuine_crops == [] and fit.genuine_clusters == []
                assert fit.bar.accept_at is None and fit.bar.reject_below is None
                assert bool(fit.impostor_clusters) == any(ch in c.vecs for c in album[person].get(1, []))


def test_the_street_counts_on_every_channel_with_and_without_a_shared_scorer() -> None:
    album, street, _ = _world(1)
    for ch in pm.CHANNELS:
        named = pm.fit_bar("P4", ch, album, CFG, None).impostor_clusters
        alone = pm.fit_bar("P4", ch, album, CFG, street).impostor_clusters
        shared = pm.fit_bar("P4", ch, album, CFG, street, scorer=pm.Scorer(album, CFG, street)).impostor_clusters
        assert len(alone) == len(shared) > len(named) > 0


def test_a_finished_pass_leaves_no_scorer_behind() -> None:
    import gc
    import weakref

    album, street, face_street = _world(1)
    scorer = pm.Scorer(album, CFG, street, face_street)
    pm.fit_all(album, CFG, street, face_street, scorer=scorer)
    gone = weakref.ref(scorer)
    gc.disable()                                    # freed at once, not whenever a collection runs
    try:
        del scorer
        assert gone() is None
    finally:
        gc.enable()


def test_a_scorer_refuses_crops_and_streets_it_was_not_built_with() -> None:
    album, street, face_street = _world(1)
    scorer = pm.Scorer(album, CFG, street, face_street)
    other, other_street, _ = _world(2)
    with pytest.raises(ValueError):
        pm.fit_bar("P1", "body", other, CFG, street, scorer=scorer)
    with pytest.raises(ValueError):
        pm.fit_bar("P1", "body", album, CFG, other_street, scorer=scorer)


def test_the_image_runs_one_thread_per_matrix_product() -> None:
    lines = [ln.strip() for ln in (SERVICE / "Dockerfile").read_text().splitlines()]
    cmd = next(i for i, ln in enumerate(lines) if ln.startswith("CMD"))
    assert lines.index("ENV OPENBLAS_NUM_THREADS=1") < cmd


def test_the_row_says_how_many_cores_the_run_used() -> None:
    code = (f"import sys, time; sys.path.insert(0, {str(SERVICE / 'evals')!r})\n"
            "import run_person_recognition_eval as ev, numpy as np\n"
            "w, c = time.monotonic(), time.process_time()\n"
            "x = np.ones((1500, 1500))\n"
            "for _ in range(3): x @ x\n"
            "import json; print(json.dumps(ev.run_cost(w, c)))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "OPENBLAS_NUM_THREADS": "64"})
    cost = json.loads(out.stdout)
    assert cost["openblas_num_threads"] == "1" and cost["process_threads"] == 1 and cost["cores_used"] <= 1.1


@pytest.mark.parametrize("already_set", [None, "64"])
def test_the_eval_caps_threads_before_numpy_loads(already_set) -> None:
    """OpenBLAS reads the variable once, when numpy is imported. The nightly run gets the
    host's environment, not the image's: a value exported there must not win."""
    code = ("import sys, os\n"
            "class Watch:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name == 'numpy': print('threads', os.environ.get('OPENBLAS_NUM_THREADS'))\n"
            "sys.meta_path.insert(0, Watch())\n"
            f"sys.path.insert(0, {str(SERVICE / 'evals')!r})\n"
            "import run_person_recognition_eval\n")
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    if already_set:
        env.update({k: already_set for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.stdout.split() == ["threads", "1"], out.stdout + out.stderr
