"""Fast weights replay: the counts arm is the served one, no arm peeks, and learning really happens."""
import ast
import importlib.util
from pathlib import Path
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('fast_weight_replay', ROOT / 'services/orion-world-model/evals/fast_weight_replay.py')
fw = importlib.util.module_from_spec(spec); spec.loader.exec_module(fw)


def served_by_definition(history, ctx, place):
    """action_beta_backoff from its written definition: a place is one unit above the place level."""
    n = {}
    for _, p, _ in history: n[p] = n.get(p, 0) + 1
    def total(rows): return [sum((1 if p is None else 1 / n[p]) for _, p, y in rows if y == want) for want in (1, 0)]
    s, f = total(history); p = (1 + s) / (2 + s + f)
    s, f = total([h for h in history if h[0] == ctx]); p = (4 * p + s) / (4 + s + f)
    here = [y for _, q, y in history if q == place and place is not None]
    return (4 * p + sum(here)) / (4 + len(here))


def live_backoff_p():
    """orion-prediction's own backoff_p, read from its source (its module needs that service's packages)."""
    tree = ast.parse((ROOT / 'services/orion-prediction/app/action_bets.py').read_text())
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ('_sf', 'backoff_p'))
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'K')]
    assert len(keep) == 3
    env = {}
    exec(compile(ast.Module([ast.parse('from __future__ import annotations').body[0], *keep], []), 'action_bets', 'exec'), env)
    return env['backoff_p']


def test_counts_match_the_live_backoff():
    live, rng, c = live_backoff_p(), random.Random(2), fw.Counts()
    as_dict = lambda v: dict(successes=v[0], failures=v[1])
    for _ in range(400):
        ctx, place, y = rng.choice('ab'), rng.choice([None, 1, 2, 3]), rng.random() < .6
        here = [sum(v[i] for v in c.place.get(place, {}).values()) for i in (0, 1)]
        want = live(as_dict(c.skill), as_dict(c.sit[ctx]), as_dict(here), has_place=place is not None)
        assert abs(c.predict(ctx, place) - want) < 1e-9
        c.learn(ctx, place, y)


def test_shuffled_never_learns_from_the_move_it_just_made():
    a = arms(); r = rows()[0]; before = a.shuffled.w.copy()
    a.learn(r, a.slow.hidden([r['x']])[0])
    assert (a.shuffled.w == before).all() and (a.fast.w != before).any()


def test_counts_match_the_served_definition():
    rng = random.Random(1); c, history = fw.Counts(), []
    for _ in range(400):
        ctx, place, y = rng.choice('ab'), rng.choice([None, 1, 2, 3]), rng.random() < .6
        if history: assert abs(c.predict(ctx, place) - served_by_definition(history, ctx, place)) < 1e-9
        c.learn(ctx, place, y); history.append((ctx, place, int(y)))


def slow():
    rng = np.random.default_rng(0); s = fw.Slow.__new__(fw.Slow)
    s.last = rng.normal(size=(4, 9)) * .1
    s.hidden = lambda X: np.concatenate([np.asarray(X), np.ones((len(X), 1))], axis=1)
    return s


def rows(flip=None, n=200):
    rng = np.random.default_rng(3); out = []
    for i in range(n):
        x = rng.normal(size=8); moved = float(x[0] > 0)
        if i == flip: moved = 1 - moved
        out.append(dict(x=list(x), y=[moved, 0., 0., 0.], skill='traverse', ctx='c', place=None, true_place=1, room=(1, 'u', i // 50)))
    return out


def arms(): return fw.Arms(slow(), fw.Counts(), (0.3, 1.0), (1.0, 1.0))


def test_no_arm_sees_a_result_before_predicting_it():
    a, b = fw.play(arms(), rows(), 'r'), fw.play(arms(), rows(flip=120), 'r')
    assert all(p['p'] == q['p'] for p, q in zip(a[:121], b[:121]))
    assert any(a[121]['p'][k] != b[121]['p'][k] for k in ('fast', 'served', 'nudge'))


def test_the_fast_layer_learns_what_the_others_cannot():
    late = [s for s in fw.play(arms(), rows(), 'r') if s['room'][2] == 3]
    e = fw.errors(late, first=50)
    assert e['fast'] < .1 and e['fast'] < min(e[k] for k in ('frozen', 'nudge', 'served', 'shuffled')) - .05


def test_a_copy_does_not_share_what_it_learns():
    c = fw.Counts(); c.learn('a', 1, 1); d = c.copy(); d.learn('a', 1, 0)
    assert c.predict('a', 1) != d.predict('a', 1) and c.place == {1: {'a': [1.0, 0.0]}}


def test_few_rooms_is_not_a_verdict():
    assert fw.verdict(fw.play(arms(), rows(), 'r'))['verdict'] == 'NOT ENOUGH'
