"""Fast weights replay: does a transition model whose last layer keeps learning beat the live counts?

Spec: docs/superpowers/specs/2026-12-25-zelda-fast-weights-design.md (arms, pass marks, how to read it).
Offline only. It reads practice rows (services/orion-retro/evals/zelda_dojo.py) and an optional export of
settled action bets, and writes one report. It touches no service, bet or stored weight.

Every arm predicts a move before it is told the result. Only "move to another room" is scored.

  python services/orion-world-model/evals/fast_weight_replay.py --overworld <dojo dir> --dungeon <dir> \
      --published <transition.npz> --out <dir> [--live <bets.jsonl>]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import math
from pathlib import Path
import random
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'services/orion-world-model'))
from orion.embodiment.skills import SKILLS, context, health_band, threat_band  # noqa: E402
from orion.embodiment.transition import (  # noqa: E402
    HEADS, SKILL_OF, TransitionWeights, _gelu, zelda_features, zelda_targets)

K = 4.0                  # services/orion-prediction/app/action_bets.py K
NEAR_PX = 48             # services/orion-hub/scripts/retro_experience.py NEAR_PX
STEP = {'N': -16, 'S': 16, 'W': -1, 'E': 1}
MOVED = HEADS.index('place_changed')
FIRST = 10               # the scored tries per room and run
FOLDS = 4
VARIANCES = (0.003, 0.01, 0.03, 0.1, 0.3)
FADES = (1.0, 0.995, 0.98)
MAX_VARIANCE = 10.0      # fading may not grow the belief past this multiple of its start


# --- the counts, as orion-prediction serves them ----------------------------------------------------
class Counts:
    """``action_beta_backoff`` for one skill, kept incrementally. At the skill and situation levels a
    place counts as one unit (each of its n bets weighs 1/n); a bet without a place weighs 1."""

    def __init__(self):
        self.skill = [0.0, 0.0]
        self.sit = defaultdict(lambda: [0.0, 0.0])
        self.place = {}                                        # place -> {ctx: [s, f]}

    def copy(self):
        c = Counts()
        c.skill = list(self.skill)
        for k, v in self.sit.items(): c.sit[k] = list(v)
        c.place = {p: {k: list(v) for k, v in d.items()} for p, d in self.place.items()}
        return c

    def _spread(self, by_ctx, sign):
        n = sum(sum(v) for v in by_ctx.values())
        if not n: return
        for ctx, (s, f) in by_ctx.items():
            for i, v in enumerate((s, f)):
                self.sit[ctx][i] += sign * v / n
                self.skill[i] += sign * v / n

    def predict(self, ctx, place, prior=None):
        """The served chance. ``prior`` replaces the situation level's chance (the hybrid arm)."""
        s0, f0 = self.skill
        p = (1 + s0) / (2 + s0 + f0)
        s1, f1 = self.sit[ctx] if ctx in self.sit else (0.0, 0.0)
        p = (K * p + s1) / (K + s1 + f1)
        if prior is not None: p = prior
        s2 = f2 = 0.0
        for s, f in self.place.get(place, {}).values(): s2 += s; f2 += f
        return (K * p + s2) / (K + s2 + f2)

    def learn(self, ctx, place, y):
        i = 0 if y else 1
        if place is None:
            self.skill[i] += 1; self.sit[ctx][i] += 1
            return
        by = self.place.setdefault(place, {})
        self._spread(by, -1)
        by.setdefault(ctx, [0.0, 0.0])[i] += 1
        self._spread(by, 1)


# --- the fast part ------------------------------------------------------------------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class FastLayer:
    """Online Bayesian logistic regression for several outputs: a Gaussian belief centred on the slow
    weights with one variance, updated after each result, with optional fading of old evidence."""

    def __init__(self, slow, variance, fade=1.0):
        self.w = np.array(slow, dtype=float)                    # outputs x inputs
        n = self.w.shape[1]
        self.cap = MAX_VARIANCE * variance
        self.cov = np.stack([np.eye(n) * variance] * len(self.w))
        self.fade = fade

    def copy(self):
        c = FastLayer.__new__(FastLayer)
        c.w, c.cov, c.cap, c.fade = self.w.copy(), self.cov.copy(), self.cap, self.fade
        return c

    def predict(self, h):
        return sigmoid(self.w @ h)

    def learn(self, h, y):
        p = self.predict(h)
        if self.fade < 1 and np.trace(self.cov[0]) / len(h) < self.cap: self.cov = self.cov / self.fade
        ph = self.cov @ h                                      # outputs x inputs
        s = p * (1 - p)
        gain = ph / (1 + s * (ph @ h))[:, None]
        self.w += gain * (np.asarray(y) - p)[:, None]
        self.cov -= (s[:, None] * gain)[:, :, None] * ph[:, None, :]


class Slow:
    """The trained network, split where the fast part goes: inputs -> hidden (+1), and the last layer."""

    def __init__(self, weights: TransitionWeights):
        w = weights.w
        self.w = w
        self.last = np.concatenate([w['events.weight'], w['events.bias'][:, None]], axis=1)

    def hidden(self, X):
        h = _gelu(np.asarray(X, float) @ self.w['body.0.weight'].T + self.w['body.0.bias'])
        h = _gelu(h @ self.w['body.2.weight'].T + self.w['body.2.bias'])
        return np.concatenate([h, np.ones((len(h), 1))], axis=1)


# --- rows ---------------------------------------------------------------------------------------------
def parse(r, quest, visited=None):
    """One practice row -> what every arm may see (x, ctx, place) and what happened (y, moved)."""
    b, goal = r.get('before') or {}, r.get('goal') or {}
    if str(r.get('outcome', '')).startswith('dojo:'): return None
    y = zelda_targets(r)
    if y is None: return None
    skill, d = SKILL_OF.get(goal.get('kind'), 'hold'), goal.get('dir')
    overworld = b.get('level') == 0
    tile = b.get('tile') or [15, 11]
    hearts = b.get('hearts') or {}
    side = None
    if skill == 'traverse':
        sides = r.get('open_sides')
        if isinstance(sides, list) and d not in sides: side = 'closed'
        elif not isinstance(sides, list) or not overworld or visited is None: side = 'unknown'  # no atlas in dungeons
        else: side = 'open_visited' if (b.get('room') or 0) + STEP[d] in visited else 'open_unvisited'
    dists = [8 * (abs(e['tile'][0] - tile[0]) + abs(e['tile'][1] - tile[1])) for e in b.get('enemies') or [] if e.get('tile')]
    ctx = context(side=side, threat=threat_band(dists, NEAR_PX),
                  health=health_band(hearts.get('current'), hearts.get('containers')))
    room = (quest, str(b.get('level')), b.get('room'))
    return dict(x=zelda_features(b, goal, r.get('open_sides')), y=y[:len(HEADS)], duration=y[len(HEADS)], skill=skill,
                ctx=tuple(ctx.items()), room=room, true_place=(*room, d) if skill == 'traverse' else None,
                place=(*room, d) if skill == 'traverse' and overworld and b.get('mode') == 'play' else None,
                in_play=b.get('mode') == 'play', overworld=overworld)


def read_run(path, quest, keep=1.0):
    """A run's rows in order, exact repeats of (before, goal) dropped, visited rooms tracked."""
    rows, seen, visited, cut = [], set(), set(), int(keep * 2**32)
    with open(path) as f:
        for line in f:
            if keep < 1 and zlib.crc32(line.encode()) >= cut: continue
            try: r = json.loads(line)
            except json.JSONDecodeError: continue              # a run stopped mid-line
            b = r.get('before') or {}
            if b.get('level') == 0 and isinstance(b.get('room'), int): visited.add(b['room'])
            key = zlib.crc32(json.dumps([b, r.get('goal')], sort_keys=True).encode())
            if key in seen: continue
            row = parse(r, quest, visited)
            if row is None or not row['in_play']: continue
            seen.add(key); rows.append(row)
    return rows


def fold_of(room):
    return zlib.crc32(f'room:{room[2]}'.encode()) % FOLDS


# --- replay -------------------------------------------------------------------------------------------
class Arms:
    """Every arm's state for one run through new places."""

    def __init__(self, slow, counts, setting, nudge, seed=0):
        self.slow = slow
        self.served, self.placed, self.hybrid = counts.copy(), counts.copy(), counts.copy()
        self.fast = FastLayer(slow.last, *setting)
        self.shuffled = FastLayer(slow.last, *setting)
        self.nudge = FastLayer([[0.0]], *nudge)
        self.past = defaultdict(list)
        self.rng = random.Random(seed)

    def predict(self, r, h):
        z = float(self.slow.last[MOVED] @ h)
        fast = float(self.fast.predict(h)[MOVED])
        return dict(served=self.served.predict(r['ctx'], r['place']),
                    placed=self.placed.predict(r['ctx'], r['true_place']),
                    frozen=float(sigmoid(z)), nudge=float(sigmoid(z + self.nudge.w[0, 0])), fast=fast,
                    shuffled=float(self.shuffled.predict(h)[MOVED]),
                    hybrid=self.hybrid.predict(r['ctx'], r['true_place'], prior=fast))

    def learn(self, r, h):
        y = r['y']
        self.fast.learn(h, y)
        past = self.past[r['skill']]                           # a real result, from a random EARLIER move
        if past: self.shuffled.learn(h, self.rng.choice(past))
        past.append(y)
        if r['skill'] != 'traverse': return
        moved = y[MOVED]
        self.served.learn(r['ctx'], r['place'], moved)
        self.placed.learn(r['ctx'], r['true_place'], moved)
        self.hybrid.learn(r['ctx'], r['true_place'], moved)
        # one running correction, on the frozen network's own chance
        n = self.nudge
        p = float(sigmoid(self.slow.last[MOVED] @ h + n.w[0, 0])); s = p * (1 - p); v = n.cov[0, 0, 0]
        if n.fade < 1 and v < n.cap: v /= n.fade
        v = v / (1 + s * v); n.cov[0, 0, 0] = v; n.w[0, 0] += v * (moved - p)


def play(arms, rows, run, per_room=60):
    """Predict, score, learn, in order. At most ``per_room`` rows a room, so early rooms do not swamp it."""
    out, n_room, tries = [], defaultdict(int), defaultdict(int)
    rows = [r for r in rows if (n_room.__setitem__(r['room'], n_room[r['room']] + 1) or n_room[r['room']] <= per_room)]
    if not rows: return out
    H = arms.slow.hidden([r['x'] for r in rows])
    for r, h in zip(rows, H):
        if r['skill'] == 'traverse':
            p = arms.predict(r, h); tries[r['room']] += 1
            out.append(dict(run=run, room=r['room'], n=tries[r['room']], y=r['y'][MOVED], p=p))
        arms.learn(r, h)
    return out


# --- scores -------------------------------------------------------------------------------------------
def by_room(scored, a, b, first=FIRST):
    """Room -> mean over runs of (error of a - error of b), over each run's first tries there."""
    runs = defaultdict(list)
    for s in scored:
        if s['n'] <= first: runs[(s['room'], s['run'])].append((s['p'][a] - s['y']) ** 2 - (s['p'][b] - s['y']) ** 2)
    rooms = defaultdict(list)
    for (room, _), d in runs.items(): rooms[room].append(float(np.mean(d)))
    return {room: float(np.mean(v)) for room, v in rooms.items()}


def gain(scored, against, arm='fast', first=FIRST, n=5000):
    d = np.array(list(by_room(scored, against, arm, first).values()))
    if not len(d): return None
    rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    lo, hi = np.quantile(m, [.025, .975])
    return dict(mean=round(float(d.mean()), 4), ci95=[round(float(lo), 4), round(float(hi), 4)], rooms=len(d),
                better=bool(lo > 0), worse=bool(hi < 0))


def errors(scored, first=FIRST):
    """Each arm's mean squared error, with rooms weighted equally (as the verdict does)."""
    if not scored: return {}
    out = {}
    for arm in scored[0]['p']:
        rooms = defaultdict(lambda: defaultdict(list))
        for s in scored:
            if s['n'] <= first: rooms[s['room']][s['run']].append((s['p'][arm] - s['y']) ** 2)
        out[arm] = round(float(np.mean([np.mean([np.mean(v) for v in r.values()]) for r in rooms.values()])), 4)
    return out


RIVALS = ('served', 'placed', 'frozen', 'nudge', 'shuffled')


def verdict(scored, min_rooms=8):
    g = {r: gain(scored, r) for r in RIVALS}
    rooms = len({s['room'] for s in scored})
    first = [s for s in scored if s['n'] <= FIRST]
    out = dict(rooms=rooms, runs=len({s['run'] for s in scored}), tries=len(first),
               success_rate=round(float(np.mean([s['y'] for s in first])), 3) if first else None,
               error_first_tries=errors(scored), error_all_tries=errors(scored, 10**9), gain_first_tries=g,
               hybrid_vs_placed=gain(scored, 'placed', 'hybrid'))
    # Not a pass mark: the same gains without rooms seen fewer than FIRST times in all.
    seen = defaultdict(int)
    for s in scored: seen[s['room']] += 1
    thin = {r for r, n in seen.items() if n < FIRST}
    out['thin_rooms'] = len(thin)
    out['gain_without_thin_rooms'] = {r: gain([s for s in scored if s['room'] not in thin], r) for r in RIVALS}
    out['verdict'] = 'NOT ENOUGH' if rooms < min_rooms else 'PASS' if all(v['better'] for v in g.values()) else 'FAIL'
    return out


# --- training the slow part ---------------------------------------------------------------------------
def train(rows, seed, epochs=8, threads=8):
    import torch
    from app.transition import TransitionModel, loss
    torch.manual_seed(seed); torch.set_num_threads(threads)
    X = torch.tensor([r['x'] for r in rows], dtype=torch.float32)
    Y = torch.tensor([[*r['y'], r['duration']] for r in rows], dtype=torch.float32)
    model = TransitionModel(); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        order = torch.randperm(len(X))
        for i in range(0, len(X), 512):
            b = order[i:i + 512]; opt.zero_grad(); loss(model, X[b], Y[b]).backward(); opt.step()
    return Slow(TransitionWeights({k: v.detach().numpy() for k, v in model.state_dict().items()}))


def counts_from(rows):
    c = Counts()
    for r in rows:
        if r['skill'] == 'traverse': c.learn(r['ctx'], r['place'], r['y'][MOVED])
    return c


def choose(slow, counts, runs):
    """Settings from the development rooms only: the fast layer's, then the running correction's."""
    grid = [(v, f) for v in VARIANCES for f in FADES]
    nudges = [(v, f) for v in (0.1, 1.0, 10.0) for f in FADES]
    fast = {s: errors([o for i, rows in runs for o in play(Arms(slow, counts, s, nudges[0]), rows, i)])['fast'] for s in grid}
    best = min(fast, key=fast.get)
    nudge = {n: errors([o for i, rows in runs for o in play(Arms(slow, counts, best, n), rows, i)])['nudge'] for n in nudges}
    return best, min(nudge, key=nudge.get), {str(k): v for k, v in fast.items()}, {str(k): v for k, v in nudge.items()}


# --- the live bets (exploratory) ----------------------------------------------------------------------
def live_replay(path, setting):
    """Orion's own settled moves in order. The 22 inputs were not stored, so the online layer reads the
    frozen network's four stored outputs, the stored situation and the direction."""
    bets = [json.loads(line) for line in open(path)]
    logit = lambda p: math.log(min(max(p, .0025), .9975) / (1 - min(max(p, .0025), .9975)))
    ctxs = [(k, v) for k, vs in (('side', ('open_unvisited', 'open_visited', 'closed', 'unknown')),
                                ('threat', ('near', 'none')), ('health', ('full', 'hurt', 'low'))) for v in vs]
    def x(b):
        return np.array([logit(b['shadow']['heads'][h]) for h in HEADS] + [float(b['context'].get(k) == v) for k, v in ctxs]
                        + [float((b.get('dir') or '') == d) for d in 'NSWE'] + [float(b['place'] is not None), 1.0])
    start = np.zeros((1, len(x(bets[0])))); start[0, MOVED] = 1.0
    layer, nudge = FastLayer(start, *setting), FastLayer(start[:, :1] * 0, 1.0, 1.0)
    rows = []
    for b in bets:
        y, h = float(b['result'] == 'success'), x(b)
        z = h[MOVED]
        rows.append(dict(s=b['session_id'], y=y, served=b['p'], frozen=float(sigmoid(z)), fast=float(layer.predict(h)[0]),
                         nudge=float(sigmoid(z + nudge.w[0, 0]))))
        layer.learn(h, [y])
        p = rows[-1]['nudge']; s = p * (1 - p); v = nudge.cov[0, 0, 0]; v = v / (1 + s * v)
        nudge.cov[0, 0, 0] = v; nudge.w[0, 0] += v * (y - p)
    arms = ('served', 'frozen', 'nudge', 'fast')
    sess = defaultdict(list)
    for r in rows: sess[r['s']].append([(r[a] - r['y']) ** 2 for a in arms])
    m = np.array([np.mean(v, axis=0) for v in sess.values()])
    rng = np.random.default_rng(0); pick = rng.integers(0, len(m), (5000, len(m)))
    out = dict(bets=len(rows), sessions=len(m), error_per_bet={a: round(float(np.mean([(r[a] - r['y']) ** 2 for r in rows])), 4) for a in arms},
               error_per_session={a: round(float(m[:, i].mean()), 4) for i, a in enumerate(arms)}, gain_per_session={})
    for i, a in enumerate(arms[:-1]):
        d = m[:, i] - m[:, 3]; q = np.quantile(d[pick].mean(axis=1), [.025, .975])
        out['gain_per_session'][a] = dict(mean=round(float(d.mean()), 4), ci95=[round(float(v), 4) for v in q])
    return out


def main(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    say = lambda *a: print(*a, flush=True)
    files = sorted(glob.glob(str(Path(args.overworld) / 'w*' / '*' / 'transitions.jsonl')))
    rng = random.Random(0); rng.shuffle(files)
    test_files, train_files = files[:args.test_runs], files[args.test_runs:]
    rng.shuffle(train_files)
    base = []
    for f in train_files[:args.train_runs]: base += read_run(f, 1, args.keep)
    runs = [(f'o{i}', read_run(f, 1)) for i, f in enumerate(test_files)]
    say('training rows', len(base), 'test runs', len(runs), 'rows', sum(len(r) for _, r in runs))
    report = dict(training_rows=len(base), training_rows_in_dungeons=sum(not r['overworld'] for r in base),
                  training_rooms=len({r['room'] for r in base}))
    scored = []
    for fold in range(FOLDS):
        mine = [r for r in base if r['overworld'] and fold_of(r['room']) != fold]
        slow, counts = train(mine, seed=fold, threads=args.threads), counts_from(mine)
        streams = [(i, [r for r in rows if r['overworld'] and fold_of(r['room']) == fold]) for i, rows in runs]
        assert not {r['room'] for r in mine} & {r['room'] for _, s in streams for r in s}, 'a test room was trained on'
        if fold == 0:
            setting, nudge, a, b = choose(slow, counts, streams)
            report['settings'] = dict(fast=setting, nudge=nudge, dev_fast=a, dev_nudge=b, dev_rooms=len({r['room'] for _, s in streams for r in s}))
            say('settings', setting, nudge)
            continue
        got = [o for i, s in streams for o in play(Arms(slow, counts, setting, nudge, seed=zlib.crc32(i.encode())), s, i)]
        scored += got; say('fold', fold, errors(got))
    report['new_overworld_rooms'] = verdict(scored)
    say('overworld', report['new_overworld_rooms']['verdict'])

    # dungeons: the published network and counts from the whole overworld, settings unchanged
    whole = [r for r in base if r['overworld']]
    counts = counts_from(whole)
    slows = {'published': Slow(TransitionWeights.load(args.published))}
    for seed in (11, 12, 13): slows[f'retrained_{seed}'] = train(whole, seed, threads=args.threads)
    dungeon = {}
    for q in (1, 2):
        fs = sorted(glob.glob(str(Path(args.dungeon) / f'q{q}' / '*' / 'transitions.jsonl')))
        dungeon[q] = [[r for r in read_run(f, q) if not r['overworld']] for f in fs]
    pairs = list(zip(dungeon[1], dungeon[2]))
    report['new_dungeons'], report['carry'] = {}, {}
    for name, slow in slows.items():
        got, fresh, carried = [], [], []
        for i, (one, two) in enumerate(pairs):
            arms = Arms(slow, counts, setting, nudge, seed=i)
            got += play(arms, one, f'd{i}')
            carried += play(arms, two, f'd{i}')               # the same arms walk on into the second quest
            fresh += play(Arms(slow, counts, setting, nudge, seed=100 + i), two, f'd{i}')
        both = verdict(got + fresh)
        both['by_quest'] = {q: dict(rooms=len({s['room'] for s in v}), error_first_tries=errors(v)) for q, v in ((1, got), (2, fresh))}
        report['new_dungeons'][name] = both
        joined = []
        for c, f in zip(carried, fresh):
            assert (c['room'], c['run'], c['n']) == (f['room'], f['run'], f['n'])
            joined.append(dict(c, p=dict(fast=c['p']['fast'], fresh_fast=f['p']['fast'], carried_served=c['p']['served'],
                                         carried_placed=c['p']['placed'], carried_nudge=c['p']['nudge'], frozen=c['p']['frozen'])))
        rooms = len({s['room'] for s in joined})
        g = {r: gain(joined, r) for r in ('fresh_fast', 'carried_served', 'carried_placed', 'carried_nudge', 'frozen')}
        report['carry'][name] = dict(rooms=rooms, error_first_tries=errors(joined), gain_first_tries=g,
                                     verdict='NOT ENOUGH' if rooms < 5 else 'PASS' if g['fresh_fast']['better'] and g['carried_served']['better'] and g['carried_placed']['better'] else 'FAIL')
        say(name, both['verdict'], report['carry'][name]['verdict'])
    if args.live: report['live_exploratory'] = live_replay(args.live, setting)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    say(json.dumps(report, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--overworld', required=True); p.add_argument('--dungeon', required=True)
    p.add_argument('--published', required=True); p.add_argument('--out', required=True)
    p.add_argument('--live'); p.add_argument('--threads', type=int, default=8)
    p.add_argument('--train-runs', type=int, default=400); p.add_argument('--test-runs', type=int, default=80)
    p.add_argument('--keep', type=float, default=0.2, help='share of each training run to read')
    main(p.parse_args())
