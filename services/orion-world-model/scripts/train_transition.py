"""Train the action-conditioned TransitionModel on dojo transitions and gate it against counts.

Rows are deduplicated on (before, goal). Held out by dojo worker (seed); the gate then keeps only
held-out rows whose state (place, coarse tile, hearts) and goal never appear in training, since
every worker starts from the same opening. Gate per head: held-out log loss against a count
baseline shaped like orion-prediction's action_beta_backoff (Beta(1,1) per skill x side open x
threat x health, backing off to skill, then to the global rate, below K rows), with a bootstrap
over (seed, room) clusters. PASS only when the 95% interval of (count - model) is above 0.

  python services/orion-world-model/scripts/train_transition.py --data <dojo run dir> --out <dir>
Weights go to <out>/transition.pt and <out>/transition.npz (never committed); the report to
<out>/report.json. --publish <path> also replaces the numpy weights orion-prediction shadow-scores.

--body car trains the same model on the roaming car's stored segments (embodied_roam_segment, with
body_roam_decision for the free floor to each side). Rows are the driven trace samples
(orion/embodiment/roam/trace.py). Whole roams are held out. The count baseline is the rate of each
head per speed bin (32 motor units) on the training roams, with the same Beta(1,1) and backoff. The
bootstrap resamples whole held-out segments. Every head must PASS or nothing is written. With too
few rows it says so, writes nothing and exits 0.

  python services/orion-world-model/scripts/train_transition.py --body car --dsn <read-only DSN> --out <dir>
The DSN can also come from DATABASE_URL. The session is read-only. --segments-json <file> reads
{"segments": [...], "decisions": [...]} from a file instead (same column names).
"""
import argparse
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timezone
import glob
import json
import math
import os
from pathlib import Path
import random
import sys
import zlib

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from app.transition import FEATURE_VERSION, HEADS, TransitionModel, loss, zelda_features, zelda_targets  # noqa: E402
from orion.embodiment.roam.trace import samples  # noqa: E402
from orion.embodiment.transition import (  # noqa: E402
    CAR_FEATURE_VERSION, CAR_HEADS, car_features, car_side_free, car_targets)

K = 4   # rows a count key needs before it is trusted over its parent (action_beta_backoff's k)

CAR_SPEED_BIN = 32          # motor units per speed bin of the car's count baseline
# Below these the car path gives no verdict and writes nothing. UNVERIFIED sizes: no real roam
# existed when they were set (2026-12-25).
CAR_MIN_ROAMS = 8           # so at least two whole roams are held out
CAR_MIN_SAMPLES = 400       # driven samples, about 100 s of driving
CAR_MIN_TEST_CLUSTERS = 10  # held-out segments; a bootstrap over fewer says nothing


def state_key(before, goal):
    t = before.get('tile') or [0, 0]
    return (before.get('mode'), str(before.get('level')), before.get('room'), t[0] // 8, t[1] // 6,
            (before.get('hearts') or {}).get('current'), json.dumps(goal, sort_keys=True))


def load(data, keep=1.0):
    """``keep`` < 1: a deterministic sample (by line hash), so a big dojo run trains in minutes."""
    rows, seen = [], set()
    cut = int(keep * 2**32)
    for f in sorted(glob.glob(str(Path(data) / '**' / 'transitions.jsonl'), recursive=True)):
        for line in open(f):
            if keep < 1 and zlib.crc32(line.encode()) >= cut:
                continue
            r = json.loads(line)
            if str(r.get('outcome', '')).startswith('dojo:'):
                continue
            y = zelda_targets(r)
            dup = json.dumps([r['before'], r['goal']], sort_keys=True)
            if y is None or dup in seen:
                continue
            seen.add(dup)
            rows.append(dict(seed=r['seed'], x=zelda_features(r['before'], r['goal'], r.get('open_sides')), y=y,
                             state=state_key(r['before'], r['goal']), cluster=(r['seed'], r['before'].get('room'))))
    return rows


def count_keys(x):
    skill = x[:6].index(1.0) if 1.0 in x[:6] else -1
    side_open = int(any(a and b for a, b in zip(x[6:10], x[10:14])))
    threat = 0 if x[16] == 0 else (1 if x[17] > 0.2 else 2)
    return [(skill, side_open, threat, int(x[15])), (skill,), ()]   # situation -> skill -> global


def count_baseline(train):
    stats = defaultdict(lambda: [[0.0, 0.0] for _ in HEADS])
    for r in train:
        for key in count_keys(r['x']):
            for i in range(len(HEADS)):
                s = stats[key][i]; s[0] += r['y'][i]; s[1] += 1

    def predict(x):
        keys = count_keys(x)
        key = next((k for k in keys if stats[k][0][1] >= K), keys[-1])
        return [(s[0] + 1) / (s[1] + 2) for s in stats[key]]
    return predict


def nll(p, y):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def cluster_ci(diffs, clusters, rng, n=1000):
    """95% interval of the mean difference, resampling whole (seed, room) clusters."""
    by = defaultdict(list)
    for d, c in zip(diffs, clusters): by[c].append(d)
    groups = [(sum(g), len(g)) for g in by.values()]
    means = []
    for _ in range(n):
        pick = [rng.choice(groups) for _ in groups]
        means.append(sum(s for s, _ in pick) / sum(c for _, c in pick))
    means.sort()
    return means[int(n * 0.025)], means[int(n * 0.975) - 1], len(groups)


def export(model, path, tag, version=FEATURE_VERSION):
    """numpy weights for orion.embodiment.transition.TransitionWeights (orion-prediction has no torch)."""
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items() if k.startswith(('body', 'events'))}
    np.savez(path, feature_version=np.array(version), tag=np.array(tag), **arrays)


def fit(model, X, Y, epochs, batch):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            opt.zero_grad(); loss(model, X[b], Y[b]).backward(); opt.step()
    model.eval()


# --- body car ---
def _epoch_s(v):
    """A timestamptz from Postgres (datetime) or from JSON (ISO text) -> epoch seconds."""
    if isinstance(v, str):
        v = datetime.fromisoformat(v.replace('Z', '+00:00'))
    if v.tzinfo is None:
        v = v.replace(tzinfo=timezone.utc)
    return v.timestamp()


def read_car_tables(dsn):
    """Every stored segment and decision, in a read-only session. Never writes."""
    import psycopg2   # not in the service image's requirements: run on a host that has it, or use --segments-json
    conn = psycopg2.connect(dsn)
    try:
        conn.set_session(readonly=True)
        with conn.cursor() as cur:
            cur.execute("SET statement_timeout = '120s'")
            cur.execute('SELECT segment_id, roam_id, started_at, trace, events FROM embodied_roam_segment '
                        'ORDER BY started_at, segment_id')
            segments = [dict(segment_id=a, roam_id=b, started_at=c, trace=d, events=e) for a, b, c, d, e in cur.fetchall()]
            cur.execute('SELECT decision_id, roam_id, decided_at, options FROM body_roam_decision '
                        'ORDER BY decided_at, decision_id')
            decisions = [dict(decision_id=a, roam_id=b, decided_at=c, options=d) for a, b, c, d in cur.fetchall()]
    finally:
        conn.close()
    return dict(segments=segments, decisions=decisions)


def car_rows(segments, decisions):
    """One training row per driven trace sample. The sample's clock time is the segment's started_at
    plus the time since the segment's first trace row, so it does not matter what zero t_ms counts from.
    A sample with no measured shift or no fresh frame is no row: what happened, or what was ahead, is not known."""
    looks = defaultdict(list)
    for d in decisions or []:
        looks[d['roam_id']].append((_epoch_s(d['decided_at']), d.get('options') or []))
    for v in looks.values():
        v.sort(key=lambda p: p[0])
    rows = []
    for seg in segments or []:
        ss = samples(seg.get('trace'), seg.get('events'))
        if not ss:
            continue
        start = _epoch_s(seg['started_at'])
        t0 = min(int(r[0]) for r in seg['trace'] if isinstance(r, (list, tuple)) and len(r) == 6)
        roam_looks = looks.get(seg['roam_id'], [])
        times = [p[0] for p in roam_looks]
        for s in ss:
            if not s.driven or s.shift_px is None or s.free_ahead is None:
                continue
            at = start + (s.t_ms - t0) / 1000.0
            # the newest look of this roam at or before the sample; car_side_free checks its age
            near = roam_looks[max(0, bisect_right(times, at) - 1):bisect_right(times, at)]
            y = car_targets(s)
            rows.append(dict(roam=seg['roam_id'], x=car_features(s, car_side_free(near, at)),
                             y=[y[h] for h in CAR_HEADS] + [math.log1p(y['shift_per_s']) / 8],
                             bin=int(s.speed // CAR_SPEED_BIN), shift_per_s=y['shift_per_s'],
                             cluster=(seg['roam_id'], seg['segment_id'])))
    return rows


def car_split(rows):
    """Whole roams only: every fourth roam (sorted by id) is held out. No roam is on both sides."""
    roams = sorted({r['roam'] for r in rows})
    held = set(roams[::4])
    return [r for r in rows if r['roam'] not in held], [r for r in rows if r['roam'] in held], sorted(held)


def car_count_baseline(train):
    """Per speed bin, the Beta(1,1) rate of each head on the training roams. A bin with fewer than
    K rows backs off to the rate over all training rows. Also the mean shift per second per bin."""
    stats = defaultdict(lambda: [[0.0, 0.0] for _ in CAR_HEADS])
    shift = defaultdict(lambda: [0.0, 0.0])
    for r in train:
        for key in (r['bin'], None):
            for i in range(len(CAR_HEADS)):
                s = stats[key][i]; s[0] += r['y'][i]; s[1] += 1
            shift[key][0] += r['shift_per_s']; shift[key][1] += 1

    def predict(speed_bin):
        key = speed_bin if stats[speed_bin][0][1] >= K else None
        return [(s[0] + 1) / (s[1] + 2) for s in stats[key]], shift[key][0] / max(1.0, shift[key][1])
    return predict


def car_table(report):
    lines = [f"{'head':<12}{'rate':>7}{'model_nll':>11}{'count_nll':>11}  {'gain_ci95':<20}{'segments':>9}  verdict"]
    for head, h in report['heads'].items():
        lines.append(f"{head:<12}{h['rate']:>7}{h['model_nll']:>11}{h['count_nll']:>11}  {str(h['gain_ci95']):<20}"
                     f"{h['clusters']:>9}  {h['verdict']}")
    return '\n'.join(lines)


def main_car(args):
    """0: weights written, or too little data for a verdict. 1: the gate failed and nothing was written."""
    torch.manual_seed(0); rng = random.Random(0)
    torch.set_num_threads(args.threads)
    if args.segments_json:
        data = json.loads(Path(args.segments_json).read_text())
        if isinstance(data, list):  # a bare list of segment rows, with no decisions
            data = {'segments': data}
    else:
        dsn = args.dsn or os.environ.get('DATABASE_URL')
        if not dsn:
            sys.exit('--body car needs --dsn, DATABASE_URL or --segments-json')
        data = read_car_tables(dsn)
    segments = data.get('segments') or []
    rows = car_rows(segments, data.get('decisions'))
    train, test, held = car_split(rows)
    n_roams = len({r['roam'] for r in rows})
    n_test_clusters = len({r['cluster'] for r in test})
    print(f'segments={len(segments)} roams={n_roams} driven samples={len(rows)} '
          f'(train {len(train)}, held out {len(test)} in {n_test_clusters} segments of {len(held)} roams)')
    if not rows:
        print('no segments yet: nothing to train on, no weights written' if not segments
              else 'no driven samples in the stored segments: nothing to train on, no weights written')
        return 0
    short = [f'{name} {got} < {need}' for name, got, need in (
        ('roams', n_roams, CAR_MIN_ROAMS), ('driven samples', len(rows), CAR_MIN_SAMPLES),
        ('held-out segments', n_test_clusters, CAR_MIN_TEST_CLUSTERS)) if got < need]
    if short:
        print('too few rows for a verdict (' + '; '.join(short) + '): no weights written')
        return 0
    X = torch.tensor([r['x'] for r in train]); Y = torch.tensor([r['y'] for r in train])
    model = TransitionModel(n_features=X.shape[1], heads=CAR_HEADS)
    fit(model, X, Y, args.epochs, args.batch)
    base = car_count_baseline(train)
    with torch.no_grad():
        pred = model.predict(torch.tensor([r['x'] for r in test]))
    report = dict(body='car', feature_version=CAR_FEATURE_VERSION, segments=len(segments), roams=n_roams,
                  train=len(train), held_out=len(test), held_out_roams=held,
                  side_free_known_share=round(sum(1 for r in rows if not r['x'][7] and not r['x'][8]) / len(rows), 3),
                  heads={})
    for i, head in enumerate(CAR_HEADS):
        m = [nll(float(pred[head][j]), r['y'][i]) for j, r in enumerate(test)]
        b = [nll(base(r['bin'])[0][i], r['y'][i]) for r in test]
        lo, hi, n_clusters = cluster_ci([bb - mm for bb, mm in zip(b, m)], [r['cluster'] for r in test], rng)
        report['heads'][head] = dict(rate=round(sum(r['y'][i] for r in test) / len(test), 3),
                                     model_nll=round(sum(m) / len(m), 4), count_nll=round(sum(b) / len(b), 4),
                                     gain_ci95=[round(lo, 4), round(hi, 4)], clusters=n_clusters,
                                     verdict='PASS' if lo > 0 else 'FAIL')
    # The regression value is reported, not gated ('frames' is the model's regression output).
    report['shift_per_s_mae'] = dict(
        model=round(sum(abs(float(pred['frames'][j]) - r['shift_per_s']) for j, r in enumerate(test)) / len(test), 3),
        count=round(sum(abs(base(r['bin'])[1] - r['shift_per_s']) for r in test) / len(test), 3))
    print(car_table(report))
    print(f"shift per second, mean absolute error: model {report['shift_per_s_mae']['model']}, "
          f"speed-bin mean {report['shift_per_s_mae']['count']} (not gated)")
    failed = [h for h, v in report['heads'].items() if v['verdict'] != 'PASS']
    if failed:
        print(f"REFUSED: no weights written. {', '.join(failed)} did not beat the speed-bin counts on held-out "
              'roams (the 95% interval of count loss minus model loss must be above 0).')
        return 1
    tag = f"{CAR_FEATURE_VERSION}:{len(train)}rows:{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    report['tag'] = tag
    if args.out:
        out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out / 'transition_car.pt')
        export(model, out / 'transition_car.npz', tag, CAR_FEATURE_VERSION)
        (out / 'report_car.json').write_text(json.dumps(report, indent=1))
    if args.publish:
        dest = Path(args.publish); dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix('.tmp.npz'); export(model, tmp, tag, CAR_FEATURE_VERSION); os.replace(tmp, dest)
        dest.with_suffix('.report.json').write_text(json.dumps(report, indent=1))
    print(f'PASS: weights written ({tag})')
    return 0


def main(args):
    if args.body == 'car':
        return main_car(args)
    if not args.data:
        sys.exit('--body zelda needs --data')
    torch.manual_seed(0); rng = random.Random(0)
    torch.set_num_threads(args.threads)   # a CPU-capped container still reports every host core
    rows = load(args.data, args.keep)
    seeds = sorted({r['seed'] for r in rows})
    held = set(seeds[::4]) if len(seeds) >= 4 else set(seeds[-1:])
    train = [r for r in rows if r['seed'] not in held]
    seen = {r['state'] for r in train}
    held_rows = [r for r in rows if r['seed'] in held]
    test = [r for r in held_rows if r['state'] not in seen]
    if len(seeds) < 2 or not train or not test:
        sys.exit(f'need held-out rows from unseen states (seeds={seeds}, test={len(test)}); no verdict')
    X = torch.tensor([r['x'] for r in train]); Y = torch.tensor([r['y'] for r in train])
    model = TransitionModel(n_features=X.shape[1])
    fit(model, X, Y, args.epochs, args.batch)
    base = count_baseline(train)
    with torch.no_grad():
        pred = model.predict(torch.tensor([r['x'] for r in test]))
    report = dict(rows_after_dedup=len(rows), train=len(train), held_out=len(held_rows), test_unseen_states=len(test),
                  held_out_share_seen_in_train=round(1 - len(test) / max(1, len(held_rows)), 3),
                  held_out_seeds=sorted(held), heads={})
    for i, head in enumerate(HEADS):
        m = [nll(float(pred[head][j]), r['y'][i]) for j, r in enumerate(test)]
        b = [nll(base(r['x'])[i], r['y'][i]) for r in test]
        lo, hi, n_clusters = cluster_ci([bb - mm for bb, mm in zip(b, m)], [r['cluster'] for r in test], rng)
        report['heads'][head] = dict(rate=round(sum(r['y'][i] for r in test) / len(test), 3),
                                     model_nll=round(sum(m) / len(m), 4), count_nll=round(sum(b) / len(b), 4),
                                     gain_ci95=[round(lo, 4), round(hi, 4)], clusters=n_clusters,
                                     verdict='PASS' if lo > 0 else 'FAIL')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / 'transition.pt')
    tag = f"{FEATURE_VERSION}:{len(train)}rows:{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    report['tag'] = tag
    export(model, out / 'transition.npz', tag)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    if args.publish:
        # Shadow scoring in orion-prediction reads this file; replace it atomically.
        dest = Path(args.publish); dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix('.tmp.npz'); export(model, tmp, tag); os.replace(tmp, dest)
        (dest.parent / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--body', choices=('zelda', 'car'), default='zelda')
    p.add_argument('--data', help='zelda: the dojo run directory'); p.add_argument('--out', required=True)
    p.add_argument('--dsn', help='car: read-only Postgres DSN (else DATABASE_URL)')
    p.add_argument('--segments-json', help='car: read {"segments": [...], "decisions": [...]} from this file instead')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--keep', type=float, default=1.0, help='fraction of rows to sample (deterministic)')
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--publish', help='also write the numpy weights here (atomic), e.g. <dojo>/models/transition.npz')
    sys.exit(main(p.parse_args()))
