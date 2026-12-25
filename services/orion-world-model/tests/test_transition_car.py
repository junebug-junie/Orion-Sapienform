"""The body-car adapter of the TransitionModel trainer, on synthetic segments (no database, no car)."""
import argparse
import importlib.util
import json
from pathlib import Path
import random
import sys
import types

import pytest

from orion.embodiment.roam.trace import samples
from orion.embodiment.transition import (
    CAR_HEADS, CAR_MOVED_SHIFT_PER_S, CAR_N_FEATURES, CarTransitionWeights, TransitionWeights,
    car_features, car_side_free, car_targets)

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'train_transition.py'
spec = importlib.util.spec_from_file_location('train_transition_car', SCRIPT)
train = importlib.util.module_from_spec(spec); spec.loader.exec_module(train)

# t_ms, left, right, free_ahead_pct, shift_px_x10, phase. One "stuck" event at 2100 ms.
TRACE = [[0, 120, 120, 80, 10, 0],      # 0.25 s, 1.0 px -> 4.0 px/s. 2100 is more than 2 s away.
         [250, 60, -60, 40, 5, 0],      # 0.25 s, 0.5 px -> exactly 2.0 px/s: not over the line.
         [500, 0, 0, 40, 30, 3],        # motors off for 0.5 s
         [1000, 200, 100, 55, 20, 0],   # 0.5 s, 2.0 px -> 4.0 px/s
         [1500, 200, 100, 55, 0, 0]]    # the last row has no duration: not a sample
EVENTS = [[2100, 'stuck', '']]


def args(tmp_path, **over):
    base = dict(body='car', data=None, out=str(tmp_path / 'out'), dsn=None, segments_json=None, publish=None,
                epochs=40, threads=2, keep=1.0, batch=256)
    return argparse.Namespace(**{**base, **over})


def test_features_have_the_contract_length_and_flag_a_side_that_is_not_known():
    s = samples(TRACE, EVENTS)
    assert len(s) == 4
    x = car_features(s[1], {'left': 0.3, 'right': None})
    assert len(x) == CAR_N_FEATURES == 9
    assert x == [60 / 255, -60 / 255, 60 / 255, 0.25, 0.4, 0.3, 0.0, 0.0, 1.0]   # right: value 0, flag 1
    assert car_features(s[0], None)[5:] == [0.0, 0.0, 1.0, 1.0]                  # no look at all
    assert car_features(s[0], {'left': 0.0, 'right': 1.0})[5:] == [0.0, 1.0, 0.0, 0.0]   # a known 0.0 is not "unknown"
    assert car_features(s[3], None)[:4] == [200 / 255, 100 / 255, 150 / 255, 0.5]


def test_side_free_comes_from_the_newest_look_at_or_before_within_ten_seconds():
    opts = lambda left, right: [dict(option_id='left', free=left), dict(option_id='ahead', free=0.9),
                                dict(option_id='right', free=right), dict(option_id='hold', free=None)]
    looks = [(100.0, opts(0.3, 0.7)), (105.0, opts(None, 0.2))]
    assert car_side_free(looks, 99.9) == {'left': None, 'right': None}           # a later look is not used
    assert car_side_free(looks, 104.0) == {'left': 0.3, 'right': 0.7}
    assert car_side_free(looks, 105.0) == {'left': None, 'right': 0.2}           # no reach back for the missing side
    assert car_side_free(looks, 115.0) == {'left': None, 'right': 0.2}           # exactly 10 s old
    assert car_side_free(looks, 115.1) == {'left': None, 'right': None}          # too old
    assert car_side_free([], 5.0) == {'left': None, 'right': None}


def test_a_sample_with_no_measured_shift_or_no_fresh_frame_is_no_training_row():
    blind = [[0, 120, 120, 80, -1, 0], [250, 120, 120, -1, 10, 0], [500, 120, 120, 80, 10, 0], [750, 0, 0, 0, 0, 3]]
    rows = train.car_rows([dict(segment_id='s', roam_id='r', started_at='2026-12-25T12:00:00Z', trace=blind,
                                events=[])], [])
    assert [r['shift_per_s'] for r in rows] == [4.0]


def test_targets_from_a_hand_built_trace():
    s = samples(TRACE, EVENTS)
    assert CAR_MOVED_SHIFT_PER_S == 2.0
    assert car_targets(s[0]) == {'moved': 1.0, 'stuck_soon': 0.0, 'shift_per_s': 4.0}
    assert car_targets(s[1]) == {'moved': 0.0, 'stuck_soon': 1.0, 'shift_per_s': 2.0}
    assert car_targets(s[3]) == {'moved': 1.0, 'stuck_soon': 1.0, 'shift_per_s': 4.0}
    assert [x.driven for x in s] == [True, True, False, True]


def test_rows_are_the_driven_samples_with_side_free_from_their_own_roam():
    seg = dict(segment_id='s1', roam_id='r1', started_at='2026-12-25T10:00:00Z', trace=TRACE, events=EVENTS)
    left_right = lambda left, right: [dict(option_id='left', free=left), dict(option_id='right', free=right)]
    decisions = [dict(decision_id='d1', roam_id='r1', decided_at='2026-12-25T10:00:00.200+00:00', options=left_right(0.25, 0.75)),
                 dict(decision_id='d2', roam_id='other', decided_at='2026-12-25T09:59:59Z', options=left_right(0.5, 0.5))]
    rows = train.car_rows([seg], decisions)
    assert len(rows) == 3                                               # the motors-off sample is not a row
    assert rows[0]['x'][5:] == [0.0, 0.0, 1.0, 1.0]                     # t=0: r1's look comes 200 ms later
    assert rows[1]['x'][5:] == [0.25, 0.75, 0.0, 0.0]                   # t=250 ms: after the look
    assert rows[2]['x'][5:] == [0.25, 0.75, 0.0, 0.0]
    assert [r['bin'] for r in rows] == [3, 1, 4]                        # speeds 120, 60, 150 in bins of 32
    assert rows[0]['y'][:2] == [1.0, 0.0] and rows[1]['y'][:2] == [0.0, 1.0]
    assert {r['cluster'] for r in rows} == {('r1', 's1')}


def world(rule, roams=12, segments=10, seed=1):
    """Short segments: 8 rows at 250 ms, one speed and one free-ahead value each. rule(rng, speed, free)
    -> (moved, stuck). A stuck event at 1800 ms puts every sample of the segment within 2 s of it."""
    rng = random.Random(seed)
    out = []
    for r in range(roams):
        for k in range(segments):
            speed, free = rng.randrange(40, 250), rng.randrange(0, 101)
            moved_stuck = [rule(rng, speed, free) for _ in range(8)]
            stuck = moved_stuck[0][1]
            trace = [[i * 250, speed, speed, free, 20 if moved_stuck[i][0] else 0, 0] for i in range(8)]
            out.append(dict(segment_id=f'r{r:02d}-s{k}', roam_id=f'r{r:02d}', started_at='2026-12-25T10:00:00Z',
                            trace=trace, events=[[1800, 'stuck', '']] if stuck else []))
    return out


def test_no_roam_is_on_both_sides_of_the_split():
    rows = train.car_rows(world(lambda rng, speed, free: (speed >= 100, free < 20)), [])
    tr, te, held = train.car_split(rows)
    assert held == ['r00', 'r04', 'r08']
    assert {r['roam'] for r in te} == set(held)
    assert not {r['roam'] for r in tr} & {r['roam'] for r in te}
    assert len(tr) + len(te) == len(rows) == 12 * 10 * 7


def test_zero_rows_says_no_segments_yet_and_writes_nothing(tmp_path, capsys):
    f = tmp_path / 'empty.json'; f.write_text(json.dumps(dict(segments=[], decisions=[])))
    a = args(tmp_path, segments_json=str(f), publish=str(tmp_path / 'pub' / 'car.npz'))
    assert train.main(a) == 0
    assert 'no segments yet' in capsys.readouterr().out
    assert not (tmp_path / 'out').exists() and not (tmp_path / 'pub').exists()


def test_too_few_roams_gives_the_count_and_the_minimum_and_writes_nothing(tmp_path, capsys):
    f = tmp_path / 'few.json'
    f.write_text(json.dumps(dict(segments=world(lambda rng, speed, free: (speed >= 100, free < 20), roams=3), decisions=[])))
    assert train.main(args(tmp_path, segments_json=str(f))) == 0
    out = capsys.readouterr().out
    assert f'roams 3 < {train.CAR_MIN_ROAMS}' in out and f'driven samples 210 < {train.CAR_MIN_SAMPLES}' in out
    assert not (tmp_path / 'out').exists()


def test_a_world_where_only_speed_over_100_moves_is_learned_and_passes_the_gate(tmp_path, capsys):
    # The speed bins are 32 wide, so the bin 96..127 straddles the line: the counts cannot tell 98 from 110.
    # Stuck follows the free floor ahead, which the counts do not see at all.
    f = tmp_path / 'world.json'
    f.write_text(json.dumps(dict(segments=world(lambda rng, speed, free: (speed >= 100, free < 20), roams=40, segments=30),
                                 decisions=[])))
    a = args(tmp_path, segments_json=str(f), publish=str(tmp_path / 'pub' / 'car.npz'))
    assert train.main(a) == 0
    out = capsys.readouterr().out
    assert out.count('PASS') == 3 and 'FAIL' not in out               # two heads and the last line
    report = json.loads((tmp_path / 'out' / 'report_car.json').read_text())
    assert set(report['heads']) == set(CAR_HEADS) and all(h['verdict'] == 'PASS' for h in report['heads'].values())
    assert report['held_out_roams'] == [f'r{i:02d}' for i in range(0, 40, 4)]
    w = CarTransitionWeights.load(tmp_path / 'pub' / 'car.npz')
    assert w.version == 'car-body-v1'
    slow = types.SimpleNamespace(left=60, right=60, speed=60.0, dt_s=0.25, free_ahead=0.8)
    fast = types.SimpleNamespace(left=200, right=200, speed=200.0, dt_s=0.25, free_ahead=0.8)
    boxed = types.SimpleNamespace(left=200, right=200, speed=200.0, dt_s=0.25, free_ahead=0.05)
    assert w.heads(car_features(slow, None))['moved'] < 0.2 < 0.8 < w.heads(car_features(fast, None))['moved']
    assert w.heads(car_features(fast, None))['stuck_soon'] < 0.2 < 0.8 < w.heads(car_features(boxed, None))['stuck_soon']
    with pytest.raises(ValueError):
        TransitionWeights.load(tmp_path / 'pub' / 'car.npz')          # zelda's reader refuses the car's weights


def test_a_world_of_pure_noise_fails_the_gate_and_writes_nothing(tmp_path, capsys):
    f = tmp_path / 'noise.json'
    f.write_text(json.dumps(dict(segments=world(lambda rng, speed, free: (rng.random() < 0.5, rng.random() < 0.5), roams=40, segments=30),
                                 decisions=[])))
    a = args(tmp_path, segments_json=str(f), publish=str(tmp_path / 'pub' / 'car.npz'))
    assert train.main(a) == 1
    out = capsys.readouterr().out
    assert 'REFUSED' in out and 'FAIL' in out and 'count_nll' in out   # the table is printed either way
    assert not (tmp_path / 'out').exists() and not (tmp_path / 'pub').exists()


def test_the_database_reader_asks_for_a_read_only_session_and_keeps_the_column_names(monkeypatch):
    calls = []

    class Cur:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql): calls.append(sql); self.sql = sql
        def fetchall(self):
            if 'embodied_roam_segment' in self.sql:
                return [('s1', 'r1', '2026-12-25T10:00:00Z', TRACE, EVENTS)]
            return [('d1', 'r1', '2026-12-25T10:00:00Z', [dict(option_id='left', free=0.4)])]

    class Conn:
        def set_session(self, **kw): calls.append(kw)
        def cursor(self): return Cur()
        def close(self): calls.append('closed')

    monkeypatch.setitem(sys.modules, 'psycopg2', types.SimpleNamespace(connect=lambda dsn: Conn()))
    data = train.read_car_tables('postgresql://x')
    assert calls[0] == {'readonly': True} and calls[-1] == 'closed'
    assert not any(w in sql.upper() for sql in calls if isinstance(sql, str) for w in ('INSERT', 'UPDATE', 'DELETE'))
    rows = train.car_rows(data['segments'], data['decisions'])
    assert len(rows) == 3 and rows[0]['x'][5:] == [0.4, 0.0, 0.0, 1.0]
