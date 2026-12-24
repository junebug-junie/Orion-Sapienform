"""A run-cap experiment (app/run_cap.py + RunCapHold): the OFF arm holds the key, the hold is judged from the act
ledger after it settles, and one experiment stores one result."""
from __future__ import annotations

import asyncio
import json
from datetime import timedelta

import pytest

from app import run_cap
from app.causal import CausalError, design_switchback
from app.effects import Effects
from app.experiment_runner import ACTIVE_KEY, LOCK_KEY, ExperimentRunner, RunnerRefused, _ceil_to, _ts
from app.series import parse_registry
from orion.physiology import run_cap_override as rco
from orion.schemas.physiology_run_cap import run_cap_key
from tests.helpers import T0, daily_series, points_of, spec_doc
from tests.test_engine import Clock, _engine, fast_zoo  # noqa: F401  (fixture)
from tests.test_experiment_runner import GUARD_T, FakeRedis, MemStore, _direct

FAMILY = "hub.world_pulse_read"
ACTION = f"run_cap:{FAMILY}"
KEY = run_cap_key(FAMILY)
WATTS = {"series_id": "test.watts", "role": "covariate", "source": {"kind": "cluster", "node": "c", "key": "w"},
         "unit": "W", "grain": "5min", "agg": "mean", "max_fill": "15min", "consumers": ["causal-effects"]}


class LedgerStore(MemStore):
    starts: list = []
    clock = None

    def insert_effect(self, row):   # the real store dates every row
        return super().insert_effect({"created_at": self.clock(), **row})

    def act_starts(self, actor, verb, since, until):
        assert (actor, verb) == (FAMILY, "look")
        return [t for t in self.starts if since <= t < until]

    def effects(self, action, series_id):
        return [r for r in reversed(self.effect_rows) if r["action"] == action and r["series_id"] == series_id]


def _world(effect=20.0, obeyed=True, seed=3, hot_at=None, stop_at=None):
    doc = spec_doc(thresholds=[GUARD_T])
    doc["series"].append(dict(WATTS))
    clock = Clock(T0 + timedelta(days=4, minutes=1))
    design = design_switchback(_ceil_to(clock() + timedelta(minutes=2), 5), 40, 8, seed, 2)
    cabinet = daily_series(6, noise=0.05, seed=1)
    watts = daily_series(6, amp=0.0, noise=2.0, seed=2) + 400
    starts = []
    for b in design["blocks"]:
        if b["arm"] == "on":
            watts[(watts.index >= b["start"]) & (watts.index < b["end"])] += effect
        if b["arm"] == "on" or not obeyed:
            starts += [_ts(b["start"]) + timedelta(minutes=m) for m in (3, 9, 20, 31)[: 3 + b["index"] % 2]]
    # One read queued just before the first OFF block started its work inside it: not a broken hold.
    starts.append(_ts(next(b for b in design["blocks"] if b["arm"] == "off")["start"]) + timedelta(minutes=5))
    if hot_at is not None:
        cabinet[cabinet.index >= hot_at] = 33.0
    store = LedgerStore(points_of(cabinet, jitter_sec=150))
    store.cov_raw = {"test.watts": points_of(watts, jitter_sec=150)}
    store.starts, store.clock = sorted(starts), clock
    fx = Effects(_engine(parse_registry(doc), store, clock, []))
    redis = FakeRedis(clock)
    held = []   # (time, would Hub hold a new read right now)

    async def sleep(dt):
        raw = await redis.get(KEY)
        verdict = rco.judge(raw, redis.ttl(KEY), clock(), FAMILY, rco.load_bounds()[FAMILY])
        held.append((clock(), verdict.active, verdict.reason))
        clock.t = clock.t + timedelta(seconds=dt)
        await asyncio.sleep(0)

    runner = ExperimentRunner(fx, redis, None, override_ttl_sec=120, tick_sec=60, guard_every_sec=300, sleep=sleep,
                              to_thread=_direct, guard=lambda spec: {"safe": True, "reason": spec.series_id})
    return runner, fx, store, redis, clock, design, held


async def _run(runner, seed=3, **kw):
    args = {"guard_series_id": "test.temp", "max_off_run": 2, **kw}
    out = await runner.start(ACTION, "test.watts", 40, 8, 15, seed, 2, **args)
    await runner._task
    return out


def _two_off_in_a_row(seed):
    arms = [b["arm"] for b in design_switchback(T0, 40, 8, seed, 2)["blocks"]]
    return any(a == b == "off" for a, b in zip(arms, arms[1:]))


@pytest.mark.parametrize("seed", [next(s for s in range(99) if _two_off_in_a_row(s)),
                                  next(s for s in range(99) if not _two_off_in_a_row(s))])
def test_hub_would_hold_reads_in_every_minute_of_off_blocks_and_in_no_on_block(seed):
    runner, _, _, _, _, design, held = _world(seed=seed)
    asyncio.run(_run(runner, seed=seed))
    for b in design["blocks"]:
        seen = [(active, why) for t, active, why in held if _ts(b["start"]) <= t < _ts(b["end"])]
        assert len(seen) >= 40 and {a for a, _ in seen} == {b["arm"] == "off"}, (b["index"], b["arm"], set(seen))


def test_the_result_is_stored_once_after_the_ledger_settles_and_carries_its_own_check():
    runner, fx, store, redis, clock, design, _ = _world()
    eid = asyncio.run(_run(runner))["experiment"]["experiment_id"]
    st = runner.status()
    assert st["status"] == "completed" and store.exps[eid]["status"] == "analyzed"
    assert clock() >= _ts(design["blocks"][-1]["end"]) + run_cap.LEDGER_SETTLE
    (row,) = store.effect_rows
    d = row["details"]
    assert row["ci_lo"] <= 20.0 <= row["ci_hi"] and row["ci_lo"] > 0 and d["max_off_run"] == 2
    assert d["estimator"] == run_cap.ESTIMATOR and d["effect_z"] > 2 and d["experiment_ids"] == [eid]
    assert d["manipulation"]["verdict"] == "passed" and sum(d["manipulation"]["starts_off"]) == 1
    assert [a for a, _ in d["manipulation"]["starts_by_block"]] == [b["arm"] for b in design["blocks"]]
    assert "may catch up" in d["summary"]   # not measured, so not said as a fact
    assert "held in 4 of 8 random 40-minute blocks" in d["summary"] and "the hold worked" in d["summary"]
    assert "declares no" not in store.exps[eid]["guard"]["reason"]   # the guard series was read, not the outcome
    again = fx.analyze_experiment(eid)
    assert again["already_stored"] and len(store.effect_rows) == 1
    assert fx.best_effect(ACTION, "test.watts")["effect"] == row["effect"]
    assert not {KEY, LOCK_KEY, ACTIVE_KEY} & set(redis.data)


def test_a_hold_nobody_obeyed_is_stored_but_is_no_answer():
    runner, fx, store, *_ = _world(obeyed=False, effect=0.0)
    asyncio.run(_run(runner))
    (row,) = store.effect_rows
    assert row["details"]["manipulation"]["verdict"] == "not_shown" and not run_cap.usable(row)
    summary = row["details"]["summary"]
    assert "gave no result" in summary[:60] and "says nothing about the cost" in summary and " W" not in summary
    assert row["details"]["effect_z"] is None and row["effect"] is not None   # stored, but never loud
    assert fx.best_effect(ACTION, "test.watts")["claim_kind"] == "none"
    with pytest.raises(CausalError, match="moved no known watts"):   # and no heat is predicted from it
        fx.experiment_watts(row["experiment_id"])


@pytest.mark.parametrize("on, off, verdict", [
    ([1, 7, 2, 6], [0, 0, 0, 0], "passed"),       # uneven mornings are normal: a Welch interval refused this one
    ([4, 4, 4, 4], [1, 0, 1, 0], "passed"), ([4, 4, 4, 4], [3, 4, 5, 3], "not_shown"),
    ([1, 1, 1, 1], [0, 0, 0, 1], "not_shown"), ([0, 0, 0, 0], [0, 0, 0, 0], "not_shown")])
def test_the_hold_worked_when_so_few_held_starts_would_be_rare_by_chance(on, off, verdict):
    blocks, starts, left = design_switchback(T0, 40, 8, 3, 2)["blocks"], [], {"on": list(on), "off": list(off)}
    for b in blocks:
        starts += [_ts(b["start"]) + timedelta(minutes=2 * i) for i in range(left[b["arm"]].pop(0))]
    store = LedgerStore([])
    store.starts = starts
    check = run_cap.start_check(store, run_cap.SUBJECTS[FAMILY], blocks)
    assert check["verdict"] == verdict and (check["starts_on"], check["starts_off"]) == (on, off)


def test_the_part_of_the_summary_orion_sees_first_carries_its_meaning():
    from orion.temporal_self.now import now_label

    for obeyed, says in ((True, " W (95%"), (False, "gave no result")):
        runner, _, store, *_ = _world(obeyed=obeyed)
        asyncio.run(_run(runner))
        assert says in now_label("experiment_result", store.effect_rows[0]["details"]["summary"], None, {})


def test_analyzing_before_the_ledger_settles_is_refused():
    runner, fx, store, _, clock, design, _ = _world()
    eid = asyncio.run(_run(runner))["experiment"]["experiment_id"]
    store.effect_rows.clear()
    clock.t = _ts(design["blocks"][-1]["end"]) + timedelta(minutes=14)
    with pytest.raises(CausalError, match="ledger late"):
        fx.analyze_experiment(eid)


def _slow_guard(runner, clock, seconds, when):
    """The guard answers ``seconds`` of clock time after it was asked, for every ask while ``when()`` holds."""
    async def to_thread(fn, *a):
        if fn is runner._guard and when():
            until = clock() + timedelta(seconds=seconds)
            while (before := clock()) < until:
                for _ in range(5):
                    await asyncio.sleep(0)
                if clock() == before:   # nothing ticks beside this guard: the run is waiting for it
                    clock.t = until
        return fn(*a)
    runner._to_thread = to_thread


def test_a_guard_slower_than_the_key_does_not_end_the_hold():
    """Issue #5831: on 2026-12-23 a guard of up to 161 s let the 90 s key lapse, and the run was lost."""
    runner, _, store, _, clock, design, held = _world()
    _slow_guard(runner, clock, 161, lambda: runner.state is not None)
    asyncio.run(_run(runner))
    assert runner.status()["status"] == "completed" and len(store.effect_rows) == 1
    for b in design["blocks"]:
        seen = {active for t, active, _ in held if _ts(b["start"]) <= t < _ts(b["end"])}
        assert seen == {b["arm"] == "off"}, (b["index"], b["arm"])
    slowest = [json.loads(r["notes"])["guard_slowest_sec"] for r in store.ivs if r["arm"]]
    assert len(slowest) == 8 and all(161 <= s <= 240 for s in slowest)   # judged at the next tick
    # The stored result repeats them in block order: Orion may read that table, but not the block notes.
    by_start = [json.loads(r["notes"])["guard_slowest_sec"] for r in sorted(store.ivs, key=lambda r: r["started_at"]) if r["arm"]]
    assert store.effect_rows[0]["details"]["guard_slowest_sec"] == by_start


@pytest.mark.parametrize("notes", [None, "", "started by hand", "[1]", "{}"])
def test_a_block_logged_without_a_guard_timing_reads_as_none(notes):
    from app.effects import _guard_slowest
    assert _guard_slowest({"notes": notes}) is None


def test_a_block_no_guard_answered_in_says_so():
    runner, _, store, _, clock, design, _ = _world()
    asked = []

    async def to_thread(fn, *a):
        if fn is runner._guard and runner.state is not None:
            asked.append(clock())
            if len(asked) == 1:                       # the first block's only guard outlasts that block
                end = _ts(design["blocks"][0]["end"])
                while clock() <= end:
                    await asyncio.sleep(0)
        return fn(*a)
    runner._to_thread = to_thread
    runner.guard_every = 3600.0
    asyncio.run(_run(runner))
    notes = [json.loads(r["notes"])["guard_slowest_sec"] for r in store.ivs if r["arm"]]
    assert notes[0] is None and notes[1] > 0


@pytest.mark.parametrize("arm", ["off", "on"])
def test_a_guard_that_never_answers_ends_the_run_and_the_hold(arm):
    runner, _, store, redis, clock, design, _ = _world()
    _slow_guard(runner, clock, 10**6, lambda: runner.state is not None and runner.state.arm == arm)
    eid = asyncio.run(_run(runner))["experiment"]["experiment_id"]
    st = runner.status()
    assert st["status"] == "aborted" and "gave no answer in 300 s" in st["abort_reason"]
    first = next(b for b in design["blocks"] if b["arm"] == arm)
    assert clock() <= _ts(first["start"]) + timedelta(seconds=300 + 60)
    assert store.exps[eid]["status"] == "cancelled" and not {KEY, LOCK_KEY, ACTIVE_KEY} & set(redis.data)


def test_heat_ends_the_run_while_a_slow_guard_is_still_running():
    design = _world()[5]
    off = _ts(next(b for b in design["blocks"] if b["arm"] == "off")["start"])
    runner, _, _, redis, clock, *_ = _world(hot_at=off)   # its first hot reading lands inside the guard's 280 s
    _slow_guard(runner, clock, 280, lambda: runner.state is not None and runner.state.arm == "off")
    asyncio.run(_run(runner))
    assert "hot line" in runner.status()["abort_reason"] and KEY not in redis.data
    assert clock() < off + timedelta(seconds=280)


def test_heat_during_an_off_block_clears_the_hold():
    design = _world()[5]
    off = next(b for b in design["blocks"] if b["arm"] == "off")
    runner, _, store, redis, *_ = _world(hot_at=_ts(off["start"]) + timedelta(minutes=10))
    eid = asyncio.run(_run(runner))["experiment"]["experiment_id"]
    assert runner.status()["status"] == "aborted" and store.exps[eid]["status"] == "cancelled"
    assert KEY not in redis.data and not store.effect_rows


@pytest.mark.parametrize("change, status", [({"max_off_run": None}, 422), ({"guard_series_id": None}, None)])
def test_a_run_needs_the_off_limit_and_a_series_with_a_heat_guard(change, status):
    runner, _, store, *_ = _world()
    with pytest.raises(RunnerRefused if status else CausalError):
        asyncio.run(_run(runner, **change))
    assert not store.exps


def test_a_block_longer_than_the_hold_limit_is_refused():
    runner, _, store, *_ = _world()
    with pytest.raises(RunnerRefused, match="outlasts"):
        asyncio.run(runner.start(ACTION, "test.watts", 45, 8, 15, 3, 2, guard_series_id="test.temp", max_off_run=2))
    assert not store.exps


def test_only_families_juniper_approved_can_be_held_here():
    assert set(run_cap.SUBJECTS) == {FAMILY} and run_cap.subject_of("run_cap:aitown.session") is None
    runner, *_ = _world()
    for family in ("aitown.session", "topic_foundry.run"):
        with pytest.raises(CausalError, match="no actuator"):
            asyncio.run(runner.start(f"run_cap:{family}", "test.watts", 40, 8, 15, 3, 2, guard_series_id="test.temp",
                                     max_off_run=2))


def test_the_stored_value_is_what_the_override_schema_expects():
    runner, _, _, redis, *_ = _world()
    seen = []
    real = redis.set

    async def spy(k, v, **kw):
        if k == KEY:
            seen.append((json.loads(v), kw.get("ex")))
        return await real(k, v, **kw)

    redis.set = spy
    asyncio.run(_run(runner))
    assert seen and all(ex == 120 for _, ex in seen)
    per_block = {}
    for v, _ in seen:
        per_block.setdefault(v["block_index"], set()).add(v["set_at"])
    assert len(per_block) == 4 and all(len(s) == 1 for s in per_block.values())   # set_at never moves in a block
