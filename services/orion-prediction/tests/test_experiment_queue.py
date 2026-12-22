"""The experiment queue (app/experiment_queue.py): what it starts, when it stays quiet, and that a no is final."""
from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

from app import run_cap
from app.causal import CausalError
from app.experiment_queue import DAY_KEY, ExperimentQueue, QueueConfig, load_config
from app.experiment_runner import LOCK_KEY, TOWN_HOLD_SCHEDULE_KEY, RunnerRefused, _ts
from app.series import load_registry
from tests.test_engine import fast_zoo  # noqa: F401  (fixture)
from tests.test_experiment_runner import _direct
from tests.test_run_cap_experiment import ACTION, KEY, _run, _world

ROOT = Path(__file__).resolve().parents[3]
FILE = ROOT / "config/prediction/experiment_queue.v1.yaml"


def _cfg(**top):
    # The test clock starts at 00:01 UTC: a UTC window around it.
    cand = {"action": ACTION, "series_id": "test.watts", "block_min": 40, "n_blocks": 8, "burn_in_min": 15,
            "max_off_run": 2, "start_window": ["00:00", "00:40"], "daily_load_slot_seconds": 1000, "precision": 20, "max_runs": 30,
            **top.pop("cand", {})}
    return QueueConfig.model_validate({"version": 1, "timezone": "UTC", "max_per_day": 2, "tick_sec": 60,
                                       "guard_series_id": "test.temp", "max_result_age_days": 90,
                                       "misses_before_wait": 3, "wait_days": 7, "candidates": [cand], **top})


class Market:
    def __init__(self, *answers):
        self.answers, self.wants, self.released, self.refused_late = list(answers), [], [], None

    def bid(self, want):
        self.wants.append(want)
        a = self.answers.pop(0) if self.answers else "funded"
        if a is None:
            return None
        outcome, reason = ("funded", "net_positive") if a == "funded" else ("deferred", a)
        return SimpleNamespace(outcome=outcome, reason=reason)

    def release(self, want_id):
        self.released.append(want_id)


def _queue(*answers, cfg=None, resting=frozenset(), guard=True, **world):
    runner, fx, store, redis, clock, *_ = _world(**world)
    real_start = runner.start   # the queue draws a random seed; the world's read starts are laid out for seed 3

    async def start(action, series_id, block_min, n_blocks, burn_in_min, seed=None, *a, **k):
        return await real_start(action, series_id, block_min, n_blocks, burn_in_min, 3 if seed is None else seed, *a, **k)

    runner.start = start
    store.experiments = lambda status=None, limit=500, action=None, series_id=None: sorted(
        (e for e in store.exps.values() if status in (None, e["status"]) and action in (None, e["action"])
         and series_id in (None, e["series_id"])), key=lambda e: e["created_at"], reverse=True)[:limit]
    fx.guard = lambda spec: {"safe": guard, "reason": "ok" if guard else "too likely to overheat"}
    m = Market(*answers)
    store.want_refusal = lambda want_id, no_answer: m.refused_late if m.refused_late not in no_answer else None
    q = ExperimentQueue(fx, runner, redis, cfg or _cfg(), bid=m.bid, release=m.release, resting=lambda: resting,
                        to_thread=_direct)
    return q, m, runner, store, redis, clock


def _past(store, clock, days, usable=True, half=30.0, effect=40.0, status="analyzed", block_min=40):
    at, eid = clock() - timedelta(days=days), f"old-{days}"
    store.exps[eid] = {"experiment_id": eid, "action": ACTION, "series_id": "test.watts", "created_at": at,
                       "status": status, "burn_in_min": 15,
                       "design": {"n_blocks": 8, "blocks": [], "block_min": block_min, "max_off_run": 2}}
    if usable:
        store.effect_rows.append({"action": ACTION, "series_id": "test.watts", "experiment_id": eid, "effect": effect,
                                  "ci_lo": effect - half, "ci_hi": effect + half, "p_value": 0.1, "n": 8,
                                  "estimate_id": f"r{days}", "claim_kind": "experimental_effect", "created_at": at,
                                  "details": {"estimator": run_cap.ESTIMATOR, "manipulation": {"verdict": "passed"},
                                              "se": half / stats.t.ppf(0.975, 6), "dof": 6.0,
                                              "shape": run_cap.shape(block_min, 15, 2)}})


def test_a_funded_run_starts_finishes_and_gives_its_reservation_back():
    q, m, runner, store, redis, clock = _queue("funded")

    async def go():
        assert await q.tick() == f"started {ACTION}"
        assert await q.tick() == "an experiment is running" and not m.released
        await runner._task
        await q.tick()
        clock.t = clock.t.replace(hour=0, minute=10)   # the same morning again: not twice in a day
        return await q.tick()

    assert "ran today" in asyncio.run(go())
    (exp,) = store.exps.values()
    assert exp["status"] == "analyzed" and len(store.effect_rows) == 1 and exp["design"]["max_off_run"] == 2
    assert run_cap.usable(store.effect_rows[0]) and q.rank(clock())[0]["result"]["runs"] == 1
    (want,) = m.wants
    assert want.family == "prediction.experiment" and m.released == [want.want_id] and KEY not in redis.data


@pytest.mark.parametrize("world, tick_says", [
    ({"guard": False}, "heat guard says no"), ({"resting": frozenset({"c"})}, "c is resting"),
    ({"cfg": _cfg(cand={"start_window": ["05:00", "06:00"]})}, "outside every start window")])
def test_it_does_not_even_ask_when_it_could_not_run(world, tick_says):
    q, m, _, store, *_ = _queue(**world)
    assert tick_says in asyncio.run(q.tick()) and not m.wants and not store.exps


@pytest.mark.parametrize("key", [TOWN_HOLD_SCHEDULE_KEY, LOCK_KEY])
def test_it_stays_out_of_the_way_of_another_experiment(key):
    q, m, _, _, redis, _ = _queue()
    asyncio.run(redis.set(key, "x"))
    assert "another experiment" in asyncio.run(q.tick()) and not m.wants


def test_a_no_ends_the_day_even_after_a_restart_and_the_next_day_asks_again():
    q, m, runner, store, redis, clock = _queue("price", "price")

    async def go():
        assert "not funded (price)" in await q.tick()
        q2 = ExperimentQueue(q.effects, runner, redis, q.cfg, bid=m.bid, release=m.release, to_thread=_direct)
        clock.t += timedelta(minutes=5)
        assert "no more today" in await q2.tick() and len(m.wants) == 1
        clock.t += timedelta(days=1, minutes=-5)
        await q2.tick()

    asyncio.run(go())
    assert len(m.wants) == 2 and not store.exps and DAY_KEY in redis.data


def test_no_answer_is_asked_again_with_the_same_want():
    q, m, runner, store, *_ = _queue(None, "physiology_unavailable", "funded")

    async def go():
        notes = [await q.tick() for _ in range(3)]
        await runner.shutdown("test over")
        return notes

    notes = asyncio.run(go())
    assert "no answer" in notes[0] and "no answer" in notes[1] and notes[2].startswith("started")
    assert len({w.want_id for w in m.wants}) == 1


def test_a_funded_run_that_cannot_start_releases_and_ends_the_day():
    q, m, runner, *_ = _queue("funded")

    async def refuse(*a, **k):
        raise RunnerRefused(409, "another runner holds the lock")

    runner.start = refuse
    assert "could not start" in asyncio.run(q.tick()) and m.released == [m.wants[0].want_id]


def test_two_rows_today_are_the_whole_day_whoever_made_them():
    q, m, _, store, _, clock = _queue()
    for i in range(2):
        store.exps[str(i)] = {"experiment_id": str(i), "action": "vision.focus:walkway", "series_id": "test.temp",
                              "created_at": clock(), "status": "cancelled", "design": {}}
    assert "2 experiments today already" in asyncio.run(q.tick()) and not m.wants


def test_it_stops_when_the_runs_together_are_good_enough():
    q, m, _, store, _, clock = _queue()
    for d in (1, 2):
        _past(store, clock, d, half=35.0)         # two of +-35 pool to +-22: not there yet
    (r,) = q.rank(clock())
    assert r["skip"] is None and r["result"]["half_width"] == pytest.approx(22.0, abs=0.1) and r["uncertainty"] < 0.6
    _past(store, clock, 3, half=35.0)             # three pool to +-17
    assert "known well enough" in q.rank(clock())[0]["skip"]
    assert q.rank(clock() + timedelta(days=100))[0]["uncertainty"] == 1.0
    best = q.effects.best_effect(ACTION, "test.watts")
    assert best["n"] == 3 and best["effect"] == pytest.approx(40) and best["ci_hi"] == pytest.approx(57.35, abs=0.1)
    assert "with reading running as normal, test.watts is +40.0" in best["summary"]


def test_one_quiet_morning_cannot_close_the_question():
    q, _, _, store, _, clock = _queue()
    for d in (1, 2):
        _past(store, clock, d, half=5.0)
        assert q.rank(clock())[0]["ends"] is None and q.rank(clock())[0]["skip"] is None
    _past(store, clock, 3, half=5.0)
    assert q.rank(clock())[0]["ends"] == "answered"


def test_a_series_ends_with_one_answer_for_orion_and_stays_closed():
    from orion.temporal_self.sources import experiment_result

    q, m, _, store, _, clock = _queue()
    for d in (1, 2, 3):
        _past(store, clock, d, half=35.0)
    asyncio.run(q.tick())
    asyncio.run(q.tick())
    (row,) = [r for r in store.effect_rows if r["details"]["estimator"] == run_cap.ESTIMATOR_ANSWER]
    told = experiment_result({"estimate_id": "a", **row})
    assert told.label == row["details"]["summary"] and "finished after 3 usable mornings: test.watts was +40.0" in told.label
    assert told.payload["effect"] == pytest.approx(40) and told.payload["effect_z"] > 2 and len(told.related_refs) == 3
    assert not m.wants and q.effects.best_effect(ACTION, "test.watts")["n"] == 3   # the answer is not a fourth run
    old = clock() + timedelta(days=100)
    assert "closed (answered)" in q.rank(old)[0]["skip"] and q.rank(old)[0]["ends"] is None
    q.cfg = _cfg(cand={"precision": 10})          # a finer question in the reviewed file is a new one
    assert q.rank(clock())[0]["skip"] is None
    q.cfg = _cfg(cand={"precision": 25})
    assert "closed" in q.rank(clock())[0]["skip"]


@pytest.mark.parametrize("usable, says", [(True, "no clear change"), (False, "no morning showed")])
def test_a_series_that_never_gets_precise_stops_and_says_so(usable, says):
    from orion.temporal_self.sources import experiment_result

    q, m, _, store, _, clock = _queue(cfg=_cfg(cand={"max_runs": 4}, misses_before_wait=9))
    for d in (0, 1, 2, 3):
        _past(store, clock, d, usable=usable, half=300.0)
    asyncio.run(q.tick())
    assert not [r for r in store.effect_rows if r["details"]["estimator"] == run_cap.ESTIMATOR_ANSWER]   # today's may be late
    clock.t += timedelta(days=1)
    asyncio.run(q.tick())
    asyncio.run(q.tick())
    (row,) = [r for r in store.effect_rows if r["details"]["estimator"] == run_cap.ESTIMATOR_ANSWER]
    told = experiment_result({"estimate_id": "a", **row})
    assert "stopped after 4 tries" in told.label and says in told.label and told.label == row["details"]["summary"]
    assert (told.payload["effect_z"] is None) == (not usable) and not m.wants
    assert "closed (stopped)" in q.rank(clock())[0]["skip"]
    q.cfg = _cfg(cand={"max_runs": 8}, misses_before_wait=9)
    assert q.rank(clock())[0]["skip"] is None


def test_the_longest_final_answer_fits_what_orion_sees():
    known = {"effect": -123.4, "se": 60.0, "ci_lo": -223.4, "ci_hi": 123.4, "runs": 30, "half_width": 123.4}
    for k in (None, known, {**known, "ci_hi": -23.4}):
        for answered in ((False,) if k is None else (True, False)):
            for old in (0, 29):
                row = run_cap.answer_row("run_cap:hub.world_pulse_read", "circe.gpu_watts_total", "W", k, [],
                                         answered=answered, tries=30, too_old=old, shape={}, precision=20, max_runs=30)
                said = row["details"]["summary"]
                assert len(said) <= 200, (len(said), said)
                assert ("too old" in said) == bool(old) and ("may catch up" in said) == (k is not None and k["ci_hi"] < 0)


def _answers(store):
    return [r for r in store.effect_rows if r["details"]["estimator"] == run_cap.ESTIMATOR_ANSWER]


@pytest.mark.parametrize("young, says", [(0, "every usable morning (4) is too old"), (1, "Left out: 3 too old")])
def test_a_stop_never_says_no_morning_worked_when_some_only_grew_old(young, says):
    q, _, _, store, _, clock = _queue(cfg=_cfg(cand={"max_runs": 4}))
    for d in ([5] if young else [101]) + [102, 103, 104]:
        _past(store, clock, d, half=300.0)
    asyncio.run(q.tick())
    (row,) = _answers(store)
    said = row["details"]["summary"]
    assert says in said and "no morning showed" not in said and row["details"]["too_old"] == 4 - young


def test_too_few_usable_mornings_is_not_called_imprecise():
    q, _, _, store, _, clock = _queue(cfg=_cfg(cand={"max_runs": 3}))
    for d in (1, 2, 3):
        _past(store, clock, d, half=5.0, usable=d != 3)
    asyncio.run(q.tick())
    assert "(2 usable, too few)" in _answers(store)[0]["details"]["summary"]
    with pytest.raises(ValueError):
        _cfg(cand={"max_runs": 2})   # could never be answered


def test_a_stop_waits_while_the_last_try_can_still_be_analyzed():
    q, _, _, store, _, clock = _queue(cfg=_cfg(cand={"max_runs": 3}))
    for d in (1, 2, 3):
        _past(store, clock, d, usable=d != 1, status="designed" if d == 1 else "analyzed")
    last = store.exps["old-1"]
    last["design"].update(n_blocks=1, blocks=[{"end": last["created_at"].isoformat()}])
    store.interventions = lambda **k: [{"arm": "on"}]

    def fails(eid):
        raise RuntimeError("the database is away")

    q.effects.analyze_experiment = fails
    asyncio.run(q.tick())
    assert q._left_over(clock()) == ["old-1"] and not _answers(store)
    clock.t += timedelta(days=2)          # past FINISH_WITHIN it will never come
    asyncio.run(q.tick())
    assert _answers(store)[0]["details"]["outcome"] == "stopped"


def test_two_writers_give_the_answer_one_id():
    def ended(**cand):
        q, _, _, store, _, clock = _queue(cfg=_cfg(cand=cand))
        for d in (1, 2, 3):
            _past(store, clock, d, half=35.0)
        asyncio.run(q.tick())
        return _answers(store)[0]["estimate_id"]

    assert ended() == ended() != ended(precision=25)


def test_a_changed_question_after_a_stop_opens_only_when_that_can_help():
    def after(n, **cand):
        q.cfg = _cfg(cand={"max_runs": 4, **cand}, misses_before_wait=9)
        asyncio.run(q.tick())
        assert len(_answers(store)) == n and not m.wants
        return q.rank(clock())[0]["skip"]

    q, m, _, store, _, clock = _queue()
    for d in (1, 2, 3, 4):
        _past(store, clock, d, half=84.0)          # four of +-84 pool to about +-36
    assert "closed (stopped)" in after(1)
    clock.t += timedelta(minutes=1)
    assert "closed (stopped)" in after(1, precision=5)
    assert "most allowed" in after(1, precision=30)     # still not enough, and no new run: nothing to tell
    assert "closed (answered)" in after(2, precision=60)
    assert "closed (stopped)" in after(2, precision=10)


def test_a_finer_question_after_an_answer_needs_a_new_run_before_it_ends():
    q, m, _, store, _, clock = _queue(cfg=_cfg(cand={"max_runs": 3}))
    for d in (1, 2, 3):
        _past(store, clock, d, half=35.0)
    asyncio.run(q.tick())
    clock.t += timedelta(minutes=1)
    q.cfg = _cfg(cand={"max_runs": 3, "precision": 5})
    asyncio.run(q.tick())
    assert len(_answers(store)) == 1 and "most allowed" in q.rank(clock())[0]["skip"] and not m.wants


def test_only_runs_of_this_block_shape_count_as_tries_and_only_its_answer_closes():
    q, _, _, store, _, clock = _queue(cfg=_cfg(cand={"max_runs": 3}))
    for d in (1, 2, 3):
        _past(store, clock, d, half=300.0, block_min=60)
    assert q.rank(clock())[0]["tries"] == 0 and q.rank(clock())[0]["ends"] is None
    q.cfg = _cfg(cand={"max_runs": 3, "block_min": 60})
    asyncio.run(q.tick())
    assert "closed" in q.rank(clock())[0]["skip"]
    q.cfg = _cfg(cand={"max_runs": 3})
    assert "closed" not in str(q.rank(clock())[0]["skip"])


def test_other_experiments_do_not_push_old_tries_out_of_the_count():
    q, _, _, store, _, clock = _queue()
    for d in range(10, 15):
        _past(store, clock, d, usable=False)
    for i in range(250):
        store.exps[f"v{i}"] = {"experiment_id": f"v{i}", "action": "vision.focus:walkway", "series_id": "test.temp",
                               "created_at": clock() - timedelta(days=2, minutes=i), "status": "analyzed", "design": {}}
    assert q.rank(clock())[0]["tries"] == 5


def test_the_final_answer_links_every_morning_and_its_loudness_matches_its_interval():
    from orion.temporal_self.sources import experiment_result

    q, _, _, store, _, clock = _queue()
    for d in range(1, 15):
        _past(store, clock, d, half=10.0, effect=40.0 + (30 if d % 2 else -30))   # the runs differ more than their noise
    asyncio.run(q.tick())
    (row,) = _answers(store)
    told = experiment_result(row)
    assert len(told.related_refs) == 14 and told.payload["outcome"] == "answered" and told.payload["tries"] == 14
    half = (row["ci_hi"] - row["ci_lo"]) / 2
    assert told.payload["effect_z"] == pytest.approx(40 / (half / stats.t.ppf(0.975, 13)))


def test_runs_that_disagree_or_had_another_block_shape_do_not_count_as_a_good_answer():
    q, _, _, store, _, clock = _queue()
    for d, effect in ((1, -20.0), (2, 40.0), (3, 100.0)):
        _past(store, clock, d, half=5.0, effect=effect)
    r = q.rank(clock())[0]                        # each run is sure of itself; together they are not
    assert r["skip"] is None and r["result"]["half_width"] == pytest.approx(stats.t.ppf(0.975, 2) * 60 / 3 ** 0.5)
    q, _, _, store, _, clock = _queue()
    for d in (2, 3, 4):
        _past(store, clock, d, half=5.0, block_min=60)
    r = q.rank(clock())[0]
    assert r["skip"] is None and r["result"] is None and r["misses_in_a_row"] == 0
    _past(store, clock, 1, effect=7.0)
    assert q.effects.best_effect(ACTION, "test.watts")["n"] == 1


def test_the_pooled_interval_misses_the_truth_about_one_time_in_twenty_at_most():
    rng, miss, n = np.random.default_rng(5), 0, 1500
    for _ in range(n):
        x = rng.normal(0, 50, (12, 8))
        va, vb = x[:, :4].var(1, ddof=1) / 4, x[:, 4:].var(1, ddof=1) / 4
        rows = [{"effect": e, "details": {"se": s, "dof": d}} for e, s, d in zip(
            x[:, :4].mean(1) - x[:, 4:].mean(1), np.sqrt(va + vb), (va + vb) ** 2 / (va ** 2 / 3 + vb ** 2 / 3))]
        p = run_cap.pooled(rows)
        miss += not p["ci_lo"] <= 0 <= p["ci_hi"]
    assert miss / n < 0.05                        # weighting by each run's own precision missed 8% here


def test_a_no_is_kept_when_redis_cannot_save_it():
    q, m, _, store, redis, clock = _queue("price", "funded")
    real, down = redis.set, [True]

    async def flaky(key, *a, **k):
        if key == DAY_KEY and down[0]:
            raise ConnectionError("down")
        return await real(key, *a, **k)

    redis.set = flaky

    async def go():
        assert "not funded (price)" in await q.tick()
        clock.t += timedelta(minutes=2)
        assert "no more today" in await q.tick() and DAY_KEY not in redis.data
        down[0] = False
        assert "no more today" in await q.tick()

    asyncio.run(go())
    assert len(m.wants) == 1 and not store.exps and DAY_KEY in redis.data


def test_a_no_that_came_after_our_call_gave_up_is_still_a_no():
    q, m, _, store, redis, clock = _queue(None, "funded")

    async def go():
        assert "no answer" in await q.tick()
        m.refused_late = "price"                  # the ledger has it now
        clock.t += timedelta(minutes=2)
        return await q.tick()

    assert "not funded (price)" in asyncio.run(go())
    assert len(m.wants) == 1 and not store.exps and DAY_KEY in redis.data


def test_an_unreadable_ledger_asks_for_nothing():
    q, m, _, store, *_ = _queue()

    def broken(*a):
        raise ConnectionError("down")

    store.want_refusal = broken
    with pytest.raises(ConnectionError):
        asyncio.run(q.tick())
    assert not m.wants and not store.exps


@pytest.mark.parametrize("breaks", ["starts", "insert_effect", "set_experiment_status"])
def test_a_finished_run_gets_its_one_result_after_a_database_error(breaks):
    q, m, runner, store, _, clock = _queue()
    name = "act_starts" if breaks == "starts" else breaks
    real, fails = getattr(store, name), [2]       # the runner's own try, then the queue's first

    def flaky(*a, **k):
        if fails[0]:
            fails[0] -= 1
            raise ConnectionError("down")
        return real(*a, **k)

    async def go():
        await _run_with_break()
        for _ in range(4):
            clock.t += timedelta(minutes=2)
            await q.tick()

    async def _run_with_break():
        setattr(store, name, flaky)
        await _run(runner)

    asyncio.run(go())
    (exp,) = store.exps.values()
    assert exp["status"] == "analyzed" and len(store.effect_rows) == 1 and not m.wants and fails == [0]


def test_an_abort_while_waiting_for_the_ledger_still_gets_a_result():
    q, _, runner, store, _, clock = _queue()

    async def go():
        settle = runner._settle

        async def aborted(until):
            raise asyncio.CancelledError

        runner._settle = aborted
        with pytest.raises(asyncio.CancelledError):
            await _run(runner)
        runner._settle = settle
        await q.tick()
        assert not store.effect_rows              # the ledger has not settled yet
        clock.t += timedelta(minutes=16)
        await q.tick()

    asyncio.run(go())
    (exp,) = store.exps.values()
    assert exp["status"] == "analyzed" and len(store.effect_rows) == 1


def test_a_cancel_during_the_wait_is_not_swallowed():
    _, _, runner, _, redis, clock = _queue()

    async def cancelled(*a, **k):
        raise asyncio.CancelledError

    redis.eval, runner.state = cancelled, SimpleNamespace(experiment_id="e")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runner._settle(clock() + timedelta(minutes=15)))


def test_three_runs_with_nothing_usable_wait_a_week():
    q, _, _, store, _, clock = _queue()
    for d in (1, 2):
        _past(store, clock, d, usable=False, status="cancelled")
    assert q.rank(clock())[0]["skip"] is None
    _past(store, clock, 3, usable=False)
    assert "3 runs in a row" in q.rank(clock())[0]["skip"]
    assert q.rank(clock() + timedelta(days=6))[0]["skip"] is None   # 7 days after the newest one


def test_a_run_a_restart_left_waiting_for_the_ledger_is_analyzed_once():
    q, m, runner, store, redis, clock = _queue()

    async def go():
        await _run(runner)
        (exp,) = store.exps.values()
        store.effect_rows.clear()
        exp["status"] = "designed"                # as a restart in the 15-minute wait leaves it
        end = _ts(exp["design"]["blocks"][-1]["end"])
        clock.t = end + timedelta(minutes=5)
        await q.tick()
        assert not store.effect_rows
        clock.t = end + timedelta(minutes=16)
        await q.tick()
        await q.tick()
        return exp

    exp = asyncio.run(go())
    assert exp["status"] == "analyzed" and len(store.effect_rows) == 1 and not m.wants


def test_stopping_the_service_gives_the_reservation_back():
    q, m, runner, *_ = _queue("funded")

    async def go():
        await q.tick()
        await q.stop()
        await runner.shutdown("service shutting down")

    asyncio.run(go())
    assert m.released == [m.wants[0].want_id]


def test_the_shipped_file_is_what_juniper_approved():
    cfg = load_config(FILE)
    assert cfg.max_per_day <= 2 and {c.action for c in cfg.candidates} == {"run_cap:hub.world_pulse_read"}
    reg = load_registry(ROOT / "config/prediction/series.v1.yaml")
    assert reg.get(cfg.guard_series_id).threshold("experiment_guard") is not None
    for c in cfg.candidates:
        assert "causal-effects" in reg.get(c.series_id).consumers


@pytest.mark.parametrize("change, why", [
    ({"max_per_day": 3}, "less than or equal to 2"), ({"cand": {"action": "run_cap:topic_foundry.run"}}, "not approved"),
    ({"cand": {"action": "run_cap:aitown.session"}}, "not approved"), ({"cand": {"start_window": [370, 410]}}, "quoted")])
def test_the_file_cannot_widen_what_was_approved(change, why):
    with pytest.raises(ValueError, match=why):
        _cfg(**change)


def test_the_experiment_family_names_no_lane_so_a_full_lane_can_never_cost_a_morning():
    """bind_verdict lets a capacity deferral go ahead; the queue ends the day on any deferral. That is only right
    while the family has no lane to be full."""
    import yaml

    families = yaml.safe_load((ROOT / "config/physiology/families.yaml").read_text(encoding="utf-8"))["families"]
    assert families["prediction.experiment"]["lanes"] == []


def test_an_unknown_series_stops_the_queue_at_boot():
    with pytest.raises(CausalError):
        _queue(cfg=_cfg(cand={"series_id": "nope"}))
