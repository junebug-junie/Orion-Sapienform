"""Switchback experiment runner: Orion performs an action on a randomised schedule and measures it.

Two actuators. ``run_cap:<family>`` (``RunCapHold``; families in app/run_cap.py) holds one family's new starts during
OFF blocks: Redis key ``orion:physiology:run_cap:<family>``, same TTL and refresh. Its heat guard reads the cabinet
while its outcome is another series. app/experiment_queue.py starts these.

``vision.focus:<stream_id>`` (``VisionFocus``): during an ON block the runner holds Redis
key ``orion:vision:experiment:<stream_id> = on`` (with a short TTL it refreshes every tick); the
vision frame router reads it and forces that stream's triggered tier (more frames to the GPU,
captions on detections). During an OFF block the key is absent: normal operation. So the
experiment only ever ADDS focus; it never removes perception.

Lifecycle (POST /experiments/run):
  guard must pass -> take the runner lock -> design via Effects.design_experiment -> for each block:
  wait for its start, (ON) re-check the guard and set the key, keep the key + lock fresh, watch the
  cabinet reading and the guard, (ON) clear the key, log the block via Effects.log_intervention with
  arm + experiment_id and the router's dispatch counts -> analyze_experiment + manipulation check.

Safety:
  * Heat: any raw cabinet reading >= the experiment_guard line (thermal_gate.hot), a missing
    reading, or a failed guard check aborts: key cleared, abort row logged (arm NULL, so the
    analysis ignores it), experiment status -> cancelled.
  * Slow guard: the guard is a forecast build and can take minutes on a busy host. It runs beside the
    ticks, so the key, the lock and the raw heat reading stay fresh meanwhile (issue #5831). It must still
    answer in time: within the key's TTL while the held arm adds load, else within one guard interval.
  * Dead runner: the key's TTL (PREDICTION_EXPERIMENT_OVERRIDE_TTL_SEC) expires on its own; the
    router also ignores an "on" key that has no TTL.
  * Double run: one task per process plus a Redis lock (SET NX EX, refreshed every tick).
  * Restart: ``recover()`` at boot marks any experiment this runner left half-done as cancelled
    (with an abort row) and deletes its key. A run is never resumed.

Spec: docs/superpowers/specs/2026-10-15-orion-prediction-service-design.md (switchback experiments).
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

import pandas as pd

from orion.schemas.physiology_run_cap import RunCapOverrideV1, run_cap_key

from app.causal import CausalError, analyze_switchback
from app.frame import to_grain
from app.run_cap import KNOB, LEDGER_SETTLE, Subject, subject_of
from app.series import SeriesSpec, Source

logger = logging.getLogger("orion-prediction.experiment_runner")

RUNNER_SOURCE = "orion-prediction.experiment-runner"
LOCK_KEY = "orion:prediction:experiment:runner"
# The run in flight, NO TTL: survives any crash so boot-time recover() always finds it. Deleted only
# once the run has ended and its status is final (completed / cancelled).
ACTIVE_KEY = "orion:prediction:experiment:active"
MAX_START_LAG = timedelta(minutes=2)   # a held block that starts later than this is aborted, not mislabelled
# Compare-and-set on the lock: only the owner may refresh or release it.
LUA_REFRESH = ("if redis.call('get', KEYS[1]) == ARGV[1] then "
               "return redis.call('set', KEYS[1], ARGV[1], 'EX', ARGV[2]) else return nil end")
LUA_RELEASE = ("if redis.call('get', KEYS[1]) == ARGV[1] then "
               "return redis.call('del', KEYS[1]) else return 0 end")
OVERRIDE_PREFIX = "orion:vision:experiment:"   # read by orion-vision-frame-router app/expectation.py
ACTION_RE = re.compile(r"^vision\.focus:([a-z0-9_-]{1,40})$")
RUN_CAP_RE = re.compile(r"^run_cap:([a-z0-9_.-]{1,120})$")   # app/town_hold.py (Family C Experiment 1)
# The town-hold run's schedule (app/town_hold.py). Defined here so this module never imports town_hold: a
# vision.focus run is refused while a town-hold run is scheduled (two experiments would confound each other).
TOWN_HOLD_SCHEDULE_KEY = "orion:prediction:experiment:town_hold:schedule"
READING_MAX_AGE = timedelta(minutes=10)
ALIGN_MIN = 5   # blocks start on a 5-min grain boundary so buckets never straddle two arms

# Manipulation check: did an ON block actually load the machines? GPU watts is not in the series
# registry (no forecast consumer), so it is read ad hoc from the same biometrics table.
GPU_SPEC = SeriesSpec(series_id="athena.gpu_watts_total", role="covariate",
                      source=Source(kind="biometrics", node="athena", key="gpu_watts_total"), unit="W",
                      grain_min=5, agg="mean", max_fill_min=15, consumers=("experiment-manipulation-check",))
REGISTRY_CHECKS = ("athena.chassis_watts", "circe.chassis_watts")   # captions run on circe's VL lane


class RunnerRefused(Exception):
    def __init__(self, status: int, detail: Any):
        super().__init__(str(detail))
        self.status, self.detail = status, detail


class _Abort(Exception):
    pass


def override_key(stream_id: str) -> str:
    return f"{OVERRIDE_PREFIX}{stream_id}"


def override_key_for(action: str) -> str:
    """The Redis key an action's ON (vision.focus) or OFF (run_cap) arm holds. CausalError for any other."""
    m = RUN_CAP_RE.match(action or "")
    if m:
        return run_cap_key(m.group(1))
    return override_key(stream_of(action))


def stream_of(action: str) -> str:
    m = ACTION_RE.match(action or "")
    if not m:
        raise CausalError(f"no actuator for {action!r}; the runner performs vision.focus:<stream_id> "
                          "and the run caps in app/run_cap.py")
    return m.group(1)


def _ceil_to(ts: datetime, minutes: int) -> datetime:
    step = minutes * 60
    return datetime.fromtimestamp(math.ceil(ts.timestamp() / step) * step, tz=timezone.utc)


def _ts(v: Any) -> datetime:
    return pd.Timestamp(v).to_pydatetime()


class RouterProbe:
    """GET <router>/healthz. Returns None on any failure: a missing probe is recorded, never fatal."""

    def __init__(self, url: str, timeout: float = 3.0):
        self.url, self.timeout = url.rstrip("/"), timeout

    def snapshot(self, stream_id: str) -> dict | None:
        try:
            with urllib.request.urlopen(f"{self.url}/healthz", timeout=self.timeout) as r:
                body = json.loads(r.read())
        except Exception as exc:  # noqa: BLE001
            logger.warning("router_probe_failed %s: %s", type(exc).__name__, exc)
            return None
        return {"tier_counts": dict((body.get("dispatch_tier_counts") or {}).get(stream_id) or {}),
                "override_active": stream_id in (body.get("experiment_override_streams") or []),
                "override_enabled": body.get("experiment_override_enabled")}


def _delta(a: dict | None, b: dict | None) -> dict | None:
    if a is None or b is None:
        return None
    ca, cb = a["tier_counts"], b["tier_counts"]
    return {k: cb.get(k, 0) - ca.get(k, 0) for k in set(ca) | set(cb) if cb.get(k, 0) - ca.get(k, 0)}


class VisionFocus:
    """``vision.focus:<stream_id>``: ON blocks hold the key, OFF is normal operation."""

    held_arm = "on"
    adds_load = True   # holding it heats the cabinet, so a guard that is slow to answer ends the run sooner
    bridge = False   # clear the key between two held blocks

    def __init__(self, stream_id: str, probe: Any):
        self.stream_id, self.probe, self.key = stream_id, probe, override_key(stream_id)

    def precheck(self, block_min: int, max_off_run: int | None) -> None:
        snap = self.probe.snapshot(self.stream_id)
        if snap is not None and not snap["tier_counts"]:
            raise RunnerRefused(422, f"the vision router has dispatched nothing for stream {self.stream_id!r} since boot; "
                                     "check the stream id (an unknown stream would make every ON block a no-op)")

    def value(self, experiment_id: str, index: int, set_at: datetime, now: datetime, ttl: int) -> str:
        return "on"

    def snapshot(self) -> dict | None:
        return self.probe.snapshot(self.stream_id)

    def notes(self, before: dict | None, after: dict | None) -> dict:
        return {"stream_id": self.stream_id, "router_dispatch_delta": _delta(before, after),
                "router_override_active_at_end": after["override_active"] if after else None}

    def block_failure(self, block: dict, notes: dict) -> str | None:
        delta = notes["router_dispatch_delta"]
        if block["arm"] == "on" and delta is not None and not delta.get("triggered:experiment"):
            return (f"ON block {block['index']} produced no triggered:experiment dispatches; "
                    "the override is not taking effect")
        return None


class RunCapHold:
    """``run_cap:<family>``: OFF blocks hold the family's new starts, ON is normal operation. Whether the hold worked is
    read from the act ledger after the run (app/run_cap.py ``start_check``): its rows arrive too late to judge a block
    as it ends."""

    held_arm = "off"
    adds_load = False   # holding it only takes work away
    bridge = True    # keep holding between two OFF blocks, or a start slips in while the next one is set up
    stream_id = ""

    def __init__(self, subject: Subject):
        self.subject, self.key = subject, run_cap_key(subject.family)

    def precheck(self, block_min: int, max_off_run: int | None) -> None:
        from orion.physiology.run_cap_override import load_bounds

        bound = load_bounds().get(self.subject.family)
        if bound is None or bound.knob != KNOB or True not in bound.allowed:
            raise RunnerRefused(422, f"config/physiology/run_cap_overrides.yaml does not let a run hold {self.subject.family}")
        if timedelta(minutes=block_min) + MAX_START_LAG > timedelta(seconds=bound.max_hold_s):
            raise RunnerRefused(422, f"a {block_min} min block outlasts the {bound.max_hold_s:g} s hold limit")
        if max_off_run is None:
            raise RunnerRefused(422, "a run-cap experiment needs max_off_run")

    def value(self, experiment_id: str, index: int, set_at: datetime, now: datetime, ttl: int) -> str:
        return RunCapOverrideV1(family=self.subject.family, knob=KNOB, value=True, experiment_id=experiment_id,
                                block_index=index, phase="block", set_at=set_at,
                                expires_at=now + timedelta(seconds=ttl), writer=RUNNER_SOURCE).model_dump_json()

    def snapshot(self) -> None:
        return None

    def notes(self, before: None, after: None) -> dict:
        return {}

    def block_failure(self, block: dict, notes: dict) -> str | None:
        return None


@dataclass
class _Held:
    """The key a held block keeps alive. ``set_at`` is the block's start and never moves."""
    index: int
    set_at: datetime


@dataclass
class RunState:
    experiment_id: str
    action: str
    stream_id: str
    series_id: str
    status: str = "running"        # running | completed | aborted
    block_index: int | None = None
    arm: str | None = None
    started_at: str | None = None
    abort_reason: str | None = None
    last_reading: float | None = None
    last_guard: dict | None = None
    guard_slowest_sec: float | None = None   # the longest guard judged since the last block was logged
    blocks_logged: int = 0
    n_blocks: int = 0
    result: dict | None = None
    notes: list[str] = field(default_factory=list)


class ExperimentRunner:
    def __init__(self, effects: Any, redis: Any, probe: Any, *, override_ttl_sec: float = 90,
                 tick_sec: float = 30, guard_every_sec: float = 300, lock_ttl_sec: float = 180,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 to_thread: Callable[..., Awaitable[Any]] | None = None,
                 guard: Callable[[SeriesSpec], dict] | None = None):
        if override_ttl_sec < 2 * tick_sec:
            raise ValueError("override TTL must be at least two ticks, or the key lapses mid-block")
        self.effects, self.redis, self.probe = effects, redis, probe
        self.ttl, self.tick, self.guard_every = int(override_ttl_sec), float(tick_sec), float(guard_every_sec)
        self.lock_ttl = int(max(lock_ttl_sec, 2 * tick_sec))
        self._sleep = sleep
        self._to_thread = to_thread or asyncio.to_thread
        self._guard = guard or effects.guard
        self._task: asyncio.Task | None = None
        self._cancel_reason: str | None = None
        self.state: RunState | None = None
        self._act: VisionFocus | RunCapHold | None = None
        self._guard_run: tuple[asyncio.Task, datetime] | None = None   # the guard running beside the ticks

    @property
    def clock(self):
        return self.effects.engine.clock

    def status(self) -> dict:
        running = self._task is not None and not self._task.done()
        return {"running": running, **(asdict(self.state) if self.state else {})}

    # --- start ---------------------------------------------------------------------------------
    async def start(self, action: str, series_id: str, block_min: int, n_blocks: int, burn_in_min: int,
                    seed: int | None = None, start_delay_min: int = 2, *, guard_series_id: str | None = None,
                    max_off_run: int | None = None) -> dict:
        """``guard_series_id``: the series whose heat stops the run (default: the outcome itself)."""
        if self._task is not None and not self._task.done():
            raise RunnerRefused(409, f"experiment {self.state.experiment_id} is already running")
        subject = subject_of(action)
        act = RunCapHold(subject) if subject is not None else VisionFocus(stream_of(action), self.probe)
        self.effects.outcome_spec(series_id)
        spec = self.effects._spec(guard_series_id or series_id, "target")
        t = spec.threshold("experiment_guard")
        if t is None:
            raise RunnerRefused(422, f"{spec.series_id} declares no experiment_guard threshold")
        guard = await self._to_thread(self._guard, spec)
        if not guard.get("safe"):
            raise RunnerRefused(409, {"error": "guard refused", "guard": guard})
        await self._to_thread(act.precheck, block_min, max_off_run)
        if await self.redis.get(ACTIVE_KEY):
            raise RunnerRefused(409, f"{ACTIVE_KEY} names an unfinished run; restart the service to recover it")
        if await self.redis.get(TOWN_HOLD_SCHEDULE_KEY):
            raise RunnerRefused(409, "a town-hold experiment run is scheduled (POST /experiments/town-hold/abort ends it)")
        token = f"starting-{id(self)}-{self.clock().timestamp()}"
        if not await self.redis.set(LOCK_KEY, token, nx=True, ex=self.lock_ttl):
            holder = await self.redis.get(LOCK_KEY)
            raise RunnerRefused(409, f"another runner holds {LOCK_KEY} ({holder!r})")
        row = None
        try:
            start_at = _ceil_to(self.clock() + timedelta(minutes=start_delay_min), ALIGN_MIN)
            row = await self._to_thread(self.effects.design_experiment, action, series_id, start_at, block_min,
                                        n_blocks, burn_in_min, seed, guard_series_id, max_off_run)
            await self.redis.set(ACTIVE_KEY, row["experiment_id"])
            await self.redis.eval(LUA_RELEASE, 1, LOCK_KEY, token)
            if not await self.redis.set(LOCK_KEY, row["experiment_id"], nx=True, ex=self.lock_ttl):
                raise RunnerRefused(409, "lost the runner lock while designing")
        except BaseException:
            await self._safe(self.redis.eval(LUA_RELEASE, 1, LOCK_KEY, token))
            if row is not None:   # never leave a designed-but-unrun experiment looking alive
                await self._safe(self._to_thread(self.effects.store.set_experiment_status,
                                                 row["experiment_id"], "cancelled"))
                await self._safe(self.redis.delete(ACTIVE_KEY))
            raise
        self._act = act
        self.state = RunState(row["experiment_id"], action, act.stream_id, series_id, n_blocks=n_blocks,
                              started_at=self.clock().isoformat(), last_guard=guard)
        self._cancel_reason = None
        self._task = asyncio.create_task(self._run(row, spec, t.value))
        return {"experiment": row, "run": self.status()}

    async def shutdown(self, reason: str) -> bool:
        """Cancel the active run (operator abort or service stop). True if one was running."""
        task = self._task
        if task is None or task.done():
            return False
        self._cancel_reason = reason
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        st = self.state
        if st is not None and st.status == "running":
            # Cancelled before its first step: _run's own cleanup never ran.
            await self._abort(self._act.key, self.clock(), reason)
            await self._release(self._act.key)
        return True

    async def _release(self, key: str) -> None:
        self._drop_guard()
        await self._safe(self.redis.delete(key))
        await self._safe(self.redis.eval(LUA_RELEASE, 1, LOCK_KEY, self.state.experiment_id))
        if self.state.status != "running":   # status is final in the DB (or recorded as not)
            await self._safe(self.redis.delete(ACTIVE_KEY))

    # --- the loop ------------------------------------------------------------------------------
    async def _run(self, exp: dict, spec: SeriesSpec, hot: float) -> None:
        st, act = self.state, self._act
        key = act.key
        segment_start = self.clock()
        logged: list[dict] = []
        carried: _Held | None = None   # the last block's hold, kept while the next held block is set up
        blocks = exp["design"]["blocks"]
        try:
            for i, b in enumerate(blocks):
                b0, b1 = _ts(b["start"]), _ts(b["end"])
                st.block_index, st.arm = None, None
                on, held = b["arm"] == "on", b["arm"] == act.held_arm
                adds_load = held and act.adds_load
                # waiting: watch heat, keep the lock. The guard runs just below for a block that adds load, and as soon
                # as the block starts for a run cap (a forecast build here would start the hold late).
                await self._hold(b0, spec, hot, carried, guard_now=not on and not held)
                st.block_index, st.arm = b["index"], b["arm"]
                segment_start = self.clock()
                if adds_load:
                    self._drop_guard()
                    fresh = await self._to_thread(self._guard, spec)
                    st.guard_slowest_sec = max(st.guard_slowest_sec or 0.0, (self.clock() - segment_start).total_seconds())
                    self._judge_guard(fresh)              # never add load on a stale "safe"
                snap0 = await self._to_thread(act.snapshot)
                actual_start = self.clock()
                if held and actual_start - b0 > MAX_START_LAG:
                    raise _Abort(f"{b['arm'].upper()} block {b['index']} would start {actual_start - b0} late; not mislabelling it")
                carried = _Held(b["index"], actual_start) if held else None
                if held:
                    await self._write_key(carried)
                await self._hold(b1, spec, hot, carried, guard_now=not adds_load)
                snap1 = await self._to_thread(act.snapshot)   # before clearing
                if held and not (act.bridge and i + 1 < len(blocks) and blocks[i + 1]["arm"] == act.held_arm):
                    await self.redis.delete(key)
                    carried = None
                slowest = st.guard_slowest_sec        # None: no guard answered since the last block was logged
                notes = {"actual_start": actual_start.isoformat(),
                         "guard_slowest_sec": None if slowest is None else round(slowest, 1),
                         **act.notes(snap0, snap1)}
                st.guard_slowest_sec = None
                await self._to_thread(self.effects.log_intervention, st.action, b0, b1, RUNNER_SOURCE,
                                      json.dumps(notes), b["arm"], st.experiment_id)
                logged.append({**b, "notes": notes})
                st.blocks_logged += 1
                segment_start = self.clock()
                failure = act.block_failure(b, notes)
                if failure:
                    raise _Abort(failure)
            st.block_index, st.arm = None, None
        except asyncio.CancelledError:
            await self._abort(key, segment_start, self._cancel_reason or "runner cancelled")
            await self._release(key)
            raise
        except _Abort as exc:
            await self._abort(key, segment_start, str(exc))
            await self._release(key)
            return
        except Exception as exc:  # noqa: BLE001 -- any failure ends the run safely, never leaves focus on
            logger.exception("experiment_runner_failed")
            await self._abort(key, segment_start, f"runner error: {type(exc).__name__}: {exc}"[:300])
            await self._release(key)
            return
        # Every block ran: from here a failure must not cancel a complete experiment. DB status stays
        # 'designed' (or 'analyzed'), so POST /experiments/{id}/analyze still applies.
        self._drop_guard()
        await self._safe(self.redis.delete(key))
        try:
            st.result = await self._finish(exp, logged)
        except BaseException as exc:  # noqa: BLE001 -- including a cancel while analysing
            st.result = {"error": f"analysis failed after all blocks ran: {type(exc).__name__}: {exc}"[:300]}
            if isinstance(exc, asyncio.CancelledError):
                st.status = "completed"
                await self._release(key)
                raise
        st.status = "completed"
        await self._release(key)
        logger.info("experiment_completed id=%s", st.experiment_id)

    async def _write_key(self, held: _Held) -> None:
        value = self._act.value(self.state.experiment_id, held.index, held.set_at, self.clock(), self.ttl)
        await self.redis.set(self._act.key, value, ex=self.ttl)

    async def _hold(self, until: datetime, spec: SeriesSpec, hot: float, held: _Held | None,
                    guard_now: bool = True) -> None:
        """Sleep until ``until`` in ticks; each tick refreshes the held key and the lock, checks the heat.
        The guard (a forecast build) starts every ``guard_every`` seconds and runs beside the ticks. One still running
        when this returns is judged by the next call."""
        patience = self.ttl if held is not None and self._act.adds_load else self.guard_every
        next_guard = self.clock() + (timedelta(0) if guard_now else timedelta(seconds=self.guard_every))
        last_refresh = self.clock()
        while True:
            if held is not None:
                now = self.clock()
                if (now - last_refresh).total_seconds() >= self.ttl:
                    raise _Abort(f"the held key went {now - last_refresh} without a refresh (TTL {self.ttl}s); "
                                 "the block was not held")
                await self._write_key(held)
                last_refresh = now
            if not await self.redis.eval(LUA_REFRESH, 1, LOCK_KEY, self.state.experiment_id, self.lock_ttl):
                raise _Abort("lost the runner lock (it expired, or another run took it)")
            await self._check_heat(spec, hot)
            self._collect_guard(patience)
            now = self.clock()
            if self._guard_run is None and now >= next_guard:
                self._guard_run = (asyncio.create_task(self._to_thread(self._guard, spec)), now)
                next_guard = now + timedelta(seconds=self.guard_every)
            left = (until - self.clock()).total_seconds()
            if left <= 0:
                return
            await self._nap(min(self.tick, left))

    async def _nap(self, seconds: float) -> None:
        """Sleep, but wake as soon as a running guard answers, so a breach is acted on at once."""
        if self._guard_run is None:
            await self._sleep(seconds)
            return
        nap = asyncio.ensure_future(self._sleep(seconds))
        try:
            await asyncio.wait({nap, self._guard_run[0]}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            nap.cancel()

    def _collect_guard(self, patience: float) -> None:
        """Judge the guard running beside the ticks if it has answered. No answer within ``patience`` ends the run."""
        if self._guard_run is None:
            return
        task, began = self._guard_run
        took = (self.clock() - began).total_seconds()
        if not task.done():
            if took >= patience:
                raise _Abort(f"the guard gave no answer in {took:.0f} s (limit {patience:g} s)")
            return
        self._guard_run = None
        self.state.guard_slowest_sec = max(self.state.guard_slowest_sec or 0.0, took)
        self._judge_guard(task.result())

    def _drop_guard(self) -> None:
        """Forget a guard nobody will judge. Its thread ends by itself."""
        if self._guard_run is not None:
            self._guard_run[0].cancel()
            self._guard_run = None

    async def _check_heat(self, spec: SeriesSpec, hot: float) -> None:
        now = self.clock()
        pts = await self._to_thread(self.effects.store.points, spec, now - READING_MAX_AGE)
        vals = [(t, v) for t, v in pts if v is not None and t <= now]
        if not vals:
            raise _Abort(f"no {spec.series_id} reading in the last {READING_MAX_AGE}; cannot watch the heat")
        self.state.last_reading = float(vals[-1][1])
        if self.state.last_reading >= hot:
            raise _Abort(f"{spec.series_id} read {self.state.last_reading:.2f} >= hot line {hot:g}")

    def _judge_guard(self, g: dict) -> None:
        self.state.last_guard = g
        if not g.get("safe"):
            raise _Abort(f"guard breached: {g.get('reason')} (p={g.get('probability')})")

    async def _abort(self, key: str, segment_start: datetime, reason: str) -> None:
        st = self.state
        st.status, st.abort_reason = "aborted", reason
        logger.warning("experiment_aborted id=%s reason=%s", st.experiment_id, reason)
        await self._safe(self.redis.delete(key))
        end = max(self.clock(), segment_start + timedelta(seconds=1))
        try:
            await self._to_thread(self.effects.log_intervention, st.action, segment_start, end, RUNNER_SOURCE,
                                  json.dumps({"aborted": reason, "block_index": st.block_index, "arm": st.arm}),
                                  None, st.experiment_id)
            await self._to_thread(self.effects.store.set_experiment_status, st.experiment_id, "cancelled")
        except Exception as exc:  # noqa: BLE001 -- the key is already cleared; the DB note is best effort
            st.notes.append(f"could not record the abort: {type(exc).__name__}: {exc}"[:300])

    @staticmethod
    async def _safe(aw):
        try:
            return await aw
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 -- cleanup must finish
            logger.warning("experiment_runner_cleanup_error %s: %s", type(exc).__name__, exc)
            return None

    # --- end of run ----------------------------------------------------------------------------
    async def _finish(self, exp: dict, logged: list[dict]) -> dict:
        if isinstance(self._act, RunCapHold):   # the last block's starts are still on their way to the ledger
            await self._settle(_ts(exp["design"]["blocks"][-1]["end"]) + LEDGER_SETTLE)
            analysis = await self._to_thread(self.effects.analyze_experiment, exp["experiment_id"])
            d = analysis["details"]
            return {"analysis": analysis, "manipulation": d.get("manipulation"),
                    "summary": d.get("summary") or f"{exp['action']}: no estimate ({d.get('reason')})"}
        try:
            analysis = await self._to_thread(self.effects.analyze_experiment, exp["experiment_id"])
        except CausalError as exc:
            analysis = {"error": str(exc)}
        manip = await self._to_thread(self.manipulation_check, exp, logged)
        return {"analysis": analysis, "manipulation": manip, "summary": summarize(exp, analysis, manip)}

    async def _settle(self, until: datetime) -> None:
        """Wait with the lock held, so no other run starts and changes the same machines. The key is already gone."""
        while (left := (until - self.clock()).total_seconds()) > 0:
            try:   # not _safe: it would swallow a cancel here, and a shutdown would wait out the 15 minutes
                await self.redis.eval(LUA_REFRESH, 1, LOCK_KEY, self.state.experiment_id, self.lock_ttl)
            except Exception as exc:  # noqa: BLE001 -- the lock only keeps other runs away
                logger.warning("experiment_runner_settle_refresh_failed %s: %s", type(exc).__name__, exc)
            await self._sleep(min(self.tick, left))

    def manipulation_check(self, exp: dict, logged: list[dict]) -> dict:
        """Did ON blocks actually raise the tier and load the machines? Router dispatch counts per arm
        plus the switchback estimate (ON minus OFF, no burn-in: power responds in seconds) on watts."""
        router: dict[str, dict] = {}
        for arm in ("on", "off"):
            deltas = [b["notes"]["router_dispatch_delta"] for b in logged if b["arm"] == arm]
            seen = [d for d in deltas if d is not None]
            total = sum(sum(d.values()) for d in seen)
            trig = sum(v for d in seen for k, v in d.items() if k.startswith("triggered:"))
            router[arm] = {"blocks_probed": len(seen), "blocks": len(deltas), "dispatches": total,
                           "triggered_fraction": (trig / total) if total else None,
                           "experiment_dispatches": sum(d.get("triggered:experiment", 0) for d in seen)}
        blocks = [{k: b[k] for k in ("index", "arm", "start", "end")} for b in logged]
        watts = manipulation_watts(self.effects, blocks)
        on, off = router["on"], router["off"]
        verdict = "unknown"
        if on["blocks_probed"] and off["blocks_probed"]:
            if on["experiment_dispatches"] == 0:
                verdict = "override_never_took_effect"
            elif (off["triggered_fraction"] or 0) >= 0.9:
                verdict = "no_lever_off_arm_already_triggered"
            else:
                verdict = "tier_raised"
        return {"verdict": verdict, "router": router, "watts": watts}


def manipulation_watts(effects: Any, blocks: list[dict]) -> dict:
    """ON minus OFF watts per machine (switchback estimate, no burn-in: power responds in seconds).
    ``blocks``: {index, arm, start, end}. Also used by app/heat_balance.py's conversion to cabinet C."""
    watts: dict = {}
    if not blocks:
        return watts
    first = min(_ts(b["start"]) for b in blocks)
    last = max(_ts(b["end"]) for b in blocks)
    specs = [GPU_SPEC] + [s for s in (effects.engine.registry.get(i) for i in REGISTRY_CHECKS) if s]
    for s in specs:
        try:
            y = to_grain(effects.store.points(s, first, last), s.grain_min, s.agg, s.max_fill_min,
                         start=first, end=last)
            est = analyze_switchback(y, blocks, 0, s.grain_min, None, n_perm=2000)
            watts[s.series_id] = {"unit": s.unit, "effect": est.effect, "ci_lo": est.ci_lo,
                                  "ci_hi": est.ci_hi, "p_value": est.p_value,
                                  "reason": est.details.get("reason")}
        except Exception as exc:  # noqa: BLE001 -- a missing watts series is reported, not fatal
            watts[s.series_id] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    return watts


def summarize(exp: dict, analysis: dict, manip: dict) -> str:
    gpu = manip["watts"].get(GPU_SPEC.series_id) or {}
    gtxt = (f"GPU {gpu['effect']:+.1f} W (95% {gpu['ci_lo']:+.1f}..{gpu['ci_hi']:+.1f})"
            if gpu.get("effect") is not None else "GPU watts unmeasured")
    if analysis.get("effect") is None:
        etxt = f"no temperature estimate ({analysis.get('error') or (analysis.get('details') or {}).get('reason')})"
    else:
        etxt = (f"{exp['series_id']} {analysis['effect']:+.2f} (95% {analysis['ci_lo']:+.2f}..{analysis['ci_hi']:+.2f},"
                f" p={analysis['p_value']:.3f})")
    return f"{exp['action']}: {etxt}; manipulation {manip['verdict']}, {gtxt}"


async def recover(effects: Any, redis: Any, to_thread=asyncio.to_thread) -> list[str]:
    """Boot-time cleanup: an experiment this runner left half-done (process died mid-run) is marked
    cancelled with an abort row, and its override key deleted. Nothing is resumed."""
    found: set[str] = set()
    held = await ExperimentRunner._safe(redis.get(LOCK_KEY))
    active = await ExperimentRunner._safe(redis.get(ACTIVE_KEY))
    held, active = [v.decode() if isinstance(v, bytes) else v for v in (held, active)]
    for v in (held, active):
        if v and not v.startswith("starting"):
            found.add(v)
    rows = await to_thread(effects.store.interventions, None, None, 500)
    found |= {str(r["experiment_id"]) for r in rows if r.get("source") == RUNNER_SOURCE and r.get("experiment_id")}
    cancelled = []
    for eid in sorted(found):
        exp = await to_thread(effects.store.experiment, eid)
        if exp is None or exp["status"] != "designed":
            continue
        mine = await to_thread(effects.store.interventions, None, eid, 1000)
        event_night = (exp.get("design") or {}).get("kind") == "event_switchback"
        if not event_night and sum(1 for r in mine if r.get("arm")) >= exp["design"]["n_blocks"]:
            continue   # every block ran; only the analysis is missing (POST /experiments/{id}/analyze)
        # A town-hold night still 'designed' was interrupted (the runner sets its final status at the night's
        # end): cancelled, one night lost. Its schedule resumes from the next night (TownHoldRunner.resume).
        try:
            await ExperimentRunner._safe(redis.delete(override_key_for(exp["action"])))
        except CausalError:
            pass
        now = effects.engine.clock()
        await to_thread(effects.log_intervention, exp["action"], now - timedelta(seconds=1), now, RUNNER_SOURCE,
                        json.dumps({"aborted": "interrupted: the service restarted before the run finished"}),
                        None, eid)
        await to_thread(effects.store.set_experiment_status, eid, "cancelled")
        cancelled.append(eid)
        logger.warning("experiment_interrupted_marked_cancelled id=%s", eid)
    if held and held in found:
        await ExperimentRunner._safe(redis.delete(LOCK_KEY))
    if active:   # whatever it named is now final (cancelled, or complete and awaiting analysis)
        await ExperimentRunner._safe(redis.delete(ACTIVE_KEY))
    return cancelled
