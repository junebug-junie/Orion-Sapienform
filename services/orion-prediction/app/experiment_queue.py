"""The experiment queue: which randomised experiment to run next, and when (causal geometry Patch 5, issue #3291).

Each tick, inside a candidate's local start window: rank the candidates by how unsure Orion is of the answer times how
much GPU time the act uses, ask the body economy to fund the top one (a ``prediction.experiment`` bid), and start it
only on ``funded``. The market has no "refused": it defers (price or sated; this family names no lane, so never capacity). One
deferral ends the day and is not asked again, which is stricter than ``bind_verdict``. No answer is asked again next tick.

Limits: ``max_per_day`` experiment rows a local day (never over 2, Juniper 2026-12-22), one run a day per candidate, the
heat guard, and only families in ``run_cap.SUBJECTS``. A series ends once, precise enough or after ``max_runs`` tries: that
answer is stored as one result, and only a change to the queue file opens the question again. It reads sensors, stored results and the market, never Orion's
experience: an arm or a start that depended on Orion's state would no longer be randomised (config/integration/organs.yaml).

Layer 1 leads do not rank anything yet: none of them starts at something Orion can switch.
Design: docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md ("Patch 5 design").
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.causal import CausalError
from app.experiment_runner import ACTIVE_KEY, LOCK_KEY, TOWN_HOLD_SCHEDULE_KEY, RunnerRefused
from app.run_cap import ESTIMATOR_ANSWER, LEDGER_SETTLE, SUBJECTS, answer_row, closes, pooled, shape, subject_of, usable
from app.town_hold import EXP_FAMILY, PRODUCER, default_release
from orion.physiology.binding import NO_ANSWER_REASONS

logger = logging.getLogger("orion-prediction.experiment_queue")

DAY_KEY = "orion:prediction:experiment:queue:day_over"   # a refusal outlives a restart: {"day", "reason"}
FINISH_WITHIN = timedelta(days=2)
HISTORY = 200
MIN_RUNS = 3   # an answer closes the question for good, and how much runs differ is first seen at three (run_cap.pooled)
BID_TIMEOUT_SEC = 5.0   # one bid a day, off the event loop: wait for the answer rather than miss a no


def default_bid(want: Any) -> Any:
    from orion.physiology.client import bid

    return bid(want, timeout_sec=BID_TIMEOUT_SEC)


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: str
    series_id: str
    block_min: int = Field(ge=5, le=240)
    n_blocks: int = Field(ge=8, le=96)
    burn_in_min: int = Field(ge=0)
    max_off_run: int = Field(ge=1)
    start_window: tuple[time, time]
    daily_load_slot_seconds: float = Field(gt=0)
    precision: float = Field(gt=0)
    max_runs: int = Field(ge=MIN_RUNS, le=60)

    @field_validator("start_window", mode="before")
    @classmethod
    def _quoted(cls, v: Any) -> Any:
        # Unquoted 06:10 is the number 370 in YAML, which would silently read as six minutes past midnight.
        if not isinstance(v, (list, tuple)) or not all(isinstance(x, str) for x in v):
            raise ValueError('start_window needs two quoted times, like ["06:10", "06:50"]')
        return v

    @model_validator(mode="after")
    def _sane(self) -> "Candidate":
        if subject_of(self.action) is None:
            raise ValueError(f"{self.action} is not approved for automatic experiments (only {sorted(SUBJECTS)})")
        if self.burn_in_min >= self.block_min:
            raise ValueError("burn_in_min must be shorter than block_min")
        if self.start_window[0] >= self.start_window[1]:
            raise ValueError("start_window must open before it closes")
        return self


class QueueConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int
    timezone: str
    max_per_day: int = Field(ge=1, le=2)
    tick_sec: float = Field(ge=30, le=600)
    guard_series_id: str
    max_result_age_days: float = Field(gt=0)
    misses_before_wait: int = Field(ge=1)
    wait_days: float = Field(gt=0)
    candidates: list[Candidate] = Field(min_length=1)

    @model_validator(mode="after")
    def _distinct(self) -> "QueueConfig":
        if len({(c.action, c.series_id) for c in self.candidates}) != len(self.candidates):
            raise ValueError("two candidates measure the same thing")
        ZoneInfo(self.timezone)
        return self


def load_config(path: str | Path) -> QueueConfig:
    return QueueConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _dt(v: Any) -> datetime:
    return pd.Timestamp(v).to_pydatetime()


class ExperimentQueue:
    def __init__(self, effects: Any, runner: Any, redis: Any, cfg: QueueConfig, *,
                 bid: Callable[[Any], Any] = default_bid, release: Callable[[str], Any] = default_release,
                 resting: Callable[[], frozenset] = frozenset,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 to_thread: Callable[..., Awaitable[Any]] | None = None):
        self.effects, self.runner, self.redis, self.cfg = effects, runner, redis, cfg
        self._bid, self._release_want, self._resting = bid, release, resting
        self._sleep, self._to_thread = sleep, to_thread or asyncio.to_thread
        self.tz = ZoneInfo(cfg.timezone)
        for c in cfg.candidates:
            effects.outcome_spec(c.series_id)
        self.guard_spec = effects._spec(cfg.guard_series_id, "target")
        self.want_id: str | None = None
        self.last: dict[str, Any] = {"at": None, "note": None, "error": None}
        self._over: dict[str, str] | None = None    # today's no, kept here first: a failed Redis write must not lose it
        self._over_saved = False
        self._gave_up: set[str] = set()             # finished runs that can never be analyzed
        self._task: asyncio.Task | None = None

    def clock(self) -> datetime:
        return self.effects.engine.clock()

    # --- the loop --------------------------------------------------------------------------------
    def start(self) -> None:
        self._task = asyncio.create_task(self._forever())

    async def stop(self) -> None:
        """Before the runner stops, so nothing starts in between."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        await self._release()

    async def _forever(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception as exc:  # noqa: BLE001 -- one bad tick must not stop the queue
                self.last = {"at": self.clock(), "note": None, "error": f"{type(exc).__name__}: {exc}"[:300]}
                logger.exception("experiment_queue_tick_failed")
            await self._sleep(self.cfg.tick_sec)

    async def tick(self) -> str:
        note = await self._tick(self.clock())
        if note != self.last["note"]:
            logger.info("experiment_queue %s", note)
        self.last = {"at": self.clock(), "note": note, "error": None}
        return note

    async def _tick(self, now: datetime) -> str:
        if self.runner.status()["running"]:
            return "an experiment is running"
        await self._release()
        await self._finish(now)
        await self._conclude(now)
        if not any(self._open(c, now) for c in self.cfg.candidates):
            return "outside every start window"
        over = await self._day_over(now)
        if over:
            return f"no more today: {over}"
        for key in (TOWN_HOLD_SCHEDULE_KEY, ACTIVE_KEY, LOCK_KEY):
            if await self.redis.get(key):
                return f"another experiment is set up ({key})"
        ranked = await self._to_thread(self.rank, now)
        top = next((r for r in ranked if r["skip"] is None), None)
        if top is None:
            return "nothing to run: " + "; ".join(f"{r['action']}: {r['skip']}" for r in ranked)
        c: Candidate = top["candidate"]
        node = self.effects.outcome_spec(c.series_id).source.node
        if node in await self._to_thread(self._resting):
            return f"{node} is resting"
        guard = await self._to_thread(self.effects.guard, self.guard_spec)
        if not guard.get("safe"):
            return f"the heat guard says no: {guard.get('reason')}"
        return await self._ask_and_start(c, now)

    async def _ask_and_start(self, c: Candidate, now: datetime) -> str:
        want = self._want(c, now)
        # A no can reach the ledger after our call timed out, or be all that is left after Redis lost its key.
        no = await self._to_thread(self.effects.store.want_refusal, want.want_id, sorted(NO_ANSWER_REASONS))
        if no:
            return await self._end_day(now, f"{c.action} was not funded ({no})")
        self.want_id = want.want_id
        decision = await self._to_thread(self._bid, want)
        if decision is None or decision.reason in NO_ANSWER_REASONS:
            return "the body economy gave no answer; asking again next tick"
        if decision.outcome != "funded":
            return await self._end_day(now, f"{c.action} was not funded ({decision.reason})")
        try:
            out = await self.runner.start(c.action, c.series_id, c.block_min, c.n_blocks, c.burn_in_min,
                                          guard_series_id=self.cfg.guard_series_id, max_off_run=c.max_off_run)
        except (RunnerRefused, CausalError) as exc:
            await self._release()
            return await self._end_day(now, f"{c.action} was funded but could not start ({exc})"[:300])
        logger.warning("experiment_queue_started action=%s id=%s", c.action, out["experiment"]["experiment_id"])
        return f"started {c.action}"

    def _want(self, c: Candidate, now: datetime) -> Any:
        from orion.schemas.physiology_want import WantV1, WantWindowV1

        day = self._day(now)
        return WantV1(want_id=f"experiment-queue:{c.action}:{day}", family=EXP_FAMILY, producer=PRODUCER,
                      verb="experiment", tier=2, object_ref=f"{c.action}#{day}",
                      opened_at=now - timedelta(minutes=c.block_min),
                      window=WantWindowV1(latest=datetime.combine(day, c.start_window[1], self.tz)))

    async def _release(self) -> None:
        """The want is over once its run is: give its reservation back."""
        want_id, self.want_id = self.want_id, None
        if want_id:
            try:
                await self._to_thread(self._release_want, want_id)
            except Exception as exc:  # noqa: BLE001 -- the reservation also expires by itself
                logger.warning("experiment_queue_release_failed %s: %s", type(exc).__name__, exc)

    # --- the day ---------------------------------------------------------------------------------
    def _day(self, t: Any) -> date:
        return _dt(t).astimezone(self.tz).date()

    def _open(self, c: Candidate, now: datetime) -> bool:
        return c.start_window[0] <= now.astimezone(self.tz).time() < c.start_window[1]

    async def _end_day(self, now: datetime, reason: str) -> str:
        self._over, self._over_saved = {"day": self._day(now).isoformat(), "reason": reason}, False
        await self._save_over()
        return f"no more today: {reason}"

    async def _save_over(self) -> None:
        try:
            await self.redis.set(DAY_KEY, json.dumps(self._over), ex=86400)
            self._over_saved = True
        except Exception as exc:  # noqa: BLE001 -- this process still knows; the next tick saves it again
            logger.warning("experiment_queue_day_over_not_saved %s: %s", type(exc).__name__, exc)

    async def _day_over(self, now: datetime) -> str | None:
        today = self._day(now).isoformat()
        if self._over is not None and self._over["day"] == today:
            if not self._over_saved:
                await self._save_over()
            return self._over["reason"]
        raw = await self.redis.get(DAY_KEY)
        doc = json.loads(raw) if raw else {}
        return doc.get("reason") if doc.get("day") == today else None

    async def _conclude(self, now: datetime) -> None:
        """Store the one row that ends a series. ``rank`` sees it from then on, and its id allows no second one."""
        for r in await self._to_thread(self.rank, now):
            if r["ends"] is None:
                continue
            c: Candidate = r["candidate"]
            row = answer_row(c.action, c.series_id, self.effects.outcome_spec(c.series_id).unit, r["result"],
                             r["experiment_ids"], answered=r["ends"] == "answered", tries=r["tries"],
                             too_old=r["too_old"], shape=shape(c.block_min, c.burn_in_min, c.max_off_run), precision=c.precision,
                             max_runs=c.max_runs)
            await self._to_thread(self.effects.store.insert_effect, row)
            logger.warning("experiment_queue_series_ended %s", row["details"]["summary"])

    # --- the order -------------------------------------------------------------------------------
    def rank(self, now: datetime) -> list[dict]:
        """Every candidate, best first. ``skip``: why it cannot start now (None = it can)."""
        recent = self.effects.store.experiments(limit=HISTORY)
        today = [e for e in recent if self._day(e["created_at"]) == self._day(now)]
        out = [self._judge(c, now, today) for c in self.cfg.candidates]
        return sorted(out, key=lambda r: -r["priority"])

    def _judge(self, c: Candidate, now: datetime, today: list[dict]) -> dict:
        stored = self.effects.store.effects(c.action, c.series_id)
        rows = [r for r in stored if usable(r)]
        same = shape(c.block_min, c.burn_in_min, c.max_off_run)   # another block shape answers another question
        alike = [r for r in rows if r["details"].get("shape") == same]
        counted = [r for r in alike if usable(r, now, timedelta(days=self.cfg.max_result_age_days))]
        known = pooled(counted)
        half = known["half_width"] if known else None
        unsure = 1.0 if half is None else half / (half + c.precision)
        # Its own rows, not a slice of everyone's: other experiments must not push old tries out of the count.
        mine = self.effects.store.experiments(limit=HISTORY, action=c.action, series_id=c.series_id)
        measured = {str(r["experiment_id"]) for r in rows}
        misses = next((i for i, e in enumerate(mine) if str(e["experiment_id"]) in measured), len(mine))
        tries = [e for e in mine if shape(e["design"].get("block_min"), e.get("burn_in_min"),
                                          e["design"].get("max_off_run")) == same]
        closed = next((r for r in stored if closes(r, same, c.precision, c.max_runs)), None)
        enough = known is not None and known["runs"] >= MIN_RUNS and half <= c.precision
        told = next((r for r in stored if r["details"].get("estimator") == ESTIMATOR_ANSWER
                     and r["details"]["shape"] == same), None)
        tried_since = bool(tries) and (told is None or _dt(tries[0]["created_at"]) > _dt(told["created_at"]))
        ends = skip = None
        if closed is None and enough:
            ends = "answered"
        elif (closed is None and len(tries) >= c.max_runs and tried_since     # nothing new: nothing to tell again
              and self._day(tries[0]["created_at"]) != self._day(now)        # the last one may still get its result
              and str(tries[0]["experiment_id"]) not in self._left_over(now)):
            ends = "stopped"
        if closed is not None:
            skip = f"this question is closed ({closed['details']['outcome']})"
        elif len(today) >= self.cfg.max_per_day:
            skip = f"{len(today)} experiments today already"
        elif any(self._day(e["created_at"]) == self._day(now) for e in mine):
            skip = "ran today"
        elif enough:
            skip = f"known well enough (+-{half:.0f})"
        elif len(tries) >= c.max_runs:
            skip = f"{len(tries)} tries, the most allowed"
        elif (misses >= self.cfg.misses_before_wait
              and now - _dt(mine[0]["created_at"]) < timedelta(days=self.cfg.wait_days)):
            skip = f"{misses} runs in a row gave no usable result; waiting {self.cfg.wait_days:g} days"
        elif not self._open(c, now):
            skip = "outside its start window"
        return {"candidate": c, "action": c.action, "series_id": c.series_id, "result": known, "uncertainty": unsure,
                "priority": unsure * c.daily_load_slot_seconds, "misses_in_a_row": misses, "skip": skip,
                "tries": len(tries), "too_old": len(alike) - len(counted), "ends": ends, "experiment_ids": [str(r["experiment_id"]) for r in counted]}

    # --- a finished run without its analysis --------------------------------------------------------
    async def _finish(self, now: datetime) -> None:
        """The runner waits 15 minutes for the act ledger before it analyzes. A restart, an abort or a database error
        there leaves every block done and no result. Looked for on every idle tick, so one failure is tried again."""
        for eid in await self._to_thread(self._left_over, now):
            try:
                await self._to_thread(self.effects.analyze_experiment, eid)
                logger.warning("experiment_queue_finished_left_over id=%s", eid)
            except CausalError as exc:   # the run itself cannot be analyzed: asking again changes nothing
                self._gave_up.add(eid)
                logger.warning("experiment_queue_left_over_not_analyzed id=%s %s", eid, exc)
            except Exception:  # noqa: BLE001 -- the next tick tries again
                logger.warning("experiment_queue_left_over_failed id=%s", eid, exc_info=True)

    def _left_over(self, now: datetime) -> list[str]:
        store, out = self.effects.store, []
        for e in store.experiments(status="designed", limit=HISTORY):
            eid = str(e["experiment_id"])
            if (subject_of(e["action"]) is None or eid in self._gave_up or now - _dt(e["created_at"]) > FINISH_WITHIN
                    or now < _dt(e["design"]["blocks"][-1]["end"]) + LEDGER_SETTLE):
                continue
            stored = [r for r in store.effects(e["action"], e["series_id"]) if str(r.get("experiment_id")) == eid]
            if stored and all(r["effect"] is None for r in stored):
                continue   # analyzed, and the data gave no estimate
            done = [r for r in store.interventions(experiment_id=e["experiment_id"], limit=1000) if r.get("arm")]
            if len(done) >= e["design"]["n_blocks"]:
                out.append(eid)
        return out

    async def status(self) -> dict:
        now = self.clock()
        ranked = await self._to_thread(self.rank, now)
        return {"last": self.last, "want_id": self.want_id, "day_over": await self._day_over(now),
                "max_per_day": self.cfg.max_per_day,
                "candidates": [{**r, "candidate": r["candidate"].model_dump(mode="json")} for r in ranked]}
