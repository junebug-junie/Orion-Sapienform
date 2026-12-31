"""The Temporal Self chronicle: runs the pure chronology reducer (``orion/temporal_self/``) live.

Called by the ``chronicle`` node of the ``temporal_self.update`` thread (after ``regulate``) on
every step. Each call reads forward from the stored watermark to ``now - read_lag`` in windows of
at most an hour, and for each window:

1. reads every bound source (``temporal_self_sources.SourceReader``): broadcast ticks with
   ``generated_at`` in ``[lo, hi)`` and every event whose available time is in ``[lo, hi)``;
2. probes ``[lo - late_probe, lo)`` for rows that were not there when that window was read
   (absent from ``temporal_self_event``): late rows. They go into the same ``fold`` call, where the
   reducer counts them (``skipped_at_or_before_watermark``) and never folds them (a pursuit's late ending still closes its arc), and they are
   stored with ``late_unfolded = true`` so each is counted exactly once;
3. ONE ``fold`` with ticks and events together, ``advance_clock(hi)``, ``build_frame(hi)``,
   ``drain_closed_days`` (the reducer's documented contract);
4. reads the body sensors once per newly closed non-reverie arc (``body.body_window``) and sets
   ``arc.body`` (``summarize_body``);
5. commits events, changed arcs, closed days, the frame, cursors and the reducer state in one
   transaction (``ChronicleStore.commit_window``). Only then does the in-memory state advance, so a
   failed commit re-reads the same window next step: no double fold, no dropped row.

No LLM, no bus publish, no consumer (patch 4 adds the stance cue and the metacog grounding).
"""

from __future__ import annotations

import asyncio
import bisect
import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Optional

from orion.schemas.temporal_self import TemporalSelfArcV1, TemporalSelfEventV1, TemporalSelfFrameV1, TemporalSelfStateV1
from orion.temporal_self import ReducerConfig, advance_clock, build_frame, drain_closed_days, fold, initial_state
from orion.temporal_self.body import NO_BODY_KINDS, body_window, summarize_body
from orion.temporal_self.day import day_id_for, day_window

from orion.temporal_self.now import SOURCE_HISTORY, magnitude, salience_of

from app.temporal_self_sources import available_at
from app.temporal_self_store import StaleWriterError, WindowWrite, pack_state, stored_shape

logger = logging.getLogger("orion-durable-runs.temporal_self_chronicle")

MAX_WINDOW_SEC = 3600.0       # one window reads at most an hour of rows
MAX_WINDOWS_PER_STEP = 48     # first-boot backfill (~1.5 days) finishes in one step
LATE_PROBE_SEC = 1800.0       # rows written up to 30 min after their window was read are counted
# Kinds whose stored event may be revised in place when its source row changes (issue #4788): a re-read with a moved
# available time is not folded again, but it still goes to the store, whose INSERT_EVENT_SQL revision branch decides
# whether the words changed. Every other kind keeps the moved-row guard (dropped, counted in moved_total).
# choice_sitting (issue #5348): a pick stored after its sitting was, so the sitting is whole now.
# name_correction, who_told: Juniper took back what she said, and the stored words must not go on saying it.
# autopilot_turn: a reply that was saved after its turn was marked dead.
REVISABLE_KINDS = frozenset({"embodied_action", "choice_sitting", "name_correction", "who_told", "autopilot_turn"})
LATE_PROBE_OVERRIDES = {
    # episode_memory needs none: it is read by its write time and folds when it lands (#3400).
    # A visual attempt reads `active` until it finishes; `abandoned` lands a median 5,398 s
    # (max 5,408 s, 31 of 31 live) after started_at, its time column. Review finding: with a
    # 30-min probe these vanished uncounted.
    "visual_deferral": 3 * 3600.0,
    # The daily census row is written by the measure pass, which runs at boot and then every 24 h from boot, not
    # at a fixed hour. Its row is keyed on the 07:00Z window end, so it can land up to ~24 h after that time
    # (live 2026-12-09: boot at 09:56Z, row ~3 h late, outside the 30-min probe, never read). 26 h covers a
    # full interval plus the pass's own run time.
    "rhythm_measure": 26 * 3600.0,
    # A lost ending would leave a pursuit's arc open for good (orion/temporal_self/arcs.py _close_late_pursuit).
    "pursuit_moment": 26 * 3600.0,
    # After an outage Hub closes a turn's lines late, and dates them by the saved reply or the turn's own row, not by the clock.
    "autopilot_turn": 26 * 3600.0,
    # A way whose turn is not judged yet is held for up to 24 h (orion/ways/moments.py HOLD_FOR), then read here.
    "way_moment": 26 * 3600.0,
    # Juniper told Orion who somebody was. No later row says it again, so an outage or a missing right must not cost the moment.
    "who_told": 14 * 86400.0,
}
# Stop starting new windows after this much wall time in one step (first-boot backfill then
# spans several steps instead of holding the regulate thread).
STEP_BUDGET_SEC = 30.0
BODY_GROUP_SPAN = timedelta(hours=6)  # one body read covers arcs within six hours of each other
RETENTION_EVERY = timedelta(hours=6)


@dataclass(frozen=True)
class ChronicleConfig:
    reducer: ReducerConfig = field(default_factory=ReducerConfig)
    read_lag_sec: float = 300.0
    backfill_days: int = 1
    event_retention_days: int = 30
    arc_retention_days: int = 90
    day_retention_days: int = 365
    max_window_sec: float = MAX_WINDOW_SEC
    max_windows_per_step: int = MAX_WINDOWS_PER_STEP
    late_probe_sec: float = LATE_PROBE_SEC


def _changed(prev: TemporalSelfStateV1, new: TemporalSelfStateV1) -> list[TemporalSelfArcV1]:
    return [a for k, a in new.arcs.items() if prev.arcs.get(k) != a]


def _log_street(prev: TemporalSelfStateV1, arcs: list[TemporalSelfArcV1], events: list[TemporalSelfEventV1],
                cap: int, tz_name: str) -> None:
    """Episodes from the street (PR #2763 item 1): one log line per new street arc, naming the
    outside source row it came from, one line when an event joined an earlier arc of the same visit,
    and one line when the daily cap kept window events out (an event in no arc, on a day whose street
    arcs already reached the cap)."""
    per_day: dict[str, int] = {}
    kept: set[str] = set()
    for a in arcs:
        if a.kind != "street":
            continue
        per_day[a.day_id] = per_day.get(a.day_id, 0) + 1
        kept.update(a.evidence_refs)
        before = prev.arcs.get(a.arc_id)
        if before is None:
            logger.info("temporal_self_street_episode arc_id=%s day=%s source=%s label=%r", a.arc_id, a.day_id,
                        ",".join(a.evidence_refs), a.subject_label)
        elif a.evidence_refs != before.evidence_refs:
            logger.info("temporal_self_street_visit_merged arc_id=%s day=%s added=%s label=%r", a.arc_id, a.day_id,
                        ",".join(r for r in a.evidence_refs if r not in before.evidence_refs), a.subject_label)
    # The day an event folds into is the day it became available (a story written after midnight
    # lands in the next day's arcs), not the day it happened.
    capped = [e for e in events if e.source_kind == "street_event" and f"{e.source_table}:{e.source_ref}" not in kept
              and per_day.get(day_id_for(available_at(e), tz_name), 0) >= cap]
    if capped:
        logger.info("temporal_self_street_capped count=%d refs=%s", len(capped),
                    ",".join(e.source_ref for e in capped[:10]))


class SalienceBook:
    """Salience at insert (Orion's now, integration patch 1): each kind with a declared magnitude
    (``config/integration/organs.yaml``) keeps its last 30 days of magnitudes in memory, loaded once per
    kind from ``temporal_self_event`` (``load(kind, since)`` -> stored-shape rows) and extended only after
    a window commits. A new event is scored against the same kind's events strictly before it, including
    earlier events of the same window. Use counts never enter: salience is the source's own magnitude.

    The scoring itself runs off the event loop (``asyncio.to_thread``; gpu_wait holds ~30k events in 30
    days) over a time-sorted history cut by ``bisect``. A failed history read leaves the kind unloaded (it
    is retried next window) and the caller stores NULL salience: salience never stalls the chronicle."""

    def __init__(self, rules: dict[str, str], load: Callable[[str, datetime], Any]) -> None:
        self._rules = dict(rules)
        self._load = load
        self._hist: dict[str, dict[str, tuple[datetime, float]]] = {}

    async def score(self, events: list[TemporalSelfEventV1], now: datetime
                    ) -> tuple[dict[str, Optional[float]], dict[str, dict[str, tuple[datetime, float]]]]:
        """Saliences for ``events`` and the pending history additions (``commit`` them after the write)."""
        for kind in sorted({e.source_kind for e in events if e.source_kind in self._rules} - set(self._hist)):
            rows = await self._load(kind, now - SOURCE_HISTORY - timedelta(days=1))
            rule = self._rules[kind]

            def build(rows=rows, rule=rule) -> dict[str, tuple[datetime, float]]:
                book: dict[str, tuple[datetime, float]] = {}
                for r in rows:
                    m = magnitude(rule, r)
                    if m is not None:
                        book[str(r["event_id"])] = (r["occurred_at"], m)
                return book

            self._hist[kind] = await asyncio.to_thread(build)
        return await asyncio.to_thread(self._score, events)

    def _score(self, events: list[TemporalSelfEventV1]
               ) -> tuple[dict[str, Optional[float]], dict[str, dict[str, tuple[datetime, float]]]]:
        out: dict[str, Optional[float]] = {}
        pending: dict[str, dict[str, tuple[datetime, float]]] = {}
        series: dict[str, list[tuple[datetime, float]]] = {}
        for e in sorted(events, key=lambda x: (x.occurred_at, x.event_id)):
            rule = self._rules.get(e.source_kind)
            if rule is None:
                continue
            book = self._hist[e.source_kind]
            if e.event_id in book:  # already stored (a re-read): its stored row keeps its salience
                continue
            hist = series.get(e.source_kind)
            if hist is None:
                hist = series[e.source_kind] = sorted(book.values(), key=lambda v: v[0])
            m = magnitude(rule, stored_shape(e))
            lo = bisect.bisect_left(hist, e.occurred_at - SOURCE_HISTORY, key=lambda v: v[0])
            hi = bisect.bisect_left(hist, e.occurred_at, key=lambda v: v[0])
            out[e.event_id] = salience_of(m, e.occurred_at, hist[lo:hi])
            new = pending.setdefault(e.source_kind, {})
            if m is not None and e.event_id not in new:
                new[e.event_id] = (e.occurred_at, m)
                bisect.insort(hist, (e.occurred_at, m), key=lambda v: v[0])
        return out, pending

    def commit(self, pending: dict[str, dict[str, tuple[datetime, float]]], now: datetime) -> None:
        cut = now - SOURCE_HISTORY - timedelta(days=1)
        for kind, rows in pending.items():
            book = self._hist.setdefault(kind, {})
            book.update(rows)
            for k in [k for k, (t, _) in book.items() if t < cut]:
                del book[k]


def _needs_body(a: TemporalSelfArcV1) -> bool:
    return a.status == "closed" and a.body is None and a.kind not in NO_BODY_KINDS


class Chronicler:
    def __init__(self, *, store: Any, reader: Any, cfg: ChronicleConfig, now: Callable[[], datetime],
                 salience: Optional[SalienceBook] = None,
                 committed: Optional[Callable[[list[TemporalSelfEventV1], datetime], None]] = None) -> None:
        self._store = store
        self._committed = committed  # told what a window stored, after its commit (app/prime_presence.py)
        self._salience = salience
        self._reader = reader
        self._cfg = cfg
        self._now = now
        self._loaded = False
        self._state: Optional[TemporalSelfStateV1] = None
        self._watermark: Optional[datetime] = None
        self._origin: Optional[datetime] = None
        self._stored_watermark: Optional[datetime] = None
        self._last_retention: Optional[datetime] = None
        self.frame: Optional[TemporalSelfFrameV1] = None
        self.steps = 0
        self.windows = 0
        self.late_total = 0
        self.moved_total = 0
        self.revision_candidates_total = 0   # moved REVISABLE_KINDS rows sent to the store's revision branch
        self.days_closed: list[str] = []
        self.reset_reason: Optional[str] = None
        self.last_error: Optional[str] = None
        self.last_retention: Optional[dict] = None

    @property
    def state(self) -> Optional[TemporalSelfStateV1]:
        return self._state

    @property
    def watermark(self) -> Optional[datetime]:
        return self._watermark

    # --- load ---------------------------------------------------------------------------------

    def _start_of(self, local: date) -> datetime:
        return day_window(local.isoformat(), self._cfg.reducer.tz_name)[0]

    async def _load(self, now: datetime) -> None:
        loaded = await self._store.load_state()
        self._stored_watermark = loaded.watermark
        if loaded.state is not None and loaded.watermark is not None:
            self._state, self._watermark = loaded.state, loaded.watermark
            self._origin = loaded.origin or loaded.watermark
        else:
            if loaded.watermark is not None:
                # A stored state that no longer validates: re-fold that whole local day from its
                # midnight (arc ids are deterministic, so rows already written are overwritten
                # with the same arcs), and say so.
                self.reset_reason = f"stored state invalid: {loaded.error}"
                start = self._start_of(date.fromisoformat(day_id_for(loaded.watermark, self._cfg.reducer.tz_name)))
            else:
                today = date.fromisoformat(day_id_for(now, self._cfg.reducer.tz_name))
                start = self._start_of(today - timedelta(days=self._cfg.backfill_days))
            self._state, self._watermark, self._origin = initial_state(), start, start
        self._loaded = True

    # --- one step -----------------------------------------------------------------------------

    async def step(self) -> dict:
        now = self._now()
        try:
            if not self._loaded:
                await self._load(now)
            target = now - timedelta(seconds=self._cfg.read_lag_sec)
            n = 0
            started = time.monotonic()
            while (self._watermark < target and n < self._cfg.max_windows_per_step
                   and (n == 0 or time.monotonic() - started < STEP_BUDGET_SEC)):
                hi = min(target, self._watermark + timedelta(seconds=self._cfg.max_window_sec))
                await self._window(self._watermark, hi, now)
                n += 1
            await self._maybe_retention(now)
            self.last_error = None
        except Exception as exc:  # noqa: BLE001 - the window is retried next step from the stored state
            self.last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            logger.warning("temporal_self_chronicle_failed error=%s", self.last_error, exc_info=True)
            if isinstance(exc, StaleWriterError):
                self._loaded = False  # another writer moved the watermark: reload before reading again
            n = -1
        self.steps += 1
        return self.summary(now, windows=n)

    async def _late(self, lo: datetime) -> tuple[list[TemporalSelfEventV1], list[TemporalSelfEventV1]]:
        """Rows that became visible after their window was read: (never stored -> fold late, stored
        revisable rows whose available time moved -> store-only revisions)."""
        assert self._origin is not None
        found: dict[str, TemporalSelfEventV1] = {}
        plo = max(lo - timedelta(seconds=self._cfg.late_probe_sec), self._origin)
        if plo < lo:
            _, cands = await self._reader.read(plo, lo, ticks=False)
            found.update((e.event_id, e) for e in cands)
        for kind, sec in LATE_PROBE_OVERRIDES.items():
            klo = max(lo - timedelta(seconds=sec), self._origin)
            if klo < plo:
                _, cands = await self._reader.read(klo, plo, ticks=False, kinds=[kind])
                found.update((e.event_id, e) for e in cands)
        if not found:
            return [], []
        stored = await self._store.stored_available(found)
        revisions = [found[i] for i in sorted(stored) if found[i].source_kind in REVISABLE_KINDS
                     and stored[i] != available_at(found[i])]
        return [found[i] for i in sorted(set(found) - set(stored))], revisions

    async def _drop_moved(self, events: list[TemporalSelfEventV1]
                          ) -> tuple[list[TemporalSelfEventV1], list[TemporalSelfEventV1]]:
        """An in-window event that is already stored had its available time moved later after it
        was folded (e.g. an upsert that rewrites ``completed_at``): folding it again would count
        it twice under a new order key. A re-fold after a reset reads the same rows at the SAME
        available time, so those still fold.

        Returns (events to fold, store-only revisions). A moved REVISABLE_KINDS row (a drive whose
        witness or late ack landed after it was stored) is never folded again, but it is written so
        the store's revision branch can update the stored words (issue #4788, PR #4797 review)."""
        if not events:
            return events, []
        stored = await self._store.stored_available(e.event_id for e in events)
        moved_all = [e for e in events if e.event_id in stored and stored[e.event_id] != available_at(e)]
        revisions = [e for e in moved_all if e.source_kind in REVISABLE_KINDS]
        moved = [e for e in moved_all if e.source_kind not in REVISABLE_KINDS]
        if moved_all:
            ids = {e.event_id for e in moved_all}
            events = [e for e in events if e.event_id not in ids]
        if moved:
            self.moved_total += len(moved)
            logger.warning("temporal_self_moved_rows count=%d ids=%s", len(moved),
                           ",".join(e.event_id for e in moved[:5]))
        return events, revisions

    async def _window(self, lo: datetime, hi: datetime, now: datetime) -> None:
        cfg = self._cfg.reducer
        prev = self._state
        assert prev is not None
        ticks, events = await self._reader.read(lo, hi)
        events, revisions = await self._drop_moved(await self._store.allowed(events))
        late, late_revisions = await self._late(lo)
        late = await self._store.allowed(late)
        revisions = list({e.event_id: e for e in revisions + late_revisions}.values())

        def reduce():
            # Pure and CPU-bound (deep copies of a state up to ~1.2 MB, p95 0.23 s per window
            # measured on 10-09): off the event loop the admission runtime and /health share.
            s = advance_clock(fold(prev, ticks, events + late, cfg), hi, cfg)
            frame = build_frame(s, hi, cfg)
            s, days = drain_closed_days(s)
            return s, frame, days, _changed(prev, s)

        s, frame, days, changed = await asyncio.to_thread(reduce)
        arcs: dict[str, TemporalSelfArcV1] = {a.arc_id: a for a in changed}
        for d in days:
            arcs.update((a.arc_id, a) for a in d.arcs)
        await self._attach_bodies([a for a in arcs.values() if _needs_body(a)], events + late)
        state_gz = await asyncio.to_thread(pack_state, s)
        salience: dict[str, Optional[float]] = {}
        pending: dict = {}
        if self._salience is not None:
            try:
                salience, pending = await self._salience.score(events + late, now)
            except Exception:  # noqa: BLE001 - salience is never worth a stalled chronicle: NULL this window
                logger.warning("temporal_self_salience_failed window_lo=%s: stored NULL", lo.isoformat(), exc_info=True)
                salience, pending = {}, {}
        await self._store.commit_window(WindowWrite(
            state=s, watermark=hi, frame=frame, events=events, late_events=late, arcs=list(arcs.values()),
            days=days, now=now, origin=self._origin, expected_prev=self._stored_watermark, state_gz=state_gz,
            salience=salience, revisions=revisions))
        if self._committed is not None:
            self._committed(events + late, now)
        if self._salience is not None:
            self._salience.commit(pending, now)
        self._state, self._watermark, self._stored_watermark = s, hi, hi
        self.frame = frame
        self.windows += 1
        self.late_total += len(late)
        self.revision_candidates_total += len(revisions)
        for d in days:
            self.days_closed.append(d.day_id)
            logger.info("temporal_self_day_closed day=%s arcs=%d", d.day_id, len(d.arcs))
        _log_street(prev, [*s.arcs.values(), *(a for d in days for a in d.arcs)], events, cfg.street_arcs_per_day, cfg.tz_name)
        if late:
            logger.info("temporal_self_late_rows window_lo=%s count=%d kinds=%s", lo.isoformat(), len(late),
                        ",".join(sorted({e.source_kind for e in late})))
        if revisions:
            # A durable trace of the revision path (issue #4788): revision_candidates_total resets on restart.
            # A candidate is sent to the store; the store's _REVISED test decides whether the words change.
            logger.info("temporal_self_revision_rows window_lo=%s count=%d ids=%s", lo.isoformat(), len(revisions),
                        ",".join(e.event_id for e in revisions[:5]))

    async def _attach_bodies(self, arcs: list[TemporalSelfArcV1], window_events: list[TemporalSelfEventV1]) -> None:
        """One read per group of nearby arcs; ``body`` is set in place (on the state's arc or the
        closed day's copy, whichever is persisted)."""
        if not arcs:
            return
        spans = sorted(((body_window(a), a) for a in arcs), key=lambda x: (x[0][0], x[1].arc_id))
        groups: list[tuple[list[datetime], list]] = []
        for span, a in spans:
            if groups and span[0] - groups[-1][0][0] <= BODY_GROUP_SPAN:
                groups[-1][0][1] = max(groups[-1][0][1], span[1])
                groups[-1][1].append((span, a))
            else:
                groups.append(([span[0], span[1]], [(span, a)]))
        for (g0, g1), members in groups:
            rows = await self._reader.read_body(g0, g1)
            deferrals = {e.event_id: e for e in await self._store.deferrals(g0, g1)}
            deferrals.update((e.event_id, e) for e in window_events if e.source_kind == "visual_deferral")
            for (b0, b1), a in members:
                a.body = summarize_body(
                    [r for r in rows["cluster"] if b0 <= r["_t"] <= b1],
                    [r for r in rows["cabinet"] if b0 <= r["_t"] <= b1],
                    [r for r in rows["spike"] if b0 <= r["_t"] <= b1],
                    [e for e in deferrals.values() if b0 <= e.occurred_at <= b1],
                )

    async def _maybe_retention(self, now: datetime) -> None:
        if self._last_retention is not None and now - self._last_retention < RETENTION_EVERY:
            return
        self._last_retention = now
        try:
            self.last_retention = await self._store.retention(
                now, event_days=self._cfg.event_retention_days, arc_days=self._cfg.arc_retention_days,
                day_days=self._cfg.day_retention_days)
            if any(self.last_retention.values()):
                logger.info("temporal_self_retention deleted=%s", self.last_retention)
        except Exception:  # noqa: BLE001 - retention retries in RETENTION_EVERY; the chronicle goes on
            logger.warning("temporal_self_retention_failed", exc_info=True)

    # --- reporting ----------------------------------------------------------------------------

    def summary(self, now: datetime, *, windows: int) -> dict:
        wm = self._watermark
        f = self.frame
        return {
            "watermark": wm.isoformat() if wm else None,
            "lag_sec": round((now - wm).total_seconds(), 1) if wm else None,
            "windows": windows,
            "day_id": f.day_id if f else None,
            "active_arc": f.active_arc.arc_id if f and f.active_arc else None,
            "arcs_today": f.arcs_today_total if f else None,
            "skipped_today": f.skipped_at_or_before_watermark if f else None,
            "error": self.last_error,
        }

    def health(self) -> dict:
        now = self._now().astimezone(timezone.utc)
        return dict(self.summary(now, windows=self.windows), steps=self.steps, windows_total=self.windows,
                    late_total=self.late_total, moved_total=self.moved_total, events_refused=dict(list(self._store.refused.items())[-5:]),
                    events_refused_total=len(self._store.refused),
                    revision_candidates_total=self.revision_candidates_total, days_closed=self.days_closed[-7:], reset_reason=self.reset_reason,
                    origin=self._origin.isoformat() if self._origin else None, last_retention=self.last_retention,
                    ways=getattr(self._reader, "ways_receipt", None))
