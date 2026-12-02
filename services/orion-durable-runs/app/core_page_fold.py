"""Core memory pages: the nightly fold of Orion's pages (``page:juniper``, ``page:origin``, ``page:lately``).

Spec: docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md. The page
logic (sources, prompt, cite check) is each page's ``FOLD_SPEC`` (``orion/memory/pages/juniper.py``,
``orion/memory/pages/origin.py``, ``orion/memory/pages/lately.py``, shared parts in ``orion/memory/pages/fold.py``); this module only
decides when to fold, makes the one LLM call, and publishes the passing page. One
``CorePageFolder`` per page, each with its own once-a-day and attempt counts; ``run_folders_forever``
ticks them one after another, so two folds never hold the LLM seat at once.

Every CORE_PAGE_FOLD_POLL_SEC, inside the Denver window [CORE_PAGE_FOLD_HOUR_LOCAL,
CORE_PAGE_FOLD_END_HOUR_LOCAL):

1. A version already written today (Denver date), or published by this process today even if
   orion-sql-writer has not landed it yet -> ``done_today``.
2. CORE_PAGE_FOLD_MAX_ATTEMPTS_PER_DAY LLM calls spent today -> ``attempts_spent``.
3. A current version exists and no record it reads changed since it was written -> ``no_new_sources``.
4. Otherwise: load the records, one LLM call on CORE_PAGE_FOLD_ROUTE (the gateway leases the seat),
   ``check_page``. Pass -> the next version is published to orion-sql-writer (``folded``). Fail ->
   ``rejected`` with the check's errors; the next tick in the window tries again.

The manual trigger (``POST /core-pages/<slug>/fold``) runs step 4 now, at any hour; ``dry_run``
returns the page and its check without publishing. Every real attempt that spends an LLM call is
stored (``memory_page_fold_attempt``: decision, error kinds, pin counts; no page text), and the
first tick of a Denver day reads that day's count back, so a restart does not reset the budget.
Every nightly-loop tick, attempt or not, upserts its decision into ``memory_page_fold_tick`` (one row
per page, Denver day and decision: first and last time, count), so "no attempt row today" can be told
apart: the loop ran and had nothing to fold, spent its budget, was outside the window, or did not run.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from orion.memory.pages import juniper as _juniper
from orion.memory.pages.registry import FOLD_SPECS, selected_specs  # noqa: F401 -- re-exported for main.py
from orion.memory.pages.fold import (
    CURRENT_PAGE_SQL, MAX_VERSION_SQL, PRODUCED_BY, FoldSpec, current_page_from_row, handle_map, retry_note,
    with_retry_note,
)
from orion.memory.pages.guard import (
    GuardReport, PageVersion, PinCheck, guard_report, page_refs, pin_check, pin_note, pin_retry_note, pins_for,
)
from orion.memory.pages.guard_sql import (
    ATTEMPT_INSERT_SQL, ATTEMPTS_TODAY_SQL, GUARD_UPSERT_SQL, PINNED_WITHOUT_VETO_VALVE, TICK_UPSERT_SQL, VETO_VALVE_SQL,
    HISTORY_SQL, PROMPT_QUOTES_SQL, RECORD_SQL, REVIEWED_BEFORE_SQL, REVIEWED_SQL,
    episode_ids, error_kinds, guard_row, history_params, ids_by_kind, prompt_quotes_from_rows, records_from_rows,
    versions_from_rows, with_prompt_quotes,
)

logger = logging.getLogger("orion-durable-runs.core_page_fold")

try:
    from psycopg.errors import UndefinedTable as _UndefinedTable
except ImportError:  # pragma: no cover -- psycopg is in requirements; tests without it fake the error
    class _UndefinedTable(Exception):  # type: ignore[no-redef]
        pass

ZONE = ZoneInfo("America/Denver")
SELF_CONCEPT_CHANNEL = "orion:self_concept:history:write"
SELF_CONCEPT_KIND = "self_concept.history.write.v1"

CallLlm = Callable[[str], Awaitable[dict[str, Any]]]
Publish = Callable[[str, str, Any, uuid.UUID], Awaitable[bool]]


def _aware(value: Any) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def in_window(now: datetime, start_hour: int, end_hour: int) -> bool:
    local = now.astimezone(ZONE)
    return start_hour <= local.hour < end_hour


@dataclass
class FoldResult:
    at: str
    decision: str     # folded | would_write | rejected | llm_failed | done_today | attempts_spent | no_new_sources | ...
    page: str = ""
    dry_run: bool = False
    version: int | None = None
    current_version: int | None = None
    sources: int = 0
    check: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)
    page_text: str | None = None
    stored_text: str | None = None
    latency_ms: int | None = None
    model: str | None = None
    error: str | None = None
    # Flattening guard (#3553): flags and anchor comparisons for the new version (counts only), or
    # the reason the guard could not run. Flags never stop a fold; a dropped pinned quote does.
    guard: dict[str, Any] | None = None
    guard_error: str | None = None
    pinned_quotes: int = 0
    pins_dropped: int = 0
    # A real attempt that spent an LLM call: stored in memory_page_fold_attempt (attempt_error: why not).
    attempted: bool = False
    attempt_error: str | None = None
    # The read of her verified quotes failed: tonight's pin fell back to the stricter rule (any quote a
    # source holds is pinned), so it may over-pin, never under-pin.
    her_words_error: str | None = None
    # Notes for the attempt row's error kinds and the tick row (e.g. pinned_without_veto_valve).
    notes: list[str] = field(default_factory=list)

    def as_dict(self, *, with_text: bool = True) -> dict[str, Any]:
        out = dict(self.__dict__)
        if not with_text:
            out.pop("page_text", None)
            out.pop("stored_text", None)
        return out


class CorePageFolder:
    def __init__(self, *, settings: Any, pool: Any, call_llm: CallLlm, publish: Publish,
                 now: Callable[[], datetime] | None = None, spec: FoldSpec = _juniper.FOLD_SPEC,
                 lock: asyncio.Lock | None = None):
        self.spec = spec
        self.settings = settings
        self.pool = pool
        self.call_llm = call_llm
        self.publish = publish
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.last: FoldResult | None = None
        self._attempts: dict[date, int] = {}
        # The Denver date whose stored attempt count (memory_page_fold_attempt) was read back.
        self._attempts_restored: date | None = None
        # The real attempt this tick counted, if any: stored even when the tick raises after counting it.
        self._inflight: FoldResult | None = None
        # The Denver date this process last published a page. orion-sql-writer writes the row
        # asynchronously; a slow or rejecting writer must not make the next tick fold again.
        self._folded_on: date | None = None
        # The last real attempt today was over the cap or used a number no cited record holds: the next
        # attempt's prompt says so (fold.retry_note). Replaced by the next real reject (cleared when that
        # one has no such error), cleared on a fold, ignored on another Denver day; dry runs never set it.
        self._retry_note: tuple[date, str] | None = None
        # The last memory_page_fold_tick store error, so a missing table logs once, not every tick.
        self._tick_store_error: str | None = None
        # Shared by every page's folder (main.py passes one lock), so the nightly loop and a manual
        # trigger for another page never hold the fold seat at the same time.
        self._lock = lock or asyncio.Lock()

    async def _fetch(self) -> tuple[dict[str, list[dict]], dict | None, datetime | None, int]:
        params = {"cid": self.spec.concept_id, "by": PRODUCED_BY}
        rows: dict[str, list[dict]] = {}
        async with self.pool.connection() as conn:
            for name, sql in self.spec.source_sql.items():
                rows[name] = [dict(r) for r in await (await conn.execute(sql)).fetchall()]
            current = await (await conn.execute(CURRENT_PAGE_SQL, params)).fetchone()
            newest = await (await conn.execute(self.spec.newest_sql)).fetchone()
            top = await (await conn.execute(MAX_VERSION_SQL, params)).fetchone()
        return (rows, dict(current) if current else None,
                _aware((newest or {}).get("newest")), int((top or {}).get("v") or 0))

    async def tick_once(self, *, dry_run: bool = False, force: bool = False) -> FoldResult:
        """One decision. ``force``: skip the window / once-a-day / no-change gates (manual trigger).
        ``dry_run``: fold and check, publish nothing, count no attempt."""
        async with self._lock:
            self._inflight = None
            try:
                result = await self._tick(dry_run=dry_run, force=force)
            except Exception as exc:
                # The attempt was counted in memory; store it too, or a restart would hand it back.
                pending = self._inflight
                if pending is not None and pending.attempted:
                    pending.decision, pending.error = "error", f"{type(exc).__name__}: {exc}"[:300]
                    await self._record_attempt(pending)
                    self.last = pending
                    await self._record_tick(pending)
                elif not dry_run:
                    # Raised before an attempt was counted: still a heartbeat, so the night does not read
                    # as "the loop did not run".
                    await self._record_tick(FoldResult(at=self.now().isoformat(), decision="error",
                                                       page=self.spec.concept_id))
                raise
            if not dry_run:
                await self._note_valve(result)
                if result.attempted:
                    await self._record_attempt(result)
                await self._record_tick(result)
                self.last = result
            return result

    async def _note_valve(self, result: FoldResult) -> None:
        """The pin ships with no per-quote valve until the veto table (#4112) exists: say so on the attempt
        and tick rows, so a pin running without a veto is visible. Stops once the table exists. A failed
        read notes nothing (unknown is not "missing")."""
        if not bool(getattr(self.settings, "core_page_pin_quotes", True)):
            return
        try:
            async with self.pool.connection() as conn:
                row = await (await conn.execute(VETO_VALVE_SQL)).fetchone()
        except Exception:  # noqa: BLE001 -- DB away: the tick row cannot be written either
            return
        if row is not None and not (row or {}).get("ok") and PINNED_WITHOUT_VETO_VALVE not in result.notes:
            result.notes.append(PINNED_WITHOUT_VETO_VALVE)

    async def _record_tick(self, result: FoldResult) -> None:
        """The heartbeat: this tick's decision, one row per page, Denver day and decision. Never raises."""
        at = datetime.fromisoformat(result.at)
        row = {"concept_id": self.spec.concept_id, "local_date": at.astimezone(ZONE).date(),
               "decision": result.decision or "unknown", "at": at, "notes": list(result.notes)}
        try:
            async with self.pool.connection() as conn:
                await conn.execute(TICK_UPSERT_SQL, row)
        except Exception as exc:  # noqa: BLE001 -- a heartbeat; the fold itself is unaffected
            err = f"{type(exc).__name__}: {exc}"[:200]
            if err != self._tick_store_error:
                logger.warning("core_page_fold_tick_store_failed page=%s %s", self.spec.concept_id, err)
            self._tick_store_error = err
            return
        self._tick_store_error = None

    async def _restore_attempts(self, today: date) -> None:
        """Once per Denver day: today's stored attempt count, so a restart keeps the budget."""
        if self._attempts_restored == today:
            return
        try:
            async with self.pool.connection() as conn:
                row = await (await conn.execute(ATTEMPTS_TODAY_SQL, {"cid": self.spec.concept_id, "day": today})).fetchone()
        except Exception as exc:  # noqa: BLE001 -- table not migrated or DB away: the in-memory count stands
            logger.warning("core_page_fold_attempts_unreadable page=%s %s", self.spec.concept_id,
                           f"{type(exc).__name__}: {exc}"[:200])
            return
        self._attempts_restored = today
        stored = int((row or {}).get("n") or 0)
        if stored > self._attempts.get(today, 0):
            self._attempts = {today: stored}

    async def _record_attempt(self, result: FoldResult) -> None:
        at = datetime.fromisoformat(result.at)
        row = {"attempt_id": str(uuid.uuid4()), "concept_id": self.spec.concept_id, "attempted_at": at,
               "local_date": at.astimezone(ZONE).date(), "decision": result.decision,
               "error_kinds": sorted(set(error_kinds(result.errors, her_words_unreadable=bool(result.her_words_error)))
                                     | set(result.notes)),
               "pinned_quotes": result.pinned_quotes,
               "pins_dropped": result.pins_dropped, "version": result.version if result.decision == "folded" else None}
        try:
            async with self.pool.connection() as conn:
                await conn.execute(ATTEMPT_INSERT_SQL, row)
        except Exception as exc:  # noqa: BLE001 -- the attempt happened; only its record is lost
            result.attempt_error = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("core_page_fold_attempt_store_failed page=%s %s", self.spec.concept_id, result.attempt_error)

    async def _tick(self, *, dry_run: bool, force: bool) -> FoldResult:
        now = self.now()
        today = now.astimezone(ZONE).date()
        result = FoldResult(at=now.isoformat(), decision="", page=self.spec.concept_id, dry_run=dry_run)
        s = self.settings
        if not force and not in_window(now, int(s.core_page_fold_hour_local), int(s.core_page_fold_end_hour_local)):
            result.decision = "outside_window"
            return result
        try:
            rows, current_row, newest, top_version = await self._fetch()
        except Exception as exc:  # noqa: BLE001 -- DB away: say so, try next tick
            result.decision, result.error = "db_unreadable", f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("core_page_fold_db_unreadable page=%s %s", self.spec.concept_id, result.error)
            return result
        current = current_page_from_row(current_row)
        written_at = current.created_at if current is not None else None
        result.current_version = current.version if current is not None else None
        if not force:
            if self._folded_on == today or (written_at is not None and written_at.astimezone(ZONE).date() == today):
                result.decision = "done_today"
                return result
            await self._restore_attempts(today)
            if self._attempts.get(today, 0) >= int(s.core_page_fold_max_attempts_per_day):
                result.decision = "attempts_spent"
                return result
            if written_at is not None and newest is not None and newest <= written_at:
                result.decision = "no_new_sources"
                return result
        sources = self.spec.sources(rows)
        result.sources = len(sources)
        if not sources:
            result.decision = "no_sources"
            return result
        handles = handle_map(sources)
        note = self._retry_note[1] if self._retry_note and self._retry_note[0] == today else None
        pin_quotes = bool(getattr(s, "core_page_pin_quotes", True))
        if pin_quotes:
            sources = await self._with_her_words(sources, result)
        pins = pins_for(current.content if current else None, sources) if pin_quotes else PinCheck()
        result.pinned_quotes = len(pins.pinned)
        pins.fallback = bool(result.her_words_error)
        prompt = with_retry_note(with_retry_note(self.spec.prompt(sources, current),
                                                 pin_note(pins, fallback=pins.fallback)), note)
        if not dry_run:
            self._attempts = {today: self._attempts.get(today, 0) + 1}
            result.attempted = True
            self._inflight = result
        started = time.monotonic()
        try:
            reply = await self.call_llm(prompt)
        except Exception as exc:  # noqa: BLE001 -- gateway/pool refusal or timeout: next tick retries
            result.decision, result.error = "llm_failed", f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("core_page_fold_llm_failed page=%s %s", self.spec.concept_id, result.error)
            return result
        result.latency_ms = int((time.monotonic() - started) * 1000)
        result.model = reply.get("model")
        check = self.spec.check(str(reply.get("text") or ""), handles)
        result.check = check.as_dict()
        result.errors = list(check.errors)
        result.page_text = check.clean_text
        result.stored_text = check.stored_text
        if not check.ok:
            result.decision = "rejected"
            if not dry_run:   # a dry run never shapes the nightly prompt
                fresh = retry_note(check.errors, check.sentence_count)
                self._retry_note = (today, fresh) if fresh else None
            logger.warning("core_page_fold_rejected %s", json.dumps(result.as_dict(with_text=False)))
            return result
        if pin_quotes:
            pins = pin_check(current.content if current else None, check.stored_text, sources)
            pins.fallback = bool(result.her_words_error)
            result.pins_dropped = len(pins.dropped)
            if pins.dropped:
                # The one gate of the flattening guard: Juniper's quoted words never silently leave a page.
                # Counts only: the quotes are Juniper's words and must not reach logs or /health.
                result.decision = "rejected"
                result.errors = [f"dropped_pinned_quote: {len(pins.dropped)} of {len(pins.pinned)}"]
                if not dry_run:
                    self._retry_note = (today, pin_retry_note(len(pins.dropped)))
                logger.warning("core_page_fold_rejected %s", json.dumps(result.as_dict(with_text=False)))
                return result
        version = top_version + 1
        result.version = version
        report = await self._guard(check.stored_text, version, now, pins, result, {src.ref for src in sources})
        if dry_run:
            result.decision = "would_write"
            return result
        row = self.spec.history_row(check, version=version, now=now)
        corr = uuid.uuid5(uuid.NAMESPACE_URL, f"orion:core_page:{self.spec.concept_id}:v{version}")
        if not await self.publish(SELF_CONCEPT_CHANNEL, SELF_CONCEPT_KIND, row, corr):
            result.decision, result.error = "publish_failed", "bus publish failed"
            return result
        self._folded_on = today
        self._retry_note = None
        result.decision = "folded"
        if report is not None:
            await self._store_guard(report, row.entry_id, now, result)
        logger.info("core_page_folded %s", json.dumps(result.as_dict(with_text=False)))
        return result

    async def _with_her_words(self, sources: list, result: FoldResult) -> list:
        """Episode sources with their verified chat_prompt evidence quotes (Juniper's own words), so the
        pin holds only her words. Unreadable: fail closed, never open. Each episode source's whole text
        counts as hers tonight (the rule before speakers were checked), so a quote of hers cannot slip
        out unpinned; at worst a phrase of Orion's is pinned for one night. The reason is noted."""
        ids = episode_ids(src.ref for src in sources)
        if not ids:
            return sources
        try:
            async with self.pool.connection() as conn:
                rows = [dict(r) for r in await (await conn.execute(PROMPT_QUOTES_SQL, {"ids": ids})).fetchall()]
        except Exception as exc:  # noqa: BLE001 -- fail closed: over-pin for a night, never under-pin
            result.her_words_error = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("core_page_fold_prompt_quotes_unreadable page=%s %s", self.spec.concept_id,
                           result.her_words_error)
            return with_prompt_quotes(sources, {src.ref: [src.text] for src in sources})
        return with_prompt_quotes(sources, prompt_quotes_from_rows(rows))

    async def _guard(self, stored_text: str, version: int, now: datetime, pins: PinCheck,
                     result: FoldResult, source_refs: set[str]) -> GuardReport | None:
        """Flags for the new version against the previous one, the fixed anchor (last reviewed
        version, else v1) and the 7-day rolling anchor. Never stops the fold: a failure is noted."""
        params = history_params(self.spec.concept_id)
        try:
            async with self.pool.connection() as conn:
                history = versions_from_rows(
                    [dict(r) for r in await (await conn.execute(HISTORY_SQL, params)).fetchall()])
                try:
                    reviewed_row = await (await conn.execute(REVIEWED_SQL, params)).fetchone()
                    before_row = (await (await conn.execute(
                        REVIEWED_BEFORE_SQL, {**params, "at": history[-1].created_at})).fetchone()
                        if reviewed_row and history else None)
                except _UndefinedTable:   # review table not migrated yet: the anchor falls back to v1
                    await conn.rollback()
                    reviewed_row = before_row = None
                refs = [r for v in history for r in page_refs(v.content)] + page_refs(stored_text)
                rows: list[dict] = []
                for kind, ids in ids_by_kind(refs, queryable=True).items():
                    rows.extend(dict(r) for r in await (await conn.execute(RECORD_SQL[kind], {"ids": ids})).fetchall())
        except Exception as exc:  # noqa: BLE001 -- flags are not gates
            result.guard_error = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("core_page_guard_unreadable page=%s %s", self.spec.concept_id, result.guard_error)
            return None
        reviewed = (reviewed_row or {}).get("version") if reviewed_row else None
        reviewed_at = _aware((reviewed_row or {}).get("reviewed_at")) if reviewed_row else None
        before = (before_row or {}).get("version") if before_row else None
        report = guard_report(self.spec.concept_id, PageVersion(version=version, content=stored_text, created_at=now),
                              history, reviewed_version=int(reviewed) if reviewed is not None else None,
                              records=records_from_rows(refs, rows), pins=pins, source_refs=source_refs,
                              rolling_window=bool(getattr(self.spec, "rolling_window", False)),
                              reviewed_at=reviewed_at,
                              previous_reviewed_version=int(before) if before is not None else None)
        result.guard = report.summary()
        return report

    async def _store_guard(self, report: GuardReport, entry_id: str, now: datetime, result: FoldResult) -> None:
        try:
            async with self.pool.connection() as conn:
                await conn.execute(GUARD_UPSERT_SQL, guard_row(report, entry_id=entry_id, computed_at=now))
        except Exception as exc:  # noqa: BLE001 -- the page is published; only the flags row is lost
            result.guard_error = f"store: {type(exc).__name__}: {exc}"[:300]
            logger.warning("core_page_guard_store_failed page=%s %s", self.spec.concept_id, result.guard_error)
            return
        if report.flags:
            logger.warning("core_page_guard_flags %s", json.dumps(report.summary()))

    async def run_forever(self, stop: asyncio.Event) -> None:
        await run_folders_forever([self], stop)

    def health(self) -> dict[str, Any] | None:
        return self.last.as_dict(with_text=False) if self.last else None


async def run_folders_forever(folders: list[CorePageFolder], stop: asyncio.Event) -> None:
    """Tick every page's folder in turn, then sleep CORE_PAGE_FOLD_POLL_SEC. One at a time, so two
    pages never hold the fold seat at once."""
    if not folders:
        return
    interval = max(60.0, float(folders[0].settings.core_page_fold_poll_sec))
    while not stop.is_set():
        for folder in folders:
            if stop.is_set():
                break
            try:
                await folder.tick_once()
            except Exception:  # noqa: BLE001 -- log, try next tick (the window allows several)
                logger.exception("core_page_fold_tick_failed page=%s", folder.spec.concept_id)
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass


async def record_not_started(pool: Any, concept_ids: list[str], reason: str,
                             now: datetime | None = None) -> int:
    """The folders never started (main.py ``core_page_fold_not_started``, e.g. no bus): one tick row per page
    for today, decision ``not_started``, the reason in notes. Returns the rows written; 0 when the database
    is unreachable too (then nothing can record it but the log)."""
    at = now or datetime.now(timezone.utc)
    written = 0
    for cid in concept_ids:
        row = {"concept_id": cid, "local_date": at.astimezone(ZONE).date(), "decision": "not_started", "at": at,
               "notes": [reason]}
        try:
            async with pool.connection() as conn:
                await conn.execute(TICK_UPSERT_SQL, row)
            written += 1
        except Exception as exc:  # noqa: BLE001 -- DB away or table missing: only the log remains
            logger.warning("core_page_fold_not_started_unrecorded page=%s %s", cid, f"{type(exc).__name__}: {exc}"[:200])
    return written


async def run_not_started_forever(pool: Any, concept_ids: list[str], reason: str, stop: asyncio.Event,
                                  interval_sec: float = 3600.0, now: Callable[[], datetime] | None = None) -> None:
    """While the folders are not running: one not_started row per page per Denver day (retried hourly
    until the day's rows are written)."""
    clock = now or (lambda: datetime.now(timezone.utc))
    done: date | None = None
    while not stop.is_set():
        today = clock().astimezone(ZONE).date()
        if done != today and await record_not_started(pool, concept_ids, reason, clock()) == len(concept_ids):
            done = today
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_sec)
        except asyncio.TimeoutError:
            pass


def bus_llm_caller(bus: Any, settings: Any, source: Any) -> CallLlm:
    """One tool-free gateway call on ``CORE_PAGE_FOLD_ROUTE``. No ``gpu_lease`` option: the gateway
    takes its own pool lease for the call (config/gpu_pool.yaml routes). Thinking off: the page is
    short prose, and Qwen-family thinking eats ``max_tokens`` on prose."""
    from orion.core.bus.bus_schemas import BaseEnvelope, ChatRequestPayload, LLMMessage

    async def call(prompt: str) -> dict[str, Any]:
        if bus is None:
            raise RuntimeError("no_bus")
        route = str(settings.core_page_fold_route)
        timeout = float(settings.core_page_fold_timeout_sec)
        payload = ChatRequestPayload(
            messages=[LLMMessage(role="user", content=prompt)],
            route=route,
            options={
                "llm_route": route,
                "max_tokens": int(settings.core_page_fold_max_tokens),
                "temperature": 0.3,
                "purpose": "core_page_fold",
                "chat_template_kwargs": {"enable_thinking": False},
                "skip_spark_candidate_publish": True,
                "gateway_read_timeout_sec": timeout,
            },
        )
        corr = uuid.uuid4()
        reply_channel = f"orion:exec:result:LLMGatewayService:{corr}"
        envelope = BaseEnvelope(kind="llm.chat.request", source=source, correlation_id=corr,
                                reply_to=reply_channel, payload=payload.model_dump(mode="json"))
        msg = await bus.rpc_request(settings.llm_intake_channel, envelope, reply_channel=reply_channel,
                                    timeout_sec=timeout + 30.0, require_listener=True)
        decoded = bus.codec.decode(msg.get("data"))
        if not decoded.ok or decoded.envelope is None:
            raise RuntimeError(f"gateway_decode_failed:{decoded.error}")
        result = decoded.envelope.payload if isinstance(decoded.envelope.payload, dict) else {}
        raw = result.get("raw") if isinstance(result.get("raw"), dict) else {}
        if raw.get("error"):
            raise RuntimeError(f"gateway_error:{raw.get('error')}")
        text = str(result.get("content") or result.get("text") or "")
        if not text.strip():
            raise RuntimeError("gateway_empty_text")
        return {"text": text, "model": raw.get("model") or result.get("model")}

    return call


def service_source(settings: Any):
    from orion.core.bus.bus_schemas import ServiceRef

    return ServiceRef(name=settings.service_name, version=settings.service_version, node=settings.node_name)


def bus_publisher(bus: Any, source: Any) -> Publish:
    """Publish one row as a ``BaseEnvelope`` (reconnecting once on a dropped connection). False on failure."""
    from orion.core.bus.bus_schemas import BaseEnvelope
    from orion.core.bus.resilience import publish_with_reconnect

    async def publish(channel: str, kind: str, model: Any, corr: uuid.UUID) -> bool:
        try:
            await publish_with_reconnect(
                bus, channel,
                BaseEnvelope(kind=kind, source=source, correlation_id=corr, payload=model.model_dump(mode="json")),
                log_label="core_page_fold_publish")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("core_page_fold_publish_failed channel=%s err=%s", channel, exc)
            return False

    return publish
