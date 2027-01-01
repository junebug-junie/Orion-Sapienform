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
import inspect
import json
import logging
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from orion.memory.pages import juniper as _juniper
from orion.memory.pages.registry import FOLD_SPECS, selected_specs  # noqa: F401 -- re-exported for main.py
from orion.memory.pages.fold import (
    CURRENT_PAGE_SQL, MAX_VERSION_SQL, MAX_WIKI_LINKS, PERSON_FACT_KIND, PRODUCED_BY, FoldSpec, PageCheck,
    current_page_from_row, handle_map, retry_note, with_retry_note,
)
from orion.memory.pages.guard import (
    GuardReport, PageVersion, PinCheck, Veto, drop_removed, drop_vetoed, guard_report, page_refs, page_sentences, pin_check, pin_note, pin_retry_note, pins_for,
    veto_check, veto_note, veto_retry_note,
)
from orion.memory.pages.referents import (
    ALIAS_PAIRS_SQL, NameAlias, alias_note, aliases_from_rows, apply_referent_check, drop_notes, prompt_current,
    referent_retry_note,
)
from orion.memory.pages.guard_sql import (
    ATTEMPT_INSERT_SQL, ATTEMPTS_TODAY_SQL, VETO_REFUSED_TODAY_SQL, GUARD_UPSERT_SQL, TICK_UPSERT_SQL, VETO_TABLE_MISSING,
    VETO_VALVE_SQL, HISTORY_SQL, PROMPT_QUOTES_SQL, RECORD_SQL, REVIEWED_BEFORE_SQL, REVIEWED_SQL, LAST_ATTEMPT_BEFORE_SQL,
    HER_WORDS_UNREADABLE, REMOVED_FACT_PAGE_ALL_DROPPED, REMOVED_FACT_SENTENCES_DROPPED, VETO_NEWEST_SQL, VETO_SQL,
    TAKEN_BACK_SQL, episode_ids, error_counts, error_kinds, facts_to_check, gone_refs, guard_row, history_params, ids_by_kind,
    memories_to_check, prompt_quotes_from_rows,
    records_from_rows, versions_from_rows, vetoes_from_rows, with_prompt_quotes,
)

logger = logging.getLogger("orion-durable-runs.core_page_fold")

# Why a fold's model call failed, stored with the attempt and tick rows (codes only, never page text).
NO_GPU_SEAT = "no_gpu_seat"
LLM_TIMEOUT = "llm_timeout"
ANSWER_CUT = "answer_cut_at_max_tokens"
NO_GATEWAY_REPLY = "no_gateway_reply"
LLM_ERROR = "llm_error"

# The alias read failed: the referent check (#4428) did not run on this attempt.
NAME_ALIASES_UNREADABLE = "name_aliases_unreadable"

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


def llm_failure_kind(exc: BaseException) -> str:
    """One stored code for a failed fold call. ``llm_failed`` alone never said why (issue #4843)."""
    text = str(exc)
    # Three clocks: this caller's wait, the gateway's budget (raw.error timeout / upstream_timeout), cortex-exec's step.
    if isinstance(exc, TimeoutError) or any(s in text.lower() for s in ("timeout", "timed out")):
        return LLM_TIMEOUT
    if text.startswith(ANSWER_CUT):
        return ANSWER_CUT
    if "gpu_pool_unavailable" in text:
        return NO_GPU_SEAT
    if text.startswith("cortex_no_gateway_reply"):
        return NO_GATEWAY_REPLY
    return LLM_ERROR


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
    vetoes: int = 0
    pins_dropped: int = 0
    # A real attempt that spent an LLM call: stored in memory_page_fold_attempt (attempt_error: why not).
    attempted: bool = False
    attempt_error: str | None = None
    # The read of her verified quotes failed: tonight's pin fell back to the stricter rule (any quote a
    # source holds is pinned), so it may over-pin, never under-pin.
    her_words_error: str | None = None
    # memory_page_veto is not migrated: the fold ran with no vetoes. Stored as error kind veto_table_missing.
    veto_table_missing: bool = False
    # Veto fallback (#4157): sentences dropped from the live page with no model call.
    veto_fallback_dropped: int = 0
    # Notes for the attempt row's error kinds and the tick row (e.g. pinned_without_veto_valve).
    notes: list[str] = field(default_factory=list)
    # Issue #4428: name pairs the records hold as one referent (former -> current), read with the sources;
    # stored-page sentences that named one as two and were kept out of the prompt.
    name_aliases: int = 0
    alias_sentences_dropped: int = 0
    # Issue #5328: stored-page sentences that cite a removed person fact, kept out of the prompt (or, on a
    # veto fallback, out of the page it publishes).
    removed_fact_sentences_dropped: int = 0

    def as_dict(self, *, with_text: bool = True) -> dict[str, Any]:
        out = dict(self.__dict__)
        if not with_text:
            out.pop("page_text", None)
            out.pop("stored_text", None)
            errors = list(out.pop("errors", None) or ())
            out["error_kinds"] = error_kinds(errors, her_words_unreadable=bool(self.her_words_error))
            out["error_counts"] = error_counts(errors)
            if self.her_words_error and HER_WORDS_UNREADABLE not in out["error_counts"]:
                out["error_counts"] = dict(out["error_counts"], **{HER_WORDS_UNREADABLE: 1})
            # Exception reprs can echo a choked-on value; keep the type name only (Orion PR #4540).
            # Shapes: "IntegrityError: …", "store: IntegrityError: …", or a constant like
            # "bus publish failed" (no colon — kept whole; no page text).
            for key in ("error", "guard_error", "attempt_error", "her_words_error"):
                val = out.get(key)
                if val:
                    out[key] = _exception_type_only(val)
            check = out.get("check")
            if isinstance(check, dict):
                check = dict(check)
                # Nested check uses its own errors, never the outer list (veto/pin reassign outer after
                # check.as_dict() with ok=True — Orion PR #4540 r1 Q4).
                check_errors = list(check.pop("errors", None) or ())
                check["error_kinds"] = error_kinds(check_errors)
                check["error_counts"] = error_counts(check_errors)
                out["check"] = check
        return out


def _exception_type_only(val: str) -> str:
    """Sanitize an exception-field string for with_text=False logs/health.

    Prefer the exception class name from ``Type: msg`` or ``store: Type: msg``. A colon-free
    constant (``bus publish failed``) is kept whole — it holds no page text.
    """
    s = str(val).strip()
    if ":" not in s:
        return s
    parts = [p.strip() for p in s.split(":") if p.strip()]
    for part in parts:
        # Exception types are identifiers (no spaces); skip short prefixes like ``store``.
        if " " in part:
            continue
        if part[:1].isupper() or part.endswith(("Error", "Exception")):
            return part
    return parts[0] if parts else s


def _build_fold_prompt(spec: FoldSpec, sources: Any, shown: Any, *, allow_wiki_links: bool) -> str:
    try:
        params = inspect.signature(spec.prompt).parameters
    except (TypeError, ValueError):
        params = {}
    if "allow_wiki_links" in params:
        return spec.prompt(sources, shown, allow_wiki_links=allow_wiki_links)
    return spec.prompt(sources, shown)


def _check_folded_page(spec: FoldSpec, text: str, handles: Any, *, allow_wiki_links: bool) -> PageCheck:
    try:
        params = inspect.signature(spec.check).parameters
    except (TypeError, ValueError):
        params = {}
    if "max_wiki_links" in params:
        return spec.check(text, handles, max_wiki_links=MAX_WIKI_LINKS if allow_wiki_links else 0)
    return spec.check(text, handles)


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
        # Juniper's active vetoes on this page, read with the sources each tick (memory_page_veto).
        self._vetoes: list[Veto] = []
        # memory_page_veto missing at the last read (a half deploy): noted on every attempt row.
        self._veto_table_missing = False
        # The Denver date the veto fallback last ran (published or blocked): at most once a day.
        self._fallback_on: date | None = None
        # Name pairs the records hold as one referent (issue #4428), read with the sources each tick.
        # None: the read failed, so the referent check did not run (noted as NAME_ALIASES_UNREADABLE).
        self._aliases: list[NameAlias] | None = []

    async def _fetch(self) -> tuple[dict[str, list[dict]], dict | None, datetime | None, int]:
        params = {"cid": self.spec.concept_id, "by": PRODUCED_BY}
        rows: dict[str, list[dict]] = {}
        async with self.pool.connection() as conn:
            for name, sql in self.spec.source_sql.items():
                rows[name] = [dict(r) for r in await (await conn.execute(sql)).fetchall()]
            current = await (await conn.execute(CURRENT_PAGE_SQL, params)).fetchone()
            newest = await (await conn.execute(self.spec.newest_sql)).fetchone()
            top = await (await conn.execute(MAX_VERSION_SQL, params)).fetchone()
            try:   # last: a missing table must not cut the reads above short
                veto_rows = [dict(r) for r in await (await conn.execute(VETO_SQL, params)).fetchall()]
                veto_newest = await (await conn.execute(VETO_NEWEST_SQL, params)).fetchone()
            except _UndefinedTable:   # memory_page_veto not migrated yet: no vetoes, and say so
                await conn.rollback()
                veto_rows, veto_newest = [], None
                if not self._veto_table_missing:
                    logger.warning("core_page_fold_veto_table_missing page=%s: folding with no vetoes",
                                   self.spec.concept_id)
                self._veto_table_missing = True
            else:
                self._veto_table_missing = False
            try:   # after the vetoes: a failed read must not cut the reads above short
                self._aliases = aliases_from_rows(
                    [dict(r) for r in await (await conn.execute(ALIAS_PAIRS_SQL)).fetchall()])
            except Exception as exc:  # noqa: BLE001 -- the check cannot run tonight; say so, fold anyway
                try:
                    await conn.rollback()
                except Exception:  # noqa: BLE001 -- the reads that matter are already done
                    pass
                self._aliases = None
                logger.warning("core_page_fold_aliases_unreadable page=%s %s", self.spec.concept_id,
                               type(exc).__name__)
            veto_at = _aware((veto_newest or {}).get("veto_newest"))
            if veto_at is not None:
                try:
                    tried = await (await conn.execute(LAST_ATTEMPT_BEFORE_SQL, {
                        "cid": self.spec.concept_id, "day": self.now().astimezone(ZONE).date()})).fetchone()
                except _UndefinedTable:   # attempt table not migrated yet: the veto still counts
                    await conn.rollback()
                    tried = None
                last_try = _aware((tried or {}).get("last_attempt"))
                if last_try is not None and last_try >= veto_at:
                    veto_at = None   # an earlier night already tried with this veto: wait for new sources
        self._vetoes = vetoes_from_rows(veto_rows)
        # A veto set or undone since the current version is a change to fold, like a new source, for one
        # Denver night of tries (CORE_PAGE_FOLD_MAX_ATTEMPTS_PER_DAY); after that only new sources count.
        changed = [t for t in (_aware((newest or {}).get("newest")), veto_at) if t is not None]
        return (rows, dict(current) if current else None, max(changed) if changed else None,
                int((top or {}).get("v") or 0))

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
        """A half deploy is visible on every tick: while memory_page_veto does not exist (its migration not
        applied), the fold runs with no vetoes, so the attempt and tick rows carry VETO_TABLE_MISSING. One
        kind whichever read found it (this check, or the veto read in _fetch); on #4105 alone the same fact
        was pinned_without_veto_valve. Stops once the table exists. A failed check notes nothing."""
        try:
            async with self.pool.connection() as conn:
                row = await (await conn.execute(VETO_VALVE_SQL)).fetchone()
        except Exception:  # noqa: BLE001 -- DB away: the tick row cannot be written either
            return
        if row is not None and not (row or {}).get("ok") and VETO_TABLE_MISSING not in result.notes:
            result.notes.append(VETO_TABLE_MISSING)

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
                                     | set(result.notes)
                                     | ({VETO_TABLE_MISSING} if result.veto_table_missing else set())),
               "pinned_quotes": result.pinned_quotes,
               "pins_dropped": result.pins_dropped, "version": result.version if result.decision in ("folded", "veto_fallback") else None}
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
                fallback = await self._veto_fallback(today, now, rows, current, top_version, result,
                                                     dry_run=dry_run)
                if fallback is not None:
                    return fallback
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
        try:
            gone = await self._gone_facts(current, sources)
        except Exception as exc:  # noqa: BLE001 -- cannot tell what was removed: never fold on a guess
            result.decision, result.error = "db_unreadable", f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("core_page_fold_db_unreadable page=%s %s", self.spec.concept_id, result.error)
            return result
        handles = handle_map(sources)
        note = self._retry_note[1] if self._retry_note and self._retry_note[0] == today else None
        pin_quotes = bool(getattr(s, "core_page_pin_quotes", True))
        vetoes = list(self._vetoes)
        result.vetoes = len(vetoes)
        result.veto_table_missing = self._veto_table_missing
        if pin_quotes:
            sources = await self._with_her_words(sources, result)
        pins = pins_for(current.content if current else None, sources, vetoes) if pin_quotes else PinCheck()
        result.pinned_quotes = len(pins.pinned)
        pins.fallback = bool(result.her_words_error)
        aliases = list(self._aliases or [])
        result.name_aliases = len(aliases)
        if self._aliases is None:
            result.notes.append(NAME_ALIASES_UNREADABLE)
        # The stored page is fed back as "my current page": a sentence on it that names one referent as two
        # would be copied again (#4428), so the prompt never sees it. Pins still read the whole stored page.
        # The same goes for a sentence that cites a person fact since removed (#5328).
        kept = self._without_removed(current, gone, result)
        shown, result.alias_sentences_dropped = prompt_current(kept, aliases, sources)
        result.notes.extend(drop_notes(kept, shown, result.alias_sentences_dropped))
        wiki_links_on = bool(getattr(s, "core_page_wiki_links_enabled", True))
        prompt = _build_fold_prompt(self.spec, sources, shown, allow_wiki_links=wiki_links_on)
        for line in (alias_note(aliases), veto_note(vetoes), pin_note(pins, fallback=pins.fallback), note):
            prompt = with_retry_note(prompt, line)
        if not dry_run:
            self._attempts = {today: self._attempts.get(today, 0) + 1}
            result.attempted = True
            self._inflight = result
        started = time.monotonic()
        try:
            reply = await self.call_llm(prompt)
        except Exception as exc:  # noqa: BLE001 -- gateway/pool refusal or timeout: next tick retries
            result.decision, result.error = "llm_failed", f"{type(exc).__name__}: {exc}"[:300]
            result.notes.append(llm_failure_kind(exc))
            logger.warning("core_page_fold_llm_failed page=%s %s", self.spec.concept_id, result.error)
            return result
        result.latency_ms = int((time.monotonic() - started) * 1000)
        result.model = reply.get("model")
        check = apply_referent_check(
            _check_folded_page(self.spec, str(reply.get("text") or ""), handles, allow_wiki_links=wiki_links_on),
            aliases, handles,
        )
        result.check = check.as_dict()
        result.errors = list(check.errors)
        result.page_text = check.clean_text
        result.stored_text = check.stored_text
        if not check.ok:
            result.decision = "rejected"
            if not dry_run:   # a dry run never shapes the nightly prompt
                fresh = "\n".join(n for n in (retry_note(check.errors, check.sentence_count),
                                              referent_retry_note(check.errors, aliases)) if n)
                self._retry_note = (today, fresh) if fresh else None
            logger.warning("core_page_fold_rejected %s", json.dumps(result.as_dict(with_text=False)))
            return result
        vetoed = veto_check(check.stored_text, vetoes)
        if not vetoed.ok:
            # Vetoes attach to the claim (spec "Vetoes attach to the claim"): the fold must honor every one.
            returned = len(vetoed.claims) + len(vetoed.quotes)
            result.decision = "rejected"
            # Only the kinds that happened: the attempt row and the Hub read these kinds back.
            result.errors = [f"{kind}: {n}" for kind, n in (("vetoed_claim_returned", len(vetoed.claims)),
                                                            ("vetoed_quote_returned", len(vetoed.quotes))) if n]
            if not dry_run:
                self._retry_note = (today, veto_retry_note(returned))
            logger.warning("core_page_fold_rejected %s", json.dumps(result.as_dict(with_text=False)))
            return result
        if pin_quotes:
            pins = pin_check(current.content if current else None, check.stored_text, sources, vetoes)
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
        report = await self._guard(check.stored_text, version, now, pins, result, {src.ref for src in sources}, vetoes)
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

    async def _veto_fallback(self, today: date, now: datetime, rows: dict, current: Any, top_version: int,
                             result: FoldResult, *, dry_run: bool = False) -> FoldResult | None:
        """#4157: today's attempts are spent, at least one was refused for a veto, and the live page still
        says the vetoed claim. Publish the live page with the vetoed sentences dropped (``drop_vetoed``, no
        model call), once a Denver day. Refused (decision ``veto_fallback_blocked``) when the drop would
        leave no sentence or drop one of Juniper's pinned quotes (a claim veto keeps her words; a quote
        veto is how she removes them). A sentence citing a person fact since removed is dropped too
        (#5328): this version is new, so the next night may find no newer source and leave the claim up.
        When that sentence holds a pinned quote the whole fallback is blocked, the vetoed claim included:
        publishing the rest would be that new version. Blocked, the page stays older than the removal, so
        every next night folds again until a version ships.
        The facts cannot be read: ``db_unreadable``, nothing published, and the next tick tries again.
        None: the fallback does not apply."""
        vetoes = list(self._vetoes)
        if (dry_run or not vetoes or current is None or self._fallback_on == today
                or veto_check(current.content, vetoes).ok):
            return None
        try:
            async with self.pool.connection() as conn:
                row = await (await conn.execute(VETO_REFUSED_TODAY_SQL,
                                                {"cid": self.spec.concept_id, "day": today})).fetchone()
        except Exception as exc:  # noqa: BLE001 -- cannot tell the night was refused: do nothing
            logger.warning("core_page_fold_veto_fallback_unreadable page=%s %s", self.spec.concept_id,
                           f"{type(exc).__name__}: {exc}"[:200])
            return None
        if int((row or {}).get("n") or 0) < 1:
            return None
        sources = self.spec.sources(rows)
        try:
            gone = await self._gone_facts(current, sources)
        except Exception as exc:  # noqa: BLE001 -- cannot tell what was removed: never publish on a guess
            result.decision, result.error = "db_unreadable", f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("core_page_fold_db_unreadable page=%s %s", self.spec.concept_id, result.error)
            return result
        self._fallback_on = today
        result.attempted = True        # stored on memory_page_fold_attempt; no LLM call, no budget left anyway
        result.vetoes = len(vetoes)
        new_text, dropped = drop_vetoed(current.content, vetoes)
        result.veto_fallback_dropped = dropped
        left = self._without_removed(replace(current, content=new_text), gone, result)
        new_text = left.content if left is not None else ""
        pin_quotes = bool(getattr(self.settings, "core_page_pin_quotes", True))
        if pin_quotes and sources:
            sources = await self._with_her_words(sources, result)
        pins = pin_check(current.content, new_text, sources, vetoes) if pin_quotes else PinCheck()
        pins.fallback = bool(result.her_words_error)
        result.pinned_quotes, result.pins_dropped = len(pins.pinned), len(pins.dropped)
        if not page_sentences(new_text):
            result.decision, result.errors = "veto_fallback_blocked", ["veto_fallback_empty: 1"]
        elif not dropped or not veto_check(new_text, vetoes).ok:
            # The page as a whole still matches a veto that no single sentence does: nothing safe to drop.
            result.decision, result.errors = "veto_fallback_blocked", ["veto_fallback_still_vetoed: 1"]
        elif pins.dropped:
            result.decision = "veto_fallback_blocked"
            result.errors = [f"veto_fallback_pinned_quote: {len(pins.dropped)}"]
        if result.decision == "veto_fallback_blocked":
            logger.warning("core_page_fold_veto_fallback_blocked %s", json.dumps(result.as_dict(with_text=False)))
            return result
        version = top_version + 1
        result.version = version
        result.stored_text = new_text
        report = await self._guard(new_text, version, now, pins, result, {src.ref for src in sources}, vetoes)
        if report is not None:
            report.veto_fallback = dropped
            report.veto_fallback_removed_facts = result.removed_fact_sentences_dropped
        refs = page_refs(new_text)
        check = PageCheck(ok=True, stored_text=new_text, refs=refs, sentence_count=len(page_sentences(new_text)),
                          word_count=len(new_text.split()))
        hist = self.spec.history_row(check, version=version, now=now)
        corr = uuid.uuid5(uuid.NAMESPACE_URL, f"orion:core_page:{self.spec.concept_id}:v{version}")
        if not await self.publish(SELF_CONCEPT_CHANNEL, SELF_CONCEPT_KIND, hist, corr):
            result.decision, result.error = "publish_failed", "bus publish failed"
            self._fallback_on = None   # nothing shipped: the next tick may try again
            return result
        self._folded_on = today
        result.decision = "veto_fallback"
        result.errors = [f"veto_fallback: {dropped}"]
        if report is not None:
            await self._store_guard(report, hist.entry_id, now, result)
        logger.info("core_page_veto_fallback %s", json.dumps(result.as_dict(with_text=False)))
        return result

    @staticmethod
    def _without_removed(current: Any, gone: set[str], result: FoldResult) -> Any:
        """``drop_removed``, counted and noted on ``result``."""
        kept, result.removed_fact_sentences_dropped = drop_removed(current, gone)
        if result.removed_fact_sentences_dropped:
            result.notes.append(REMOVED_FACT_SENTENCES_DROPPED)
            if kept is None:
                result.notes.append(REMOVED_FACT_PAGE_ALL_DROPPED)
        return kept

    async def _gone_facts(self, current: Any, sources: list) -> set[str]:
        """The person facts the stored page cites that are no longer live (issue #5328), and the memories it cites
        that Juniper took back ("Forget this" on a question card). Raises when the database cannot say. The clock is read after the rows: a fact removed since the tick began is
        missing from ``sources`` and must not count as live."""
        refs = facts_to_check(current.content, sources) if current is not None else []
        memories = memories_to_check(current.content, sources) if current is not None else []
        if not refs and not memories:
            return set()
        rows, taken_back = [], []
        async with self.pool.connection() as conn:
            if refs:
                rows = [dict(r) for r in await (await conn.execute(
                    RECORD_SQL[PERSON_FACT_KIND], {"ids": ids_by_kind(refs)[PERSON_FACT_KIND]})).fetchall()]
            if memories:
                taken_back = [str(r["ref"]) for r in await (await conn.execute(TAKEN_BACK_SQL, {"ids": memories})).fetchall()]
        return gone_refs(refs, rows, self.now()) | set(taken_back)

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
                     result: FoldResult, source_refs: set[str], vetoes: list[Veto] = ()) -> GuardReport | None:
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
                              vetoes=vetoes, rolling_window=bool(getattr(self.spec, "rolling_window", False)),
                              reviewed_at=reviewed_at,
                              previous_reviewed_version=int(before) if before is not None else None,
                              judged_at=self.now())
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
    """One tool-free cortex call on ``CORE_PAGE_FOLD_ROUTE``. No ``gpu_lease`` option: the gateway
    takes its own pool lease for the call (config/gpu_pool.yaml routes). Thinking off: the page is
    short prose, and Qwen-family thinking eats ``max_tokens`` on prose."""
    from orion.cognition.cortex_payload_extract import (
        cortex_exec_failure_detail, cortex_payload_truncated, gateway_chat_fields_from_cortex_payload,
        has_gateway_chat_block,
    )
    from orion.cognition.model_output import AnswerCutAtMaxTokens
    from orion.core.bus.bus_schemas import BaseEnvelope, LLMMessage
    from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective

    async def call(prompt: str) -> dict[str, Any]:
        if bus is None:
            raise RuntimeError("no_bus")
        route = str(settings.core_page_fold_route)
        timeout = float(settings.core_page_fold_timeout_sec)
        payload = CortexClientRequest(
            mode="brain",
            route_intent="none",
            verb="core_page_fold",
            packs=[],
            options={
                "llm_route": route,
                "max_tokens": int(settings.core_page_fold_max_tokens),
                "temperature": 0.3,
                "purpose": "core_page_fold",
                "execution_lane": "background",
                # Keeps ``llm_route``. With no hold, a background llm_lane makes the gateway send the page to
                # metacog_background, the small lane CORE_PAGE_FOLD_ROUTE refuses (runner.verb_payload does the same).
                "llm_lane": "chat",
                "caller_messages_verbatim": True,
                "skip_brain_reply_context": True,
                "skip_unified_beliefs": True,
                "skip_autonomy_context": True,
                "skip_chat_stance_inputs": True,
                "no_write": True,
                "chat_template_kwargs": {"enable_thinking": False},
                "skip_spark_candidate_publish": True,
                "gateway_read_timeout_sec": timeout,
            },
            recall=RecallDirective(enabled=False),
            context=CortexClientContext(
                messages=[LLMMessage(role="user", content=prompt)],
                metadata={"purpose": "core_page_fold"},
            ),
        )
        corr = uuid.uuid4()
        reply_channel = f"orion:cortex:result:core-page-fold:{corr}"
        envelope = BaseEnvelope(kind="cortex.orch.request", source=source, correlation_id=corr,
                                reply_to=reply_channel, payload=payload.model_dump(mode="json"))
        request_channel = str(getattr(settings, "cortex_request_channel", "orion:cortex:request"))
        msg = await bus.rpc_request(request_channel, envelope, reply_channel=reply_channel,
                                    timeout_sec=timeout + 30.0, require_listener=True)
        decoded = bus.codec.decode(msg.get("data"))
        if not decoded.ok or decoded.envelope is None:
            raise RuntimeError(f"gateway_decode_failed:{decoded.error}")
        result = decoded.envelope.payload if isinstance(decoded.envelope.payload, dict) else {}
        if not has_gateway_chat_block(result):
            raise RuntimeError(f"cortex_no_gateway_reply:{str(cortex_exec_failure_detail(result) or 'no_reason')[:200]}")
        # Kept even if it reads like an error: a page may open on "the read timeout we fixed". The cite check
        # refuses real error text.
        fields = gateway_chat_fields_from_cortex_payload(result, drop_error_text=False)
        raw = fields.get("raw") if isinstance(fields.get("raw"), dict) else {}
        if raw.get("error"):
            raise RuntimeError(f"gateway_error:{raw.get('error')}")
        if cortex_payload_truncated(result):   # a page cut mid-thought is not tonight's page
            raise AnswerCutAtMaxTokens(f"{ANSWER_CUT}:{int(settings.core_page_fold_max_tokens)}")
        text = str(fields.get("content") or "")
        if not text.strip():
            raise RuntimeError("gateway_empty_text")
        meta = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
        return {"text": text, "model": raw.get("model") or meta.get("model")}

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
