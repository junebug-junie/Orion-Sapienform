"""The work agenda in Prime's loop (issue #5158): the reads, the saving, the wakes, the two larger moves, and Juniper's answers.

Contract: docs/superpowers/plans/2026-12-16-prime-presence-stage-d-build.md. Every rule is in orion/prime/agenda.py; this module does the I/O.
``AgendaSide`` is the part of ``PrimeRuntime`` (app/prime_loop.py) that holds it. It is on when PRIME_EXPLORER_URL is set.

* One copy in memory, ``self.agenda``. orion-mind alone writes it. Each rule runs on the copy as it is after the last wait, with no wait in
  between, so a thought, a tick and an HTTP request never undo each other. Only the save is locked.
* An agenda that could not be read stays None with the reason. Nothing is admitted, answered or saved then: an empty one is never put over it.
* A look Prime asks for goes out through cortex and comes back as ``POST /agenda/looks`` while the loop still waits for cortex's reply. No lock is
  held over that wait, or the two would wait for each other.
* An investigation or a review (issue #5159, step 7b) is saved on the agenda first and then sent through cortex to orion-durable-runs, which does the
  work. How it stands is read there once a minute while one is open. After a restart, or when cortex gave no answer, that same read finds the run.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import urllib.parse
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Callable, Optional, Sequence
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from orion.core.bus.async_service import RpcPublishedToNobody
from orion.core.bus.bus_schemas import BaseEnvelope
from orion.exploration import commission_work
from orion.exploration.commission_look import LookAnswerV1, plan_request, result_of
from orion.prime import hunger as hg
from orion.prime.acts import thought_act
from orion.prime.agenda import (ITEM_TTL, LOOK_BACK, WORK_OPEN, admit, answer as answer_agenda, ask_work, commission, end_work, hear_looks, hear_work,
                                new_agenda, pick_agenda_wake, refresh, ripe_threads, stop_agenda_clocks, take_up, wake_held_by)
from orion.prime.agenda_acts import (COMMISSION_COMPONENT, STEER_COMPONENT, WORK_COMPONENT, commission_act, look_outcome, steer_act, steer_outcome, steers,
                                     work_act, work_outcome)
from orion.prime.answers import LeftOut, read_answers, read_look, read_steer, read_work
from orion.prime.processes import ProcessInputs, Shown, process_lines
from orion.prime.state import touch_concern
from orion.prime.thought import FrameInputs, InvestigateMoveV1, RequestReviewMoveV1, SteerMoveV1, work_moves
from orion.regulation.arousal_read import read_arousal_async
from orion.schemas.agenda import (EXPLORATION_FINDING_CHANNEL, PRIME_AGENDA_CHANNEL, PRIME_AGENDA_KEY, PRIME_AGENDA_KIND, REASON_CAP, REQUEST_REF,
                                  TARGETS_MAX, THINGS_MAX, THREAD_REF, AgendaAnswerV1, AgendaFindingsPageV1, AgendaFindingV1, AgendaThreadV1,
                                  AnswerAction, CommissionedLookReportV1, CommissionedLookV1, ExplorationFindingStoredV1, Id,
                                  PrimeAgendaChangedV1, PrimeAgendaV1, Ref)
from orion.schemas.exploration import Domain
from orion.schemas.exploration_commission import REPORTS_MAX, CommissionReportsV1, CommissionRequestV1
from orion.schemas.working_context import WorkingContextV1

from .process_reads import read_processes, rows

logger = logging.getLogger("orion-mind.prime")

FINDINGS_READ_SEC = 60.0        # a nudge reads at once
FINDINGS_PAGE = 200
MISSES_PATH = "/expecting/findings"    # orion-durable-runs
PAGES_MAX = 20                  # 4,000 findings in 72 h
RESAVE_SEC = 60.0               # ``as_of`` tells a reader that orion-mind is alive
CONTEXT_LIMIT = 50
WORK_READ_SEC = 60.0
CORTEX_CHANNEL = "orion:cortex:exec:request:background"
CORTEX_REPLY_PREFIX = "orion:exec:result:"
CORTEX_TIMEOUT_SEC = 20.0       # the verb's own wait for orion-mind is 8 s
ACCEPT_TRIED_FOR = timedelta(hours=2)
REFUSAL_NOTE_SLOTS = 5
REFUSAL_SLOT_CAP = 80
_REFUSAL_PREFIX_RE = re.compile(r"^the answer (?P<act>.+?) for thread (?P<tid>\S+?)(?: was not carried out)?: (?P<why>.+)$")


def _compact_refusal(text: str, cap: int = REFUSAL_SLOT_CAP) -> str:
    """Keep action, thread_id, and reason in one bounded slot so 2-5 refusals survive _thought_close_note's base[:500]."""
    m = _REFUSAL_PREFIX_RE.match(text)
    short = f"{m.group('act')} {m.group('tid')}: {m.group('why')}" if m else text
    return short if len(short) <= cap else short[: cap - 1].rstrip() + "…"


DIRECTION_NOTE_MAX = 120    # six ids


def direction_note(ids: Sequence[str]) -> str:
    """The directions a thought gave, on its act's close note. Whole ids only: ones that do not fit are counted, never cut."""
    for n in range(len(ids), 0, -1):
        left = len(ids) - n
        note = "directions: " + ", ".join(ids[:n]) + (f", and {left} more" if left else "")
        if len(note) <= DIRECTION_NOTE_MAX:
            return note
    return ""


def _refusal_note_tail(problems: list[str]) -> str:
    if not problems:
        return ""
    slots = [_compact_refusal(p) for p in problems[:REFUSAL_NOTE_SLOTS]]
    extra = len(problems) - REFUSAL_NOTE_SLOTS
    if extra > 0:
        slots.append(f"+{extra} more")
    return f" ({'; '.join(slots)})"


def _tell_problems(problems: list[str]) -> str:
    slots = [p if len(p) <= 115 else p[:114].rstrip() + "…" for p in problems[:REFUSAL_NOTE_SLOTS]]
    extra = len(problems) - REFUSAL_NOTE_SLOTS
    if extra > 0:
        slots.append(f"+{extra} more")
    return "; ".join(slots)[:600]


class JuniperAnswerV1(BaseModel):
    """``POST /agenda/{id}/answer``. The id is a thread, or the request_id of a look Prime asked for (narrow, widen, stop)."""

    model_config = ConfigDict(extra="forbid")

    action: AnswerAction
    reason: Optional[str] = Field(default=None, max_length=REASON_CAP)
    item_ids: list[Id] = Field(default_factory=list, max_length=TARGETS_MAX)
    with_thread_id: Optional[Id] = None
    prefer_refs: list[Ref] = Field(default_factory=list, max_length=THINGS_MAX)
    avoid_refs: list[Ref] = Field(default_factory=list, max_length=THINGS_MAX)
    domains: list[Domain] = Field(default_factory=list, max_length=5)


class AgendaUnread(Exception):
    """The agenda is not in memory, so nothing can be said about it or done with it."""


class AgendaSide:
    _direction_note_ids: Sequence[str] = ()    # the directions this thought gave, for its close note
    """Uses the loop's own parts: ``s``, ``bus``, ``clock``, ``source``, ``state``, ``_read``, ``_post``, ``_tell``, ``_open``, ``_close``, ``_presence_step``."""

    def _agenda_init(self) -> None:
        self.agenda: Optional[PrimeAgendaV1] = None
        self.agenda_unread: Optional[str] = "it has not been read yet"
        self.findings_error: Optional[str] = "no read yet"
        self.findings_read_at: Optional[datetime] = None
        self._findings_tried_at: Optional[datetime] = None
        self._findings_nudged = False
        self._regions: Optional[dict[str, str]] = None
        self._held: list[str] = []
        self._closed_chains: set[str] = set()
        self._agenda_pauses: list[tuple[datetime, datetime]] = []    # while the agenda was unread
        self._agenda_saved: Optional[tuple[str, int]] = None
        self._agenda_saved_at = 0.0
        self._agenda_lock = asyncio.Lock()
        self._wake_thread: Optional[AgendaThreadV1] = None
        self._thought_thread: Optional[str] = None                    # the thread that started the thought under way
        self._looks_waited: dict[str, CommissionedLookV1] = {}
        self._work_tried_at: Optional[datetime] = None
        self._work_unconfirmed = False                                # the last work asked for was sent, and no answer said that it started
        self._agenda_acts_closed: set[str] = set()
        self._accepts_done: set[str] = set()
        self._accepts_tried_at: Optional[datetime] = None
        self._agenda_body = "unknown"
        self._agenda_held_by: Optional[str] = None                    # what kept a ripe thread back at the last tick, for the log
        self.query_processes = rows    # injectable, so a test never opens a socket

    # --- settings -----------------------------------------------------------------------------------------------------------
    def _agenda_on(self) -> bool:
        return bool(str(getattr(self.s, "PRIME_EXPLORER_URL", "") or "").strip())

    def _agenda_ttl(self) -> timedelta:
        return timedelta(hours=float(getattr(self.s, "AGENDA_ITEM_TTL_HOURS", ITEM_TTL.total_seconds() / 3600)))

    def _agenda_budget(self) -> int:
        return int(getattr(self.s, "AGENDA_DAILY_BUDGET", 8))

    def _work_moves(self) -> tuple[str, ...]:
        return work_moves(self.s) if self._agenda_on() else ()

    def _agenda_wakes(self) -> bool:
        return bool(getattr(self.s, "AGENDA_WAKES", True))

    # --- the saved value -------------------------------------------------------------------------------------------------------
    async def _load_agenda(self) -> None:
        if not self._agenda_on() or self.agenda is not None:
            return
        agenda = why = None
        try:
            raw = await self.bus.redis.get(PRIME_AGENDA_KEY)
        except Exception as exc:  # noqa: BLE001 -- tried again next tick
            why = f"Redis did not answer ({type(exc).__name__})"
        else:
            try:
                agenda = PrimeAgendaV1.model_validate_json(raw) if raw else new_agenda(self.clock())
            except ValueError as exc:
                why = f"the saved agenda does not parse ({' '.join(str(exc).split())[:160]})"
        if agenda is None:
            if why != self.agenda_unread:
                logger.error("prime_agenda_unread reason=%s (it is kept as it is, and nothing is saved over it)", why)
            self.agenda_unread = why
            return
        if self.agenda is not None:  # another caller read it while this one waited
            return
        self._agenda_saved = (agenda.epoch, agenda.seq) if raw else None
        for paused_from, now in self._agenda_pauses:
            agenda = stop_agenda_clocks(agenda, paused_from, now)
        self.agenda, self.agenda_unread, self._agenda_pauses = agenda, None, []
        logger.info("prime_agenda_loaded new=%s epoch=%s seq=%d threads=%d", not raw, agenda.epoch, agenda.seq, len(agenda.threads))

    def _stop_agenda_clocks(self, paused_from: datetime, now: datetime) -> None:
        if not self._agenda_on():
            return
        if self.agenda is None:
            self._agenda_pauses.append((paused_from, now))
        else:
            self.agenda = stop_agenda_clocks(self.agenda, paused_from, now)

    async def _save_agenda(self) -> bool:
        """Save, then say that it changed. True: the agenda as it was when this was called is saved."""
        if not self._agenda_on():
            return False
        if self.agenda is None:
            await self._load_agenda()
            if self.agenda is None:
                return False
        if self._clocks_moved:
            # The pause is saved with Prime's state and presence in one write, or it could be counted twice.
            await self._presence_step()
            if self._clocks_moved:
                return False
        async with self._agenda_lock:
            agenda = self.agenda
            mark = (agenda.epoch, agenda.seq)
            if mark == self._agenda_saved and time.monotonic() - self._agenda_saved_at < RESAVE_SEC:
                return True
            try:
                await self.bus.redis.set(PRIME_AGENDA_KEY, agenda.model_dump_json())
            except Exception as exc:  # noqa: BLE001 -- still in memory; tried again at the next save
                logger.warning("prime_agenda_save_failed err=%s", type(exc).__name__)
                return False
            moved, self._agenda_saved, self._agenda_saved_at = mark != self._agenda_saved, mark, time.monotonic()
            if moved:
                try:
                    await self.bus.publish(PRIME_AGENDA_CHANNEL, BaseEnvelope(
                        kind=PRIME_AGENDA_KIND, source=self.source,
                        payload=PrimeAgendaChangedV1(epoch=agenda.epoch, seq=agenda.seq, at=self.clock()).model_dump(mode="json")))
                except Exception as exc:  # noqa: BLE001 -- the saved value is the truth
                    logger.warning("prime_agenda_nudge_failed err=%s", type(exc).__name__)
        return True

    # --- the reads --------------------------------------------------------------------------------------------------------------
    async def accept_findings(self, data: Any) -> None:
        """Findings were stored: read them on a tick that starts now."""
        try:
            decoded = self.bus.codec.decode(data)
            if not decoded.ok:
                raise ValueError("undecodable")
            ExplorationFindingStoredV1.model_validate(decoded.envelope.payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_finding_nudge_dropped err=%s", str(exc)[:160])
            return
        self._findings_nudged = True
        self.wake()

    async def _listen_findings(self) -> None:
        await self._listen(EXPLORATION_FINDING_CHANNEL, "prime_findings", self.accept_findings)

    async def _read_findings(self, since: datetime) -> tuple[list[AgendaFindingV1], Optional[dict[str, str]], list[CommissionedLookReportV1],
                                                              Optional[str]]:
        """(findings, how each region is now or None, what became of the looks, why the read is not whole)."""
        base = self.s.PRIME_EXPLORER_URL.rstrip("/")
        found: dict[str, AgendaFindingV1] = {}
        reports: dict[tuple[str, str], CommissionedLookReportV1] = {}
        regions: Optional[dict[str, str]] = None
        for _ in range(PAGES_MAX):
            raw, err = await self._read(f"{base}/exploration/findings?" + urllib.parse.urlencode({"since": since.isoformat(), "limit": FINDINGS_PAGE}))
            try:
                page = AgendaFindingsPageV1.model_validate(raw) if raw is not None else None
            except ValueError as exc:
                page, err = None, f"not a page of findings ({' '.join(str(exc).split())[:120]})"
            if page is None:
                return list(found.values()), regions, list(reports.values()), err
            regions = page.regions
            reports |= {(r.request_id, r.state): r for r in page.looks or []}
            new = [f for f in page.findings if f.finding_id not in found]
            found |= {f.finding_id: f for f in page.findings}
            if not page.more:
                return (list(found.values()), regions, list(reports.values()),
                        "what became of the looks Prime asked for could not be read" if page.looks is None else None)
            if not new:
                return list(found.values()), regions, list(reports.values()), "it says there are more and sends none"
            since = page.findings[-1].found_at
        return list(found.values()), regions, list(reports.values()), f"more than {PAGES_MAX * FINDINGS_PAGE} findings in one read"

    async def _read_misses(self, since: datetime) -> list[AgendaFindingV1]:
        """Orion's own guesses that keep going wrong with no known cause (orion/expecting/unexplained.py). A failed read is logged and tried
        again in a minute. It never counts against the explorers' findings: those are another service's."""
        raw, err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{MISSES_PATH}?" + urllib.parse.urlencode({"since": since.isoformat()}))
        try:
            if raw is not None:
                return [AgendaFindingV1.model_validate(f) for f in raw["findings"]]
        except (KeyError, TypeError, ValueError) as exc:
            err = f"not a list of findings ({' '.join(str(exc).split())[:120]})"
        logger.warning("prime_misses_unread err=%s", err)
        return []

    def _own_refs(self) -> list[str]:
        """What Prime itself holds. Used when the working context could not be read: that is not the same as holding nothing."""
        out = []
        for c in self.state.concerns:
            out += [f"prime_concern:{c.concern_id}", *([c.event_ref] if c.event_ref else []), *([f"arc:{c.arc_id}"] if c.arc_id else [])]
        return [*out, *(f"curiosity_focus:{n.focus_id}" for n in self.state.open_nominations)]

    async def _read_working_context(self) -> tuple[Optional[WorkingContextV1], Optional[str]]:
        raw, err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}/working-context?limit={CONTEXT_LIMIT}")
        try:
            return (WorkingContextV1.model_validate(raw) if raw is not None else None), err
        except ValueError:
            return None, "not a working context"

    async def _read_held(self) -> list[str]:
        context, err = await self._read_working_context()
        if context is None:
            logger.warning("prime_agenda_held_unread err=%s (using Prime's own concerns and questions)", err)
        held = [h.ref for h in context.held] if context else []
        return list(dict.fromkeys(held if context and context.concerns_read else [*held, *self._own_refs()]))

    # --- the tick -----------------------------------------------------------------------------------------------------------------
    async def _agenda_upkeep(self, now: datetime) -> None:
        """After hunger, and only while presence is on. Never fails the tick: a fault costs the agenda's wake, not Prime's."""
        try:
            await self._agenda_step(now)
        except Exception:  # noqa: BLE001
            logger.exception("prime_agenda_step_failed")
            self._wake_thread = None

    async def _agenda_step(self, now: datetime) -> None:
        self.state = hg.prune(self.state, now)
        await self._load_agenda()
        if self.agenda is None:
            self._wake_thread = None
            return
        due = self._findings_tried_at is None or (now - self._findings_tried_at).total_seconds() >= FINDINGS_READ_SEC
        if due or self._findings_nudged:
            self._findings_nudged, self._findings_tried_at = False, now
            back = now - LOOK_BACK
            (found, regions, reports, err), held, misses = await asyncio.gather(
                self._read_findings(min(self.agenda.read_up_to or back, back)), self._read_held(), self._read_misses(back))
            if err:
                logger.warning("prime_findings_unread err=%s read=%d", err, len(found))
            else:
                self.findings_read_at = now
            self.findings_error, self._regions, self._held, at = err, regions, held, self.clock()
            before = self.agenda
            # A kept thread outlives the 72 h that are read, so what is known about a chain on the agenda is kept.
            self._closed_chains &= {i.chain_id for i in before.items}
            self._closed_chains |= {f.chain_id for f in (*found, *misses) if f.chain_closed and f.chain_id}
            # A page that came is used, also when a later one did not: the next read starts 72 h back again.
            self.agenda = hear_looks(admit(before, [*found, *misses], held=held, now=at, ttl=self._agenda_ttl()), reports, at)
            # Up to where the explorers were read. A miss is newer than what they could not be asked about, and must not hide it.
            read = max((x for x in (before.read_up_to, *(f.found_at for f in found)) if x), default=None)
            self.agenda = self.agenda.model_copy(update={"read_up_to": read})
            if self.agenda.items_opened != before.items_opened:
                logger.info("prime_agenda_admitted new=%d read=%d threads=%d ripe=%d", self.agenda.items_opened - before.items_opened, len(found),
                            len(self.agenda.threads), len(ripe_threads(self.agenda)))
        await self._hear_work()
        self.agenda = refresh(self.agenda, regions=self._regions, held=self._held, now=self.clock(), ttl=self._agenda_ttl())
        await self._settle_agenda_acts()
        await self._tell_accepts()
        body = (await read_arousal_async(self.bus, enabled=True, reader="prime-agenda", now=now)).level
        self._pick_thread(body)

    def _pick_thread(self, body: str) -> None:
        self._agenda_body = body
        how = {"wakes": self._agenda_wakes(), "body": body, "budget": self._agenda_budget()}
        now = self.clock()
        pick = None if self.agenda is None else pick_agenda_wake(self.state, self.agenda, now, **how)
        held = None if self.agenda is None else wake_held_by(self.state, self.agenda, now, **how)
        if held != self._agenda_held_by:    # also when the thread ripened while it was held, so it was never picked
            logger.info("prime_agenda_wake_held by=%s ripe=%s", held or "-", ",".join(t.thread_id for t in self._ripe()) or "-")
        self._agenda_held_by = held
        if (pick and pick.thread_id) != (self._wake_thread and self._wake_thread.thread_id):
            logger.info("prime_agenda_wake thread=%s reason=%s body=%s used=%d/%d", pick.thread_id if pick else "-",
                        pick.ripe_reason if pick else "-", body, len(self.state.agenda_thoughts_at), self._agenda_budget())
        self._wake_thread = pick

    def _ripe_refs(self) -> list[str]:
        """What holds presence at "gathering", also when the agenda may not start a thought."""
        return [THREAD_REF + t.thread_id for t in ripe_threads(self.agenda)] if self._agenda_on() and self.agenda is not None else []

    def _ripe(self) -> list[AgendaThreadV1]:
        return ripe_threads(self.agenda) if self._agenda_on() and self.agenda is not None else []

    def _thread_still_wakes(self) -> bool:
        """The thread that is about to start a thought may have been answered while the bid was out."""
        self._pick_thread(self._agenda_body)
        return self._wake_thread is not None

    # --- the frame ----------------------------------------------------------------------------------------------------------------
    async def _read_processes(self, inputs: FrameInputs, now: datetime) -> Optional[Shown]:
        """Fill the section WHAT YOUR PROCESSES ARE DOING. Returns what it showed, None when the agenda can not be answered."""
        try:
            context, err = await self._read_working_context()
            p = ProcessInputs(warm=None if context is None else [t.ref for t in context.things], warm_error=err, agenda=self.agenda,
                              woke_thread=self._thought_thread)
            await read_processes(p, now=now, last_thought_at=self.state.last_thought_at, read=self._read,
                                 dsn=str(getattr(self.s, "PRIME_ATTENTION_SCHEMA_PG_DSN", "") or ""),
                                 prediction_url=str(getattr(self.s, "PRIME_PREDICTION_URL", "") or ""), query=self.query_processes)
            # As it is now, after the reads: the moment in ``Shown.at`` is what decides later what Prime has seen.
            p.agenda, p.agenda_error, p.findings_error, p.woke_thread = self.agenda, self.agenda_unread, self.findings_error, self._thought_thread
            p.findings_read = self.findings_read_at is not None
            inputs.processes, shown = process_lines(p, self.clock())
            inputs.woke_thread = self._thought_thread if self._thought_thread and self._thought_thread in shown.threads else None
            return shown if self.agenda is not None else None
        except Exception as exc:  # noqa: BLE001 -- the section never fails a thought
            logger.exception("prime_processes_failed")
            inputs.processes = [f"This section could not be built ({type(exc).__name__}). Nothing in it is known, and no thread can be answered now."]
            return None

    def _shows_region(self, shown: Optional[Shown]) -> bool:
        """Whether any shown agenda finding carries a region_id, so the ``accept`` thread action can succeed."""
        return bool(shown and self.agenda and any(i.item_id in shown.items and i.region_id for i in self.agenda.items))

    # --- what Prime answered --------------------------------------------------------------------------------------------------------
    async def _answer_threads(self, raw: Any, shown: Optional[Shown], thought_id: str) -> Optional[str]:
        """Take up what the thought was shown, then carry out its answers one by one. Returns words for the thought's note."""
        if not self._agenda_on():
            return None
        if shown is None or self.agenda is None:
            if raw:
                self._tell("the answers to the threads were not carried out: the agenda could not be read")
            return "agenda unread" if raw else None
        now = self.clock()
        answers, problems = read_answers(raw, shown, thought_id=thought_id, at=now)
        before = {d.direction_id for d in self.agenda.directions}
        agenda = take_up(self.agenda, shown.threads, shown_at=shown.at, now=now, work_ids=shown.work)
        self.agenda, refused = answer_agenda(agenda, answers, shown_threads=shown.threads, shown_items=shown.items, now=now, ttl=self._agenda_ttl())
        gone = [r.answer for r in refused]
        # What was trimmed from an answer the agenda then refused is no news: the refusal is the news.
        problems = [p for p in problems if not (isinstance(p, LeftOut) and any(a.thread_id == p.thread for a in gone))]
        problems += [f"the answer {r.answer.action} for thread {r.answer.thread_id} was not carried out: {r.why}" for r in refused]
        # A trimmed field is not a lost answer: the keep or set_aside was still carried out. Counted apart, so the note does not call it a
        # failure. The lost ones go first, so the note's cut takes a trimmed field before it takes a lost answer.
        problems.sort(key=lambda p: isinstance(p, LeftOut))
        trimmed = sum(isinstance(p, LeftOut) for p in problems)
        lost = len(problems) - trimmed
        if problems:
            self._tell(_tell_problems(problems))
        await self._save_agenda()
        done = Counter(a.action for a in answers if a not in gone)
        # An answer that copies the template's empty lists tells the explorers nothing and is not counted here.
        directed = [a for a in answers if a not in gone and (a.prefer_refs or a.avoid_refs)]
        # The ids the explorer writes on the look it opens (asked_by = agenda_direction:<id>). They go on the act's close note after its
        # 500 characters (``direction_note``), so the pairing outlives the container log and no long note cuts an id.
        ids = [d.direction_id for d in self.agenda.directions if d.direction_id and d.direction_id not in before and (d.prefer_refs or d.avoid_refs)]
        self._direction_note_ids = [*self._direction_note_ids, *ids]
        if done or problems:
            logger.info("prime_agenda_answered thought=%s done=%s directed=%d directions=%s prefer=%s avoid=%s left_out=%d problems=%s", thought_id,
                        dict(done), len(directed), ids, [r for a in directed for r in a.prefer_refs], [r for a in directed for r in a.avoid_refs],
                        trimmed, problems)
            tail = _refusal_note_tail(problems)
            return "threads " + " ".join([*(f"{k}={n}" for k, n in sorted(done.items())), *([f"not_carried_out={lost}"] if lost else []),
                                          *([f"left_out={trimmed}"] if trimmed else []),
                                          *([f"directed={len(directed)}"] if directed else [])]) + tail
        return None

    def _agenda_move_check(self, shown: Optional[Shown], thought_id: str) -> Optional[Callable[[Any], Optional[str]]]:
        """Why a move on the agenda can not go, before anything is sent. Nothing is changed here."""
        if not self._agenda_on() or shown is None or self.agenda is None:
            return None

        def check(move: Any) -> Optional[str]:
            now = self.clock()
            if isinstance(move, (InvestigateMoveV1, RequestReviewMoveV1)):
                work, why = read_work(move, shown, self.agenda, thought_id=thought_id, at=now)
                return why or ask_work(self.agenda, work, now)[1]
            if isinstance(move, SteerMoveV1):
                steer, why, _ = read_steer(move, shown, thought_id=thought_id, at=now)
                return why or self._steer(steer, shown, now)[1]
            look, why, _ = read_look(move, shown, thought_id=thought_id, at=now, held=())
            return why or commission(self.agenda, look, now, self._agenda_ttl())[1]
        return check

    def _steer(self, steer: AgendaAnswerV1, shown: Shown, now: datetime) -> tuple[PrimeAgendaV1, Optional[str]]:
        if steer.action == "stop" and self._work_is_over(steer):
            return self.agenda, "the work it names is over already"
        agenda, refused = answer_agenda(self.agenda, [steer], shown_threads=shown.threads, shown_items=shown.items, now=now, ttl=self._agenda_ttl())
        return agenda, refused[0].why if refused else None

    def _work_is_over(self, steer: AgendaAnswerV1) -> bool:
        """Nothing a stop could stop: each chain of the thread is closed, and no look for it is under way."""
        t = next((t for t in self.agenda.threads if t.thread_id == steer.thread_id), None)
        if t is None:
            return False
        chains = {i.chain_id for i in self.agenda.items if i.item_id in t.item_ids and i.kind == "finding" and i.chain_id}
        under_way = any(k.thread_id == t.thread_id and k.state in ("asked", "admitted") for k in self.agenda.looks)
        return not under_way and chains <= self._closed_chains

    async def _agenda_move(self, move: Any, shown: Shown, *, thought_id: str, thought_act_id: str, added: list[str]) -> Optional[str]:
        """Carry out the move. Returns why it did not happen, or None."""
        now = self.clock()
        if isinstance(move, (InvestigateMoveV1, RequestReviewMoveV1)):
            return await self._commission_work(move, shown, thought_id=thought_id, thought_act_id=thought_act_id)
        if isinstance(move, SteerMoveV1):
            steer, why, trimmed = read_steer(move, shown, thought_id=thought_id, at=now)
            if steer is None:
                return why
            agenda, why = self._steer(steer, shown, now)
            if why:
                return why
            # A steer that names a thing to look at first can open a look too, so its id is kept for the close note like an answer's.
            before = {d.direction_id for d in self.agenda.directions}
            self.agenda = agenda
            self._direction_note_ids = [*self._direction_note_ids, *(d.direction_id for d in agenda.directions
                                                                     if d.direction_id and d.direction_id not in before and d.prefer_refs)]
            await self._open(steer_act(thought_id, steer.action, steer.thread_id or steer.applies_to[0][len(REQUEST_REF):], thought_act_id=thought_act_id,
                                       ttl=self._agenda_ttl()), STEER_COMPONENT)
            await self._save_agenda()
            logger.info("prime_steer action=%s thread=%s about=%s", steer.action, steer.thread_id or "-", ",".join(steer.applies_to) or "-")
        else:
            look, why, trimmed = read_look(move, shown, thought_id=thought_id, at=now, held={c.concern_id for c in self.state.concerns}, added=added)
            if look is None:
                return why
            why = await self._commission(look, thought_act_id)
        if trimmed:
            self._tell("; ".join(trimmed)[:600])
        return why

    async def _commission(self, look: CommissionedLookV1, thought_act_id: str) -> Optional[str]:
        """Through cortex, once. What counts in the end is whether the look is on the agenda, and only this process puts it there."""
        rid = look.request_id
        act = commission_act(rid, thought_act_id=thought_act_id, concern_id=look.concern_id, ttl=self._agenda_ttl())
        await self._open(act, COMMISSION_COMPONENT)
        self._looks_waited[rid] = look
        try:
            status, why = result_of(await self._ask_cortex(look, act.act_id))
        except Exception as exc:  # noqa: BLE001 -- no answer is not a yes, and it is not asked again
            status, why = "outcome_unknown", f"{type(exc).__name__}: {' '.join(str(exc).split())[:160]}"
        finally:
            self._looks_waited.pop(rid, None)     # from here on a late request is refused
        there = self.agenda is not None and any(k.request_id == rid for k in self.agenda.looks)
        logger.info("prime_commission_look request=%s from=%s cortex=%s on_agenda=%s why=%s", rid, look.start_ref, status, there, why or "-")
        if there:
            if self._evidence_clock_on() and look.concern_id:
                self.state = touch_concern(self.state, look.concern_id, self.clock())
            return None
        said = why or "no reason was given"
        why = f"the look was refused: {said}" if status == "refused" else f"no explorer was asked, and it is not tried again: {said}"
        await self._close(act, COMMISSION_COMPONENT, produced=False, note=f"{status}: {said}"[:500])
        return why

    async def _commission_work(self, move: Any, shown: Shown, *, thought_id: str, thought_act_id: str) -> Optional[str]:
        """An investigation or a review. It is on the saved agenda before it is sent, so a restart at any moment after that finds the run it started."""
        now = self.clock()
        work, why = read_work(move, shown, self.agenda, thought_id=thought_id, at=now)
        agenda, why = (self.agenda, why) if work is None else ask_work(self.agenda, work, now)
        if why:
            return why
        rid, what = work.request_id, "investigation" if work.ask == "investigate" else "review"
        work = next(w for w in agenda.work if w.request_id == rid)
        act = work_act(work, thought_act_id=thought_act_id)
        self.agenda = agenda        # with no wait since the rule ran on it
        await self._open(act, WORK_COMPONENT)
        if await self._save_agenda():
            request = CommissionRequestV1.model_validate(work.model_dump(include=set(CommissionRequestV1.model_fields)))
            try:
                status, why = commission_work.result_of(await self._run_verb(commission_work.plan_request(request, act_id=act.act_id)))
            except RpcPublishedToNobody:
                status, why = "refused", "no cortex worker is listening, so nothing was sent"
            except Exception as exc:  # noqa: BLE001 -- no answer is not a no: the run may exist, and ``_hear_work`` asks for it
                status, why = "outcome_unknown", f"{type(exc).__name__}: {' '.join(str(exc).split())[:160]}"
        else:
            status, why = "refused", "the agenda could not be saved, so nothing was sent"
        logger.info("prime_commission_work request=%s ask=%s thread=%s cortex=%s why=%s", rid, work.ask, work.thread_id, status, why or "-")
        self._work_tried_at = None      # the next tick asks how it stands
        self._work_unconfirmed = status == "outcome_unknown"
        if status != "refused":
            return None
        why = why or "no reason was given"
        # The thought that asked is told right here ("my move was not sent"), so the next frame does not tell it a second time.
        self.agenda = end_work(self.agenda, rid, "refused", why, self.clock(), seen=True)
        await self._save_agenda()
        return f"the {what} was refused: {why}"

    async def _hear_work(self) -> None:
        """How the open investigations and reviews stand. An answer that could not be read changes nothing."""
        now, open_ = self.clock(), [w.request_id for w in self.agenda.work if w.state in WORK_OPEN]
        if not open_ or (self._work_tried_at and (now - self._work_tried_at).total_seconds() < WORK_READ_SEC):
            return
        self._work_tried_at = now
        for n in range(0, len(open_), REPORTS_MAX):
            await self._hear_reports(open_[n:n + REPORTS_MAX])

    async def _hear_reports(self, open_: list[str]) -> None:
        raw, err = await self._read(f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{commission_work.WORK_PATH}?"
                                    + urllib.parse.urlencode([("request_id", r) for r in open_]))
        try:
            page = CommissionReportsV1.model_validate(raw) if raw is not None else None
        except ValueError as exc:
            page, err = None, f"not a list of reports ({' '.join(str(exc).split())[:120]})"
        if page is None:
            logger.warning("prime_work_unread err=%s open=%d", err, len(open_))
            return
        before = {w.request_id: w.state for w in self.agenda.work}
        self.agenda = hear_work(self.agenda, page.reports, page.unknown, self.clock())
        for w in self.agenda.work:
            if before.get(w.request_id) != w.state:
                logger.info("prime_work_%s request=%s ask=%s thread=%s outcome=%s reason=%s", w.state, w.request_id, w.ask, w.thread_id, w.outcome or "-",
                            w.reason or "-")

    async def _ask_cortex(self, look: CommissionedLookV1, act_id: str) -> Any:
        return await self._run_verb(plan_request(look, act_id=act_id))

    async def _run_verb(self, req: Any) -> Any:
        corr = str(uuid4())
        reply = f"{CORTEX_REPLY_PREFIX}{corr}"
        msg = await self.bus.rpc_request(
            CORTEX_CHANNEL, BaseEnvelope(kind=req.kind, source=self.source, correlation_id=corr, reply_to=reply, payload=req.model_dump(mode="json")),
            reply_channel=reply, timeout_sec=CORTEX_TIMEOUT_SEC, require_listener=True)
        decoded = self.bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            raise ValueError("cortex-exec's reply could not be decoded")
        return decoded.envelope.payload

    async def take_look(self, sent: CommissionedLookV1) -> LookAnswerV1:
        """``POST /agenda/looks``, from the cortex verb. Only a look this process waits for at this moment, as it asked for it."""
        def said(status: str, reason: Optional[str] = None) -> LookAnswerV1:
            return LookAnswerV1(request_id=sent.request_id, status=status, reason=reason)

        def same(k: CommissionedLookV1) -> bool:
            return (k.start_ref, k.asked_at, k.thought_id) == (sent.start_ref, sent.asked_at, sent.thought_id)

        if self.agenda is None:
            return said("refused", f"the agenda could not be read: {self.agenda_unread}"[:300])
        if there := next((k for k in self.agenda.looks if k.request_id == sent.request_id), None):
            return said("unchanged") if same(there) else said("refused", "another look has that request_id")
        look = self._looks_waited.get(sent.request_id)
        if look is None or not same(look):
            return said("refused", "Prime is not waiting for that look")
        agenda, why = commission(self.agenda, look, self.clock(), self._agenda_ttl())
        if why:
            return said("refused", why[:300])
        self.agenda = agenda
        return said("admitted") if await self._save_agenda() else said("unsaved", "the agenda could not be saved yet")

    # --- how the moves turned out -------------------------------------------------------------------------------------------------------
    async def _settle_agenda_acts(self) -> None:
        """Close the act of every look, steer, investigation and review whose end the agenda shows. After a restart the last 48 h are sent once more: the ledger keeps
        the first close."""
        now, agenda = self.clock(), self.agenda
        for look in agenda.looks:
            act = commission_act(look.request_id, thought_act_id=self._act_of(look.thought_id), concern_id=look.concern_id, ttl=self._agenda_ttl())
            if act.act_id not in self._agenda_acts_closed and (end := look_outcome(agenda, look, now)):
                if look.state == "done" and not end[0] and self.findings_error:
                    continue    # what it found may be on the page that was not read, and the ledger keeps the first close
                if await self._close(act, COMMISSION_COMPONENT, produced=end[0], note=end[1][:500]):
                    self._agenda_acts_closed.add(act.act_id)
        for w in agenda.work:
            act = work_act(w, thought_act_id=self._act_of(w.thought_id))
            if act.act_id not in self._agenda_acts_closed and (end := work_outcome(w)):
                if await self._close(act, WORK_COMPONENT, produced=end[0], note=end[1][:500]):
                    self._agenda_acts_closed.add(act.act_id)
        for d in steers(agenda, now, self._agenda_ttl()):
            target = d.thread_id or next((r[len(REQUEST_REF):] for r in d.applies_to if r.startswith(REQUEST_REF)), "")
            act = steer_act(d.thought_id, d.action, target, thought_act_id=self._act_of(d.thought_id), ttl=self._agenda_ttl())
            if act.act_id not in self._agenda_acts_closed and (end := steer_outcome(agenda, d, self._closed_chains)):
                if await self._close(act, STEER_COMPONENT, produced=end[0], note=end[1][:500]):
                    self._agenda_acts_closed.add(act.act_id)

    @staticmethod
    def _act_of(thought_id: str) -> str:
        return thought_act(thought_id, llm_timeout_sec=1).act_id

    async def _tell_accepts(self) -> None:
        """An accepted change is also told to orion-prediction, or the sentinel would report it again. Asked first whether it has it, so a lost
        reply does not accept a second, newer change. For the same reason an accept is not sent any more after ACCEPT_TRIED_FOR."""
        now, base = self.clock(), str(getattr(self.s, "PRIME_PREDICTION_URL", "") or "").strip().rstrip("/")
        todo = [i for i in self.agenda.items if i.outcome == "accepted" and i.region_id and i.item_id not in self._accepts_done]
        if not todo or not base or (self._accepts_tried_at and now - self._accepts_tried_at < timedelta(seconds=FINDINGS_READ_SEC)):
            return
        self._accepts_tried_at = now
        page, err = await self._read(f"{base}/scouts/regions")
        if page is None or not isinstance(page.get("regions"), list):
            logger.warning("prime_accept_not_told err=%s", err or "no list of regions")
            return
        has = {r.get("region_id"): str((r.get("accepted") or {}).get("accepted_at") or "") for r in page["regions"]}
        for region in {i.region_id for i in todo}:
            mine = [i for i in todo if i.region_id == region]
            newest = max(mine, key=lambda i: i.closed_at)
            at = has.get(region)
            if not at or datetime.fromisoformat(at.replace("Z", "+00:00")) < newest.closed_at:
                if now - newest.closed_at > ACCEPT_TRIED_FOR:
                    logger.warning("prime_accept_given_up region=%s: the sentinel was not told, so it may report the change again", region)
                    self._accepts_done |= {i.item_id for i in mine}
                    continue
                by = newest.direction.by if newest.direction else "prime"
                try:    # the short timeout: this runs inside a tick
                    await asyncio.to_thread(self._post_use, f"{base}/scouts/regions/{urllib.parse.quote(region, safe='')}/accept",
                                            {"accepted_by": by, "ended": False})
                except Exception as exc:  # noqa: BLE001 -- tried again in a minute, and the other regions then too
                    logger.warning("prime_accept_not_told region=%s err=%s", region, type(exc).__name__)
                    return
                logger.info("prime_accept_told region=%s by=%s", region, by)
            self._accepts_done |= {i.item_id for i in mine}

    # --- HTTP ------------------------------------------------------------------------------------------------------------------------------
    def agenda_view(self) -> dict[str, Any]:
        if self.agenda is None:
            raise AgendaUnread(self.agenda_unread)
        now = self.clock()
        # Worked out now: an answer or the OFF switch can come after the last tick.
        held = wake_held_by(self.state, self.agenda, now, wakes=self._agenda_wakes(), body=self._agenda_body, budget=self._agenda_budget())
        if self._is_off() and ripe_threads(self.agenda):
            held = "presence_off"
        return {"agenda": self.agenda.model_dump(mode="json"), "findings_read_at": self.findings_read_at, "findings_error": self.findings_error,
                "regions_read": self._regions is not None, "ripe": [t.thread_id for t in ripe_threads(self.agenda)], "wakes": self._agenda_wakes(),
                "wakes_used_24h": sum(now - t < hg.BUDGET_WINDOW for t in self.state.agenda_thoughts_at), "wakes_budget": self._agenda_budget(),
                "wake_held_by": held}

    async def juniper_answers(self, about: str, said: JuniperAnswerV1) -> dict[str, Any]:
        """Juniper sees the whole agenda, so her answer may touch anything open. Also while Prime is OFF. Raises LookupError for an id that is
        nothing here, ValueError with the reason when the rules refuse it."""
        if self.agenda is None:
            raise AgendaUnread(self.agenda_unread)
        now = self.clock()
        thread = any(t.thread_id == about for t in self.agenda.threads)
        if not thread and not any(k.request_id == about for k in self.agenda.looks):
            raise LookupError("no thread and no look has that id")
        a = AgendaAnswerV1(**said.model_dump(), at=now, by="juniper", thread_id=about if thread else None, applies_to=[] if thread else [REQUEST_REF + about])
        if a.action == "stop" and self._work_is_over(a):   # the same rule as for Prime's own stop: a yes would claim something was stopped
            raise ValueError("the work it names is over already")
        self.agenda, refused = answer_agenda(self.agenda, [a], shown_threads=None, shown_items=None, now=now, ttl=self._agenda_ttl())
        agenda, saved = self.agenda, await self._save_agenda()
        if refused:
            raise ValueError(refused[0].why)
        logger.info("prime_agenda_juniper action=%s about=%s saved=%s", a.action, about, saved)
        if a.action == "accept":
            self._accepts_tried_at = None
            await self._tell_accepts()
        self.wake()
        return {"answered": True, "action": a.action, "about": about, "saved": saved, "epoch": agenda.epoch, "seq": agenda.seq}


__all__ = ["AgendaSide", "AgendaUnread", "JuniperAnswerV1"]
