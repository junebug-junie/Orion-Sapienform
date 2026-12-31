"""The coordinator: one loop that decides which look starts, and a few workers that read (issue #5157, tasks C7 to C12).

It admits nothing while Prime is OFF or has not saved for 3 ticks. Each step of a look is stored as it finishes, so a restart or OFF
loses nothing: the look goes back in line and goes on from there. The rules are in orion/exploration/; this file only does the I/O.
Where code finds several next steps equally good, it may ask orion-durable-runs for one small model call (issue #5619); without an answer
it takes its own step. What it finds reaches Prime through GET /exploration/findings, and what Prime answers comes back on the
saved agenda, which is read again before every step (issue #5158). What an answer means is in orion/exploration/direction.py.
"""

from __future__ import annotations

import asyncio
from collections import Counter
import logging
import random
import re
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence
from uuid import uuid4

from app.agenda_page import check_readable
from app.proposer import Proposer, check_domain
from app.readers import GRAPH_HOPS, Readers, domain_of, openable
from app.settings import Settings
from app.store import DAY, Store
from orion.exploration import candidates, findings, rules
from orion.exploration.direction import (AgendaRead, Direction, allowed_options, allowed_starts, direction_for, look_names, next_tied,
                                         preferred_start, read_agenda, set_aside_findings)
from orion.exploration.findings import Draft, EvidenceNotOpened, Touch
from orion.exploration.rules import ChainLimits, Start
from orion.exploration.trail import HUB_OVER, Trail
from orion.exploration.words import WORDS_MAX, clip
from orion.refs import ref_kind
from orion.schemas.agenda import REASON_CAP, REQUEST_REF, AgendaDirectionV1, PrimeAgendaV1
from orion.schemas.exploration import HIDDEN_WORK_FIELDS as HIDDEN
from orion.schemas.exploration import (ExplorationFindingV1, ExplorationLimitsV1, ExplorationOptionV1, ExplorationPickAnswerV1, ExplorationPickRequestV1,
                                       ExplorationRequestV1, ExplorationStepV1, ExplorationWorkV1, PICK_OPTIONS_MAX, PickThingV1, StepPickV1,
                                       LinkCandidateV1, WorkChainV1)

logger = logging.getLogger("orion-explorer.coordinator")

STARTS_EVERY = timedelta(hours=1)
COST_OVER = timedelta(days=7)
EARLIER = timedelta(days=28)
VISITS_OVER = timedelta(days=90)
MODE_TEST = timedelta(days=28)      # the comparison of modes: from its first context-led look, whatever the result
END_TRIES = 3                       # a look whose end can not be stored is read again this often, then stored as failed without its steps
EARLIER_WORKS = 50
LOOKS_FOLLOWED = 5
THINGS_CHECKED = 3
TELL_SEC = 2.0
NAMED_KEPT = timedelta(minutes=5)   # how long "no newer record names it" is believed before it is read again, in database time
DEBT_EVERY = timedelta(hours=1)     # how often the list of starts that owe a graph look is read (issue #6025): as often as the starts
NUL = re.compile(r"(?<!\\)((?:\\\\)*)\\u0000")    # the one character a text column can not hold, as JSON writes it
PRESENCE_OFF, DATABASE_TIME, A_WORKER, AGENDA_UNREAD = "presence_off", "database_time", "a_worker", "agenda_unread"
# What is kept about an answer's preferred thing: "look:<work_id>" while its look is out, then how it was opened ("met:own_look": the look
# this answer opened got there; "met:another_look": some other look had it first, which proves nothing about this path), or why it was not.
LOOK_OUT, MET, OWN_LOOK, ANOTHER_LOOK = "look:", "met:", "met:own_look", "met:another_look"
GRAPH_THINGS = ("referent", "graph_node")
SLOW_PASSES = 8                     # out of database time, and while Prime is OFF, a pass comes this many times less often. Under 10: a pass ages the line by 10 passes at most
PICK_WALL_SEC = 150.0               # a look with less wall time left than one model pick may take does not ask for one
START_WORDLESS = "start_wordless: the start has no words"     # true for the whole look, so the look does not read words again
LOOK_TIME_SPENT = "look_time_spent: this look had"            # its own database time, not a slow database. Says how much was left
WORDS_SEC = 5.0         # all the reads of one question together, with EXPLORER_WORDS_ENABLED
PICK_REST = timedelta(minutes=5)    # after a refusal no tie is asked about for this long: at a share of 0 each one would cost a read and a call

# Presence, activation, why, and why no model may choose a step now (None: it may).
PresenceNow = Callable[[], Awaitable[tuple[str, str, str, Optional[str]]]]
# The saved agenda as it is stored (None: no such key), and why it could not be read.
AgendaNow = Callable[[], Awaitable[tuple[Optional[str], Optional[str]]]]
Tell = Callable[[ExplorationFindingV1], Awaitable[None]]
Pick = Callable[[ExplorationPickRequestV1], Awaitable[ExplorationPickAnswerV1]]


class WordsUnread(RuntimeError):
    """The words of a record could not be read. ``cause``: the name of the database error."""

    def __init__(self, text: str, cause: str) -> None:
        super().__init__(text)
        self.cause = cause


@dataclass(frozen=True)
class Around:
    """What the next step is chosen from."""

    visits: Mapping[str, int]
    named_at: Mapping[str, datetime]
    opened_at: Mapping[str, datetime]
    too_far: tuple[str, ...]


def _direction_name(d: AgendaDirectionV1) -> str:
    """What a look that an answer opened carries in ``asked_by``."""
    return rules.DIRECTION_REF + (d.direction_id or d.at.isoformat())


def _set_aside_since(d: AgendaDirectionV1, agenda: PrimeAgendaV1) -> bool:
    """A later answer set the same thread aside. Prime's own, or Juniper's: Prime does not take back a wish of Juniper's."""
    return any(o.action == "set_aside" and o.at > d.at and o.by in (d.by, "juniper")
               and (o.thread_id == d.thread_id if o.thread_id and d.thread_id else bool(set(o.applies_to) & set(d.applies_to)))
               for o in agenda.directions)


def in_domain(ref: str, said: Direction) -> str:
    """A named thing belongs to memory and to the graph. An answer that allows either one allows it."""
    return "graph" if ref_kind(ref) in GRAPH_THINGS and "graph" in said.domains else domain_of(ref)


class Coordinator:
    """Chooses, admits and runs the looks. One instance for each process; the ledger is the only memory it needs."""

    def __init__(self, settings: Settings, store: Store, readers: Readers, presence: PresenceNow, agenda: AgendaNow, *,
                 tell: Optional[Tell] = None, pick: Optional[Pick] = None, proposer: Optional[Proposer] = None, clock_kinds: Mapping[str, str] = {}, organ_of: Mapping[str, str] = {},
                 rng: Optional[random.Random] = None, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.s, self.store, self.readers, self.presence, self._agenda_now = settings, store, readers, presence, agenda
        self.agenda = AgendaRead()
        self._named: dict[tuple[frozenset[str], datetime], tuple[datetime, dict[str, datetime]]] = {}
        self._named_lost: set[tuple[frozenset[str], datetime]] = set()     # the ones of these that could not be read
        self._opened: dict[str, datetime] = {}
        self.tell, self.told, self.tell_error = tell, 0, None
        self.pick, self.picks = pick, {"picked": 0, "stopped": 0, "refused": 0}
        self.pick_refusals: dict[str, int] = {}     # the word before the colon of each reason -> how often, since boot
        self.pick_unasked: dict[str, int] = {}      # the "unasked" ones by what went wrong: "read_too_slow", or the error's name
        self.pick_held: dict[str, int] = {}         # ties nobody was asked about because of Prime's state: the whole reason -> how often
        self._pick_after: Optional[datetime] = None
        self.proposer = proposer
        self.clock_kinds, self.organ_of = dict(clock_kinds), organ_of
        self.rng, self.now = rng or random.SystemRandom(), now
        self.limits, self.replay_passed = ChainLimits(), rules.REPLAY_PASSED
        self.starts: list[Start] = []
        self.visited: dict[str, datetime] = {}
        self.cost: dict[str, float] = {}
        self._starts_at: Optional[datetime] = None
        self._debt: list[rules.DebtStart] = []          # starts that owe a graph look, as of the last read (issue #6025)
        self._debt_at: Optional[datetime] = None
        self._debt_share: dict[str, int] = {}
        self._debt_look_at: Optional[datetime] = None       # the newest look of this repair
        self._debt_off_at: Optional[datetime] = None        # its newest write-off
        self.graph_debt: Optional[dict[str, int]] = None    # how the debt stood when a look could last be chosen; None: never read
        self.graph_debt_error: Optional[str] = None
        self._running: dict[str, tuple[ExplorationWorkV1, asyncio.Task]] = {}
        self._last_pass: Optional[datetime] = None
        self._checked_last = False
        self._nudge = asyncio.Event()
        self._unstored: dict[str, tuple[int, float]] = {}     # work -> how often its end was not stored, and its whole bill so far
        self.last: dict[str, Any] = {"presence": None}
        self.last_error: Optional[str] = None
        self.asked_waiting: dict[str, str] = {}     # request_id -> its start, where another look has not ended yet
        self.asked_error: Optional[str] = None      # a look Prime asked for that could not be stored
        self.direction_held: dict[str, str] = {}    # direction -> why its preferred thing opened no look on the last pass
        self._direction_asked: dict[str, str] = {}  # direction -> "" (no look yet), "look:<work_id>", "met:…", or why its look never got there
        self._boot = uuid4().hex[:8]                # on the log lines that are told once a process, so a night of restarts is not counted as new
        self._directions_named = 0                  # answers on the last pass that name a thing no look can start from

    def nudge(self) -> None:
        self._nudge.set()

    # --- one pass ---------------------------------------------------------------------------------------------------------------

    async def one_pass(self) -> int:
        """How many looks started."""
        now = self.now()
        presence, activation, why, _ = await self.presence()
        # After a restart, and after a look that could not store its own end.
        back = await self.store.recover(self._running)
        if back:
            logger.info("looks_put_back_in_line n=%d", back)
        self.last = {"at": now, "presence": presence, "activation": activation, "why": why, "idle": None}
        if presence == "off" or not self.s.enabled:
            # Nothing starts, and nothing in line gets older.
            self._last_pass = None
            await self.store.held_back(PRESENCE_OFF if presence == "off" else "switched_off")
            return 0
        if not (await self.read_agenda()).known:
            # Nobody knows whether Prime said not to. Like OFF: nothing starts, and nothing in line gets older.
            self._last_pass, self.last["idle"] = None, f"{AGENDA_UNREAD}: {self.agenda.error}"
            await self.store.held_back(AGENDA_UNREAD)
            return 0
        gone = min((now - self._last_pass).total_seconds(), 10 * self.s.pass_sec) if self._last_pass else 0.0
        self._last_pass = now
        left = await self.time_left(now)
        self.last["db_seconds_left"] = round(left, 2)
        free = self.s.workers - len(self._running)
        await self.store.waited(gone, DATABASE_TIME if left < self.s.look_db_seconds else A_WORKER)
        await self.store.expire(self.s.waiting_expires_hours * 3600, now)
        await self.store.set_aside(set_aside_findings(self.agenda.agenda))
        await self._take_asked_looks(now)
        await self._follow_changed_looks(now)
        if left < self.s.look_db_seconds:
            self.last["idle"] = DATABASE_TIME
            return 0
        if self.proposer is not None:
            await self.proposer.run(now)
        started = 0
        while free > 0 and left >= self.s.look_db_seconds:
            # What Prime asked for; then what was started goes on; then where an answer says to look first; then, at most every 2 h, the
            # graph look a start still owes from the outage (#6025); then a domain past its 24 h; then what earlier work asked for; then the draw.
            await self.read_agenda()
            work = (await self.store.next_in_line(prime=True) or await self.store.next_in_line(started=True) or await self._preferred(now)
                    or await self._graph_debt(now) or await self._due(now) or await self.store.next_in_line() or await self._next_check(now)
                    or await self._draw(now, activation))
            if work is None:
                self.last["idle"] = self.last["idle"] or "everything was looked at and has not changed since"
                break
            await self._start(work, now)
            started, free, left = started + 1, free - 1, left - self.s.look_db_seconds
        return started

    async def read_agenda(self) -> AgendaRead:
        """Read again before every step. A read that fails keeps the last one, and health says so."""
        raw, failed = await self._agenda_now()
        raw = NUL.sub(r"\1", raw) if raw else raw
        was, self.agenda = self.agenda.error, read_agenda(self.agenda, raw, self.now(), failed=failed)
        if self.agenda.error and self.agenda.error != was:
            logger.warning("agenda_unread known=%s err=%s", self.agenda.known, self.agenda.error)
        return self.agenda

    async def time_left(self, now: datetime) -> float:
        """Database time that may be used now, less what the running looks may still take."""
        spent = await self.store.spent(now - timedelta(days=3))
        held = sum(max(0.0, self.s.look_db_seconds - w.db_seconds) for w, _ in self._running.values())
        return rules.db_time_left(spent, now, per_day=self.s.db_seconds_per_day, first=self.s.look_db_seconds * self.s.workers,
                                  unbilled=self.store.seconds + self.readers.seconds) - held

    async def _start(self, work: ExplorationWorkV1, now: datetime) -> None:
        # The bill for choosing goes on the look that was chosen.
        work.pick_seconds = round(work.pick_seconds + self.store.seconds + self.readers.seconds, 4)
        self.store.seconds = self.readers.seconds = 0.0
        work.db_seconds = max(work.db_seconds, self._unstored.get(work.work_id, (0, 0.0))[1])
        work.state, work.waiting_on = "running", None
        work.started_at = work.started_at or now
        await self.store.save_work(work)
        # No mode here: while the comparison of modes runs, Orion can read this log.
        logger.info("look_started work_id=%s chain_id=%s domain=%s start=%s depth=%d", work.work_id, work.chain_id, work.domain,
                    work.start_ref, work.depth)
        task = asyncio.create_task(self._run(work), name=f"look-{work.work_id}")
        self._running[work.work_id] = (work, task)

        def ended(t: asyncio.Task) -> None:
            if self._running.get(work.work_id, (0, 0))[1] is t:
                self._running.pop(work.work_id)
            # One whose end was not stored waits for the next pass: at once would read it again without a pause.
            if not t.cancelled() and t.result():
                self._nudge.set()
        task.add_done_callback(ended)

    async def _run(self, work: ExplorationWorkV1) -> bool:
        """False: how it ended is not stored."""
        eyes, before = self.readers.fresh(), work.db_seconds
        try:
            await (self._check if work.mode == "check" else self._explore)(work, eyes)
        except asyncio.CancelledError:
            raise       # the process is stopping: the row stays running, and the next start puts it back in line
        except Exception as exc:  # noqa: BLE001 -- a look that broke says so
            logger.exception("look_broke work_id=%s", work.work_id)
            work.db_seconds = round(before + eyes.seconds, 4)
            why = f"{type(exc).__name__}: {str(exc)[:200]}"
            try:
                await self._finish(work, "failed", why)
            except Exception as again:  # noqa: BLE001 -- its row still says running: the next pass puts it back in line
                tries = self._unstored.get(work.work_id, (0, 0.0))[0] + 1
                self._unstored[work.work_id] = (tries, work.db_seconds)
                logger.warning("look_end_not_stored work_id=%s tries=%d err=%s", work.work_id, tries, type(again).__name__)
                if tries < END_TRIES:
                    return False
                try:
                    await self.store.give_up(work.work_id, work.chain_id, self.now(), f"its end could not be stored: {why}"[:300], work.db_seconds)
                except Exception:  # noqa: BLE001 -- nothing can be stored now
                    return False
        self._unstored.pop(work.work_id, None)
        return True

    async def _finish(self, work: ExplorationWorkV1, state: str, reason: Optional[str] = None) -> None:
        now = self.now()
        work.state, work.reason, work.finished_at = state, (reason or None) and reason[:300], now
        await self.store.save_work(work)
        await self.store.close_chain(work.chain_id, now)
        self.visited.update(dict.fromkeys([*work.opened_refs, *([] if state == "failed" else [work.start_ref])], now))
        logger.info("look_ended work_id=%s state=%s reason=%s steps=%d db_seconds=%.3f", work.work_id, state, work.reason,
                    len(work.steps_json), work.db_seconds)

    # --- which look is next --------------------------------------------------------------------------------------------------------

    async def _load_starts(self, now: datetime) -> None:
        if self._starts_at is None or now - self._starts_at >= STARTS_EVERY:
            got = await self.readers.starts(self.clock_kinds)
            self.starts = got + [s for s in self.starts if s.domain in self.readers.starts_unread]
            self.visited = await self.store.visited(now - VISITS_OVER)
            self.cost = {r["domain"]: float(r["total_mean"]) for r in await self.store.cost(now - COST_OVER)}
            self._starts_at = now

    async def _take_asked_looks(self, now: datetime) -> None:
        """The looks Prime asked for, each once: in line, or refused with the reason. While another look from the same start waits or runs,
        this one stays on the agenda as asked, and is taken when that one has ended."""
        agenda = self.agenda.agenda
        asked = [k for k in (agenda.looks if agenda else ()) if k.state == "asked" and (k.due_at is None or k.due_at > now)]
        self.asked_error, self.asked_waiting = None, {}
        stored = await self.store.asked_already(k.request_id for k in asked) if asked else set()
        for k in (k for k in asked if k.request_id not in stored):
            ref, stop = openable(k.start_ref), direction_for(agenda, look_names(k.start_ref, request_id=k.request_id)).stop
            why_not = f"stopped before it began: {stop}" if stop else None if ref else "an explorer can not open such a record"
            try:
                if not why_not and ref in await self.store.starts_in_line() and ref not in await self._asked_before(now):
                    self.asked_waiting[k.request_id] = ref
                    continue
                await self._open_chain(ExplorationRequestV1(start_ref=ref or k.start_ref, why=k.why), now, root_kind="prime_request", domain=k.domain,
                                       mode="request", asked_by=REQUEST_REF + k.request_id, started_by_prime=True, why_not=why_not)
            except Exception as exc:  # noqa: BLE001 -- one look that can not be stored holds up no other. It is tried again until it is due.
                self.asked_error = f"{k.request_id}: {type(exc).__name__}: {str(exc)[:200]}"
                logger.warning("asked_look_not_stored request_id=%s", self.asked_error)

    async def _asked_before(self, now: datetime) -> set[str]:
        return {ref for ref, kind, _ in await self.store.recent_starts(now - rules.REPEAT_WINDOW, asked_for=True) if kind == "explorer"}

    async def _preferred(self, now: datetime) -> Optional[ExplorationWorkV1]:
        """A thing an answer says to look at first. Stored as a request, so it counts in no comparison of modes."""
        agenda = self.agenda.agenda
        said = [d for d in (agenda.directions if agenda else ()) if d.prefer_refs]
        if not said:
            self.direction_held, self._directions_named = {}, 0
            return None
        await self._load_starts(now)
        # The same rule as for a look Prime asked for. One of those that waits for the same start goes before the wish.
        busy = await self._asked_before(now) | await self.store.starts_in_line() | set(self.asked_waiting.values())
        free = [s for s in self._in_said_domain() if s.ref not in busy]
        wished = {r: d.at for d in sorted(said, key=lambda d: d.at) for r in d.prefer_refs}
        opened = await self._opened_at({s.ref: wished[s.ref] for s in free if s.ref in wished})
        start = preferred_start(agenda, free, opened)
        if start is None:
            return await self._from_the_threads_start(agenda, said, free, now)
        by = [d for d in said if start.ref in d.prefer_refs]
        newest = max(by, key=lambda d: d.at)
        # A named thing is memory's too: without the graph user a graph look would only fail.
        domain = "memory" if start.domain == "graph" and self.readers.graph is None else start.domain
        return await self._open_chain(ExplorationRequestV1(start_ref=start.ref, why=f"{domain}: an answer says to look here first"), now,
                                      root_kind="thing", domain=domain, mode="request",
                                      asked_by=_direction_name(newest),
                                      started_by_prime=any(d.by == "prime" for d in by))  # what Prime started never supports itself

    async def _from_the_threads_start(self, agenda: PrimeAgendaV1, said: Sequence[AgendaDirectionV1], free: Sequence[Start],
                                      now: datetime) -> Optional[ExplorationWorkV1]:
        """A preferred thing no look can start from (a project step, a chat turn): the look starts from the thread's own start, and its first
        step goes there, since a look takes what an answer names before anything else. One such look for each answer, newest answer first.
        Live 2026-12-24: Prime's first direction preferred a project step, no look opened, and nothing said so. Why none opened, or why the
        one that did never got there, is kept for health and logged when it changes. What was read about an answer is kept, so a pass on
        which nothing can open reads nothing."""
        known, at_hand, held, opening = {s.ref for s in self.starts}, {s.ref: s for s in free}, {}, None
        names = {_direction_name(d): d for d in said}
        named, out = set(), {w.asked_by for w, _ in self._running.values()}
        self._direction_asked = {k: v for k, v in self._direction_asked.items() if k in names}
        for name, d in sorted(names.items(), key=lambda kv: kv[1].at, reverse=True):
            # Only the form a look stores when it opens a thing: another form (promise: for act:) would be asked for and never found.
            things = [r for r in d.prefer_refs if r not in known and openable(r) == r]      # a start is ``preferred_start``'s
            if all(r in known for r in d.prefer_refs):
                continue
            named.add(name)
            if name in out:
                continue            # a look this answer opened is out, from a preferred start or from the thread's start
            was = self._direction_asked.get(name)
            if was is not None and was.startswith(LOOK_OUT):
                was = self._direction_asked[name] = await self._look_ended(was, things, names)
            if (was or "").startswith((MET, LOOK_OUT)):
                continue
            if was:
                held[name] = was
            elif _set_aside_since(d, agenda):
                held[name] = "set_aside_since"      # the thread was set aside after the wish: no look is spent on it
            elif not things:
                held[name] = "not_openable"
            elif not any(n in known for n in d.applies_to):
                held[name] = "no_thread_start"
            else:
                if was is None:     # read once: the look an earlier process made for it. A look from a preferred start is not this one.
                    made = await self.store.work("asked_by = %(a)s AND NOT (start_ref = ANY(%(p)s))", {"a": name, "p": list(d.prefer_refs)}, limit=1)
                    was = self._direction_asked[name] = await self._look_ended(LOOK_OUT + made[0].work_id, things, names) if made else ""
                    if was:
                        if not was.startswith((MET, LOOK_OUT)):
                            held[name] = was
                        continue
                if opening is not None:
                    continue        # one look a pass; this answer's turn is next
                took = None
                for s in (at_hand[n] for n in d.applies_to if n in at_hand):
                    look = direction_for(agenda, look_names(s.ref))
                    ref = next((r for r in things if r in look.prefer and look.allows(in_domain(r, look))), None)
                    if ref is not None and look.stop is None and s.ref not in look.avoid and look.allows(s.domain):
                        took = (s, ref)
                        break
                if took is None:
                    why = "ruled_out" if any(n in at_hand for n in d.applies_to) else "thread_start_not_free"
                    # Asked when the reason is new, not on every pass: the look from a preferred start may have gone to the thing too.
                    if self.direction_held.get(name) != why and (got := await self._own_look_reached(name, things)):
                        self._met(name, OWN_LOOK, got)
                    else:
                        held[name] = why
                elif (at := (await self._opened_at({took[1]: d.at})).get(took[1])) is not None and at > d.at:
                    got = await self._own_look_reached(name, things)    # by a look of this answer, or by some other look
                    self._met(name, OWN_LOOK if got else ANOTHER_LOOK, got)
                else:
                    opening = (name, d, *took)
        self._directions_named = len(named)
        if opening is None:
            self._tell_held(held)
            return None
        name, d, start, ref = opening
        domain = "memory" if start.domain == "graph" and self.readers.graph is None else start.domain
        work = await self._open_chain(ExplorationRequestV1(start_ref=start.ref, why=f"{domain}: an answer says to look at {ref} first"[:300]),
                                      now, root_kind="thing", domain=domain, mode="request", asked_by=name,
                                      started_by_prime=d.by == "prime")   # what Prime started never supports itself
        self._direction_asked[name] = LOOK_OUT + work.work_id if work is not None else "look_refused"
        if work is None:
            held[name] = "look_refused"
        self._tell_held(held)
        return work

    async def _look_ended(self, was: str, things: Sequence[str], names: Mapping[str, AgendaDirectionV1]) -> str:
        """How the look an answer opened came out: still out, the thing was opened, or why it was not. Read once, when it has ended."""
        work_id = was.removeprefix(LOOK_OUT)
        if work_id in self._running:
            return was
        rows = await self.store.work("work_id = %(w)s", {"w": work_id}, limit=1)
        if not rows or rows[0].state in ("requested", "admitted", "running"):
            return was if rows else "look_failed"
        work = rows[0]
        # An older answer on the same thread may have named a thing this look opened too.
        for other, d in names.items():
            if not self._direction_asked.get(other) and work.finished_at and work.finished_at > d.at and set(d.prefer_refs) & set(work.opened_refs):
                self._met(other, ANOTHER_LOOK, work.work_id)
        if set(things) & set(work.opened_refs):
            return self._met(work.asked_by or "", OWN_LOOK, work.work_id)
        return {"refused": "look_refused", "failed": "look_failed"}.get(work.state, "look_ended_without_it")

    async def _own_look_reached(self, name: str, things: Sequence[str]) -> Optional[str]:
        """The look carrying this answer's id that opened one of its things, if one did: the look from a preferred start counts too."""
        got = await self.store.work("asked_by = %(a)s AND opened_refs && %(t)s::text[]", {"a": name, "t": list(things)}, limit=1)
        return got[0].work_id if got else None

    def _met(self, name: str, how: str, work_id: Optional[str]) -> str:
        """The thing an answer named was opened. Told once: by the look this answer opened, or by another look."""
        logger.info("direction_met direction=%s by=%s work=%s boot=%s", name, how.removeprefix(MET), work_id or "-", self._boot)
        self._direction_asked[name] = how
        return how

    def _tell_held(self, held: dict[str, str]) -> None:
        for name, why in held.items():
            if self.direction_held.get(name) != why:
                logger.info("direction_no_look direction=%s why=%s boot=%s", name, why, self._boot)
        self.direction_held = held

    async def _free_starts(self, starts: Optional[Sequence[Start]] = None) -> list[Start]:
        """The starts no answer rules out: of these, or of all."""
        agenda = self.agenda.agenda
        said = [d for d in (agenda.directions if agenda else ()) if d.avoid_refs]
        named = await self._named_at(self.readers, {r for d in said for r in d.avoid_refs}, min(d.at for d in said)) if said else {}
        return allowed_starts(agenda, self._in_said_domain() if starts is None else starts, named_at=named)

    def _in_said_domain(self) -> list[Start]:
        """A named thing starts in the graph, and belongs to memory too: an answer that allows only memory starts it there."""
        agenda = self.agenda.agenda
        limited = {name for d in (agenda.directions if agenda else ()) if d.domains for name in d.applies_to}
        return [replace(s, domain=in_domain(s.ref, direction_for(agenda, look_names(s.ref))))
                if s.ref in limited and s.domain == "graph" and ref_kind(s.ref) in GRAPH_THINGS else s for s in self.starts]

    async def _named_at(self, eyes: Readers, refs: Iterable[str], since: datetime) -> dict[str, datetime]:
        """Kept for NAMED_KEPT, a read that failed too. Until then what an answer rules out stays ruled out."""
        now, key = self.now(), (frozenset(refs), since)
        self._named = {k: v for k, v in self._named.items() if now - v[0] < NAMED_KEPT}
        self._named_lost &= set(self._named)
        if key not in self._named:
            got: dict[str, datetime] = {}
            try:
                got = await eyes.named_at(*key)
            except Exception as exc:  # noqa: BLE001
                logger.warning("newer_records_unread err=%s", type(exc).__name__)
                self._named_lost.add(key)
            self._named[key] = now, got
        return self._named[key][1]

    async def _opened_at(self, wished: Mapping[str, datetime]) -> dict[str, datetime]:
        """``wished``: ref -> when an answer said to look there. One that was opened since is not asked for again."""
        ask = {r: at for r, at in wished.items() if (was := self._opened.get(r)) is None or was <= at}
        if ask:
            self._opened |= await self.store.opened_at(ask, min(ask.values()))
        return {r: self._opened[r] for r in wished if r in self._opened}

    # --- a graph look that died with the login (issue #6025) -----------------------------------------------------------------------

    async def _debt_rows(self, now: datetime) -> list[rules.DebtStart]:
        """The starts that still owe a graph look, and the share this repair took. Read once an hour, like the starts."""
        if self._debt_at is None or now - self._debt_at >= DEBT_EVERY:
            got = await self.store.graph_debt(rules.OUTAGE_REASONS, rules.GRAPH_DEBT_REF, rules.UNTESTED)
            share = await self.store.graph_debt_share(now - DAY, rules.OUTAGE_REASONS, rules.GRAPH_DEBT_REF, rules.UNTESTED)
            self._debt_look_at, self._debt_off_at = share.pop("last_look"), share.pop("last_write_off")
            self._debt = [rules.DebtStart(ref=r["start_ref"], tries=int(r["tries"]), last_fail_at=r["last_fail"], last_ask_at=r["last_ask"],
                                          last_reason=r["last_reason"]) for r in got]
            self._debt_share, self._debt_at = share, now
        return self._debt

    async def _graph_ruled_out(self, refs: Sequence[str], now: datetime) -> dict[str, datetime]:
        """Which of these an answer on the agenda keeps a graph look away from: the rule the daily look and the draw go by, and a stop. With
        each, when the newest answer about it was given."""
        free = {s.ref for s in await self._free_starts([Start(r, "graph", now, now) for r in refs])}
        agenda = self.agenda.agenda
        out = [r for r in refs if r not in free or direction_for(agenda, look_names(r)).stop]
        # The agenda can be read again while the starts are: with the answer gone, the start is left alone this time and not written off.
        said = agenda.directions if agenda else ()
        return {r: max((d.at for d in said if look_names(r) & set(d.applies_to)), default=now) for r in out}

    async def _graph_debt(self, now: datetime) -> Optional[ExplorationWorkV1]:
        """A start whose graph look failed while the graph login was gone gets one, or is written off in its own row (issue #6025).

        One look and one write-off every DEBT_SPACING, oldest failure first, never from a start the agenda rules out, and never from one that was looked at or
        asked for in the last day. Nothing happens while the newest graph read fails: a look would only spend itself on the login. "not read
        yet" proves no login either, so it waits too, and the daily graph look makes the first read."""
        if (state := self.readers.graph_state()) != "ok":
            self.graph_debt_error = f"the graph can not be read: {state}"
            return None
        try:
            rows = await self._debt_rows(now)
            ruled_out = await self._graph_ruled_out([d.ref for d in rows], now) if rows else {}
            look, off = rules.debt_plan(rows, now, ruled_out=ruled_out)
            if self._named_lost:    # ruled out only because a read failed: enough to leave a start alone, not to end its debt
                off = [(d, why) for d, why in off if d.ref not in ruled_out]
            look_due = self._debt_look_at is None or now - self._debt_look_at >= rules.DEBT_SPACING
            off_due = self._debt_off_at is None or now - self._debt_off_at >= rules.DEBT_SPACING
            # Read only when one of them may go now: between two of them every pass came by here, and paid for both reads. The list is up to an
            # hour old, and another rule may have looked there since. Until then ``free_now`` counts such a start too.
            if (look and look_due) or (off and off_due):
                busy = {ref for ref, kind, _ in await self.store.recent_starts(now - rules.REPEAT_WINDOW) if kind == "explorer"}
                busy |= await self.store.starts_in_line()
                look, off = [d for d in look if d.ref not in busy], [(d, why) for d, why in off if d.ref not in busy]
        except Exception as exc:  # noqa: BLE001 -- a repair that can not be read holds up no other look
            why = f"{type(exc).__name__}: {str(exc)[:200]}"
            if why != self.graph_debt_error:
                logger.warning("graph_debt_not_read boot=%s err=%s", self._boot, why)
            self.graph_debt_error = why
            return None
        self.graph_debt_error = None
        self.graph_debt = {"owing": len(rows), "free_now": len(look), "ruled_out": len(ruled_out), "to_write_off": len(off), **self._debt_share}
        if off and off_due:     # it starts nothing, so the pass goes on
            d, why_not = off[0]
            self._debt_off_at = now
            self._debt = [x for x in self._debt if x.ref != d.ref]
            await self._debt_chain(d, now, why_not)
        if not look or not look_due:
            return None
        d = look[0]
        self._debt = [replace(x, last_ask_at=now) if x.ref == d.ref else x for x in self._debt]
        self._debt_look_at = now
        return await self._debt_chain(d, now)

    async def _debt_chain(self, d: rules.DebtStart, now: datetime, why_not: Optional[str] = None) -> Optional[ExplorationWorkV1]:
        logger.info("graph_debt boot=%s start=%s tries=%d written_off=%s", self._boot, d.ref, d.tries, why_not or "no")
        return await self._open_chain(ExplorationRequestV1(start_ref=d.ref, why=f"the graph look owed since {d.last_fail_at:%Y-%m-%d} (#6025)"),
                                      now, root_kind="thing", domain="graph", mode="request", asked_by=rules.GRAPH_DEBT_REF + d.ref,
                                      why_not=why_not)

    async def _due(self, now: datetime) -> Optional[ExplorationWorkV1]:
        await self._load_starts(now)
        free = await self._free_starts()
        for due in rules.due_domains(await self.store.last_looks(now - COST_OVER), now, {s.domain for s in free}):
            work = await self._choose("due", [s for s in free if s.domain == due], now)
            if work is not None:
                return work
        return None

    async def _draw(self, now: datetime, activation: str) -> Optional[ExplorationWorkV1]:
        # Without the graph user every graph look fails. The daily one says so; a drawn one would only say it again.
        pool = [s for s in await self._free_starts() if s.domain != "graph" or self.readers.graph is not None]
        return await self._choose(rules.draw_mode(self.s.shares(activation), self.rng), pool, now)

    async def _choose(self, mode: str, pool: list[Start], now: datetime) -> Optional[ExplorationWorkV1]:
        busy = frozenset(ref for ref, kind, _ in await self.store.recent_starts(now - rules.REPEAT_WINDOW) if kind == "explorer")
        start = rules.pick_start(mode, pool, self.visited, self.cost, now, self.rng, skip=busy)
        if start is None:
            return None
        return await self._open_chain(ExplorationRequestV1(start_ref=start.ref, why=f"{start.domain}: chosen by the coordinator"),
                                      now, root_kind="thing", domain=start.domain, mode=mode)

    async def _follow_changed_looks(self, now: datetime) -> None:
        """A sentinel asks for a follow-up by storing a changed look. One chain for each episode of a region, and after shadow one finding:
        an episode still open then is followed once more. One that could not be read is tried again the next day."""
        got = await self.store.changed_looks(now - 3 * DAY, recent=now - rules.REPEAT_WINDOW, shadow=self.s.scouts_shadow)
        for row in got[:LOOKS_FOLLOWED]:
            ref = f"scout_look:{row['look_id']}"
            await self._open_chain(ExplorationRequestV1(start_ref=ref, why=f"{row['region_id']} changed"), now, root_kind="scout_look",
                                   domain="organ", mode="request", asked_by=ref)

    async def _next_check(self, now: datetime) -> Optional[ExplorationWorkV1]:
        """Every second look at most checks a possible link."""
        if self._checked_last or not self.s.candidates_enabled:
            self._checked_last = False
            return None
        # One whose records could not be read is tried again after an hour, and holds up no other one.
        got = await self.store.candidates("state = 'open' AND NOT EXISTS (SELECT 1 FROM exploration_work w WHERE w.asked_by = "
                                          "'link_candidate:' || candidate_id AND (w.state IN ('admitted', 'running') OR w.requested_at > %(lo)s))",
                                          {"lo": now - STARTS_EVERY}, limit=1)
        if not got:
            return None
        self._checked_last = True
        c = got[0]
        return await self._open_chain(ExplorationRequestV1(start_ref=c.a_ref, why=f"may belong with {c.b_ref}"[:300]), now,
                                      root_kind="link_candidate", domain=check_domain(c), mode="check", asked_by=f"link_candidate:{c.candidate_id}")

    async def _open_chain(self, request: ExplorationRequestV1, now: datetime, *, root_kind: str, domain: str, mode: str,
                          asked_by: Optional[str] = None, started_by_prime: bool = False, why_not: Optional[str] = None) -> Optional[ExplorationWorkV1]:
        chain = WorkChainV1(chain_id=uuid4().hex, root_ref=request.start_ref, root_kind=root_kind, started_by_prime=started_by_prime,
                            limits_json=asdict(self.limits), state="open", opened_at=now)
        return await self._admit(request, None, chain, now, domain=domain, mode=mode, asked_by=asked_by, why_not=why_not)

    async def _admit(self, request: ExplorationRequestV1, parent: Optional[ExplorationWorkV1], new: Optional[WorkChainV1], now: datetime, *,
                     domain: str, mode: str = "request", asked_by: Optional[str] = None, why_not: Optional[str] = None) -> Optional[ExplorationWorkV1]:
        """Store the request either way: in line, or refused with its reason. It belongs to its parent's chain or starts ``new``.
        ``why_not``: the caller turns it away already."""
        chain_id = new.chain_id if new is not None else parent.chain_id
        chain = await self.store.chain_work(chain_id) if new is None else []
        asked_for = bool(asked_by) and asked_by.startswith(rules.ASKED_FOR)
        recent = [] if mode == "check" else await self.store.recent_starts(now - rules.REPEAT_WINDOW, asked_for=asked_for)
        why_not = why_not or rules.why_refused(request, parent, chain, recent, now, self.limits, mode=mode, replay_passed=self.replay_passed,
                                               asked_for=asked_for)
        if mode == "context_led" and not why_not:
            # Before the row exists, so the first context-led look is never readable as one. If this can not be stored: no look.
            # The end of a day: a closing time to the second would name the look that set it.
            end = (now + MODE_TEST + DAY).astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
            if not await self.store.open_mode_test(end) and await self.store.mode_test_too_short(now + MODE_TEST):
                why_not = rules.MODE_TEST_TOO_SHORT
        limits = ExplorationLimitsV1(steps=self.s.look_steps, db_seconds=self.s.look_db_seconds, wall_seconds=self.s.look_wall_seconds,
                                     scouts_shadow=self.s.scouts_shadow)
        work = ExplorationWorkV1(
            work_id=uuid4().hex, kind=request.kind, chain_id=chain_id, parent_id=parent.work_id if parent else None, domain=domain,
            start_ref=request.start_ref, mode=mode, depth=parent.depth + 1 if parent else 1, why=request.why, asked_by=asked_by,
            limits_json=limits.model_dump(), state="refused" if why_not else "admitted", reason=why_not and why_not[:REASON_CAP], requested_at=now,
            admitted_at=None if why_not else now, finished_at=now if why_not else None)
        await self.store.add_work(work, new)
        if why_not:
            logger.info("look_refused chain_id=%s start=%s reason=%s", chain_id, request.start_ref, why_not)
            await self.store.close_chain(chain_id, now)
            return None
        return work

    # --- one look ---------------------------------------------------------------------------------------------------------------

    async def _explore(self, work: ExplorationWorkV1, eyes: Readers) -> None:
        limits, began = ExplorationLimitsV1(**work.limits_json), time.monotonic()
        read_before, wall_before = work.db_seconds, work.wall_seconds
        trail, failed = Trail(work.start_ref), [s.ref for s in work.steps_json if s.status != "opened"]
        request_id = await self.store.request_of(work.chain_id)
        # What the model said has nothing to do with the start. This look leaves it alone, unless an answer names it.
        declined = [r for s in work.steps_json if s.pick and s.pick.outcome == "stopped" for r in s.pick.options]

        def skip(said: Direction) -> list[str]:
            return [*failed, *(r for r in declined if r not in said.prefer)]

        def bill() -> None:
            work.db_seconds = round(read_before + eyes.seconds, 4)
            work.wall_seconds = round(wall_before + time.monotonic() - began, 2)

        # A look that goes on after a restart or OFF reads again what it had opened: only refs are stored, not the records.
        for ref in work.opened_refs:
            trail.add(await eyes.open(ref, domain=work.domain, limit_sec=limits.db_seconds - work.db_seconds))
            bill()
        ref: Optional[str] = work.start_ref if not work.steps_json else work.steps_json[-1].took
        stopped, told, ended_by_answer = None, Direction(), False
        while len(work.steps_json) < limits.steps:
            bill()
            if work.db_seconds >= limits.db_seconds or work.wall_seconds >= limits.wall_seconds:
                if ref is not None:
                    stopped = "database_time: this look used its own limit" if work.db_seconds >= limits.db_seconds else "wall_time"
                break
            if (await self.presence())[0] == "off":
                if ref is None:     # it had nowhere left to go: only what it found is still to be stored
                    break
                work.state, work.waiting_on = "admitted", PRESENCE_OFF
                await self.store.save_work(work)
                return
            said = await self._said(work, request_id, trail)
            if said.stop:
                stopped, ended_by_answer = said.stop, True
                break
            if not work.steps_json:
                # Work that another look asked for may wait in line while an answer rules it out. What was asked for or drawn just now may not.
                if work.parent_id and not allowed_options([ExplorationOptionV1(ref=work.start_ref, links=0, visits=0)], said,
                                                          named_at=(await self._around(work, trail, eyes, said)).named_at,
                                                          domain_of=lambda r: in_domain(r, said)):
                    stopped, ended_by_answer = "an answer rules out where it starts", True
                    break
            elif said != told:
                # The answer came after this step was chosen: choose again. What a model chose stands while the answer allows it.
                last, around = work.steps_json[-1], await self._around(work, trail, eyes, said)
                again = self._next(trail, said, around, skip(said))
                if not self._pick_stands(last.pick, again, said, around):
                    if last.pick and last.pick.outcome != "refused" and not last.pick.overridden and again != last.pick.model_took:
                        last.pick.overridden = "a direction came after it"
                    ref = last.took = again
            told = said
            if ref is None:
                break
            got = await eyes.open(ref, domain=work.domain, limit_sec=min(limits.db_seconds - work.db_seconds,
                                                                         limits.wall_seconds - work.wall_seconds))
            trail.add(got)
            said = told = await self._said(work, request_id, trail, read=False)     # a look at a region knows which one only now
            around = await self._around(work, trail, eyes, said)
            options, hubs = trail.options(ref, around.visits) if got.status == "opened" else ([], 0)
            options = allowed_options(options, said, named_at=around.named_at, domain_of=lambda r: in_domain(r, said))
            if got.status == "opened":
                work.opened_refs.append(ref)
            else:
                failed.append(ref)
            step = ExplorationStepV1(n=len(work.steps_json) + 1, at=self.now(), ref=ref, status=got.status, reason=got.reason,
                                     options=options, hubs_left_out=hubs, more=got.more, db_seconds=got.db_seconds)
            tied = self._tied(trail, said, around, skip(said)) if trail.opened else []
            ref = tied[0] if tied else None
            step.took = ref if step.n < limits.steps else None
            work.steps_json.append(step)
            bill()
            await self.store.save_work(work)
            if (self.pick is not None and step.took and len(tied) > 1 and limits.wall_seconds - work.wall_seconds >= PICK_WALL_SEC
                    and not (self._pick_after and self.now() < self._pick_after)
                    and not any(s.pick and (s.pick.reason or "").startswith(START_WORDLESS) for s in work.steps_json) and await self._prime_allows_pick()):
                # The step is stored with code's choice first, so a restart while the model is asked loses nothing.
                step.pick = await self._ask_model(work.start_ref, tied, eyes, words_sec=limits.db_seconds - work.db_seconds)
                if step.pick.outcome != "refused":
                    ref = step.took = step.pick.model_took
                if step.pick.outcome == "stopped":
                    declined.extend(step.pick.options)
                    if unseen := [r for r in tied if r not in step.pick.options]:
                        # It turned down what it was shown, and that was not everything.
                        ref = step.took = unseen[0]
                        step.pick.overridden = f"{len(unseen)} tied options were not shown"
                bill()
                await self.store.save_work(work)
        if not trail.opened:
            first = work.steps_json[0] if work.steps_json else None
            why = f"{first.status}: {first.reason}" if first and first.status != "opened" else "unavailable: it could not be read again"
            await self._finish(work, "stopped" if ended_by_answer else "failed", stopped or why)
            return
        made, unchecked = await self._findings(work, trail, eyes, lambda: min(
            limits.db_seconds - read_before - eyes.seconds, limits.wall_seconds - wall_before - (time.monotonic() - began)))
        said = await self._said(work, request_id, trail)
        if said.stop and not ended_by_answer:
            stopped, ended_by_answer = said.stop, True
        asked = [] if ended_by_answer else self._requests(trail, made, said, await self._around(work, trail, eyes, said), skip(said))
        work.result_json = {"findings": [f.finding_id for f in made], "requests": [r.model_dump(mode="json") for r in asked],
                            "domains": sorted({domain_of(r) for r in trail.opened}), **({"unchecked": unchecked} if unchecked else {})}
        bill()
        # The requests are in the stored result before the look ends, and in line before the chain can close.
        await self.store.save_work(work)
        # After a restart some may be in line already.
        stored = {w.start_ref for w in await self.store.chain_work(work.chain_id) if w.parent_id == work.work_id}
        for r in (r for r in asked if r.start_ref not in stored):
            kept = work.domain == "graph" and ref_kind(r.start_ref) in ("referent", "graph_node")
            await self._admit(r, work, None, self.now(), domain="graph" if kept else domain_of(r.start_ref), asked_by=f"finding:{r.finding_id}")
        await self._finish(work, "stopped" if stopped else "done", stopped)

    async def _said(self, work: ExplorationWorkV1, request_id: Optional[str], trail: Trail, *, read: bool = True) -> Direction:
        """What the answers say about this look now."""
        if read:
            await self.read_agenda()
        start = trail.opened.get(work.start_ref)
        look = start.facts.get("look") if start else None
        return direction_for(self.agenda.agenda, look_names(work.start_ref, chain_id=work.chain_id, request_id=request_id,
                                                            region_id=look["region_id"] if look else None))

    async def _around(self, work: ExplorationWorkV1, trail: Trail, eyes: Readers, said: Direction) -> Around:
        near = {r for x in trail.links for r in (x.a, x.b)} | set(trail.same_time)
        return Around(
            visits=await self.store.visits(near - {work.start_ref}),
            named_at=await self._named_at(eyes, said.avoid, min(said.avoid.values())) if said.avoid else {},
            opened_at=await self._opened_at(said.prefer),
            too_far=tuple(r for r in near if work.domain == "graph" and (trail.hops(r) or 0) > GRAPH_HOPS))

    async def _prime_allows_pick(self) -> bool:
        why = (await self.presence())[3]
        if why is not None:
            self.pick_held[why] = self.pick_held.get(why, 0) + 1
        return why is None

    async def _things(self, refs: list[str], eyes: Readers, words_sec: float) -> tuple[dict[str, PickThingV1], dict[str, str]]:
        """What a model may be shown of these, and with the switch on why the others say nothing."""
        if not self.s.words_enabled:
            return {r: PickThingV1(ref=r, kind=k, label=w) for r, (k, w) in (await eyes.labels(refs)).items()}, {}
        words = await eyes.words(refs, limit_sec=min(WORDS_SEC, words_sec))
        # A read that failed is not a record without words: raised, it is an "unasked" refusal that rests, as a failed label read is.
        if lost := [w for w in words.values() if (w.why or "").startswith("unread: ")]:
            worst = next((w for w in lost if w.why == "unread: QueryCanceled"), lost[0])
            raise WordsUnread(f"{worst.kind} {worst.why}", worst.why.removeprefix("unread: "))
        return ({r: PickThingV1(ref=r, kind=w.kind, label=clip(f'known only by its name: "{w.text}"', WORDS_MAX) if w.named else w.text)
                 for r, w in words.items() if w.text},
                {r: w.why for r, w in words.items() if w.why})

    async def _ask_model(self, start: str, tied: list[str], eyes: Readers, *, words_sec: float) -> StepPickV1:
        """One of several equally good next steps, or stop. Anything that goes wrong is a refusal, and code's step stands."""
        asked = StepPickV1(pick_id=uuid4().hex, options=[], code_took=tied[0], outcome="refused", reason="no_labels: fewer than two have words")
        reading, words_on = True, self.s.words_enabled
        try:
            things, silent = await self._things([start, *tied], eyes, words_sec) if words_sec > 0 or not words_on else ({}, {})
            reading = False
            shown = [things[r] for r in tied if r in things][:PICK_OPTIONS_MAX]
            asked.withheld = silent
            if words_on and words_sec <= 0:
                asked.reason = f"{LOOK_TIME_SPENT} 0.00 s left, so no words were read"
            elif start not in things:
                asked.reason = START_WORDLESS + (f" ({silent[start]})" if start in silent else "")
            elif len(shown) > 1:
                asked.options = [o.ref for o in shown]
                got = await self.pick(ExplorationPickRequestV1(pick_id=asked.pick_id, start=things[start], options=shown))
                if got.outcome == "picked" and got.ref not in asked.options:
                    raise ValueError("the answer names something that was not an option")
                asked.outcome, asked.model_took, asked.reason, asked.served_by = got.outcome, got.ref, got.reason, got.served_by
            elif silent:
                why = Counter(f"{ref_kind(r)} {silent[r].split(':')[0]}" for r in tied if r in silent)
                asked.reason = f"{asked.reason} ({', '.join(f'{n} {k}' for k, n in sorted(why.items()))})"[:300]
        except Exception as exc:  # noqa: BLE001
            asked.outcome, asked.model_took, asked.reason = "refused", None, f"unasked: {type(exc).__name__}: {str(exc)[:200]}"
            cause = exc.cause if isinstance(exc, WordsUnread) else type(exc).__name__
            if reading and (isinstance(exc, TimeoutError) or cause == "QueryCanceled"):     # all the reads together, or one that the server stopped
                cause = "read_too_slow"
            if cause == "read_too_slow" and words_on and words_sec < WORDS_SEC:
                asked.reason = f"{LOOK_TIME_SPENT} {words_sec:.2f} s left, and the words were not read in it"
            else:
                self.pick_unasked[cause] = self.pick_unasked.get(cause, 0) + 1
            # Not "no words": the read or the request failed. No text of a record is in it.
            logger.warning("explorer_pick_unasked pick_id=%s start=%s reason=%s", asked.pick_id, start, asked.reason)
        # Without words nothing was asked, and the next tie may have them: resting here would cost picks (18.8 a day down to 11.3, replayed
        # on 7 days of looks).
        if asked.outcome == "refused":
            why = str(asked.reason).split(":")[0]
            self.pick_refusals[why] = self.pick_refusals.get(why, 0) + 1
            if why not in ("no_labels", "start_wordless", "look_time_spent"):
                self._pick_after = self.now() + PICK_REST
        self.picks[asked.outcome] += 1
        return asked

    @staticmethod
    def _pick_stands(pick: Optional[StepPickV1], again: Optional[str], said: Direction, around: Around) -> bool:
        """The look is doing what a model answered, and the direction in force now neither forbids that nor names something to take first."""
        if pick is None or pick.outcome == "refused" or pick.overridden or again in said.prefer:
            return False
        return pick.model_took is None or bool(allowed_options([ExplorationOptionV1(ref=pick.model_took, links=0, visits=0)], said,
                                                               named_at=around.named_at, domain_of=lambda r: in_domain(r, said)))

    @staticmethod
    def _tied(trail: Trail, said: Direction, around: Around, skip: Iterable[str]) -> list[str]:
        """What code takes first, then what only the alphabet puts behind it."""
        # Too far from the start is a limit on the draw. A thing an answer names is taken wherever it is.
        ahead = [*skip, *(r for r in around.too_far if r not in said.prefer)]
        return next_tied(trail, around.visits, said, named_at=around.named_at, opened_at=around.opened_at, domain_of=lambda r: in_domain(r, said),
                         skip=ahead)

    @staticmethod
    def _next(trail: Trail, said: Direction, around: Around, skip: Iterable[str]) -> Optional[str]:
        tied = Coordinator._tied(trail, said, around, skip)
        return tied[0] if tied else None

    def _requests(self, trail: Trail, made: list[ExplorationFindingV1], said: Direction, around: Around,
                  failed: Iterable[str]) -> list[ExplorationRequestV1]:
        """A look that found something may ask for what it had no steps left for: its best options not opened."""
        out, skip = [], list(failed)
        for _ in range(self.limits.children if made else 0):
            ref = self._next(trail, said, replace(around, too_far=()), skip)
            if ref is None:
                break
            skip.append(ref)
            out.append(ExplorationRequestV1(start_ref=ref, why=f"goes on from a {made[0].kind}", finding_id=made[0].finding_id))
        return out

    # --- what it found ------------------------------------------------------------------------------------------------------------

    async def _findings(self, work: ExplorationWorkV1, trail: Trail, eyes: Readers, left: Callable[[], float],
                        ) -> tuple[list[ExplorationFindingV1], Optional[str]]:
        """What was found, and why the joining checks did not finish, if they did not. They spend what the steps left."""
        now = self.now()
        look = trail.opened.get(work.start_ref)
        row = look.facts.get("look") if look else None
        # A look asked for in shadow makes none, also when shadow has ended since. An episode still open is followed again.
        shadow = self.s.scouts_shadow or bool(work.limits_json.get("scouts_shadow"))
        drafts = [findings.deviation(row, shadow=shadow) if row else None, findings.connection(trail),
                  findings.contradiction(trail), findings.gap(trail, now)]
        # What this look stored before a restart is still its own.
        made = await self.store.findings(now - EARLIER, work_id=work.work_id)
        for d in filter(None, drafts):
            if not d.upstream:
                d.upstream = str(trail.opened[d.evidence[0]].facts.get("upstream") or d.evidence[0])
            await self._store_finding(d, work, trail, (), made, look_id=row["look_id"] if d.kind == "deviation" else None)
        if not made:
            return made, None
        earlier = [f for f in await self.store.findings(now - EARLIER) if f.work_id != work.work_id]
        works = await self.store.work("work_id = ANY(%(ids)s)", {"ids": [f.work_id for f in earlier if f.work_id][:EARLIER_WORKS]})
        before = {s.ref: [o.ref for o in s.options if o.via == "link"] for w in works for s in w.steps_json if s.status == "opened"}
        opened_before = {r for w in works for r in w.opened_refs}
        mine = {s.ref: [o.ref for o in s.options if o.via == "link"] for s in work.steps_json if s.status == "opened"}

        async def ask(read: Callable[..., Awaitable[Any]], *args: Any) -> Any:
            if left() <= 0:
                raise TimeoutError("the look used its own limit")
            eyes.limit(left())
            return await read(*args)
        try:
            for f in list(made):
                for d in findings.bridges(f.things, mine, before, trail.degree):
                    if not await ask(eyes.joined, *d.detail["ends"]):
                        await self._store_finding(d, work, trail, opened_before, made)
                        break
                for thing in [t for t in f.things if findings.is_subject(t)][:THINGS_CHECKED]:
                    touches = await ask(self._touches, eyes, thing, now)
                    # 400 shuffles take up to a second: not on the loop that answers /health.
                    d = await asyncio.to_thread(findings.convergence, thing, touches, set(trail.opened) | opened_before, now)
                    if d is not None:
                        await self._store_finding(d, work, trail, opened_before, made)
        except Exception as exc:  # noqa: BLE001 -- what was found stays, and the look says what it could not check
            return made, f"{type(exc).__name__}: {str(exc)[:200]}"
        return made, None

    async def _touches(self, eyes: Readers, thing: str, now: datetime) -> list[Touch]:
        rows, fed = await eyes.touches(thing, now - findings.CONVERGE_HISTORY)
        source = findings.one_source([r["record"] for r in rows], fed)
        return [Touch(r["record"], self.organ_of.get(r["source_kind"], r["source_kind"]), r["at"], source[r["record"]]) for r in rows]

    async def _store_finding(self, draft: Draft, work: ExplorationWorkV1, trail: Trail,
                             opened_before: Iterable[str], made: list[ExplorationFindingV1], *, look_id: Optional[str] = None) -> None:
        earlier = await self.store.findings(self.now() - EARLIER, things=draft.things)
        # Kept with the finding: what the graph says is a hub is in no table that the route could ask later.
        if hubs := [r for r in draft.things if trail.degree.get(r, 0) > HUB_OVER]:
            draft.detail["hubs"] = hubs
        try:
            row = findings.as_finding(draft, finding_id=uuid4().hex, chain_id=work.chain_id, found_at=self.now(), opened=trail.opened,
                                      earlier=earlier, earlier_opened=opened_before, work_id=work.work_id, look_id=look_id)
        except EvidenceNotOpened as exc:
            logger.warning("finding_refused work_id=%s why=%s", work.work_id, exc)
            return
        if row is not None:
            try:
                check_readable(row)
            except ValueError as exc:
                logger.warning("finding_refused work_id=%s why=%s", work.work_id, str(exc)[:500])
                return
            await self.store.add_finding(row)
            made.append(row)
            await self._tell(row)

    async def _tell(self, row: ExplorationFindingV1) -> None:
        """orion-mind reads the stored row sooner. A message that is lost costs the wait for its next read, and never the look."""
        if self.tell is None:
            return
        try:
            async with asyncio.timeout(TELL_SEC):
                await self.tell(row)
        except Exception as exc:  # noqa: BLE001
            self.tell_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            logger.warning("finding_not_announced finding_id=%s err=%s", row.finding_id, self.tell_error)
            return
        self.told, self.tell_error = self.told + 1, None

    # --- checking a possible link ---------------------------------------------------------------------------------------------------

    async def _check(self, work: ExplorationWorkV1, eyes: Readers) -> None:
        """Open both records. Confirmed only by what they hold; the link itself is stored by the experience graph's writer, not here."""
        began, now = time.monotonic(), self.now()
        got = await self.store.candidates("candidate_id = %(id)s", {"id": str(work.asked_by).split(":", 1)[1]})
        if not got:
            await self._finish(work, "failed", "the possible link is gone")
            return
        c, opened = got[0], []
        work.steps_json, work.opened_refs = [], []
        for n, ref in enumerate((c.a_ref, c.b_ref), 1):
            o = await eyes.open(ref, domain="memory")
            opened.append(o)
            work.steps_json.append(ExplorationStepV1(n=n, at=self.now(), ref=ref, status=o.status, reason=o.reason, more=o.more,
                                                     db_seconds=o.db_seconds, took=c.b_ref if n == 1 else None))
            work.opened_refs += [ref] if o.status == "opened" else []
        work.db_seconds, work.wall_seconds = round(work.db_seconds + eyes.seconds, 4), round(time.monotonic() - began, 2)
        if any(o.status == "unavailable" for o in opened):
            # Not checked: it stays open and is tried again later.
            await self._finish(work, "failed", "unavailable: a record could not be read")
            return
        a, b = opened
        state, evidence, through = candidates.verdict(a, b) if len(work.opened_refs) == 2 else ("rejected", [], None)
        await self.store.save_candidate(LinkCandidateV1(**{
            **c.model_dump(), "state": state, "work_id": work.work_id, "opened_refs": work.opened_refs, "evidence_refs": evidence, "checked_at": now}))
        work.result_json = {"possible_link": state, "joined_by": through, "findings": [], "requests": [],
                            "domains": sorted({domain_of(r) for r in work.opened_refs})}
        await self._finish(work, "done")

    # --- the loop, and what it says about itself -------------------------------------------------------------------------------------

    def pause_sec(self) -> float:
        """Until the next pass. A pass costs about 0.1 s of database time, billed to the next look. Every 15 s that is about what 600 s a day releases,
        so a coordinator that had run out stayed out. While Prime is OFF nothing can start either, and that waiting is billed too. A nudge
        still wakes it at once: the normal end of a look is one, and so is Prime coming back. A presence or an agenda that could not be read, and a pass
        that failed, are tried again as soon as ever: these are usually short, and what a failed pass says about time is from the pass before."""
        slow = self.last.get("idle") == DATABASE_TIME or (self.last.get("presence") == "off" and not str(self.last.get("why")).startswith("unread"))
        return self.s.pass_sec * (SLOW_PASSES if slow and not self.last_error else 1)

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            self._nudge.clear()
            try:
                await self.one_pass()
                self.last_error = None
            except Exception as exc:  # noqa: BLE001 -- said in health; the next pass tries again
                why = f"{type(exc).__name__}: {str(exc)[:200]}"
                if why != self.last_error:
                    logger.warning("explorer_pass_failed err=%s", why)
                self.last_error = why
            waits = [asyncio.ensure_future(stop.wait()), asyncio.ensure_future(self._nudge.wait())]
            try:
                await asyncio.wait(waits, timeout=self.pause_sec(), return_when=asyncio.FIRST_COMPLETED)
            finally:
                for w in waits:
                    w.cancel()
        for _, task in list(self._running.values()):
            task.cancel()

    async def settle(self) -> None:
        """Wait for the looks that are running (tests and the live eval)."""
        while self._running:
            await asyncio.gather(*(t for _, t in self._running.values()), return_exceptions=True)
            await asyncio.sleep(0)

    def health(self) -> dict[str, Any]:
        return {**self.last, "running": len(self._running), "starts": len(self.starts), "last_error": self.last_error,
                "agenda": self._agenda_health(), "model_picks": {**self.picks, "refused_by_reason": dict(self.pick_refusals), "unasked_by_cause": dict(self.pick_unasked), "not_asked": dict(self.pick_held)}, "findings_told": self.told, "tell_error": self.tell_error,
                "asked_look_error": self.asked_error, "asked_looks_waiting": len(self.asked_waiting),
                "scout_looks": self.store.looks_error or "ok", "scouts_shadow": self.s.scouts_shadow, "starts_unread": self.readers.starts_unread, "graph": self.readers.graph_state(),
                "graph_debt": self.graph_debt, "graph_debt_error": self.graph_debt_error,      # starts that still owe a graph look (#6025)
                "possible_links_error": self.proposer.last_error if self.proposer else None}

    def _agenda_health(self) -> dict[str, Any]:
        """``error``: why the newest read gave nothing; the looks then go by the last one read, at ``read_at``."""
        a = self.agenda
        no_look, met = Counter(self.direction_held.values()), Counter(v.removeprefix(MET) for v in self._direction_asked.values() if v.startswith(MET))
        return {"known": a.known, "read_at": a.read_at, "error": a.error, "epoch": a.agenda.epoch if a.agenda else None,
                "seq": a.agenda.seq if a.agenda else None, "directions": len(a.agenda.directions) if a.agenda else 0,
                # Answers that name a thing no look can start from, as of the last pass. no_look: it is not opened, by reason. met: it was
                # opened, by the look the answer opened or by another one. None: no agenda could be read, so nothing is known (see error).
                # named: how many such answers the last pass looked at. 0: this path had nothing to do. Each one is in no_look, in met, has
                # its look out, or opens its look on a coming pass. It is counted on a pass where no preferred start was free to go first.
                "directions_named": self._directions_named if a.known else None,
                "directions_no_look": dict(no_look) if a.known else None, "directions_met": dict(met) if a.known else None}

    async def report(self, *, hide: bool) -> dict[str, Any]:
        """GET /exploration/now."""
        now = self.now()
        cost = await self.store.cost(now - COST_OVER)
        lined = await self.store.work("state IN ('admitted', 'running')", {}, limit=50)
        things = {d: sum(s.domain == d for s in self.starts) for d in rules.DOMAINS}
        pace = {r["domain"]: r["looks"] / max(1.0, (now - r["since"]) / DAY) for r in cost}
        return {
            "state": self.health(), "last_24h": await self.store.counts(now - DAY), "direction_looks": await self.store.direction_looks(),
            "sentinel_changes": await self.store.sentinel_changes(), "in_line": [rules.public_work(w.model_dump(mode="json"), HIDDEN, hide=hide) for w in lined],
            "cost_of_a_look": cost, "things": things,
            # How long one visit to everything takes at the pace measured over the same days.
            "full_pass_days": {d: rules.full_pass_days(n, pace.get(d, 0.0)) for d, n in things.items()}, "db_seconds_per_day": self.s.db_seconds_per_day, "fields_hidden": list(HIDDEN) if hide else [],
        }


__all__ = ["Coordinator"]
