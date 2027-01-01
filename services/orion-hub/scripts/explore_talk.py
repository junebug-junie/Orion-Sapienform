"""Body car explore-talk bridge, Hub side (spec docs/superpowers/specs/
2026-12-11-body-car-explore-talk-spec.md; PR #5022 design, issues #5034/#5035).

Three jobs, all behind ONE switch (``HUB_EXPLORE_TALK_ENABLED``, default off):

1. **Host check (issue #5035).** ``audio_origin=car`` on a /ws message is a
   client claim -- /ws calls accept() with no credential check. A car-claiming
   socket is refused unless its peer IP is in ``HUB_EXPLORE_TALK_CAR_IPS``
   (empty = refuse every car claim, fail closed). Knowing Juniper's browser
   thread id is not authority to speak as the car.
2. **Durable tick storage (issue #5034).** Every quiet-clock decision -- spoke,
   empty line, skipped for lease/turn/browser-thread, socket dropped -- writes
   one row to ``explore_talk_tick_log`` (manual_migration_explore_talk_v1.sql)
   and every spoken car turn row carries ``turn_origin`` (car_clock / car_voice
   / typed -- exactly TURN_ORIGINS, no fourth value). A Hub log line is not
   storage: the design's own words, and this table is why the audio patch can
   merge.
3. **The quiet clock.** In-process timer in the one Hub process (uvicorn with
   no --workers). Quiet starts when playback finished on a connected car
   socket, NOT when the turn started; a slow five-minute turn plus 300s quiet
   is why Juniper rejected 180s. A tick speaks only while
   ``PhysicalBodyStateV1.orion_session`` is present, ``status == "live"``, and
   now < ``expires_at`` -- never off the 12-second freshness word. A
   ``session_ended`` change latches the clock off when it arrives. The next
   line never starts while a turn is running; if Juniper holds talk during
   the quiet, her turn wins and the clock waits for her reply's playback.
   A skipped tick RE-ARMS the same gap (review round 3): the live-turn gate is
   "any socket", so a browser-tab turn or a briefly closed tab used to end the
   clock for the rest of the session, since only a car ``playback_done`` report
   re-armed it. Only these stop it for good: the lease ending (spec), the socket
   dropping, ``session_ended``, and ``quiet == 0`` -- each leaves its own row,
   so "the clock died" and "she stopped talking at the car" read differently.
   Speech refreshes neither ``last_activity_mono`` nor ``last_rc_mono`` -- this
   module never touches the Pi's lease; talking does not keep the session
   alive, and no spoken turn reaches a motor (it is a normal chat turn).
   A car that never reports playback does not end the clock (idea t-360d56): when no
   report comes for ``HUB_EXPLORE_TALK_PLAYBACK_REPORT_TIMEOUT_SEC``, the line is closed as
   ``playback_line_unresolved`` (reason=report_timeout) and the quiet starts. A turn of hers
   that ended with nothing to play starts it too.

The clock line is one short question: no frame path in this patch selects a
body frame, so it must not pretend Orion noticed something. It never calls
Retina POST /look and never writes motion_observed (issues #4768/#4744 stay
open). An empty line is a failed tick, recorded as one.

Fail-open everywhere except the gates: a store failure never eats a turn; a
gate failure never speaks.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional
from uuid import uuid4

logger = logging.getLogger("orion-hub.explore_talk")

# The turn origins issue #5034 requires on every spoken car-session row: the
# clock, Juniper's voice at the car, or text she typed. A browser-mic turn is
# outside that list and stays NULL, like every row written before the column.
TURN_ORIGIN_CAR_CLOCK = "car_clock"
TURN_ORIGIN_CAR_VOICE = "car_voice"
TURN_ORIGIN_TYPED = "typed"
TURN_ORIGINS = frozenset(
    {TURN_ORIGIN_CAR_CLOCK, TURN_ORIGIN_CAR_VOICE, TURN_ORIGIN_TYPED}
)

# Tick decisions stored per issue #5034. Kept in sync with the CHECK list in
# manual_migration_explore_talk_v1.sql.
TICK_DECISIONS = frozenset(
    {"spoke", "empty_line", "skipped_lease", "skipped_turn_running",
     "skipped_no_browser_thread", "skipped_no_runner", "socket_dropped",
     "quiet_cleared_user_turn", "session_ended_latch",
     "playback_device_accepted", "playback_device_failed",
     "playback_line_complete", "playback_line_partial",
     "playback_line_unresolved", "playback_line_dispatched",
     "capture_device_reported",
     "car_claim_refused", "clock_armed"}
)

# The spoke row keeps the line itself, so a later read can see what was said.
# A phrase list that rejects "I noticed" is not a check.
#
# Review round 3: 400 chars was shorter than the replies this brain actually
# writes (about 2200 chars average over 90d of Hub turns), and the tail is
# exactly where an unperceived claim would sit -- a cap that cuts the tail
# keeps the row unable to answer the question it exists for. The cap now sits
# above ordinary reply length, and every spoke row carries sha256 of the FULL
# text handed to TTS regardless of length: if a row is ever truncated, the
# hash still pins what the speaker was fed, and ``text_truncated`` says so.
SPOKE_TEXT_MAX = 4000


def car_host_allowed(host: Optional[str], allowlist_csv: str) -> bool:
    """Issue #5035 host check. Empty allowlist refuses every claim."""
    if not host:
        return False
    allowed = {p.strip() for p in (allowlist_csv or "").split(",") if p.strip()}
    return host in allowed


def lease_speakable(
    state: Any, *, now: Optional[datetime] = None
) -> tuple[bool, str]:
    """The lease gate from the spec. Returns (speakable, reason).

    Reads ``orion_session`` on the cached PhysicalBodyStateV1 -- present,
    status live, now before expires_at. None / ended / missing state all mean
    do not speak. Deliberately NOT the 12-second freshness word: a car on the
    shelf keeps publishing, so freshness can stay live after she ends the
    session.
    """
    if state is None:
        return False, "no_state"
    session = getattr(state, "orion_session", None)
    if session is None:
        return False, "no_session"
    status = getattr(session, "status", None)
    if status != "live":
        return False, f"status_{status}"
    expires_at = getattr(session, "expires_at", None)
    if expires_at is None:
        return False, "no_expiry"
    now = now or datetime.now(timezone.utc)
    try:
        if now >= expires_at:
            return False, "expired"
    except TypeError:  # naive vs aware comparison; treat unknown as not live
        return False, "expiry_uncomparable"
    return True, ""


class ExploreTalkStore:
    """Durable tick rows (issue #5034). Best-effort, never raises into a tick.

    Same write shape as scripts/endogenous_outreach_decisions.py: one INSERT,
    shared process-lifetime engine, failure is a log line not an exception.
    Without the migration or POSTGRES_URI this is a silent no-op -- which is
    exactly why the design blocked the audio patch on this table existing.
    """

    def __init__(self, *, engine_getter: Optional[Callable[[], Any]] = None) -> None:
        self._engine_getter = engine_getter
        self.last_error: Optional[str] = None

    def _engine(self) -> Any:
        if self._engine_getter is not None:
            return self._engine_getter()
        from scripts.pg_engine import get_engine

        return get_engine()

    def sweep_unresolved(self, *, window_hours: int = 24) -> int:
        """Close lines that died with a Hub restart (review round 3, Q2).

        The in-memory per-line map is process state: a Hub crash or restart
        mid-reply loses it, and neither ``playback_line_complete`` nor an
        unresolved row was ever written for the line. The durable rows say so
        though -- a ``playback_line_dispatched`` row with no verdict row for
        its correlation_id is exactly the line that vanished. This writes one
        ``playback_line_unresolved`` row (reason=hub_restart) for each such
        correlation_id inside a bounded lookback, so "how many lines did she
        hear to the end" keeps an honest denominator across a crash too, not
        just across a clean socket drop.

        Anchored on the dispatch row, not ``spoke``: a spoke whose audio was
        never queued (no TTS client, empty final text) is not a line that
        died mid-speak and must not be counted as one.

        Idempotent: the NOT EXISTS excludes any correlation_id that already
        has a verdict or unresolved row, so re-running after two restarts in
        a day never double-counts. Fail-open like ``record``: no engine or a
        missing table is a log line, not an exception at Hub startup.

        Also probes the decision CHECK (review round 3, Q3): if the live
        table predates these names and the migration has not been re-applied,
        every new insert would be swallowed by
        ``explore_talk_tick_store_failed`` -- so say it out loud at boot
        instead of letting the denominator go silently blind.
        """
        try:
            import sqlalchemy

            engine = self._engine()
            if engine is None:
                return 0
            with engine.begin() as conn:
                probe = conn.execute(
                    sqlalchemy.text(
                        "select pg_get_constraintdef(oid) from pg_constraint "
                        "where conrelid = 'explore_talk_tick_log'::regclass "
                        "and contype = 'c' "
                        "and pg_get_constraintdef(oid) like '%decision%'"
                    )
                ).fetchall()
                if probe and not any(
                    "playback_line_unresolved" in str(r[0]) for r in probe
                ):
                    logger.warning(
                        "explore_talk_decision_check_stale: the live "
                        "explore_talk_tick_log CHECK does not allow "
                        "playback_line_unresolved -- re-apply "
                        "services/orion-sql-db/"
                        "manual_migration_explore_talk_v1.sql BEFORE "
                        "deploying this code, or every new decision row is "
                        "silently dropped (explore_talk_tick_store_failed)."
                    )
                rows = conn.execute(
                    sqlalchemy.text(
                        "select t.correlation_id, "
                        " max(t.lease_id) as lease_id, "
                        " count(*) filter (where t.decision = "
                        "   'playback_device_accepted') as accepted, "
                        " count(*) filter (where t.decision = "
                        "   'playback_device_failed') as failed, "
                        " max(t.session_id) as session_id "
                        "from explore_talk_tick_log t "
                        "where t.correlation_id is not null "
                        " and t.decided_at >= now() "
                        "     - make_interval(hours => :hours) "
                        " and t.decision = 'playback_line_dispatched' "
                        " and not exists ( "
                        "   select 1 from explore_talk_tick_log v "
                        "   where v.correlation_id = t.correlation_id "
                        "     and v.decision in ('playback_line_complete', "
                        "       'playback_line_partial', "
                        "       'playback_line_unresolved')) "
                        "group by t.correlation_id"
                    ),
                    {"hours": int(window_hours)},
                ).fetchall()
        except Exception as exc:  # noqa: BLE001 -- startup must not die on this
            logger.warning("explore_talk_sweep_failed err=%s", exc)
            return 0
        written = 0
        for row in rows:
            cid = str(row[0] or "").strip()
            if not cid:
                continue
            if self.record(
                "playback_line_unresolved",
                reason="hub_restart",
                lease_id=row[1],
                session_id=row[4],
                correlation_id=cid,
                extra={
                    "chunks_total": None,  # unknown after a crash: no report said
                    "chunks_accepted": int(row[2] or 0),
                    "chunks_failed": int(row[3] or 0),
                    "swept_window_hours": int(window_hours),
                },
            ):
                written += 1
        if written:
            logger.info("explore_talk_sweep_wrote_unresolved count=%d", written)
        return written

    def record(
        self,
        decision: str,
        *,
        reason: Optional[str] = None,
        lease_id: Optional[str] = None,
        session_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """One row per tick decision. Returns the tick_id, or None on failure."""
        if decision not in TICK_DECISIONS:
            logger.warning("explore_talk_tick_bad_decision decision=%r", decision)
            return None
        tick_id = str(uuid4())
        payload = dict(extra or {})
        try:
            import sqlalchemy

            engine = self._engine()
            if engine is None:
                self.last_error = "no_engine"
                return None
            stmt = sqlalchemy.text(
                "insert into explore_talk_tick_log "
                "(tick_id, decision, reason, lease_id, session_id, "
                " correlation_id, result_json) "
                "values (:tick_id, :decision, :reason, :lease_id, "
                " :session_id, :correlation_id, cast(:result_json as jsonb))"
            )
            with engine.begin() as conn:
                conn.execute(
                    stmt,
                    {
                        "tick_id": tick_id,
                        "decision": decision,
                        "reason": reason,
                        "lease_id": lease_id,
                        "session_id": session_id,
                        "correlation_id": correlation_id,
                        "result_json": json.dumps(payload),
                    },
                )
            return tick_id
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            logger.warning(
                "explore_talk_tick_store_failed decision=%s err=%s", decision, exc
            )
            return None


class ExploreTalkClock:
    """The in-process quiet timer for one Hub process.

    Lifetime rules from the spec: a Hub restart clears it (it is in-process);
    a dropped Pi socket clears it; the next quiet starts only after the next
    playback on a connected car socket, and only while the lease is live.
    ``session_ended`` latches it off when the state arrives -- no waiting for
    the next cached state.
    """

    def __init__(
        self,
        *,
        store: ExploreTalkStore,
        quiet_sec_getter: Callable[[], float],
        enabled_getter: Callable[[], bool],
        lease_state_getter: Callable[[], Any],
        browser_session_getter: Callable[[], Optional[str]],
        runner: Optional[Callable[..., Any]] = None,
        turn_running_getter: Optional[Callable[[], bool]] = None,
        report_timeout_getter: Callable[[], float] = lambda: 300.0,
    ) -> None:
        self._store = store
        self._report_timeout = report_timeout_getter
        # Runs while audio is out and the car has not said how it went.
        self._report_timer: Optional[asyncio.TimerHandle] = None
        # Her turn cancelled the quiet and nothing has started it again yet.
        # Kept per socket: another press of hers may still be answered on its own one.
        self._her_turns: set[str] = set()
        # A clock line's own turn runs. It is in no lane, so ``turn_running_getter`` does not see it.
        self._line_running = False
        self._quiet_sec = quiet_sec_getter
        self._enabled = enabled_getter
        self._lease_state = lease_state_getter
        self._browser_session = browser_session_getter
        # Set by websocket_handler at startup: an async callable that runs one
        # clock line as a normal chat turn on the car socket and returns the
        # spoken text ("" for a failed tick). None until Hub wires it -- then
        # every tick records skipped_no_runner rather than speaking.
        self._runner = runner
        # True while ANY socket has a turn in flight -- "the next line does
        # not start while a turn is still running" (spec). Wired from
        # websocket_handler's live-turn registry at startup.
        self._turn_running = turn_running_getter or (lambda: False)
        self._timer: Optional[asyncio.TimerHandle] = None
        self._latched_off = False
        # The car socket a clock line goes to: the newest one. The car can have
        # several under its one live session (_clock_socket).
        self._connection_id: Optional[str] = None

    @property
    def armed_connection(self) -> Optional[str]:
        return self._connection_id

    def wire_runner(
        self,
        runner: Callable[..., Any],
        turn_running_getter: Callable[[], bool],
    ) -> None:
        """Hub startup installs the clock-line runner and the live-turn gate
        here (websocket_handler's), instead of reaching into privates."""
        self._runner = runner
        self._turn_running = turn_running_getter

    def attach_car_socket(self, connection_id: str) -> None:
        """A verified car socket connected. Does NOT start the quiet -- quiet
        starts only after playback, per the spec.

        Stores ``clock_armed`` first: the one row written before any tick, so a
        blank table is never ambiguous with "the switch was off". Only a
        verified claim reaches here -- a disabled lane or a wrong host writes
        ``car_claim_refused`` instead and never arms -- so the pair distinguishes
        "armed and enabled" from "the switch was off"."""
        # A second socket of the same car (a press of Talk, or one that connects again) takes over what already runs: a
        # quiet, or the wait for a report. If Hub then refuses its clip, nothing is lost.
        self._connection_id = connection_id
        self._latched_off = False
        self._store.record("clock_armed", extra={"connection_id": connection_id})

    def detach_car_socket(self) -> None:
        """Socket dropped or session ended: clear the timer (a wifi blip must
        not keep the old quiet running)."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._stop_waiting_for_report()
        self._her_turns.clear()
        self._connection_id = None

    def release_car_socket(self, connection_id: str, *, heir: Optional[str]) -> None:
        """This socket is gone. The car can hold several: one stays open all session for the clock, and each press of
        Talk opens one until its answer has played. The clock goes on, with its running quiet, on a socket that is still
        open. A socket that did not have the clock takes nothing with it."""
        self._her_turns.discard(connection_id)
        if connection_id != self._connection_id:
            return
        if heir is None:
            self.detach_car_socket()
        else:
            self._connection_id = heir

    def _stop_waiting_for_report(self) -> None:
        if self._report_timer is not None:
            self._report_timer.cancel()
            self._report_timer = None

    def expect_playback_report(self, connection_id: str, correlation_id: str) -> None:
        """Audio for this line went to the car. Wait for its report, but not for ever: each report starts the wait
        again until the line is settled, and when none comes the quiet starts without it."""
        if connection_id != self._connection_id or self._latched_off or not self._enabled():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._stop_waiting_for_report()
        self._report_timer = loop.call_later(float(self._report_timeout()), self._report_overdue, correlation_id)

    def playback_settled(self, *, accepted: bool) -> bool:
        """Every part of the line was reported. The quiet runs from the last accepted part. When the car accepted no
        part of it nothing has started the quiet, so the wait goes on and starts it. Returns whether it is settled."""
        if not accepted and self._timer is None:
            return False
        self._stop_waiting_for_report()
        return True

    def _report_overdue(self, correlation_id: str) -> None:
        self._report_timer = None
        close_unreported_line(correlation_id)
        logger.warning("explore_talk_playback_report_overdue corr=%s", correlation_id)
        # In the middle of a turn of hers the line is only closed. Her turn's own end starts the quiet.
        if self._timer is None and not self._her_turns and self._connection_id is not None:
            self.note_playback_done(self._connection_id)

    def note_turns_over(self, connection_id: str, *, spoken_on: Optional[str] = None) -> None:
        """No turn of hers runs or waits on the car socket. If the last ones ended with nothing to play (an error, a
        clip with no words in it), nothing will ever report, so the quiet starts here."""
        spoken_on = spoken_on or connection_id
        if connection_id != self._connection_id or spoken_on not in self._her_turns:
            return
        self._her_turns.discard(spoken_on)
        if not self._her_turns and self._timer is None and self._report_timer is None:
            self.note_playback_done(connection_id)

    def note_session_ended(self) -> None:
        """A session_ended state change arrived: latch off NOW, and store it."""
        self._latched_off = True
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._stop_waiting_for_report()
        self._store.record("session_ended_latch")

    def note_playback_done(self, connection_id: str) -> None:
        """Hub finished sending this turn's reply audio to the car socket --
        that is "the speaker has finished the reply" from Hub's side. Starts
        the next quiet, only while enabled and not latched."""
        if connection_id != self._connection_id:
            return
        if self._latched_off or not self._enabled():
            return
        if self._line_running:
            return  # every way that line ends starts the next quiet, or the wait for its report
        quiet = float(self._quiet_sec())
        if quiet <= 0:
            # Zero means Orion only answers her. No clock line ever.
            return
        self._schedule(quiet)

    def note_user_turn(self, connection_id: str, *, opens_turn: bool = True, spoken_on: Optional[str] = None) -> None:
        """Juniper held talk during the quiet: her turn wins. The clock waits;
        the next quiet restarts when her reply finishes playing."""
        if connection_id != self._connection_id or not opens_turn:
            return
        self._her_turns.add(spoken_on or connection_id)
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
            self._store.record("quiet_cleared_user_turn", reason="user_hold_to_talk")

    def _schedule(self, delay_sec: float) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._timer is not None:
            self._timer.cancel()
        self._timer = loop.call_later(delay_sec, lambda: asyncio.ensure_future(self._tick()))

    def _rearm_after_skip(self) -> bool:
        """Re-arm the same gap after a TRANSIENT skip.

        Review round 3: every skip path used to return with no ``_schedule``,
        so one skipped tick ended the clock for the rest of the session -- and
        the comment's promise ("the next quiet restarts when that turn's reply
        finishes playback") could not be kept, because only a ``playback_done``
        report on the CAR socket re-arms. ``car_turn_running()`` is "any live
        turn on any socket", so a browser-tab turn in flight at tick time -- or
        a tab that is briefly closed or asleep -- killed the clock while the
        switch was on and the lease was live.

        A skip is a wait, not an end: the same gap is re-armed, so the clock
        survives a tab blip and retries. Bounded by construction -- one tick and
        one row per gap, never a tight loop. The lease path does NOT use this:
        a lease that ended during the quiet stops the clock for good, per the
        spec, and only new playback on a live session re-arms.

        Every way the clock can stop now leaves a named row (``skipped_lease``,
        ``socket_dropped``, ``session_ended_latch``), so "the clock died
        mid-session" is distinguishable from "she stopped talking at the car"
        after the fact: the first writes rows, the second leaves silence.
        """
        if self._latched_off or not self._enabled() or self._connection_id is None:
            return False
        quiet = float(self._quiet_sec())
        if quiet <= 0:
            return False
        self._schedule(quiet)
        return True

    async def _tick(self) -> None:
        self._timer = None
        if self._latched_off or not self._enabled() or self._connection_id is None:
            return
        state = self._lease_state()
        ok, reason = lease_speakable(state)
        lease_id = getattr(getattr(state, "orion_session", None), "lease_id", None)
        if not ok:
            # If the lease ended during the quiet, Orion does not speak. The
            # clock stops here; only new playback on a live session re-arms.
            self._store.record("skipped_lease", reason=reason, lease_id=lease_id)
            return
        if self._runner is None:
            self._store.record("skipped_no_runner", lease_id=lease_id)
            self._rearm_after_skip()
            return
        if self._turn_running() or self._line_running or car_is_speaking():
            # A slow turn can take five minutes; the clock waits. The gate is
            # "any live turn on any socket", so a browser-tab turn in flight at
            # tick time skips this one -- and the same gap is re-armed here,
            # because a browser turn never produces a car playback_done report
            # to re-arm it (review round 3). An answer of hers that is still
            # playing from another car socket counts too.
            self._store.record("skipped_turn_running", lease_id=lease_id)
            self._rearm_after_skip()
            return
        browser_session = self._browser_session()
        if not browser_session:
            # No browser thread means no turn and no speech -- and never a
            # session_id="unknown" row. A pin whose tab closed says which one,
            # so the table can tell "never had a thread" from "the thread died".
            # Re-armed: a tab that is briefly closed or asleep must not end the
            # clock for the rest of the session.
            self._store.record(
                "skipped_no_browser_thread",
                reason=(
                    "pinned_tab_closed"
                    if take_pin_went_stale(self._connection_id or "")
                    else "no_live_browser_socket"
                ),
                lease_id=lease_id,
            )
            self._rearm_after_skip()
            return
        correlation_id = str(uuid4())
        self._line_running = True
        try:
            text = await self._runner(
                connection_id=self._connection_id,
                session_id=browser_session,
                correlation_id=correlation_id,
                lease_id=lease_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("explore_talk_tick_runner_failed err=%s", exc)
            self._store.record(
                "empty_line", reason="runner_error", lease_id=lease_id,
                session_id=browser_session, correlation_id=correlation_id,
                extra={"error": str(exc)},
            )
            # A failed tick is transient too: one retry per gap, never a tight
            # loop, and the failure is stored either way.
            self._rearm_after_skip()
            return
        finally:
            self._line_running = False
        if not str(text or "").strip():
            # An empty line is a failed tick (spec).
            self._store.record(
                "empty_line", lease_id=lease_id, session_id=browser_session,
                correlation_id=correlation_id,
            )
            self._rearm_after_skip()
            return
        spoken = str(text).strip()
        from scripts import car_door

        kept = spoken[:SPOKE_TEXT_MAX] if car_door.keeps_words(lease_id) else None
        self._store.record(
            "spoke", lease_id=lease_id, session_id=browser_session,
            correlation_id=correlation_id,
            extra={
                "chars": len(spoken),
                "text": kept,
                "text_truncated": kept is None or len(spoken) > SPOKE_TEXT_MAX,
                # sha256 of the FULL text handed to TTS, whatever the row keeps.
                # This is what was fed to the speaker, not what came out of it:
                # chunk_text_for_speech re-joins sentences with single spaces
                # after stripping each, so the chunk concatenation is not
                # byte-identical to this string. The hash pins the input.
                "tts_text_sha256": hashlib.sha256(
                    spoken.encode("utf-8")
                ).hexdigest(),
            },
        )
        if self._timer is None and self._report_timer is None and not self._her_turns:
            self._rearm_after_skip()  # nothing went to the speaker, so no report will start the quiet


# Process singletons. Hub startup wires the runner and getters; tests build
# their own instances.
store = ExploreTalkStore()
clock = ExploreTalkClock(
    store=store,
    quiet_sec_getter=lambda: 0.0,   # rewired at startup from settings
    enabled_getter=lambda: False,
    lease_state_getter=lambda: None,
    browser_session_getter=lambda: None,
)

# Live browser threads Hub has seen (issue: the Pi gets the session id of her
# OPEN browser socket; she never copies it out of localStorage). Keyed by
# connection_id so a closed tab stops counting. Car sockets never enter here.
_browser_sessions: Dict[str, str] = {}


def note_browser_session(connection_id: str, session_id: Optional[str]) -> None:
    sid = str(session_id or "").strip()
    if not sid:
        return
    # A repeat note moves this tab to the end, so "most recent" is the tab
    # that last spoke, not the tab that connected last and then sat idle.
    _browser_sessions.pop(connection_id, None)
    _browser_sessions[connection_id] = sid


def drop_browser_session(connection_id: str) -> None:
    _browser_sessions.pop(connection_id, None)


def live_browser_session() -> Optional[str]:
    """The thread a new car claim may pin: the browser tab noted most recently.
    None means no browser thread. Never "unknown". A second person's newer
    tab can still win this lookup. The socket carries no person id, so the
    car pins the first thread it resolves and does not follow a later tab."""
    if not _browser_sessions:
        return None
    return next(reversed(_browser_sessions.values()))


def wire_clock_at_startup() -> None:
    """Called from Hub startup after settings/bus exist. Fail-open."""
    from scripts.settings import settings as hub_settings

    clock._quiet_sec = lambda: float(hub_settings.HUB_EXPLORE_TALK_QUIET_SEC)
    clock._enabled = lambda: bool(hub_settings.HUB_EXPLORE_TALK_ENABLED)
    clock._report_timeout = lambda: float(hub_settings.HUB_EXPLORE_TALK_PLAYBACK_REPORT_TIMEOUT_SEC)
    try:
        from scripts.physical_body_presence import physical_body_presence

        clock._lease_state = lambda: physical_body_presence.state
    except Exception as exc:  # noqa: BLE001
        logger.warning("explore_talk_lease_getter_failed err=%s", exc)
    clock._browser_session = clock_browser_session


# Car sockets that passed the host check, by connection_id. websocket_handler
# consults this to skip the notification/outreach/room registrations and to
# route playback-done into the quiet timer.
_car_sockets: Dict[str, Dict[str, Any]] = {}


def register_car_socket(connection_id: str, *, lease_id: Optional[str]) -> None:
    _refused_car_claims.discard(connection_id)
    _car_sockets[connection_id] = {"lease_id": lease_id, "session_id": None}
    clock.attach_car_socket(connection_id)


def browser_thread_live(session_id: Optional[str]) -> bool:
    """Is any live browser socket currently in this thread?

    ``_browser_sessions`` is keyed by connection_id and a closed tab drops its
    entry, so membership here means "a socket is open on that thread right
    now" -- not "Hub once saw that thread"."""
    sid = str(session_id or "").strip()
    if not sid:
        return False
    return sid in set(_browser_sessions.values())


def resolve_car_browser_session(connection_id: str) -> Optional[str]:
    """Pin the car to the first live browser thread it finds, then keep it.

    A tab that connects later does not steal the thread. None until a browser
    thread exists, and never "unknown".

    The pin is re-validated on every use (issue #5034 review): if the pinned
    tab closed, the pin is dropped and re-resolved to a live thread. Without
    that check the clock kept spending full turns into a dead thread -- writing
    chat rows and an episode credited to Orion, plus a ``spoke`` row that read
    like success nobody could hear.
    """
    entry = _car_sockets.get(connection_id)
    if entry is None:
        return None
    pinned = str(entry.get("session_id") or "").strip()
    if pinned:
        if browser_thread_live(pinned):
            return pinned
        # The pinned tab closed. Say so once per stale pin, then re-resolve.
        entry["session_id"] = None
        entry["pin_went_stale"] = True
    current = live_browser_session()
    if current:
        entry["session_id"] = current
    return current


def speaks_into(connection_id: str, session_id: str) -> None:
    """With the fence on (scripts/car_door.py) the car has a session of its own. The playback rows name it."""
    if connection_id in _car_sockets:
        _car_sockets[connection_id]["session_id"] = session_id


def take_pin_went_stale(connection_id: str) -> bool:
    """Consume the 'this car's pinned thread closed' flag, so the tick that
    notices it can store the reason instead of a bare no-thread skip."""
    entry = _car_sockets.get(connection_id)
    if entry is None or not entry.get("pin_went_stale"):
        return False
    entry["pin_went_stale"] = False
    return True


def clock_browser_session() -> Optional[str]:
    """The quiet clock speaks into the armed car socket's pinned thread, or, with the fence on, into the drive's own session."""
    cid = clock.armed_connection
    if not cid:
        return None
    from scripts import car_door

    if car_door.on():
        return car_door.session_now()
    return resolve_car_browser_session(cid)


def _clock_socket(connection_id: str) -> str:
    """There is one car and one quiet, however many sockets it has. What happens on any of them counts for the clock; its
    own socket is only the one that a clock line goes to."""
    return (clock.armed_connection or connection_id) if connection_id in _car_sockets else connection_id


def drop_car_socket(connection_id: str) -> None:
    entry = _car_sockets.pop(connection_id, None)
    if entry is not None:
        # The oldest one left: the socket that stays open for the clock, when there is one.
        clock.release_car_socket(connection_id, heir=next(iter(_car_sockets), None))
        # A socket that dies mid-reply leaves chunks unaccounted for; their
        # line verdict must not be written against the next session. Another
        # car socket's reply may still be playing: its lines stay.
        clear_playback_line_state(connection_id=connection_id)
        store.record("socket_dropped", reason="car_socket_closed",
                     lease_id=entry.get("lease_id"))


def is_car_socket(connection_id: str) -> bool:
    return connection_id in _car_sockets


def note_playback_done(connection_id: str) -> None:
    if connection_id in _car_sockets:
        clock.note_playback_done(_clock_socket(connection_id))


def note_car_turn_dispatch(
    connection_id: str, will_tts: bool, *, correlation_id: Optional[str] = None
) -> None:
    """A car turn finished; ``will_tts`` is what dispatch_tts_reply decided.

    The same dead-clock hole as review round 3's finding 1, on her lane instead
    of the clock's: ``note_user_turn`` cancelled the quiet when she held talk,
    and the only thing that re-arms it is a ``playback_done`` report from the
    Pi -- which never arrives when nothing was queued to speak (no TTS client,
    ``disable_tts``, empty final text). Without this, one silent reply ends the
    clock for the rest of the session.

    Re-arms the gap and stores nothing: there was no playback to record. If
    audio WAS dispatched and no report ever arrives (synthesis died, the car
    hangs), expect_playback_report's timeout starts the gap instead.

    Review round 3 (Q1): when audio WAS dispatched to a car socket, the line
    is registered in the per-line map at that moment, not when the first
    report comes back -- so a car that dies before reporting even one chunk
    still gets its unresolved row at socket drop.

    One call site per lane, immediately after dispatch_tts_reply, because
    tests/test_orion_unified_turn_tts.py pins the shape of that region by
    source position."""
    if connection_id not in _car_sockets:
        return
    if will_tts:
        entry = _car_sockets.get(connection_id) or {}
        register_line_at_send(correlation_id or "", lease_id=entry.get("lease_id"), connection_id=connection_id)
        expect_playback_report(connection_id, correlation_id or "")
        return
    clock.note_playback_done(_clock_socket(connection_id))


def expect_playback_report(connection_id: str, correlation_id: str) -> None:
    if connection_id in _car_sockets:
        clock.expect_playback_report(_clock_socket(connection_id), correlation_id)


def note_user_turn(connection_id: str, *, opens_turn: bool = True) -> None:
    if connection_id in _car_sockets:
        clock.note_user_turn(_clock_socket(connection_id), opens_turn=opens_turn, spoken_on=connection_id)


def note_turns_over(connection_id: str) -> None:
    if connection_id in _car_sockets:
        clock.note_turns_over(_clock_socket(connection_id), spoken_on=connection_id)


def browser_connections(session_id: Optional[str]) -> list[str]:
    """The open pages in this thread."""
    sid = str(session_id or "").strip()
    return [cid for cid, open_sid in _browser_sessions.items() if sid and open_sid == sid]


def car_is_speaking() -> bool:
    """A reply went to the car and the car is still reporting on it. A continuer now would wait behind it. One lost
    report must not silence every later continuer, so a line with no news for a while does not count."""
    now = time.monotonic()
    return any(not line["decided"] and now - line["news_at"] < _SPEAKING_NEWS_SEC for line in _playback_lines.values())


def close_unreported_line(correlation_id: str) -> None:
    """No report came in time. The entry stays, marked decided, so a late report cannot give the line a second
    verdict."""
    line = _playback_lines.get(correlation_id)
    if line is not None and not line["decided"]:
        _record_unresolved(correlation_id, line, reason="report_timeout")
        line["decided"] = 1


# A socket that claimed audio_origin=car and was refused. It must not later
# send session_hello and join notifications, outreach, or the room relay:
# that would play mail on the speaker. Cleared when the socket drops.
_refused_car_claims: set[str] = set()


def refuse_car_claim(connection_id: str, *, reason: str, peer: Optional[str]) -> None:
    _refused_car_claims.add(connection_id)
    store.record(
        "car_claim_refused",
        reason=reason,
        extra={"peer": str(peer or ""), "connection_id": connection_id},
    )


def car_claim_barred(connection_id: str) -> bool:
    return connection_id in _refused_car_claims


def drop_car_claim(connection_id: str) -> None:
    _refused_car_claims.discard(connection_id)


def note_device_playback(
    connection_id: str,
    *,
    ok: bool,
    correlation_id: Optional[str] = None,
    chunk_index: Optional[int] = None,
    chunk_total: Optional[int] = None,
    device: Optional[str] = None,
    start_quiet: bool = True,
    failed_because: str = "aplay_failed",
) -> None:
    """The Pi reported aplay's result. Quiet starts only when the device
    accepted the bytes. Hub finishing the send is not the speaker finishing.
    Accepted is still not proof she heard it.

    Review round 3: one spoken reply is several audio chunks
    (``chunk_text_for_speech`` -- small first chunk, doubling ramp), and the Pi
    reports each one, so a six-chunk reply used to leave six rows for one
    correlation_id. A reply whose last chunk failed left both accepted and
    failed rows for the same line, which read as "she heard it" when she heard
    part of it. The per-chunk rows stay (they are the evidence); when every
    chunk of a line is accounted for, one verdict row is written per
    correlation_id: ``playback_line_complete`` (every chunk accepted -- she
    heard the whole line) or ``playback_line_partial`` (at least one failed).
    "How many clock lines did she actually hear to the end" is then
    ``select count(*) from explore_talk_tick_log where decision =
    'playback_line_complete'``, joined to ``spoke`` by correlation_id.

    A client that does not echo chunk position gets per-chunk rows only -- no
    verdict, because completeness cannot be known. Re-arm stays per accepted
    chunk: each one restarts the same gap, so the quiet effectively counts from
    the LAST chunk played, and a lost report still leaves an earlier arm
    standing rather than killing the clock (same hole as finding 1).

    Review round 2: a line that never completes -- the socket drops mid-reply,
    Hub restarts, or the bounded map evicts it -- gets a
    ``playback_line_unresolved`` row naming how far it got, so the denominator
    of "lines she heard to the end" stays honest after every blip instead of
    quietly reading low. The verdict and unresolved rows carry the device
    string when the Pi reported one.
    """
    entry = _car_sockets.get(connection_id)
    if entry is None:
        return
    lease_id = entry.get("lease_id")
    extra = _chunk_extra(chunk_index, chunk_total)
    # The Pi stamps the ALSA device that accepted the bytes (card numbers move
    # on replug), so a playback_line_complete row can be read against the card
    # actually used — "she heard the whole line" only means something if we
    # know which speaker heard it.
    if device:
        extra["device"] = str(device)[:120]
    if ok:
        store.record(
            "playback_device_accepted",
            lease_id=lease_id,
            correlation_id=correlation_id,
            extra=extra,
        )
        if start_quiet:
            clock.note_playback_done(_clock_socket(connection_id))
    else:
        store.record(
            "playback_device_failed",
            reason=failed_because,
            lease_id=lease_id,
            correlation_id=correlation_id,
            extra=extra,
        )
    _note_line_chunk(
        correlation_id, ok=ok, chunk_index=chunk_index, chunk_total=chunk_total,
        lease_id=lease_id, device=device, connection_id=connection_id,
    )
    line = _playback_lines.get(str(correlation_id or "").strip())
    if line is None or (line["decided"] and clock.playback_settled(accepted=ok)):
        return
    if start_quiet:
        # More parts to come: the next report may be the one that is lost.
        clock.expect_playback_report(_clock_socket(connection_id), str(correlation_id))


def register_line_at_send(correlation_id: str, *, lease_id: Optional[str], connection_id: Optional[str] = None) -> None:
    """Hub registers the line when it dispatches TTS to a car socket
    (review round 3, Q1).

    Round 2's unresolved accounting opened the per-line map only when the
    FIRST chunk report came back from the Pi. If the car process died before
    reporting even one chunk -- Hub sent the whole reply, zero reports -- the
    socket drop scanned a map with no entry for that correlation_id and wrote
    nothing: the line was invisible again exactly when the car died
    mid-speak, the worst case. So the entry now exists from dispatch time;
    reports fill it in as before, and any drop / eviction / restart resolves
    it (chunks_accepted=0) instead of vanishing.

    The chunk count is decided later, inside run_tts_remote, so a
    send-time entry carries total=None until the first report names it --
    which also means a zero-report line can never write a false "complete":
    with no reports there is no total and no verdict, only the unresolved
    row at drop.
    """
    cid = str(correlation_id or "").strip()
    if not cid:
        return
    if len(_playback_lines) >= _PLAYBACK_LINES_MAX and cid not in _playback_lines:
        _drop_unresolved(next(iter(_playback_lines)), reason="evicted")
    if cid in _playback_lines:
        return  # a re-dispatch for one correlation_id would double-register
    _playback_lines[cid] = {
        "total": None, "ok": 0, "bad": 0, "decided": 0,
        "lease_id": lease_id, "session_id": _car_thread(connection_id), "device": None, "news_at": time.monotonic(),
        "connection_id": connection_id,
    }
    # The durable half of the send-time registration: a Hub crash loses the
    # in-memory map, and the sweep needs to tell "this line was dispatched
    # and died with the process" from "this spoke row never reached audio at
    # all". Only a dispatched correlation_id is swept as an unresolved LINE.
    store.record(
        "playback_line_dispatched", lease_id=lease_id, session_id=_playback_lines[cid]["session_id"], correlation_id=cid,
    )


def note_capture_device(
    connection_id: str, *, device: Optional[str], lease_id: Optional[str] = None
) -> None:
    """The Pi reported which card captured a held clip (review round 3, Q4).

    The play device rides on the playback rows; until now the capture device
    only went to the stderr of whoever ran ``app.cli talk`` -- Juniper's
    terminal in the hand-run lane, and nothing at all in the clock-only lane
    (which never opens the mic). A clip recorded from a moved card number was
    untraceable after the fact. The Pi stamps the resolved device string on
    the clip upload's ``client_audio_meta.capture_device``; Hub writes one
    durable ``capture_device_reported`` row per car clip so "which mic heard
    it" is answerable months later, joined to the turn by lease_id/session.
    """
    dev = str(device or "").strip()
    if not dev:
        return
    entry = _car_sockets.get(connection_id)
    if entry is None:
        return  # only a verified car socket's clips are stamped here
    store.record(
        "capture_device_reported",
        lease_id=lease_id or entry.get("lease_id"),
        session_id=entry.get("session_id"),
        extra={"device": dev[:120]},
    )


def _car_thread(connection_id: Optional[str]) -> Optional[str]:
    """The chat thread this car socket speaks into. Read when the line is sent: she may be in another one by the time its
    verdict is written."""
    return (_car_sockets.get(connection_id or "") or {}).get("session_id")


def _chunk_extra(chunk_index: Optional[int], chunk_total: Optional[int]) -> Dict[str, Any]:
    extra: Dict[str, Any] = {}
    if isinstance(chunk_index, int):
        extra["chunk_index"] = chunk_index
    if isinstance(chunk_total, int):
        extra["chunk_total"] = chunk_total
    return extra


# Per-line playback accounting: correlation_id -> {"total": int, "ok": int,
# "bad": int, "decided": int, "lease_id": str|None, "device": str|None}.
# Written once per line when every chunk is accounted for, then dropped.
# Bounded by _PLAYBACK_LINES_MAX so a client that never completes a line
# cannot grow it; the oldest entries go first -- and an eviction writes a
# playback_line_unresolved row (review round 2: an unresolved line must not
# vanish from "how many clock lines did she hear to the end").
_playback_lines: Dict[str, Dict[str, Any]] = {}
_PLAYBACK_LINES_MAX = 64
# Longer than the car needs to play one part of a reply.
_SPEAKING_NEWS_SEC = 60.0


def _note_line_chunk(
    correlation_id: Optional[str],
    *,
    ok: bool,
    chunk_index: Optional[int],
    chunk_total: Optional[int],
    lease_id: Optional[str],
    device: Optional[str] = None,
    connection_id: Optional[str] = None,
) -> None:
    """Accumulate chunk reports and write the line verdict when complete.

    Review round 3 (Q1): an entry may already exist from send time with
    total=None (register_line_at_send). The first report that echoes a
    position names the real total; a line registered at send but never
    reported on keeps total=None, so it can only ever end unresolved -- a
    zero-report line never writes a false "complete"."""
    cid = str(correlation_id or "").strip()
    if not cid:
        return
    has_total = isinstance(chunk_total, int) and chunk_total >= 1
    line = _playback_lines.get(cid)
    if line is None:
        if not has_total:
            return  # no position echoed and never registered at send: rows stay per-chunk
        if len(_playback_lines) >= _PLAYBACK_LINES_MAX:
            _drop_unresolved(next(iter(_playback_lines)), reason="evicted")
        line = _playback_lines.setdefault(
            cid,
            {"total": int(chunk_total), "ok": 0, "bad": 0, "decided": 0,
             "lease_id": lease_id, "session_id": _car_thread(connection_id), "device": None, "news_at": time.monotonic(),
             "connection_id": connection_id},
        )
    elif has_total and line["total"] is None:
        line["total"] = int(chunk_total)
    if line["decided"]:
        return  # a duplicate report after the verdict must not double-count the line
    line["news_at"] = time.monotonic()
    line["ok"] += 1 if ok else 0
    line["bad"] += 0 if ok else 1
    if device and not line["device"]:
        line["device"] = str(device)[:120]
    if line["total"] is None:
        return  # registered at send, no position echoed yet: completeness unknown
    accounted = line["ok"] + line["bad"]
    if accounted < line["total"]:
        return
    decision = "playback_line_complete" if line["bad"] == 0 else "playback_line_partial"
    extra = {
        "chunks_total": line["total"],
        "chunks_accepted": line["ok"],
        "chunks_failed": line["bad"],
    }
    # The verdict row names the speaker too (review round 2): the count query
    # this row exists for ("did she hear the whole line") is read months later,
    # and a verdict that never says which device accepted the bytes forces a
    # join to per-chunk rows to answer it. First device seen wins; a line that
    # played on two devices would be its own bug, and the per-chunk rows show it.
    if line["device"]:
        extra["device"] = line["device"]
    store.record(
        decision,
        reason=None if line["bad"] == 0 else f"{line['bad']}_of_{line['total']}_chunks_failed",
        lease_id=line["lease_id"] or lease_id,
        session_id=line.get("session_id"),
        correlation_id=cid,
        extra=extra,
    )
    line["decided"] = 1


def _drop_unresolved(cid: str, *, reason: str) -> None:
    """Write the unresolved verdict for a line that will never complete.

    Review round 2: a socket drop or Hub restart mid-reply left the per-line
    map cleared with no row at all, so the denominator of "lines she heard to
    the end" read low after every blip. The chunks that WERE reported stay as
    evidence rows; this row says the line ended unresolved and how far it got.
    """
    line = _playback_lines.pop(cid, None)
    if line is None or line["decided"]:
        return
    _record_unresolved(cid, line, reason=reason)


def _record_unresolved(cid: str, line: Dict[str, Any], *, reason: str) -> None:
    store.record(
        "playback_line_unresolved",
        reason=reason,
        lease_id=line.get("lease_id"),
        session_id=line.get("session_id"),
        correlation_id=cid,
        extra={
            "chunks_total": line["total"],
            "chunks_accepted": line["ok"],
            "chunks_failed": line["bad"],
            **({"device": line["device"]} if line.get("device") else {}),
        },
    )


def clear_playback_line_state(*, record_unresolved: bool = True, connection_id: Optional[str] = None) -> None:
    """Drop per-line accounting (socket drop / session end / tests): all of it, or that of one car socket.

    Review round 2: a line that was mid-reply when the socket died used to
    vanish -- neither complete nor partial -- so the count of lines she heard
    to the end read low after every blip. With ``record_unresolved`` (the
    default, what drop_car_socket uses), each undecided line gets a
    ``playback_line_unresolved`` row first, naming how far it got. Tests pass
    False when they only want the map cleared against a throwaway store."""
    gone = [cid for cid, line in _playback_lines.items()
            if connection_id is None or line.get("connection_id") in (connection_id, None)]
    for cid in gone:
        if record_unresolved:
            _drop_unresolved(cid, reason="socket_dropped")
        _playback_lines.pop(cid, None)
