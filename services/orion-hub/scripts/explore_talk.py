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
   Speech refreshes neither ``last_activity_mono`` nor ``last_rc_mono`` -- this
   module never touches the Pi's lease; talking does not keep the session
   alive, and no spoken turn reaches a motor (it is a normal chat turn).

The clock line is one short question: no frame path in this patch selects a
body frame, so it must not pretend Orion noticed something. It never calls
Retina POST /look and never writes motion_observed (issues #4768/#4744 stay
open). An empty line is a failed tick, recorded as one.

Fail-open everywhere except the gates: a store failure never eats a turn; a
gate failure never speaks.
"""
from __future__ import annotations

import asyncio
import json
import logging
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
     "car_claim_refused", "clock_armed"}
)

# The spoke row keeps the line itself, capped, so a later read can see what
# was said. A phrase list that rejects "I noticed" is not a check.
SPOKE_TEXT_MAX = 400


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
    ) -> None:
        self._store = store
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
        # The car connection this clock belongs to. One car socket at a time;
        # a second car socket replaces the first's clock (the spec allows one
        # live session).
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
        self.detach_car_socket()
        self._connection_id = connection_id
        self._latched_off = False
        self._store.record("clock_armed", extra={"connection_id": connection_id})

    def detach_car_socket(self) -> None:
        """Socket dropped or session ended: clear the timer (a wifi blip must
        not keep the old quiet running)."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._connection_id = None

    def note_session_ended(self) -> None:
        """A session_ended state change arrived: latch off NOW, and store it."""
        self._latched_off = True
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._store.record("session_ended_latch")

    def note_playback_done(self, connection_id: str) -> None:
        """Hub finished sending this turn's reply audio to the car socket --
        that is "the speaker has finished the reply" from Hub's side. Starts
        the next quiet, only while enabled and not latched."""
        if connection_id != self._connection_id:
            return
        if self._latched_off or not self._enabled():
            return
        quiet = float(self._quiet_sec())
        if quiet <= 0:
            # Zero means Orion only answers her. No clock line ever.
            return
        self._schedule(quiet)

    def note_user_turn(self, connection_id: str) -> None:
        """Juniper held talk during the quiet: her turn wins. The clock waits;
        the next quiet restarts when her reply finishes playing."""
        if connection_id != self._connection_id:
            return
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
            return
        if self._turn_running():
            # A slow turn can take five minutes; the clock waits. The next
            # quiet restarts when that turn's reply finishes playback.
            self._store.record("skipped_turn_running", lease_id=lease_id)
            return
        browser_session = self._browser_session()
        if not browser_session:
            # No browser thread means no turn and no speech -- and never a
            # session_id="unknown" row. A pin whose tab closed says which one,
            # so the table can tell "never had a thread" from "the thread died".
            self._store.record(
                "skipped_no_browser_thread",
                reason=(
                    "pinned_tab_closed"
                    if take_pin_went_stale(self._connection_id or "")
                    else "no_live_browser_socket"
                ),
                lease_id=lease_id,
            )
            return
        correlation_id = str(uuid4())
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
            return
        if not str(text or "").strip():
            # An empty line is a failed tick (spec).
            self._store.record(
                "empty_line", lease_id=lease_id, session_id=browser_session,
                correlation_id=correlation_id,
            )
            return
        spoken = str(text).strip()
        self._store.record(
            "spoke", lease_id=lease_id, session_id=browser_session,
            correlation_id=correlation_id,
            extra={"chars": len(spoken), "text": spoken[:SPOKE_TEXT_MAX]},
        )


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


def take_pin_went_stale(connection_id: str) -> bool:
    """Consume the 'this car's pinned thread closed' flag, so the tick that
    notices it can store the reason instead of a bare no-thread skip."""
    entry = _car_sockets.get(connection_id)
    if entry is None or not entry.get("pin_went_stale"):
        return False
    entry["pin_went_stale"] = False
    return True


def clock_browser_session() -> Optional[str]:
    """The quiet clock speaks into the armed car socket's pinned thread."""
    cid = clock.armed_connection
    if not cid:
        return None
    return resolve_car_browser_session(cid)


def drop_car_socket(connection_id: str) -> None:
    entry = _car_sockets.pop(connection_id, None)
    if entry is not None:
        clock.detach_car_socket()
        store.record("socket_dropped", reason="car_socket_closed",
                     lease_id=entry.get("lease_id"))


def is_car_socket(connection_id: str) -> bool:
    return connection_id in _car_sockets


def note_playback_done(connection_id: str) -> None:
    if connection_id in _car_sockets:
        clock.note_playback_done(connection_id)


def note_user_turn(connection_id: str) -> None:
    if connection_id in _car_sockets:
        clock.note_user_turn(connection_id)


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
    connection_id: str, *, ok: bool, correlation_id: Optional[str] = None
) -> None:
    """The Pi reported aplay's result. Quiet starts only when the device
    accepted the bytes. Hub finishing the send is not the speaker finishing.
    Accepted is still not proof she heard it."""
    entry = _car_sockets.get(connection_id)
    if entry is None:
        return
    lease_id = entry.get("lease_id")
    if ok:
        store.record(
            "playback_device_accepted",
            lease_id=lease_id,
            correlation_id=correlation_id,
        )
        clock.note_playback_done(connection_id)
        return
    store.record(
        "playback_device_failed",
        reason="aplay_failed",
        lease_id=lease_id,
        correlation_id=correlation_id,
    )
