"""Explore-talk bridge runtime tests (spec 2026-12-11; issues #5034/#5035).

The design's own words for what this patch must prove, none of which the
document test in PR #5022 enforces:

- a car socket is absent from the outreach, room, and notification registries;
- a tick with no lease, an ended lease, or a stale state makes no speak call;
- the quiet setting rejects a 180 second gap at startup;
- every spoken car turn row carries its origin (clock / voice / typed);
- every tick decision is stored, not just logged.

No live DB, no model, no ALSA: the store is exercised against a fake engine,
the clock against injected getters, and the registries against a fake that
records register calls. The websocket_handler source is checked statically
for the registration shape (same convention as test_websocket_handler_routing).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts import explore_talk as et
from scripts.explore_talk import (
    ExploreTalkClock,
    ExploreTalkStore,
    car_host_allowed,
    lease_speakable,
)

HUB_ROOT = Path(__file__).resolve().parents[1]
WS_PATH = HUB_ROOT / "scripts" / "websocket_handler.py"
MIGRATION_PATH = HUB_ROOT.parent / "orion-sql-db" / "manual_migration_explore_talk_v1.sql"


# --------------------------------------------------------------------------
# issue #5035: the host check
# --------------------------------------------------------------------------


def test_empty_allowlist_refuses_every_car_claim():
    assert car_host_allowed("10.0.0.7", "") is False
    assert car_host_allowed("", "10.0.0.7") is False
    assert car_host_allowed(None, "10.0.0.7") is False


def test_allowlist_matches_only_the_exact_peer_ip():
    allowed = "10.0.0.7, 100.92.216.42"
    assert car_host_allowed("10.0.0.7", allowed) is True
    assert car_host_allowed("100.92.216.42", allowed) is True
    assert car_host_allowed("10.0.0.8", allowed) is False


# --------------------------------------------------------------------------
# the lease gate: never off the 12-second freshness word
# --------------------------------------------------------------------------


class _Sess:
    def __init__(self, status="live", lease_id="lease-1", expires_in=300):
        self.status = status
        self.lease_id = lease_id
        self.expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)


class _State:
    def __init__(self, session):
        self.orion_session = session


def test_no_state_never_speaks():
    ok, reason = lease_speakable(None)
    assert ok is False and reason == "no_state"


def test_missing_session_never_speaks():
    ok, reason = lease_speakable(_State(None))
    assert ok is False and reason == "no_session"


def test_ended_or_pending_status_never_speaks():
    for status in ("ended", "pending_rc_proof"):
        ok, reason = lease_speakable(_State(_Sess(status=status)))
        assert ok is False, status
        assert reason == f"status_{status}"


def test_expired_lease_never_speaks():
    ok, reason = lease_speakable(_State(_Sess(expires_in=-1)))
    assert ok is False and reason == "expired"


def test_live_unexpired_lease_speaks():
    ok, reason = lease_speakable(_State(_Sess()))
    assert ok is True and reason == ""


# --------------------------------------------------------------------------
# the quiet clock: gates make no speak call
# --------------------------------------------------------------------------


class _RecordingStore:
    def __init__(self):
        self.rows = []

    def record(self, decision, **kw):
        self.rows.append((decision, kw))
        return "tick-1"


def _tick_rows(store):
    """Tick rows only, without the ``clock_armed`` row attach_car_socket writes
    first (see test_attach_stores_clock_armed)."""
    return [r for r in store.rows if r[0] != "clock_armed"]


def _clock(store, *, enabled=True, quiet=300.0, state=None, browser="thread-1",
           runner=None, turn_running=False):
    calls = []

    async def _runner(*, connection_id, session_id, correlation_id, lease_id):
        calls.append({"connection_id": connection_id, "session_id": session_id})
        return "One short question."

    c = ExploreTalkClock(
        store=store,
        quiet_sec_getter=lambda: quiet,
        enabled_getter=lambda: enabled,
        lease_state_getter=lambda: state,
        browser_session_getter=lambda: browser,
        runner=runner or _runner,
        turn_running_getter=lambda: turn_running,
    )
    return c, calls


def _run(coro):
    return asyncio.run(coro)


def test_tick_with_no_lease_makes_no_speak_call():
    store = _RecordingStore()
    c, calls = _clock(store, state=None)
    c.attach_car_socket("conn-car")
    _run(c._tick())
    assert calls == []
    assert _tick_rows(store)[0][0] == "skipped_lease"


def test_tick_with_ended_lease_makes_no_speak_call():
    store = _RecordingStore()
    state = _State(_Sess(status="ended"))
    c, calls = _clock(store, state=state)
    c.attach_car_socket("conn-car")
    _run(c._tick())
    assert calls == []
    assert _tick_rows(store)[0][0] == "skipped_lease"


def test_tick_with_no_browser_thread_fails_closed():
    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()), browser=None)
    c.attach_car_socket("conn-car")
    _run(c._tick())
    assert calls == []
    assert _tick_rows(store)[0][0] == "skipped_no_browser_thread"


def test_tick_while_a_turn_runs_waits():
    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()), turn_running=True)
    c.attach_car_socket("conn-car")
    _run(c._tick())
    assert calls == []
    assert _tick_rows(store)[0][0] == "skipped_turn_running"


def test_skipped_tick_rearms_the_same_gap():
    """Review round 3: the live-turn gate is "any socket", so a browser-tab
    turn in flight at tick time used to end the clock for the rest of the
    session -- only a car playback_done report re-armed, and a browser turn
    never produces one. A skip is a wait, not an end."""
    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()), turn_running=True)

    async def _scenario():
        c.attach_car_socket("conn-car")
        await c._tick()
        assert c._timer is not None          # re-armed, same gap
        # The gap is the configured quiet, not a tight loop: the handle's due
        # time sits about one quiet away from when it was scheduled.
        loop = asyncio.get_running_loop()
        assert 299.0 <= c._timer.when() - loop.time() <= 300.5

    _run(_scenario())
    assert calls == []


def test_no_browser_thread_skip_rearms_for_a_blip():
    """A tab that is briefly closed or asleep must not end the clock."""
    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()), browser=None)

    async def _scenario():
        c.attach_car_socket("conn-car")
        await c._tick()
        assert c._timer is not None

    _run(_scenario())
    assert calls == []
    assert _tick_rows(store)[0][0] == "skipped_no_browser_thread"


def test_car_turn_with_no_speech_rearms_the_quiet():
    """Her lane, same hole as finding 1: note_user_turn cancelled the quiet
    when she held talk, and a reply with nothing to speak sends no
    playback_done report -- the only thing that re-arms. One silent reply used
    to end the clock for the rest of the session."""
    real_store, real_clock = et.store, et.clock
    store = _RecordingStore()
    clock, _calls = _clock(store, state=_State(_Sess()))
    et.store, et.clock = store, clock

    async def _scenario():
        et.register_car_socket("car", lease_id="lease-1")
        et.note_user_turn("car")             # she held talk; quiet cancelled
        assert clock._timer is None
        et.note_car_turn_dispatch("car", False)  # reply had no audio to speak
        assert clock._timer is not None      # quiet restarted anyway
        # The other half: speech WAS queued, so Hub must not arm off its own
        # send -- the Pi's playback_done report is what arms it.
        clock._timer.cancel()
        clock._timer = None
        et.note_car_turn_dispatch("car", True)
        assert clock._timer is None

    try:
        _run(_scenario())
    finally:
        et.drop_car_socket("car")
        et.store, et.clock = real_store, real_clock


def test_lease_skip_does_not_rearm():
    """The one skip that stays terminal: a lease that ended during the quiet
    stops the clock for good (spec) -- only new playback on a live session
    re-arms."""
    store = _RecordingStore()
    c, calls = _clock(store, state=None)

    async def _scenario():
        c.attach_car_socket("conn-car")
        await c._tick()
        assert c._timer is None

    _run(_scenario())
    assert calls == []
    assert _tick_rows(store)[0][0] == "skipped_lease"


def test_empty_line_tick_rearms():
    """A failed tick retries next gap; the failure is stored either way."""
    store = _RecordingStore()

    async def _empty_runner(**kw):
        return ""

    c, calls = _clock(store, state=_State(_Sess()), runner=_empty_runner)

    async def _scenario():
        c.attach_car_socket("conn-car")
        await c._tick()
        assert c._timer is not None

    _run(_scenario())
    assert _tick_rows(store)[0][0] == "empty_line"


def test_spoken_tick_is_stored_and_rearms_on_playback():
    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()))
    c.attach_car_socket("conn-car")
    _run(c._tick())
    assert len(calls) == 1
    assert calls[0]["session_id"] == "thread-1"
    assert _tick_rows(store)[0][0] == "spoke"
    extra = _tick_rows(store)[0][1]["extra"]
    assert extra["text"] == "One short question."
    # Review round 3: the row must match what the speaker was fed, including
    # the tail -- which is where an unperceived claim would sit.
    assert extra["text_truncated"] is False
    import hashlib
    assert extra["tts_text_sha256"] == hashlib.sha256(
        b"One short question."
    ).hexdigest()


def test_spoke_text_cap_is_above_ordinary_reply_length():
    """400 chars cut the tail of replies this brain actually writes (~2200
    chars average over 90d of Hub turns), so the row could not answer the
    question it exists for. The cap now sits above that, and a longer line is
    flagged AND hashed rather than silently shortened."""
    assert et.SPOKE_TEXT_MAX >= 2500

    store = _RecordingStore()
    long_line = "I noticed the mail truck. " * 300  # ~8100 chars

    async def _long_runner(**kw):
        return long_line

    c, calls = _clock(store, state=_State(_Sess()), runner=_long_runner)
    c.attach_car_socket("conn-car")
    _run(c._tick())
    extra = _tick_rows(store)[0][1]["extra"]
    assert extra["chars"] == len(long_line.strip())
    assert extra["text_truncated"] is True
    assert len(extra["text"]) == et.SPOKE_TEXT_MAX
    import hashlib
    assert extra["tts_text_sha256"] == hashlib.sha256(
        long_line.strip().encode("utf-8")
    ).hexdigest()


def test_empty_line_is_a_failed_tick():
    store = _RecordingStore()

    async def _empty_runner(**kw):
        return ""

    c, calls = _clock(store, state=_State(_Sess()), runner=_empty_runner)
    c.attach_car_socket("conn-car")
    _run(c._tick())
    assert _tick_rows(store)[0][0] == "empty_line"


def test_session_ended_latches_off_before_the_next_state():
    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()))

    async def _scenario():
        c.attach_car_socket("conn-car")
        c.note_playback_done("conn-car")   # arms a quiet timer (needs the loop)
        assert c._timer is not None
        c.note_session_ended()             # the latch: no waiting for cached state
        assert c._timer is None
        await c._tick()

    _run(_scenario())
    assert calls == []


def test_dropped_socket_clears_the_quiet():
    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()))

    async def _scenario():
        c.attach_car_socket("conn-car")
        c.note_playback_done("conn-car")
        assert c._timer is not None
        c.detach_car_socket()              # a wifi blip: no old quiet running
        assert c._timer is None

    _run(_scenario())


def test_user_hold_to_talk_beats_the_clock():
    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()))

    async def _scenario():
        c.attach_car_socket("conn-car")
        c.note_playback_done("conn-car")
        c.note_user_turn("conn-car")       # she held talk during the quiet
        assert c._timer is None

    _run(_scenario())
    assert _tick_rows(store)[0][0] == "quiet_cleared_user_turn"


def test_quiet_zero_means_answer_only():
    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()), quiet=0.0)

    async def _scenario():
        c.attach_car_socket("conn-car")
        c.note_playback_done("conn-car")
        assert c._timer is None

    _run(_scenario())


def test_switch_off_runs_no_clock():
    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()), enabled=False)

    async def _scenario():
        c.attach_car_socket("conn-car")
        c.note_playback_done("conn-car")
        assert c._timer is None
        await c._tick()

    _run(_scenario())
    assert calls == []


# --------------------------------------------------------------------------
# issue #5034: tick decisions are stored, not logged
# --------------------------------------------------------------------------


class _FakeConn:
    def __init__(self):
        self.executed = []

    def execute(self, stmt, params=None):
        self.executed.append((str(stmt), params))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeEngine:
    def __init__(self):
        self.conn = _FakeConn()

    def begin(self):
        return self.conn


def test_tick_store_writes_one_row_per_decision():
    engine = _FakeEngine()
    store = ExploreTalkStore(engine_getter=lambda: engine)
    tick_id = store.record("spoke", lease_id="lease-1", session_id="thread-1",
                           correlation_id="corr-1", extra={"chars": 24})
    assert tick_id
    sql, params = engine.conn.executed[0]
    assert "insert into explore_talk_tick_log" in sql
    assert params["decision"] == "spoke"
    assert params["lease_id"] == "lease-1"
    assert '"chars": 24' in params["result_json"]


def test_tick_store_refuses_an_unknown_decision():
    engine = _FakeEngine()
    store = ExploreTalkStore(engine_getter=lambda: engine)
    assert store.record("spoke_too") is None
    assert engine.conn.executed == []


def test_tick_store_is_silent_without_an_engine():
    store = ExploreTalkStore(engine_getter=lambda: None)
    assert store.record("spoke") is None
    assert store.last_error == "no_engine"


def test_migration_covers_every_stored_decision():
    """The CHECK list in the migration and TICK_DECISIONS are one list."""
    sql = (HUB_ROOT.parent / "orion-sql-db" / "manual_migration_explore_talk_v1.sql").read_text()
    for decision in et.TICK_DECISIONS:
        assert f"'{decision}'" in sql, decision


# --------------------------------------------------------------------------
# issue #5034: the spoken turn row says how it entered
# --------------------------------------------------------------------------


def test_turn_origin_reaches_the_turn_envelope():
    from uuid import uuid4

    from scripts.chat_history import build_chat_turn_envelope

    env = build_chat_turn_envelope(
        prompt="hold-to-talk clip", response="A question.",
        session_id="thread-1", correlation_id=str(uuid4()), user_id=None,
        turn_origin=et.TURN_ORIGIN_CAR_VOICE,
    )
    assert env.payload.turn_origin == "car_voice"


def test_turn_origin_defaults_to_none_for_browser_turns():
    from uuid import uuid4

    from scripts.chat_history import build_chat_turn_envelope

    env = build_chat_turn_envelope(
        prompt="typed", response="hi", session_id="s", correlation_id=str(uuid4()), user_id=None,
    )
    assert env.payload.turn_origin is None


def test_sql_models_carry_the_column():
    """The sql-writer mapper filters envelope keys to model columns; without
    the column the stamp would be dropped on the way to the table. Static
    source check (same service-boundary convention as the other static guards
    in this file -- no cross-service import of orion-sql-writer's app package)."""
    for rel in (
        "../orion-sql-writer/app/models/chat_history_log.py",
        "../orion-sql-writer/app/models/aitown_chat_history_log.py",
    ):
        src = (HUB_ROOT / rel).read_text(encoding="utf-8")
        assert "turn_origin = Column(String, nullable=True)" in src, rel


# --------------------------------------------------------------------------
# the quiet setting: 180 is rejected at startup, not clamped
# --------------------------------------------------------------------------


def test_quiet_below_300_is_rejected_when_the_lane_is_on():
    from scripts.settings import Settings

    with pytest.raises(Exception) as exc:
        Settings(HUB_EXPLORE_TALK_ENABLED=True, HUB_EXPLORE_TALK_QUIET_SEC=180)
    assert "at least 300" in str(exc.value)


def test_quiet_below_300_does_not_stop_hub_while_the_lane_is_off():
    """Hub is one process holding chat, outreach, notifications and the room
    relay. A bad gap for a DISABLED lane must not abort settings construction
    and take all of it down. The clock checks the switch before reading the
    gap, so an off lane never speaks on an out-of-range number."""
    from scripts.settings import Settings

    s = Settings(HUB_EXPLORE_TALK_QUIET_SEC=180)
    assert s.HUB_EXPLORE_TALK_ENABLED is False
    assert s.HUB_EXPLORE_TALK_QUIET_SEC == 180.0


def test_quiet_zero_and_300_are_accepted():
    from scripts.settings import Settings

    assert Settings(HUB_EXPLORE_TALK_QUIET_SEC=0).HUB_EXPLORE_TALK_QUIET_SEC == 0.0
    assert Settings(HUB_EXPLORE_TALK_QUIET_SEC=300).HUB_EXPLORE_TALK_QUIET_SEC == 300.0


def test_switch_defaults_off_and_allowlist_defaults_empty():
    from scripts.settings import Settings

    s = Settings()
    assert s.HUB_EXPLORE_TALK_ENABLED is False
    assert s.HUB_EXPLORE_TALK_CAR_IPS == ""


# --------------------------------------------------------------------------
# the car socket joins none of the three outbound registries
# --------------------------------------------------------------------------


def test_session_ended_state_change_latches_the_clock_through_presence():
    """The latch arrives on the state row, not on a poll: ingest_state with
    change_kind=session_ended must clear the armed quiet immediately. A late
    outbox replay of an OLDER ended row must not (the newest-state rule)."""
    from scripts import physical_body_presence as pbp

    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()))
    t0 = datetime(2026, 12, 13, 1, 0, 0, tzinfo=timezone.utc)
    et_clock_backup = None
    try:
        import scripts.explore_talk as _et

        et_clock_backup = _et.clock
        _et.clock = c
        cache = pbp.PhysicalBodyPresenceCache()

        def _row(at, change=None):
            return {
                "kind": "physical_body.state.v1",
                "event_id": f"evt-{at.isoformat()}-{change}",
                "observed_at": at.isoformat(),
                "control_mode": "SAFE_IDLE",
                "command_owner": "none",
                "pi": {"availability": "observed", "observed_at": at.isoformat(),
                       "source": "t", "reason": None},
                "uno": {"availability": "not_fitted", "observed_at": None,
                        "source": "t", "reason": "not_fitted"},
                "serial": {"availability": "not_fitted", "observed_at": None,
                           "source": "t", "reason": "not_fitted"},
                "motor_driver": {"availability": "not_fitted", "observed_at": None,
                                 "source": "t", "reason": "not_fitted"},
                "battery": {"availability": "not_fitted", "observed_at": None,
                            "source": "t", "reason": "not_fitted"},
                "e_stop": {"availability": "not_fitted", "observed_at": None,
                           "source": "t", "reason": "not_fitted"},
                "change_kind": change,
            }

        async def _scenario():
            c.attach_car_socket("conn-car")
            c.note_playback_done("conn-car")
            assert c._timer is not None
            assert cache.ingest_state(_row(T0, "session_ended"))
            assert c._timer is None          # latched the moment it arrived
            # A new session (new car socket attach) clears the latch. Then a
            # late outbox replay of an OLDER ended row must not re-latch the
            # fresh quiet -- only the newest state may latch.
            c.attach_car_socket("conn-car-2")
            c.note_playback_done("conn-car-2")
            assert c._timer is not None
            assert cache.ingest_state(_row(t0 - timedelta(days=1), "session_ended"))
            assert c._timer is not None      # older row lost; quiet survives
            await c._tick()

        from datetime import datetime as _dt, timezone as _tz

        T0 = _dt(2026, 12, 13, 1, 0, 0, tzinfo=_tz.utc)
        _run(_scenario())
    finally:
        if et_clock_backup is not None:
            import scripts.explore_talk as _et

            _et.clock = et_clock_backup


def test_car_socket_is_absent_from_the_three_registries():
    """Static guard (same convention as test_websocket_handler_routing): the
    notification / outreach / room registrations live inside
    _register_outbound_registries, which only a browser path calls -- the
    session_hello handshake, or the message-path backstop for a tab that never
    sent one. The car claim gate never calls it, and a refused claim is barred
    from both callers."""
    source = WS_PATH.read_text(encoding="utf-8")
    assert "def _register_outbound_registries()" in source
    # All three registrations are inside that one function body.
    body = source[source.index("def _register_outbound_registries()"):]
    body = body[: body.index("\n    try:\n        while True:")]
    assert "notification_cache.register_queue(tts_q)" in body
    assert "endogenous_outreach.register_connection(connection_id, tts_q, lanes.any_turn)" in body
    assert "room_relay.register_connection(connection_id, tts_q)" in body
    # def + the hello call + the message-path backstop, and no other caller.
    assert source.count("_register_outbound_registries()") == 3
    hello_block = source[source.index('== "session_hello"'):]
    assert "car_claim_barred" in hello_block[:500]
    assert "_register_outbound_registries()" in hello_block[:800]
    # The backstop sits on the ordinary message path, inside the non-car branch,
    # and is guarded by the same refused-claim bar.
    msg = source[source.index('session_id = data.get("session_id")'):]
    msg = msg[: msg.index("if endogenous_outreach is not None:")]
    assert "if not explore_talk.is_car_socket(connection_id):" in msg
    assert "if not explore_talk.car_claim_barred(connection_id):" in msg
    assert "_register_outbound_registries()" in msg
    # One join per socket: re-registering would reset a learned session_id.
    assert "nonlocal _outbound_registered" in source
    assert "_outbound_registered = False" in source[: source.index("def _register_outbound_registries()")]
    assert "note_playback_done(connection_id)" not in source[source.index("async def drain_queue"):source.index("def extract_unified_turn_final_text")]


def test_car_claim_gate_checks_the_host_before_registering():
    source = WS_PATH.read_text(encoding="utf-8")
    gate = source[source.index('str(data.get("audio_origin")'):]
    gate = gate[: gate.index("if data.get(\"audio\")")]
    assert "car_host_allowed" in gate
    assert "HUB_EXPLORE_TALK_ENABLED" in gate
    # The lease id is a separate field, never the chat thread.
    assert "car_lease_id" in gate
    assert 'data["session_id"] = explore_talk.resolve_car_browser_session(connection_id)' in gate


def test_car_socket_cleanup_on_disconnect():
    source = WS_PATH.read_text(encoding="utf-8")
    finally_block = source[source.index("_ACTIVE_TURNS_BY_CONNECTION.pop(connection_id, None)"):]
    assert "explore_talk.drop_car_socket(connection_id)" in finally_block[:400]


def test_clock_line_never_calls_look_or_writes_motion():
    source = WS_PATH.read_text(encoding="utf-8")
    runner = source[source.index("async def run_car_clock_line"):]
    runner = runner[: runner.index("def car_turn_running")]
    assert "POST /look" not in runner
    assert "motion_observed" not in runner
    assert et.TURN_ORIGIN_CAR_CLOCK in runner
    # A clock line is marked like outreach, not like a curiosity run: None,
    # never "orion" (which would switch on the role-teach splice and the
    # self-authored-subject stance note). Memory still credits it to Orion
    # through turn_origin=car_clock.
    assert "utterance_origin=None," in runner
    assert 'utterance_origin="orion"' not in runner


def test_recent_tab_wins_and_the_car_keeps_that_thread():
    et._browser_sessions.clear()
    et._car_sockets.clear()
    et._refused_car_claims.clear()
    try:
        et.note_browser_session("tab-a", "thread-a")
        et.note_browser_session("tab-b", "thread-b")
        assert et.live_browser_session() == "thread-b"
        et.note_browser_session("tab-a", "thread-a")
        assert et.live_browser_session() == "thread-a"
        et.register_car_socket("car", lease_id="lease-1")
        assert et.resolve_car_browser_session("car") == "thread-a"
        et.note_browser_session("tab-c", "thread-c")
        assert et.resolve_car_browser_session("car") == "thread-a"
    finally:
        et.drop_car_socket("car")
        et._browser_sessions.clear()
        et._car_sockets.clear()


def test_closed_pinned_tab_drops_the_pin_and_re_resolves():
    """Issue #5034 review: the pin is re-validated on every use. A clock that
    kept spending full turns into a closed tab would write chat rows, an
    episode credited to Orion, and a spoke row nobody could hear."""
    et._browser_sessions.clear()
    et._car_sockets.clear()
    try:
        et.note_browser_session("tab-a", "thread-a")
        et.register_car_socket("car", lease_id="lease-1")
        assert et.resolve_car_browser_session("car") == "thread-a"
        assert et.browser_thread_live("thread-a") is True
        et.drop_browser_session("tab-a")
        assert et.browser_thread_live("thread-a") is False
        # The pinned tab closed: the pin is dropped, not returned.
        assert et.resolve_car_browser_session("car") is None
        assert et.take_pin_went_stale("car") is True
        assert et.take_pin_went_stale("car") is False
        # A new tab is adopted rather than staying pinned to the dead thread.
        et.note_browser_session("tab-b", "thread-b")
        assert et.resolve_car_browser_session("car") == "thread-b"
    finally:
        et.drop_car_socket("car")
        et._browser_sessions.clear()
        et._car_sockets.clear()


def test_stale_pin_is_stored_as_its_own_skip_reason():
    store = _RecordingStore()
    c, calls = _clock(store, state=_State(_Sess()), browser=None)
    c.attach_car_socket("conn-car")
    # The getter returns None and the pin flag says the thread died.
    et._car_sockets["conn-car"] = {"lease_id": "lease-1", "session_id": None,
                                   "pin_went_stale": True}
    try:
        _run(c._tick())
        assert calls == []
        rows = _tick_rows(store)
        assert rows[0][0] == "skipped_no_browser_thread"
        assert rows[0][1]["reason"] == "pinned_tab_closed"
    finally:
        et._car_sockets.clear()


def test_attach_stores_clock_armed_so_a_blank_table_is_not_ambiguous():
    """A blank tick table must not read as "the switch was off": an armed
    session always leaves this row before any tick fires."""
    store = _RecordingStore()
    c, _ = _clock(store)
    c.attach_car_socket("conn-car")
    assert store.rows[0][0] == "clock_armed"
    assert store.rows[0][1]["extra"]["connection_id"] == "conn-car"
    assert "clock_armed" in et.TICK_DECISIONS


def test_clock_armed_is_in_the_migration_check_list():
    """The store's decision set and the table's CHECK list must stay equal --
    a decision the store allows and the database rejects loses the row."""
    sql = MIGRATION_PATH.read_text(encoding="utf-8")
    block = sql[sql.index("decision text not null check ("):]
    block = block[: block.index("),")]
    for decision in et.TICK_DECISIONS:
        assert f"'{decision}'" in block, decision


def test_refused_claim_is_barred_and_stored():
    real = et.store
    et.store = _RecordingStore()
    et._refused_car_claims.clear()
    try:
        et.refuse_car_claim("sock", reason="host", peer="10.1.1.1")
        assert et.car_claim_barred("sock") is True
        assert et.store.rows[0][0] == "car_claim_refused"
        assert et.store.rows[0][1]["extra"]["peer"] == "10.1.1.1"
    finally:
        et.drop_car_claim("sock")
        et.store = real


def test_failed_device_playback_does_not_arm_the_quiet():
    real_store = et.store
    real_clock = et.clock
    store = _RecordingStore()
    clock, _calls = _clock(store, state=_State(_Sess()))
    et.store = store
    et.clock = clock
    try:
        et.register_car_socket("car", lease_id="lease-1")
        et.note_device_playback("car", ok=False, correlation_id="corr-1")
        assert store.rows[-1][0] == "playback_device_failed"
        assert clock._timer is None
    finally:
        et.drop_car_socket("car")
        et.store = real_store
        et.clock = real_clock


def test_accepted_device_playback_arms_the_quiet():
    real_store = et.store
    real_clock = et.clock
    store = _RecordingStore()
    clock, _calls = _clock(store, state=_State(_Sess()))
    et.store = store
    et.clock = clock

    async def _scenario():
        et.register_car_socket("car", lease_id="lease-1")
        et.note_device_playback("car", ok=True, correlation_id="corr-2")
        assert store.rows[-1][0] == "playback_device_accepted"
        assert clock._timer is not None

    try:
        _run(_scenario())
    finally:
        et.drop_car_socket("car")
        et.store = real_store
        et.clock = real_clock


# --------------------------------------------------------------------------
# review round 3: one spoken reply is several chunks, so playback needs a
# per-LINE verdict, not just per-chunk rows
# --------------------------------------------------------------------------


def _playback_scenario(body):
    """Run `body` against module singletons with a recording store/clock."""
    real_store, real_clock = et.store, et.clock
    store = _RecordingStore()
    clock, _calls = _clock(store, state=_State(_Sess()))
    et.store, et.clock = store, clock
    et.clear_playback_line_state()

    async def _scenario():
        et.register_car_socket("car", lease_id="lease-1")
        body(et, store, clock)

    try:
        _run(_scenario())
    finally:
        et.drop_car_socket("car")
        et.clear_playback_line_state()
        et.store, et.clock = real_store, real_clock
    return store


def test_all_chunks_accepted_writes_one_complete_row():
    """A six-chunk reply leaves six evidence rows AND one line verdict -- so
    "how many clock lines did she hear to the end" is a count of verdicts.
    Round 2: the verdict row carries the device too, so the count query can be
    read against the speaker without joining back to the per-chunk rows."""
    store = _playback_scenario(lambda et, store, clock: [
        et.note_device_playback(
            "car", ok=True, correlation_id="corr-A", chunk_index=i, chunk_total=3,
            device="card4 (Jieli USB Audio)",
        ) for i in range(3)
    ])
    decisions = [r[0] for r in store.rows]
    assert decisions.count("playback_device_accepted") == 3
    assert decisions.count("playback_line_complete") == 1
    verdict = [r for r in store.rows if r[0] == "playback_line_complete"][0]
    assert verdict[1]["extra"]["chunks_accepted"] == 3
    assert verdict[1]["extra"]["chunks_failed"] == 0
    assert verdict[1]["extra"]["device"] == "card4 (Jieli USB Audio)"


def test_last_chunk_failure_writes_partial_not_both_readings():
    """The exact hole: accepted rows plus a failed row for one correlation_id
    read as "she heard it" when she heard part of it."""
    store = _playback_scenario(lambda et, store, clock: [
        et.note_device_playback("car", ok=True, correlation_id="corr-B", chunk_index=0, chunk_total=3),
        et.note_device_playback("car", ok=True, correlation_id="corr-B", chunk_index=1, chunk_total=3),
        et.note_device_playback("car", ok=False, correlation_id="corr-B", chunk_index=2, chunk_total=3),
    ])
    decisions = [r[0] for r in store.rows]
    assert decisions.count("playback_line_partial") == 1
    assert "playback_line_complete" not in decisions
    verdict = [r for r in store.rows if r[0] == "playback_line_partial"][0]
    assert verdict[1]["reason"] == "1_of_3_chunks_failed"


def test_incomplete_chunk_set_writes_no_verdict():
    """A lost report must not invent a verdict: completeness is unknown, so
    only the per-chunk evidence rows exist -- until the socket drops, which
    closes the line as unresolved (round 2: an invisible line reads low in the
    "heard to the end" count after every blip)."""
    store = _playback_scenario(lambda et, store, clock: [
        et.note_device_playback("car", ok=True, correlation_id="corr-C", chunk_index=0, chunk_total=4),
    ])
    decisions = [r[0] for r in store.rows]
    assert "playback_line_complete" not in decisions
    assert "playback_line_partial" not in decisions
    # The scenario teardown drops the socket: corr-C was mid-reply, so it must
    # end accounted, not vanished.
    unresolved = [r for r in store.rows if r[0] == "playback_line_unresolved"]
    assert len(unresolved) == 1
    assert unresolved[0][1]["correlation_id"] == "corr-C"
    assert unresolved[0][1]["reason"] == "socket_dropped"
    assert unresolved[0][1]["extra"]["chunks_total"] == 4
    assert unresolved[0][1]["extra"]["chunks_accepted"] == 1


def test_decided_line_is_not_also_unresolved_on_drop():
    """A line that already got its verdict must not get a second row when the
    socket drops -- the denominator counts each line once."""
    store = _playback_scenario(lambda et, store, clock: [
        et.note_device_playback("car", ok=True, correlation_id="corr-F", chunk_index=0, chunk_total=1),
    ])
    decisions = [r[0] for r in store.rows]
    assert decisions.count("playback_line_complete") == 1
    assert "playback_line_unresolved" not in decisions


def test_eviction_writes_unresolved_for_the_oldest_line():
    """The bounded map evicting the oldest line must account for it too:
    _PLAYBACK_LINES_MAX lines in flight means the first one never completed."""
    store = _RecordingStore()
    real_store = et.store
    et.store = store
    et.clear_playback_line_state(record_unresolved=False)
    try:
        et.register_car_socket("car", lease_id="lease-1")
        for i in range(et._PLAYBACK_LINES_MAX + 1):
            et.note_device_playback(
                "car", ok=True, correlation_id=f"corr-{i}", chunk_index=0, chunk_total=9,
            )
    finally:
        # Clear the map BEFORE dropping the socket, or the drop would write an
        # unresolved row for every still-pending line and bury the eviction.
        et.clear_playback_line_state(record_unresolved=False)
        et.drop_car_socket("car")
        et.store = real_store
    unresolved = [r for r in store.rows if r[0] == "playback_line_unresolved"]
    assert len(unresolved) == 1
    assert unresolved[0][1]["correlation_id"] == "corr-0"
    assert unresolved[0][1]["reason"] == "evicted"


def test_client_without_chunk_position_gets_no_verdict():
    """An older Pi that does not echo position: rows stay per-chunk, and no
    verdict is claimed. Same as before the fix, never a false 'complete'."""
    store = _playback_scenario(lambda et, store, clock: [
        et.note_device_playback("car", ok=True, correlation_id="corr-D"),
        et.note_device_playback("car", ok=False, correlation_id="corr-D"),
    ])
    decisions = [r[0] for r in store.rows]
    assert decisions.count("playback_device_accepted") == 1
    assert decisions.count("playback_device_failed") == 1
    assert "playback_line_complete" not in decisions
    assert "playback_line_partial" not in decisions


def test_duplicate_report_after_verdict_does_not_write_a_second_one():
    store = _playback_scenario(lambda et, store, clock: [
        et.note_device_playback("car", ok=True, correlation_id="corr-E", chunk_index=0, chunk_total=1),
        et.note_device_playback("car", ok=False, correlation_id="corr-E", chunk_index=0, chunk_total=1),
    ])
    decisions = [r[0] for r in store.rows]
    assert decisions.count("playback_line_complete") == 1
    assert "playback_line_partial" not in decisions


# --------------------------------------------------------------------------
# review round 3 (PR #5093): send-time registration, the startup sweep, and a
# durable capture stamp. Round 2's unresolved accounting still missed the
# worst case -- a car that dies before reporting even ONE chunk left no map
# entry, so the drop wrote nothing and the line vanished exactly when the
# car died mid-speak.
# --------------------------------------------------------------------------


def test_zero_report_line_resolves_at_drop():
    """Hub dispatched the whole reply; the car died before one report. The
    send-time registration means the socket drop still writes the unresolved
    row -- chunks_accepted=0, no false verdict."""
    store = _playback_scenario(lambda et, store, clock: [
        et.register_line_at_send("corr-Z", lease_id="lease-1"),
    ])
    decisions = [r[0] for r in store.rows]
    assert "playback_line_dispatched" in decisions
    assert "playback_line_complete" not in decisions
    unresolved = [r for r in store.rows if r[0] == "playback_line_unresolved"]
    assert len(unresolved) == 1
    assert unresolved[0][1]["correlation_id"] == "corr-Z"
    assert unresolved[0][1]["reason"] == "socket_dropped"
    assert unresolved[0][1]["extra"]["chunks_accepted"] == 0


def test_registered_line_still_gets_its_verdict_when_reports_arrive():
    """Registration at send does not pre-decide anything: normal reports
    still produce the normal complete verdict, dispatched once."""
    store = _playback_scenario(lambda et, store, clock: [
        et.register_line_at_send("corr-G", lease_id="lease-1"),
        *[et.note_device_playback(
            "car", ok=True, correlation_id="corr-G", chunk_index=i, chunk_total=2,
        ) for i in range(2)],
    ])
    decisions = [r[0] for r in store.rows]
    assert decisions.count("playback_line_dispatched") == 1
    assert decisions.count("playback_line_complete") == 1
    assert "playback_line_unresolved" not in decisions


def test_car_turn_dispatch_registers_when_audio_was_queued():
    """The her-voice lanes register at dispatch too: will_tts=True means bytes
    were queued to the car socket, so the line is open from that moment."""
    store = _playback_scenario(lambda et, store, clock: [
        et.note_car_turn_dispatch("car", True, correlation_id="corr-H"),
    ])
    decisions = [r[0] for r in store.rows]
    assert "playback_line_dispatched" in decisions
    unresolved = [r for r in store.rows if r[0] == "playback_line_unresolved"]
    assert len(unresolved) == 1
    assert unresolved[0][1]["correlation_id"] == "corr-H"


def test_no_audio_dispatch_registers_nothing():
    """will_tts=False re-arms the quiet and opens no line: a spoke whose
    audio was never queued is not a line that died mid-speak."""
    store = _playback_scenario(lambda et, store, clock: [
        et.note_car_turn_dispatch("car", False, correlation_id="corr-I"),
    ])
    decisions = [r[0] for r in store.rows]
    assert "playback_line_dispatched" not in decisions
    assert "playback_line_unresolved" not in decisions


class _SweepEngine:
    """Fake engine for sweep_unresolved: records every statement, answers the
    pg_constraint probe and the sweep SELECT with canned rows."""

    def __init__(self, probe_rows, sweep_rows):
        self.executed = []
        self._probe = probe_rows
        self._sweep = sweep_rows

    def begin(self):
        return self

    def execute(self, stmt, params=None):
        sql = str(stmt)
        self.executed.append((sql, params))

        class _Result:
            def __init__(self, rows):
                self._rows = rows

            def fetchall(self):
                return self._rows

        if "pg_constraint" in sql:
            return _Result(self._probe)
        if "insert into" in sql:
            return _Result([])
        return _Result(self._sweep)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_sweep_closes_dispatched_lines_with_no_verdict():
    """A Hub crash loses the in-memory map; at boot the sweep finds the
    dispatched correlation_id with no verdict and writes ONE unresolved row
    (reason=hub_restart) naming how many chunk reports did arrive."""
    engine = _SweepEngine(
        probe_rows=[("CHECK ((decision = 'spoke' OR decision = "
                     "'playback_line_unresolved'))",)],
        sweep_rows=[("corr-crash", "lease-9", 2, 0, "thread-9")],
    )
    store = ExploreTalkStore(engine_getter=lambda: engine)
    assert store.sweep_unresolved(window_hours=12) == 1
    inserts = [p for _, p in engine.executed if "insert into" in _ and p]
    assert len(inserts) == 1
    row = inserts[0]
    assert row["decision"] == "playback_line_unresolved"
    assert row["reason"] == "hub_restart"
    assert (row["correlation_id"], row["session_id"]) == ("corr-crash", "thread-9")
    import json
    extra = json.loads(row["result_json"])
    assert extra["chunks_accepted"] == 2
    assert extra["swept_window_hours"] == 12


def test_sweep_anchors_on_the_dispatch_row_and_survives_a_stale_check():
    """The query anchors on playback_line_dispatched (never bare spoke), so a
    spoke whose audio was never queued is not counted as a line that died
    mid-speak; and a live table whose CHECK predates the new names logs
    explore_talk_decision_check_stale instead of failing silently later."""
    engine = _SweepEngine(
        probe_rows=[("CHECK ((decision = 'spoke'))",)],  # old CHECK: no unresolved name
        sweep_rows=[],
    )
    store = ExploreTalkStore(engine_getter=lambda: engine)
    assert store.sweep_unresolved() == 0
    selects = [sql for sql, _ in engine.executed if "insert into" not in sql]
    assert len(selects) == 2
    sweep_sql = selects[1]
    assert "playback_line_dispatched" in sweep_sql
    assert "'spoke'" not in sweep_sql
    for verdict in ("playback_line_complete", "playback_line_partial",
                    "playback_line_unresolved"):
        assert f"'{verdict}'" in sweep_sql


def test_sweep_survives_a_missing_table():
    """Fail-open: no engine, or a table that does not exist yet, is a log
    line at Hub startup -- never an exception."""
    store = ExploreTalkStore(engine_getter=lambda: None)
    assert store.sweep_unresolved() == 0


def test_capture_device_report_is_stored_for_a_car_socket():
    """Round 3 (Q4): the mic device used to exist only in whoever ran talk's
    terminal stderr. One durable row per car clip, capped like play stamps."""
    store = _playback_scenario(lambda et, store, clock: [
        et.note_capture_device("car", device="card1 (C920)"),
        et.note_capture_device("car", device=""),          # nothing to stamp
        et.note_capture_device("not-a-car", device="card1 (C920)"),  # not a car socket
    ])
    rows = [r for r in store.rows if r[0] == "capture_device_reported"]
    assert len(rows) == 1
    assert rows[0][1]["extra"]["device"] == "card1 (C920)"
    assert rows[0][1]["lease_id"] == "lease-1"


def test_capture_device_key_is_on_the_stt_meta_allowlist():
    """The clip upload carries client_audio_meta; sanitize drops unknown keys,
    so capture_device must be on the allowlist or the stamp never lands."""
    from scripts.voice_stt_errors import (
        ALLOWED_CLIENT_AUDIO_META_KEYS,
        sanitize_client_audio_meta,
    )

    assert "capture_device" in ALLOWED_CLIENT_AUDIO_META_KEYS
    got = sanitize_client_audio_meta({"capture_device": "card1 (C920)", "junk": 1})
    assert got == {"capture_device": "card1 (C920)"}


def test_hub_startup_wires_the_sweep():
    """Static pin: Hub startup calls sweep_unresolved after wiring the clock
    (the Q2 claim has to be true in the file, not only in the docstring)."""
    source = (HUB_ROOT / "scripts" / "main.py").read_text(encoding="utf-8")
    region = source[source.index("wire_clock_at_startup()"):]
    assert "sweep_unresolved()" in region[:600]


def test_clock_line_registers_at_dispatch():
    """Static pin: the clock lane registers the line when it dispatches TTS,
    and only when bytes were actually queued."""
    source = WS_PATH.read_text(encoding="utf-8")
    runner = source[source.index("async def run_car_clock_line"):]
    runner = runner[: runner.index("def car_turn_running")]
    assert "register_line_at_send(correlation_id, lease_id=lease_id, connection_id=connection_id)" in runner
    assert " will_tts = dispatch_tts_reply(" in runner
    assert "if will_tts:" in runner


def test_both_car_voice_lanes_pass_the_correlation_id():
    """Static pin: every car-lane dispatch call site (the full turn, a claimed PR, the classic lane) passes
    correlation_id, so her-voice lines get registered at send like clock lines."""
    source = WS_PATH.read_text(encoding="utf-8")
    assert source.count("note_car_turn_dispatch(") == 3
    for site in ("_orion_will_tts", "will_tts, correlation_id=trace_id"):
        assert site in source


def test_talk_unit_exists_and_readme_names_the_install():
    """Round 3 (Q6): the launch story was a manual copy with nothing pinning
    it. CI cannot check a live systemctl on Hermes, but it can pin that the
    unit exists, restarts always, runs the clock-only lane inside the daemon
    container, and that the README carries the exact install + first-run
    acceptance steps (is-active, then the first clock_armed / playback rows)."""
    repo = HUB_ROOT.parent.parent
    unit = (repo / "deploy" / "systemd" / "orion-body-talk.service").read_text()
    assert "ExecStart=/usr/bin/docker exec -i orion-orion-body-runtime python -m app.cli talk --clock-only" in unit
    assert "Restart=always" in unit
    readme = (HUB_ROOT.parent / "orion-body-runtime" / "README.md").read_text()
    assert "systemctl enable --now orion-body-talk" in readme
    assert "systemctl is-active orion-body-talk" in readme
    assert "clock_armed" in readme


# --------------------------------------------------------------------------
# a car that never reports playback (idea t-360d56)
# --------------------------------------------------------------------------


@pytest.fixture
def car(monkeypatch):
    """One attached car socket, its rows, and a short wait for its report."""
    rows = _RecordingStore()
    monkeypatch.setattr(et, "store", rows)
    c, _ = _clock(rows, quiet=300.0)
    c._report_timeout = lambda: 0.05
    monkeypatch.setattr(et, "clock", c)
    monkeypatch.setattr(et, "_playback_lines", {})
    monkeypatch.setattr(et, "_car_sockets", {"conn-car": {"lease_id": "lease-1"}})
    return et, c, rows


def _unresolved(rows):
    return [kw for decision, kw in rows.rows if decision == "playback_line_unresolved"]


def test_a_reply_that_is_never_reported_closes_its_line_and_starts_the_quiet(car):
    et, c, rows = car

    async def main():
        c.attach_car_socket("conn-car")
        et.note_user_turn("conn-car")
        et.note_car_turn_dispatch("conn-car", will_tts=True, correlation_id="corr-1")
        et.note_turns_over("conn-car")
        assert c._timer is None and et.car_is_speaking()
        await asyncio.sleep(0.15)
        assert c._timer is not None, "the quiet must start without the report"
        assert [r["reason"] for r in _unresolved(rows)] == ["report_timeout"]
        assert not et.car_is_speaking()
        et.note_device_playback("conn-car", ok=True, correlation_id="corr-1", chunk_index=0, chunk_total=1)
        assert len(_unresolved(rows)) == 1
        assert not any(d == "playback_line_complete" for d, _ in rows.rows), "a late report gives no second verdict"
    _run(main())


def test_a_reported_reply_is_not_called_overdue(car):
    et, c, rows = car

    async def main():
        c.attach_car_socket("conn-car")
        et.note_car_turn_dispatch("conn-car", will_tts=True, correlation_id="corr-1")
        et.note_device_playback("conn-car", ok=True, correlation_id="corr-1", chunk_index=0, chunk_total=1)
        assert c._report_timer is None and c._timer is not None
        await asyncio.sleep(0.15)
        assert _unresolved(rows) == []
    _run(main())


def test_a_turn_with_nothing_to_play_starts_the_quiet_again(car):
    """She held talk, the clip had no words in it: nothing will ever be reported."""
    et, c, rows = car

    async def main():
        c.attach_car_socket("conn-car")
        et.note_user_turn("conn-car")
        assert c._timer is None
        et.note_turns_over("conn-car")
        assert c._timer is not None
    _run(main())


def test_an_overdue_older_line_does_not_start_the_quiet_inside_her_turn(car):
    et, c, rows = car

    async def main():
        c.attach_car_socket("conn-car")
        et.note_car_turn_dispatch("conn-car", will_tts=True, correlation_id="corr-1")
        et.note_user_turn("conn-car")
        await asyncio.sleep(0.15)
        assert [r["reason"] for r in _unresolved(rows)] == ["report_timeout"]
        assert c._timer is None, "her turn still runs"
        et.note_turns_over("conn-car")
        assert c._timer is not None
    _run(main())


def test_two_clock_lines_never_run_at_once(car):
    """The last part of a reply failed, the quiet it left behind started a clock line, and that line is slow. The
    wait for a report must not start another quiet, and another line, inside it."""
    et, c, rows = car
    c._report_timeout = lambda: 0.05
    c._quiet_sec = lambda: 0.04
    c._lease_state = lambda: _State(_Sess())
    running, most, begun = 0, 0, 0

    async def slow(**_kw):
        nonlocal running, most, begun
        running, begun = running + 1, begun + 1
        most = max(most, running)
        await asyncio.sleep(0.3)
        running -= 1
        return "One short question."
    c._runner = slow

    async def main():
        c.attach_car_socket("conn-car")
        et.note_car_turn_dispatch("conn-car", will_tts=True, correlation_id="corr-1")
        et.note_device_playback("conn-car", ok=True, correlation_id="corr-1", chunk_index=0, chunk_total=2)
        et.note_device_playback("conn-car", ok=False, correlation_id="corr-1", chunk_index=1, chunk_total=2)
        await asyncio.sleep(0.1)
        assert running == 1
        et.note_device_playback("conn-car", ok=True, correlation_id="other", chunk_index=0, chunk_total=2)
        await asyncio.sleep(0.15)
        assert (most, begun) == (1, 1)
        await asyncio.sleep(0.2)
        assert begun == 2, "the line went nowhere (no speech service), so the next quiet still came"
        c.detach_car_socket()
    _run(main())


def test_a_line_the_car_could_not_play_at_all_still_ends_in_a_quiet(car):
    et, c, _rows = car

    async def main():
        c.attach_car_socket("conn-car")
        et.note_car_turn_dispatch("conn-car", will_tts=True, correlation_id="corr-1")
        et.note_device_playback("conn-car", ok=False, correlation_id="corr-1", chunk_index=0, chunk_total=1)
        assert c._timer is None, "nothing was heard, so not at once"
        await asyncio.sleep(0.15)
        assert c._timer is not None
    _run(main())


# --------------------------------------------------------------------------
# Several car sockets under one lease: one stays open for the clock, and each
# press of Talk opens one until its answer has played.
# --------------------------------------------------------------------------


def test_a_talk_socket_that_closes_gives_the_clock_back_with_its_quiet(car, monkeypatch):
    et, c, rows = car
    monkeypatch.setattr(et, "_car_sockets", {})

    async def main():
        et.register_car_socket("clock", lease_id="lease-1")
        et.register_car_socket("press", lease_id="lease-1")
        et.note_user_turn("press")
        et.note_car_turn_dispatch("press", True, correlation_id="answer")
        et.note_device_playback("press", ok=True, correlation_id="answer", chunk_index=0, chunk_total=1)
        quiet = c._timer
        assert quiet is not None
        et.drop_car_socket("press")
        assert c.armed_connection == "clock" and c._timer is quiet, "the quiet after her answer runs on"
        et.drop_car_socket("clock")
        assert c.armed_connection is None and c._timer is None, "the last socket takes the clock with it"
    _run(main())


def test_a_socket_that_closes_leaves_the_other_reply_alone(car, monkeypatch):
    et, c, rows = car
    monkeypatch.setattr(et, "_car_sockets", {})

    async def main():
        for cid in ("first", "second"):
            et.register_car_socket(cid, lease_id="lease-1")
        et.note_car_turn_dispatch("first", True, correlation_id="answer-1")
        et.note_car_turn_dispatch("second", True, correlation_id="answer-2")
        et.drop_car_socket("first")
        assert c.armed_connection == "second", "the clock was not the first one's to take"
        assert [r["correlation_id"] for r in _unresolved(rows)] == ["answer-1"]
        et.note_device_playback("second", ok=True, correlation_id="answer-2", chunk_index=0, chunk_total=1)
        assert [kw["correlation_id"] for d, kw in rows.rows if d == "playback_line_complete"] == ["answer-2"]
        et.drop_car_socket("second")
        assert len(_unresolved(rows)) == 1
    _run(main())


def test_a_press_that_hub_refuses_does_not_end_the_quiet(car, monkeypatch):
    et, c, rows = car
    monkeypatch.setattr(et, "_car_sockets", {})

    async def main():
        et.register_car_socket("clock", lease_id="lease-1")
        et.note_device_playback("clock", ok=True, correlation_id="line", chunk_index=0, chunk_total=1)
        quiet = c._timer
        et.register_car_socket("press", lease_id="lease-1")
        et.note_user_turn("press", opens_turn=False)    # its hello
        et.drop_car_socket("press")
        assert quiet is not None and c._timer is quiet and c.armed_connection == "clock"
    _run(main())


def test_the_quiet_after_her_answer_starts_whichever_socket_holds_the_clock(car, monkeypatch):
    et, c, rows = car
    monkeypatch.setattr(et, "_car_sockets", {})

    async def main():
        et.register_car_socket("press", lease_id="lease-1")
        et.note_user_turn("press")
        et.register_car_socket("clock", lease_id="lease-1")    # it connected again during her turn
        et.note_turns_over("clock")
        assert c._timer is None, "that socket is idle; her turn on the other one is not over"
        et.note_car_turn_dispatch("press", True, correlation_id="answer")
        et.note_turns_over("press")
        et.note_device_playback("press", ok=True, correlation_id="answer", chunk_index=0, chunk_total=1)
        et.drop_car_socket("press")
        assert c._timer is not None and c.armed_connection == "clock"
    _run(main())


def test_no_clock_line_while_an_answer_plays_on_another_socket(car, monkeypatch):
    et, c, rows = car
    monkeypatch.setattr(et, "_car_sockets", {})
    c._lease_state = lambda: _State(_Sess())

    async def main():
        for cid in ("first", "second"):
            et.register_car_socket(cid, lease_id="lease-1")
        et.note_car_turn_dispatch("first", True, correlation_id="long-answer")
        await c._tick()
        assert rows.rows[-1][0] == "skipped_turn_running" and c._timer is not None, "asked again after the next quiet"
    _run(main())
