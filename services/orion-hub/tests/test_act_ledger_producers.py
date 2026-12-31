"""Hub act-ledger producers (rung 2): chat reply `say`, outreach `say`/`ask`, reading `look`.

Every act carries a non-empty expectation with a data-derived horizon, is a valid
act grammar event, and publishing it never raises into the doing it records.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from orion.grammar.acts import JUNIPER_REPLY_HORIZON_SEC
from orion.schemas.grammar import GrammarEventV1

from scripts import act_emit


class _Bus:
    def __init__(self):
        self.sent = []

    async def publish(self, channel, envelope):
        self.sent.append((channel, envelope))

    def events(self):
        return [GrammarEventV1.model_validate(e.payload) for ch, e in self.sent if ch == "orion:grammar:event"]


class _BrokenBus:
    async def publish(self, *a, **k):
        raise RuntimeError("bus down")


@pytest.fixture(autouse=True)
def _flag_on(monkeypatch):
    from scripts.settings import settings

    monkeypatch.setattr(settings, "HUB_ACT_LEDGER_ENABLED", True, raising=False)


# -- chat reply ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_chat_reply_opens_a_say_act_expecting_juniper():
    from orion.hub.turn_orchestrator import _publish_reply_say_act

    bus = _Bus()
    assert await _publish_reply_say_act(bus, correlation_id="7d3c6f8e-1111-4222-8333-444455556666",
                                        session_id="s1", source_label="hub_orion", prompt="hi", turn_origin=None, client_meta=None)
    (ev,) = bus.events()
    assert ev.event_kind == "act_opened" and ev.correlation_id == "7d3c6f8e-1111-4222-8333-444455556666"
    act = ev.act
    assert (act.verb, act.actor, act.object_ref) == ("say", "hub.chat_reply", "juniper")
    assert act.expect.signal_id == "juniper_replied" and act.expect.horizon_sec == JUNIPER_REPLY_HORIZON_SEC
    assert "median time" in act.expect.basis and "turn start" in act.expect.basis


@pytest.mark.asyncio
@pytest.mark.parametrize("source_label,turn_origin,client_meta", [
    ("aitown", None, None),
    ("retro_guest", None, None),
    ("hub_orion", "car_clock", None),
    ("hub_orion", None, {"unsolicited": True}),
    ("hub_orion", None, {"unsolicited": "true"}),
])
async def test_chat_reply_skips_non_juniper_turns(source_label, turn_origin, client_meta):
    from orion.hub.turn_orchestrator import _publish_reply_say_act

    bus = _Bus()
    assert not await _publish_reply_say_act(bus, correlation_id="c", session_id=None,
                                            source_label=source_label, prompt="hi", turn_origin=turn_origin,
                                            client_meta=client_meta)
    assert bus.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker,opens", [("juniper", True), ("unknown", False), ("orion", False)])
async def test_the_bet_that_juniper_will_reply_needs_a_turn_she_spoke(monkeypatch, speaker, opens):
    """No door says anybody else yet, so what the door says is replaced here."""
    from orion.hub import turn_orchestrator as t
    from orion.schemas.said import SaidV1

    monkeypatch.setattr(t, "said_at_door", lambda **_kw: SaidV1(speaker=speaker, speaker_basis="none", door="hub"))
    assert await t._publish_reply_say_act(_Bus(), correlation_id="c", session_id="s1", source_label="hub_orion", prompt="hi",
                                          turn_origin=None, client_meta=None) is opens


@pytest.mark.asyncio
async def test_chat_reply_flag_off_and_bus_failure(monkeypatch):
    from orion.hub.turn_orchestrator import _publish_reply_say_act
    from scripts.settings import settings

    assert not await _publish_reply_say_act(_BrokenBus(), correlation_id="c", session_id=None,
                                            source_label="hub_orion", prompt="hi", turn_origin=None, client_meta=None)
    monkeypatch.setattr(settings, "HUB_ACT_LEDGER_ENABLED", False, raising=False)
    bus = _Bus()
    assert not await _publish_reply_say_act(bus, correlation_id="c", session_id=None,
                                            source_label="hub_orion", prompt="hi", turn_origin=None, client_meta=None)
    assert bus.sent == []


# -- outreach -----------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("text,verb", [("Want to look at this together?", "ask"), ("I painted the rain.", "say")])
async def test_outreach_act_verb_and_expectation(text, verb):
    bus = _Bus()
    assert await act_emit.publish_outreach_act(bus, text=text, message_id="m1", correlation_id="c1",
                                               session_id="s1", source_tag="curiosity")
    (ev,) = bus.events()
    assert ev.act.verb == verb and ev.act.actor == "hub.outreach"
    assert ev.act.expect.signal_id == "juniper_replied"
    assert ev.act.expect.horizon_sec == act_emit.OUTREACH_REPLY_HORIZON_SEC
    assert ev.act.test_before == "outreach:curiosity"


@pytest.mark.asyncio
async def test_outreach_act_never_raises():
    assert not await act_emit.publish_outreach_act(_BrokenBus(), text="x", message_id="m", correlation_id="c",
                                                   session_id=None, source_tag=None)


# -- reading ------------------------------------------------------------------

def _seed():
    return SimpleNamespace(seed_id="seed-9", url="https://example.org/a",
                           request=SimpleNamespace(request_id="req-9"))


@pytest.mark.asyncio
async def test_read_look_act_open_and_close_share_identity():
    bus = _Bus()
    await act_emit.publish_read_opened(bus, _seed())
    await act_emit.publish_read_closed(bus, _seed(), produced=False, note="no_read_evidence")
    opened, closed = bus.events()
    assert opened.act.act_id == closed.act.act_id
    # hub.world_pulse_read is NOT listed in config/grammar/output_used_families.yaml (Patch 1b): its only experience,
    # reading_turn, exists only after the act closes, so an output_used read could never be credited.
    assert opened.act.verb == "look" and opened.act.expect.signal_id == "artifact_produced"
    assert opened.act.expect.horizon_sec == act_emit.READ_HORIZON_SEC and opened.act.expect.basis == act_emit.READ_BASIS
    assert opened.act.object_ref == "https://example.org/a"
    assert closed.act.outcome.value == 0.0 and closed.act.outcome.note == "no_read_evidence"


class _LedgerConn:
    """The two lookups of read_parent_act_id over an in-memory ledger and seed table."""

    def __init__(self, acts=(), seeds=None):
        self.acts, self.seeds = set(acts), seeds or {}

    async def fetchval(self, sql, arg):
        if "world_pulse_read_seed" in sql:
            return self.seeds.get(arg)
        return next((a for a in arg if a in self.acts), None)


def _asked_seed(**request):
    from orion.schemas.reading import ReadingRequestedV1
    from orion.schemas.world_pulse_read import WorldPulseReadSeedV1

    req = ReadingRequestedV1(url="https://example.org/a", **request)
    return WorldPulseReadSeedV1(seed_id=f"reading:{req.request_id}", kind="reading", run_id="r", url=str(req.url),
                                request=req)


@pytest.mark.asyncio
async def test_a_read_names_the_act_that_asked_for_it():
    """Issue #5590: the curiosity run, or the earlier read, and only when the ledger holds that act."""
    from uuid import uuid4

    from orion.grammar.durable_run_acts import durable_run_act_id

    asked = _asked_seed(requested_by="orion", invocation_context="curiosity", parent_run_id="run-1")
    for line in ("curiosity_investigate", "self_inquiry"):
        run_act = durable_run_act_id(line, "run-1")
        assert await act_emit.read_parent_act_id(_LedgerConn({run_act}), asked) == run_act
    assert await act_emit.read_parent_act_id(_LedgerConn(), asked) is None, "an urgent run opened no act"

    # A read that another read led to names that read, not the run behind both.
    first = uuid4()
    follow = _asked_seed(requested_by="orion", invocation_context="curiosity", parent_run_id="run-1",
                         parent_request_id=first)
    first_act = act_emit._read_act(SimpleNamespace(seed_id=f"reading:{first}")).act_id
    ledger = _LedgerConn({first_act, run_act}, {first: f"reading:{first}"})
    assert await act_emit.read_parent_act_id(ledger, follow) == first_act

    # A chat's correlation id in parent_run_id is not a run.
    chat = _asked_seed(requested_by="juniper", invocation_context="unified_chat", parent_run_id="run-1")
    assert await act_emit.read_parent_act_id(_LedgerConn({run_act}), chat) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("db_up", [True, False])
async def test_the_read_act_opens_with_its_parent_and_still_opens_when_the_lookup_fails(db_up):
    from orion.grammar.durable_run_acts import durable_run_act_id
    from scripts import world_pulse_read_pipeline as pipe

    run_act = durable_run_act_id("curiosity_investigate", "run-1")
    seed = _asked_seed(requested_by="orion", invocation_context="curiosity", parent_run_id="run-1")
    obj = pipe.WorldPulseReadPipeline.__new__(pipe.WorldPulseReadPipeline)
    obj._bus = _Bus()

    async def with_conn(fn):
        if not db_up:
            raise RuntimeError("db down")
        return await fn(_LedgerConn({run_act}))

    obj._with_conn = with_conn
    obj._note_read_state(seed.seed_id, {"work_started": True, "history": [
        {"event": "run.started", "generated_at": "2026-10-16T15:00:00Z"}]})
    await obj._open_read_act(seed)
    (opened,) = obj._bus.events()
    assert opened.act.parent_act_id == (run_act if db_up else None)


@pytest.mark.asyncio
async def test_read_failure_closes_only_when_no_retry_is_scheduled(monkeypatch):
    from scripts import world_pulse_read_pipeline as pipe

    obj = pipe.WorldPulseReadPipeline.__new__(pipe.WorldPulseReadPipeline)
    obj._bus = _Bus()
    started = {"work_started": True, "history": [{"event": "run.started", "generated_at": "2026-10-16T15:00:00Z"}]}

    async def open_act():
        obj._note_read_state("seed-9", started)
        await obj._open_read_act(_seed())

    await open_act()
    await obj._read_act_failed(_seed(), SimpleNamespace(retry_scheduled=True), "transient")
    assert [e.event_kind for e in obj._bus.events()] == ["act_opened"], "a retried seed keeps its act open"
    await obj._read_act_failed(_seed(), SimpleNamespace(retry_scheduled=False), "no_read_evidence")
    await open_act()
    await obj._read_act_failed(_seed(), None, "empty_generation")
    closes = [e.act.outcome.value for e in obj._bus.events() if e.event_kind == "act_closed"]
    assert closes == [0.0, 0.0]
    # A close for a read this process never opened (work never started) publishes nothing.
    await obj._read_act_failed(_seed(), None, "turn_deferred:reading_admission:deadline")
    assert len(obj._bus.events()) == 4


def test_read_act_opens_only_after_refusal_checks():
    import inspect

    from scripts import world_pulse_read_pipeline as pipe

    src = inspect.getsource(pipe.WorldPulseReadPipeline._read_claimed)
    opened = src.index("self._open_read_act(seed)")
    for refusal in ("bad_url", "skipped_index_url", "skipped_reader_blocked"):
        assert src.index(refusal) < opened, refusal
    assert src.index("_close_read_act(seed, produced=True") > src.index('"stage1_completed"')


@pytest.mark.asyncio
async def test_solicited_delivery_is_not_an_outreach_act(monkeypatch):
    from scripts import act_emit as emit
    from scripts.endogenous_outreach import EndogenousOutreach

    calls = []

    async def fake(bus, **kw):
        calls.append(kw)
        return True

    monkeypatch.setattr(emit, "publish_outreach_act", fake)
    eo = EndogenousOutreach.__new__(EndogenousOutreach)
    eo._bus = _Bus()
    eo._push_to_sockets = lambda **kw: None

    async def _noop(**kw):
        return None

    eo._publish_history = _noop
    eo._publish_notification = _noop
    await eo._deliver(text="hi?", session_id="s", correlation_id="c", unsolicited=False)
    assert calls == []
    await eo._deliver(text="hi?", session_id="s", correlation_id="c", unsolicited=True)
    assert len(calls) == 1


def test_flag_ships_on():
    from app.settings import Settings

    assert Settings.model_fields["HUB_ACT_LEDGER_ENABLED"].default is True


def test_unlisted_retro_acts_keep_their_own_bet():
    # act consequence bets, Patch 1b: per actor, from config/grammar/output_used_families.yaml.
    # hub.retro_watch was unlisted in Orion's review round 3 (waits on #4317): its look keeps artifact_produced.
    look = act_emit._look_act("want-1", "S1")
    assert look.actor == "hub.retro_watch" and look.expect.signal_id == "artifact_produced"
    assert look.expect.horizon_sec == act_emit.LOOK_HORIZON_SEC and look.expect.basis == act_emit.LOOK_BASIS
    # hub.retro_leisure is not listed on day one (0 credited uses in 14 d to 2026-12-02): unchanged.
    play = act_emit._play_act("d-1", "sess-1")
    assert play.expect.signal_id == "artifact_produced" and play.expect.horizon_sec == act_emit.PLAY_HORIZON_SEC
    assert play.expect.basis == act_emit.PLAY_BASIS
    coplay = act_emit._coplay_act("k-1", None)
    assert coplay.expect.signal_id == "artifact_produced" and coplay.expect.horizon_sec == act_emit.COPLAY_HORIZON_SEC
    # A line said to a guest keeps artifact_produced; said to Juniper keeps juniper_replied.
    assert act_emit._line_act("l-1", "S1").expect.signal_id == "artifact_produced"
    assert act_emit._line_act("l-1", "S1", juniper=True).expect.signal_id == "juniper_replied"
