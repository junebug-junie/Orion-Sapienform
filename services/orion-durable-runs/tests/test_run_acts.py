"""Body economy A5: want-family durable runs open an act at their first grant and close it at terminal.

Two lanes:
* pure (no database): the family map, the event shapes, the V1-only cost, horizons, the gates;
* real Postgres + the real in-process GPU pool (ORION_ADMISSION_TEST_DSN, as the other admission
  tests): open once and close once per terminal status, a resume and a re-grant never re-open, and
  the act's correlation_id is the turn_correlation_id the run's hold lease carries.
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from app import run_acts
from app.run_acts import FAMILIES, RunActEmitter, closed_event, opened_event, run_act_family
from orion.grammar.acts import stable_act_id
from orion.schemas.grammar import ActCostV1, GrammarEventV1

T0 = datetime(2026, 10, 23, 12, 0, tzinfo=timezone.utc)


def _state(workflow="curiosity.investigate", line="investigate", **extra):
    brief = {"prompt": "p", "session_id": "orion_curiosity", "line": line}
    brief.update(extra.pop("brief", {}))
    return {"run_id": "run-1", "correlation_id": "6f1e2a3b-0000-4000-8000-000000000001", "workflow": workflow,
            "brief": brief, "admission": extra.pop("admission", {"deadline_at": None}), **extra}


# --- pure lane -----------------------------------------------------------------------------------

def test_workflow_strings_match_the_runtime():
    from app.admission_runtime import DEFAULT_WORKFLOW, SELF_SENSE_WORKFLOW

    assert run_acts.CURIOSITY_WORKFLOW == DEFAULT_WORKFLOW
    assert run_acts.SELF_SENSE_WORKFLOW == SELF_SENSE_WORKFLOW


@pytest.mark.parametrize("workflow,line,actor,verb", [
    ("curiosity.investigate", "investigate", "durable.curiosity_investigate", "infer"),
    ("curiosity.investigate", None, "durable.curiosity_investigate", "infer"),
    ("curiosity.investigate", "self_inquiry", "durable.self_inquiry", "ask"),
    ("self_sense_eval", "self_sense_eval", "durable.self_sense_eval", "sense"),
    ("journal.compose", None, "durable.journal_compose", "make"),
    ("pr.field_note", None, "durable.pr_field_note", "make"),   # PR field notes Patch 2
    ("reminiscence.episode", None, "durable.reminiscence", "make"),   # daily reminiscence Patch 2
    ("consult.orion_turn", None, "durable.consult_orion_turn", "ask"),   # consult turns, tier 2 (2026-11-12)
    ("session_roundup.orion_turn", None, "durable.session_roundup", "ask"),   # session threads (2026-11-15)
    ("pursuit.turn", None, "durable.pursuit", "make"),   # the next turn of a pursuit (2026-12-26)
])
def test_want_families_map_to_their_fixed_verb(workflow, line, actor, verb):
    family = run_act_family(_state(workflow, line))
    assert (family.actor, family.verb) == (actor, verb)


@pytest.mark.parametrize("source, actor", [
    ("letter_chore", "durable.letter_chore"), ("chore", "durable.intention"), ("turn_promise", "durable.intention")])
def test_a_letter_fix_is_its_own_family_and_every_carry_names_primes_act(source, actor):
    state = _state("intention.carry", None, brief={"source": source, "prime_act_id": "act_take_on"})
    family = run_act_family(state)
    assert (family.actor, family.verb) == (actor, "make")
    act = opened_event(family, state, opened_at=T0, grant_entry_id="g").act
    assert act.parent_act_id == "act_take_on"
    # Weight honesty: the run act is 1 whenever the run completes. The verdict lives on Prime's act.
    assert closed_event(family, state, status="completed", opened_at=T0, grant_entry_id="g",
                        closed_at=T0).act.outcome.value == 1.0


@pytest.mark.parametrize("state", [
    _state(brief={"urgent": {"subject": "cabinet_ac", "trigger": "cooling"}}),   # incident reflex
    _state("reading.turn", None), _state("reverie.visual", None), _state("dream.carry", None),
    _state("memory.episode_distill", None), _state("curiosity.compaction", None),
    _state("compactor.digest", None), _state("orion_day.letter", None),
    _state("pr.review_brief", None),
    _state("curiosity.investigate", "some_new_line"),
])
def test_non_want_runs_have_no_family(state):
    assert run_act_family(state) is None


def test_open_and_close_events_carry_identity_correlation_and_v1_cost_only():
    family = FAMILIES["curiosity_investigate"]
    state = _state()
    opened = opened_event(family, state, opened_at=T0, grant_entry_id="granted:L1:1")
    closed = closed_event(family, state, status="completed", opened_at=T0, grant_entry_id="granted:L1:1",
                          closed_at=T0 + timedelta(seconds=1234.5))
    for event in (opened, closed):
        GrammarEventV1.model_validate(event.model_dump(mode="json"))   # round-trips the bus shape
        assert event.provenance.source_service == "orion-durable-runs"
        assert event.correlation_id == state["correlation_id"]
        assert event.session_id == "orion_curiosity"
        assert event.trace_id == f"act:{stable_act_id('durable.curiosity_investigate', 'infer', 'run-1')}"
        assert event.act.expect.signal_id == "artifact_produced"
        assert event.act.expect.horizon_sec == 86400.0
        assert event.act.test_before == "gpu_pool_grant:granted:L1:1"
    assert opened.event_kind == "act_opened" and opened.observed_at == T0 and opened.act.outcome is None
    assert closed.event_kind == "act_closed"
    assert closed.act.outcome.value == 1.0 and closed.act.outcome.source == "producer"
    assert type(closed.act.cost) is ActCostV1                       # never an ActCostV2 on the bus
    assert closed.act.cost.model_dump() == {"seconds": 1234.5, "gpu_seconds": None, "tokens": None, "watts": None}


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_a_non_completed_terminal_closes_at_zero_with_the_reason(status):
    state = _state(last_error="gpu_pool_unavailable:deadline")
    event = closed_event(FAMILIES["self_inquiry"], state, status=status, opened_at=T0, grant_entry_id="g",
                         closed_at=T0 + timedelta(seconds=5))
    assert event.act.outcome.value == 0.0
    assert event.act.outcome.note == f"{status}: gpu_pool_unavailable:deadline"


@pytest.mark.parametrize("status,last_error,ran", [
    # #4125: the run's own structured terminal state says it could not run -> ran False on the close.
    ("cancelled", None, False),
    ("failed", "workflow_deadline", False),
    ("failed", "retry_skipped_insufficient_time: RpcPublishedToNobody: no listener", False),
    ("failed", "HarnessTurnNotRun: harness_step_failed:turn:rpc:RpcNoListener", False),
    ("failed", "LeaseUnavailable: deadline", False),
    # Anything else is not said (None): today's behaviour, the miss is surprisal. A turn that ran and missed is a miss.
    ("failed", "HarnessStepFailed: field_note_no_receipt:#4066:'[Cut short - not a finished answer.]'", None),
    ("failed", "HarnessStepFailed: harness_step_failed:turn:empty_generation", None),
    ("failed", "retry_skipped_insufficient_time: ValueError: bad model output", None),
    ("failed", "retry_skipped_insufficient_time: HarnessStepFailed: harness_step_failed:turn:rpc:TimeoutError", None),
    ("failed", "deterministic: ValueError: bad brief", None),
    ("failed", "gpu_pool_unavailable:deadline", None),
    ("completed", None, None),
])
def test_close_says_ran_false_only_from_the_runs_terminal_state(status, last_error, ran):
    state = _state(last_error=last_error) if last_error else _state()
    event = closed_event(FAMILIES["self_inquiry"], state, status=status, opened_at=T0, grant_entry_id="g",
                         closed_at=T0 + timedelta(seconds=5))
    assert event.act.outcome.ran is ran
    assert run_acts.run_could_not_run(status, last_error) is (ran is False)


@pytest.mark.parametrize("error,not_run", [
    ("rpc:RpcNoListener", True), ("rpc:RpcPublishedToNobody", True), ("no_bus", True),
    ("rpc:TimeoutError", False), ("fcc_timeout", False), (None, False),
    # Hub refused a durable chat turn before running it (issue #5683).
    ("chat_durable_disabled", True), ("chat_run_not_running", True), ("chat_message_unknown", True),
    ("chat_message_given_to_live", True), ("chat_message_other_session", True),
    ("chat_message_claim_expired", True), ("chat_message_path_unreadable", True), ("chat_message_closed", True),
])
def test_a_turn_that_never_reached_hub_raises_the_not_run_class(error, not_run):
    # #4125: the class (not the message) carries "never ran", from the runner's own error code.
    from app.harness_step import HarnessStepFailed, HarnessTurnNotRun, run_harness_step
    from orion.schemas.durable_run import CuriosityTurnResultV1

    async def run_turn(req):
        return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, ok=error is None,
                                     error=error, text="")

    state = {"run_id": "run-1", "attempt": 0}
    with pytest.raises(HarnessStepFailed) as info:
        asyncio.run(run_harness_step(run_turn, state, step_key="turn", prompt="p", correlation_id="c-1",
                                     timeout_sec=5.0, source_tag="t", session_id="s"))
    assert isinstance(info.value, HarnessTurnNotRun) is not_run
    # As failed_attempt writes it: "deterministic: " in front when no retry can help.
    from app.admitted_graph import is_deterministic
    for_good = error in {"chat_message_unknown", "chat_message_given_to_live", "chat_message_other_session",
                         "chat_message_claim_expired", "chat_message_closed", "chat_run_not_running", "chat_durable_disabled"}
    assert is_deterministic(info.value) is for_good
    prefix = "deterministic: " if for_good else ""
    assert run_acts.run_could_not_run("failed", f"{prefix}{type(info.value).__name__}: {info.value}") is not_run


def test_a_deadline_after_a_failed_attempt_is_not_said():
    # The attempt that failed before the deadline may have run; its error is gone, so the close says nothing.
    state = _state(last_error="workflow_deadline", attempt=2)
    event = closed_event(FAMILIES["self_inquiry"], state, status="failed", opened_at=T0, grant_entry_id="g",
                         closed_at=T0 + timedelta(seconds=5))
    assert event.act.outcome.ran is None and event.act.outcome.value == 0.0


def test_a_run_deadline_later_than_the_family_horizon_extends_it():
    deadline = T0 + timedelta(hours=18)
    state = _state("journal.compose", None, admission={"deadline_at": deadline.isoformat().replace("+00:00", "Z")})
    act = opened_event(FAMILIES["journal_compose"], state, opened_at=T0, grant_entry_id="g").act
    assert act.expect.horizon_sec == 18 * 3600 + run_acts.DEADLINE_HORIZON_MARGIN_SEC
    # A deadline sooner than the family horizon never shortens it.
    state = _state(admission={"deadline_at": (T0 + timedelta(minutes=20)).isoformat()})
    assert opened_event(FAMILIES["curiosity_investigate"], state, opened_at=T0, grant_entry_id="g").act.expect.horizon_sec == 86400.0


class _Store:
    def __init__(self, first=None):
        self.first = first

    async def first_event(self, run_id, event):
        assert event == "run.resource_granted"
        return self.first


def _emitter(store, *, enabled=True, sent=None):
    sent = [] if sent is None else sent

    async def publish(channel, kind, model, corr):
        sent.append((channel, kind, model, corr))
        return True
    return RunActEmitter(enabled=enabled, store=store, publish=publish, corr_for=lambda c: c,
                         now=lambda: T0 + timedelta(seconds=60)), sent


def test_emitter_opens_only_on_the_call_that_inserted_the_first_grant():
    store = _Store(("granted:L1:1", T0))
    emitter, sent = _emitter(store)
    inserted = {"entry_id": "granted:L1:1", "generated_at": T0.isoformat()}
    reread = {"entry_id": "granted:L1:1", "generated_at": (T0 + timedelta(seconds=9)).isoformat()}  # DO NOTHING
    regrant = {"entry_id": "granted:L1:2", "generated_at": (T0 + timedelta(seconds=99)).isoformat()}
    assert asyncio.run(emitter.on_grant(_state(), reread)) is False
    assert asyncio.run(emitter.on_grant(_state(), regrant)) is False
    assert asyncio.run(emitter.on_grant(_state(), inserted)) is True
    assert asyncio.run(emitter.on_grant(_state(), inserted)) is False   # same process: once
    [(channel, kind, event, corr)] = sent
    assert (channel, kind) == ("orion:grammar:event", "grammar.event.v1")
    assert event.event_kind == "act_opened" and corr == _state()["correlation_id"]


def test_emitter_closes_only_runs_that_were_granted_and_only_on_a_real_terminal():
    emitter, sent = _emitter(_Store(None))
    assert asyncio.run(emitter.on_terminal(_state(), "failed")) is False        # refused before any grant
    emitter, sent = _emitter(_Store(("granted:L1:1", T0)))
    assert asyncio.run(emitter.on_terminal(_state(), None)) is False            # paused: not terminal
    assert asyncio.run(emitter.on_terminal(_state(), "completed")) is True
    [(_, _, event, _)] = sent
    assert event.act.outcome.value == 1.0 and event.act.cost.seconds == 60.0


@pytest.mark.parametrize("workflow,line,started,ran", [("pursuit.turn", None, True, None), ("pursuit.turn", None, False, False),
                                                       ("curiosity.investigate", "investigate", True, False)])
def test_a_pursuits_turn_stopped_halfway_does_not_say_it_could_not_run(workflow, line, started, ran):
    """It ran: its trail has the steps. One stopped before it began did not, and no other family changes."""
    class Store:
        async def first_event(self, run_id, event):
            return ("granted:L1:1", T0) if event == "run.resource_granted" else ("started", T0) if started and event == "run.started" else None
    emitter, sent = _emitter(Store())
    assert asyncio.run(emitter.on_terminal(_state(workflow, line, last_error=None), "cancelled")) is True
    [(_, _, event, _)] = sent
    assert event.act.outcome.value == 0.0 and event.act.outcome.ran is ran and event.act.outcome.note.startswith("cancelled")


def test_emitter_off_publishes_nothing_and_never_raises():
    emitter, sent = _emitter(_Store(("g", T0)), enabled=False)
    assert asyncio.run(emitter.on_grant(_state(), {"entry_id": "g", "generated_at": T0.isoformat()})) is False
    assert asyncio.run(emitter.on_terminal(_state(), "completed")) is False
    assert sent == []

    class Broken:
        async def first_event(self, *a):
            raise RuntimeError("db down")
    emitter, sent = _emitter(Broken())
    assert asyncio.run(emitter.on_grant(_state(), {"entry_id": "g", "generated_at": T0.isoformat()})) is False
    assert asyncio.run(emitter.on_terminal(_state(), "completed")) is False


def test_flag_ships_on():
    from app.settings import Settings

    assert Settings.model_fields["durable_act_emit_enabled"].default is True
    example = (Path(__file__).resolve().parents[1] / ".env_example").read_text()
    assert "\nORION_DURABLE_ACT_EMIT_ENABLED=true\n" in example


# --- real Postgres + real pool lane --------------------------------------------------------------

from test_admission_runtime_postgres import DSN, Runner, request, runtime, until, with_database  # noqa: E402
from pool_fixture import CFG, InProcessPool  # noqa: E402
from orion.schemas.durable_run import CuriosityTurnResultV1  # noqa: E402
from app.graph import Deps  # noqa: E402

pg = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")


def acts(rt, run_id=None):
    out = [m for k, m in rt.runner.events if k == "grammar.event.v1"]
    return [e for e in out if run_id is None or e.act.object_ref == f"durable_run:{run_id}"]


def _req(run_id, line="investigate", **admission):
    req = request(run_id, **admission)
    return req.model_copy(update={"brief": req.brief.model_copy(update={"line": line})})


@pg
@pytest.mark.parametrize("line,actor,verb", [("investigate", "durable.curiosity_investigate", "infer"),
                                              ("self_inquiry", "durable.self_inquiry", "ask")])
def test_completed_run_opens_once_closes_once_and_joins_its_hold_lease(line, actor, verb):
    async def scenario(pool, saver, store):
        gpu = await InProcessPool().boot()
        rt = runtime(pool, saver, store, gpu=gpu)
        req = _req("act-done-"+line, line)
        await rt.submit(req)
        await rt._drive(await store.get_run(req.run_id))
        assert (await store.get_run(req.run_id))["terminal"] == "completed"
        await rt.reconcile()     # a later tick re-reads nothing new
        opened, closed = acts(rt)
        assert [opened.event_kind, closed.event_kind] == ["act_opened", "act_closed"]
        assert (opened.act.actor, opened.act.verb) == (actor, verb)
        assert opened.act.act_id == closed.act.act_id == stable_act_id(actor, verb, req.run_id)
        assert closed.act.outcome.value == 1.0 and closed.act.cost.seconds >= 0
        first = await store.first_event(req.run_id, "run.resource_granted")
        assert opened.observed_at == first[1]                       # opened at the first grant
        # The act-ledger GPU cost fill joins grammar_acts.correlation_id to the hold's lease.
        [hold] = gpu.leases(holder=f"durable-runs:{req.run_id}")
        assert hold["turn_correlation_id"] == req.correlation_id == opened.correlation_id == closed.correlation_id
        await rt.close()
    asyncio.run(with_database(scenario))


@pg
def test_cancelled_while_running_closes_at_zero_once():
    async def scenario(pool, saver, store):
        gpu = await InProcessPool().boot()
        block = asyncio.Event()
        rt = runtime(pool, saver, store, block, gpu=gpu)
        req = _req("act-cancel")
        await rt.submit(req)
        await rt.reconcile()
        await until(lambda: rt.runner.calls)
        await rt.control(req.run_id, "cancel")
        await rt._drive(await store.get_run(req.run_id))
        await rt._drive(await store.get_run(req.run_id))   # a terminal run is not driven again
        assert (await store.get_run(req.run_id))["terminal"] == "cancelled"
        assert [e.event_kind for e in acts(rt)] == ["act_opened", "act_closed"]
        closed = acts(rt)[1]
        assert closed.act.outcome.value == 0.0 and closed.act.outcome.note.startswith("cancelled")
        await rt.close()
    asyncio.run(with_database(scenario))


@pg
def test_failed_after_work_closes_at_zero_once(monkeypatch):
    real = Runner._curiosity_deps

    def failing(self):
        deps = real(self)

        async def turn(req):
            self.calls.append(req)
            return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, ok=False,
                                         error="hub_turn_failed")
        return Deps(turn, deps.read_turn_result, deps.publish_attention_row, deps.publish_journal)
    monkeypatch.setattr(Runner, "_curiosity_deps", failing)

    async def scenario(pool, saver, store):
        gpu = await InProcessPool().boot()
        rt = runtime(pool, saver, store, gpu=gpu, DURABLE_RUNS_RETRY_MAX_ATTEMPTS=1)
        req = _req("act-fail")
        await rt.submit(req)
        for _ in range(4):
            await rt._drive(await store.get_run(req.run_id))
            if (await store.get_run(req.run_id))["terminal"]:
                break
        assert (await store.get_run(req.run_id))["terminal"] == "failed"
        assert [e.event_kind for e in acts(rt)] == ["act_opened", "act_closed"]
        assert acts(rt)[1].act.outcome.value == 0.0
        assert acts(rt)[1].act.outcome.note.startswith("failed")
        await rt.close()
    asyncio.run(with_database(scenario))


@pg
def test_refused_before_any_grant_opens_and_closes_nothing():
    async def scenario(pool, saver, store):
        gpu = await InProcessPool().boot()
        rt = runtime(pool, saver, store, gpu=gpu)
        req = request("act-refused", preferred_lane="no-such-route", resource="llm.route.no-such-route")
        await rt.submit(req)
        await rt._drive(await store.get_run(req.run_id))
        assert (await store.get_run(req.run_id))["terminal"] == "failed"
        assert acts(rt) == []
        await rt.close()
    asyncio.run(with_database(scenario))


@pg
def test_restart_mid_turn_does_not_reopen_and_closes_once():
    async def scenario(pool, saver, store):
        gpu = await InProcessPool().boot()
        block = asyncio.Event()
        dead = runtime(pool, saver, store, block, gpu=gpu)
        req = _req("act-restart")
        await dead.submit(req)
        driver = asyncio.create_task(dead._drive(await store.get_run(req.run_id)))
        await until(lambda: dead.runner.calls)

        async def crashed(*args, **kwargs):
            return None
        dead._cancel_harness = crashed
        driver.cancel()
        await asyncio.gather(driver, return_exceptions=True)
        assert [e.event_kind for e in acts(dead)] == ["act_opened"]

        block.set()
        alive = runtime(pool, saver, store, gpu=gpu)
        await alive._drive(await store.get_run(req.run_id))
        assert (await store.get_run(req.run_id))["terminal"] == "completed"
        assert [e.event_kind for e in acts(alive)] == ["act_closed"]   # the resume re-reads the grant, no re-open
        assert acts(alive)[0].act.act_id == acts(dead)[0].act.act_id
        await alive.close()
    asyncio.run(with_database(scenario))


@pg
def test_lost_hold_regrant_does_not_reopen():
    async def scenario(pool, saver, store):
        gpu = await InProcessPool().boot()
        block = asyncio.Event()
        rt = runtime(pool, saver, store, block, gpu=gpu)
        req = _req("act-regrant")
        await rt.submit(req)
        driver = asyncio.create_task(rt._drive(await store.get_run(req.run_id)))
        await until(lambda: rt.runner.calls)
        await gpu.later(CFG.defaults.hold_lease_ttl_sec + 1)
        await asyncio.wait_for(driver, 5)
        block.set()
        await gpu.later(60)
        await rt.on_pool_event({"holder": f"durable-runs:{req.run_id}", "event": "granted"})
        await rt._drive(await store.get_run(req.run_id))
        await rt._drive(await store.get_run(req.run_id))
        assert (await store.get_run(req.run_id))["terminal"] == "completed"
        grants = [e for e in await store.history(req.run_id) if e["event"] == "run.resource_granted"]
        assert len(grants) == 2
        assert [e.event_kind for e in acts(rt)] == ["act_opened", "act_closed"]
        await rt.close()
    asyncio.run(with_database(scenario))


@pg
def test_flag_off_emits_nothing():
    # Non-want workflows are covered by test_non_want_runs_have_no_family. The driven reflect
    # run that used to sit here was removed with the self-study reflect workflow (2026-10-30).
    async def scenario(pool, saver, store):
        gpu = await InProcessPool().boot()
        off = runtime(pool, saver, store, gpu=gpu, ORION_DURABLE_ACT_EMIT_ENABLED=False)
        req = _req("act-off")
        await off.submit(req)
        await off._drive(await store.get_run(req.run_id))
        assert (await store.get_run(req.run_id))["terminal"] == "completed"
        assert acts(off) == []
        await off.close()
    asyncio.run(with_database(scenario))


def test_dream_day_runs_bet_output_used_and_session_roundup_never_does():
    # act consequence bets, Patch 1b: dream.day runs open as actor dream.cycle, which is listed in
    # config/grammar/output_used_families.yaml; durable.session_roundup is never listed (#4008).
    state = _state()
    day = run_acts.build_run_act(FAMILIES["dream_day"], state, opened_at=T0, grant_entry_id="g:1")
    assert day.actor == "dream.cycle" and day.expect.signal_id == "output_used" and day.expect.horizon_sec == 86400.0
    roundup = run_acts.build_run_act(FAMILIES["session_roundup"], state, opened_at=T0, grant_entry_id="g:1")
    assert roundup.actor == "durable.session_roundup" and roundup.expect.signal_id == "artifact_produced"
    inv = run_acts.build_run_act(FAMILIES["curiosity_investigate"], state, opened_at=T0, grant_entry_id="g:1")
    assert inv.expect.signal_id == "artifact_produced" and inv.expect.horizon_sec == 86400.0


def test_shared_run_act_ids_match_the_families_that_open_them():
    """Hub and the now readers compute a run's act id without this service (#5591); it must be the same act."""
    from orion.grammar.durable_run_acts import DURABLE_RUN_ACTORS

    from app.run_acts import FAMILIES

    assert DURABLE_RUN_ACTORS == {k: (FAMILIES[k].actor, FAMILIES[k].verb) for k in DURABLE_RUN_ACTORS}


def test_a_carried_intention_names_primes_take_on_act_as_its_parent():
    from datetime import datetime, timezone

    from app.run_acts import FAMILIES, build_run_act
    from orion.prime.intention import make_act

    prime = make_act("c1", source="turn_promise", horizon_sec=3600.0)
    at = datetime(2026, 12, 22, tzinfo=timezone.utc)

    def act(family, brief):
        return build_run_act(FAMILIES[family], {"run_id": "r1", "brief": brief}, opened_at=at, grant_entry_id="g1")

    assert act("intention_carry", {"prime_act_id": prime.act_id}).parent_act_id == prime.act_id
    assert act("intention_carry", {}).parent_act_id is None
    assert act("journal_compose", {"prime_act_id": prime.act_id}).parent_act_id is None
    # An investigate run that took Prime's question (Hub puts the question's act on the brief).
    assert act("curiosity_investigate", {"parent_act_id": prime.act_id}).parent_act_id == prime.act_id
    assert act("curiosity_investigate", {}).parent_act_id is None
