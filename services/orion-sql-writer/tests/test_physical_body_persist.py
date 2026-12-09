"""Body car Phase 4 storage in sql-writer (acceptance check 1).

Outcome stream stored idempotently (replay 3 messages twice -> one row, 3 timeline entries);
state with change_kind -> one event row; heartbeat -> no row, no ack; unknown kind or bad
payload -> dead-letter + rejected ack; ack also on conflict. No Postgres: the merge is pure and
the two database calls are replaced by an in-memory table with the same semantics.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import orion.sql_migration_drift as drift
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.physical_body import (
    COMPLETED_NO_ENCODERS_REASON,
    PhysicalBodyLeafV1,
    PhysicalBodyOutcomeV1,
    PhysicalBodyStateV1,
    PhysicalBodyStoredV1,
)

from app import physical_body_persist as pbp

REPO_ROOT = Path(__file__).resolve().parents[3]
SQL = REPO_ROOT / "services/orion-sql-db/manual_migration_embodied_body_v1.sql"
T0 = datetime(2026, 12, 8, 20, 0, 0, tzinfo=timezone.utc)
SVC = ServiceRef(name="orion-sql-writer")


class FakeBus:
    def __init__(self):
        self.sent: list[tuple[str, BaseEnvelope]] = []

    async def publish(self, channel, msg):
        self.sent.append((channel, msg))

    def acks(self) -> list[PhysicalBodyStoredV1]:
        assert all(ch == pbp.STORED_CHANNEL for ch, _ in self.sent)
        return [PhysicalBodyStoredV1.model_validate(m.payload) for _, m in self.sent]


class FakeTables:
    """embodied_action / embodied_body_event with the real merge and on-conflict semantics."""

    def __init__(self):
        self.actions: dict[str, dict] = {}
        self.events: dict[str, dict] = {}
        self.dead: list[tuple] = []
        self.written: list[tuple] = []

    def upsert_action(self, out, *, node, received_at):
        row, changed = pbp.merge_action_row(self.actions.get(out.action_id), out, node=node,
                                            received_at=received_at, now=received_at)
        if changed:
            self.actions[out.action_id] = row
        return changed

    def insert_event(self, row):
        if row["event_id"] in self.events:
            return False
        self.events[row["event_id"]] = row
        return True

    def dead_letter(self, kind, corr, payload, error):
        self.dead.append((kind, corr, payload, error))

    def mark_written(self, ok, table):
        self.written.append((ok, table))


def handle(env, tables, bus):
    return asyncio.run(pbp.handle_physical_body_envelope(
        env, bus=bus, service=SVC, dead_letter=tables.dead_letter,
        upsert_action=tables.upsert_action, insert_event=tables.insert_event,
        mark_written=tables.mark_written,
    ))


def outcome(status, dt, **kw) -> PhysicalBodyOutcomeV1:
    base = dict(action_id="attended-1", command_id="cmd1", correlation_id="corr-1", status=status,
                reason=kw.pop("reason", f"r-{status}"), observed_at=T0 + timedelta(seconds=dt),
                evidence_refs=["who:juniper", "source:attended_operator", "uno_session:1a2b", "seq:7"],
                source="attended_operator", who="juniper", requested_left=40, requested_right=40,
                requested_ttl_ms=200, uno_session="1a2b", seq=7)
    if status in ("applied", "completed"):
        base.update(applied_left=40, applied_right=40, applied_at=T0 + timedelta(seconds=0.1))
    base.update(kw)
    return PhysicalBodyOutcomeV1(**base)


def env_of(model, kind=None) -> BaseEnvelope:
    return BaseEnvelope(kind=kind or model.kind, source=ServiceRef(name="orion-body-runtime", node="hermes"),
                        payload=model.model_dump(mode="json") if hasattr(model, "model_dump") else model)


def _leaf(av="observed", **v):
    return PhysicalBodyLeafV1(availability=av, observed_at=T0, source="t", value=v or None)


def state(event_id="pbs-abc", **change) -> PhysicalBodyStateV1:
    nf = PhysicalBodyLeafV1(availability="not_fitted", source="t")
    return PhysicalBodyStateV1(event_id=event_id, observed_at=T0, control_mode="SAFE_IDLE", command_owner="none",
                               pi=_leaf(), uno=_leaf(), serial=_leaf(), motor_driver=_leaf(), battery=nf,
                               e_stop=nf, **change)


def test_outcome_stream_replayed_twice_is_one_row_three_timeline_entries():
    tables, bus = FakeTables(), FakeBus()
    stream = [outcome("accepted", 0.0), outcome("applied", 0.1),
              outcome("completed", 0.6, reason=COMPLETED_NO_ENCODERS_REASON)]
    for _ in range(2):
        for o in stream:
            handle(env_of(o), tables, bus)
    assert list(tables.actions) == ["attended-1"]
    row = tables.actions["attended-1"]
    assert [e["status"] for e in row["timeline"]] == ["accepted", "applied", "completed"]
    assert [e["event_id"] for e in row["timeline"]] == [
        "pbo-attended-1-accepted", "pbo-attended-1-applied", "pbo-attended-1-completed"]
    assert row["status"] == "completed" and row["reason"] == COMPLETED_NO_ENCODERS_REASON
    assert row["started_at"] == T0 and row["ended_at"] == T0 + timedelta(seconds=0.6)
    assert (row["source"], row["who"], row["node"], row["cmd_id"]) == ("attended_operator", "juniper", "hermes", "cmd1")
    assert row["requested"] == {"left": 40, "right": 40, "ttl_ms": 200}
    assert row["applied"]["left"] == 40 and row["applied"]["right"] == 40
    assert (row["uno_session"], row["seq"]) == ("1a2b", 7)
    assert row["motion_observed"] is None and row["witness_reason"] is None, "the Uno ack is not motion"
    # Every message is acked, the replays too (ack on conflict).
    acks = bus.acks()
    assert len(acks) == 6 and all(not a.rejected for a in acks)
    assert [a.event_ids[0] for a in acks[3:]] == [a.event_ids[0] for a in acks[:3]]
    assert [ok for ok, _ in tables.written] == [True, True, True, False, False, False]


def test_terminal_status_wins_over_a_late_nonterminal_replay():
    tables, bus = FakeTables(), FakeBus()
    for o in (outcome("completed", 0.6), outcome("accepted", 0.0), outcome("applied", 0.1)):
        handle(env_of(o), tables, bus)
    row = tables.actions["attended-1"]
    assert row["status"] == "completed"
    assert [e["status"] for e in row["timeline"]] == ["accepted", "applied", "completed"]


def test_old_shape_outcome_falls_back_to_evidence_refs():
    tables, bus = FakeTables(), FakeBus()
    o = outcome("rejected", 0.0, reason="gate:link_not_ready", source=None, who=None, uno_session=None, seq=None,
                requested_left=None, requested_right=None, requested_ttl_ms=None, command_id=None)
    handle(env_of(o), tables, bus)
    row = tables.actions["attended-1"]
    assert (row["who"], row["source"], row["uno_session"], row["seq"]) == ("juniper", "attended_operator", "1a2b", 7)
    assert row["requested"] == {} and row["ended_at"] == T0
    assert row["evidence_refs"][0] == "who:juniper"


def test_witness_sets_motion_only_when_witnessed():
    tables, bus = FakeTables(), FakeBus()
    handle(env_of(outcome("completed", 0.6, witness_reason="late_pair")), tables, bus)
    assert tables.actions["attended-1"]["motion_observed"] is None
    handle(env_of(outcome("completed", 0.7, witness_reason="witnessed", motion_observed=True,
                          witness={"pair": "f1,f2"})), tables, bus)
    row = tables.actions["attended-1"]
    assert row["motion_observed"] is True and row["witness"] == {"pair": "f1,f2"}


def test_change_state_is_one_event_row_and_acked_also_on_conflict():
    tables, bus = FakeTables(), FakeBus()
    s = state(change_kind="link_lost", change_from="observed", change_to="unreachable",
              change_detail={"reason": "serial EOF"})
    handle(env_of(s), tables, bus)
    handle(env_of(s), tables, bus)
    assert list(tables.events) == ["pbs-abc"]
    row = tables.events["pbs-abc"]
    assert (row["kind"], row["from_value"], row["to_value"], row["node"]) == ("link_lost", "observed", "unreachable", "hermes")
    assert row["detail"] == {"reason": "serial EOF"} and row["observed_at"] == T0
    assert [a.event_ids for a in bus.acks()] == [["pbs-abc"], ["pbs-abc"]]


def test_heartbeat_gets_no_row_and_no_ack():
    tables, bus = FakeTables(), FakeBus()
    assert handle(env_of(state()), tables, bus) is None
    assert tables.events == {} and bus.sent == [] and tables.dead == []


def test_unknown_kind_is_dead_lettered_with_rejected_ack():
    tables, bus = FakeTables(), FakeBus()
    payload = {"event_id": "pbs-weird", "body_id": "orion-body"}
    handle(env_of(payload, kind="physical_body.mystery.v1"), tables, bus)
    assert len(tables.dead) == 1 and "unknown_kind" in tables.dead[0][3]
    ack = bus.acks()[0]
    assert ack.event_ids == ["pbs-weird"] and ack.rejected["pbs-weird"].startswith("unknown_kind")


def test_invalid_outcome_is_dead_lettered_with_rejected_ack():
    tables, bus = FakeTables(), FakeBus()
    bad = {"action_id": "attended-9", "status": "completed", "reason": "x", "correlation_id": "c"}  # no applied
    handle(env_of(bad, kind="physical_body.outcome.v1"), tables, bus)
    assert tables.actions == {} and len(tables.dead) == 1
    ack = bus.acks()[0]
    assert ack.event_ids == ["pbo-attended-9-completed"]
    assert ack.rejected["pbo-attended-9-completed"].startswith("invalid_payload")


def test_unreadable_payload_is_dead_lettered_without_ack():
    tables, bus = FakeTables(), FakeBus()
    handle(env_of({"nothing": 1}, kind="physical_body.state.v1"), tables, bus)
    assert len(tables.dead) == 1 and bus.sent == []


def test_database_error_is_dead_lettered_and_not_acked():
    tables, bus = FakeTables(), FakeBus()

    def boom(row):
        raise RuntimeError("relation embodied_body_event does not exist")

    s = state(change_kind="fault", change_from="0", change_to="4")
    out = asyncio.run(pbp.handle_physical_body_envelope(
        env_of(s), bus=bus, service=SVC, dead_letter=tables.dead_letter, insert_event=boom))
    assert out is None and bus.sent == [], "no ack: the Pi must republish it"
    assert "write failed" in tables.dead[0][3]


def test_database_error_marks_write_health_failed_not_skipped():
    tables, bus = FakeTables(), FakeBus()
    failed = []

    def boom(row):
        raise RuntimeError("relation embodied_body_event does not exist")

    s = state(change_kind="fault", change_from="0", change_to="4")
    asyncio.run(pbp.handle_physical_body_envelope(
        env_of(s), bus=bus, service=SVC, dead_letter=tables.dead_letter, insert_event=boom,
        mark_written=tables.mark_written, mark_failed=failed.append))
    assert len(failed) == 1 and "does not exist" in str(failed[0])
    assert tables.written == []


def test_write_health_outcome_reads_failed_on_database_error():
    from app import write_health

    outcome = write_health.EnvelopeOutcome("embodied_body_event")
    outcome.mark_failed(RuntimeError("connection refused"))
    assert outcome.close() != write_health.OUTCOME_SKIPPED


def test_worker_passes_mark_failed_to_the_persist_module():
    import inspect

    from app import worker

    src = inspect.getsource(worker)
    assert "mark_failed=write_health.mark_failed" in src


def test_kind_filter():
    assert pbp.is_physical_body_kind("physical_body.outcome.v1")
    assert pbp.is_physical_body_kind("physical_body.command.v1")
    assert not pbp.is_physical_body_kind("physical_body.stored.v1")
    assert not pbp.is_physical_body_kind("town.sim.stored.v1")


# ------------------------------------------------------------------ contract pins
def _columns(block: str) -> list[str]:
    return [m.group(1) for m in re.finditer(r"^\s+([a-z_]+)\s+[a-z]", block, re.M)]


def test_migration_is_additive_and_matches_models():
    from app.models.embodied_body import EmbodiedActionSQL, EmbodiedBodyEventSQL

    text = SQL.read_text()
    assert text.startswith("-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-durable-runs")
    rb = drift.parse_required_by(text)
    assert rb is not None and not rb.errors
    assert rb.services == ("orion-sql-writer", "orion-durable-runs")
    assert drift.auto_apply_refusals(text, set()) == []
    for table, model in (("embodied_action", EmbodiedActionSQL), ("embodied_body_event", EmbodiedBodyEventSQL)):
        block = text.split(f"CREATE TABLE IF NOT EXISTS {table} (", 1)[1].split(");", 1)[0]
        assert _columns(block) == [c.name for c in model.__table__.columns], table
    rollback = SQL.with_name("manual_migration_embodied_body_v1_rollback.sql").read_text()
    assert drift.is_rollback_file("manual_migration_embodied_body_v1_rollback.sql") and "-- DESTRUCTIVE" in rollback
    grant = (REPO_ROOT / "scripts/sql/2026-12-08_grant_orion_readonly_embodied_body.sql").read_text()
    assert "GRANT SELECT ON public.embodied_action, public.embodied_body_event TO orion_readonly" in grant


def test_routes_and_subscriptions_are_wired():
    from app.settings import DEFAULT_ROUTE_MAP, Settings, settings
    from app.worker import MODEL_MAP, _write_family_for_kind

    assert DEFAULT_ROUTE_MAP["physical_body.outcome.v1"] == "EmbodiedActionSQL"
    assert DEFAULT_ROUTE_MAP["physical_body.state.v1"] == "EmbodiedBodyEventSQL"
    assert {"EmbodiedActionSQL", "EmbodiedBodyEventSQL"} <= set(MODEL_MAP)
    assert _write_family_for_kind("physical_body.outcome.v1") == "embodied_action"
    assert _write_family_for_kind("physical_body.state.v1") == "embodied_body_event"
    for ch in ("orion:physical_body:outcome", "orion:physical_body:state"):
        assert ch in settings.effective_subscribe_channels
        # A stale operator .env that predates the channels still subscribes.
        assert ch in Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=["orion:tags:enriched"]).effective_subscribe_channels


def test_worker_dispatches_body_kinds_to_the_persist_module(monkeypatch):
    import app.worker as worker

    seen = []

    async def fake_handle(env, **kw):
        seen.append((env.kind, kw["dead_letter"] is worker._write_fallback))

    monkeypatch.setattr(worker.physical_body_persist, "handle_physical_body_envelope", fake_handle)
    asyncio.run(worker._handle_envelope_body(env_of(outcome("accepted", 0.0)), bus=None))
    asyncio.run(worker._handle_envelope_body(env_of({"x": 1}, kind="physical_body.command.v1"), bus=None))
    assert seen == [("physical_body.outcome.v1", True), ("physical_body.command.v1", True)]


def traced_env(model, outbox_id) -> BaseEnvelope:
    """The envelope the Pi sends: its outbox event id in trace (services/orion-body-runtime/app/bus.py)."""
    return BaseEnvelope(kind=model.kind, source=ServiceRef(name="orion-body-runtime", node="hermes"),
                        trace={pbp.OUTBOX_TRACE_KEY: outbox_id}, payload=model.model_dump(mode="json"))


def _witness_follow_up(dt=0.6, **kw):
    base = dict(reason=COMPLETED_NO_ENCODERS_REASON, witness_reason="witnessed", motion_observed=True,
                witness={"peak_shift_px": 4.0, "anchor": "applied_at"})
    base.update(kw)
    return outcome("completed", dt, **base)


def test_witness_follow_up_sets_the_witness_on_the_row_with_its_own_ack():
    """Orion review 2 on PR #4763: the terminal outcome is sent at once with no witness; the witness follows as a
    second outcome (same action, status and observed_at) with outbox id pbo-<action_id>-<status>-witness."""
    tables, bus = FakeTables(), FakeBus()
    early = outcome("completed", 0.6, reason=COMPLETED_NO_ENCODERS_REASON)
    late = _witness_follow_up()
    handle(traced_env(outcome("applied", 0.1), "pbo-attended-1-applied"), tables, bus)
    handle(traced_env(early, "pbo-attended-1-completed"), tables, bus)
    row = tables.actions["attended-1"]
    assert row["motion_observed"] is None and row["witness_reason"] is None
    stored_first = row["stored_at"]
    handle(traced_env(late, "pbo-attended-1-completed-witness"), tables, bus)
    row = tables.actions["attended-1"]
    assert (row["witness_reason"], row["motion_observed"]) == ("witnessed", True)
    assert row["witness"]["peak_shift_px"] == 4.0
    assert [e["status"] for e in row["timeline"]] == ["applied", "completed"], "no second completed entry"
    assert row["timeline"][-1]["event_id"] == "pbo-attended-1-completed"
    assert row["stored_at"] >= stored_first
    # Each message is acked by its own outbox id.
    assert [a.event_ids for a in bus.acks()] == [
        ["pbo-attended-1-applied"], ["pbo-attended-1-completed"], ["pbo-attended-1-completed-witness"]]
    # A replay of either changes nothing and is acked again by its own id.
    before = deepcopy(tables.actions["attended-1"])
    assert handle(traced_env(late, "pbo-attended-1-completed-witness"), tables, bus).event_ids == [
        "pbo-attended-1-completed-witness"]
    assert handle(traced_env(early, "pbo-attended-1-completed"), tables, bus).event_ids == ["pbo-attended-1-completed"]
    assert tables.actions["attended-1"] == before, "the unwitnessed replay must not erase the witness"


def test_witness_follow_up_arriving_first_is_kept_when_the_terminal_lands_later():
    tables, bus = FakeTables(), FakeBus()
    handle(traced_env(_witness_follow_up(), "pbo-attended-1-completed-witness"), tables, bus)
    handle(traced_env(outcome("completed", 0.6, reason=COMPLETED_NO_ENCODERS_REASON), "pbo-attended-1-completed"),
           tables, bus)
    row = tables.actions["attended-1"]
    assert (row["witness_reason"], row["motion_observed"]) == ("witnessed", True)
    assert [e["status"] for e in row["timeline"]] == ["completed"]


def test_a_traced_id_for_another_action_is_not_acked():
    tables, bus = FakeTables(), FakeBus()
    ack = handle(traced_env(outcome("failed", 0.5), "pbo-someone-else-failed"), tables, bus)
    assert ack.event_ids == ["pbo-attended-1-failed"]
    # Without a trace (an older Pi) the base id is used.
    assert handle(env_of(outcome("failed", 0.5)), tables, bus).event_ids == ["pbo-attended-1-failed"]


def test_rejected_payload_is_acked_by_its_traced_id():
    tables, bus = FakeTables(), FakeBus()
    env = BaseEnvelope(kind="physical_body.outcome.v1", source=ServiceRef(name="orion-body-runtime", node="hermes"),
                       trace={pbp.OUTBOX_TRACE_KEY: "pbo-x-completed-witness"},
                       payload={"action_id": "x", "status": "completed", "reason": "r"})
    ack = handle(env, tables, bus)
    assert list(ack.rejected) == ["pbo-x-completed-witness"]


def test_lost_ack_publish_then_pi_republish_is_acked_on_conflict():
    """Orion review 9 on PR #4763: the commit succeeds, the ack publish fails (and its one reconnect retry
    fails too), so the Pi never hears. The Pi republishes after its backoff; the row is already there
    (conflict, changed=False) and that path publishes the ack."""

    class FlakyBus(FakeBus):
        def __init__(self, fail_times):
            super().__init__()
            self.fail_times = fail_times
            self.reconnects = 0

        async def publish(self, channel, msg):
            if self.fail_times > 0:
                self.fail_times -= 1
                raise ConnectionError("redis gone")
            await super().publish(channel, msg)

        async def reconnect(self):
            self.reconnects += 1

    tables, bus = FakeTables(), FlakyBus(fail_times=2)
    o = outcome("failed", 0.5)
    first = handle(traced_env(o, "pbo-attended-1-failed"), tables, bus)
    assert first is not None and bus.sent == [] and bus.reconnects == 1, "commit ok, ack lost"
    assert tables.actions["attended-1"]["status"] == "failed"
    assert tables.written == [(True, "embodied_action")]
    again = handle(traced_env(o, "pbo-attended-1-failed"), tables, bus)
    assert again.event_ids == ["pbo-attended-1-failed"]
    assert [a.event_ids for a in bus.acks()] == [["pbo-attended-1-failed"]]
    assert tables.written[-1] == (False, "embodied_action"), "the republish was a conflict, not a second write"
    assert list(tables.actions) == ["attended-1"] and tables.events == {}
