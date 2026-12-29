"""Free roam storage in sql-writer (spec 2026-12-25-body-car-free-roam-and-operator-panel-spec.md).

A segment is stored once and acked as pbr-<segment_id>, also on a replay. A bad segment is dead-lettered and
acked as rejected with its reason. A database error is dead-lettered and not acked. A decision is stored once
and never acked. No Postgres: the two database calls are replaced by in-memory tables with the same semantics.
The acts and the real tables are covered in test_body_roam_act_integration.py.
"""
from __future__ import annotations

import asyncio
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import orion.sql_migration_drift as drift
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.grammar import body_roam_acts as roam_acts
from orion.schemas.physical_body import PhysicalBodyStoredV1
from orion.schemas.physical_body_roam import BodyRoamDecisionV1, PhysicalBodyRoamSegmentV1

from app import body_roam_persist as brp
from app import physical_body_persist as pbp

REPO_ROOT = Path(__file__).resolve().parents[3]
SQL = REPO_ROOT / "services/orion-sql-db/manual_migration_body_roam_v1.sql"
T0 = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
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
    def __init__(self):
        self.segments: dict[str, dict] = {}
        self.decisions: dict[str, dict] = {}
        self.dead: list[tuple] = []
        self.written: list[tuple] = []
        self.failed: list = []

    def store_segment(self, seg, *, node, received_at):
        if seg.segment_id in self.segments:
            return False
        self.segments[seg.segment_id] = brp.segment_row(seg, node=node, received_at=received_at, now=received_at)
        return True

    def store_decision(self, row):
        if row["decision_id"] in self.decisions:
            return False
        self.decisions[row["decision_id"]] = row
        return True

    def dead_letter(self, kind, corr, payload, error):
        self.dead.append((kind, corr, payload, error))

    def mark_written(self, ok, table):
        self.written.append((ok, table))


def segment(**over) -> PhysicalBodyRoamSegmentV1:
    base = dict(
        segment_id="seg-1", roam_id="roam-1", lease_id="window:juniper:1", seq_no=0, started_by="orion",
        intent="find the door", why="I want to see the hall", correlation_id="c1", started_at=T0,
        ended_at=T0 + timedelta(seconds=20), uno_session="u1", speed_ceiling=180,
        trace=[[0, 150, 150, 80, 12, 0], [250, 150, 120, 60, 9, 1]], events=[[250, "avoid", "left"]],
        driven_share=1.0, shift_px_total=2.1, decision_ids=["d1"], look_before="a" * 64,
    )
    base.update(over)
    return PhysicalBodyRoamSegmentV1(**base)


def decision(**over) -> BodyRoamDecisionV1:
    base = dict(
        decision_id="d1", roam_id="roam-1", correlation_id="c1", decided_at=T0, intent="find the door",
        look_sha256="a" * 64, look_taken_at=T0, caption="a hallway with a door on the left", place_id="place-1",
        place_is_new=True,
        options=[{"option_id": "left", "summary": "a doorway", "free": 0.8, "novelty": 0.9, "things": ["door"],
                  "holds_target": True}, {"option_id": "hold", "summary": "stay here"}],
        chosen_by="kev", chosen="left", probabilities={"left": 0.7, "hold": 0.3}, kev_latency_ms=280.0,
        bias=-0.7, pace="cruise", outcome="chose", timings_ms={"fetch": 40.0, "kev": 280.0},
    )
    base.update(over)
    return BodyRoamDecisionV1(**base)


def env_of(model, *, outbox_id=None, payload=None, kind=None) -> BaseEnvelope:
    return BaseEnvelope(
        kind=kind or model.kind, source=ServiceRef(name="orion-body-runtime", node="hermes"),
        trace={pbp.OUTBOX_TRACE_KEY: outbox_id} if outbox_id else {},
        payload=payload if payload is not None else model.model_dump(mode="json"))


def handle_segment(env, tables, bus, **kw):
    # Through the door the worker uses: every physical_body.* kind goes to handle_physical_body_envelope.
    return asyncio.run(pbp.handle_physical_body_envelope(
        env, bus=bus, service=SVC, dead_letter=tables.dead_letter, mark_written=tables.mark_written,
        mark_failed=tables.failed.append, store_segment=kw.get("store_segment", tables.store_segment)))


def handle_decision(env, tables, **kw):
    return asyncio.run(brp.handle_roam_decision_envelope(
        env, dead_letter=tables.dead_letter, store_decision=kw.get("store_decision", tables.store_decision),
        mark_written=tables.mark_written, mark_failed=tables.failed.append))


# ------------------------------------------------------------------ segments
def test_segment_is_stored_once_and_acked_also_on_replay():
    tables, bus = FakeTables(), FakeBus()
    env = env_of(segment(), outbox_id="pbr-seg-1")
    handle_segment(env, tables, bus)
    handle_segment(env, tables, bus)
    assert list(tables.segments) == ["seg-1"]
    row = tables.segments["seg-1"]
    assert row["node"] == "hermes" and row["roam_id"] == "roam-1" and row["started_by"] == "orion"
    assert row["trace"] == [[0, 150, 150, 80, 12, 0], [250, 150, 120, 60, 9, 1]]
    assert row["events"] == [[250, "avoid", "left"]] and row["decision_ids"] == ["d1"]
    assert row["roam_ended_reason"] is None and row["why"] == "I want to see the hall"
    assert [a.event_ids for a in bus.acks()] == [["pbr-seg-1"], ["pbr-seg-1"]]
    assert all(a.rejected == {} for a in bus.acks())
    assert tables.written == [(True, "embodied_roam_segment"), (False, "embodied_roam_segment")]
    assert tables.dead == []


def test_segment_ack_id_is_the_base_id_when_the_trace_has_none_or_names_another_row():
    seg = segment(segment_id="seg-9")
    assert brp.segment_ack_id(seg, None) == "pbr-seg-9"
    assert brp.segment_ack_id(seg, "pbo-other-completed") == "pbr-seg-9"
    assert brp.segment_ack_id(seg, "pbr-seg-9-retry") == "pbr-seg-9-retry"
    tables, bus = FakeTables(), FakeBus()
    handle_segment(env_of(seg), tables, bus)  # an older Pi: no outbox id in the trace
    assert bus.acks()[0].event_ids == ["pbr-seg-9"]


def test_every_segment_field_is_a_column_or_a_named_message_only_field():
    row = brp.segment_row(segment(roam_ended_reason="time_up"), node="hermes", received_at=T0, now=T0)
    fields = set(PhysicalBodyRoamSegmentV1.model_fields)
    assert fields - set(row) == brp.MESSAGE_ONLY_FIELDS
    assert set(row) - fields == {"node", "received_at", "stored_at"}
    assert row["roam_ended_reason"] == "time_up"


def test_invalid_segment_is_dead_lettered_and_acked_rejected_with_its_reason():
    tables, bus = FakeTables(), FakeBus()
    bad = segment().model_dump(mode="json")
    bad["trace"] = [[0, 150, 150]]
    handle_segment(env_of(None, payload=bad, kind="physical_body.roam_segment.v1", outbox_id="pbr-seg-1"),
                   tables, bus)
    assert tables.segments == {}
    assert len(tables.dead) == 1 and "roam segment rejected: invalid_payload" in tables.dead[0][3]
    ack = bus.acks()[0]
    assert ack.event_ids == ["pbr-seg-1"]
    assert "trace rows are" in ack.rejected["pbr-seg-1"]


def test_invalid_segment_without_a_trace_id_is_rejected_by_its_segment_id():
    tables, bus = FakeTables(), FakeBus()
    bad = segment(segment_id="seg-7").model_dump(mode="json")
    bad["roam_ended_reason"] = "got_bored"
    handle_segment(env_of(None, payload=bad, kind="physical_body.roam_segment.v1"), tables, bus)
    assert list(bus.acks()[0].rejected) == ["pbr-seg-7"]


def test_segment_with_no_readable_id_is_dead_lettered_without_ack():
    tables, bus = FakeTables(), FakeBus()
    handle_segment(env_of(None, payload={"x": 1}, kind="physical_body.roam_segment.v1"), tables, bus)
    assert len(tables.dead) == 1 and bus.sent == []


def test_segment_database_error_is_dead_lettered_and_not_acked():
    tables, bus = FakeTables(), FakeBus()

    def boom(seg, **kw):
        raise RuntimeError("db down")

    assert handle_segment(env_of(segment(), outbox_id="pbr-seg-1"), tables, bus, store_segment=boom) is None
    assert bus.sent == []  # the Pi republishes it later
    assert "embodied_roam_segment write failed: db down" in tables.dead[0][3]
    assert len(tables.failed) == 1 and tables.written == []


# ------------------------------------------------------------------ decisions
def test_decision_is_stored_once_with_every_column_and_no_ack():
    tables = FakeTables()
    env = env_of(decision())
    assert handle_decision(env, tables) is True
    assert handle_decision(env, tables) is False
    row = tables.decisions["d1"]
    assert row["chosen_by"] == "kev" and row["chosen"] == "left" and row["bias"] == -0.7 and row["pace"] == "cruise"
    assert row["options"][0] == {"option_id": "left", "summary": "a doorway", "free": 0.8, "novelty": 0.9,
                                 "things": ["door"], "holds_target": True}
    assert row["probabilities"] == {"left": 0.7, "hold": 0.3} and row["timings_ms"]["kev"] == 280.0
    assert row["decided_at"] == T0 and row["look_taken_at"] == T0 and row["correlation_id"] == "c1"
    fields = set(BodyRoamDecisionV1.model_fields)
    assert fields - set(row) == brp.MESSAGE_ONLY_FIELDS and set(row) - fields == {"stored_at"}
    assert tables.written == [(True, "body_roam_decision"), (False, "body_roam_decision")]


def test_reflex_only_decision_stores_no_choice_and_keeps_its_reason():
    tables = FakeTables()
    dec = decision(decision_id="d2", chosen_by="reflex_only", chosen=None, bias=None, pace=None,
                   probabilities={}, kev_latency_ms=None, outcome="kev_down")
    handle_decision(env_of(dec), tables)
    row = tables.decisions["d2"]
    assert (row["chosen_by"], row["chosen"], row["bias"], row["pace"], row["outcome"]) == (
        "reflex_only", None, None, None, "kev_down")


def test_invalid_decision_is_dead_lettered_and_not_stored():
    tables = FakeTables()
    bad = decision().model_dump(mode="json")
    bad["chosen"] = "right"  # not one of the options
    assert handle_decision(env_of(None, payload=bad, kind="body_roam.decision.v1"), tables) is None
    assert tables.decisions == {} and "chosen must be one of the options" in tables.dead[0][3]


def test_decision_database_error_is_dead_lettered_and_counted_failed():
    tables = FakeTables()

    def boom(row):
        raise RuntimeError("db down")

    assert handle_decision(env_of(decision()), tables, store_decision=boom) is None
    assert "body_roam_decision write failed: RuntimeError: db down" in tables.dead[0][3] and len(tables.failed) == 1


# ------------------------------------------------------------------ the house map's columns
LOOK = [0.123456789, -0.987654321, 0.555555555]
MAP = dict(look_embedding=LOOK, embedding_model="siglip-test", belief={"place-1": 0.9, "place-2": 0.1}, place_sure=True,
           route_guess={"left": {"way": "left", "next": [["place-2", 0.6]], "no_trouble": 0.8}}, map_state="writing")


def test_the_house_maps_fields_reach_the_row_and_an_old_message_still_writes():
    tables = FakeTables()
    handle_decision(env_of(None, payload=decision(**MAP).message(), kind="body_roam.decision.v1"), tables)
    assert {k: tables.decisions["d1"][k] for k in MAP} == MAP and tables.decisions["d1"]["place_refused"] is None
    old = decision(decision_id="d-old").message()
    assert not set(MAP) & set(old)
    assert handle_decision(env_of(None, payload=old, kind="body_roam.decision.v1"), tables) is True
    assert all(tables.decisions["d-old"][k] is None for k in [*MAP, "place_refused"])


def _holds_the_look(*things) -> bool:
    return any(str(n)[1:8] in repr(t) for t in things for n in map(abs, LOOK))


def _database_error():
    """What SQLAlchemy raises for a column that is not there yet: its message ends in the row."""
    from sqlalchemy.exc import ProgrammingError

    class UndefinedColumn(Exception):
        pass

    cause = UndefinedColumn(f'column "belief" does not exist\nLINE 1: ... {LOOK}\nDETAIL:  Failing row contains ({LOOK}).')
    exc = ProgrammingError("INSERT INTO body_roam_decision ...", {"look_embedding": str(LOOK)}, cause)
    assert _holds_the_look(str(exc))
    return exc


@pytest.mark.parametrize("how", ["database", "invalid", "embedding_itself_invalid", "nested", "not_an_object"])
def test_a_looks_embedding_never_reaches_a_dead_letter_or_a_log(how, caplog):
    tables = FakeTables()
    payload = decision(**MAP).message()
    if how == "invalid":
        payload["chosen"] = "right"
    elif how == "embedding_itself_invalid":
        payload["look_embedding"] = [str(n) + "x" for n in LOOK]
    elif how == "nested":
        payload = {"decision": payload}

    def boom(row):
        raise _database_error()

    env = env_of(None, payload=payload, kind="body_roam.decision.v1")
    if how == "not_an_object":
        env = env.model_copy(update={"payload": str(payload)})
    with caplog.at_level("DEBUG"):
        assert handle_decision(env, tables, store_decision=boom) is None
    (dead,) = tables.dead
    assert not _holds_the_look(dead, caplog.text)
    # Nor anything else that says what was seen, or where: forgetting a place does not reach the dead letters.
    for word in ("hallway", "doorway", "place-1", "place-2", "a" * 64, "'door'"):
        assert word in repr(payload) and word not in repr(dead) + caplog.text, word
    assert dead[0] == "body_roam.decision.v1" and ("rejected" in dead[3] or "write failed" in dead[3])
    if how == "database":
        assert 'ProgrammingError: UndefinedColumn: column "belief" does not exist' in dead[3]
        assert dead[2]["decision_id"] == "d1" and dead[2]["look_removed"] is True
        assert payload["look_embedding"] == LOOK, "the message itself is not changed"


def test_a_value_the_database_quotes_in_its_first_line_is_cut_out():
    said = brp.loggable_error(ValueError(f"invalid input syntax for type json: {LOOK}"))
    assert said == "ValueError: invalid input syntax for type json: [numbers]"


# ------------------------------------------------------------------ contract pins
def _columns(block: str) -> list[str]:
    return [m.group(1) for m in re.finditer(r"^\s+([a-z0-9_]+)\s+[a-z]", block, re.M)]


def _house_map_columns() -> list[tuple[str, str]]:
    text = SQL.with_name("manual_migration_body_house_map_v1.sql").read_text()
    return re.findall(r"ALTER TABLE body_roam_decision ADD COLUMN IF NOT EXISTS (\w+) (\w+);", text)


def test_the_house_map_columns_are_the_ones_the_model_has():
    from app.models.body_roam import BodyRoamDecisionSQL

    kinds = {"jsonb": "JSONB", "text": "VARCHAR", "boolean": "BOOLEAN"}
    cols = BodyRoamDecisionSQL.__table__.columns
    assert len(_house_map_columns()) == 7
    for name, kind in _house_map_columns():
        assert str(cols[name].type) == kinds[kind] and cols[name].nullable, name


def test_migration_is_additive_and_matches_models():
    from app.models.body_roam import BodyRoamDecisionSQL, EmbodiedRoamSegmentSQL

    text = SQL.read_text()
    assert text.startswith("-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-durable-runs, orion-body-roam")
    rb = drift.parse_required_by(text)
    assert rb is not None and not rb.errors
    assert drift.auto_apply_refusals(text, set()) == []
    for table, model in (("embodied_roam_segment", EmbodiedRoamSegmentSQL), ("body_roam_decision", BodyRoamDecisionSQL)):
        block = text.split(f"CREATE TABLE IF NOT EXISTS {table} (", 1)[1].split(");", 1)[0]
        # Their own migrations, tested below.
        later = ["sense_trace"] if table == "embodied_roam_segment" else [c for c, _ in _house_map_columns()]
        assert _columns(block) + later == [c.name for c in model.__table__.columns], table
    for table in ("body_place", "body_roam_motion_model"):
        assert f"CREATE TABLE IF NOT EXISTS {table} (" in text
    rollback = SQL.with_name("manual_migration_body_roam_v1_rollback.sql").read_text()
    assert drift.is_rollback_file("manual_migration_body_roam_v1_rollback.sql") and "-- DESTRUCTIVE" in rollback
    grant = (REPO_ROOT / "scripts/sql/2026-12-25_grant_orion_readonly_body_roam.sql").read_text()
    assert "GRANT SELECT ON" not in grant, "named columns, not whole tables (.agents/wiki/access.md)"
    for table in ("embodied_roam_segment", "body_roam_decision", "body_place", "body_roam_motion_model"):
        block = text.split(f"CREATE TABLE IF NOT EXISTS {table} (", 1)[1].split(");", 1)[0]
        assert f"GRANT SELECT ({', '.join(_columns(block))}) ON public.{table} TO orion_readonly;" in grant


def test_the_sensor_column_has_an_auto_applied_migration_and_orion_can_read_it():
    text = SQL.with_name("manual_migration_body_roam_sense_trace_v1.sql").read_text()
    rb = drift.parse_required_by(text)
    assert rb is not None and not rb.errors
    assert drift.auto_apply_refusals(text, set()) == []
    assert "ADD COLUMN IF NOT EXISTS sense_trace jsonb NOT NULL DEFAULT '[]'::jsonb;" in text
    grant = (REPO_ROOT / "scripts/sql/2026-12-27_grant_orion_readonly_body_roam_sense_trace.sql").read_text()
    assert "GRANT SELECT (sense_trace) ON public.embodied_roam_segment TO orion_readonly;" in grant


def test_sensor_readings_reach_the_row_as_the_car_sent_them():
    rows = [[0, 42, 610, 598, None, 12, -30, 1004, 1, -2, 35, 700],
            [66, -1, 610, 598, 604, None, None, None, None, None, None, 698]]
    row = brp.segment_row(segment(sense_trace=rows), node="hermes", received_at=T0, now=T0)
    assert row["sense_trace"] == rows
    old = brp.segment_row(segment(), node="hermes", received_at=T0, now=T0)
    assert old["sense_trace"] == [], "a car on older firmware"


ROAM_TABLES = ("embodied_roam_segment", "body_roam_decision", "body_place", "body_roam_motion_model",
               "body_place_route", "body_place_forgotten", "body_place_refused")


def _closed_to_orion(migrations: list[str], grants: list[str]) -> list[str]:
    """Columns of the roam tables that a migration makes or adds and that no grant file opens to orion_readonly."""
    made, opened = set(), set()
    for text in (re.sub(r"--[^\n]*", "", m) for m in migrations):
        for table in ROAM_TABLES:
            for block in re.findall(rf"CREATE TABLE IF NOT EXISTS (?:public\.)?{table} \((.*?)\);", text, re.S):
                made |= {(table, c) for c in _columns(block)}
            for change in re.findall(rf"ALTER TABLE\s+(?:IF EXISTS\s+)?(?:ONLY\s+)?(?:public\.)?{table}\s([^;]*)", text, re.I):
                made |= {(table, c.lower()) for c in
                         re.findall(r'ADD\s+COLUMN\s+(?:IF NOT EXISTS\s+)?"?(\w+)', change, re.I)}
    for text in (re.sub(r"--[^\n]*", "", g) for g in grants):
        for cols, table in re.findall(r"GRANT SELECT\s*\(([^)]*)\)\s*ON\s+public\.(\w+)\s+TO orion_readonly", text):
            opened |= {(table, c.strip()) for c in cols.split(",")}
    return sorted(f"{t}.{c}" for t, c in made - opened)


def test_orion_can_read_every_column_of_the_roam_tables_also_later_ones():
    """A column added by a later migration needs a grant file too (Orion's third review of PR 5971).
    If a column must stay closed to Orion, for example a blind one, name it here with the reason."""
    migrations = [f.read_text() for f in sorted(SQL.parent.glob("manual_migration_*.sql")) if "rollback" not in f.name]
    grants = [f.read_text() for f in sorted((REPO_ROOT / "scripts/sql").glob("*.sql"))]
    assert _closed_to_orion(migrations, grants) == []
    later = "ALTER TABLE body_place\n  ADD COLUMN IF NOT EXISTS saved boolean,\n  ADD COLUMN note text;"
    assert _closed_to_orion([*migrations, later], grants) == ["body_place.note", "body_place.saved"]
    opened = "GRANT SELECT (saved, note) ON public.body_place TO orion_readonly;"
    assert _closed_to_orion([*migrations, later], [*grants, opened]) == []
    assert len(_closed_to_orion(migrations, [])) == 86  # the reader sees all seven tables


def test_routes_and_subscriptions_are_wired():
    from app.settings import DEFAULT_ROUTE_MAP, Settings, settings
    from app.worker import MODEL_MAP, _write_family_for_kind

    assert DEFAULT_ROUTE_MAP["physical_body.roam_segment.v1"] == "EmbodiedRoamSegmentSQL"
    assert DEFAULT_ROUTE_MAP["body_roam.decision.v1"] == "BodyRoamDecisionSQL"
    assert {"EmbodiedRoamSegmentSQL", "BodyRoamDecisionSQL"} <= set(MODEL_MAP)
    assert _write_family_for_kind("physical_body.roam_segment.v1") == "embodied_roam_segment"
    assert _write_family_for_kind("body_roam.decision.v1") == "body_roam_decision"
    for ch in ("orion:physical_body:roam:segment", "orion:body_roam:decision"):
        assert ch in settings.effective_subscribe_channels
        # A stale operator .env that predates the channels still subscribes.
        assert ch in Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=["orion:tags:enriched"]).effective_subscribe_channels
    example = (REPO_ROOT / "services/orion-sql-writer/.env_example").read_text()
    for needle in ('"orion:physical_body:roam:segment"', '"orion:body_roam:decision"',
                   '"physical_body.roam_segment.v1":"EmbodiedRoamSegmentSQL"',
                   '"body_roam.decision.v1":"BodyRoamDecisionSQL"'):
        assert needle in example, needle


def test_worker_dispatches_roam_kinds_to_the_persist_modules(monkeypatch):
    import app.worker as worker

    seen = []

    async def fake_body(env, **kw):
        seen.append(("body", env.kind, kw["dead_letter"] is worker._write_fallback))

    async def fake_decision(env, **kw):
        seen.append(("decision", env.kind, kw["dead_letter"] is worker._write_fallback))

    monkeypatch.setattr(worker.physical_body_persist, "handle_physical_body_envelope", fake_body)
    monkeypatch.setattr(worker.body_roam_persist, "handle_roam_decision_envelope", fake_decision)
    asyncio.run(worker._handle_envelope_body(env_of(segment()), bus=None))
    asyncio.run(worker._handle_envelope_body(env_of(decision()), bus=None))
    assert seen == [("body", "physical_body.roam_segment.v1", True), ("decision", "body_roam.decision.v1", True)]


def test_roam_status_and_requests_are_never_stored_if_they_ever_arrive():
    # sql-writer does not subscribe to them. If one arrives anyway it is dead-lettered, not written.
    tables, bus = FakeTables(), FakeBus()
    handle_segment(env_of(None, payload={"event_id": "e1"}, kind="physical_body.roam_status.v1"), tables, bus)
    assert tables.segments == {} and "unknown_kind:physical_body.roam_status.v1" in tables.dead[0][3]


# ------------------------------------------------------------------ the act grade (pure)
def _trace(speed: int, shift_x10: int, n: int = 41) -> list[list[int]]:
    return [[i * 250, speed, speed, 80, shift_x10, 0] for i in range(n)]


def test_no_roam_is_graded_while_the_shift_is_not_calibrated():
    """A car that shakes in place shifts the picture too. Until a labeled run sets the number, nothing is a success."""
    from orion.grammar.promise_acts import is_void_note

    assert roam_acts.ROAM_MOVED_SHIFT_PER_S is None
    for shift in (2, 12, 200):
        out = roam_acts.roam_act_outcome([{"trace": _trace(150, shift), "events": []}], ended_reason="stuck", at=T0)
        assert is_void_note(out.note) and "shift_uncalibrated" in out.note and out.source == "expired"
        assert f"{shift * 0.4:.2f} px per driven second" in out.note  # what was measured is kept


def test_a_roam_cut_by_a_dead_program_is_void_also_once_calibrated(monkeypatch):
    """The closing row the Pi writes at its next start: runtime_restart, with the event end_not_observed."""
    from orion.grammar.promise_acts import is_void_note

    monkeypatch.setattr(roam_acts, "ROAM_MOVED_SHIFT_PER_S", 2.0)
    out = roam_acts.roam_act_outcome(
        [{"trace": _trace(150, 12), "events": []}, {"trace": [], "events": [[0, "end_not_observed", "restarted"]]}],
        ended_reason="runtime_restart", at=T0)
    assert is_void_note(out.note) and "roam_cut runtime_restart" in out.note


def test_roam_act_grade_comes_from_camera_shift_per_driven_second(monkeypatch):
    monkeypatch.setattr(roam_acts, "ROAM_MOVED_SHIFT_PER_S", 2.0)
    # 40 samples of 0.25 s at shift 1.2 px each: 10 s driven, 48 px, 4.8 px per driven second.
    moved = roam_acts.roam_act_outcome([{"trace": _trace(150, 12), "events": []}], ended_reason="time_up", at=T0)
    assert moved.value == 1.0 and moved.source == "resolver" and "4.80 px per driven second over 10.0 s" in moved.note
    # Same motors, shift 0.2 px each: 0.8 px per driven second. The wheels were told to turn; the camera saw nothing.
    still = roam_acts.roam_act_outcome([{"trace": _trace(150, 2), "events": []}], ended_reason="stuck", at=T0)
    assert still.value == 0.0 and still.source == "resolver" and "below 2" in still.note


def test_roam_act_is_censored_when_cut_from_outside_or_too_short():
    from orion.grammar.promise_acts import VOID_NOTE_PREFIX, is_void_note

    assert roam_acts.VOID_NOTE_PREFIX == VOID_NOTE_PREFIX
    for reason in sorted(roam_acts.CENSORED_END_REASONS):
        cut = roam_acts.roam_act_outcome([{"trace": _trace(150, 12), "events": []}], ended_reason=reason, at=T0)
        assert is_void_note(cut.note) and cut.source == "expired", reason
    short = roam_acts.roam_act_outcome([{"trace": _trace(150, 12, n=5), "events": []}],
                                       ended_reason="stopped_by_orion", at=T0)
    assert is_void_note(short.note) and "roam_too_short" in short.note
    # Motors off the whole time (holding): nothing to judge, never a 0.
    held = roam_acts.roam_act_outcome([{"trace": _trace(0, 0), "events": []}], ended_reason="time_up", at=T0)
    assert is_void_note(held.note)


def test_a_shift_the_pi_did_not_measure_is_not_a_shift_of_zero(monkeypatch):
    from orion.grammar.promise_acts import is_void_note

    monkeypatch.setattr(roam_acts, "ROAM_MOVED_SHIFT_PER_S", 2.0)

    # Nothing measured: not graded, never a 0.
    blind = roam_acts.roam_act_outcome([{"trace": _trace(150, -1), "events": []}], ended_reason="time_up", at=T0)
    assert is_void_note(blind.note) and "shift_not_measured" in blind.note and blind.source == "expired"
    # Every other sample measured at 1.0 px: 5 s measured of 10 s driven, 20 px. 4.00 a second, not 2.00.
    trace = _trace(150, 10)
    for row in trace[1::2]:
        row[4] = -1
    half = roam_acts.roam_act_outcome([{"trace": trace, "events": []}], ended_reason="time_up", at=T0)
    assert half.value == 1.0 and "4.00 px per driven second over 5.0 s" in half.note


def test_roam_acts_have_their_own_actor_and_ids():
    from orion.grammar.body_acts import TRAVERSE_ACTOR

    roam, stop = roam_acts.build_roam_act("roam-1"), roam_acts.build_roam_stop_act("roam-1")
    assert roam.actor == stop.actor == "body.roam" != TRAVERSE_ACTOR
    assert roam.act_id != stop.act_id and roam.verb == stop.verb == "traverse"
    assert roam.expect.signal_id == "motion_witnessed" and stop.expect.signal_id == "motor_applied"
    assert roam.object_ref == "embodied_roam:roam-1"
    assert roam_acts.build_roam_act("roam-1").act_id == roam.act_id  # a replay re-uses the identity
