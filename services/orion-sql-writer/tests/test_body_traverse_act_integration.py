"""Body car traverse acts against real Postgres (spec 2026-12-08-body-car-phase4-experience-spec.md section 4.4).

Test A: a simulated Orion-source traverse act opens (act_opened_event -> open_act), an embodied_action row lands, and
resolve_due_acts closes it: motor_applied 1 for a completed drive whose applied speeds match the request, 0 for a gate
refusal, censored (void, not graded) for stopped_by_safety, a takeover and "no row by the horizon".
Test B: with ORION_BODY_TRAVERSE_POSTERIOR off the act:traverse posterior cell is untouched; on, it moves for graded
closes only, never for a censored one.

Opt-in like the other DB tests (ORION_SQL_WRITER_TEST_DATABASE_URI, a scratch database; a throwaway schema). The
embodied_action table is created from the real migration file, so the reader and the DDL cannot drift.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.db import Base
from app.models.cockpit_turn_sighting import CockpitTurnSightingSQL
from app.models.grammar_trace import GrammarActSQL, GrammarEventSQL, GrammarTraceSQL
from orion.grammar import act_ledger
from orion.grammar.act_ledger import open_act, resolve_due_acts
from orion.grammar.acts import act_opened_event
from orion.grammar.body_acts import TRAVERSE_ACTOR, build_traverse_act
from test_act_ledger_integration import L10_DDL
from test_act_workspace_binding_integration import RUNG3_DDL

pytestmark = pytest.mark.integration

MIGRATION = Path(__file__).resolve().parents[2] / "orion-sql-db" / "manual_migration_embodied_body_v1.sql"
T0 = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def _migration_ddl() -> list[str]:
    body = "\n".join(line for line in MIGRATION.read_text().splitlines() if not line.strip().startswith("--"))
    return [s for s in body.split(";") if s.strip()]


@pytest.fixture
def session():
    import os

    uri = os.environ["ORION_SQL_WRITER_TEST_DATABASE_URI"]
    schema = f"body_act_test_{uuid.uuid4().hex[:10]}"
    admin = create_engine(uri)
    with admin.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_engine(uri, connect_args={"options": f"-csearch_path={schema}"})
    with engine.begin() as conn:
        for stmt in (L10_DDL + ";" + RUNG3_DDL).split(";") + _migration_ddl():
            if stmt.strip():
                conn.execute(text(stmt))
    Base.metadata.create_all(bind=engine, tables=[GrammarActSQL.__table__, GrammarEventSQL.__table__,
                                                  GrammarTraceSQL.__table__, CockpitTurnSightingSQL.__table__])
    sess = sessionmaker(bind=engine)()
    act_ledger.configure_act_energy_cost(False)
    act_ledger.configure_body_traverse_posterior(False)
    try:
        yield sess
    finally:
        act_ledger.configure_act_energy_cost(True)
        act_ledger.configure_body_traverse_posterior(False)
        sess.rollback()
        sess.close()
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


def _open(sess, action_id: str, at: datetime = T0):
    act = build_traverse_act(action_id)
    open_act(sess, act_opened_event(act, source_service=TRAVERSE_ACTOR, source_component="test", at=at,
                                    correlation_id=f"corr-{action_id}"))
    sess.commit()
    return act


def _embodied(sess, action_id: str, status: str, *, reason: str = "r", applied=(40, 40), requested=(40, 40),
              ended: datetime = T0 + timedelta(seconds=1)):
    sess.execute(text(
        "INSERT INTO embodied_action (action_id, body_id, node, source, status, reason, requested, applied, "
        "started_at, ended_at) VALUES (:a, 'hermes-car', 'hermes', 'orion', :s, :r, CAST(:req AS jsonb), "
        "CAST(:app AS jsonb), :t0, :t1)"),
        {"a": action_id, "s": status, "r": reason, "t0": T0, "t1": ended,
         "req": json.dumps({"left": requested[0], "right": requested[1], "ttl_ms": 200}),
         "app": json.dumps({"left": applied[0], "right": applied[1]} if applied else {})})
    sess.commit()


def _act_row(sess, act_id):
    return sess.execute(text("SELECT outcome_value, outcome_source, outcome_note, closed_at FROM grammar_acts "
                             "WHERE act_id = :a"), {"a": act_id}).mappings().one()


def _cell(sess):
    return sess.execute(text("SELECT posterior_mean, posterior_n FROM substrate_action_effect_posterior "
                             "WHERE dispatch_kind = 'act:traverse' AND target_id = :t AND signal_id = 'motor_applied'"),
                        {"t": TRAVERSE_ACTOR}).first()


def _outcome_rows(sess) -> int:
    return sess.execute(text("SELECT count(*) FROM substrate_action_outcomes WHERE dispatch_kind = 'act:traverse'")
                        ).scalar()


def test_a_traverse_act_opens_resolves_and_closes_by_its_embodied_action_row(session):
    done, refused, safety, takeover, lost, missing = (_open(session, f"orion-{k}") for k in
                                                      ("done", "refused", "safety", "takeover", "lost", "missing"))
    _embodied(session, "orion-done", "completed")
    _embodied(session, "orion-refused", "rejected", reason="gate:link_not_ready", applied=None)
    _embodied(session, "orion-safety", "stopped_by_safety", reason="uno reports estop")
    _embodied(session, "orion-takeover", "interrupted_manual_takeover", reason="rc sticks took over")
    _embodied(session, "orion-lost", "failed", reason="serial_disconnect: unplugged", applied=None)
    # Before the horizon: every act with a terminal row closes at once; the one with no row waits.
    summary = resolve_due_acts(session, now=T0 + timedelta(seconds=10), commit=session.commit)
    assert summary.closed_body_graded == 2 and summary.closed_body_void == 3
    assert _act_row(session, done.act_id)["outcome_value"] == 1.0
    assert _act_row(session, done.act_id)["outcome_source"] == "resolver"
    assert _act_row(session, refused.act_id)["outcome_value"] == 0.0
    for act in (safety, takeover, lost):
        row = _act_row(session, act.act_id)
        assert row["closed_at"] is not None and row["outcome_note"].startswith("void:")
    assert _act_row(session, missing.act_id)["closed_at"] is None
    # Past the horizon with no row: censored, never a false 0 (power loss / lost outbox).
    summary = resolve_due_acts(session, now=T0 + timedelta(seconds=600), commit=session.commit)
    row = _act_row(session, missing.act_id)
    assert row["closed_at"] is not None and row["outcome_note"].startswith("void:body_no_row")


def test_a_completed_drive_whose_applied_speeds_differ_grades_zero(session):
    act = _open(session, "orion-mismatch")
    _embodied(session, "orion-mismatch", "completed", applied=(40, 0))
    resolve_due_acts(session, now=T0 + timedelta(seconds=10), commit=session.commit)
    assert _act_row(session, act.act_id)["outcome_value"] == 0.0


def test_b_shadow_off_leaves_the_traverse_posterior_untouched(session):
    act = _open(session, "orion-shadow")
    _embodied(session, "orion-shadow", "completed")
    resolve_due_acts(session, now=T0 + timedelta(seconds=10), commit=session.commit)
    assert _act_row(session, act.act_id)["outcome_value"] == 1.0  # the act still closes with its value
    assert _cell(session) is None and _outcome_rows(session) == 0


def test_b_shadow_on_updates_the_cell_for_graded_closes_only(session):
    act_ledger.configure_body_traverse_posterior(True)
    _open(session, "orion-on-1")
    _open(session, "orion-on-safety")
    _embodied(session, "orion-on-1", "completed")
    _embodied(session, "orion-on-safety", "stopped_by_safety", reason="uno reports estop")
    resolve_due_acts(session, now=T0 + timedelta(seconds=10), commit=session.commit)
    cell = _cell(session)
    assert cell is not None and cell[1] == 1  # one graded close; the censored one never counts
    assert _outcome_rows(session) == 1
    _open(session, "orion-on-2")
    _embodied(session, "orion-on-2", "rejected", reason="gate:link_not_ready", applied=None)
    resolve_due_acts(session, now=T0 + timedelta(seconds=20), commit=session.commit)
    assert _cell(session)[1] == 2
