"""Body car traverse acts against real Postgres (spec 2026-12-08-body-car-phase4-experience-spec.md section 4.4).

Test A: a simulated Orion-source traverse act opens (act_opened_event -> open_act), an embodied_action row lands, and
resolve_due_acts closes it: motor_applied 1 for a completed drive whose applied speeds match the request, 0 for a gate
refusal, censored (void, not graded) for stopped_by_safety, a takeover and "no row by the horizon".
Test B: with ORION_BODY_TRAVERSE_POSTERIOR off the act:traverse posterior cell is untouched; on, it moves for graded
closes only, never for a censored one.

Test C (Phase 6, spec 2026-12-09-body-car-phase6-command-mode-spec.md section 6.3 "Acts", acceptance check 5): the
first outcome row of an admitted Orion move carries both traverse acts, and sql-writer opens them in the transaction
that stores that row (app/physical_body_persist.py upsert_action_in_session). A replay opens nothing new; a refusal
or a drive of Juniper's opens none; the row and its acts land together or not at all; an RC takeover closes both
acts censored. The same holds through the path the worker runs (handle_physical_body_envelope -> db_upsert_action:
one session, one commit). The view embodied_witness_reason_counts is created from the real grant file and read, and
`dig body car`'s two table reads run on the real tables.

Opt-in like the other DB tests (ORION_SQL_WRITER_TEST_DATABASE_URI, a scratch database; a throwaway schema). The
embodied_action table is created from the real migration files (v1 then v2), so the reader, the writer's model and
the DDL cannot drift.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import physical_body_persist as pbp
from app.db import Base
from app.models.cockpit_turn_sighting import CockpitTurnSightingSQL
from app.models.embodied_body import EmbodiedBodyEventSQL
from app.models.grammar_trace import GrammarActSQL, GrammarEventSQL, GrammarTraceSQL
from orion.grammar import act_ledger
from orion.grammar.act_ledger import open_act, resolve_due_acts
from orion.grammar.acts import act_opened_event, stable_act_id
from orion.grammar.body_acts import TRAVERSE_ACTOR, build_traverse_act, build_traverse_acts
from orion.schemas.physical_body import PhysicalBodyOutcomeV1
from test_act_ledger_integration import L10_DDL
from test_act_workspace_binding_integration import RUNG3_DDL

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATIONS = [REPO_ROOT / "services" / "orion-sql-db" / f"manual_migration_embodied_body_{v}.sql" for v in ("v1", "v2")]
VIEW_GRANT = REPO_ROOT / "scripts" / "sql" / "2026-12-09_grant_orion_readonly_embodied_witness_reason_counts.sql"
T0 = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def _statements(path: Path) -> list[str]:
    body = "\n".join(line for line in path.read_text().splitlines() if not line.strip().startswith("--"))
    return [s for s in body.split(";") if s.strip()]


def _migration_ddl() -> list[str]:
    return [s for path in MIGRATIONS for s in _statements(path)]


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


def _loop_verdicts(sess) -> int:
    return sess.execute(text("SELECT count(*) FROM attention_loop_outcome")).scalar()


@pytest.mark.parametrize("shadow_lifted", [False, True])
def test_b_a_bound_motor_applied_close_never_writes_orions_acted_verdict(session, shadow_lifted):
    """Orion's review of PR #4941, round 2: the body car is bound to world:body, and a bound close used to write
    'acted' whatever the act was. motor_applied is the command path echoing itself, SHADOW or not."""
    act_ledger.configure_body_traverse_posterior(shadow_lifted)
    act = build_traverse_act("orion-bound").model_copy(update={"workspace_ref": "world:body"})
    open_act(session, act_opened_event(act, source_service=TRAVERSE_ACTOR, source_component="test", at=T0,
                                       correlation_id="corr-bound"))
    session.commit()
    assert session.execute(text("SELECT workspace_ref FROM grammar_acts WHERE act_id = :a"),
                           {"a": act.act_id}).scalar() == "world:body", "the act is bound, so the old code wrote"
    _embodied(session, "orion-bound", "completed")
    resolve_due_acts(session, now=T0 + timedelta(seconds=10), commit=session.commit)
    assert _act_row(session, act.act_id)["outcome_value"] == 1.0
    assert _loop_verdicts(session) == 0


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


# ------------------------------------------------------------------ Test C: Phase 6, acts opened with the outcome row
MOVE = "orion-move-1"
MOTOR_ID = stable_act_id("orion-body-runtime", "traverse", MOVE)
WITNESS_ID = stable_act_id("orion-body-runtime", "traverse", f"{MOVE}:motion_witnessed")


def _orion(status: str, dt: float, *, action_id: str = MOVE, acts: bool = False, **kw) -> PhysicalBodyOutcomeV1:
    """One outcome row of an Orion move, through the wire shape (JSON and back), as sql-writer receives it."""
    base = dict(action_id=action_id, correlation_id=f"turn-{action_id}", status=status,
                reason=kw.pop("reason", f"r-{status}"), observed_at=T0 + timedelta(seconds=dt), source="orion",
                who="orion", requested_left=40, requested_right=40, requested_ttl_ms=500,
                orion_session_id="session:juniper:abc", why="see what is behind the lamp")
    if status in ("applied", "completed"):
        base.update(applied_left=40, applied_right=40)
    base.update(kw)
    if acts:
        base["traverse_acts"] = build_traverse_acts(action_id)
    return PhysicalBodyOutcomeV1.model_validate(PhysicalBodyOutcomeV1(**base).model_dump(mode="json"))


def _store(sess, out: PhysicalBodyOutcomeV1, *, at: datetime, commit: bool = True):
    result = pbp.upsert_action_in_session(sess, out, node="hermes", received_at=at, now=at)
    if commit:
        sess.commit()
    return result


def _acts_of(sess, action_id: str = MOVE) -> list[dict]:
    return [dict(r) for r in sess.execute(text(
        "SELECT act_id, actor, verb, signal_id, opened_at, closed_at, outcome_value, outcome_source, outcome_note,"
        " correlation_id FROM grammar_acts WHERE object_ref = :o ORDER BY signal_id DESC"),
        {"o": f"embodied_action:{action_id}"}).mappings()]


def _action(sess, action_id: str = MOVE):
    return sess.execute(text("SELECT * FROM embodied_action WHERE action_id = :a"), {"a": action_id}).mappings().first()


def test_c_the_first_outcome_opens_both_acts_and_a_replay_opens_nothing(session):
    """Acceptance check 5, the lifecycle: accepted (with the acts) -> applied -> completed -> resolver close."""
    first = _orion("accepted", 0.0, acts=True)
    assert _store(session, first, at=T0) == (True, [MOTOR_ID, WITNESS_ID])
    motor, witness = _acts_of(session)
    assert (motor["act_id"], witness["act_id"]) == (MOTOR_ID, WITNESS_ID)
    assert {(a["actor"], a["verb"]) for a in (motor, witness)} == {("orion-body-runtime", "traverse")}
    assert (motor["signal_id"], witness["signal_id"]) == ("motor_applied", "motion_witnessed")
    assert motor["opened_at"] == T0 and motor["closed_at"] is None and motor["correlation_id"] == f"turn-{MOVE}"
    row = _action(session)
    assert (row["source"], row["status"], row["why"]) == ("orion", "accepted", "see what is behind the lamp")
    assert row["orion_session_id"] == "session:juniper:abc"
    # The outbox replays the same row 30 s later: nothing changes, nothing opens, the open time stays.
    assert _store(session, first, at=T0 + timedelta(seconds=30)) == (False, [])
    assert [a["opened_at"] for a in _acts_of(session)] == [T0, T0]
    # The later rows of the move carry no acts and open none.
    assert _store(session, _orion("applied", 0.1), at=T0 + timedelta(seconds=1)) == (True, [])
    assert _store(session, _orion("completed", 0.6), at=T0 + timedelta(seconds=2)) == (True, [])
    assert len(_acts_of(session)) == 2
    summary = resolve_due_acts(session, now=T0 + timedelta(seconds=10), commit=session.commit)
    assert (summary.closed_body_graded, summary.closed_body_void) == (1, 0)
    motor, witness = _acts_of(session)
    assert (motor["outcome_value"], motor["outcome_source"]) == (1.0, "resolver")
    assert witness["closed_at"] is None, "no camera verdict yet: the witness act waits"
    # A replay after the close neither reopens the closed act nor opens a second one.
    closed_at = motor["closed_at"]
    assert _store(session, first, at=T0 + timedelta(seconds=40)) == (False, [])
    motor, witness = _acts_of(session)
    assert motor["closed_at"] == closed_at and motor["outcome_value"] == 1.0
    # Uncalibrated witness (issue #4744): at the horizon the witness act closes censored, never a 0.
    assert _store(session, _orion("completed", 0.6, witness_reason="uncalibrated", witness={"threshold": None}),
                  at=T0 + timedelta(seconds=41)) == (True, [])
    resolve_due_acts(session, now=T0 + timedelta(seconds=600), commit=session.commit)
    witness = _acts_of(session)[1]
    assert witness["closed_at"] is not None and witness["outcome_note"].startswith("void:body_unwitnessed")
    assert "uncalibrated" in witness["outcome_note"]


def test_c_the_row_and_its_acts_land_together_or_not_at_all(session, monkeypatch):
    first = _orion("accepted", 0.0, acts=True)
    assert _store(session, first, at=T0, commit=False) == (True, [MOTOR_ID, WITNESS_ID])
    session.rollback()
    assert _action(session) is None and _acts_of(session) == []

    def boom(*_a, **_k):
        raise RuntimeError("grammar_acts write failed")

    monkeypatch.setattr(act_ledger, "open_act", boom)
    with pytest.raises(RuntimeError, match="grammar_acts write failed"):
        _store(session, first, at=T0)
    session.rollback()
    assert _action(session) is None, "no action row without its acts: the Pi is not acked and republishes"
    monkeypatch.undo()
    assert _store(session, first, at=T0 + timedelta(seconds=60)) == (True, [MOTOR_ID, WITNESS_ID])
    assert _action(session) is not None and len(_acts_of(session)) == 2


def _fresh_sessions(session, monkeypatch):
    """Point app.db at the scratch schema, a new session per call, as the worker's thread-local registry gives."""
    import app.db as app_db

    factory = sessionmaker(bind=session.get_bind())
    monkeypatch.setattr(app_db, "get_session", lambda: factory())
    monkeypatch.setattr(app_db, "remove_session", lambda: None)


def test_c_the_worker_path_commits_the_row_and_its_acts_in_one_transaction(session, monkeypatch):
    """Acceptance check 5 through the production entry, not the in-session helper: db_upsert_action owns the
    session and the single commit, and handle_physical_body_envelope acks only after it."""
    import asyncio

    from test_physical_body_persist import SVC, FakeBus, env_of

    _fresh_sessions(session, monkeypatch)
    first = _orion("accepted", 0.0, acts=True)
    assert pbp.db_upsert_action(first, node="hermes", received_at=T0) is True
    session.rollback()   # a new snapshot: only committed rows are visible
    assert _action(session)["status"] == "accepted"
    assert [a["act_id"] for a in _acts_of(session)] == [MOTOR_ID, WITNESS_ID]
    assert [a["opened_at"] for a in _acts_of(session)] == [T0, T0]
    # The outbox replays it: nothing to write, nothing opens, and the caller is told so (it still acks).
    assert pbp.db_upsert_action(first, node="hermes", received_at=T0 + timedelta(seconds=30)) is False
    session.rollback()
    assert [a["opened_at"] for a in _acts_of(session)] == [T0, T0]

    # An act that cannot open takes the row down with it: no row, a dead letter, and NO ack (the Pi republishes).
    def boom(*_a, **_k):
        raise RuntimeError("grammar_acts write failed")

    second, bus, dead = _orion("accepted", 0.0, action_id="orion-move-2", acts=True), FakeBus(), []
    monkeypatch.setattr(act_ledger, "open_act", boom)
    ack = asyncio.run(pbp.handle_physical_body_envelope(
        env_of(second), bus=bus, service=SVC, dead_letter=lambda *a: dead.append(a)))
    session.rollback()
    assert ack is None and bus.sent == [] and len(dead) == 1 and "grammar_acts write failed" in dead[0][3]
    assert _action(session, "orion-move-2") is None and _acts_of(session, "orion-move-2") == []
    # The republish, with the ledger working again: stored, both acts open, acked by the outbox id.
    monkeypatch.setattr(act_ledger, "open_act", open_act)
    ack = asyncio.run(pbp.handle_physical_body_envelope(
        env_of(second), bus=bus, service=SVC, dead_letter=lambda *a: dead.append(a)))
    session.rollback()
    assert ack.event_ids == ["pbo-orion-move-2-accepted"] and not ack.rejected and len(dead) == 1
    assert _action(session, "orion-move-2") is not None and len(_acts_of(session, "orion-move-2")) == 2


def test_c_the_act_ledger_switch_off_stores_the_row_and_opens_no_act(session, monkeypatch):
    """SQL_WRITER_ACT_LEDGER_ENABLED=false: sql-writer keeps no grammar_acts, so the move is stored with no act.
    A replay after the switch is back on opens them (the row carries the acts on every replay of its first row)."""
    from app.settings import settings

    _fresh_sessions(session, monkeypatch)
    first = _orion("accepted", 0.0, acts=True)
    monkeypatch.setattr(settings, "sql_writer_act_ledger_enabled", False)
    assert pbp.db_upsert_action(first, node="hermes", received_at=T0) is True
    session.rollback()
    assert _action(session) is not None and _acts_of(session) == []
    monkeypatch.setattr(settings, "sql_writer_act_ledger_enabled", True)
    assert pbp.db_upsert_action(first, node="hermes", received_at=T0 + timedelta(seconds=5)) is True
    session.rollback()
    assert [a["act_id"] for a in _acts_of(session)] == [MOTOR_ID, WITNESS_ID]


def test_c_refusals_and_drives_of_junipers_open_no_act(session):
    rows = [
        _orion("rejected", 0.0, action_id="orion-soon", reason="admission:too_soon", retry_after_s=2.0, acts=True),
        _orion("rejected", 0.0, action_id="orion-stale", reason="admission:rc_proof_stale", retry_after_s=0.0),
        _orion("rejected", 0.0, action_id="orion-gate", reason="gate:rc_owns_motors", acts=True),
        _orion("accepted", 0.0, action_id="attended-9", source="attended_operator", who="juniper", why=None,
               orion_session_id=None, traverse_acts=build_traverse_acts("attended-9")),
        _orion("accepted", 0.0, action_id="orion-bare"),   # an Orion row with no traverse_acts
    ]
    for i, out in enumerate(rows):
        assert _store(session, out, at=T0 + timedelta(seconds=i)) == (True, []), out.action_id
    assert session.execute(text("SELECT count(*) FROM embodied_action")).scalar() == 5
    assert session.execute(text("SELECT count(*) FROM grammar_acts")).scalar() == 0
    refused = _action(session, "orion-soon")
    assert (refused["status"], refused["reason"]) == ("rejected", "admission:too_soon")
    assert "retry_after_s" not in refused and "traverse_acts" not in refused
    assert resolve_due_acts(session, now=T0 + timedelta(seconds=600), commit=session.commit).closed_body_graded == 0


def test_c_an_rc_takeover_closes_both_acts_censored(session):
    """Acceptance checks 4 and 11, storage half: the camera saw the car move, but under Juniper's sticks."""
    assert _store(session, _orion("accepted", 0.0, acts=True), at=T0)[1] == [MOTOR_ID, WITNESS_ID]
    _store(session, _orion("interrupted_manual_takeover", 0.4, reason="rc sticks took over",
                           witness_reason="witnessed", motion_observed=True, witness={"peak_shift_px": 9.0}),
           at=T0 + timedelta(seconds=1))
    summary = resolve_due_acts(session, now=T0 + timedelta(seconds=10), commit=session.commit)
    assert (summary.closed_body_graded, summary.closed_body_void) == (0, 2)
    for act in _acts_of(session):
        assert act["closed_at"] is not None and act["outcome_note"].startswith("void:body_interrupted_manual_takeover")
    assert _cell(session) is None and _outcome_rows(session) == 0


def test_c_a_late_outbox_replay_opens_on_athenas_clock_and_still_grades(session):
    """The Pi was offline for an hour, then its outbox replays. The accepted row (with the acts) lands first and the
    resolver ticks before the completed row lands. Opened at the receive time, the act is inside its horizon and
    waits for its row. Opened at the Pi's time it would already be an hour past the horizon and would close
    "no row" (censored) seconds before the row that grades it arrives."""
    late = T0 + timedelta(hours=1)
    assert _store(session, _orion("accepted", 0.0, acts=True), at=late) == (True, [MOTOR_ID, WITNESS_ID])
    assert _acts_of(session)[0]["opened_at"] == late
    summary = resolve_due_acts(session, now=late + timedelta(seconds=5), commit=session.commit)
    assert (summary.closed_body_graded, summary.closed_body_void) == (0, 0)
    assert _acts_of(session)[0]["closed_at"] is None, "the act waits for its terminal row"
    assert _store(session, _orion("completed", 0.6), at=late + timedelta(seconds=6)) == (True, [])
    resolve_due_acts(session, now=late + timedelta(seconds=10), commit=session.commit)
    motor = _acts_of(session)[0]
    assert (motor["outcome_value"], motor["outcome_source"]) == (1.0, "resolver")


def test_c_session_end_demonstration_and_the_witness_count_view_on_the_real_tables(session):
    """The Phase 6 rows fit the tables the migrations build, and the view from the grant file counts them."""
    from sqlalchemy.dialects.postgresql import insert as pg_insert
    from test_physical_body_persist import rc_outcome, state

    detail = {"lease_id": "session:juniper:abc", "who": "juniper", "moves_used": 1, "moves_max": 10}
    ended = state(event_id="pbs-end1", change_kind="session_ended", change_to="rc_takeover", change_detail=detail)
    row = pbp.body_event_row(ended, node="hermes", received_at=T0, now=T0)
    for _ in range(2):   # a replay is a no-op
        session.execute(pg_insert(EmbodiedBodyEventSQL).values(**row).on_conflict_do_nothing(index_elements=["event_id"]))
    session.commit()
    stored = session.execute(text("SELECT kind, to_value, detail FROM embodied_body_event")).mappings().all()
    assert [(r["kind"], r["to_value"], r["detail"]) for r in stored] == [("session_ended", "rc_takeover", detail)]

    demo = rc_outcome(human_label="not_moved", label_by="juniper", witness_reason="late_pair",
                      witness={"missing": "before_pin_expired"})
    assert _store(session, demo, at=T0) == (True, [])
    got = _action(session, demo.action_id)
    assert got["applied_trace"] == [[0, 0, 0], [100, 55, 60], [200, 55, 60], [300, 0, 0]]
    assert (got["demo_kind"], got["human_label"], got["label_by"], got["trace_truncated"]) == (
        "drive", "not_moved", "juniper", False)
    _store(session, _orion("completed", 0.6, witness_reason="uncalibrated"), at=T0)
    _store(session, _orion("completed", 0.6, action_id="orion-move-2", witness_reason="uncalibrated"),
           at=T0 + timedelta(days=1))
    _store(session, _orion("rejected", 0.0, action_id="orion-soon", reason="admission:too_soon"), at=T0)

    view = [s for s in _statements(VIEW_GRANT) if s.strip().upper().startswith("CREATE OR REPLACE VIEW")]
    assert len(view) == 1
    session.execute(text(view[0].replace("public.", "")))   # the scratch schema stands in for public
    counts = [tuple(r) for r in session.execute(text(
        "SELECT day::text, source, witness_reason, n FROM embodied_witness_reason_counts ORDER BY 1, 2, 3"))]
    assert counts == [("2026-12-08", "orion", "none", 1), ("2026-12-08", "orion", "uncalibrated", 1),
                      ("2026-12-08", "rc", "late_pair", 1), ("2026-12-09", "orion", "uncalibrated", 1)]

    # `dig body car` reads these tables as orion_readonly (orion/dig/body_car.py). Its two table reads run here on
    # the tables the migrations made, so a column it names that v1 + v2 do not have fails here, not live.
    from orion.dig import body_car

    drives = {r["action_id"]: r for r in session.execute(text(body_car.ACTIONS_SQL.format(n=10))).mappings()}
    assert set(drives) == {demo.action_id, MOVE, "orion-move-2", "orion-soon"}
    shown = drives[demo.action_id]
    assert (shown["trace_samples"], shown["trace_truncated"], shown["demo_kind"], shown["human_label"]) == (
        4, False, "drive", "not_moved")
    assert drives[MOVE]["why"] == "see what is behind the lamp" and drives[MOVE]["trace_samples"] is None
    assert drives[MOVE]["orion_session_id"] == "session:juniper:abc"
    changes = [r["kind"] for r in session.execute(text(body_car.EVENTS_SQL.format(n=10))).mappings()]
    assert changes == ["session_ended"]
