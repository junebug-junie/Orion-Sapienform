"""Free roam acts against real Postgres (spec 2026-12-25-body-car-free-roam-and-operator-panel-spec.md).

The segment table comes from the real migration file, so the writer's model and the DDL cannot drift. A roam Orion
started opens one act with its first stored segment and closes it with its last, from every stored segment of the
roam. A replay does nothing twice. A roam of Juniper's opens no act. A roam the body cut short closes void. A stop
Orion asked for is a second act. A roam whose last segment never arrives is closed censored by the resolver.

Opt-in like the other DB tests (ORION_SQL_WRITER_TEST_DATABASE_URI, a scratch database; a throwaway schema).
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import body_roam_persist as brp
from app.db import Base
from app.models.cockpit_turn_sighting import CockpitTurnSightingSQL
from app.models.grammar_trace import GrammarActSQL, GrammarEventSQL, GrammarTraceSQL
from orion.grammar import act_ledger, body_roam_acts
from orion.grammar.act_ledger import resolve_due_acts
from orion.schemas.physical_body_roam import BodyRoamDecisionV1, BodyRoamOptionV1, PhysicalBodyRoamSegmentV1
from test_act_ledger_integration import L10_DDL
from test_act_workspace_binding_integration import RUNG3_DDL

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATION = REPO_ROOT / "services" / "orion-sql-db" / "manual_migration_body_roam_v1.sql"
SENSE_TRACE = REPO_ROOT / "services" / "orion-sql-db" / "manual_migration_body_roam_sense_trace_v1.sql"
HOUSE_MAP = REPO_ROOT / "services" / "orion-sql-db" / "manual_migration_body_house_map_v1.sql"
ROLLBACK = REPO_ROOT / "services" / "orion-sql-db" / "manual_migration_body_roam_v1_rollback.sql"
T0 = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
# 8 s with the motors on, camera shift 3 px per second: the roam moved.
MOVING = [[t * 1000, 150, 150, 80, 30, 1] for t in range(9)]
# Motors on, the picture still: the wheels spun and the car did not move.
STILL = [[t * 1000, 150, 150, 80, 0, 1] for t in range(9)]


def _statements(path: Path) -> list[str]:
    body = "\n".join(line for line in path.read_text().splitlines() if not line.strip().startswith("--"))
    return [s for s in body.split(";") if s.strip()]


@pytest.fixture
def session():
    import os

    uri = os.environ["ORION_SQL_WRITER_TEST_DATABASE_URI"]
    schema = f"body_roam_test_{uuid.uuid4().hex[:10]}"
    admin = create_engine(uri)
    with admin.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_engine(uri, connect_args={"options": f"-csearch_path={schema}"})
    with engine.begin() as conn:
        for stmt in (L10_DDL + ";" + RUNG3_DDL).split(";") + _statements(MIGRATION) + _statements(SENSE_TRACE) + _statements(HOUSE_MAP):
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


def seg(roam: str, seq: int, *, by: str = "orion", last: str | None = None, trace=None) -> PhysicalBodyRoamSegmentV1:
    start = T0 + timedelta(seconds=20 * seq)
    return PhysicalBodyRoamSegmentV1(
        segment_id=f"{roam}-s{seq}", roam_id=roam, lease_id="window:juniper:1", seq_no=seq, started_by=by,
        intent="look around", why="I want to see the hall" if by == "orion" else None, correlation_id=f"corr-{roam}",
        started_at=start, ended_at=start + timedelta(seconds=20), speed_ceiling=180,
        trace=MOVING if trace is None else trace, driven_share=1.0, shift_px_total=24.0, roam_ended_reason=last)


def store(sess, s: PhysicalBodyRoamSegmentV1, at: datetime = T0):
    out = brp.store_segment_in_session(sess, s, node="hermes", received_at=at, now=at)
    sess.commit()
    return out


def act_row(sess, act_id):
    return sess.execute(text("SELECT actor, verb, signal_id, correlation_id, outcome_value, outcome_note, closed_at "
                             "FROM grammar_acts WHERE act_id = :a"), {"a": act_id}).mappings().one_or_none()


def n_acts(sess) -> int:
    return sess.execute(text("SELECT count(*) FROM grammar_acts")).scalar()


def test_an_uncalibrated_roam_closes_void_and_keeps_the_measured_shift(session):
    store(session, seg("r0", 0, last="time_up"))
    row = act_row(session, body_roam_acts.build_roam_act("r0").act_id)
    assert row["closed_at"] is not None
    assert row["outcome_note"].startswith(body_roam_acts.VOID_NOTE_PREFIX + "shift_uncalibrated camera shift 3.00 px")


def test_an_orion_roam_opens_one_act_and_closes_it_from_every_stored_segment(session, monkeypatch):
    monkeypatch.setattr(body_roam_acts, "ROAM_MOVED_SHIFT_PER_S", 2.0)
    act = body_roam_acts.build_roam_act("r1")
    inserted, done = store(session, seg("r1", 0))
    assert inserted and done == {"opened": [act.act_id], "closed": []}
    row = act_row(session, act.act_id)
    assert (row["actor"], row["verb"], row["signal_id"], row["correlation_id"]) == (
        "body.roam", "traverse", "motion_witnessed", "corr-r1")
    assert row["closed_at"] is None

    inserted, done = store(session, seg("r1", 1, last="time_up"), at=T0 + timedelta(seconds=40))
    assert inserted and done == {"opened": [], "closed": [act.act_id]}
    row = act_row(session, act.act_id)
    assert row["outcome_value"] == 1.0 and row["closed_at"] is not None
    assert row["outcome_note"].startswith("camera shift 3.00 px per driven second over 16.0 s")  # both segments
    assert session.execute(text("SELECT count(*) FROM embodied_roam_segment WHERE roam_id = 'r1'")).scalar() == 2


def test_a_replay_stores_and_opens_nothing_twice(session):
    store(session, seg("r2", 0))
    store(session, seg("r2", 1, last="time_up"))
    before = (n_acts(session), act_row(session, body_roam_acts.build_roam_act("r2").act_id)["closed_at"])
    for s in (seg("r2", 0), seg("r2", 1, last="time_up")):
        inserted, done = store(session, s, at=T0 + timedelta(hours=1))
        assert not inserted and done == {"opened": [], "closed": []}
    assert (n_acts(session), act_row(session, body_roam_acts.build_roam_act("r2").act_id)["closed_at"]) == before


def test_wheels_that_spun_with_a_still_picture_grade_zero(session, monkeypatch):
    monkeypatch.setattr(body_roam_acts, "ROAM_MOVED_SHIFT_PER_S", 2.0)
    store(session, seg("r3", 0, last="stuck", trace=STILL))
    row = act_row(session, body_roam_acts.build_roam_act("r3").act_id)
    assert row["outcome_value"] == 0.0 and "below 2" in row["outcome_note"]


def test_a_roam_the_body_cut_short_is_void_not_graded(session):
    store(session, seg("r4", 0, last="fault"))
    row = act_row(session, body_roam_acts.build_roam_act("r4").act_id)
    # A void close: the note says so, and the ledger does not grade it.
    assert row["closed_at"] is not None and row["outcome_note"].startswith(body_roam_acts.VOID_NOTE_PREFIX + "roam_cut")


def test_junipers_roam_opens_no_act(session):
    store(session, seg("r5", 0, by="juniper"))
    store(session, seg("r5", 1, by="juniper", last="stopped_by_juniper"))
    assert n_acts(session) == 0


def test_orions_stop_is_a_second_act(session):
    store(session, seg("r6", 0, last="stopped_by_orion"))
    stop = act_row(session, body_roam_acts.build_roam_stop_act("r6").act_id)
    assert (stop["signal_id"], stop["outcome_value"]) == ("motor_applied", 1.0) and n_acts(session) == 2
    # Orion stopping a roam Juniper started: the stop act alone.
    store(session, seg("r7", 0, by="juniper", last="stopped_by_orion"))
    assert act_row(session, body_roam_acts.build_roam_act("r7").act_id) is None
    assert act_row(session, body_roam_acts.build_roam_stop_act("r7").act_id)["outcome_value"] == 1.0


def test_a_roam_whose_last_segment_never_comes_is_closed_censored_at_the_horizon(session):
    store(session, seg("r8", 0))
    act_id = body_roam_acts.build_roam_act("r8").act_id
    resolve_due_acts(session, now=T0 + timedelta(seconds=600), commit=session.commit)
    assert act_row(session, act_id)["closed_at"] is None  # still inside the horizon
    resolve_due_acts(session, now=T0 + timedelta(seconds=body_roam_acts.ROAM_HORIZON_SEC + 60), commit=session.commit)
    row = act_row(session, act_id)
    assert row["closed_at"] is not None and row["outcome_note"].startswith(body_roam_acts.VOID_NOTE_PREFIX)


def test_the_act_and_the_segment_land_together_or_not_at_all(session):
    brp.store_segment_in_session(session, seg("r9", 0), node="hermes", received_at=T0, now=T0)
    session.rollback()
    assert n_acts(session) == 0
    assert session.execute(text("SELECT count(*) FROM embodied_roam_segment")).scalar() == 0


def test_a_decision_row_is_stored_once_with_its_options(session):
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from app.models.body_roam import BodyRoamDecisionSQL

    dec = BodyRoamDecisionV1(
        decision_id="brd-1", roam_id="r1", correlation_id="corr-r1", decided_at=T0, look_sha256="ab" * 32,
        look_taken_at=T0, caption="a hallway", place_id="p1", place_is_new=True, intent="look around",
        options=[BodyRoamOptionV1(option_id="ahead", summary="go ahead", free=0.8, things=["door"]),
                 BodyRoamOptionV1(option_id="hold", summary="stop and wait")],
        chosen_by="kev", chosen="ahead", bias=0.0, pace="cruise", probabilities={"ahead": 0.9, "hold": 0.1},
        kev_latency_ms=210.0, timings_ms={"kev": 210.0}, outcome="chose")
    row = brp.decision_row(dec, now=T0)
    for _ in range(2):
        session.execute(pg_insert(BodyRoamDecisionSQL).values(**row).on_conflict_do_nothing(index_elements=["decision_id"]))
    session.commit()
    got = session.execute(text("SELECT chosen, options, probabilities, place_is_new FROM body_roam_decision")).mappings().all()
    assert len(got) == 1 and got[0]["chosen"] == "ahead" and got[0]["place_is_new"] is True
    assert got[0]["options"][0]["things"] == ["door"] and got[0]["probabilities"] == {"ahead": 0.9, "hold": 0.1}


def test_the_services_own_rights_are_enough_to_store_a_decision(session, monkeypatch):
    """Live 2026-12-27: orion_sql_writer had INSERT only. ON CONFLICT (decision_id) also needs SELECT, so every planner
    choice was refused. The other tests here log in as the superuser and could not see it."""
    import app.db as app_db

    role_sql = (REPO_ROOT / "scripts/sql/2026-12-11_create_role_orion_sql_writer.sql").read_text()
    grant = re.search(r"^GRANT [A-Z, ]+ ON public\.body_roam_decision TO orion_sql_writer;$", role_sql, re.M)[0]
    schema = session.execute(text("SELECT current_schema()")).scalar()
    role = f"{schema}_writer"
    session.execute(text(f"CREATE ROLE {role}"))
    session.execute(text(f"GRANT USAGE ON SCHEMA {schema} TO {role}"))
    session.execute(text(grant.replace("public.", f"{schema}.").replace("orion_sql_writer", role)))
    session.commit()
    dec = BodyRoamDecisionV1(decision_id="brd-role", roam_id="r1", correlation_id="r1", decided_at=T0, intent="look around",
                             options=[BodyRoamOptionV1(option_id="hold", summary="stop and wait")],
                             chosen_by="reflex_only", outcome="kev_down")
    try:
        session.execute(text(f"SET ROLE {role}"))
        monkeypatch.setattr(app_db, "get_session", lambda: session)
        assert brp.db_store_decision(brp.decision_row(dec, now=T0)) is True
    finally:
        session.rollback()
        session.execute(text("RESET ROLE"))
        session.execute(text(f"DROP OWNED BY {role}"))
        session.execute(text(f"DROP ROLE {role}"))
        session.commit()


def test_the_rollback_file_removes_exactly_what_the_migration_made(session):
    names = "('embodied_roam_segment', 'body_roam_decision', 'body_place', 'body_roam_motion_model')"
    q = text(f"SELECT count(*) FROM information_schema.tables WHERE table_schema = current_schema() AND table_name IN {names}")
    assert session.execute(q).scalar() == 4
    for stmt in _statements(ROLLBACK):
        session.execute(text(stmt))
    session.commit()
    assert session.execute(q).scalar() == 0


def test_a_map_field_the_planner_left_out_is_sql_null_and_a_given_one_is_json(session, monkeypatch):
    """An insert of None into a jsonb column writes the JSON word null unless the model says otherwise. Then a look
    from before the map would read as one with an empty belief."""
    import app.db as db

    monkeypatch.setattr(db, "get_session", lambda: sessionmaker(bind=session.get_bind())())
    monkeypatch.setattr(db, "remove_session", lambda: None)
    base = dict(roam_id="m1", correlation_id="c", decided_at=T0, intent="look around", chosen_by="reflex_only",
                options=[BodyRoamOptionV1(option_id="hold", summary="stay")], outcome="kev_down")
    old = BodyRoamDecisionV1(decision_id="old", **base)
    new = BodyRoamDecisionV1(decision_id="new", look_embedding=[0.5, -0.5], embedding_model="m", belief={"p1": 1.0},
                             place_sure=True, route_guess={"left": {"way": "left"}}, map_state="writing", **base)
    for dec in (old, new):
        assert brp.db_store_decision(brp.decision_row(dec, now=T0)) is True
    rows = {r["decision_id"]: r for r in session.execute(text(
        "SELECT decision_id, look_embedding IS NULL AS a, belief IS NULL AS b, route_guess IS NULL AS c, place_sure,"
        " look_embedding, belief, map_state FROM body_roam_decision WHERE roam_id = 'm1'")).mappings()}
    assert (rows["old"]["a"], rows["old"]["b"], rows["old"]["c"], rows["old"]["place_sure"]) == (True, True, True, None)
    assert rows["new"]["look_embedding"] == [0.5, -0.5] and rows["new"]["belief"] == {"p1": 1.0}
    assert rows["new"]["place_sure"] is True and rows["new"]["map_state"] == "writing"
