"""Goal episode verdicts against real Postgres (act consequence bets Patch 2, issue #3953).

Opt-in like the other DB tests: set ORION_SQL_WRITER_TEST_DATABASE_URI to a scratch database. Tables come from the
real migration files inside a throwaway schema (search_path); grammar_acts and chat_history_log get only the columns
the grader reads.

Proves: only mapped (verb, actor) acts opened inside the episode serve it; completed / failed / void / waiting /
no-act episodes; the void rule reads Juniper's real reply base rate from chat_history_log; the newest episode is not
graded before its gap; an unmapped target gets no verdict; the discount state is set after three failures and
cleared by one completed; proposal_status is never touched.
"""
from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from orion.attention.field_attention.goal_verdict import GOAL_FAILURE_DISCOUNT_SHADOW, GOAL_VERDICT_RULE, ActTarget
from orion.schemas.field_goal import FieldGoalProvenanceV1

from app.field_goal_episode import fold_goal
from app.field_goal_verdict import UNSETTLED_REASON, grade_pending
from app.models.field_goal_episode import FieldGoalEpisodeSQL

pytestmark = pytest.mark.integration
REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATIONS = [REPO_ROOT / "services/orion-sql-db/manual_migration_field_goal_episode_v1.sql",
              REPO_ROOT / "services/orion-sql-db/manual_migration_field_goal_episode_verdict_v1.sql"]
DEN = ZoneInfo("America/Denver")
NOW = datetime(2026, 12, 1, 11, 0, tzinfo=DEN)  # 18:00 UTC
TARGETS = {"world:chat": ActTarget("world:chat", "say", frozenset({"hub.chat_reply", "hub.outreach"}), ("chat_turn",))}

SOURCE_TABLES = """
CREATE TABLE grammar_acts (act_id varchar PRIMARY KEY, actor varchar NOT NULL, verb varchar NOT NULL,
  signal_id varchar, horizon_sec double precision, opened_at timestamptz, closed_at timestamptz,
  outcome_value double precision);
CREATE TABLE chat_history_log (id varchar PRIMARY KEY, prompt text, client_meta jsonb, source varchar,
  created_at timestamp without time zone, speaker text, speaker_basis text, door text);
CREATE TABLE experience_use (use_id text PRIMARY KEY, event_id text NOT NULL, citing_organ text NOT NULL,
  citing_ref text NOT NULL, shown_id text NOT NULL, cited_at timestamptz NOT NULL DEFAULT now())
"""


def den(day: int, hh: int, mm: int = 0) -> datetime:
    return datetime(2026, 11 if day > 1 else 12, day, hh, mm, tzinfo=DEN)


@pytest.fixture
def factory():
    uri = os.environ.get("ORION_SQL_WRITER_TEST_DATABASE_URI")
    if not uri:
        pytest.skip("ORION_SQL_WRITER_TEST_DATABASE_URI not set")
    schema = f"goal_verdict_{uuid.uuid4().hex[:10]}"
    admin = create_engine(uri, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_engine(uri, connect_args={"options": f"-csearch_path={schema}"})
    auto = engine.execution_options(isolation_level="AUTOCOMMIT")
    with auto.connect() as conn:
        # Statement by statement, outside a transaction, as the post-pull applier runs a CONCURRENTLY file.
        for path in MIGRATIONS + MIGRATIONS[1:]:  # the verdict file twice: re-runnable
            body = re.sub(r"--[^\n]*", "", path.read_text())
            for stmt in body.split(";"):
                if stmt.strip():
                    conn.exec_driver_sql(stmt)
        for stmt in SOURCE_TABLES.split(";"):
            if stmt.strip():
                conn.exec_driver_sql(stmt)
        # Juniper chats at 20:50 Denver every day for 30 days: her rate is high at 20:45, near 0 at 04:05.
        for k in range(1, 36):
            at = (datetime(2026, 12, 1, 20, 50, tzinfo=DEN) - timedelta(days=k)).astimezone(timezone.utc)
            conn.execute(text("INSERT INTO chat_history_log VALUES (:id, 'hi', '{}'::jsonb, 'hub', :at)"),
                         {"id": f"c{k}", "at": at.replace(tzinfo=None)})
    try:
        yield sessionmaker(bind=engine)
    finally:
        engine.dispose()
        with admin.connect() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


def _goal(target: str, ts: datetime) -> FieldGoalProvenanceV1:
    return FieldGoalProvenanceV1(
        subject="attention", model_layer="field_attention", entity_id=target, kind="memory.field_goals.proposed.v1",
        field_target_id=target, target_kind="system", salience_score=0.9, source_field_tick_id="t",
        source_attention_frame_id="f", priority=0.9, ts=ts, provenance={"intake_channel": "internal.attention_runtime"})


def _episode(sess, target: str, start: datetime, minutes: int = 20) -> None:
    t = start
    while t <= start + timedelta(minutes=minutes):
        fold_goal(sess, _goal(target, t), envelope_id=None, now=t)
        t += timedelta(minutes=5)


def _act(sess, act_id: str, opened: datetime, outcome=None, *, closed=True, actor="hub.chat_reply", verb="say",
         horizon=1800.0) -> None:
    sess.execute(text("INSERT INTO grammar_acts VALUES (:a, :actor, :verb, 'juniper_replied', :h, :o, :c, :v)"),
                 {"a": act_id, "actor": actor, "verb": verb, "h": horizon, "o": opened,
                  "c": opened + timedelta(seconds=horizon) if closed else None, "v": outcome})


def _store_rows(sess) -> list[tuple]:
    """orion-attention-runtime's own query (AttentionRuntimeStore._GOAL_FAILURE_DISCOUNTS_SQL), run as written."""
    src = (REPO_ROOT / "services/orion-attention-runtime/app/store.py").read_text()
    sql = re.search(r'_GOAL_FAILURE_DISCOUNTS_SQL = text\(\s*"""(.*?)"""', src, re.S).group(1)
    return [(r[0], r[1]) for r in sess.execute(text(sql), {"rule": GOAL_VERDICT_RULE}).all()]


def _rule_reset_rows(sess) -> list[tuple]:
    """orion-attention-runtime's rule-reset query (AttentionRuntimeStore._GOAL_RULE_RESET_SQL), run as written."""
    src = (REPO_ROOT / "services/orion-attention-runtime/app/store.py").read_text()
    sql = re.search(r'_GOAL_RULE_RESET_SQL = text\(\s*"""(.*?)"""', src, re.S).group(1)
    return [(r[0], r[1], r[2]) for r in sess.execute(text(sql)).all() if r[1] != GOAL_VERDICT_RULE]


def _by_start(sess) -> dict[str, FieldGoalEpisodeSQL]:
    return {e.first_ts.astimezone(DEN).strftime("%m-%d %H:%M"): e for e in sess.query(FieldGoalEpisodeSQL).all()}


def test_verdicts_bind_only_mapped_acts_inside_the_episode(factory):
    with factory() as sess:
        _verdicts_bind_only_mapped_acts(sess)


def _verdicts_bind_only_mapped_acts(sess):
    _episode(sess, "world:chat", den(30, 20, 0))
    _act(sess, "hit", den(30, 20, 5), 1.0)
    _episode(sess, "world:chat", den(30, 20, 40))
    _act(sess, "miss", den(30, 20, 45), 0.0)
    _act(sess, "other_actor_hit", den(30, 20, 46), 1.0, actor="hub.retro_commentary")
    _act(sess, "other_verb_hit", den(30, 20, 47), 1.0, verb="ask")
    _act(sess, "after_episode_hit", den(30, 21, 5), 1.0)
    _episode(sess, "world:chat", den(1, 4, 0))
    _act(sess, "night_miss", den(1, 4, 5), 0.0)
    _episode(sess, "world:chat", den(1, 5, 0))
    _act(sess, "still_open", den(1, 5, 5), None, closed=False, horizon=36000.0)
    _episode(sess, "world:chat", den(1, 6, 0))
    _episode(sess, "node:prediction.room_joint", den(1, 6, 40), minutes=10)
    _act(sess, "unmapped_target_hit", den(1, 6, 45), 1.0)
    _episode(sess, "world:chat", den(1, 10, 55), minutes=4)  # newest, last goal 10:59: still running at 11:00
    _act(sess, "newest_miss", den(1, 10, 56), 0.0)
    sess.commit()
    # The goal producer's now read for the failed episode cited one chat turn (orion-attention-runtime goal_now.py).
    first = _by_start(sess)["11-30 20:40"].first_artifact_id
    sess.execute(text("INSERT INTO experience_use VALUES ('u1', 'chat_turn:77', 'field_goals', :ref, 's1', :at),"
                      " ('u2', 'chat_turn:78', 'field_goals', 'field_goal:another', 's2', :at)"),
                 {"ref": f"field_goal:{first}", "at": den(30, 20, 40) + timedelta(seconds=5)})
    sess.commit()

    counts = grade_pending(sess, now=NOW, targets=TARGETS)
    sess.commit()
    # no_verdict: the open-act episode and the no-act episode (the newest and the unmapped are not candidates).
    assert counts == {"completed": 1, "failed": 1, "void": 1, "no_verdict": 2}

    eps = _by_start(sess)
    done, failed, void = eps["11-30 20:00"], eps["11-30 20:40"], eps["12-01 04:00"]
    assert (done.verdict, done.acts_n, done.acts_used_n) == ("completed", 1, 1)
    assert (failed.verdict, failed.acts_n, failed.acts_used_n) == ("failed", 1, 0)
    assert [a["act_id"] for a in failed.verdict_detail_json["acts"]] == ["miss"]
    assert failed.verdict_detail_json["now_cites"] == ["chat_turn:77"] and done.verdict_detail_json["now_cites"] == []
    assert failed.verdict_detail_json["acts"][0]["reply_base_rate"] > 0.9  # she chats at 20:50 every day
    assert void.verdict == "void" and void.verdict_detail_json["acts"][0]["reply_base_rate"] < 0.1
    assert void.verdict_detail_json["reason"] == "Juniper is rarely there at that hour"
    for key in ("12-01 05:00", "12-01 06:00", "12-01 06:40", "12-01 10:55"):
        assert eps[key].verdict is None and eps[key].verdict_at is None, key
    # The verdict lives on the episode row only: the stored announcement keeps its status.
    assert {e.first_payload_json["proposal_status"] for e in eps.values()} == {"proposed"}
    assert all(e.verdict_at == NOW for e in (done, failed, void))

    # Re-running grades nothing twice; the open act closing later lets that episode settle.
    assert grade_pending(sess, now=NOW, targets=TARGETS)["completed"] == 0
    sess.execute(text("UPDATE grammar_acts SET closed_at = :c, outcome_value = 1 WHERE act_id = 'still_open'"),
                 {"c": NOW})
    later = NOW + timedelta(minutes=1)
    assert grade_pending(sess, now=later, targets=TARGETS)["completed"] == 1
    sess.commit()


def test_three_failures_set_the_discount_and_one_completed_clears_it(factory):
    with factory() as sess:
        _three_failures_then_completed(sess)


def _three_failures_then_completed(sess):
    # Older than GRADE_LOOKBACK (4 days): never graded, so it cannot join the run below.
    _episode(sess, "world:chat", den(26, 20, 40))
    _act(sess, "miss26", den(26, 20, 45), 0.0)
    for day in (28, 29, 30):
        _episode(sess, "world:chat", den(day, 20, 40))
        _act(sess, f"miss{day}", den(day, 20, 45), 0.0)
    sess.commit()
    grade_pending(sess, now=NOW, targets=TARGETS)
    sess.commit()
    eps = _by_start(sess)
    assert eps["11-26 20:40"].verdict is None
    assert [eps[f"11-{d} 20:40"].failure_discount_after for d in (28, 29, 30)] == [0.0, 0.0, 0.8]
    assert _store_rows(sess) == [("world:chat", 0.8)]  # three verdicts share one verdict_at: last_ts decides

    # A void episode carries the state and is not what the producer reads.
    _episode(sess, "world:chat", den(1, 4, 0))
    _act(sess, "night", den(1, 4, 5), 0.0)
    _episode(sess, "world:chat", den(1, 9, 0))
    _act(sess, "hit", den(1, 9, 5), 1.0)
    sess.commit()
    grade_pending(sess, now=NOW + timedelta(minutes=1), targets=TARGETS)
    sess.commit()
    eps = _by_start(sess)
    assert (eps["12-01 04:00"].verdict, eps["12-01 04:00"].failure_discount_after) == ("void", 0.8)
    assert (eps["12-01 09:00"].verdict, eps["12-01 09:00"].failure_discount_after) == ("completed", 0.0)

    # The producer's query (orion-attention-runtime store) reads the latest non-void row: cleared. Before the
    # completed landed it read 0.8, not the 0.0 of an earlier row graded in the same pass (same verdict_at).
    assert _store_rows(sess) == [("world:chat", 0.0)]


def test_a_late_verdict_for_an_older_episode_cannot_undo_newer_failures(factory):
    with factory() as sess:
        _late_verdict(sess)


def _late_verdict(sess):
    now = datetime(2026, 12, 2, 11, 0, tzinfo=DEN)
    # E1: an outreach act (10 h) still open while three later episodes fail on chat replies.
    _episode(sess, "world:chat", den(29, 19, 0))
    _act(sess, "outreach", den(29, 19, 5), None, closed=False, actor="hub.outreach", horizon=36000.0)
    for day in (29, 30, 1):
        _episode(sess, "world:chat", den(day, 20, 40))
        _act(sess, f"miss{day}", den(day, 20, 45), 0.0)
    sess.commit()
    assert grade_pending(sess, now=now, targets=TARGETS) == {"completed": 0, "failed": 3, "void": 0, "no_verdict": 1}
    sess.commit()
    assert _store_rows(sess) == [("world:chat", 0.8)]

    # E1's act lands later. Its completed takes E1's place (first), so the three later failures still stand; it only
    # joins the failed share (3 of 4). Ordered by verdict time instead, it would have cleared the state to 0.
    sess.execute(text("UPDATE grammar_acts SET closed_at = :c, outcome_value = 1 WHERE act_id = 'outreach'"),
                 {"c": now + timedelta(minutes=5)})
    assert grade_pending(sess, now=now + timedelta(minutes=10), targets=TARGETS)["completed"] == 1
    sess.commit()
    eps = _by_start(sess)
    assert eps["11-29 19:00"].verdict == "completed" and eps["11-29 19:00"].failure_discount_after == 0.0
    assert eps["12-01 20:40"].failure_discount_after == 0.75
    assert _store_rows(sess) == [("world:chat", 0.75)]


def test_an_act_that_never_settles_closes_its_episode_void(factory):
    with factory() as sess:
        _episode(sess, "world:chat", den(28, 20, 0))
        _act(sess, "stuck", den(28, 20, 5), None, closed=False, horizon=1800.0)
        sess.commit()
        # 62 h after the episode: still waiting.
        assert grade_pending(sess, now=NOW, targets=TARGETS)["no_verdict"] == 1
        # 82 h after: recorded as void, not left to age out of the 4-day lookback with no trace.
        later = datetime(2026, 12, 2, 6, 0, tzinfo=DEN)
        assert grade_pending(sess, now=later, targets=TARGETS)["void"] == 1
        sess.commit()
        ep = _by_start(sess)["11-28 20:00"]
        assert (ep.verdict, ep.acts_n, ep.verdict_detail_json["reason"]) == ("void", 1, UNSETTLED_REASON)
        assert ep.failure_discount_after == 0.0



def test_verdicts_record_their_rule_and_only_current_rule_rows_feed_the_discount(factory):
    # Orion r3 on #4106, Q3: verdicts are written once; a window that mixed two rules would be evidence for a rule
    # that no longer exists. Old-rule rows stay as history, but neither the replay nor the producer's read uses them.
    with factory() as sess:
        for day in (28, 29, 30):
            _episode(sess, "world:chat", den(day, 20, 40))
            _act(sess, f"miss{day}", den(day, 20, 45), 0.0)
        sess.commit()
        grade_pending(sess, now=NOW, targets=TARGETS)
        sess.commit()
        eps = _by_start(sess)
        assert {e.verdict_rule for e in eps.values()} == {GOAL_VERDICT_RULE}
        assert eps["11-30 20:40"].verdict_detail_json["discount_shadow"] is GOAL_FAILURE_DISCOUNT_SHADOW is False
        assert _store_rows(sess) == [("world:chat", 0.8)]

        # The rule changes: the three stored verdicts are now of an old rule.
        sess.execute(text("UPDATE field_goal_episode SET verdict_rule = 'v0'"))
        assert _store_rows(sess) == []  # the producer reads no discount from old-rule rows
        # ...and its first read after the bump finds the released discount (Orion r4 on #4106).
        assert _rule_reset_rows(sess) == [("world:chat", "v0", 0.8)]
        _episode(sess, "world:chat", den(1, 20, 40))
        _act(sess, "miss1", den(1, 20, 45), 0.0)
        sess.commit()
        assert grade_pending(sess, now=datetime(2026, 12, 2, 11, 0, tzinfo=DEN), targets=TARGETS)["failed"] == 1
        sess.commit()
        # One current-rule failure is not a run of three: no discount, and the old rows were not restated.
        eps = _by_start(sess)
        assert eps["12-01 20:40"].failure_discount_after == 0.0
        assert eps["11-30 20:40"].failure_discount_after == 0.8
        assert _store_rows(sess) == [("world:chat", 0.0)]
