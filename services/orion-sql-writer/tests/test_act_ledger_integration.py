"""Act ledger against real Postgres (rung 2): persist, close by act_id, grade into L10, resolve.

Opt-in like the other DB tests: set ORION_SQL_WRITER_TEST_DATABASE_URI to a scratch
database. Every table is created inside a fresh throwaway schema (search_path), so
even a misconfigured URI never touches the real substrate_action_* tables.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.db import Base
from app.models.cockpit_turn_sighting import CockpitTurnSightingSQL
from app.models.grammar_trace import (  # noqa: F401 -- registers the grammar tables on Base
    GrammarActSQL,
    GrammarEventSQL,
    GrammarTraceSQL,
)
from orion.grammar.act_ledger import _JUNIPER_CHAT_IN_WINDOW_SQL, EXPIRY_GRACE_SEC, resolve_due_acts
from orion.grammar.acts import PRODUCER_NOTE_MAX, act_closed_event, act_opened_event, build_act
from orion.grammar.ledger import apply_grammar_trace_batch

pytestmark = pytest.mark.integration

# The live columns of the two L10 tables (\d on conjourney, 2026-10-16).
L10_DDL = """
CREATE TABLE substrate_action_outcomes (
    id BIGSERIAL PRIMARY KEY, dispatch_id TEXT NOT NULL, dispatch_frame_id TEXT NOT NULL,
    feedback_frame_id TEXT NOT NULL, dispatch_kind TEXT NOT NULL, target_id TEXT NOT NULL,
    signal_id TEXT NOT NULL, direction TEXT NOT NULL, observed_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(), baseline DOUBLE PRECISION NOT NULL,
    observed_after DOUBLE PRECISION NOT NULL, observed_delta DOUBLE PRECISION NOT NULL,
    predicted_delta DOUBLE PRECISION NOT NULL, prediction_error DOUBLE PRECISION NOT NULL,
    surprise_nats DOUBLE PRECISION NOT NULL, surprise_kind TEXT, posterior_mean DOUBLE PRECISION NOT NULL,
    posterior_variance DOUBLE PRECISION NOT NULL, posterior_n INTEGER NOT NULL,
    co_predictors INTEGER NOT NULL DEFAULT 0, latency_ms DOUBLE PRECISION, claim_upheld BOOLEAN,
    arm TEXT NOT NULL DEFAULT 'dispatched', baseline_bin SMALLINT NOT NULL DEFAULT 0,
    frame_dispatch_count INTEGER NOT NULL DEFAULT 0);
CREATE UNIQUE INDEX substrate_action_outcomes_dispatch_frame_signal_uidx
    ON substrate_action_outcomes (dispatch_id, signal_id, dispatch_frame_id);
CREATE TABLE substrate_action_effect_posterior (
    dispatch_kind TEXT NOT NULL, target_id TEXT NOT NULL, signal_id TEXT NOT NULL,
    posterior_mean DOUBLE PRECISION NOT NULL, posterior_variance DOUBLE PRECISION NOT NULL,
    posterior_n INTEGER NOT NULL, updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    baseline_bin SMALLINT NOT NULL DEFAULT 0,
    PRIMARY KEY (dispatch_kind, target_id, signal_id, baseline_bin));
CREATE TABLE chat_history_log (
    id VARCHAR PRIMARY KEY, correlation_id VARCHAR, source VARCHAR, prompt TEXT, response TEXT,
    client_meta JSONB, created_at TIMESTAMP WITHOUT TIME ZONE DEFAULT now(), reply_turn_id TEXT,
    speaker TEXT, speaker_basis TEXT, door TEXT);
"""


@pytest.fixture
def session():
    import os

    uri = os.environ["ORION_SQL_WRITER_TEST_DATABASE_URI"]
    schema = f"act_test_{uuid.uuid4().hex[:10]}"
    admin = create_engine(uri)
    with admin.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_engine(uri, connect_args={"options": f"-csearch_path={schema}"})
    with engine.begin() as conn:
        for stmt in L10_DDL.split(";"):
            if stmt.strip():
                conn.execute(text(stmt))
    Base.metadata.create_all(
        bind=engine,
        tables=[GrammarActSQL.__table__, GrammarEventSQL.__table__, GrammarTraceSQL.__table__,
                CockpitTurnSightingSQL.__table__],
    )
    sess = sessionmaker(bind=engine)()
    try:
        yield sess
    finally:
        sess.rollback()
        sess.close()
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


def _make_act(key="run-1"):
    return build_act(actor="thought.painting", verb="make", key=key, signal_id="artifact_produced",
                     horizon_sec=5400.0, basis="deadline")


def _say_act(key="corr-1", horizon=1800.0):
    return build_act(actor="hub.chat_reply", verb="say", key=key, signal_id="juniper_replied",
                     horizon_sec=horizon, basis="median gap")


def _row(sess, act_id):
    return sess.execute(text("SELECT * FROM grammar_acts WHERE act_id = :a"), {"a": act_id}).mappings().one()


def _posterior(sess, kind, actor, signal):
    return sess.execute(text(
        "SELECT posterior_mean, posterior_n FROM substrate_action_effect_posterior "
        "WHERE dispatch_kind = :k AND target_id = :t AND signal_id = :s"), {"k": kind, "t": actor, "s": signal}).first()


def test_what_orion_said_about_somebody_is_an_act_that_leads_to_the_person_and_the_turn(session):
    """`dig someone`'s own two events, through the real writer. The name is invented."""
    from orion.dig.someone import act_events
    from orion.schemas.orion_someone import OrionSomeoneEventV1

    event = OrionSomeoneEventV1(event_id="someoneev_0123456789ab", person_id="person-a", action="open", person_kind="human", said_name="Quillon",
                                because="Quillon asked", cites=[{"kind": "exchange", "ref": "chat_history_log:row-1", "speaker": "reddit:mossy"}],
                                at=datetime.now(timezone.utc) - timedelta(minutes=1), turn_corr="turn-1")
    act_id, events = act_events(event, stored=True)
    assert apply_grammar_trace_batch(session, events) == 2
    row = _row(session, act_id)
    assert (row["actor"], row["verb"], row["object_ref"], row["test_before"]) == ("orion.someone", "infer", "someone:person-a", f"orion_someone_event:{event.event_id}")
    assert (row["session_id"], row["correlation_id"], row["outcome_value"]) == ("turn-1", None, 1.0) and row["closed_at"] is not None
    assert "Quillon" not in str(dict(row)) and row["outcome_note"] == "stored: open, in turn turn-1"


@pytest.mark.parametrize("stored, refused, value, source, graded", [
    (30, None, 1.0, "resolver", True), (170, None, 1.0, "resolver", True),      # the writer was slow, also slower than the horizon
    (30, "nobody with that id is on record", 0.0, "resolver", True), (None, None, 0.0, "expired", False), ("no table", None, 0.0, "expired", False)])
def test_a_slow_writer_is_never_a_failure_of_what_orion_said_about_somebody(session, stored, refused, value, source, graded):
    """`dig someone` did not see its row after 3.2 s, so it sent the open alone. The ledger looks for the row before it says anything."""
    from orion.dig.someone import act_events
    from orion.schemas.orion_someone import OrionSomeoneEventV1

    now = datetime.now(timezone.utc)
    at = now - timedelta(seconds=190)
    event = OrionSomeoneEventV1(event_id="someoneev_0123456789ab", person_id="person-a", action="let_go", because="it ended", at=at, turn_corr="turn-1",
                                cites=[{"kind": "exchange", "ref": "chat_history_log:row-1", "speaker": "reddit:mossy"}])
    act_id, events = act_events(event, stored=False)
    assert apply_grammar_trace_batch(session, events) == 1
    if stored != "no table":
        session.execute(text("CREATE TABLE orion_someone_event (event_id text PRIMARY KEY, stored_at timestamptz, refused text)"))
    if isinstance(stored, int):
        session.execute(text("INSERT INTO orion_someone_event VALUES (:e, :s, :r)"), {"e": event.event_id, "s": at + timedelta(seconds=stored), "r": refused})
    assert resolve_due_acts(session, now=at + timedelta(seconds=100)).examined == 0          # inside the grace: nothing is said yet
    done = resolve_due_acts(session, now=now)
    row = _row(session, act_id)
    assert (row["outcome_value"], row["outcome_source"]) == (value, source) and row["closed_at"] is not None
    assert (done.recovered_producer_closes, done.closed_expired) == ((1, 0) if graded else (0, 1))
    learned = session.execute(text("SELECT count(*) FROM substrate_action_outcomes WHERE dispatch_id = :a"), {"a": act_id}).scalar()
    assert learned == int(graded) and (row["surprise_nats"] is None) == (not graded)
    if value:
        assert _posterior(session, "act:infer", "orion.someone", "artifact_produced") is not None and "late" not in row["outcome_note"]
    if not graded:
        assert row["outcome_note"].startswith("void:not_seen")


def test_open_then_producer_close_grades_into_l10(session):
    t0 = datetime.now(timezone.utc) - timedelta(minutes=5)
    act = _make_act()
    opened = act_opened_event(act, source_service="orion-thought", source_component="t", at=t0)
    closed = act_closed_event(act, produced=True, source_service="orion-thought", source_component="t",
                              at=t0 + timedelta(seconds=90))
    assert apply_grammar_trace_batch(session, [opened]) == 1
    row = _row(session, act.act_id)
    assert row["predicted"] == pytest.approx(0.5) and row["cold_start"] is True and row["predicted_n"] == 0
    assert row["horizon_at"] == t0 + timedelta(seconds=5400)

    assert apply_grammar_trace_batch(session, [closed]) == 1
    row = _row(session, act.act_id)
    assert row["outcome_value"] == 1.0 and row["outcome_source"] == "producer"
    assert row["error"] == pytest.approx(0.5)
    assert row["surprise_nats"] > 0 and row["outcome_row_id"] is not None
    out = session.execute(text("SELECT * FROM substrate_action_outcomes")).mappings().one()
    assert out["dispatch_kind"] == "act:make" and out["target_id"] == "thought.painting"
    assert out["signal_id"] == "artifact_produced" and out["claim_upheld"] is True
    assert out["predicted_delta"] == pytest.approx(0.5) and out["observed_delta"] == 1.0
    mean, n = _posterior(session, "act:make", "thought.painting", "artifact_produced")
    assert n == 1 and mean > 0.5

    # Second act of the same kind is stamped from the moved belief, not the cold prior.
    act2 = _make_act("run-2")
    apply_grammar_trace_batch(session, [act_opened_event(act2, source_service="orion-thought", source_component="t")])
    row2 = _row(session, act2.act_id)
    assert row2["predicted"] == pytest.approx(mean) and row2["predicted_n"] == 1 and row2["cold_start"] is False


PRIME_NOTE_CAP = 3967  # PrimeRuntime.note_cap; orion-mind cannot be imported here (both packages are ``app``)


def _prime_note(length):
    """A note as long as asked: Prime's text and the episodes shown, then a wake with more waiting than fits."""
    from orion.prime.stretch import SHOWN_NOTE_MAX
    from orion.prime.wake import WAKE_DATA_CAP, WAKE_MARK, change, wake_fields, wake_note

    assert PRIME_NOTE_CAP == 500 + len(" | ") + SHOWN_NOTE_MAX + len(WAKE_MARK) + WAKE_DATA_CAP

    at = datetime.now(timezone.utc)
    changes = [change("x", code="promise_made", ref=f"act:{i:02d}" + "r" * 180, at=at) for i in range(20)]
    wake = wake_note(wake_fields(changes))
    assert WAKE_DATA_CAP - 300 < len(wake)
    return "w" * (length - len(wake)) + wake


@pytest.mark.parametrize("length", [PRIME_NOTE_CAP, PRODUCER_NOTE_MAX])
@pytest.mark.parametrize("resting", [False, True])
def test_a_long_prime_note_reaches_the_chronicle_with_why_it_woke(session, monkeypatch, resting, length):
    """Issue #5321: the ledger kept 500 characters, so the wake data at the note's end never reached the chronicle."""
    from orion.grammar import act_ledger
    from orion.temporal_self.sources import prime_thought

    if resting:  # a thought that failed while its body rested: the void word goes in front, and nothing falls off the end
        monkeypatch.setattr(act_ledger, "_rest_excuses", lambda *a, **k: True)
    note = _prime_note(length)
    assert len(note) == length
    act = build_act(actor="prime", verb="infer", key=f"t-{resting}-{length}", signal_id="artifact_produced", horizon_sec=780.0, basis="b")
    common = dict(source_service="orion-mind", source_component="prime")
    apply_grammar_trace_batch(session, [act_opened_event(act, **common)])
    apply_grammar_trace_batch(session, [act_closed_event(act, produced=not resting, note=note, note_cap=length, **common)])
    row = dict(_row(session, act.act_id))
    assert row["outcome_note"].endswith(note)
    assert row["outcome_note"].startswith("void:") is resting
    payload = prime_thought(row).payload
    assert (payload["wake_road"], payload["wake_reason"]) == ("change", "promise_made")
    assert "wake_unreadable" not in payload and payload["wake_also"]


def test_second_close_and_replay_do_not_double_count(session):
    act = _make_act()
    apply_grammar_trace_batch(session, [act_opened_event(act, source_service="orion-thought", source_component="t")])
    first = act_closed_event(act, produced=True, source_service="orion-thought", source_component="t")
    late = act_closed_event(act, produced=False, source_service="orion-thought", source_component="t")
    apply_grammar_trace_batch(session, [first])
    apply_grammar_trace_batch(session, [first])  # replayed event_id: deduped before the act ledger
    apply_grammar_trace_batch(session, [late])   # new event_id, same act: first close wins
    assert _row(session, act.act_id)["outcome_value"] == 1.0
    assert session.execute(text("SELECT count(*) FROM substrate_action_outcomes")).scalar() == 1
    assert _posterior(session, "act:make", "thought.painting", "artifact_produced")[1] == 1


def test_late_open_keeps_a_test_before_the_close_already_stored(session):
    """A close can land before its open. An open with a null test_before must not wipe the one the close stored."""
    act = build_act(actor="prime", verb="ask", key="ask-1", signal_id="artifact_produced",
                    horizon_sec=3600.0, basis="ask", test_before="holdback:control", object_ref="curiosity_focus:f1")
    apply_grammar_trace_batch(session, [act_closed_event(
        act, produced=True, source_service="orion-mind", source_component="prime", note="a note")])
    assert _row(session, act.act_id)["test_before"] == "holdback:control"
    opened = act.model_copy(update={"test_before": None})
    apply_grammar_trace_batch(session, [act_opened_event(
        opened, source_service="orion-mind", source_component="prime")])
    row = _row(session, act.act_id)
    assert row["opened_at"] is not None
    assert row["test_before"] == "holdback:control"


def test_close_before_open_is_kept_and_open_does_not_rewrite_prediction(session):
    act = _make_act()
    closed = act_closed_event(act, produced=False, source_service="orion-thought", source_component="t")
    apply_grammar_trace_batch(session, [closed])
    row = _row(session, act.act_id)
    assert row["opened_at"] is None and row["outcome_value"] == 0.0 and row["predicted"] == pytest.approx(0.5)
    apply_grammar_trace_batch(session, [act_opened_event(act, source_service="orion-thought", source_component="t")])
    row = _row(session, act.act_id)
    assert row["opened_at"] is not None and row["predicted"] == pytest.approx(0.5)
    assert row["error"] == pytest.approx(-0.5)


def _chat(session, *, at, corr, prompt="hi", unsolicited=False):
    session.execute(text(
        "INSERT INTO chat_history_log (id, correlation_id, source, prompt, response, client_meta, created_at) "
        "VALUES (:id, :c, 'hub_orion', :p, 'r', CAST(:m AS jsonb), :at)"),
        {"id": uuid.uuid4().hex, "c": corr, "p": prompt,
         "m": '{"unsolicited": true}' if unsolicited else None,
         "at": at.astimezone(timezone.utc).replace(tzinfo=None)})


def test_resolver_closes_say_from_chat_history(session):
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=10)
    replied, silent, too_early = _say_act("c-replied"), _say_act("c-silent", horizon=60.0), _say_act("c-open")
    def _open(act, corr, at):
        apply_grammar_trace_batch(session, [act_opened_event(
            act, source_service="orion-hub", source_component="t", correlation_id=corr, at=at)])

    _open(replied, "c-replied", t0)
    # The reply's own turn row lands just after its act opens (same correlation): must NOT count.
    _chat(session, at=t0 + timedelta(seconds=5), corr="c-replied")
    _open(silent, "c-silent", t0 + timedelta(seconds=10))
    _open(too_early, "c-open", t0 + timedelta(seconds=10))
    # An unsolicited outreach row is not Juniper speaking: must NOT count.
    _chat(session, at=t0 + timedelta(seconds=12), corr="outreach-x", prompt=None, unsolicited=True)
    summary = resolve_due_acts(session, now=now)
    # Nothing qualifying yet: the 60 s act has passed its horizon -> 0; others stay open.
    assert summary.closed_not_replied == 1 and summary.closed_replied == 0
    assert _row(session, silent.act_id)["outcome_value"] == 0.0
    assert _row(session, replied.act_id)["closed_at"] is None

    _chat(session, at=t0 + timedelta(seconds=300), corr="c-next-turn")
    summary = resolve_due_acts(session, now=now)
    assert summary.closed_replied == 2  # replied and too_early both saw the next Juniper turn
    row = _row(session, replied.act_id)
    assert row["outcome_value"] == 1.0 and row["outcome_source"] == "resolver"
    assert abs((row["closed_at"] - (t0 + timedelta(seconds=300))).total_seconds()) < 0.01
    mean, n = _posterior(session, "act:say", "hub.chat_reply", "juniper_replied")
    assert n == 3


@pytest.mark.parametrize("speaker, replied", [(None, 1.0), ("juniper", 1.0), ("unknown", 0.0)])
def test_only_junipers_message_counts_as_her_reply(session, speaker, replied):
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=10)
    act = _say_act("c-asked", horizon=300.0)
    apply_grammar_trace_batch(session, [act_opened_event(
        act, source_service="orion-hub", source_component="t", correlation_id="c-asked", at=t0)])
    _chat(session, at=t0 + timedelta(seconds=60), corr="c-next")
    session.execute(text("UPDATE chat_history_log SET speaker = :s"), {"s": speaker})
    resolve_due_acts(session, now=now)
    assert _row(session, act.act_id)["outcome_value"] == replied


def test_resolver_expires_producer_signal_only_after_grace(session):
    now = datetime.now(timezone.utc)
    act = build_act(actor="hub.world_pulse_read", verb="look", key="seed-1", signal_id="artifact_produced",
                    horizon_sec=60.0, basis="p90")
    opened_at = now - timedelta(seconds=60 + EXPIRY_GRACE_SEC / 2)
    apply_grammar_trace_batch(session, [act_opened_event(
        act, source_service="orion-hub", source_component="t", at=opened_at)])
    assert resolve_due_acts(session, now=now).closed_expired == 0, "inside grace: producer may still close"
    later = now + timedelta(seconds=EXPIRY_GRACE_SEC)
    assert resolve_due_acts(session, now=later).closed_expired == 1
    row = _row(session, act.act_id)
    assert row["outcome_value"] == 0.0 and row["outcome_source"] == "expired"


def test_ledger_summary_reports_coverage_and_error(session):
    from orion.grammar.act_ledger import ledger_summary

    act = _make_act()
    apply_grammar_trace_batch(session, [act_opened_event(act, source_service="orion-thought", source_component="t")])
    apply_grammar_trace_batch(session, [act_closed_event(act, produced=True, source_service="orion-thought",
                                                         source_component="t")])
    open_only = _make_act("run-open")
    apply_grammar_trace_batch(session, [act_opened_event(open_only, source_service="orion-thought",
                                                         source_component="t")])
    (row,) = ledger_summary(session)["by_act"]
    assert (row["verb"], row["actor"], row["opened"], row["closed"], row["open"]) == (
        "make", "thought.painting", 2, 1, 1)
    assert row["closed_in_horizon"] == 1 and row["with_expect"] == 2
    assert row["outcome_rate"] == 1.0 and row["mean_abs_error"] == 0.5


def test_success_reported_after_the_horizon_grades_zero(session):
    t0 = datetime.now(timezone.utc) - timedelta(hours=3)
    act = _make_act()  # 5400 s horizon
    apply_grammar_trace_batch(session, [act_opened_event(act, source_service="orion-thought",
                                                         source_component="t", at=t0)])
    late = act_closed_event(act, produced=True, source_service="orion-thought", source_component="t",
                            at=t0 + timedelta(seconds=5460))
    apply_grammar_trace_batch(session, [late])
    row = _row(session, act.act_id)
    assert row["outcome_value"] == 0.0 and row["outcome_note"].startswith("late:60s")


def test_resolver_recovers_a_persisted_close_instead_of_expiring(session, monkeypatch):
    import orion.grammar.ledger as ledger

    now = datetime.now(timezone.utc)
    t0 = now - timedelta(seconds=5400 + 2 * EXPIRY_GRACE_SEC)
    act = _make_act()
    apply_grammar_trace_batch(session, [act_opened_event(act, source_service="orion-thought",
                                                         source_component="t", at=t0)])
    # The close lands in grammar_events but its act-ledger step is lost (e.g. a lost lock fight).
    ledger.configure_act_ledger(False)
    try:
        apply_grammar_trace_batch(session, [act_closed_event(
            act, produced=True, source_service="orion-thought", source_component="t",
            at=t0 + timedelta(seconds=600))])
    finally:
        ledger.configure_act_ledger(True)
    assert _row(session, act.act_id)["closed_at"] is None
    commits = []
    summary = resolve_due_acts(session, now=now, commit=lambda: commits.append(1))
    assert summary.recovered_producer_closes == 1 and summary.closed_expired == 0
    assert commits == [1]
    row = _row(session, act.act_id)
    assert row["outcome_value"] == 1.0 and row["outcome_source"] == "producer"


def test_resolver_zeros_are_not_counted_as_in_horizon_coverage(session):
    from orion.grammar.act_ledger import ledger_summary

    now = datetime.now(timezone.utc)
    act = _say_act("c-quiet", horizon=60.0)
    apply_grammar_trace_batch(session, [act_opened_event(
        act, source_service="orion-hub", source_component="t", correlation_id="c-quiet",
        at=now - timedelta(minutes=10))])
    resolve_due_acts(session, now=now)
    (row,) = ledger_summary(session, now=now)["by_act"]
    assert row["closed"] == 1 and row["closed_in_horizon"] == 0 and row["resolved_absent"] == 1


# --- "did Juniper answer" reads when her turn STARTED (follow-up to #2710) -------------

def _ingress(session, *, at, corr, juniper=True, message=None, sent=None):
    """The hub's seq-0 ingress hop for a unified turn, as orion-sql-writer persists it."""
    import json

    raw = {"session_id": "orion_journal", "user_message": "hello"}
    if juniper:
        raw["surface_context"] = {"surface": "hub_desktop", "input_modality": "typed"}
    if message:    # a durable chat attempt: its hop names the message and when she sent it (issue #5669)
        raw |= {"chat_correlation_id": message, "sent_at": sent if isinstance(sent, str) else sent.isoformat()}
    session.execute(text(
        "INSERT INTO cockpit_turn_sighting (correlation_id, seq, ts, stage, visor_line, status, summary, raw, "
        "producer, created_at) VALUES (:c, 0, :ts, 'ingress', 'ingress', 'ok', CAST('{}' AS jsonb), "
        "CAST(:raw AS jsonb), 'orion-hub', :ts)"),
        {"c": corr, "ts": at.astimezone(timezone.utc).replace(tzinfo=None), "raw": json.dumps(raw)})


def _open_say(session, act, corr, at):
    apply_grammar_trace_batch(session, [act_opened_event(
        act, source_service="orion-hub", source_component="t", correlation_id=corr, at=at)])


def test_slow_reply_crossing_the_horizon_counts_from_turn_start(session):
    # Live 2026-10-15: a turn sent 23:45:52 was logged 00:22:11 (36 min later). A turn
    # sent inside the horizon whose reply lands after it is Juniper answering in time.
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=20)
    act = _say_act("c-slow", horizon=300.0)
    _open_say(session, act, "c-slow", t0)
    _ingress(session, at=t0 + timedelta(seconds=240), corr="c-next")
    _chat(session, at=t0 + timedelta(seconds=900), corr="c-next")  # logged long after the horizon
    summary = resolve_due_acts(session, now=now)
    assert summary.closed_replied == 1 and summary.closed_not_replied == 0
    row = _row(session, act.act_id)
    assert row["outcome_value"] == 1.0
    assert abs((row["closed_at"] - (t0 + timedelta(seconds=240))).total_seconds()) < 0.01


def test_slow_reply_is_seen_before_its_row_is_written(session):
    # Same turn, resolver tick while Orion is still answering: only the ingress exists.
    now = datetime.now(timezone.utc)
    act = _say_act("c-pending", horizon=1800.0)
    _open_say(session, act, "c-pending", now - timedelta(minutes=5))
    _ingress(session, at=now - timedelta(minutes=1), corr="c-in-flight")
    assert resolve_due_acts(session, now=now).closed_replied == 1
    assert _row(session, act.act_id)["outcome_value"] == 1.0


def test_errored_juniper_turn_still_counts_as_her_answering(session):
    # An errored turn writes no chat_history_log row at all; its ingress hop is still there.
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=20)
    act = _say_act("c-err", horizon=300.0)
    _open_say(session, act, "c-err", t0)
    _ingress(session, at=t0 + timedelta(seconds=60), corr="c-errored")
    summary = resolve_due_acts(session, now=now)
    assert summary.closed_replied == 1
    assert _row(session, act.act_id)["outcome_value"] == 1.0


@pytest.mark.parametrize("bad", ["", "yesterday", "2026-13-01T00:00:00+00:00", "2026-02-30T00:00:00+00:00",
                                 "2026-12-24T00:00:00+99:99", "1766550000.5"])
def test_one_hop_with_an_unreadable_send_time_does_not_stop_the_due_acts(session, bad):
    # Orion's question on PR #5857: the cast threw for the whole statement, so no due act closed.
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=20)
    act = _say_act("c-bad", horizon=300.0)
    _open_say(session, act, "c-bad", t0)
    _ingress(session, at=t0 + timedelta(seconds=60), corr="attempt-1", message="m-bad", sent=bad)
    assert resolve_due_acts(session, now=now).closed_replied == 1
    assert session.execute(_JUNIPER_CHAT_IN_WINDOW_SQL, {"opened": t0, "horizon": now}).one()[0] is True


def test_no_juniper_turn_reads_zero(session):
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=20)
    act = _say_act("c-none", horizon=300.0)
    _open_say(session, act, "c-none", t0)
    # Not Juniper: Orion's own internal turn (no client surface), the act's own turn,
    # and a turn she sent BEFORE the act opened that was only logged after it.
    _ingress(session, at=t0 + timedelta(seconds=30), corr="outreach-turn", juniper=False)
    _ingress(session, at=t0 + timedelta(seconds=40), corr="c-none")
    _ingress(session, at=t0 - timedelta(seconds=30), corr="c-before")
    _chat(session, at=t0 + timedelta(seconds=60), corr="c-before")
    # And one she sent after the horizon.
    _ingress(session, at=t0 + timedelta(seconds=400), corr="c-late")
    summary = resolve_due_acts(session, now=now)
    assert summary.closed_not_replied == 1 and summary.closed_replied == 0
    row = _row(session, act.act_id)
    assert row["outcome_value"] == 0.0 and row["outcome_note"].startswith("no juniper chat turn")


def test_a_retry_of_a_message_is_not_juniper_writing_again(session):
    """Its own message's second attempt, and a message sent before the act whose attempt started after it."""
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=20)
    act = _say_act("m-own", horizon=300.0)
    _open_say(session, act, "m-own", t0)
    _ingress(session, at=t0 + timedelta(seconds=30), corr="own-attempt-2", message="m-own", sent=t0 - timedelta(minutes=5))
    # The two clocks can differ a little: her own message is told by its id, not by its time alone.
    _ingress(session, at=t0 + timedelta(seconds=35), corr="own-attempt-3", message="m-own", sent=t0 + timedelta(seconds=1))
    _ingress(session, at=t0 + timedelta(seconds=40), corr="old-attempt-1", message="m-old", sent=t0 - timedelta(minutes=1))
    summary = resolve_due_acts(session, now=now)
    assert summary.closed_not_replied == 1 and summary.closed_replied == 0


def test_a_new_durable_message_counts_from_when_she_sent_it(session):
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=20)
    act = _say_act("m-first", horizon=300.0)
    _open_say(session, act, "m-first", t0)
    sent = t0 + timedelta(seconds=60)
    _ingress(session, at=t0 + timedelta(seconds=200), corr="next-attempt-1", message="m-next", sent=sent)
    assert resolve_due_acts(session, now=now).closed_replied == 1
    assert abs((_row(session, act.act_id)["closed_at"] - sent).total_seconds()) < 0.01


def test_a_saved_durable_message_counts_from_when_she_sent_it(session):
    """The ingress hop is past the horizon; the saved row names the attempt, and that hop the send time."""
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=20)
    act = _say_act("m-first", horizon=300.0)
    _open_say(session, act, "m-first", t0)
    sent = t0 + timedelta(seconds=60)
    _ingress(session, at=t0 + timedelta(seconds=400), corr="next-attempt-2", message="m-next", sent=sent)
    _chat(session, at=t0 + timedelta(seconds=900), corr="m-next")
    session.execute(text("UPDATE chat_history_log SET reply_turn_id = 'next-attempt-2' WHERE correlation_id = 'm-next'"))
    assert resolve_due_acts(session, now=now).closed_replied == 1
    assert abs((_row(session, act.act_id)["closed_at"] - sent).total_seconds()) < 0.01


def test_logged_turn_without_an_ingress_hop_still_counts(session):
    # Non-unified hub paths log a Juniper turn with no ingress hop: its created_at is the start.
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=20)
    act = _say_act("c-legacy", horizon=300.0)
    _open_say(session, act, "c-legacy", t0)
    _chat(session, at=t0 + timedelta(seconds=120), corr="c-legacy-next")
    assert resolve_due_acts(session, now=now).closed_replied == 1


def test_outreach_ask_resolves_from_turn_start_too(session):
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(hours=11)
    act = build_act(actor="hub.outreach", verb="ask", key="msg-1", signal_id="juniper_replied",
                    horizon_sec=36000.0, basis="median gap")
    _open_say(session, act, "c-outreach", t0)
    _ingress(session, at=t0 + timedelta(seconds=35990), corr="c-answer")
    _chat(session, at=t0 + timedelta(seconds=36500), corr="c-answer")
    assert resolve_due_acts(session, now=now).closed_replied == 1
    assert _row(session, act.act_id)["outcome_value"] == 1.0


# --- body economy Patch A2: the ledger fills ActCostV2 on close -----------------------------------

_GPU_EVENTS_DDL = """
CREATE TABLE gpu_pool_events (event_id VARCHAR PRIMARY KEY, generated_at TIMESTAMPTZ NOT NULL,
    event VARCHAR NOT NULL, lease_id VARCHAR, role VARCHAR, turn_correlation_id VARCHAR,
    held_ms DOUBLE PRECISION)
"""


def _lease(session, *, eid, at, event, lease, role, corr, held_ms):
    session.execute(text(
        "INSERT INTO gpu_pool_events (event_id, generated_at, event, lease_id, role, turn_correlation_id, held_ms) "
        "VALUES (:e, :at, :ev, :l, :r, :c, :h)"),
        {"e": eid, "at": at, "ev": event, "l": lease, "r": role, "c": corr, "h": held_ms})


def test_close_fills_wall_seconds_and_gpu_slot_seconds(session):
    """Regression: grammar_acts.cost_json was NULL on every close (214/214 rows, 2026-10-23)."""
    session.execute(text(_GPU_EVENTS_DDL))
    t0 = datetime.now(timezone.utc) - timedelta(minutes=10)
    act = _make_act("gpu-run")
    corr = "corr-gpu-run"
    # The turn's leases: two on fast (one expired then released: counted once, max held), one on
    # metacog released before the act opened (inside the lookback), and another turn's lease.
    _lease(session, eid="e1", at=t0 + timedelta(seconds=30), event="released", lease="L1", role="fast",
           corr=corr, held_ms=4000.0)
    _lease(session, eid="e2", at=t0 + timedelta(seconds=40), event="expired", lease="L2", role="fast",
           corr=corr, held_ms=1000.0)
    _lease(session, eid="e3", at=t0 + timedelta(seconds=45), event="released", lease="L2", role="fast",
           corr=corr, held_ms=6000.0)
    _lease(session, eid="e4", at=t0 - timedelta(seconds=60), event="released", lease="L3", role="metacog",
           corr=corr, held_ms=2500.0)
    _lease(session, eid="e5", at=t0 + timedelta(seconds=30), event="released", lease="L4", role="fast",
           corr="someone-else", held_ms=99000.0)
    apply_grammar_trace_batch(session, [act_opened_event(
        act, source_service="orion-thought", source_component="t", correlation_id=corr, at=t0)])
    apply_grammar_trace_batch(session, [act_closed_event(
        act, produced=True, source_service="orion-thought", source_component="t", correlation_id=corr,
        at=t0 + timedelta(seconds=90))])
    cost = _row(session, act.act_id)["cost_json"]
    assert cost is not None
    assert cost["seconds"] == pytest.approx(90.0)
    assert cost["gpu_slot_s_by_lane"] == {"fast": pytest.approx(10.0), "metacog": pytest.approx(2.5)}
    # Not measured stays unknown, never 0.
    assert cost["wh_by_host"] is None and cost["juniper_msgs"] is None and cost["claude_limit_events"] is None
    # L10's latency_ms still comes only from a producer-reported cost (none here).
    assert session.execute(text("SELECT latency_ms FROM substrate_action_outcomes")).scalar() is None


def test_close_fills_seconds_when_gpu_events_cannot_be_read(session):
    """No gpu_pool_events table: the GPU join fails in its own savepoint and the close still lands."""
    t0 = datetime.now(timezone.utc) - timedelta(minutes=10)
    act = _make_act("no-gpu-table")
    apply_grammar_trace_batch(session, [act_opened_event(
        act, source_service="orion-thought", source_component="t", correlation_id="c-x", at=t0)])
    apply_grammar_trace_batch(session, [act_closed_event(
        act, produced=True, source_service="orion-thought", source_component="t", correlation_id="c-x",
        at=t0 + timedelta(seconds=42))])
    row = _row(session, act.act_id)
    assert row["outcome_value"] == 1.0
    assert row["cost_json"]["seconds"] == pytest.approx(42.0) and row["cost_json"]["gpu_slot_s_by_lane"] is None


def test_resolver_and_expired_closes_do_not_invent_seconds(session):
    """A resolver close is stamped at the horizon: its wall time would be horizon_sec, a constant."""
    session.execute(text(_GPU_EVENTS_DDL))
    now = datetime.now(timezone.utc)
    say = _say_act("c-resolved", horizon=60.0)
    opened = now - timedelta(seconds=300)
    apply_grammar_trace_batch(session, [act_opened_event(
        say, source_service="orion-hub", source_component="t", correlation_id="c-resolved", at=opened)])
    # The reply's own generation lease, released just before the act opened.
    _lease(session, eid="r1", at=opened - timedelta(seconds=20), event="released", lease="LR", role="chat",
           corr="c-resolved", held_ms=15000.0)
    look = build_act(actor="hub.world_pulse_read", verb="look", key="seed-x", signal_id="artifact_produced",
                     horizon_sec=60.0, basis="p90")
    apply_grammar_trace_batch(session, [act_opened_event(
        look, source_service="orion-hub", source_component="t", at=opened)])
    summary = resolve_due_acts(session, now=now)
    assert summary.closed_not_replied == 1 and summary.closed_expired == 1
    say_cost = _row(session, say.act_id)["cost_json"]
    # No invented wall time; the GPU the reply really used is still measured.
    assert say_cost["seconds"] is None and say_cost["gpu_slot_s_by_lane"] == {"chat": pytest.approx(15.0)}
    # Nothing measured at all: NULL, not a cost of zeros.
    assert _row(session, look.act_id)["cost_json"] is None


def test_cost_reported_at_open_survives_the_close(session):
    from orion.schemas.grammar import ActCostV1

    t0 = datetime.now(timezone.utc) - timedelta(minutes=10)
    act = _make_act("open-cost").model_copy(update={"cost": ActCostV1(tokens=5)})
    apply_grammar_trace_batch(session, [act_opened_event(
        act, source_service="orion-thought", source_component="t", at=t0)])
    apply_grammar_trace_batch(session, [act_closed_event(
        act.model_copy(update={"cost": None}), produced=True, source_service="orion-thought",
        source_component="t", at=t0 + timedelta(seconds=30))])
    cost = _row(session, act.act_id)["cost_json"]
    assert cost["tokens"] == 5 and cost["seconds"] == pytest.approx(30.0)


def test_close_before_open_has_no_wall_time(session):
    act = _make_act("close-first")
    apply_grammar_trace_batch(session, [act_closed_event(
        act, produced=True, source_service="orion-thought", source_component="t")])
    assert _row(session, act.act_id)["cost_json"] is None


def test_producer_cost_wins_and_v2_fields_are_kept(session):
    from orion.schemas.grammar import ActCostV2

    t0 = datetime.now(timezone.utc) - timedelta(minutes=10)
    act = _make_act("producer-cost")
    apply_grammar_trace_batch(session, [act_opened_event(
        act, source_service="orion-thought", source_component="t", at=t0)])
    apply_grammar_trace_batch(session, [act_closed_event(
        act, produced=True, source_service="orion-thought", source_component="t", at=t0 + timedelta(seconds=90),
        cost=ActCostV2(seconds=7.0, juniper_msgs=1))])
    cost = _row(session, act.act_id)["cost_json"]
    assert cost["seconds"] == 7.0 and cost["juniper_msgs"] == 1
    assert session.execute(text("SELECT latency_ms FROM substrate_action_outcomes")).scalar() == pytest.approx(7000.0)


# --- act energy cost: wh_by_host / usd / heat_c_by_host / basis on close --------------------------

_ENERGY_DDL = """
CREATE TABLE gpu_pool_events (event_id VARCHAR PRIMARY KEY, generated_at TIMESTAMPTZ NOT NULL,
    event VARCHAR NOT NULL, lease_id VARCHAR, role VARCHAR, cards JSON, turn_correlation_id VARCHAR,
    held_ms DOUBLE PRECISION, work_class VARCHAR);
CREATE TABLE orion_biometrics_cluster (observed_at TIMESTAMPTZ PRIMARY KEY, measurements_by_node JSONB, measurements_proxied JSONB);
CREATE TABLE orion_biometrics_summary (id VARCHAR PRIMARY KEY, "timestamp" VARCHAR NOT NULL,
    node VARCHAR, measurements JSONB);
CREATE TABLE energy_cost_accrued (id BIGSERIAL PRIMARY KEY, interval_start TIMESTAMPTZ NOT NULL,
    marginal_usd_per_kwh DOUBLE PRECISION NOT NULL, tariff_version VARCHAR NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL DEFAULT now())
"""


def _summary(session, node, at, measurements):
    import json as _json

    session.execute(text(
        'INSERT INTO orion_biometrics_summary (id, "timestamp", node, measurements) VALUES (:i, :t, :n, CAST(:m AS jsonb))'),
        {"i": uuid.uuid4().hex, "t": at.strftime("%Y-%m-%d %H:%M:%S.%f+00"), "n": node, "m": _json.dumps(measurements)})


def test_close_fills_energy_money_and_heat_from_the_act_leases(session, monkeypatch):
    """Regression: wh_by_host was null on every act (body economy C1: 'No act carries wh_by_host')."""
    from orion.grammar import act_energy_fill
    from orion.physiology.heat_config import parse_heat_sensitivity
    from orion.physiology.prices import usable_sensitivity

    act_energy_fill._FLOOR_CACHE.clear()
    # A fit dated by the test clock: the committed file goes stale after 30 days and is rewritten by
    # every refit, neither of which is this test's business.
    fitted = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    heat = parse_heat_sensitivity({"schema": "heat_sensitivity.v1", "hosts": {"circe": {
        "point": 0.5, "ci95": [0.2, 0.8], "horizon": "2h", "n": 100, "fitted_at": fitted,
        "regressor": "compute_watts", "baseline_watts_p10": 200.0, "fit_command": "fixture"}}})
    monkeypatch.setattr(act_energy_fill, "_heat_config", lambda: (heat, None))
    for stmt in _ENERGY_DDL.split(";"):
        if stmt.strip():
            session.execute(text(stmt))
    t0 = (datetime.now(timezone.utc) - timedelta(minutes=10)).replace(microsecond=0)
    # Keep the whole window (samples t0-2 min .. t0+3.5 min) inside one UTC day: floors are day-keyed.
    # Both sides: a run at 00:05-00:10 UTC puts t0 at 23:55-00:00 and the window ran past midnight
    # (CI failed 2026-11-16 00:09Z with wh_by_host None).
    if (t0 - timedelta(minutes=5)).date() != t0.date() or (t0 + timedelta(minutes=5)).date() != t0.date():
        t0 = (t0.replace(hour=0, minute=6, second=0) if t0.hour == 0
              else t0.replace(hour=23, minute=54, second=0))
    # Chassis rest is pinned (rest_body.yaml); this test pins its own 600 W so a re-measure of the
    # committed file does not move it.
    from orion.physiology.rest_body import parse_rest_body

    act_energy_fill._REST_CACHE.clear()
    rest_cfg = parse_rest_body({"version": 1, "hosts": {"circe": {"rest_w": 600, "approved_rest_w": 600}}})
    monkeypatch.setattr(act_energy_fill, "rest_body_config", lambda: (rest_cfg, None))
    # The day before t0's UTC day: the cards at idle (card floors are day-keyed). Every pool card on
    # circe (config/gpu_pool.yaml gpu0-3) reports: a silent pool card would force the GPU-only fallback.
    day_start = t0.replace(hour=0, minute=0, second=0)
    for i in range(120):
        _summary(session, "circe", day_start - timedelta(hours=2) + timedelta(seconds=30 * i),
                 {"gpu0_watts": 30.0, "gpu1_watts": 30.0, "gpu2_watts": 40.0, "gpu3_watts": 30.0})
    # Then 140 W on gpu2 while the act's lease holds it; chassis 200 W above rest, CPU at its fitted
    # idle: the act's card is the host's whole load, so the whole machine is 2x its GPU part.
    for i in range(-4, 8):
        _summary(session, "circe", t0 + timedelta(seconds=30 * i), {
            "gpu2_watts": 140.0, "gpu0_watts": 30.0, "gpu1_watts": 30.0, "gpu3_watts": 30.0, "chassis_watts": 800.0, "cpu_watts_total": 50.0,
            "cpu_idle_watts": 50.0})
    session.execute(text("INSERT INTO energy_cost_accrued (interval_start, marginal_usd_per_kwh, tariff_version) "
                         "VALUES (:t, 0.1254564295292, 'rmp-test')"), {"t": t0 - timedelta(days=1)})
    corr = "corr-energy"
    session.execute(text(
        "INSERT INTO gpu_pool_events (event_id, generated_at, event, lease_id, role, cards, turn_correlation_id, held_ms) "
        "VALUES ('g1', :g, 'granted', 'L1', 'diffusion', CAST('[\"gpu2\"]' AS json), :c, NULL), "
        "       ('r1', :r, 'released', 'L1', 'diffusion', CAST('[\"gpu2\"]' AS json), :c, 60000.0), "
        # another turn's lease on gpu2 for the second half: the act pays half of those 30 s.
        "       ('g2', :g2, 'granted', 'L2', 'diffusion', CAST('[\"gpu2\"]' AS json), 'other', NULL), "
        "       ('r2', :r2, 'released', 'L2', 'diffusion', CAST('[\"gpu2\"]' AS json), 'other', 60000.0), "
        # a grant that never ended (live: ~8 a day): capped at the 9000 s longest hold, so it
        # stopped sharing gpu2 before this act's lease began.
        "       ('g3', :g3, 'granted', 'L3', 'diffusion', CAST('[\"gpu2\"]' AS json), 'lost', NULL), "
        "       ('g3b', :g3b, 'granted', 'L3', 'diffusion', CAST('[\"gpu2\"]' AS json), 'lost', NULL)"),
        {"g": t0 + timedelta(seconds=10), "r": t0 + timedelta(seconds=70), "c": corr,
         "g2": t0 + timedelta(seconds=40), "r2": t0 + timedelta(seconds=100),
         "g3": t0 - timedelta(hours=2, minutes=40), "g3b": t0 - timedelta(hours=2, minutes=39)})
    act = _make_act("energy-run")
    apply_grammar_trace_batch(session, [act_opened_event(
        act, source_service="orion-thought", source_component="t", correlation_id=corr, at=t0)])
    apply_grammar_trace_batch(session, [act_closed_event(
        act, produced=True, source_service="orion-thought", source_component="t", correlation_id=corr,
        at=t0 + timedelta(seconds=90))])
    cost = _row(session, act.act_id)["cost_json"]
    gpu_wh = 100.0 * (30.0 + 30.0 / 2) / 3600.0  # 100 W above idle; alone 30 s, shared 30 s
    wh = 2.0 * gpu_wh  # chassis 200 W above rest over a 100 W load
    assert cost["wh_by_host"] == {"circe": pytest.approx(wh, rel=1e-3)}
    assert cost["wh_gpu_by_host"] == {"circe": pytest.approx(gpu_wh, rel=1e-3)}
    assert cost["usd"] == pytest.approx(wh / 1000.0 * 0.1254564295292, rel=1e-3)
    assert cost["heat_c_by_host"]["circe"] == pytest.approx(usable_sensitivity(0.5, 0.2, 0.8) * gpu_wh / 100.0,
                                                            rel=1e-3)
    assert "share 0.75" in cost["basis"]["wh"] and cost["basis"]["wh"].startswith("whole machine above rest (chassis)")
    assert cost["basis"]["cpu"].startswith("CPU above its fitted idle")
    assert cost["gpu_slot_s_by_lane"] == {"diffusion": pytest.approx(60.0)}


# --- #3392 option A: an outreach reply is graded against Juniper's base rate for that time of day ---

def _outreach(key):
    return build_act(actor="hub.outreach", verb="say", key=key, signal_id="juniper_replied",
                     horizon_sec=36000.0, basis="median gap")


def _outcome_row(sess, act_id):
    return sess.execute(text("SELECT baseline, baseline_bin, observed_after, observed_delta, predicted_delta "
                             "FROM substrate_action_outcomes WHERE dispatch_id = :a"), {"a": act_id}).mappings().one()


def test_outreach_reply_where_she_always_replies_grades_as_usual(session):
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(hours=11)
    # A Juniper turn 2 h after this clock time on each of the last 30 days.
    for k in range(1, 31):
        _chat(session, at=t0 - timedelta(days=k) + timedelta(hours=2), corr=f"hist-{k}")
    act = _outreach("msg-usual")
    _open_say(session, act, "c-usual", t0)
    opened = _row(session, act.act_id)
    assert opened["predicted"] == pytest.approx(28.5 / 29) and opened["predicted_n"] == 28
    assert opened["cold_start"] is False
    _chat(session, at=t0 + timedelta(hours=2), corr="c-usual-answer")
    assert resolve_due_acts(session, now=now).closed_replied == 1
    row = _row(session, act.act_id)
    assert row["outcome_value"] == 1.0  # her vote (weights.py) still reads the plain reply
    assert row["error"] == pytest.approx(1.0 - 28.5 / 29)  # ~0: as usual for this hour
    assert "usual for this time of day 0.98 (28 of 28 days)" in row["outcome_note"]
    out = _outcome_row(session, act.act_id)
    assert out["baseline"] == pytest.approx(28.5 / 29) and out["baseline_bin"] == 9
    assert out["observed_after"] == 1.0 and out["observed_delta"] == pytest.approx(1.0 - 28.5 / 29)


def test_outreach_with_no_history_keeps_the_posterior_stamp(session):
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(hours=11)
    act = _outreach("msg-cold")
    _open_say(session, act, "c-cold", t0)
    opened = _row(session, act.act_id)
    assert opened["predicted"] == pytest.approx(0.5) and opened["cold_start"] is True
    assert resolve_due_acts(session, now=now).closed_not_replied == 1
    row = _row(session, act.act_id)
    assert row["outcome_value"] == 0.0 and "usual for this time" not in row["outcome_note"]
    out = _outcome_row(session, act.act_id)
    assert out["baseline"] == 0.0 and out["baseline_bin"] == 0 and out["observed_delta"] == 0.0


def test_chat_reply_acts_are_not_base_rated(session):
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(hours=1)
    for k in range(1, 31):
        _chat(session, at=t0 - timedelta(days=k) + timedelta(minutes=5), corr=f"hist-{k}")
    act = _say_act("c-chat")
    _open_say(session, act, "c-chat", t0)
    assert _row(session, act.act_id)["predicted"] == pytest.approx(0.5)


def test_outreach_opened_without_a_base_rate_keeps_one_expectation_at_close(session):
    # Opened with no history (pooled stamp); history appears before the close. The close must not
    # mix a base-rate baseline with an error against the pooled mean.
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(hours=11)
    act = _outreach("msg-mixed")
    _open_say(session, act, "c-mixed", t0)
    for k in range(1, 31):
        _chat(session, at=t0 - timedelta(days=k) + timedelta(hours=2), corr=f"hist-{k}")
    resolve_due_acts(session, now=now)
    row = _row(session, act.act_id)
    out = _outcome_row(session, act.act_id)
    assert row["predicted"] == pytest.approx(0.5)
    assert out["baseline"] == 0.0 and out["observed_delta"] == row["outcome_value"]
    assert "usual for this time" not in (row["outcome_note"] or "")


def test_a_failing_base_rate_read_does_not_block_the_open(session, monkeypatch):
    import orion.grammar.act_ledger as al

    def boom(*a, **k):
        raise RuntimeError("read failed")

    monkeypatch.setattr(al, "juniper_reply_base_rate", boom)
    act = _outreach("msg-boom")
    _open_say(session, act, "c-boom", datetime.now(timezone.utc) - timedelta(hours=1))
    assert _row(session, act.act_id)["predicted"] == pytest.approx(0.5)


def test_base_rate_reads_naive_created_at_on_a_non_utc_server_clock(session):
    # created_at is naive on the server clock; with TimeZone=America/Denver it holds Denver wall time.
    session.execute(text("SET TimeZone = 'America/Denver'"))
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(hours=11)
    for k in range(1, 31):
        at = (t0 - timedelta(days=k) + timedelta(hours=2)).astimezone(ZoneInfo("America/Denver"))
        session.execute(text(
            "INSERT INTO chat_history_log (id, correlation_id, source, prompt, response, created_at) "
            "VALUES (:id, :c, 'hub_orion', 'hi', 'r', :at)"),
            {"id": uuid.uuid4().hex, "c": f"tz-{k}", "at": at.replace(tzinfo=None)})
    act = _outreach("msg-tz")
    _open_say(session, act, "c-tz", t0)
    assert _row(session, act.act_id)["predicted_n"] == 28
    assert _row(session, act.act_id)["predicted"] == pytest.approx(28.5 / 29)
