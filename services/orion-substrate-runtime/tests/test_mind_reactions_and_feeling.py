"""The two switches in the broadcast tick. Off: the same frame, the same candidates and no read. On: a stored reaction wins, and
a lasting strain holds a merely high source back. The SQL runs on a throwaway Postgres when MIND_JOIN_TEST_DSN is set."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from test_worker_world_first_broadcast import _tick, _worker

NOW_ROWS = ("fetch_reactions", "fetch_arousal_spell_rows")
MIN = timedelta(minutes=1)


def _busy_chat(now):
    return [now - timedelta(days=d, minutes=40) for d in range(1, 7)] + [now - timedelta(minutes=1)]


def _frame_of(monkeypatch, **env):
    for key in ("ATTENTION_REACTIONS_ENABLED", "AROUSAL_SPELL_ATTENTION_ENABLED"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    w = _worker(monkeypatch, world_first=True)
    w._store.fetch_chat_turn_times.return_value = _busy_chat(datetime.now(timezone.utc))
    return w, _tick(w)


def test_both_ship_off_and_off_reads_nothing_and_traces_nothing(monkeypatch):
    w, proj = _frame_of(monkeypatch)
    assert not w._settings.attention_reactions_enabled and not w._settings.arousal_spell_attention_enabled
    assert not any(getattr(w._store, name).called for name in NOW_ROWS)
    trace = proj.frame.debug["world_first"]
    assert "feeling" not in trace and "thought:reaction" not in json.dumps(proj.model_dump(mode="json"))


def test_off_is_the_same_frame_byte_for_byte_as_a_worker_without_these_switches(monkeypatch):
    """The same tick through the old arguments only: no ``feeling``, no extra candidate."""
    import orion.substrate.attention_broadcast as ab

    seen = {}
    real = ab.build_substrate_attention_frame

    def spy(**kw):
        seen.update(kw)
        return real(**kw)

    monkeypatch.setattr(ab, "build_substrate_attention_frame", spy)
    monkeypatch.setattr("app.worker.build_substrate_attention_frame", spy, raising=False)
    _frame_of(monkeypatch)
    assert seen["feeling"] is None and "thought:reaction" not in [c.source_id for c in seen["external_candidates"]]
    without = {k: v for k, v in seen.items() if k != "feeling"}

    def text(kw):
        ab._coalition_history.clear(), ab._transition_history.clear()
        ab._current_active_coalition, ab._dwell_ticks = None, 0
        return real(**kw).model_dump_json()

    assert text(seen) == text(without)


def test_a_failed_read_is_an_absent_source_and_no_feeling(monkeypatch):
    w = _worker(monkeypatch, world_first=True)
    w._settings = w._settings.model_copy(update={"attention_reactions_enabled": True, "arousal_spell_attention_enabled": True})
    for name in NOW_ROWS:
        getattr(w._store, name).side_effect = PermissionError("permission denied")
    now = datetime.now(timezone.utc)
    w._read_regulation_reading = lambda now: (None, SimpleNamespace(level="strained", known=True))
    assert w._reaction_candidate(now).absent
    assert w._feeling_for_attention(now).why == "the stored arousal spells could not be read"
    w._reaction_candidate(now + 30 * timedelta(seconds=1))
    assert w._store.fetch_reactions.call_count == 1  # at most one read a minute


def test_a_reaction_wins_once(monkeypatch):
    from orion.attention.reactions import Cited, build_reactions

    now = datetime.now(timezone.utc)
    found = build_reactions([Cited("reverie", "reverie_question:1", now - MIN, "Does the fan rattle?", "attention_row:a", "attention_row", "fan")])
    w = _worker(monkeypatch, world_first=True)
    w._settings = w._settings.model_copy(update={"attention_reactions_enabled": True})
    w._store.fetch_chat_turn_times.return_value = []
    w._store.fetch_reactions.side_effect = lambda now: found
    proj = _tick(w)
    assert proj.attended_node_ids == ["thought:reaction"]
    loop = next(x for x in proj.frame.open_loops if x.id == proj.selected_open_loop_id)
    assert loop.provenance["world_evidence"]["parent_ref"] == "attention_row:a"
    assert _tick(w).attended_node_ids != ["thought:reaction"]


def test_a_reaction_never_wins_over_junipers_chat(monkeypatch):
    from orion.attention.reactions import Cited, build_reactions

    now = datetime.now(timezone.utc)
    w = _worker(monkeypatch, world_first=True)
    w._settings = w._settings.model_copy(update={"attention_reactions_enabled": True})
    w._store.fetch_chat_turn_times.return_value = _busy_chat(now)
    w._store.fetch_reactions.side_effect = lambda now: build_reactions(
        [Cited("reverie", "reverie_question:1", now - MIN, "Does the fan rattle?", "attention_row:a", "attention_row", "fan")])
    assert _tick(w).attended_node_ids == ["world:chat"] and list(w._reactions_won) == []


def test_the_feeling_holds_back_and_stores_who_would_have_won(monkeypatch):
    now = datetime.now(timezone.utc)
    rows, at = [], now - timedelta(days=5)
    for i in range(25):
        rows += [{"event_id": f"s{i}", "occurred_at": at, "level": "strained"}, {"event_id": f"i{i}", "occurred_at": at + 10 * MIN, "level": "idle"}]
        at += 60 * MIN
    rows.append({"event_id": "open", "occurred_at": now - 60 * MIN, "level": "strained"})
    w = _worker(monkeypatch, world_first=True)
    w._settings = w._settings.model_copy(update={"arousal_spell_attention_enabled": True})
    w._store.fetch_chat_turn_times.return_value = _busy_chat(now)
    w._store.fetch_arousal_spell_rows.side_effect = lambda now: rows
    w._read_regulation_reading = lambda now: (None, SimpleNamespace(level="strained", known=True))
    trace = _tick(w).frame.debug["world_first"]
    assert trace["feeling"]["on"] and trace["feeling"]["event_id"] == "open"
    assert trace["winner"] == trace["feeling"]["winner_without"] == "world:chat"  # Juniper's chat is never held


def test_neither_switch_acts_in_a_contest_that_leaves_no_row(monkeypatch, caplog):
    """An old graph copy writes no row (issue #5919), and a failed write leaves none. Then the winner is the one of both switches off."""
    from unittest.mock import patch

    from orion.attention.reactions import Cited, build_reactions
    from test_worker_world_first_broadcast import _snapshot

    def worker(on):
        w = _worker(monkeypatch, world_first=True)
        w._settings = w._settings.model_copy(update={"attention_reactions_enabled": on, "arousal_spell_attention_enabled": on})
        w._store.fetch_chat_turn_times.return_value, w._store.fetch_arousal_spell_rows.return_value = [], []
        w._store.fetch_reactions.side_effect = lambda now: build_reactions(
            [Cited("reverie", "reverie_question:1", now - MIN, "Does the fan rattle?", "attention_row:a", "attention_row", "fan")])
        w._read_regulation_reading = lambda now: (None, SimpleNamespace(level="strained", known=True))
        return w

    def old_copy_tick(w):
        state = _snapshot()
        state.scan_receipt = SimpleNamespace(complete=False)
        store = MagicMock()
        store.snapshot.return_value = state
        with patch("orion.substrate.graphdb_store.build_substrate_store_from_env", return_value=store):
            w._attention_broadcast_tick()
        assert not w._store.save_attention_broadcast_history.called
        return w._store.save_attention_broadcast.call_args.args[0]

    w = worker(True)
    dark = old_copy_tick(w)
    trace = dark.frame.debug["world_first"]
    assert dark.attended_node_ids == old_copy_tick(worker(False)).attended_node_ids == [] and "feeling" not in trace
    assert not any(getattr(w._store, name).called for name in NOW_ROWS)
    assert "substrate_attention_switches_held switches=attention_reactions_enabled,arousal_spell_attention_enabled reason=no_contest_row cause=old_graph_copy" in caplog.text

    w = worker(True)
    w._store.save_attention_broadcast_history.side_effect = OSError("disk full")
    assert _tick(w).attended_node_ids == ["thought:reaction"]  # known only afterwards, so one tick can act first
    w._store.save_attention_broadcast_history.side_effect, w._reactions_won = None, type(w._reactions_won)()
    assert _tick(w).attended_node_ids == [] and "cause=last_tick_left_no_row" in caplog.text
    assert _tick(w).attended_node_ids == ["thought:reaction"]  # that row was stored, so the switches act again

    tick_globals = type(w)._attention_broadcast_tick.__globals__
    monkeypatch.setitem(tick_globals, "tick_abandoned", lambda: w._store.save_attention_broadcast.called)  # given up after the winner is stored
    w = worker(True)
    assert _tick(w).attended_node_ids == ["thought:reaction"] and not w._store.save_attention_broadcast_history.called
    w._store.save_attention_broadcast.reset_mock()
    w._reactions_won.clear()
    assert _tick(w).attended_node_ids == []


def test_a_win_is_readable_in_the_attention_row_without_the_broadcast_log(monkeypatch):
    """The label with the reaction's handle goes to substrate_attention_schema, which is written also when the log is not."""
    from orion.attention.reactions import _IN_LABEL, Cited, build_reactions
    from orion.substrate.attention_self_model import reduce_attention_self_model, to_attention_schema

    now = datetime.now(timezone.utc)
    found = build_reactions([Cited("reverie", "reverie_question:1", now - MIN, "Does the fan rattle?", "attention_row:a", "attention_row", "fan")])
    w = _worker(monkeypatch, world_first=True)
    w._settings = w._settings.model_copy(update={"attention_reactions_enabled": True})
    w._store.fetch_chat_turn_times.return_value = []
    w._store.fetch_reactions.side_effect = lambda now: found
    row = to_attention_schema(reduce_attention_self_model(_tick(w), None))
    assert _IN_LABEL.search(row.attended_label).group(1) == found.found[0].short and row.process == "substrate_attention"


DSN = os.environ.get("MIND_JOIN_TEST_DSN", "")


@pytest.mark.skipif("test" not in DSN, reason="a throwaway MIND_JOIN_TEST_DSN is required")
def test_the_statements_on_a_real_postgres():
    from sqlalchemy import create_engine, text

    from app.store import BiometricsSubstrateStore

    engine, now = create_engine(DSN), datetime.now(timezone.utc)
    with engine.begin() as conn:
        conn.execute(text("""
DROP TABLE IF EXISTS temporal_self_event, experience_use, substrate_attention_schema CASCADE;
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE TABLE temporal_self_event (event_id text PRIMARY KEY, source_kind text, source_ref text, subject_ref text, label text, verdict text,
  related_refs text[] DEFAULT '{}', payload_json jsonb DEFAULT '{}', occurred_at timestamptz, ingested_at timestamptz);
CREATE VIEW orion_scope.temporal_self_event AS SELECT * FROM temporal_self_event;
CREATE TABLE experience_use (use_id text PRIMARY KEY, event_id text, citing_organ text, citing_ref text, cited_at timestamptz);
CREATE TABLE substrate_attention_schema (entry_id text PRIMARY KEY, attended_id text, attended_label text, created_at timestamptz, process text);
INSERT INTO substrate_attention_schema VALUES ('a', 'loop1', 'the fan', now() - interval '3 hours'), ('calm', NULL, NULL, now() - interval '2 hours'),
  ('old', 'loop2', 'long ago', now() - interval '3 days');
INSERT INTO temporal_self_event (event_id, source_kind, source_ref, subject_ref, label, verdict, related_refs, payload_json, occurred_at, ingested_at) VALUES
  ('attention_row:a', 'attention_row', 'a', NULL, NULL, NULL, '{}', '{}', now() - interval '3 hours', now() - interval '3 hours'),
  ('attention_row:calm', 'attention_row', 'calm', NULL, NULL, NULL, '{}', '{}', now(), now()),
  ('attention_loop_raised:1', 'attention_loop_raised', 'x', 'loop1', NULL, NULL, '{}', '{}', now(), now()),
  ('attention_loop_raised:2', 'attention_loop_raised', 'y', 'loop2', NULL, NULL, '{}', '{}', now(), now()),
  ('reverie_question:1', 'reverie_question', '1', NULL, 'Does the fan rattle?', NULL, '{}', '{}', now(), now() - interval '30 minutes'),
  ('reverie_question:2', 'reverie_question', '2', NULL, 'Calm?', NULL, '{}', '{}', now(), now() - interval '20 minutes'),
  ('dream_day:3', 'dream_day', '3', NULL, 'The fan again', NULL, '{}', '{}', now(), now() - interval '10 minutes'),
  ('dream_day:4', 'dream_day', '4', NULL, 'Too long after', NULL, '{}', '{}', now(), now() - interval '9 minutes'),
  ('t1', 'arousal_transition', NULL, NULL, 'strained', NULL, '{}', '{"to": "strained"}', now() - interval '1 hour', now()),
  ('t2', 'arousal_transition', NULL, NULL, 'strained', NULL, '{}', '{"to": "strained", "reading": {"reasons": ["prev_dropped:gap", "x"]}}',
   now() - interval '50 minutes', now());
INSERT INTO experience_use VALUES ('u1', 'attention_row:a', 'reverie', 'reverie_question:1|seed:x', now() - interval '29 minutes'),
  ('u2', 'attention_row:calm', 'reverie', 'reverie_question:2', now() - interval '19 minutes'),
  ('u3', 'attention_loop_raised:1', 'dream', 'dream_day:3', now() - interval '10 minutes'),
  ('u4', 'attention_loop_raised:2', 'dream', 'dream_day:4', now() - interval '9 minutes'),
  ('u5', 'attention_row:a', 'chat', 'thought_decision:none', now());"""))
    store = MagicMock(_engine=engine)
    got = BiometricsSubstrateStore.fetch_reactions(store, now=now + MIN)
    assert [(r.organ, r.reaction_ref, r.parent_ref) for r in got.found] == [
        ("reverie", "reverie_question:1", "attention_row:a"), ("dream", "dream_day:3", "attention_loop_raised:1")]
    assert got.left_out == {"cites_no_winner": 2, "no_stored_event": 1}  # the chat decision answered one, and is no event
    assert [r.thought for r in got.found] == ["loop1", "loop1"]  # the row and the raised loop are one thought
    assert got.won == frozenset()
    # One of them wins. Its attention row says so, to the lane after a restart and to anyone who may read the two tables.
    from scripts.analysis.mind_reactions_and_feeling import ROW_WINS_SQL

    with engine.begin() as conn:
        conn.execute(text("INSERT INTO substrate_attention_schema VALUES ('w', 'loop9', :label, now(), 'substrate_attention'), "
                          "('other', 'loop9', :label, now(), 'cortex_turn')"), {"label": got.found[0].label})
    assert BiometricsSubstrateStore.fetch_reactions(store, now=now + MIN).won == {got.found[0].short}
    with engine.connect() as conn:
        [win] = [json.loads(r) for r in conn.exec_driver_sql(ROW_WINS_SQL).scalars().all()]
    assert (win["entry_id"], win["reaction_ref"]) == ("w", "reverie_question:1")
    rows = BiometricsSubstrateStore.fetch_arousal_spell_rows(store, now=now + MIN)
    assert [(r["level"], r["after_gap"]) for r in rows] == [("strained", False), ("strained", True)]
