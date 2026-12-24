"""Temporal Self patch 3 on real Postgres: the migration, the source SQL, the one-transaction
commit, restart identity, late rows, retention and the tolerant loader.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test creates its own
schema with the source tables' live column types (evals/fixtures/temporal_self_source_tables.sql)
and both temporal_self migrations; it never connects to POSTGRES_URI.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT), str(TESTS), str(SERVICE_ROOT / "evals")]

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

from psycopg import AsyncConnection  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402
from psycopg_pool import AsyncConnectionPool  # noqa: E402

import temporal_self_fixture_db as fdb  # noqa: E402
from app import regulation_store  # noqa: E402
from app.temporal_self_chronicle import Chronicler  # noqa: E402
from app.temporal_self_sources import SourceReader  # noqa: E402
from app.temporal_self_store import ChronicleStore, StaleWriterError, WindowWrite  # noqa: E402
from orion.schemas.regulation import ArousalReadingV1  # noqa: E402
from orion.temporal_self import build_frame, initial_state  # noqa: E402
from temporal_self_world import TZ, FakeReader, FakeStore, Row, World  # noqa: E402
from test_temporal_self_chronicle import STEP, T0, cfg, chat, scenario  # noqa: E402


def with_db(scenario_fn):
    async def go():
        schema = "ts_chronicle_test_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=4, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                async with pool.connection() as conn:
                    await fdb.create_schema(conn)
                await scenario_fn(pool)
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
    asyncio.run(go())


async def load_world(pool, w: World, kinds_by_visible=None) -> None:
    """Insert the world's rows that are visible now (adapter-shaped rows -> table rows)."""
    rows: dict = {}
    for r in w.rows:
        if r.visible_at <= w.now and not getattr(r, "_loaded", False):
            rows.setdefault(r.kind, []).append(r.row)
            r._loaded = True
    rows["body_cluster"] = [] if getattr(w, "_body_loaded", False) else list(w.body["cluster"])
    w._body_loaded = True
    async with pool.connection() as conn:
        await fdb.load(conn, rows)


async def run_pg(pool, w: World, until, *, restart_at=None, **kw) -> Chronicler:
    def build():
        return Chronicler(store=ChronicleStore(pool), reader=SourceReader(pool, TZ), cfg=cfg(**kw), now=lambda: w.now)

    ch = build()
    while w.now < until:
        w.now += STEP
        await load_world(pool, w)
        out = await ch.step()
        assert out["error"] is None, out["error"]
        if restart_at is not None and w.now >= restart_at:
            ch, restart_at = build(), None
    return ch


def canon(arc_json) -> dict:
    d = arc_json if isinstance(arc_json, dict) else json.loads(arc_json)
    return json.loads(json.dumps(d, sort_keys=True))


def test_migration_is_idempotent_and_keeps_the_regulate_insert_working():
    async def scenario_fn(pool):
        async with pool.connection() as conn:
            await fdb.create_schema(conn)                       # a second apply of both migrations is a no-op
            reading = ArousalReadingV1(arousal_level="idle", since=T0, observed_at=T0)
            await conn.execute(regulation_store.INSERT_EVENT_SQL, regulation_store.transition_row(None, reading, "2026-10-10"))
            row = await (await conn.execute("SELECT late_unfolded FROM temporal_self_event")).fetchone()
        assert row["late_unfolded"] is False

    with_db(scenario_fn)


def test_source_sql_reads_exactly_what_the_adapters_read():
    async def scenario_fn(pool):
        w = scenario()
        w.now = T0 + timedelta(hours=1)
        # In-flight visual attempt: not a deferral yet.
        w.add("visual_deferral", {"attempt_id": "att-1", "started_at": T0 + timedelta(minutes=7), "outcome": "active",
                                  "result_json": {"reason": None, "detail": {"state": "hot"}}})
        await load_world(pool, w)
        lo, hi = T0 - timedelta(minutes=5), T0 + timedelta(minutes=50)
        ticks, events = await SourceReader(pool, TZ).read(lo, hi)
        fticks, fevents = await FakeReader(w).read(lo, hi)
        fevents = [e for e in fevents if e.event_id != "visual_deferral:att-1"]
        assert sorted(t.log_id for t in ticks) == sorted(t.log_id for t in fticks) and len(ticks) == 39
        assert sorted(e.model_dump_json() for e in events) == sorted(e.model_dump_json() for e in fevents)
        assert {e.source_kind for e in events} >= {"chat_turn", "field_dominance_run", "reverie_question", "metacog_observation"}
        async with pool.connection() as conn:
            await conn.execute("UPDATE reverie_visual_attempt SET outcome = 'deferred_thermal' WHERE attempt_id = 'att-1'")
        _, events = await SourceReader(pool, TZ).read(lo, hi)
        assert "visual_deferral:att-1" in {e.event_id for e in events}

    with_db(scenario_fn)


def test_a_concern_raised_in_chat_is_stored_with_its_words():
    """Issue #5705: the query left ``description`` out, so every stored concern had an empty name. An internal type is named
    only when the turn's own message holds the phrase, so the real SQL reads a real prompt here."""
    async def scenario_fn(pool):
        w = World(T0)

        def raised(n, loop, minute, words, target_type, turn, prompt):
            w.add("attention_loop_raised", {
                "trace_id": f"tr-{n}", "loop_id": loop, "scope": "chat", "correlation_id": turn, "chat_turn": True,
                "created_at": T0 + timedelta(minutes=minute), "description": words, "target_type": target_type,
                "turn_prompt": prompt})

        async def names():
            async with pool.connection() as conn:
                rows = await (await conn.execute("SELECT arc_json FROM temporal_self_arc WHERE kind = 'concern'")).fetchall()
            return {a["subject_ref"]: a["subject_label"] for a in (canon(r["arc_json"]) for r in rows)}

        hello = "Can we still get the boat home at the weekend?"
        raised(1, "open-loop-x", 2, "whether the ferry runs on Sunday", "plan", "turn-1", hello)     # reworded, and hers
        raised(2, "open-loop-y", 3, "fan speed", "concept", "turn-1", hello)                         # not in her message
        raised(3, "open-loop-z", 4, "door sensor", "concept", "turn-1", hello)
        await run_pg(pool, w, T0 + timedelta(hours=1))
        assert await names() == {"open-loop-x": "whether the ferry runs on Sunday", "open-loop-y": "", "open-loop-z": ""}
        # Raised again while open, in a message that says it: the stored concern gets its words.
        raised(4, "open-loop-y", 62, "fan speed", "concept", "turn-2", "Is the Fan Speed normal?")
        await run_pg(pool, w, T0 + timedelta(hours=2))
        assert await names() == {"open-loop-x": "whether the ferry runs on Sunday", "open-loop-y": "fan speed", "open-loop-z": ""}

    with_db(scenario_fn)


def test_presence_transitions_read_from_the_s1_table_and_fold_into_company_arcs():
    async def scenario_fn(pool):
        w = scenario()
        rows = [
            ("t1", "cam0", None, "present", 0, False, None),
            ("t2", "cam0", "present", "present", 2, True, "juniper"),
            ("k1", "cam0", "present", "present", 12, False, None),  # keepalives every 10 min
            ("k2", "cam0", "present", "present", 22, False, None),
            ("t3", "cam0", "present", "recent", 30, False, None),
            ("t4", "cam0", "recent", "absent", 32, False, None),
            ("t5", "walkway", None, "present", 5, False, None),  # not a room stream: not company
        ]
        for tid, pid, frm, to, minute, confirmed, label in rows:
            w.add("presence_transition", {"transition_id": tid, "presence_id": pid, "from_state": frm, "to_state": to,
                                          "occurred_at": T0 + timedelta(minutes=minute),
                                          "identity_confirmed": confirmed, "label": label})
        await run_pg(pool, w, T0 + timedelta(hours=1))
        lo, hi = T0 - timedelta(minutes=5), T0 + timedelta(minutes=50)
        _, events = await SourceReader(pool, TZ).read(lo, hi, ticks=False, kinds=["presence_transition"])
        _, fevents = await FakeReader(w).read(lo, hi, ticks=False, kinds=["presence_transition"])
        assert sorted(e.model_dump_json() for e in events) == sorted(e.model_dump_json() for e in fevents)
        assert {e.source_ref: e.label for e in events} == {"t1": "", "t2": "juniper", "k1": "", "k2": "", "t3": "", "t4": ""}
        store = ChronicleStore(pool)
        (arc,) = [a for a in await store.arcs("2026-10-10") if a["kind"] == "company"]
        arc = canon(arc)
        assert arc["subject_ref"] == "cam0" and arc["subject_label"] == "juniper"
        assert arc["status"] == "closed" and arc["closed_reason"] == "process_ended"
        cursors = {c["source_kind"]: c for c in await store.cursors()}
        assert cursors["presence_transition"]["last_source_ref"] == "t4"  # its own cursor
        async with pool.connection() as conn:  # the table refuses a label without a confirmed identity
            with pytest.raises(Exception):
                await conn.execute("INSERT INTO vision_presence_transition (transition_id, presence_id, to_state, "
                                   "occurred_at, identity_confirmed, label) VALUES ('bad', 'cam0', 'present', now(), "
                                   "false, 'guess')")

    with_db(scenario_fn)


def test_a_letter_fix_hub_stored_is_read_by_its_own_query():
    async def scenario_fn(pool):
        async with pool.connection() as conn:
            for kind, event_id, body in (
                    ("letter_chore", "letter_chore:2026-10-09:refused", {"day": "2026-10-09", "verdict": "refused"}),
                    ("letter_chore", "letter_chore:2026-10-09:won", {"day": "2026-10-09", "verdict": "won"})):  # not a verdict
                await conn.execute(
                    "INSERT INTO temporal_self_event (event_id, source_kind, source_table, source_ref, occurred_at, day_id, "
                    "label, payload_json) VALUES (%s, %s, 'hub', %s, %s, '2026-10-10', 'x', %s)",
                    (event_id, kind, event_id, T0, json.dumps(body)))
        _, events = await SourceReader(pool, TZ).read(T0, T0 + timedelta(minutes=1), ticks=False, kinds=["letter_chore"])
        assert [(e.event_id, e.verdict) for e in events if e is not None] == [("letter_chore:2026-10-09:refused", "refused")]

    with_db(scenario_fn)


def test_a_camera_switch_hub_stored_is_read_by_its_own_query():
    async def scenario_fn(pool):
        async with pool.connection() as conn:
            for event_id, body in (("camera_switch:carbon:off:20261010T000000", {"stream_id": "carbon", "state": "off"}),
                                   ("camera_switch:carbon:dim:20261010T000000", {"stream_id": "carbon", "state": "dim"})):
                await conn.execute(
                    "INSERT INTO temporal_self_event (event_id, source_kind, source_table, source_ref, occurred_at, day_id, "
                    "label, payload_json) VALUES (%s, 'camera_switch', 'hub', %s, %s, '2026-10-10', 'x', %s)",
                    (event_id, event_id, T0, json.dumps(body)))
        _, events = await SourceReader(pool, TZ).read(T0, T0 + timedelta(minutes=1), ticks=False, kinds=["camera_switch"])
        assert [(e.event_id, e.label) for e in events if e is not None] == [
            ("camera_switch:carbon:off:20261010T000000", "The laptop camera was turned off with Juniper's button in Hub")]

    with_db(scenario_fn)


def test_cabinet_text_timestamps_with_either_separator_are_read():
    async def scenario_fn(pool):
        async with pool.connection() as conn:
            await fdb.insert(conn, "orion_biometrics_summary", [
                {"node": "athena", "timestamp": "2026-10-10 15:01:00.5+00", "measurements": {"cabinet_temp_c": 25.0}},
                {"node": "athena", "timestamp": "2026-10-10T15:02:00+00:00", "measurements": {"cabinet_temp_c": 26.0}},
                {"node": "athena", "timestamp": "2026-10-10 16:30:00+00", "measurements": {"cabinet_temp_c": 99.0}},
                {"node": "circe", "timestamp": "2026-10-10 15:01:30+00", "measurements": {"cabinet_temp_c": 50.0}},
            ])
        body = await SourceReader(pool, TZ).read_body(T0, T0 + timedelta(minutes=10))
        assert sorted(r["cabinet_temp_c"] for r in body["cabinet"]) == [25.0, 26.0]

    with_db(scenario_fn)


def test_live_postgres_run_matches_in_memory_and_survives_a_restart():
    w_mem, mem = scenario(), FakeStore()
    ch_mem = Chronicler(store=mem, reader=FakeReader(w_mem), cfg=cfg(), now=lambda: w_mem.now)
    while w_mem.now < T0 + timedelta(hours=2):
        w_mem.now += STEP
        asyncio.run(ch_mem.step())

    async def scenario_fn(pool):
        w = scenario()
        ch = await run_pg(pool, w, T0 + timedelta(hours=2), restart_at=T0 + timedelta(minutes=13))
        store = ChronicleStore(pool)
        arcs = await store.arcs("2026-10-10")
        assert {a["arc_id"]: canon(a) for a in arcs} == {k: canon(v) for k, v in mem.arcs.items()}
        # By id (GET /temporal-self/arcs/{arc_id}, the resolver for orion/refs.py kind "arc").
        assert canon(await store.arc(arcs[0]["arc_id"])) == canon(arcs[0]) and await store.arc("0" * 16) is None
        frame = await store.frame()
        assert canon(frame) == canon(mem.frame) and frame["skipped_at_or_before_watermark"] == 0
        cursors = {c["source_kind"]: c for c in await store.cursors()}
        assert cursors["read_watermark"]["last_occurred_at"] == ch.watermark
        assert cursors["broadcast_tick"]["last_source_ref"] == "bc-00038"
        assert await store.day("2026-10-10") is None
        loaded = await store.load_state()
        assert loaded.state == ch.state and loaded.origin.isoformat() == "2026-10-10T06:00:00+00:00"

    with_db(scenario_fn)


def test_memory_written_hours_later_is_read_by_write_time_and_folded():
    """#3400 against the real SQL: the episode_memory read keys on created_at, so a memory distilled
    3 h after its moment folds in the window it lands in and joins the arc that held that moment."""
    async def scenario_fn(pool):
        w = scenario()   # A holds 15:00 to ~15:06
        occurred, created = T0 + timedelta(minutes=2), T0 + timedelta(hours=3)
        w.rows.append(Row("memory_episode", {
            "memory_id": "00000000-0000-0000-0000-000000000001", "episode_id": "ep-1", "purpose": "happened",
            "occurred_at": occurred, "created_at": created}, created + timedelta(seconds=1)))
        await run_pg(pool, w, T0 + timedelta(hours=3, minutes=30))
        store = ChronicleStore(pool)
        assert await store.late_counts(T0 - timedelta(days=1)) == {}
        assert (await store.frame())["skipped_at_or_before_watermark"] == 0
        bound = [a for a in await store.arcs("2026-10-10")
                 if "memory_episode:00000000-0000-0000-0000-000000000001" in a["context_event_ids"]]
        assert [a["kind"] for a in bound if a["kind"] == "attention"] == ["attention"]

    with_db(scenario_fn)


def test_late_row_is_stored_unfolded_and_counted_once():
    async def scenario_fn(pool):
        w = scenario()
        w.add("chat_turn", chat(9, T0 + timedelta(minutes=40), session="s2"), delay=timedelta(seconds=200))
        await run_pg(pool, w, T0 + timedelta(hours=1, minutes=30), read_lag_sec=60.0)
        store = ChronicleStore(pool)
        assert await store.late_counts(T0 - timedelta(days=1)) == {"chat_turn": 1}
        assert (await store.frame())["skipped_at_or_before_watermark"] == 1
        assert not [a for a in await store.arcs("2026-10-10") if a["subject_ref"] == "s2"]

    with_db(scenario_fn)


def test_commit_refuses_a_moved_watermark_and_writes_nothing():
    async def scenario_fn(pool):
        store = ChronicleStore(pool)
        s = initial_state()
        frame = build_frame(s, T0)
        await store.commit_window(WindowWrite(state=s, watermark=T0, frame=frame, now=T0))
        with pytest.raises(StaleWriterError):
            await store.commit_window(WindowWrite(state=s, watermark=T0 + STEP, frame=frame, now=T0,
                                                  expected_prev=T0 - STEP))
        assert (await store.load_state()).watermark == T0

    with_db(scenario_fn)


def test_tolerant_loader_reports_a_stale_state_row():
    async def scenario_fn(pool):
        async with pool.connection() as conn:
            await conn.execute("INSERT INTO temporal_self_state (state_id, watermark, origin, reducer_version, state_gz) "
                               "VALUES ('orion', %s, %s, 'old', %s)", (T0, T0, b"\x1f\x8bnot really gzip"))
        loaded = await ChronicleStore(pool).load_state()
        assert loaded.state is None and loaded.watermark == T0 and loaded.error

    with_db(scenario_fn)


def test_retention_covers_chronicle_rows_and_arousal_transitions():
    async def scenario_fn(pool):
        now = T0
        old = now - timedelta(days=31)
        async with pool.connection() as conn:
            reading = ArousalReadingV1(arousal_level="idle", since=old, observed_at=old)
            await conn.execute(regulation_store.INSERT_EVENT_SQL, regulation_store.transition_row(None, reading, "2026-09-09"))
            reading = ArousalReadingV1(arousal_level="engaged", since=now, observed_at=now)
            await conn.execute(regulation_store.INSERT_EVENT_SQL, regulation_store.transition_row(None, reading, "2026-10-10"))
            await conn.execute("INSERT INTO temporal_self_arc (arc_id, day_id, kind, subject_ref, began_at, ended_at, status, arc_json) "
                               "VALUES ('old', '2026-07-01', 'attention', 'x', %s, %s, 'closed', '{}'), "
                               "('open', '2026-07-01', 'concern', 'y', %s, NULL, 'open', '{}')",
                               (now - timedelta(days=100), now - timedelta(days=100), now - timedelta(days=100)))
            await conn.execute("INSERT INTO temporal_self_day (day_id, closed_at, day_json) VALUES ('2025-01-01', %s, '{}')",
                               (now - timedelta(days=400),))
            # Orion's now: reads and uses go with the events they name (event retention).
            await conn.execute("INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at) VALUES "
                               "('old', 'prime', '{}', %s, %s), ('new', 'prime', '{}', %s, %s)", (old, old, now, now))
            await conn.execute("INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id, cited_at) "
                               "VALUES ('u-old', 'e', 'prime', 'r', 'old', %s)", (old,))
        out = await ChronicleStore(pool).retention(now, event_days=30, arc_days=90, day_days=365)
        assert out == {"event": 1, "arc": 1, "day": 1, "experience_shown": 1, "experience_use": 1}
        async with pool.connection() as conn:
            left = await (await conn.execute("SELECT source_kind, label FROM temporal_self_event")).fetchall()
            arcs = await (await conn.execute("SELECT arc_id FROM temporal_self_arc")).fetchall()
        assert [r["label"] for r in left] == ["engaged"] and [r["arc_id"] for r in arcs] == ["open"]

    with_db(scenario_fn)


def test_attempt_inserted_active_then_abandoned_ninety_minutes_later_is_late_not_lost():
    """Review blocker: live, `abandoned` replaces `active` ~5,400 s after started_at."""
    async def scenario_fn(pool):
        w = scenario()
        async with pool.connection() as conn:
            await fdb.insert(conn, "reverie_visual_attempt", [{
                "attempt_id": "att-a", "started_at": T0 + timedelta(minutes=10), "outcome": "active",
                "result_json": {"detail": {"state": "normal"}}}])
        ch = await run_pg(pool, w, T0 + timedelta(minutes=10, seconds=5400))
        async with pool.connection() as conn:
            await conn.execute("UPDATE reverie_visual_attempt SET outcome = 'abandoned' WHERE attempt_id = 'att-a'")
        while w.now < T0 + timedelta(hours=2):
            w.now += STEP
            assert (await ch.step())["error"] is None
        store = ChronicleStore(pool)
        assert await store.late_counts(T0 - timedelta(days=1)) == {"visual_deferral": 1}
        assert (await store.frame())["skipped_at_or_before_watermark"] == 1

    with_db(scenario_fn)


def test_arousal_rows_fold_into_one_strain_arc_and_are_never_copied():
    """Strain loop part 1. The regulation step's rows share the chronicle's event table: folding them
    must keep their own ids (no copy the next read would fold again) and build one strain arc."""
    async def scenario_fn(pool):
        w = scenario()
        onset = T0 + timedelta(minutes=1)
        r0 = ArousalReadingV1(arousal_level="strained", since=onset, observed_at=onset,
                              reasons=["gpu_queue_sustained"], gpu_queue_depth=4)
        r1 = r0.model_copy(update={"observed_at": T0 + timedelta(minutes=9),
                                   "reasons": ["cabinet_hot", "gpu_queue_sustained"], "cabinet_temp_c": 34.6})
        r2 = ArousalReadingV1(arousal_level="idle", since=T0 + timedelta(minutes=30),
                              observed_at=T0 + timedelta(minutes=30), reasons=["strain_cleared"])
        rows = [regulation_store.transition_row(None, r0, "2026-10-10"),
                regulation_store.cause_row(r1, "2026-10-10", ["cabinet_hot"], False),
                regulation_store.transition_row(r1, r2, "2026-10-10")]
        for row in rows:
            w.add("arousal_transition", dict(row, payload_json=json.loads(row["payload"])))
        await run_pg(pool, w, T0 + timedelta(hours=1))
        lo, hi = T0 - timedelta(minutes=5), T0 + timedelta(minutes=50)
        _, events = await SourceReader(pool, TZ).read(lo, hi, ticks=False, kinds=["arousal_transition"])
        assert sorted(e.event_id for e in events) == sorted(r["event_id"] for r in rows)
        async with pool.connection() as conn:
            n = (await (await conn.execute(
                "SELECT count(*) AS n FROM temporal_self_event WHERE source_kind = 'arousal_transition'")).fetchone())["n"]
        assert n == 3  # folded twice over the run's many windows, still only the regulation step's rows
        (arc,) = [canon(a) for a in await ChronicleStore(pool).arcs("2026-10-10") if a["kind"] == "strain"]
        assert arc["subject_label"] == "gpu_queue_sustained+cabinet_hot"
        assert arc["status"] == "closed" and arc["closed_reason"] == "process_ended"
        _, off = await SourceReader(pool, TZ, exclude_kinds=("arousal_transition",)).read(lo, hi, ticks=False)
        assert not [e for e in off if e.source_kind == "arousal_transition"]  # the flag's off path

    with_db(scenario_fn)


def test_retro_play_rows_fold_into_one_play_arc_and_a_missing_table_reads_nothing():
    """Orion plays Zelda (section F). The SQL source reads exactly what the adapter needs, one session is
    one closed play arc, the flag's off path reads nothing, and a database without the table (its
    migration not applied yet) skips the source instead of failing the whole read."""
    async def scenario_fn(pool):
        w = scenario()
        start = T0 + timedelta(minutes=2)
        w.add("retro_play", {
            "session_id": "sess-1", "lineage_id": "lin-1", "game_id": "zelda-prg0", "game_title": "The Legend of Zelda",
            "kind": "leisure", "dispatch_id": "d:1", "started_at": start, "ended_at": start + timedelta(minutes=22),
            "duration_sec": 1320.0, "end_reason": "budget", "control": [{"port": 0, "human_frames": 0, "orion_frames": 79200}],
            "control_basis": "frames",
            "human_frames": 0, "orion_frames": 79200, "human_share": 0.0, "played_together": False, "rooms_new": 9,
            "caves_new": 3, "items_gained": ["wooden sword"], "deaths": 2, "death_rooms": ["0:79"], "decisions": 31,
            "predictions_met": 14, "predictions_refuted": 12, "predictions_unknown": 5, "human_interventions": 0,
            "summary": "Played The Legend of Zelda solo for 22 min, 9 new rooms (3 caves), got the wooden sword, "
                       "died twice, 14 of 31 predictions met."})
        await run_pg(pool, w, T0 + timedelta(hours=1))
        lo, hi = T0 - timedelta(minutes=5), T0 + timedelta(minutes=50)
        _, events = await SourceReader(pool, TZ).read(lo, hi, ticks=False, kinds=["retro_play"])
        assert [e.event_id for e in events] == ["retro_play:sess-1"]
        assert events[0].label == "The Legend of Zelda solo, 14 of 31 predictions met, 5 unknown"
        (arc,) = [canon(a) for a in await ChronicleStore(pool).arcs("2026-10-10") if a["kind"] == "play"]
        assert arc["status"] == "closed" and arc["subject_ref"] == "retro_session:sess-1"
        _, off = await SourceReader(pool, TZ, exclude_kinds=("retro_play",)).read(lo, hi, ticks=False)
        assert not [e for e in off if e.source_kind == "retro_play"]
        async with pool.connection() as conn:
            await conn.execute("DROP TABLE retro_play_sessions")
        _, gone = await SourceReader(pool, TZ).read(lo, hi, ticks=False)
        assert not [e for e in gone if e.source_kind == "retro_play"]

    with_db(scenario_fn)


LOOK_INSERT = """
INSERT INTO retro_watch_look (look_id, sitting_id, game_id, looked_at, note, outcome, verdict, want_id,
  settled_at, settled_by_line)
VALUES (%(look_id)s, 's1', 'a-link-to-the-past', %(looked_at)s, %(note)s, %(outcome)s, %(verdict)s, 'want-1',
  %(settled_at)s, %(line)s)
"""


def test_only_settled_checked_holds_looks_are_read_and_the_flag_and_a_missing_table_read_nothing():
    """Game company patch 3 (spec rev 4 section 8): the chronicle never rewrites a stored event, so the SQL
    reads a look only once a line turn settled it as checked_holds. Unchecked, contradicted, unsettled and
    non-stored looks are never read; the event is keyed by settled_at."""
    async def scenario_fn(pool):
        t = T0 + timedelta(minutes=10)
        rows = [("held", "stored", "checked_holds", t), ("contra", "stored", "contradicted", t),
                ("unchecked", "stored", "unchecked", None), ("unsettled", "stored", "checked_holds", None),
                ("empty", "empty", "checked_holds", t), ("late", "stored", "checked_holds", t + timedelta(hours=2))]
        async with pool.connection() as conn:
            for look_id, outcome, verdict, settled in rows:
                await conn.execute(LOOK_INSERT, {"look_id": look_id, "looked_at": t - timedelta(minutes=1),
                                                 "note": f"Link at the castle gate ({look_id})", "outcome": outcome,
                                                 "verdict": verdict, "settled_at": settled, "line": "line-1"})
        lo, hi = T0, T0 + timedelta(hours=1)
        _, events = await SourceReader(pool, TZ).read(lo, hi, ticks=False, kinds=["retro_look"])
        assert [(e.event_id, e.occurred_at) for e in events] == [("retro_look:held", t)]
        assert events[0].label == "Saw on the game screen: Link at the castle gate (held)"
        assert events[0].subject_ref == "retro_sitting:s1" and events[0].payload["settled_by_line"] == "line-1"
        _, off = await SourceReader(pool, TZ, exclude_kinds=("retro_look",)).read(lo, hi, ticks=False)
        assert not [e for e in off if e.source_kind == "retro_look"]
        async with pool.connection() as conn:
            await conn.execute("DROP TABLE retro_watch_look")
        _, gone = await SourceReader(pool, TZ).read(lo, hi, ticks=False)
        assert not [e for e in gone if e.source_kind == "retro_look"]

    with_db(scenario_fn)


STORY_INSERT = """
INSERT INTO vision_motion_story (story_id, stream_id, kind, started_at, ended_at, speed_class, dir_lateral,
  dir_depth, name_label, individual_id, companion_kinds, together_story_ids, published, drop_reason, clean,
  rules_version, sentence, created_at)
VALUES (%(story_id)s, %(stream_id)s, %(kind)s, %(started_at)s, %(ended_at)s, 'walking', 1, -1, %(name_label)s,
  'ind-1', %(companion_kinds)s, %(together)s, %(published)s, NULL, true, 1, 'A person walked.',
  coalesce(%(created_at)s, %(ended_at)s + interval '50 seconds'))
"""


def test_street_rows_become_labelled_street_arcs_and_the_flag_restores_room_only():
    """Episodes from the street (PR #2763 item 1) on real Postgres: the three street reads return only
    notable events (a gated published story, one per walking-together group; a doorbell ring; a
    handoff with p < 0.05), the chronicle folds them into street arcs whose evidence names the source
    row, the flag's off path reads nothing, and a database without the verdict table skips the story
    read instead of failing the whole read."""
    async def scenario_fn(pool):
        start = T0 + timedelta(minutes=2)

        def story(sid, **kw):
            base = {"story_id": sid, "stream_id": "walkway", "kind": "person", "started_at": start,
                    "ended_at": start + timedelta(seconds=15), "name_label": None, "companion_kinds": [],
                    "together": [], "published": True, "created_at": None}
            base.update(kw)
            return base

        stories = [story("a1", companion_kinds=["person"], together=["a2"]),  # kept: lowest id of its group
                   story("a2", companion_kinds=["person"], together=["a1"]),  # same group: skipped
                   story("b1", published=False),                              # parked / glimpse: not published
                   story("c1", kind="vehicle"),                               # traffic
                   story("d1", stream_id="cam0")]                             # the room
        checked = story("v", started_at=start - timedelta(days=3), ended_at=start - timedelta(days=3))
        async with pool.connection() as conn:
            for s in stories + [dict(checked, story_id=f"v{i}") for i in range(52)]:
                await conn.execute(STORY_INSERT, s)
            # Juniper's spot checks: 50 right of 52 on rules version 1 (the live 10-23 tally).
            await conn.execute("INSERT INTO vision_motion_story_verdict (story_id, verdict, rules_version) "
                               "SELECT story_id, CASE WHEN story_id IN ('v0', 'v1') THEN 'wrong_other' ELSE 'right' "
                               "END, 1 FROM vision_motion_story WHERE story_id LIKE 'v%'")
            # The ring is 5 min after story a1: a separate visit (more than 84 s apart).
            await fdb.insert(conn, "vision_events", [
                {"event_id": "ring-1", "stream_id": "doorbell", "event_type": "doorbell_ring",
                 "entities": [], "created_at": start + timedelta(minutes=5)},
                {"event_id": "motion-1", "stream_id": "doorbell", "event_type": "doorbell_motion",
                 "entities": [], "created_at": start + timedelta(minutes=1)}])
            good = (start + timedelta(minutes=3)).isoformat()
            for eid, kind, p, occurred in (("e1", "handoff_missed", 0.01, good), ("e2", "handoff_met", 0.4, good),
                                           ("e3", "approach_door", None, good),
                                           ("e4", "handoff_late", 0.01, "not a time")):  # dropped, never fails the read
                ev = {"event_id": eid, "kind": kind, "stream_ids": ["walkway", "doorbell"], "p_value": p,
                      "occurred_at": occurred, "salience": 0.5, "correlation_id": "c"}
                await fdb.insert(conn, "vision_handoff_street_outbox", [{
                    "event_id": eid, "handoff_id": f"h-{eid}", "kind": kind, "event": ev,
                    "created_at": start + timedelta(minutes=4)}])
        lo, hi = T0 - timedelta(minutes=5), T0 + timedelta(minutes=50)
        _, events = await SourceReader(pool, TZ).read(lo, hi, ticks=False, kinds=["street_event"])
        assert sorted(e.event_id for e in events) == ["street_event:a1", "street_event:e1", "street_event:ring-1"]
        (a1,) = [e for e in events if e.source_ref == "a1"]
        assert a1.label == ("Outside (walkway camera): a person walked left to right, away from the house, with "
                            "other people")  # no people count: the sentence's "1 other person" never leaks
        assert all(e.payload["outside_world"] for e in events)

        w = scenario()
        await run_pg(pool, w, T0 + timedelta(hours=1))
        arcs = [canon(a) for a in await ChronicleStore(pool).arcs("2026-10-10")]
        street = [a for a in arcs if a["kind"] == "street"]
        assert sorted(a["evidence_refs"][0] for a in street) == [
            "vision_events:ring-1", "vision_handoff_street_outbox:e1", "vision_motion_story:a1"]
        assert all(a["subject_label"].startswith("Outside (") for a in street)
        assert not [a for a in arcs if a["kind"] == "company"]  # the street never opens room company

        _, off = await SourceReader(pool, TZ, exclude_kinds=("street_event",)).read(lo, hi, ticks=False)
        assert not [e for e in off if e.source_kind == "street_event"]
        async with pool.connection() as conn:
            await conn.execute("DROP TABLE vision_motion_story_verdict")
        _, partial = await SourceReader(pool, TZ).read(lo, hi, ticks=False, kinds=["street_event"])
        assert sorted(e.source_ref for e in partial) == ["e1", "ring-1"]  # the story read skipped, not failed

    with_db(scenario_fn)


def test_one_visit_is_one_arc_late_written_stories_fold_and_names_say_where_they_came_from():
    """Follow-up to PR #2876 on real Postgres: (a) a walkway story, the doorbell story the handoff loop
    paired with it, and a ring inside the visit fold into ONE street arc; (b) a story written 20 min
    after it ended (past the 300 s read lag) is read in the window it was written in and folded, not
    stored late; (c) a written name reads "(a guess)" unless Juniper vouched for that story."""
    async def scenario_fn(pool):
        start = T0 + timedelta(minutes=2)

        def story(sid, **kw):
            base = {"story_id": sid, "stream_id": "walkway", "kind": "person", "started_at": start,
                    "ended_at": start + timedelta(seconds=10), "name_label": None, "companion_kinds": [],
                    "together": [], "published": True, "created_at": None}
            base.update(kw)
            return base

        late_end = start + timedelta(minutes=20)
        rows = [story("walk"), story("door", stream_id="doorbell", started_at=start + timedelta(seconds=1)),
                story("named", started_at=start + timedelta(minutes=10), ended_at=start + timedelta(minutes=10, seconds=9),
                      name_label="Robin"),
                story("vouched", started_at=start + timedelta(minutes=14), ended_at=start + timedelta(minutes=14, seconds=9),
                      name_label="Robin"),
                story("late", started_at=late_end - timedelta(seconds=9), ended_at=late_end,
                      created_at=late_end + timedelta(minutes=20))]
        async with pool.connection() as conn:
            for s in rows + [story(f"v{i}", started_at=start - timedelta(days=3), ended_at=start - timedelta(days=3))
                             for i in range(50)]:
                await conn.execute(STORY_INSERT, s)
            await conn.execute("INSERT INTO vision_motion_story_verdict (story_id, verdict, rules_version) "
                               "SELECT story_id, 'right', 1 FROM vision_motion_story "
                               "WHERE story_id LIKE 'v%' OR story_id = 'vouched'")
            await fdb.insert(conn, "vision_handoff", [
                {"handoff_id": "h1", "portal_id": "central_walk", "portal_kind": "overlap", "status": "paired",
                 "source_story_id": "door", "target_story_id": "walk"},
                {"handoff_id": "h2", "portal_id": "central_walk", "portal_kind": "overlap", "status": "ambiguous",
                 "source_story_id": "named", "target_story_id": "walk"}])  # ambiguous is not a link
            await fdb.insert(conn, "vision_events", [
                {"event_id": "ring-1", "stream_id": "doorbell", "event_type": "doorbell_ring",
                 "entities": [], "created_at": start + timedelta(seconds=40)}])
            # orion_ask's columns the read uses (the table lives outside the temporal-self export).
            await conn.execute("CREATE TABLE orion_ask (ask_id text, source_kind text, source_ref text, status text, "
                               "answer_detail jsonb, answered_at timestamptz, created_at timestamptz)")
            await fdb.insert(conn, "orion_ask", [
                {"ask_id": "a1", "source_kind": "vision_story_person", "source_ref": "ind-1", "status": "answered",
                 "answer_detail": {"story_id": "late", "action": "name", "name": "Ana"},
                 "answered_at": start, "created_at": start},
                # About a companion on the "named" story's card: never names its walker.
                {"ask_id": "a2", "source_kind": "vision_story_person", "source_ref": "companion-9",
                 "status": "answered", "answer_detail": {"story_id": "named", "action": "name", "name": "Zed"},
                 "answered_at": start, "created_at": start}])

        w = scenario()
        await run_pg(pool, w, T0 + timedelta(hours=1, minutes=10))
        street = sorted((a for a in map(canon, await ChronicleStore(pool).arcs("2026-10-10")) if a["kind"] == "street"),
                        key=lambda a: a["began_at"])
        assert [sorted(a["evidence_refs"]) for a in street] == [
            ["vision_events:ring-1", "vision_motion_story:door", "vision_motion_story:walk"],
            ["vision_motion_story:named"], ["vision_motion_story:vouched"], ["vision_motion_story:late"]]
        assert street[0]["subject_label"].startswith("Outside (walkway camera and doorbell camera): a person walked")
        assert street[1]["subject_label"].startswith("Outside (walkway camera): Robin (a guess) walked")
        assert street[2]["subject_label"].startswith("Outside (walkway camera): Robin (named by Juniper) walked")
        assert street[3]["subject_label"].startswith("Outside (walkway camera): Ana (named by Juniper) walked")
        async with pool.connection() as conn:
            cur = await conn.execute("SELECT count(*) AS n FROM temporal_self_event "
                                     "WHERE late_unfolded AND source_kind = 'street_event'")
            assert (await cur.fetchone())["n"] == 0  # the late-written story folded, nothing stored late

    with_db(scenario_fn)


def test_office_session_labels_the_office_company_arc_and_the_flag_and_a_missing_table_read_nothing():
    """Office sessions (office camera design PR #3127 step B) on real Postgres: the reader returns only
    FINAL room rows (an open row and another camera's row stay out), the chronicle relabels the office
    company arc of the same visit, the flag's off path reads nothing, and a database without the table
    skips the source instead of failing the whole read."""
    async def scenario_fn(pool):
        w = scenario()
        start = T0 + timedelta(minutes=2)
        for n, (to, frm, m) in enumerate((("present", "absent", 0), ("recent", "present", 8), ("absent", "recent", 10))):
            w.add("presence_transition", {"transition_id": f"tr-{n}", "presence_id": "cam0", "from_state": frm,
                                          "to_state": to, "occurred_at": start + timedelta(minutes=m),
                                          "identity_confirmed": False, "label": None})
        label = "Juniper (probably) in the office: sitting at a desk, opening a box; reaching into a cabinet"
        base = {"session_id": "cam0-tr-0", "stream_id": "cam0", "status": "closed", "started_at": start,
                "last_seen_at": start + timedelta(minutes=8), "ended_at": start + timedelta(minutes=8),
                "end_reason": "left", "closed_at": start + timedelta(minutes=19), "who_text": "Juniper (probably)",
                "who": {"text": "Juniper (probably)"}, "unknown_people": 0, "timeline": [], "label": label,
                "individual_ids": [], "image_refs": [], "evidence_refs": [], "ask_id": None}
        w.add("office_session", base)
        async with pool.connection() as conn:
            await fdb.insert(conn, "vision_office_session", [
                dict(base, session_id="cam0-open", status="open", closed_at=None, ended_at=None),
                dict(base, session_id="walkway-x", stream_id="walkway")])
        await run_pg(pool, w, T0 + timedelta(hours=1))
        lo, hi = T0 - timedelta(minutes=5), T0 + timedelta(minutes=50)
        _, events = await SourceReader(pool, TZ).read(lo, hi, ticks=False, kinds=["office_session"])
        assert [e.event_id for e in events] == ["office_session:cam0-tr-0"]
        (arc,) = [canon(a) for a in await ChronicleStore(pool).arcs("2026-10-10") if a["kind"] == "company"]
        assert arc["subject_label"] == label and arc["status"] == "closed"
        assert "vision_office_session:cam0-tr-0" in arc["related_refs"]
        _, off = await SourceReader(pool, TZ, exclude_kinds=("office_session",)).read(lo, hi, ticks=False)
        assert not [e for e in off if e.source_kind == "office_session"]
        async with pool.connection() as conn:
            await conn.execute("DROP TABLE vision_office_session")
        _, gone = await SourceReader(pool, TZ).read(lo, hi, ticks=False)
        assert not [e for e in gone if e.source_kind == "office_session"]

    with_db(scenario_fn)


def test_action_outcome_source_reads_act_rows_only():
    """Ladder retirement PR 6 (2026-11-07): the dispatch ladder's own outcome kinds (summarize,
    maintain, inspect) stopped with dispatch. The source reads only act rows: the act ledger's
    ``act:<verb>`` and the cooling world act's ``self_regulate``."""
    async def scenario_fn(pool):
        at = T0 + timedelta(minutes=10)
        rows = [{"id": n, "dispatch_id": f"d{n}", "dispatch_kind": kind, "target_id": "t", "observed_at": at,
                 "created_at": at, "claim_upheld": True, "prediction_error": 0.1}
                for n, kind in enumerate(("act:make", "self_regulate", "summarize", "maintain", "inspect"), start=1)]
        async with pool.connection() as conn:
            await fdb.load(conn, {"action_outcome": rows})
        _, events = await SourceReader(pool, TZ).read(T0, T0 + timedelta(hours=1))
        kinds = sorted(e.payload["dispatch_kind"] for e in events if e.source_kind == "action_outcome")
        assert kinds == ["act:make", "self_regulate"]

    with_db(scenario_fn)


def test_replica_thought_sql_drops_plans_and_held_back_answers():
    """Issue #4257 on real Postgres: the replica_thought SQL itself (not only the adapter) never returns a plan act
    or a held-back (control) answer. Live had no control row yet when this shipped, so this is the only place the
    ``holdback:control`` clause runs."""
    async def scenario_fn(pool):
        at = T0 + timedelta(minutes=10)
        def act(act_id, actor, obj, note, test_before=None):
            return {"act_id": act_id, "actor": actor, "verb": "ask", "object_ref": obj, "correlation_id": None,
                    "opened_at": at, "closed_at": at + timedelta(seconds=5), "outcome_value": 1.0,
                    "outcome_note": note, "surprise_nats": 0.01, "surprise_kind": "surprisal",
                    "test_before": test_before}
        rows = [
            act("plan", "curiosity.replica", "curiosity_replica_plan:p1", "plan for run r1 | ok"),
            act("ctl", "curiosity.replica.answer", "curiosity_focus:f1",
                "challenge: vague | focus f1 | held back (control): not shown to Prime", "holdback:control"),
            act("trt", "curiosity.replica.answer", "curiosity_focus:f2",
                "challenge: vague | focus f2 | delivered", "holdback:treated"),
            act("reply", "curiosity.replica", "curiosity_replica_reply:r2",
                "answered Prime's focus f2: challenge (treated, delivered)"),
            act("reply_ctl", "curiosity.replica", "curiosity_replica_reply:r3",
                "answered Prime's focus f1: challenge", "holdback:control"),
            act("reply_new", "curiosity.replica", "curiosity_replica_reply:r4",
                "answered Prime's focus f2: challenge, delivered", "holdback:treated"),
            act("reply_open", "curiosity.replica", "curiosity_replica_reply:r5",
                "answered Prime's focus f2: challenge, delivered"),
            act("reply_old_ctl", "curiosity.replica", "curiosity_replica_reply:r6",
                "answered Prime's focus f1: challenge (control)"),
            act("reply_fail", "curiosity.replica", "curiosity_replica_reply:r7",
                "woke: Prime's new focus f2 (act act_p) | failed: invalid_answer"),
            act("reply_none", "curiosity.replica", "curiosity_replica_reply:r8",
                "woke: Prime's new focus f2 (act act_p) | answered Prime's focus f2: no answer made (see notes)"),
            act("other", "prime", "curiosity_focus:f3", "not the replica"),
        ]
        async with pool.connection() as conn:
            assert await fdb.insert(conn, "grammar_acts", rows) == 11
        import app.temporal_self_sources as sources_mod
        seen: list[str] = []
        adapter = sources_mod.ADAPTERS["replica_thought"]
        sources_mod.ADAPTERS["replica_thought"] = lambda r, tz: (seen.append(r["act_id"]), adapter(r, tz))[1]
        try:
            _, events = await SourceReader(pool, TZ).read(T0, T0 + timedelta(hours=1), kinds=["replica_thought"])
        finally:
            sources_mod.ADAPTERS["replica_thought"] = adapter
        # the SQL alone: no plan, no held-back answer, no held-back reply, no unstamped clean reply,
        # no old control sentence, no other actor. An old treated sentence and a stamped treated reply stay.
        assert sorted(seen) == ["reply", "reply_fail", "reply_new", "reply_none", "trt"]
        got = sorted(e.source_ref for e in events if e.source_kind == "replica_thought")
        assert got == ["reply", "reply_fail", "reply_new", "reply_none", "trt"]
        assert all("treated" not in e.label for e in events if e.source_kind == "replica_thought")

    with_db(scenario_fn)


def test_a_late_ack_revises_the_stored_drive_through_the_chronicle():
    """PR #4797 review (commit 7d25d83454): the revision branch was only tested by calling INSERT_EVENT_SQL directly;
    live, the chronicle's moved-row guard dropped the re-emitted drive first. This runs the Chronicler against the real
    store: the drive is stored as timeout, the late ack moves stored_at, and the stored row becomes completed, keeps
    its salience, keeps the replaced words, and is folded once."""
    from app.temporal_self_chronicle import ChronicleConfig, SalienceBook
    from orion.integration.organs import load_organs
    from orion.temporal_self import ReducerConfig
    from test_temporal_self_chronicle import ack_late, revised_drive_world

    async def scenario_fn(pool):
        w, eid = revised_drive_world()
        store = ChronicleStore(pool)
        ch = Chronicler(store=store, reader=FakeReader(w), now=lambda: w.now,
                        cfg=ChronicleConfig(reducer=ReducerConfig(tz_name=TZ), read_lag_sec=300.0, backfill_days=0),
                        salience=SalienceBook(load_organs().magnitude_rule, store.magnitude_history))

        async def until(t):
            while w.now < t:
                w.now += STEP
                assert (await ch.step())["error"] is None

        async def row():
            async with pool.connection() as conn:
                return await (await conn.execute(
                    "SELECT verdict, label, salience, payload_json, ingested_at, late_unfolded"
                    " FROM temporal_self_event WHERE event_id = %s", (eid,))).fetchone()

        await until(T0 + timedelta(minutes=40))
        first = await row()
        assert first["verdict"] == "timeout"
        async with pool.connection() as conn:   # as if ranked and shown an hour ago
            await conn.execute("UPDATE temporal_self_event SET salience = 0.6, ingested_at = ingested_at"
                               " - interval '1 hour' WHERE event_id = %s", (eid,))
        aged = await row()
        ack_late(w)
        await until(T0 + timedelta(hours=1, minutes=30))
        after = await row()
        assert after["verdict"] == "completed" and "after timeout" in after["label"]
        assert after["salience"] == 0.6                      # a revision arrives unscored: keep the stored rank
        assert after["ingested_at"] > aged["ingested_at"]     # the now shows it again
        assert after["late_unfolded"] is False
        (old,) = after["payload_json"]["supersedes"]
        assert old["verdict"] == "timeout" and old["label"] == first["label"]
        assert ch.moved_total == 0 and ch.revision_candidates_total == 1

    with_db(scenario_fn)


def test_a_pick_saved_late_takes_back_the_not_saved_note():
    """Issue #5348 (Orion's review of PR #5876, round 2): the sitting is stored one pick short, then the row lands."""
    from app.temporal_self_chronicle import ChronicleConfig
    from app.temporal_self_store import INSERT_EVENT_SQL, event_row
    from orion.temporal_self import ReducerConfig
    from orion.temporal_self.sources import choice_sitting

    def sitting(n, stored_at):
        return {"sitting": "reading:reading:s1", "lane": "reading", "occurred_at": T0 + timedelta(minutes=5),
                "last_row_at": stored_at, "declined_all": False, "picks_expected": 2, "turned_down": 3,
                "correlation_id": "turn-1", "picks": [{"choice_id": f"reading:reading:s1:{i}", "text": f"page {i}"} for i in range(n)]}

    async def scenario_fn(pool):
        w = scenario()
        short = sitting(1, T0 + timedelta(minutes=5))
        w.add("choice_sitting", short)
        eid = choice_sitting(short, TZ).event_id
        ch = Chronicler(store=ChronicleStore(pool), reader=FakeReader(w), now=lambda: w.now,
                        cfg=ChronicleConfig(reducer=ReducerConfig(tz_name=TZ), read_lag_sec=300.0, backfill_days=0))

        async def until(t):
            while w.now < t:
                w.now += STEP
                assert (await ch.step())["error"] is None

        async def row():
            async with pool.connection() as conn:
                return await (await conn.execute(
                    "SELECT label, related_refs, payload_json AS p FROM temporal_self_event WHERE event_id = %s", (eid,))).fetchone()

        await until(T0 + timedelta(minutes=40))
        first = await row()
        assert "(1 not saved)" in first["label"] and first["p"]["not_saved"] == 1
        w.rows = [r for r in w.rows if r.kind != "choice_sitting"]
        w.add("choice_sitting", sitting(2, T0 + timedelta(minutes=50)))
        await until(T0 + timedelta(hours=1, minutes=30))
        after = await row()
        assert after["label"] == "chose 2 links to read next, passed on 3: page 0; page 1"
        assert after["related_refs"][1:] == ["personality_choice:reading:reading:s1:0", "personality_choice:reading:reading:s1:1"]
        assert after["p"]["not_saved"] == 0 and len(after["p"]["choice_ids"]) == 2
        assert [s["label"] for s in after["p"]["supersedes"]] == [first["label"]]
        assert ch.moved_total == 0 and ch.revision_candidates_total == 1
        async with pool.connection() as conn:  # a shorter copy never replaces a fuller one
            await conn.execute(INSERT_EVENT_SQL, event_row(choice_sitting(short, TZ)))
        assert (await row()) == after

    with_db(scenario_fn)


def test_a_chronicle_revised_oldest_lowest_drive_keeps_a_seat_in_the_now():
    """PR #4797 review round 2, question 4, chronicle to store: three embodied_action rows. The drive the chronicle
    revises is the oldest and has the lowest stored salience (0.1); two newer drives were felt after it with 0.8 and
    0.9. NOW_MAX_PER_ORGAN is 2. The revised drive must be one of the two rows offered, with its witness words."""
    from datetime import datetime as _dt, timezone as _tz

    from app.temporal_self_chronicle import ChronicleConfig, SalienceBook
    from app.temporal_self_store import INSERT_EVENT_SQL, ExperienceStore, event_row
    from orion.integration.organs import load_organs
    from orion.schemas.temporal_self import NOW_MAX_PER_ORGAN
    from orion.temporal_self import ReducerConfig
    from orion.temporal_self.now import build_now
    from orion.temporal_self.sources import embodied_action
    from test_temporal_self_chronicle import ack_late, drive_row, revised_drive_world

    async def scenario_fn(pool):
        w, eid = revised_drive_world()
        store = ChronicleStore(pool)
        ch = Chronicler(store=store, reader=FakeReader(w), now=lambda: w.now,
                        cfg=ChronicleConfig(reducer=ReducerConfig(tz_name=TZ), read_lag_sec=300.0, backfill_days=0),
                        salience=SalienceBook(load_organs().magnitude_rule, store.magnitude_history))

        async def until(t):
            while w.now < t:
                w.now += STEP
                assert (await ch.step())["error"] is None

        await until(T0 + timedelta(minutes=40))
        async with pool.connection() as conn:   # the drive was ranked low and shown an hour ago
            await conn.execute("UPDATE temporal_self_event SET salience = 0.1, ingested_at = ingested_at"
                               " - interval '1 hour' WHERE event_id = %s", (eid,))
            for i, (aid, sal) in enumerate((("a-mid", 0.8), ("a-new", 0.9)), start=1):
                ev = embodied_action(drive_row("failed", T0 + timedelta(minutes=20 + i), action_id=aid,
                                               started_at=T0 + timedelta(minutes=20 + i),
                                               ended_at=T0 + timedelta(minutes=20 + i, seconds=1)), TZ)
                await conn.execute(INSERT_EVENT_SQL, event_row(ev, late=False, salience=sal))
            await conn.execute("UPDATE temporal_self_event SET ingested_at = now() - interval '30 minutes'"
                               " WHERE event_id IN ('embodied_action:a-mid', 'embodied_action:a-new')")
        ack_late(w)
        await until(T0 + timedelta(hours=1, minutes=30))
        assert ch.revision_candidates_total == 1
        now = _dt.now(_tz.utc)
        since = now - timedelta(minutes=45)        # the reader looked after the old drive, before the two new ones
        rows, total = await ExperienceStore(pool).candidates(since=since, as_of=now + timedelta(minutes=1),
                                                             own_kinds=[], per_kind=NOW_MAX_PER_ORGAN)
        body = [r for r in rows if r["source_kind"] == "embodied_action"]
        assert sorted(r["event_id"] for r in body) == sorted([eid, "embodied_action:a-new"])
        shown = build_now(rows, "prime", since=since, as_of=now, shown_id="s1", registry=load_organs(),
                          candidates_total=total)
        items = [i for i in shown.items if i.source_kind == "embodied_action"]
        assert items[0].event_id == eid and items[0].label.startswith("revised: ")
        assert "after timeout" in items[0].label
        assert [i.salience for i in items][0] == 0.1        # the rank stays the first store's (issue #4841)

    with_db(scenario_fn)


def test_census_is_read_only_once_every_registry_clock_has_a_row(monkeypatch):
    """Orion's review of PR #4859, round 2, question 2: the completeness gate on the real SQL. With the registry at 3
    clocks, a window with 2 rows gives no census; the third row makes it one census."""
    import app.temporal_self_sources as sources_mod

    monkeypatch.setattr(sources_mod, "rhythm_clock_count", lambda: 3)

    async def scenario_fn(pool):
        end = T0 + timedelta(minutes=10)

        def clock(cid, skip=None):
            return {"clock_id": cid, "window_start": end - timedelta(days=14), "window_end": end,
                    "rate_period_sec": None if skip else 60.0, "median_tick_gap_sec": None if skip else 60.0,
                    "spread": None if skip else 0.2, "last_event_phase": None, "load_holds_ge_10m": 0,
                    "burst": False, "skip_reason": skip}

        reader = SourceReader(pool, TZ)
        async with pool.connection() as conn:
            assert await fdb.insert(conn, "rhythm_clock_measure",
                                    [clock("a"), clock("b", "unverified_source")]) == 2
        _, events = await reader.read(T0, T0 + timedelta(hours=1), kinds=["rhythm_measure"])
        assert [e for e in events if e.source_kind == "rhythm_measure"] == []
        async with pool.connection() as conn:
            assert await fdb.insert(conn, "rhythm_clock_measure", [clock("c")]) == 1
        _, events = await reader.read(T0, T0 + timedelta(hours=1), kinds=["rhythm_measure"])
        (census,) = [e for e in events if e.source_kind == "rhythm_measure"]
        assert census.payload["clock_count"] == 3 and census.payload["measured_count"] == 2

    with_db(scenario_fn)
