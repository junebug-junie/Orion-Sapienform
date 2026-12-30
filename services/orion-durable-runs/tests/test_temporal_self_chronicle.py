"""Temporal Self patch 3: the chronicle runs the pure reducer live (no database here; see
test_temporal_self_chronicle_postgres.py for the real SQL).

What is pinned: a restart or a failed commit neither double-folds nor drops a row; a row written
within the read lag is folded and one written after it is counted once and never folded; first
boot backfills and closes yesterday; a stale stored state resets to its own day; a second writer is
refused; body summaries attach once; the chronicle node never breaks the regulate node.
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT), str(TESTS)]

from app.temporal_self_chronicle import ChronicleConfig, Chronicler  # noqa: E402
from orion.temporal_self import ReducerConfig, advance_clock, fold, initial_state  # noqa: E402
from orion.temporal_self.sources import ADAPTERS  # noqa: E402
from orion.temporal_self.broadcast import tick_from_log_row  # noqa: E402
from temporal_self_world import TZ, FakeReader, FakeStore, Row, World, broadcast_row, event_ids, utc  # noqa: E402

T0 = utc(2026, 10, 10, 15, 0)  # 09:00 America/Denver
STEP = timedelta(seconds=120)


def cfg(**kw) -> ChronicleConfig:
    base = dict(reducer=ReducerConfig(tz_name=TZ), read_lag_sec=300.0, backfill_days=0)
    base.update(kw)
    return ChronicleConfig(**base)


def chat(i: int, at: datetime, session: str = "s1", juniper: bool = True) -> dict:
    return {"id": f"chat-{i}", "correlation_id": f"corr-{i}", "session_id": session, "source": "hub",
            "created_at": at.replace(tzinfo=None), "has_prompt": juniper, "unsolicited": not juniper}


def scenario() -> World:
    w = World(T0)
    w.ticks(T0, ["A"] * 10 + ["B"] * 6 + ["A"] * 10 + [None] * 5 + ["C"] * 8)
    w.add("chat_turn", chat(1, T0 + timedelta(minutes=5)))
    w.add("chat_turn", chat(2, T0 + timedelta(minutes=20)))
    for i, (a, b) in enumerate(((0, 10), (12, 20))):
        w.add("field_dominance_run", {"run_id": f"run-{i}", "target_id": "node:x", "target_kind": "node",
                                      "started_at": T0 + timedelta(minutes=a), "ended_at": T0 + timedelta(minutes=b),
                                      "tick_count": 12, "min_streak_at_run": 3, "left_censored": False})
    # A reverie (reveries that ask): an experience only; it opens no arc.
    w.add("reverie_question", {"question_id": "q-1", "thread_id": "th-1", "seed_kind": "absence",
                               "seed_refs": ["vision_percept_expectation:e-1"], "question": "Who passed at 07:10?",
                               "routed_to": "none", "created_at": T0 + timedelta(minutes=3)})
    w.add("metacog_observation", {"id": "mc-1", "correlation_id": "mcc-1", "severity": "degraded", "trigger_kind": "x",
                                  "timestamp": (T0 + timedelta(minutes=6, seconds=5)).isoformat(),
                                  "trigger_timestamp": (T0 + timedelta(minutes=6)).replace(tzinfo=None)})
    for m in range(0, 60, 2):
        w.body["cluster"].append({"observed_at": T0 + timedelta(minutes=m), "chassis_watts": 1500.0 + m})
    return w


def run(ch: Chronicler, w: World, until: datetime) -> list[dict]:
    out = []
    while w.now < until:
        w.now += STEP
        out.append(asyncio.run(ch.step()))
    return out


def chronicler(w: World, store: FakeStore, **kw) -> Chronicler:
    return Chronicler(store=store, reader=FakeReader(w), cfg=cfg(**kw), now=lambda: w.now)


def strip_body(arc_json: str) -> dict:
    d = json.loads(arc_json)
    d.pop("body", None)
    return d


def pure_reference(w: World, watermark: datetime) -> dict:
    """One fold over everything up to the watermark: what any chunking must reproduce."""
    rc = ReducerConfig(tz_name=TZ)
    ticks = [tick_from_log_row(r.row) for r in w.rows if r.kind == "broadcast"]
    events = [e for e in (ADAPTERS[r.kind](r.row, TZ) for r in w.rows if r.kind != "broadcast") if e is not None]
    s = advance_clock(initial_state(), utc(2026, 10, 10, 6, 0), rc)
    s = advance_clock(fold(s, ticks, events, rc), watermark, rc)
    return {k: json.loads(a.model_dump_json(exclude={"body"})) for k, a in s.arcs.items()}


def test_live_steps_reproduce_one_pass_fold():
    w, store = scenario(), FakeStore()
    ch = chronicler(w, store)
    run(ch, w, T0 + timedelta(hours=2))
    assert {k: strip_body(v) for k, v in store.arcs.items()} == pure_reference(w, ch.watermark)
    kinds = sorted(json.loads(v)["kind"] for v in store.arcs.values())
    assert kinds.count("attention") >= 2 and "conversation" in kinds and "interoception" in kinds
    assert "reverie" not in kinds  # a reverie_question is an experience, never an arc
    a = next(json.loads(v) for v in store.arcs.values() if json.loads(v)["subject_ref"] == "A")
    assert a["attention_returns"] == 1 and a["interruptions"]          # A -> B -> A
    assert json.loads(store.frame)["skipped_at_or_before_watermark"] == 0
    assert not event_ids(store, late=True)


def test_restart_mid_day_neither_double_folds_nor_drops():
    w1, s1 = scenario(), FakeStore()
    run(chronicler(w1, s1), w1, T0 + timedelta(hours=2))

    w2, s2 = scenario(), FakeStore()
    run(chronicler(w2, s2), w2, T0 + timedelta(minutes=13))     # mid-arc: A is open, B building
    ch = chronicler(w2, s2)                                       # restart: state comes from the store
    run(ch, w2, T0 + timedelta(hours=2))

    assert s2.arcs == s1.arcs
    assert s2.frame == s1.frame
    assert s2.state_row[0] == s1.state_row[0] and s2.state_row[2] == s1.state_row[2]
    assert set(s2.events) == set(s1.events)
    assert json.loads(s2.frame)["skipped_at_or_before_watermark"] == 0


def test_failed_commit_rereads_the_same_window():
    w1, s1 = scenario(), FakeStore()
    run(chronicler(w1, s1), w1, T0 + timedelta(hours=2))

    w2, s2 = scenario(), FakeStore()
    ch = chronicler(w2, s2)
    run(ch, w2, T0 + timedelta(minutes=10))
    held = ch.watermark
    s2.fail_next = 1
    out = run(ch, w2, w2.now + STEP)
    assert out[-1]["error"] and ch.watermark == held              # nothing advanced
    run(ch, w2, T0 + timedelta(hours=2))
    assert s2.arcs == s1.arcs and s2.frame == s1.frame and s2.state_row[2] == s1.state_row[2]


def test_row_written_inside_the_lag_is_folded():
    w, store = scenario(), FakeStore()
    w.add("chat_turn", chat(9, T0 + timedelta(minutes=40), session="s2"), delay=timedelta(seconds=200))
    run(chronicler(w, store), w, T0 + timedelta(hours=1))
    convs = [json.loads(v) for v in store.arcs.values() if json.loads(v)["subject_ref"] == "s2"]
    assert len(convs) == 1 and convs[0]["evidence_refs"] == ["chat_history_log:chat-9"]
    assert json.loads(store.frame)["skipped_at_or_before_watermark"] == 0


def test_row_written_after_the_lag_is_counted_once_and_never_folded():
    w, store = scenario(), FakeStore()
    w.add("chat_turn", chat(9, T0 + timedelta(minutes=40), session="s2"), delay=timedelta(seconds=200))
    run(chronicler(w, store, read_lag_sec=60.0), w, T0 + timedelta(hours=1, minutes=30))
    assert not [v for v in store.arcs.values() if json.loads(v)["subject_ref"] == "s2"]
    assert event_ids(store, late=True) == {"chat_turn:chat-9"}
    frame = json.loads(store.frame)
    assert frame["skipped_at_or_before_watermark"] == 1         # counted once, not once per probe
    assert any("not folded" in x for x in frame["warnings"])


def test_a_pursuits_ending_that_lands_hours_late_closes_its_arc():
    def moment(i, verdict, minute):
        return {"moment_id": f"pmoment_{i}", "pursuit_id": "pursuit_aaaaaaaaaaaa", "verdict": verdict, "said_by": "orion", "turn_no": 1,
                "at": T0 + timedelta(minutes=minute), "words": "why does the pond freeze", "words_mark": "marked"}

    w, store = World(T0), FakeStore()
    w.add("pursuit_moment", moment(1, "opened", 1))
    w.add("pursuit_moment", moment(2, "finished", 9), delay=timedelta(hours=3))
    ch = chronicler(w, store)
    run(ch, w, T0 + timedelta(hours=2))
    (arc,) = [json.loads(v) for v in store.arcs.values()]
    assert arc["status"] == "open" and arc["subject_label"].startswith("why does the pond freeze (")
    run(ch, w, T0 + timedelta(hours=4))
    (arc,) = [json.loads(v) for v in store.arcs.values()]
    assert arc["status"] == "closed" and event_ids(store, late=True) == {"pursuit_moment:pmoment_2"}


def test_late_probe_never_reaches_before_where_reading_began():
    w, store = World(T0), FakeStore()
    # A row from before the origin (06:00Z, local midnight) that only becomes visible now.
    w.add("chat_turn", chat(1, utc(2026, 10, 10, 5, 50)), delay=timedelta(hours=9, minutes=20))
    run(chronicler(w, store), w, T0 + timedelta(minutes=10))
    assert not event_ids(store, late=True)


def test_first_boot_backfills_from_yesterdays_midnight_and_closes_it():
    now = utc(2026, 10, 10, 18, 0)
    w, store = World(now), FakeStore()
    w.ticks(utc(2026, 10, 9, 20, 0), ["A"] * 12)
    ch = chronicler(w, store, backfill_days=1)
    out = asyncio.run(ch.step())
    assert ch.health()["origin"] == "2026-10-09T06:00:00+00:00"   # 10-09 00:00 America/Denver
    assert ch.days_closed == ["2026-10-09"] and "2026-10-09" in store.days
    day = json.loads(store.days["2026-10-09"])
    assert [a["kind"] for a in day["arcs"]] == ["attention"] and day["arcs"][0]["status"] == "closed"
    assert out["watermark"] == (now - timedelta(seconds=300)).isoformat() and out["error"] is None
    assert json.loads(store.frame)["day_id"] == "2026-10-10"


def test_invalid_stored_state_resets_to_that_days_midnight():
    w, store = scenario(), FakeStore()
    store.state_row = (T0 - timedelta(minutes=30), utc(2026, 10, 10, 6, 0), b"not gzip")
    ch = chronicler(w, store)
    run(ch, w, T0 + timedelta(minutes=4))
    assert "stored state invalid" in ch.reset_reason
    assert ch.health()["origin"] == "2026-10-10T06:00:00+00:00" and ch.last_error is None
    assert store.commits >= 1


def test_a_second_writer_is_refused_then_reloads():
    w1, s1 = scenario(), FakeStore()
    run(chronicler(w1, s1), w1, T0 + timedelta(hours=1))

    w, store = scenario(), FakeStore()
    a, b = chronicler(w, store), chronicler(w, store)
    run(a, w, T0 + timedelta(minutes=10))
    asyncio.run(b.step())                         # b loads a's state
    w.now += STEP
    asyncio.run(a.step())                         # a moves the stored watermark
    refused = asyncio.run(b.step())               # b's window started from the old one
    assert "StaleWriterError" in refused["error"]
    while w.now < T0 + timedelta(hours=1):
        w.now += STEP
        asyncio.run(b.step())                     # b reloads and carries on alone
    assert store.arcs == s1.arcs and store.state_row[2] == s1.state_row[2]


def test_body_attaches_once_to_closed_non_reverie_arcs():
    w, store = scenario(), FakeStore()
    run(chronicler(w, store), w, T0 + timedelta(hours=2))
    arcs = [json.loads(v) for v in store.arcs.values()]
    closed = [a for a in arcs if a["status"] == "closed"]
    assert closed
    for a in closed:
        if a["kind"] == "reverie":
            assert a["body"] is None
        else:
            assert a["body"] is not None
    first_a = min((a for a in arcs if a["subject_ref"] == "A"), key=lambda a: a["began_at"])
    assert first_a["body"]["cluster_sample_count"] > 0 and first_a["body"]["chassis_watts_mean"] > 1500.0


def test_retention_runs_on_boot_then_every_six_hours():
    w, store = scenario(), FakeStore()
    ch = chronicler(w, store)
    run(ch, w, T0 + timedelta(minutes=30))
    assert len(store.retention_calls) == 1


# --- the chronicle node inside the temporal_self.update thread -------------------------------


def _driver(chronicle):
    from langgraph.checkpoint.memory import InMemorySaver

    from app.temporal_self_driver import TemporalSelfDriver
    from test_temporal_self_regulate import World as RegWorld

    rw = RegWorld()
    return rw, TemporalSelfDriver(checkpointer=InMemorySaver(), deps=rw.deps(chronicle=chronicle), tick_sec=120.0)


def test_chronicle_failure_never_breaks_regulation():
    async def boom():
        raise RuntimeError("relation temporal_self_state does not exist")

    rw, d = _driver(boom)
    out = asyncio.run(d.step({"event_id": "tick:1", "kind": "tick"}))
    assert rw.projected and rw.projected[-1].arousal.arousal_level == "idle"
    assert "chronicle_failed" in out["warnings"] and "does not exist" in out["chronicle"]["error"]
    assert d.health()["chronicle"]["error"]


def test_chronicle_summary_rides_the_step():
    async def ok():
        return {"watermark": "2026-10-10T17:55:00+00:00", "windows": 1, "error": None}

    rw, d = _driver(ok)
    out = asyncio.run(d.step({"event_id": "tick:1", "kind": "tick"}))
    assert out["chronicle"]["windows"] == 1 and "chronicle_failed" not in out["warnings"]
    assert d.health()["chronicle"]["watermark"].startswith("2026-10-10")


def test_thread_without_chronicle_is_unchanged():
    rw, d = _driver(None)
    out = asyncio.run(d.step({"event_id": "tick:1", "kind": "tick"}))
    assert out["chronicle"] is None and rw.projected


# --- review findings (2026-10-10) ------------------------------------------------------------


def test_memory_that_lands_hours_after_its_moment_is_folded_into_that_moments_arc():
    """#3400: episode_memory rows are distilled hours after ``occurred_at``. The reader had long
    passed that time, so every one was stored late and never joined an arc (27 of 30 late rows on
    11-13). Read by write time, the row folds in the window it lands in and binds by occurred_at."""
    w, store = World(T0), FakeStore()
    w.ticks(T0, ["A"] * 30, every=137.0)   # A holds 15:00 to 16:06
    occurred, created = T0 + timedelta(minutes=20), T0 + timedelta(hours=3)
    # The row does not exist until it is written: visible from created_at, whatever the reader keys on.
    w.rows.append(Row("memory_episode", {"memory_id": "mem-1", "episode_id": "ep-1", "purpose": "happened",
                                         "occurred_at": occurred, "created_at": created}, created + timedelta(seconds=1)))
    run(chronicler(w, store), w, T0 + timedelta(hours=3, minutes=30))
    assert event_ids(store, late=True) == set()
    assert "memory_episode:mem-1" in event_ids(store, late=False)
    (arc,) = [json.loads(v) for v in store.arcs.values() if json.loads(v)["kind"] == "attention"]
    assert arc["context_event_ids"] == ["memory_episode:mem-1"]
    assert json.loads(store.frame)["skipped_at_or_before_watermark"] == 0


def test_live_tick_jitter_is_not_reported_as_a_gap_and_a_real_hole_is():
    """#3400 through the driver: ticks at the live pace (median 137 s, some past 180 s) raise no
    gap warning and leave one arc; a 20-minute hole is still reported, without the word outage."""
    w, store = World(T0), FakeStore()
    t, i = T0, 0
    for sec in [118.0, 137.0, 150.0, 190.0, 137.0, 110.0, 224.0, 137.0, 140.0, 310.0, 125.0, 137.0, 335.0, 131.0] * 2:
        w.add("broadcast", broadcast_row(i, t, "A"))
        t, i = t + timedelta(seconds=sec), i + 1
    ch = chronicler(w, store)
    run(ch, w, t + timedelta(minutes=6))
    frame = json.loads(store.frame)
    assert not [x for x in frame["warnings"] if "gap" in x]
    (arc,) = [json.loads(v) for v in store.arcs.values() if json.loads(v)["kind"] == "attention"]
    assert len(arc["segments"]) == 1 and arc["source_gap_resumes"] == 0
    w.ticks(t + timedelta(minutes=20), ["A"] * 4, every=137.0, first=i)
    run(ch, w, t + timedelta(minutes=40))
    (line,) = [x for x in json.loads(store.frame)["warnings"] if "gaps today" in x]
    assert line.startswith("broadcast log gaps today: 1 ") and "outage" not in line


def test_abandoned_deferral_finalised_ninety_minutes_later_is_counted_late():
    """`abandoned` lands ~5,400 s after started_at (live): beyond a 30-min probe it vanished."""
    w, store = scenario(), FakeStore()
    w.add("visual_deferral", {"attempt_id": "att-9", "started_at": T0 + timedelta(minutes=10), "outcome": "abandoned",
                              "result_json": {"reason": "timeout", "detail": {"state": "normal"}}},
          delay=timedelta(seconds=5400))
    run(chronicler(w, store), w, T0 + timedelta(hours=2, minutes=30))
    assert "visual_deferral:att-9" in event_ids(store, late=True)
    assert json.loads(store.frame)["skipped_at_or_before_watermark"] == 1


def test_census_written_three_hours_after_its_window_end_is_counted_late():
    """The measure pass runs 24 h from boot, not at a fixed hour: live 2026-12-09 the row for the 07:00Z window landed
    ~3 h later. Beyond the 30-min probe it was never read, so Orion never saw a census."""
    w, store = scenario(), FakeStore()
    w.add("rhythm_measure", {"window_end": T0 + timedelta(minutes=10), "clock_count": 46, "measured_count": 28,
                             "burst_count": 0, "skipped_count": 18, "load_holds_ge_10m": 0, "clocks": []},
          delay=timedelta(hours=3))
    run(chronicler(w, store), w, T0 + timedelta(hours=3, minutes=30))
    assert any(i.startswith("rhythm_measure:") for i in event_ids(store, late=True))


def test_census_waits_for_every_registry_clock_and_says_so(caplog):
    """The pass writes one clock at a time; a census stored half-written is never re-read (code review). Orion's
    review of PR #4859, round 2: a short window is held back WITH a log line, once per window, never in silence."""
    import logging

    from app.temporal_self_sources import QUERIES, complete_census_rows, rhythm_clock_count
    (q,) = [x for x in QUERIES if x.kind == "rhythm_measure"]
    assert "rhythm_clock_count" not in q.sql  # checked in Python, so it can log
    assert rhythm_clock_count() >= 40  # the registry, not a constant (46 clocks on 2026-12-09)
    short = {"window_end": "2026-12-09 07:00:00+00:00", "clock_count": 45}
    full = {"window_end": "2026-12-08 07:00:00+00:00", "clock_count": 46}
    warned: set = set()
    with caplog.at_level(logging.WARNING, logger="app.temporal_self_sources"):
        assert complete_census_rows([short, full], 46, warned) == [full]
        assert complete_census_rows([short], 46, warned) == []          # still short: not logged twice
        assert complete_census_rows([dict(short, clock_count=46)], 46, warned) == [dict(short, clock_count=46)]
    lines = [r.getMessage() for r in caplog.records if "temporal_self_census_incomplete" in r.getMessage()]
    assert len(lines) == 1 and "rows=45 registry_clocks=46" in lines[0]


def test_a_row_whose_available_time_moves_later_is_not_folded_twice():
    """An upsert that rewrites completed_at (curiosity_offer_decisions.py's outcome upsert) makes
    the same run available again later; it must not become a second arc."""
    def run_row(done):
        return {"run_id": "run-x", "decided_at": T0, "turn_started_at": T0 + timedelta(minutes=1), "arm": "a",
                "offered": [], "completed_at": done, "turn_ok": True, "n_tested": 1, "n_moved": 0, "n_formed": 0}

    w, store = scenario(), FakeStore()
    w.add("curiosity_run", run_row(T0 + timedelta(minutes=20)))
    ch = chronicler(w, store)
    run(ch, w, T0 + timedelta(minutes=40))
    w.rows = [r for r in w.rows if r.row.get("run_id") != "run-x"]
    w.add("curiosity_run", run_row(T0 + timedelta(minutes=50)))
    run(ch, w, T0 + timedelta(hours=1, minutes=30))
    assert [json.loads(v)["kind"] for v in store.arcs.values()].count("curiosity") == 1
    assert ch.moved_total == 1 and ch.health()["moved_total"] == 1


def drive_row(status: str, stored_at: datetime, **kw) -> dict:
    row = {"action_id": "a-1", "body_id": "hermes-car", "node": "hermes", "source": "orion", "who": None,
           "correlation_id": "drive-1", "requested": {"left": 40, "right": 40, "ttl_ms": 200}, "applied": {},
           "status": status, "reason": "no_ack_from_uno", "motion_observed": None, "witness_reason": None,
           "started_at": T0 + timedelta(minutes=10), "ended_at": T0 + timedelta(minutes=10, seconds=1),
           "stored_at": stored_at}
    row.update(kw)
    return row


def revised_drive_world() -> tuple[World, str]:
    """A timeout drive stored first; a late ack then turns it completed and sql-writer moves stored_at 40 min on."""
    from orion.temporal_self.sources import embodied_action
    w = scenario()
    first = drive_row("timeout", T0 + timedelta(minutes=10, seconds=2), timeline=[{"status": "timeout"}])
    w.add("embodied_action", first)
    return w, embodied_action(first, TZ).event_id


def ack_late(w: World) -> None:
    w.rows = [r for r in w.rows if r.kind != "embodied_action"]
    w.add("embodied_action", drive_row("completed", T0 + timedelta(minutes=50), reason="applied_output_ttl_elapsed",
                                       timeline=[{"status": "timeout"}, {"status": "completed"}]))


def test_a_revised_drive_reaches_the_store_and_is_never_folded_twice(monkeypatch, caplog):
    """PR #4797 review (commit 7d25d83454): the moved-row guard dropped the re-emitted drive before the store saw it,
    so the store's revision branch never fired live. A moved embodied_action now goes to the store, not the fold."""
    import logging

    import app.temporal_self_chronicle as mod
    caplog.set_level(logging.INFO, logger="orion-durable-runs.temporal_self_chronicle")
    folded: list[str] = []
    real_fold = mod.fold
    monkeypatch.setattr(mod, "fold", lambda s, t, ev, c: (folded.extend(e.event_id for e in ev), real_fold(s, t, ev, c))[1])
    w, eid = revised_drive_world()
    store = FakeStore()
    ch = chronicler(w, store)
    run(ch, w, T0 + timedelta(minutes=40))
    assert store.events[eid][0].verdict == "timeout"
    ack_late(w)
    run(ch, w, T0 + timedelta(hours=1, minutes=30))
    stored, late = store.events[eid]
    assert stored.verdict == "completed" and "after timeout" in stored.label and late is False
    assert folded.count(eid) == 1                      # folded once, at its first available time
    assert ch.moved_total == 0 and ch.revision_candidates_total == 1
    assert ch.health()["revision_candidates_total"] == 1
    # PR #4797 review round 2, question 5: the counter resets on restart; the log line is the durable trace.
    lines = [r.getMessage() for r in caplog.records if "temporal_self_revision_rows" in r.getMessage()]
    assert len(lines) == 1 and "count=1" in lines[0] and eid in lines[0]


def test_other_kinds_keep_the_moved_row_guard_beside_a_revised_drive():
    def run_row(done):
        return {"run_id": "run-x", "decided_at": T0, "turn_started_at": T0 + timedelta(minutes=1), "arm": "a",
                "offered": [], "completed_at": done, "turn_ok": True, "n_tested": 1, "n_moved": 0, "n_formed": 0}

    w, eid = revised_drive_world()
    w.add("curiosity_run", run_row(T0 + timedelta(minutes=20)))
    store = FakeStore()
    ch = chronicler(w, store)
    run(ch, w, T0 + timedelta(minutes=40))
    ack_late(w)
    w.rows = [r for r in w.rows if r.row.get("run_id") != "run-x"]
    w.add("curiosity_run", run_row(T0 + timedelta(minutes=50)))
    run(ch, w, T0 + timedelta(hours=1, minutes=30))
    assert ch.moved_total == 1 and ch.revision_candidates_total == 1
    assert store.events[eid][0].verdict == "completed"
    assert [json.loads(v)["kind"] for v in store.arcs.values()].count("curiosity") == 1


def test_reset_refold_still_folds_rows_it_had_stored():
    w1, s1 = scenario(), FakeStore()
    run(chronicler(w1, s1), w1, T0 + timedelta(hours=2))

    w2, s2 = scenario(), FakeStore()
    run(chronicler(w2, s2), w2, T0 + timedelta(hours=1))
    wm, origin, _ = s2.state_row
    s2.state_row = (wm, origin, b"stale shape")                  # e.g. a reducer version bump
    ch = chronicler(w2, s2)
    run(ch, w2, T0 + timedelta(hours=2))
    assert ch.reset_reason and ch.moved_total == 0
    assert s2.arcs == s1.arcs and s2.frame == s1.frame


def test_step_budget_spreads_a_long_catch_up_over_steps(monkeypatch):
    import app.temporal_self_chronicle as mod

    monkeypatch.setattr(mod, "STEP_BUDGET_SEC", 0.0)
    w, store = World(utc(2026, 10, 10, 18, 0)), FakeStore()
    ch = chronicler(w, store, backfill_days=1)
    first = asyncio.run(ch.step())
    assert first["windows"] == 1 and first["error"] is None       # progress, but one window only
    while ch.watermark < w.now - timedelta(seconds=300):
        asyncio.run(ch.step())
    assert ch.days_closed == ["2026-10-09"]


def test_a_hung_chronicle_times_out_and_regulation_still_steps():
    async def hang():
        await asyncio.sleep(5)

    from langgraph.checkpoint.memory import InMemorySaver

    from app.temporal_self_driver import TemporalSelfDriver
    from test_temporal_self_regulate import World as RegWorld

    rw = RegWorld()
    d = TemporalSelfDriver(checkpointer=InMemorySaver(), deps=rw.deps(chronicle=hang, chronicle_timeout_sec=0.05), tick_sec=120.0)
    out = asyncio.run(d.step({"event_id": "tick:1", "kind": "tick"}))
    assert "timeout" in out["chronicle"]["error"] and "chronicle_failed" in out["warnings"]
    assert rw.projected and rw.projected[-1].arousal.arousal_level == "idle"


def test_late_deferrals_count_in_the_body_thermal_refusals():
    w, store = scenario(), FakeStore()
    w.add("visual_deferral", {"attempt_id": "att-hot", "started_at": T0 + timedelta(minutes=2), "outcome": "deferred_thermal",
                              "result_json": {"reason": "hot", "detail": {"state": "hot"}}})
    run(chronicler(w, store), w, T0 + timedelta(hours=2))
    first_a = min((json.loads(v) for v in store.arcs.values() if json.loads(v)["subject_ref"] == "A"),
                  key=lambda a: a["began_at"])
    assert first_a["body"]["thermal_refusals"] == 1


def test_replica_thought_reads_the_raw_table_not_the_readonly_view():
    """The read-role view nulls holdback: on replica rows (issue #4858). This query treats a null
    test_before as not control, so it must keep reading public.grammar_acts, not orion_scope.grammar_acts."""
    from app.temporal_self_sources import QUERIES

    query = next(item for item in QUERIES if item.kind == "replica_thought")
    assert "FROM grammar_acts" in query.sql
    assert "orion_scope" not in query.sql
    assert "coalesce(test_before, '') <> 'holdback:control'" in query.sql


def test_a_replica_note_the_drift_guard_drops_is_logged_once(caplog):
    """Orion's review of PR #4859, round 2, question 3: the guard's drops are countable from the log, one line per
    act, and the note text is never logged."""
    import logging

    from app.temporal_self_sources import SourceReader

    reader = SourceReader(pool=None, tz_name="America/Denver")
    eaten = {"act_id": "act_x", "actor": "curiosity.replica", "outcome_note": "answered Prime's focus f1: support [arm=treated]"}
    clean = {"act_id": "act_y", "actor": "curiosity.replica", "outcome_note": "answered Prime's focus f1: support (treated)"}
    with caplog.at_level(logging.WARNING, logger="app.temporal_self_sources"):
        reader._log_arm_guard_drops([eaten, clean])
        reader._log_arm_guard_drops([eaten])
    lines = [r.getMessage() for r in caplog.records if "temporal_self_replica_arm_guard_drop" in r.getMessage()]
    assert lines == ["temporal_self_replica_arm_guard_drop act_id=act_x actor=curiosity.replica"]


def test_census_reader_adds_the_band_verdict_from_the_registry():
    """Orion's review of PR #4859, round 3, question 3: the reader marks each measured clock with the band check the
    measure pass logs. Skipped clocks and in-band clocks get no key; a JSON string from the driver is parsed."""
    import json

    from app.temporal_self_sources import census_band_verdicts

    bands = {"phys": (1, 300.0), "inv": (1, 300.0), "ok": (1, 120.0), "ev": (1, None), "skip": (1, 300.0)}
    clocks = [{"id": "phys", "median_tick_gap_sec": 720.0, "burst": False},
              {"id": "inv", "median_tick_gap_sec": 3616.0, "burst": False},
              {"id": "ok", "median_tick_gap_sec": 120.0, "burst": False},
              {"id": "ev", "median_tick_gap_sec": 99999.0, "burst": False},
              {"id": "skip", "median_tick_gap_sec": None, "skip_reason": "unverified_source"},
              {"id": "gone", "median_tick_gap_sec": 5.0}]
    (row,) = census_band_verdicts([{"window_end": "w", "clocks": json.dumps(clocks)}], bands)
    got = {c["id"]: c.get("band_verdict") for c in row["clocks"]}
    assert got == {"phys": "above_band", "inv": "source_mismatch", "ok": None, "ev": None, "skip": None, "gone": None}


def test_the_chronicle_selects_experiment_results_by_the_shared_list():
    from app.temporal_self_sources import QUERIES
    from orion.temporal_self.sources import EXPERIMENT_RESULT_ESTIMATORS

    (q,) = [x for x in QUERIES if x.kind == "experiment_result"]
    listed = q.sql.split("details->>'estimator' IN (")[1].split(")")[0]
    assert tuple(x.strip(" '") for x in listed.split(",")) == EXPERIMENT_RESULT_ESTIMATORS
    # The lost-bets answer and the car's house map are counts, not experiments: read under their own claim_kind.
    assert ("claim_kind = 'observational_effect' AND details->>'estimator' IN ('returned_bets_answer', "
            "'house_map_result')") in q.sql
    assert "house_map_asked" not in q.sql  # that Juniper was asked is not an experience
    assert "%(lo)s" in q.sql and "%(hi)s" in q.sql


def test_a_way_waits_for_its_turns_judgment_and_is_then_stored_once_with_its_title(tmp_path, monkeypatch):
    """A turn is judged when it ends, long after the chronicle read the moment it wrote the way (Risk 18 of PR #6040)."""
    from app.temporal_self_chronicle import LATE_PROBE_OVERRIDES
    from app.temporal_self_sources import SourceReader, available_at
    from orion.dig import wiki
    from orion.ways import moments

    assert LATE_PROBE_OVERRIDES["way_moment"] > moments.HOLD_FOR.total_seconds()
    wrote = T0 + timedelta(minutes=10)
    (tmp_path / "wiki").mkdir()
    page = f"wiki:a-way v1 turn:t1 written:{wrote:%Y-%m-%dT%H:%M:%SZ} kind:way topic:thing\nLook first\nbody\n"
    for name in ("a-way.md", "a-way.v1.md"):
        (tmp_path / "wiki" / name).write_text(page, encoding="utf-8")
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setenv("ORION_DIG_NOW_ROOT", str(REPO_ROOT))
    monkeypatch.setenv("ORION_WAYS_ENABLED", "true")

    w, store = scenario(), FakeStore()
    judged = T0 + timedelta(hours=2)
    monkeypatch.setattr(wiki, "turn_marks", lambda ts: {t: False for t in ts} if w.now >= judged else {})
    real = moments.read_way_moments
    monkeypatch.setattr(moments, "read_way_moments", lambda *a, **kw: real(*a, now=w.now, **kw))
    files = SourceReader(None, TZ)

    class Reader(FakeReader):
        ways_receipt = property(lambda self: files.ways_receipt)

        async def read(self, lo, hi, **kw):
            ticks, events = await super().read(lo, hi, **kw)
            if kw.get("kinds") is None or "way_moment" in kw["kinds"]:
                found = [ADAPTERS["way_moment"](r, TZ) for r in await files._way_rows(lo, hi)]
                events = [*events, *(e for e in found if lo <= available_at(e) < hi)]
            return ticks, events

    ch = Chronicler(store=store, reader=Reader(w), cfg=cfg(), now=lambda: w.now)
    ways = lambda: [e for e, _late in store.events.values() if e.source_kind == "way_moment"]  # noqa: E731

    run(ch, w, T0 + timedelta(hours=1))
    assert ch.last_error is None and ways() == []
    assert ch.health()["ways"]["status"] == "read" and ch.health()["ways"]["held"] == 1

    run(ch, w, judged + timedelta(minutes=30))
    [stored] = ways()
    assert stored.payload["title"] == "Look first" and "title_withheld" not in stored.payload
    assert ch.health()["ways"]["held"] == 0


@pytest.mark.parametrize(("home", "ways", "status"), [("nowhere", "true", "missing"), ("", "false", "off")])
def test_health_tells_a_missing_wiki_from_a_switched_off_one(tmp_path, monkeypatch, home, ways, status):
    from app.temporal_self_sources import SourceReader

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / home))
    monkeypatch.setenv("ORION_WAYS_ENABLED", ways)
    reader = SourceReader(None, TZ)
    assert reader.ways_receipt["status"] == "never_read"
    assert asyncio.run(reader._way_rows(T0, T0 + STEP)) == []
    assert reader.ways_receipt["status"] == status


def test_a_failed_read_of_the_ways_costs_no_other_source_and_is_said(tmp_path, monkeypatch):
    from app.temporal_self_sources import SourceReader
    from orion.ways import moments

    def broken(*_a, **_kw):
        raise OSError("synthetic")

    monkeypatch.setattr(moments, "read_way_moments", broken)
    reader = SourceReader(None, TZ)
    assert asyncio.run(reader._way_rows(T0, T0 + STEP)) == []
    assert (reader.ways_receipt["status"], reader.ways_receipt["error"]) == ("failed", "OSError")
