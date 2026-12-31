"""The attention winner reader on real Postgres (design 2026-12-15, patch 3): judged once, one coin, the proof offer first, the
blind in logs and health.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

from app import attention_win_evidence as ev  # noqa: E402
from app.attention_win_offers import AttentionWinOffers  # noqa: E402
from orion.attention import win_offers as wo  # noqa: E402

T = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
M, H = timedelta(minutes=1), timedelta(hours=1)
MIGRATIONS = ["manual_migration_prime_thought_attention_v1.sql", "manual_migration_attention_win_offer_v1.sql",
              "manual_migration_prime_presence_v1.sql", "manual_migration_prime_thought_attention_reads_v1.sql", "manual_migration_prime_thought_attention_wants_v1.sql",
              "manual_migration_attention_test_progress_v1.sql"]
SOURCES = """
CREATE TABLE substrate_attention_broadcast_log (log_id text, generated_at timestamptz, projection_json jsonb);
CREATE TABLE prediction_forecast (forecast_id bigserial, series_id text, role text, score_status text, horizon_min int,
  point float, actual float, abs_error float, in_80 boolean, quantiles jsonb, target_ts timestamptz, scored_at timestamptz);
CREATE TABLE vision_office_session (session_id text, stream_id text, started_at timestamptz, ended_at timestamptz);
CREATE TABLE want_ledger (decision_id text, want_id text, outcome text, decided_at timestamptz, decision jsonb);
CREATE TABLE vision_scene_inventory (stream_id text, observed_at timestamptz, believed_labels jsonb);
CREATE TABLE vision_events (event_id text, event_type text, narrative text, created_at timestamptz, stream_id text);
"""
ROOM, BODY, CAM = "node:prediction.room", "node:prediction.body", "node:substrate.perception"


class Market:
    def __init__(self, outcome="funded"):
        self.outcome, self.bids, self.released, self.ledger = outcome, [], [], None

    async def bid(self, want, now):
        self.bids.append(want)
        if self.ledger is not None:
            await self.ledger(want, now)
        return SimpleNamespace(outcome=self.outcome, reason="net_positive")

    def release(self, want_id):
        self.released.append(want_id)


class Bench:
    def __init__(self, pool, arms=("offered",), **kw):
        self.pool, self.now, self.market = pool, T, Market()
        self.arms, self.draws = list(arms), 0
        self.kw = {"test_id": "t", "expects": ["A"], **kw}
        self.market.ledger = self.ledger
        self.reader = self.new_reader()

    def new_reader(self):
        def draw():
            self.draws += 1
            return self.arms[(self.draws - 1) % len(self.arms)]
        return AttentionWinOffers(tick_sec=60, pool_getter=lambda: self.pool, market_getter=lambda: self.market,
                                  clock=lambda: self.now, draw=draw, **self.kw)

    async def sql(self, sql, *params):
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql, params or None)
            return await cur.fetchall() if cur.description else []

    async def ledger(self, want, now):
        await self.sql("INSERT INTO want_ledger VALUES ('d', %s, %s, %s, '{}')", want.want_id, self.market.outcome, now)

    async def act(self, at, actor="prime", ref="prime_thought:x"):
        self.acts = getattr(self, "acts", 0) + 1
        await self.sql("INSERT INTO grammar_acts (act_id, trace_id, level, actor, verb, object_ref, opened_at)"
                       " VALUES (%s, 't', 'act', %s, 'infer', %s, %s)", f"a{self.acts}", actor, ref, at)

    async def setup(self):
        import temporal_self_fixture_db as fdb
        async with self.pool.connection() as conn:
            for s in fdb.statements(SOURCES):  # the fixture already makes some of them, with other columns
                await conn.execute(f"DROP TABLE IF EXISTS {s.split('(')[0].split()[-1]}")
                await conn.execute(s)
            for name in MIGRATIONS:
                for s in fdb.statements((REPO_ROOT / "services/orion-sql-db" / name).read_text()):
                    await conn.execute(s)
        await self.thinks(T - 30 * H, self.kw["expects"])  # the Prime this test was set up for is already running

    async def win(self, at, source=ROOM, happened=True):
        """Two rows in a row ending at ``at``, then one with no winner, plus the forecast miss behind it."""
        for t, s in ((at - 4 * M, source), (at, source), (at + M, None)):
            contest = {"winner": s, "candidates": [{"source_id": source, "percentile_now": 0.95}]}
            await self.sql("INSERT INTO substrate_attention_broadcast_log VALUES ('x', %s, %s::jsonb)", t, json.dumps(
                {"frame": {"debug": {"world_first": contest}}, "selected_open_loop_id": "loop-1" if s else None}))
        if happened and source in ev.SERIES:
            for h, miss in ((5, 2.0), (1440, 9.0)):
                await self.sql(
                    "INSERT INTO prediction_forecast (series_id, role, score_status, horizon_min, point, actual, abs_error, in_80,"
                    " quantiles, target_ts, scored_at) VALUES (%s, 'champion', 'scored', %s, 20, %s, %s, false, %s::jsonb, %s, %s)",
                    ev.SERIES[source], h, 20 + miss, miss, '{"0.1": 19.5, "0.9": 20.5}', at - 5 * M, at - 4 * M)
        await self.act(at - H)  # Prime is alive
        self.now = at + 2 * M

    async def prove(self, reads=("A",)):
        """The first offer is funded and wakes a thought: the clock starts."""
        await self.win(T)
        await self.reader.tick()
        [r] = await self.rows()
        await self.thought(r["win_id"], did=True, reads=reads)
        self.market.bids.clear()
        return r

    async def thought(self, win_id, did, reads=("A",)):
        await self.sql("INSERT INTO prime_thought_attention (thought_id, thought_at, woke_ref, event_refs, line_absent,"
                       " did_something, prime_reads) VALUES (%s, %s, %s, '{}', 'x', %s, %s)", f"th-{win_id}", self.now,
                       wo.offer_ref(win_id), did, list(reads) if reads else None)

    async def thinks(self, at, reads):
        """A thought that no offer woke, and what it could read."""
        await self.sql("INSERT INTO prime_thought_attention (thought_id, thought_at, line_absent, prime_reads) VALUES (%s, %s, 'x', %s)",
                       f"free-{at.isoformat()}", at, reads)

    async def rows(self):
        return await self.sql("SELECT * FROM attention_win_offer ORDER BY won_at")


def run(fn, **kw):
    async def go(pool):
        b = Bench(pool, **kw)
        await b.setup()
        await fn(b)
    with_db(go)


def test_the_first_win_is_a_proof_offer_with_no_coin_and_the_clock_starts_once_it_wakes_prime():
    async def go(b):
        await b.win(T)
        assert await b.reader.tick() == "proving"
        [r] = await b.rows()
        assert r["proof"] and not r["counted"] and r["arm"] is None and b.draws == 0 and r["market_outcome"] == "funded"
        # The day-ahead miss (9 C) is not why this won: the contest scores the short forecasts only.
        assert r["what_happened"] == "office temp: I forecast 20.0 °C 5 min ahead and it was 22.0 °C (outside its likely range)"
        [want] = b.market.bids
        assert want.event_ref == f"attention_win:{r['win_id']}" and want.family == "attention.win" and want.salience == 0.95
        assert want.window.latest == r["won_at"] + 2 * H and b.market.released == [want.want_id]
        await b.reader.tick()
        assert len(b.market.bids) == 1  # funded: not bid again
        await b.thought(r["win_id"], did=True)
        assert await b.reader.tick() == "running"
    run(go)


def test_no_offer_goes_out_until_the_newest_thought_reads_what_this_test_was_set_up_for(caplog):
    """A pull restarts this service before orion-mind. An offer that woke the old Prime in between would start the clock with the old
    list, and the new Prime's first thought would end the test as "changed" (Orion, PR #5769)."""
    async def go(b):
        async def guard():
            return (await b.sql("SELECT state, guard FROM attention_test_progress"))[0]
        await b.thinks(T - H, ["A", "OLD"])  # newer than the setup's: the old Prime still thinks
        await b.win(T)
        assert await b.reader.tick() == "proving" and b.market.bids == []
        [r] = await b.rows()
        assert (r["proof"], r["counted"], r["arm"], r["why_not"]) == (False, False, None, "prime_not_ready") and b.draws == 0
        assert b.reader.health()["prime_reads"] == {"state": "waiting_for_the_new_prime", "missing": [], "extra": ["OLD"]}
        assert dict(await guard()) == {"state": "proving", "guard": "waiting for the new Prime"}
        await b.thinks(T + H, None)  # a thought that did not say what it read is not proof either
        await b.win(T + 2 * H, source=BODY)
        await b.reader.tick()
        assert b.market.bids == [] and b.reader.health()["prime_reads"]["missing"] == ["A"]
        await b.thinks(T + 3 * H, ["A"])  # orion-mind restarted: the next win is the proof offer, 2 h spacing not needed
        await b.win(T + 3 * H + 10 * M, source=ROOM)
        assert await b.reader.tick() == "proving" and len(b.market.bids) == 1
        last = (await b.rows())[-1]
        assert b.reader.health()["prime_reads"] == {"state": "not_started"}
        assert last["proof"] and dict(await guard()) == {"state": "proving", "guard": "waiting"}
        await b.thought(last["win_id"], did=True)
        assert await b.reader.tick() == "running"
    run(go)
    assert caplog.text.count("waiting_for_the_new_prime") == 2


def test_the_service_starts_the_test_with_the_files_own_list():
    main = (Path(__file__).resolve().parents[1] / "app/main.py").read_text()
    assert "test_id, expects, is_open = open_test_id(), expected_reads(), test_is_open()" in main
    assert "test_id=test_id, expects=expects, is_open=is_open," in main


def test_a_test_closed_by_hand_judges_no_win_flips_no_coin_and_says_so():
    """Closed on 2026-12-24 while it ran. An offer drawn before that is still bid for: Prime was already told of it."""
    async def go(b):
        await b.prove()
        await b.win(T + 3 * H, source=BODY)
        assert await b.reader.tick() == "running"
        [_, drawn] = await b.rows()
        b.kw["is_open"] = False
        await b.sql("UPDATE attention_win_offer SET last_bid_at = NULL, market_outcome = NULL WHERE win_id = %s", drawn["win_id"])
        b.market.bids.clear()
        again = b.new_reader()
        assert await again.tick() == "closed" and len(b.market.bids) == 1
        draws = b.draws
        await b.win(T + 8 * H)
        assert await again.tick() == "closed"
        assert len(await b.rows()) == 2 and b.draws == draws and len(b.market.bids) == 1
        health = again.health()
        assert health["stopped"] and health["enabled"]
        [p] = await b.sql("SELECT state FROM attention_test_progress WHERE test_id = 't'")
        assert p["state"] == "closed"
    run(go)


def test_a_test_whose_proof_offer_wakes_nobody_in_24_hours_stops_until_a_new_test_id():
    async def go(b):
        await b.win(T)
        await b.reader.tick()
        await b.win(T + 25 * H, source=BODY)
        assert await b.reader.tick() == "failed" and len(await b.rows()) == 1
        assert b.reader.health()["stopped"] is True
        b.kw["test_id"] = "t2"
        assert await b.new_reader().tick() == "proving"
    run(go)


def test_a_counted_win_gets_one_coin_and_a_restart_never_draws_again():
    async def go(b):
        await b.prove()
        await b.win(T + 3 * H, source=BODY)
        await b.reader.tick()
        await b.new_reader().tick()  # a restart sees the same rows
        rows = await b.rows()
        assert [(r["counted"], r["arm"]) for r in rows] == [(False, None), (True, "held_back")] and b.draws == 1
        assert b.market.bids == [] and rows[1]["offered_at"] is None  # held back: a row, and nothing in the market
        await b.win(T + 6 * H, source=ROOM)
        await b.reader.tick()
        assert (await b.rows())[2]["arm"] == "offered" and len(b.market.bids) == 1
    run(go, arms=("held_back", "offered"))


def test_no_coin_is_flipped_for_a_win_that_could_not_wake_prime():
    async def go(b):
        await b.prove()
        for _ in range(20):
            await b.act(T + 2 * H)
        await b.win(T + 3 * H, source=BODY)
        await b.reader.tick()
        await b.sql("DELETE FROM grammar_acts")
        await b.win(T + 5 * H, source=BODY, happened=False)
        await b.reader.tick()
        assert [r["why_not"] for r in await b.rows()] == ["proof_offer", "prime_budget", "nothing_found"]
        assert b.draws == 0 and b.market.bids == []
        # Other acts of actor prime, and thoughts more than a day old, do not use the budget.
        for _ in range(20):
            await b.act(T + 6 * H, ref="claude_tool:x")
            await b.act(T - 20 * H)
        await b.win(T + 8 * H, source=BODY)
        await b.reader.tick()
        assert (await b.rows())[-1]["counted"] is True
    run(go)


def test_a_source_prime_ignored_is_quiet_for_a_day_and_the_others_are_not():
    async def go(b):
        await b.prove()
        await b.win(T + 3 * H, source=BODY)
        await b.reader.tick()
        await b.thought((await b.rows())[1]["win_id"], did=False)
        await b.win(T + 10 * H, source=BODY)
        await b.reader.tick()
        await b.win(T + 13 * H, source=ROOM)
        await b.reader.tick()
        assert [r["why_not"] for r in await b.rows()] == ["proof_offer", None, "source_quiet", None]
    run(go)


def test_a_room_camera_win_during_an_office_visit_that_made_its_own_want_is_skipped():
    async def go(b):
        await b.prove()
        at = T + 3 * H
        await b.sql("INSERT INTO vision_events VALUES ('e', 'visual_observation', 'A person sits at the desk.', %s, 'cam0')", at - M)
        await b.sql("INSERT INTO vision_office_session VALUES ('s1', 'cam0', %s, NULL)", at - 20 * M)
        await b.sql("INSERT INTO want_ledger VALUES ('d', 'o', 'funded', %s, %s::jsonb)", at - 15 * M,
                    json.dumps({"want": {"event_ref": "office_session:s1"}}))
        await b.win(at, source=CAM)
        await b.reader.tick()
        assert (await b.rows())[1]["why_not"] == "has_own_want"
    run(go)


def test_an_unanswered_bid_is_tried_again_and_stops_when_the_offer_ends():
    async def go(b):
        b.market.outcome = "deferred"
        await b.win(T)
        await b.reader.tick()
        b.now = T + 4 * M
        await b.reader.tick()
        assert len(b.market.bids) == 1
        b.now = T + 8 * M
        await b.reader.tick()
        assert len(b.market.bids) == 2 and b.market.bids[0].want_id == b.market.bids[1].want_id
        b.now = T + 2 * H
        await b.reader.tick()
        assert len(b.market.bids) == 2 and (await b.rows())[0]["market_outcome"] == "deferred"
    run(go)


def test_a_win_first_seen_late_is_stored_but_never_offered_and_a_long_silence_of_the_contest_is_stored():
    async def go(b):
        await b.win(T)
        b.now = T + 20 * M
        await b.reader.tick()
        await b.reader.tick()
        assert [(r["why_not"], r["counted"], r["proof"], r["what_happened"]) for r in await b.rows()] == [
            ("seen_late", False, False, None)]
        assert b.market.bids == [] and b.draws == 0
        await b.win(T + 8 * H)
        await b.reader.tick()
        await b.reader.tick()
        [g] = await b.sql("SELECT * FROM attention_contest_gap")
        assert g["started_at"] == T + M and g["ended_at"] == T + 8 * H - 4 * M
    run(go)


def test_the_logs_and_health_hold_no_win_id_source_arm_or_counted_decision(caplog):
    caplog.set_level(logging.DEBUG)

    async def go(b):
        await b.prove()
        for i, src in ((3, BODY), (6, ROOM), (9, BODY)):
            await b.win(T + i * H, source=src, happened=i != 6)
            await b.reader.tick()

        async def boom(want, now):
            raise RuntimeError(f"bid for {want.event_ref} arm offered")

        b.market.bid = boom
        await b.win(T + 24 * H, source=ROOM)
        await b.reader.tick()
        seen = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("orion.durable_runs.attention"))
        seen += json.dumps(b.reader.health())
        assert "wins_seen=4" in seen and "bid:RuntimeError" in seen
        rows = await b.rows()
        hidden = [r["win_id"] for r in rows] + [ROOM, BODY, "room", "body", "offered", "held_back", "counted", "arm",
                                                "why_not", "quiet", "attention_win:"]
        assert [h for h in hidden if h in seen] == []
    run(go, arms=("offered", "held_back"))


def test_only_a_funded_proof_offer_that_woke_prime_soon_starts_the_clock():
    """orion-mind without the attention.win rule also wakes on a win, at 90 minutes: that must not start the clock."""
    async def go(b):
        b.market.outcome = "deferred"
        await b.win(T)
        await b.reader.tick()
        [r] = await b.rows()
        await b.thought(r["win_id"], did=True)
        assert await b.reader.tick() == "proving"                    # not funded
        await b.sql("UPDATE attention_win_offer SET market_outcome = 'funded'")
        await b.sql("UPDATE prime_thought_attention SET thought_at = %s", r["offered_at"] + 90 * M)
        assert await b.reader.tick() == "proving"                    # too late: the old rule woke it
        await b.sql("UPDATE prime_thought_attention SET thought_at = %s", r["offered_at"] + 5 * M)
        await b.sql("UPDATE attention_win_offer SET proof = false")
        assert await b.reader.tick() == "proving"                    # not a proof offer
        await b.sql("UPDATE attention_win_offer SET proof = true")
        assert await b.reader.tick() == "running"
    run(go)


def test_the_proof_offer_keeps_its_distance_too_and_a_new_test_id_does_not_judge_a_win_again():
    async def go(b):
        await b.prove()
        await b.win(T + 1 * H, source=BODY)
        await b.reader.tick()
        assert (await b.rows())[1]["why_not"] == "within_2h"
        b.kw["test_id"] = "t2"
        again = b.new_reader()
        await again.tick()
        assert len(await b.rows()) == 2 and again.health()["wins_seen_today"] == 0
    run(go)


def test_a_broken_lookup_costs_one_win_and_not_the_reader():
    async def go(b):
        await b.sql("DROP TABLE vision_events")
        await b.win(T, source=CAM)
        await b.reader.tick()
        await b.win(T + 3 * H)
        await b.reader.tick()
        assert [r["why_not"] for r in await b.rows()] == ["lookup_failed", "proof_offer"] and len(b.market.bids) == 1
        assert b.reader.health()["errors"] == {"lookup:UndefinedTable": 1}
    run(go)


def test_a_bid_that_fails_is_never_stored_as_funded_and_a_lost_decision_is_bid_again():
    async def go(b):
        async def boom(want, now):
            raise TimeoutError
        real, b.market.bid = b.market.bid, boom
        await b.win(T)
        await b.reader.tick()
        assert (await b.rows())[0]["market_outcome"] == "no_answer"
        b.market.bid, b.market.ledger = real, None   # decided funded, but the ledger row is lost on its way
        b.now = T + 10 * M
        await b.reader.tick()
        b.market.ledger = b.ledger
        b.now = T + 16 * M
        await b.reader.tick()
        b.now = T + 22 * M
        await b.reader.tick()
        assert len(b.market.bids) == 2
    run(go)


def test_a_forecast_scored_after_the_win_is_not_what_happened():
    async def go(b):
        await b.win(T)
        await b.sql("UPDATE prediction_forecast SET scored_at = %s", T + M)
        await b.reader.tick()
        assert (await b.rows())[0]["why_not"] == "nothing_found"
    run(go)


def test_the_reader_stops_after_45_days_that_count_and_a_silence_still_going_on_is_not_a_day():
    async def go(b):
        await b.prove()
        b.now = T + timedelta(days=45, hours=1)
        await b.sql("INSERT INTO substrate_attention_broadcast_log VALUES ('x', %s, '{}'::jsonb)", b.now - 2 * M)
        await b.sql("DELETE FROM attention_contest_gap")
        await b.sql("DELETE FROM substrate_attention_broadcast_log WHERE generated_at < %s", b.now - H)
        assert await b.reader.tick() == "over" and b.reader.health()["stopped"] is True
        await b.sql("UPDATE substrate_attention_broadcast_log SET generated_at = %s", b.now - 8 * H)
        assert await b.reader.tick() == "running"
    run(go)


def test_a_late_run_that_began_before_the_window_is_not_stored_under_a_wrong_id():
    async def go(b):
        for i in range(8):  # one long run; the window will start inside it
            await b.sql("INSERT INTO substrate_attention_broadcast_log SELECT %s, %s, projection_json"
                        " FROM substrate_attention_broadcast_log LIMIT 1", f"r{i}", T + i * 5 * M) if i else await b.win(T)
        b.now = T + 3 * H + 8 * M
        await b.reader.tick()
        assert await b.rows() == []
    run(go)


def test_a_source_with_no_lookup_is_named_as_that_and_not_as_nothing_found():
    async def go(b):
        await b.win(T, source="node:substrate.brand_new", happened=False)
        await b.reader.tick()
        assert (await b.rows())[0]["why_not"] == "no_lookup" and b.market.bids == []
        assert "node:substrate.street" in ev.KNOWN and "world:hub" in ev.KNOWN
    run(go)


def test_no_coin_while_prime_is_switched_off_and_the_newest_click_decides():
    """Prime's OFF switch (PR #5223): a coin flipped then would offer a win to nobody."""
    async def go(b):
        async def click(at, off):
            await b.sql("INSERT INTO prime_presence_switch (kind, at, off, switched_at, switched_by) VALUES ('click', %s, %s, %s, 'hub')",
                        at, off, at)
        await b.prove()
        await click(T + H, True)
        await b.win(T + 7 * H)
        await b.reader.tick()
        r = (await b.rows())[-1]
        assert (r["why_not"], r["counted"], r["arm"]) == ("prime_off", False, None) and b.draws == 0 and b.market.bids == []
        await click(T + 8 * H, False)
        await b.win(T + 14 * H)
        await b.reader.tick()
        assert (await b.rows())[-1]["counted"] and b.draws == 1
    run(go)


# --- one test, one Prime (issue #5334) --------------------------------------------------------

def test_the_test_stops_for_good_when_what_prime_reads_changes(caplog):
    async def go(b):
        await b.prove(reads=["A", "B"])
        await b.thinks(T + 3 * M, ["A", "B"])
        await b.win(T + 3 * H, source=BODY)
        assert await b.reader.tick() == "running" and b.reader.health()["prime_reads"] == {"state": "same"}
        await b.thinks(T + 4 * H, ["A", "C"])
        await b.win(T + 7 * H)
        with caplog.at_level(logging.WARNING):
            assert await b.reader.tick() == "changed"
        assert len(await b.rows()) == 2  # no coin after the change
        health = b.reader.health()
        assert health["stopped"] and health["clock_started"] and health["prime_reads"] == {
            "state": "changed", "at": (T + 4 * H).isoformat(), "added": ["C"], "removed": ["B"]}
        assert "attention_win_reader_stopped state=changed" in caplog.text and '"added": ["C"]' in caplog.text
        await b.thinks(T + 8 * H, ["A", "B"])  # changed back: the days between are still another Prime's
        b.now = T + 60 * 24 * H
        assert await b.new_reader().tick() == "changed"
    run(go)


def test_a_thought_that_recorded_nothing_is_not_a_change_and_is_said_to_be_unrecorded():
    async def go(b):
        await b.prove()
        assert await b.reader.tick() == "running" and b.reader.health()["prime_reads"] == {"state": "same"}
        await b.thinks(T + 2 * H, None)
        # The last one recorded nothing: "same", and it says what it does not know.
        assert await b.reader.tick() == "running"
        assert (r := b.reader.health()["prime_reads"])["state"] == "same" and r["unrecorded_thoughts"] == 1
    run(go)


def test_the_clock_does_not_start_while_prime_records_nothing():
    """An older orion-mind answers the offer but sends no list: no clock and no coin, so no test without its guard."""
    async def go(b):
        await b.prove(reads=None)
        await b.win(T + 3 * H, source=BODY)
        assert await b.reader.tick() == "proving" and b.draws == 0
        b.now = T + 25 * H
        assert await b.reader.tick() == "failed"
    run(go)


def test_the_end_is_told_only_after_the_last_win_s_two_hours():
    """Orion can match the moment the last win ends the test to that win, and an offer they never saw would then be a held-back one."""
    async def go(b):
        await b.prove()
        await b.sql("INSERT INTO attention_win_offer (win_id, test_id, source, loop_id, first_row_at, won_at, what_happened, counted, arm)"
                    " SELECT 'w' || n, 't', 's', 'l', %s, %s, 'x', true, 'held_back' FROM generate_series(1, 166) n", T + 5 * H, T + 5 * H)
        for at, told, stopped in ((T + 6 * H, "running", False), (T + 7 * H + M, "over", True)):
            b.now = at
            await b.sql("INSERT INTO substrate_attention_broadcast_log VALUES ('x', %s, '{}'::jsonb)", at - M)
            assert await b.reader.tick() == "over"  # no more coins, whatever is told
            [p] = await b.sql("SELECT state FROM attention_test_progress")
            assert p["state"] == told and b.reader.health()["stopped"] is stopped
    run(go)


def test_what_prime_read_before_the_clock_started_does_not_matter():
    async def go(b):
        await b.thinks(T - 3 * H, ["OLD"])
        await b.thinks(T - 2 * H, ["A"])  # the new Prime's first thought: only then does an offer go out
        await b.prove()
        await b.thinks(T + 1 * H, ["A"])
        assert await b.reader.tick() == "running"
    run(go)


def test_a_change_first_seen_after_unrecorded_thoughts_counts_from_the_first_of_them():
    async def go(b):
        await b.prove(reads=["A"])
        await b.thinks(T + 2 * H, ["A"])
        await b.thinks(T + 3 * H, None)
        await b.thinks(T + 5 * H, ["B"])
        b.now = T + 6 * H
        assert await b.reader.tick() == "changed" and b.reader.health()["prime_reads"]["at"] == (T + 3 * H).isoformat()
        again = b.new_reader()  # a restart still says why it stopped
        assert await again.tick() == "changed" and again.health()["prime_reads"]["state"] == "changed"
    run(go)


def test_health_names_a_change_written_down_by_hand_and_the_image_holds_the_file():
    from pathlib import Path

    reader = AttentionWinOffers(test_id="2026-12-a", expects=[], tick_sec=60, pool_getter=lambda: None, market_getter=lambda: None)
    assert any("PR #5316" in c for c in reader.health()["known_changes"])
    assert "COPY config/attention_win_test.json /app/config/" in (Path(__file__).resolve().parents[1] / "Dockerfile").read_text()


def test_a_new_test_marks_the_one_it_replaced_and_leaves_an_ended_one_alone():
    async def go(b):
        for test_id, state in (("before", "running"), ("ended", "over")):
            await b.sql("INSERT INTO attention_test_progress VALUES (%s, %s, 10, 166, 'recording', %s, %s)", test_id, state, T.date(), T)
        await b.prove(reads=["A"])
        await b.reader.tick()
        got = {r["test_id"]: (r["state"], r["counted_at_least"]) for r in await b.sql("SELECT * FROM attention_test_progress")}
        assert got == {"before": ("replaced", 10), "ended": ("over", 10), "t": ("running", 0)}
    run(go)


def test_orion_sees_a_rounded_total_once_a_day_and_whether_the_guard_records():
    async def go(b):
        async def row():
            [r] = await b.sql("SELECT * FROM attention_test_progress")
            return r["state"], r["counted_at_least"], r["guard"]

        await b.prove(reads=["A"])
        await b.reader.tick()
        assert await row() == ("running", 0, "recording")
        await b.sql("INSERT INTO attention_win_offer (win_id, test_id, source, loop_id, first_row_at, won_at, what_happened, counted, arm)"
                    " SELECT 'w' || n, 't', 's', 'l', %s, %s, 'x', true, 'offered' FROM generate_series(1, 19) n", T + H, T + H)
        await b.thinks(T + 2 * H, None)
        b.now = T + 3 * H
        await b.new_reader().tick()  # a restart the same day: the new guard word shows, the new total does not
        assert await row() == ("running", 0, "not recording")
        b.now = T + 27 * H
        await b.reader.tick()
        assert (await row())[1] == 10  # 19, rounded down
    run(go)


def test_a_progress_row_that_can_not_be_written_costs_nothing_else():
    async def go(b):
        await b.sql("DROP TABLE attention_test_progress")
        await b.win(T)
        assert await b.reader.tick() == "proving"
        assert len(await b.rows()) == 1 and b.reader.health()["errors"] == {"progress:UndefinedTable": 1}
    run(go)
