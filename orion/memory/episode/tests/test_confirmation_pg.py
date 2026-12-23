"""The memory confirmation loop against a disposable Postgres (asyncpg, the real SQL).

Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Each test creates and
drops its own database and applies the real migrations: episode_memory, orion_ask (walkway camera),
attention_loop_outcome, and the confirmation indexes. Synthetic rows only.

Covers: card creation from a high-stakes memory, the 5-card cap and the queue behind it, the 7-day
expiry (silence is never a yes), each answer's effect on the memory, the catch-up read (an outcome
whose bus event was lost is still applied), idempotency and the bus/catch-up race.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.memory.episode import confirmation as c

ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
SQL_DIR = Path(__file__).resolve().parents[4] / "services" / "orion-sql-db"
MIGRATIONS = (
    "manual_migration_episode_memory_v1.sql",
    "manual_migration_walkway_camera_v1.sql",
    "manual_migration_vision_confirm_asks_v1.sql",  # orion_ask.image_refs (Hub selects it)
    "manual_migration_attention_loop_outcome.sql",
    "manual_migration_memory_confirmation_v1.sql",
)
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")

T0 = datetime(2026, 10, 6, 12, 0, tzinfo=timezone.utc)


def run(coro_fn):
    async def _go():
        import asyncpg

        name = f"memconf_{uuid.uuid4().hex[:10]}"
        admin = await asyncpg.connect(ADMIN_DSN)
        await admin.execute(f'CREATE DATABASE "{name}"')
        await admin.close()
        pool = await asyncpg.create_pool(dsn=ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}", min_size=1, max_size=4)
        try:
            for f in MIGRATIONS:
                await pool.execute((SQL_DIR / f).read_text())
            await coro_fn(pool)
        finally:
            await pool.close()
            admin = await asyncpg.connect(ADMIN_DSN)
            await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            await admin.close()

    asyncio.run(_go())


async def _memory(pool, *, stakes="high", reason="family_relationships", state=None, voice="juniper_said",
                  channel="chat", created=T0, statement=None, half_life=180.0) -> str:
    mid = str(uuid.uuid4())
    state = state or ("pending_confirmation" if stakes == "high" else "auto")
    await pool.execute(
        """INSERT INTO episode_memory (memory_id, episode_id, purpose, voice, channel, statement, stakes, stakes_reason,
               confirmation_state, strength, half_life_days, last_reinforced_at, created_at, updated_at)
           VALUES ($1, 'ep-1', 'about_juniper', $2, $3, $4, $5, $6, $7, 0.9, $8, $9, $9, $9)""",
        uuid.UUID(mid), voice, channel, statement or f"Juniper told me about thing {mid[:6]}.", stakes, reason,
        state, half_life, created)
    await pool.execute(
        "INSERT INTO episode_memory_evidence VALUES ($1, 'chat_prompt', 'corr-1', 'a quote here', 'sha', true)",
        uuid.UUID(mid))
    await pool.execute("INSERT INTO episode_memory_referent VALUES ($1, 'person:sister', 'about')", uuid.UUID(mid))
    return mid


async def _mem(pool, mid):
    return await pool.fetchrow("SELECT * FROM episode_memory WHERE memory_id = $1", uuid.UUID(mid))


async def _answer(pool, mid, resolution, note="", *, now=T0):
    """What the Hub's resolve route writes: the card update + the outcome row, one transaction."""
    loop = c.loop_id_for(mid)
    ask_id = c.ask_id_for(loop)
    oid = c.outcome_id_for(ask_id)
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("UPDATE orion_ask SET status=$2, answer=$3, answered_at=$4 WHERE ask_id=$1",
                               ask_id, c.RESOLUTION_ASK_STATUS[resolution], resolution, now)
            await conn.execute(
                """INSERT INTO attention_loop_outcome (outcome_id, loop_id, theme_key, verdict, actor, note,
                       features_at_close, created_at) VALUES ($1, $2, $2, $3, 'juniper', $4, $5::jsonb, $6)""",
                oid, loop, c.RESOLUTION_VERDICT[resolution], note,
                json.dumps(c.outcome_features(resolution=resolution, ask_id=ask_id, memory_id=mid)), now)
    return oid


async def _events(pool, mid):
    return [r["op"] for r in await pool.fetch(
        "SELECT op FROM episode_memory_event WHERE memory_id = $1 ORDER BY created_at, op", uuid.UUID(mid))]


def test_high_stakes_memory_gets_one_card_and_low_gets_none():
    async def body(pool):
        high = await _memory(pool, reason="health")
        low = await _memory(pool, stakes="low", reason="none")
        summary = await c.run_tick(pool, now=T0)
        assert summary == {"expired": 0, "applied": 0, "apply_failed": 0, "own_thought": 0, "reaped": 0,
                           "opened": 1}
        ask = await pool.fetchrow("SELECT * FROM orion_ask")
        assert ask["source_kind"] == "memory_confirmation"
        assert ask["source_ref"] == c.loop_id_for(high) and ask["ask_id"] == c.ask_id_for(c.loop_id_for(high))
        assert ask["status"] == "open" and ask["asked_of"] == "juniper"
        assert ask["expires_at"] == T0 + timedelta(days=7)
        assert c.WHY_BY_REASON["health"] in ask["question"] and "You told me something" in ask["question"]
        assert json.loads(ask["evidence_refs"]) == [f"memory:{high}", "chat_prompt:corr-1"]
        m = await _mem(pool, high)
        assert m["confirmation_state"] == "pending_confirmation" and m["confirmation_loop_id"] == c.loop_id_for(high)
        assert await _events(pool, high) == ["confirm_asked"]
        assert (await _mem(pool, low))["confirmation_loop_id"] is None
        # Idempotent: a second tick opens nothing new.
        assert (await c.run_tick(pool, now=T0))["opened"] == 0
        assert await pool.fetchval("SELECT count(*) FROM orion_ask") == 1
    run(body)


def test_the_stored_card_carries_the_local_day_of_the_configured_timezone():
    """Regression (2026-12-22): a chat at 19:47 in Denver was asked about as the next day."""
    evening = datetime(2026, 12, 17, 2, 47, tzinfo=timezone.utc)

    async def body(pool):
        denver = await _memory(pool, created=evening)
        await c.run_tick(pool, now=evening)
        paris = await _memory(pool, created=evening + timedelta(minutes=1))
        await c.run_tick(pool, now=evening + timedelta(minutes=2), tz_name="Europe/Paris")
        asked = {r["source_ref"]: r["question"] for r in await pool.fetch("SELECT source_ref, question FROM orion_ask")}
        assert "on Dec 16," in asked[c.loop_id_for(denver)]
        assert "on Dec 17," in asked[c.loop_id_for(paris)]
    run(body)


def test_cap_of_five_open_cards_and_the_queue_behind_it():
    async def body(pool):
        mids = [await _memory(pool, created=T0 + timedelta(minutes=i)) for i in range(8)]
        assert (await c.run_tick(pool, now=T0, daily_cap=99))["opened"] == 5
        asked = {r["source_ref"] for r in await pool.fetch("SELECT source_ref FROM orion_ask WHERE status='open'")}
        assert asked == {c.loop_id_for(m) for m in mids[:5]}  # oldest first
        assert (await c.run_tick(pool, now=T0, daily_cap=99))["opened"] == 0
        # An open vision ask does not take a memory slot; an open_question card does.
        await pool.execute("INSERT INTO orion_ask (ask_id, question, source_kind, source_ref) "
                           "VALUES ('v', 'q', 'vision_individual', 'ind')")
        await _answer(pool, mids[0], "confirmed")
        summary = await c.run_tick(pool, now=T0, daily_cap=99)
        assert summary == {"expired": 0, "applied": 1, "apply_failed": 0, "own_thought": 0, "reaped": 0,
                           "opened": 1}
        assert await pool.fetchval("SELECT count(*) FROM orion_ask WHERE status='open' "
                                   "AND source_kind='memory_confirmation'") == 5
        assert (await _mem(pool, mids[5]))["confirmation_loop_id"] == c.loop_id_for(mids[5])
        assert (await _mem(pool, mids[6]))["confirmation_loop_id"] is None
    run(body)


def test_concurrent_openers_never_exceed_the_cap():
    async def body(pool):
        for i in range(12):
            await _memory(pool, created=T0 + timedelta(minutes=i))

        async def opener():
            async with pool.acquire() as conn:
                return await c.open_cards(conn, now=T0, daily_cap=99)

        results = await asyncio.gather(opener(), opener(), opener())
        assert sum(len(r) for r in results) == 5
        assert await pool.fetchval("SELECT count(*) FROM orion_ask WHERE status='open'") == 5
    run(body)


def test_seven_day_expiry_marks_unconfirmed_never_confirmed_and_frees_the_slot():
    async def body(pool):
        mids = [await _memory(pool, created=T0 + timedelta(minutes=i)) for i in range(6)]
        await c.run_tick(pool, now=T0, daily_cap=99)
        assert (await c.run_tick(pool, now=T0 + timedelta(days=6, hours=23), daily_cap=99))["expired"] == 0
        summary = await c.run_tick(pool, now=T0 + timedelta(days=7), daily_cap=99)
        assert summary["expired"] == 5 and summary["opened"] == 1
        for m in mids[:5]:
            row = await _mem(pool, m)
            assert row["confirmation_state"] == "unconfirmed"
            assert row["voice"] == "juniper_said" and row["strength"] == pytest.approx(0.9)  # not a yes
            assert await _events(pool, m) == ["confirm_asked", "ask_expired"]
        assert await pool.fetchval("SELECT count(*) FROM orion_ask WHERE status='expired'") == 5
        assert await pool.fetchval("SELECT count(*) FROM attention_loop_outcome") == 0  # expiry is not an answer
        # Never re-asked: an expired memory keeps its loop id, so it does not re-enter the queue.
        assert (await c.run_tick(pool, now=T0 + timedelta(days=8), daily_cap=99))["opened"] == 0
    run(body)


def test_expiry_done_by_another_sweeper_still_moves_the_memory():
    """orion-sql-writer expires every open ask past expires_at; the memory must follow."""
    async def body(pool):
        mid = await _memory(pool)
        await c.run_tick(pool, now=T0)
        await pool.execute("UPDATE orion_ask SET status='expired'")
        assert (await c.run_tick(pool, now=T0 + timedelta(days=1)))["expired"] == 1
        assert (await _mem(pool, mid))["confirmation_state"] == "unconfirmed"
    run(body)


def test_confirm_relabels_voice_reinforces_and_records_the_outcome():
    async def body(pool):
        mid = await _memory(pool)
        await c.run_tick(pool, now=T0)
        oid = await _answer(pool, mid, "confirmed", "yes, that's right")
        assert (await c.run_tick(pool, now=T0 + timedelta(minutes=1)))["applied"] == 1
        m = await _mem(pool, mid)
        assert (m["confirmation_state"], m["voice"], m["status"]) == ("confirmed", "worked_out_together", "active")
        assert m["strength"] == pytest.approx(1.0) and m["half_life_days"] == pytest.approx(360.0)
        assert m["reinforcement_count"] == 1
        ev = await pool.fetchrow("SELECT * FROM episode_memory_event WHERE memory_id=$1 AND op='confirmed'",
                                 uuid.UUID(mid))
        assert ev["outcome_id"] == oid and ev["actor"] == "juniper"
        assert json.loads(ev["evidence"])["prior_voice"] == "juniper_said"
        quotes = {r["source_kind"]: r["quote"] for r in await pool.fetch(
            "SELECT source_kind, quote FROM episode_memory_evidence WHERE memory_id=$1", uuid.UUID(mid))}
        assert quotes["juniper_confirmation"] == "yes, that's right"
    run(body)


def test_revise_supersedes_the_original_and_confirms_her_wording():
    async def body(pool):
        mid = await _memory(pool, statement="Juniper told me her neighbor feels distant.")
        await c.run_tick(pool, now=T0)
        oid = await _answer(pool, mid, "revised", "  Juniper told me her coworker feels distant, not her neighbor. ")
        await c.run_tick(pool, now=T0 + timedelta(minutes=1))
        old = await _mem(pool, mid)
        assert (old["confirmation_state"], old["status"]) == ("corrected", "superseded")
        assert old["statement"] == "Juniper told me her neighbor feels distant."  # the original is kept
        new = await pool.fetchrow("SELECT * FROM episode_memory WHERE supersedes_memory_id=$1", uuid.UUID(mid))
        assert new["statement"] == "Juniper told me her coworker feels distant, not her neighbor."
        assert (new["confirmation_state"], new["voice"], new["status"]) == ("confirmed", "worked_out_together", "active")
        assert new["prompt_version"] == "juniper_revision" and new["stakes_reason"] == "family_relationships"
        # Review of #2517: the old quotes supported the OLD wording, so none are copied as verified
        # evidence for hers. Her note is the only evidence; the old memory is reachable only
        # through supersedes_memory_id. Referents are not copied either (she changed who it is about).
        ev = await pool.fetch("SELECT source_kind, source_id, quote, verified FROM episode_memory_evidence "
                              "WHERE memory_id=$1", new["memory_id"])
        assert [(r["source_kind"], r["quote"], r["verified"]) for r in ev] == [
            ("confirmation_revise", "Juniper told me her coworker feels distant, not her neighbor.", True)]
        assert await pool.fetchval("SELECT count(*) FROM episode_memory_referent WHERE memory_id=$1",
                                   new["memory_id"]) == 0
        assert await pool.fetchval("SELECT count(*) FROM episode_memory_evidence WHERE memory_id=$1",
                                   uuid.UUID(mid)) == 1  # the original keeps its own quote
        assert await _events(pool, mid) == ["confirm_asked", "revised"]
        ops = {r["op"]: r["outcome_id"] for r in await pool.fetch(
            "SELECT op, outcome_id FROM episode_memory_event WHERE memory_id=$1", new["memory_id"])}
        assert ops == {"created": oid}
        # The revised memory is confirmed, so it is never asked about again.
        assert (await c.run_tick(pool, now=T0 + timedelta(minutes=2)))["opened"] == 0
    run(body)


def test_reject_marks_rejected_and_an_exact_repeat_is_never_asked():
    """Do-not-remint (review of #2517): a later memory whose statement is word-for-word one Juniper
    rejected (whitespace and case folded) is never asked; anything else still is. Exact match only."""
    async def body(pool):
        drop = await _memory(pool, statement="Juniper told me her neighbor feels distant lately.")
        await c.run_tick(pool, now=T0)
        await _answer(pool, drop, "rejected")
        await c.run_tick(pool, now=T0 + timedelta(minutes=1))
        m = await _mem(pool, drop)
        assert (m["confirmation_state"], m["status"]) == ("rejected", "rejected")
        assert await _events(pool, drop) == ["confirm_asked", "rejected"]

        repeat = await _memory(pool, statement="  juniper told me her NEIGHBOR   feels distant lately. ",
                               created=T0 + timedelta(hours=1))
        other = await _memory(pool, statement="Juniper told me her neighbor feels close again.",
                              created=T0 + timedelta(hours=2))
        for k in range(2):
            await c.run_tick(pool, now=T0 + timedelta(hours=3, minutes=k))
        assert (await _mem(pool, repeat))["confirmation_loop_id"] is None
        assert await _events(pool, repeat) == ["confirm_skipped"]  # logged once, not every tick
        assert (await _mem(pool, other))["confirmation_loop_id"] == c.loop_id_for(other)
    run(body)


def test_catch_up_applies_an_outcome_whose_bus_event_was_lost():
    """Kill the bus: nothing calls the bus handler. The table read alone reaches the same state."""
    async def body(pool):
        mid = await _memory(pool)
        await c.run_tick(pool, now=T0)
        await _answer(pool, mid, "confirmed")
        async with pool.acquire() as conn:
            pending = await c.pending_outcomes(conn)
        assert [p.loop_id for p in pending] == [c.loop_id_for(mid)]
        await c.run_tick(pool, now=T0 + timedelta(minutes=1))
        assert (await _mem(pool, mid))["confirmation_state"] == "confirmed"
        async with pool.acquire() as conn:
            assert await c.pending_outcomes(conn) == []
    run(body)


def test_bus_and_catch_up_racing_on_one_outcome_apply_it_once():
    async def body(pool):
        mid = await _memory(pool)
        await c.run_tick(pool, now=T0)
        await _answer(pool, mid, "confirmed")
        async with pool.acquire() as conn:
            outcome = (await c.pending_outcomes(conn))[0]

        async def apply():
            async with pool.acquire() as conn:
                return await c.apply_outcome(conn, outcome, now=T0)

        results = sorted(await asyncio.gather(apply(), apply(), apply()))
        assert results == ["already_applied", "already_applied", "confirmed"]
        m = await _mem(pool, mid)
        assert m["reinforcement_count"] == 1
        assert await _events(pool, mid) == ["confirm_asked", "confirmed"]
    run(body)


def test_first_answer_wins_and_bad_outcomes_are_logged_once():
    async def body(pool):
        mid = await _memory(pool)
        await c.run_tick(pool, now=T0)
        await _answer(pool, mid, "confirmed")
        await c.run_tick(pool, now=T0)
        late = c.OutcomeToApply(outcome_id="late", loop_id=c.loop_id_for(mid), verdict="dismissed", note="",
                                features={"resolution": "rejected"})
        orphan = c.OutcomeToApply(outcome_id="orphan", loop_id=c.loop_id_for(str(uuid.uuid4())), verdict="resolved",
                                  note="", features={"resolution": "confirmed"})
        async with pool.acquire() as conn:
            assert await c.apply_outcome(conn, late) == "already_resolved"
            assert await c.apply_outcome(conn, orphan) == "orphaned"
            assert await c.apply_outcome(conn, orphan) == "already_applied"
            other = c.OutcomeToApply(outcome_id="x", loop_id="open-loop-1", verdict="resolved", note="", features={})
            assert await c.apply_outcome(conn, other) == "not_memory"
        assert (await _mem(pool, mid))["confirmation_state"] == "confirmed"
    run(body)


def test_revise_without_a_note_is_invalid_and_leaves_the_memory_pending():
    async def body(pool):
        mid = await _memory(pool)
        await c.run_tick(pool, now=T0)
        await _answer(pool, mid, "revised", "")
        await c.run_tick(pool, now=T0)
        assert (await _mem(pool, mid))["confirmation_state"] == "pending_confirmation"
        # Refused, then (review of #2517) reaped and asked again with a fresh card.
        assert sorted(await _events(pool, mid)) == ["ask_reaped", "confirm_asked", "confirm_asked", "outcome_invalid"]
    run(body)


def test_reverie_memory_card_is_never_framed_as_something_juniper_said():
    async def body(pool):
        # Orion's own reverie thought is never asked at all (issue #3840).
        mine = await _memory(pool, voice="orion_thought", channel="reverie", reason="orion_relationship")
        # A reverie row mislabelled in Juniper's voice (the validator refuses these) still gets a card,
        # and the card is framed by its channel, never as something she said.
        await _memory(pool, voice="juniper_said", channel="reverie", reason="orion_relationship",
                      created=T0 + timedelta(minutes=1))
        await c.run_tick(pool, now=T0)
        assert (await _mem(pool, mine))["confirmation_state"] == "own_thought"
        assert await pool.fetchval("SELECT count(*) FROM orion_ask") == 1
        q = await pool.fetchval("SELECT question FROM orion_ask")
        frame = q.split("“")[0]
        assert "You told me something" not in frame and "not from anything you told me" in frame
        assert c.WHY_BY_REASON["orion_relationship"] in q
    run(body)


def test_migration_applies_rolls_back_and_reapplies():
    names = {"idx_episode_memory_event_outcome", "idx_attention_loop_outcome_memory_confirm",
             "idx_episode_memory_pending_confirmation", "idx_episode_memory_confirmation_loop"}

    async def body(pool):
        async def present():
            rows = await pool.fetch("SELECT indexname FROM pg_indexes WHERE indexname = ANY($1::text[])", list(names))
            return {r["indexname"] for r in rows}

        assert await present() == names
        await pool.execute((SQL_DIR / "manual_migration_memory_confirmation_v1_rollback.sql").read_text())
        assert await present() == set()
        for _ in range(2):  # idempotent re-apply
            await pool.execute((SQL_DIR / "manual_migration_memory_confirmation_v1.sql").read_text())
        assert await present() == names
        # The catch-up read uses the partial index's predicate as written.
        plan = "\n".join(r[0] for r in await pool.fetch("EXPLAIN " + c.PENDING_OUTCOMES_SQL.replace("$1", "50")))
        assert "attention_loop_outcome" in plan
    run(body)


def test_daily_cap_counts_new_cards_per_local_day():
    """Answering promptly frees open slots; the daily cap (3, Juniper's local day) still holds."""
    async def body(pool):
        mids = [await _memory(pool, created=T0 + timedelta(minutes=i)) for i in range(8)]
        day1 = datetime(2026, 10, 6, 15, 0, tzinfo=timezone.utc)  # 09:00 MDT
        assert (await c.run_tick(pool, now=day1))["opened"] == 3
        for m in mids[:3]:
            await _answer(pool, m, "confirmed", now=day1)
        s = await c.run_tick(pool, now=day1 + timedelta(hours=1))
        assert (s["applied"], s["opened"]) == (3, 0)  # slots free, but today's 3 are used
        # 23:30 MDT is still the same local day (05:30 UTC the next day).
        assert (await c.run_tick(pool, now=datetime(2026, 10, 7, 5, 30, tzinfo=timezone.utc)))["opened"] == 0
        # 00:30 MDT: a new local day.
        assert (await c.run_tick(pool, now=datetime(2026, 10, 7, 6, 30, tzinfo=timezone.utc)))["opened"] == 3
        async with pool.acquire() as conn:
            assert await c.open_cards(conn, now=day1 + timedelta(days=2), daily_cap=0) == []
    run(body)


def test_one_poison_outcome_never_stops_the_tick(monkeypatch):
    async def body(pool):
        a = await _memory(pool)
        b = await _memory(pool, created=T0 + timedelta(minutes=1))
        later = await _memory(pool, created=T0 + timedelta(minutes=2))
        await c.run_tick(pool, now=T0, cap=2)
        poison = await _answer(pool, a, "confirmed")
        await _answer(pool, b, "confirmed")
        real = c.apply_outcome

        async def flaky(conn, outcome, now=None):
            if outcome.outcome_id == poison:
                raise RuntimeError("poison")
            return await real(conn, outcome, now=now)

        monkeypatch.setattr(c, "apply_outcome", flaky)
        s = await c.run_tick(pool, now=T0 + timedelta(minutes=5), cap=2)
        assert (s["apply_failed"], s["applied"], s["opened"]) == (1, 1, 1)
        assert (await _mem(pool, b))["confirmation_state"] == "confirmed"
        assert (await _mem(pool, later))["confirmation_loop_id"] == c.loop_id_for(later)
        assert (await _mem(pool, a))["confirmation_state"] == "pending_confirmation"  # retried next tick
        monkeypatch.setattr(c, "apply_outcome", real)
        assert (await c.run_tick(pool, now=T0 + timedelta(minutes=6), cap=2))["applied"] == 1
        assert (await _mem(pool, a))["confirmation_state"] == "confirmed"
    run(body)


def test_reaper_frees_a_memory_whose_card_closed_without_an_answer_and_it_is_asked_again():
    async def body(pool):
        stuck = await _memory(pool)
        answered = await _memory(pool, created=T0 + timedelta(minutes=1))
        await c.run_tick(pool, now=T0)
        loop = c.loop_id_for(stuck)
        # Closed outside the resolve bridge (an old Hub, a hand edit): no outcome row.
        await pool.execute("UPDATE orion_ask SET status='dismissed' WHERE source_ref=$1", loop)
        await _answer(pool, answered, "confirmed")  # closed WITH an outcome: not stuck
        s = await c.run_tick(pool, now=T0 + timedelta(hours=1))
        assert s["reaped"] == 1 and s["opened"] == 1
        assert sorted(await _events(pool, stuck)) == ["ask_reaped", "confirm_asked", "confirm_asked"]
        cards = await pool.fetch("SELECT ask_id, status FROM orion_ask WHERE source_ref=$1 ORDER BY created_at", loop)
        assert [r["status"] for r in cards] == ["dismissed", "open"]
        assert cards[1]["ask_id"] == c.ask_id_for(f"{loop}#1") != cards[0]["ask_id"]  # a fresh card
        assert (await _mem(pool, stuck))["confirmation_loop_id"] == loop
        # The re-asked card resolves normally.
        oid = c.outcome_id_for(cards[1]["ask_id"])
        await pool.execute("UPDATE orion_ask SET status='answered' WHERE ask_id=$1", cards[1]["ask_id"])
        await pool.execute(
            "INSERT INTO attention_loop_outcome (outcome_id, loop_id, theme_key, verdict, actor, note, features_at_close,"
            " created_at) VALUES ($1, $2, $2, 'resolved', 'juniper', '', $3::jsonb, $4)",
            oid, loop, json.dumps(c.outcome_features(resolution="confirmed", ask_id=cards[1]["ask_id"], memory_id=stuck)),
            T0 + timedelta(hours=2))
        s = await c.run_tick(pool, now=T0 + timedelta(hours=2))
        assert (s["applied"], s["reaped"]) == (1, 0)
        assert (await _mem(pool, stuck))["confirmation_state"] == "confirmed"
        # Open and expired cards are never reaped.
        assert (await _mem(pool, answered))["confirmation_state"] == "confirmed"
    run(body)


def test_an_invalid_revise_that_slipped_past_the_hub_is_refused_and_reasked():
    async def body(pool):
        mid = await _memory(pool, statement="Juniper told me her neighbor feels distant lately.")
        await c.run_tick(pool, now=T0)
        await _answer(pool, mid, "revised", "no, wrong")  # a meta-note, not wording
        s = await c.run_tick(pool, now=T0 + timedelta(minutes=1))
        m = await _mem(pool, mid)
        assert m["confirmation_state"] == "pending_confirmation" and m["statement"].endswith("distant lately.")
        ev = await pool.fetchrow("SELECT reason FROM episode_memory_event WHERE op='outcome_invalid'")
        assert ev["reason"] == "revised_too_short"
        assert s["reaped"] == 1 and s["opened"] == 1  # asked again, fresh card
        assert await pool.fetchval("SELECT count(*) FROM orion_ask WHERE status='open' AND source_ref=$1",
                                   c.loop_id_for(mid)) == 1
    run(body)


def test_own_thought_is_never_asked_and_old_asking_rows_are_settled():
    """Issue #3840. A new own_thought row gets no card. An orion_thought row an older writer left in
    an asking state is moved to own_thought and its open card withdrawn with the reason; a row whose
    answer is waiting is left for the applier; juniper_said is untouched. Idempotent."""
    async def body(pool):
        new_own = await _memory(pool, voice="orion_thought", channel="reverie", state="own_thought")
        stuck = await _memory(pool, voice="orion_thought", state="pending_confirmation",
                              created=T0 + timedelta(minutes=1))
        backfilled = await _memory(pool, voice="orion_thought", state="not_asked", created=T0 + timedelta(minutes=2))
        expired = await _memory(pool, voice="orion_thought", state="unconfirmed", created=T0 + timedelta(minutes=3))
        hers = await _memory(pool, voice="juniper_said", created=T0 + timedelta(minutes=4))
        # An older opener already gave the stuck row a card (no voice guard then).
        loop = c.loop_id_for(stuck)
        await pool.execute(
            "INSERT INTO orion_ask (ask_id, question, status, created_at, expires_at, source_kind, source_ref) "
            "VALUES ($1, 'q', 'open', $2, $3, $4, $5)",
            c.ask_id_for(loop), T0, T0 + c.ASK_TTL, c.SOURCE_KIND, loop)
        await pool.execute("UPDATE episode_memory SET confirmation_loop_id = $2 WHERE memory_id = $1",
                           uuid.UUID(stuck), loop)

        summary = await c.run_tick(pool, now=T0, daily_cap=99)
        assert summary["own_thought"] == 3 and summary["opened"] == 1
        for mid in (new_own, stuck, backfilled, expired):
            assert (await _mem(pool, mid))["confirmation_state"] == "own_thought"
        assert await pool.fetchval("SELECT status FROM orion_ask WHERE ask_id = $1", c.ask_id_for(loop)) == "withdrawn"
        ev = await pool.fetchrow("SELECT reason, evidence FROM episode_memory_event WHERE memory_id = $1 "
                                 "AND op = 'own_thought'", uuid.UUID(stuck))
        assert ev["reason"] == "orion_thought_never_asked"
        assert json.loads(ev["evidence"])["prior_state"] == "pending_confirmation"
        assert json.loads(ev["evidence"])["withdrawn_ask_ids"] == [c.ask_id_for(loop)]
        # Only Juniper's memory was asked.
        asked = {r["source_ref"] for r in await pool.fetch("SELECT source_ref FROM orion_ask WHERE status = 'open'")}
        assert asked == {c.loop_id_for(hers)}
        assert (await _mem(pool, hers))["confirmation_state"] == "pending_confirmation"
        # Idempotent: nothing moves twice, no second event.
        assert (await c.run_tick(pool, now=T0, daily_cap=99))["own_thought"] == 0
        assert await pool.fetchval("SELECT count(*) FROM episode_memory_event WHERE op = 'own_thought'") == 3
    run(body)


def test_settle_leaves_a_row_whose_answer_is_still_waiting():
    """Her answer wins: an outcome not yet applied keeps the row out of the settle until it is."""
    async def body(pool):
        mid = await _memory(pool, voice="orion_thought")
        await pool.execute("UPDATE episode_memory SET voice = 'juniper_said' WHERE memory_id = $1", uuid.UUID(mid))
        async with pool.acquire() as conn:
            await c.open_cards(conn, now=T0)  # opened while it was juniper_said
        await pool.execute("UPDATE episode_memory SET voice = 'orion_thought' WHERE memory_id = $1", uuid.UUID(mid))
        await _answer(pool, mid, "confirmed")
        async with pool.acquire() as conn:
            assert await c.settle_own_thoughts(conn) == []
        assert (await _mem(pool, mid))["confirmation_state"] == "pending_confirmation"
        await c.run_tick(pool, now=T0)  # applies her answer first
        assert (await _mem(pool, mid))["confirmation_state"] == "confirmed"
    run(body)


def test_her_answer_still_applies_when_settle_moved_the_row_mid_resolve():
    """Review race: the Hub's resolve commits while the settle runs, so the settle cannot see her
    outcome and moves the row to own_thought anyway. Her answer must still apply."""
    async def body(pool):
        mid = await _memory(pool, voice="juniper_said")
        async with pool.acquire() as conn:
            await c.open_cards(conn, now=T0)
        await _answer(pool, mid, "confirmed")
        # The end state of the race: row moved, outcome committed, not yet applied.
        await pool.execute("UPDATE episode_memory SET voice = 'orion_thought', confirmation_state = 'own_thought' "
                           "WHERE memory_id = $1", uuid.UUID(mid))
        await c.run_tick(pool, now=T0)
        m = await _mem(pool, mid)
        assert (m["confirmation_state"], m["voice"]) == ("confirmed", "worked_out_together")
    run(body)
