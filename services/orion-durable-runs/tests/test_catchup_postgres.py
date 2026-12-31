"""Prime's catch-up on real Postgres: the route, the stored read, the close by id (design 2026-12-11, patch 1).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import pytestmark, with_db  # noqa: F401 -- pytestmark skips without a DSN

NOW = datetime.now(timezone.utc)
FLOOR = NOW - timedelta(days=2)


async def put(pool, eid, at, *, kind="memory_episode", stored=None, label="", **payload):
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref,"
            " related_refs, label, payload_json, ingested_at) VALUES (%s, '2026-12-11', %s, %s, 't', %s, '{}', %s, %s::jsonb, %s)"
            " ON CONFLICT (event_id) DO UPDATE SET payload_json = EXCLUDED.payload_json, ingested_at = EXCLUDED.ingested_at",
            (eid, at, kind, eid, label or eid, json.dumps(payload), stored or at))


async def enable(pool):
    async with pool.connection() as conn:
        await conn.execute("INSERT INTO experience_shown (shown_id, reader_organ, since, shown_at, advances_cursor, closed_at)"
                           " VALUES ('prime_catchup_floor', 'prime_catchup', %s, %s, false, %s)", (FLOOR,) * 3)


def use_pool(pool):
    import app.main as main

    main._checkpointer_cm = pool
    return main


def run(fn):
    import app.main as main

    before = main._checkpointer_cm
    try:
        with_db(fn)
    finally:
        main._checkpointer_cm = before


def test_closing_twelve_does_not_skip_the_next_twelve():
    async def go(pool):
        main = use_pool(pool)
        await enable(pool)
        ids = [f"memory_episode:{i:02d}" for i in range(24)]
        # Stored in the reverse of the order they were lived: lived order decides.
        for i, e in enumerate(ids):
            await put(pool, e, NOW - timedelta(hours=24 - i), stored=NOW - timedelta(hours=1, minutes=i))
        first = await main.temporal_self_catch_up(run_ref="prime_thought:a")
        assert [e["episode_id"] for e in first["episodes"]] == ids[:12] and first["remaining"] == 12
        # Looking, or reading without closing, marks nothing read.
        again = await main.temporal_self_catch_up()
        assert [e["episode_id"] for e in again["episodes"]] == ids[:12] and again["shown_id"] is None
        await main.temporal_self_now_use({"shown_id": first["shown_id"], "citing_ref": "prime_thought:a", "cites": []})
        second = await main.temporal_self_catch_up(run_ref="prime_thought:b")
        assert [e["episode_id"] for e in second["episodes"]] == ids[12:] and second["remaining"] == 0
        assert second["since"] == first["since"]  # the floor never moves forward
        await main.temporal_self_now_use({"shown_id": second["shown_id"], "citing_ref": "prime_thought:b", "cites": []})
        assert (await main.temporal_self_catch_up(run_ref="prime_thought:c"))["episodes"] == []
        # Prime's glance cursor did not move.
        from app.temporal_self_store import ExperienceStore
        assert await ExperienceStore(pool).last_shown("prime") is None
        assert await ExperienceStore(pool).last_shown("prime_catchup") is None
    run(go)


def test_the_first_read_sets_the_floor_and_offers_nothing_from_before_it():
    async def go(pool):
        main = use_pool(pool)
        await put(pool, "memory_episode:old", NOW - timedelta(hours=3))
        assert (await main.temporal_self_catch_up())["episodes"] == []
        async with pool.connection() as conn:
            rows = await (await conn.execute("SELECT * FROM experience_shown")).fetchall()
        assert len(rows) == 1 and rows[0]["closed_at"] == rows[0]["shown_at"] and rows[0]["event_ids"] == []
        await main.temporal_self_catch_up()
        async with pool.connection() as conn:
            assert (await (await conn.execute("SELECT count(*) AS n FROM experience_shown")).fetchone())["n"] == 1
    run(go)


def test_a_revised_drive_and_a_late_beat_are_offered_after_the_close():
    async def go(pool):
        main = use_pool(pool)
        await enable(pool)
        h = timedelta(hours=1)
        await put(pool, "embodied_action:d", NOW - 5 * h, kind="embodied_action")
        await put(pool, "memory_episode:m", NOW - 4 * h)
        page = await main.temporal_self_catch_up(run_ref="r")
        cut = datetime.fromisoformat(page["as_of"])
        use = await main.temporal_self_now_use({"shown_id": page["shown_id"], "citing_ref": "prime_thought:r",
                                                "cites": ["memory_episode:m", "memory_episode:never"]})
        assert [u["citing_organ"] for u in use["uses"]] == ["prime"] and use["rejected_not_shown"] == ["memory_episode:never"]
        # Make the closed read older, then rewrite the drive and store a beat lived before both.
        async with pool.connection() as conn:
            await conn.execute("UPDATE experience_shown SET shown_at = %s WHERE shown_id = %s", (cut - 2 * h, page["shown_id"]))
        await put(pool, "embodied_action:d", NOW - 5 * h, kind="embodied_action", stored=NOW - h,
                  supersedes=[{"label": "before"}])
        await put(pool, "memory_episode:late", NOW - 6 * h, stored=NOW - h)
        got = (await main.temporal_self_catch_up())["episodes"]
        assert [(e["episode_id"], e["late"], e["revised"]) for e in got] == [
            ("memory_episode:late", True, False), ("embodied_action:d", False, True)]
    run(go)


def test_gaps_count_the_senses_and_say_what_was_already_read():
    async def go(pool):
        main = use_pool(pool)
        await enable(pool)
        t = NOW - timedelta(hours=3)

        def m(n):
            return t + timedelta(minutes=n)

        await put(pool, "memory_episode:b", m(20))
        page = await main.temporal_self_catch_up(run_ref="r")
        await main.temporal_self_now_use({"shown_id": page["shown_id"], "citing_ref": "x", "cites": []})
        await put(pool, "memory_episode:a", m(10), stored=NOW - timedelta(minutes=10))
        await put(pool, "reading_turn:c", m(40), kind="reading_turn")
        for i in range(3):
            await put(pool, f"vision_percept:{i}", m(21 + i), kind="vision_percept")
        await put(pool, "curiosity_run:none", m(25), kind="curiosity_run", n_moved=0, n_formed=0)
        await put(pool, "prime_thought:p", m(26), kind="prime_thought")  # neither a beat nor a count
        await put(pool, "vision_percept:after", m(50), kind="vision_percept")
        got = await main.temporal_self_catch_up()
        assert [e["episode_id"] for e in got["episodes"]] == ["memory_episode:a", "reading_turn:c"]
        mid, tail = got["gaps"]
        assert mid["sensing"] == {"vision_percept": 3, "curiosity_run": 1} and mid["already_read"] == 1
        assert tail["sensing"] == {"vision_percept": 1} and tail["seconds"] == 600
    run(go)


def test_a_kind_the_reader_does_not_know_is_held_back_and_not_lost():
    """An older orion-mind validates the whole page: one unknown kind would cost Prime all of it."""
    async def go(pool):
        main = use_pool(pool)
        await enable(pool)
        await put(pool, "memory_episode:a", NOW - timedelta(hours=3))
        await put(pool, "who_told:t", NOW - timedelta(hours=2), kind="who_told")
        old = await main.temporal_self_catch_up(run_ref="r1")
        assert [e["episode_id"] for e in old["episodes"]] == ["memory_episode:a"]
        assert (old["remaining"], old["latest"]["episode_id"]) == (0, "memory_episode:a")
        assert "who_told" not in json.dumps(old)
        await main.temporal_self_now_use({"shown_id": old["shown_id"], "citing_ref": "r1", "cites": []})
        assert (await main.temporal_self_catch_up())["episodes"] == []
        new = await main.temporal_self_catch_up(run_ref="r2", knows="who_told")
        assert [e["episode_id"] for e in new["episodes"]] == ["who_told:t"]
    run(go)
