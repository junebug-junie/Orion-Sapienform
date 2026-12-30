"""Missed turns end up in episodes, against a real (disposable) Postgres (issue #5194).

Same ORION_MEMORY_EPISODE_TEST_DATABASE_URL contract as test_episode_boundary_fix2_pg.py.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import uuid
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")


def _load(rel_path: str, name: str):
    for key in list(sys.modules):
        if key == "app" or key.startswith("app."):
            del sys.modules[key]
    sys.path.insert(0, str(SERVICE_ROOT))
    spec = importlib.util.spec_from_file_location(name, SERVICE_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


missed = _load("app/missed_turns.py", "mc_missed_turns_pg")
from app.episode_shadow import EpisodeShadowStore  # noqa: E402

from orion.schemas.memory_consolidation import MemoryTurnPersistedV1  # noqa: E402

CHAT_LOG = """
CREATE TABLE chat_history_log (correlation_id varchar, prompt text, response text, spark_meta jsonb,
  client_meta jsonb, turn_origin text, session_id varchar, created_at timestamp without time zone, speaker text)
"""


def _midday_tz() -> str:
    """The zone where it is now between 12:00 and 13:00. The turns below are placed hours before the
    real clock (the SQL reads the database's now()), and a turn on a new local day opens a new episode.
    In a fixed zone, a run within two hours after its midnight splits turns that belong together (issue #5423)."""
    offset = 12 - datetime.now(timezone.utc).hour
    return f"Etc/GMT{-offset:+d}"   # POSIX sign: Etc/GMT-3 is UTC+3


class _Bus:
    def __init__(self) -> None:
        self.closed: list[dict] = []

    async def publish(self, channel, env):
        assert channel == "orion:memory:episode:closed"
        self.closed.append(env.payload)


@pytest.fixture
def world(monkeypatch):
    """run(test) with a fresh database: pool, store, bus, and helpers."""
    import asyncpg

    monkeypatch.setattr(missed.settings, "MEMORY_EPISODE_REPORT_TZ", _midday_tz())

    class World:
        def __init__(self, pool):
            self.pool, self.bus = pool, _Bus()
            self.store = EpisodeShadowStore(pool, missed.settings)
            self.now = datetime.now(timezone.utc)
            missed._seen_missing.clear()

        async def save(self, corr, hours_ago, *, orion=False, spark_meta=None, speaker=None, origin=None):
            """A row in the chat log, as orion-sql-writer leaves it (naive UTC)."""
            at = self.now - timedelta(hours=hours_ago)
            await self.pool.execute(
                "INSERT INTO chat_history_log VALUES ($1, $2, 'reply', $3::jsonb, $4::jsonb, $7, 's', $5, $6)",
                corr, None if orion else "hello", json.dumps(spark_meta or {}),
                json.dumps({"unsolicited": True}) if orion else None, at.replace(tzinfo=None), speaker, origin)
            return at

        async def live(self, corr, hours_ago, *, orion=False, phase=None):
            """Saved, and also seen live."""
            at = await self.save(corr, hours_ago, orion=orion)
            meta = {"conversation_phase": {"phase_change": phase}} if phase else {}
            turn = MemoryTurnPersistedV1(correlation_id=corr, prompt="" if orion else "hello", response="reply",
                                         created_at=at, spark_meta=meta, initiated_by="orion" if orion else "juniper")
            await self.store.observe_turn(turn, {}, legacy_close_reason=None)

        async def run(self):
            """Two passes: a turn is placed only once it was already missing on the pass before."""
            return await self.one_pass() + await self.one_pass()

        async def one_pass(self):
            return await missed.place_missed_turns(pool=self.pool, bus=self.bus, episode_store=self.store)

        async def episodes(self):
            rows = await self.pool.fetch("SELECT * FROM memory_episode_shadow ORDER BY started_at, created_at")
            return [(r["status"], [t["correlation_id"] for t in json.loads(r["turns"])]) for r in rows]

    def run(test):
        async def main():
            name = f"memmiss_{uuid.uuid4().hex[:10]}"
            admin = await asyncpg.connect(ADMIN_DSN)
            await admin.execute(f'CREATE DATABASE "{name}"')
            pool = await asyncpg.create_pool(dsn=ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}", min_size=1, max_size=4)
            try:
                for f in ("manual_migration_memory_consolidation_v1.sql", "manual_migration_memory_episode_v1.sql"):
                    await pool.execute((REPO_ROOT / "services/orion-sql-db" / f).read_text())
                await pool.execute(CHAT_LOG)
                await test(World(pool))
            finally:
                await pool.close()
                await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
                await admin.close()

        asyncio.run(main())

    return run


def test_turn_sent_while_the_service_was_down_joins_the_open_episode(world):
    """The issue's own check: published while stopped, in an episode after start. Already scored
    'ok' by the old retry, which is what used to hide it."""
    async def t(w):
        await w.live("a", 2.0)
        await w.save("b", 1.5, spark_meta={"turn_change_appraisal": {"turn_change_status": "ok"}})
        assert await w.run() == 1
        assert await w.episodes() == [("open", ["a", "b"])]
        assert await w.run() == 0   # placed once, not again every two minutes
    world(t)


def test_turn_inside_the_open_episode_is_put_in_time_order(world):
    async def t(w):
        await w.live("a", 2.0)
        await w.live("c", 1.0)
        await w.save("b", 1.5)
        await w.run()
        assert await w.episodes() == [("open", ["a", "b", "c"])]
        assert w.bus.closed == []
    world(t)


def test_missed_turn_after_a_long_silence_closes_the_stale_episode(world):
    async def t(w):
        await w.live("a", 30.0)
        await w.save("b", 2.0)
        await w.run()
        assert await w.episodes() == [("closed", ["a"]), ("open", ["b"])]
        assert [e["turn_ids"] for e in w.bus.closed] == [["a"]]
        # Closed when found, so the daily report and the distill reconciler still see it.
        assert (datetime.now(timezone.utc) - datetime.fromisoformat(w.bus.closed[0]["closed_at"])).total_seconds() < 60
    world(t)


def test_a_missed_first_message_of_the_day_splits_the_episode_it_falls_inside(world):
    """Yesterday's episode has no timer. Today's opener is lost, the next turn joins yesterday."""
    async def t(w):
        await w.live("yesterday", 20.0)
        await w.save("opener", 1.0)
        await w.live("followup", 0.95, phase="same_breath")
        assert await w.episodes() == [("open", ["yesterday", "followup"])]
        await w.run()
        assert await w.episodes() == [("closed", ["yesterday"]), ("open", ["opener", "followup"])]
        assert [e["turn_ids"] for e in w.bus.closed] == [["yesterday"]]
    world(t)


def test_a_real_denver_midnight_splits_turns_that_sit_minutes_apart(world, monkeypatch):
    """The other tests run in a zone where it is noon (``_midday_tz``). This one keeps the live zone: 40 minutes
    apart is one episode, unless Juniper's midnight falls between the two turns."""
    zone = ZoneInfo("America/Denver")
    # The last local midnight at least two hours ago, so every turn is old enough to place.
    two_hours_ago = datetime.now(timezone.utc) - timedelta(hours=2)
    midnight = datetime.combine(two_hours_ago.astimezone(zone).date(), time(), zone).astimezone(timezone.utc)
    noon_then = f"Etc/GMT{midnight.hour - 12:+d}"   # where that same moment is 12:00 (POSIX sign, as above)

    async def t(w):
        ago = (w.now - midnight).total_seconds() / 3600
        await w.live("before", ago + 1 / 3)
        await w.save("after", ago - 1 / 3)
        await w.save("later", ago - 1)
        await w.run()
        return await w.episodes()

    def episodes_in(tz):
        monkeypatch.setattr(missed.settings, "MEMORY_EPISODE_REPORT_TZ", tz)
        seen = []

        async def keep(w):
            seen.extend(await t(w))
        world(keep)
        return seen

    assert episodes_in("America/Denver") == [("closed", ["before"]), ("open", ["after", "later"])]
    assert episodes_in(noon_then) == [("open", ["before", "after", "later"])]


def test_orions_missed_message_joins_the_reply_that_was_seen_live(world):
    async def t(w):
        await w.live("old", 20.0)
        await w.save("orion", 1.2, orion=True)
        await w.live("reply", 1.0, phase="long_gap")
        await w.run()
        assert await w.episodes() == [("closed", ["old"]), ("open", ["orion", "reply"])]
        assert [e["turn_ids"] for e in w.bus.closed] == [["old"]]   # no Orion-only episode
    world(t)


def test_a_turn_still_on_its_way_is_not_placed_on_the_first_sighting(world):
    async def t(w):
        await w.live("a", 1.0)
        await w.save("slow", 0.5)
        assert await w.one_pass() == 0
        assert await w.episodes() == [("open", ["a"])]
        assert await w.one_pass() == 1
        assert await w.episodes() == [("open", ["a", "slow"])]
    world(t)


def test_a_turn_over_an_hour_old_is_placed_at_boot_so_a_crash_loop_still_heals(world):
    async def t(w):
        await w.save("a", 1.1)
        assert await w.one_pass() == 1
        assert await w.episodes() == [("open", ["a"])]
    world(t)


def test_one_bad_row_does_not_hold_up_the_others(world, monkeypatch):
    async def t(w):
        await w.live("a", 2.0)
        await w.save("bad", 1.8)
        await w.save("good", 1.5)
        real = w.store._observe

        async def observe(conn, shadow, *a, **k):
            if shadow.correlation_id == "bad":
                raise RuntimeError("boom")
            return await real(conn, shadow, *a, **k)

        monkeypatch.setattr(w.store, "_observe", observe)
        await w.one_pass()
        assert await w.episodes() == [("open", ["a", "good"])]
    world(t)


def test_orions_message_and_the_reply_to_it_get_their_own_episode_once_theirs_has_closed(world):
    """12-14 03:45Z and 03:57Z: both missed, and the episode around them closed and distilled."""
    async def t(w):
        await w.live("a", 22.0)
        await w.save("orion", 21.0, orion=True)
        await w.save("reply", 20.8)
        await w.live("b", 20.6)
        await w.live("c", 1.0)      # the next evening: closes [a, b]
        assert await w.run() == 2
        assert sorted(await w.episodes()) == [("closed", ["a", "b"]), ("closed", ["orion", "reply"]), ("open", ["c"])]
        late = next(e for e in w.bus.closed if e["turn_ids"] == ["orion", "reply"])
        assert (late["episode_status"], late["juniper_turn_count"], late["close_reason"]) == (
            "closed", 1, "late:missed_turn")
        assert await w.run() == 0
    world(t)


def test_late_turns_far_apart_are_separate_episodes_and_orion_alone_is_not_distilled(world):
    async def t(w):
        await w.save("x", 40.0)
        await w.save("orion", 30.0, orion=True)
        await w.live("c", 1.0)
        await w.run()
        assert sorted(await w.episodes()) == [("closed", ["orion"]), ("closed", ["x"]), ("open", ["c"])]
        assert {e["turn_ids"][0]: e["episode_status"] for e in w.bus.closed} == {"x": "closed", "orion": "skipped"}
    world(t)


def test_a_fresh_turn_is_left_to_the_live_path_and_an_old_one_is_left_alone(world):
    async def t(w):
        await w.save("just_now", 0.05)
        await w.save("last_week", 24 * 7)
        assert await w.run() == 0
        assert await w.episodes() == []
    world(t)


def test_a_late_live_copy_of_a_placed_turn_is_not_placed_twice(world):
    async def t(w):
        at = await w.save("b", 20.0)
        await w.live("c", 1.0)
        await w.run()
        turn = MemoryTurnPersistedV1(correlation_id="b", prompt="hello", response="reply", created_at=at)
        await w.store.observe_turn(turn, {}, legacy_close_reason=None)
        assert await w.episodes() == [("closed", ["b"]), ("open", ["c"])]
    world(t)


def test_two_writers_at_once_open_only_one_episode(world):
    async def t(w):
        turns = [MemoryTurnPersistedV1(correlation_id=f"t{i}", prompt="hi", response="r",
                                       created_at=w.now - timedelta(minutes=30 - i)) for i in range(6)]
        await asyncio.gather(*(w.store.observe_turn(t, {}, legacy_close_reason=None) for t in turns))
        eps = await w.episodes()
        assert [s for s, _ in eps] == ["open"] and len(eps[0][1]) == 6
    world(t)


def test_a_stuck_lock_holder_does_not_block_the_live_path_forever(world, monkeypatch):
    """The live turn gives up instead of hanging the bus handler; the next passes place it."""
    async def t(w):
        globals_ = EpisodeShadowStore.observe_turn.__globals__
        assert "lock_timeout = '5s'" in globals_["_TRACKER_LOCK_SQL"]
        monkeypatch.setitem(globals_, "_TRACKER_LOCK_SQL", globals_["_TRACKER_LOCK_SQL"].replace("5s", "200ms"))
        async with w.pool.acquire() as stuck:
            async with stuck.transaction():
                await stuck.execute("SELECT pg_advisory_xact_lock(hashtext('memory_episode_shadow'))")
                at = await w.save("a", 1.0)
                turn = MemoryTurnPersistedV1(correlation_id="a", prompt="hello", response="reply", created_at=at)
                # What the bus handler calls: it logs and goes on, so the next message is not held up.
                await asyncio.wait_for(sys.modules["app.worker"].observe_shadow_episode(
                    w.bus, w.store, turn=turn, scores={}, legacy_close_reason=None), 5)
                assert await w.episodes() == []
        await w.run()
        assert await w.episodes() == [("open", ["a"])]
    world(t)


def test_junipers_last_message_is_not_somebody_elses(world):
    """The phase clock reads her previous prompt. A row that names nobody is hers; one that names another is not."""
    async def t(w):
        at = {s: await w.save(str(s), ago, speaker=s) for s, ago in ((None, 5.0), ("juniper", 4.0), ("unknown", 3.0))}
        await w.save("now", 2.0)
        rows = await w.pool.fetch(missed.MISSED_TURNS_SQL, 72, 10)
        before = {r["correlation_id"]: r["prior_prompt_at"] for r in rows}
        assert before["juniper"] == at[None].replace(tzinfo=None)
        assert before["now"] == at["juniper"].replace(tzinfo=None)
        await w.run()
        assert [ids for _, ids in await w.episodes()] == [["None", "juniper", "unknown", "now"]]   # nothing vanished
    world(t)


@pytest.mark.parametrize("speaker, counted", [(None, 1), ("juniper", 1), ("unknown", 0)])
def test_a_car_voice_turn_opens_an_episode_and_only_junipers_is_counted_as_hers(world, speaker, counted):
    async def t(w):
        await w.save("car", 40.0, origin="car_voice", speaker=speaker)
        await w.live("c", 1.0)      # much later: the car turn's episode is closed
        await w.run()
        car = next(e for e in w.bus.closed if e["turn_ids"] == ["car"])
        assert (car["episode_status"], car["juniper_turn_count"]) == ("closed", counted)
    world(t)
