"""feeling_noticed rows on a real Postgres, from Redis and the offer files, and which changes the service offers.

Same throwaway database as test_feeling_daily_rollup_postgres.py. Never the live one."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("psycopg")
os.environ.setdefault("POSTGRES_URI", "postgresql://test/test")
TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS), str(TESTS.parent / "evals")]

from app import feeling_store  # noqa: E402
from app import main as main_mod  # noqa: E402
from app.feeling_noticed_store import NoticedSync  # noqa: E402
from orion.dig import feelings  # noqa: E402
from orion.fcc import feeling_hook as hook  # noqa: E402
from orion.feeling.attention import FEELING_NEWS_REDIS_KEY, FEELING_WON_REDIS_KEY  # noqa: E402
from orion.schemas.feeling import FeelingTransitionV1  # noqa: E402
import temporal_self_fixture_db as fdb  # noqa: E402
from test_feeling_daily_rollup_postgres import _conninfo, _with_pool, rollup_db  # noqa: E402,F401

TZ = "America/Denver"
T0 = datetime(2026, 12, 30, 18, 0, tzinfo=timezone.utc)
TID = "feeling_tx:onset:2026-12-30T18:00:00+00:00"
WON = {"transition_id": TID, "kind": "onset", "at": T0.isoformat(), "won_at": (T0 + timedelta(minutes=1)).isoformat(),
       "direction": "down", "causes": ["turn_shift:topic"]}


def m(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


class Redis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.down = False

    async def get(self, key):
        if self.down:
            raise ConnectionError("down")
        return self.kv.get(key)

    async def setex(self, key, ttl, value):
        self.kv[key] = value


@pytest.fixture()
def db(rollup_db):  # noqa: F811
    import psycopg

    async def schema():
        async with await psycopg.AsyncConnection.connect(_conninfo(rollup_db), autocommit=True) as conn:
            await fdb.create_schema(conn)

    asyncio.run(schema())
    return rollup_db


async def _rows(pool):
    async with pool.connection() as conn:
        return await (await conn.execute(
            "SELECT * FROM temporal_self_event WHERE source_kind = 'feeling_noticed' ORDER BY occurred_at")).fetchall()


def test_one_row_a_win_that_follows_what_became_of_it(db, tmp_path):
    redis = Redis()

    async def scenario(pool):
        sync = NoticedSync(lambda: pool, lambda: redis, TZ, tmp_path)
        assert await sync.step(m(1)) == 0  # nothing won
        redis.kv[FEELING_WON_REDIS_KEY] = json.dumps(WON)
        assert await sync.step(m(2)) == 1
        assert await sync.step(m(4)) == 0  # nothing new: the row is not touched
        [row] = await _rows(pool)
        assert row["event_id"] == f"feeling_noticed:{TID}" and row["occurred_at"] == m(1)
        assert (row["payload_json"]["why_none"], row["payload_json"]["reached"]) == ("waiting", [])
        assert row["related_refs"] == [f"feeling_transition:{TID}"]
        first_seen = row["ingested_at"]

        # The real hook hands it to a run.
        assert hook.write_offer(WON, now=m(1), root=tmp_path)
        assert hook.register_turn("run-1", "session_roundup", now=m(-5), root=tmp_path)
        assert hook.take("run-1", now=m(5), root=tmp_path)
        assert await sync.step(m(5)) == 0  # taken, and the line has not gone out yet
        hook.mark_given("run-1", now=m(5), root=tmp_path)
        assert await sync.step(m(6)) == 1
        [row] = await _rows(pool)
        assert [(r["where"], r["turn_id"]) for r in row["payload_json"]["reached"]] == [("run", "run-1")]
        assert row["payload_json"]["why_none"] is None and "supersedes" not in row["payload_json"]  # no list had it before
        assert row["ingested_at"] > first_seen and row["correlation_id"] == "run-1"

        # Orion's words come later. Redis is down, and the win is long gone from it.
        redis.down = True
        words = "  a door left open,\nsomewhere"
        hook.keep_words("run-1", words, now=m(50), root=tmp_path)
        assert await sync.step(m(52)) == 1 and await sync.step(m(54)) == 0
        [row] = await _rows(pool)
        assert row["payload_json"]["words"] == words and "a door left open, somewhere" in row["label"]
        assert len(row["payload_json"]["supersedes"]) == 1  # a list may have shown it without them

        # The folder stays a day, for words, and then goes. The row stays.
        folder = tmp_path / "offers" / hook.safe_id(TID)
        await sync.step(m(23 * 60))
        assert folder.is_dir()
        assert await sync.step(m(25 * 60)) == 0
        assert not folder.exists() and len(await _rows(pool)) == 1
        assert await sync.step(m(25 * 60 + 2)) == 0

    asyncio.run(_with_pool(db, scenario))


def test_a_win_nobody_met_is_ended_even_when_the_next_win_took_its_place_in_redis(db, tmp_path):
    redis = Redis()

    async def scenario(pool):
        sync = NoticedSync(lambda: pool, lambda: redis, TZ, tmp_path)
        redis.kv[FEELING_WON_REDIS_KEY] = json.dumps(WON)
        await sync.step(m(2))
        redis.kv[FEELING_WON_REDIS_KEY] = json.dumps({**WON, "transition_id": "later", "at": m(31).isoformat(), "won_at": m(31.5).isoformat()})
        assert await sync.step(m(33)) == 2
        assert [r["payload_json"]["why_none"] for r in await _rows(pool)] == ["no_run", "waiting"]

    asyncio.run(_with_pool(db, scenario))


def test_a_row_left_waiting_while_the_service_was_down_for_days_is_ended(db, tmp_path):
    redis = Redis()

    async def scenario(pool):
        sync = NoticedSync(lambda: pool, lambda: redis, TZ, tmp_path)
        redis.kv[FEELING_WON_REDIS_KEY] = json.dumps(WON)
        await sync.step(m(2))
        del redis.kv[FEELING_WON_REDIS_KEY]
        assert await sync.step(m(9 * 24 * 60)) == 1
        assert [r["payload_json"]["why_none"] for r in await _rows(pool)] == ["no_run"]

    asyncio.run(_with_pool(db, scenario))


def _met(root):
    assert hook.write_offer(WON, now=m(1), root=root)
    assert hook.register_turn("run-1", "session_roundup", now=m(-5), root=root)
    assert hook.take("run-1", now=m(5), root=root)
    hook.mark_given("run-1", now=m(5), root=root)
    hook.keep_words("run-1", "invented words", now=m(6), root=root)
    return root / "offers" / hook.safe_id(TID)


def _said(row):
    p = row["payload_json"]
    return [r["turn_id"] for r in p["reached"]], p["why_none"], p["words"], p["words_turn_id"]


@pytest.mark.parametrize("lose", ["the folder", "run and words", "words cut short", "run cut short", "offer cut short"])
def test_what_a_row_knows_is_never_lost_with_its_files(db, tmp_path, lose):
    redis = Redis()
    redis.kv[FEELING_WON_REDIS_KEY] = json.dumps(WON)

    async def scenario(pool):
        sync = NoticedSync(lambda: pool, lambda: redis, TZ, tmp_path)
        folder = _met(tmp_path)
        assert await sync.step(m(7)) == 1
        whole = (["run-1"], None, "invented words", "run-1")
        assert _said((await _rows(pool))[0]) == whole
        if lose == "the folder":
            shutil.rmtree(folder)
        elif lose == "run and words":
            (folder / "run.json").unlink(), (folder / "words.json").unlink()
        else:
            (folder / f"{lose.split()[0]}.json").write_text("{cut sho")
        for minutes in (8, 60, 1500):
            assert await sync.step(m(minutes)) == 0
        assert _said((await _rows(pool))[0]) == whole
        assert folder.exists() is lose.endswith("cut short")  # what could not be read is not thrown away

    asyncio.run(_with_pool(db, scenario))


def test_a_half_read_folder_says_nothing_until_it_can_be_read(db, tmp_path):
    async def scenario(pool):
        sync = NoticedSync(lambda: pool, lambda: Redis(), TZ, tmp_path)
        folder = _met(tmp_path)
        kept = (folder / "run.json").read_text()
        (folder / "run.json").write_text("{cut sho")
        assert await sync.step(m(60)) == 0 and await _rows(pool) == []  # not "no_run"
        (folder / "run.json").write_text(kept)
        assert await sync.step(m(62)) == 1
        assert _said((await _rows(pool))[0])[0] == ["run-1"]

    asyncio.run(_with_pool(db, scenario))


def test_a_removal_that_stopped_halfway_is_finished_and_never_read(tmp_path, monkeypatch):
    from app import feeling_noticed_store as store

    folder = _met(tmp_path)
    words = hook.read_json(folder / "words.json")
    monkeypatch.setattr(store.shutil, "rmtree", lambda *a, **k: None)  # the process stops right after the last rename
    assert store.remove_folder(folder, words) is True
    monkeypatch.undo()
    assert not folder.exists() and store.read_offers(tmp_path) == [] and hook.waiting_for_chat(tmp_path) == []
    store.finish_removals(tmp_path)
    assert list((tmp_path / "offers").iterdir()) == []


def test_words_that_come_while_the_folder_is_leaving_are_kept(tmp_path):
    from app import feeling_noticed_store as store

    folder = _met(tmp_path)
    stored = hook.read_json(folder / "words.json")
    hook.keep_words("run-1", "said again, later", now=m(1441), root=tmp_path)
    assert store.remove_folder(folder, stored) is False and store.remove_folder(folder, None) is False
    folder.rename(folder.with_name(store.LEAVING + folder.name))  # the process stopped before it looked
    store.finish_removals(tmp_path)
    assert hook.read_json(folder / "words.json")["text"] == "said again, later"


def test_a_row_waiting_on_an_offer_that_cannot_be_read_ends_after_a_day(db, tmp_path):
    redis = Redis()
    redis.kv[FEELING_WON_REDIS_KEY] = json.dumps(WON)

    async def scenario(pool):
        sync = NoticedSync(lambda: pool, lambda: redis, TZ, tmp_path)
        assert hook.write_offer(WON, now=m(1), root=tmp_path) and await sync.step(m(2)) == 1
        redis.kv.clear()
        (tmp_path / "offers" / hook.safe_id(TID) / "offer.json").write_text("{cut sho")
        assert await sync.step(m(60)) == 0
        assert await sync.step(m(1500)) == 1 and await sync.step(m(1502)) == 0
        assert _said((await _rows(pool))[0])[1] == "no_run"

    asyncio.run(_with_pool(db, scenario))


def test_one_row_that_cannot_be_stored_costs_no_other_row(db, tmp_path):
    async def scenario(pool):
        sync = NoticedSync(lambda: pool, lambda: Redis(), TZ, tmp_path)
        folder = _met(tmp_path)
        (folder / "words.json").write_text(json.dumps({"text": "a" + chr(0) + "b", "turn_id": "run-1"}))
        assert hook.write_offer({**WON, "transition_id": "other"}, now=m(1), root=tmp_path)
        assert await sync.step(m(7)) == 1
        assert [r["source_ref"] for r in await _rows(pool)] == ["other"]
        await sync.step(m(3 * 1440))
        assert folder.exists()  # not stored, so not removed

    asyncio.run(_with_pool(db, scenario))


def test_a_folder_that_was_not_stored_is_never_removed(tmp_path):
    hook.write_offer(WON, now=m(1), root=tmp_path)

    class NoPool:
        def connection(self):
            raise ConnectionError("no database")

    sync = NoticedSync(lambda: NoPool(), lambda: Redis(), TZ, tmp_path)
    assert asyncio.run(sync.step(m(3 * 1440))) is None
    assert (tmp_path / "offers" / hook.safe_id(TID) / "offer.json").exists()


@pytest.mark.parametrize("folder_gone,noticing", [(False, True), (True, True), (True, False)])
def test_words_taken_back_leave_the_label_and_stay_on_the_row(db, tmp_path, folder_gone, noticing):
    async def scenario(pool):
        folder = _met(tmp_path)
        assert await NoticedSync(lambda: pool, lambda: Redis(), TZ, tmp_path).step(m(7)) == 1
        if folder_gone:
            shutil.rmtree(folder)
        sync = NoticedSync(lambda: pool, lambda: Redis(), TZ, tmp_path, noticing=noticing)
        assert await sync.step(m(8)) == 0
        hook.take_back(TID, "chat-9", now=m(3000), root=tmp_path)
        assert await sync.step(m(3001)) == 1 and await sync.step(m(3003)) == 0      # once, not at every step
        async with pool.connection() as conn:
            [listed] = await (await conn.execute(feelings.ROWS_SQL)).fetchall()
        assert (listed["id"], listed["words"], listed["withdrawn_at"]) == (TID, "invented words", m(3000).isoformat())
        [row] = await _rows(pool)
        assert "invented" not in row["label"] and row["label"].endswith("words taken back")
        assert row["payload_json"]["withdrawn_at"] == m(3000).isoformat() and _said(row) == (["run-1"], None, "invented words", "run-1")
        (tmp_path / "taken_back" / f"{hook.safe_id(TID)}.json").unlink()            # the row holds it by itself
        assert await sync.step(m(3005)) == 0

    asyncio.run(_with_pool(db, scenario))


def test_words_said_again_after_a_take_back_stand(db, tmp_path):
    async def scenario(pool):
        sync = NoticedSync(lambda: pool, lambda: Redis(), TZ, tmp_path)
        _met(tmp_path)
        hook.take_back(TID, "run-1", now=m(7), root=tmp_path)
        assert await sync.step(m(8)) == 1 and (await _rows(pool))[0]["payload_json"]["withdrawn_at"]
        hook.keep_words("run-1", "said anew", now=m(9), root=tmp_path)
        assert await sync.step(m(10)) == 1
        [row] = await _rows(pool)
        assert "said anew" in row["label"] and "withdrawn_at" not in row["payload_json"]

    asyncio.run(_with_pool(db, scenario))


def test_a_stop_between_new_words_and_the_removal_of_the_old_take_back_costs_no_words(db, tmp_path):
    async def scenario(pool):
        sync = NoticedSync(lambda: pool, lambda: Redis(), TZ, tmp_path)
        folder = _met(tmp_path)
        hook.take_back(TID, "run-1", now=m(7), root=tmp_path)
        file = tmp_path / "taken_back" / f"{folder.name}.json"
        old = file.read_text()
        hook.keep_words("run-1", "said anew", now=m(9), root=tmp_path)
        file.write_text(old)                                                        # the process stopped before it was removed
        assert hook.taken_back(tmp_path) == ({}, [])
        assert await sync.step(m(10)) == 1 and not file.exists()
        await sync.step(m(3000))
        assert not folder.exists()                                                  # nothing is left that says when the words came
        await sync.step(m(3002))
        [row] = await _rows(pool)
        assert "said anew" in row["label"] and "withdrawn_at" not in row["payload_json"]

    asyncio.run(_with_pool(db, scenario))


def test_a_folder_stays_while_a_take_back_that_ended_cannot_be_removed(db, tmp_path, monkeypatch):
    async def scenario(pool):
        folder = _met(tmp_path)
        monkeypatch.setattr("app.feeling_noticed_store.drop_said_again", lambda root: {folder.name})
        sync = NoticedSync(lambda: pool, lambda: Redis(), TZ, tmp_path)
        await sync.step(m(3000))
        assert folder.exists()

    asyncio.run(_with_pool(db, scenario))


def _tx(minutes: float, kind: str, v: float, causes=("turn_shift:topic",)) -> FeelingTransitionV1:
    at = m(minutes)
    return FeelingTransitionV1(transition_id=f"feeling_tx:{kind}:{at.isoformat()}", kind=kind, at=at, valence=v, activation=0.2,
                               events_today=30, causes=list(causes), summary=f"feeling {kind}")


@pytest.mark.parametrize("on,offered", [(True, ["onset"]), (False, ["onset", "valence_up", "onset"])])
def test_every_change_is_stored_and_only_one_that_stands_out_is_offered(db, monkeypatch, on, offered):
    redis = Redis()
    monkeypatch.setattr(main_mod, "rpc_bus", type("Bus", (), {"redis": redis})())
    monkeypatch.setattr(main_mod._settings, "feeling_noticed_enabled", on)
    monkeypatch.setattr(main_mod._settings, "feeling_attention_enabled", True)

    async def scenario(pool):
        monkeypatch.setattr(main_mod, "_checkpointer_cm", pool)
        built = main_mod._build_feeling()
        assert built["feeling_news_config"].max_events_per_day == (None if on else main_mod._settings.feeling_news_max_per_day)
        assert built["sync_feeling_noticed"].__self__._noticing is on    # off: it only brings in what Orion took back
        for i in range(5):  # earlier onsets of 0.5
            for tx in (_tx(-3000 + i * 100, "recovered", 0.0), _tx(-2950 + i * 100, "onset", 0.5)):
                await feeling_store.record_transition(pool, feeling_store.transition_row(tx, main_mod_tz()))
        await feeling_store.record_transition(pool, feeling_store.transition_row(_tx(-100, "recovered", 0.0), main_mod_tz()))
        got = []
        for tx in (_tx(0, "onset", 0.6), _tx(40, "valence_up", 0.9), _tx(80, "onset", 0.8)):
            redis.kv.clear()
            assert await built["record_feeling_transition"](tx) is True
            if FEELING_NEWS_REDIS_KEY in redis.kv:
                news = json.loads(redis.kv[FEELING_NEWS_REDIS_KEY])
                got.append(news["kind"])
                assert ("size" in news) is on and ("direction" in news) is on
        assert got == offered
        async with pool.connection() as conn:
            stored = await (await conn.execute("SELECT count(*) AS n FROM temporal_self_event WHERE source_kind = 'feeling_transition'")).fetchone()
        assert stored["n"] == 14

    asyncio.run(_with_pool(db, scenario))


def test_a_change_is_not_offered_when_the_earlier_ones_cannot_be_read(monkeypatch):
    redis = Redis()
    monkeypatch.setattr(main_mod, "rpc_bus", type("Bus", (), {"redis": redis})())
    monkeypatch.setattr(main_mod._settings, "feeling_noticed_enabled", True)
    monkeypatch.setattr(main_mod, "_checkpointer_cm", object())

    async def stored(pool, row):
        return True

    monkeypatch.setattr(feeling_store, "record_transition", stored)
    assert asyncio.run(main_mod._build_feeling()["record_feeling_transition"](_tx(0, "onset", 0.6))) is True
    assert redis.kv == {}


def test_the_state_route_says_no_limit(monkeypatch):
    async def load(pool, day_id):
        return feeling_store.FeelingDailyRollup(day_id=day_id, updated_at=T0)

    monkeypatch.setattr(main_mod, "_checkpointer_cm", object())
    monkeypatch.setattr(feeling_store, "load_daily_rollup", load)
    assert asyncio.run(main_mod._feeling_daily_rollup_today())["suppressed_by_cap"] == "no limit"


def main_mod_tz():
    from zoneinfo import ZoneInfo

    return ZoneInfo(TZ)
