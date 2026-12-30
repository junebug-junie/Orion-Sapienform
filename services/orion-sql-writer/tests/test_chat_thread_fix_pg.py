"""One ``recollect fix`` of Orion's, from the dig through the real writer into the real tables and back, against a REAL Postgres.

``ORION_TEST_PG_URI`` must be a throwaway server: the test makes a database of its own there and drops it. Every chat here is invented.

    timeout 900 docker run --rm --init --name fix-pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55519:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55519/postgres pytest tests/test_chat_thread_fix_pg.py
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import sys
import threading
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from uuid import UUID, uuid4

import pytest

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
for path in (REPO, SERVICE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app import chat_thread_fix as F  # noqa: E402
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef  # noqa: E402
from orion.dig import recollect as R  # noqa: E402
from orion.memory.threads.fold import move_id_for  # noqa: E402
from orion.memory.threads.store import LOCK_SQL, insert_sql, params  # noqa: E402
from orion.schemas.chat_thread import ChatThreadV1, ThreadFixV1, ThreadMoveV1, ThreadTellingV1  # noqa: E402

PG = os.getenv("ORION_TEST_PG_URI", "")
pg = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
MIGRATION = REPO / "services/orion-sql-db/manual_migration_chat_threads_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-29_grant_orion_readonly_chat_threads.sql"
TURN = "7f000000-0000-4000-8000-0000000000aa"
DOG, BIKE = UUID("d0600000-0000-4000-8000-000000000001"), UUID("b1ce0000-0000-4000-8000-000000000002")
DAY = datetime(2026, 3, 2, 16, 0, tzinfo=timezone.utc)
HERS, ORIONS = f"The dog limps.{chr(0x2028)}My bike's chain: 'done', \\n said the shop.", "Which leg is it?"
CHAIN = HERS[15:]
SECRET = "a zebra in the hallway"      # stands for any words of a chat


@lru_cache(maxsize=1)
def _worker():
    spec = importlib.util.spec_from_file_location("sql_writer_worker_thread_fix", SERVICE / "app" / "worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def said(kind, thread, side, quote, seconds, **more):
    ids = {"responds_to": more.get("responds_to")}
    return ThreadMoveV1(move_id=move_id_for("m1", side, kind, quote, thread, **ids), thread_id=thread, kind=kind, turn_id="m1", side=side, quote=quote, made_by="keeper",
                        said_at=DAY + timedelta(seconds=seconds), created_at=DAY, **more)


LIMP, LEG, WRONG = said("opens", DOG, "juniper", "The dog limps.", 0), said("asks", DOG, "orion", ORIONS, 0, owed_by="juniper"), said("adds", DOG, "juniper", CHAIN, 0)
SHOP = said("opens", BIKE, "orion", "leg", 0)


def a_fix(*moves, new_thread=None, fix_id=None, **over):
    fix_id = fix_id or uuid4()
    rows = [ThreadMoveV1(**{**dict(move_id=uuid4(), thread_id=DOG, kind="stands", turn_id="m1", made_by="orion", made_in_turn=TURN, fix_id=fix_id, because=SECRET, said_at=DAY,
                                   created_at=DAY), **m}).model_dump(mode="json") for m in moves]
    return {"fix_id": str(fix_id), "new_thread": new_thread.model_dump(mode="json") if new_thread else None, "moves": rows, **over}


class World:
    """The tables, the real writer behind them, and Orion's read as orion_readonly with only its grant file."""

    def __init__(self, engine):
        self.engine = engine

    def run(self, sql, flags):
        with self.engine.connect() as c, c.begin() as txn:
            c.exec_driver_sql("SET LOCAL ROLE orion_readonly")
            c.exec_driver_sql("SET LOCAL TRANSACTION READ ONLY")
            out = "\n".join(str(r[0]) for r in c.exec_driver_sql(sql.replace("%", "%%")).all())
            txn.rollback()
        return "\n".join(out.splitlines()) + "\n", 0      # as orion/evals/model_replay/sandbox.py hands it over

    def one(self, sql):
        with self.engine.connect() as c:
            return tuple(c.exec_driver_sql(sql).one())

    def fix(self, *args, **kwargs):
        worker = _worker()

        def through_the_bus(fix):
            env = BaseEnvelope(kind=R.KIND, source=ServiceRef(name="orion-harness-governor"), correlation_id=uuid4(), payload=fix.model_dump(mode="json"))
            asyncio.run(worker.handle_envelope(BaseEnvelope.model_validate_json(env.model_dump_json())))

        kwargs.setdefault("publish", through_the_bus)
        kwargs.setdefault("sleep", lambda s: None)
        now = DAY + timedelta(hours=kwargs.pop("hours", 2))
        return "\n".join(R.run(["fix", *args, "--because", SECRET], self, now=now, **kwargs)[1].lines)

    def state(self):
        return R.load(self, DAY + timedelta(hours=3)).states


@pytest.fixture
def world(monkeypatch, tmp_path):
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url
    from sqlalchemy.orm import sessionmaker

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", TURN)
    worker, name = _worker(), f"thread_fix_{uuid4().hex[:10]}"
    admin = create_engine(PG, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.exec_driver_sql("DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly') THEN CREATE ROLE orion_readonly; END IF; END $$")
        c.exec_driver_sql(f"CREATE DATABASE {name}")
    engine = create_engine(make_url(PG).set(database=name))
    try:
        for model in (worker.ChatHistoryLogSQL, worker.BusFallbackLog):
            model.__table__.create(engine)
        raw = engine.raw_connection()
        raw.cursor().execute(MIGRATION.read_text(encoding="utf-8"))
        raw.commit()
        raw.cursor().execute(GRANT.read_text(encoding="utf-8"))
        raw.commit()
        raw.close()
        with engine.begin() as c:
            c.exec_driver_sql("GRANT SELECT ON chat_history_log TO orion_readonly")
            c.execute(text("INSERT INTO chat_history_log (id, correlation_id, source, session_id, prompt, response, created_at) "
                           "VALUES ('m1', 'm1', 'hub_orion', 's', :p, :r, '2026-03-02 16:00')"), {"p": HERS, "r": ORIONS})
            for t, title in ((DOG, "The dog"), (BIKE, "The bike")):
                c.execute(text(insert_sql(ChatThreadV1, named=True)), params(ChatThreadV1(thread_id=t, title=title, opened_turn="m1", created_at=DAY), text=True))
            for m in (LIMP, LEG, WRONG, SHOP):
                c.execute(text(insert_sql(ThreadMoveV1, named=True)), params(m, text=True))
        factory = sessionmaker(bind=engine)
        for module in (worker, F):
            monkeypatch.setattr(module, "get_session", factory)
            monkeypatch.setattr(module, "remove_session", lambda: None)
        # The worker was loaded under a name of its own, but it uses this same app.chat_thread_fix.
        assert worker.chat_thread_fix is F
        yield World(engine)
    finally:
        engine.dispose()
        with admin.connect() as c:
            c.exec_driver_sql(f"DROP DATABASE {name} WITH (FORCE)")
        admin.dispose()


COUNT = "SELECT (SELECT count(*) FROM chat_thread_move WHERE made_by = 'orion'), (SELECT count(*) FROM chat_thread), (SELECT count(*) FROM bus_fallback_log)"


@pg
def test_the_full_circle_from_the_command_to_the_thread_and_back(world):
    word = str(WRONG.move_id)[:8]
    assert CHAIN in [m.quote for m in world.state()[DOG].moves]
    text = world.fix("d0600000", "cut", word, "--to", "b1ce0000", "--message", "m1")
    assert text.startswith("saved: cut ")
    state = world.state()
    assert CHAIN not in [m.quote for m in state[DOG].moves] and CHAIN in [m.quote for m in state[BIKE].moves]      # to the letter, with its U+2028
    assert world.one("SELECT count(DISTINCT fix_id), min(made_in_turn), count(by_model), min(because) FROM chat_thread_move WHERE made_by = 'orion'") == (1, TURN, 0, SECRET)
    with pytest.raises(R.RecollectError, match="was already cut"):
        world.fix("d0600000", "cut", word, "--to", "b1ce0000", "--message", "m1")
    assert world.one(COUNT) == (2, 2, 0)
    undo = world.one("SELECT move_id::text FROM chat_thread_move WHERE kind = 'cut'")[0]
    assert "took back" in world.fix("d0600000", "cut", undo[:8], "--message", "m1")
    assert CHAIN in [m.quote for m in world.state()[DOG].moves]


@pg
def test_a_split_and_a_part_of_no_thread_are_saved_and_read_back(world):
    world.fix("d0600000", "split", str(LEG.move_id)[:8], str(WRONG.move_id)[:8], "--message", "m1")
    assert world.one("SELECT count(*), count(DISTINCT fix_id), count(DISTINCT other_thread) FROM chat_thread_move WHERE kind = 'split'") == (2, 1, 1)
    world.fix("none", "stands", "--half", "orion", "--message", "m1")
    assert world.one("SELECT thread_id, right_place, side FROM chat_thread_move WHERE kind = 'stands'") == (None, "none", "orion")
    assert "The dog" in "\n".join(R.run(["list"], world, now=DAY)[1].lines) and CHAIN in "\n".join(R.run(["messages", "d0600000"], world, now=DAY)[1].lines)


def a_telling(version, hours, gist, story):
    return ThreadTellingV1(thread_id=DOG, version=version, title="The dog", gist=gist, why_now="first" if version == 1 else "corrected", created_at=DAY + timedelta(hours=hours),
                           story=[{"id": "s1", "text": story, "messages": [{"id": "m1", "side": "juniper"}], "basis": "said"}])


@pg
def test_a_cut_cause_again_and_what_changed_go_from_the_command_to_the_tables_and_back(world):
    from sqlalchemy import text

    def told(t):
        with world.engine.begin() as c:
            c.exec_driver_sql(LOCK_SQL)
            c.execute(text(insert_sql(ThreadTellingV1, named=True)), params(t, text=True))
            if t.version > 1:       # the note the night leaves
                ref = f"telling:{t.version}"
                c.execute(text(insert_sql(ThreadMoveV1, named=True)), params(ThreadMoveV1(
                    move_id=move_id_for(None, None, "asks", ref, DOG), thread_id=DOG, kind="asks", owed_by="orion", source_ref=ref, made_by="night", said_at=t.created_at,
                    created_at=t.created_at), text=True))

    def opened():
        return "\n".join(R.run(["open", "d0600000"], world, now=DAY + timedelta(hours=4))[1].lines)

    told(a_telling(1, 1, "The dog limps because of the bike.", "The dog limps because of the bike chain."))
    assert "because of the bike" in opened()
    limp, wrong = str(LIMP.move_id)[:8], str(WRONG.move_id)[:8]
    assert world.fix("d0600000", "cut-cause", limp, wrong, "--message", "m1").startswith("saved: cut the cause between")
    assert world.one("SELECT made_by, made_in_turn, because, turn_id, responds_to, other_move, by_model FROM chat_thread_move WHERE kind = 'cut_cause'") == (
        "orion", TURN, SECRET, "m1", LIMP.move_id, WRONG.move_id, None)
    assert "because of the bike" not in opened() and "is revised" in opened()
    with pytest.raises(R.RecollectError, match="cut already"):
        world.fix("d0600000", "cut-cause", wrong, limp, "--message", "m1")

    assert world.fix("d0600000", "again").startswith("saved: the next night tells")
    with pytest.raises(R.RecollectError, match="asked for that already"):
        world.fix("d0600000", "again")
    with pytest.raises(R.RecollectError, match="not told again"):
        world.fix("d0600000", "changed")

    told(a_telling(2, 3, "The dog had a limp.", "Juniper said that the dog limps."))
    assert "what changed: not written yet" in opened() and "The dog had a limp." in opened() and "because of the bike" not in opened()
    assert world.fix("d0600000", "changed", hours=4).startswith("saved: what is different")
    assert "what changed, in your words" in opened() and "not written yet" not in opened()
    assert world.one("SELECT count(*), count(by_model), min(source_ref) FROM chat_thread_move WHERE kind = 'changed'") == (1, 0, "telling:2")
    assert world.one("SELECT count(*), count(DISTINCT fix_id) FROM chat_thread_move WHERE made_by = 'orion'") == (3, 3) and world.one("SELECT count(*) FROM bus_fallback_log") == (0,)


@pg
@pytest.mark.parametrize("words", [("cut-cause", "LIMP", "WRONG", "--message", "m1"), ("again",)])
def test_a_fix_about_a_telling_needs_a_turn_and_says_saved_only_when_the_row_is_there(world, monkeypatch, words):
    ids = {"LIMP": str(LIMP.move_id)[:8], "WRONG": str(WRONG.move_id)[:8]}
    words = [ids.get(w, w) for w in words]
    before = world.one(COUNT)
    with pytest.raises(R.RecollectError, match="could not confirm it: 0 of 1 row"):
        world.fix("d0600000", *words, publish=lambda fix: None)
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "")
    with pytest.raises(R.RecollectError, match="only inside one of Orion's turns"):
        world.fix("d0600000", *words)
    assert world.one(COUNT) == before


@pg
def test_the_same_event_twice_adds_nothing(world):
    fresh = ChatThreadV1(thread_id=uuid4(), title="New", opened_turn="m1", created_at=DAY)
    split = dict(kind="split", other_thread=fresh.thread_id, right_place="new")
    event = a_fix(*(dict(split, responds_to=m.move_id) for m in (LIMP, LEG, WRONG)), new_thread=fresh)
    assert (F.write(event), F.write(event)) == (True, False)
    assert world.one(COUNT) == (3, 3, 0)
    assert world.one("SELECT count(DISTINCT fix_id) FROM chat_thread_move WHERE kind = 'split'") == (1,)


@pg
def test_when_the_second_move_is_refused_nothing_is_saved_and_no_words_are_logged(world, caplog):
    fresh = ChatThreadV1(thread_id=uuid4(), title=SECRET, opened_turn="m1", created_at=DAY)
    good = dict(kind="split", responds_to=WRONG.move_id, other_thread=fresh.thread_id, right_place="new")
    event = a_fix(good, dict(kind="adds", thread_id=uuid4(), side="juniper", quote=SECRET), new_thread=fresh)      # a thread that is not there
    before = world.one(COUNT)
    env = BaseEnvelope(kind=F.KIND, source=ServiceRef(name="orion-harness-governor"), correlation_id=uuid4(), payload=event)
    with caplog.at_level(logging.DEBUG):
        asyncio.run(_worker().handle_envelope(env))
    assert world.one(COUNT) == (before[0], before[1], before[2] + 1)
    (line,) = [r for r in caplog.records if "chat_thread_fix_not_saved" in r.getMessage()]
    assert line.levelno == logging.ERROR and "chat_thread_move_thread_id_fkey" in line.getMessage()
    assert SECRET not in caplog.text and SECRET not in str(world.one("SELECT payload::text, error FROM bus_fallback_log"))


@pg
def test_a_move_that_is_there_under_another_fix_is_refused_whole(world):
    first = a_fix({})
    assert F.write(first)
    with pytest.raises(F.FixRefused, match="1 of its 2 moves"):
        F.write(a_fix({}, {"move_id": UUID(first["moves"][0]["move_id"])}))
    assert world.one(COUNT)[0] == 1


@pg
def test_the_writer_waits_for_the_lock_that_the_keeper_takes(world):
    done = threading.Event()
    with world.engine.connect() as other, other.begin():
        other.exec_driver_sql(LOCK_SQL)
        t = threading.Thread(target=lambda: (F.write(a_fix({})), done.set()))
        t.start()
        assert not done.wait(0.5)
    t.join(10)
    assert done.is_set() and world.one(COUNT)[0] == 1


@pytest.mark.parametrize("payload, why", [
    (lambda: {**a_fix({}), "moves": [{**a_fix({})["moves"][0], "made_by": "keeper"}]}, "only Orion"),
    (lambda: {**a_fix({}), "fix_id": str(uuid4())}, "every row of a fix"),
    (lambda: {**a_fix({}), "moves": [{**a_fix({})["moves"][0], "kind": SECRET}]}, "moves.0.kind"),
    (lambda: {**a_fix({}), "moves": []}, "moves"),
    (lambda: {"note": SECRET}, "fix_id"),
])
def test_what_is_not_a_fix_of_orions_is_refused_without_its_words(monkeypatch, payload, why):
    monkeypatch.setattr(F, "get_session", lambda: pytest.fail("the database was asked"))
    with pytest.raises(F.FixRefused, match=why) as e:
        F.write(payload())
    assert SECRET not in str(e.value) and e.value.__cause__ is None and e.value.__context__ is None


def test_the_writer_is_subscribed_and_agrees_with_the_dig():
    from app.settings import Settings

    # settings.py forces the channel in. .env_example does not list it, so the template itself is tried too.
    line = next(x for x in (SERVICE / ".env_example").read_text(encoding="utf-8").splitlines() if x.startswith("SQL_WRITER_SUBSCRIBE_CHANNELS="))
    for listed in (["orion:chat:history:log"], json.loads(line.split("=", 1)[1])):
        assert R.CHANNEL in Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=listed).effective_subscribe_channels
    assert F.KIND == R.KIND and _worker()._write_family_for_kind(R.KIND) == "chat_thread_move"
    assert F.without_words({"moves": SECRET, "fix_id": 1})["moves"] == [] and SECRET not in str(F.without_words(a_fix({})))
    assert ThreadFixV1.model_validate(a_fix({})).moves[0].because == SECRET
