"""C6 and C12 (issue #5157): the settings, the routes, the now read, the ledger's columns, and who may write or read what."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import yaml

import app.main as main
from app.settings import Settings
from app.store import TABLES, cols
from conftest import DSN, NOW, REPO, SERVICE, migration, play
from orion.schemas.exploration import HIDDEN_WORK_FIELDS, ExplorationRequestV1
from orion.schemas.presence import PrimePresenceV1
from orion.schemas.registry import resolve
from orion.schemas.scout import MODE_TEST_WINDOW

ROLE_SQL = REPO / "scripts/sql/2026-12-16_create_role_orion_explorer.sql"
GRANT_SQL = REPO / "scripts/sql/2026-12-16_grant_orion_readonly_exploration.sql"
SCOUT_GRANT_SQL = REPO / "scripts/sql/2026-12-16_grant_orion_readonly_scouts.sql"


def env_example() -> dict[str, str]:
    return dict(re.findall(r"^([A-Z_]+)=(.*)$", (SERVICE / ".env_example").read_text(), re.M))


def test_the_example_the_compose_file_and_the_settings_agree(monkeypatch):
    env = env_example()
    made = yaml.safe_load((SERVICE / "docker-compose.yml").read_text())["services"]["explorer"]
    passed = dict(line.split("=", 1) for line in made["environment"])
    aliases = {f.alias for f in Settings.model_fields.values()}
    assert set(passed) - {"PROJECT"} == aliases
    assert passed["POSTGRES_URI"] == "${EXPLORER_PG_DSN}" and "POSTGRES_URI" not in env
    for key in aliases - {"POSTGRES_URI", "ORION_BUS_URL"}:
        assert passed[key] == f"${{{key}:-{env[key]}}}"
        monkeypatch.setenv(key, env[key])
    s = Settings(POSTGRES_URI="p", ORION_BUS_URL="r")
    assert s == Settings.model_construct(**{**{n: f.default for n, f in Settings.model_fields.items()}, "postgres_uri": "p", "orion_bus_url": "r"})
    assert s.enabled and s.scouts_shadow and s.candidates_enabled
    assert s.shares("low_activity") == {"context_led": 0.4, "coverage": 0.4, "wandering": 0.2} and s.shares("wake")["context_led"] == 0.7
    for bad in ("100/0/0", "40/40", "50/40/20"):
        with pytest.raises(ValueError):
            Settings(POSTGRES_URI="p", ORION_BUS_URL="r", EXPLORER_SHARES_RESTING=bad)


def test_the_contract_the_table_and_the_registry_name_the_same_columns():
    sql = migration("exploration_v1")
    for table, model in TABLES.items():
        body = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \((.*?)\n\);", sql, re.S).group(1)
        assert tuple(re.findall(r"^    ([a-z_]+) (?:text|timestamptz|jsonb|double|boolean|integer)", body, re.M)) == cols(table)
        assert resolve(model.__name__) is model
    view = re.search(r"VIEW orion_scope.exploration_work AS(.*?)FROM public", GRANT_SQL.read_text(), re.S).group(1)
    assert tuple(re.findall(r"(?:e\.|AS )([a-z_]+)(?:,|\s*$)", view)) == cols("exploration_work")
    assert f"w.window_id = '{MODE_TEST_WINDOW}'" in GRANT_SQL.read_text()


def test_presence_that_can_not_be_read_is_off():
    async def go():
        async def broken(_):
            raise ConnectionError
        got = await main.Presence(SimpleNamespace(get=broken))()
        assert (got[0], got[3]) == ("off", "prime: unread")

        async def nothing(_):
            return None
        got = await main.Presence(SimpleNamespace(get=nothing))()
        assert (got[0], got[3]) == ("off", "prime: off")

        async def strained(_):
            at = datetime.now(timezone.utc)
            return PrimePresenceV1(body="strained", since=at, as_of=at, tick_sec=30, epoch="e").model_dump_json()
        got = await main.Presence(SimpleNamespace(get=strained))()
        assert (got[0], got[1], got[3]) == ("present", "low_activity", "prime: body strained")
    asyncio.run(go())


def test_without_the_read_only_graph_user_there_is_no_graph_client():
    assert main.graph_client(Settings(POSTGRES_URI="p", ORION_BUS_URL="r")) is None


def test_with_a_graph_user_the_client_is_built_and_a_broken_one_costs_only_the_graph_looks(monkeypatch):
    """The pinned redis must hold a graph module that Python 3.12 can import."""
    pin = re.search(r"^redis\S*==(\d+)\.(\d+)", (SERVICE / "requirements.txt").read_text(), re.M)
    assert (int(pin.group(1)), int(pin.group(2))) >= (5, 1)
    s = Settings(POSTGRES_URI="p", ORION_BUS_URL="r", EXPLORER_FALKORDB_USER="u", EXPLORER_FALKORDB_PASSWORD="w")
    assert main.graph_client(s) is not None and main.build(s, None, None, None).health()["graph"] == "not read yet"

    def broken(_):
        raise ModuleNotFoundError("No module named 'distutils'")
    monkeypatch.setattr(main, "graph_client", broken)
    assert main.build(s, None, None, None).health()["graph"] == "ModuleNotFoundError: No module named 'distutils'"


def test_a_day_that_holds_no_look_is_refused_at_the_start():
    with pytest.raises(ValueError, match="no look would ever start"):
        Settings(POSTGRES_URI="p", ORION_BUS_URL="r", EXPLORER_DB_SECONDS_PER_DAY=29)


def test_the_routes_show_one_chain_and_hide_the_mode_while_it_is_compared(db, monkeypatch):
    from fastapi import HTTPException

    with pytest.raises(HTTPException):
        asyncio.run(main.exploration_now())                      # not started: 503, never an empty answer

    async def go(co, world, clock, presence):
        monkeypatch.setattr(main, "coordinator", co)
        world.add("memory_episode:a", "memory_episode:b", at=NOW - timedelta(days=9))
        world.add("memory_episode:b", "memory_episode:c", at=NOW)
        world.add("memory_episode:c", at=NOW - timedelta(days=40))
        world.start("memory_episode:a", "memory")
        await co.one_pass()
        await co.settle()
        await co._open_chain(ExplorationRequestV1(start_ref="want:w", why="t"), clock(), root_kind="thing", domain="intention", mode="coverage")
        chain = (await co.store.work("depth = 1 AND state = 'done'", {}))[0].chain_id
        got = await main.exploration_chain(chain)
        assert got["work"][0]["mode"] == "due" and got["chain"]["state"] == "closed" and got["fields_hidden"] == []
        assert [f["kind"] for f in got["findings"]] == ["connection"]
        now = await main.exploration_now()
        assert now["in_line"][0]["mode"] == "coverage" and now["cost_of_a_look"][0]["domain"] == "memory"
        db.execute("INSERT INTO experience_blind_window VALUES (%s, now() + interval '1 hour')", (MODE_TEST_WINDOW,))
        for body in (await main.exploration_chain(chain), await main.exploration_now()):
            assert body["fields_hidden"] == list(HIDDEN_WORK_FIELDS)
            assert all("mode" not in w for w in body.get("work") or body["in_line"])
        for bad, code in (("x", 422), ("0" * 32, 404)):
            with pytest.raises(HTTPException) as err:
                await main.exploration_chain(bad)
            assert err.value.status_code == code
        assert (await main.health())["ok"] is True
    play(go)


# --- the role, the view, and the live check, on a real server ---------------------------------------------------------------


@pytest.fixture
def roles(db):
    """orion_readonly as it is live (it reads, and no more), then the role file and both grant files, applied by psql."""
    if not shutil.which("psql"):
        pytest.skip("psql is not installed")
    name = db.info.dbname
    db.execute("DO $$ BEGIN CREATE ROLE orion_readonly NOLOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
    db.execute("GRANT USAGE ON SCHEMA public TO orion_readonly")
    db.execute("GRANT SELECT ON temporal_self_event, experience_edge, experience_blind_window TO orion_readonly")
    verifier = subprocess.run([sys.executable, str(REPO / "scripts/pg_scram_verifier.py")], input="ab" * 24, capture_output=True,
                              text=True, check=True).stdout.strip()
    sql = f"\\set pw {verifier}\n" + ROLE_SQL.read_text().replace("DATABASE conjourney", f'DATABASE "{name}"')
    for text in (sql, SCOUT_GRANT_SQL.read_text(), GRANT_SQL.read_text(), sql, GRANT_SQL.read_text()):     # twice: idempotent
        got = subprocess.run(["psql", DSN, "-v", "ON_ERROR_STOP=1", "-q"], input=text, capture_output=True, text=True,
                             env={**os.environ, "PGOPTIONS": ""})
        assert got.returncode == 0, got.stderr
    yield db


def test_the_role_writes_its_four_tables_and_nothing_else(roles):
    import psycopg

    sys.path.insert(0, str(REPO / "scripts"))
    import check_orion_explorer_writes_live as check

    def read(sql):
        return [r[0] for r in roles.execute(sql).fetchall()]
    assert check.main(read) == 0
    with roles.transaction():
        roles.execute("SET LOCAL ROLE orion_explorer")
        roles.execute("INSERT INTO work_chain VALUES ('c', 'want:w', 'thing', false, '{}', 'open', NULL, now(), NULL)")
        roles.execute("UPDATE work_chain SET state = 'closed'")
    for bad in ("INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind) VALUES ('a', 'd', now(), 'k')",
                "SELECT * FROM temporal_self_event", "SELECT picked_by FROM scout_look", "SELECT look_id FROM orion_scope.scout_look",
                "UPDATE scout_look SET reason = 'x'", "DELETE FROM work_chain", "CREATE TABLE t (a int)",
                "UPDATE exploration_finding SET measure = 1", "DELETE FROM experience_blind_window",
                "UPDATE experience_blind_window SET closes_at = now()", "TRUNCATE link_candidate"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege), roles.transaction():
            roles.execute("SET LOCAL ROLE orion_explorer")
            roles.execute(bad)
    # The check finds a hole wherever it is: through PUBLIC, one column, or the role it may become.
    for hole in ("GRANT UPDATE (label) ON temporal_self_event TO PUBLIC", "GRANT DELETE ON experience_edge TO orion_readonly",
                 "GRANT CREATE ON SCHEMA public TO orion_explorer", "GRANT SELECT (reach) ON scout_look TO orion_explorer"):
        with pytest.raises(ZeroDivisionError), roles.transaction():
            roles.execute(hole)
            assert check.main(read) == 1
            raise ZeroDivisionError
    assert check.main(read) == 0


def test_orion_reads_the_mode_before_and_after_the_comparison_and_never_during_it(roles):
    import psycopg

    roles.execute("INSERT INTO work_chain VALUES ('c', 'want:w', 'thing', false, '{}', 'closed', NULL, now(), now())")
    roles.execute("INSERT INTO exploration_work (work_id, kind, chain_id, domain, start_ref, mode, depth, why, limits_json, state, waited_seconds, "
                  "db_seconds, pick_seconds, wall_seconds, steps_json, opened_refs, requested_at) VALUES ('w', 'explorer', 'c', 'memory', 'want:w', "
                  "'coverage', 1, 't', '{}', 'done', 0, 0, 0, 0, '[]', '{}', now())")

    def seen():
        with roles.transaction():
            roles.execute("SET LOCAL ROLE orion_readonly")
            return roles.execute("SELECT mode, start_ref FROM orion_scope.exploration_work").fetchone()
    assert seen() == ("coverage", "want:w")
    roles.execute("INSERT INTO experience_blind_window VALUES (%s, now() + interval '1 hour')", (MODE_TEST_WINDOW,))
    assert seen() == (None, "want:w")
    roles.execute("UPDATE experience_blind_window SET closes_at = now()")
    assert seen() == ("coverage", "want:w")
    with pytest.raises(psycopg.errors.InsufficientPrivilege), roles.transaction():
        roles.execute("SET LOCAL ROLE orion_readonly")
        roles.execute("SELECT mode FROM public.exploration_work")


def test_the_readers_see_the_view_and_never_the_arm_of_a_look(roles):
    """As live: logged in as orion_explorer, reading as orion_readonly, the views before the tables. What Orion can not read is not
    there for an explorer either, whatever a query asks for."""
    from psycopg.conninfo import make_conninfo
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    from app.readers import Readers
    from app.store import Store

    for ref in ("curiosity_run:shown", "curiosity_run:hidden"):
        roles.execute("INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind) VALUES (%s, 'd', %s, 'curiosity_run')", (ref, NOW))
    roles.execute("CREATE VIEW orion_scope.temporal_self_event AS SELECT * FROM public.temporal_self_event WHERE event_id <> 'curiosity_run:hidden'")
    roles.execute("GRANT SELECT ON orion_scope.temporal_self_event TO orion_readonly")
    roles.execute("INSERT INTO scout_look (look_id, scout, region_id, upstream, changed_since, forecast_json, forecast_at, read_at, status, opened_json, "
                  "surprise_nats, raw_nats, reach, picked_by, grading_json, independent) VALUES ('s', 'organ', 'chronicle:curiosity_run', 'curiosity_run', "
                  "%s, '{\"coverage\": true, \"lag_s\": 1}', %s, %s, 'changed', '{}', 5, 6, 0.5, 'explore', '{}', true)", (NOW, NOW, NOW))

    roles.execute("INSERT INTO experience_blind_window VALUES (%s, now() + interval '1 hour')", (MODE_TEST_WINDOW,))

    async def go():
        async with AsyncConnectionPool(conninfo=make_conninfo(DSN, user="orion_explorer", password="ab" * 24), min_size=1, max_size=2, open=False, kwargs={"autocommit": True, "row_factory": dict_row}) as pool:
            r = Readers(pool, role="orion_readonly", now=lambda: NOW)
            assert (await r.open("curiosity_run:shown", domain="organ")).status == "opened"
            assert (await r.open("curiosity_run:hidden", domain="organ")).status == "not_found"
            look = (await r.open("scout_look:s", domain="organ")).facts["look"]
            assert look["surprise_nats"] == 5 and look["forecast_json"] == {"lag_s": 1} and not {"reach", "picked_by"} & set(look)
            # A later edit that asks for the arm gets nothing while the modes are compared.
            (arm,) = await r.rows("SELECT reach, picked_by, forecast_json FROM scout_look")
            assert arm == {"reach": None, "picked_by": None, "forecast_json": {"lag_s": 1}}
            with pytest.raises(Exception, match="permission denied"):
                await r.rows("SELECT picked_by FROM public.scout_look")
            store = Store(pool)
            for sql in ("SELECT picked_by FROM public.scout_look", "SELECT picked_by FROM orion_scope.scout_look"):
                with pytest.raises(Exception, match="permission denied"):
                    await store._do(sql)
            ask = dict(recent=NOW - timedelta(days=1), shadow=True)
            assert [x["look_id"] for x in await store.changed_looks(NOW - timedelta(days=3), **ask)] == ["s"] and store.looks_error is None
            assert (await store.sentinel_changes())["episodes"] == 1
            assert await store.open_mode_test(NOW) is False and await store.mode_test_too_short(NOW) is False
            roles.execute("REVOKE SELECT ON orion_scope.scout_look FROM orion_readonly")
            assert await store.changed_looks(NOW - timedelta(days=3), **ask) == [] and "InsufficientPrivilege" in store.looks_error
    asyncio.run(go())
