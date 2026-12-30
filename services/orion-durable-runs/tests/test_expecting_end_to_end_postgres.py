"""The whole Expecting loop once, with the real code of both services on one real Postgres. Only the model is faked.

A chat turn -> the chronicle -> the poller -> a stored picture -> orion-prediction's menu over HTTP -> guesses placed there -> its own settler
finds that the thing did not happen -> the chronicle writes that into the timeline -> the poller starts a run for the miss -> the next picture's
prompt shows it -> the claim is changed, and the answer is stored.

Time passes by moving every stored time back. Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parents[2]
sys.path[:0] = [str(TESTS), str(TESTS.parent / "evals")]

import temporal_self_fixture_db as fdb
from test_admission_runtime_postgres import DSN, InProcessPool, runtime, with_database
from test_harness_smoke_postgres import drive_until_terminal
from understanding_world import LATER_MIGRATIONS, MIGRATION, POOL_MIGRATION, PRIME_STATE, READ_TABLES, Model, Redis, claim, rows

from app.expecting_store import PredictionClient
from app.temporal_self_chronicle import ChronicleConfig, Chronicler
from app.temporal_self_sources import SourceReader
from app.temporal_self_store import ChronicleStore, ExperienceStore
from app.understanding_poll import UnderstandingPoller
from orion.prime.hunger import OUTCOME_SURPRISAL_KINDS
from orion.schemas.presence import PRIME_PRESENCE_KEY
from orion.temporal_self import ReducerConfig
from orion.temporal_self.catchup import EPISODE_KINDS

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
SQL = ROOT / "services/orion-sql-db"
HOUR, MINUTE = timedelta(hours=1), timedelta(minutes=1)
TZ = "America/Denver"
# What orion-prediction's menu and settler read, and no migration makes. The rest comes from the migrations.
ALSO_READ = """
CREATE TABLE chat_message (id text, session_id text, correlation_id text, role text, timestamp timestamptz);
CREATE TABLE episode_memory_referent (memory_id uuid, referent_key text);
CREATE TABLE world_pulse_read_seed (seed_id text PRIMARY KEY, request_id text, trace_id text, title text, created_at timestamptz);
CREATE TABLE harness_turn_trace (correlation_id text, run_artifact jsonb);
CREATE TABLE prediction_reachable_forecast (origin timestamptz, p real);
CREATE TABLE vision_scene_inventory (stream_id text, observed_at timestamptz);
CREATE TABLE equilibrium_service_transitions (service text, transitioned_at timestamptz, to_status text, down_since_ts timestamptz);
ALTER TABLE grammar_acts ADD COLUMN signal_id text, ADD COLUMN horizon_at timestamptz, ADD COLUMN outcome_source text;
ALTER TABLE episode_memory ADD COLUMN invalid_at timestamptz;
"""
OLDER = ("manual_migration_walkway_camera_v1.sql", "manual_migration_prediction_turn_self_bet_v1.sql", "manual_migration_curiosity_finding_bet_v1.sql")
STORED_TIMES = {"understanding_version": ("created_at",), "understanding_claim": ("created_at",), "understanding_miss": ("created_at",),
                "mind_expectation": ("opened_at", "deadline", "placed_at"), "mind_expectation_result": ("settled_at",),
                "temporal_self_event": ("occurred_at", "ingested_at"), "chat_message": ("timestamp",)}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


async def make_world(pool) -> None:
    async with pool.connection() as conn:
        await fdb.create_schema(conn)
        for sql in (ALSO_READ, READ_TABLES.replace("CREATE TABLE ", "CREATE TABLE IF NOT EXISTS "), *((SQL / name).read_text() for name in OLDER),
                    MIGRATION.read_text(), POOL_MIGRATION.read_text(), *(m.read_text() for m in LATER_MIGRATIONS)):
            await conn.execute(sql, prepare=False)


async def pass_time(pool, delta: timedelta) -> None:
    """In one transaction: orion-prediction's settler runs meanwhile, and must not see a guess moved back and her messages not yet."""
    async with pool.connection() as conn, conn.transaction():
        for table, columns in STORED_TIMES.items():
            await conn.execute(f"UPDATE {table} SET {', '.join(f'{c} = {c} - %s' for c in columns)}", (delta,) * len(columns))


async def juniper_wrote(pool, name, at, message=None) -> None:
    await rows(pool, "INSERT INTO chat_message VALUES (%s, 's', %s, 'user', %s) RETURNING id", (name, name, at))
    if message:
        await rows(pool, "INSERT INTO chat_history_log (id, correlation_id, session_id, source, prompt, response, created_at) VALUES "
                         "(%s, %s, 's', 'hub', %s, 'I will listen for it.', %s) RETURNING id", (name, name, message, at.replace(tzinfo=None)))


class Prediction:
    """orion-prediction in its own process."""

    def __init__(self, schema: str):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        dsn = f"{DSN}{'&' if '?' in DSN else '?'}options={quote(f'-csearch_path={schema}')}"
        self.process = subprocess.Popen(
            [sys.executable, str(TESTS / "prediction_server.py"), str(self.port), dsn], cwd=ROOT / "services/orion-prediction",
            env={**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'services/orion-prediction'}", "ORION_BUS_URL": "redis://127.0.0.1:1/0",
                 "ORION_BUS_ENABLED": "false", "POSTGRES_URI": DSN}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    async def ready(self) -> None:
        async with httpx.AsyncClient() as client:
            for _ in range(300):
                assert self.process.poll() is None, self.process.stdout.read()[-2000:]
                try:
                    if (await client.get(f"{self.url}/openapi.json")).status_code == 200:
                        return
                except httpx.TransportError:
                    await asyncio.sleep(0.1)
        raise AssertionError("orion-prediction did not start in 30 s")

    def stop(self) -> None:
        self.process.kill()
        self.process.communicate()


class Orion(Model):
    """The model. A guess prompt gets "much more" for Juniper's next message, but only when it holds the picture."""

    async def __call__(self, verb, metadata, route, **kwargs):
        if verb == "mind_expecting_v1":
            prompt = metadata["expecting_prompt"]
            things = re.findall(r"^(X\d+) (.*)$", prompt, re.M)
            sure = "What I understand" in prompt and not self.changed
            self.answers = [{"guesses": [{"thing": x, "why": "She waits for me, so much more likely." if hers else "Nothing, so as likely as usual.",
                                          "claims": ["P1"] if hers else [], "word": "much more" if hers else "as usual"}
                                         for x, text in things for hers in [sure and "writes to me within 3 hours" in text]]}]
        elif "M1 (from P1)" in metadata["understanding_prompt"]:
            result = "E" + metadata["understanding_prompt"].split("This result is E")[1].split(".")[0]
            self.changed = True
            self.answers = [{"claims": [claim("Juniper writes when she has time, and the fan can wait.", result, replaces="P1")],
                             "answers": [{"miss": "M1", "why": "She did not wait for it.", "answer": "changed"}]}]
        return await super().__call__(verb, metadata, route, **kwargs)

    changed = False


def test_a_picture_a_guess_a_miss_and_an_answer():
    async def scenario(pool, saver, store):
        await make_world(pool)
        start = now_utc()
        for day in range(1, 31, 2):  # she writes in this window on every other day
            await juniper_wrote(pool, f"m{day}", start - timedelta(days=day) + 1.5 * HOUR)
        await juniper_wrote(pool, "t1", start - 45 * MINUTE, "Can you listen to the fan tonight?")
        [where] = await rows(pool, "SELECT current_schema() AS name")
        chronicle = Chronicler(store=ChronicleStore(pool), reader=SourceReader(pool, TZ), now=now_utc,
                               cfg=ChronicleConfig(reducer=ReducerConfig(tz_name=TZ), read_lag_sec=0.0, backfill_days=1))

        async def chronicle_writes(event: str) -> dict:
            for _ in range(50):
                out = await chronicle.step()
                assert out["error"] is None, out["error"]
                if found := await rows(pool, "SELECT * FROM temporal_self_event WHERE event_id = %s", (event,)):
                    return found[0]
            raise AssertionError(f"the chronicle never wrote {event}")

        model = Orion({"claims": [claim("Juniper waits for me to say how the fan sounds.")]})
        rt = runtime(pool, saver, store, gpu=await InProcessPool().boot())
        presence = lambda: {"presence": "present", "since": now_utc().isoformat(), "as_of": now_utc().isoformat(), "tick_sec": 60, "epoch": "e"}  # noqa: E731
        redis = lambda: Redis(**{"orion:prime:state": json.dumps(PRIME_STATE), PRIME_PRESENCE_KEY: json.dumps(presence())})  # noqa: E731
        rt.runner._bus = type("Bus", (), {"redis": redis()})()
        rt.runner._call_verb_reply = model
        poller = UnderstandingPoller(pool, redis, rt.submit)
        prediction = Prediction(where["name"])

        async def poll_and_run(kind: str) -> dict:
            tick = await poller.tick()
            assert tick.decision == "submitted", tick
            assert (await drive_until_terminal(rt, store, tick.run_id))["terminal"] == "completed"
            [run] = await rows(pool, "SELECT request FROM durable_admission_runs WHERE run_id = %s", (tick.run_id,))
            assert run["request"]["brief"]["trigger_kind"] == kind
            return {"run_id": tick.run_id, "trigger_ref": tick.trigger_ref}

        try:
            await prediction.ready()
            assert isinstance(rt.expecting_client, PredictionClient)
            rt.settings.physiology_prediction_url = prediction.url

            # 1. The picture, and the guess it leads to.
            assert (await chronicle_writes("chat_turn:t1"))["payload_json"]["speaker"] == "juniper"
            await pass_time(pool, 2 * MINUTE)
            first = await poll_and_run("chat_turn")
            [old] = await rows(pool, "SELECT * FROM understanding_claim")
            placed = await rows(pool, "SELECT * FROM mind_expectation ORDER BY with_picture")
            assert [(p["run_id"], p["item_key"], p["with_picture"], p["word"], p["root_claim_ids"]) for p in placed] == [
                (first["run_id"], "juniper_3h", False, "as usual", []), (first["run_id"], "juniper_3h", True, "much more", [old["claim_id"]])]
            guess = placed[1]
            assert guess["usual_kind"] == "quiet" and 0.4 < guess["usual"] < 0.6 and guess["stated"] > 0.75
            assert [c.verb for c in model.calls] == ["mind_understanding_v1", "mind_expecting_v1", "mind_expecting_v1"]

            # 2. She does not write. The settler says so once the wait for a late message is over, not before.
            await pass_time(pool, 7 * HOUR)
            await asyncio.sleep(0.6)
            assert await rows(pool, "SELECT 1 FROM mind_expectation_result") == [] and (await poller.tick()).decision == "nothing_new"
            await pass_time(pool, 2 * HOUR)
            for _ in range(100):
                results = await rows(pool, "SELECT * FROM mind_expectation_result r JOIN mind_expectation e USING (expectation_id) ORDER BY with_picture")
                if len(results) == 2:  # they are written one by one
                    break
                await asyncio.sleep(0.1)
            assert len(results) == 2, "the settler did not write both results within 10 seconds"
            assert [r["result"] for r in results] == ["did_not_happen"] * 2 and results[0]["weight"] == 0 and results[1]["weight"] < -0.5

            # 3. The result reaches the timeline, and with it Prime's catch-up and hunger.
            name = f"expectation_result:{guess['expectation_id']}"
            assert (await poller.tick()).decision == "nothing_new", "the run waits until the result can be cited"
            event = await chronicle_writes(name)
            assert event["verdict"] == "did_not_happen" and event["surprise_nats"] == pytest.approx(results[1]["surprise_nats"])
            [n] = await rows(pool, "SELECT count(*) AS n FROM temporal_self_event WHERE source_kind = 'expectation_result'")
            assert n["n"] == 1, "the guess without the picture is no event"
            await pass_time(pool, 2 * MINUTE)
            experience = ExperienceStore(pool)
            caught, _ = await experience.catchup_rows(lo=now_utc() - 24 * HOUR, as_of=now_utc(), kinds=EPISODE_KINDS)
            assert name in {r["event_id"] for r in caught}
            hungry, _, _, _ = await experience.hunger_inputs(lo=now_utc() - 24 * HOUR, as_of=now_utc(), own_kinds=["prime_thought"], bar=1.0,
                                                             outcome_kinds=OUTCOME_SURPRISAL_KINDS, juniper_lo=now_utc() - 24 * HOUR)
            assert [r["event_id"] for r in hungry] == [name]

            # 4. The miss starts a run by itself, stands in its prompt beside its claim, and is answered.
            second = await poll_and_run("expectation_miss")
            assert second["trigger_ref"] == f"expectation:{guess['expectation_id']}"
            prompt = next(c.prompt for c in model.calls[3:] if c.verb == "mind_understanding_v1")
            assert "M1 (from P1) I expected" in prompt and "Juniper writes to me within 3 hours" in prompt and "It did not happen. This result is E" in prompt
            [new] = await rows(pool, "SELECT * FROM understanding_claim WHERE claim_id <> %s", (old["claim_id"],))
            assert new["carried_from_claim_id"] == old["claim_id"] and [c["event_id"] for c in new["citations_json"]] == [name]
            [answer] = await rows(pool, "SELECT * FROM understanding_miss_answer")
            assert (answer["answer"], answer["expectation_id"], answer["root_claim_id"], answer["new_claim_id"], answer["run_id"]) == (
                "changed", guess["expectation_id"], old["claim_id"], new["claim_id"], second["run_id"])
            assert answer["record_before"] == pytest.approx(results[1]["weight"], abs=1e-6)
            assert (await poller.tick()).decision == "nothing_new", "one miss, one run"
        finally:
            prediction.stop()
            await rt.close()

    asyncio.run(with_database(scenario))


def test_one_silence_feeds_hunger_once_however_many_guesses_it_answers():
    """"Within 3 hours", "within 12 hours" and the act "she replies to my message" are all wrong for one reason: she did not write."""
    async def scenario(pool, saver, store):
        await make_world(pool)
        now = now_utc()
        start = now - 20 * HOUR

        async def guess(name, opened, hours, settled, *, result="did_not_happen", family="juniper_message", nats=3.0):
            await rows(pool, """INSERT INTO mind_expectation (expectation_id, version_id, run_id, with_picture, claim_ids, root_claim_ids, item_key, family,
                item_text, usual, usual_n, usual_kind, opened_at, deadline, act_id, orion_can_cause, word, stated, why, placed_at)
                VALUES (%s, 'v', %s, true, '{}', '{}', %s, %s, 'Juniper writes to me', 0.86, 28, 'quiet', %s, %s, NULL, false, 'much more', 0.96, 'w', %s)
                RETURNING 1""", (name, name, name, family, opened, opened + hours * HOUR, opened))
            await rows(pool, "INSERT INTO mind_expectation_result (expectation_id, result, surprise_nats, weight, settled_at) VALUES (%s, %s, %s, -1, %s) "
                             "RETURNING 1", (name, result, nats, settled))

        await guess("exp_3h", start, 3, now - 9 * HOUR)
        await guess("exp_12h", start, 12, now - 3 * HOUR)
        await guess("exp_wrote", start, 12, now - 3 * HOUR + MINUTE, result="happened")  # another result is another surprise
        await guess("exp_street", start, 12, now - 3 * HOUR, family="street_event")
        await guess("exp_small", start - 60 * HOUR, 3, now - 10 * HOUR, nats=1.0)  # too small to be told, so it hides nothing
        await guess("exp_later", start - 60 * HOUR, 12, now - 8 * HOUR)
        await guess("exp_act", start - 40 * HOUR, 3, now - 7 * HOUR)
        async with pool.connection() as conn:
            await conn.execute("ALTER TABLE grammar_acts ADD COLUMN IF NOT EXISTS surprise_nats double precision, ADD COLUMN IF NOT EXISTS surprise_kind text")
        await rows(pool, """INSERT INTO grammar_acts (act_id, actor, verb, signal_id, opened_at, horizon_at, closed_at, outcome_value, surprise_nats, surprise_kind)
            VALUES ('a1', 'hub.outreach', 'say', 'juniper_replied', %s, %s, %s, 0, 3.0, 'surprisal') RETURNING 1""",
                   (start - 41 * HOUR, start - 36 * HOUR, start - 36 * HOUR))
        chronicle = Chronicler(store=ChronicleStore(pool), reader=SourceReader(pool, TZ), now=now_utc,
                               cfg=ChronicleConfig(reducer=ReducerConfig(tz_name=TZ), read_lag_sec=0.0, backfill_days=1))
        for _ in range(80):
            assert (out := await chronicle.step())["error"] is None, out["error"]
            got = {r["event_id"].split(":")[1]: r["surprise_nats"] for r in
                   await rows(pool, "SELECT event_id, surprise_nats FROM temporal_self_event WHERE source_kind = 'expectation_result'")}
            if len(got) == 7:
                break
        assert got == {"exp_3h": 3.0, "exp_12h": None, "exp_wrote": 3.0, "exp_street": 3.0, "exp_small": 1.0, "exp_later": 3.0, "exp_act": None}

    asyncio.run(with_database(scenario))
