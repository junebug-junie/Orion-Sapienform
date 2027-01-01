"""What can be read of the standing picture, the alerts, the switch, and that the shadow touches nothing else.
Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import json
import re
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN
from test_understanding_grade_postgres import CLAIM, HOUR, Judge, go, grader, world
from understanding_world import MINUTE, Redis, add_event, add_turn, make_tables, now_utc, rows

from app.understanding_health import UnderstandingHealth
from app.understanding_shadow import UnderstandingShadow, build_understanding_router, grades, latest
from app.understanding_store import record_skip, version_id_for
from orion.schemas.presence import PRIME_PRESENCE_KEY
from orion.schemas.understanding import UnderstandingDroppedClaimV1, UnderstandingMissV1

APP = Path(__file__).resolve().parents[1] / "app"
postgres = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")


class Hub:
    def __init__(self, up=True):
        self.up, self.sent = up, []

    async def __call__(self, title, text, key):
        self.sent.append((title, text, key))
        return self.up


def health(pool, hub=None, **kwargs):
    return UnderstandingHealth(pool, lambda: Redis(), hub or Hub(), **kwargs)


@postgres
def test_the_picture_its_grade_and_the_pairs_behind_it():
    async def scenario(pool):
        await make_tables(pool)
        assert await latest(pool, now_utc()) is None and await grades(pool, "uv_none", now_utc()) is None
    go(scenario)

    async def graded(pool):
        cited = await world(pool)
        picture = await latest(pool, now_utc())
        assert picture["grade_status"] == "not_checked_yet" and [c["claim_text"] for c in picture["claims"]] == [CLAIM]
        assert picture["line"].startswith("my picture as of 20") and not picture["stale_24h"] and not picture["emptied"] and 290 < picture["age_sec"] < 400
        await grader(pool, Judge("supported")).look()
        assert (await latest(pool, now_utc()))["grade_status"] == "graded"
        shown = await grades(pool, picture["version_id"], now_utc())
        assert [p["verdict"] for p in shown["real"]] == ["supported"] and "fan noise" in shown["real"][0]["evidence"][0]
        assert [p["tier"] for p in shown["wrong"]].count("easy") == 2 and all(p["claim_text"] == CLAIM and p["evidence"] for p in shown["wrong"])
        assert not any(p["text_changed"] for p in shown["real"] + shown["wrong"]), "both hashes are of the words the judge read"
        await rows(pool, "UPDATE chat_history_log SET prompt = 'something else' WHERE id = 'now' RETURNING id")
        assert [p["text_changed"] for p in (await grades(pool, picture["version_id"], now_utc()))["real"]] == [True]

        # A later miss takes the claim out of the picture, and the version itself keeps it.
        await record_skip(pool, UnderstandingMissV1(
            miss_id="um_1", created_at=now_utc(), trigger_kind="chat_turn", trigger_ref=cited, outcome="nothing_changed", claims_before=1,
            dropped_claims=[UnderstandingDroppedClaimV1(claim_id="c0", reason="resolved")]))
        after = await latest(pool, now_utc())
        assert after["claims"] == [] and after["emptied"] and after["last_looked_at"] > after["created_at"]
        assert len((await grades(pool, picture["version_id"], now_utc()))["real"]) == 1
    go(graded)


@postgres
def test_the_report_and_its_alerts_from_stored_rows():
    async def scenario(pool):
        cited = await world(pool)
        await grader(pool, Judge()).look()
        await add_event(pool, "dream_day:1", "dream_day", label=" ", at=now_utc())
        await add_event(pool, "presence_transition:1", "presence_transition", at=now_utc(), payload_json={"from_state": None, "to_state": "home"})
        await record_skip(pool, UnderstandingMissV1(
            miss_id="um_1", created_at=now_utc(), trigger_kind="chat_turn", trigger_ref=cited, outcome="nothing_changed", claims_before=6,
            dropped_claims=[UnderstandingDroppedClaimV1(claim_id=f"x{i}", reason="contradicted") for i in range(5)]))
        await record_skip(pool, UnderstandingMissV1(miss_id="um_2", created_at=now_utc(), trigger_kind="chat_turn", trigger_ref=cited, outcome="capped"))
        hub, clock = Hub(up=False), [now_utc()]
        h = health(pool, hub, now=lambda: clock[0])
        r = await h.report()
        assert r["status"] == "ok" and r["runs"]["outcomes"] == {"version": 1, "nothing_changed": 1, "capped": 1}
        assert r["kinds"]["chat_turn"]["cited"] == 1 and r["label_lost_by_kind"] == {"dream_day": 1}
        assert r["presence_transition"] == {"rows": 1, "state_missing": 1}
        assert r["invalidated_memories"]["state"] == "unexercised"
        assert (r["grader"]["graded_within_24h_share"], r["grader"]["wrong_pairs"]["easy"]["n"]) == (1.0, 2) and r["grader"]["underpowered"]
        assert CLAIM not in str(r)
        assert await h.check() == 0 and len(hub.sent) == 2, "the notice could not be sent"
        hub.up = True
        assert await h.check() == 2 and await h.check() == 0, "sent once"
        assert {k.rsplit(":", 1)[0] for _, _, k in hub.sent} == {"understanding:label:dream_day", "understanding:collapse"}
        # After a restart nothing is remembered here. What notify stored is not sent again, and an old notice does not count.
        async with pool.connection() as conn:
            await conn.execute("CREATE TABLE notify_requests (dedupe_key text, created_at timestamp)")
            for key, age in ((k, 3 * HOUR if "collapse" in k else 72 * HOUR) for k in {k for _, _, k in hub.sent}):
                await conn.execute("INSERT INTO notify_requests VALUES (%s, %s AT TIME ZONE 'UTC')", (key, clock[0] - age))
        again = Hub()
        assert await health(pool, again, now=lambda: clock[0]).check() == 1 and again.sent[0][2].startswith("understanding:label:dream_day")
        # A day and a message later with no new version: dark. Prime's saved presence is missing here, which reads as off.
        clock[0] += 30 * HOUR
        await rows(pool, "UPDATE temporal_self_event SET ingested_at = %s WHERE event_id = %s RETURNING event_id", (clock[0], cited))
        assert (await h.report())["status"] == "presence_off"
    go(scenario)


@postgres
def test_the_oldest_unanswered_message_makes_it_dark_however_new_the_newest_is():
    async def scenario(pool):
        await make_tables(pool)
        t = now_utc()
        on = {"presence": "present", "since": t.isoformat(), "as_of": t.isoformat(), "tick_sec": 60, "epoch": "e"}
        h = UnderstandingHealth(pool, lambda: Redis(**{PRIME_PRESENCE_KEY: json.dumps(on)}), Hub(), now=lambda: t)
        h.up_since = t - 48 * HOUR
        await add_turn(pool, "new", at=t - MINUTE)
        assert (await h.report())["status"] == "waiting"
        await add_turn(pool, "old", at=t - 8 * HOUR)
        assert (await h.report())["status"] == "dark"
        miss = dict(created_at=t - 2 * MINUTE, trigger_kind="chat_turn", trigger_ref="x", outcome="no_valid_claims", claims_before=1)
        await record_skip(pool, UnderstandingMissV1(miss_id="refused", **miss))
        assert (await h.report())["status"] == "dark", "it found nothing and ended nothing"
        ended = [UnderstandingDroppedClaimV1(claim_id="c", reason="resolved")]
        await record_skip(pool, UnderstandingMissV1(miss_id="one_of_three", **{**miss, "claims_before": 3}, dropped_claims=ended))
        assert (await h.report())["status"] == "dark", "two claims still stand, so the picture is not empty"
        await record_skip(pool, UnderstandingMissV1(miss_id="ended", **miss, dropped_claims=ended))
        assert (await h.report())["status"] == "emptied"
    go(scenario)


@postgres
def test_prime_back_after_hours_off_is_not_dark_before_a_run_had_its_chance():
    async def scenario(pool):
        await make_tables(pool)
        t = now_utc()

        async def status(back_min_ago):
            back = t - back_min_ago * MINUTE
            event = {"event_id": "p1", "epoch": "e", "seq": 1, "at": back.isoformat(), "presence": "present", "activation": "low_activity", "reason": "switched_on"}
            # ``since`` moves with every change of activation, so it cannot say when Prime came back.
            on = {"presence": "present", "since": t.isoformat(), "as_of": t.isoformat(), "tick_sec": 60, "epoch": "e", "recent": [event]}
            h = UnderstandingHealth(pool, lambda: Redis(**{PRIME_PRESENCE_KEY: json.dumps(on)}), Hub(), now=lambda: t)
            h.up_since = t - 48 * HOUR
            return (await h.report())["status"]

        async def run_row(run_id, terminal, at):
            await rows(pool, "INSERT INTO durable_admission_runs (run_id, request, terminal, created_at, updated_at) "
                             "VALUES (%s, '{}', %s, %s, %s) RETURNING run_id", (run_id, terminal, at, at))

        await run_row("mind-understanding-before", "completed", t - 40 * HOUR)
        await add_turn(pool, "old", at=t - 8 * HOUR)
        assert await status(2) == "waiting" and await status(20) == "dark"
        await run_row("mind-understanding-x", None, t - 15 * MINUTE)
        assert await status(20) == "waiting", "its first run is on its way"
        await rows(pool, "UPDATE durable_admission_runs SET created_at = %s WHERE run_id = 'mind-understanding-x' RETURNING run_id", (t - 7 * HOUR,))
        assert await status(20) == "dark", "that run is past its deadline"
        await run_row("mind-understanding-y", None, t - MINUTE)
        await run_row("mind-understanding-z", "failed", t - 30 * MINUTE)
        assert await status(2) == await status(20) == "waiting", "that one ended before Prime was off"
        assert await status(40) == "dark", "a run was tried since and gave no picture"
    go(scenario)


def test_checks_that_keep_failing_are_told_once():
    async def scenario():
        hub = Hub()
        h = health(None, hub)
        for sent in (0, 0, 1, 1):
            await h.check_failed(RuntimeError("relation does not exist"))
            assert len(hub.sent) == sent
        assert "relation does not exist" in hub.sent[0][1]
    asyncio.run(scenario())


@postgres
def test_a_let_go_concern_and_a_taken_back_memory_are_followed():
    async def scenario(pool):
        await world(pool, runs=3)
        memory = "00000000-0000-4000-8000-000000000001"
        t = now_utc()
        await rows(pool, "INSERT INTO episode_memory VALUES (%s, 'The fan was replaced.', %s) RETURNING memory_id", (memory, t + MINUTE))
        await add_event(pool, f"memory_episode:{memory}", "memory_episode", at=t - 4 * HOUR)
        ids = [version_id_for(f"r{i}") for i in range(3)]
        cite = '[{"event_id": "memory_episode:%s", "source_kind": "memory_episode", "occurred_at": "%s", "label": "x"}]' % (memory, t.isoformat())
        for i, (concern, at) in enumerate([(None, t - 50 * HOUR), ("k", t - 48 * HOUR), ("k", t - HOUR)]):
            await rows(pool, "UPDATE understanding_claim SET carried_from_claim_id = %s, released_concern_id = %s, created_at = %s, citations_json = %s"
                             " WHERE version_id = %s RETURNING claim_id", (f"c{i - 1}" if i else None, concern, at, cite, ids[i]))
        r = await health(pool).report(days=14)
        assert r["released_concerns"]["share"] == 1.0
        [one] = r["released_concerns"]["each"]
        assert (one["claim_id"], one["days_since_let_go"], one["new_events_since"]) == ("c2", 2.0, 1), "since c1, not since c2"
        assert (r["invalidated_memories"]["state"], r["invalidated_memories"]["still_in_the_picture"]) == ("clean", 1)
        await rows(pool, "UPDATE episode_memory SET invalid_at = %s RETURNING memory_id", (t - 2 * HOUR,))
        assert (await health(pool).report())["invalidated_memories"]["state"] == "failing"
    go(scenario)


def test_the_switch_stops_every_loop_and_the_routes_say_so(monkeypatch):
    async def scenario():
        async def never(*a, **k):
            raise AssertionError("not reached")

        class Pool:
            def connection(self):
                raise ConnectionError("no database")
        shadow, stop = UnderstandingShadow(pool=Pool(), redis_getter=Redis, submit=never, judge=never, notify=never), asyncio.Event()
        shadow.start(stop)
        await asyncio.sleep(0.05)
        loops = shadow.loops()
        assert loops["running"] == 3 and all("no database" in str(e) for e in (loops["poller"], loops["grader"], loops["health_error"]))
        await shadow.close()
        assert shadow.loops()["running"] == 0
    asyncio.run(scenario())

    app = FastAPI()
    app.include_router(build_understanding_router(lambda: None))
    client = TestClient(app)
    assert [client.get(f"/understanding/{p}").status_code for p in ("latest", "health", "grades/uv_1")] == [503] * 3
    # main builds the shadow in one place, behind the switch.
    main = (APP / "main.py").read_text()
    assert main.count("UnderstandingShadow(") == 1
    assert re.search(r"if _settings\.understanding_shadow_enabled:\n +from app\.understanding_shadow import", main)


def test_a_grade_is_admitted_as_system_beside_a_background_run():
    """What the gateway asks the pool for on route understanding_judge. At background it could not use the gaps of gpu1's hold."""
    from pool_fixture import InProcessPool
    from orion.schemas.gpu_pool import GpuLeaseRequestV1

    async def scenario():
        pool = await InProcessPool().boot()
        route = pool.cfg.routes["understanding_judge"]
        reply = await pool.dispatch(GpuLeaseRequestV1(verb="acquire", work_class=route.work_class, holder="cortex-exec", priority=route.priority,
                                                      route="understanding_judge", turn_correlation_id="a-grade"))
        lease = await pool.lease(reply.lease_id)
        assert (lease["priority"], lease["work_class"]) == ("system", "understanding_judge")
    asyncio.run(scenario())


def test_the_switch_is_in_every_place_that_sets_it():
    service = APP.parent
    from app.settings import Settings

    assert Settings.model_fields["understanding_shadow_enabled"].alias == "UNDERSTANDING_SHADOW_ENABLED"
    assert "\nUNDERSTANDING_SHADOW_ENABLED=true\n" in (service / ".env_example").read_text()
    assert "UNDERSTANDING_SHADOW_ENABLED=${UNDERSTANDING_SHADOW_ENABLED:-true}" in (service / "docker-compose.yml").read_text()
    assert Settings.model_fields["understanding_expecting_enabled"].default is True
    assert "\nUNDERSTANDING_EXPECTING_ENABLED=true\n" in (service / ".env_example").read_text()
    assert "UNDERSTANDING_EXPECTING_ENABLED=${UNDERSTANDING_EXPECTING_ENABLED:-true}" in (service / "docker-compose.yml").read_text()


def test_the_shadow_writes_only_its_own_tables():
    """The five of Step 1a, and the one of reply outcomes (off by default). No event, no use, no act. The one file that hands the picture on is
    apart, and does nothing with its switch off."""
    desk = APP / "understanding_picture.py"
    own = sorted(p for p in APP.glob("understanding_*.py") if p != desk)
    assert len(own) == 7
    assert set(re.findall(r"(?:INSERT INTO|UPDATE|DELETE FROM)\s+(\w+)", desk.read_text())) == {"prime_picture_arm", "intent_head_start"}
    written = {t for p in own for t in re.findall(r"(?:INSERT INTO|UPDATE|DELETE FROM)\s+(\{?\w+)", p.read_text())}
    assert written == {"{table", "understanding_reply"}, "only the two _insert helpers and the reply loop build a write"
    tables = {t for p in own for t in re.findall(r"_insert\(\"(\w+)\"", p.read_text())}
    assert tables == {f"understanding_{t}" for t in ("version", "claim", "miss", "version_grade", "grader_check")}
    # Expecting's own parts: they read the claims to guess from them, and write one table more (test_expecting_postgres.py).
    expecting = {"expecting_store.py", "expecting_health.py"}
    readers = {p.name for p in APP.glob("*.py") if re.search(r"understanding_(version|claim|miss)\b", p.read_text())}
    # temporal_self_sources reads the versions as experiences, a kind main leaves out while the switch is off. pursuit_store looks whether the
    # claim a pursuit is about is there (Join 6, part 6c).
    # way_round_store finds which ids are one claim, for a seat in the now (off by default). It shows no claim, and Prime cannot ask by one.
    links = "way_round_store.py"
    assert readers <= {p.name for p in own} | expecting | {desk.name, "temporal_self_sources.py", "main.py", "pursuit_store.py", links}, readers
    assert not re.search(r"INSERT INTO|UPDATE |DELETE FROM", (APP / links).read_text())
    writes = {t for name in expecting for t in re.findall(r"(?:INSERT INTO|UPDATE|DELETE FROM)\s+(\{?\w+)", (APP / name).read_text())}
    assert writes == {"understanding_miss_answer"}
    assert "publish" not in "".join(p.read_text() for p in own if p.name != "understanding_grade.py")
