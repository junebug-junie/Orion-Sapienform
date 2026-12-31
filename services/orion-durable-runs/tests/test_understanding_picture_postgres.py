"""The standing picture on its way to Prime and to Intent (Understanding Steps 1b and 2): who gets it, who does not, what is
stored, and that with both switches off nothing is. Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from datetime import timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, InProcessPool, with_database
from test_understanding_grade_postgres import CLAIM, HOUR, Judge, go, grader, world
from test_understanding_run_postgres import boot, run
from understanding_world import MINUTE, ROOT, Model, add_turn, claim, counts, make_tables, now_utc, rows

from app import understanding_picture as desk_mod
from app.settings import Settings
from app.temporal_self_sources import SourceReader
from app.understanding_picture import PictureDesk, attention_test_open, build_picture_router, reaches_prime
from app.understanding_shadow import latest
from app.understanding_store import record_skip
from orion.prime.choice import ShownConcern, option_key
from orion.sql_migration_drift import auto_apply_refusals, parse_required_by
from orion.understanding.picture import PICTURE_HEADER
from orion.schemas.understanding import (
    IntentHeadStartV1, PrimePictureReadV1, UnderstandingDroppedClaimV1, UnderstandingMissV1, UnderstandingPictureReadV1,
)

postgres = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
SQL = ROOT / "services/orion-sql-db"
ON = SimpleNamespace(understanding_reaches_prime_enabled=True, understanding_prime_holdback_fraction=0.3, understanding_refused_share_max=0.5)
OFF = SimpleNamespace(understanding_reaches_prime_enabled=False)


async def apply(pool, *names):
    async with pool.connection() as conn:
        for name in names:
            await conn.execute((SQL / f"manual_migration_{name}.sql").read_text().replace("CONCURRENTLY ", ""), prepare=False)


async def reaching(pool, **kw):
    """world(), with the version stored after the new columns exist."""
    await make_tables(pool)
    await apply(pool, "understanding_reaches_prime_v1")
    import test_understanding_grade_postgres as g

    async def made(_pool):
        return None

    real, g.make_tables = g.make_tables, made
    try:
        return await world(pool, **kw)
    finally:
        g.make_tables = real


def desk(pool, settings=ON, *, test_open=False, draw=0.9, **kw):
    return PictureDesk(pool, settings, test_open=lambda: test_open, draw=lambda: draw, **kw)


async def experiences(pool, *, exclude=()):
    reader = SourceReader(pool, "America/Denver", exclude_kinds=exclude)
    t = now_utc()
    return (await reader.read(t - HOUR, t + HOUR, ticks=False, kinds={"understanding_version"}))[1]


def test_switch_ships_on_and_the_open_test_holds_the_picture_back():
    assert Settings.model_fields["understanding_reaches_prime_enabled"].default is True
    env = (ROOT / "services/orion-durable-runs/.env_example").read_text()
    assert "UNDERSTANDING_REACHES_PRIME_ENABLED=true" in env
    said = json.loads((ROOT / "config/attention_win_test.json").read_text())["open"]
    assert attention_test_open() is said
    assert reaches_prime(ON) is (not said) and reaches_prime(OFF) is False


def test_a_test_file_that_cannot_be_read_counts_as_open(monkeypatch, tmp_path):
    from orion.prime import reads

    monkeypatch.setattr(reads, "TEST_FILE", tmp_path / "gone.json")
    assert attention_test_open() is True and reaches_prime(ON) is False


def test_the_post_pull_step_may_apply_the_migration_by_itself():
    text = (SQL / "manual_migration_understanding_reaches_prime_v1.sql").read_text()
    assert auto_apply_refusals(text, {"understanding_version", "understanding_claim"}) == []
    assert "orion-durable-runs" in str(parse_required_by(text))


@postgres
def test_prime_gets_the_picture_or_its_place_in_the_other_group(caplog):
    async def scenario(pool):
        await reaching(pool)
        shown = await desk(pool).for_prime("prime_thought:a")
        assert shown.offered and CLAIM in shown.text and shown.text.startswith("Your picture as of 20") and "not checked yet" in shown.text
        held = await desk(pool, draw=0.1).for_prime("prime_thought:b")
        assert held.offered and held.text is None and held.reason is None
        # A turn's own tools can reach the route, and thought ids are in the block it reads: a second answer tells nothing, for either group.
        for known in ("prime_thought:a", "prime_thought:b"):
            assert (await desk(pool).for_prime(known)) == PrimePictureReadV1(offered=False, reason="already_asked")
        got = {r["thought_id"]: r for r in await rows(pool, "SELECT * FROM prime_picture_arm")}
        assert {k: r["arm"] for k, r in got.items()} == {"prime_thought:a": "shown", "prime_thought:b": "held_back"}
        [version] = await rows(pool, "SELECT version_id FROM understanding_version")
        assert {r["version_id"] for r in got.values()} == {version["version_id"]} and all(r["picture_age_sec"] > 0 for r in got.values())
        assert "held" not in caplog.text and "arm" not in caplog.text
    with caplog.at_level(logging.DEBUG, logger="orion-durable-runs"):
        go(scenario)


@postgres
def test_the_picture_says_what_a_claim_expects_and_how_its_guesses_went(caplog):
    """Expecting's lines (orion/expecting/view.py) and the picture's are one text, for Prime and for Intent."""
    from test_expecting_postgres import in_timeline, went_wrong

    async def scenario(pool):
        await reaching(pool)
        [c] = await rows(pool, "UPDATE understanding_claim SET expects = 'The fan is looked at.', expect_by = now() + interval '5 hours' RETURNING claim_id")
        fresh = (await desk(pool).picture()).text
        assert 'expects: "The fan is looked at.", by ' in fresh and fresh.endswith("nothing it expected has been checked yet")
        await went_wrong(pool, "exp_a", c["claim_id"])
        await rows(pool, "DELETE FROM mind_expectation_result RETURNING expectation_id")
        assert "; 1 still open" in (await desk(pool).picture()).text
        await rows(pool, "DELETE FROM mind_expectation RETURNING expectation_id")
        await went_wrong(pool, "exp_a", c["claim_id"])
        await in_timeline(pool, "exp_a", now_utc())
        text = (await desk(pool).for_prime("prime_thought:a")).text
        assert "expected 1 thing, none came true" in text and "last wrong about" in text and text == (await desk(pool).picture()).text
        assert "[experience:" not in text, "a reader could not cite it: its own reads do not list it"
        off = SimpleNamespace(**vars(ON), understanding_expecting_enabled=False)
        assert "expect" not in (await desk(pool, off).picture()).text
        async with pool.connection() as conn:
            await conn.execute("ALTER TABLE mind_expectation RENAME TO gone")
        kept = await desk(pool).picture()
        assert kept.usable and CLAIM in kept.text and "expects" not in kept.text and "understanding_picture_without_record" in caplog.text
    go(scenario)


@postgres
def test_a_rewrite_that_passed_counts_for_the_breaker_and_a_kept_claim_does_not():
    from app.understanding_picture import REFUSED_SQL

    async def scenario(pool):
        await reaching(pool)
        for vid, words in (("uv_kept", "claim_text"), ("uv_changed", "'I heard the fan, and it still rattles.'")):
            await rows(pool, f"""WITH v AS (INSERT INTO understanding_version SELECT (jsonb_populate_record(v, jsonb_build_object('version_id', '{vid}', 'created_at', now()))).*
                FROM understanding_version v WHERE version_id NOT IN ('uv_kept', 'uv_changed') RETURNING 1)
                INSERT INTO understanding_claim SELECT (jsonb_populate_record(c, jsonb_build_object('version_id', '{vid}', 'claim_id', '{vid}',
                    'carried_from_claim_id', c.claim_id, 'claim_text', {words}))).* FROM understanding_claim c
                WHERE version_id NOT IN ('uv_kept', 'uv_changed') RETURNING claim_id""")
        got = await rows(pool, REFUSED_SQL.replace("SELECT v.refused", "SELECT v.version_id, v.refused").replace("UNION ALL\nSELECT", "UNION ALL\nSELECT miss_id,"), {"n": 20})
        assert {r["version_id"]: r["new_claims"] for r in got if r["version_id"] in ("uv_kept", "uv_changed")} == {"uv_kept": 0, "uv_changed": 1}
    go(scenario)


@postgres
def test_no_picture_reaches_anyone_and_no_group_is_drawn_without_a_reason_to():
    async def scenario(pool):
        await make_tables(pool)
        await apply(pool, "understanding_reaches_prime_v1")
        assert (await desk(pool).picture()).reason == "no_version"
    go(scenario)

    async def closed(pool):
        cited = await reaching(pool)
        for d, why in ((desk(pool, OFF), "switch_off"), (desk(pool, test_open=True), "attention_test_open")):
            assert (await d.for_prime("prime_thought:a")) == PrimePictureReadV1(offered=False, reason=why)
        assert (await desk(pool, test_open=True).picture()).reason == "attention_test_open", "Intent does not get it either"
        assert (await desk(pool, OFF).picture()).usable, "Intent has a switch of its own"
        # The model was refused more often than the limit.
        await record_skip(pool, UnderstandingMissV1(miss_id="um_r", created_at=now_utc(), trigger_kind="chat_turn", trigger_ref=cited,
                                                    outcome="nothing_changed", claims_before=1, refused_claims_by_reason={"restatement_only": 40}))
        assert (await desk(pool).for_prime("prime_thought:a")).reason == "refused_share_high"
        await record_skip(pool, UnderstandingMissV1(
            miss_id="um_1", created_at=now_utc(), trigger_kind="chat_turn", trigger_ref=cited, outcome="nothing_changed", claims_before=1,
            dropped_claims=[UnderstandingDroppedClaimV1(claim_id="c0", reason="resolved")]))
        assert (await desk(pool).for_prime("prime_thought:a")).reason == "emptied"
        assert await rows(pool, "SELECT * FROM prime_picture_arm") == []
    go(closed)


@postgres
def test_before_the_migration_prime_goes_without_and_everything_else_runs(caplog):
    async def scenario(pool):
        await world(pool)
        assert (await desk(pool, draw=0.1).for_prime("prime_thought:a")) == PrimePictureReadV1(offered=False, reason="group_not_stored")
        assert "UndefinedTable" in caplog.text and "held" not in caplog.text
        assert await experiences(pool) == []
        assert (await latest(pool, now_utc()))["claims"], "the shadow's own route"
    go(scenario)


@postgres
def test_a_checked_picture_marks_what_the_check_did_not_find():
    async def scenario(pool):
        await reaching(pool)
        await grader(pool, Judge("not_supported")).look()
        text = (await desk(pool).picture()).text
        assert "another model checked it" in text and "the check did not find this in its evidence" in text
        old = await desk(pool, now=lambda: now_utc() + 30 * HOUR).picture()
        assert old.usable and "more than a day old" in old.text and old.age_sec > 100_000, "handed over however old"
    go(scenario)


@postgres
def test_a_new_version_is_one_experience_with_no_claim_in_it():
    async def scenario(pool):
        await reaching(pool)
        assert await experiences(pool, exclude=("understanding_version",)) == [], "what main passes while the switch is off"
        [event] = await experiences(pool)
        assert event.label == "the first standing picture was formed: 1 claim"
        assert CLAIM not in event.model_dump_json() and "fan" not in event.model_dump_json()
        assert event.event_id == f"understanding_version:{event.payload['version_id']}" and event.payload["claims"] == 1
        # One stored before stored_at existed is not read.
        await rows(pool, "UPDATE understanding_version SET stored_at = NULL RETURNING version_id")
        assert await experiences(pool) == []
        assert "stored_at" not in await latest(pool, now_utc()), "GET /understanding/latest as before"
    go(scenario)


def test_the_chronicle_leaves_the_kind_out_unless_the_switch_may_act():
    main = (Path(desk_mod.__file__).parent / "main.py").read_text()
    assert '("understanding_version", reaches_prime(s))' in main


@postgres
@pytest.mark.parametrize("on", [False, True])
def test_a_run_counts_what_its_version_cites_only_when_the_switch_may_act(monkeypatch, on):
    monkeypatch.setattr(desk_mod, "reaches_prime", lambda settings: on)

    async def scenario(pool, saver, store):
        await make_tables(pool)
        await apply(pool, "experience_now_v1", "experience_shown_closed_v1", "experience_use_citing_act_v1")
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        other = await add_turn(pool, "t0", at=t - 40 * MINUTE, message="Is the soup recipe saved?", reply="It is.")
        rt = boot(pool, saver, store, gpu, Model({"claims": [claim()]}))
        before = await counts(pool)
        assert await run(rt, store, "mind-understanding-1", first, t - 30 * MINUTE) == "completed"
        uses, shown = await rows(pool, "SELECT * FROM experience_use"), await rows(pool, "SELECT * FROM experience_shown")
        after = await counts(pool)
        assert after["understanding_version"] == 1 and after["temporal_self_event"] == before["temporal_self_event"]
        if not on:
            assert uses == shown == []
        else:
            [version] = await rows(pool, "SELECT version_id FROM understanding_version")
            [cited] = await rows(pool, "SELECT citations_json FROM understanding_claim")
            [row] = shown
            assert set(row["event_ids"]) == {first, other} and not row["advances_cursor"] and row["closed_at"]
            assert [(u["event_id"], u["citing_organ"], u["citing_ref"]) for u in uses] == [
                (cited["citations_json"][0]["event_id"], "understanding", version["version_id"])]
        await rt.close()
    asyncio.run(with_database(scenario))


@postgres
def test_uses_that_cannot_be_stored_do_not_cost_the_version(monkeypatch, caplog):
    monkeypatch.setattr(desk_mod, "reaches_prime", lambda settings: True)

    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        rt = boot(pool, saver, store, gpu, Model({"claims": [claim()]}))
        assert await run(rt, store, "mind-understanding-1", first, t - 30 * MINUTE) == "completed"
        assert (await counts(pool))["understanding_version"] == 1 and "understanding_use_unstored" in caplog.text
        await rt.close()
    asyncio.run(with_database(scenario))


@postgres
def test_what_a_turn_did_is_stored_once():
    async def scenario(pool):
        await make_tables(pool)
        await apply(pool, "understanding_reaches_prime_v1")
        d = desk(pool)
        rec = IntentHeadStartV1(correlation_id="t1", at=now_utc(), outcome="fallback", reason="no_version", gather_ms=12.0, mind_ms=60000.0)
        assert await d.store_intent(rec) is True and await d.store_intent(rec) is False
        [row] = await rows(pool, "SELECT * FROM intent_head_start")
        assert (row["outcome"], row["reason"], row["mind_ms"]) == ("fallback", "no_version", 60000.0)
    go(scenario)


@postgres
def test_the_holdback_report_reads_what_the_two_groups_chose():
    import importlib.util

    spec = importlib.util.spec_from_file_location("holdback", ROOT / "scripts/analysis/prime_picture_holdback.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)

    async def scenario(pool):
        await reaching(pool)
        await apply(pool, "personality_graph_v1", "personality_choice_v1", "prime_thought_attention_v1", "prime_thought_attention_reads_v1", "prime_thought_attention_wants_v1")
        await rows(pool, "UPDATE understanding_claim SET concern_id = 'aaa' RETURNING claim_id")
        a, b = (option_key(ShownConcern(concern_id=c, text=c, family=f), {}) for c, f in (("aaa", "hub.world_pulse_read"), ("bbb", None)))
        assert a != "aaa" and b == "bbb", "a real key names the family too"
        # The last thought was drawn, but the answer came too late to be read.
        for i, (draw, picked, other, late) in enumerate([(0.9, a, b, False), (0.9, b, a, False), (0.1, b, a, False), (0.9, a, b, True)]):
            await desk(pool, draw=draw).for_prime(f"prime_thought:{i}")
            await rows(pool, """INSERT INTO prime_thought_attention (thought_id, thought_at, line_absent, prime_reads)
                VALUES (%s, now(), 'x', %s) RETURNING thought_id""", (f"prime_thought:{i}", ["YOUR LAST READING"] + ([] if late else [PICTURE_HEADER])))
            await rows(pool, """INSERT INTO personality_choice (choice_id, occurred_at, lane, written_by, chosen, alternatives, declined_all)
                VALUES (%s, now(), 'prime', 'bus', jsonb_build_object('key', %s::text), jsonb_build_array(jsonb_build_object('key', %s::text)), false)
                RETURNING choice_id""", (f"prime:prime_thought:{i}", picked, other))
        got = report.readout(await rows(pool, report.SQL, {"header": PICTURE_HEADER}), per_group=1)
        assert got["could_tell"] == {"shown": 2, "held_back": 1}
        said = got["picked_a_concern_the_picture_names"]
        assert (said["shown"], said["held_back"], said["differs"]) == (0.5, 0.0, False)
        # What Orion can count: the late one never read the section, and no group is in it.
        [far] = await rows(pool, report.PROGRESS_SQL.format(header=PICTURE_HEADER))
        said = report.progress([{**r, "named": report.shown_concerns(r)} for r in far["coalesce"]])
        assert "in the comparison: 3, both" in said and "About 3 of them can tell" in said
        [days] = await rows(pool, report.OFFERED_SQL.format(header=PICTURE_HEADER, days=7))
        assert sum(d["offered"] for d in days["coalesce"]) == 3 and "3 of 4" in report.offered_text(days["coalesce"])
    go(scenario)


@postgres
def test_a_thought_with_no_mark_to_hold_it_back_is_found_from_the_turn_record():
    import importlib.util

    spec = importlib.util.spec_from_file_location("holdback", ROOT / "scripts/analysis/prime_picture_holdback.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)

    async def scenario(pool):
        await apply(pool, "personality_graph_v1", "personality_choice_v1", "prime_thought_attention_v1", "prime_thought_attention_reads_v1", "prime_thought_attention_wants_v1")
        async with pool.connection() as conn:
            await conn.execute("""CREATE TABLE cockpit_turn_sighting (correlation_id varchar, seq int, ts timestamp, stage varchar, status varchar,
                raw jsonb, PRIMARY KEY (correlation_id, seq))""")
        start = (now_utc() - 3 * HOUR).replace(tzinfo=None)

        async def turn(corr, at, *steps, hers=True):
            raw = json.dumps({"mode": "x", "surface_context": {"surface": "hub_desktop"}} if hers else {"mode": "x"})
            for seq, (sec, stage, status) in enumerate([(0, "ingress", "ok"), *steps]):
                await rows(pool, "INSERT INTO cockpit_turn_sighting VALUES (%s, %s, %s, %s, %s, %s) RETURNING seq",
                           (corr, seq, at + timedelta(seconds=sec), stage, status, raw if seq == 0 else "{}"))

        whole = ((5, "thought_rpc", "started"), (65, "thought_rpc", "ok"), (300, "finalize", "ok"))
        await turn("hers", start, *whole)
        await turn("orions", start + timedelta(minutes=20), *whole, hers=False)
        await turn("no-end", start + timedelta(minutes=40), (5, "thought_rpc", "started"))
        for name, minute, sec in (("before", 0, -5), ("just-asked", 0, 2), ("waiting", 0, 30), ("gave-way", 0, 31), ("writing", 0, 120), ("after", 0, 400), ("orions-own", 20, 30),
                                  ("no-end-soon", 40, 500), ("no-end-late", 40, 1000)):
            await rows(pool, """INSERT INTO prime_thought_attention (thought_id, thought_at, line_absent, prime_reads) VALUES (%s, %s, 'x', %s)
                RETURNING thought_id""", (name, (start + timedelta(minutes=minute, seconds=sec)).replace(tzinfo=timezone.utc),
                                          [PICTURE_HEADER] if name == "waiting" else None))
            if name != "gave-way":  # Prime yielded: no choice, so it was never in the comparison
                await rows(pool, """INSERT INTO personality_choice (choice_id, occurred_at, lane, written_by, alternatives, declined_all)
                    VALUES (%s, now(), 'prime', 'bus', '[]', true) RETURNING choice_id""", (f"prime:{name}",))
        [got] = await rows(pool, report.mid_turn_sql(now_utc() - timedelta(days=7), now_utc()), None)
        assert {r["thought_id"]: (r["waiting"], r["offered"]) for r in got["coalesce"]} == {
            "just-asked": (True, False), "waiting": (True, True), "writing": (False, False), "no-end-soon": (True, False)}
        [none] = await rows(pool, report.mid_turn_sql(now_utc() - timedelta(days=14), now_utc() - timedelta(days=7)), None)
        assert none["coalesce"] == []
    go(scenario)


def test_the_routes_and_their_shapes():
    class Desk:
        async def picture(self):
            return UnderstandingPictureReadV1(usable=False, reason="no_version")

        async def for_prime(self, thought_id):
            return PrimePictureReadV1(offered=True, text=None)

    app = FastAPI()
    held = {"desk": None}
    app.include_router(build_picture_router(lambda: held["desk"]))
    client = TestClient(app)
    assert client.get("/understanding/picture").status_code == 503
    held["desk"] = Desk()
    assert client.get("/understanding/picture").json()["reason"] == "no_version"
    assert client.post("/understanding/prime-read", json={"thought_id": "x"}).json() == {
        "schema_version": "understanding.prime_read.v1", "offered": True, "reason": None, "text": None}
    assert client.post("/understanding/prime-read", json={}).status_code == 422
    assert client.post("/understanding/intent-start", json={"correlation_id": "x"}).status_code == 422
