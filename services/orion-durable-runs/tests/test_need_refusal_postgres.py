"""A need that rose and made no offer leaves a row, on real Postgres, and the record never costs an offer (app/want_life.py).

Then one id followed from a need to a want, a pursuit that carries it, the pursuit's end and the want's answer, through each part's own code.
Which rule refuses what: orion/wants/tests/test_refusals_and_shown.py.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import re
import shlex
import sys
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("psycopg2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import pytestmark  # noqa: E402, F401
from test_need_reach_postgres import D, follow, run  # noqa: E402
from test_want_life_postgres import H, M, POND, T, WALL  # noqa: E402
from test_want_whole_life_postgres import GARDEN, dig, now, read_story  # noqa: E402

from app import want_life  # noqa: E402
from app.pursuit_store import Pursuits  # noqa: E402
from orion.schemas.orion_pursuit import PursuitActRequestV1, PursuitTurnEndV1  # noqa: E402

PURSUIT = ("INSERT INTO orion_pursuit (pursuit_id, words, about, why, opened_turn_id, want_id, opening_act_id, state, opened_at, state_at, active_turn_id)"
           " VALUES ('pursuit_aaaaaaaaaaaa', 'w', 'question', 'b', 't', %s, 'act_1', 'open', %s, %s, 't')")


async def refusals(w):
    return {(r["need"], r["need_ref"].rsplit(":", 1)[1], r["reason"]): (r["first_at"], r["last_at"], r["passes"])
            for r in await w.sql("SELECT * FROM orion_need_refusal")}


async def tick(w, at):
    """World.tick asks that no error was counted; here some are meant to be."""
    w.now = at
    await w.loop.tick()


async def a_week(w):
    """Every rule refuses something in it, and offers are made between. What the market was asked and what was stored."""
    await w.files("manual_migration_orion_pursuit_v1.sql", "manual_migration_orion_pursuit_second_hand_v1.sql")
    await w.named()
    await w.held(WALL, words="paint the wall")
    w.surprise("a", "b")
    await tick(w, T + 1 * H)                                                         # a is offered as an open need
    await tick(w, T + 2 * H)                                                         # a had it; b: said this week
    await w.talk("wall-talk", T + 2 * H, ref="place:garden")
    await tick(w, T + 13 * H)                                                        # the silence brings the pond
    await tick(w, T + 14 * H)                                                        # two needs today: full
    await w.sql(PURSUIT, POND, T + 15 * H, T + 15 * H)
    w.writes(T + 20 * H)
    await tick(w, T + 40 * H)                                                        # the pond is in a turn
    await w.sql("UPDATE orion_pursuit SET state = 'paused', active_turn_id = NULL")
    w.market.outcome = "deferred"
    await tick(w, T + 41 * H)                                                        # the market says no
    w.market.outcome = "funded"
    await w.want("waiting", T + 42 * H, wait_for="juniper_chat", turn="corr-plan")
    await tick(w, T + 43 * H)                                                        # the pond waits for its plan
    await w.want("held", T + 44 * H, about=("place:garden",))
    await w.sql("UPDATE orion_want_event SET serves = '{connection}' WHERE at = %s", T + 44 * H)
    await tick(w, T + 45 * H)
    return ([(b.want_id, b.event_ref, b.producer, b.window.latest) for b in w.market.bids], await w.reaches(),
            await w.sql("SELECT * FROM orion_want_offer ORDER BY offer_id"), w.loop.totals, w.loop.need_totals)


def test_the_offers_are_the_same_with_the_table_without_it_and_when_every_write_fails():
    got = {}

    def world(name, ddl=None, state="running"):
        async def go(w):
            if ddl:
                await w.sql(ddl)
            got[name] = await a_week(w)
            assert w.loop.state == w.loop.needs_state == "running" and w.loop.refusals_state == state
            assert w.loop.errors == ({"refusal:CheckViolation": 8} if state == "failing" else {})
            assert all(w.loop.refused.values())                                     # each rule refused something, counted in every case
            if name == "with it":
                seen = await refusals(w)
                assert {reason for *_x, reason in seen} == set(w.loop.refused) and sum(n for *_y, n in seen.values()) == sum(w.loop.refused.values())
            elif state == "failing":
                assert await refusals(w) == {}
        run(go)

    world("with it")
    world("without it", "DROP TABLE orion_need_refusal", "waiting_for_tables")
    world("no write works", "ALTER TABLE orion_need_refusal ADD CONSTRAINT nothing_fits CHECK (false)", "failing")
    assert len(got["with it"][1]) >= 3 and got["with it"] == got["without it"] == got["no write works"]


def test_one_rise_with_one_reason_is_one_row_however_long_it_lasts():
    async def go(w):
        await w.named(serves=())
        w.surprise("a", "b")
        for h in range(1, 6):
            await w.tick(T + h * H)
        assert await refusals(w) == {("surprise", "b", "behind_another"): (T + H, T + H, 1),       # a went first
                                     ("surprise", "a", "already_offered"): (T + 2 * H, T + 5 * H, 4),
                                     ("surprise", "b", "open_need_this_week"): (T + 2 * H, T + 5 * H, 4)}
        assert w.loop.health()["needs"]["since_boot"]["refused_passes"]["already_offered"] == 4
    run(go)


def test_a_table_the_role_can_not_write_or_that_is_locked_is_said_in_health_and_the_next_pass_goes_on(monkeypatch, caplog):
    async def go(w):
        await w.named()
        with monkeypatch.context() as denied:                                       # a missing grant
            denied.setattr(want_life, "REFUSAL_READY_SQL", "SELECT false AS y")
            await w.tick(T + 13 * H)
            await w.tick(T + 13 * H + 5 * M)
        assert len(await w.reaches()) == 1 and w.loop.health()["needs"]["refusal_records"] == "waiting_for_tables"
        assert caplog.text.count("want_life_refusals_waiting") == 1
        monkeypatch.setattr(want_life, "REFUSAL_TIMEOUT_MS", 200)
        async with w.pool.connection() as other, other.transaction():
            await other.execute("LOCK TABLE orion_need_refusal IN ACCESS EXCLUSIVE MODE")
            w.surprise("a")
            await tick(w, T + 14 * H)
        assert len(await w.reaches()) == 2 and w.loop.errors == {"refusal:QueryCanceled": 1} and w.loop.refusals_state == "failing"
        await tick(w, T + 15 * H)
        assert w.loop.refusals_state == "running" and len(await refusals(w)) == 2
    run(go)


def test_switched_off_no_refusal_is_read_or_kept():
    async def go(w):
        await w.named()
        await w.tick(T + 13 * H)
        assert await refusals(w) == {} and w.loop.health()["needs"]["refusal_records"] == "off"
    run(go, on=False)


def test_the_loop_is_ready_on_exactly_the_rights_its_role_is_given():
    role_sql = (Path(__file__).resolve().parents[3] / "scripts/sql/2026-12-11_create_role_orion_durable_runs.sql").read_text()
    grants = [ln.replace("public.", "").replace(" TO orion_durable_runs;", "") for ln in role_sql.splitlines()
              if ln.startswith("GRANT") and "public.orion_need_refusal " in ln]
    assert len(grants) == 2

    async def go(w):
        [here] = await w.sql("SELECT current_schema() AS s")
        async with w.pool.connection() as conn, conn.transaction(force_rollback=True):
            await conn.execute("CREATE ROLE need_refusal_test_role")
            await conn.execute(f'GRANT USAGE ON SCHEMA "{here["s"]}" TO need_refusal_test_role')
            await conn.execute("SET LOCAL ROLE need_refusal_test_role")
            assert (await (await conn.execute(want_life.REFUSAL_READY_SQL)).fetchone())["y"] is False
            await conn.execute("RESET ROLE")
            for g in grants:
                await conn.execute(f"{g} TO need_refusal_test_role")
            await conn.execute("SET LOCAL ROLE need_refusal_test_role")
            assert (await (await conn.execute(want_life.REFUSAL_READY_SQL)).fetchone())["y"] is True
            for _ in range(2):
                await conn.execute(want_life.KEEP_REFUSAL_SQL, {"need": "surprise", "need_ref": "x", "reason": "day_full", "at": T})
            assert (await (await conn.execute("SELECT passes FROM orion_need_refusal")).fetchone())["passes"] == 2
    run(go)


async def thought(w, name, at, refs):
    await w.sql("INSERT INTO prime_thought_attention (thought_id, thought_at, event_refs, line_absent) VALUES (%s, %s, %s, 'x')", name, at, refs)


def test_a_story_counts_the_thoughts_that_showed_each_offer_and_never_guesses():
    async def go(w):
        await w.named()
        await w.tick(T + 13 * H)
        ref = w.market.bids[0].event_ref

        async def said():
            [line] = [x["text"] for x in (await read_story(w.pool, POND, need_reach=True))["lines"] if x["what"] == "need"]
            return line

        assert "how often it was shown could not be read" in await said()           # no such table
        await w.files("manual_migration_prime_thought_attention_v1.sql", "manual_migration_prime_thought_attention_wants_v1.sql")
        assert "was not recorded then" in await said()                              # no thought is on record at all
        await thought(w, "late", T + 14 * H, ["want:other"])
        assert "was not recorded then" in await said()                              # its first row is younger than the offer
        await thought(w, "early", T, [])
        assert "; in no thought on record:" in await said()
        await thought(w, "blank", T + 15 * H, None)
        await thought(w, "blank-later", T + 60 * H, None)                           # the offer had ended by then
        assert "in no list that was kept, and 1 thought of that day kept none" in await said()
        for n in (1, 2):
            await thought(w, f"saw-{n}", T + (15 + n) * H, ["x", ref])
        assert "; shown in 2 thoughts:" in await said()
    run(go)


def test_the_story_lists_the_refused_rises_of_the_needs_the_want_is_for():
    async def go(w):
        await w.named(serves=("surprise",))
        w.surprise("a")
        await w.want("waiting", T + M, wait_for="juniper_chat", turn="corr-plan")
        await w.tick(T + 13 * H)                                                    # the silence is open; the surprise waits for the pond
        story = await read_story(w.pool, POND, need_reach=True)
        assert len(story["refused_rises"]) == 1 and "named_want_waits, 1 pass" in story["refused_rises"][0] and story["unread"] == []
        assert "refused_rises" not in await read_story(w.pool, POND)
        await w.sql("DROP TABLE orion_need_refusal")
        assert (await read_story(w.pool, POND, need_reach=True))["unread"] == ["refusals"]
    run(go)


# --- one id from the need to the answer, by way of a pursuit --------------------------------------------------------------


def test_from_a_need_to_a_want_to_a_pursuit_to_its_end_to_the_wants_answer(monkeypatch):
    async def go(life):
        _, full = life.says("a garden with a pond", "--because", "water is quiet")
        life.want = want = full["want_id"]
        life.says("hold", want, "--about", GARDEN, "--for", "connection", "--because", "it keeps coming back")
        assert (await life.pass_())["offers"] == 1
        reach = await life.reach()
        offer = await life.prime_takes_it_on()
        await thought(Sql(life.pool), "woke", now(), [offer])
        assert reach["want_id"] == want

        desk = Pursuits(life.pool, None)
        opened = await desk.act(PursuitActRequestV1(op="open", turn_id="turn-act", words="how deep a pond has to be", about="question",
                                                    because="it takes more than one turn", want_id=want))
        assert opened.status == "stored", opened.reason
        pid = opened.pursuit_id
        assert (await life.pass_())["offers"] == 0 and "has no answer" not in (await desk.trail(pid)).text   # it goes on: nothing is asked
        events = await life.rows("orion_want_event", want)
        ended = await desk.act(PursuitActRequestV1(op="next", turn_id="turn-act", next="finish", because="deep enough"))
        assert ended.status == "stored" and ended.state == "finished" and f"Your want {want} has no answer" in ended.summary
        assert await life.rows("orion_want_event", want) == events                   # asking is not answering: code wrote nothing on the want
        await desk.turn_ended(PursuitTurnEndV1(turn_id="turn-act", outside_sources=[]))

        said = "the pursuit ended and the want has no answer"
        story = await life.story()                                                  # the route and dig say the same
        [line] = [x for x in story["lines"] if x["what"] == "pursuit"]
        assert line["ref"] == pid and said in line["text"] and said.capitalize() in (await desk.trail(pid)).text
        assert "shown in 1 thought" in next(x["text"] for x in story["lines"] if x["what"] == "need")
        # Orion gives the very command the reply named.
        [still] = re.findall(r"`[^`]*dig want (still-open [^`]*)`", ended.summary)
        life.says(*shlex.split(still), turn="turn-act")
        story = await life.story()
        whats = [x["what"] for x in story["lines"]]
        assert "still open" in whats and "pursuit" not in whats and said.capitalize() not in (await desk.trail(pid)).text
        assert whats.index("said") < whats.index("held") < whats.index("need") < whats.index("still open") and story["serves"] == ["connection"]
        assert "has no answer" not in (await desk.act(PursuitActRequestV1(
            op="next", turn_id="turn-act", next="finish", because="deep enough", pursuit_id=pid))).summary
    follow(go, monkeypatch)


class Sql:
    def __init__(self, pool):
        self.pool = pool

    async def sql(self, sql, *params):
        async with self.pool.connection() as conn:
            await conn.execute(sql, params)
