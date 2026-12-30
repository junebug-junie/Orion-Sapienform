"""A need reaches for a want, on real Postgres.

First the loop beside the offers it already made (app/want_life.py), with the world of test_want_life_postgres.py. Then the acceptance check of
the design: one id followed from a need to a want to an act to an answer, through each part's own code (test_want_whole_life_postgres.py's
services), once for a want Orion had named for the need and once for a want that began as it. When one is due: orion/wants/tests/test_needs.py.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import json
import logging
import re
import shlex
import sys
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("psycopg2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import pytestmark, with_db  # noqa: E402, F401
from test_want_life_postgres import FAMS, H, M, POND, T, WALL, World  # noqa: E402
from test_want_whole_life_postgres import GARDEN, Life, dig, hunger, it, now, own_choice, read_menu, read_story  # noqa: E402

from app import want_life  # noqa: E402
from app.settings import Settings  # noqa: E402
from app.want_life import WantLifeLoop  # noqa: E402
from orion.grammar.acts import act_opened_event  # noqa: E402
from orion.prime.wants import need_of, want_id_of  # noqa: E402

D = timedelta(days=1)


# --- the loop --------------------------------------------------------------------------------------------------------------


class NeedWorld(World):
    """``self.read`` is what GET /temporal-self/hunger would say. Juniper's usual gap is 12 hours."""

    def __init__(self, pool, **kw):
        super().__init__(pool, need_inputs=self.need_inputs, learning=self.learned, **kw)
        self.last, self.wrote, self.surprises, self.series, self.unread = "m1", T, [], [], False

    async def need_inputs(self):
        if self.unread:
            raise RuntimeError("the pond froze")
        return {"surprises": self.surprises, "juniper": {"message_times": [(self.wrote - 12 * H * k).isoformat() for k in range(41)],
                                                          "last_chat_id": self.last, "last_prompt": "private words", "last_event_id": None}}

    async def learned(self):
        return {"series": self.series}

    def writes(self, at):
        self.last, self.wrote = f"m-{at.isoformat()}", at

    def surprise(self, *names):
        self.surprises = [{"event_id": f"prediction_surprise:{n}", "organ": "prediction", "source_kind": "prediction_surprise", "label": n,
                           "surprise_nats": 3.0} for n in names]

    async def named(self, want_id=POND, serves=("connection",), **kw):
        await self.held(want_id=want_id, **kw)
        await self.sql("UPDATE orion_want_event SET serves = %s WHERE want_id = %s AND action = 'held'", list(serves), want_id)

    async def reaches(self):
        return await self.sql("SELECT * FROM orion_need_reach ORDER BY reached_at")

    async def menu(self, at=None, on=True):
        return (await read_menu(self.pool, FAMS, now=at or self.now, hours=24, limit=8, need_reach=on)).wants


def run(fn, *, on=True, life=True, **kw):
    async def go(pool):
        w = NeedWorld(pool, **kw)
        if not on:  # as main.py makes it then
            w.loop = WantLifeLoop(pool, lambda: w.market, now=lambda: w.now)
        await w.setup(life)
        await fn(w)
    with_db(go)


def test_a_silence_brings_the_want_named_for_it_once_and_the_line_goes_when_juniper_writes():
    async def go(w):
        await w.named()
        await w.held(WALL, words="paint the wall")
        await w.tick(T + 10 * H)
        assert w.market.bids == [] and await w.reaches() == []                      # not longer than usual yet
        await w.tick(T + 13 * H)
        [r], [bid] = await w.reaches(), w.market.bids
        assert (r["need"], r["need_ref"], r["want_id"], r["reached_at"], r["quiet_at"]) == ("connection", "chat_history_log:m1", POND, w.now, None)
        assert bid.event_ref == f"want:{POND}:wantoffer_{r['reach_id'][10:]}" and (bid.family, bid.producer) == ("want.touched", "orion-durable-runs.need_reach")
        assert bid.window.latest == w.now + 24 * H and bid.cost.gpu_slot_s_by_lane == {} and w.market.released == [bid.want_id]
        [line] = await w.menu()
        assert line.event_ref == bid.event_ref
        assert line.label == (f"a garden with a pond | for a need: connection. As of {w.now:%Y-%m-%d %H:%M}Z, Juniper last wrote 13 h ago; her usual gap "
                              "between conversations is 12 h.")
        assert (await w.menu(T + 30 * H))[0].label == line.label                    # the hours are the offer's, not the reader's
        assert "private" not in r["line"] and await w.sql("SELECT * FROM orion_want_offer") == []
        for h in (14, 40, 90):                                                      # one silence is one offer, however long
            await w.tick(T + h * H)
        assert len(w.market.bids) == 1 and (await w.reaches())[0]["quiet_at"] is None
        w.writes(T + 91 * H)
        await w.tick(T + 91 * H + M)
        assert (await w.reaches())[0]["quiet_at"] == w.now
        await w.tick(T + 105 * H)                                                   # the next silence is a new one
        assert [r["want_id"] for r in await w.reaches()] == [POND, POND] and (await w.reaches())[0]["quiet_at"] == T + 91 * H + M
        w.writes(T + 106 * H)
        await w.tick(T + 106 * H + M)
        assert await w.menu() == []                                                 # inside its day, but its words are no longer true
        # The three passes of the one silence that had its offer; the refusals themselves: test_need_refusal_postgres.py.
        assert w.loop.health()["needs"] == {"state": "running", "refusal_records": "running", "since_boot": {
            "reached_with_a_want": 2, "reached_open": 0, "went_quiet": 2, "bids_not_funded": 0, "bid_again": 0, "refused_passes": {
                "day_full": 0, "already_offered": 3, "named_want_waits": 0, "open_need_this_week": 0, "want_in_a_turn": 0, "not_funded": 0, "behind_another": 0}}}
    run(go)


def test_a_need_waits_while_a_turn_holds_the_pursuit_of_its_want():
    async def go(w):
        await w.named()
        await w.files("manual_migration_orion_pursuit_v1.sql")
        await w.sql("INSERT INTO orion_pursuit (pursuit_id, words, about, why, opened_turn_id, want_id, opening_act_id, state, opened_at, state_at,"
                    " active_turn_id) VALUES ('pursuit_aaaaaaaaaaaa', 'w', 'question', 'b', 't', %s, 'act_1', 'open', %s, %s, 't')", POND, T, T)
        await w.tick(T + 13 * H)
        assert w.market.bids == [] and await w.reaches() == []
        await w.sql("UPDATE orion_pursuit SET state = 'paused', active_turn_id = NULL")
        await w.tick(T + 14 * H)
        assert [r["want_id"] for r in await w.reaches()] == [POND]
    run(go)


def test_a_need_waits_for_a_pursuit_that_starts_its_own_next_turn_and_not_for_one_that_cannot():
    """A pursuit no turn holds: with ORION_PURSUIT_ENABLED its own choice is the want's timer; switched off, the need may bring the want."""
    starts = [True]

    async def go(w):
        await w.named()
        await w.files("manual_migration_orion_pursuit_v1.sql")
        await w.sql("INSERT INTO orion_pursuit (pursuit_id, words, about, why, opened_turn_id, want_id, opening_act_id, state, next_kind, opened_at,"
                    " state_at) VALUES ('pursuit_aaaaaaaaaaaa', 'w', 'question', 'b', 't', %s, 'act_1', 'open', 'now', %s, %s)", POND, T, T)
        await w.tick(T + 13 * H)
        assert w.market.bids == [] and await w.reaches() == []
        starts[0] = False
        await w.tick(T + 14 * H)
        assert [r["want_id"] for r in await w.reaches()] == [POND]
    run(go, pursuits_start=lambda: starts[0])


def test_with_no_want_named_the_need_is_open_and_a_want_held_or_said_for_it_ends_that():
    async def go(w):
        await w.held()
        await w.tick(T + 13 * H)
        [r] = await w.reaches()
        [bid] = w.market.bids
        assert r["want_id"] is None and bid.family == "need.open" and need_of(bid.event_ref) == ("connection", r["reach_id"])
        [line] = await w.menu()
        assert line.event_ref == bid.event_ref and line.label.endswith(" is 12 h. | no want you hold is for this")
        assert w.loop.health()["last"]["offers"] == 1
        await w.want("held", T + 14 * H, about=("place:garden",))                    # held again, and named for another need
        await w.sql("UPDATE orion_want_event SET serves = '{learning}' WHERE at = %s", T + 14 * H)
        assert len(await w.menu(T + 15 * H)) == 1
        await w.sql("UPDATE orion_want_event SET serves = '{connection}' WHERE at = %s", T + 14 * H)
        assert await w.menu(T + 15 * H) == []
        await w.sql("UPDATE orion_want_event SET serves = '{}' WHERE at = %s", T + 14 * H)
        await w.want("spoke", T + 16 * H, want_id=WALL)
        await w.sql("UPDATE orion_want_event SET from_need = %s WHERE want_id = %s", r["reach_id"], WALL)
        assert await w.menu(T + 17 * H) == []
    run(go)


def test_the_day_is_shared_plans_first_then_a_need_then_touches():
    async def go(w):
        ids = [f"want_{i:012x}" for i in range(1, 9)]
        for i in ids:
            await w.held(want_id=i)
        await w.named(POND, about=())
        for i in ids[-2:]:
            await w.want("waiting", T + M, want_id=i, wait_for=f"at:{(T + 2 * H).isoformat()}", turn="corr-plan")
        await w.talk("new", T + 40 * M)
        await w.tick(T + 13 * H)
        kinds = [b.event_ref.split(":")[1] for b in w.market.bids]
        assert set(kinds[:2]) == set(ids[-2:]) and kinds[2] == POND and len(kinds) == 6   # 2 plans, 1 need, 3 touches
        assert len(await w.sql("SELECT * FROM orion_want_offer")) == 5 and w.loop.totals["held_by_day_cap"] == 3
        w.surprise("a")
        await w.tick(T + 14 * H)
        assert len(w.market.bids) == 6                                              # the day is full for a need too
    run(go)


def test_a_want_brought_by_a_need_is_not_offered_again_that_day_for_a_touch():
    async def go(w):
        await w.named()
        await w.tick(T + 13 * H)
        await w.talk("pond-talk", T + 14 * H)
        await w.tick(T + 24 * H)
        assert len(w.market.bids) == 1 and set(await w.touches()) == {"episode:pond-talk"}
        await w.tick(T + 37 * H)
        assert [b.producer for b in w.market.bids] == ["orion-durable-runs.need_reach", "orion-durable-runs.want_touch"]
    run(go)


def test_two_need_offers_a_day_and_an_open_one_once_a_week():
    async def go(w):
        w.surprise("a", "b", "c")
        for h in (1, 2, 3, 13, 14):
            await w.tick(T + h * H)
        assert [(r["need"], r["want_id"]) for r in await w.reaches()] == [("surprise", None), ("connection", None)]
        await w.tick(T + 40 * H)
        assert len(await w.reaches()) == 2
        w.surprise("d")
        await w.tick(T + 7 * D + 2 * H)
        assert [r["need_ref"] for r in await w.reaches()][2:] == ["experience:prediction_surprise:d"]
        assert [r["quiet_at"] is not None for r in await w.reaches()] == [True, False, False]
    run(go)


def test_a_deferred_need_is_not_stored_and_a_lost_one_is_bid_again():
    async def go(w):
        await w.named()
        w.market.outcome = "deferred"
        await w.tick(T + 13 * H)
        assert await w.reaches() == [] and await w.menu() == [] and w.loop.health()["last"]["not_funded"] == 1
        w.market.outcome, w.market.lose_next = "funded", True
        await w.tick(T + 14 * H)
        assert len(await w.reaches()) == 1 and await w.menu() == []                 # stored, and nobody can see it
        await w.tick(T + 15 * H)
        assert len({b.want_id for b in w.market.bids}) == 1 and len(w.market.bids) == 3 and len(await w.menu()) == 1
        assert w.market.bids[-1].window.latest == T + 38 * H and w.loop.need_totals["bid_again"] == 1
    run(go)


def test_an_unread_source_makes_no_need_and_ends_none_and_logs_no_words(caplog):
    caplog.set_level(logging.DEBUG)

    async def go(w):
        await w.named()
        await w.tick(T + 13 * H)
        w.unread = True
        w.writes(T + 14 * H)
        w.now = T + 14 * H + M
        await w.loop.tick()
        assert w.loop.errors == {"need_inputs:RuntimeError": 1} and w.loop.state == "running"
        assert (await w.reaches())[0]["quiet_at"] is None and len(await w.menu()) == 1
        w.unread = False
        await w.loop.tick()
        assert (await w.reaches())[0]["quiet_at"] is not None
        said = "\n".join(r.getMessage() for r in caplog.records if "want_life" in r.name) + json.dumps(w.loop.health())
        assert "want_life_pass" in said and "pond" not in said and "Juniper last wrote" not in said
    run(go)


def test_switched_off_nothing_is_read_offered_or_shown():
    async def go(w):
        await w.named()
        await w.talk("pond-talk", T + H)
        await w.tick(T + 13 * H)
        assert await w.reaches() == [] and w.loop.health()["needs"]["state"] == "off"
        assert [b.producer for b in w.market.bids] == ["orion-durable-runs.want_touch"] and len(await w.menu(on=False)) == 1
    run(go, on=False)

    async def then_off(w):
        await w.named()
        w.surprise("a")
        await w.tick(T + H)
        await w.tick(T + 13 * H)
        assert len(await w.menu()) == 2 and await w.menu(on=False) == []            # what was offered before is on nobody's list
    run(then_off)
    run(switched_off_with_all_offers, offers_enabled=False)


async def switched_off_with_all_offers(w):
    await w.named()
    await w.tick(T + 13 * H)
    assert w.market.bids == [] and await w.reaches() == []


def test_a_pass_that_can_not_read_what_the_needs_offered_holds_back_only_what_a_need_may_have_brought(monkeypatch):
    """A want a need brought today would else come a second time, for a touch. A plan for a moment Orion chose comes, and so does a want no
    need can bring, while the day has room beside the two offers the needs may have made."""
    async def go(w):
        free = [f"want_{i:012x}" for i in range(1, 6)]
        await w.named()
        for i in (WALL, *free):
            await w.held(want_id=i, words="paint the wall")
        await w.want("waiting", T + M, want_id=WALL, wait_for=f"at:{(T + 14 * H).isoformat()}", turn="corr-plan")
        await w.tick(T + 13 * H)
        assert [b.event_ref.split(":")[1] for b in w.market.bids] == [POND]
        await w.talk("pond-talk", T + 14 * H)
        with monkeypatch.context() as broken:
            broken.setattr(want_life, "REACHES_SQL", "SELECT 1 / 0")
            for m in (0, 5):
                w.now = T + 15 * H + m * M
                await w.loop.tick()
        came = [b.event_ref.split(":")[1] for b in w.market.bids][1:]
        assert w.loop.errors == {"need:DivisionByZero": 2} and w.loop.state == "running" and set(await w.touches()) == {"episode:pond-talk"}
        assert came[0] == WALL and len(came) == 4 and set(came[1:]) < set(free)      # 4 and the 2 the needs may have made are the day's 6
        w.loop.errors.clear()
        await w.tick(T + 15 * H + 10 * M)                                           # read again: one need offer was made, so one place is left
        came = [b.event_ref.split(":")[1] for b in w.market.bids][1:]
        assert len(came) == 5 and len(set(came)) == 5 and POND not in came
    run(go)


def test_a_table_the_role_may_not_use_costs_only_the_wants_named_for_a_need_their_turn(monkeypatch):
    async def go(w):
        await w.named()
        await w.held(want_id=WALL, words="paint the wall")
        await w.talk("pond-talk", T + H)
        with monkeypatch.context() as denied:                                        # a missing grant: there, and not ready
            denied.setattr(want_life, "NEED_READY_SQL", want_life.NEED_READY_SQL.replace("'INSERT'", "'INSERT') AND NOT has_table_privilege('orion_need_reach', 'SELECT'"))
            await w.tick(T + 2 * H)
        assert [b.event_ref.split(":")[1] for b in w.market.bids] == [WALL]
        assert set(await w.touches()) == {"episode:pond-talk"} and w.loop.needs_state == "waiting_for_tables"
    run(go)


def test_before_its_migration_plans_and_touches_offer_as_if_the_switch_were_off(caplog):
    async def go(w):
        await w.files("manual_migration_orion_want_life_v1.sql")
        await w.held()
        await w.held(want_id=WALL, words="paint the wall")
        await w.want("waiting", T + M, want_id=WALL, wait_for=f"at:{(T + 12 * H).isoformat()}", turn="corr-plan")
        await w.talk("pond-talk", T + H)
        for h in (13, 14):
            await w.tick(T + h * H)
        assert w.loop.health()["needs"]["state"] == "waiting_for_tables" and [b.event_ref.split(":")[1] for b in w.market.bids] == [WALL, POND]
        assert (await read_story(w.pool, POND, need_reach=True))["unread"] == ["reaches"]
        await w.files("manual_migration_orion_need_reach_v1.sql")
        await w.sql("DEALLOCATE ALL")                                               # the service restarts with its migration
        await w.tick(T + 15 * H)
        assert w.loop.health()["needs"]["state"] == "running" and len(await w.reaches()) == 1
    run(go, life=False)
    assert caplog.text.count("want_life_needs_waiting") == 1


def test_the_story_has_the_need_and_the_goal_only_when_switched_on():
    async def go(w):
        await w.held()
        await w.tick(T + 13 * H)
        [open_] = await w.reaches()
        await w.sql("UPDATE orion_want_event SET from_need = %s, serves = '{connection}' WHERE want_id = %s AND action = 'held'", open_["reach_id"], POND)
        off = await read_story(w.pool, POND)
        await w.sql("INSERT INTO orion_project (project_id, title, status, opened_at, from_want_id) VALUES ('p1', 'dig a pond', 'active', %s, %s)",
                    T + 14 * H, POND)
        assert await read_story(w.pool, POND) == off and not {"serves", "began_as"} & set(off) and "need" not in off["text"]
        on = await read_story(w.pool, POND, need_reach=True)
        assert [x["what"] for x in on["lines"]] == ["said", "held", "need", "goal"] and on["unread"] == []
        assert [x["ref"] for x in on["lines"]][2:] == [open_["reach_id"], "p1"] and on["serves"] == ["connection"]
    run(go)


def test_the_loop_is_ready_on_exactly_the_rights_its_role_is_given():
    """scripts/sql/2026-12-11_create_role_orion_durable_runs.sql gives UPDATE on quiet_at alone."""
    from app.want_life import NEED_READY_SQL, QUIET_SQL

    role_sql = (Path(__file__).resolve().parents[3] / "scripts/sql/2026-12-11_create_role_orion_durable_runs.sql").read_text()
    grants = [ln.replace("public.", "").replace(" TO orion_durable_runs;", "") for ln in role_sql.splitlines()
              if ln.startswith("GRANT") and "public.orion_need_reach " in ln]

    async def go(w):
        [here] = await w.sql("SELECT current_schema() AS s")
        async with w.pool.connection() as conn:
            async with conn.transaction(force_rollback=True):
                await conn.execute("CREATE ROLE need_reach_test_role")
                await conn.execute(f'GRANT USAGE ON SCHEMA "{here["s"]}" TO need_reach_test_role')
                for g in grants:
                    await conn.execute(f"{g} TO need_reach_test_role")
                await conn.execute("SET LOCAL ROLE need_reach_test_role")
                assert (await (await conn.execute(NEED_READY_SQL)).fetchone())["y"] is True
                await conn.execute(QUIET_SQL, {"at": T, "ids": ["x"]})
    assert len(grants) == 2
    run(go)


def test_the_example_says_on_and_a_host_without_the_line_stays_off():
    service = Path(__file__).resolve().parents[1]
    assert Settings.model_fields["need_reach_enabled"].default is False
    assert "\nORION_NEED_REACH_ENABLED=true\n" in (service / ".env_example").read_text()
    assert "ORION_NEED_REACH_ENABLED=${ORION_NEED_REACH_ENABLED:-false}" in (service / "docker-compose.yml").read_text()


# --- one id from the need to the answer --------------------------------------------------------------------------------------


class NeedLife(Life):
    """The same services, with the need read by the function behind GET /temporal-self/hunger, from chat rows."""

    need_reach = True

    async def start(self, pool):
        await super().start(pool)
        self.loop = WantLifeLoop(pool, lambda: self.market, now=self.time, need_inputs=self.need_inputs)
        for k in range(41):                                                         # her usual gap is 12 h; now it is 30
            await self.writes(now() - (30 + 12 * k) * H)
        return self

    async def need_inputs(self):
        from app import main

        return await main.hunger_inputs_body("prime", reader="need_reach")

    async def writes(self, at):
        async with self.pool.connection() as conn:
            await conn.execute("INSERT INTO chat_history_log (id, correlation_id, source, prompt, created_at) VALUES"
                               " (gen_random_uuid()::text, gen_random_uuid()::text, 'hub_orion', 'hello', %s::timestamptz AT TIME ZONE 'UTC')", (at,))

    async def events(self):
        return json.loads((await read_menu(self.pool, FAMS, now=now(), hours=24, limit=8, need_reach=True)).model_dump_json())

    async def reach(self):
        async with self.pool.connection() as conn:
            [r] = await (await conn.execute("SELECT * FROM orion_need_reach")).fetchall()
        return r

    async def prime_takes_it_on(self):
        """Prime wakes for the offer and not for the need beside it, takes it on, and an act opens on the real ledger."""
        events, inputs = await self.events(), await self.need_inputs()
        [offer] = [w["event_ref"] for w in events["wants"]]
        needs = hunger.compute_needs(self.prime, now(), inputs, events=events)
        offers = hunger.offers_of_needs(needs, events, now())
        [twin] = [n for n in needs if n.name == "connection"]
        held, _ = hunger.held_back(needs, offers, {twin.key: now() - H}, now())
        woke = hunger.pick_wake(needs, self.prime, now(), held=held)
        assert offers == {twin.key: offer} and woke.ref == offer and "Juniper last wrote 30 h ago" in woke.content
        self.prime = hunger.note_thought(self.prime, now(), woke, with_it=[twin])
        [cid] = self.think({"reading": "r", "concerns": {"add": [{"text": "she is quiet", "event_id": offer}]}}, events).added
        self.think({"reading": "r", "concerns": {"keep": [cid]}, "move": {"kind": "take_on", "concern_id": cid, "why": "look"}}, events)
        [concern] = self.prime.concerns
        self.act = it.make_act(cid, source="own_choice", horizon_sec=3600.0, event_ref=concern.event_ref)
        self.intentions = it.take_on(self.intentions, concern, why="look", thought_id="t", act=self.act, horizon_sec=3600.0,
                                     not_before=None, now=now())
        self.ledger(act_opened_event(self.act, source_service="orion-mind", source_component="prime_intention"))
        self.told = own_choice.adapt(concern.event_ref, {"concern_text": concern.text}, why="look").prompt  # for_need: the mind loop's test
        return offer


def follow(fn, monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")  # main's settings; the pool is the test's
    from app import main

    async def go(pool):
        monkeypatch.setattr(main, "_checkpointer_cm", pool)
        life = await NeedLife().start(pool)
        try:
            await fn(life)
        finally:
            life.engine.dispose()
    with_db(go)


def test_from_a_need_to_the_want_named_for_it_to_an_act_to_an_answer(monkeypatch):
    async def go(life):
        _, full = life.says("a garden with a pond", "--because", "water is quiet")
        life.want = want = full["want_id"]
        life.says("hold", want, "--about", GARDEN, "--for", "connection", "--because", "it keeps coming back")
        assert (await life.pass_())["offers"] == 1
        reach = await life.reach()
        offer = await life.prime_takes_it_on()
        # One id all the way: the need's row, the offer Prime woke for, the goal of the act, the want the turn answers on.
        assert reach["want_id"] == want == want_id_of(offer) and life.act.goal_ref == f"want:{want}"
        life.expects()
        assert (await life.events())["wants"] == []
        life.comes_back()
        await life.writes(now())
        assert (await life.pass_())["offers"] == 0
        assert (await life.reach())["quiet_at"] is not None
        life.says("met", want, "--because", "there is water in it", turn="turn-act")
        story = await life.story()                                                  # the route and dig say the same
        whats = [x["what"] for x in story["lines"]]
        assert whats.index("said") < whats.index("held") < whats.index("need") < whats.index("tried") < whats.index("need quiet") < whats.index("met")
        assert story["serves"] == ["connection"] and "reached for it" in story["began_as"] and "because of" not in story["text"]
        assert "which was offered to Prime" in story["text"] and "was seen to be quiet" in story["text"] and "went quiet" not in story["text"]
    follow(go, monkeypatch)


def test_a_want_that_began_as_an_open_need_is_what_the_next_silence_brings(monkeypatch):
    async def go(life):
        assert (await life.pass_())["offers"] == 1
        reach, offer = await life.reach(), await life.prime_takes_it_on()
        assert reach["want_id"] is None and need_of(offer) == ("connection", reach["reach_id"]) and life.act.goal_ref is None
        # The turn runs the very commands it was told: it says a new want for this need, and holds it.
        [said] = re.findall(r'`[^`]*dig want ("<words>"[^`]*)`', life.told)
        text, full = life.says(*shlex.split(said.replace("<words>", "write her a page").replace("<why>", "I like pages")), turn="turn-act")
        life.want = want = full["want_id"]
        assert (full["serves"], full["from_need"]) == (["connection"], reach["reach_id"]) and "it answers the need connection" in text
        assert (await life.events())["wants"] == []                                 # answered
        life.says("hold", want, "--because", "soon", turn="turn-act")
        life.comes_back()
        lines, _ = dig.cmd_show(want, life)
        assert lines[0].startswith("It began as: the need connection") and "Juniper last wrote 30 h ago" in lines[0]
        await life.writes(now())
        await life.pass_()
        assert (await life.reach())["quiet_at"] is not None
        # She writes, and is quiet again: this time the need brings the want that began as it.
        later = now() + 31 * H
        inputs = await life.need_inputs()
        async def then():
            return inputs
        life.loop.need_inputs = then
        assert (await life.pass_(later))["offers"] == 1
        async with life.pool.connection() as conn:
            rows = await (await conn.execute("SELECT * FROM orion_need_reach ORDER BY reached_at")).fetchall()
        assert [r["want_id"] for r in rows] == [None, want] and rows[1]["need_ref"] != rows[0]["need_ref"]
        story = await read_story(life.pool, want, need_reach=True)
        assert [x["what"] for x in story["lines"]].count("need") == 2 and story["began_as"].startswith("the need connection")
    follow(go, monkeypatch)
