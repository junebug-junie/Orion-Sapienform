"""One want followed by its id through the real code of every service that has a part in its life, on real Postgres.

Said and held (``orion.dig want``, stored by the sql-writer's own row builders) -> touched by a talk -> offered through the real market ->
on the real list -> Prime wakes, takes it on -> an act (the real act ledger) -> what was expected, what came, the answer -> the story.
Each step reads what the step before it stored. Times are the real clock's: Postgres stamps the rows itself.

Not here: the bus, Hub's turn and orion-mind's resident loop (services/orion-mind/tests/test_prime_want_loop.py drives that one).
Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("psycopg2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session, declarative_base  # noqa: E402
from test_experience_now_postgres import DSN, REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

from app.event_wants_menu import read_menu  # noqa: E402
from app.physiology_market import Market  # noqa: E402
from app.want_life import WantLifeLoop, read_story  # noqa: E402
from orion.dig import wants as dig  # noqa: E402
from orion.grammar.act_ledger import apply_act_events  # noqa: E402
from orion.grammar.acts import act_closed_event, act_opened_event, build_act  # noqa: E402
from orion.physiology.families import load_families  # noqa: E402
from orion.prime import hunger  # noqa: E402
from orion.prime import intention as it  # noqa: E402
from orion.prime.choice import listed_wants  # noqa: E402
from orion.prime.intention_sources import own_choice  # noqa: E402
from orion.prime.state import PrimeStateV1  # noqa: E402
from orion.prime.thought import apply_answer, parse_answer  # noqa: E402
from orion.schemas.orion_want import OrionWantEventV1  # noqa: E402
from orion.schemas.physiology import PhysiologyConstraintReadingV1, PhysiologyStateV1  # noqa: E402

SQL_DB = REPO_ROOT / "services/orion-sql-db"
FAMS, _ = load_families(REPO_ROOT / "config/physiology/families.yaml")
MIGRATIONS = ["manual_migration_episode_memory_v1.sql", "manual_migration_episode_memory_temporal_v1.sql",
              "manual_migration_referent_alias_v1.sql",
              *(f"manual_migration_orion_project_v{n}.sql" for n in range(1, 8)), "manual_migration_vision_office_session_v1.sql",
              "manual_migration_act_downstream_use_v1.sql", "manual_migration_orion_want_v1.sql", "manual_migration_want_ledger_v1.sql", "manual_migration_orion_want_life_v1.sql",
              "manual_migration_orion_need_reach_v1.sql", "manual_migration_orion_need_refusal_v1.sql", "manual_migration_orion_pursuit_v1.sql", "manual_migration_orion_pursuit_turn_v1.sql",
              "manual_migration_orion_pursuit_second_hand_v1.sql",
              "manual_migration_prime_thought_attention_v1.sql", "manual_migration_prime_thought_attention_wants_v1.sql"]
# The two tables an act is graded into, in their live shape (as services/orion-sql-writer/tests/test_act_ledger_integration.py has them).
GRADES = """
DROP TABLE IF EXISTS substrate_action_outcomes;
CREATE TABLE substrate_action_outcomes (
    id BIGSERIAL PRIMARY KEY, dispatch_id TEXT NOT NULL, dispatch_frame_id TEXT NOT NULL, feedback_frame_id TEXT NOT NULL,
    dispatch_kind TEXT NOT NULL, target_id TEXT NOT NULL, signal_id TEXT NOT NULL, direction TEXT NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now(), baseline FLOAT8 NOT NULL,
    observed_after FLOAT8 NOT NULL, observed_delta FLOAT8 NOT NULL, predicted_delta FLOAT8 NOT NULL, prediction_error FLOAT8 NOT NULL,
    surprise_nats FLOAT8 NOT NULL, surprise_kind TEXT, posterior_mean FLOAT8 NOT NULL, posterior_variance FLOAT8 NOT NULL,
    posterior_n INTEGER NOT NULL, co_predictors INTEGER NOT NULL DEFAULT 0, latency_ms FLOAT8, claim_upheld BOOLEAN,
    arm TEXT NOT NULL DEFAULT 'dispatched', baseline_bin SMALLINT NOT NULL DEFAULT 0, frame_dispatch_count INTEGER NOT NULL DEFAULT 0);
CREATE UNIQUE INDEX substrate_action_outcomes_dispatch_frame_signal_uidx
    ON substrate_action_outcomes (dispatch_id, signal_id, dispatch_frame_id);
CREATE TABLE substrate_action_effect_posterior (
    dispatch_kind TEXT NOT NULL, target_id TEXT NOT NULL, signal_id TEXT NOT NULL, posterior_mean FLOAT8 NOT NULL,
    posterior_variance FLOAT8 NOT NULL, posterior_n INTEGER NOT NULL, updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    baseline_bin SMALLINT NOT NULL DEFAULT 0, PRIMARY KEY (dispatch_kind, target_id, signal_id, baseline_bin))"""
GARDEN, NODE = "place:garden", "referent-000000000001"


def _writer_models():
    """The sql-writer's own tables and row builders. Its package is called ``app`` too, so each file is loaded by path."""
    db, kept, out = ModuleType("app.db"), sys.modules.get("app.db"), {}
    db.Base = declarative_base()
    sys.modules["app.db"] = db
    try:
        for name in ("orion_want", "want_ledger", "grammar_trace"):
            spec = importlib.util.spec_from_file_location(f"_sql_writer_{name}", REPO_ROOT / f"services/orion-sql-writer/app/models/{name}.py")
            out[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(out[name])
    finally:
        sys.modules.pop("app.db")
        if kept is not None:
            sys.modules["app.db"] = kept
    return out


SW = _writer_models()


def now() -> datetime:
    return datetime.now(timezone.utc)


class Body:
    """Redis with the body's last reading: cool, and fresh whenever it is read."""

    def __init__(self, clock):
        self.clock = clock

    async def get(self, key):
        return PhysiologyStateV1(tick_id="t", generated_at=self.clock(), constraints=[PhysiologyConstraintReadingV1(
            constraint="heat", unit="c", level=24.0, budget=30.0, budget_kind="soft_line",
            price={"value": 0.0, "ceiling": 1.0, "bind_state": "slack", "horizon_sec": 3600.0, "why": ""})]).model_dump_json()


class Life:
    """The services around one want. Only the turn that speaks and the model that answers are written here."""

    need_reach = False

    async def start(self, pool):
        self.pool = pool
        async with pool.connection() as conn:
            schema = (await (await conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
            await conn.execute("DROP TABLE IF EXISTS episode_memory, vision_office_session, grammar_acts CASCADE")
            await conn.execute("CREATE TABLE IF NOT EXISTS harness_turn_trace (correlation_id text, workflow text, created_at timestamp)")
        self.engine = create_engine(DSN.replace("postgresql+psycopg", "postgresql"), connect_args={"options": f"-csearch_path={schema}"})
        with self.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as c:
            c.exec_driver_sql(GRADES)
            for name in MIGRATIONS:  # one statement at a time: an index built CONCURRENTLY can not share a request
                for s in re.sub(r"--[^\n]*", "", (SQL_DB / name).read_text()).split(";"):
                    if s.strip():
                        c.exec_driver_sql(s)
        SW["grammar_trace"].GrammarActSQL.__table__.create(self.engine)
        self.clock = None
        self.market = Market(families=FAMS, families_error=None, pool_getter=lambda: pool, redis_getter=lambda: Body(self.time), publish=self.decided)
        self.loop = WantLifeLoop(pool, lambda: self.market, now=self.time)
        self.prime, self.intentions = PrimeStateV1(), it.PrimeIntentionsStateV1()
        # The market funds nothing without an act history: one finished reading, an hour ago.
        read = build_act(actor="hub.world_pulse_read", verb="look", key="r", signal_id="artifact_produced", horizon_sec=3600.0, basis="b")
        who = {"source_service": "orion-hub", "source_component": "world_pulse_read"}
        self.ledger(act_opened_event(read, at=now() - timedelta(minutes=70), **who))
        self.ledger(act_closed_event(read, produced=True, at=now() - timedelta(minutes=60), **who))
        await self.talk("episode-before", "we saw a garden")   # so there is something on record to hold the want by
        return self

    def time(self):
        return self.clock or now()

    async def decided(self, decision):
        with Session(self.engine) as s:
            s.add(SW["want_ledger"].WantLedgerSQL(**SW["want_ledger"].want_ledger_row(decision)))
            s.commit()

    # Orion's turn: ``dig want ...``, read and stored for real.
    def run(self, sql, flags):
        with self.engine.connect() as c:
            return "".join(json.dumps(r[0]) + "\n" for r in c.exec_driver_sql(sql)), 0

    def published(self, event):
        event = OrionWantEventV1.model_validate_json(event.model_dump_json())  # as it comes off the bus
        with Session(self.engine) as s:
            s.add(SW["orion_want"].OrionWantEventSQL(**SW["orion_want"].orion_want_event_row(event)))
            s.commit()

    def says(self, *args, turn="turn-1"):
        _, lines, full = dig.run_want(list(args), self, publish=self.published, turn_corr=turn)
        assert full["mirror_confirmed"] is True
        return "\n".join(lines), full

    async def talk(self, episode, words):
        at = now()
        async with self.pool.connection() as conn:
            row = await (await conn.execute("INSERT INTO episode_memory (memory_id, episode_id, purpose, voice, channel, statement, occurred_at,"
                                            " stakes, confirmation_state, strength, last_reinforced_at, created_at) VALUES (gen_random_uuid(), %s,"
                                            " 'happened', 'juniper_said', 'chat', %s, %s, 'low', 'auto', 1, %s, %s) RETURNING memory_id",
                                            (episode, words, at, at, at))).fetchone()
            await conn.execute("INSERT INTO episode_memory_referent (memory_id, referent_key, role, node_id) VALUES (%s, %s, 'about', %s)",
                               (row["memory_id"], GARDEN, NODE))

    async def pass_(self, at=None):
        self.clock = at
        await self.loop.tick()
        assert self.loop.errors == {} and self.loop.state == "running"
        return self.loop.last

    async def rows(self, table, want_id):
        async with self.pool.connection() as conn:
            return await (await conn.execute(f"SELECT * FROM {table} WHERE want_id = %s", (want_id,))).fetchall()

    async def events(self):
        return json.loads((await read_menu(self.pool, FAMS, now=now(), hours=24, limit=8)).model_dump_json())

    def wake(self, events):
        needs = hunger.compute_needs(self.prime, now(), None, events=events)
        return hunger.pick_wake(needs, self.prime, now())

    def think(self, answer, events):
        parsed, problem = parse_answer(answer)
        assert problem is None
        got = apply_answer(self.prime, parsed, now=now(), arc_ids=[], focus_pending=None, event_ids=[w["event_ref"] for w in events["wants"]],
                           event_wants=listed_wants(events),
                           take_on_check=lambda m, state: it.take_on_refusal(m.concern_id, state, self.intentions, now(), enabled=True))
        assert got.move_refusal is None and got.warnings == [], (got.move_refusal, got.warnings)
        self.prime = got.state
        return got

    def ledger(self, event):
        with self.engine.begin() as c:
            assert apply_act_events(c, [event]) == 1

    # --- the steps -----------------------------------------------------------------------------------

    async def said_held_touched_offered(self):
        _, full = self.says("a garden with a pond", "--because", "water is quiet")
        self.want = full["want_id"]
        said, _ = self.says("hold", self.want, "--about", GARDEN, "--because", "it keeps coming back")
        assert "1 of 5 held" in said
        assert (await self.pass_())["touches"] == 0            # nothing has happened since
        await self.talk("episode-new", "the pond froze over")
        last = await self.pass_()
        assert (last["touches"], last["offers"], last["not_funded"]) == (1, 1, 0)
        [touch], [offer], [paid] = [await self.rows(t, self.want) for t in ("orion_want_touch", "orion_want_offer")] + [await self.ledger_rows()]
        assert touch["record_ref"] == "episode:episode-new" and offer["touch_ids"] == [touch["touch_id"]]
        self.offer = f"want:{self.want}:{offer['offer_id']}"
        assert (paid["family"], paid["outcome"]) == ("want.touched", "funded")

    async def ledger_rows(self):
        async with self.pool.connection() as conn:
            return await (await conn.execute("SELECT * FROM want_ledger WHERE family = 'want.touched'")).fetchall()

    async def taken_on(self):
        events = await self.events()
        assert [w["event_ref"] for w in events["wants"]] == [self.offer]
        need = self.wake(events)
        assert need is not None and need.ref == self.offer and "the pond froze over" in need.content
        self.prime = hunger.note_thought(self.prime, now(), need)
        [cid] = self.think({"reading": "r", "concerns": {"add": [{"text": "the pond I want", "event_id": self.offer}]}}, events).added
        self.think({"reading": "r", "concerns": {"keep": [cid]}, "move": {"kind": "take_on", "concern_id": cid, "why": "dig one"}}, events)
        assert self.wake(await self.events()) is None          # it is Prime's now: the same offer wakes nobody twice
        [concern] = self.prime.concerns
        self.act = it.make_act(cid, source="own_choice", horizon_sec=3600.0, event_ref=concern.event_ref)
        assert self.act.goal_ref == f"want:{self.want}"
        self.intentions = it.take_on(self.intentions, concern, why="dig one", thought_id="t", act=self.act, horizon_sec=3600.0,
                                     not_before=None, now=now())
        self.ledger(act_opened_event(self.act, source_service="orion-mind", source_component="prime_intention"))
        order = own_choice.adapt(concern.event_ref, {"concern_text": concern.text}, why="dig one")
        self.told = order.prompt

    def expects(self, words="water by spring"):
        # The very commands the turn is told to run are ones dig can read.
        for verb in ("try", "met", "still-open", "change", "drop"):
            [line] = re.findall(rf"`[^`]*dig want ({verb} {self.want}[^`]*)`", self.told)
            import shlex

            assert dig.parse_want(shlex.split(line))[1]["want_id"] == self.want
        self.says("try", self.want, "--expect", words, "--because", "the ground is soft", turn="turn-act")

    def comes_back(self):
        self.ledger(act_closed_event(self.act, produced=True, note="carried", source_service="orion-mind", source_component="prime_intention"))

    async def story(self):
        """The route's story, and dig's own page: they must say the same."""
        got = await read_story(self.pool, self.want, need_reach=self.need_reach)
        lines, full = dig.cmd_show(self.want, self)
        assert got["unread"] == [] and full["unread"] == {}
        for x in got["lines"]:
            assert x["ref"] in "\n".join(lines), x["what"]
        return got

    async def no_new_offer(self):
        """The result of Orion's own act touches the want and brings it back to nobody, a day later too."""
        assert (await self.pass_())["offers"] == 0
        assert (await self.pass_(now() + timedelta(hours=25)))["offers"] == 0
        assert len(await self.rows("orion_want_offer", self.want)) == 1 and len(await self.ledger_rows()) == 1


def follow(fn):
    async def go(pool):
        life = await Life().start(pool)
        try:
            await life.said_held_touched_offered()
            await life.taken_on()
            await fn(life)
        finally:
            life.engine.dispose()
    with_db(go)


def test_one_want_from_said_to_answered_still_open_and_then_met():
    async def go(life):
        life.expects()
        assert [w["event_ref"] for w in (await life.events())["wants"]] == []   # begun, so it is off the list
        life.comes_back()
        whats = [x["what"] for x in (await life.story())["lines"]]
        assert whats == ["said", "held", "touched", "offered", "tried", "expected", "came back"]
        await life.no_new_offer()
        touches = {t["record_ref"]: t for t in await life.rows("orion_want_touch", life.want)}
        assert set(touches) == {"episode:episode-new", f"act:{life.act.act_id}"}
        answer, _ = life.says("still-open", life.want, "--because", "only mud so far", turn="turn-act")
        assert "water by spring" in answer                                       # shown beside what came
        story = await life.story()
        # Once the result is a touch, that is its one line: Orion can mark it.
        assert [x["what"] for x in story["lines"]] == ["said", "held", "touched", "offered", "tried", "expected", "touched", "still open"]
        assert "came back" in story["lines"][6]["text"] and "carried" in story["lines"][6]["text"]
        assert story["held"] is True
        # Later something outside happens again: a new offer, which lists the result of the act too.
        await life.talk("episode-later", "it is full of water")
        assert (await life.pass_(now() + timedelta(hours=25)))["offers"] == 1
        newest = max(await life.rows("orion_want_offer", life.want), key=lambda o: o["offered_at"])
        assert len(newest["touch_ids"]) == 2 and "full of water" in newest["label"]
        life.says("met", life.want, "--because", "it came by spring", turn="turn-later")
        story = await life.story()
        # (The second offer is stamped 25 hours ahead, so it sorts after the answer.)
        assert story["held"] is False and "met" in [x["what"] for x in story["lines"]]
        assert (await life.pass_(now() + timedelta(hours=60)))["held"] == 0
    follow(go)


def test_the_answer_given_inside_the_turn_stands_before_the_act_closes():
    """The live order: the turn answers while its run is still open, and Prime closes the act after the run ended."""
    async def go(life):
        life.expects()
        life.says("met", life.want, "--because", "it is there", turn="turn-act")
        life.comes_back()
        assert (await life.pass_())["held"] == 0
        story = await life.story()
        assert [x["what"] for x in story["lines"]] == ["said", "held", "touched", "offered", "tried", "expected", "met", "came back"]
        assert story["held"] is False
    follow(go)


def test_a_run_that_ends_without_an_answer_leaves_the_want_open():
    async def go(life):
        life.expects()
        life.comes_back()                                                        # produced 1.0: a reply was stored, no more than that
        await life.no_new_offer()
        story = await life.story()
        assert story["held"] is True and not {"met", "dropped", "rested", "still open"} & {x["what"] for x in story["lines"]}
        [want] = dig.held_wants(dig.psql_rows(life, dig.held_events_sql()))
        assert want.want_id == life.want
        assert "OPEN TRY" in "\n".join(dig.cmd_show(life.want, life)[0])
    follow(go)
