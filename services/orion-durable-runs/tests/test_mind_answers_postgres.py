"""What Orion says about what came back, through the real AdmissionRuntime (app/mind_answers.py): the questions, the rows and the pursuits.
Faked: the model, and the bus. The verb and the store behind it are the real ones. Needs ORION_ADMISSION_TEST_DSN."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN
from test_expecting_postgres import Prediction, boot, ended, go, run, went_wrong
from test_pursuit_store_postgres import MIGRATIONS, SQL_DB
from understanding_world import Model, add_turn, bus, claim, now_utc, rows

from app import mind_answers
from app.pursuit_store import Pursuits
from orion.core.bus.bus_schemas import ServiceRef
from orion.mind_answer import FULL_HOUSE
from orion.pursuit import verb

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
ON = {"WAY_ROUND_ANSWERS_ENABLED": True}
OLD, NEW = claim()["text"], "Juniper wants to know about the window too."


async def tables(pool, *, answers=True):
    async with pool.connection() as conn:
        await conn.execute("CREATE TABLE IF NOT EXISTS orion_project (project_id text)")
        for name in (*dict.fromkeys(MIGRATIONS), *(("mind_answer_v1",) * 2 if answers else ())):
            await conn.execute((SQL_DB / f"manual_migration_{name}.sql").read_text(), prepare=False)


class Cortex:
    """The bus and orion-cortex-exec: each request reaches the real verb, and the verb the real store."""

    def __init__(self, pool, *, down=False):
        self.desk, self.down, self.sent = Pursuits(pool, None), down, []
        self.codec = SimpleNamespace(decode=lambda data: SimpleNamespace(ok=True, envelope=SimpleNamespace(payload=data)))
        self.redis = bus().redis

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec, require_listener):
        from orion.schemas.orion_pursuit import PursuitActRequestV1

        assert channel == mind_answers.CORTEX_CHANNEL and require_listener
        payload = json.loads(json.dumps(envelope.payload))
        self.sent.append(payload["context"]["skill_args"]["act"])
        if self.down:
            raise TimeoutError
        asked = []
        origin = {"trigger_source": payload["args"]["trigger_source"]}
        kept = lambda url, body, timeout: asked.append(body) or {"status": "stored", "pursuit_id": body.get("pursuit_id") or "pursuit_000000000000", "state": "open", "summary": "x"}  # noqa: E731
        out = verb.forward(args=payload["context"]["skill_args"], origin=origin, runs_url="http://r", timeout_sec=1, post=kept)
        if asked:
            got = (await self.desk.act(PursuitActRequestV1.model_validate(asked[0]))).model_dump(mode="json")
            out = {**out, "status": got["status"], "reason": got["reason"], "answer": got}
        return {"data": {"result": {"steps": [{"result": {verb.PURSUIT_SKILL: {"metadata": {"skill_result": out}}}}]}}}


async def world(pool, saver, store, gpu, first, t, *second, down=False, answers=True, **switches):
    """A first picture whose claim leaves in the second one, and then its guess turns out wrong. The third run is the one to look at."""
    await tables(pool, answers=answers)
    model = Model({"claims": [claim()]}, {"claims": [claim(NEW)], "dropped": [{"claim": "P1", "reason": "resolved", "detail": "done"}]}, *second)
    rt = boot(pool, saver, store, gpu, model, Prediction(pool), **switches)
    rt.expecting_client.items = ()
    rt.runner._bus = Cortex(pool, down=down)
    rt.runner._source = lambda: ServiceRef(name="orion-durable-runs", node="test", version="0")
    assert await run(rt, store, "mind-understanding-1", first, t) == "completed"
    [old] = await rows(pool, "SELECT claim_id FROM understanding_claim")
    at = now_utc()
    assert await run(rt, store, "mind-understanding-2", await add_turn(pool, "t2", at=at, message="And the window?"), at) == "completed"
    await went_wrong(pool, "exp_left", old["claim_id"])
    return rt, model, old["claim_id"]


async def again(rt, store, pool, n):
    at = now_utc()
    ref = await add_turn(pool, f"t{n}", at=at, message=f"Something new, number {n}.")
    assert await run(rt, store, f"mind-understanding-{n}", ref, at) == "completed"
    return await ended(rt, f"mind-understanding-{n}")


def test_off_nothing_is_asked_stored_or_sent():
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, _ = await world(pool, saver, store, gpu, first, t, {"nothing_changed": True})
        detail = await again(rt, store, pool, 3)
        assert OLD not in model.calls[2].prompt and "not_sure" not in model.calls[2].prompt and "answers_back" not in detail
        assert await rows(pool, "SELECT 1 FROM mind_answer") == [] and rt.runner._bus.sent == [] and await rows(pool, "SELECT 1 FROM orion_pursuit") == []
        await rt.close()
    go(scenario)


def test_a_claim_that_left_is_asked_about_twice_and_then_never_again():
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, old = await world(pool, saver, store, gpu, first, t, *[{"nothing_changed": True}] * 3, **ON)
        for n, there in ((3, True), (4, True), (5, False)):
            detail = await again(rt, store, pool, n)
            assert (OLD in model.calls[n - 1].prompt) is there, n
            assert detail.get("answers_back") == ({"asked": 1, "answered": 0, "pursued": 0, "opened": 0} if there else None)
        got = await rows(pool, "SELECT * FROM mind_answer ORDER BY answered_at")
        assert [(r["shown_count"], r["answer"], r["about_ref"], r["run_id"]) for r in got] == [
            (1, "not_answered", f"understanding_claim:{old}", "mind-understanding-3"), (2, "not_answered", f"understanding_claim:{old}", "mind-understanding-4")]
        assert await rows(pool, "SELECT 1 FROM understanding_miss_answer") == [], "a claim that left has no row in the older table"
        assert OLD not in json.dumps(detail)
        await rt.close()
    go(scenario)


@pytest.mark.parametrize("next_, state, kind", [("now", "waiting", "now"), ("in 12 hours", "waiting", "at"), ("when Juniper writes", "waiting", "wait"), (None, "paused", None)])
def test_an_answer_that_wants_to_go_after_it_opens_one_pursuit(next_, state, kind):
    async def scenario(pool, saver, store, gpu, first, t):
        said = {"nothing_changed": True, "answers": [{"miss": "L1", "why": "It surprised me.", "answer": "not_sure",
                                                       "pursue": {"what": "find out why it stayed off", "next": next_}}]}
        rt, _, old = await world(pool, saver, store, gpu, first, t, said, **ON)
        detail = await again(rt, store, pool, 3)
        assert detail["answers_back"] == {"asked": 1, "answered": 1, "pursued": 1, "opened": 1} and "find out" not in json.dumps(detail)
        [p] = await rows(pool, "SELECT * FROM orion_pursuit")
        assert (p["words"], p["about_ref"], p["opened_turn_id"], p["state"], p["next_kind"], p["active_turn_id"]) == (
            "find out why it stayed off", f"understanding_claim:{old}", "mind-understanding-3", state, kind, None)
        end = [m for m in await rows(pool, "SELECT * FROM orion_pursuit_moment ORDER BY at") if m["verdict"] == "turn_ended"]
        assert len(end) == 1 and end[0]["outside_sources"] is None and end[0]["ran"] is True, "nobody can say what the picture was made from, so it is marked"
        [row] = await rows(pool, "SELECT * FROM mind_answer")
        assert (row["answer"], row["pursue"], row["pursuit_id"], row["pursue_refused"]) == ("not_sure", True, p["pursuit_id"], None)

        # The step runs again after a restart: one pursuit, one row.
        again_ = [{**{k: v for k, v in row.items()}, "answered_at": row["answered_at"].isoformat(), "pursue": False, "pursuit_id": None,
                   "ask": {"what": p["words"], "next": "now", "hours": None}}]
        await rt._picture_answers(rt.runner)("mind-understanding-3", again_)
        assert len(await rows(pool, "SELECT 1 FROM orion_pursuit")) == 1 and len(await rows(pool, "SELECT 1 FROM mind_answer")) == 1

        # One answer to two guesses opens one pursuit, and both rows name it.
        two = [{**again_[0], "answer_id": f"ma_two{i}", "source_ref": f"mind_expectation:exp_two{i}", "about_ref": about}
               for i, about in enumerate((p["about_ref"], "understanding_claim:uc_another"))]
        assert (await rt._picture_answers(rt.runner)("mind-understanding-3", two))["opened"] == 2
        assert {r["pursuit_id"] for r in await rows(pool, "SELECT pursuit_id FROM mind_answer")} == {p["pursuit_id"]}
        await rt.close()
    go(scenario)


def test_a_full_house_is_stored_and_told_in_the_next_picture_only():
    async def scenario(pool, saver, store, gpu, first, t):
        said = {"nothing_changed": True, "answers": [{"miss": "L1", "why": "x", "answer": "keep", "pursue": {"what": "look again", "next": "now"}}]}
        rt, model, _ = await world(pool, saver, store, gpu, first, t, said, {"nothing_changed": True}, {"nothing_changed": True}, **ON)
        from orion.schemas.orion_pursuit import PursuitActRequestV1
        for i in range(5):
            assert (await rt.runner._bus.desk.act(PursuitActRequestV1(op="open", turn_id=f"turn-{i}", words=f"thing {i}", about="thing", because="x"))).status == "stored"
        await again(rt, store, pool, 3)
        [row] = await rows(pool, "SELECT * FROM mind_answer")
        assert (row["answer"], row["pursue"], row["pursuit_id"], row["pursue_refused"]) == ("keep", True, None, FULL_HOUSE)
        await again(rt, store, pool, 4)
        await again(rt, store, pool, 5)
        assert [FULL_HOUSE in c.prompt for c in model.calls] == [False, False, False, True, False]
        await rt.close()
    go(scenario)


def test_cortex_away_keeps_the_answer_and_says_that_nobody_knows():
    async def scenario(pool, saver, store, gpu, first, t):
        said = {"nothing_changed": True, "answers": [{"miss": "L1", "why": "x", "answer": "keep", "pursue": {"what": "look again", "next": "now"}}]}
        rt, _, _ = await world(pool, saver, store, gpu, first, t, said, down=True, **ON)
        await again(rt, store, pool, 3)
        [row] = await rows(pool, "SELECT * FROM mind_answer")
        assert (row["answer"], row["pursuit_id"]) == ("keep", None) and "unknown" in row["pursue_refused"] and len(rt.runner._bus.sent) == 1, "sent once"
        await rt.close()
    go(scenario)


def test_without_its_table_the_picture_is_made_as_before_and_nothing_is_asked():
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, _ = await world(pool, saver, store, gpu, first, t, {"nothing_changed": True}, answers=False, **ON)
        assert (await again(rt, store, pool, 3))["outcome"] == "nothing_changed"
        assert OLD not in model.calls[2].prompt and "not_sure" not in model.calls[2].prompt
        await rt.close()
    go(scenario)


def test_not_sure_about_a_claim_of_the_picture_is_kept_in_both_tables_and_not_asked_again():
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, _ = await world(pool, saver, store, gpu, first, t, {"nothing_changed": True, "answers": [
            {"miss": "M1", "why": "I have to look.", "answer": "not_sure"}, {"miss": "L1", "why": "It is over.", "answer": "let_go"}]}, {"nothing_changed": True}, **ON)
        [now_] = await rows(pool, "SELECT claim_id FROM understanding_claim WHERE claim_text = %s", (NEW,))
        await went_wrong(pool, "exp_held", now_["claim_id"])
        await again(rt, store, pool, 3)
        assert {r["source_ref"]: r["answer"] for r in await rows(pool, "SELECT * FROM mind_answer")} == {"mind_expectation:exp_held": "not_sure", "mind_expectation:exp_left": "let_go"}
        assert [r["answer"] for r in await rows(pool, "SELECT answer FROM understanding_miss_answer")] == ["not_answered"]
        await again(rt, store, pool, 4)
        assert "Guesses that went wrong" in model.calls[2].prompt and "Guesses that went wrong" not in model.calls[3].prompt
        await rt.close()
    go(scenario)


@pytest.mark.parametrize("switch, arm_of", [("AROUSAL_SPELL_UNDERSTANDING_ENABLED", "understanding_arm"), ("FEELING_UNDERSTANDING_ENABLED", "feeling_transition_arm")])
def test_both_halves_of_a_comparison_get_the_same_questions(monkeypatch, switch, arm_of):
    """The arm is forced, so the same moment is gathered in each half."""
    async def scenario(pool, saver, store, gpu, first, t):
        from app import understanding_store
        import orion.feeling.attention as attention

        rt, _, _ = await world(pool, saver, store, gpu, first, t, **ON)
        at = now_utc()
        ref = await add_turn(pool, "t3", at=at)
        from orion.schemas.understanding import UnderstandingRunBriefV1
        from understanding_world import brief

        got = {}
        for arm in ("shown", "held_back"):
            target = understanding_store if arm_of == "understanding_arm" else attention
            monkeypatch.setattr(target, arm_of, lambda *_: arm)
            flags = {"feeling": True} if switch.startswith("AROUSAL") else {"feeling_transitions": True}
            try:
                got[arm] = (await understanding_store.gather_run(pool, rt.runner._bus.redis.get, UnderstandingRunBriefV1.model_validate(brief(ref, at)),
                                                                 "run-x", now=now_utc(), asks_back=True, **flags))["shown"]["left"]
            except Exception as exc:  # the spell table is not part of this small world
                if "does not exist" not in str(exc):
                    raise
                pytest.skip("the arousal tables are not in this world")
        assert got["shown"] == got["held_back"] and list(got["shown"]) == ["L1"]
        await rt.close()
    go(scenario)


def test_only_a_picture_run_that_is_going_on_opens_what_it_was_asked_about_whatever_the_caller_says(monkeypatch):
    async def scenario(pool, saver, store, gpu, first, t):
        from orion.schemas.orion_pursuit import PursuitActRequestV1

        rt, _, old = await world(pool, saver, store, gpu, first, t, **ON)
        for run_id in ("mind-understanding-1", "mind-understanding-never"):   # one that is over, one that never was
            got = await Pursuits(pool, None).act(PursuitActRequestV1(op="open", turn_id=run_id, words="look into it", about="question",
                                                                     about_ref=f"understanding_claim:{old}", because="x"))
            assert got.status == "refused" and "no picture run" in got.reason
        await rows(pool, "INSERT INTO durable_admission_runs (run_id, request, created_at, updated_at) VALUES ('mind-understanding-live', '{}', now(), now()) RETURNING 1")
        for asks in ({}, {"mind-understanding-live": {(f"understanding_claim:{old}", "something else")}}):
            monkeypatch.setattr("app.pursuit_store.PICTURE_ASKS", asks)
            got = await Pursuits(pool, None).act(PursuitActRequestV1(op="open", turn_id="mind-understanding-live", words="look into it", about="question",
                                                                     about_ref=f"understanding_claim:{old}", because="x"))
            assert got.status == "refused" and "did not ask for this" in got.reason, "going on, and it was never shown this or never asked for it"
        assert await rows(pool, "SELECT 1 FROM orion_pursuit") == []
        await rt.close()
    go(scenario)


def test_the_health_page_counts_what_came_back_and_never_a_silence_as_an_answer():
    async def scenario(pool, saver, store, gpu, first, t):
        from app.expecting_health import answers_back, expecting_report

        rt, _, _ = await world(pool, saver, store, gpu, first, t, *[{"nothing_changed": True}] * 2, **ON)
        for n in (3, 4):
            await again(rt, store, pool, n)
        async with pool.connection() as conn:
            await conn.execute("INSERT INTO mind_answer (answer_id, source_ref, about_ref, run_id, shown_count, answer, answered_at) VALUES "
                               "('ma_b', 'curiosity_finding_bet:x', 'prior:p', 'r', 1, 'not_sure', now()), ('ma_a', 'act:x', 'act:x', 'r', 1, 'keep', now())")
        got = (await expecting_report(pool, days=14, now=now_utc(), on=True))["answers_back"]
        assert got == {"bad_signs": [], "by_source": {"mind_expectation": {"asked": 1, "answered": 0, "not_sure": 0, "closed_unanswered": 1, "ended": 1, "verdict": "not enough yet: 1 of 10 ended"},
                                                      "curiosity_finding_bet": {"asked": 1, "answered": 1, "not_sure": 1, "closed_unanswered": 0, "ended": 1, "verdict": "not enough yet: 1 of 10 ended"}}}
        bad = answers_back([{"source": "x", "asked": 12, "answered": 1, "not_sure": 0, "closed_unanswered": 11}])
        assert bad["bad_signs"] and bad["by_source"]["x"]["verdict"] == "asked badly"
        async with pool.connection() as conn:
            await conn.execute("DROP TABLE mind_answer")
        lost = await expecting_report(pool, days=14, now=now_utc(), on=True)
        assert "mind_answer" in lost["answers_back"]["error"] and "score" in lost, "the rest of the report stands"
        await rt.close()
    go(scenario)
