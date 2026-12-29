"""Expecting inside mind.understanding, through the real AdmissionRuntime: real checkpoints, GPU pool and tables, orion-prediction's two
tables included. Faked: the model, Prime's saved state, and orion-prediction's two calls (its own side is tested there).
Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, InProcessPool, runtime, with_database
from test_durable_run_resume_trace_postgres import _kill, _state_rows
from test_harness_smoke_postgres import drive_until_terminal
from test_understanding_poll_postgres import World
from test_understanding_run_postgres import request
from understanding_world import MINUTE, Model, add_event, add_turn, bus, claim, counts, make_tables, now_utc, rows

from app import expecting_step
from app.expecting_health import expecting_report
from app.expecting_store import read_lost_texts, RESULTS_SQL, _all, feeling_line, read_waiting
from app.understanding_shadow import UnderstandingShadow, latest
from app.understanding_store import read_picture
from orion.expecting.score import WAKE_LINE
from orion.schemas.expecting import ExpectationMenuItemV1, MindExpectationResultV1, UnderstandingMissAnswerV1
from orion.schemas.feeling import FEELING_STATE_REDIS_KEY

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
HOUR = timedelta(hours=1)
TEXT = claim()["text"]
FIRST = "mind-understanding-1"


def item(key="juniper_3h", usual=0.5, **kw):
    return ExpectationMenuItemV1(**{**dict(key=key, family="juniper_message", text=f"the thing {key} happens within 3 hours", usual=usual, usual_n=28,
                                           opened_at=now_utc(), deadline=now_utc() + 3 * HOUR), **kw})


class Prediction:
    """orion-prediction, as the contract has it: placing is by id, and a second time stores nothing new."""

    def __init__(self, pool, *items, error=None, place_error=None):
        self.pool, self.items, self.error, self.place_error = pool, items or (item(), item("other", 0.3)), error, place_error
        self.asked, self.placings = [], 0

    async def menu(self, at, words):
        self.asked.append(words)
        if self.error:
            raise self.error
        return list(self.items)

    async def place(self, guesses):
        self.placings += 1
        if self.place_error:
            raise self.place_error
        for g in guesses:
            await store_guess(self.pool, g)
        return {"stored": len(guesses), "expectation_ids": [g.expectation_id for g in guesses], "refused": {}}


async def store_guess(pool, g):
    row = {**g.model_dump(exclude={"item"}), **{{"key": "item_key", "text": "item_text"}.get(k, k): v for k, v in g.item.model_dump().items()}}
    await rows(pool, f"INSERT INTO mind_expectation ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))}) "
                     "ON CONFLICT (expectation_id) DO UPDATE SET why = EXCLUDED.why RETURNING expectation_id", tuple(row.values()))


async def settle(pool, name, *, weight, result="did_not_happen", at=None):
    row = MindExpectationResultV1(expectation_id=name, result=result, surprise_nats=1.6, weight=weight, settled_at=at or now_utc()).model_dump()
    await rows(pool, f"INSERT INTO mind_expectation_result ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))}) RETURNING expectation_id", tuple(row.values()))


async def went_wrong(pool, name, root, *, weight=-0.9, stated=0.8, usual_n=28, at=None):
    """One guess of this claim, placed and settled."""
    await rows(pool, "INSERT INTO mind_expectation (expectation_id, version_id, run_id, with_picture, claim_ids, root_claim_ids, item_key, family, item_text, "
                     "usual, usual_n, usual_kind, opened_at, deadline, word, stated, why, placed_at) VALUES (%s, 'v', %s, true, %s, %s, 'k', 'f', "
                     "'the kite comes down', 0.5, %s, 'clock', now(), now(), 'much more', %s, 'x', now()) RETURNING expectation_id",
               (name, "run-" + name, [root], [root], usual_n, stated))
    await settle(pool, name, weight=weight, at=at)


async def in_timeline(pool, name, at):
    await add_event(pool, f"expectation_result:{name}", "expectation_result", "I expected the kite to come down, and it did not happen", at=at, source_ref=name)


def guesses(*words, claims=("P1",), why="She said so."):
    return {"guesses": [{"thing": f"X{i}", "why": why, "claims": list(claims), "word": w} for i, w in enumerate(words, 1)]}


def boot(pool, saver, store, gpu, model, prediction, **switches):
    rt = runtime(pool, saver, store, gpu=gpu, **switches)
    rt.runner._bus = bus()
    rt.runner._call_verb_reply = model
    rt.expecting_client = prediction
    return rt


async def run(rt, store, run_id, ref, at):
    await rt.submit(request(run_id, ref, at))
    return (await drive_until_terminal(rt, store, run_id))["terminal"]


async def ended(rt, run_id=FIRST):
    return (await _state_rows(rt, run_id))[-1].detail


def go(scenario):
    async def inner(pool, saver, store):
        await make_tables(pool)
        t = now_utc()
        first = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        await scenario(pool, saver, store, await InProcessPool().boot(), first, t - 30 * MINUTE)
    asyncio.run(with_database(inner))


def test_a_new_picture_makes_guesses_under_a_seat_of_their_own():
    async def scenario(pool, saver, store, gpu, first, t):
        model = Model({"claims": [claim(expects="She asks about it.", within_hours=24, ends_when="I have listened.")]},
                      guesses("more", "as usual"), guesses("as usual", "as usual", claims=()))
        prediction = Prediction(pool)
        rt = boot(pool, saver, store, gpu, model, prediction)
        assert await run(rt, store, FIRST, first, t) == "completed"
        picture, shown, plain = model.calls
        assert [c.verb for c in model.calls] == ["mind_understanding_v1", "mind_expecting_v1", "mind_expecting_v1"]
        assert shown.route == plain.route == picture.route and shown.gpu_lease.lease_id == plain.gpu_lease.lease_id != picture.gpu_lease.lease_id
        holds = gpu.leases(holder=f"durable-runs:{FIRST}", kind="hold")
        assert len(holds) == 2 and {(await gpu.lease(h["lease_id"]))["status"] for h in holds} == {"released"}
        assert TEXT in shown.prompt and "Expects: She asks about it." in shown.prompt and TEXT not in plain.prompt and prediction.asked == [TEXT]
        [stored] = await rows(pool, "SELECT * FROM understanding_claim")
        assert stored["expects"] == "She asks about it." and stored["ends_when"] == "I have listened." and stored["expect_by"] > t
        placed = await rows(pool, "SELECT * FROM mind_expectation ORDER BY with_picture")
        assert [(p["with_picture"], p["word"], p["item_key"], p["root_claim_ids"]) for p in placed] == [
            (False, "as usual", "juniper_3h", []), (True, "more", "juniper_3h", [stored["claim_id"]])]
        detail = await ended(rt)
        assert detail["expecting"] == {"outcome": "placed", "menu": 2, "asked": 2, "as_usual": 1, "unread": 0, "word_from_reason": 0,
                                       "plain_asked": 2, "plain_unread": 0, "plain_word_from_reason": 0, "word_from_reason_ids": [],
                                       "contradicted": 0, "contradicted_left": 0,
                                       "chosen": 1, "placed": 1, "compared": 1}
        assert detail["wake_line"] == WAKE_LINE and TEXT not in json.dumps(detail) and "She said so" not in json.dumps(detail)
        got = await latest(pool, now_utc())
        assert got["expectation_ids"] == [placed[1]["expectation_id"]], "filled when it is read, and without the comparison"

        # The claim is in an open guess, so the next picture's guess that rests on it waits; one that rests on nothing goes.
        second = await add_turn(pool, "t2", at=now_utc(), message="And the window?", reply="It is shut.")
        model.answers = [{"keep": ["P1"], "claims": [claim("Juniper wants to know about the window too.")]}, guesses("much more", "less", claims=("P1",)), guesses("more", "more")]
        assert await run(rt, store, "mind-understanding-2", second, now_utc()) == "completed"
        assert (await ended(rt, "mind-understanding-2"))["expecting"]["outcome"] == "nothing_to_say"
        assert len(await rows(pool, "SELECT 1 FROM mind_expectation")) == 2
        await rt.close()
    go(scenario)


@pytest.mark.parametrize("fault, outcome", [
    ("prediction", "no_menu"), ("nothing", "no_menu"), ("model", "call_failed"), ("unreadable", "bad_reply"), ("place", "place_failed"),
    ("off", "off"), ("no comparison", "placed")])
def test_a_guess_that_cannot_be_made_leaves_the_picture_and_says_why(monkeypatch, fault, outcome):
    monkeypatch.setattr(expecting_step, "PLACE_WAIT_SEC", 0.0)

    async def scenario(pool, saver, store, gpu, first, t):
        answers = {"model": [RuntimeError("the gateway fell over")], "unreadable": ["no idea"], "place": [guesses("more"), guesses("less")],
                   "no comparison": [guesses("more"), "no idea"]}.get(fault, [])
        prediction = Prediction(pool, error=RuntimeError("orion-prediction is away") if fault == "prediction" else None,
                                place_error=RuntimeError("no room") if fault == "place" else None)
        if fault == "nothing":
            prediction.items = ()
        rt = boot(pool, saver, store, gpu, Model({"claims": [claim()]}, *answers), prediction,
                  **({"UNDERSTANDING_EXPECTING_ENABLED": False} if fault == "off" else {}))
        assert await run(rt, store, FIRST, first, t) == "completed"
        detail = await ended(rt)
        assert detail["outcome"] == "version" and detail["expecting"]["outcome"] == outcome
        why = {"prediction": "orion-prediction is away", "nothing": "nothing to guess", "model": "gateway fell over", "unreadable": "not JSON", "place": "no room",
               "no comparison": "no comparison"}.get(fault)
        assert why is None or why in detail["expecting"]["why"]
        assert (await counts(pool))["understanding_version"] == 1
        assert len(await rows(pool, "SELECT 1 FROM mind_expectation")) == (1 if fault == "no comparison" else 0)
        assert prediction.placings == {"place": expecting_step.PLACE_TRIES, "no comparison": 1}.get(fault, 0)
        assert all([(await gpu.lease(h["lease_id"]))["status"] == "released" for h in gpu.leases(holder=f"durable-runs:{FIRST}", kind="hold")])
        await rt.close()
    go(scenario)


def test_no_seat_in_time_ends_the_run_and_never_holds_up_the_next_picture(monkeypatch):
    monkeypatch.setattr(expecting_step, "EXPECT_DEADLINE", timedelta(seconds=5))

    async def scenario(pool, saver, store, gpu, first, t):
        rt = boot(pool, saver, store, gpu, Model({"claims": [claim()]}), Prediction(pool))
        real, asked = rt.holds.status, []

        async def status(lease_id):
            reply = await real(lease_id)
            if lease_id not in asked:
                asked.append(lease_id)
            # The second hold of the run stays in line.
            return reply if lease_id == asked[0] else reply.model_copy(update={"status": "queued", "grant": None})

        rt.holds.status = status
        await rt.submit(request(FIRST, first, t))
        for _ in range(40):
            await rt._drive(await store.get_run(FIRST))
            if len(asked) > 1:
                break
            await asyncio.sleep(0.05)
        row = await store.get_run(FIRST)
        assert len(asked) == 2 and row["terminal"] is None, "it waits for a seat to guess with"
        w = World(pool)
        await add_turn(pool, "t2", at=w.t)
        assert await w.tick(2 * MINUTE) == "submitted", "its picture is stored, so it is not in the way of the next one"
        await rows(pool, "DELETE FROM durable_admission_runs WHERE run_id = %s RETURNING run_id", (w.sent[-1].run_id,))

        await asyncio.sleep(5)
        assert (await drive_until_terminal(rt, store, FIRST))["terminal"] == "completed"
        detail = await ended(rt)
        assert detail["outcome"] == "version" and detail["expecting"]["outcome"] == "no_seat" and "in time" in detail["expecting"]["why"]
        assert await rows(pool, "SELECT 1 FROM mind_expectation") == []
        await rt.close()
    go(scenario)


@pytest.mark.parametrize("when", ["right_after_the_picture", "while_the_model_answers", "after_it_was_placed"])
def test_killed_and_resumed_it_places_one_set(when):
    async def scenario(pool, saver, store, gpu, first, t):
        there = asyncio.Event()

        class Stuck(Model):
            async def __call__(self, *args, **kwargs):
                if when == "while_the_model_answers" and len(self.calls) == 1:
                    there.set()
                    await asyncio.Event().wait()
                return await super().__call__(*args, **kwargs)

        class Dies(Prediction):
            async def menu(self, at, words):
                if when == "right_after_the_picture":
                    there.set()
                    await asyncio.Event().wait()
                return await super().menu(at, words)

            async def place(self, got):
                await super().place(got)
                there.set()
                await asyncio.Event().wait()

        answers = [guesses("more", "less", claims=()), guesses("less", "less", claims=())]
        dead = boot(pool, saver, store, gpu, Stuck({"claims": [claim()]}, *answers), Dies(pool))
        await dead.submit(request(FIRST, first, t))
        driver = asyncio.create_task(drive_until_terminal(dead, store, FIRST))
        await asyncio.wait_for(there.wait(), 20)
        await _kill(dead, driver)
        before = await rows(pool, "SELECT * FROM mind_expectation ORDER BY expectation_id")
        assert len(before) == (4 if when == "after_it_was_placed" else 0)

        assert (await counts(pool))["understanding_version"] == 1, "the picture was stored before the kill"

        # Asked again it would say something else. What was in the checkpoint is what stands.
        alive = boot(pool, saver, store, gpu, Model() if when == "after_it_was_placed" else Model(*answers), Prediction(pool))
        assert (await drive_until_terminal(alive, store, FIRST))["terminal"] == "completed"
        after = await rows(pool, "SELECT * FROM mind_expectation ORDER BY expectation_id")
        assert len(after) == 4 and (after == before or not before) and (await counts(pool))["understanding_version"] == 1
        assert (await ended(alive))["expecting"]["outcome"] == "placed"
        await alive.close()
    go(scenario)


def test_a_word_against_its_reason_is_asked_about_once_and_then_says_nothing():
    async def scenario(pool, saver, store, gpu, first, t):
        odd = guesses("less", "less", why="She asked for it, so more likely.", claims=())
        half = {"guesses": [*guesses("more", why="She asked for it, so more likely.", claims=())["guesses"], odd["guesses"][1]]}
        model = Model({"claims": [claim()]}, odd, half, guesses("as usual", "as usual"))
        rt = boot(pool, saver, store, gpu, model, Prediction(pool))
        assert await run(rt, store, FIRST, first, t) == "completed"
        assert "contradicted itself for X1, X2" in model.calls[2].prompt and len(model.calls) == 4
        placed = await rows(pool, "SELECT item_key, word FROM mind_expectation WHERE with_picture")
        assert [tuple(p.values()) for p in placed] == [("juniper_3h", "more")]
        got = (await ended(rt))["expecting"]
        assert (got["contradicted"], got["contradicted_left"], got["as_usual"]) == (2, 1, 1)
        await rt.close()
    go(scenario)


@pytest.mark.parametrize("why, compared, unread", [("She asked for it, so more likely.", 1, 0), ("She asked for it.", 0, 2)])
def test_a_comparison_without_its_words_is_read_from_its_reasons_or_counted_as_unread(why, compared, unread):
    async def scenario(pool, saver, store, gpu, first, t):
        no_words = {"guesses": [{k: v for k, v in g.items() if k != "word"} for g in guesses("more", "more", why=why, claims=())["guesses"]]}
        rt = boot(pool, saver, store, gpu, Model({"claims": [claim()]}, guesses("more", "as usual", why=""), no_words), Prediction(pool))
        assert await run(rt, store, FIRST, first, t) == "completed"
        got = (await ended(rt))["expecting"]
        plain = await rows(pool, "SELECT expectation_id, word FROM mind_expectation WHERE NOT with_picture")
        assert (got["placed"], got["compared"], got["plain_unread"], got["as_usual"], len(plain)) == (1, compared, unread, 1, compared)
        assert (got["asked"], got["plain_asked"], got["unread"], got["word_from_reason"], got["plain_word_from_reason"]) == (2, 2, 0, 0, 2 * compared)
        assert got["word_from_reason_ids"] == [p["expectation_id"] for p in plain]
        await rt.close()
    go(scenario)


def test_a_comparison_by_another_model_is_not_counted_as_asked():
    class Two(Model):
        async def __call__(self, verb, metadata, route, **kw):
            got = await super().__call__(verb, metadata, route, **kw)
            return {**got, "model": f"model {len(self.calls)}"}

    async def scenario(pool, saver, store, gpu, first, t):
        rt = boot(pool, saver, store, gpu, Two({"claims": [claim()]}, guesses("more", "as usual", why=""), guesses("more", "more", why="")), Prediction(pool))
        assert await run(rt, store, FIRST, first, t) == "completed"
        got = (await ended(rt))["expecting"]
        assert (got["placed"], got["compared"], got["asked"], got["plain_asked"], got["plain_unread"]) == (1, 0, 2, 0, 0)
        await rt.close()
    go(scenario)


async def first_picture(pool, saver, store, gpu, first, t):
    model = Model({"claims": [claim()]})
    rt = boot(pool, saver, store, gpu, model, Prediction(pool, error=RuntimeError("no guesses in this test")))
    assert await run(rt, store, FIRST, first, t) == "completed"
    [stored] = await rows(pool, "SELECT * FROM understanding_claim")
    return rt, model, stored["claim_id"]


def test_a_miss_comes_back_with_its_record_and_the_new_claim_answers_it():
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, old = await first_picture(pool, saver, store, gpu, first, t)
        assert "Guesses that went wrong" not in model.calls[0].prompt
        await went_wrong(pool, "exp_a", old)
        # No new event but the result itself, which the new claim may cite.
        await add_event(pool, "expectation_result:exp_a", "expectation_result", "I expected the kite to come down, and it did not happen", at=now_utc() - 2 * MINUTE,
                        source_ref="exp_a")

        class Answers(Model):
            async def __call__(self, verb, metadata, route, **kw):
                prompt = metadata["understanding_prompt"]
                found = "E" + prompt.split("This result is E")[1].split(".")[0]
                self.answers = [{"claims": [claim("The kite stays up until the wind drops.", found, replaces="P1")],
                                 "answers": [{"miss": "M1", "why": "It was the wind.", "answer": "changed"}]}]
                return await super().__call__(verb, metadata, route, **kw)

        rt.runner._call_verb_reply = second = Answers()
        assert await run(rt, store, "mind-understanding-2", "expectation:exp_a", now_utc()) == "completed"
        prompt = second.calls[0].prompt
        assert "M1 (from P1) I expected" in prompt and "It usually happens 50 times in 100, counted on 28 cases, and I made it 80. It did not happen." in prompt
        assert "1 guesses counted, 0 did better than the usual rate, record -0.90" in prompt
        [new] = await rows(pool, "SELECT * FROM understanding_claim WHERE claim_id <> %s", (old,))
        [answer] = await rows(pool, "SELECT * FROM understanding_miss_answer")
        assert set(answer) == set(UnderstandingMissAnswerV1.model_fields)
        assert (answer["answer"], answer["new_claim_id"], answer["reason"], answer["root_claim_id"], answer["shown_count"]) == (
            "changed", new["claim_id"], "It was the wind.", old, 1)
        assert answer["record_before"] == pytest.approx(-0.9) and answer["wake_line"] == WAKE_LINE
        detail = await ended(rt, "mind-understanding-2")
        assert detail["misses_shown"] == 1 and detail["miss_answers"] == {"changed": 1}
        async with pool.connection() as conn:  # the first picture was made before claims were asked what they expect
            await conn.execute("UPDATE understanding_claim SET expects = CASE WHEN claim_id = %s THEN NULL ELSE 'It stays up.' END", (old,))
            await conn.execute("UPDATE understanding_version SET elapsed_ms = 900")  # the fake model can take 0 ms, which reads as no model call
        report = await expecting_report(pool, days=14, now=now_utc(), on=True)
        assert report["claims_that_expect"] == {"with_expects": 1, "of": 1, "share": 1.0, "older_not_counted": 1}, "older pictures are not blamed"
        async with pool.connection() as conn:
            await conn.execute("UPDATE understanding_claim SET expects = NULL")
        never = await expecting_report(pool, days=14, now=now_utc(), on=True)
        assert never["claims_that_expect"]["share"] == 0 and "Fix the picture prompt" in " ".join(never["bad_signs"]), "a prompt that never works is still said"
        assert report["misses"]["answers"]["changed"] == 1 and report["claims_ended"] == {"with_a_record": 1, "below_zero": 1, "record_lost": 0}
        await rt.close()
    go(scenario)


def test_a_miss_nobody_answers_is_shown_twice_and_then_closed():
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, old = await first_picture(pool, saver, store, gpu, first, t)
        await went_wrong(pool, "exp_a", old)
        model.answers = [{"nothing_changed": True}, {"nothing_changed": True, "answers": [{"miss": "M1", "answer": "bad_luck"}]}]
        for i in (2, 3):
            assert await run(rt, store, f"mind-understanding-{i}", "expectation:exp_a", now_utc()) == "completed"
        got = await rows(pool, "SELECT shown_count, answer, reason FROM understanding_miss_answer ORDER BY answered_at")
        assert [(r["shown_count"], r["answer"]) for r in got] == [(1, "not_answered"), (2, "not_answered")] and "without a reason" in got[1]["reason"]
        assert await run(rt, store, "mind-understanding-4", "away:x", now_utc()) == "completed" and len(model.calls) == 3, "it is not shown a third time"
        await rt.close()
    go(scenario)


def test_the_same_words_again_are_the_same_record():
    """Dropped and written again, a claim gets a new id. Its guesses and their answers still belong to it."""
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, old = await first_picture(pool, saver, store, gpu, first, t)
        await went_wrong(pool, "exp_a", old)
        model.answers = [{"answers": [{"miss": "M1", "why": "She had asked about something else.", "answer": "dropped"}]}]
        assert await run(rt, store, "mind-understanding-2", "expectation:exp_a", now_utc()) == "completed"
        [answer] = await rows(pool, "SELECT answer FROM understanding_miss_answer")
        assert answer["answer"] == "dropped" and [d["reason"] for d in (await rows(pool, "SELECT dropped_claims FROM understanding_miss"))[0]["dropped_claims"]] == ["contradicted"]
        second = await add_turn(pool, "t2", at=now_utc())
        model.answers = [{"claims": [claim()]}]
        assert await run(rt, store, "mind-understanding-3", second, now_utc()) == "completed"
        async with pool.connection() as conn:
            _, [again] = await read_picture(conn)
            assert again.claim_id != old and (await read_waiting(conn, [again], line=WAKE_LINE, now=now_utc()))[0] == [], "what was answered stays answered"
        await went_wrong(pool, "exp_b", old, weight=-0.5)
        async with pool.connection() as conn:
            [[back], _] = await read_waiting(conn, [again], line=WAKE_LINE, now=now_utc())
            [seen, _] = await _all(conn, RESULTS_SQL, {"roots": [old]})
            assert {"family", "orion_can_cause", "event_id"} <= set(seen), "orion/expecting/view.py reads them"
        assert (back.expectation_id, back.claim_id, back.root_claim_id, back.record) == ("exp_b", again.claim_id, old, pytest.approx(-1.4))
        await rt.close()
    go(scenario)


def test_a_miss_orion_explained_does_not_help_to_put_the_claim_out():
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, old = await first_picture(pool, saver, store, gpu, first, t)
        await went_wrong(pool, "exp_a", old, weight=-1.6)
        model.answers = [{"answers": [{"miss": "M1", "why": "It never said when she would ask.", "answer": "wrong_link"}]}]
        assert await run(rt, store, "mind-understanding-2", "expectation:exp_a", now_utc()) == "completed"
        await went_wrong(pool, "exp_b", old, weight=-1.6)
        async with pool.connection() as conn:
            _, [held] = await read_picture(conn)
            [back], lost = await read_waiting(conn, [held], line=WAKE_LINE, now=now_utc())
            assert (back.expectation_id, back.record, back.aside, lost) == ("exp_b", pytest.approx(-1.6), 1, [])
            assert await read_lost_texts(conn, [held.claim_text]) == set()
        await rt.close()
    go(scenario)


def test_a_record_that_is_lost_takes_the_claim_out_and_its_words_do_not_come_back():
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, old = await first_picture(pool, saver, store, gpu, first, t)
        for i in range(4):
            await went_wrong(pool, f"exp_{i}", old, weight=-0.8)
        model.answers = [{"keep": ["P1"], "answers": [{"miss": f"M{i}", "why": "She was out.", "answer": "bad_luck"} for i in range(1, 5)]}]
        assert await run(rt, store, "mind-understanding-2", "expectation:exp_0", now_utc()) == "completed"
        [miss] = await rows(pool, "SELECT * FROM understanding_miss")
        assert [d["reason"] for d in miss["dropped_claims"]] == ["record_lost"]
        answers = await rows(pool, "SELECT answer, reason, record_before FROM understanding_miss_answer")
        assert {a["answer"] for a in answers} == {"not_answered"} and all("not accepted" in a["reason"] for a in answers)

        second = await add_turn(pool, "t2", at=now_utc(), message="The fan again.")
        model.answers = [{"claims": [claim(), claim("Juniper spoke about the fan once more.")]}]
        assert await run(rt, store, "mind-understanding-3", second, now_utc()) == "completed"
        async with pool.connection() as conn:
            version, claims = await read_picture(conn)
        assert [c.claim_text for c in claims] == ["Juniper spoke about the fan once more."] and version["refused_claims_by_reason"] == {"record_lost": 1}
        await rt.close()
    go(scenario)


def test_a_lost_claim_whose_misses_did_not_fit_in_the_prompt_is_asked_about_before_it_leaves():
    async def scenario(pool, saver, store, gpu, first, t):
        await add_event(pool, "prime_thought:kettle", label="the kettle clicks at night", at=t)
        model = Model({"claims": [claim("Juniper waits for me to listen to the fan.", "E1"), claim("The kettle is what clicks, not the shelf.", "E2")]})
        rt = boot(pool, saver, store, gpu, model, Prediction(pool, error=RuntimeError("no guesses in this test")))
        assert await run(rt, store, FIRST, first, t) == "completed"
        ids = {r["claim_text"].split()[0]: r["claim_id"] for r in await rows(pool, "SELECT claim_id, claim_text FROM understanding_claim")}
        for i in range(7):
            await went_wrong(pool, f"exp_a{i}", ids["Juniper"], weight=-0.8, stated=0.95)
        for i in range(4):
            await went_wrong(pool, f"exp_b{i}", ids["The"], weight=-0.8, stated=0.6)
        model.answers = [{"nothing_changed": True}, {"nothing_changed": True}]
        gone = []
        for i in (2, 3):
            assert await run(rt, store, f"mind-understanding-{i}", "expectation:exp_a0", now_utc()) == "completed"
            asked = {r["root_claim_id"] for r in await rows(pool, "SELECT root_claim_id FROM understanding_miss_answer WHERE run_id = %s", (f"mind-understanding-{i}",))}
            dropped = await rows(pool, "SELECT d->>'claim_id' AS id, d->>'reason' AS reason FROM (SELECT jsonb_array_elements(dropped_claims) AS d, created_at "
                                       "FROM understanding_miss UNION ALL SELECT jsonb_array_elements(dropped_claims), created_at FROM understanding_version) x")
            gone.append((asked, {(d["id"], d["reason"]) for d in dropped}))
        roots = dict(zip(("a", "b"), (ids["Juniper"], ids["The"])))
        assert gone[0][0] == {roots["a"]} and {reason for _, reason in gone[0][1]} == {"record_lost"} and len(gone[0][1]) == 1
        assert gone[1][0] == {roots["b"]} and len(gone[1][1]) == 2, "the second claim leaves once it was asked about"
        await rt.close()
    go(scenario)


def test_a_claim_whose_time_is_up_is_asked_about_twice_and_then_leaves():
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, old = await first_picture(pool, saver, store, gpu, first, t)
        await rows(pool, "UPDATE understanding_claim SET expects = 'She asks about it.', expect_by = %s RETURNING claim_id", (now_utc() - 3 * MINUTE,))
        model.answers = [{"nothing_changed": True}, {"nothing_changed": True}]
        assert await run(rt, store, "mind-understanding-2", "away:a", now_utc()) == "completed"
        assert "Time is up:\nP1 expected: She asks about it." in model.calls[-1].prompt and (await counts(pool))["understanding_miss"] == 1
        assert await run(rt, store, "mind-understanding-3", "away:b", now_utc()) == "completed"
        [last] = await rows(pool, "SELECT * FROM understanding_miss WHERE dropped_claims <> '[]'::jsonb")
        assert [d["reason"] for d in last["dropped_claims"]] == ["time_up"]
        await rt.close()
    go(scenario)


def test_unread_guesses_cost_the_misses_and_never_the_picture():
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, old = await first_picture(pool, saver, store, gpu, first, t)
        async with pool.connection() as conn:
            await conn.execute("DROP TABLE mind_expectation CASCADE")
        second = await add_turn(pool, "t2", at=now_utc())
        model.answers = [{"claims": [claim("Juniper asks for the fan a second time.")]}]
        assert await run(rt, store, "mind-understanding-2", second, now_utc()) == "completed"
        assert (await counts(pool))["understanding_version"] == 2
        got = await latest(pool, now_utc())
        assert got["expectation_ids"] == [] and "mind_expectation" in got["expectations_unread"]
        w = World(pool)
        assert await w.tick() == "nothing_new" and "mind_expectation" in w.poller.health()["misses_error"]
        assert "mind_expectation" in (await expecting_report(pool, days=14, now=now_utc(), on=True))["error"]
        await rt.close()
    go(scenario)


def test_only_a_big_miss_starts_a_run_once_and_feeling_moves_the_line():
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, old = await first_picture(pool, saver, store, gpu, first, t)
        line = [None]

        async def scripted(_redis_get):
            return line[0]

        import app.understanding_poll as poll
        real, poll.feeling_line = poll.feeling_line, scripted
        try:
            w = World(pool)
            await went_wrong(pool, "exp_small", old, stated=0.7, weight=-0.51)  # what happened had been given 30 in 100
            await in_timeline(pool, "exp_small", w.t - 2 * MINUTE)
            line[0] = WAKE_LINE
            assert await w.tick() == "nothing_new"
            line[0] = 0.33
            assert await w.tick() == "submitted"
            brief = w.sent[-1].brief
            assert (brief.trigger_kind, brief.trigger_ref, brief.wake_line) == ("expectation_miss", "expectation:exp_small", 0.33)
            assert await w.tick() == "in_flight"
            await w.ends("completed", "nothing_changed")
            assert await w.tick() == "nothing_new", "one run for one miss"
            await went_wrong(pool, "exp_big", old, weight=-1.5, stated=0.95)
            await in_timeline(pool, "exp_big", w.t - 2 * MINUTE)
            await add_turn(pool, "t9", at=w.t - 2 * MINUTE, arrived=w.t)
            assert await w.tick(2 * MINUTE) == "submitted" and w.sent[-1].brief.trigger_kind == "chat_turn", "a message comes first, and its run shows the miss too"
            await w.ends("completed", "nothing_changed")
            w.poller.expecting = False
            assert await w.tick() == "nothing_new", "switched off, a miss starts nothing"
            w.poller.expecting = True
            await rows(pool, "INSERT INTO durable_admission_runs (run_id, request, terminal, created_at, updated_at) SELECT 'mind-understanding-x' || i, '{}', "
                             "'completed', %s, %s FROM generate_series(1, 6) i RETURNING run_id", (w.t, w.t))
            assert await w.tick() == "capped" and w.poller.last.trigger_ref == "expectation:exp_big", "it counts in the same six an hour"
        finally:
            poll.feeling_line = real
        await rt.close()
    go(scenario)


def test_a_miss_starts_its_run_when_its_result_is_in_the_timeline_or_after_half_an_hour():
    """The chronicle is five minutes behind. A run that starts at once could not cite the result, so its new claim would not be linked."""
    async def scenario(pool, saver, store, gpu, first, t):
        rt, model, old = await first_picture(pool, saver, store, gpu, first, t)
        w = World(pool)
        await went_wrong(pool, "exp_a", old, weight=-1.5, stated=0.95, at=w.t)
        assert await w.tick(MINUTE) == "nothing_new", "it settled a minute ago"
        assert await w.tick(28 * MINUTE) == "nothing_new"
        await in_timeline(pool, "exp_a", w.t)
        assert await w.tick(MINUTE / 2) == "nothing_new", "a run's window ends a minute back, so this event is not in it yet"
        assert await w.tick(MINUTE / 2) == "submitted" and w.sent[-1].brief.trigger_ref == "expectation:exp_a"
        await w.ends("completed", "nothing_changed")
        await went_wrong(pool, "exp_b", old, weight=-1.5, stated=0.95, at=w.t)
        assert await w.tick(29 * MINUTE) == "nothing_new"
        assert await w.tick(MINUTE) == "submitted" and w.sent[-1].brief.trigger_ref == "expectation:exp_b", "a chronicle that stands still holds nothing up"
        await rt.close()
    go(scenario)


def test_the_line_is_read_from_feelings_own_state(monkeypatch):
    import app.expecting_store as store

    asked = []

    async def get(key):
        asked.append(key)
        return "raw"

    async def away(key):
        raise RuntimeError("redis is away")

    class Frame:
        class readout:
            activation = 1.0

    monkeypatch.setattr(store, "parse_feeling_frame", lambda raw: Frame if raw == "raw" else None)
    assert asyncio.run(feeling_line(get)) == pytest.approx(0.33) and asked == [FEELING_STATE_REDIS_KEY]
    Frame.readout.activation = None
    assert asyncio.run(feeling_line(get)) == WAKE_LINE and asyncio.run(feeling_line(away)) == WAKE_LINE


def test_the_shadow_passes_the_switch_on():
    common = dict(pool=None, redis_getter=lambda: None, submit=None, judge=None, notify=None)
    assert UnderstandingShadow(**common, expecting=False).poller.expecting is False and UnderstandingShadow(**common).poller.expecting is True
