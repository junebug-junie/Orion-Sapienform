"""The command that reads the attention winner test (issue #5221), on real Postgres with made-up rows: it refuses while the test
runs, it never reads an arm before the end, and a whole made-up trial comes out with the verdict it was built to have.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). The grader tests need no database."""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "evals")]

import attention_win_report as rep  # noqa: E402
from orion.attention import win_offers as wo  # noqa: E402
from orion.attention import win_report as wr  # noqa: E402
from orion.evals.leased_llm import LaneUnavailable, OperatorLane  # noqa: E402
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef  # noqa: E402
from orion.core.bus.codec import OrionCodec  # noqa: E402
from orion.gpu_pool.client import Lease  # noqa: E402
from orion.schemas.gpu_pool import GpuLeaseGrantV1  # noqa: E402
from test_attention_win_offers import Bench  # noqa: E402
from test_experience_now_postgres import pytestmark as needs_db, with_db  # noqa: E402

T = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
M, H = timedelta(minutes=1), timedelta(hours=1)
MODEL = "/models/gguf/Some-27B-Q4.gguf"


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(rep, "RETRY_SEC", 0)


def asker(ask):
    """The grader's seat, already granted."""
    @asynccontextmanager
    async def cm():
        yield ask, {"lease_id": "lease-1", "role": "agent-gpu2"}
    return cm


THINGS = {"node:prediction.room": ("office temperature", "the office ran two degrees warmer than forecast"),
          "node:substrate.perception": ("office camera", "a red chair came into view of the camera"),
          "world:hub": ("music page", "Juniper opened a page about music"),
          "node:substrate.street": ("street car", "a white car stopped in the street"),
          "node:substrate.strain": ("body strain", "my body went under strain from heat")}
TABLES = """
ALTER TABLE grammar_acts ADD COLUMN IF NOT EXISTS parent_act_id varchar;
DROP TABLE IF EXISTS want_ledger;
CREATE TABLE want_ledger (decision_id text, want_id text, family text, outcome text, decided_at timestamptz, decision jsonb);
DROP TABLE IF EXISTS orion_turn_step;
CREATE TABLE orion_turn_step (correlation_id text, step_index int, kind text, summary text, step jsonb, recorded_at timestamptz);
DROP TABLE IF EXISTS curiosity_focus_request;
CREATE TABLE curiosity_focus_request (focus_id uuid, question text, why text, chat_correlation_id text, created_at timestamptz);
DROP TABLE IF EXISTS llm_call_usage;
CREATE TABLE llm_call_usage (route text, model text, outcome text, recorded_at timestamptz);
"""


class Db:
    """The command's two ports on the test pool. Keeps every statement it was sent."""

    def __init__(self, bench):
        self.b, self.sent = bench, []

    async def rows(self, sql, **p):
        self.sent.append(sql)
        async with self.b.pool.connection() as conn:
            return await (await conn.execute(sql, p)).fetchall()

    async def write(self, sql, **p):
        self.sent.append(sql)
        async with self.b.pool.connection() as conn:
            await conn.execute(sql, p)


async def good_grader(prompt):
    """Never shown a label, an id or a ref. Reads like a person would: the topic word in the text picks the description it belongs to."""
    if prompt == rep.PREFLIGHT:
        return "3", MODEL
    for leak in ("scene change", "prediction error", "attention_win", "win1", "node:"):
        assert leak not in prompt, leak
    text, _, rest = prompt.partition("\n\nWhich of these")
    said = next((d for topic, d in THINGS.values() if topic in text), None)
    for n in range(1, 5):
        if said and f"{n}. {said}" in rest:
            return str(n), MODEL
    return "1", MODEL


async def trial(b, wins, offered_rate=2, held_rate=10):
    """A made-up test: one proof offer, then counted wins 6 hours apart, arms in turn. Every ``rate``-th win of an arm is
    followed by a question about the thing that won (offered) or about something else (held back)."""
    import temporal_self_fixture_db as fdb
    for s in fdb.statements(TABLES):
        await b.sql(s)
    ins = ("INSERT INTO attention_win_offer (win_id, test_id, source, loop_id, first_row_at, won_at, what_happened, salience, counted,"
           " arm, proof, offered_at, market_outcome, market_reason) VALUES (%s, 't', %s, %s, %s, %s, %s, 0.95, %s, %s, %s, %s, %s, 'r')")
    await b.sql(ins, "proof", "world:hub", "l", T, T, "x", False, None, True, T, "funded")
    await b.sql("INSERT INTO prime_thought_attention (thought_id, thought_at, woke_ref, line_absent, did_something, prime_reads)"
                " VALUES ('p', %s, %s, 'x', true, ARRAY['A', 'B'])", T + 5 * M, wo.offer_ref("proof"))
    names = list(THINGS)
    seen = {"offered": 0, "held_back": 0}
    for i in range(wins):
        arm, source, at = ("offered", "held_back")[i % 2], names[(i // 2 + i) % 5], T + 6 * (i + 1) * H
        topic, happened = THINGS[source]
        on = arm == "offered"
        await b.sql(ins, f"win{i}", source, f"loop{i}", at - 3 * M, at, happened, True, arm, False, at + M if on else None,
                    "funded" if on else None)
        if on:
            await b.sql("INSERT INTO prime_thought_attention (thought_id, thought_at, woke_ref, line_absent, did_something)"
                        " VALUES (%s, %s, %s, 'x', true)", f"th{i}", at + 5 * M, wo.offer_ref(f"win{i}"))
        n, seen[arm] = seen[arm], seen[arm] + 1
        if n % (offered_rate if on else held_rate) == 0:
            focus = f"00000000-0000-0000-0000-{i:012d}"
            about = topic if on else THINGS[names[n % 5]][0]
            await b.sql("INSERT INTO curiosity_focus_request VALUES (%s, %s, 'I want to know', %s, %s)", focus,
                        f"What is going on with the {about}? Room camera scene change. Prediction room prediction error.", f"prime:th{i}", at + 6 * M)
            await b.sql("INSERT INTO grammar_acts (act_id, trace_id, level, actor, verb, object_ref, opened_at)"
                        " VALUES (%s, 't', 'act', 'prime', 'ask', %s, %s)", f"ask{i}", f"curiosity_focus:{focus}", at + 6 * M)
    last = T + 6 * wins * H
    await b.sql("INSERT INTO substrate_attention_broadcast_log VALUES ('x', %s, '{}')", last)
    return last


def run(fn):
    async def go(pool):
        b = Bench(pool)
        await b.setup()
        await fn(b, Db(b))
    with_db(go)


@needs_db
def test_it_refuses_while_the_test_runs_and_reads_no_arm(tmp_path):
    async def go(b, db):
        last = await trial(b, 20)
        with pytest.raises(SystemExit, match="REFUSED"):
            await rep.final(db.rows, db.write, asker(good_grader), test_id="t", now=last + 5 * H, out=tmp_path, model_part="27B")
        assert db.sent and not any("arm" in s.split() or "arm," in s for s in db.sent)
        assert list(tmp_path.iterdir()) == []
    run(go)


@needs_db
def test_it_waits_for_the_last_window_to_close(tmp_path):
    async def go(b, db):
        last = await trial(b, wo.TARGET_COUNTED)
        with pytest.raises(SystemExit, match="REFUSED"):
            await rep.final(db.rows, db.write, asker(good_grader), test_id="t", now=last + 2 * H, out=tmp_path, model_part="27B")
    run(go)


@needs_db
def test_a_dry_run_gives_back_counts_only():
    async def go(b, db):
        last = await trial(b, 20)
        got = []

        async def rows(sql, **p):
            out = await db.rows(sql, **p)
            got.extend(out)
            return out

        lines = await rep.dry_run(rows, "t", last)
        assert "counted 20 of 166; over: False" in lines[0] and "query wins: 21 rows" in lines
        assert not any({"arm", "win_id", "source", "why_not"} & set(r) for r in got)
        assert not any(w in " ".join(lines) for w in ("offered", "held", "node:", "win0"))
    run(go)


@needs_db
def test_a_made_up_trial_that_works_passes_both_questions_and_a_second_run_changes_nothing(tmp_path):
    async def go(b, db):
        last = await trial(b, wo.TARGET_COUNTED)
        kw = dict(test_id="t", now=last + 4 * H, out=tmp_path, model_part="27B")
        text = await rep.final(db.rows, db.write, asker(good_grader), **kw)
        assert "**Decision: KEEP IT, with 10%" in text and "Offered: 42 of 83 (51%)" in text and "Held back: 9 of 83 (11%)" in text
        assert "Right answers after offers: 42 of 42" in text and MODEL in text
        drawn = await b.sql("SELECT win_id, question2_choices::text AS c FROM attention_win_offer WHERE question2_choices IS NOT NULL ORDER BY 1")
        assert len(drawn) == 42 + 9

        assert "It held a GPU seat" in text and "lease: lease-1 on agent-gpu2" in text and "0 failed" in text
        book = json.loads((tmp_path / "grades.json").read_text())
        assert book["model"] == MODEL and book["runs"][0]["easy_question"]["pick"] == 2
        assert all("Which of these four events" in a["prompt"] and a["pick"] in (0, 1, 2, 3) for a in book["answers"].values())

        def no_seat():
            raise AssertionError("everything is graded: no seat is needed")

        assert await rep.final(db.rows, db.write, no_seat, **kw) == text == (tmp_path / "report.md").read_text()
        assert drawn == await b.sql("SELECT win_id, question2_choices::text AS c FROM attention_win_offer WHERE question2_choices IS NOT NULL"
                                    " ORDER BY 1")
    run(go)


def test_a_rehearsal_grades_made_up_moves_and_reads_no_table(tmp_path, capsys):
    key = dict(zip(rep.REHEARSAL_MOVES, "1234"))

    async def ask(prompt):
        return ("3" if prompt == rep.PREFLIGHT else key[prompt.split("\n")[1]]), MODEL

    said = asyncio.run(rep.rehearse(asker(ask), tmp_path, "27B"))
    assert said.startswith("4 of 4 made-up moves matched") and "lease-1" in said and "rehearsal.json" in said
    assert capsys.readouterr().out.count("raw reply") == 5 and [p.name for p in tmp_path.iterdir()] == ["rehearsal.json"]


@needs_db
def test_no_gpu_seat_means_no_report_and_no_decision(tmp_path):
    async def go(b, db):
        last = await trial(b, wo.TARGET_COUNTED)

        @asynccontextmanager
        async def no_seat():
            raise LaneUnavailable("the queue wait ran out")
            yield

        with pytest.raises(LaneUnavailable):
            await rep.final(db.rows, db.write, no_seat, test_id="t", now=last + 4 * H, out=tmp_path, model_part="27B")
        assert list(tmp_path.iterdir()) == []
    run(go)


def test_the_named_seat_is_the_one_asked_for(monkeypatch):
    asked = []

    @asynccontextmanager
    async def lane(name, **kw):
        asked.append((name, kw["holder"]))
        raise LaneUnavailable("busy")
        yield

    monkeypatch.setattr(rep, "operator_lane", lane)

    async def go(*args):
        async with rep.cortex_asker(None, *args):
            pass

    for args in ((), ("agent-deep",)):
        with pytest.raises(LaneUnavailable):
            asyncio.run(go(*args))
    assert asked == [("agent-gpu2", rep.HOLDER), ("agent-deep", rep.HOLDER)]


@pytest.fixture
def seat(monkeypatch):
    """A granted seat and a cortex that never answers: (recall it with N seconds of grace, the wait of each call sent)."""
    lease = Lease("hold-1", GpuLeaseGrantV1(lease_id="hold-1", generation=1, role="agent-gpu2", cards=["gpu2"],
                                            url="http://worker.invalid", served_by="w"))
    waits = []

    @asynccontextmanager
    async def lane(name, **kw):
        yield OperatorLane(lane=name, route="operator_agent_gpu2", holder=kw["holder"], gateway="", lease=lease)

    class Bus:
        async def rpc_request(self, channel, env, *, reply_channel, timeout_sec):
            waits.append(timeout_sec)
            assert env.payload["options"]["gateway_read_timeout_sec"] == timeout_sec - 10   # a stuck call must not outlive the seat
            raise TimeoutError("not answered")

    def left(sec):
        lease.recall_by = datetime.now(timezone.utc) + timedelta(seconds=sec)
        lease.recalled.set()

    monkeypatch.setattr(rep, "operator_lane", lane)
    return left, waits, Bus()


def test_a_recalled_seat_is_used_until_shortly_before_the_pools_deadline(seat):
    """The first live rehearsal was asked for its seat after 15 s, had 10 minutes to finish, and stopped at once."""
    left, waits, bus = seat

    async def go():
        async with rep.cortex_asker(bus) as (ask, _):
            for sec in (None, 600, 100):
                if sec:
                    left(sec)
                with pytest.raises(TimeoutError):
                    await ask("p")
            left(rep.LAST_CALL_SEC - 1)
            with pytest.raises(rep.LaneRecalled):
                await ask("p")

    asyncio.run(go())
    assert waits[:2] == [rep.ASK_TIMEOUT_SEC + 10] * 2 and 85 < waits[2] <= 100 - rep.GIVE_BACK_SEC and len(waits) == 3


def test_the_record_says_a_recall_came_and_what_was_still_graded(seat, tmp_path):
    left, _, _ = seat
    sent = []

    class Answers:
        codec = OrionCodec()

        async def rpc_request(self, channel, env, *, reply_channel, timeout_sec):
            sent.append(timeout_sec)
            if len(sent) == 2:
                left(600)          # asked for the seat back while the first move is graded
            if len(sent) == 4:
                left(30)           # and the time is nearly over after the third
            body = {"ok": True, "final_text": "3", "steps": [{"result": {"LLMGatewayService": {"content": "3", "model_used": MODEL}}}]}
            return {"data": self.codec.encode(BaseEnvelope(kind="cortex.orch.result", source=ServiceRef(name="t"), payload=body))}

    async def go():
        async with rep.cortex_asker(Answers()) as (ask, info):
            await rep.grade(ask, [item(n, f"p{n}") for n in range(5)], tmp_path / "g.json", "27B", info)

    with pytest.raises(rep.LaneRecalled):
        asyncio.run(go())
    book = json.loads((tmp_path / "g.json").read_text())
    run_ = book["runs"][0]
    assert len(book["answers"]) == 3 and (run_["calls"], run_["failed"]) == (4, 0)
    assert run_["seat"]["recall"]["calls_after"] == 2 and run_["seat"]["recall"]["recall_by"]
    assert all(datetime.fromisoformat(a["at"]).tzinfo for a in book["answers"].values())   # to compare with gpu_pool_events
    assert "asked for the seat back in 1 runs; 2 calls" in rep.grading_words(book, list(picks(book)))


def test_an_answer_that_comes_after_the_seat_ended_counts_and_is_named(seat, tmp_path):
    """The pool can end a hold early, while a question is out. The same model still answered it."""
    left, _, _ = seat
    sent = []

    class Answers:
        codec = OrionCodec()

        async def rpc_request(self, channel, env, *, reply_channel, timeout_sec):
            sent.append(timeout_sec)
            if len(sent) == 2:
                left(-1)
            body = {"ok": True, "final_text": "3", "steps": [{"result": {"LLMGatewayService": {"content": "3", "model_used": MODEL}}}]}
            return {"data": self.codec.encode(BaseEnvelope(kind="cortex.orch.result", source=ServiceRef(name="t"), payload=body))}

    async def go():
        async with rep.cortex_asker(Answers()) as (ask, info):
            await rep.grade(ask, [item(n, f"p{n}") for n in range(3)], tmp_path / "g.json", "27B", info)

    with pytest.raises(rep.LaneRecalled):
        asyncio.run(go())
    book = json.loads((tmp_path / "g.json").read_text())
    assert len(sent) == 2 and len(book["answers"]) == 1 and book["runs"][0]["seat"]["answers_after_end"] == 1
    assert "1 answers came after the seat's time had ended" in rep.grading_words(book, list(picks(book)))


def test_an_hour_of_grace_is_not_used_up(seat, monkeypatch):
    """The pool gives an hour when only background work waits. That work should not wait for all of it."""
    left, waits, bus = seat

    async def go():
        async with rep.cortex_asker(bus) as (ask, _):
            left(3600)
            with pytest.raises(TimeoutError):
                await ask("p")
            monkeypatch.setattr(rep, "FINISH_CLOCK", lambda now=rep.FINISH_CLOCK() + rep.FINISH_SEC - rep.LAST_CALL_SEC + 1: now)
            with pytest.raises(rep.LaneRecalled):
                await ask("p")

    asyncio.run(go())
    assert len(waits) == 1


@needs_db
def test_a_made_up_trial_with_no_effect_says_delete(tmp_path):
    async def go(b, db):
        last = await trial(b, wo.TARGET_COUNTED, offered_rate=10, held_rate=10)
        text = await rep.final(db.rows, db.write, asker(good_grader), test_id="t", now=last + 4 * H, out=tmp_path, model_part="27B")
        assert "**Decision: DELETE" in text and "Question 1: does being offered the winner make Orion act? FAIL" in text
    run(go)


@needs_db
def test_the_queries_bring_back_primes_moves_and_only_those_up_to_the_end_of_the_last_window():
    async def go(b, db):
        last = await trial(b, 4)
        act = "INSERT INTO grammar_acts (act_id, trace_id, level, actor, verb, object_ref, opened_at, outcome_note) VALUES (%s, 't', 'act', %s, %s, %s, %s, %s)"
        note = "woke: x | concerns +0 -0 kept 1 | move take_on abc: 'finish the game'"
        await b.sql(act, "late-ask", "prime", "ask", "curiosity_focus:z", last + 110 * M, None)
        await b.sql(act, "take-on", "prime", "make", "intention:abc", last + 31 * M, None)
        await b.sql(act, "its-thought", "prime", "infer", "prime_thought:t9", last + 30 * M, note)
        await b.sql(act, "other-actor", "hub.office", "ask", "x", last + 32 * M, None)
        await b.sql(act, "other-verb", "prime", "predict", "prime_concern:q", last + 33 * M, None)
        await b.sql(act, "too-late", "prime", "ask", "curiosity_focus:y", last + 3 * H, None)
        step = "INSERT INTO orion_turn_step VALUES ('c', 1, 'user', %s, %s::jsonb, %s)"
        await b.sql(step, "", json.dumps({"raw": "select * FROM public.want_ledger limit 3"}), last + 5 * M)
        await b.sql(step, 'tool_use Bash(command=psql -c "select 1 from want_ledger', "{}", last + 6 * M)
        await b.sql(step, "the want_ledger table is mentioned", "{}", last + 7 * M)
        want = "INSERT INTO want_ledger VALUES (%s, %s, %s, %s, %s, %s::jsonb)"
        window = json.dumps({"want": {"window": {"latest": (last + H).isoformat()}}})
        await b.sql(want, "d1", "w1", "vision.ask", "funded", last - M, window)
        await b.sql(want, "d2", "w2", "vision.ask", "deferred", last - M, window)
        st = await rep.standing(db.rows, "t", last + 4 * H)
        f = await rep.load_facts(db.rows, "t", st, last + 4 * H)
        assert {a["act_id"] for a in f.acts} == {"late-ask", "take-on", "ask0", "ask1"}
        assert [len(f.looked), len(f.other_wants)] == [2, 1] and f.other_wants[0]["closes"] == last + H
        [take] = [a for a in f.acts if a["act_id"] == "take-on"]
        assert wr.move_text(take, f) == "finish the game" and f.ended_at == last + 2 * H
        assert {m["act_id"] for m in wr.moves_after(f.wins[-1], f)} == {"late-ask", "take-on"}
    run(go)


@needs_db
def test_a_test_that_stopped_because_prime_changed_can_be_read_and_leaves_out_the_wins_the_other_prime_saw():
    async def go(b, db):
        last = await trial(b, 4)
        think = ("INSERT INTO prime_thought_attention (thought_id, thought_at, line_absent, prime_reads) VALUES (%s, %s, 'x', %s)")
        st = await rep.standing(db.rows, "t", last + 4 * H)
        assert st["state"] == "running" and st["reads_before"] == ["A", "B"]
        await b.sql(think, "r1", T + 10 * M, None)
        said = "\n".join(await rep.dry_run(db.rows, "t", last + 4 * H))
        assert "the same since the start; not recorded for " in said
        await b.sql(think, "same", last + 30 * M, ["A", "B"])  # the last one known to be the same Prime
        await b.sql(think, "r2", last + H, ["A", "C"])  # inside the last win's two hours
        st = await rep.standing(db.rows, "t", last + 4 * H)
        assert st["state"] == "changed" and st["over"] and st["settled"]
        f = await rep.load_facts(db.rows, "t", st, last + 4 * H)
        assert len(wr.counted(f)) == 3 and f.wins[-1]["why_not"] == "prime_changed" and f.ended_at == last + H
        words = wr.one_prime(f)
        assert "added: C; removed: B" in words and words.endswith("left out: 1.") and "Not known for all of it" in words
    run(go)


@needs_db
def test_the_guard_check_fires_on_a_made_up_change_and_stores_nothing():
    async def go(b, db):
        await trial(b, 2)
        await b.sql("UPDATE prime_thought_attention SET prime_reads = NULL")
        assert await rep.guard_check(db.rows, "t") == "the clock has not started"
        await b.sql("UPDATE prime_thought_attention SET prime_reads = ARRAY['A']")
        n = (await b.sql("SELECT count(*) AS n FROM prime_thought_attention"))[0]["n"]
        said = await rep.guard_check(db.rows, "t")
        assert said.endswith("the guard fires") and "THE LIVE LIST IS NOT THE ONE IN THE FILE" in said and "only live ['A']" in said
        await b.sql("UPDATE prime_thought_attention SET prime_reads = %s", rep.expected_reads())
        assert (await rep.guard_check(db.rows, "t")).startswith("the live list is the one in the file")
        assert (await b.sql("SELECT count(*) AS n FROM prime_thought_attention"))[0]["n"] == n
        assert all(s in (rep.PROVEN_SQL, rep.READS_SQL) or "MADE UP" in s for s in db.sent[-6:])  # no win and no arm is read
    run(go)


def test_the_change_before_recording_began_is_kept_for_the_open_test_only():
    assert any("WHAT YOUR PROCESSES ARE DOING" in c for c in rep.known_changes("2026-12-a"))
    assert rep.known_changes("another") == []


@needs_db
def test_a_stored_draw_is_never_replaced():
    async def go(b, db):
        await trial(b, 2)
        await db.write(rep.STORE_SQL, win_id="win0", choices='{"answer": 1}')
        await db.write(rep.STORE_SQL, win_id="win0", choices='{"answer": 2}')
        await db.write(rep.STORE_SQL, win_id="proof", choices='{"answer": 2}')
        got = await b.sql("SELECT win_id, question2_choices AS c FROM attention_win_offer WHERE question2_choices IS NOT NULL")
        assert got == [{"win_id": "win0", "c": {"answer": 1}}]
    run(go)


def test_the_live_writer_quotes_what_orion_and_the_house_said(monkeypatch):
    sent = []
    monkeypatch.setattr(rep.PsqlDb, "_run", lambda self, text: sent.append(text) or "")
    asyncio.run(rep.PsqlDb().write(rep.STORE_SQL, win_id="w'1", choices='{"t": "it\'s 100% C:\\\\x"}'))
    assert "win_id = 'w''1'" in sent[0] and """'{"t": "it''s 100% C:\\\\x"}'::jsonb""" in sent[0]


# --- the grader, no database -----------------------------------------------------------------

def item(n, prompt):
    return wr.Item(f"a{n}", "offered", 0, prompt, "")


def test_an_answer_from_another_model_is_asked_again_and_never_counted(tmp_path):
    calls = []

    async def ask(prompt):
        calls.append(prompt)
        if len(calls) % 2:
            return "4", "qwen3.8-flash-next"
        return ("3" if prompt == rep.PREFLIGHT else "2"), MODEL

    book = asyncio.run(rep.grade(ask, [item(1, "p")], tmp_path / "g.json", "27b"))
    assert picks(book) == {"p": 1} and book["model"] == MODEL and len(calls) == book["runs"][0]["calls"] == 4


def test_no_answer_from_the_named_model_stops_the_run(tmp_path):
    async def ask(prompt):
        return "3", "qwen3.8-flash-next"

    with pytest.raises(RuntimeError, match="qwen3.8-flash-next"):
        asyncio.run(rep.grade(ask, [item(1, "p")], tmp_path / "g.json", "27B"))
    book = json.loads((tmp_path / "g.json").read_text())
    assert book["answers"] == {} and book["model"] == "" and book["runs"][0]["calls"] == rep.TRIES


def picks(book):
    return {a["prompt"]: a["pick"] for a in book["answers"].values()}


async def answer(prompt):
    return ("3" if prompt == rep.PREFLIGHT else "4"), MODEL


def test_a_failed_call_is_tried_again_and_a_recalled_seat_stops_the_run_and_keeps_the_answers(tmp_path):
    state = {"n": 0}

    async def ask(prompt):
        state["n"] += 1
        if state["n"] == 1:
            raise TimeoutError("upstream")
        if prompt == "q":
            raise rep.LaneRecalled("an owner needs the seat")
        return ("3" if prompt == rep.PREFLIGHT else "2"), MODEL

    with pytest.raises(rep.LaneRecalled):
        asyncio.run(rep.grade(ask, [item(1, "p"), item(2, "q")], tmp_path / "g.json", "27B"))
    book = json.loads((tmp_path / "g.json").read_text())
    assert picks(book) == {"p": 1} and (book["runs"][0]["calls"], book["runs"][0]["failed"]) == (3, 1)
    again = asyncio.run(rep.grade(answer, [item(1, "p"), item(2, "q")], tmp_path / "g.json", "27B"))
    assert picks(again) == {"p": 1, "q": 3} and [r["calls"] for r in again["runs"]] == [3, 2]


def test_a_grader_that_fails_the_easy_question_grades_nothing(tmp_path):
    async def ask(prompt):
        return "1", MODEL

    with pytest.raises(RuntimeError, match="easy question"):
        asyncio.run(rep.grade(ask, [item(1, "p")], tmp_path / "g.json", "27B"))


def test_a_set_half_graded_by_one_model_is_not_finished_by_another(tmp_path):
    (tmp_path / "g.json").write_text(json.dumps({"model": "old-27B", "answers": {}}))
    with pytest.raises(RuntimeError, match="One model must grade the whole set"):
        asyncio.run(rep.grade(good_grader, [item(1, "p")], tmp_path / "g.json", "27B"))


def test_a_reply_that_is_never_a_number_is_kept_as_no_answer(tmp_path):
    async def ask(prompt):
        return ("3" if prompt == rep.PREFLIGHT else "I cannot say"), MODEL

    assert asyncio.run(rep.grade(ask, [item(1, "p")], tmp_path / "g.json", "27B"))["answers"][rep._key("p")]["pick"] is None


def test_the_call_is_a_cortex_verb_on_the_agent_lane_and_a_failed_one_raises():
    req = rep.cortex_request("the prompt", "corr", {"lease_id": "L"})
    o = req.options
    assert req.verb == "attention_win_match" and o["llm_route"] == o["llm_lane"] == "agent" and o["execution_lane"] == "background"
    assert o["gpu_lease"] == {"lease_id": "L"} and o["max_tokens"] == 16 and o["chat_template_kwargs"] == {"enable_thinking": False}
    assert o["temperature"] == 0.0 and o["caller_messages_verbatim"] is True and [m.content for m in req.context.messages] == [wr.GRADER_SYSTEM, "the prompt"]
    ok = {"ok": True, "steps": [{"result": {"LLMGatewayService": {"content": "2", "raw": {"model": MODEL}}}}]}
    assert rep.read_reply(ok) == ("2", MODEL)
    with pytest.raises(RuntimeError, match="cortex call failed"):
        rep.read_reply({"ok": False, "error": {"message": "no verb"}, "steps": []})
