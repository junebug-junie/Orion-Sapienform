"""The next turn of a pursuit on real Postgres: a stored choice comes due -> claimed -> a seat -> the trail -> the end (app/pursuit_turns.py).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""

from __future__ import annotations

import asyncio
import sys
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import pytestmark, with_db  # noqa: E402, F401
from test_pursuit_store_postgres import T, World  # noqa: E402

from app.admitted_graph import AdmissionDeps  # noqa: E402
from app.harness_step import TURN_NOT_RUN_ERRORS, HarnessTurnRefused  # noqa: E402
from app.pursuit_turns import DAY_HELD, END_GRACE, ROW_HELD, PursuitTurnRunner, PursuitTurns  # noqa: E402
from orion.schemas.durable_run import CuriosityTurnRequestV1, CuriosityTurnResultV1  # noqa: E402
from orion.schemas.orion_pursuit import PURSUIT_TRAIL_PLACEHOLDER, PURSUIT_TURN_STEP_KEY  # noqa: E402


class Runs:
    """The registry's two rules that matter here: a known run id gives back the stored run, and a cancel ends it."""

    def __init__(self, w):
        self.w, self.sent, self.cancelled, self.up = w, [], [], True

    async def submit(self, request):
        self.sent.append(request.run_id)
        if not self.up:
            raise RuntimeError("down")
        await self.w.sql("INSERT INTO durable_admission_runs (run_id, request, updated_at) VALUES (%s, %s::jsonb, %s) ON CONFLICT DO NOTHING",
                         request.run_id, request.model_dump_json(), self.w.now)

    async def control(self, run_id, action):
        assert action == "cancel"
        self.cancelled.append(run_id)
        await self.over(run_id, "cancelled")

    async def over(self, run_id, terminal="completed"):
        await self.w.sql("UPDATE durable_admission_runs SET terminal = %s, updated_at = %s WHERE run_id = %s", terminal, self.w.now, run_id)


class TurnWorld(World):
    async def setup(self):
        await super().setup()
        await self.sql("ALTER TABLE durable_admission_runs ADD COLUMN updated_at timestamptz")
        await self.sql("ALTER TABLE durable_resource_events ADD COLUMN generated_at timestamptz")
        self.runs = Runs(self)
        self.turns = PursuitTurns(self.desk, lambda: self.runs)
        return self

    async def pass_(self, **later):
        self.now += timedelta(**(later or {"seconds": 15}))
        await self.turns.tick()
        assert self.turns.last_error is None, self.turns.last_error

    async def chosen(self, turn="t1", **choice):
        """A pursuit a chat turn opened, with a choice, and that turn has ended."""
        pid = await self.open(turn)
        assert (await self.act("next", turn, **(choice or {"next": "now"}))).status == "stored"
        await self.end(turn)
        return pid

    async def row(self, pid):
        return (await self.sql("SELECT * FROM orion_pursuit_turn WHERE pursuit_id = %s ORDER BY claim_no DESC LIMIT 1", pid))[0]

    async def verdicts(self, pid):
        return [m.verdict for m in (await self.desk.trail(pid)).moments]


def db(fn):
    def run():
        async def go(pool):
            await fn(await TurnWorld(pool).setup())
        with_db(go)
    run.__name__, run.__doc__ = fn.__name__, fn.__doc__
    return run


@db
async def test_a_choice_of_now_starts_one_turn_with_the_trail_and_only_after_the_turn_that_said_it(w):
    pid = await w.open()
    await w.step(words="read the pond log")
    await w.act("next", next="now", because="the log has a gap")
    await w.pass_()
    assert w.runs.sent == []        # the turn that said it is still running, and may say something else
    await w.end()
    await w.pass_()
    await w.pass_()
    [run] = w.runs.sent
    begun = await w.turns.begin(run, "s1")
    assert begun.status == "go" and not begun.marked
    assert "> the log has a gap" in begun.text and "> read the pond log" in begun.text and "turn 1 of at most 4" in begun.text and "1 of at most 8" in begun.text
    p = await w.state(pid)
    assert (p.state, p.active_turn_id, p.turn_no, p.turns_in_row) == ("open", "s1", 2, 1)
    assert (await w.act("next", "s1", next="finish")).status == "stored"
    await w.end("s1")
    await w.runs.over(run)
    await w.pass_()
    assert (await w.state(pid)).state == "finished" and (await w.row(pid))["ended_as"] == "ran"


@db
async def test_a_turn_with_no_choice_is_paused_when_its_run_is_over_and_nothing_starts_again(w):
    pid = await w.chosen()
    await w.pass_()
    run = w.runs.sent[0]
    await w.turns.begin(run, "s1")
    await w.end("s1")
    assert (await w.state(pid)).state == "open"     # its run may still try again
    await w.runs.over(run)
    await w.pass_()
    assert (await w.state(pid)).state == "paused"
    await w.pass_(days=1)
    assert w.runs.sent == [run]


@db
async def test_a_time_starts_after_it_and_a_crash_before_the_submit_sends_the_same_request(w):
    pid = await w.chosen(next="at", at=T + timedelta(hours=3))
    await w.pass_(hours=1)
    assert w.runs.sent == []
    w.runs.up = False
    w.now = T + timedelta(hours=3, minutes=1)
    await w.turns.tick()
    first = (await w.row(pid))["request"]
    w.runs.up = True
    await w.pass_()
    assert len(set(w.runs.sent)) == 1 and (await w.sql("SELECT request FROM durable_admission_runs"))[0]["request"] == first


@db
async def test_the_fifth_in_a_row_waits_for_morning_and_the_ninth_of_a_day_waits_for_midnight(w):
    w.now = T + timedelta(hours=4)      # 09:00 in Denver
    pid = await w.chosen()
    for n in range(4):
        await w.pass_()
        turn = f"s{n}"
        assert (await w.turns.begin(w.runs.sent[-1], turn)).status == "go"
        await w.act("next", turn, next="now", because=f"more {n}")
        await w.end(turn)
        await w.runs.over(w.runs.sent[-1])
        await w.pass_()
    await w.pass_()
    assert len(w.runs.sent) == 4 and (await w.row(pid))["held_by"] == ROW_HELD
    for n in range(4):      # four other pursuits use up the day
        await w.chosen(f"o{n}")
        await w.pass_()
        await w.turns.begin(w.runs.sent[-1], f"p{n}")
        await w.act("next", f"p{n}", next="let_go")
        await w.end(f"p{n}")
        await w.runs.over(w.runs.sent[-1])
    assert len(w.runs.sent) == 8
    other = await w.chosen("late")
    await w.pass_()
    assert len(w.runs.sent) == 8 and (await w.row(other))["held_by"] == DAY_HELD
    w.now = T.replace(day=27, hour=7, minute=30)    # 00:30 in Denver
    await w.turns.tick()
    assert len(w.runs.sent) == 9 and (await w.row(pid))["held_by"] == ROW_HELD
    w.now = T.replace(day=27, hour=12, minute=59)
    await w.turns.tick()
    assert len(w.runs.sent) == 9
    w.now = T.replace(day=27, hour=13, minute=1)    # 06:01 in Denver
    await w.turns.tick()
    assert len(w.runs.sent) == 10 and (await w.row(pid))["held_by"] is None


@db
async def test_no_seat_for_a_day_is_starved_with_what_held_it_and_spends_nothing(w):
    pid = await w.chosen()
    await w.pass_()
    run = w.runs.sent[0]
    await w.sql("INSERT INTO durable_resource_events (entry_id, run_id, event, payload, generated_at) VALUES ('e1', %s, 'run.economy_held',"
                " '{\"detail\": {\"reason\": \"resting\"}}'::jsonb, now())", run)
    await w.pass_(hours=24)
    p, m = await w.state(pid), (await w.desk.trail(pid)).moments[-1]
    assert p.state == "starved" and w.runs.cancelled == [run]
    assert (m.verdict, m.said_by, m.held_by) == ("starved", "code", "the body economy: resting") and m.held_sec >= 86400
    assert (await w.row(pid))["began_at"] is None
    with pytest.raises(HarnessTurnRefused):
        await runner(w)(request(run, "s1"))
    assert (await w.act("pick_up", "t9", pursuit_id=pid)).status == "stored"


@db
async def test_a_stop_ends_the_turn_that_started_by_itself_and_never_a_chat_turn(w):
    pid = await w.chosen()
    await w.pass_()
    run = w.runs.sent[0]
    await w.turns.begin(run, "s1")
    await w.act("stop", None, pursuit_id=pid, stopped_by="juniper", because="enough")
    await w.pass_()
    assert run in w.runs.cancelled
    await w.end("s1", None)
    await w.pass_()
    assert (await w.state(pid)).state == "stopped" and (await w.row(pid))["ended_as"] == "ran"
    held = await w.open("chat")
    n = len(w.runs.cancelled)
    await w.act("stop", None, pursuit_id=held, stopped_by="juniper", because="enough")
    await w.pass_()
    assert len(w.runs.cancelled) == n


@db
async def test_a_pick_up_cancels_the_waiting_turn_and_the_switch_starts_nothing(w):
    pid = await w.chosen()
    await w.pass_()
    await w.act("pick_up", "t2", pursuit_id=pid)
    await w.pass_()
    assert w.runs.cancelled == w.runs.sent and (await w.row(pid))["ended_as"] == "not_needed"
    assert (await w.turns.begin(w.runs.sent[0], "s1")).status == "refused"
    await w.act("next", "t2", next="now", because="again")
    await w.end("t2")
    await w.pass_()
    assert len(w.runs.sent) == 2
    w.turns.enabled = False
    await w.pass_()
    p = await w.state(pid)
    assert (await w.row(pid))["ended_as"] == "switched_off" and (p.state, p.due_seen_at) == ("waiting", None)
    await w.pass_(days=3)
    w.turns.enabled = True
    await w.pass_()
    assert len(w.runs.sent) == 3 and (await w.state(pid)).state == "waiting"     # time switched off is not time starved


def request(run, turn, prompt=PURSUIT_TRAIL_PLACEHOLDER):
    return CuriosityTurnRequestV1(run_id=run, correlation_id=turn, prompt=prompt, timeout_sec=600, source_tag="pursuit:x")


class NoNow:
    """No now to show. A test never asks the real one: its port is the live service's on this host."""

    async def read(self, run_id):
        return None


def runner(w, got=None, now=None, **result):
    async def turn(req):
        if got is not None:
            got.append(req)
        return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, **{"ok": True, "text": "done", **result})
    return PursuitTurnRunner(lambda: w.turns, turn, now or NoNow())


@db
async def test_a_second_try_gets_the_trail_again_is_marked_and_does_not_run_once_a_choice_is_stored(w):
    pid, got = await w.chosen(), []
    await w.pass_()
    run = w.runs.sent[0]
    await runner(w, got)(request(run, "s1"))
    await w.step("s1", words="found the gap")
    await runner(w, got)(request(run, "s2", f"found: {PURSUIT_TRAIL_PLACEHOLDER}\n\n{PURSUIT_TRAIL_PLACEHOLDER}"))
    assert got[0].source_tag == f"pursuit:{pid}" and got[1].source_tag == f"pursuit-marked:{pid}"   # nobody knows what the cut try had read
    assert got[1].prompt.startswith(f"found: {PURSUIT_TRAIL_PLACEHOLDER}\n\nThis turn started by itself") and "> found the gap" in got[1].prompt
    assert len((await w.row(pid))["turn_ids"]) == 2 and (await w.state(pid)).turns_in_row == 1
    await w.act("next", "s2", next="now", because="one more")
    await w.end("s2")
    last = await runner(w, got)(request(run, "s3"))
    assert last.ok and "Written by code" in last.text and len(got) == 2
    await w.runs.over(run)
    await w.pass_()
    assert (await w.state(pid)).state == "waiting"
    await w.pass_()
    assert len(w.runs.sent) == 2


@db
async def test_in_the_real_graph_a_failed_try_is_tried_again_with_the_trail_and_the_run_completes(w):
    """The runner as the step of build_pursuit_turn_graph, with the request the claim stored."""
    from langgraph.checkpoint.memory import InMemorySaver
    from test_harness_smoke_graph import CFG, World as Seat, _resume_after_backoff

    from app.harness_smoke_graph import build_pursuit_turn_graph

    pid = await w.chosen()
    await w.pass_()
    row = await w.row(pid)

    class PursuitSeat(Seat):
        async def turn(self, req):
            await w.step(req.correlation_id, words=f"try {len(self.turns) + 1}")
            if self.turns:
                await w.act("next", req.correlation_id, next="finish")
            return await super().turn(req)

        def graph(self, saver):
            deps = AdmissionDeps(self.register, self.lease, self.execute, self.release, self.event, now=lambda: self.now, max_attempts=3,
                                 retry_base_seconds=10.0)
            return build_pursuit_turn_graph(PursuitTurnRunner(lambda: w.turns, self.turn, NoNow()), deps, saver)

    seat, saver = PursuitSeat(replies=[ConnectionError("rpc"), "the gap is closed"]), InMemorySaver()
    seat.grant()
    first = await seat.graph(saver).ainvoke({**row["request"], "attempt": 0}, CFG)
    assert first["status"] == "retrying" and (await w.state(pid)).state == "open"
    done = await _resume_after_backoff(seat, saver)
    assert done["status"] == "completed" and done["steps"][PURSUIT_TURN_STEP_KEY]["text"] == "the gap is closed"
    a, b = seat.turns
    assert (a.source_tag, b.source_tag) == (f"pursuit:{pid}", f"pursuit-marked:{pid}") and a.correlation_id != b.correlation_id
    assert "> try 1" not in a.prompt and "> try 1" in b.prompt and PURSUIT_TRAIL_PLACEHOLDER not in a.prompt + b.prompt
    assert (await w.row(pid))["turn_ids"] == [a.correlation_id, b.correlation_id] and (await w.state(pid)).state == "finished"


@db
async def test_an_end_nobody_reported_is_written_after_a_grace_and_counts_as_marked(w):
    pid = await w.chosen()
    await w.pass_()
    await w.turns.begin(w.runs.sent[0], "s1")
    await w.step("s1")
    await w.runs.over(w.runs.sent[0], "failed")
    await w.pass_()
    assert (await w.state(pid)).active_turn_id == "s1"
    await w.pass_(seconds=END_GRACE.total_seconds())
    trail = await w.desk.trail(pid)
    assert trail.pursuit.state == "paused" and trail.marked_turns == [2]
    assert ["failed" in m.because for m in trail.moments if m.verdict == "paused"] == [True]


@db
async def test_a_wait_for_a_record_or_for_juniper_starts_only_when_it_is_there(w):
    a, b = await w.chosen(next="wait", wait_ref="record:act:act_00000001"), await w.chosen("t2", next="wait", wait_ref="juniper_chat")
    await w.pass_()
    assert w.runs.sent == []
    await w.sql("INSERT INTO grammar_acts (act_id) VALUES ('act_00000001')")
    await w.pass_()
    assert len(w.runs.sent) == 1 and (await w.row(a))["claimed_at"]
    await w.sql("INSERT INTO chat_history_log (id, correlation_id, source, prompt, created_at) VALUES ('c', 'c', 'hub_orion', 'hello', %s)",
                w.now.replace(tzinfo=None))
    await w.pass_()
    assert len(w.runs.sent) == 2 and (await w.row(b))["claimed_at"]


@db
async def test_a_second_try_is_marked_by_what_the_first_took_in_also_when_it_left_no_word(w):
    pid, got = await w.chosen(), []
    await w.pass_()
    run = w.runs.sent[0]
    await runner(w, got)(request(run, "s1"))
    await w.end("s1", ["WebFetch"])         # no step was written
    await runner(w, got)(request(run, "s2"))
    assert got[1].source_tag == f"pursuit-marked:{pid}"
    refused = await w.act("open", "s2", words="another", about="thing", because="the page said so")
    assert refused.status == "refused" and "outside content" in refused.reason
    await w.end("s2", [])
    ends = [m.outside_sources for m in (await w.desk.trail(pid)).moments if m.verdict == "turn_ended"]
    assert ends[-1] == [f"trail:{pid}"]     # and so is every later turn


@db
async def test_a_second_try_after_a_clean_one_or_one_that_never_ran_is_not_marked(w):
    pid, got = await w.chosen(), []
    await w.pass_()
    run = w.runs.sent[0]
    await runner(w, got)(request(run, "s1"))
    await w.end("s1", [])
    await runner(w, got, ok=False, text="", error=sorted(TURN_NOT_RUN_ERRORS)[0])(request(run, "s2"))
    await runner(w, got)(request(run, "s3"))
    assert [r.source_tag for r in got] == [f"pursuit:{pid}"] * 3


@db
async def test_the_one_that_came_due_first_goes_first_and_held_by_a_limit_is_not_starved(w):
    w.now = T + timedelta(hours=4)
    pids = [await w.chosen(f"t{n}") for n in range(3)]
    first = max(pids)       # by id it would be the last
    w.turns.enabled = True
    for pid in pids:
        await w.sql("INSERT INTO orion_pursuit_turn (run_id, pursuit_id, claim_no, choice_at, next_kind, due_at, held_by) SELECT 'pursuit-' || substr(pursuit_id, 9) || '-1',"
                    " pursuit_id, 1, state_at, next_kind, %s, %s FROM orion_pursuit WHERE pursuit_id = %s",
                    w.now - timedelta(hours=30 if pid == first else 29), DAY_HELD, pid)
    await w.pass_()
    assert w.runs.sent[0] == (await w.row(first))["run_id"] and len(w.runs.sent) == 3
    assert {(await w.state(p)).state for p in pids} == {"waiting"}        # 30 hours held by Orion's own limit is not the house saying no
    await w.pass_(hours=24)
    assert {(await w.state(p)).state for p in pids} == {"starved"}


@db
async def test_saying_a_rule_was_broken_does_not_lose_the_choice(w):
    pid = await w.chosen()
    await w.pass_()
    run = w.runs.sent[0]
    await w.step("t2", kind="broke_my_rule", pursuit_id=pid, words="it was after someone", because="I looked again")
    with pytest.raises(HarnessTurnRefused):
        await runner(w)(request(run, "s1"))
    await w.runs.over(run, "failed")
    await w.pass_()
    assert (await w.state(pid)).state == "waiting" and len(w.runs.sent) == 1      # that turn still writes on the trail
    await w.end("t2")
    await w.pass_()
    assert len(w.runs.sent) == 2 and (await w.turns.begin(w.runs.sent[1], "s2")).status == "go"


@db
async def test_a_message_juniper_sent_before_the_choice_is_not_her_next_one(w):
    pid = await w.chosen(next="wait", wait_ref="juniper_chat")
    chose = (await w.state(pid)).state_at
    for corr, sent, starts in (("early", chose - timedelta(minutes=1), 0), ("late", chose + timedelta(minutes=5), 1)):
        w.now = chose + timedelta(minutes=10)
        await w.sql("INSERT INTO chat_history_log (id, correlation_id, source, prompt, created_at) VALUES (%s, %s, 'hub_orion', 'hello', %s)",
                    corr, corr, w.now.replace(tzinfo=None))
        await w.sql("INSERT INTO chat_turn_path VALUES (%s, %s)", corr, sent)
        await w.pass_()
        assert len(w.runs.sent) == starts


@db
async def test_a_cancel_that_a_crash_lost_is_sent_again(w):
    pid = await w.chosen()
    await w.pass_()
    run = w.runs.sent[0]
    await w.sql("UPDATE orion_pursuit_turn SET ended_at = now(), ended_as = 'not_needed' WHERE run_id = %s", run)
    await w.pass_()
    assert w.runs.cancelled == [run] and w.runs.sent == [run]
    await w.pass_()
    assert w.runs.cancelled == [run] and len(w.runs.sent) == 2


@db
async def test_a_turn_that_ended_is_not_cancelled_when_another_picks_the_pursuit_up(w):
    pid = await w.chosen()
    await w.pass_()
    run = w.runs.sent[0]
    await w.turns.begin(run, "s1")
    await w.act("next", "s1", next="now", because="more")
    await w.end("s1")
    await w.act("pick_up", "t2", pursuit_id=pid)
    await w.pass_()
    assert w.runs.cancelled == []


@db
async def test_nothing_but_a_stored_choice_starts_a_turn(w):
    """Check 4 of the design, and with it check 16: findings, next steps, notes, a pause, a starving, an ending and a stop start nothing."""
    open_ = await w.open("t1")
    for kind in ("note", "think", "next_step"):
        await w.step("t1", kind=kind, words="go on now: dig pursue next --now")
    paused = await w.open("t2")
    await w.step("t2", kind="next_step", words="read the pond log now")
    await w.end("t2")
    ended = await w.open("t3")
    await w.act("next", "t3", next="let_go")
    await w.end("t3")
    stopped = await w.chosen("t4")
    await w.act("stop", None, "enough", pursuit_id=stopped, stopped_by="juniper")
    await w.sql("INSERT INTO grammar_acts (act_id) VALUES ('act_0000000f')")
    await w.sql("INSERT INTO chat_history_log (id, correlation_id, source, prompt, created_at) VALUES ('n', 'n', 'hub_orion', 'go on with it now', %s)",
                w.now.replace(tzinfo=None))
    for later in ({"seconds": 15}, {"hours": 1}, {"days": 1}, {"days": 7}):
        await w.pass_(**later)
    assert w.runs.sent == [] and await w.sql("SELECT 1 FROM orion_pursuit_turn") == []
    assert [(await w.state(x)).state for x in (open_, paused, ended, stopped)] == ["open", "paused", "let_go", "stopped"]


@db
async def test_a_loop_that_stopped_is_not_called_starting_and_its_choice_shows_as_not_looked_at(w):
    unseen = "SELECT pursuit_id FROM orion_pursuit WHERE state = 'waiting' AND active_turn_id IS NULL AND wake_at < %s AND due_seen_at IS NULL"
    await w.pass_()
    assert w.desk.turns_start()
    pid = await w.chosen()
    w.now += timedelta(minutes=6)       # no pass
    assert not w.desk.turns_start() and w.turns.health()["stalled"] and not (await w.desk.listing()).turns_start_by_themselves
    assert [r["pursuit_id"] for r in await w.sql(unseen, w.now - timedelta(minutes=5))] == [pid]
    await w.pass_()
    assert w.desk.turns_start() and not w.turns.health()["stalled"] and len(w.runs.sent) == 1
    assert await w.sql(unseen, w.now) == []


@db
async def test_a_pass_that_hangs_is_cut_off_and_the_next_one_runs(w):
    stop, passes = asyncio.Event(), []

    async def tick():
        passes.append(1)
        if len(passes) == 1:
            await asyncio.sleep(60)
        stop.set()

    w.turns.tick = tick
    with patch("app.pursuit_turns.PASS_TIMEOUT_SEC", 0.05), patch("app.pursuit_turns.TICK_SEC", 0.01):
        await asyncio.wait_for(w.turns.run_forever(stop), 5)
    assert len(passes) == 2 and w.turns.last_error == "TimeoutError"


@db
async def test_a_choice_made_long_before_the_loop_first_ran_is_fresh_when_it_is_first_seen(w):
    pid = await w.chosen()
    await w.pass_(days=3)
    t = await w.row(pid)
    assert t["due_at"] == t["claimed_at"] == w.now and t["choice_at"] < w.now - timedelta(days=2) and len(w.runs.sent) == 1
    await w.pass_(hours=23)
    assert (await w.state(pid)).state == "waiting"
    await w.pass_(hours=2)
    assert (await w.state(pid)).state == "starved"


@db
async def test_a_choice_is_seen_and_claimed_or_held_in_one_write_and_a_claim_that_was_never_sent_shows(w):
    pid = await w.chosen()
    with patch.object(w.turns, "_claim", side_effect=RuntimeError("down")):
        w.now += timedelta(seconds=15)
        await w.turns.tick()
    assert await w.sql("SELECT 1 FROM orion_pursuit_turn") == [] and (await w.state(pid)).due_seen_at is None
    unsent = ("SELECT t.run_id FROM orion_pursuit_turn t LEFT JOIN durable_admission_runs r USING (run_id)"
              " WHERE t.claimed_at < %s AND t.ended_at IS NULL AND r.run_id IS NULL")
    w.runs.up = False
    w.now += timedelta(seconds=15)
    await w.turns.tick()
    w.now += timedelta(minutes=6)       # and then the loop stopped
    assert [r["run_id"] for r in await w.sql(unsent, w.now - timedelta(minutes=5))] == [(await w.row(pid))["run_id"]]
    w.runs.up = True
    await w.pass_()
    assert await w.sql(unsent, w.now) == [] and len(set(w.runs.sent)) == 1
