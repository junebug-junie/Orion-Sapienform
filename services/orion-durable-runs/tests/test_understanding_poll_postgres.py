"""When a mind.understanding run starts, on the real tables. Only Prime's presence and the submit are faked.
Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, with_database
from understanding_world import MINUTE, Redis, add_turn, make_tables, now_utc, rows

from app.understanding_poll import MAX_PER_HOUR, RETRY_AFTER, UnderstandingPoller, run_ids
from app.understanding_store import record_skip
from orion.schemas.presence import PRIME_PRESENCE_KEY
from orion.understanding.record import miss_id_for
from orion.schemas.understanding import UNDERSTANDING_WORKFLOW, UnderstandingMissV1

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
HOUR = timedelta(hours=1)


class World:
    """The poller, with a clock, and a submit that writes the run's row as the real one does."""

    def __init__(self, pool):
        self.pool, self.t, self.presence, self.sent = pool, now_utc(), "present", []
        self.poller = UnderstandingPoller(pool, lambda: self.redis(), self.submit, now=lambda: self.t)

    def redis(self):
        state = {"presence": self.presence, "since": self.t.isoformat(), "as_of": self.t.isoformat(), "tick_sec": 60, "epoch": "e"}
        return Redis(**{PRIME_PRESENCE_KEY: json.dumps(state) if self.presence else None})

    async def submit(self, request):
        self.sent.append(request)
        await self.run_row(request.run_id, terminal=None)

    async def run_row(self, run_id, terminal, at=None):
        await rows(self.pool, "INSERT INTO durable_admission_runs (run_id, request, terminal, created_at, updated_at) "
                              "VALUES (%s, '{}', %s, %s, %s) RETURNING run_id", (run_id, terminal, at or self.t, at or self.t))

    async def ends(self, terminal, outcome=None):
        """The newest run ends; ``outcome``: the miss it stored."""
        run = self.sent[-1]
        await rows(self.pool, "UPDATE durable_admission_runs SET terminal = %s, updated_at = %s WHERE run_id = %s RETURNING run_id",
                   (terminal, self.t, run.run_id))
        if outcome:
            await record_skip(self.pool, UnderstandingMissV1(miss_id=miss_id_for(run.run_id), created_at=self.t, trigger_kind=run.brief.trigger_kind,
                                                             trigger_ref=run.brief.trigger_ref, outcome=outcome))

    async def tick(self, after=MINUTE):
        self.t += after
        return (await self.poller.tick()).decision


def go(scenario):
    async def run(pool, saver, store):
        await make_tables(pool)
        await scenario(World(pool), pool)
    asyncio.run(with_database(run))


def test_turns_in_a_row_are_one_run_and_each_is_covered():
    async def scenario(w, pool):
        assert await w.tick() == "nothing_new"
        await add_turn(pool, "a", at=w.t)
        newest = await add_turn(pool, "b", at=w.t + MINUTE / 2)
        await add_turn(pool, "hers", at=w.t + MINUTE * 0.9, speaker="orion")  # Orion's own message starts nothing
        assert await w.tick() == "submitted" and w.sent.pop().brief.trigger_ref == "chat_turn:a", "b is too young: its row may still be landing"
        await rows(pool, "DELETE FROM durable_admission_runs RETURNING run_id")
        assert await w.tick(MINUTE / 2) == "submitted"
        [request] = w.sent
        assert (request.workflow, request.brief.trigger_kind, request.brief.trigger_ref) == (UNDERSTANDING_WORKFLOW, "chat_turn", newest)
        assert request.admission.priority == "background" and request.admission.deadline_at > w.t
        await add_turn(pool, "c", at=w.t + MINUTE)
        assert await w.tick() == "in_flight"
        await w.ends("completed")
        await record_skip(pool, UnderstandingMissV1(miss_id="m", created_at=w.t - 2 * MINUTE, trigger_kind="chat_turn",
                                                    trigger_ref=newest, outcome="nothing_changed"))
        assert await w.tick() == "submitted" and w.sent[-1].brief.trigger_ref == "chat_turn:c"
        await w.ends("completed", "nothing_changed")
        assert await w.tick() == "nothing_new"
    go(scenario)


def test_away_a_winner_starts_one_run_after_six_quiet_hours():
    async def scenario(w, pool):
        await add_turn(pool, "a", at=w.t)
        await w.tick()
        await w.ends("completed", "nothing_changed")
        await rows(pool, "INSERT INTO attention_win_offer (win_id, won_at) VALUES ('secret-win', %s) RETURNING win_id", (w.t + HOUR,))
        assert await w.tick(5 * HOUR) == "nothing_new"
        assert await w.tick(HOUR) == "submitted"
        request = w.sent[-1]
        assert request.brief.trigger_kind == "away_winner" and request.brief.trigger_ref.startswith("away:")
        won_at = w.t - 5 * HOUR - MINUTE
        assert "secret-win" not in request.model_dump_json() and request.brief.trigger_at != won_at, "which winner it was is blind"
        await w.ends("completed", "nothing_changed")
        assert await w.tick(7 * HOUR) == "nothing_new", "the same winner never starts a second run"
        assert len(w.sent) == 2
        await rows(pool, "INSERT INTO attention_win_offer (win_id, won_at) VALUES ('w2', %s) RETURNING win_id", (w.t - HOUR,))
        assert await w.tick() == "submitted" and w.sent[-1].brief.trigger_ref != request.brief.trigger_ref
    go(scenario)


def test_a_failed_run_is_tried_three_times_then_left_until_something_newer():
    async def scenario(w, pool):
        ref = await add_turn(pool, "a", at=w.t)
        for expected in run_ids(ref):
            assert await w.tick(RETRY_AFTER) == "submitted" and w.sent[-1].run_id == expected
            await w.ends("failed")
            assert await w.tick() in ("retry_later", "gave_up")
        assert await w.tick(5 * HOUR) == "gave_up" and len(w.sent) == 3
        await add_turn(pool, "b", at=w.t)
        assert await w.tick() == "submitted" and w.sent[-1].brief.trigger_ref == "chat_turn:b"
        await w.ends("cancelled")
        assert await w.tick(HOUR) == "already_ran", "a run a person cancelled is not started again"
    go(scenario)


@pytest.mark.parametrize("terminal,outcome,tries", [("failed", None, 3), ("completed", "model_error", 3), ("cancelled", None, 1)])
def test_a_message_whose_tries_are_used_up_does_not_block_an_away_run(terminal, outcome, tries):
    async def scenario(w, pool):
        await add_turn(pool, "a", at=w.t)
        for _ in range(tries):
            assert await w.tick(RETRY_AFTER) == "submitted"
            await w.ends(terminal, outcome)
        assert await w.tick(HOUR) in ("gave_up", "already_ran") and len(w.sent) == tries
        await rows(pool, "INSERT INTO attention_win_offer (win_id, won_at) VALUES ('w', %s) RETURNING win_id", (w.t,))
        assert await w.tick(6 * HOUR) == "submitted" and w.sent[-1].brief.trigger_kind == "away_winner"
    go(scenario)


@pytest.mark.parametrize("presence,why", [("off", "first_start"), (None, "not_stored")])
def test_prime_off_starts_nothing_and_says_so_once(presence, why):
    async def scenario(w, pool):
        w.presence = presence
        await add_turn(pool, "a", at=w.t)
        assert await w.tick() == await w.tick() == "skipped_presence_off"
        [miss] = await rows(pool, "SELECT * FROM understanding_miss")
        assert (miss["outcome"], miss["trigger_ref"], miss["detail"]) == ("skipped_presence_off", "chat_turn:a", f"Prime is off: {why}")
        w.presence = "present"
        assert await w.tick() == "submitted", "a skip does not use the trigger up"
    go(scenario)


@pytest.mark.parametrize("n,age,capped", [(MAX_PER_HOUR, 30 * MINUTE, True), (MAX_PER_HOUR, 2 * HOUR, False),
                                          (40, 2 * HOUR, True), (40, 25 * HOUR, False)])
def test_the_caps(n, age, capped):
    async def scenario(w, pool):
        for i in range(n):
            await w.run_row(f"mind-understanding-old{i}", "completed", at=w.t - age)
        await add_turn(pool, "a", at=w.t)
        assert await w.tick() == ("capped" if capped else "submitted")
        assert [r["outcome"] for r in await rows(pool, "SELECT outcome FROM understanding_miss")] == ["capped"] * capped
    go(scenario)


def test_an_unread_presence_is_not_off():
    async def scenario(w, pool):
        await add_turn(pool, "a", at=w.t)

        class Down:
            async def get(self, key):
                raise ConnectionError("redis is away")
        w.redis = Down
        with pytest.raises(ConnectionError):
            await w.tick()
        assert w.sent == [] and await rows(pool, "SELECT * FROM understanding_miss") == []
    go(scenario)


def test_the_poller_never_reads_a_winners_id_or_arm():
    from app import understanding_poll as module

    sql = [v for k, v in vars(module).items() if k.endswith("_SQL") and "attention_win_offer" in v]
    assert sql and all(w not in s for s in sql for w in ("arm", "win_id", "source", "*"))
