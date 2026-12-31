"""C7 and C12 (issue #5157): what starts, what is turned away, and what survives a stop."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from conftest import NOW, World, play
from app.settings import Settings
from orion.exploration.rules import DOMAINS
from orion.schemas.exploration import ExplorationRequestV1
from orion.schemas.scout import MODE_TEST_WINDOW

pytestmark = pytest.mark.usefixtures("db")


async def all_work(co):
    return await co.store.work("true", {}, order="requested_at, depth")


def a_line(world, n: int, domain: str = "memory", prefix: str = "memory_episode:m") -> None:
    """m0 - m1 - m2 ... each record joined to the next."""
    for i in range(n):
        world.add(f"{prefix}{i}", *([f"{prefix}{i + 1}"] if i + 1 < n else []))
    world.start(f"{prefix}0", domain)


def test_with_presence_off_nothing_starts_and_nothing_in_line_gets_older():
    async def go(co, world, clock, presence):
        a_line(world, 3)
        presence["state"] = "off"
        for _ in range(5):
            assert await co.one_pass() == 0
            clock.on(hours=30)
        assert await all_work(co) == [] and world.read == []
        # Work that was in line before the switch is still there, says what holds it, and did not age in 150 h.
        presence["state"] = "present"
        work = await co._open_chain(ExplorationRequestV1(start_ref="memory_episode:m0", why="t"), clock(), root_kind="thing", domain="memory", mode="due")
        presence["state"] = "off"
        for _ in range(5):
            await co.one_pass()
            clock.on(hours=30)
        held = (await all_work(co))[0]
        assert (held.work_id, held.state, held.waiting_on, held.waited_seconds) == (work.work_id, "admitted", "presence_off", 0.0)
        presence["state"] = "present"
        # The domain is past its 24 h and goes first; then the line.
        for _ in range(2):
            assert await co.one_pass() == 1
            await co.settle()
        assert [(w.state, w.mode) for w in await all_work(co)] == [("done", "due")] * 2
    play(go)


def test_a_look_cut_by_off_keeps_its_steps_and_goes_on_from_there():
    async def go(co, world, clock, presence):
        a_line(world, 6)
        real = world.open

        async def off_after_two(self, ref, **kw):
            got = await type(world).open(self, ref, **kw)
            if len(world.read) == 2:
                presence["state"] = "off"
            return got
        fresh = world.fresh

        def eyes():
            one = fresh()
            one.open = lambda ref, **kw: off_after_two(one, ref, **kw)
            return one
        world.fresh = eyes
        await co.one_pass()
        await co.settle()
        half = (await all_work(co))[0]
        assert (half.state, half.waiting_on, len(half.steps_json)) == ("admitted", "presence_off", 2)
        assert half.opened_refs == ["memory_episode:m0", "memory_episode:m1"] and half.steps_json[1].took == "memory_episode:m2"
        clock.on(days=10)
        await co.one_pass()                                      # still off
        world.fresh, presence["state"] = fresh, "present"
        await co.one_pass()
        await co.settle()
        done = (await all_work(co))[0]
        assert done.work_id == half.work_id and done.state == "done" and done.started_at == half.started_at
        assert done.opened_refs == [f"memory_episode:m{i}" for i in range(6)] and [s.n for s in done.steps_json] == [1, 2, 3, 4, 5, 6]
        # The two records read again were paid for again: the bill is never smaller than what was read.
        assert done.db_seconds == pytest.approx(0.5 * len(world.read)) and len(world.read) == 8
        assert real is not None
    play(go)


def test_a_look_cut_by_a_restart_goes_back_in_line():
    async def go(co, world, clock, presence):
        a_line(world, 3)
        work = await co._open_chain(ExplorationRequestV1(start_ref="memory_episode:m0", why="t"), clock(), root_kind="thing", domain="memory", mode="due")
        work.state, work.started_at = "running", clock()
        await co.store.save_work(work)
        assert await co.store.recover() == 1
        assert await co.one_pass() == 1
        await co.settle()
        assert [(w.state, w.work_id) for w in await all_work(co)] == [("done", work.work_id)]
    play(go)


def test_every_domain_is_looked_at_each_day_and_then_a_mode_is_drawn_and_stored():
    async def go(co, world, clock, presence):
        for d in DOMAINS:
            for i in range(3):
                world.add(f"memory_episode:{d}{i}")
                world.start(f"memory_episode:{d}{i}", d)
        world.start("memory_episode:gone", "body")
        for _ in range(9):
            await co.one_pass()
            await co.settle()
            clock.on(minutes=1)
        rows = await all_work(co)
        assert [w.domain for w in rows[:5]] == list(DOMAINS) and {w.mode for w in rows[:5]} == {"due"}
        assert {w.mode for w in rows[5:]} <= {"coverage", "wandering"}
        assert len({w.start_ref for w in rows}) == len(rows)    # no start twice in a day
        clock.on(hours=24)
        await co.one_pass()
        await co.settle()
        assert (await all_work(co))[-1].mode == "due"           # the day is over: the domain waiting longest again
    play(go)


def test_context_led_is_refused_with_its_reason_and_investigators_too():
    async def go(co, world, clock, presence):
        for kw, mode in (({}, "context_led"), ({"kind": "investigator"}, "request")):
            assert await co._open_chain(ExplorationRequestV1(start_ref="want:w", why="t", **kw), clock(), root_kind="thing",
                                        domain="intention", mode=mode) is None
        rows = await all_work(co)
        assert [(w.state, w.reason) for w in rows] == [("refused", "context_led_waits_for_the_replay"), ("refused", "only_prime_asks_for_an_investigation")]
        assert all(w.finished_at and not w.admitted_at for w in rows)
        assert await co.one_pass() == 0 and world.read == []
        chains = await co.store._do("SELECT state FROM work_chain")
        assert {c["state"] for c in chains} == {"closed"}
    play(go)


def test_the_first_context_led_look_starts_the_comparison_and_hides_the_mode(db):
    async def go(co, world, clock, presence):
        async def ask(ref):
            return await co._open_chain(ExplorationRequestV1(start_ref=ref, why="t"), clock(), root_kind="thing", domain="intention", mode="context_led")

        def window():
            return db.execute("SELECT window_id, closes_at FROM experience_blind_window").fetchall()
        clock.at = datetime.now(timezone.utc)
        assert await ask("want:a") is None and window() == [] and await co.store.hiding() is False     # refused: nothing starts
        co.replay_passed = True
        end = (clock() + timedelta(days=29)).replace(hour=0, minute=0, second=0, microsecond=0)     # at least 28 days, and no time of a look
        assert (await ask("want:b")).mode == "context_led"
        assert window() == [(MODE_TEST_WINDOW, end)] and await co.store.hiding() is True
        clock.on(days=3)
        await ask("want:c")
        assert window()[0][1] == end      # the end does not move
        db.execute("DROP TABLE experience_blind_window")
        with pytest.raises(Exception, match="experience_blind_window"):
            await ask("want:d")
        assert "want:d" not in {w.start_ref for w in await all_work(co)}
    play(go)


def test_a_window_left_by_a_trial_refuses_the_first_context_led_look_with_its_own_reason(db):
    """Run on, the comparison would have its arms readable: at once, or from the day the old window closes."""
    async def go(co, world, clock, presence):
        async def ask(ref):
            return await co._open_chain(ExplorationRequestV1(start_ref=ref, why="t"), clock(), root_kind="thing", domain="intention", mode="context_led")
        co.replay_passed = True
        for days in (-1, 5):
            db.execute("DELETE FROM experience_blind_window")
            db.execute("INSERT INTO experience_blind_window VALUES (%s, %s)", (MODE_TEST_WINDOW, clock() + timedelta(days=days)))
            assert await ask("want:a") is None
        assert {(w.state, w.reason) for w in await all_work(co)} == {("refused", "mode_test_window_closes_too_early")}
        assert (await co.store.counts(NOW - timedelta(days=1)))["why_not"] == {"mode_test_window_closes_too_early": 2}
        # The owner removes the row: the comparison starts. After its 28 days context-led looks go on, with nothing left to hide.
        db.execute("DELETE FROM experience_blind_window")
        assert (await ask("want:b")).mode == "context_led"
        clock.on(days=40)
        assert (await ask("want:c")).mode == "context_led"
    play(go)


def test_a_look_asked_for_in_shadow_makes_no_finding_after_it(db):
    """Its stored switch says shadow. The episode is still open, so the next look makes the finding."""
    async def go(co, world, clock, presence):
        add_look(db, "one")
        look = (await co.store._do("SELECT * FROM scout_look WHERE look_id = 'one'"))[0]
        world.add("scout_look:one", "organ:reading_turn", look=look, upstream="reading_turn")
        world.add("organ:reading_turn")
        await co._follow_changed_looks(clock())                     # in line, not started: the process stops here
        co.s = co.s.model_copy(update={"scouts_shadow": False})
        for found in ([], ["deviation"]):
            await co.one_pass()
            await co.settle()
            assert [f.kind for f in await co.store.findings(NOW - timedelta(days=1))] == found
            clock.on(hours=25)
        assert [w.limits_json["scouts_shadow"] for w in await all_work(co)] == [True, False]
    play(go)


def test_a_finding_asks_for_two_more_and_the_depth_is_refused_in_the_ledger():
    """A wide web: every look finds a connection and leaves options over."""
    async def go(co, world, clock, presence):
        n = 40000
        for i in range(n):
            world.add(f"memory_episode:m{i}", *[f"memory_episode:m{j}" for j in (3 * i + 1, 3 * i + 2, 3 * i + 3) if j < n],
                      at=NOW - timedelta(days=i % 50))
        world.start("memory_episode:m0", "memory")
        for _ in range(12):
            await co.one_pass()
            await co.settle()
            clock.on(minutes=1)
        rows = await all_work(co)
        by = {w.work_id: w for w in rows}
        assert {w.depth for w in rows if w.state == "done"} == {1, 2, 3}
        refused = [w for w in rows if w.state == "refused"]
        assert refused and all(w.reason.startswith("too_deep") and w.depth == 4 for w in refused)
        for w in rows:
            assert (w.parent_id is None) == (w.depth == 1)
            if w.parent_id:
                assert w.asked_by.startswith("finding:") and by[w.parent_id].depth == w.depth - 1
            assert sum(c.parent_id == w.work_id and c.state != "refused" for c in rows) <= 2
        assert len([w for w in rows if w.state != "refused"]) <= 12 and len({w.chain_id for w in rows}) == 1
        assert (await co.store._do("SELECT state FROM work_chain"))[0]["state"] == "closed"
    play(go)


def test_a_failed_read_is_unavailable_and_never_nothing_there():
    async def go(co, world, clock, presence):
        world.add("want:a", status="unavailable")
        world.start("want:a", "intention")
        await co.one_pass()
        await co.settle()
        w = (await all_work(co))[0]
        assert (w.state, w.reason, w.steps_json[0].status, w.opened_refs) == ("failed", "unavailable: down", "unavailable", [])
        clock.on(minutes=1)
        # One bad record on the way: the look says so, goes on, and does not count it as opened.
        world.add("memory_episode:a", "want:a", "memory_episode:b")
        world.add("memory_episode:b")
        world.start("memory_episode:a", "memory")
        co._starts_at = None
        await co.one_pass()
        await co.settle()
        w = (await all_work(co))[1]
        assert w.state == "done" and w.domain == "memory" and "want:a" not in w.opened_refs and {s.ref: s.status for s in w.steps_json}["want:a"] == "unavailable"
        assert await co.store.findings(NOW - timedelta(days=1)) == []
    play(go)


def test_database_time_holds_work_back_and_it_stays_in_line():
    async def go(co, world, clock, presence):
        a_line(world, 2)
        world.cost = 24.0
        a_line(world, 2, prefix="memory_episode:other")
        # 40 s an hour. The first look takes 48 s (its own limit is 30 s and it ends at the step that crosses it).
        assert await co.one_pass() == 1
        await co.settle()
        clock.on(minutes=1)
        waiting = await co._open_chain(ExplorationRequestV1(start_ref="memory_episode:other0", why="t"), clock(), root_kind="thing", domain="memory", mode="coverage")
        assert await co.one_pass() == 0 and co.last["idle"] == "database_time"
        clock.on(minutes=1)
        await co.one_pass()
        row = (await co.store.work("work_id = %(w)s", {"w": waiting.work_id}))[0]
        assert row.state == "admitted" and row.waiting_on == "database_time" and row.waited_seconds > 0
        clock.on(hours=3)
        assert await co.one_pass() == 1
        await co.settle()
        assert (await co.store.work("work_id = %(w)s", {"w": waiting.work_id}))[0].state in ("done", "stopped")
    play(go, EXPLORER_DB_SECONDS_PER_DAY=960.0)


def test_out_of_database_time_it_looks_less_often_and_a_nudge_still_wakes_it():
    async def go(co, world, clock, presence):
        a_line(world, 2)
        world.cost = 24.0
        await co.one_pass()
        assert co.pause_sec() == co.s.pass_sec      # time left, so the next pass comes as always
        await co.settle()
        clock.on(minutes=1)
        assert await co.one_pass() == 0 and co.last["idle"] == "database_time"
        assert co.pause_sec() == 8 * co.s.pass_sec
        co.last_error = "the pass after it failed"
        assert co.pause_sec() == co.s.pass_sec
        co.last_error = None
        # The line must not lose waiting time to the longer pause: one pass counts at most 10 times pass_sec.
        assert co.pause_sec() <= 10 * co.s.pass_sec
        stop, passes, real = asyncio.Event(), [], co.one_pass

        async def counted():
            passes.append(await real())
            stop.set() if len(passes) == 2 else asyncio.get_running_loop().call_later(0.05, co.nudge)

        co.one_pass = counted
        await asyncio.wait_for(co.run_forever(stop), 5)      # 8 x 15 s without the nudge
        assert passes == [0, 0]
        clock.on(hours=3)
        await real()
        assert co.pause_sec() == co.s.pass_sec
        await co.settle()
    play(go, EXPLORER_DB_SECONDS_PER_DAY=960.0)


def test_choosing_that_no_look_was_billed_for_yet_already_counts():
    async def go(co, world, clock, presence):
        a_line(world, 2)
        assert await co.time_left(clock()) > 39
        co.store.seconds += 20.0
        assert await co.one_pass() == 0 and co.last["idle"] == "database_time" and co.last["db_seconds_left"] < 20
    play(go, EXPLORER_DB_SECONDS_PER_DAY=960.0)


def test_the_loop_itself_waits_the_longer_pause():
    """In real time: between two passes nobody asked for, out of database time and while Prime is OFF, 8 x 0.2 s go by. With time left, 0.2 s."""
    async def go(co, world, clock, presence):
        real, state = co.one_pass, {"presence": "present", "idle": None}

        async def between_two_passes(**now) -> float:
            stop, at = asyncio.Event(), []

            async def told():
                co.last = {**state, **now}
                at.append(asyncio.get_running_loop().time())
                stop.set() if len(at) == 2 else None
                return 0
            co.one_pass = told
            await asyncio.wait_for(co.run_forever(stop), 5)
            return at[1] - at[0]

        assert await between_two_passes(idle="database_time") >= 1.5
        assert await between_two_passes(presence="off", why="switched_off") >= 1.5
        assert await between_two_passes(presence="off", why="unread: TimeoutError") < 1.2     # nobody says when it can be read again
        assert await between_two_passes(idle="agenda_unread: TimeoutError") < 1.2
        assert await between_two_passes() < 1.2
        co.one_pass = real
        presence["state"] = "off"
        await co.one_pass()
        assert co.pause_sec() == 8 * co.s.pass_sec
    play(go, EXPLORER_PASS_SEC=0.2)


def test_a_look_stops_at_six_steps_at_its_database_seconds_and_at_its_wall_time(monkeypatch):
    async def go(co, world, clock, presence):
        a_line(world, 20)
        await co.one_pass()
        await co.settle()
        w = (await all_work(co))[0]
        assert len(w.steps_json) == 6 and w.state == "done" and w.steps_json[-1].took is None
        world.cost = 12.0
        a_line(world, 20, prefix="memory_episode:slow")
        clock.on(hours=25)
        await co.one_pass()
        await co.settle()
        w = [x for x in await all_work(co) if x.start_ref == "memory_episode:slow0"][0]
        assert w.state == "stopped" and w.reason.startswith("database_time") and len(w.steps_json) == 3
        import app.coordinator as m
        ticks = iter(range(0, 10**6, 200))
        # The coordinator's clock only: the event loop reads time.monotonic too, and would use up the ticks.
        monkeypatch.setattr(m, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
        world.cost = 0.1
        a_line(world, 20, prefix="memory_episode:long")
        co._starts_at = None
        clock.on(hours=25)
        for _ in range(3):
            await co.one_pass()
            await co.settle()
        w = [x for x in await all_work(co) if x.start_ref == "memory_episode:long0"][0]
        assert (w.state, w.reason) == ("stopped", "wall_time") and len(w.steps_json) < 6
    play(go)


def test_waiting_work_expires_after_72_hours_of_presence():
    async def go(co, world, clock, presence):
        await co._open_chain(ExplorationRequestV1(start_ref="memory_episode:x", why="t"), clock(), root_kind="thing", domain="memory", mode="coverage")
        await co.store.waited(72 * 3600 + 1, "database_time")
        assert await co.store.expire(72 * 3600, clock()) == 1
        w = (await all_work(co))[0]
        assert (w.state, w.reason) == ("stopped", "expired: waited on database_time")
        assert (await co.store._do("SELECT state FROM work_chain"))[0]["state"] == "closed"
    play(go)


def add_look(db, look_id, **kw):
    row = {"look_id": look_id, "scout": "organ", "region_id": "organ:reading_turn", "upstream": "reading_turn", "changed_since": NOW,
           "forecast_json": "{}", "forecast_at": NOW, "read_at": NOW, "status": "changed", "opened_json": "{}", "surprise_nats": 5.0, "raw_nats": 6.0,
           "reach": 0.5, "picked_by": "explore", "grading_json": "{}", "independent": True, **kw}
    db.execute(f"INSERT INTO scout_look ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))})", list(row.values()))


def test_a_sentinel_in_shadow_starts_one_look_for_each_episode_and_makes_no_finding(db):
    add_look(db, "one")
    add_look(db, "again", forecast_at=NOW + timedelta(minutes=5), read_at=NOW + timedelta(minutes=5))
    add_look(db, "calm", region_id="organ:reverie", changed_since=None, status="stable", surprise_nats=0.0)

    async def go(co, world, clock, presence):
        look = (await co.store._do("SELECT * FROM scout_look WHERE look_id = 'one'"))[0]
        world.add("scout_look:one", "organ:reading_turn", look=look, upstream="reading_turn")
        world.add("organ:reading_turn")
        clock.on(minutes=10)
        for _ in range(3):
            await co.one_pass()
            await co.settle()
        rows = await all_work(co)
        assert [(w.start_ref, w.domain, w.mode, w.asked_by, w.state) for w in rows] == [
            ("scout_look:one", "organ", "request", "scout_look:one", "done")]
        found = await co.store.findings(NOW - timedelta(days=1))
        assert [f.kind for f in found] == ([] if co.s.scouts_shadow else ["deviation"])
        assert co.s.scouts_shadow or (found[0].look_id == "one" and found[0].measure == 5.0)
    play(go)
    db.execute("TRUNCATE exploration_work, work_chain, exploration_finding")
    play(go, SCOUTS_SHADOW=False)


def test_the_mode_is_hidden_only_while_the_comparison_runs_and_never_logged(db, caplog):
    async def go(co, world, clock, presence):
        a_line(world, 2)
        with caplog.at_level(logging.DEBUG):
            await co.one_pass()
            await co.settle()
        await co._open_chain(ExplorationRequestV1(start_ref="want:w", why="t"), clock(), root_kind="thing", domain="intention", mode="coverage")
        assert not any(word in caplog.text for word in ("coverage", "wandering", "mode", "due"))

        async def shown():
            hide = await co.store.hiding()
            return hide, "mode" in (await co.report(hide=hide))["in_line"][0]
        assert await shown() == (False, True)                    # no closing time stored: the comparison has not started
        await co.store._do("INSERT INTO experience_blind_window VALUES (%s, now() + interval '1 hour')", (MODE_TEST_WINDOW,))
        assert await shown() == (True, False)
        await co.store._do("UPDATE experience_blind_window SET closes_at = now() - interval '1 second'")
        assert await shown() == (False, True)
        await co.store._do("DROP TABLE experience_blind_window")
        assert await shown() == (True, False)                    # cannot be read: hidden
    play(go)


def test_the_bill_for_choosing_goes_on_the_look_and_the_price_is_kept_by_domain():
    async def go(co, world, clock, presence):
        a_line(world, 2)
        world.add("want:w")
        world.start("want:w", "intention")
        for _ in range(2):
            await co.one_pass()
            await co.settle()
        rows = await all_work(co)
        assert all(w.pick_seconds > 0 for w in rows)
        cost = {r["domain"]: r for r in (await co.report(hide=False))["cost_of_a_look"]}
        assert cost["memory"]["read_mean"] == pytest.approx(1.0) and cost["intention"]["read_mean"] == pytest.approx(0.5)
        assert cost["memory"]["total_mean"] > 1.0
    play(go)


def test_the_loop_says_when_it_can_not_work_and_goes_on():
    async def go(co, world, clock, presence):
        stop, seen = asyncio.Event(), []

        async def broken():
            seen.append(co.last_error)
            if len(seen) == 2:
                stop.set()
            raise ConnectionError("no database")
        co.one_pass = broken
        co.nudge()
        await asyncio.wait_for(co.run_forever(stop), 5)
        assert seen == [None, "ConnectionError: no database"] and co.health()["last_error"]
    play(go, EXPLORER_PASS_SEC=0.05)


def test_the_shipped_settings_start_the_first_look_and_the_next_ones():
    """An empty ledger, and one that was empty for days, both hold enough for one look at once. The floor for a small budget is in test_rules.py."""
    async def go(co, world, clock, presence):
        co.s = Settings()
        world.cost = 0.05
        for i in range(5):
            world.add(f"memory_episode:{i}")
            world.start(f"memory_episode:{i}", "memory")
        assert await co.one_pass() == 1
        await co.settle()
        clock.on(minutes=1)
        assert await co.one_pass() == 1
        await co.settle()
        clock.on(days=9)
        assert await co.one_pass() == 1
        await co.settle()
        assert [w.state for w in await all_work(co)] == ["done"] * 3
    play(go)


def test_a_look_that_could_not_store_its_end_goes_back_in_line():
    async def go(co, world, clock, presence):
        a_line(world, 3)
        real, down = co.store.save_work, []

        async def flaky(work):
            if down:
                raise ConnectionError("no database")
            if work.steps_json:
                down.append(1)
            await real(work)
        co.store.save_work = flaky
        await co.one_pass()
        await co.settle()
        assert (await all_work(co))[0].state == "running" and not co._running
        co.store.save_work = real
        clock.on(minutes=1)
        await co.one_pass()
        await co.settle()
        rows = await all_work(co)
        assert len(rows) == 1 and rows[0].state == "done" and len(rows[0].steps_json) == 3
    play(go)


def test_an_unread_start_is_not_a_visit_and_is_tried_the_next_day():
    async def go(co, world, clock, presence):
        world.add("memory_episode:a", status="unavailable")
        world.start("memory_episode:a", "memory")
        for hours in (0, 1, 24):
            clock.on(hours=hours)
            await co.one_pass()
            await co.settle()
            assert "memory_episode:a" not in co.visited and await co.store.visited(NOW - timedelta(days=1)) == {}
        assert [w.state for w in await all_work(co)] == ["failed", "failed"]
        price = (await co.store.cost(NOW - timedelta(days=1)))[0]
        assert (price["looks"], price["failed"]) == (2, 2)       # paid for, and shown as failed
    play(go)


def test_a_due_domain_with_nothing_free_hides_no_other_one():
    async def go(co, world, clock, presence):
        world.add("want:w")
        world.add("curiosity_run:c")
        world.start("want:w", "intention")
        world.start("curiosity_run:c", "organ")
        await co._open_chain(ExplorationRequestV1(start_ref="want:w", why="t"), clock(), root_kind="thing", domain="intention", mode="request")
        work = await co._due(clock())
        assert (work.domain, work.mode) == ("organ", "due")
    play(go)


def test_the_joining_checks_stay_inside_the_look_and_lose_nothing():
    async def go(co, world, clock, presence):
        world.add("memory_episode:a", "referent:r", at=NOW - timedelta(days=9))
        world.add("referent:r", "memory_episode:b", "memory_episode:c")
        world.add("memory_episode:b", at=NOW)
        world.add("memory_episode:c", at=NOW)
        world.start("memory_episode:a", "memory")

        def eyes():
            one = World.fresh(world)

            async def broken(thing, lo):
                raise TimeoutError("statement timeout")
            one.touches = broken
            return one
        world.fresh = eyes
        await co.one_pass()
        await co.settle()
        w = (await all_work(co))[0]
        assert w.state == "done" and w.result_json["findings"] and w.result_json["unchecked"] == "TimeoutError: statement timeout"
    play(go)


def test_the_same_finding_is_stored_once_however_many_came_between(db):
    async def go(co, world, clock, presence):
        world.add("want:w", open_item={"last_touch": NOW - timedelta(days=30), "own_gaps": [86400.0] * 9, "kind_gaps": []})
        for day in range(2):
            work = await co._open_chain(ExplorationRequestV1(start_ref="want:w", why="t"), clock(), root_kind="thing", domain="intention", mode="request")
            await co._start(work, clock())
            await co.settle()
            if not day:
                db.execute("INSERT INTO exploration_finding (finding_id, kind, things, evidence_refs, measure, measure_json, work_id, chain_id, "
                           "upstream, shares_with, found_at) SELECT 'f' || i, 'gap', ARRAY['want:other' || i], ARRAY['want:x'], 1, '{}', 'w', "
                           "chain_id, 'x', '{}', now() + interval '1 day' FROM work_chain, generate_series(1, 300) i")
            clock.on(days=2)
        assert [f.kind for f in await co.store.findings(NOW - timedelta(days=1), things=["want:w"])] == ["gap"]
    play(go)


def test_a_graph_look_asks_for_graph_looks_and_a_new_chain_is_stored_whole(db):
    async def go(co, world, clock, presence):
        for i in range(60):
            world.add(f"graph_node:n{i}", *[f"graph_node:n{j}" for j in (3 * i + 1, 3 * i + 2, 3 * i + 3) if j < 60], at=NOW - timedelta(days=i))
        world.start("graph_node:n0", "graph")
        await co.one_pass()
        await co.settle()
        assert {w.domain for w in await all_work(co) if w.depth == 2} == {"graph"}
        db.execute("ALTER TABLE exploration_work RENAME TO gone")
        with pytest.raises(Exception, match="exploration_work"):
            await co._open_chain(ExplorationRequestV1(start_ref="want:w", why="t"), clock(), root_kind="scout_look", domain="organ", mode="request")
        assert db.execute("SELECT count(*) FROM work_chain WHERE root_kind = 'scout_look'").fetchone()[0] == 0
    play(go)


def test_an_episode_open_when_shadow_ends_makes_its_finding_then(db):
    async def go(co, world, clock, presence):
        add_look(db, "one")
        look = (await co.store._do("SELECT * FROM scout_look WHERE look_id = 'one'"))[0]
        world.add("scout_look:one", "organ:reading_turn", look=look, upstream="reading_turn")
        world.add("organ:reading_turn")

        async def passes(n=2):
            for _ in range(n):
                clock.on(minutes=1)
                await co.one_pass()
                await co.settle()
            return [f.kind for f in await co.store.findings(NOW - timedelta(days=1))]
        assert await passes() == [] and len(await all_work(co)) == 1
        clock.on(hours=25)
        assert await passes() == [] and len(await all_work(co)) == 1        # still in shadow: followed once
        co.s = co.s.model_copy(update={"scouts_shadow": False})
        assert await passes() == ["deviation"] and len(await all_work(co)) == 2
        clock.on(hours=25)
        assert await passes() == ["deviation"] and len(await all_work(co)) == 2
    play(go)


def test_a_follow_up_that_could_not_be_read_is_tried_the_next_day_three_times_at_most(db):
    async def go(co, world, clock, presence):
        add_look(db, "one")
        world.add("scout_look:one", status="unavailable")
        for day in range(6):
            db.execute("UPDATE scout_look SET forecast_at = %s", (clock(),))         # the episode goes on
            for _ in range(2):
                clock.on(minutes=1)
                await co.one_pass()
                await co.settle()
            assert [w.state for w in await all_work(co)] == ["failed"] * min(day + 1, 3)
            clock.on(hours=25)
    play(go, SCOUTS_SHADOW=False)


def test_an_end_that_can_not_be_stored_waits_is_paid_for_and_stops_after_three():
    async def go(co, world, clock, presence):
        a_line(world, 2)
        real = co.store.save_work

        async def never_the_end(work):
            if work.finished_at or work.result_json:
                raise ValueError("a value the table refuses")
            await real(work)
        co.store.save_work = never_the_end
        bill = []
        for n in range(1, 4):
            co._nudge.clear()
            assert await co.one_pass() == 1
            await co.settle()
            assert co._nudge.is_set() is (n == 3)                # not at once: the next pass
            bill.append(len(world.read))
            clock.on(minutes=1)
        row = (await all_work(co))[0]
        assert (row.state, len(await all_work(co))) == ("failed", 1) and row.reason.startswith("its end could not be stored")
        assert row.db_seconds == pytest.approx(0.5 * len(world.read)) and bill == sorted(bill) and not co._unstored
        assert (await co.store._do("SELECT state FROM work_chain"))[0]["state"] == "closed"
    play(go)


def test_a_look_that_breaks_has_paid_for_what_it_read():
    async def go(co, world, clock, presence):
        a_line(world, 2)

        async def broken(*_):
            raise RuntimeError("a fault")
        co._findings = broken
        await co.one_pass()
        await co.settle()
        row = (await all_work(co))[0]
        assert (row.state, row.reason, row.db_seconds) == ("failed", "RuntimeError: a fault", 1.0)
    play(go)


def test_a_restart_after_the_findings_were_stored_keeps_them_and_what_they_asked_for():
    async def go(co, world, clock, presence):
        for i in range(60):
            world.add(f"memory_episode:m{i}", *[f"memory_episode:m{j}" for j in (3 * i + 1, 3 * i + 2, 3 * i + 3) if j < 60],
                      at=NOW - timedelta(days=i))
        world.start("memory_episode:m0", "memory")
        real = co.store.save_work

        async def stopped(work):
            if work.result_json:
                raise asyncio.CancelledError
            await real(work)
        co.store.save_work = stopped
        await co.one_pass()
        await asyncio.gather(*(t for _, t in co._running.values()), return_exceptions=True)
        co.store.save_work = real
        found = await co.store.findings(NOW - timedelta(days=1))
        assert found and (await all_work(co))[0].result_json is None
        co._running.clear()
        clock.on(minutes=1)
        await co.one_pass()
        await co.settle()
        rows = await all_work(co)
        assert set(rows[0].result_json["findings"]) == {f.finding_id for f in await co.store.findings(NOW - timedelta(days=1))} >= {found[0].finding_id}
        assert sum(w.parent_id == rows[0].work_id for w in rows) == 2
    play(go)


def test_the_end_of_shadow_brings_back_no_episode_that_had_closed(db):
    add_look(db, "old")
    add_look(db, "calm", changed_since=None, status="stable", surprise_nats=0.0, forecast_at=NOW + timedelta(hours=8), read_at=NOW + timedelta(hours=8))

    async def go(co, world, clock, presence):
        for look_id in ("old", "new"):
            world.add(f"scout_look:{look_id}", "organ:reading_turn", upstream="reading_turn",
                      look={"look_id": look_id, "status": "changed", "surprise_nats": 5.0, "independent": True, "region_id": "organ:reading_turn",
                            "upstream": "reading_turn"})
        world.add("organ:reading_turn")

        async def passes():
            for _ in range(2):
                clock.on(minutes=1)
                await co.one_pass()
                await co.settle()
            return [f.look_id for f in await co.store.findings(NOW - timedelta(days=1))]
        assert await passes() == [] and len(await all_work(co)) == 1
        assert await co.store.sentinel_changes() == {"episodes": 1, "with_a_finding": 0, "open_without_one": 0, "closed_without_one": 1}
        clock.on(hours=25)
        co.s = co.s.model_copy(update={"scouts_shadow": False})
        assert co.health()["scouts_shadow"] is False
        assert await passes() == [] and len(await all_work(co)) == 1
        add_look(db, "new", changed_since=clock(), forecast_at=clock(), read_at=clock())
        assert await passes() == ["new"]
        assert (await co.report(hide=False))["sentinel_changes"] == {"episodes": 2, "with_a_finding": 1, "open_without_one": 0, "closed_without_one": 1}
        # The ledger itself says when shadow ended: each look carries the switch it was asked for under.
        assert [w.limits_json["scouts_shadow"] for w in await all_work(co)] == [True, False]
    play(go)
