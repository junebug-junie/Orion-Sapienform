"""A start whose graph look died with the graph login gets it back, or is written off in its own row (issue #6025).

The ledger rows are put in by hand: what matters is what a look that failed for the outage's reason leaves behind, and what the repair does
about it. The graph read itself is the fake World's, and ``graph_read`` says how the newest one ended — which is what decides whether a debt
look may start at all.
"""

from __future__ import annotations

from datetime import timedelta

from conftest import NOW, needs_pg, play
from test_obeys import put, said

from orion.exploration import rules

OUTAGE = "unavailable: RuntimeError: unavailable:AuthenticationError"
BROKEN = "unavailable: KeyError: 'the record is not in the graph'"    # a failure that says something about the start, not about the login


def readable(world) -> None:
    """The newest graph read worked. Until it has, no debt look starts and nothing is written off."""
    world.graph_read.clear()
    world.graph_read.update(error=None, since=None)


def in_order(db) -> list[tuple[str, str]]:
    """Every look the passes started, oldest first: where from, and by which rule."""
    return [(r[0], r[1]) for r in db.execute("SELECT start_ref, mode FROM exploration_work WHERE started_at IS NOT NULL "
                                             "ORDER BY requested_at, started_at").fetchall()]


def looked(db, ref: str, at, *, state: str = "done", opened: bool = True, domain: str = "graph") -> None:
    """A look some other rule made from this start."""
    db.execute("INSERT INTO work_chain (chain_id, root_ref, root_kind, started_by_prime, limits_json, state, opened_at) VALUES (%s, %s, 'thing', false, '{}', 'closed', %s)",
               (f"c-{ref}-{at}", ref, at))
    db.execute("INSERT INTO exploration_work (work_id, kind, chain_id, domain, start_ref, mode, depth, why, limits_json, state, reason, "
               "waited_seconds, db_seconds, pick_seconds, wall_seconds, steps_json, opened_refs, requested_at, finished_at) "
               "VALUES (%s, 'explorer', %s, %s, %s, 'coverage', 1, 't', '{}', %s, %s, 0, 0, 0, 0, '[]', %s, %s, %s)",
               (f"w-{ref}-{at}", f"c-{ref}-{at}", domain, ref, state, {"stopped": "wall_time", "failed": "KeyError: broke"}.get(state), [ref] if opened else [], at, at))


def owe(db, ref: str, *, days_ago: float = 5) -> None:
    """One graph look that failed while the login was gone, and the chain it belonged to."""
    at = NOW - timedelta(days=days_ago)
    db.execute("INSERT INTO work_chain (chain_id, root_ref, root_kind, started_by_prime, limits_json, state, opened_at) "
               "VALUES (%s, %s, 'thing', false, '{}', 'closed', %s)", (f"c-{ref}", ref, at))
    db.execute("INSERT INTO exploration_work (work_id, kind, chain_id, domain, start_ref, mode, depth, why, limits_json, state, reason, "
               "waited_seconds, db_seconds, pick_seconds, wall_seconds, steps_json, opened_refs, requested_at, finished_at) "
               "VALUES (%s, 'explorer', %s, 'graph', %s, 'coverage', 1, 't', '{}', 'failed', %s, 0, 0, 0, 0, '[]', '{}', %s, %s)",
               (f"w-{ref}-old", f"c-{ref}", ref, OUTAGE, at, at))


def asked(db, ref: str) -> list[tuple[str, str]]:
    """The looks the repair asked for, in order: state and reason."""
    return [(r[0], r[1] or "") for r in db.execute(
        "SELECT state, reason FROM exploration_work WHERE start_ref = %s AND mode = 'request' ORDER BY requested_at", (ref,)).fetchall()]


def fail_last_ask(db, ref: str, reason: str, at) -> None:
    db.execute("UPDATE exploration_work SET state = 'failed', reason = %s, finished_at = %s WHERE asked_by = %s",
               (reason, at, rules.GRAPH_DEBT_REF + ref))


@needs_pg
def test_a_start_that_owes_a_graph_look_is_looked_at_again_before_the_daily_rules(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:a")
        readable(world)
        return await c._graph_debt(NOW)

    work = play(go)
    assert work is not None and work.start_ref == "referent:a" and work.domain == "graph"
    # A repair look is a request: it counts in no comparison of modes, and it says which debt it is paying.
    assert work.mode == "request" and work.asked_by == rules.GRAPH_DEBT_REF + "referent:a"
    assert asked(db, "referent:a") == [("admitted", "")]


@needs_pg
def test_between_two_repair_looks_the_ledger_is_not_read_for_them(db):
    """Every pass with time left comes by here, and the repair may start one look in 2 h (Orion's second question on PR #6090)."""
    async def go(c, world, clock, presence):
        owe(db, "referent:a")
        owe(db, "referent:b")
        readable(world)
        assert await c._graph_debt(NOW) is not None
        reads, real = [], c.store._do

        async def told(sql, params=None):
            reads.append(sql)
            return await real(sql, params)
        c.store._do = told
        assert await c._graph_debt(NOW + timedelta(minutes=1)) is None
        between = len(reads)
        assert c.graph_debt["owing"] == 2
        assert await c._graph_debt(NOW + rules.DEBT_SPACING) is not None      # and the next one still comes
        return between, len(reads)

    between, later = play(go)
    assert between == 0 and later > 0


@needs_pg
def test_a_start_that_has_had_a_graph_look_since_owes_nothing(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:b")
        readable(world)
        looked(db, "referent:b", NOW - timedelta(days=2))
        return await c._debt_rows(NOW), await c._graph_debt(NOW)

    assert play(go) == ([], None) and asked(db, "referent:b") == []


@needs_pg
def test_a_memory_look_from_the_same_start_does_not_pay_a_graph_debt(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:m")
        readable(world)
        looked(db, "referent:m", NOW - timedelta(days=2), domain="memory")
        return await c._graph_debt(NOW)

    assert play(go) is not None


@needs_pg
def test_three_reads_of_a_start_that_will_not_open_and_it_is_written_off_once(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:c")
        readable(world)
        for try_no in range(1, rules.DEBT_TRIES + 1):
            at = NOW + timedelta(days=try_no)
            assert (await c._graph_debt(at)) is not None, f"try {try_no} asked for no look"
            fail_last_ask(db, "referent:c", BROKEN, at)
        written = await c._graph_debt(NOW + timedelta(days=rules.DEBT_TRIES + 1))
        again = await c._graph_debt(NOW + timedelta(days=rules.DEBT_TRIES + 2))
        return written, again, asked(db, "referent:c")

    written, again, seen = play(go)
    assert written is None and again is None            # the row is stored; there is no look to start, and it is not asked for twice
    off = [r for r in seen if r[1].startswith(rules.UNTESTED)]
    assert len(seen) == rules.DEBT_TRIES + 1 and len(off) == 1
    assert off[0][0] == "refused" and off[0][1].endswith("(#6025)")


@needs_pg
def test_a_graph_look_that_failed_again_for_the_outage_spends_no_try(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:d")
        readable(world)
        for try_no in range(1, rules.DEBT_TRIES + 2):
            at = NOW + timedelta(days=try_no)
            await c._graph_debt(at)
            fail_last_ask(db, "referent:d", OUTAGE, at)
        return asked(db, "referent:d")

    seen = play(go)
    assert len(seen) == rules.DEBT_TRIES + 1 and not any(r[1].startswith(rules.UNTESTED) for r in seen)


@needs_pg
def test_while_the_newest_graph_read_fails_no_debt_look_starts_and_no_try_is_spent(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:e")                                   # graph_read is empty: "not read yet" proves no login
        return await c._graph_debt(NOW), asked(db, "referent:e"), c.graph_debt_error

    held, seen, why = play(go)
    assert held is None and seen == [] and "can not be read" in (why or "")


@needs_pg
def test_a_graph_read_that_started_failing_holds_the_debt_too(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:g")
        readable(world)
        await c._graph_debt(NOW)
        world.graph_read.update(error="AuthenticationError: Authentication failed", since=NOW.isoformat())
        return await c._graph_debt(NOW + timedelta(days=1)), asked(db, "referent:g")

    held, seen = play(go)
    assert held is None and len(seen) == 1


# --- the whole pass: what the debt goes before, and what goes before it ------------------------------------------------------------


async def a_pass(c, clock, **later) -> int:
    n = await c.one_pass()
    await c.settle()
    clock.on(**(later or {"minutes": 1}))
    return n


def two_debts_and_a_memory(db, world) -> None:
    owe(db, "referent:a", days_ago=6)
    owe(db, "referent:b", days_ago=5)
    for ref in ("referent:a", "referent:b"):
        world.add(ref)
        world.start(ref, "graph")
    for n in range(4):
        world.add(f"memory_episode:{n}")
        world.start(f"memory_episode:{n}", "memory")
    readable(world)


@needs_pg
def test_a_pass_pays_one_debt_before_the_daily_look_and_then_the_other_rules_have_two_hours(db):
    async def go(c, world, clock, presence):
        two_debts_and_a_memory(db, world)
        assert await a_pass(c, clock) == 1
        first = in_order(db)
        for _ in range(3):
            await a_pass(c, clock)
        between = in_order(db)
        clock.on(hours=2)
        await a_pass(c, clock)
        return first, between, asked(db, "referent:a"), asked(db, "referent:b"), c.health()["graph_debt"]

    first, between, a, b, health = play(go)
    assert first == [("referent:a", "request")]                                 # memory was due too, and waited one look
    assert len(between) == 4 and all(mode != "request" for _, mode in between[1:]), "a second debt look came inside two hours"
    assert [s for s, _ in a] == ["done"]
    assert len(b) <= 1 and health["debt_looks_24h"] >= 1 and health["all_looks_24h"] >= 4


@needs_pg
def test_two_workers_in_one_pass_get_one_debt_look_and_one_other(db):
    async def go(c, world, clock, presence):
        two_debts_and_a_memory(db, world)
        assert await a_pass(c, clock) == 2
        return sorted(mode for _, mode in in_order(db))

    assert play(go, EXPLORER_WORKERS="2") == ["due", "request"]


@needs_pg
def test_a_graph_read_that_fails_in_the_middle_of_a_pass_stops_the_debt_in_that_pass(db):
    async def go(c, world, clock, presence):
        two_debts_and_a_memory(db, world)
        before = c._preferred

        async def flips(now):
            world.graph_read.update(error="AuthenticationError: Authentication failed", since=NOW.isoformat())
            return await before(now)
        c._preferred = flips
        await a_pass(c, clock)
        return in_order(db), c.health()["graph_debt_error"]

    looks, why = play(go)
    assert [mode for _, mode in looks] == ["due"] and "can not be read" in why


@needs_pg
def test_a_start_the_agenda_rules_out_is_not_looked_at_until_the_answer_is_gone(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:a")
        world.add("referent:a")
        world.start("referent:a", "graph")
        readable(world)
        put(world, said(about=("referent:a",), avoid_refs=["referent:a"]))
        for _ in range(3):
            assert await a_pass(c, clock) == 0
        held = c.health()["graph_debt"]
        put(world, said(about=("referent:a",), domains=["memory"]))              # only memory: a graph look is ruled out too
        await c.read_agenda()
        assert await c._graph_debt(clock()) is None
        put(world, said(action="stop", about=("referent:a",), reason="enough"))
        await c.read_agenda()
        assert await c._graph_debt(clock()) is None and asked(db, "referent:a") == []
        put(world)
        assert await a_pass(c, clock) == 1
        return held, asked(db, "referent:a")

    held, seen = play(go)
    assert (held["owing"], held["ruled_out"], held["free_now"]) == (1, 1, 0)
    assert [s for s, _ in seen] == ["done"]


@needs_pg
def test_a_start_ruled_out_for_21_days_gets_one_receipt_and_the_pass_goes_on(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:a", days_ago=22)
        owe(db, "referent:b", days_ago=5)
        world.add("referent:b")
        readable(world)
        put(world, said(about=("referent:a",), avoid_refs=["referent:a"], at=NOW - timedelta(days=22)))
        await a_pass(c, clock)
        await a_pass(c, clock)              # the list is an hour old at most: the receipt is not written again from it
        clock.on(hours=2)
        await a_pass(c, clock)
        return asked(db, "referent:a"), asked(db, "referent:b"), c.health()["graph_debt"]

    a, b, health = play(go)
    assert len(a) == 1 and a[0][0] == "refused" and a[0][1].startswith("untested_on_purpose: the answer of 2026-11-24 12:00Z on the agenda rules it out")
    assert [s for s, _ in b] == ["done"]                                        # in the same pass as the receipt
    assert health["owing"] == 0 and health["written_off"] == 1


@needs_pg
def test_a_start_older_than_21_days_still_owes(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:a", days_ago=60)
        readable(world)
        return await c._graph_debt(NOW)

    assert play(go) is not None


@needs_pg
def test_a_start_another_rule_looked_at_since_the_list_was_read_is_left_alone(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:a", days_ago=6)
        owe(db, "referent:b", days_ago=5)
        readable(world)
        await c._debt_rows(NOW)
        looked(db, "referent:a", NOW)
        return await c._graph_debt(NOW + timedelta(minutes=5))

    work = play(go)
    assert work.start_ref == "referent:b"


@needs_pg
def test_only_a_look_that_opened_its_start_pays(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:a")
        owe(db, "referent:b")
        looked(db, "referent:a", NOW - timedelta(days=2), state="stopped", opened=False)
        looked(db, "referent:b", NOW - timedelta(days=2), state="stopped")
        owe(db, "referent:c")
        looked(db, "referent:c", NOW - timedelta(days=2), state="failed")      # it opened, and broke later
        return [d.ref for d in await c._debt_rows(NOW)]

    assert play(go) == ["referent:a"]


@needs_pg
def test_a_login_failure_after_a_write_off_is_a_new_debt_with_no_tries(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:c")
        readable(world)
        for try_no in range(1, rules.DEBT_TRIES + 1):
            at = NOW + timedelta(days=try_no)
            await c._graph_debt(at)
            fail_last_ask(db, "referent:c", BROKEN, at)
        await c._graph_debt(NOW + timedelta(days=5))
        written_off = await c._debt_rows(NOW + timedelta(days=6))
        db.execute("UPDATE exploration_work SET requested_at = %s WHERE work_id = 'w-referent:c-old'", (NOW + timedelta(days=7),))
        return written_off, await c._debt_rows(NOW + timedelta(days=8))

    written_off, again = play(go)
    assert written_off == [] and [(d.ref, d.tries, d.last_reason) for d in again] == [("referent:c", 0, None)]


@needs_pg
def test_a_start_opened_since_the_list_was_read_is_not_written_off(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:c")
        readable(world)
        for try_no in range(1, rules.DEBT_TRIES + 1):
            at = NOW + timedelta(days=try_no)
            await c._graph_debt(at)
            fail_last_ask(db, "referent:c", BROKEN, at)
        at = NOW + timedelta(days=4)
        await c._debt_rows(at)
        looked(db, "referent:c", at)
        await c._graph_debt(at + timedelta(minutes=5))
        return asked(db, "referent:c")

    assert not any(why.startswith(rules.UNTESTED) for _, why in play(go))


@needs_pg
def test_a_start_that_is_ruled_out_only_because_a_read_failed_is_not_written_off(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:a", days_ago=22)
        readable(world)
        put(world, said(about=("referent:a",), avoid_refs=["referent:a"], at=NOW - timedelta(days=22)))
        await c.read_agenda()
        real = world.named_at

        async def down(refs, since):
            raise TimeoutError("slow")
        world.named_at = down
        await c._graph_debt(NOW)
        during = asked(db, "referent:a")
        world.named_at = real
        clock.on(minutes=6)
        await c._graph_debt(clock())
        return during, asked(db, "referent:a")

    during, after = play(go)
    assert during == [] and [s for s, _ in after] == ["refused"]


@needs_pg
def test_what_a_debt_look_asked_for_counts_in_the_share(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:a")
        readable(world)
        work = await c._graph_debt(NOW)
        db.execute("INSERT INTO exploration_work (work_id, kind, chain_id, parent_id, domain, start_ref, mode, depth, why, asked_by, limits_json, state, "
                   "waited_seconds, db_seconds, pick_seconds, wall_seconds, steps_json, opened_refs, requested_at) VALUES "
                   "('child', 'explorer', %s, %s, 'memory', 'memory_episode:1', 'request', 2, 't', 'finding:f', '{}', 'admitted', 0, 0, 0, 0, '[]', '{}', %s)",
                   (work.chain_id, work.work_id, NOW))
        return await c.store.graph_debt_share(NOW - timedelta(days=1), rules.OUTAGE_REASONS, rules.GRAPH_DEBT_REF, rules.UNTESTED)

    got = play(go)
    assert (got["debt_looks_24h"], got["last_look"]) == (2, NOW)


@needs_pg
def test_receipts_come_one_in_two_hours_also_after_a_restart(db):
    async def go(c, world, clock, presence):
        refs = ["referent:a", "referent:b", "referent:c"]
        for n, ref in enumerate(refs):
            owe(db, ref, days_ago=30 - n)
        readable(world)
        put(world, said(about=refs, avoid_refs=refs, at=NOW - timedelta(days=22)))
        await c.read_agenda()

        def written():
            return db.execute("SELECT count(*) FROM exploration_work WHERE state = 'refused'").fetchone()[0]
        seen = []
        for minutes in (0, 1, 118):
            clock.on(minutes=minutes)
            await c._graph_debt(clock())
            seen.append(written())
        c._debt_at = c._debt_off_at = None          # what a restart forgets: the ledger says when the newest was written
        await c._graph_debt(clock())
        seen.append(written())
        clock.on(minutes=1)
        await c._graph_debt(clock())
        return [*seen, written()]

    assert play(go) == [1, 1, 1, 1, 2]


@needs_pg
def test_a_graph_look_that_failed_in_words_the_debt_does_not_know_is_counted(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:a", days_ago=0.5)
        looked(db, "referent:b", NOW - timedelta(hours=3), state="failed", opened=False)
        looked(db, "memory_episode:1", NOW - timedelta(hours=3), state="failed", opened=False, domain="memory")
        readable(world)
        await c._graph_debt(NOW)
        return c.health()["graph_debt"]

    got = play(go)
    assert (got["owing"], got["other_graph_failures_24h"]) == (1, 1)


@needs_pg
def test_mind_now_drops_a_start_once_a_graph_look_opened_it(db):
    from orion.dig.mind import UNLOOKED_SQL

    async def go(c, world, clock, presence):
        db.execute("CREATE SCHEMA orion_scope")
        db.execute("CREATE VIEW orion_scope.exploration_work AS SELECT * FROM exploration_work")
        refs = [f"referent:{x}" for x in "abcd"]
        for n, ref in enumerate(refs):
            owe(db, ref)
            db.execute("UPDATE exploration_work SET state = 'refused', reason = %s WHERE start_ref = %s", (rules.UNTESTED + ": why", ref))
        at = NOW - timedelta(days=1)
        looked(db, "referent:a", at)                                        # opened: off the list
        looked(db, "referent:b", at, state="failed")                        # opened, and broke later: off too
        looked(db, "referent:c", at, state="failed", opened=False)          # these two are unlooked still
        looked(db, "referent:d", at, domain="memory")
        return sorted(r[0] for r in db.execute(UNLOOKED_SQL).fetchall()), db.execute(UNLOOKED_SQL).fetchall()[0][2]

    assert play(go) == (["referent:c", "referent:d"], 2)


@needs_pg
def test_an_answer_that_goes_away_while_the_starts_are_read_ends_no_debt(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:a", days_ago=30)
        readable(world)
        put(world, said(about=("referent:a",), avoid_refs=["referent:a"], at=NOW - timedelta(days=22)))
        await c.read_agenda()
        before = c._free_starts

        async def slow(starts=None):
            got = await before(starts)
            put(world)
            await c.read_agenda()
            return got
        c._free_starts = slow
        return await c._graph_debt(NOW), c.graph_debt_error, asked(db, "referent:a")

    assert play(go) == (None, None, [])
