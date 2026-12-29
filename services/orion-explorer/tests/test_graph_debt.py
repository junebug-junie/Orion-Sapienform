"""A start whose graph look died with the graph login gets it back, or is written off in its own row (issue #6025).

The ledger rows are put in by hand: what matters is what a look that failed for the outage's reason leaves behind, and what the repair does
about it. The graph read itself is the fake World's, and ``graph_read`` says how the newest one ended — which is what decides whether a debt
look may start at all.
"""

from __future__ import annotations

from datetime import timedelta

from conftest import NOW, needs_pg, play

from orion.exploration import rules

OUTAGE = "unavailable: RuntimeError: unavailable:AuthenticationError"
BROKEN = "unavailable: KeyError: 'the record is not in the graph'"    # a failure that says something about the start, not about the login


def readable(world) -> None:
    """The newest graph read worked. Until it has, no debt look starts and nothing is written off."""
    world.graph_read.update(error=None, since=None)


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
def test_a_start_that_has_had_a_graph_look_since_owes_nothing(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:b")
        readable(world)
        at = NOW - timedelta(hours=2)
        db.execute("INSERT INTO work_chain (chain_id, root_ref, root_kind, limits_json, state, opened_at) "
                   "VALUES ('c-done', 'referent:b', 'thing', '{}', 'closed', %s)", (at,))
        db.execute("INSERT INTO exploration_work (work_id, kind, chain_id, domain, start_ref, mode, depth, why, limits_json, state, "
                   "waited_seconds, db_seconds, pick_seconds, wall_seconds, steps_json, opened_refs, requested_at, finished_at) "
                   "VALUES ('w-done', 'explorer', 'c-done', 'graph', 'referent:b', 'due', 1, 't', '{}', 'done', 0, 0, 0, 0, '[]', '{}', %s, %s)",
                   (at, at))
        return await c._graph_debt(NOW)

    assert play(go) is None and asked(db, "referent:b") == []


@needs_pg
def test_a_memory_look_from_the_same_start_does_not_pay_a_graph_debt(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:m")
        readable(world)
        at = NOW - timedelta(hours=2)
        db.execute("INSERT INTO work_chain (chain_id, root_ref, root_kind, limits_json, state, opened_at) "
                   "VALUES ('c-mem', 'referent:m', 'thing', '{}', 'closed', %s)", (at,))
        db.execute("INSERT INTO exploration_work (work_id, kind, chain_id, domain, start_ref, mode, depth, why, limits_json, state, "
                   "waited_seconds, db_seconds, pick_seconds, wall_seconds, steps_json, opened_refs, requested_at, finished_at) "
                   "VALUES ('w-mem', 'explorer', 'c-mem', 'memory', 'referent:m', 'due', 1, 't', '{}', 'done', 0, 0, 0, 0, '[]', '{}', %s, %s)",
                   (at, at))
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


@needs_pg
def test_the_switch_leaves_only_the_ordinary_rules(db):
    async def go(c, world, clock, presence):
        owe(db, "referent:f")
        readable(world)
        return await c._graph_debt(NOW), asked(db, "referent:f")

    assert play(go, EXPLORER_GRAPH_DEBT_ENABLED="false") == (None, [])
