"""Finding bets, Hub side (swing A, PR #4603): place the run's bet once, show settled bets at the next kickoff."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import scripts.curiosity_finding_bets as fbets
from orion.curiosity.kickoff_prompt import _finding_bet_section, _prior_finding_bets_section

MIGRATION = Path(__file__).resolve().parents[3] / "services/orion-sql-db/manual_migration_curiosity_finding_bet_v1.sql"
NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
RUN = "ab12cd34"
GOOD = {"bet_observable": "SELECT count(*) FROM chat_history_log", "bet_expected": "between 3 9",
        "bet_deadline": "3d", "bet_stated_p": 0.8, "bet_why": "her weekday rhythm"}


class _Reader:
    def __init__(self, rows):
        self.rows = rows

    def query(self, cypher):
        assert "TurnOutcome" in cypher
        return self.rows


class _Conn:
    def __init__(self, s):
        self.s = s

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, sql, *args):
        assert sql == fbets.INSERT_BET_SQL
        if args[0] in self.s.rows:
            return "INSERT 0 0"
        self.s.rows[args[0]] = args
        return "INSERT 0 1"

    async def fetch(self, sql, *args):
        self.s.fetched.append(sql)
        if sql == fbets.KIN_BETS_SQL:
            return self.s.kin
        assert sql == fbets.RECENT_BETS_SQL
        return self.s.recent


class _Pool:
    def __init__(self, kin=(), recent=()):
        self.rows, self.fetched, self.kin, self.recent = {}, [], list(kin), list(recent)

    def acquire(self):
        return _Conn(self)


def test_migration_is_additive_and_names_its_consumer():
    from orion.sql_migration_drift import auto_apply_refusals, parse_required_by

    text = MIGRATION.read_text()
    assert parse_required_by(text) is not None and "orion-hub" in str(parse_required_by(text))
    assert not auto_apply_refusals(text)


def test_a_stated_bet_is_placed_once():
    pool = _Pool()
    d = asyncio.run(fbets.place_finding_bet(pool, _Reader([GOOD]), RUN, "investigate", NOW))
    assert d.placed
    row = pool.rows[RUN]
    assert row[:4] == (RUN, "investigate", NOW, "placed")
    assert row[6:9] == ("between", 3.0, 9.0) and row[9] == NOW + timedelta(days=3) and row[10] == 0.8
    again = asyncio.run(fbets.place_finding_bet(pool, _Reader([{"no_bet": "changed my mind"}]), RUN, "investigate"))
    assert again.status == "no_bet" and pool.rows[RUN][3] == "placed"   # insert-only: the first row wins


def test_no_bet_and_unparsed_are_recorded_with_their_reason():
    pool = _Pool()
    asyncio.run(fbets.place_finding_bet(pool, _Reader([{"no_bet": "nothing to measure"}]), "aa1100", "investigate", NOW))
    asyncio.run(fbets.place_finding_bet(pool, _Reader([{**GOOD, "bet_observable": "DROP TABLE x"}]), "bb2200",
                                        "self_inquiry", NOW))
    asyncio.run(fbets.place_finding_bet(pool, _Reader([]), "cc3300", "investigate", NOW))
    assert pool.rows["aa1100"][3:5] == ("no_bet", "stated: nothing to measure")
    assert pool.rows["bb2200"][3] == "no_bet" and pool.rows["bb2200"][4].startswith("unparsed:")
    assert pool.rows["cc3300"][3:5] == ("no_bet", "absent")
    assert all(r[5] is None and r[10] is None for k, r in pool.rows.items())


def test_a_failure_never_raises():
    class _Boom:
        def acquire(self):
            raise RuntimeError("pool closed")

    assert asyncio.run(fbets.place_finding_bet(_Boom(), _Reader([GOOD]), RUN, "investigate", NOW)) is None
    assert asyncio.run(fbets.place_finding_bet(None, _Reader([GOOD]), RUN, "investigate", NOW)) is None
    assert asyncio.run(fbets.read_prior_bets(_Boom(), RUN)) == []


def _settled(run_id, status, observed=2.0, void_reason=None, p=0.95):
    return {"run_id": run_id, "why": "the cabinet cools at night", "expected_op": ">", "expected_a": 5.0,
            "observable": "SELECT count(*) FROM chat_history_log", "placed_at": NOW, "thread": f"ref:{run_id}",
            "expected_b": None, "stated_p": p, "status": status, "void_reason": void_reason, "observed": observed,
            "settled_at": NOW}


def test_kin_bets_come_first_and_recent_bets_are_the_fallback():
    pool = _Pool(kin=[_settled("aa1100", "not_happened")], recent=[_settled("bb2200", "happened", 9.0)])
    kin = asyncio.run(fbets.read_prior_bets(pool, "aa1100"))
    assert [b.run_id for b in kin] == ["aa1100"] and kin[0].kin and pool.fetched == [fbets.KIN_BETS_SQL]
    pool = _Pool(kin=[], recent=[_settled("bb2200", "happened", 9.0)])
    recent = asyncio.run(fbets.read_prior_bets(pool, "aa1100"))
    assert [b.run_id for b in recent] == ["bb2200"] and not recent[0].kin
    assert asyncio.run(fbets.read_prior_bets(_Pool(recent=[_settled("cc", "void", None, "no_row")]), None))[0].status == "void"


def test_kin_query_matches_the_same_nearest_ref():
    assert "r.nearest_ref = (" in fbets.KIN_BETS_SQL and "WHERE run_id = $1" in fbets.KIN_BETS_SQL
    assert "'curiosity.finding:' || b.run_id" in fbets.KIN_BETS_SQL


def test_kickoff_shows_settled_bets_and_asks_for_a_new_one():
    lines = [fbets._prior(_settled("aa11bb22cc33dd", "not_happened"), True),
             fbets._prior(_settled("ee", "void", None, "self_graded:grammar_acts"), True),
             fbets._prior(_settled("ff", "happened", 9.0), True)]
    text = "\n".join(_prior_finding_bets_section(lines))
    assert "YOUR EARLIER FINDING BETS ON THIS THREAD" in text
    assert ("bet that [SELECT count(*) FROM chat_history_log] is > 5 (the cabinet cools at night) -> missed, "
            "observed 2") in text
    assert "95%" not in text and "0.95" not in text   # Orion review pt 10: no earlier chance to anchor on
    assert "-> void (self_graded:grammar_acts)" in text and "-> held, observed 9" in text
    assert _prior_finding_bets_section([]) == []
    ask = "\n".join(_finding_bet_section(run_id=RUN))
    for prop in ("t.bet_observable", "t.bet_expected", "t.bet_deadline", "t.bet_stated_p", "t.bet_why", "t.no_bet"):
        assert prop in ask
    assert f'MERGE (t:TurnOutcome {{run_id: "{RUN}"}})' in ask and "VOID" in ask


def test_no_pool_is_logged_and_counted_not_silent(caplog):
    """Orion review pt 8: a bet that cannot be placed for want of a pool leaves a warning and a health count."""
    import logging

    from scripts.curiosity_investigation import SELF_INQUIRY_TAG, CuriosityInvestigation
    inv = object.__new__(CuriosityInvestigation)
    inv._pool_provider = lambda: None
    with caplog.at_level(logging.WARNING, logger="orion-hub.curiosity_investigation"):
        inv._schedule_finding_bet("aa1100", SELF_INQUIRY_TAG)
    assert "finding_bet_skipped_no_pool run_id=aa1100" in caplog.text
    assert inv.finding_bet_health() == {"scheduled": 0, "skipped_no_pool": 1}


def test_a_re_bet_of_the_same_query_on_the_same_thread_and_day_shows_once():
    rows = [{**_settled("aa1100", "not_happened"), "thread": "ref:x"},
            {**_settled("bb2200", "not_happened"), "thread": "ref:x"},
            {**_settled("cc3300", "happened", 9.0), "thread": "ref:y"}]
    pool = _Pool(kin=rows, recent=[])
    assert [b.run_id for b in asyncio.run(fbets.read_prior_bets(pool, "aa1100"))] == ["aa1100", "cc3300"]


class _CatalogPool:
    def __init__(self, names=None, fail=False):
        self.names, self.fail, self.calls = names or [], fail, 0

    def acquire(self):
        pool = self

        class _Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def fetch(self, sql, *args):
                pool.calls += 1
                assert sql == fbets.READABLE_TABLES_SQL
                if pool.fail:
                    raise RuntimeError('role "orion_readonly" does not exist')
                return [{"name": n} for n in pool.names]
        return _Ctx()


def test_readable_tables_drop_the_deny_set_and_are_cached_an_hour():
    """Orion review pt 5: the kickoff lists what the grader can read, minus the self-grading tables."""
    fbets._readable_cache.update(at=None, tables=())
    clock = [100.0]
    pool = _CatalogPool(["chat_history_log", "grammar_acts", "want_ledger", "prediction_turn_self_bet"])
    got = asyncio.run(fbets.read_readable_tables(pool, monotonic=lambda: clock[0]))
    assert got == ("chat_history_log", "want_ledger")
    clock[0] += 3000
    assert asyncio.run(fbets.read_readable_tables(pool, monotonic=lambda: clock[0])) == got and pool.calls == 1
    clock[0] += 1000
    asyncio.run(fbets.read_readable_tables(pool, monotonic=lambda: clock[0]))
    assert pool.calls == 2
    fbets._readable_cache.update(at=None, tables=())
    bad = _CatalogPool(fail=True)
    assert asyncio.run(fbets.read_readable_tables(bad)) == () and fbets._readable_cache["at"] is None
    assert asyncio.run(fbets.read_readable_tables(None)) == ()


def test_the_bet_ask_lists_the_readable_tables():
    ask = "\n".join(_finding_bet_section(run_id=RUN, readable_tables=("chat_history_log", "want_ledger")))
    assert "TABLES YOUR BET MAY READ" in ask and "chat_history_log, want_ledger." in ask
    assert "TABLES YOUR BET MAY READ" not in "\n".join(_finding_bet_section(run_id=RUN))
    assert "SELECT c.relname" in fbets.READABLE_TABLES_SQL and "has_table_privilege('orion_readonly'" in \
        fbets.READABLE_TABLES_SQL


# --- a lost bet comes back to the belief it tested ----------------------------------------------------------
MIGRATION_V2 = MIGRATION.with_name("manual_migration_curiosity_finding_bet_v2_prior_links.sql")


def test_the_v2_migration_is_additive_and_names_its_consumers():
    from orion.sql_migration_drift import auto_apply_refusals, parse_required_by

    text = MIGRATION_V2.read_text()
    assert "orion-hub" in str(parse_required_by(text)) and "orion-prediction" in str(parse_required_by(text))
    assert not auto_apply_refusals(text)


def test_a_lost_bet_that_cannot_be_read_or_marked_never_costs_the_run(caplog):
    from types import SimpleNamespace

    class _Down:
        def acquire(self):
            raise RuntimeError("no privilege")

    view = SimpleNamespace(live_priors=[SimpleNamespace(prior_id="b1", lost_bet_run_id="aa11"),
                                        SimpleNamespace(prior_id="b2", lost_bet_run_id="")])
    empty = asyncio.run(fbets.load_belief_bets(_Down(), NOW))
    assert not empty.lost and not empty.tally and "curiosity_belief_bets_unreadable" in caplog.text
    assert asyncio.run(fbets.mark_returned(_Down(), RUN, view, NOW)) == ["aa11"]
    assert "curiosity_lost_bets_mark_failed" in caplog.text


def test_both_curiosity_lines_mark_what_their_list_showed_before_the_prompt():
    src = (Path(fbets.__file__).parent / "curiosity_investigation.py").read_text()
    for build in ("prompt = build_kickoff_prompt(", "prompt = build_self_inquiry_prompt("):
        before = src.split(build)[0]
        assert "await mark_returned(self._pool_provider(), run_id, view)" in before[before.rindex("await self._read_worldview("):]
