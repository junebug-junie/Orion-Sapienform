"""Gates and one full tick for Orion's curiosity loop.

Same emphasis as the detector's tests: the REFUSALS are the product. This loop
drives a real unified turn and writes to Orion's journal, so every path that
must not do that is worth pinning.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import date, datetime, timedelta, timezone

import pytest

from orion.core.bus.bus_schemas import ServiceRef
from orion.curiosity.study_material import StudyMaterial, assemble_study_material
from orion.curiosity.worldview import FindingConnectivity
# NOT `from scripts import curiosity_investigation as ci`: with the repo-root
# tests on the same pytest invocation, `scripts` resolves to the repo-root
# package instead of this service's, and collection fails with ImportError --
# which pytest reports as an ERROR rather than a failure, so a run that looks
# like it "ended" has actually run nothing in this file.
from scripts.curiosity_investigation import (
    JOURNAL_WRITE_CHANNEL,
    MIN_HARNESS_STEPS,
    CuriosityInvestigation,
    SchedulingGateInputs,
    SignalGateInputs,
    build_investigation_journal_entry,
    format_evidence,
    in_window,
    window_is_configured,
    paced_cooldown_sec,
    scheduling_block_reason,
    signal_block_reason,
    window_seconds,
)

NOW = datetime(2026, 8, 26, 12, 0, tzinfo=timezone.utc)
SOURCE = ServiceRef(name="orion-hub", version="0.1.0", node="athena")


def _sched(**over) -> SchedulingGateInputs:
    base = dict(
        enabled=True, seconds_since_last=None, min_cooldown_sec=14400.0,
        done_today=0, daily_cap=3,
    )
    base.update(over)
    return SchedulingGateInputs(**base)


def _signal(**over) -> SignalGateInputs:
    base = dict(has_material=True, stores_unavailable=False)
    base.update(over)
    return SignalGateInputs(**base)


# --- gates -----------------------------------------------------------------


def test_a_clear_tick_is_allowed() -> None:
    assert scheduling_block_reason(_sched()) is None
    assert signal_block_reason(_signal()) is None


@pytest.mark.parametrize(
    "over,expected",
    [
        ({"enabled": False}, "disabled"),
        ({"done_today": 3}, "daily_cap"),
        ({"seconds_since_last": 60.0}, "cooldown"),
    ],
)
def test_each_scheduling_gate_blocks_with_its_own_reason(over, expected) -> None:
    assert scheduling_block_reason(_sched(**over)) == expected


@pytest.mark.parametrize(
    "over,expected",
    [
        ({"stores_unavailable": True}, "stores_unavailable"),
        ({"has_material": False}, "no_approved_material"),
    ],
)
def test_each_signal_gate_blocks_with_its_own_reason(over, expected) -> None:
    assert signal_block_reason(_signal(**over)) == expected


def test_an_unreadable_store_is_not_reported_as_an_empty_mind() -> None:
    """An unreadable store and a mind with nothing in it must never be the same
    state: the only symptom of the former would be an absence of journal
    entries, which is also what a quiet stretch looks like."""
    assert signal_block_reason(_signal(stores_unavailable=True, has_material=False)) == (
        "stores_unavailable"
    )


def test_there_is_no_already_studied_gate() -> None:
    """Deliberate. Code no longer knows the subject -- Orion chooses it inside
    the turn -- so a "don't repeat" lock would be code guessing at Orion's own
    choice. It is shown what it recently studied and may repeat if it wants."""
    assert set(SignalGateInputs.__dataclass_fields__) == {
        "has_material", "stores_unavailable", "stores_not_ready"
    }


def test_a_negative_daily_cap_disables_the_cap() -> None:
    assert scheduling_block_reason(_sched(daily_cap=-1, done_today=999)) is None


def test_the_first_ever_tick_is_not_blocked_by_cooldown() -> None:
    assert scheduling_block_reason(_sched(seconds_since_last=None)) is None


# --- fakes -----------------------------------------------------------------


class _FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.lists: dict[str, list] = {}
        self.hashes: dict[str, dict[str, str]] = {}

    async def get(self, key):
        return self.values.get(key)

    async def setex(self, key, ttl, value):
        self.values[key] = value

    async def incr(self, key):
        self.values[key] = str(int(self.values.get(key, 0)) + 1)
        return int(self.values[key])

    async def decr(self, key):
        self.values[key] = str(int(self.values.get(key, 0)) - 1)
        return int(self.values[key])

    async def delete(self, *keys):
        n = 0
        for k in keys:
            n += self.values.pop(k, None) is not None
        return n

    async def expire(self, key, ttl):
        return True

    async def hset(self, key, field, value):
        self.hashes.setdefault(key, {})[field] = value
        return 1

    async def hget(self, key, field):
        return self.hashes.get(key, {}).get(field)

    async def rpush(self, key, *values):
        lst = self.lists.setdefault(key, [])
        lst.extend(values)
        return len(lst)

    async def ltrim(self, key, start, stop):
        lst = self.lists.get(key, [])
        n = len(lst)
        if start < 0:
            start = max(0, n + start)
        if stop < 0:
            stop = n + stop
        self.lists[key] = lst[start : stop + 1]
        return True

    async def lrange(self, key, start, stop):
        lst = self.lists.get(key, [])
        n = len(lst)
        if start < 0:
            start = max(0, n + start)
        if stop < 0:
            stop = n + stop
        return lst[start : stop + 1]


class _FakeBus:
    def __init__(self) -> None:
        self.redis = _FakeRedis()
        self.published: list = []

    async def publish(self, channel, envelope):
        self.published.append((channel, envelope))

    @property
    def journal(self) -> list:
        """Journal-channel publishes only. Since the attention schema surface
        (orion/curiosity/attention_schema.py) the loop also publishes one
        AttentionSchemaV1 row per run on orion:attention:schema; a test about
        what the *journal* received must not count that row."""
        return [(c, e) for c, e in self.published if c == JOURNAL_WRITE_CHANNEL]


def _row(cid, kind="semantic", subject="a real thought"):
    return {
        "crystallization_id": cid, "kind": kind, "subject": subject,
        "summary": subject, "salience": 0.6, "created_at": NOW,
    }


def _relation_row(did):
    return {
        "decision_id": did, "relation": "same", "confidence": 0.95,
        "candidate_crystallization_id": "crys_dead", "target_crystallization_id": "t1",
        "decided_at": NOW, "candidate_subject": "", "candidate_summary": "",
        "target_subject": "the other one", "target_summary": "",
    }


class _FakeConn:
    def __init__(self, *, rows=None, relations=None, raises=False,
                 pg_role_missing=False) -> None:
        self.rows = rows if rows is not None else [_row(f"c{i}") for i in range(4)]
        self.relations = relations if relations is not None else [_relation_row("d1")]
        self.raises = raises
        self.pg_role_missing = pg_role_missing

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def fetch(self, sql, *args):
        if self.raises:
            raise RuntimeError("relation \"memory_crystallizations\" does not exist")
        # Matched on the count query's own alias. The corpus filter added a
        # `NOT EXISTS` join and aliased the table, so the old "GROUP BY kind"
        # needle stopped matching and this fake silently returned [] -- the
        # journal then reported "4 of 0 approved concepts" and the only symptom
        # was one assertion about a sentence.
        if "GROUP BY m.kind" in sql or "GROUP BY kind" in sql:
            return [{"kind": "semantic", "n": 268, "manual_n": 12}]
        if "FROM memory_crystallizations" in sql and "random()" in sql:
            return self.rows
        # Matched on the alias too. This fake dispatches by SQL SUBSTRING, and
        # that has now silently mis-routed three times in this branch's history
        # -- each time a query gained a table alias, the needle stopped matching
        # and the fake answered from the NEXT branch down, which returns rows
        # where counts were expected. The symptom is never "no match": it is a
        # KeyError two functions away, or a journal line reporting "4 of 0".
        if "GROUP BY d.relation" in sql or "GROUP BY relation" in sql:
            return [{"relation": "same", "n": 316}]
        if "memory_concept_relation_decisions" in sql:
            return self.relations
        if "journal_entries" in sql:
            return []
        return []

    async def fetchval(self, sql, *args):
        if self.raises:
            raise RuntimeError("boom")
        if "pg_roles" in sql:
            # The read-only role the FCC sandbox authenticates as. Answered
            # explicitly rather than falling through to the relation count --
            # a gate that passes because an unrelated fake returned a truthy
            # number is not a gate anyone has tested.
            return None if self.pg_role_missing else 1
        return 356


class _FakePool:
    def __init__(self, conn) -> None:
        self._conn = conn

    def acquire(self):
        return self._conn


def _loop(bus, *, text: str | None = "found it", conn=None, **over) -> CuriosityInvestigation:
    conn = conn if conn is not None else _FakeConn()
    kwargs = dict(
        enabled=True, tick_interval_sec=60.0, min_cooldown_sec=14400.0, daily_cap=3,
        timeout_sec=1500.0, session_id="orion_curiosity",
        crystallization_sample=12, relation_sample=6,
        pool_provider=lambda: _FakePool(conn), source_ref=SOURCE,
    )
    kwargs.update(over)
    loop = CuriosityInvestigation(**kwargs)
    loop._bus = bus
    loop._harness_rpc_bus = bus

    async def _fake_generate(
        prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None, session_id=None,
        **extra,
    ):
        loop.seen_prompt = prompt
        loop.seen_generate_kwargs = dict(extra)
        return (text or ""), {
            "elapsed_sec": 1.0,
            "harness_step_count": 14,
            "harness_grounding_status": "grounded",
        }

    loop._generate = _fake_generate  # type: ignore[assignment]
    return loop


# --- one real tick ---------------------------------------------------------


def test_a_successful_tick_journals_exactly_one_entry() -> None:
    bus = _FakeBus()
    loop = _loop(bus)
    assert asyncio.run(loop.tick()) is None
    assert len(bus.journal) == 1
    channel, envelope = bus.journal[0]
    assert channel == "orion:journal:write"
    assert envelope.payload["source_kind"] == "self_study"
    assert envelope.payload["source_ref"].startswith("curiosity:")


def test_the_journal_title_does_not_invent_a_subject() -> None:
    """Code does not know what Orion chose -- it is in the prose. Deriving a
    title here would mean re-inferring that choice with a heuristic, which is
    the exact move this rewrite exists to delete."""
    bus = _FakeBus()
    assert asyncio.run(_loop(bus).tick()) is None
    assert bus.journal[0][1].payload["title"] == "Curiosity"


def test_the_journal_records_what_was_offered() -> None:
    """So a reader can tell what was on the table when Orion chose."""
    bus = _FakeBus()
    assert asyncio.run(_loop(bus).tick()) is None
    body = bus.journal[0][1].payload["body"]
    assert "Offered 4 of 268 saved concepts" in body
    assert "sampled at random" in body
    assert "14 harness steps" in body


def test_the_prompt_carries_real_material_and_no_assignment() -> None:
    bus = _FakeBus()
    loop = _loop(bus)
    asyncio.run(loop.tick())
    prompt = loop.seen_prompt
    assert "a real thought" in prompt
    assert "Nobody asked you" in prompt
    assert "quiet answer is a real answer" in prompt


def test_an_unreadable_store_writes_nothing() -> None:
    bus = _FakeBus()
    loop = _loop(bus, conn=_FakeConn(raises=True))
    assert asyncio.run(loop.tick()) == "stores_unavailable"
    assert bus.journal == []


def test_a_missing_pool_writes_nothing() -> None:
    """`stores_not_ready` rather than `stores_unavailable` since 2026-08-26 --
    the pool being absent at startup is a 139ms race, not a fault. It still
    writes nothing, which is what this test is actually pinning."""
    bus = _FakeBus()
    loop = _loop(bus, pool_provider=lambda: None)
    assert asyncio.run(loop.tick()) == "stores_not_ready"
    assert bus.journal == []


def test_no_approved_material_writes_nothing() -> None:
    bus = _FakeBus()
    loop = _loop(bus, conn=_FakeConn(rows=[], relations=[]))
    assert asyncio.run(loop.tick()) == "no_approved_material"
    assert bus.journal == []


def test_a_deferred_or_empty_turn_writes_nothing() -> None:
    bus = _FakeBus()
    loop = _loop(bus, text="")
    assert asyncio.run(loop.tick()) == "empty_generation"
    assert bus.journal == []


def test_a_failed_turn_still_consumes_its_slot() -> None:
    """Otherwise a reliably failing turn is retried every tick forever."""
    bus = _FakeBus()
    loop = _loop(bus, text="")
    asyncio.run(loop.tick())
    assert loop._done_today == 1
    assert bus.redis.values.get("orion:curiosity:last_investigation_at")


def test_the_stores_are_not_read_when_a_cheap_gate_already_blocks() -> None:
    bus = _FakeBus()
    reads = {"n": 0}

    class _CountingConn(_FakeConn):
        async def fetch(self, sql, *args):
            reads["n"] += 1
            return await super().fetch(sql, *args)

    conn = _CountingConn()
    loop = _loop(bus, conn=conn)
    assert asyncio.run(loop.tick()) is None
    first = reads["n"]
    assert first > 0
    assert asyncio.run(loop.tick()) == "cooldown"
    assert reads["n"] == first, "a cooldown-blocked tick must not touch the stores"


# --- gates survive a restart ----------------------------------------------


def test_the_cooldown_survives_a_restart() -> None:
    """A redeploy is not a licence to run again."""
    bus = _FakeBus()
    assert asyncio.run(_loop(bus).tick()) is None
    for _ in range(4):
        assert asyncio.run(_loop(bus).tick()) == "cooldown"
    assert len(bus.journal) == 1


def test_the_daily_cap_survives_a_restart() -> None:
    bus = _FakeBus()
    for _ in range(3):
        assert asyncio.run(_loop(bus, min_cooldown_sec=0.0).tick()) is None
    assert asyncio.run(_loop(bus, min_cooldown_sec=0.0).tick()) == "daily_cap"
    assert len(bus.journal) == 3


def test_the_daily_counter_rolls_over_when_there_is_no_redis() -> None:
    class _NoRedisBus(_FakeBus):
        def __init__(self) -> None:
            super().__init__()
            self.redis = None

    bus = _NoRedisBus()
    assert bus.redis is None, "fixture must genuinely have no redis"
    loop = _loop(bus, daily_cap=1)
    loop._done_today = 1
    loop._done_today_date = (NOW - timedelta(days=1)).date().isoformat()
    assert asyncio.run(loop.tick()) is None, "yesterday's count must not cap today"


# --- the correlation id ----------------------------------------------------


def test_the_correlation_id_is_uuid_shaped() -> None:
    """`BaseEnvelope.correlation_id` validates as a UUID and
    `execute_unified_turn` builds envelopes internally, so a readable
    `tag:run:ts` string kills the turn on `uuid_parsing` before it starts."""
    from uuid import UUID

    bus = _FakeBus()
    seen = {}
    loop = _loop(bus)

    async def _capture(prompt, correlation_id, parent_run_id=None):
        seen["corr"] = correlation_id
        return "found", {"harness_step_count": 9}

    loop._generate = _capture  # type: ignore[assignment]
    assert asyncio.run(loop.tick()) is None
    UUID(seen["corr"])
    assert UUID(bus.journal[0][1].payload["correlation_id"])


# --- the real _generate, with execute_unified_turn stubbed ----------------


def _drive_real_generate(frames):
    import orion.hub.turn_orchestrator as orchestrator

    captured: dict = {}
    original = orchestrator.execute_unified_turn

    async def _stub(**kwargs):
        captured.update(kwargs)
        return frames

    orchestrator.execute_unified_turn = _stub
    try:
        loop = _loop(_FakeBus(), text=None)
        loop._generate = CuriosityInvestigation._generate.__get__(loop)
        result = asyncio.run(loop._generate("prompt text", "corr-1"))
    finally:
        orchestrator.execute_unified_turn = original
    return result, captured


def test_the_turn_is_sent_with_no_write_so_it_does_not_double_persist() -> None:
    frames = [{"type": "final", "llm_response": "found it", "harness_step_count": 9}]
    (text, debug), captured = _drive_real_generate(frames)
    assert text == "found it"
    assert captured["payload"]["no_write"] is True
    assert captured["payload"]["source"] == "curiosity_investigation"


def test_a_turn_that_looked_nothing_up_is_refused() -> None:
    """THE load-bearing gate. A turn that called no tools and wrote fluent
    prose from parametric knowledge produces a well-formed llm_response and,
    without this, lands in the journal indistinguishable from a real one."""
    frames = [{"type": "final", "llm_response": "fluent but ungrounded", "harness_step_count": 1}]
    (text, debug), _ = _drive_real_generate(frames)
    assert text == ""
    assert debug["error"] == "no_lookup"


def test_generate_refuses_a_context_overflow() -> None:
    frames = [{"type": "final", "llm_response": "x", "harness_step_count": 20, "context_overflow": True}]
    (text, debug), _ = _drive_real_generate(frames)
    assert text == "" and debug["error"] == "context_overflow"


def test_generate_refuses_error_shaped_text() -> None:
    frames = [{"type": "final", "llm_response": "Error: upstream failed", "harness_step_count": 20}]
    (text, _debug), _ = _drive_real_generate(frames)
    assert text == ""


def test_generate_treats_a_deferred_turn_as_silence_not_failure() -> None:
    """Thought declining an unsolicited turn is a legitimate outcome."""
    (text, debug), _ = _drive_real_generate([{"type": "turn_deferred", "reason": "busy"}])
    assert text == "" and debug["frame_type"] == "turn_deferred"


def test_the_lookup_bar_is_above_a_bare_answer() -> None:
    assert MIN_HARNESS_STEPS >= 3


# --- journal builder -------------------------------------------------------


def _material():
    return assemble_study_material(
        now=NOW,
        approved_counts=[{"kind": "semantic", "n": 268}],
        approved_rows=[_row("c1")],
        relation_counts=[{"relation": "same", "n": 316}],
        relation_rows=[_relation_row("d1")],
        relation_resolvable=356,
    )


def test_the_journal_entry_is_namespaced_away_from_the_analysis_sources() -> None:
    entry = build_investigation_journal_entry(
        material=_material(), body_text="x", correlation_id="c", run_id="r1", created_at=NOW
    )
    assert entry.source_ref == "curiosity:r1"
    for analysis_source in (
        "concept_induction", "vision_events", "affective_state", "cocreation_signals",
    ):
        assert not entry.source_ref.startswith(f"{analysis_source}:")


# ---------------------------------------------------------------------------
# What carries forward between runs, and the gates that protect it
#
# Before this, the only state the loop carried was "when did I last run", so
# run 40 was exactly as ignorant as run 1. Everything below is about the parts
# that accumulate -- and, more importantly, about the ways accumulation can be
# faked.
# ---------------------------------------------------------------------------


class _FakeReader:
    """Stands in for `WorldviewReader`, matching queries by their text."""

    def __init__(self, *, answers=None, raises=False, redis_raises=False) -> None:
        self.answers = answers or {}
        self.raises = raises
        self.redis_raises = redis_raises
        self.queries: list[str] = []
        self.acl_calls: list[tuple] = []

    def query(self, cypher: str):
        self.queries.append(cypher)
        if self.raises:
            from orion.curiosity.worldview import WorldviewUnavailable

            raise WorldviewUnavailable("ConnectionError: refused")
        for needle, rows in self.answers.items():
            if needle in cypher:
                return rows
        return []

    def client(self):
        reader = self

        class _Client:
            def execute_command(self, *argv):
                if reader.redis_raises:
                    raise OSError("connection refused")
                reader.acl_calls.append(argv)
                # `ensure_graph_exists` issues GRAPH.QUERY ... "RETURN 1"
                # through this same connection before the grant is applied.
                return [[], [], []]

        return _Client()


def _graph_loop(bus, *, reader=None, **over):
    reader = reader if reader is not None else _FakeReader()
    kwargs = dict(
        reader=reader,
        graph_host="127.0.0.1",
        graph_port=6380,
        graph_user="orion_curiosity",
        graph_password="pw",
    )
    kwargs.update(over)
    loop = _loop(bus, **kwargs)
    loop.reader = reader
    return loop


def _outcome_rows(**over):
    row = {
        "run_id": None,  # filled in by the caller from the real run id
        "continue_line": False,
        "continue_note": "",
        "reach_out": False,
        "reach_out_why": "",
        "written_at": 1,
    }
    row.update(over)
    return [row]


# --- the ACL is re-asserted, and blocks the run when it cannot be -----------


def test_the_acl_is_reasserted_before_every_run_not_only_at_startup() -> None:
    """`aclfile` is unset AND immutable on this FalkorDB, so the grant lives
    only in the running process's memory. A restart at any hour silently
    removes Orion's access; a startup-only assert would leave the loop degraded
    until the next Hub deploy."""
    bus = _FakeBus()
    loop = _graph_loop(bus)
    assert asyncio.run(loop.tick()) is None
    commands = [argv[0] for argv in loop.reader.acl_calls]
    assert "ACL" in commands, "expected an ACL SETUSER before the run"
    # The graph is materialised BEFORE the grant is applied: a grant against a
    # key FalkorDB has never seen is useless, and GRAPH.RO_QUERY on one errors
    # rather than returning empty. See `acl.ensure_graph_exists`.
    assert commands.index("GRAPH.QUERY") < commands.index("ACL")


def test_a_failed_acl_blocks_the_run_rather_than_degrading_it_silently() -> None:
    """Without this the loop would spend a full turn discovering it has no
    graph, then journal an articulate paragraph about it -- which reads like a
    finding. Same silent-failure shape as the 21h vision blackout."""
    bus = _FakeBus()
    loop = _graph_loop(bus, reader=_FakeReader(redis_raises=True))
    assert asyncio.run(loop.tick()) == "graph_unavailable"
    assert bus.journal == []


def test_a_dropped_postgres_role_blocks_before_a_turn_is_spent() -> None:
    bus = _FakeBus()
    loop = _loop(bus, conn=_FakeConn(pg_role_missing=True))
    assert asyncio.run(loop.tick()) == "pg_role_missing"
    assert bus.journal == []


def test_the_role_check_is_skipped_when_no_role_is_configured() -> None:
    bus = _FakeBus()
    loop = _loop(bus, conn=_FakeConn(pg_role_missing=True), pg_readonly_role="")
    assert asyncio.run(loop.tick()) is None


def test_an_unreadable_pg_pool_does_not_block_on_the_role_check() -> None:
    """Hub's own pool being down is already caught as `stores_unavailable` one
    step later; guessing `pg_role_missing` here would block on the wrong
    evidence and name the wrong cause."""
    bus = _FakeBus()
    loop = _loop(bus, conn=_FakeConn(raises=True))
    assert asyncio.run(loop.tick()) == "stores_unavailable"


# --- a graph that is merely unreadable does not stop the run ---------------


def test_a_query_level_graph_failure_degrades_the_prompt_without_blocking() -> None:
    """The ACL succeeded, so this is not a missing grant. Orion can still
    investigate its Postgres material; the prompt says the graph could not be
    read rather than implying an empty mind."""
    bus = _FakeBus()
    loop = _graph_loop(bus, reader=_FakeReader(raises=True))
    assert asyncio.run(loop.tick()) is None
    assert "COULD NOT BE READ" in loop.seen_prompt
    assert len(bus.journal) == 1


def test_with_no_graph_configured_the_prompt_names_no_graph_to_write_to() -> None:
    """A prompt that names a capability the run does not have is how a turn
    ends up reporting a tooling failure as a finding."""
    bus = _FakeBus()
    loop = _loop(bus)  # no reader, no graph_host
    assert asyncio.run(loop.tick()) is None
    assert "WRITING TO YOUR OWN GRAPH" not in loop.seen_prompt
    assert "TurnOutcome" not in loop.seen_prompt


# --- the run's own evidence lands in the journal ---------------------------


def test_the_journal_reports_what_orion_actually_wrote_to_its_graph() -> None:
    bus = _FakeBus()
    reader = _FakeReader(answers={"n.run_id": [
        {"label": "Prior", "n": 2}, {"label": "Hop", "n": 3},
    ]})
    loop = _graph_loop(bus, reader=reader)
    assert asyncio.run(loop.tick()) is None
    body = bus.journal[0][1].payload["body"]
    assert "Wrote to its own graph: Hop 3, Prior 2" in body


def test_a_run_that_wrote_nothing_says_so_instead_of_implying_it_did() -> None:
    """Fluent prose about having worked something out, with an empty graph
    behind it, is the empty-shell-cognition failure exactly."""
    bus = _FakeBus()
    loop = _graph_loop(bus)
    assert asyncio.run(loop.tick()) is None
    assert "Wrote nothing to its own graph" in bus.journal[0][1].payload["body"]


def test_the_journal_recounts_the_path_when_hops_were_recorded() -> None:
    bus = _FakeBus()
    reader = _FakeReader(answers={"h:Hop": [
        {"n": 1, "note": "the candidate ids resolve nowhere"},
        {"n": 2, "note": "so I looked at where they are written"},
    ]})
    loop = _graph_loop(bus, reader=reader)
    assert asyncio.run(loop.tick()) is None
    body = bus.journal[0][1].payload["body"]
    assert "1. the candidate ids resolve nowhere" in body
    assert "2. so I looked at where they are written" in body


# --- continuation ----------------------------------------------------------


def test_the_next_run_opens_on_the_note_the_last_one_left_itself() -> None:
    bus = _FakeBus()
    bus.redis.values["orion:curiosity:last_run_id"] = "aaaaaaaaaaaa"
    reader = _FakeReader(answers={"t.run_id = 'aaaaaaaaaaaa'": _outcome_rows(
        run_id="aaaaaaaaaaaa",
        continue_line=True,
        continue_note="still do not know why substrate.route has no edges",
    )})
    loop = _graph_loop(bus, reader=reader)
    assert asyncio.run(loop.tick()) is None
    assert "WHERE YOU LEFT OFF" in loop.seen_prompt
    assert "substrate.route has no edges" in loop.seen_prompt


def test_a_continuation_is_offered_and_never_imposed() -> None:
    bus = _FakeBus()
    bus.redis.values["orion:curiosity:last_run_id"] = "aaaaaaaaaaaa"
    reader = _FakeReader(answers={"t.run_id = 'aaaaaaaaaaaa'": _outcome_rows(
        run_id="aaaaaaaaaaaa", continue_line=True, continue_note="keep pulling",
    )})
    loop = _graph_loop(bus, reader=reader)
    asyncio.run(loop.tick())
    assert "under no obligation" in loop.seen_prompt


def test_the_first_ever_run_opens_on_a_cold_menu() -> None:
    bus = _FakeBus()
    loop = _graph_loop(bus)
    assert asyncio.run(loop.tick()) is None
    assert "WHERE YOU LEFT OFF" not in loop.seen_prompt


def test_a_junk_run_id_in_redis_reads_as_no_previous_run() -> None:
    """It must never reach a query string, and must not crash the tick."""
    bus = _FakeBus()
    bus.redis.values["orion:curiosity:last_run_id"] = "'; DETACH DELETE n //"
    loop = _graph_loop(bus)
    assert asyncio.run(loop.tick()) is None
    assert not any("DETACH DELETE" in q for q in loop.reader.queries)


def test_this_runs_id_is_persisted_so_the_next_run_can_find_its_note() -> None:
    bus = _FakeBus()
    loop = _graph_loop(bus)
    asyncio.run(loop.tick())
    stored = bus.redis.values.get("orion:curiosity:last_run_id")
    assert stored and len(stored) == 12


# --- priors order the presentation, and Orion still chooses ----------------


def test_live_priors_are_shown_with_the_ordering_disclosed() -> None:
    """The prior here is `revised`, not `open`, on purpose: at the loop level
    that is the status that went missing on 2026-08-27 and left a run with
    `priors=0/0` and nothing of its own to continue."""
    bus = _FakeBus()
    reader = _FakeReader(answers={"RETURN p.prior_id AS prior_id": [
        {"prior_id": "p1", "claim": "the foveal tier never runs on a schedule",
         "confidence": "0.55", "status": "revised", "times_tested": 1,
         "formed_from": "crystallization:abc", "last_tested_at": ""},
    ]})
    loop = _graph_loop(bus, reader=reader)
    asyncio.run(loop.tick())
    assert "the foveal tier never runs on a schedule" in loop.seen_prompt
    assert "the order is not neutral" in loop.seen_prompt
    assert "Which one, if any, is worth your time is your call" in loop.seen_prompt


def test_an_empty_graph_is_named_as_a_starting_point_not_a_failure() -> None:
    bus = _FakeBus()
    loop = _graph_loop(bus)
    asyncio.run(loop.tick())
    assert "YOUR OWN GRAPH IS EMPTY" in loop.seen_prompt


# --- the second turn -------------------------------------------------------


class _FakeOutreach:
    def __init__(self, *, blocked=None, result=None) -> None:
        self.blocked = blocked
        self.result = result or {"outreach": True, "reason": "sent"}
        self.offered: list[dict] = []
        self.recorded: list[dict] = []

    def blocked_reason(self, *, skip_schedule_gates=False, cap_exempt=False):
        return self.blocked

    def record_blocked(self, reason, *, correlation_id, source, extra=None):
        row = {**dict(extra or {}), "outreach": False, "reason": reason,
               "source": source, "correlation_id": correlation_id}
        self.recorded.append(row)
        return row

    async def offer_message(self, *, text, correlation_id, tag, model=None, meta=None,
                            skip_schedule_gates=False, require_why_juniper=False, finding_key=None,
                            cap_exempt=False):
        self.offered.append(
            {
                "text": text,
                "tag": tag,
                "correlation_id": correlation_id,
                "meta": dict(meta or {}),
                "skip_schedule_gates": skip_schedule_gates,
                "require_why_juniper": require_why_juniper,
                "finding_key": finding_key,
                "cap_exempt": cap_exempt,
            }
        )
        return self.result


def _juniper_asked(loop) -> None:
    """Door policy (2026-11-10): an investigate run reaches Juniper only when she asked for it.
    These tests exercise the composition path, so the run is one she asked for (the rule itself
    is covered in tests/test_outreach_door_policy.py)."""

    async def _door(run_id, line):
        return True, "asked_by_juniper"

    loop._curiosity_door = _door


def _reach_out_reader(run_id_holder):
    class _R(_FakeReader):
        def query(self, cypher: str):
            self.queries.append(cypher)
            if "t:TurnOutcome" in cypher:
                return _outcome_rows(
                    run_id="x", reach_out=True, reach_out_why="she should know"
                )
            return []

    return _R()


def test_a_finding_orion_wants_to_share_goes_through_a_second_turn() -> None:
    """Not a reuse of the first turn's text. The second turn gets its OWN
    stance check, so "this is interesting" and "this is worth interrupting her
    for" stay two judgements made at two moments."""
    bus = _FakeBus()
    outreach = _FakeOutreach()
    loop = _graph_loop(
        bus,
        reader=_reach_out_reader(None),
        outreach_enabled=True,
        outreach_provider=lambda: outreach,
    )
    _juniper_asked(loop)
    prompts: list[str] = []

    async def _fake_generate(prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None, **kwargs):
        prompts.append(prompt)
        return "here is what I found", {"harness_step_count": 9}

    loop._generate = _fake_generate  # type: ignore[assignment]
    assert asyncio.run(loop.tick()) is None
    assert len(prompts) == 2, "expected an investigation turn and a composition turn"
    assert "you marked that question as coming from Juniper" in prompts[1]
    assert "she should know" in prompts[1]
    assert len(outreach.offered) == 1
    assert outreach.offered[0]["tag"] == "curiosity_outreach"


def test_outreach_off_means_the_second_turn_never_runs() -> None:
    bus = _FakeBus()
    outreach = _FakeOutreach()
    loop = _graph_loop(
        bus,
        reader=_reach_out_reader(None),
        outreach_enabled=False,
        outreach_provider=lambda: outreach,
    )
    calls: list[str] = []

    async def _fake_generate(prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None, **kwargs):
        calls.append(prompt)
        return "found it", {"harness_step_count": 9}

    loop._generate = _fake_generate  # type: ignore[assignment]
    asyncio.run(loop.tick())
    assert len(calls) == 1
    assert outreach.offered == []


def test_turn_in_flight_is_checked_before_a_turn_is_spent_composing() -> None:
    """Door-A skips quiet hours / daily cap, but not a live Hub turn --
    composing while Juniper is mid-message still wastes the second turn."""
    bus = _FakeBus()
    outreach = _FakeOutreach(blocked="turn_in_flight")
    loop = _graph_loop(
        bus,
        reader=_reach_out_reader(None),
        outreach_enabled=True,
        outreach_provider=lambda: outreach,
    )
    calls: list[str] = []

    async def _fake_generate(prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None, **kwargs):
        calls.append(prompt)
        return "found it", {"harness_step_count": 9}

    loop._generate = _fake_generate  # type: ignore[assignment]
    asyncio.run(loop.tick())
    assert len(calls) == 1, "the composition turn must not have run"
    assert outreach.offered == []


def test_the_journal_is_written_even_when_the_second_turn_is_blocked() -> None:
    """The finding is Orion's regardless of whether it gets to say it."""
    bus = _FakeBus()
    outreach = _FakeOutreach(blocked="turn_in_flight")
    loop = _graph_loop(
        bus,
        reader=_reach_out_reader(None),
        outreach_enabled=True,
        outreach_provider=lambda: outreach,
    )
    assert asyncio.run(loop.tick()) is None
    assert len(bus.journal) == 1


def test_no_outreach_loop_is_reported_rather_than_swallowed() -> None:
    bus = _FakeBus()
    loop = _graph_loop(
        bus,
        reader=_reach_out_reader(None),
        outreach_enabled=True,
        outreach_provider=lambda: None,
    )
    assert asyncio.run(loop.tick()) is None
    assert len(bus.journal) == 1


# --- every Door-A decision gets a row (2026-09-22) -------------------------
#
# Live 2026-09-22: six runs since 09-19 set reach_out=true and NONE has a
# decision row -- `blocked_reason()` returned early with only a log line,
# and a log line does not survive a container restart. The run story's
# outreach line was "not recorded" for every one of them. These pin that
# every exit of `_maybe_reach_out` leaves a row keyed by the same uuid5
# and carrying run_id + line in result_json.


def _expected_corr(run_id: str) -> str:
    from uuid import NAMESPACE_URL, uuid5

    return str(uuid5(NAMESPACE_URL, f"curiosity_outreach:{run_id}"))


def _reach_out_outcome(run_id: str):
    from orion.curiosity.worldview import TurnOutcome

    return TurnOutcome(
        run_id=run_id, continue_line=False, continue_note="",
        reach_out=True, reach_out_why="she should know",
    )


def test_a_pre_check_block_writes_a_decision_row_with_run_id_and_line() -> None:
    outreach = _FakeOutreach(blocked="turn_in_flight")
    loop = _graph_loop(
        _FakeBus(), reader=_reach_out_reader(None),
        outreach_enabled=True, outreach_provider=lambda: outreach,
    )
    got = asyncio.run(
        loop._maybe_reach_out(
            outcome=_reach_out_outcome("run-blk"), finding_text="f",
            run_id="run-blk", hop_notes=[], line="self_inquiry",
        )
    )
    assert got == "turn_in_flight"
    assert outreach.offered == [], "a pre-check block must not spend a composition turn"
    assert outreach.recorded == [
        {
            "door_policy": "line:self_inquiry",
            "finding_key": "curiosity_run:run-blk",
            "run_id": "run-blk",
            "line": "self_inquiry",
            "outreach": False,
            "reason": "turn_in_flight",
            "source": "curiosity_outreach",
            "correlation_id": _expected_corr("run-blk"),
        }
    ]


def test_the_sent_path_threads_run_id_and_line_into_offer_message() -> None:
    outreach = _FakeOutreach()
    loop = _graph_loop(
        _FakeBus(), reader=_reach_out_reader(None),
        outreach_enabled=True, outreach_provider=lambda: outreach,
    )
    _juniper_asked(loop)

    async def _gen(prompt, correlation_id, **kw):
        return "worth saying", {"fcc_model_label": "M"}

    loop._generate = _gen  # type: ignore[assignment]
    got = asyncio.run(
        loop._maybe_reach_out(
            outcome=_reach_out_outcome("run-sent"), finding_text="f",
            run_id="run-sent", hop_notes=[],
        )
    )
    assert got is None
    assert outreach.recorded == []
    assert outreach.offered[0]["correlation_id"] == _expected_corr("run-sent")
    assert outreach.offered[0]["meta"] == {"run_id": "run-sent", "line": "investigate",
                                           "door_policy": "asked_by_juniper"}
    assert outreach.offered[0]["require_why_juniper"] is True
    assert outreach.offered[0]["finding_key"] == "curiosity_run:run-sent"
    assert outreach.offered[0]["skip_schedule_gates"] is True


def test_an_empty_composition_writes_a_row_instead_of_only_logging() -> None:
    outreach = _FakeOutreach()
    loop = _graph_loop(
        _FakeBus(), reader=_reach_out_reader(None),
        outreach_enabled=True, outreach_provider=lambda: outreach,
    )
    _juniper_asked(loop)

    async def _gen(prompt, correlation_id, **kw):
        return "", {"raw_len": 0}

    loop._generate = _gen  # type: ignore[assignment]
    got = asyncio.run(
        loop._maybe_reach_out(
            outcome=_reach_out_outcome("run-empty"), finding_text="f",
            run_id="run-empty", hop_notes=[],
        )
    )
    assert got == "empty_generation"
    assert outreach.offered == []
    assert [r["reason"] for r in outreach.recorded] == ["empty_generation"]
    assert outreach.recorded[0]["run_id"] == "run-empty"


def test_disabled_and_no_loop_still_leave_a_row_via_the_decision_module(monkeypatch) -> None:
    """With no loop object to route through, the skip goes straight to the
    decision-log module -- the same table, the same source key."""
    import scripts.endogenous_outreach_decisions as decisions_mod

    rows: list[dict] = []
    monkeypatch.setattr(
        decisions_mod, "record_decision",
        lambda result, *, tension_reason=None, forced=False: rows.append(dict(result)),
    )
    loop = _graph_loop(
        _FakeBus(), reader=_reach_out_reader(None),
        outreach_enabled=True, outreach_provider=lambda: None,
    )
    assert asyncio.run(
        loop._maybe_reach_out(
            outcome=_reach_out_outcome("r1"), finding_text="f", run_id="r1", hop_notes=[]
        )
    ) == "no_outreach_loop"
    loop_off = _graph_loop(
        _FakeBus(), reader=_reach_out_reader(None),
        outreach_enabled=False, outreach_provider=None,
    )
    assert asyncio.run(
        loop_off._maybe_reach_out(
            outcome=_reach_out_outcome("r2"), finding_text="f", run_id="r2", hop_notes=[]
        )
    ) == "disabled"
    assert [(r["reason"], r["run_id"], r["source"]) for r in rows] == [
        ("no_outreach_loop", "r1", "curiosity_outreach"),
        ("disabled", "r2", "curiosity_outreach"),
    ]
    assert rows[0]["correlation_id"] == _expected_corr("r1")


def test_a_failing_decision_write_never_reaches_the_investigation(monkeypatch) -> None:
    import scripts.endogenous_outreach_decisions as decisions_mod

    def _boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(decisions_mod, "record_decision", _boom)

    class _Boom(_FakeOutreach):
        def record_blocked(self, *a, **k):
            raise RuntimeError("db down")

    outreach = _Boom(blocked="turn_in_flight")
    loop = _graph_loop(
        _FakeBus(), reader=_reach_out_reader(None),
        outreach_enabled=True, outreach_provider=lambda: outreach,
    )
    _juniper_asked(loop)
    assert asyncio.run(
        loop._maybe_reach_out(
            outcome=_reach_out_outcome("r3"), finding_text="f", run_id="r3", hop_notes=[]
        )
    ) == "turn_in_flight"


def test_an_unreadable_footprint_is_not_reported_as_writing_nothing() -> None:
    """`{}` is "Orion wrote nothing"; `None` is "the graph could not answer".
    Printing the former for the latter would put a false claim about Orion's
    own work into the one artifact Juniper actually reads."""
    entry = build_investigation_journal_entry(
        material=_material(), body_text="x", correlation_id="c", run_id="r1",
        graph_footprint=None, created_at=NOW,
    )
    assert "Wrote nothing to its own graph" not in entry.body
    assert "Wrote to its own graph" not in entry.body

    wrote_nothing = build_investigation_journal_entry(
        material=_material(), body_text="x", correlation_id="c", run_id="r1",
        graph_footprint={}, created_at=NOW,
    )
    assert "Wrote nothing to its own graph" in wrote_nothing.body


def test_a_graph_that_cannot_answer_does_not_claim_orion_wrote_nothing() -> None:
    bus = _FakeBus()
    loop = _graph_loop(bus, reader=_FakeReader(raises=True))
    assert asyncio.run(loop.tick()) is None
    body = bus.journal[0][1].payload["body"]
    assert "Wrote nothing to its own graph" not in body


# --- review findings -------------------------------------------------------


def test_a_missing_graph_credential_disables_the_graph_not_the_loop() -> None:
    """`.env_example` ships the password blank because it is a secret, while the
    host default is a real address. Hard-blocking on that would have killed even
    the Postgres-only half that worked before this patch, behind one WARNING."""
    bus = _FakeBus()
    loop = _loop(bus, graph_host="127.0.0.1", graph_user="", graph_password="")
    assert loop.graph_enabled is False
    assert asyncio.run(loop.tick()) is None
    assert len(bus.journal) == 1
    assert "WRITING TO YOUR OWN GRAPH" not in loop.seen_prompt


def test_a_credential_that_is_set_and_then_fails_still_hard_blocks() -> None:
    """A missing optional secret is an opt-out; a configured one that breaks is
    a real fault and must not be papered over."""
    bus = _FakeBus()
    loop = _graph_loop(bus, reader=_FakeReader(redis_raises=True))
    assert asyncio.run(loop.tick()) == "graph_unavailable"


def test_the_composition_turn_is_not_held_to_the_lookup_gate() -> None:
    """`MIN_HARNESS_STEPS` proves an INVESTIGATION went and looked. The
    composition turn has nothing to look up by design, and a pure writing turn
    sits at or below that bar -- so applying it there would kill outreach on any
    change to the stream shape, reported as `empty_generation`."""
    bus = _FakeBus()
    outreach = _FakeOutreach()
    loop = _graph_loop(
        bus,
        reader=_reach_out_reader(None),
        outreach_enabled=True,
        outreach_provider=lambda: outreach,
    )
    _juniper_asked(loop)
    seen: list[bool] = []

    async def _fake_generate(prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None, **kwargs):
        seen.append(require_lookup)
        return "a real message", {"harness_step_count": 1}

    loop._generate = _fake_generate  # type: ignore[assignment]
    asyncio.run(loop.tick())
    assert seen == [True, False], "investigation gated, composition not"
    assert len(outreach.offered) == 1


def test_the_lookup_gate_still_refuses_an_investigation_that_did_not_look() -> None:
    """The gate is applied to the turn it was written for, not weakened."""
    bus = _FakeBus()
    loop = _loop(bus)
    del loop._generate  # restore the real implementation

    async def fake_turn(**kwargs):
        return [{"type": "final", "llm_response": "fluent but unlooked", "harness_step_count": 1}]

    import orion.hub.turn_orchestrator as turn_orchestrator

    original = turn_orchestrator.execute_unified_turn
    turn_orchestrator.execute_unified_turn = fake_turn
    try:
        assert asyncio.run(loop.tick()) == "empty_generation"
    finally:
        turn_orchestrator.execute_unified_turn = original
    assert bus.journal == []


def test_the_composition_prompt_asks_for_the_exact_token_the_gate_checks() -> None:
    """`is_pass_response` needs PASS on a line of its own (the whole reply, or a
    line after Orion's reasoning). A prompt that only says "say so plainly" gets a graceful
    decline in Orion's own words delivered to Juniper AS the message, which is
    the exact inverse of what the prompt promised. Lives in the Hub suite
    because `scripts.endogenous_outreach` is Hub-scoped."""
    from orion.curiosity.outreach_prompt import build_outreach_composition_prompt
    from scripts.endogenous_outreach import is_pass_response

    text = build_outreach_composition_prompt(
        finding_text="I found something", reach_out_why="she should know"
    )
    assert "exactly: PASS" in text
    assert is_pass_response("PASS")
    assert not is_pass_response(
        "Having written this out, it is more interesting to have found than to hear."
    )


def test_maybe_reach_out_passes_hop_notes_into_composition_prompt(monkeypatch) -> None:
    """Hops already in hand must reach the compose builder — not only finding+why."""
    from orion.curiosity.outreach_prompt import build_outreach_composition_prompt
    from orion.curiosity.worldview import TurnOutcome

    captured: dict = {}

    def fake_build(**kwargs):
        captured.update(kwargs)
        return build_outreach_composition_prompt(**kwargs)

    # Patch the exact globals the method closes over (hub scripts path).
    monkeypatch.setitem(
        CuriosityInvestigation._maybe_reach_out.__globals__,
        "build_outreach_composition_prompt",
        fake_build,
    )

    bus = _FakeBus()
    outreach = _FakeOutreach()
    loop = _graph_loop(
        bus,
        reader=_reach_out_reader(None),
        outreach_enabled=True,
        outreach_provider=lambda: outreach,
    )
    _juniper_asked(loop)

    async def fake_generate(prompt, correlation_id, **kwargs):
        return "PASS", {}

    loop._generate = fake_generate  # type: ignore[method-assign]

    outcome = TurnOutcome(
        run_id="run-hops",
        continue_line=False,
        continue_note="",
        reach_out=True,
        reach_out_why="she should hear this",
    )
    hops = [(1, "first stop"), (2, "second stop")]

    asyncio.run(
        loop._maybe_reach_out(
            outcome=outcome,
            finding_text="end finding",
            run_id="run-hops",
            hop_notes=hops,
        )
    )
    assert captured.get("hop_notes") == hops
    assert captured.get("reach_out_why") == "she should hear this"
    assert "end finding" in str(captured.get("finding_text") or "")


# --- the startup race, found on the first real deploy -----------------------


def test_a_pool_that_is_not_up_yet_is_not_reported_as_an_unreadable_store() -> None:
    """Measured live on the first real deploy 2026-08-26: the loop's first tick
    blocked at 06:28:12,044 and `memory_pg_pool_ready` logged at 06:28:12,183 --
    a 139ms race, self-healing on the next tick. It logged the SAME warning an
    actually-broken store logs, which meant that warning fired on every Hub
    restart. A line that always fires on restart is a line everyone learns to
    scroll past."""
    assert signal_block_reason(_signal(stores_not_ready=True)) == "stores_not_ready"
    assert signal_block_reason(_signal(stores_unavailable=True)) == "stores_unavailable"


def test_no_pool_blocks_as_not_ready_and_a_broken_query_still_blocks_as_unavailable() -> None:
    bus = _FakeBus()
    loop = _loop(bus, pool_provider=lambda: None)
    assert asyncio.run(loop.tick()) == "stores_not_ready"
    assert bus.journal == []

    bus2 = _FakeBus()
    broken = _loop(bus2, conn=_FakeConn(raises=True))
    assert asyncio.run(broken.tick()) == "stores_unavailable"
    assert bus2.journal == []


def test_a_pool_absent_for_more_than_one_tick_escalates_to_warning(caplog) -> None:
    """A pool that never arrives must not sit at INFO forever -- that is the
    silent-failure shape this whole loop is built to avoid."""
    import logging

    bus = _FakeBus()
    loop = _loop(bus, pool_provider=lambda: None, min_cooldown_sec=0.0)
    with caplog.at_level(logging.INFO, logger="orion-hub.curiosity_investigation"):
        assert asyncio.run(loop.tick()) == "stores_not_ready"
        first = [r for r in caplog.records if "stores_not_ready" in r.getMessage()]
        assert first and first[-1].levelno == logging.INFO
        caplog.clear()
        assert asyncio.run(loop.tick()) == "stores_not_ready"
        second = [r for r in caplog.records if "stores_not_ready" in r.getMessage()]
        assert second and second[-1].levelno == logging.WARNING


def test_the_counter_resets_once_the_pool_answers() -> None:
    """Otherwise a single slow start would leave every later blip pre-escalated."""
    bus = _FakeBus()
    loop = _loop(bus, pool_provider=lambda: None, min_cooldown_sec=0.0)
    asyncio.run(loop.tick())
    assert loop._consecutive_not_ready == 1
    loop._pool_provider = lambda: _FakePool(_FakeConn())
    asyncio.run(loop.tick())
    assert loop._consecutive_not_ready == 0


# --- liveness: the soft ceiling was hard for this loop ---------------------


def test_the_step_relay_is_passed_so_hubs_soft_ceiling_can_extend() -> None:
    """`turn_orchestrator` builds its `liveness_check` from the RELAY, and
    `_liveness_alive` returns False when that is None. Passing None therefore
    made Hub's deliberately-soft governor RPC ceiling HARD for every curiosity
    run -- the one mechanism built to stop a long, genuinely-working turn being
    killed was unreachable by construction. Measured 2026-08-26:
    `harness governor RPC timeout elapsed_sec=960.0 alive=False`."""
    bus = _FakeBus()
    relay = object()
    loop = _loop(bus, step_relay_provider=lambda: relay)
    seen = {}

    async def fake_turn(**kwargs):
        seen.update(kwargs)
        return [{"type": "final", "llm_response": "found it", "harness_step_count": 9}]

    import orion.hub.turn_orchestrator as turn_orchestrator

    original = turn_orchestrator.execute_unified_turn
    turn_orchestrator.execute_unified_turn = fake_turn
    try:
        del loop._generate
        asyncio.run(loop.tick())
    finally:
        turn_orchestrator.execute_unified_turn = original
    assert seen["harness_step_relay"] is relay
    # The QUEUE stays None on purpose: it only fans steps out to a watching
    # browser, which an unattended loop does not have. Liveness needs the relay.
    assert seen["harness_step_queue"] is None


def test_no_relay_configured_still_runs() -> None:
    """The loop must not require a relay to function -- it degrades to the old
    behaviour (no liveness extension), it does not break."""
    bus = _FakeBus()
    loop = _loop(bus)
    assert asyncio.run(loop.tick()) is None
    assert len(bus.journal) == 1


# --- the manual override ---------------------------------------------------


def test_force_skips_the_cooldown_and_the_daily_cap() -> None:
    """The two gates that exist to bound cost. An operator asking for a run has
    already made that call."""
    from scripts.curiosity_investigation import (
        SchedulingGateInputs,
        scheduling_block_reason,
    )

    at_cap = SchedulingGateInputs(enabled=True, seconds_since_last=10.0,
                                  min_cooldown_sec=14400.0, done_today=6,
                                  daily_cap=6)
    assert scheduling_block_reason(at_cap) in {"daily_cap", "cooldown"}

    # State comes from Redis, not the in-process fields: `_read_persisted_state`
    # prefers the persisted values, which is the whole reason a redeploy is not
    # a licence to run again.
    from scripts.curiosity_investigation import (
        _COOLDOWN_KEY,
        _DAILY_COUNT_KEY_PREFIX,
    )

    def _at_cap():
        bus = _FakeBus()
        loop = _loop(bus)
        now = datetime.now(timezone.utc)
        bus.redis.values[_COOLDOWN_KEY] = now.isoformat()
        bus.redis.values[loop._daily_key(now)] = "6"
        return loop

    assert asyncio.run(_at_cap().tick()) in {"daily_cap", "cooldown"}
    assert asyncio.run(_at_cap().tick(force=True)) is None, "force must reach the turn"


def test_force_does_not_override_the_off_switch() -> None:
    """A loop switched off is a decision already made. A button that quietly
    undid it would make the switch meaningless."""
    bus = _FakeBus()
    loop = _loop(bus)
    loop.enabled = False
    assert asyncio.run(loop.tick(force=True)) == "disabled"


def test_a_forced_run_still_counts_against_today() -> None:
    """A forced run that did not count would make the daily counter lie, and
    that counter is what the atlas page compares against to notice a run that
    left no trace."""
    bus = _FakeBus()
    loop = _loop(bus)
    now = datetime.now(timezone.utc)
    from scripts.curiosity_investigation import _COOLDOWN_KEY

    bus.redis.values[_COOLDOWN_KEY] = now.isoformat()
    bus.redis.values[loop._daily_key(now)] = "5"
    assert asyncio.run(loop.tick(force=True)) is None
    assert loop._done_today == 6


def test_force_does_not_override_a_health_gate() -> None:
    """Cooldown and cap answer "should this run now". The health gates answer
    "can it work at all", which an operator cannot override by wanting it."""
    bus = _FakeBus()
    loop = _loop(bus, conn=_FakeConn(raises=True))
    now = datetime.now(timezone.utc)
    from scripts.curiosity_investigation import _COOLDOWN_KEY

    bus.redis.values[_COOLDOWN_KEY] = now.isoformat()
    bus.redis.values[loop._daily_key(now)] = "99"
    assert asyncio.run(loop.tick(force=True)) is not None


def test_two_turns_cannot_run_at_once() -> None:
    """There was no lock before the manual trigger because the cooldown made
    overlap impossible -- a turn runs ~20 minutes and the next was 4 hours
    away. A button removes that guarantee."""
    bus = _FakeBus()
    loop = _loop(bus)

    async def _both():
        await loop._run_lock.acquire()
        try:
            # BOUNDED. Without the guard `tick` does not return the wrong
            # answer, it blocks forever on the held lock -- confirmed by
            # mutation, the unbounded version of this test hangs instead of
            # failing. A test that hangs is a test nobody can run in CI.
            return await asyncio.wait_for(loop.tick(force=True), timeout=5)
        finally:
            loop._run_lock.release()

    assert asyncio.run(_both()) == "already_running"


# --- the waking window ----------------------------------------------------
#
# These exist because the daily cap was a budget and never a pace. Live on
# 2026-08-28 the cap of 6 freed at local midnight and every run fired between
# 00:48 and 02:57, then 240 consecutive ticks logged `blocked reason=daily_cap`
# through the entire day Juniper was awake to watch them.


def test_window_spread_is_what_paces_runs_not_the_configured_floor():
    # 14 waking hours over 6 runs is one every 2h20m, which is what makes the
    # budget last the day. The 30-minute floor must NOT win here -- if it did,
    # the whole cap would still be spent by 03:00.
    assert (
        paced_cooldown_sec(
            min_cooldown_sec=1800.0, daily_cap=6, start_hour=8, end_hour=22
        )
        == 8400.0
    )


def test_the_floor_wins_when_a_big_cap_would_space_runs_closer_than_a_turn():
    # A turn takes ~20 minutes. Without the floor, cap=100 gives 8.4 minutes,
    # the run lock serialises them, and the greedy back-to-back behaviour this
    # function removes comes straight back.
    assert (
        paced_cooldown_sec(
            min_cooldown_sec=1800.0, daily_cap=100, start_hour=8, end_hour=22
        )
        == 1800.0
    )


def test_an_unset_window_paces_exactly_as_before():
    """START == END is the opt-out and must return the floor UNTOUCHED.

    The first version of this test asserted `== 14400.0` against a floor of
    14400 and a cap of 6, and passed against an implementation that derived
    86400/6 from a notional 24-hour day -- the same number by coincidence. It
    took `test_the_daily_cap_survives_a_restart` going red to show that every
    deployment without a window had silently been re-paced. The numbers below
    are chosen so no 24h-derived value can equal the expected one.
    """
    # 86400/6 == 14400 would be indistinguishable from the floor. 5.0 cannot be
    # confused with any spread: a 24h day over 6 runs is 14400s.
    assert (
        paced_cooldown_sec(
            min_cooldown_sec=5.0, daily_cap=6, start_hour=0, end_hour=0
        )
        == 5.0
    )
    # And a zero floor must stay zero rather than becoming 14400.
    assert (
        paced_cooldown_sec(
            min_cooldown_sec=0.0, daily_cap=6, start_hour=0, end_hour=0
        )
        == 0.0
    )
    assert in_window(3, 0, 0) is True


def test_a_window_that_spans_midnight_is_not_read_inside_out():
    # 22-06 is a legitimate configuration and the naive `start <= h < end`
    # would make it match nothing at all.
    assert in_window(23, 22, 6) is True
    assert in_window(2, 22, 6) is True
    assert in_window(12, 22, 6) is False
    assert window_seconds(22, 6) == 8 * 3600


def test_the_window_is_half_open_so_no_run_starts_as_it_closes():
    # A turn takes ~20 minutes. Starting one at 22:00 finishes outside the
    # window Juniper asked for.
    assert in_window(21, 8, 22) is True
    assert in_window(22, 8, 22) is False
    assert in_window(7, 8, 22) is False


def test_three_in_the_morning_is_blocked_even_with_budget_and_no_cooldown():
    # The exact live state at 03:00 on 2026-08-28: budget left, cooldown long
    # expired. Before the window that combination ran; it is the reason the
    # whole cap was gone before Juniper woke up.
    assert (
        scheduling_block_reason(
            SchedulingGateInputs(
                enabled=True,
                seconds_since_last=99999.0,
                min_cooldown_sec=8400.0,
                done_today=1,
                daily_cap=6,
                local_hour=3,
                window_start_hour=8,
                window_end_hour=22,
            )
        )
        == "outside_window"
    )


def test_a_spent_budget_outranks_the_window_in_the_reason_reported():
    # Both are true at 03:00 with the cap spent. `daily_cap` is the more
    # informative answer, so it must be the one logged.
    assert (
        scheduling_block_reason(
            SchedulingGateInputs(
                enabled=True,
                seconds_since_last=99999.0,
                min_cooldown_sec=8400.0,
                done_today=6,
                daily_cap=6,
                local_hour=3,
                window_start_hour=8,
                window_end_hour=22,
            )
        )
        == "daily_cap"
    )


def test_inside_the_window_with_budget_and_no_cooldown_runs():
    assert (
        scheduling_block_reason(
            SchedulingGateInputs(
                enabled=True,
                seconds_since_last=99999.0,
                min_cooldown_sec=8400.0,
                done_today=1,
                daily_cap=6,
                local_hour=14,
                window_start_hour=8,
                window_end_hour=22,
            )
        )
        is None
    )


def test_the_window_never_applies_when_local_hour_is_unknown():
    # `local_hour=None` is how "no window configured" reaches the gate. A
    # window that fired on an unknown hour would block a deployment whose
    # timezone failed to load, which is a silent stop rather than a fallback.
    assert (
        scheduling_block_reason(
            SchedulingGateInputs(
                enabled=True,
                seconds_since_last=99999.0,
                min_cooldown_sec=1.0,
                done_today=0,
                daily_cap=6,
                local_hour=None,
                window_start_hour=8,
                window_end_hour=22,
            )
        )
        is None
    )


# --- the window as the APPLIANCE, not the calculator ------------------------
#
# The tests above call the pure functions directly. Review demonstrated that
# replacing the whole `local_hour=(...)` expression in `tick()` with
# `local_hour=None` -- i.e. Orion runs at 3am again, the exact behaviour this
# branch exists to remove -- left 80/80 green. Nothing drove a real clock
# through `tick()`. These do.


def _at(loop: CuriosityInvestigation, when: datetime):
    """Run one tick with the wall clock pinned to `when`.

    PATCHES `tick.__globals__`, NOT `import scripts.curiosity_investigation`.
    Under this repo's layout that import resolves to a DIFFERENT module object
    than the one `CuriosityInvestigation` was defined in -- verified by id:
    `mod.__dict__` and `type(loop).tick.__globals__` are two distinct dicts
    with the same `__module__` name, because the hub `scripts` package is
    imported once by the test file and again through pytest's own path
    insertion. Patching the wrong copy leaves the real clock in place, and
    every test expecting a block then reports "ran" -- green for the tests that
    expect None, and silently meaningless. The class's own globals are the one
    dict the running code is guaranteed to read.
    """
    g = CuriosityInvestigation.tick.__globals__

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return when.astimezone(tz) if tz else when

    real, g["datetime"] = g["datetime"], _Clock
    try:
        return asyncio.run(loop.tick())
    finally:
        g["datetime"] = real


def _windowed(bus, **over):
    kwargs = dict(min_cooldown_sec=0.0, daily_cap=6, window_start_hour=8,
                  window_end_hour=22, timezone_name="America/Denver")
    kwargs.update(over)
    return _loop(bus, **kwargs)


def test_a_tick_at_three_in_the_morning_does_not_investigate() -> None:
    # 09:00 UTC on 2026-08-29 is 03:00 MDT -- the hour the whole cap was being
    # spent in. Budget available, no cooldown, and it must still refuse.
    bus = _FakeBus()
    got = _at(_windowed(bus), datetime(2026, 8, 29, 9, 0, tzinfo=timezone.utc))
    assert got == "outside_window"


def test_the_same_tick_six_hours_later_does_investigate() -> None:
    # 15:00 UTC is 09:00 MDT. Same loop, same budget, inside the window.
    bus = _FakeBus()
    got = _at(_windowed(bus), datetime(2026, 8, 29, 15, 0, tzinfo=timezone.utc))
    assert got is None


def test_the_window_is_read_in_junipers_zone_not_the_containers() -> None:
    """The container sets no TZ, so `datetime.now()` there is UTC. 04:00 UTC is
    22:00 MDT the previous evening -- outside an 08-22 window -- while 04 is
    comfortably inside it read as UTC. A loop reading its own locale would run."""
    bus = _FakeBus()
    got = _at(_windowed(bus), datetime(2026, 8, 30, 4, 0, tzinfo=timezone.utc))
    assert got == "outside_window"


def test_force_overrides_the_window() -> None:
    # The commit claims force skips all three scheduling gates. Nothing tested
    # the third, and removing "outside_window" from that set stayed green.
    bus = _FakeBus()
    loop = _windowed(bus)
    when = datetime(2026, 8, 29, 9, 0, tzinfo=timezone.utc)
    g = CuriosityInvestigation.tick.__globals__

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return when.astimezone(tz) if tz else when

    real, g["datetime"] = g["datetime"], _Clock
    try:
        assert asyncio.run(loop.tick()) == "outside_window"
        assert asyncio.run(loop.tick(force=True)) is None
    finally:
        g["datetime"] = real


def test_an_unconfigured_window_runs_at_any_hour() -> None:
    # START == END must reproduce the old behaviour through the real tick, not
    # merely in `paced_cooldown_sec`.
    bus = _FakeBus()
    loop = _windowed(bus, window_start_hour=0, window_end_hour=0)
    assert _at(loop, datetime(2026, 8, 29, 9, 0, tzinfo=timezone.utc)) is None


def test_a_timezone_that_failed_to_load_disables_the_window() -> None:
    """`timezone.utc` is truthy, so guarding on `self._tz` could never be False:
    a typo'd zone would evaluate 08-22 in UTC -- 02:00-16:00 in Denver -- and
    quietly rebuild the 3am cluster while the config insisted it was bounded.
    Running unbounded is the honest failure; running on a guessed clock is not.
    """
    bus = _FakeBus()
    loop = _windowed(bus, timezone_name="America/Denvor")
    assert loop._tz_loaded is False
    # 02:00 UTC is chosen so the two behaviours DISAGREE. The first version of
    # this test used 09:00 UTC, which is hour 9 read as UTC and therefore
    # inside an 08-22 window either way -- it returned None against both the
    # fix and the bug, and the mutation stayed green. Read as UTC, 02:00 is
    # outside the window, so the buggy guard blocks and the correct one runs.
    assert _at(loop, datetime(2026, 8, 29, 2, 0, tzinfo=timezone.utc)) is None


def test_minus_one_disables_the_window_the_way_quiet_hours_documents() -> None:
    """`HUB_ENDOGENOUS_OUTREACH_QUIET_*` documents "equal values or -1 disable
    it". An operator copying that convention onto these keys must not get a
    live, wrong window -- and the two halves must AGREE about it: before this,
    `in_window(h, 8, -1)` admitted hours 8-23 while `window_seconds(8, -1)`
    returned 15h, so the derived pace was computed from a window length that
    was not the one being enforced."""
    assert window_is_configured(8, -1) is False
    assert window_is_configured(-1, 22) is False
    assert in_window(3, 8, -1) is True, "a disabled window must admit every hour"
    assert window_seconds(8, -1) == 24 * 3600
    assert paced_cooldown_sec(
        min_cooldown_sec=5.0, daily_cap=6, start_hour=8, end_hour=-1
    ) == 5.0


def test_a_tick_runs_at_any_hour_when_the_window_is_disabled_by_minus_one() -> None:
    bus = _FakeBus()
    loop = _windowed(bus, window_start_hour=-1)
    assert _at(loop, datetime(2026, 8, 29, 9, 0, tzinfo=timezone.utc)) is None

# --- a redeploy should not cost a run --------------------------------------


def _at_slot(bus, loop, *, count: str, stamp_minutes_ago: float = 600.0):
    now = datetime.now(timezone.utc)
    prior = (now - timedelta(minutes=stamp_minutes_ago)).isoformat()
    bus.redis.values[_CD_KEY] = prior
    bus.redis.values[loop._daily_key(now)] = count
    return prior


from scripts.curiosity_investigation import _COOLDOWN_KEY as _CD_KEY


def test_a_turn_cancelled_mid_flight_gives_its_slot_back() -> None:
    """Runs `5fd3349e2ba7` and `8d1e2fa92879` were each killed minutes in by a
    redeploy, wrote nothing, and still cost a slot and stamped the cooldown."""
    bus = _FakeBus()
    loop = _loop(bus)
    prior = _at_slot(bus, loop, count="2")

    async def _cancelled(prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None):
        raise asyncio.CancelledError()

    loop._generate = _cancelled  # type: ignore[assignment]

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(loop.tick())

    now = datetime.now(timezone.utc)
    assert int(bus.redis.values[loop._daily_key(now)]) == 2, "the slot must come back"
    assert bus.redis.values[_CD_KEY] == prior, "the old stamp must be restored"


def test_the_restored_stamp_is_the_old_one_not_an_absence() -> None:
    """Deleting it would report "never investigated", which reads as eligible
    immediately -- a redeploy storm would then start a turn per restart."""
    bus = _FakeBus()
    loop = _loop(bus)
    prior = _at_slot(bus, loop, count="1")

    async def _cancelled(prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None):
        raise asyncio.CancelledError()

    loop._generate = _cancelled  # type: ignore[assignment]
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(loop.tick())
    assert bus.redis.values.get(_CD_KEY) == prior
    assert _CD_KEY in bus.redis.values


def test_a_turn_that_merely_FAILS_still_costs_its_slot() -> None:
    """The protection this must not break: a reliably failing turn would
    otherwise retry every tick forever. Only cancellation refunds."""
    bus = _FakeBus()
    loop = _loop(bus, text="")          # empty generation == a failed turn
    _at_slot(bus, loop, count="2")

    assert asyncio.run(loop.tick()) == "empty_generation"
    now = datetime.now(timezone.utc)
    assert int(bus.redis.values[loop._daily_key(now)]) == 3, "a failed turn pays"


def test_a_turn_that_raises_an_ordinary_error_still_costs_its_slot() -> None:
    bus = _FakeBus()
    loop = _loop(bus)
    _at_slot(bus, loop, count="2")

    async def _boom(prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None):
        raise RuntimeError("the model fell over")

    loop._generate = _boom  # type: ignore[assignment]
    with pytest.raises(RuntimeError):
        asyncio.run(loop.tick())
    now = datetime.now(timezone.utc)
    assert int(bus.redis.values[loop._daily_key(now)]) == 3


# --- was the finding joined to anything -------------------------------------
#
# `wrote=` proves an edge was drawn somewhere in the run. `evidence=` proves
# the FINDINGS were what got joined, which is the claim the kickoff prompt's
# edge instruction actually makes. First live reading, run `d05ef10b303a` on
# 2026-08-29: `Finding 2, Hop 1, PriorRevision 2, TurnOutcome 1` in the
# footprint and `0/2 joined` here, on a run that refuted two priors and wrote
# findings plainly bearing on a third. The footprint alone reads as a
# productive run, because it is one.


def test_an_unreadable_connectivity_read_is_not_reported_as_zero_joined() -> None:
    """The two states that must never render alike.

    `None` is "the graph did not answer". `0/2 joined` is "Orion wrote two
    findings and connected neither" -- the live failure this metric exists to
    catch. An inline `evidence.summary() if evidence else ...` would print
    the same string for both if the empty case ever grew a default, so the
    distinction gets a named function and a test rather than a conditional.
    """
    assert format_evidence(None) == "unreadable"
    assert format_evidence(FindingConnectivity(total=2, connected=0)) == "0/2 joined"
    assert format_evidence(FindingConnectivity(total=0, connected=0)) == "no findings"


def test_a_graph_that_was_never_configured_is_not_reported_as_an_outage() -> None:
    """The third state, and the one a default install actually hits.

    `HUB_CURIOSITY_GRAPH_ORION_PASSWORD` ships blank in `.env_example`, so
    `self._reader is None` and every run would have logged `evidence=unreadable`
    -- sending an operator to look for a FalkorDB outage that was never
    happening. This field was introduced specifically to keep "did not answer"
    apart from "answered zero"; inheriting that same conflation one level out,
    on the most common deployment, would defeat the point of adding it.
    """
    assert format_evidence(None, graph_configured=False) == "no graph"
    assert format_evidence(None, graph_configured=True) == "unreadable"


def test_the_turn_result_read_carries_connectivity_alongside_the_footprint() -> None:
    """All four reads come back from one `to_thread` hop.

    ASSERTS THE CONNECTIVITY QUERY WAS ACTUALLY ISSUED, not merely that the
    tuple has four slots: the stub returns `[]` for an unmatched needle, so a
    result assertion alone would pass against a loop that never called the new
    reader at all.
    """

    class _Reader:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def query(self, cypher: str):
            self.queries.append(cypher)
            if "AS connected" in cypher:
                return [{"total": 3, "connected": 1}]
            if "MATCH (n) WHERE n.run_id" in cypher:
                return [{"label": "Finding", "n": 3}]
            return []

    loop = _loop(_FakeBus())
    reader = _Reader()
    loop._reader = reader  # type: ignore[assignment]

    outcome, footprint, hops, evidence = asyncio.run(loop._read_turn_result("abc123"))

    assert footprint == {"Finding": 3}
    assert evidence == FindingConnectivity(total=3, connected=1)
    assert evidence.orphaned == 2
    assert any("AS connected" in q for q in reader.queries), (
        "the connectivity query was never issued; this test proves nothing without it"
    )


def test_a_loop_with_no_reader_returns_four_empties_not_three() -> None:
    """The arity guard. `_read_turn_result` gained a fourth slot and has
    exactly one caller, which unpacks positionally -- a stale early return
    would raise ValueError inside the tick, after the turn had already run and
    spent a slot."""
    loop = _loop(_FakeBus())
    loop._reader = None
    assert asyncio.run(loop._read_turn_result("abc123")) == (None, None, [], None)


# ---------------------------------------------------------------------------
# Wall time in the footprint (2026-09-01)
#
# `fcc_timeout` is the largest FAILURE mode -- 13 of 31 runs to 2026-09-01
# (42%), against 16 grounded (52%), so it is not the plurality outcome and this
# comment used to imply it was. `elapsed_sec` was computed on every run and
# discarded, so the only durable record of a killed turn was its step count,
# and steps do not stand in for time: a 127-step run finished while a 76-step
# run was killed.
#
# The number is WHOLE-TURN wall time across stance + harness + finalize. It is
# NOT the 1600s FCC budget that `fcc_timeout` refers to -- see the long comment
# on the renderer. These tests pin the wording precisely because the previous
# phrasing (`in 2699s`, straight after "harness steps") attributed it to the
# harness leg.


def test_the_footprint_records_how_long_the_turn_took():
    entry = build_investigation_journal_entry(
        material=_material(),
        body_text="x",
        correlation_id="c",
        run_id="r1",
        harness_step_count=104,
        harness_grounding_status="fcc_timeout",
        harness_elapsed_sec=1712.4,
        created_at=NOW,
    )
    # Deliberately NOT a value adjacent to any budget. An earlier version fed
    # 2699.6 and asserted it rendered "2700s" -- teaching that a turn finishing
    # 0.4s inside a budget reads as exactly the budget, which is the single
    # most consequential misread this number can produce.
    assert "Investigated over 104 harness steps" in entry.body
    assert "grounding: fcc_timeout" in entry.body
    assert "whole turn 1712s (stance + harness + finalize)" in entry.body


def test_a_turn_with_no_recorded_time_says_nothing_about_time():
    """Absent is not zero. A missing elapsed must not render as `in 0s`."""
    entry = build_investigation_journal_entry(
        material=_material(),
        body_text="x",
        correlation_id="c",
        run_id="r1",
        harness_step_count=104,
        harness_elapsed_sec=None,
        created_at=NOW,
    )
    assert "Investigated over 104 harness steps" in entry.body
    assert "whole turn" not in entry.body
    assert "0s" not in entry.body


def test_elapsed_is_reported_even_when_the_run_wrote_nothing():
    """A killed turn is exactly the case the number is for."""
    entry = build_investigation_journal_entry(
        material=_material(),
        body_text="x",
        correlation_id="c",
        run_id="r1",
        harness_step_count=76,
        harness_grounding_status="fcc_timeout",
        harness_elapsed_sec=1650.0,
        graph_footprint={},
        created_at=NOW,
    )
    assert "whole turn 1650s" in entry.body
    assert "Wrote nothing to its own graph this run" in entry.body


def test_a_tick_carries_the_turn_duration_all_the_way_into_the_journal():
    """End to end. The composer taking the argument proves nothing on its own.

    `elapsed_sec` already existed in `_generate`'s debug dict and was dropped
    at the call site for months, which is exactly the failure this pins.
    """
    bus = _FakeBus()
    assert asyncio.run(_loop(bus).tick()) is None
    body = bus.journal[0][1].payload["body"]
    assert "14 harness steps" in body
    assert "whole turn 1s (stance + harness + finalize)" in body


def test_the_real_generate_always_reports_elapsed_on_the_path_that_journals():
    """The invariant the footprint depends on.

    A journal is only written when `_generate` returns non-empty text, and the
    single path that does also sets `elapsed_sec`. So every journaled run
    carries a duration -- including an `fcc_timeout` run, which is the case the
    number exists for.
    """
    frames = [
        {
            "type": "final",
            "llm_response": "found it",
            "harness_step_count": 76,
            "harness_grounding_status": "fcc_timeout",
        }
    ]
    (text, debug), _ = _drive_real_generate(frames)
    assert text == "found it"
    assert debug["harness_grounding_status"] == "fcc_timeout"
    assert isinstance(debug["elapsed_sec"], float)


def test_the_hub_timeout_path_records_elapsed_even_though_it_cannot_journal():
    """The load-bearing half of the footprint's invariant.

    A journal is only written when `_generate` returns text, and today only the
    success path does. Nothing ENFORCES that. If a later change salvages a
    partial draft on hub-side timeout -- which is exactly what `fcc_motor`
    already does with `accumulated` -- this dict becomes a journaling path, and
    without `elapsed_sec` the footprint would silently drop the number for
    precisely the runs it exists for.
    """
    import orion.hub.turn_orchestrator as orchestrator

    original = orchestrator.execute_unified_turn

    async def _hang(**kwargs):
        await asyncio.sleep(3600)

    orchestrator.execute_unified_turn = _hang
    try:
        loop = _loop(_FakeBus(), text=None)
        loop.timeout_sec = 0.01
        loop._generate = CuriosityInvestigation._generate.__get__(loop)
        text, debug = asyncio.run(loop._generate("prompt", "corr-1"))
    finally:
        orchestrator.execute_unified_turn = original

    assert text == ""
    assert debug["error"] == "timeout"
    assert isinstance(debug["elapsed_sec"], float)


def test_a_malformed_duration_cannot_destroy_the_writeup():
    """The journal is the ONLY persistence for a turn that cost up to 1600s.

    `harness_elapsed_sec` is the first value in the footprint that formats with
    `:.0f`, so it is the first that can raise on a bad type. The builder now
    sits inside the same try that guards the publish, so a formatting bug costs
    the entry, not the process.
    """
    bus = _FakeBus()
    loop = _loop(bus)
    asyncio.run(
        loop._journal(
            material=_material(),
            text="a real investigation",
            correlation_id="c",
            run_id="r1",
            harness_step_count=104,
            harness_elapsed_sec="not a number",  # type: ignore[arg-type]
        )
    )
    assert bus.journal == []


# --- the FCC leg, distinguished from the whole turn (2026-09-01) ------------


def test_the_footprint_separates_the_harness_leg_from_the_whole_turn():
    """The difference between the two IS the stance+finalize overhead.

    Reporting only the whole turn made a 1600s-pinned FCC leg indistinguishable
    from a fast one wrapped in a slow finalize.
    """
    entry = build_investigation_journal_entry(
        material=_material(),
        body_text="x",
        correlation_id="c",
        run_id="r1",
        harness_step_count=104,
        harness_grounding_status="fcc_timeout",
        harness_elapsed_sec=2087.0,
        harness_fcc_elapsed_sec=1598.0,
        created_at=NOW,
    )
    assert "whole turn 2087s (stance + harness + finalize)" in entry.body
    assert "of which harness 1598s" in entry.body


def test_an_unknown_harness_leg_is_omitted_not_guessed():
    """An older governor sends no such field. Absent must not render as 0s, and
    must not be silently backfilled from the whole-turn number."""
    entry = build_investigation_journal_entry(
        material=_material(),
        body_text="x",
        correlation_id="c",
        run_id="r1",
        harness_step_count=104,
        harness_elapsed_sec=2087.0,
        harness_fcc_elapsed_sec=None,
        created_at=NOW,
    )
    assert "whole turn 2087s" in entry.body
    assert "harness 0s" not in entry.body
    assert "of which" not in entry.body


def test_the_leg_is_read_off_the_frame_the_governor_sends():
    """Producer/consumer contract: the field name must match end to end."""
    frames = [
        {
            "type": "final",
            "llm_response": "found it",
            "harness_step_count": 76,
            "harness_grounding_status": "fcc_timeout",
            "harness_fcc_elapsed_sec": 1598.4,
        }
    ]
    (text, debug), _ = _drive_real_generate(frames)
    assert text == "found it"
    assert debug["fcc_elapsed_sec"] == 1598.4


def test_the_definition_stamp_rides_the_final_frame_into_turn_debug():
    frames = [{
        "type": "final",
        "llm_response": "I chose they/them.",
        "harness_step_count": 4,
        "self_definition_entry_id": "self-definition:abc",
        "self_definition_hydrated_version": 116,
        "self_definition_status": "read_failed",
        "self_definition_read_error": "permission_denied",
        "prompt_felt_lane": [],
    }]
    (text, debug), _ = _drive_real_generate(frames)
    assert debug["prompt_felt_lane"] == [], "read and empty is not the same as nobody looked"
    assert text == "I chose they/them."
    assert debug["self_definition_entry_id"] == "self-definition:abc"
    assert debug["self_definition_hydrated_version"] == 116
    assert debug["self_definition_status"] == "read_failed"
    assert debug["self_definition_read_error"] == "permission_denied"


def test_a_frame_without_a_definition_stamp_does_not_invent_one():
    frames = [{"type": "final", "llm_response": "found it", "harness_step_count": 4}]
    (_, debug), _ = _drive_real_generate(frames)
    assert "self_definition_entry_id" not in debug
    assert "self_definition_hydrated_version" not in debug
    assert "self_definition_status" not in debug
    assert "prompt_felt_lane" not in debug


# --- which GPU lane Orion's own time runs on -------------------------------
#
# The loop drives a real unified turn that can run for
# HUB_CURIOSITY_INVESTIGATION_TIMEOUT_SEC (2700s), up to `daily_cap` times a
# day. Until 2026-09-03 those turns fell through to the unified turn's default
# label, which resolves to the `harness` lane -- circe-worker-1, n_parallel 1,
# the SAME worker serving Juniper's interactive chat. These pin the override
# that moves them off it, and every way that override is allowed to refuse.


def _route_loop(route):
    """A loop constructed for its lane only. `_loop` stubs `_generate`, which
    is exactly the seam under test here, so this builds the object directly."""
    return CuriosityInvestigation(
        enabled=True, tick_interval_sec=60.0, min_cooldown_sec=14400.0, daily_cap=3,
        timeout_sec=1500.0, session_id="orion_curiosity", llm_route=route,
        pool_provider=lambda: None, source_ref=SOURCE,
    )


def test_the_agent_route_resolves_to_the_agent_lanes_model() -> None:
    """`agent` is circe-worker-agent-1 on :8015, not circe-worker-1."""
    assert _route_loop("agent")._fcc_model_label == "llamacpp/agent"


def test_the_shipped_env_example_names_a_route_that_actually_resolves() -> None:
    """A configured name the vocabulary refuses would silently leave every
    curiosity turn on the chat worker while the config file claims otherwise --
    the exact failure this change exists to end, and one nothing else notices,
    because falling back IS the designed behaviour for a bad name.

    Reads `.env_example` -- the operator contract, and what
    `sync_local_env_from_example.py` writes into the live `.env` -- rather than
    restating the value, so editing it to an unroutable name fails here instead
    of four hours later in production. `app.settings` is deliberately NOT
    imported: it instantiates `Settings()` at module scope and needs a real
    env.

    Path comes from `__file__`, not cwd: pytest's cwd resolves against the main
    checkout even when the test file lives in a worktree, so a cwd-relative
    read would silently grade the wrong branch's template.
    """
    import pathlib

    from orion.llm.routes import fcc_model_for_route

    example = pathlib.Path(__file__).resolve().parents[1] / ".env_example"
    configured = [
        line.split("=", 1)[1].strip()
        for line in example.read_text(encoding="utf-8").splitlines()
        if line.startswith("HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE=")
    ]
    assert len(configured) == 1, f"expected exactly one key line, got {configured!r}"
    route = configured[0]
    # Empty is a legitimate value: "no override, keep the default lane".
    if route:
        assert fcc_model_for_route(route), f"shipped route {route!r} resolves to no lane"


@pytest.mark.parametrize(
    "route, why",
    [
        ("harness", "system-only: re-selecting the default lane through this path"),
        ("quick_background", "a yielding lane buys an unattended loop nothing"),
        ("not_a_real_lane", "unknown is not a guess"),
        ("chat", None),  # allowed, but see the assertion below
    ],
)
def test_routes_the_vocabulary_refuses_fall_back_rather_than_guess(route, why) -> None:
    loop = _route_loop(route)
    if why is None:
        assert loop._fcc_model_label == "llamacpp/chat"
    else:
        assert loop._fcc_model_label is None, why


def test_an_empty_route_is_a_deliberate_default_not_an_error(caplog) -> None:
    """Empty means "no override". It must not warn, or the one legitimate way
    to ask for the default becomes indistinguishable from a typo."""
    with caplog.at_level(logging.WARNING, logger="scripts.curiosity_investigation"):
        loop = _route_loop("")
    assert loop._fcc_model_label is None
    assert loop.llm_route == ""
    assert caplog.records == [], f"empty route warned: {[r.message for r in caplog.records]}"


def test_an_unusable_route_says_so_at_boot(caplog) -> None:
    """THE WARNING IS THE PRODUCT HERE, and nothing else pins it.

    Falling back to the default lane IS the designed behaviour for a name the
    vocabulary refuses -- so a misconfigured route is silent by construction:
    curiosity keeps running, on the wrong worker, while `.env` claims
    otherwise. This log line is the only thing that distinguishes "operator
    asked for the default" from "operator typo'd and got it anyway", and both
    `.env_example` and the setting's own comment advertise it as the safety
    property. Without this test, replacing the `logger.warning` with `pass`
    leaves every other test green."""
    with caplog.at_level(logging.WARNING, logger="scripts.curiosity_investigation"):
        loop = _route_loop("not_a_real_lane")
    assert loop._fcc_model_label is None
    assert any(
        "curiosity_llm_route_unusable" in r.message and "not_a_real_lane" in str(r.args)
        for r in caplog.records
    ), f"no usable warning emitted: {[(r.message, r.args) for r in caplog.records]}"


def test_the_wiring_line_is_present_in_main() -> None:
    """Deleting one line in main.py silently reverts this whole change.

    Everything else here tests the loop given an `llm_route`; nothing tests
    that production ever passes one. Drop
    `llm_route=settings.HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE` from the
    construction call and the constructor default ("") applies, no label
    reaches the payload, curiosity returns to the chat worker, and every other
    test in this file still passes -- the exact silent-fallthrough this patch
    exists to end, one layer up.

    A source assertion rather than a live construction because `main.py`
    instantiates the app at import. Path from `__file__`, not cwd (pytest's cwd
    resolves against the main checkout, not the worktree)."""
    import pathlib

    main_py = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "main.py"
    source = main_py.read_text(encoding="utf-8")
    assert "llm_route=settings.HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE" in source, (
        "CuriosityInvestigation is no longer wired to the lane setting; "
        "curiosity has silently fallen back to the chat worker"
    )


def test_the_payload_omits_the_label_entirely_when_there_is_no_override() -> None:
    """Not an empty string. `_resolve_fcc_model_label` coerces both to falsy
    today, so this is the difference the coercion is currently hiding."""
    from scripts.curiosity_investigation import _turn_payload

    assert _turn_payload("curiosity", None) == {"no_write": True, "source": "curiosity"}
    assert _turn_payload("curiosity", "") == {"no_write": True, "source": "curiosity"}
    assert _turn_payload("curiosity", "llamacpp/agent") == {
        "no_write": True, "source": "curiosity", "fcc_model_label": "llamacpp/agent",
    }


def test_the_lane_actually_reaches_the_unified_turn() -> None:
    """The load-bearing one. Everything above tests resolution; this tests that
    the resolved label is on the payload `execute_unified_turn` is CALLED with,
    which is the only thing that moves the GPU."""
    import orion.hub.turn_orchestrator as orch

    seen = {}

    async def _fake_turn(**kwargs):
        seen.update(kwargs)
        return [{"type": "final", "llm_response": "ok", "harness_step_count": 14}]

    original = orch.execute_unified_turn
    orch.execute_unified_turn = _fake_turn
    try:
        loop = _route_loop("agent")
        loop._bus = _FakeBus()
        loop._harness_rpc_bus = loop._bus
        text, _debug = asyncio.run(
            loop._generate("a prompt", correlation_id="c1", source="curiosity")
        )
    finally:
        orch.execute_unified_turn = original

    assert text == "ok"
    assert seen["payload"]["fcc_model_label"] == "llamacpp/agent"
    # mode is NOT set: these stay Orion-mode turns that run elsewhere, so
    # `_resolve_fcc_model_label` takes its explicit-label branch and nothing
    # downstream (chat_history_log tags, HarnessRunRequestV1.mode) shifts.
    assert "mode" not in seen["payload"]
    assert seen["payload"]["no_write"] is True
    assert seen.get("utterance_origin") == "orion"


def test_kickoff_passes_investigation_subject_not_full_prompt_to_mind() -> None:
    """Mind appraises the short subject; harness still gets the kickoff prompt.

    The HelpRequest Cypher teach block is operator/harness instruction. If it
    rides on StanceReactRequestV1.user_message, Mind treats a self-authored
    investigation as a hire request. Kickoff must keep that block on
    user_message and omit it from mind_appraisal_text.
    """
    import orion.hub.turn_orchestrator as orch

    seen: dict = {}

    async def _fake_turn(**kwargs):
        seen.update(kwargs)
        return [{"type": "final", "llm_response": "ok", "harness_step_count": 14}]

    original = orch.execute_unified_turn
    orch.execute_unified_turn = _fake_turn
    try:
        bus = _FakeBus()
        bus.redis.values["orion:curiosity:last_run_id"] = "aaaaaaaaaaaa"
        reader = _FakeReader(answers={"t.run_id = 'aaaaaaaaaaaa'": _outcome_rows(
            run_id="aaaaaaaaaaaa",
            continue_line=True,
            continue_note="still do not know why substrate.route has no edges",
        )})
        loop = _graph_loop(bus, reader=reader, text=None, contractor_peer_enabled=True)
        loop._generate = CuriosityInvestigation._generate.__get__(loop)
        asyncio.run(loop.tick())
    finally:
        orch.execute_unified_turn = original

    user_message = str(seen.get("user_message") or "")
    appraisal = str(seen.get("mind_appraisal_text") or "")
    assert "ASKING FOR CONTRACTOR" in user_message
    assert "MERGE (h:HelpRequest" in user_message
    assert "substrate.route has no edges" in user_message
    assert appraisal
    assert appraisal != user_message
    assert "MERGE (h:HelpRequest" not in appraisal
    assert "ASKING FOR CONTRACTOR" not in appraisal
    assert "substrate.route has no edges" in appraisal
    assert "not yet chosen" in appraisal.lower() or "no claim" in appraisal.lower()


# --- attention schema surface ------------------------------------------------
# One AttentionSchemaV1 row per run on orion:attention:schema
# (orion/curiosity/attention_schema.py). Names are prefixed `attention_surface_`
# so nothing here shadows a helper defined above.


def _attention_surface_rows(bus) -> list:
    from orion.schemas.attention_schema import ATTENTION_SCHEMA_CHANNEL

    return [e for c, e in bus.published if c == ATTENTION_SCHEMA_CHANNEL]


def test_attention_surface_a_tick_publishes_exactly_one_curiosity_row() -> None:
    from orion.schemas.attention_schema import ATTENTION_SCHEMA_KIND

    bus = _FakeBus()
    loop = _loop(bus)
    assert asyncio.run(loop.tick()) is None
    rows = _attention_surface_rows(bus)
    assert len(rows) == 1
    env = rows[0]
    assert env.kind == ATTENTION_SCHEMA_KIND
    payload = env.payload
    assert payload["process"] == "curiosity"
    assert payload["entry_id"].startswith("curiosity-")
    # No graph reader configured in this fixture: the honest state is
    # "unreadable", never "touched nothing".
    assert payload["attention_reason"] == "graph_unreadable"
    assert payload["attended_id"] is None
    # The run's uuid5 correlation survives onto the persisted column: envelope
    # and payload carry the same id, and it is the journal entry's too.
    assert str(env.correlation_id) == payload["correlation_id"]
    assert payload["correlation_id"] == bus.journal[0][1].payload["correlation_id"]
    # The journal itself is still exactly one entry (see bus.journal above).
    assert len(bus.journal) == 1


def test_attention_surface_publish_failure_does_not_cost_the_journal() -> None:
    from orion.schemas.attention_schema import ATTENTION_SCHEMA_CHANNEL

    class _FlakyBus(_FakeBus):
        async def publish(self, channel, envelope):
            if channel == ATTENTION_SCHEMA_CHANNEL:
                raise RuntimeError("bus down")
            await super().publish(channel, envelope)

    bus = _FlakyBus()
    loop = _loop(bus)
    assert asyncio.run(loop.tick()) is None
    assert _attention_surface_rows(bus) == []
    assert len(bus.journal) == 1


def test_attention_surface_a_hung_graph_read_does_not_hold_the_journal() -> None:
    """Review finding: the graph read sits before the journal write. A read
    that never returns must time out into graph_unreadable, not stall."""
    import threading

    class _HangingReader:
        def query(self, cypher):
            threading.Event().wait(3)
            return []

    from datetime import datetime, timezone

    bus = _FakeBus()
    loop = _loop(bus)
    # Called directly: the full tick's ACL pre-check wants a real reader
    # client, and what is under test is only the bounded read + publish.
    loop._reader = _HangingReader()
    loop.attention_schema_graph_read_timeout_sec = 0.2
    # run_until_complete, not asyncio.run: asyncio.run's teardown joins the
    # default executor, i.e. waits for the hung thread, which would measure
    # the fake's sleep instead of the timeout under test.
    event_loop = asyncio.new_event_loop()
    try:
        started = time.monotonic()
        event_loop.run_until_complete(loop._publish_attention_schema(
            run_id="abc123", outcome=None, correlation_id="7dcc3944-29bb-5d8f-915f-90f4e6968d47",
            now=datetime.now(timezone.utc),
        ))
        elapsed = time.monotonic() - started
    finally:
        event_loop.close()
    assert elapsed < 2.0, elapsed
    rows = _attention_surface_rows(bus)
    assert len(rows) == 1 and rows[0].payload["attention_reason"] == "graph_unreadable"


def test_attention_surface_an_empty_generation_publishes_nothing() -> None:
    bus = _FakeBus()
    loop = _loop(bus, text="")
    assert asyncio.run(loop.tick()) == "empty_generation"
    assert _attention_surface_rows(bus) == []


# --- durable runs: kickoff via cortex, turn on request, outreach on completion --
# (docs/superpowers/specs/2026-09-06-durable-cognition-runs-from-cortex-design.md)


class _CortexBus(_FakeBus):
    """A bus whose cortex RPC answers `accepted` (or whatever `reply` says)."""

    def __init__(self, reply: dict | None = None, *, raise_on_rpc: bool = False) -> None:
        from orion.core.bus.codec import OrionCodec

        super().__init__()
        self.codec = OrionCodec()
        self.rpc_calls: list = []
        self.reply_payload = reply if reply is not None else {"status": "accepted"}
        self.raise_on_rpc = raise_on_rpc

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec=60.0):
        """Like the real bus: hands back the raw pubsub message whose `data`
        is an encoded envelope (the live bug was reading `payload` off it)."""
        from orion.core.bus.bus_schemas import BaseEnvelope

        self.rpc_calls.append((channel, envelope, reply_channel))
        if self.raise_on_rpc:
            raise RuntimeError("cortex down")
        out = BaseEnvelope(kind="cortex.orch.result", source=SOURCE, correlation_id=envelope.correlation_id, payload=self.reply_payload)
        return {"channel": reply_channel, "data": self.codec.encode(out)}


def test_durable_kickoff_hands_the_run_to_cortex_and_does_not_run_the_turn() -> None:
    from orion.schemas.durable_run import DurableRunRequestV1

    bus = _CortexBus()
    loop = _loop(bus, kickoff_via_cortex=True)
    calls = []
    original = loop._generate

    async def counting_generate(*a, **k):
        calls.append(a)
        return await original(*a, **k)

    loop._generate = counting_generate  # type: ignore[assignment]
    assert asyncio.run(loop.tick()) == "dispatched"
    assert calls == []  # the turn did NOT run in-process
    assert bus.journal == []  # and nothing was journaled here -- the runner owns the tail
    assert len(bus.rpc_calls) == 1
    channel, envelope, reply_channel = bus.rpc_calls[0]
    assert channel == loop.cortex_request_channel
    assert envelope.kind == "cortex.orch.request" and envelope.reply_to == reply_channel
    durable = envelope.payload["context"]["metadata"]["durable_run"]
    request = DurableRunRequestV1.model_validate(durable)
    assert request.workflow == "curiosity.investigate"
    assert request.brief.prompt and request.brief.session_id == "orion_curiosity"
    assert request.brief.material.approved_total >= 0
    # The slot is still recorded by Hub (scheduling stays here).
    assert bus.redis.values.get("orion:curiosity:last_investigation_at") is not None


def test_durable_kickoff_falls_back_to_the_direct_path_when_cortex_is_down() -> None:
    bus = _CortexBus(raise_on_rpc=True)
    loop = _loop(bus, kickoff_via_cortex=True)
    assert asyncio.run(loop.tick()) is None
    assert len(bus.journal) == 1  # ran in-process after the failed dispatch


def test_durable_kickoff_off_is_the_direct_path_exactly() -> None:
    bus = _CortexBus()
    loop = _loop(bus, kickoff_via_cortex=False)
    assert asyncio.run(loop.tick()) is None
    assert bus.rpc_calls == [] and len(bus.journal) == 1


def test_turn_request_runs_generate_and_replies_on_reply_to() -> None:
    from orion.core.bus.bus_schemas import BaseEnvelope
    from orion.schemas.durable_run import CURIOSITY_TURN_RESULT_KIND, CuriosityTurnResultV1

    bus = _CortexBus()
    loop = _loop(bus, kickoff_via_cortex=True, text="the finding")
    env = BaseEnvelope(
        kind="curiosity.turn.request.v1", source=SOURCE, reply_to="orion:curiosity:turn:reply:abc",
        payload={"run_id": "abc123def456", "correlation_id": "7dcc3944-29bb-5d8f-915f-90f4e6968d47", "prompt": "Pick something.", "timeout_sec": 3500.0, "attempt": 2},
    )
    msg = {"data": bus.codec.encode(env)}
    asyncio.run(loop._handle_turn_request(msg))
    replies = [(c, e) for c, e in bus.published if c == "orion:curiosity:turn:reply:abc"]
    assert len(replies) == 1
    reply = CuriosityTurnResultV1.model_validate(replies[0][1].payload)
    assert replies[0][1].kind == CURIOSITY_TURN_RESULT_KIND
    assert reply.ok is True and reply.text == "the finding" and reply.debug["harness_step_count"] == 14


def test_turn_request_with_no_text_replies_not_ok() -> None:
    from orion.core.bus.bus_schemas import BaseEnvelope
    from orion.schemas.durable_run import CuriosityTurnResultV1

    bus = _CortexBus()
    loop = _loop(bus, kickoff_via_cortex=True, text="")
    env = BaseEnvelope(kind="curiosity.turn.request.v1", source=SOURCE, reply_to="orion:curiosity:turn:reply:x",
                       payload={"run_id": "abc123def456", "correlation_id": "c", "prompt": "p", "timeout_sec": 10.0})
    asyncio.run(loop._handle_turn_request({"data": bus.codec.encode(env)}))
    reply = CuriosityTurnResultV1.model_validate([e for c, e in bus.published if c == "orion:curiosity:turn:reply:x"][0].payload)
    assert reply.ok is False and reply.error


def test_completed_run_state_with_reach_out_triggers_outreach_here() -> None:
    from orion.core.bus.bus_schemas import BaseEnvelope

    bus = _CortexBus()
    loop = _loop(bus, kickoff_via_cortex=True)
    seen = []

    async def fake_reach_out(*, outcome, finding_text, run_id, line=None, gpu_lease=None):
        seen.append((outcome.reach_out, outcome.reach_out_why, finding_text, run_id))
        return None

    loop._maybe_reach_out = fake_reach_out  # type: ignore[assignment]
    state = {"run_id": "abc123def456", "workflow": "curiosity.investigate", "thread_id": "abc123def456", "node": "finish",
             "status": "completed", "correlation_id": "c", "detail": {"reach_out": True, "reach_out_why": "worth it", "finding_text": "the finding"}}
    env = BaseEnvelope(kind="durable.run.state.v1", source=SOURCE, payload=state)
    asyncio.run(loop._handle_run_state({"data": bus.codec.encode(env)}))
    assert seen == [(True, "worth it", "the finding", "abc123def456")]
    # A non-terminal transition, or one without reach_out, is ignored.
    asyncio.run(loop._handle_run_state({"data": bus.codec.encode(BaseEnvelope(kind="durable.run.state.v1", source=SOURCE, payload={**state, "status": "running", "node": "journal"}))}))
    asyncio.run(loop._handle_run_state({"data": bus.codec.encode(BaseEnvelope(kind="durable.run.state.v1", source=SOURCE, payload={**state, "detail": {"reach_out": False}}))}))
    assert len(seen) == 1


def test_a_reissued_turn_request_joins_the_inflight_turn_instead_of_running_twice() -> None:
    """A runner restart mid-turn asks for the same run_id again; Hub must
    answer both from ONE harness turn (the first result would otherwise be
    orphaned and the run would cost two FCC turns)."""
    from orion.core.bus.bus_schemas import BaseEnvelope
    from orion.schemas.durable_run import CuriosityTurnResultV1

    bus = _CortexBus()
    loop = _loop(bus, kickoff_via_cortex=True, text="the finding")
    calls = []
    gate = asyncio.Event()

    async def slow_generate(prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None, session_id=None, resume_key=None):
        calls.append(correlation_id)
        await gate.wait()
        return "the finding", {"harness_step_count": 14, "elapsed_sec": 1.0}

    loop._generate = slow_generate  # type: ignore[assignment]

    def _env(reply_to: str, attempt: int) -> dict:
        env = BaseEnvelope(kind="curiosity.turn.request.v1", source=SOURCE, reply_to=reply_to,
                           payload={"run_id": "abc123def456", "correlation_id": "c", "prompt": "p", "timeout_sec": 10.0, "attempt": attempt})
        return {"data": bus.codec.encode(env)}

    async def scenario():
        t1 = asyncio.create_task(loop._handle_turn_request(_env("r1", 1)))
        await asyncio.sleep(0.01)
        t2 = asyncio.create_task(loop._handle_turn_request(_env("r2", 2)))
        await asyncio.sleep(0.01)
        gate.set()
        await asyncio.gather(t1, t2)
        # A third request after completion is served from the cache, still one turn.
        await loop._handle_turn_request(_env("r3", 3))

    asyncio.run(scenario())
    assert calls == ["c"]  # exactly one harness turn
    for ch in ("r1", "r2", "r3"):
        reply = CuriosityTurnResultV1.model_validate([e for c, e in bus.published if c == ch][0].payload)
        assert reply.ok and reply.text == "the finding"


def test_distinct_correlation_ids_under_one_run_id_are_two_real_turns_not_a_cache_collision() -> None:
    """Review finding, 2026-09-21: self_sense_eval sends FOUR turn requests
    under ONE run_id (one per question), each with its own correlation_id --
    breaking the "one turn per run_id" shape the cache/inflight key used to
    assume. Keying on bare run_id made question 2 silently receive
    question 1's cached answer, published=4/failed=0, no error anywhere.
    The fix keys on (run_id, correlation_id); this proves two DIFFERENT
    correlation_ids under the SAME run_id are two real, independent turns."""
    from orion.core.bus.bus_schemas import BaseEnvelope
    from orion.schemas.durable_run import CuriosityTurnResultV1

    bus = _CortexBus()
    loop = _loop(bus, kickoff_via_cortex=True)
    calls: list[tuple[str, str]] = []

    async def recording_generate(prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None, session_id=None, resume_key=None):
        calls.append((prompt, correlation_id))
        return f"answer for {prompt}", {"harness_step_count": 1, "elapsed_sec": 1.0}

    loop._generate = recording_generate  # type: ignore[assignment]

    def _env(reply_to: str, correlation_id: str, prompt: str) -> dict:
        env = BaseEnvelope(kind="curiosity.turn.request.v1", source=SOURCE, reply_to=reply_to,
                           payload={"run_id": "shared-run-id", "correlation_id": correlation_id, "prompt": prompt, "timeout_sec": 10.0, "attempt": 1})
        return {"data": bus.codec.encode(env)}

    asyncio.run(loop._handle_turn_request(_env("r1", "corr-q1", "question one")))
    asyncio.run(loop._handle_turn_request(_env("r2", "corr-q2", "question two")))

    # Two real turns ran, one per distinct correlation_id -- not one turn
    # whose result got served twice.
    assert calls == [("question one", "corr-q1"), ("question two", "corr-q2")]
    reply1 = CuriosityTurnResultV1.model_validate([e for c, e in bus.published if c == "r1"][0].payload)
    reply2 = CuriosityTurnResultV1.model_validate([e for c, e in bus.published if c == "r2"][0].payload)
    assert reply1.text == "answer for question one"
    assert reply2.text == "answer for question two"


def test_durable_turn_request_forwards_the_run_id_as_the_resume_key() -> None:
    """A retried durable turn must reach the governor under the SAME stable key
    (the run id), so a killed `claude` session is resumed, not restarted. The
    turn correlation id cannot be the key: it is fenced per lease generation."""
    from orion.core.bus.bus_schemas import BaseEnvelope

    bus = _CortexBus()
    loop = _loop(bus, kickoff_via_cortex=True)
    seen: list[str | None] = []

    async def recording_generate(prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None, session_id=None, resume_key=None):
        seen.append(resume_key)
        return "answer", {"harness_step_count": 1, "elapsed_sec": 1.0}

    loop._generate = recording_generate  # type: ignore[assignment]
    for attempt, corr in ((1, "corr-gen1"), (2, "corr-gen2")):
        env = BaseEnvelope(kind="curiosity.turn.request.v1", source=SOURCE, reply_to=f"r{attempt}",
                           payload={"run_id": "run-stable", "correlation_id": corr, "prompt": "p", "timeout_sec": 10.0, "attempt": attempt})
        asyncio.run(loop._handle_turn_request({"data": bus.codec.encode(env)}))
    assert len(seen) == 2 and seen[0] == seen[1] and seen[0].startswith("run-stable:")


def test_in_process_fallback_and_runner_rpc_share_one_turn() -> None:
    """Cortex was unreachable at dispatch time but the runner got the run
    anyway (or Hub misread the reply): the tick's in-process fallback and the
    runner's later RPC for the same run_id must be ONE harness turn."""
    from orion.core.bus.bus_schemas import BaseEnvelope
    from orion.schemas.durable_run import CuriosityTurnResultV1

    bus = _CortexBus(raise_on_rpc=True)
    loop = _loop(bus, kickoff_via_cortex=True, text="the finding")
    calls = []
    gate = asyncio.Event()

    async def slow_generate(prompt, correlation_id, source=None, require_lookup=True, parent_run_id=None, session_id=None, resume_key=None):
        calls.append(correlation_id)
        await gate.wait()
        return "the finding", {"harness_step_count": 14, "elapsed_sec": 1.0}

    loop._generate = slow_generate  # type: ignore[assignment]

    async def scenario():
        tick = asyncio.create_task(loop.tick())
        await asyncio.sleep(0.05)  # tick is inside its in-process fallback turn
        assert len(calls) == 1 and len(loop._turn_inflight) == 1
        # The inflight key is now "{run_id}:{correlation_id}" (review fix,
        # 2026-09-21 -- see _turn_result_for's docstring), not bare run_id;
        # strip the known correlation_id suffix to recover the real run_id.
        key = next(iter(loop._turn_inflight))
        assert key.endswith(f":{calls[0]}")
        run_id = key[: -(len(calls[0]) + 1)]
        env = BaseEnvelope(kind="curiosity.turn.request.v1", source=SOURCE, reply_to="r-runner",
                           payload={"run_id": run_id, "correlation_id": calls[0], "prompt": "p", "timeout_sec": 10.0, "attempt": 1})
        rpc = asyncio.create_task(loop._handle_turn_request({"data": bus.codec.encode(env)}))
        await asyncio.sleep(0.02)
        gate.set()
        await asyncio.gather(tick, rpc)

    asyncio.run(scenario())
    assert len(calls) == 1  # one turn served both the tick and the runner
    assert len(bus.journal) == 1
    reply = CuriosityTurnResultV1.model_validate([e for c, e in bus.published if c == "r-runner"][0].payload)
    assert reply.ok and reply.text == "the finding"


def test_actual_curiosity_run_id_reaches_reading_binding(monkeypatch):
    captured = {}
    async def turn(**kwargs):
        captured.update(kwargs)
        return [{"type": "final", "llm_response": "found", "harness_step_count": 9}]
    monkeypatch.setattr("orion.hub.turn_orchestrator.execute_unified_turn", turn)
    loop = _loop(_FakeBus(), text=None)
    loop._generate = CuriosityInvestigation._generate.__get__(loop)
    asyncio.run(loop._generate("prompt", "trace-id", parent_run_id="run-id"))
    assert captured["reading_context"] == "curiosity"
    assert captured["reading_parent_run_id"] == "run-id"
    assert captured["correlation_id"] == "trace-id"


@pytest.mark.parametrize("source", ["orion_day_letter", "consult_orion_turn:t2"])
def test_letter_and_consult_turns_are_not_framed_as_curiosity_runs(monkeypatch, source):
    """The day letter (Prime's end-of-day turn) and a consult reply ride the durable turn seam
    with a parent run id, but neither is a curiosity run: no curiosity reading framing."""
    from orion.schemas.orion_day import ORION_DAY_LETTER_SOURCE_TAG

    assert ORION_DAY_LETTER_SOURCE_TAG == "orion_day_letter"
    captured = {}

    async def turn(**kwargs):
        captured.update(kwargs)
        return [{"type": "final", "llm_response": "a letter", "harness_step_count": 9}]

    monkeypatch.setattr("orion.hub.turn_orchestrator.execute_unified_turn", turn)
    loop = _loop(_FakeBus(), text=None)
    loop._generate = CuriosityInvestigation._generate.__get__(loop)
    asyncio.run(loop._generate("prompt", "trace-id", parent_run_id="orion-day-2026-11-11-1", source=source))
    assert captured["reading_context"] is None
    assert captured["reading_parent_run_id"] is None


# --- energy stakes hold (ORION_ENERGY_STAKES_ENABLED) ------------------------

from orion.schemas.attention_schema import ATTENTION_SCHEMA_CHANNEL  # noqa: E402


def _energy_snapshot(pressure="over_forecast", age_sec=60.0) -> dict:
    return {
        "as_of": datetime.now(timezone.utc) - timedelta(seconds=age_sec), "pressure": pressure,
        "pressure_reason": "ratio=1.105", "projected_to_forecast_ratio": 1.105,
        "orion_projected_total_usd": 88.4, "forecast_total_usd": 80.0,
        "marginal_usd_per_kwh": 0.12, "importer_state": "healthy", "cycle_start": date(2026, 9, 11),
    }


def _energy_reader(snapshot, calls: list):
    async def read():
        calls.append(1)
        if isinstance(snapshot, Exception):
            raise snapshot
        return snapshot
    return read


def test_energy_flag_off_never_reads_the_snapshot() -> None:
    bus, calls = _FakeBus(), []
    loop = _loop(bus, energy_stakes_enabled=False, energy_stakes_reader=_energy_reader(_energy_snapshot(), calls))
    assert asyncio.run(loop.tick()) is None
    assert calls == []
    assert len(bus.journal) == 1


def test_energy_over_forecast_holds_and_leaves_an_attention_row() -> None:
    bus = _FakeBus()
    loop = _loop(bus, energy_stakes_enabled=True, energy_stakes_reader=_energy_reader(_energy_snapshot(), []))
    assert asyncio.run(loop.tick()) == "held_off:energy_stakes"
    assert bus.journal == []
    assert loop._done_today == 0
    rows = [e.payload for c, e in bus.published if c == ATTENTION_SCHEMA_CHANNEL]
    assert len(rows) == 1
    assert rows[0]["attention_reason"] == "held_off:energy_stakes"
    assert rows[0]["process"] == "curiosity"


def test_energy_hold_repeats_one_episode_with_a_deterministic_correlation(caplog) -> None:
    from uuid import NAMESPACE_URL, uuid5

    bus = _FakeBus()
    snaps = iter([_energy_snapshot(age_sec=600.0), _energy_snapshot(age_sec=60.0)])

    async def read():
        return next(snaps)

    loop = _loop(bus, energy_stakes_enabled=True, energy_stakes_reader=read)
    with caplog.at_level("INFO"):
        assert asyncio.run(loop.tick()) == "held_off:energy_stakes"
        assert asyncio.run(loop.tick()) == "held_off:energy_stakes"
    envs = [e for c, e in bus.published if c == ATTENTION_SCHEMA_CHANNEL]
    assert len(envs) == 2
    entry_id = "curiosity:held_off:energy_stakes:2026-09-11:over_forecast"
    corr = str(uuid5(NAMESPACE_URL, entry_id))
    for env in envs:
        assert env.payload["entry_id"] == entry_id
        assert env.payload["correlation_id"] == corr
        assert str(env.correlation_id) == corr
    blocked = [r.getMessage() for r in caplog.records if "reason=held_off:energy_stakes" in r.getMessage()]
    assert blocked and all(f"correlation_id={corr}" in m for m in blocked)


def test_energy_hold_never_blocks_a_forced_run() -> None:
    bus, calls = _FakeBus(), []
    loop = _loop(bus, energy_stakes_enabled=True, energy_stakes_reader=_energy_reader(_energy_snapshot(), calls))
    assert asyncio.run(loop.tick(force=True)) is None
    assert calls == []
    assert len(bus.journal) == 1


def test_energy_scheduling_block_wins_before_the_snapshot_is_read() -> None:
    bus, calls = _FakeBus(), []
    loop = _loop(
        bus, daily_cap=0, energy_stakes_enabled=True,
        energy_stakes_reader=_energy_reader(_energy_snapshot(), calls),
    )
    assert asyncio.run(loop.tick()) == "daily_cap"
    assert calls == []
    assert bus.published == []


@pytest.mark.parametrize(
    "snapshot",
    [_energy_snapshot("normal"), _energy_snapshot("unknown"), _energy_snapshot(age_sec=7200.0), None, RuntimeError("pg down")],
)
def test_energy_no_fresh_pressure_never_holds(snapshot) -> None:
    bus = _FakeBus()
    loop = _loop(bus, energy_stakes_enabled=True, energy_stakes_reader=_energy_reader(snapshot, []))
    assert asyncio.run(loop.tick()) is None
    assert len(bus.journal) == 1


def test_outreach_composition_recalls_about_the_finding_not_the_prompt() -> None:
    """PR #2423 review: the composition turn (OUTREACH_TAG) used to send the whole
    composition prompt as recall's search text. It now sends the finding it composes
    about, capped at RecallQueryV1's 1000 chars, whitespace collapsed."""
    outreach = _FakeOutreach()
    loop = _graph_loop(
        _FakeBus(), reader=_reach_out_reader(None),
        outreach_enabled=True, outreach_provider=lambda: outreach,
    )
    _juniper_asked(loop)
    seen: list = []

    async def _gen(prompt, correlation_id, **kw):
        seen.append((prompt, kw))
        return "worth saying", {"fcc_model_label": "M"}

    loop._generate = _gen  # type: ignore[assignment]
    finding = "The route node\n  has no edges.  " + "x" * 3000
    asyncio.run(
        loop._maybe_reach_out(
            outcome=_reach_out_outcome("run-q"), finding_text=finding, run_id="run-q", hop_notes=[],
        )
    )
    prompt, kw = seen[0]
    assert kw["retrieval_query"].startswith("The route node has no edges. xxx")
    assert len(kw["retrieval_query"]) == 1000
    assert kw["retrieval_query"] != prompt


def test_outreach_composition_with_no_finding_sends_no_query() -> None:
    outreach = _FakeOutreach()
    loop = _graph_loop(
        _FakeBus(), reader=_reach_out_reader(None),
        outreach_enabled=True, outreach_provider=lambda: outreach,
    )
    _juniper_asked(loop)
    seen: list = []

    async def _gen(prompt, correlation_id, **kw):
        seen.append(kw)
        return "worth saying", {}

    loop._generate = _gen  # type: ignore[assignment]
    asyncio.run(
        loop._maybe_reach_out(outcome=_reach_out_outcome("run-e"), finding_text="  ", run_id="run-e", hop_notes=[])
    )
    assert "retrieval_query" not in seen[0]


def test_turn_result_forwards_project_workdir_and_generate_puts_it_on_workspace() -> None:
    """intention.carry's folder reaches _generate, and _generate names it workspace for the harness."""
    from orion.schemas.durable_run import CuriosityTurnRequestV1

    folder = "/mnt/orion-fcc/projects/proj_abc"
    loop = _loop(object())
    req = CuriosityTurnRequestV1(
        run_id="run-proj", correlation_id="corr-proj", prompt="take the step",
        timeout_sec=30.0, source_tag="intention_carry:abcd", workdir=folder,
    )
    result = asyncio.run(loop._turn_result_for(req, hold_lock=False))
    assert result.ok and result.text == "found it"
    assert loop.seen_generate_kwargs["workdir"] == folder

    real = CuriosityInvestigation._generate
    seen: dict = {}

    async def _fake_turn(**kwargs):
        seen.update(kwargs)
        return [{"type": "final", "llm_response": "step done", "harness_step_count": 4}]

    loop2 = CuriosityInvestigation(
        enabled=True, tick_interval_sec=60.0, min_cooldown_sec=14400.0, daily_cap=3,
        timeout_sec=60.0, session_id="orion_curiosity", pool_provider=lambda: None, source_ref=SOURCE,
    )
    loop2._bus = object()

    async def _go():
        import orion.hub.turn_orchestrator as orch
        previous = orch.execute_unified_turn
        orch.execute_unified_turn = _fake_turn
        try:
            return await real(loop2, "take the step", "corr-proj", require_lookup=False, workdir=folder)
        finally:
            orch.execute_unified_turn = previous

    text, _debug = asyncio.run(_go())
    assert text == "step done"
    assert seen["workspace"] == folder
