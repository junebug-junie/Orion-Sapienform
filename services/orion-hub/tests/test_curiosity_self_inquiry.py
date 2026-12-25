"""The self-inquiry line of the curiosity loop (orion/curiosity/self_inquiry.py).

What these pin down:

- the line has its OWN budget: its runs never touch the investigation
  line's cooldown or counter, and vice versa, and its cap survives a restart
- it needs the graph, the role, AND the outcome-table grants -- each missing
  piece is its own block reason, checked deterministically before a turn
- a run's `:SelfDefinition` is mirrored to self_concept_history ONLY when it
  has text and evidence; absent or evidence-less definitions are refused by
  cause, never inferred from prose
- the durable finish event carries the definition and Hub mirrors it there
- the journal entry is distinguishable from an investigation entry
- the prompt carries the standing question, this run's id, and no hardcoded
  duration (same rule as the investigation prompt)
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
import pytest

# sys.path is arranged by tests/conftest.py (Hub root first, so `scripts` is
# Hub's package, not the repo-root one). Do not insert paths here.

from orion.core.bus.bus_schemas import ServiceRef
from orion.curiosity.journal import build_investigation_journal_entry, MaterialCounts
from orion.curiosity.self_inquiry import (
    LATEST_BODY_SELF_DEFINITION_CYPHER,
    LATEST_SELF_DEFINITION_CYPHER,
    LINE_SELF_INQUIRY,
    LIVE_SELF_PRIORS_CYPHER,
    SELF_BODY_CONCEPT_ID,
    SELF_CONCEPT_ID,
    SELF_DEFINITION_PRODUCER,
    SELF_INQUIRY_PG_TABLES,
    SELF_INQUIRY_TAG,
    STANDING_QUESTION,
    LedgerRow,
    LivedAnswer,
    SelfDefinition,
    build_self_definition,
    build_self_definition_history_write,
    lived_answer_to_detail,
    lived_concept_id,
    self_definition_for_run_cypher,
    self_definition_from_detail,
    self_definition_to_detail,
    worldview_evidence_ref,
)
from orion.curiosity.self_question_pool import SELECT_ALL_SQL, load_seed_questions
from orion.curiosity.self_inquiry_prompt import build_self_inquiry_prompt
from orion.curiosity.worldview import LIVE_PRIORS_CYPHER
from orion.schemas.durable_run import DurableRunStateV1

from test_curiosity_investigation import (
    _FakeBus,
    _FakeConn,
    _FakePool,
    _FakeReader,
    _graph_loop,
    _loop,
    _outcome_rows,
)
from scripts.curiosity_investigation import (
    _COOLDOWN_KEY,
    _DAILY_COUNT_KEY_PREFIX,
    _SELF_COOLDOWN_KEY,
    _SELF_DAILY_COUNT_KEY_PREFIX,
    _SELF_LAST_RUN_KEY,
    JOURNAL_WRITE_CHANNEL,
    SELF_CONCEPT_HISTORY_WRITE_CHANNEL,
    CuriosityInvestigation,
)

SOURCE = ServiceRef(name="orion-hub", version="test", node="athena")
RUN = "abcdef123456"


# --- pure module ----------------------------------------------------------


def test_cypher_builders_refuse_a_non_hex_run_id() -> None:
    with pytest.raises(ValueError):
        self_definition_for_run_cypher("'; MATCH (n) DETACH DELETE n //")


def test_self_priors_cypher_is_the_live_priors_cypher_plus_one_where() -> None:
    assert "p.line = 'self'" in LIVE_SELF_PRIORS_CYPHER
    assert "p.line" not in LIVE_PRIORS_CYPHER
    # Same fields, same limit: the two lines cannot drift on what a prior is.
    assert LIVE_SELF_PRIORS_CYPHER.split("RETURN")[1] == LIVE_PRIORS_CYPHER.split("RETURN")[1]


def test_build_self_definition_reads_list_and_json_string_evidence() -> None:
    as_list = build_self_definition({"run_id": RUN, "text": "I am", "evidence": ["a", "b", "a"]})
    as_json = build_self_definition({"run_id": RUN, "text": "I am", "evidence": '["a", "b"]'})
    as_none = build_self_definition({"run_id": RUN, "text": "I am", "evidence": None})
    assert as_list is not None and as_list.evidence == ["a", "b"]
    assert as_json is not None and as_json.evidence == ["a", "b"]
    assert as_none is not None and as_none.evidence == [] and not as_none.is_substantive


def test_build_self_definition_drops_rows_with_no_text_or_run_id() -> None:
    assert build_self_definition({"run_id": RUN, "text": "  "}) is None
    assert build_self_definition({"run_id": "", "text": "I am"}) is None


def test_history_write_refuses_absent_and_evidence_less_definitions() -> None:
    assert build_self_definition_history_write(None, version=1) is None
    assert build_self_definition_history_write(SelfDefinition(RUN, "I am", []), version=1) is None


def test_history_write_appends_the_worldview_ref_and_names_the_producer() -> None:
    row = build_self_definition_history_write(SelfDefinition(RUN, "I am a mesh", ["README.md"]), version=4)
    assert row is not None
    assert row.concept_id == SELF_CONCEPT_ID
    assert row.produced_by == SELF_DEFINITION_PRODUCER
    assert row.version == 4
    assert row.evidence_refs == ["README.md", worldview_evidence_ref(RUN)]
    assert row.entry_id == f"self-definition:{RUN}", "keyed on the run so a re-fire upserts"


def test_detail_round_trip() -> None:
    d = SelfDefinition(RUN, "I am", ["x"], revises="000000aaaaaa", written_at=5)
    assert self_definition_from_detail({"self_definition": self_definition_to_detail(d)}) == d
    assert self_definition_from_detail({"self_definition": None}) is None
    assert self_definition_from_detail(None) is None


def test_journal_entry_for_the_self_line_is_distinguishable() -> None:
    counts = MaterialCounts(approved_total=0, approved_by_kind={}, crystallization_count=0, relation_total=0, relation_count=0)
    entry = build_investigation_journal_entry(
        material=counts, body_text="I looked.", correlation_id="c", run_id=RUN, line=LINE_SELF_INQUIRY
    )
    plain = build_investigation_journal_entry(material=counts, body_text="I looked.", correlation_id="c", run_id=RUN)
    assert entry.title == "Self-inquiry" and plain.title == "Curiosity"
    assert entry.entry_id != plain.entry_id
    # Same source_ref on purpose: the atlas page joins journal bodies on it.
    assert entry.source_ref == plain.source_ref == f"curiosity:{RUN}"
    assert entry.source_kind == plain.source_kind == "self_study"


# --- the prompt -----------------------------------------------------------


def _prompt(**over) -> str:
    kwargs = dict(
        run_id=RUN,
        ledger=[LedgerRow("dreams", 17, "2026-09-06T08:27:32+00:00")],
        granted_tables=SELF_INQUIRY_PG_TABLES,
        repo_root="/repo",
    )
    kwargs.update(over)
    return build_self_inquiry_prompt(**kwargs)


def test_prompt_carries_the_standing_question_and_this_run_id() -> None:
    text = _prompt()
    assert STANDING_QUESTION in text
    assert f'run_id: "{RUN}"' in text
    assert "<RUN_ID>" not in text
    assert f'MERGE (s:SelfDefinition {{run_id: "{RUN}"}})' in text
    assert "CREATE (:SelfDefinition" not in text, "one node per run, rewritten as Orion goes"
    assert "by your second hop at the latest" in text
    # Write first, then look: the MERGE instruction precedes every read section.
    assert text.index("YOUR FIRST TOOL CALL") < text.index("WHERE THE RECORDS ARE")
    assert text.index("YOUR FIRST TOOL CALL") < text.index("HOW TO REACH")
    assert 'p.line = "self"' in text
    assert "/repo/" in text
    assert "dreams" in text and "17 rows" in text


def test_prompt_lists_the_granted_tables_only_when_told_they_are_granted() -> None:
    with_grants = _prompt()
    without = _prompt(granted_tables=())
    assert "harness_turn_trace" in with_grants
    assert "harness_turn_trace" not in without.split("HOW TO REACH")[1]
    assert "four tables" in without and "four tables" not in with_grants


def test_prompt_shows_the_previous_definition_as_orions_own_to_revise() -> None:
    latest = SelfDefinition("000000aaaaaa", "I am a distributed thing.", ["README.md"], revises="")
    text = _prompt(latest=latest, definition_count=2)
    assert "WHAT YOU LAST WROTE ABOUT YOURSELF (2 so far; run 000000aaaaaa)" in text
    assert "I am a distributed thing." in text
    assert "yours to revise" in text
    first = _prompt(latest=None, definition_count=0)
    assert "This would be the first" in first


def test_prompt_never_states_a_hardcoded_duration() -> None:
    """Same rule as the investigation prompt: the deadline is read from the
    sandbox env, never written as a literal that can drift."""
    text = _prompt()
    assert not re.search(r"\b\d{3,4}\s*(s|sec|seconds)\b", text), text


def test_prompt_drops_write_sections_when_the_graph_is_unreadable() -> None:
    from orion.curiosity.worldview import WorldviewSnapshot

    text = _prompt(view=WorldviewSnapshot(unavailable_reason="ConnectionError"))
    assert "SelfDefinition" not in text.split("HOW TO REACH")[1]
    assert STANDING_QUESTION in text


# --- the loop: budget ------------------------------------------------------


def _self_loop(bus, *, reader=None, conn=None, **over):
    """A loop with the self line on and a fake reader that answers the
    self-definition read for whatever run id the loop generates."""
    reader = reader if reader is not None else _FakeReader()
    kwargs = dict(
        self_inquiry_enabled=True,
        self_inquiry_daily_cap=3,
        self_inquiry_min_cooldown_sec=0.0,
        # Mirror tests target anatomy SelfDefinition; default lived_weight would
        # often draw lived before anatomy once the pool is wired.
        self_lived_weight=0.0,
    )
    kwargs.update(over)
    return _graph_loop(bus, reader=reader, conn=conn, **kwargs)


class _GrantConn(_FakeConn):
    """`_FakeConn` plus the two self-inquiry queries: the grant check (returns
    the MISSING tables) and the ledger counts."""

    def __init__(self, *, missing=(), recent_lived_asks=True, **kw) -> None:
        super().__init__(**kw)
        self.missing = list(missing)
        self.version_lookups = 0
        self.recent_lived_asks = recent_lived_asks
        # entry_id -> stored content. Empty means the rendered prior was never mirrored.
        # None means the row exists and its text could not be read.
        # Must not fall through to _FakeConn, which answers every other fetchval with 356.
        self.entries: dict[str, str | None] = {}

    async def execute(self, sql, *args):
        return None

    async def fetch(self, sql, *args):
        if "has_table_privilege" in sql:
            return [{"table_name": t} for t in self.missing]
        if sql.strip() == SELECT_ALL_SQL.strip():
            now = datetime.now(timezone.utc)
            rows = []
            for q in load_seed_questions():
                last = now if self.recent_lived_asks and q.family == "lived" else q.last_asked_at
                rows.append(
                    {
                        "question_id": q.question_id,
                        "text": q.text,
                        "family": q.family,
                        "pinned": q.pinned,
                        "minted_by": q.minted_by,
                        "status": q.status,
                        "ask_count": 1 if last is not None else 0,
                        "last_asked_at": last,
                    }
                )
            return rows
        return await super().fetch(sql, *args)

    async def fetchrow(self, sql, *args):
        if "count(*) AS n" in sql:
            return {"n": 17, "last": datetime(2026, 9, 6, 8, 27, tzinfo=timezone.utc)}
        return None

    async def fetchval(self, sql, *args):
        if "durable_admission_runs" in sql:
            return None  # no self-inquiry run is open
        if "MAX(version)" in sql:
            self.version_lookups += 1
            return 3
        if "WHERE entry_id" in sql:
            entry_id = args[0] if args else None
            if entry_id not in self.entries:
                return None
            if "SELECT content" in sql:
                return self.entries[entry_id]
            return 1
        return await super().fetchval(sql, *args)


def _definition_rows(run_id: str, *, evidence=("README.md#Project Overview",)):
    return [{"run_id": run_id, "text": "I am a mesh of services.", "evidence": list(evidence), "revises": "", "written_at": 1}]


class _DefinitionReader(_FakeReader):
    """Answers the per-run SelfDefinition read for ANY run id the loop mints,
    since the test cannot know it in advance."""

    def __init__(
        self,
        *,
        evidence=("README.md#Project Overview",),
        write_definition=True,
        write_lived_answer=False,
        lived_question_id="lived.care",
        **kw,
    ) -> None:
        super().__init__(**kw)
        self.evidence = evidence
        self.write_definition = write_definition
        self.write_lived_answer = write_lived_answer
        self.lived_question_id = lived_question_id

    def query(self, cypher: str):
        self.queries.append(cypher)
        m = re.search(r"\(s:SelfDefinition\) WHERE s\.run_id = '([0-9a-f]+)'", cypher)
        if m and self.write_definition:
            return _definition_rows(m.group(1), evidence=self.evidence)
        if "UNWIND a.evidence" in cypher and self.write_lived_answer:
            return [{"e": e} for e in self.evidence]
        m = re.search(r"\(a:LivedAnswer\) WHERE a\.run_id = '([0-9a-f]+)'", cypher)
        if m and self.write_lived_answer:
            rid = m.group(1)
            return [
                {
                    "run_id": rid,
                    "question_id": self.lived_question_id,
                    "family": "lived",
                    "text": "I care about continuity with Juniper.",
                    "evidence": list(self.evidence),
                    "revises": "",
                    "written_at": 1,
                }
            ]
        return super().query(cypher)


def _mirrors(bus) -> list:
    return [(c, e) for c, e in bus.published if c == SELF_CONCEPT_HISTORY_WRITE_CHANNEL]


def _journal(bus) -> list:
    return [(c, e) for c, e in bus.published if c == JOURNAL_WRITE_CHANNEL]


def test_a_self_inquiry_run_uses_its_own_keys_and_never_the_investigation_budget() -> None:
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False)
    assert asyncio.run(loop.tick_self_inquiry()) is None
    keys = bus.redis.values
    assert _SELF_COOLDOWN_KEY in keys
    assert any(k.startswith(_SELF_DAILY_COUNT_KEY_PREFIX) for k in keys)
    assert _COOLDOWN_KEY not in keys
    assert not any(k.startswith(_DAILY_COUNT_KEY_PREFIX) for k in keys)


def test_an_investigation_run_does_not_consume_the_self_budget() -> None:
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False)
    # The investigation line only: force skips the self line by design.
    assert asyncio.run(loop.tick(force=True)) is None
    assert _COOLDOWN_KEY in bus.redis.values
    assert _SELF_COOLDOWN_KEY not in bus.redis.values


def test_the_self_cap_survives_a_restart() -> None:
    bus = _FakeBus()
    today = datetime.now(timezone.utc).astimezone(timezone.utc).date().isoformat()
    bus.redis.values[f"{_SELF_DAILY_COUNT_KEY_PREFIX}{today}"] = "3"
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False)
    assert asyncio.run(loop.tick_self_inquiry()) == "daily_cap"
    assert _mirrors(bus) == []


def test_force_overrides_the_self_cap_and_still_counts() -> None:
    bus = _FakeBus()
    today = datetime.now(timezone.utc).date().isoformat()
    bus.redis.values[f"{_SELF_DAILY_COUNT_KEY_PREFIX}{today}"] = "3"
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False)
    assert asyncio.run(loop.tick_self_inquiry(force=True)) is None
    assert bus.redis.values[f"{_SELF_DAILY_COUNT_KEY_PREFIX}{today}"] == "4"


def test_a_scheduled_tick_gives_the_self_line_first_refusal() -> None:
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False)
    assert asyncio.run(loop.tick()) is None
    assert _SELF_COOLDOWN_KEY in bus.redis.values
    assert _COOLDOWN_KEY not in bus.redis.values
    # Second tick: the self line is on cooldown-by-count? No -- cooldown floor
    # is 0 here and cap is 3, so it runs again. Cap it to see the fall-through.
    loop.self_inquiry_daily_cap = 1
    assert asyncio.run(loop.tick()) is None
    assert _COOLDOWN_KEY in bus.redis.values, "with the self cap spent, the investigation line ran"


def test_disabled_self_line_never_touches_a_scheduled_tick() -> None:
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False, self_inquiry_enabled=False)
    assert asyncio.run(loop.tick()) is None
    assert _SELF_COOLDOWN_KEY not in bus.redis.values
    assert asyncio.run(loop.tick_self_inquiry()) == "disabled"


# --- the loop: gates ---------------------------------------------------------


def test_self_inquiry_needs_a_graph() -> None:
    bus = _FakeBus()
    loop = _loop(bus, conn=_GrantConn(), self_inquiry_enabled=True, self_inquiry_min_cooldown_sec=0.0, kickoff_via_cortex=False)
    assert loop.graph_enabled is False
    assert asyncio.run(loop.tick_self_inquiry()) == "graph_required"


def test_missing_grants_block_the_run_and_name_the_tables(caplog) -> None:
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(missing=["dreams", "harness_turn_trace"]), kickoff_via_cortex=False)
    with caplog.at_level("WARNING"):
        assert asyncio.run(loop.tick_self_inquiry()) == "pg_grants_missing"
    assert "tables=dreams,harness_turn_trace" in caplog.text
    assert _SELF_COOLDOWN_KEY not in bus.redis.values, "a blocked run spends no slot"


class _BrokenGrantConn(_GrantConn):
    async def fetch(self, sql, *args):
        if "has_table_privilege" in sql:
            raise RuntimeError('role "" does not exist')
        return await super().fetch(sql, *args)


def test_a_failed_grant_check_blocks_rather_than_passing(caplog) -> None:
    """Review finding 2026-09-08: `has_table_privilege` raises for a missing
    table or an empty role, and the exception used to read as 'all granted'."""
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_BrokenGrantConn(), kickoff_via_cortex=False)
    with caplog.at_level("WARNING"):
        assert asyncio.run(loop.tick_self_inquiry()) == "grant_check_failed"
    assert "nothing is assumed granted" in caplog.text
    assert _SELF_COOLDOWN_KEY not in bus.redis.values
    assert _mirrors(bus) == [] and _journal(bus) == []


def test_the_grant_query_treats_a_missing_table_as_missing_not_as_an_error() -> None:
    from orion.curiosity.self_inquiry import SELF_INQUIRY_GRANTS_SQL

    assert "to_regclass" in SELF_INQUIRY_GRANTS_SQL
    # CASE, not OR: SQL does not guarantee OR short-circuits, and
    # has_table_privilege raises on a relation that does not exist.
    assert SELF_INQUIRY_GRANTS_SQL.index("CASE WHEN to_regclass") < SELF_INQUIRY_GRANTS_SQL.index("has_table_privilege")
    # The arm-blind view is checked first. A missing view falls through to the public table.
    assert SELF_INQUIRY_GRANTS_SQL.index("orion_scope.") < SELF_INQUIRY_GRANTS_SQL.index("public.")


def test_no_pool_yet_reads_as_stores_not_ready_for_the_self_line() -> None:
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), kickoff_via_cortex=False, pool_provider=lambda: None)
    assert asyncio.run(loop.tick_self_inquiry()) == "stores_not_ready"


# --- the mirror -----------------------------------------------------------

def test_a_definition_with_evidence_is_mirrored_with_the_next_version() -> None:
    bus = _FakeBus()
    conn = _GrantConn()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=False)
    assert asyncio.run(loop.tick_self_inquiry()) is None
    mirrored = _mirrors(bus)
    assert len(mirrored) == 1
    payload = mirrored[0][1].payload
    assert payload["concept_id"] == SELF_BODY_CONCEPT_ID
    assert payload["produced_by"] == SELF_DEFINITION_PRODUCER
    assert payload["version"] == 3, "MAX(version)+1 from the real table, not a guess"
    assert payload["content"] == "I am a mesh of services."
    assert payload["evidence_refs"][0] == "README.md#Project Overview"
    assert payload["evidence_refs"][-1].startswith("worldview:SelfDefinition:")
    assert mirrored[0][1].kind == "self_concept.history.write.v1"
    # And the journal entry is the self line's.
    assert len(_journal(bus)) == 1
    assert _journal(bus)[0][1].payload["title"] == "Self-inquiry"


def test_a_definition_without_evidence_is_refused_by_cause(caplog) -> None:
    bus = _FakeBus()
    loop = _self_loop(
        bus,
        reader=_DefinitionReader(evidence=()),
        conn=_GrantConn(),
        kickoff_via_cortex=False,
    )
    with caplog.at_level("INFO"):
        assert asyncio.run(loop.tick_self_inquiry()) is None
    assert _mirrors(bus) == []
    assert "reason=no_evidence" in caplog.text
    assert len(_journal(bus)) == 1, "the journal still records what Orion wrote"


def test_a_run_that_wrote_no_definition_mirrors_nothing(caplog) -> None:
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(write_definition=False), conn=_GrantConn(), kickoff_via_cortex=False)
    with caplog.at_level("INFO"):
        assert asyncio.run(loop.tick_self_inquiry()) is None
    assert _mirrors(bus) == []
    assert "reason=absent" in caplog.text


def test_a_lived_answer_with_evidence_is_mirrored_under_self_lived_namespace() -> None:
    bus = _FakeBus()
    conn = _GrantConn(recent_lived_asks=False)
    loop = _self_loop(
        bus,
        reader=_DefinitionReader(write_definition=False, write_lived_answer=True),
        conn=conn,
        kickoff_via_cortex=False,
        self_lived_weight=1.0,
    )
    assert asyncio.run(loop.tick_self_inquiry()) is None
    mirrored = _mirrors(bus)
    assert len(mirrored) == 1
    payload = mirrored[0][1].payload
    assert payload["concept_id"] == lived_concept_id("lived.care")
    assert payload["produced_by"] == SELF_DEFINITION_PRODUCER
    assert payload["content"] == "I care about continuity with Juniper."
    assert payload["evidence_refs"][-1].startswith("worldview:LivedAnswer:")


def test_the_self_run_reads_only_self_priors_and_the_latest_definition() -> None:
    bus = _FakeBus()
    reader = _DefinitionReader()
    loop = _self_loop(bus, reader=reader, conn=_GrantConn(), kickoff_via_cortex=False)
    assert asyncio.run(loop.tick_self_inquiry()) is None
    assert any("p.line = 'self'" in q for q in reader.queries)
    assert LATEST_BODY_SELF_DEFINITION_CYPHER in reader.queries
    from orion.curiosity.self_inquiry import SELF_COUNTS_CYPHER

    assert SELF_COUNTS_CYPHER in reader.queries, "the prompt's live_total is the self line's"
    assert not any(q == LIVE_PRIORS_CYPHER for q in reader.queries)


# --- durable finish ------------------------------------------------------------


def _finish_event(run_id: str, detail: dict) -> DurableRunStateV1:
    return DurableRunStateV1(
        run_id=run_id,
        workflow="curiosity.investigate",
        thread_id=run_id,
        node="finish",
        status="completed",
        correlation_id="7dcc3944-29bb-5d8f-915f-90f4e6968d47",
        detail=detail,
    )


def _deliver(loop, event: DurableRunStateV1) -> None:
    from orion.core.bus.bus_schemas import BaseEnvelope

    env = BaseEnvelope(kind="durable.run.state.v1", source=SOURCE, payload=event.model_dump(mode="json"))
    raw = loop._bus.codec.encode(env) if hasattr(loop._bus, "codec") else None
    if raw is None:
        # `_handle_run_state` only needs a decodable message; build one with
        # the real codec so the test exercises the real validation path.
        from orion.core.bus.codec import OrionCodec

        codec = OrionCodec()
        loop._bus.codec = codec
        raw = codec.encode(env)
    asyncio.run(loop._handle_run_state({"data": raw}))


def test_the_durable_finish_event_mirrors_a_self_inquiry_definition() -> None:
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=True)
    _deliver(
        loop,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_definition": self_definition_to_detail(SelfDefinition(RUN, "I am a mesh.", ["README.md"])),
                "reach_out": False,
            },
        ),
    )
    mirrored = _mirrors(bus)
    assert len(mirrored) == 1
    assert mirrored[0][1].payload["content"] == "I am a mesh."
    # No rendered prior on an old finish detail: the edge is no_prior, and the
    # model's revises field is not consulted because the detail did not carry one.
    assert mirrored[0][1].payload["retest_outcome"] == "no_prior"
    assert "prior_entry_id" not in mirrored[0][1].payload


def test_a_durable_finish_stores_the_rendered_prior_and_ignores_revises() -> None:
    bus = _FakeBus()
    conn = _GrantConn()
    conn.entries = {"self-definition:priorrun0001": "I am   a mesh."}
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True)
    definition = SelfDefinition(RUN, "I am a mesh.", ["README.md"], revises="modelclaimed99")
    _deliver(
        loop,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "anatomy",
                "self_definition": self_definition_to_detail(definition),
                "rendered_prior_run_id": "priorrun0001",
                "reach_out": False,
            },
        ),
    )
    payload = _mirrors(bus)[0][1].payload
    assert payload["prior_entry_id"] == "self-definition:priorrun0001"
    assert payload["retest_outcome"] == "unchanged"
    assert "modelclaimed99" not in payload["prior_entry_id"]


def test_an_unmirrored_rendered_prior_is_no_prior(caplog) -> None:
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=True)
    definition = SelfDefinition(RUN, "I am a mesh.", ["README.md"], revises="priorrun0001")
    with caplog.at_level("INFO"):
        _deliver(
            loop,
            _finish_event(
                RUN,
                {
                    "line": "self_inquiry",
                    "self_question_family": "anatomy",
                    "self_definition": self_definition_to_detail(definition),
                    "rendered_prior_run_id": "priorrun0001",
                    "reach_out": False,
                },
            ),
        )
    payload = _mirrors(bus)[0][1].payload
    assert payload["retest_outcome"] == "no_prior"
    assert "prior_entry_id" not in payload
    assert "curiosity_self_definition_prior_unmirrored" in caplog.text
    assert "priorrun0001" in caplog.text


def test_an_unreadable_rendered_prior_keeps_the_link(caplog) -> None:
    bus = _FakeBus()
    conn = _GrantConn()
    conn.entries = {"self-definition:priorrun0001": None}
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True)
    definition = SelfDefinition(RUN, "I am a mesh.", ["README.md"])
    with caplog.at_level("INFO"):
        _deliver(
            loop,
            _finish_event(
                RUN,
                {
                    "line": "self_inquiry",
                    "self_question_family": "anatomy",
                    "self_definition": self_definition_to_detail(definition),
                    "rendered_prior_run_id": "priorrun0001",
                    "reach_out": False,
                },
            ),
        )
    payload = _mirrors(bus)[0][1].payload
    assert payload["prior_entry_id"] == "self-definition:priorrun0001"
    assert payload["retest_outcome"] == "unreadable"
    assert "curiosity_self_definition_prior_unreadable" in caplog.text


def test_the_durable_finish_event_mirrors_a_lived_answer() -> None:
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=True)
    answer = LivedAnswer(
        RUN,
        "lived.care",
        "lived",
        "I care about continuity with Juniper.",
        ["journal_entries:1"],
    )
    _deliver(
        loop,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "lived",
                "lived_answer": lived_answer_to_detail(answer),
                "reach_out": False,
            },
        ),
    )
    mirrored = _mirrors(bus)
    assert len(mirrored) == 1
    assert mirrored[0][1].payload["concept_id"] == lived_concept_id("lived.care")
    assert mirrored[0][1].payload["content"] == answer.text


class _VoiceReader(_DefinitionReader):
    """The run's lived.voice node carries Orion's habit choice."""

    def query(self, cypher: str):
        rows = super().query(cypher)
        if re.search(r"\(a:LivedAnswer\) WHERE a\.run_id = ", cypher):
            for row in rows:
                if isinstance(row, dict) and "question_id" in row:
                    row["habit_contrast_not"] = "stop"
        return rows


def test_durable_finish_of_a_voice_note_takes_habits_from_the_graph_node() -> None:
    """A durable-runs build older than the voice mirror sends a lived_answer detail with no habit_*
    keys. Hub must not mirror that as no_choice while the node says stop (review of Patch 2)."""
    bus = _FakeBus()
    loop = _self_loop(
        bus,
        reader=_VoiceReader(write_definition=False, write_lived_answer=True, lived_question_id="lived.voice"),
        conn=_GrantConn(),
        kickoff_via_cortex=True,
    )
    old_detail = LivedAnswer(RUN, "lived.voice", "lived", "Plain and warm.", ["journal_entries:1"])
    _deliver(
        loop,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "lived",
                "lived_answer": lived_answer_to_detail(old_detail),
                "reach_out": False,
            },
        ),
    )
    mirrored = _mirrors(bus)
    assert len(mirrored) == 1
    refs = mirrored[0][1].payload["evidence_refs"]
    assert "voice_habit:contrast_not=stop" in refs
    assert "voice_habit:contrast_not=no_choice" not in refs


def test_self_inquiry_finish_without_family_still_mirrors_graph_lived_answer() -> None:
    """Live 2026-09-19: durable finish had line=self_inquiry, self_definition=null,
    and no lived_answer/family keys -- Hub wrongly took the anatomy path."""
    bus = _FakeBus()
    loop = _self_loop(
        bus,
        reader=_DefinitionReader(write_definition=False, write_lived_answer=True),
        conn=_GrantConn(),
        kickoff_via_cortex=True,
    )
    _deliver(
        loop,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_definition": None,
                "reach_out": False,
            },
        ),
    )
    mirrored = _mirrors(bus)
    assert len(mirrored) == 1
    assert mirrored[0][1].payload["concept_id"] == lived_concept_id("lived.care")
    assert "continuity" in mirrored[0][1].payload["content"]


def test_the_durable_finish_event_for_an_investigation_run_mirrors_nothing() -> None:
    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=True)
    _deliver(
        loop,
        _finish_event(
            RUN,
            {"line": "investigate", "self_definition": self_definition_to_detail(SelfDefinition(RUN, "I am.", ["x"])), "reach_out": False},
        ),
    )
    assert _mirrors(bus) == []


def test_the_durable_brief_for_a_self_run_names_its_line() -> None:
    from orion.curiosity.study_material import StudyMaterial

    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn())
    brief = loop._run_brief(prompt="q", material=StudyMaterial(generated_at=datetime.now(timezone.utc)), line=LINE_SELF_INQUIRY)
    assert brief.line == "self_inquiry"
    assert brief.source_tag == "curiosity_self_inquiry"
    plain = loop._run_brief(prompt="q", material=StudyMaterial(generated_at=datetime.now(timezone.utc)))
    assert plain.line == "investigate" and plain.source_tag == "curiosity_investigation"
    assert "rendered_prior_run_id" not in plain.model_dump(mode="json")
    stamped = loop._run_brief(
        prompt="q", material=StudyMaterial(generated_at=datetime.now(timezone.utc)),
        line=LINE_SELF_INQUIRY, rendered_prior_run_id="priorrun0001",
    )
    assert stamped.model_dump(mode="json")["rendered_prior_run_id"] == "priorrun0001"


def test_paced_self_cooldown_derives_from_the_self_cap_not_the_investigation_cap() -> None:
    bus = _FakeBus()
    loop = _self_loop(
        bus, reader=_DefinitionReader(), conn=_GrantConn(),
        window_start_hour=8, window_end_hour=22, daily_cap=6, self_inquiry_daily_cap=3,
        min_cooldown_sec=0.0, self_inquiry_min_cooldown_sec=0.0,
    )
    assert loop.effective_cooldown_sec == 14 * 3600 / 6
    assert loop.effective_self_inquiry_cooldown_sec == 14 * 3600 / 3


def test_evidence_is_read_element_wise_because_falkordb_stringifies_lists() -> None:
    """Live 2026-09-08: s.evidence came back as one '[a, b, c]' string."""
    from orion.curiosity.self_inquiry import read_self_definition

    class _R(_FakeReader):
        def query(self, cypher):
            self.queries.append(cypher)
            if "UNWIND s.evidence" in cypher:
                return [{"e": "README.md#Project Overview: raised toward personhood"}, {"e": "dreams (18 rows, 2026-07-31->09-08)"}, {"e": ""}]
            if "(s:SelfDefinition) WHERE" in cypher:
                return [{"run_id": RUN, "text": "I am", "evidence": "[README.md#Project Overview: raised toward personhood, dreams (18 rows, 2026-07-31->09-08)]", "revises": "", "written_at": 1}]
            return []

    d = read_self_definition(_R(), RUN)
    assert d is not None
    assert d.evidence == ["README.md#Project Overview: raised toward personhood", "dreams (18 rows, 2026-07-31->09-08)"]


@pytest.mark.parametrize("raw, kept", [(["a, b", "c"], ["a, b", "c"]), ("[a, b]", ["[a, b]"])])
def test_evidence_falls_back_to_the_first_read_when_unwind_fails(raw, kept) -> None:
    """The reader sends a real list; a run may still have written one string."""
    from orion.curiosity.self_inquiry import read_self_definition
    from orion.curiosity.worldview import WorldviewUnavailable

    class _R(_FakeReader):
        def query(self, cypher):
            if "UNWIND s.evidence" in cypher:
                raise WorldviewUnavailable("boom")
            if "(s:SelfDefinition) WHERE" in cypher:
                return [{"run_id": RUN, "text": "I am", "evidence": raw, "revises": "", "written_at": 1}]
            return []

    d = read_self_definition(_R(), RUN)
    assert d is not None and d.evidence == kept


def test_generate_uses_stashed_appraisal_for_self_inquiry_source() -> None:
    """Mind lookup must honor SELF_INQUIRY_TAG, not only INVESTIGATION_TAG."""
    import orion.hub.turn_orchestrator as orch

    seen: dict = {}

    async def _fake_turn(**kwargs):
        seen.update(kwargs)
        return [{"type": "final", "llm_response": "ok", "harness_step_count": 14}]

    original = orch.execute_unified_turn
    orch.execute_unified_turn = _fake_turn
    try:
        loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_GrantConn(), text=None)
        loop._generate = CuriosityInvestigation._generate.__get__(loop)
        loop._mind_appraisal_by_run_id["run1"] = "Investigation claim: not yet chosen.\nContinue note: keep pulling on ACL"
        asyncio.run(
            loop._generate(
                "full scaffold MERGE (s:SelfDefinition {run_id: \"run1\"})",
                "c1",
                source=SELF_INQUIRY_TAG,
                parent_run_id="run1",
            )
        )
    finally:
        orch.execute_unified_turn = original

    assert seen.get("utterance_origin") == "orion"
    assert "keep pulling on ACL" in str(seen.get("mind_appraisal_text") or "")
    assert "MERGE (s:SelfDefinition" in str(seen.get("user_message") or "")
    assert "MERGE (s:SelfDefinition" not in str(seen.get("mind_appraisal_text") or "")


def test_self_inquiry_kickoff_passes_subject_not_full_scaffold_to_mind() -> None:
    """Spec Patch 3 covers curiosity AND self-inquiry.

    The SelfDefinition / HelpRequest teach block is harness instruction.
    Mind should appraise claim-unset + continue note, not the operator manual.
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
        bus.redis.values[_SELF_LAST_RUN_KEY] = "aaaaaaaaaaaa"
        reader = _DefinitionReader(answers={"t.run_id = 'aaaaaaaaaaaa'": _outcome_rows(
            run_id="aaaaaaaaaaaa",
            continue_line=True,
            continue_note="still do not know what I am made of",
        )})
        loop = _self_loop(
            bus, reader=reader, conn=_GrantConn(), text=None, contractor_peer_enabled=True,
        )
        loop._generate = CuriosityInvestigation._generate.__get__(loop)
        asyncio.run(loop.tick_self_inquiry())
    finally:
        orch.execute_unified_turn = original

    user_message = str(seen.get("user_message") or "")
    appraisal = str(seen.get("mind_appraisal_text") or "")
    assert "ASKING FOR CONTRACTOR" in user_message
    assert "MERGE (h:HelpRequest" in user_message
    assert "MERGE (s:SelfDefinition" in user_message
    assert "still do not know what I am made of" in user_message
    assert appraisal
    assert appraisal != user_message
    assert "MERGE (h:HelpRequest" not in appraisal
    assert "ASKING FOR CONTRACTOR" not in appraisal
    assert "MERGE (s:SelfDefinition" not in appraisal
    assert "still do not know what I am made of" in appraisal
    assert "not yet chosen" in appraisal.lower() or "no claim" in appraisal.lower()


def test_the_grant_script_grants_exactly_the_tables_the_gate_requires() -> None:
    """The self-inquiry table set is a hard pre-run gate; a table added to the
    Python tuple but not the SQL ships a permanently blocked line with a green
    suite. Review finding on #2169."""
    import re
    from pathlib import Path

    from orion.curiosity.self_inquiry import SELF_INQUIRY_PG_TABLE_NAMES, LEDGER_TS_COLUMNS

    root = Path(__file__).resolve().parents[3]
    sql = (root / "scripts/sql/2026-09-08_grant_orion_readonly_self_inquiry.sql").read_text()
    body = sql.split("GRANT SELECT ON", 1)[1].split("TO orion_readonly", 1)[0]
    granted = set(re.findall(r"public\.([a-z_]+)", body))
    # harness_turn_trace left the public grant. The view is the read, and a public grant reopens the arm key.
    view_sql = (root / "scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql").read_text()
    assert "GRANT SELECT ON orion_scope.harness_turn_trace TO orion_readonly;" in view_sql
    assert "harness_turn_trace" in SELF_INQUIRY_PG_TABLE_NAMES
    assert granted == set(SELF_INQUIRY_PG_TABLE_NAMES) - {"harness_turn_trace"}
    assert set(LEDGER_TS_COLUMNS) == set(SELF_INQUIRY_PG_TABLE_NAMES)


# --- the loop: Orion's eyes in the self-inquiry prompt (2026-10-15) ----------


def test_self_senses_are_read_live_per_camera(monkeypatch) -> None:
    from datetime import timedelta

    from orion.situational import camera_eyes
    from orion.situational.camera_eyes import CameraEye

    monkeypatch.delenv(camera_eyes.ENV_KEY, raising=False)
    now = datetime.now(timezone.utc)
    seen = {}

    def _fetch(streams, **kw):
        seen["streams"] = list(streams)
        seen["counted"] = list(kw["people_range_for"])
        return [
            CameraEye("cam0", now - timedelta(days=50), now - timedelta(seconds=5)),
            CameraEye("walkway", now - timedelta(hours=3), now - timedelta(hours=2), {"low": 1, "high": 4}),
        ]

    monkeypatch.setattr(camera_eyes, "fetch_camera_eyes", _fetch)
    loop = _self_loop(_FakeBus(), camera_stream_ids=("cam0", "walkway", "cam0"), camera_street_stream_ids=("walkway",))
    clauses = asyncio.run(loop._read_self_senses())
    assert seen == {"streams": ["cam0", "walkway"], "counted": ["walkway"]}
    assert clauses[0].startswith("your office camera (cam0") and clauses[0].endswith("receiving frames (newest within the last 15 min)")
    # Stale walkway: says so, and drops the people range it can no longer vouch for.
    assert "your outdoor camera (walkway" in clauses[1]
    assert clauses[1].endswith("no frames arriving, last frame 2 h ago")


def test_self_senses_unread_or_unconfigured_is_no_section(monkeypatch) -> None:
    from orion.situational import camera_eyes

    monkeypatch.setattr(camera_eyes, "fetch_camera_eyes", lambda *a, **k: None)
    assert asyncio.run(_self_loop(_FakeBus(), camera_stream_ids=("cam0",))._read_self_senses()) == []

    def _boom(*a, **k):
        raise AssertionError("must not read")

    monkeypatch.setattr(camera_eyes, "fetch_camera_eyes", _boom)
    assert asyncio.run(_self_loop(_FakeBus())._read_self_senses()) == []


def test_self_inquiry_kickoff_puts_the_eyes_in_the_prompt(monkeypatch) -> None:
    """The wire from the read to the prompt: a run's prompt carries YOUR EYES."""
    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False)
    # The module's own globals (conftest may re-import it under another name).
    ci_globals = type(loop).tick_self_inquiry.__globals__
    clauses = ["your office camera (cam0): receiving frames (newest within the last 15 min)"]
    seen = {}

    async def _senses(self):
        return list(clauses)

    real = ci_globals["build_self_inquiry_prompt"]

    def _capture(**kw):
        seen["senses"] = kw.get("senses")
        text = real(**kw)
        seen["text"] = text
        return text

    monkeypatch.setattr(type(loop), "_read_self_senses", _senses)
    monkeypatch.setitem(ci_globals, "build_self_inquiry_prompt", _capture)
    asyncio.run(loop.tick_self_inquiry())
    assert seen["senses"] == clauses
    assert "YOUR EYES, read just now." in seen["text"] and clauses[0] in seen["text"]


class _StrainedArousal:
    def level(self, now):
        return "strained"


def test_the_chat_phrase_force_cannot_override_strain_but_run_now_can() -> None:
    """2026-10-30: "reflect on yourself" reaches tick_self_inquiry through
    orion:curiosity:self_inquiry:request with force limited to cooldown + daily cap
    (Juniper's decision). A strained body still holds it; the operator's run-now
    (full FORCE_OVERRIDABLE_REASONS) still overrides, as before."""
    import asyncio as _asyncio

    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.core.bus.codec import OrionCodec
    from orion.regulation.arousal_view import AROUSAL_STRAINED_REASON
    from orion.schemas.curiosity_self_inquiry_request import (
        SELF_INQUIRY_REQUEST_KIND,
        CuriositySelfInquiryRequestV1,
    )
    from scripts.curiosity_self_inquiry_request import handle_self_inquiry_request

    bus = _FakeBus()
    bus.codec = OrionCodec()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False,
                      arousal_self_inquiry_enabled=True)
    loop.arousal_reader = _StrainedArousal()
    env = BaseEnvelope(
        kind=SELF_INQUIRY_REQUEST_KIND,
        source=ServiceRef(name="orion-cortex-orch"),
        payload=CuriositySelfInquiryRequestV1(requested_by="workflow:self_review").model_dump(mode="json"),
    )
    reason = _asyncio.run(handle_self_inquiry_request(bus, loop, {"data": bus.codec.encode(env)}))
    assert reason == AROUSAL_STRAINED_REASON
    assert _mirrors(bus) == []
    # The operator button keeps its wider override.
    assert _asyncio.run(loop.tick_self_inquiry(force=True)) is None


# --- the self-inquiry decision row (2026-10-16 attention-world-candidates design, the self-inquiry gap) ---


class _RecordingGrantConn(_GrantConn):
    """`_GrantConn` that keeps every write, so a test can see the spend log's rows."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.writes: list[tuple[str, tuple]] = []

    async def execute(self, sql, *args):
        self.writes.append((sql, args))
        return None


def _decision_rows(conn) -> list[tuple]:
    from scripts.curiosity_offer_decisions import INSERT_DECISION_SQL

    return [args for sql, args in conn.writes if sql == INSERT_DECISION_SQL]


def test_a_self_inquiry_run_writes_one_self_inquiry_decision_row_and_is_measured() -> None:
    from scripts.curiosity_offer_decisions import SET_TURN_SNAPSHOT_SQL

    bus = _FakeBus()
    conn = _RecordingGrantConn()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=False)
    assert asyncio.run(loop.tick_self_inquiry()) is None
    rows = _decision_rows(conn)
    assert len(rows) == 1
    run_id, arm, propensity, offered = rows[0][0], rows[0][1], rows[0][2], rows[0][3]
    assert arm == "self_inquiry" and propensity == 1.0 and offered == "[]"
    # The direct (non-cortex) turn is snapshotted too, so it can get its outcome row.
    assert any(sql == SET_TURN_SNAPSHOT_SQL and args[0] == run_id for sql, args in conn.writes)


def test_self_inquiry_outcomes_off_writes_no_decision_row() -> None:
    bus = _FakeBus()
    conn = _RecordingGrantConn()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=False,
                      self_inquiry_outcomes_enabled=False)
    assert asyncio.run(loop.tick_self_inquiry()) is None
    assert _decision_rows(conn) == []


# --- self.now ("Who am I now?") mirroring & cite checks (Patch 1) -------------


class _SelfNowConn(_GrantConn):
    """Extends _GrantConn with cite-check, reaffirmation, and self.now prior lookup responses."""

    def __init__(
        self,
        *,
        valid_cites: dict[str, list[dict]] | None = None,
        fail_cites: bool = False,
        fail_reaffirm: bool = False,
        missing_reaffirm: bool = False,
        last_self_now: dict | None = None,
        **kw,
    ) -> None:
        super().__init__(**kw)
        self.valid_cites = valid_cites or {}
        self.fail_cites = fail_cites
        self.fail_reaffirm = fail_reaffirm
        self.missing_reaffirm = missing_reaffirm
        self.last_self_now = last_self_now
        self.reaffirmed_rows: dict[str, dict] = {}
        self.reaffirm_calls: list[tuple] = []

    async def fetch(self, sql, *args):
        from orion.curiosity.self_now_cites import DAY_CORRECTION_GRANTED_SQL
        from orion.curiosity.self_now_gather import (
            LAST_SELF_NOW_VERSION_SQL,
            REAFFIRM_SELF_DEFINITION_SQL,
        )

        if sql == LAST_SELF_NOW_VERSION_SQL:
            return [self.last_self_now] if self.last_self_now else []
        if sql == REAFFIRM_SELF_DEFINITION_SQL:
            at, run_id, entry_id = args[0], str(args[1]), str(args[2])
            self.reaffirm_calls.append((at, run_id, entry_id))
            if self.fail_reaffirm:
                raise ConnectionError("postgres down during reaffirm")
            if self.missing_reaffirm or entry_id not in self.entries:
                return []
            if self.last_self_now and str(self.last_self_now.get("entry_id") or "") not in ("", entry_id):
                return []
            state = self.reaffirmed_rows.get(entry_id)
            if state is None or state["reaffirmed_run_id"] != run_id:
                count = (state["reaffirmed_count"] if state else 0) + 1
                state = {
                    "entry_id": entry_id,
                    "version": 149,
                    "reaffirmed_at": at,
                    "reaffirmed_count": count,
                    "reaffirmed_run_id": run_id,
                }
                self.reaffirmed_rows[entry_id] = state
            return [dict(state)]
        if sql == DAY_CORRECTION_GRANTED_SQL:
            return [{"readable": False}]
        if (
            "FROM grammar_acts" in sql
            or "FROM personality_choice" in sql
            or "FROM chat_history_log" in sql
            or "FROM self_concept_history WHERE entry_id" in sql
            or "FROM orion_day_correction" in sql
        ):
            if self.fail_cites:
                raise ConnectionError("postgres down during cite check")
            key = str(args[0]) if args else ""
            return list(self.valid_cites.get(key, []))
        return await super().fetch(sql, *args)


def test_self_now_durable_finish_mirrors_to_self_definition_with_change_note() -> None:
    bus = _FakeBus()
    conn = _SelfNowConn(valid_cites={"act-1": [{"ok": 1}]})
    conn.entries = {"self-definition:priornow01": "Earlier self.now answer."}
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True, self_now_enabled=True)
    sd = SelfDefinition(
        RUN,
        "Who I am now after acting on act-1.",
        ["grammar_acts:act-1", "a plain note"],
        question_id="self.now",
        change_note="shifted after act-1",
    )
    _deliver(
        loop,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "anatomy",
                "self_question_id": "self.now",
                "self_definition": self_definition_to_detail(sd),
                "rendered_prior_run_id": "priornow01",
                "reach_out": False,
            },
        ),
    )
    mirrored = _mirrors(bus)
    assert len(mirrored) == 1
    payload = mirrored[0][1].payload
    assert payload["concept_id"] == SELF_CONCEPT_ID
    assert payload["entry_id"] == f"self-definition:{RUN}"
    assert payload["change_note"] == "shifted after act-1"
    assert payload["retest_outcome"] == "moved"
    assert payload["prior_entry_id"] == "self-definition:priornow01"
    assert "grammar_acts:act-1" in payload["evidence_refs"]
    assert "a plain note" in payload["evidence_refs"]


def test_self_now_still_stands_stamps_existing_row_in_place_without_copy() -> None:
    """Issue #5527: Row 1 unchanged sitting stamps reaffirmed_at on the standing row instead of
    minting a photocopy self:definition version, and stays idempotent on duplicate delivery."""
    bus = _FakeBus()
    conn = _SelfNowConn()
    conn.entries = {"self-definition:priornow01": "Earlier self.now answer."}
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True, self_now_enabled=True)
    asyncio.run(loop._set_self_now_refusal_note("stale refusal note"))
    sd = SelfDefinition(RUN, "", [], question_id="self.now", still_stands=True, change_note="holds steady")
    ev = _finish_event(
        RUN,
        {
            "line": "self_inquiry",
            "self_question_family": "anatomy",
            "self_question_id": "self.now",
            "self_definition": self_definition_to_detail(sd),
            "rendered_prior_run_id": "priornow01",
            "reach_out": False,
        },
    )
    _deliver(loop, ev)
    # No photocopy row published on the bus.
    assert _mirrors(bus) == []
    assert len(conn.reaffirm_calls) == 1
    stamped = conn.reaffirmed_rows["self-definition:priornow01"]
    assert stamped["reaffirmed_count"] == 1
    assert stamped["reaffirmed_run_id"] == RUN
    assert asyncio.run(loop._read_self_now_refusal_note()) == ""

    # Duplicate delivery of the same run_id is idempotent (count stays 1, still no bus copy).
    _deliver(loop, ev)
    assert _mirrors(bus) == []
    assert conn.reaffirmed_rows["self-definition:priornow01"]["reaffirmed_count"] == 1

    # A later distinct unchanged sitting increments reaffirmed_count to 2.
    run2 = "abcdef000002"
    sd2 = SelfDefinition(run2, "", [], question_id="self.now", still_stands=True)
    _deliver(
        loop,
        _finish_event(
            run2,
            {
                "line": "self_inquiry",
                "self_question_family": "anatomy",
                "self_question_id": "self.now",
                "self_definition": self_definition_to_detail(sd2),
                "rendered_prior_run_id": "priornow01",
                "reach_out": False,
            },
        ),
    )
    assert _mirrors(bus) == []
    assert conn.reaffirmed_rows["self-definition:priornow01"]["reaffirmed_count"] == 2
    assert conn.reaffirmed_rows["self-definition:priornow01"]["reaffirmed_run_id"] == run2


def test_self_now_own_words_only_is_refused_and_records_refusal_note(caplog) -> None:
    bus = _FakeBus()
    conn = _SelfNowConn(valid_cites={"chat-o": [{"ok": 1}]})
    conn.entries = {"self-definition:priornow01": "Earlier self.now answer."}
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True, self_now_enabled=True)
    sd = SelfDefinition(
        RUN,
        "I feel totally different now.",
        ["chat_orion:chat-o"],
        question_id="self.now",
        change_note="self-cited only",
    )
    with caplog.at_level("INFO"):
        _deliver(
            loop,
            _finish_event(
                RUN,
                {
                    "line": "self_inquiry",
                    "self_question_family": "anatomy",
                    "self_question_id": "self.now",
                    "self_definition": self_definition_to_detail(sd),
                    "rendered_prior_run_id": "priornow01",
                    "reach_out": False,
                },
            ),
        )
    assert _mirrors(bus) == []
    assert "reason=no_independent_cite" in caplog.text
    note = asyncio.run(loop._read_self_now_refusal_note())
    assert note and "not your own prose" in note


def test_self_now_db_failure_marks_could_not_be_checked_not_no_evidence(caplog) -> None:
    bus = _FakeBus()
    conn = _SelfNowConn(fail_cites=True)
    conn.entries = {"self-definition:priornow01": "Earlier self.now answer."}
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True, self_now_enabled=True)
    sd = SelfDefinition(
        RUN,
        "New self.now words.",
        ["grammar_acts:act-1"],
        question_id="self.now",
        change_note="db failed",
    )
    with caplog.at_level("INFO"):
        _deliver(
            loop,
            _finish_event(
                RUN,
                {
                    "line": "self_inquiry",
                    "self_question_family": "anatomy",
                    "self_question_id": "self.now",
                    "self_definition": self_definition_to_detail(sd),
                    "rendered_prior_run_id": "priornow01",
                    "reach_out": False,
                },
            ),
        )
    assert _mirrors(bus) == []
    assert "reason=could_not_be_checked" in caplog.text
    assert "reason=no_evidence" not in caplog.text
    assert "reason=no_independent_cite" not in caplog.text
    note = asyncio.run(loop._read_self_now_refusal_note())
    assert note and "could not be checked" in note


def test_self_now_pool_gate_enforces_switch_cooldown_freshness_and_db_fail_closed() -> None:
    from datetime import timedelta
    from orion.curiosity.self_question_pool import SelfQuestion

    now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    sn_ready = SelfQuestion(
        "self.now", "Who am I now?", "anatomy", True, "juniper", "open", 1,
        now - timedelta(hours=30), words_by="orion",
    )
    sn_soon = SelfQuestion(
        "self.now", "Who am I now?", "anatomy", True, "juniper", "open", 1,
        now - timedelta(hours=6), words_by="orion",
    )
    anat = SelfQuestion(
        "anatomy.made_of", STANDING_QUESTION, "anatomy", True, "juniper", "open", 1,
        now - timedelta(hours=30), words_by="juniper",
    )

    # 1. Switch off -> excluded.
    loop_off = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_SelfNowConn(), self_now_enabled=False)
    assert [q.question_id for q in asyncio.run(loop_off._self_now_pool([sn_ready, anat], now=now))] == ["anatomy.made_of"]

    # 2. < 24h cooldown -> excluded without DB hit.
    loop_on = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_SelfNowConn(), self_now_enabled=True)
    assert [q.question_id for q in asyncio.run(loop_on._self_now_pool([sn_soon, anat], now=now))] == ["anatomy.made_of"]

    # 3. Prior self.now exists, no fresh material -> excluded.
    old_ver = now - timedelta(hours=30)

    class _FreshConn(_SelfNowConn):
        def __init__(self, *, fresh_ts, raise_err=False, **kw):
            super().__init__(**kw)
            self.fresh_ts = fresh_ts
            self.raise_err = raise_err

        async def fetch(self, sql, *args):
            if self.raise_err:
                raise ConnectionError("db error")
            if "AS ts FROM" in sql:
                return [{"ts": self.fresh_ts}]
            return await super().fetch(sql, *args)

    c_stale = _FreshConn(fresh_ts=old_ver, last_self_now={"entry_id": "self-definition:old", "created_at": old_ver})
    loop_stale = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=c_stale, self_now_enabled=True)
    assert [q.question_id for q in asyncio.run(loop_stale._self_now_pool([sn_ready, anat], now=now))] == ["anatomy.made_of"]

    # 4. Prior self.now exists AND fresh material -> included.
    c_fresh = _FreshConn(fresh_ts=old_ver + timedelta(minutes=10), last_self_now={"entry_id": "self-definition:old", "created_at": old_ver})
    loop_fresh = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=c_fresh, self_now_enabled=True)
    assert [q.question_id for q in asyncio.run(loop_fresh._self_now_pool([sn_ready, anat], now=now))] == ["self.now", "anatomy.made_of"]

    # 4b. Reaffirmation advances the watermark (issue #5527): material newer than created_at
    # but older than reaffirmed_at must NOT re-trigger self.now; only material after reaffirmed_at does.
    very_old_ver = now - timedelta(days=5)
    reaffirmed_at = now - timedelta(hours=26)
    c_reaff_stale = _FreshConn(
        fresh_ts=now - timedelta(hours=30),
        last_self_now={"entry_id": "self-definition:old", "created_at": very_old_ver, "reaffirmed_at": reaffirmed_at},
    )
    loop_reaff_stale = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=c_reaff_stale, self_now_enabled=True)
    assert [q.question_id for q in asyncio.run(loop_reaff_stale._self_now_pool([sn_ready, anat], now=now))] == ["anatomy.made_of"]

    c_reaff_fresh = _FreshConn(
        fresh_ts=now - timedelta(hours=2),
        last_self_now={"entry_id": "self-definition:old", "created_at": very_old_ver, "reaffirmed_at": reaffirmed_at},
    )
    loop_reaff_fresh = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=c_reaff_fresh, self_now_enabled=True)
    assert [q.question_id for q in asyncio.run(loop_reaff_fresh._self_now_pool([sn_ready, anat], now=now))] == ["self.now", "anatomy.made_of"]

    # 5. DB error -> fails closed (excluded).
    c_err = _FreshConn(fresh_ts=None, raise_err=True)
    loop_err = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=c_err, self_now_enabled=True)
    assert [q.question_id for q in asyncio.run(loop_err._self_now_pool([sn_ready, anat], now=now))] == ["anatomy.made_of"]


def test_self_now_split_mirror_and_transient_prior_error_never_fakes_split(caplog) -> None:
    from orion.curiosity.self_inquiry import split_change_note

    # Real split: no rendered prior and Postgres confirms no prior self.now row -> split_change_note.
    bus = _FakeBus()
    conn = _SelfNowConn(valid_cites={"act-1": [{"ok": 1}]}, last_self_now=None)
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True, self_now_enabled=True)
    sd = SelfDefinition(RUN, "First self.now answer.", ["grammar_acts:act-1"], question_id="self.now", change_note="my note")
    _deliver(
        loop,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "anatomy",
                "self_question_id": "self.now",
                "self_definition": self_definition_to_detail(sd),
                "reach_out": False,
            },
        ),
    )
    mirrored = _mirrors(bus)
    assert len(mirrored) == 1
    payload = mirrored[0][1].payload
    assert payload["retest_outcome"] == "no_prior"
    assert "prior_entry_id" not in payload
    assert payload["change_note"] == split_change_note(3)

    # Kickoff failed to read previous (no rendered_prior_run_id), BUT Postgres already has a self.now row:
    # must NOT overwrite Orion's change_note with split_change_note or emit no_prior.
    bus2 = _FakeBus()
    conn2 = _SelfNowConn(
        valid_cites={"act-1": [{"ok": 1}]},
        last_self_now={"entry_id": "self-definition:existingnow1", "created_at": datetime.now(timezone.utc)},
    )
    loop2 = _self_loop(bus2, reader=_DefinitionReader(), conn=conn2, kickoff_via_cortex=True, self_now_enabled=True)
    _deliver(
        loop2,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "anatomy",
                "self_question_id": "self.now",
                "self_definition": self_definition_to_detail(sd),
                "reach_out": False,
            },
        ),
    )
    p2 = _mirrors(bus2)[0][1].payload
    assert p2["prior_entry_id"] == "self-definition:existingnow1"
    assert p2["retest_outcome"] == "unreadable"
    assert p2["change_note"] == "my note"

    # Transient DB error during prior lookup -> could_not_be_checked, NEVER fake split!
    class _PriorErrorConn(_SelfNowConn):
        async def fetchval(self, sql, *args):
            if "WHERE entry_id" in sql:
                raise ConnectionError("transient prior read failure")
            return await super().fetchval(sql, *args)

    bus3 = _FakeBus()
    loop3 = _self_loop(bus3, reader=_DefinitionReader(), conn=_PriorErrorConn(valid_cites={"act-1": [{"ok": 1}]}),
                       kickoff_via_cortex=True, self_now_enabled=True)
    with caplog.at_level("WARNING"):
        _deliver(
            loop3,
            _finish_event(
                RUN,
                {
                    "line": "self_inquiry",
                    "self_question_family": "anatomy",
                    "self_question_id": "self.now",
                    "self_definition": self_definition_to_detail(sd),
                    "rendered_prior_run_id": "priornow01",
                    "reach_out": False,
                },
            ),
        )
    assert _mirrors(bus3) == []
    assert "reason=could_not_be_checked" in caplog.text


def test_self_now_row4_disagreement_publishes_with_cite_and_refuses_without() -> None:
    # With independent cite: publishes as moved AND records disagreement note.
    bus = _FakeBus()
    conn = _SelfNowConn(valid_cites={"act-1": [{"ok": 1}]})
    conn.entries = {"self-definition:priornow01": "Earlier words."}
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True, self_now_enabled=True)
    sd = SelfDefinition(RUN, "Changed words.", ["grammar_acts:act-1"], question_id="self.now", still_stands=True, change_note="note")
    _deliver(
        loop,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "anatomy",
                "self_question_id": "self.now",
                "self_definition": self_definition_to_detail(sd),
                "rendered_prior_run_id": "priornow01",
                "reach_out": False,
            },
        ),
    )
    assert len(_mirrors(bus)) == 1
    assert _mirrors(bus)[0][1].payload["retest_outcome"] == "moved"
    assert "still_stands=true" in asyncio.run(loop._read_self_now_refusal_note())

    # Without independent cite: refused, disagreement explained in note.
    bus2 = _FakeBus()
    conn2 = _SelfNowConn()
    conn2.entries = {"self-definition:priornow01": "Earlier words."}
    loop2 = _self_loop(bus2, reader=_DefinitionReader(), conn=conn2, kickoff_via_cortex=True, self_now_enabled=True)
    sd_no_cite = SelfDefinition(RUN, "Changed words.", [], question_id="self.now", still_stands=True)
    _deliver(
        loop2,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "anatomy",
                "self_question_id": "self.now",
                "self_definition": self_definition_to_detail(sd_no_cite),
                "rendered_prior_run_id": "priornow01",
                "reach_out": False,
            },
        ),
    )
    assert _mirrors(bus2) == []
    note2 = asyncio.run(loop2._read_self_now_refusal_note())
    assert "still_stands=true" in note2 and "not your own prose" in note2


def test_gather_self_now_material_handles_pool_error_and_still_reads_charter() -> None:
    class _BrokenPool:
        def acquire(self):
            raise ConnectionError("pool exhausted")

    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), pool_provider=lambda: _BrokenPool(), self_now_enabled=True)
    mat = asyncio.run(loop._gather_self_now_material(now=datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)))
    assert mat.unreadable.get("previous") == "ConnectionError"
    assert mat.charter_titles, "charter should still be read locally from disk when Postgres fails"


def test_anatomy_durable_finish_mirrors_to_self_body_and_prefers_self_body_prior() -> None:
    bus = _FakeBus()
    conn = _GrantConn()
    conn.entries = {
        "self-body:priorbody01": "I am a mesh.",
        "self-definition:priorbody01": "Different legacy text.",
    }
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True)
    sd = SelfDefinition(RUN, "I am a mesh.", ["README.md"], question_id="anatomy.made_of")
    _deliver(
        loop,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "anatomy",
                "self_question_id": "anatomy.made_of",
                "self_definition": self_definition_to_detail(sd),
                "rendered_prior_run_id": "priorbody01",
                "reach_out": False,
            },
        ),
    )
    payload = _mirrors(bus)[0][1].payload
    assert payload["concept_id"] == SELF_BODY_CONCEPT_ID
    assert payload["entry_id"] == f"self-body:{RUN}"
    assert payload["prior_entry_id"] == "self-body:priorbody01"
    assert payload["retest_outcome"] == "unchanged"


def test_read_self_context_excludes_mirrored_self_now_run_ids_from_body_queries() -> None:
    seen_queries: list[str] = []

    class _CapturingReader:
        def query(self, cypher: str):
            seen_queries.append(cypher)
            if "count(s)" in cypher:
                return [{"n": 2}]
            return [{
                "run_id": "body00000001",
                "text": "I am a mesh of services.",
                "evidence": ["README.md"],
                "revises": "",
                "written_at": 100,
                "question_id": "anatomy.made_of",
            }]

    from orion.curiosity.self_now_gather import SELF_NOW_ENTRY_IDS_SQL

    class _SelfNowEntryConn(_GrantConn):
        async def fetch(self, sql, *args):
            if sql == SELF_NOW_ENTRY_IDS_SQL:
                return [{"entry_id": "self-definition:aabbcc112233", "reaffirmed_run_id": None}]
            return await super().fetch(sql, *args)

    loop = _self_loop(_FakeBus(), reader=_CapturingReader(), conn=_SelfNowEntryConn())
    asyncio.run(loop._record_self_now_run_id("ddeeff445566"))
    latest, count = asyncio.run(loop._read_self_context())
    assert latest is not None and latest.run_id == "body00000001"
    assert count == 2
    assert len(seen_queries) == 2
    for q in seen_queries:
        assert "aabbcc112233" in q and "ddeeff445566" in q
        assert "s.still_stands IS NULL" in q
        assert "s.change_note IS NULL" in q


def test_read_self_context_declines_prior_when_exclusion_guard_fails(caplog) -> None:
    from orion.curiosity.self_now_gather import SELF_NOW_ENTRY_IDS_SQL

    class _FailingConn(_GrantConn):
        async def fetch(self, sql, *args):
            if sql == SELF_NOW_ENTRY_IDS_SQL:
                raise ConnectionError("pg hiccup")
            return await super().fetch(sql, *args)

    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_FailingConn())
    with caplog.at_level("WARNING"):
        latest, count = asyncio.run(loop._read_self_context())
    assert latest is None and count is None
    assert "curiosity_self_now_run_ids_pg_read_failed" in caplog.text
    assert "curiosity_self_context_skipped" in caplog.text


def test_self_now_routes_without_finish_detail_question_id_via_node_or_recorded_run() -> None:
    # Case 1: finish_detail lacks self_question_id (old durable-runs), node carries question_id="self.now".
    bus1 = _FakeBus()
    conn1 = _SelfNowConn(valid_cites={"act-1": [{"ok": 1}]})
    conn1.entries = {"self-definition:priornow01": "Earlier words."}
    loop1 = _self_loop(bus1, reader=_DefinitionReader(), conn=conn1, kickoff_via_cortex=True, self_now_enabled=True)
    sd1 = SelfDefinition(RUN, "New words.", ["grammar_acts:act-1"], question_id="self.now", change_note="moved note")
    _deliver(
        loop1,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "anatomy",
                "self_definition": self_definition_to_detail(sd1),
                "rendered_prior_run_id": "priornow01",
                "reach_out": False,
            },
        ),
    )
    assert len(_mirrors(bus1)) == 1
    p1 = _mirrors(bus1)[0][1].payload
    assert p1["concept_id"] == SELF_CONCEPT_ID
    assert p1["change_note"] == "moved note"
    assert p1["change_note_by"] == "orion"

    # Case 2: finish_detail lacks self_question_id AND node omits question_id, but run_id was recorded as self.now.
    bus2 = _FakeBus()
    conn2 = _SelfNowConn(valid_cites={"act-1": [{"ok": 1}]})
    conn2.entries = {"self-definition:priornow01": "Earlier words."}
    loop2 = _self_loop(bus2, reader=_DefinitionReader(), conn=conn2, kickoff_via_cortex=True, self_now_enabled=True)
    asyncio.run(loop2._record_self_now_run_id(RUN))
    sd2 = SelfDefinition(RUN, "New words.", ["grammar_acts:act-1"])
    _deliver(
        loop2,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "anatomy",
                "self_definition": self_definition_to_detail(sd2),
                "rendered_prior_run_id": "priornow01",
                "reach_out": False,
            },
        ),
    )
    assert len(_mirrors(bus2)) == 1
    p2 = _mirrors(bus2)[0][1].payload
    assert p2["concept_id"] == SELF_CONCEPT_ID
    assert p2["change_note"] == "moved"
    assert p2["change_note_by"] == "hub"


def test_self_now_row3_same_text_stamps_in_place_and_reaffirm_failure_sets_note(caplog) -> None:
    """Issue #5527: Row 3 (same text ignoring whitespace) also stamps in place without copying,
    and a Postgres failure during reaffirmation logs a warning and leaves a next-sitting note."""
    bus = _FakeBus()
    conn = _SelfNowConn()
    conn.entries = {"self-definition:priornow01": "Earlier self.now answer."}
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True, self_now_enabled=True)
    sd = SelfDefinition(RUN, "Earlier   self.now\nanswer.", [], question_id="self.now")
    _deliver(
        loop,
        _finish_event(
            RUN,
            {
                "line": "self_inquiry",
                "self_question_family": "anatomy",
                "self_question_id": "self.now",
                "self_definition": self_definition_to_detail(sd),
                "rendered_prior_run_id": "priornow01",
                "reach_out": False,
            },
        ),
    )
    assert _mirrors(bus) == []
    assert conn.reaffirmed_rows["self-definition:priornow01"]["reaffirmed_count"] == 1

    # DB failure during reaffirmation -> refusal note recorded, no bus publish.
    bus_err = _FakeBus()
    conn_err = _SelfNowConn(fail_reaffirm=True)
    conn_err.entries = {"self-definition:priornow01": "Earlier self.now answer."}
    loop_err = _self_loop(bus_err, reader=_DefinitionReader(), conn=conn_err, kickoff_via_cortex=True, self_now_enabled=True)
    sd_err = SelfDefinition(RUN, "", [], question_id="self.now", still_stands=True)
    with caplog.at_level("WARNING"):
        _deliver(
            loop_err,
            _finish_event(
                RUN,
                {
                    "line": "self_inquiry",
                    "self_question_family": "anatomy",
                    "self_question_id": "self.now",
                    "self_definition": self_definition_to_detail(sd_err),
                    "rendered_prior_run_id": "priornow01",
                    "reach_out": False,
                },
            ),
        )
    assert _mirrors(bus_err) == []
    assert "curiosity_self_definition_reaffirm_failed" in caplog.text
    note = asyncio.run(loop_err._read_self_now_refusal_note())
    assert "could not be checked" in note


def test_self_now_reaffirm_missing_and_superseded_handling(caplog) -> None:
    """0 rows on REAFFIRM_SELF_DEFINITION_SQL: distinguish missing prior (records refusal note)
    from superseded standing row (leaves newer version and refusal note untouched)."""
    # 1. Prior missing (no newer row) -> logs prior_row_missing and sets refusal note.
    bus_miss = _FakeBus()
    conn_miss = _SelfNowConn(missing_reaffirm=True)
    conn_miss.entries = {"self-definition:priornow01": "Earlier self.now answer."}
    loop_miss = _self_loop(bus_miss, reader=_DefinitionReader(), conn=conn_miss, kickoff_via_cortex=True, self_now_enabled=True)
    sd = SelfDefinition(RUN, "", [], question_id="self.now", still_stands=True)
    with caplog.at_level("WARNING"):
        _deliver(
            loop_miss,
            _finish_event(
                RUN,
                {
                    "line": "self_inquiry",
                    "self_question_family": "anatomy",
                    "self_question_id": "self.now",
                    "self_definition": self_definition_to_detail(sd),
                    "rendered_prior_run_id": "priornow01",
                    "reach_out": False,
                },
            ),
        )
    assert _mirrors(bus_miss) == []
    assert "reason=prior_row_missing" in caplog.text
    assert "could not be checked" in asyncio.run(loop_miss._read_self_now_refusal_note())

    # 2. Superseded prior -> logs superseded_by_newer_version, does NOT stamp old row, and
    # preserves any existing refusal note untouched.
    caplog.clear()
    bus_sup = _FakeBus()
    conn_sup = _SelfNowConn(last_self_now={"entry_id": "self-definition:newer02"})
    conn_sup.entries = {"self-definition:priornow01": "Earlier self.now answer."}
    loop_sup = _self_loop(bus_sup, reader=_DefinitionReader(), conn=conn_sup, kickoff_via_cortex=True, self_now_enabled=True)
    asyncio.run(loop_sup._set_self_now_refusal_note("existing refusal note for newer02"))
    with caplog.at_level("WARNING"):
        _deliver(
            loop_sup,
            _finish_event(
                RUN,
                {
                    "line": "self_inquiry",
                    "self_question_family": "anatomy",
                    "self_question_id": "self.now",
                    "self_definition": self_definition_to_detail(sd),
                    "rendered_prior_run_id": "priornow01",
                    "reach_out": False,
                },
            ),
        )
    assert _mirrors(bus_sup) == []
    assert conn_sup.reaffirmed_rows == {}
    assert "reason=superseded_by_newer_version" in caplog.text
    assert asyncio.run(loop_sup._read_self_now_refusal_note()) == "existing refusal note for newer02"


def test_gather_self_now_material_forwards_reaffirmed_at_as_since() -> None:
    """Issue #5527: _gather_self_now_material uses reaffirmed_at (not stale created_at) as since.

    Assert the returned material's since watermark. Do not monkeypatch
    scripts.curiosity_investigation.gather_self_now: CI PYTHONPATH puts the repo-root
    scripts/ package first, so that patch can miss Hub's module and leave the spy empty.
    """
    t_write = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    t_reaff = datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc)
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    conn = _SelfNowConn(
        last_self_now={
            "entry_id": "self-definition:v1",
            "created_at": t_write,
            "reaffirmed_at": t_reaff,
            "last_checked_at": t_reaff,
        }
    )
    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=conn, self_now_enabled=True)
    mat = asyncio.run(loop._gather_self_now_material(now=now))
    # gather_self_now stores since as a UTC day string.
    assert mat.since == "2026-12-18"
    assert mat.since != "2026-12-10"


def test_self_now_excluded_run_ids_includes_reaffirmed_run_id_from_postgres() -> None:
    """Even after a Redis flush, Postgres SELF_NOW_ENTRY_IDS_SQL excludes reaffirmed_run_id too."""
    from orion.curiosity.self_now_gather import SELF_NOW_ENTRY_IDS_SQL

    class _ReaffExcludedConn(_GrantConn):
        async def fetch(self, sql, *args):
            if sql == SELF_NOW_ENTRY_IDS_SQL:
                return [
                    {
                        "entry_id": "self-definition:moved01",
                        "reaffirmed_run_id": "reaff03",
                        "reaffirmed_run_ids": ["reaff02", "reaff03"],
                    },
                    {"entry_id": "self-definition:moved00", "reaffirmed_run_id": None, "reaffirmed_run_ids": None},
                ]
            return await super().fetch(sql, *args)

    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_ReaffExcludedConn(), self_now_enabled=True)
    ids, ok = asyncio.run(loop._self_now_excluded_run_ids())
    assert ok is True
    assert set(ids) >= {"moved01", "moved00", "reaff02", "reaff03"}


def test_blind_self_now_sitting_aborts_before_burning_cooldown_or_dispatching(monkeypatch, caplog) -> None:
    from orion.curiosity.self_now import SelfNowMaterial
    from orion.curiosity.self_question_pool import SelfQuestion

    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), self_now_enabled=True)
    ask_recorded: list[str] = []
    dispatched: list[str] = []

    async def _pick_pool(self, pool, *, now):
        return [SelfQuestion("self.now", "Who am I now?", "anatomy", True, "juniper", "open", 1, None, words_by="orion")]

    async def _blind_gather(self, *, now):
        return SelfNowMaterial(since=now, unreadable={"previous": "ConnectionError", "choices": "ConnectionError"})

    async def _record_ask(self, q, *, now):
        ask_recorded.append(q.question_id)

    async def _dispatch(self, **kwargs):
        dispatched.append("dispatched")
        return True

    monkeypatch.setattr(type(loop), "_self_now_pool", _pick_pool)
    monkeypatch.setattr(type(loop), "_gather_self_now_material", _blind_gather)
    monkeypatch.setattr(type(loop), "_record_self_question_ask", _record_ask)
    monkeypatch.setattr(type(loop), "_dispatch_durable_run", _dispatch)

    with caplog.at_level("WARNING"):
        err = asyncio.run(
            loop._self_inquire(
                now=datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc),
                run_id=RUN,
                correlation_id="corr-blind",
                done_today=0,
            )
        )
    assert err == "self_now_material_unreadable"
    assert "curiosity_self_now_skipped" in caplog.text
    assert ask_recorded == []
    assert dispatched == []
    assert loop._self_done_today == 0


def test_showing_pool_gated_by_flag() -> None:
    from orion.curiosity.self_question_pool import load_seed_questions
    from orion.curiosity.self_showing import SHOWING_CHAT_QUESTION_ID, SHOWING_PRIME_QUESTION_ID

    seed = load_seed_questions()
    bus = _FakeBus()
    loop_off = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), self_showing_enabled=False)
    ids_off = {q.question_id for q in loop_off._showing_pool(seed)}
    assert SHOWING_CHAT_QUESTION_ID not in ids_off
    assert SHOWING_PRIME_QUESTION_ID not in ids_off

    loop_on = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), self_showing_enabled=True)
    ids_on = {q.question_id for q in loop_on._showing_pool(seed)}
    assert SHOWING_CHAT_QUESTION_ID in ids_on
    assert SHOWING_PRIME_QUESTION_ID in ids_on


def test_blind_showing_sitting_aborts_before_burning_cooldown_or_dispatching(monkeypatch, caplog) -> None:
    from orion.curiosity.self_question_pool import SelfQuestion
    from orion.curiosity.self_showing import SHOWING_CHAT_QUESTION_ID, ShowingReadout

    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), self_showing_enabled=True)
    ask_recorded: list[str] = []
    dispatched: list[str] = []

    async def _pick_pool(self, pool, *, now):
        return [
            SelfQuestion(
                SHOWING_CHAT_QUESTION_ID,
                "How have I been showing up in chat?",
                "lived",
                True,
                "juniper",
                "open",
                1,
                None,
            )
        ]

    async def _blind_readout(self, surface, *, now):
        return ShowingReadout(
            surface=surface,
            now_day="2026-12-20",
            counts=(),
            unreadable={"chat replies": "ConnectionError", "chat stances": "ConnectionError"},
        )

    async def _record_ask(self, q, *, now):
        ask_recorded.append(q.question_id)

    async def _dispatch(self, **kwargs):
        dispatched.append("dispatched")
        return True

    monkeypatch.setattr(type(loop), "_self_now_pool", _pick_pool)
    monkeypatch.setattr(type(loop), "_gather_showing_readout", _blind_readout)
    monkeypatch.setattr(type(loop), "_record_self_question_ask", _record_ask)
    monkeypatch.setattr(type(loop), "_dispatch_durable_run", _dispatch)

    with caplog.at_level("WARNING"):
        err = asyncio.run(
            loop._self_inquire(
                now=datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc),
                run_id=RUN,
                correlation_id="corr-blind-showing",
                done_today=0,
            )
        )
    assert err == "self_showing_readout_unreadable"
    assert "curiosity_self_showing_skipped" in caplog.text
    assert ask_recorded == []
    assert dispatched == []
    assert loop._self_done_today == 0


def test_showing_mirror_writes_self_showing_concept_and_refuses_over_limit() -> None:
    from orion.curiosity.self_showing import (
        SHOWING_CHAT_CONCEPT_ID,
        SHOWING_CHAT_QUESTION_ID,
        SHOWING_NOTE_RENDER_CHARS,
    )

    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), self_showing_enabled=True)

    # 1. Over-limit draft is refused, not truncated, and stores a refusal note for the next sitting.
    over_answer = LivedAnswer(
        run_id=RUN,
        question_id=SHOWING_CHAT_QUESTION_ID,
        family="lived",
        text="x" * (SHOWING_NOTE_RENDER_CHARS + 25),
        evidence=[f"showing_readout:{RUN}"],
    )
    ok_over = asyncio.run(
        loop._mirror_lived_answer(over_answer, run_id=RUN, correlation_id="corr-over")
    )
    assert ok_over is False
    assert _mirrors(bus) == []
    refusal = asyncio.run(loop._read_showing_refusal("chat"))
    assert str(SHOWING_NOTE_RENDER_CHARS + 25) in refusal
    assert str(SHOWING_NOTE_RENDER_CHARS) in refusal

    # 2. per_question=True is rejected for showing questions.
    ok_answer = LivedAnswer(
        run_id=RUN,
        question_id=SHOWING_CHAT_QUESTION_ID,
        family="lived",
        text="Direct and plain in chat this week.",
        evidence=[f"showing_readout:{RUN}"],
    )
    ok_pq = asyncio.run(
        loop._mirror_lived_answer(ok_answer, run_id=RUN, correlation_id="corr-pq", per_question=True)
    )
    assert ok_pq is False
    assert _mirrors(bus) == []

    # 3. Within-limit draft mirrors to self:showing:chat and clears the refusal note.
    ok = asyncio.run(loop._mirror_lived_answer(ok_answer, run_id=RUN, correlation_id="corr-ok"))
    assert ok is True
    mirrors = _mirrors(bus)
    assert len(mirrors) == 1
    payload = mirrors[0][1].payload
    assert payload["concept_id"] == SHOWING_CHAT_CONCEPT_ID
    assert payload["entry_id"] == f"self-showing:{RUN}"
    assert payload["content"] == "Direct and plain in chat this week."
    assert asyncio.run(loop._read_showing_refusal("chat")) == ""


def test_showing_refusal_redis_expiry_and_graph_over_limit_preview(monkeypatch) -> None:
    from orion.curiosity.self_showing import (
        SHOWING_CHAT_QUESTION_ID,
        SHOWING_NOTE_RENDER_CHARS,
        SHOWING_PRIME_CONCEPT_ID,
        SHOWING_PRIME_QUESTION_ID,
    )

    class _FakeRedis:
        def __init__(self) -> None:
            self.store: dict[str, str] = {}

        async def set(self, k: str, v: str, ex: int | None = None) -> None:
            self.store[k] = v

        async def get(self, k: str):
            return self.store.get(k)

        async def delete(self, k: str) -> None:
            self.store.pop(k, None)

    bus = _FakeBus()
    bus.redis = _FakeRedis()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), self_showing_enabled=True)

    # Record refusal in Redis, then simulate TTL expiry / external clear -> must not return stale memory.
    asyncio.run(loop._record_showing_refusal("chat", "Draft was 520 chars."))
    assert asyncio.run(loop._read_showing_refusal("chat")) == "Draft was 520 chars."
    bus.redis.store.clear()
    assert asyncio.run(loop._read_showing_refusal("chat")) == ""

    # Graph-first _read_previous_lived applies showing_note_as_rendered for >500-char drafts.
    over_text = "p" * (SHOWING_NOTE_RENDER_CHARS + 10)
    over_ans = LivedAnswer(
        run_id="prev01",
        question_id=SHOWING_CHAT_QUESTION_ID,
        family="lived",
        text=over_text,
        evidence=["showing_readout:prev01"],
    )
    ci_globals = loop._read_previous_lived.__globals__
    monkeypatch.setitem(
        ci_globals,
        "read_current_lived_answers",
        lambda reader, qids, exclude_run_id="": {SHOWING_CHAT_QUESTION_ID: over_ans},
    )
    prev = asyncio.run(loop._read_previous_lived(SHOWING_CHAT_QUESTION_ID, run_id=RUN))
    assert prev is not None
    assert over_text in prev.content
    assert str(SHOWING_NOTE_RENDER_CHARS) in prev.content

    # _fit_run_answers skips over-budget showing answers, and showing.prime mirrors via _mirror_self_inquiry_write.
    huge_showing = LivedAnswer(
        run_id=RUN,
        question_id=SHOWING_PRIME_QUESTION_ID,
        family="lived",
        text="q" * 1500,
        evidence=[f"showing_readout:{RUN}"],
    )
    monkeypatch.setitem(
        ci_globals,
        "read_self_definition",
        lambda reader, run_id: None,
    )
    monkeypatch.setitem(
        ci_globals,
        "read_lived_answers_for_run",
        lambda reader, run_id: [huge_showing],
    )
    assert asyncio.run(loop._fit_run_answers(RUN, "corr-fit", source_tag="self_inquiry")) == 0

    prime_ok = LivedAnswer(
        run_id=RUN,
        question_id=SHOWING_PRIME_QUESTION_ID,
        family="lived",
        text="In Prime I held two concerns and let one go with a reason.",
        evidence=[f"showing_readout:{RUN}"],
    )
    asyncio.run(
        loop._mirror_self_inquiry_write(
            run_id=RUN, correlation_id="corr-prime", family="lived", lived_answer=prime_ok
        )
    )
    mirrors = _mirrors(bus)
    assert len(mirrors) == 1
    assert mirrors[0][1].payload["concept_id"] == SHOWING_PRIME_CONCEPT_ID
    assert mirrors[0][1].payload["entry_id"] == f"self-showing:{RUN}"

    # Foreign showing_readout refs are stripped and this run's own ref is attached.
    prime_foreign_ref = LivedAnswer(
        run_id="run-new-99",
        question_id=SHOWING_PRIME_QUESTION_ID,
        family="lived",
        text="In Prime I settled two concerns.",
        evidence=["showing_readout:stale_run_01"],
    )
    assert asyncio.run(
        loop._mirror_lived_answer(prime_foreign_ref, run_id="run-new-99", correlation_id="corr-f")
    )
    latest_payload = _mirrors(bus)[-1][1].payload
    assert "showing_readout:run-new-99" in latest_payload["evidence_refs"]
    assert "showing_readout:stale_run_01" not in latest_payload["evidence_refs"]


def test_self_now_that_cannot_start_steps_aside_so_its_family_keeps_running(monkeypatch, caplog) -> None:
    """Lifecycle: a self.now pick whose gather raises is not recorded, returns a skip, and the
    next pool leaves self.now out until the backoff passes, so anatomy.made_of gets its turn.
    Before PR #5653 the error escaped the tick and self.now sorted first again on every tick."""
    from datetime import timedelta
    from orion.curiosity.self_question_pool import SelfQuestion
    from scripts.curiosity_investigation import SELF_QUESTION_START_BACKOFF_SEC

    bus = _FakeBus()
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), self_now_enabled=True)
    sn = SelfQuestion("self.now", "Who am I now?", "anatomy", True, "juniper", "open", 0, None, words_by="orion")
    anat = SelfQuestion("anatomy.made_of", STANDING_QUESTION, "anatomy", True, "juniper", "open", 1,
                        datetime(2026, 12, 19, 17, 0, tzinfo=timezone.utc), words_by="juniper")
    ask_recorded: list[str] = []

    async def _pick_pool(self, pool, *, now):
        return [sn]

    async def _crashing_gather(self, *, now):
        raise IndexError(3)

    async def _record_ask(self, q, *, now):
        ask_recorded.append(q.question_id)

    monkeypatch.setattr(type(loop), "_self_now_pool", _pick_pool)
    monkeypatch.setattr(type(loop), "_gather_self_now_material", _crashing_gather)
    monkeypatch.setattr(type(loop), "_record_self_question_ask", _record_ask)

    now = datetime(2026, 12, 22, 4, 0, tzinfo=timezone.utc)
    with caplog.at_level("WARNING"):
        err = asyncio.run(loop._self_inquire(now=now, run_id=RUN, correlation_id="corr-crash", done_today=0))
    assert err == "self_now_gather_failed"
    assert "reason=gather_failed" in caplog.text
    assert ask_recorded == []
    assert loop._self_done_today == 0

    # The next draws, inside the backoff, leave self.now out.
    soon = now + timedelta(seconds=SELF_QUESTION_START_BACKOFF_SEC - 60)
    assert [q.question_id for q in asyncio.run(loop._drop_stepped_aside([sn, anat], now=soon))] == ["anatomy.made_of"]
    # After the backoff, self.now is offered again (never asked, no prior version).
    later = now + timedelta(seconds=SELF_QUESTION_START_BACKOFF_SEC + 60)
    assert [q.question_id for q in asyncio.run(loop._drop_stepped_aside([sn, anat], now=later))] == ["self.now", "anatomy.made_of"]


def test_blind_self_now_material_also_steps_aside(monkeypatch) -> None:
    from datetime import timedelta
    from orion.curiosity.self_now import SelfNowMaterial
    from orion.curiosity.self_question_pool import SelfQuestion
    from scripts.curiosity_investigation import SELF_QUESTION_BLIND_BACKOFF_SEC

    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_GrantConn(), self_now_enabled=True)
    sn = SelfQuestion("self.now", "Who am I now?", "anatomy", True, "juniper", "open", 0, None, words_by="orion")

    async def _pick_pool(self, pool, *, now):
        return [sn]

    async def _blind_gather(self, *, now):
        return SelfNowMaterial(since=now, unreadable={"previous": "ConnectionError"})

    monkeypatch.setattr(type(loop), "_self_now_pool", _pick_pool)
    monkeypatch.setattr(type(loop), "_gather_self_now_material", _blind_gather)
    now = datetime(2026, 12, 22, 4, 0, tzinfo=timezone.utc)
    assert asyncio.run(loop._self_inquire(now=now, run_id=RUN, correlation_id="c", done_today=0)) == "self_now_material_unreadable"
    # A blind-source skip waits short: out of the draw inside the window, back after it.
    soon = now + timedelta(seconds=SELF_QUESTION_BLIND_BACKOFF_SEC - 60)
    later = now + timedelta(seconds=SELF_QUESTION_BLIND_BACKOFF_SEC + 60)
    assert asyncio.run(loop._drop_stepped_aside([sn], now=soon)) == []
    assert asyncio.run(loop._drop_stepped_aside([sn], now=later)) == [sn]


def test_self_now_backoff_survives_a_hub_restart_through_redis() -> None:
    from datetime import timedelta
    from orion.curiosity.self_question_pool import SelfQuestion
    from scripts.curiosity_investigation import _SELF_QUESTION_BACKOFF_PREFIX, SELF_QUESTION_START_BACKOFF_SEC

    class _Redis:
        def __init__(self):
            self.store, self.ttl = {}, {}

        async def get(self, k):
            return self.store.get(k)

        async def set(self, k, v, ex=None):
            self.store[k] = v
            self.ttl[k] = ex

    bus = _FakeBus()
    bus.redis = _Redis()
    now = datetime(2026, 12, 22, 4, 0, tzinfo=timezone.utc)
    first = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), self_now_enabled=True)
    sn = SelfQuestion("self.now", "Who am I now?", "anatomy", True, "juniper", "open", 0, None, words_by="orion")
    anat = SelfQuestion("anatomy.made_of", STANDING_QUESTION, "anatomy", True, "juniper", "open", 1, now, words_by="juniper")
    asyncio.run(first._step_self_question_aside(sn, now=now, seconds=SELF_QUESTION_START_BACKOFF_SEC, reason="r"))
    assert bus.redis.ttl[_SELF_QUESTION_BACKOFF_PREFIX + "self.now"] == SELF_QUESTION_START_BACKOFF_SEC

    # A fresh process (restart) holds nothing in memory but reads the step-aside from Redis.
    second = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), self_now_enabled=True)
    assert [q.question_id for q in asyncio.run(second._drop_stepped_aside([sn, anat], now=now + timedelta(hours=1)))] == ["anatomy.made_of"]
