"""What Hub keeps about each ``self.now`` sitting (issues #5678, #5596) and each pick that could not start
(issues #5682, #5672). The SQL itself runs against a real Postgres in test_self_now_sitting_pg.py."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.curiosity.self_inquiry import SelfDefinition, self_definition_to_detail
from orion.curiosity.self_now import SelfNowMaterial
from orion.curiosity.self_now_sitting import FINISH_SITTING_SQL, INSERT_SITTING_START_SQL, start_args
from orion.curiosity.self_question_pool import SELECT_ALL_SQL, UPSERT_ASK_SQL, UPSERT_SKIP_SQL, SelfQuestion
from orion.curiosity.self_showing import SHOWING_CHAT_QUESTION_ID, ShowingReadout
from orion.curiosity.worldview import WorldviewUnavailable
from test_curiosity_self_inquiry import (
    RUN,
    SELF_CONCEPT_HISTORY_WRITE_CHANNEL,
    _DefinitionReader,
    _deliver,
    _FakeBus,
    _finish_event,
    _self_loop,
    _SelfNowConn,
)

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
PRIOR = "self-definition:priornow01"


class _Conn(_SelfNowConn):
    """`_SelfNowConn` that keeps the sitting and skip writes."""

    def __init__(self, *, prior: str | None = "Earlier self.now answer.", fail_prior=False, fail_start=False, **kw):
        super().__init__(**kw)
        self.entries = {PRIOR: prior}
        self.fail_prior, self.fail_start = fail_prior, fail_start
        self.starts: list[tuple] = []
        self.ends: list[tuple] = []
        self.skips: list[tuple] = []
        self.asks: list[tuple] = []

    async def execute(self, sql, *args):
        if sql == INSERT_SITTING_START_SQL:
            if self.fail_start:
                raise PermissionError("permission denied for table self_now_sitting")
            self.starts.append(args)
        elif sql == FINISH_SITTING_SQL:
            self.ends.append(args)
        elif sql == UPSERT_SKIP_SQL:
            self.skips.append(args)
        elif sql == UPSERT_ASK_SQL:
            self.asks.append(args)

    async def fetchval(self, sql, *args):
        if self.fail_prior and "WHERE entry_id" in sql:
            raise ConnectionError("postgres down during prior lookup")
        return await super().fetchval(sql, *args)


class _DownBus(_FakeBus):
    async def publish(self, channel, envelope):
        if channel == SELF_CONCEPT_HISTORY_WRITE_CHANNEL:
            raise ConnectionError("bus down")
        return await super().publish(channel, envelope)


def _loop(bus=None, *, reader=None, conn=None, **over):
    return _self_loop(bus or _FakeBus(), reader=reader or _DefinitionReader(), conn=conn or _Conn(),
                      kickoff_via_cortex=True, self_now_enabled=True, **over)


def _event(definition: SelfDefinition | None, *, question_id: str = "self.now"):
    return _finish_event(RUN, {
        "line": "self_inquiry",
        "self_question_family": "anatomy",
        "self_question_id": question_id,
        "self_definition": self_definition_to_detail(definition) if definition else None,
        "rendered_prior_run_id": "priornow01",
        "reach_out": False,
    })


# --- the end of a sitting ---------------------------------------------------

_MOVED = dict(text="New self.now words.", evidence=["grammar_acts:act-1"], change_note="moved")
_SAME = dict(text="", evidence=[], still_stands=True)
_CITED = {"valid_cites": {"act-1": [{"ok": 1}]}}
_OWN = f"self-definition:{RUN}"


@pytest.mark.parametrize("bus_cls, conn_kw, answer, end", [
    (_FakeBus, _CITED, _MOVED, ("stored", None, _OWN)),
    (_FakeBus, _CITED, {**_MOVED, "still_stands": True}, ("stored", "still_stands_with_new_text", _OWN)),
    (_FakeBus, {}, _SAME, ("reaffirmed", None, PRIOR)),
    (_FakeBus, {}, {**_SAME, "text": "Earlier self.now answer.", "still_stands": False}, ("reaffirmed", None, PRIOR)),
    (_FakeBus, {}, _MOVED, ("refused", "no_independent_cite", None)),
    (_FakeBus, {"prior": None}, _SAME, ("refused", "prior_unreadable", None)),
    (_FakeBus, {"last_self_now": {"entry_id": "self-definition:newer02"}}, _SAME, ("refused", "superseded", None)),
    (_FakeBus, {"fail_prior": True}, _MOVED, ("refused", "could_not_be_checked: prior version", None)),
    (_FakeBus, {"fail_cites": True}, _MOVED, ("refused", "could_not_be_checked: cites", None)),
    (_FakeBus, {"fail_reaffirm": True}, _SAME, ("refused", "could_not_be_checked: reaffirm stamp", None)),
    (_DownBus, _CITED, _MOVED, ("refused", "publish_failed", None)),
])
def test_every_ending_is_recorded_with_its_reason(bus_cls, conn_kw, answer, end) -> None:
    """The loop that gets the finish event never saw the start, as after a Hub restart: the row is found
    by run id alone."""
    conn = _Conn(**conn_kw)
    _deliver(_loop(bus_cls(), conn=conn), _event(SelfDefinition(RUN, question_id="self.now", **answer)))
    assert len(conn.ends) == 1
    run_id, finished_at, outcome, reason, entry_id = conn.ends[0]
    assert (run_id, outcome, reason, entry_id) == (RUN, *end)
    assert finished_at.tzinfo is not None


class _BrokenReader(_DefinitionReader):
    """Fails as the real reader does: `WorldviewReader.query` turns every graph error into
    WorldviewUnavailable, and a run id that is not hex raises ValueError before any query is sent."""

    def __init__(self, error: Exception):
        super().__init__()
        self.error = error

    def query(self, cypher: str):
        if "SelfDefinition" in cypher:
            raise self.error
        return super().query(cypher)


class _BlankReader(_DefinitionReader):
    """Orion wrote the node, but left the text empty and `still_stands` at the prompt's default."""

    def query(self, cypher: str):
        return [{**row, "text": "", "still_stands": False} if "text" in row else row for row in super().query(cypher)]


@pytest.mark.parametrize("reader, reason", [
    (_DefinitionReader(write_definition=False), "no_answer_written"),
    (_BlankReader(), "empty_text"),
    (_BrokenReader(WorldviewUnavailable("graph down")), "could_not_be_checked: graph"),
    (_BrokenReader(ValueError("refusing to build Cypher")), "could_not_be_checked: graph"),
])
def test_no_answer_is_only_claimed_when_the_graph_was_read(reader, reason) -> None:
    conn = _Conn()
    loop = _loop(reader=reader, conn=conn)
    _deliver(loop, _event(None))
    assert [(e[0], e[2], e[3], e[4]) for e in conn.ends] == [(RUN, "refused", reason, None)]
    assert loop._self_definition_missing == {}


@pytest.mark.parametrize("definition", [None, SelfDefinition(RUN, "I am a mesh.", ["README.md"])])
def test_a_body_question_run_records_no_sitting(definition) -> None:
    conn = _Conn()
    reader = _DefinitionReader(write_definition=False)
    _deliver(_loop(reader=reader, conn=conn), _event(definition, question_id="anatomy.made_of"))
    assert conn.ends == []


def test_a_crash_while_storing_is_recorded_and_still_raised() -> None:
    conn = _Conn()
    loop = _loop(conn=conn)

    async def boom(*_a, **_k):
        raise RuntimeError("bug")

    loop._store_self_now_definition = boom
    with pytest.raises(RuntimeError):
        asyncio.run(loop._mirror_self_now_definition(
            SelfDefinition(RUN, "x", [], question_id="self.now"), run_id=RUN, correlation_id="c"))
    assert [(e[2], e[3]) for e in conn.ends] == [("refused", "crashed: RuntimeError")]


# --- the start of a sitting -------------------------------------------------

_SN = SelfQuestion("self.now", "Who am I now?", "anatomy", True, "juniper", "open", 0, None, words_by="orion")


def _sit(monkeypatch, conn, material, *, turn=("stopped_by_test", "", {}), ends_as="stopped_by_test") -> list[int]:
    """Run one self.now sitting up to the turn. Returns how many start rows existed when it was sent."""
    loop = _loop(conn=conn)
    rows_at_send: list[int] = []

    async def _pick(self, pool, *, now):
        return [_SN]

    async def _gather(self, *, now):
        return material

    async def _turn(self, **_kw):
        rows_at_send.append(len(conn.starts))
        return turn

    monkeypatch.setattr(type(loop), "_self_now_pool", _pick)
    monkeypatch.setattr(type(loop), "_gather_self_now_material", _gather)
    monkeypatch.setattr(type(loop), "_run_self_turn", _turn)
    result = asyncio.run(loop._self_inquire(now=NOW, run_id=RUN, correlation_id="c", done_today=0))
    assert result == ends_as
    return rows_at_send


@pytest.mark.parametrize("unreadable", [{"chat": "TimeoutError"}, {}])
def test_what_orion_could_not_see_is_stored_before_the_turn_is_sent(monkeypatch, unreadable) -> None:
    conn = _Conn()
    material = SelfNowMaterial(since=NOW, unreadable=unreadable, charter_titles=("Article 1 — Voice",),
                               charter_sha256="ab12")
    assert _sit(monkeypatch, conn, material) == [1]
    run_id, started_at, stored, titles, sha = conn.starts[0]
    assert (run_id, started_at, sha) == (RUN, NOW, "ab12")
    assert conn.asks[0][6] == started_at  # check_self_now_gate.py finds a lost row by comparing the two
    assert json.loads(stored) == unreadable
    assert json.loads(titles) == ["Article 1 — Voice"]


def test_a_failed_start_write_does_not_cost_orion_the_sitting(monkeypatch, caplog) -> None:
    conn = _Conn(fail_start=True)
    with caplog.at_level("WARNING"):
        rows_at_send = _sit(monkeypatch, conn, SelfNowMaterial(since=NOW))
    assert rows_at_send == [0]  # the turn was sent, with no row
    assert "curiosity_self_now_sitting_start_failed" in caplog.text


def test_a_turn_that_returns_no_text_ends_its_sitting(monkeypatch) -> None:
    conn = _Conn()
    _sit(monkeypatch, conn, SelfNowMaterial(since=NOW), turn=(None, "", {}), ends_as="empty_generation")
    assert [(e[0], e[2], e[3]) for e in conn.ends] == [(RUN, "refused", "empty_generation")]


def test_a_missing_unreadable_map_is_an_error_not_all_seen() -> None:
    with pytest.raises(TypeError):
        start_args(run_id=RUN, started_at=NOW, unreadable=None, charter_titles=(), charter_sha256="")
    # An unread charter stores NULL titles, never an empty list.
    assert start_args(run_id=RUN, started_at=NOW, unreadable={"charter": "FileNotFoundError"},
                      charter_titles=(), charter_sha256="")[3:] == (None, None)


# --- a pick that could not start --------------------------------------------


@pytest.mark.parametrize("material, reason", [
    (IndexError(3), "self_now_gather_failed: IndexError"),
    (SelfNowMaterial(since=NOW, unreadable={"previous": "ConnectionError"}), "self_now_material_unreadable: previous"),
])
def test_a_self_now_skip_stores_why_and_counts_no_ask(monkeypatch, material, reason) -> None:
    conn = _Conn()
    loop = _loop(conn=conn)

    async def _pick(self, pool, *, now):
        return [_SN]

    async def _gather(self, *, now):
        if isinstance(material, Exception):
            raise material
        return material

    monkeypatch.setattr(type(loop), "_self_now_pool", _pick)
    monkeypatch.setattr(type(loop), "_gather_self_now_material", _gather)
    asyncio.run(loop._self_inquire(now=NOW, run_id=RUN, correlation_id="c", done_today=0))
    assert [(s[0], s[7], s[8]) for s in conn.skips] == [("self.now", NOW, reason)]
    assert conn.asks == [] and conn.starts == []


class _ShowingDueConn(_Conn):
    """Every lived question was just asked, except showing.chat, which never was."""

    async def fetch(self, sql, *args):
        rows = await super().fetch(sql, *args)
        if sql.strip() == SELECT_ALL_SQL.strip():
            for row in rows:
                if row["question_id"] == SHOWING_CHAT_QUESTION_ID:
                    row.update(last_asked_at=None, ask_count=0)
        return rows


def test_an_unreadable_showing_question_steps_aside_and_does_not_hold_up_naming(monkeypatch) -> None:
    """Issue #5672, over two ticks: showing.chat is due, cannot start, and must not be picked again a
    minute later. Naming waits while a pinned question is due, so it must stop waiting for this one."""
    conn = _ShowingDueConn()
    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True,
                      self_now_enabled=False, self_showing_enabled=True, self_naming_enabled=True)
    naming_checked: list[str] = []
    sent: list[str] = []

    async def _readout(self, surface, *, now):
        return ShowingReadout(surface=surface, now_day="2026-12-22", counts=(),
                              unreadable={"chat replies": "ConnectionError"})

    async def _naming_runs(self, now):
        return 0

    async def _packet(self):
        naming_checked.append("asked")
        return None, "none_due"

    async def _turn(self, **kw):
        sent.append(kw["self_question_id"])
        return "stopped_by_test", "", {}

    monkeypatch.setattr(type(loop), "_gather_showing_readout", _readout)
    monkeypatch.setattr(type(loop), "_naming_runs_today", _naming_runs)
    monkeypatch.setattr(type(loop), "_fetch_naming_packet", _packet)
    monkeypatch.setattr(type(loop), "_run_self_turn", _turn)

    first = datetime.now(timezone.utc)
    assert asyncio.run(loop._self_inquire(
        now=first, run_id=RUN, correlation_id="c", done_today=0)) == "self_showing_readout_unreadable"
    assert [(s[0], s[8]) for s in conn.skips] == [
        (SHOWING_CHAT_QUESTION_ID, "self_showing_readout_unreadable: chat replies")]
    assert conn.asks == [] and naming_checked == []

    asyncio.run(loop._self_inquire(
        now=first + timedelta(minutes=1), run_id="abcdef000002", correlation_id="c2", done_today=0))
    assert naming_checked == ["asked"]
    assert len(sent) == 1 and sent[0] != SHOWING_CHAT_QUESTION_ID
    assert len(conn.skips) == 1
