"""Hub's part of the "Who am I now?" sitting: what starts it, how one turn is asked, when the second reading may run, and a
pick that could not start (issues #5678, #5682, #5672). The steps and their SQL run against a real Postgres in
test_self_now_sitting_pg.py."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.curiosity.self_now import SelfNowStory, StoryRecord
from orion.curiosity.self_now_sitting import INSERT_SITTING_START_SQL, LAST_ANSWERED_SQL, start_args
from orion.curiosity.self_question_pool import SELECT_ALL_SQL, UPSERT_ASK_SQL, UPSERT_SKIP_SQL, SelfQuestion
from orion.curiosity.self_showing import SHOWING_CHAT_QUESTION_ID, ShowingReadout
from orion.schemas.durable_run import CuriosityTurnRequestV1
from scripts import curiosity_investigation as ci
from scripts.self_now_sitting_run import SITTING_PROMPT
from test_curiosity_self_inquiry import RUN, _DefinitionReader, _FakeBus, _GrantConn, _self_loop

NOW = datetime(2027, 2, 4, 12, 0, tzinfo=timezone.utc)
_SN = SelfQuestion("self.now", "Who am I now?", "anatomy", True, "juniper", "open", 0, None, words_by="orion")
_ANAT = SelfQuestion("anatomy.as_one", "Parts?", "anatomy", True, "juniper", "open", 1, NOW - timedelta(days=9), words_by="juniper")
STORY = SelfNowStory("⟦1⟧ Your letter.", (StoryRecord(1, "orion_day_letter:2027-02-02", "your letter"),),
                     unreadable={"chats": "TimeoutError"}, charter_titles=("Article 1 — Voice",), charter_sha256="ab12")


@pytest.mark.parametrize("switch,at,on", [
    (True, datetime(2027, 1, 9, 6, 59, 59, tzinfo=timezone.utc), False),       # 23:59:59 on the 8th in Denver
    (True, datetime(2027, 1, 9, 7, 0, tzinfo=timezone.utc), True),
    (False, datetime(2027, 1, 9, 7, 0, tzinfo=timezone.utc), False), (False, datetime(2028, 1, 1, tzinfo=timezone.utc), False)])
def test_the_look_back_lines_wait_for_their_day_in_denver(switch, at, on):
    assert ci.look_back_story_on(switch, at) is on


class _Conn(_GrantConn):
    """`_GrantConn` that keeps the sitting, skip and ask writes."""

    def __init__(self, *, fail_start=False, **kw):
        super().__init__(**kw)
        self.fail_start = fail_start
        self.starts: list[tuple] = []
        self.skips: list[tuple] = []
        self.asks: list[tuple] = []

    async def execute(self, sql, *args):
        if sql == INSERT_SITTING_START_SQL:
            if self.fail_start:
                raise PermissionError("permission denied for table self_now_sitting")
            self.starts.append(args)
        elif sql == UPSERT_SKIP_SQL:
            self.skips.append(args)
        elif sql == UPSERT_ASK_SQL:
            self.asks.append(args)

    async def fetchval(self, sql, *args):
        return NOW - timedelta(days=2) if sql == LAST_ANSWERED_SQL else await super().fetchval(sql, *args)


# --- the start --------------------------------------------------------------


def _sit(monkeypatch, conn, gathered) -> tuple[str | None, list[dict], object]:
    """One pick of self.now, up to the run it is handed to. Returns (how it ended, the turns sent, the loop)."""
    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=conn, kickoff_via_cortex=True, self_now_enabled=True)
    sent: list[dict] = []

    async def _pick(self, pool, *, now):
        return [_SN]

    async def _gather(fetch, **kw):
        if isinstance(gathered, Exception):
            raise gathered
        assert kw["since"] == NOW - timedelta(days=2) and kw["first_story"] is False
        return gathered

    async def _turn(self, **kw):
        sent.append({**kw, "rows_at_send": len(conn.starts)})
        return "stopped_by_test", "", {}

    monkeypatch.setattr(type(loop), "_self_now_pool", _pick)
    # The loop's own module: another test file may have loaded a second copy of it.
    monkeypatch.setitem(type(loop)._self_now_sit.__globals__, "gather_self_now", _gather)
    monkeypatch.setattr(type(loop), "_run_self_turn", _turn)
    return asyncio.run(loop._self_inquire(now=NOW, run_id=RUN, correlation_id="c", done_today=0)), sent, loop


def test_what_is_shown_is_stored_before_the_run_is_sent_and_does_not_travel_on_it(monkeypatch) -> None:
    conn = _Conn()
    ended, [turn], _ = _sit(monkeypatch, conn, (STORY, None))
    assert ended == "stopped_by_test" and turn["rows_at_send"] == 1
    run_id, started_at, unreadable, titles, sha, text, refs = conn.starts[0]
    assert (run_id, started_at, sha, text) == (RUN, NOW, "ab12", STORY.text)
    assert conn.asks[0][6] == started_at  # check_self_now_gate.py finds a lost row by comparing the two
    assert json.loads(unreadable) == {"chats": "TimeoutError"} and json.loads(titles) == ["Article 1 — Voice"]
    assert json.loads(refs) == [{"n": 1, "ref": "orion_day_letter:2027-02-02", "label": "your letter"}]
    assert turn["prompt"] == SITTING_PROMPT and "Your letter" not in repr(turn)


@pytest.mark.parametrize("conn_kw, gathered, ended, reason, wait", [
    ({}, IndexError(3), "self_now_gather_failed", "self_now_gather_failed: IndexError", ci.SELF_QUESTION_START_BACKOFF_SEC),
    ({"fail_start": True}, (STORY, None), "self_now_gather_failed", "self_now_gather_failed: PermissionError",
     ci.SELF_QUESTION_START_BACKOFF_SEC),
    ({}, (STORY, "letters_wants_and_chats_all_empty_or_unreadable"), "self_now_not_held",
     "self_now_not_held: letters_wants_and_chats_all_empty_or_unreadable; unread: chats", ci.SELF_QUESTION_BLIND_BACKOFF_SEC),
])
def test_a_sitting_that_cannot_start_uses_up_nothing_and_its_family_keeps_running(
        monkeypatch, conn_kw, gathered, ended, reason, wait) -> None:
    """Before PR #5653 a crash here escaped the tick, and self.now sorted first again on every tick."""
    conn = _Conn(**conn_kw)
    got, sent, loop = _sit(monkeypatch, conn, gathered)
    assert got == ended and sent == [] and conn.asks == [] and conn.starts == [] and loop._self_done_today == 0
    assert [(s[0], s[7], s[8]) for s in conn.skips] == [("self.now", NOW, reason)]

    def offered(after: float) -> list[str]:
        rows = asyncio.run(loop._drop_stepped_aside([_SN, _ANAT], now=NOW + timedelta(seconds=after)))
        return [q.question_id for q in rows]

    assert offered(wait - 60) == ["anatomy.as_one"] and offered(wait + 60) == ["self.now", "anatomy.as_one"]


def test_a_missing_unreadable_map_is_an_error_not_all_seen() -> None:
    with pytest.raises(TypeError):
        start_args(run_id=RUN, started_at=NOW, story=SelfNowStory("t", (), unreadable=None))
    # An unread charter stores NULL titles, never an empty list.
    assert start_args(run_id=RUN, started_at=NOW, story=SelfNowStory("t", ()))[3:5] == (None, None)


# --- one turn ---------------------------------------------------------------


class _Cortex:
    """The bus, answering one cortex request with a payload."""

    codec = OrionCodec()

    def __init__(self, payload):
        self.payload, self.sent = payload, []

    async def rpc_request(self, channel, envelope, **kw):
        self.sent.append((channel, envelope, kw))
        reply = BaseEnvelope(kind="cortex.orch.result", source=ServiceRef(name="orch"), correlation_id=envelope.correlation_id,
                             payload=self.payload)
        return {"data": self.codec.encode(reply)}


def _ask(payload):
    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_Conn())
    loop._bus = _Cortex(payload)
    text = asyncio.run(loop._self_now_ask("write", "The whole prompt.", run_id=RUN, timeout_sec=60.0, gpu_lease=None))
    return text, loop._bus.sent[0][1].payload


def test_a_turn_is_one_plain_message_to_a_verb_that_has_no_tools() -> None:
    text, request = _ask({"ok": True, "final_text": " My answer. "})
    assert text == "My answer."
    assert request["verb"] == "self_now_turn" and request["mode"] == "brain" and request["packs"] == []
    assert [(m["role"], m["content"]) for m in request["context"]["messages"]] == [("user", "The whole prompt.")]
    assert request["options"]["caller_messages_verbatim"] is True and request["recall"]["enabled"] is False
    assert not any("tool" in key for key in request["options"])


@pytest.mark.parametrize("payload, why", [
    ({"ok": False, "final_text": "", "error": "boom"}, "self_now_write_failed"),
    ({"ok": True, "final_text": "   "}, "self_now_write_no_answer"),
    ({"ok": True, "final_text": "Half an ans", "steps": [{"result": {"LLMGatewayService": {"finish_reason": "length"}}}]},
     "self_now_write_cut_off"),
])
def test_a_reply_that_is_not_a_whole_answer_is_never_taken_as_one(payload, why) -> None:
    with pytest.raises(RuntimeError, match=why):
        _ask(payload)


def test_a_sitting_run_never_opens_a_harness_turn(monkeypatch) -> None:
    """The run's one turn goes to the saved steps. A harness turn is where Orion's tools are."""
    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_Conn())
    seen = []

    async def _turn(self, request, *, received):
        seen.append(request.run_id)
        return "self.now sitting: stored"

    async def _harness(self, *_a, **_k):
        raise AssertionError("a harness turn was opened")

    monkeypatch.setattr(type(loop), "_self_now_turn", _turn)
    monkeypatch.setattr(type(loop), "_generate", _harness)
    result = asyncio.run(loop._turn_result_for(CuriosityTurnRequestV1(
        run_id=RUN, correlation_id="7dcc3944-29bb-5d8f-915f-90f4e6968d47", prompt=SITTING_PROMPT, session_id="s", timeout_sec=60.0,
        source_tag="curiosity_self_inquiry", attempt=1), hold_lock=False))
    assert result.ok and seen == [RUN]


# --- the second reading waits for anything live -------------------------------


def test_the_second_reading_never_takes_a_lane_from_anything_live(monkeypatch) -> None:
    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_Conn(), kickoff_via_cortex=True, self_now_enabled=True)
    loop.durable_admission_enabled = True
    state = SimpleNamespace(resting=set(), level="idle", open=None, backlog=False, energy=None)

    async def _rest(_redis):
        return state.resting

    async def _open(self):
        return state.open

    async def _backlog(self):
        return state.backlog

    async def _energy(self, now):
        return state.energy

    monkeypatch.setattr(loop._rest, "refresh", _rest)
    monkeypatch.setattr(type(loop), "_arousal_level", lambda self, on, now: state.level)
    monkeypatch.setattr(type(loop), "open_self_inquiry_run", _open)
    monkeypatch.setattr(type(loop), "_queue_backlog_blocks", _backlog)
    monkeypatch.setattr(type(loop), "_energy_stakes_hold", _energy)

    def hold(**now):
        for key, value in now.items():
            setattr(state, key, value)
        return asyncio.run(loop._self_now_reread_hold(NOW))

    assert hold() is None
    assert hold(energy="high") == ci.ENERGY_HOLD_REASON
    assert hold(backlog=True) == ci.QUEUE_BACKLOG_BLOCK_REASON
    assert hold(open="abc") == "another_self_inquiry_run_is_open"
    assert hold(level="engaged") == "arousal_engaged" and hold(level="strained") == "arousal_strained"
    assert hold(resting={ci.LLM_HOST}) == "host_resting"
    loop.durable_admission_enabled = False
    assert hold() == "durable_runs_off"


# --- a pick that could not start --------------------------------------------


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
