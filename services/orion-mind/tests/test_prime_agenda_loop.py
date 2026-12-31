"""The work agenda in Prime's running loop (issue #5158, app/prime_agenda.py). Each test fails if its behavior is taken out."""

from __future__ import annotations

import asyncio
import json
import urllib.parse
from datetime import timedelta
from types import SimpleNamespace

import pytest

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.exploration import commission_look as cl
from orion.prime import agenda as ag
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.schemas.agenda import (EXPLORATION_FINDING_KIND, PRIME_AGENDA_CHANNEL, PRIME_AGENDA_KEY, AgendaFindingV1, CommissionedLookV1,
                                  ExplorationFindingStoredV1, PrimeAgendaV1)
from orion.schemas.presence import PRIME_PRESENCE_KEY, PRIME_PRESENCE_SWITCH_KEY, PrimePresenceSwitchV1, parse_presence
from orion.schemas.regulation import ArousalReadingV1, RegulationStateV1
from test_prime_loop import SETTINGS, T0, Bus, runtime

EXPLORER = "http://explorer:8133"
IDLE = {"reading": "quiet", "concerns": {}}
HELD = {"at": T0.isoformat(), "reason": "asked", "held": [{"ref": "want:charger", "why": "want"}],
        "things": [{"ref": "want:charger", "own": 1.0, "context": 0.0, "total": 1.0, "periods": [], "fed_by": []}]}


def finding(fid, things=("want:charger",), *, at=T0, **kw):
    return AgendaFindingV1(**{**dict(
        finding_id=fid, kind="connection", things=list(things), evidence_refs=[f"rec:{fid}"], upstream=f"rec:{fid}", source_keys=[f"rec:{fid}"],
        linked_refs=[], hub_things=[], chain_id=f"chain-{fid}", started_by_prime=False, names_prime_act=None, measure=1.0, found_at=at,
        label=f"finding {fid}", start_ref="want:charger", domain="memory"), **kw}).model_dump(mode="json")


class CortexBus(Bus):
    """Runs the real verb for a commissioned look, in a thread, as orion-cortex-exec does. The verb posts back to the loop that waits for it."""

    def __init__(self):
        super().__init__()
        self.mind = None
        self.verb_runs, self.sent = 0, []
        self.break_reply = False
        self.post = None

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec, require_listener=False):
        if not channel.startswith("orion:cortex:"):
            return await super().rpc_request(channel, envelope, reply_channel=reply_channel, timeout_sec=timeout_sec)
        self.verb_runs += 1
        self.sent.append(envelope)
        loop = asyncio.get_running_loop()

        def post(url, body, timeout):
            ask = self.mind.take_look(CommissionedLookV1.model_validate(body))
            return asyncio.run_coroutine_threadsafe(ask, loop).result(timeout=2).model_dump(mode="json")
        args = envelope.payload["context"]["skill_args"]
        said = await asyncio.to_thread(cl.forward, args=args, origin={"trigger_source": envelope.payload["args"]["trigger_source"]}, mind_url="http://mind",
                                       timeout_sec=2, post=self.post or post)
        if self.break_reply:
            raise TimeoutError("no reply")
        reply = BaseEnvelope(kind="x", source=ServiceRef(name="cortex-exec"), payload={
            "ok": True, "result": {"steps": [{"result": {cl.SKILL: {"metadata": {"skill_result": said}}}}]}})
        return {"data": reply.model_dump(mode="json")}


def calm(now, level="idle"):
    return RegulationStateV1(generated_at=now, arousal=ArousalReadingV1(arousal_level=level, since=now, observed_at=now)).model_dump_json()


def made(findings=(), *, answer=IDLE, regions=None, looks=(), context=HELD, presence=False, bus=None, **settings):
    """A loop with nothing else to think about. ``rt.page``: what orion-explorer answers (an exception: its failure)."""
    bus = bus or CortexBus()
    rt = runtime(answer=answer, bus=bus)
    bus.mind = rt
    rt.s = SimpleNamespace(**{**vars(SETTINGS), "PRIME_EXPLORER_URL": EXPLORER, "PRIME_PRESENCE_ENABLED": presence, **settings})
    rt.state = PrimeStateV1(last_thought_at=T0 - timedelta(hours=1), seen_binding=[])
    rt.page = {"findings": list(findings), "more": False, "regions": regions or {}, "looks": list(looks)}
    rt.context, rt.asked, rt.posts = context, [], []
    plain = rt.get_json

    def get_json(url):
        if url.startswith(EXPLORER):
            rt.asked.append(url)
            if isinstance(rt.page, BaseException):
                raise rt.page
            return rt.page(url) if callable(rt.page) else rt.page
        if "/working-context" in url:
            if isinstance(rt.context, BaseException):
                raise rt.context
            return rt.context
        return plain(url)
    rt.get_json = get_json
    rt._post_use = lambda url, body: rt.posts.append((url, body)) or {}
    bus.redis.kv["orion:regulation:latest"] = calm(T0)
    return rt


def tick(rt, minutes=0, *, level="idle"):
    rt.clock_box["now"] += timedelta(minutes=minutes)
    rt.bus.redis.kv["orion:regulation:latest"] = calm(rt.clock_box["now"], level)
    asyncio.run(rt.tick())


def saved(rt):
    return PrimeAgendaV1.model_validate_json(rt.bus.redis.kv[PRIME_AGENDA_KEY])


def nudges(rt):
    return [e.payload["seq"] for c, e in rt.bus.published if c == PRIME_AGENDA_CHANNEL]


def notes(rt):
    return [a["outcome"]["note"] for k, a in rt.bus.acts() if k == "act_closed" and a["verb"] == "infer"]


def acts(rt, verb="look"):
    return [(k, a) for k, a in rt.bus.acts() if a["verb"] == verb]


TWO = [finding("a"), finding("b")]


# --- D1: read, saved, told


def test_findings_join_the_agenda_and_it_is_saved_and_told_once():
    rt = made([finding("a")])
    tick(rt)
    assert [i.finding_id for i in saved(rt).items] == ["a"] and nudges(rt) == [saved(rt).seq]
    since = urllib.parse.parse_qs(urllib.parse.urlparse(rt.asked[0]).query)["since"][0]
    assert since == (T0 - ag.LOOK_BACK).isoformat()
    tick(rt, 0)
    assert len(rt.asked) == 1 and len(nudges(rt)) == 1      # inside the minute: no second read, nothing new to say
    tick(rt, 2)
    assert len(rt.asked) == 2 and len(nudges(rt)) == 1


def test_a_nudge_reads_at_once():
    rt = made()
    tick(rt)
    rt.page["findings"] = [finding("a")]
    msg = BaseEnvelope(kind=EXPLORATION_FINDING_KIND, source=ServiceRef(name="orion-explorer"),
                       payload=ExplorationFindingStoredV1(finding_ids=["a"], stored_at=T0).model_dump(mode="json")).model_dump(mode="json")

    async def go():
        await rt.accept_findings(msg)
        assert rt._wake.is_set()
        await rt.tick()
    asyncio.run(go())
    assert [i.finding_id for i in rt.agenda.items] == ["a"]


def test_every_page_is_read():
    def page(url):
        since = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["since"][0]
        later = T0 - timedelta(minutes=1)
        if since < (T0 - timedelta(hours=2)).isoformat():
            return {"findings": [finding("a", at=later)], "more": True, "regions": None, "looks": None}
        assert since == later.isoformat()
        return {"findings": [finding("b")], "more": False, "regions": {}, "looks": []}
    rt = made()
    rt.page = page
    tick(rt)
    assert {i.finding_id for i in rt.agenda.items} == {"a", "b"} and rt.findings_error is None


def test_findings_that_can_not_be_read_change_nothing_and_are_said():
    rt = made([finding("a")])
    tick(rt)
    before = rt.agenda.items
    rt.page = ConnectionError("down")
    tick(rt, 2)
    assert rt.agenda.items == before and "down" in rt.findings_error and "down" in rt.agenda_view()["findings_error"]
    rt.page = {"findings": [{"finding_id": "x"}]}
    tick(rt, 2)
    assert "not a page of findings" in rt.findings_error


def test_an_unreadable_saved_agenda_is_never_replaced():
    rt = made(TWO, answer={**IDLE, "threads": [{"thread_id": "t", "action": "keep"}]})
    rt.bus.redis.kv[PRIME_AGENDA_KEY] = "{broken"
    rt.state = rt.state.model_copy(update={"last_thought_at": None})    # a first thought, so the frame can be seen
    tick(rt)
    assert rt.bus.redis.kv[PRIME_AGENDA_KEY] == "{broken" and rt.agenda is None and not rt.asked
    [call] = rt.llm.calls
    assert "your agenda could not be read (the saved agenda does not parse" in call["user_prompt"] and '"threads"' not in call["system_prompt"]
    assert any("answers to the threads were not carried out" in x for x in rt.state.recent_outcomes)
    # Repaired by hand: the next tick reads it.
    rt.bus.redis.kv[PRIME_AGENDA_KEY] = ag.admit(ag.new_agenda(T0), [AgendaFindingV1(**finding("old"))], held={"want:charger"}, now=T0).model_dump_json()
    tick(rt, 1)
    assert {"old", "a", "b"} == {i.finding_id for i in saved(rt).items}


def test_redis_that_does_not_answer_is_not_an_empty_agenda():
    rt = made([finding("a")])
    get = rt.bus.redis.get

    async def failing(key):
        if key == PRIME_AGENDA_KEY:
            raise ConnectionError("down")
        return await get(key)
    rt.bus.redis.get = failing
    tick(rt)
    assert rt.agenda is None and PRIME_AGENDA_KEY not in rt.bus.redis.kv and "Redis did not answer" in rt.agenda_unread
    rt.bus.redis.get = get
    tick(rt, 1)
    assert saved(rt).items


def test_a_restart_goes_on_with_the_saved_agenda():
    rt = made([finding("a")])
    tick(rt)
    again = made([finding("a")], bus=rt.bus)
    asyncio.run(again.load())
    assert again.agenda == rt.agenda
    tick(again, 1)
    assert again.agenda.epoch == rt.agenda.epoch and len(again.agenda.items) == 1


def test_what_prime_holds_counts_when_the_working_context_can_not_be_read():
    rt = made([finding("mine", ["memory_episode:9"])], context=ConnectionError("down"))
    tick(rt)
    assert rt.agenda.items == []
    rt = made([finding("mine", ["memory_episode:9"])], context=ConnectionError("down"))
    rt.state = rt.state.model_copy(update={"concerns": [PrimeConcernV1(concern_id="c1", text="x", opened_at=T0, last_evidence_at=T0, act_opened_at=T0,
                                                                        event_ref="memory_episode:9")]})
    tick(rt)
    assert len(rt.agenda.items) == 1


def test_with_no_explorer_address_the_agenda_is_off():
    rt = made(TWO, PRIME_EXPLORER_URL="")
    tick(rt)
    assert not rt.asked and PRIME_AGENDA_KEY not in rt.bus.redis.kv and not rt.llm.calls


# --- D3: wakes


def test_a_ripe_thread_starts_a_thought_on_its_own_list_and_is_taken_up():
    rt = made(TWO, PRIME_HUNGER_NEEDS_ENABLED=True)
    tick(rt)
    [call] = rt.llm.calls
    [t] = rt.agenda.threads
    assert "and it started this thought" in call["user_prompt"] and '"threads": [] |' in call["system_prompt"]
    assert notes(rt)[0].startswith(f"woke: thread:support thread:{t.thread_id} |") and '"wake_road":"agenda"' in notes(rt)[0]
    assert len(rt.state.agenda_thoughts_at) == 1 and rt.state.needs.thoughts_at == []
    assert t.state == "taken_up"
    for _ in range(3):
        tick(rt, 10)
    assert len(rt.llm.calls) == 1       # nothing new on it: it does not wake Prime again


def test_the_agenda_counts_its_thoughts_with_hunger_off_too():
    rt = made(TWO)
    tick(rt)
    assert len(rt.state.agenda_thoughts_at) == 1


def test_agenda_wakes_off_keeps_findings_and_starts_nothing():
    rt = made(TWO, AGENDA_WAKES=False, presence=True)
    asyncio.run(rt.load())
    tick(rt)
    tick(rt, 10)
    assert not rt.llm.calls and not rt.bids and saved(rt).threads[0].state == "ripe"
    p = parse_presence(rt.bus.redis.kv[PRIME_PRESENCE_KEY])
    assert (p.activation, p.reason) == ("gathering", "thread_ripe")


@pytest.mark.parametrize("level", ["strained", None])
def test_a_strained_or_unread_body_holds_it(level, caplog):
    caplog.set_level("INFO")
    rt = made(TWO)
    if level is None:
        rt.bus.redis.kv.pop("orion:regulation:latest")
        asyncio.run(rt.tick())
    else:
        tick(rt, level=level)
    assert not rt.bids and rt.agenda.threads[0].state == "ripe"
    held = f"body_{level or 'unknown'}"      # it was never picked, and the hold is still said
    assert rt.agenda_view()["wake_held_by"] == held and f"prime_agenda_wake_held by={held} ripe={rt.agenda.threads[0].thread_id}" in caplog.text
    tick(rt, 1)
    assert len(rt.llm.calls) == 1 and rt.agenda_view()["wake_held_by"] is None


def test_what_holds_a_thread_is_true_between_ticks():
    rt = made(TWO)
    tick(rt, level="strained")
    rt.presence, rt.s.PRIME_PRESENCE_ENABLED = SimpleNamespace(presence="off"), True
    assert rt.agenda_view()["wake_held_by"] == "presence_off"
    rt.presence, rt.s.PRIME_PRESENCE_ENABLED = None, False
    assert rt.agenda_view()["wake_held_by"] == "body_strained"
    from app.prime_agenda import JuniperAnswerV1

    asyncio.run(rt.juniper_answers(rt.agenda.threads[0].thread_id, JuniperAnswerV1(action="set_aside", reason="known")))
    assert rt.agenda_view()["ripe"] == [] and rt.agenda_view()["wake_held_by"] is None


def test_the_words_of_what_a_finding_names_are_read_and_reach_the_frame():
    rt = made([finding("a", ["want:charger", "curiosity_run:0123456789abcdef"], label="want:charger and curiosity_run:0123456789abcdef are joined"), finding("b")])
    words = {"want:charger": "get the charger back", "curiosity_run:0123456789abcdef": ""}
    rt.query_processes = lambda dsn, sql, args: [{"ref": r, "kind": r.split(":")[0], "label": words[r]} for r in args["refs"] if r in words] if "refs" in args else []
    rt.s.PRIME_ATTENTION_SCHEMA_PG_DSN = "postgresql://never-opened"
    tick(rt)
    # A run has no words of its own: it keeps the start of its id, so that two of them are not told alike.
    assert "“get the charger back” and curiosity run 0123456789abcdef are joined" in rt.llm.calls[0]["user_prompt"]


def test_the_ninth_stays_ripe():
    rt = made(TWO)
    rt.state = rt.state.model_copy(update={"agenda_thoughts_at": [T0 - timedelta(hours=h) for h in range(2, 10)]})
    tick(rt)
    assert not rt.bids and rt.agenda.threads[0].state == "ripe" and rt.agenda_view()["wake_held_by"] == "budget"
    tick(rt, 60 * 15 + 1)               # the oldest is out of the 24 h now
    assert len(rt.llm.calls) == 1


def test_the_spacing_and_juniper_hold_it():
    rt = made(TWO)
    rt.state = rt.state.model_copy(update={"last_thought_at": T0 - timedelta(seconds=30)})
    tick(rt)
    assert not rt.bids
    with rt.turns.turn():
        tick(rt, 5)
    assert not rt.bids
    tick(rt, 1)
    assert rt.bids


def test_a_change_goes_first_and_the_thought_is_not_the_agendas():
    from orion.prime.wake import PrimeChangeV1
    rt = made(TWO)
    rt.state = rt.state.model_copy(update={"pending_changes": [PrimeChangeV1(text="something moved", code="binding")]})
    tick(rt)
    assert '"wake_road":"change"' in notes(rt)[0] and "thread:support" in notes(rt)[0]
    assert rt.state.agenda_thoughts_at == [] and rt.agenda.threads[0].state == "taken_up"


def test_a_thought_that_failed_leaves_its_thread_ripe():
    rt = made(TWO, answer=None)
    tick(rt)
    assert len(rt.llm.calls) == 1 and rt.agenda.threads[0].state == "ripe" and len(rt.state.agenda_thoughts_at) == 1


def test_a_thread_answered_while_the_bid_was_out_starts_nothing():
    from app.prime_agenda import JuniperAnswerV1
    rt = made(TWO)
    bid = rt.bid

    async def slow(want):
        await rt.juniper_answers(rt.agenda.threads[0].thread_id, JuniperAnswerV1(action="set_aside", reason="known"))
        return await bid(want)
    rt.bid = slow
    tick(rt)
    assert rt.bids and not rt.llm.calls and rt.released


# --- presence


def off(rt, is_off=True):
    rt.bus.redis.kv[PRIME_PRESENCE_SWITCH_KEY] = PrimePresenceSwitchV1(off=is_off, at=T0).model_dump_json()


def test_off_admits_nothing_still_hears_juniper_and_stops_the_clocks():
    from app.prime_agenda import JuniperAnswerV1
    rt = made([finding("a")], presence=True)
    asyncio.run(rt.load())
    tick(rt)
    [i], [t] = rt.agenda.items, rt.agenda.threads
    off(rt)
    rt.page["findings"] = TWO
    tick(rt, 1)
    asyncio.run(rt.juniper_answers(t.thread_id, JuniperAnswerV1(action="keep")))
    assert saved(rt).items[0].outcome == "kept" and len(rt.agenda.items) == 1
    for _ in range(4):
        tick(rt, 60 * 30)               # 120 h, longer than anything waits
    assert len(rt.asked) == 1 and not rt.llm.calls
    off(rt, False)
    tick(rt, 1)
    assert next(t for t in saved(rt).threads if t.thread_id == i.thread_id).state != "closed"
    assert rt.agenda.threads[0].due_at > rt.clock_box["now"]


def test_the_pause_is_saved_with_the_state_in_one_write():
    rt = made([finding("a")], presence=True)
    asyncio.run(rt.load())
    tick(rt)
    due = rt.agenda.items[0].due_at
    off(rt)
    tick(rt, 1)
    off(rt, False)
    writes = []
    mset = rt.bus.redis.mset

    async def watched(values):
        writes.append(values)
        await mset(values)
    rt.bus.redis.mset = watched
    tick(rt, 600)
    [both] = writes
    assert PrimeAgendaV1.model_validate_json(both[PRIME_AGENDA_KEY]).items[0].due_at == due + timedelta(minutes=600)
    assert PRIME_PRESENCE_KEY in both


# --- D6: the answers of one thought


def test_the_note_and_the_log_tell_a_direction_from_an_answer_that_copies_the_empty_lists(caplog):
    """The reply shape shows "prefer_refs": [], "avoid_refs": []. A copy of that is a plain answer; only a named ref is a direction."""
    caplog.set_level("INFO")
    for lists, directed in (({"prefer_refs": [], "avoid_refs": []}, False), ({"prefer_refs": ["want:charger"], "avoid_refs": []}, True)):
        caplog.clear()
        rt = made(TWO)

        def answers():
            rt.llm.answer = {**IDLE, "threads": [{"thread_id": rt.agenda.threads[0].thread_id, "action": "keep", "reason": "stays", **lists}]}
        rt.llm.on_call = answers
        tick(rt)
        note = next(n for n in notes(rt) if "threads keep=1" in n)
        assert ("directed=1" in note) is directed
        assert ("prefer=['want:charger'] avoid=[]" in caplog.text) is directed
        assert ("directed=0 directions=[] prefer=[] avoid=[]" in caplog.text) is not directed
        assert bool(saved(rt).directions) is directed
        if directed:
            # The id the explorer writes on the look it opens is in the log and on the act's close note, after the note's 500 characters, so
            # the two can be paired after a restart and a long note does not cut it.
            [d] = saved(rt).directions
            assert d.direction_id and f"directions=['{d.direction_id}']" in caplog.text
            assert note.endswith(f" | directions: {d.direction_id}") or f" | directions: {d.direction_id} | " in note
            assert f" | directions: {d.direction_id}" in rt._thought_close_note("w", "n" * 600)[500:]      # past the cut of a long note
        else:
            assert "directions: " not in note


def test_a_trimmed_field_is_not_counted_as_an_answer_that_was_lost():
    """Live question from Orion (PR #5853): a kept thread whose answer carried a domain list read as not_carried_out=1 in the thought's note."""
    rt = made(TWO)

    def answers():
        rt.llm.answer = {**IDLE, "threads": [{"thread_id": rt.agenda.threads[0].thread_id, "action": "keep", "reason": "stays", "domains": ["memory"],
                                             "prefer_refs": ["made:up"]},
                                            # Lost answers whose words say "left out": counted by what they are, not by their words.
                                            {"thread_id": "left out", "action": "ponder"}, "I left out the second thread",
                                            # Lost by the agenda (a thread that was not shown): what was trimmed from it first is no news.
                                            {"thread_id": "gone", "action": "keep", "domains": ["memory"]}]}
    rt.llm.on_call = answers
    tick(rt)
    note = next(n for n in notes(rt) if "threads keep=1" in n)
    assert "threads keep=1 not_carried_out=3 left_out=2" in note and "directed=" not in note
    # The lost answers are told before the trimmed fields, so the note's cut takes a trimmed field first.
    assert note.index("ponder") < note.index("domains") if "domains" in note else "ponder" in note
    assert all(i.outcome == "kept" for i in saved(rt).items)


def test_several_threads_are_answered_in_one_thought_and_a_bad_one_is_told():
    rt = made([*TWO, finding("c", ["m:3"], kind="contradiction")])
    ids = {}

    def answers():
        for t in rt.agenda.threads:
            ids[next(i.finding_id for i in rt.agenda.items if i.thread_id == t.thread_id)] = t.thread_id
        rt.llm.answer = {**IDLE, "threads": [{"thread_id": ids["a"], "action": "keep", "reason": "stays with me"},
                                             {"thread_id": ids["c"], "action": "set_aside"}, {"thread_id": "gone", "action": "keep"}]}
    rt.llm.on_call = answers
    tick(rt)
    by = {i.finding_id: i for i in saved(rt).items}
    assert by["a"].outcome == by["b"].outcome == "kept" and by["c"].state == "open"
    told = rt.state.recent_outcomes[-1]
    assert "set_aside needs a reason" in told and "gone" in told
    assert "threads keep=1 not_carried_out=2" in notes(rt)[0]


def test_what_came_while_prime_was_thinking_is_not_answered_by_the_thought():
    rt = made(TWO)

    def answers():
        rt.agenda = ag.admit(rt.agenda, [AgendaFindingV1(**finding("late", at=T0 + timedelta(seconds=5)))], held={"want:charger"}, now=T0 + timedelta(seconds=5))
        rt.clock_box["now"] += timedelta(seconds=20)
        rt.llm.answer = {**IDLE, "threads": [{"thread_id": rt.agenda.threads[0].thread_id, "action": "set_aside", "reason": "known"}]}
    rt.llm.on_call = answers
    tick(rt)
    state = {i.finding_id: i.state for i in rt.agenda.items}
    assert state == {"a": "answered", "b": "answered", "late": "open"}


# --- D6: commission_look


def asks(**kw):
    return {"reading": "q", "concerns": {}, "move": {"kind": "commission_look", "start_ref": "want:charger", "why": "where did it go", **kw}}


def shown_start(rt):
    """The ref opens, so the frame shows it."""
    rt.query_processes = lambda dsn, sql, args: [{"ref": r, "kind": "want", "label": ""} for r in args["refs"]] if "refs" in args else []
    rt.s.PRIME_ATTENTION_SCHEMA_PG_DSN = "postgresql://never-opened"


def test_a_look_goes_through_cortex_and_back_while_the_loop_waits():
    rt = made(TWO, answer=asks())
    shown_start(rt)
    tick(rt)
    [k] = saved(rt).looks
    assert (k.state, k.start_ref, k.domain, k.why) == ("asked", "want:charger", "intention", "where did it go")
    [(kind, act)] = acts(rt)
    assert kind == "act_opened" and act["object_ref"] == f"prime_request:{k.request_id}" and act["parent_act_id"]
    assert rt.bus.verb_runs == 1 and "move commission_look from want:charger" in notes(rt)[0]
    # The same request once more, after the thought: nothing changes.
    before = rt.agenda.seq
    assert asyncio.run(rt.take_look(k)).status == "unchanged" and rt.agenda.seq == before
    # It ends: the act closes on what came back, once.
    rt.page = {**rt.page, "findings": [*TWO, finding("f", request_id=k.request_id, started_by_prime=True)],
               "looks": [{"request_id": k.request_id, "state": "done", "at": T0.isoformat()}]}
    tick(rt, 2)
    tick(rt, 2)
    [close] = [a for k_, a in acts(rt) if k_ == "act_closed"]
    assert close["outcome"]["value"] == 1.0 and "found 1: finding f" in close["outcome"]["note"]


def test_a_look_nobody_waits_for_is_refused():
    rt = made()
    tick(rt)
    sent = CommissionedLookV1(request_id="r9", start_ref="want:charger", domain="memory", why="w", asked_at=T0, thought_id="t")
    assert asyncio.run(rt.take_look(sent)).status == "refused" and not rt.agenda.looks
    rt._looks_waited["r9"] = sent
    other = sent.model_copy(update={"start_ref": "m:other"})
    assert asyncio.run(rt.take_look(other)).status == "refused" and not rt.agenda.looks


def test_no_answer_from_cortex_is_not_a_yes_and_is_not_tried_again():
    rt = made(TWO, answer=asks())
    shown_start(rt)
    rt.bus.post = lambda url, body, timeout: (_ for _ in ()).throw(TimeoutError("slow"))
    rt.bus.break_reply = True
    tick(rt)
    assert not rt.agenda.looks and rt.bus.verb_runs == 1 and rt._looks_waited == {}
    assert [k for k, _ in acts(rt)] == ["act_opened", "act_closed"]
    assert acts(rt)[1][1]["outcome"]["value"] == 0.0 and "outcome_unknown" in acts(rt)[1][1]["outcome"]["note"]
    assert "no explorer was asked" in rt.state.recent_outcomes[-1] and "move refused" in notes(rt)[0]
    sent = CommissionedLookV1.model_validate({**rt.bus.sent[0].payload["context"]["skill_args"]["look"]})
    assert asyncio.run(rt.take_look(sent)).status == "refused"          # too late


def test_a_lost_reply_about_a_look_that_is_on_the_agenda_is_not_a_failure():
    rt = made(TWO, answer=asks())
    shown_start(rt)
    rt.bus.break_reply = True
    tick(rt)
    assert len(rt.agenda.looks) == 1 and [k for k, _ in acts(rt)] == ["act_opened"]


@pytest.mark.parametrize("move, why", [
    (asks(start_ref="made:up")["move"], "a look starts from a ref shown in"), (asks(why="")["move"], "needs a why"),
    ({"kind": "steer", "action": "stop", "thread_id": "gone", "reason": "x"}, "the frame showed no thread"),
    ({"kind": "request_review", "pr": 1}, "is not a move you have")])
def test_a_move_that_can_not_go_is_told_and_costs_nothing(move, why):
    rt = made(TWO, answer={"reading": "still here", "concerns": {}, "move": move})
    shown_start(rt)
    tick(rt)
    assert why in rt.state.recent_outcomes[-1] and rt.bus.verb_runs == 0 and not acts(rt)
    assert rt.state.last_reading == "still here" and rt.agenda.threads[0].state == "taken_up"


def test_the_self_monitor_gate_holds_both_moves():
    rt = made(TWO, answer=asks())
    shown_start(rt)
    seen = []

    async def failing(verb, ref, **kw):
        seen.append((verb, ref.split(":")[0]))
        if verb != "look":
            return None
        return SimpleNamespace(admit=False, probe=False, faculty="act.prime.look", status="failing", reason="track_record_failing", label=lambda: "failing")
    rt._gate_decide = failing
    tick(rt)
    assert ("look", "prime_request") in seen and rt.bus.verb_runs == 0 and not acts(rt)
    assert "my move was not sent" in rt.state.recent_outcomes[-1]


# --- D6: steer


def test_a_steer_reaches_the_agenda_is_an_act_and_closes_when_it_worked():
    rt = made(TWO)

    def answers():
        rt.llm.answer = {**IDLE, "move": {"kind": "steer", "action": "stop", "thread_id": rt.agenda.threads[0].thread_id, "reason": "enough"}}
    rt.llm.on_call = answers
    tick(rt)
    [d] = saved(rt).directions
    assert (d.action, d.by) == ("stop", "prime") and set(d.applies_to) == {"work_chain:chain-a", "work_chain:chain-b"}
    assert rt.bus.verb_runs == 0 and [k for k, _ in acts(rt)] == ["act_opened"]
    rt.page = {**rt.page, "findings": [finding("a", chain_closed=True), finding("b", chain_closed=True)]}
    tick(rt, 2)
    tick(rt, 2)
    assert [k for k, _ in acts(rt)] == ["act_opened", "act_closed"] and acts(rt)[1][1]["outcome"]["value"] == 1.0


def test_a_stop_of_work_that_is_over_is_refused():
    rt = made([finding("a", chain_closed=True), finding("b", chain_closed=True)])

    def answers():
        rt.llm.answer = {**IDLE, "move": {"kind": "steer", "action": "stop", "thread_id": rt.agenda.threads[0].thread_id, "reason": "enough"}}
    rt.llm.on_call = answers
    tick(rt)
    assert rt.agenda.directions == [] and "over already" in rt.state.recent_outcomes[-1] and not acts(rt)


def test_a_stop_of_a_thread_stops_the_look_asked_for_about_it():
    rt = made(TWO)
    shown_start(rt)

    def commissions():
        rt.llm.answer = asks(thread_id=rt.agenda.threads[0].thread_id)
    rt.llm.on_call = commissions
    tick(rt)
    [k] = rt.agenda.looks

    def stops():
        rt.llm.answer = {**IDLE, "move": {"kind": "steer", "action": "stop", "thread_id": k.thread_id, "reason": "enough"}}
    rt.llm.on_call = stops
    closed = [finding("a", chain_closed=True), finding("b", chain_closed=True)]
    rt.page = {**rt.page, "findings": [*closed, finding("c")]}          # new support: it is ripe again
    tick(rt, 10)
    assert f"prime_request:{k.request_id}" in saved(rt).directions[-1].applies_to
    rt.page = {**rt.page, "findings": [*closed, finding("c", chain_closed=True)]}
    tick(rt, 2)
    stop = [a["outcome"] for kind, a in acts(rt) if kind == "act_closed" and a["object_ref"].startswith("steer:")]
    assert stop == []           # the look still runs, so the stop has not worked yet
    rt.page = {**rt.page, "looks": [{"request_id": k.request_id, "state": "done", "at": T0.isoformat()}]}
    tick(rt, 2)
    [stop] = [a["outcome"] for kind, a in acts(rt) if kind == "act_closed" and a["object_ref"].startswith("steer:")]
    assert stop["value"] == 1.0


def test_an_answer_that_closes_the_thread_of_the_look_in_the_same_thought_costs_no_act():
    rt = made(TWO)
    shown_start(rt)

    def both():
        t = rt.agenda.threads[0].thread_id
        rt.llm.answer = {**asks(thread_id=t), "threads": [{"thread_id": t, "action": "set_aside", "reason": "known"}]}
    rt.llm.on_call = both
    tick(rt)
    assert rt.bus.verb_runs == 0 and not acts(rt) and "not open any more" in rt.state.recent_outcomes[-1]


def test_a_look_is_not_closed_as_empty_while_the_findings_can_not_be_read():
    rt = made(TWO, answer=asks())
    shown_start(rt)
    tick(rt)
    rid = rt.agenda.looks[0].request_id
    done = {"request_id": rid, "state": "done", "at": T0.isoformat()}

    def page(url):
        if "since=" in url and len(rt.asked) % 2 == 0:
            return {**first, "more": True}
        raise TimeoutError("slow")
    first = {"findings": TWO, "regions": {}, "looks": [done]}
    rt.page = page
    rt.asked.clear()
    rt.asked.append("-")
    tick(rt, 20)
    assert rt.agenda.looks[0].state == "done" and rt.findings_error
    assert [k for k, _ in acts(rt)] == ["act_opened"]
    rt.page = {**first, "more": False, "findings": [*TWO, finding("f", request_id=rid, started_by_prime=True)]}
    tick(rt, 2)
    assert [a["outcome"]["value"] for k, a in acts(rt) if k == "act_closed"] == [1.0]


def test_a_chain_known_to_be_over_stays_known():
    rt = made([finding("a", chain_closed=True), finding("b", chain_closed=True)])

    def keeps():
        rt.llm.answer = {**IDLE, "threads": [{"thread_id": rt.agenda.threads[0].thread_id, "action": "keep"}]}
    rt.llm.on_call = keeps
    tick(rt)
    rt.page = {**rt.page, "findings": []}
    tick(rt, 60 * 70)
    assert rt._closed_chains == {"chain-a", "chain-b"}


def test_a_fault_in_the_agenda_does_not_cost_the_tick():
    from orion.prime.wake import PrimeChangeV1
    rt = made(TWO)
    rt.state = rt.state.model_copy(update={"pending_changes": [PrimeChangeV1(text="x", code="binding")]})

    async def boom():
        raise RuntimeError("bad")
    rt._tell_accepts = boom
    tick(rt)
    assert len(rt.llm.calls) == 1 and rt._wake_thread is None


def test_a_thread_answered_during_the_last_save_starts_nothing():
    from app.prime_agenda import JuniperAnswerV1
    rt = made(TWO, presence=True, PRIME_HUNGER_NEEDS_ENABLED=True)
    asyncio.run(rt.load())
    step = rt._presence_step

    async def answered():
        await step()
        if rt._thinking and rt.agenda.threads[0].state == "ripe":
            await rt.juniper_answers(rt.agenda.threads[0].thread_id, JuniperAnswerV1(action="set_aside", reason="known"))
    rt._presence_step = answered
    tick(rt)
    assert rt.bids and not rt.llm.calls and rt.state.needs.thoughts_at == [] and rt._thinking is None


# --- accept


def changed():
    return finding("dev", ["chronicle:dock"], kind="deviation", names_prime_act=False, region_id="chronicle:dock", region_status="changed",
                   surprise_kind="kl", surprise_nats=3.0, independent=True, acts_checked=2)


def accepted(rt):
    from app.prime_agenda import JuniperAnswerV1
    return asyncio.run(rt.juniper_answers(rt.agenda.threads[0].thread_id, JuniperAnswerV1(action="accept")))


def test_an_accepted_change_is_told_to_the_sentinel_once():
    rt = made([changed()], PRIME_PREDICTION_URL="http://pred")
    plain, has = rt.get_json, {"at": None}
    rt.get_json = lambda url: {"regions": [{"region_id": "chronicle:dock", "accepted": {"accepted_at": has["at"]} if has["at"] else None}]} \
        if url == "http://pred/scouts/regions" else plain(url)
    tick(rt)
    fail = {"n": 1}

    def post(url, body):
        rt.posts.append((url, body))
        if fail["n"]:
            fail["n"] -= 1
            raise TimeoutError("slow")
        return {}
    rt._post_use = post
    accepted(rt)
    assert rt.posts == [("http://pred/scouts/regions/chronicle%3Adock/accept", {"accepted_by": "juniper", "ended": False})]
    has["at"] = rt.clock_box["now"].isoformat()      # it was stored, and only the reply was lost
    tick(rt, 2)
    tick(rt, 2)
    assert len(rt.posts) == 1


def test_an_accept_that_did_not_arrive_is_sent_again():
    rt = made([changed()], PRIME_PREDICTION_URL="http://pred")
    plain = rt.get_json
    rt.get_json = lambda url: {"regions": []} if url == "http://pred/scouts/regions" else plain(url)
    tick(rt)
    good = rt._post_use
    rt._post_use = lambda url, body: (_ for _ in ()).throw(TimeoutError("slow"))
    accepted(rt)
    assert not rt.posts
    rt._post_use = good
    tick(rt, 2)
    tick(rt, 2)
    assert len(rt.posts) == 1


@pytest.mark.parametrize("told", [True, False])
def test_a_restart_gives_up_an_old_accept_only_when_the_sentinel_does_not_have_it(told, caplog):
    rt = made([changed()], PRIME_PREDICTION_URL="http://pred")
    plain, has = rt.get_json, {"at": None}
    rt.get_json = lambda url: {"regions": [{"region_id": "chronicle:dock", "accepted": {"accepted_at": has["at"]} if has["at"] else None}]} \
        if url == "http://pred/scouts/regions" else plain(url)
    tick(rt)
    accepted(rt)
    if told:
        has["at"] = rt.clock_box["now"].isoformat()
    rt.posts.clear()
    rt._accepts_done, rt._accepts_tried_at = set(), None      # what a restart loses
    tick(rt, 60 * 3)
    assert ("prime_accept_given_up" in caplog.text) is not told
    assert rt.posts == [] and len(rt._accepts_done) == 1


# --- HTTP


def client(rt, monkeypatch, host):
    from fastapi.testclient import TestClient

    import app.main as main
    monkeypatch.setattr(main, "prime_runtime", rt)
    if rt is not None:  # conftest loads ``app`` anew for each test, and this loop's class is from the first load
        monkeypatch.setattr(main, "AgendaUnread", type(rt).agenda_view.__globals__["AgendaUnread"])
    monkeypatch.setattr(main, "gateway", lambda: "172.18.0.1")

    async def from_host(scope, receive, send):  # CI's Starlette has no ``TestClient(client=...)``
        await main.app({**scope, "client": (host, 5)} if scope["type"] == "http" else scope, receive, send)

    return TestClient(from_host)


def test_the_agenda_route_tells_unread_from_empty(monkeypatch):
    rt = made([finding("a")])
    http = client(rt, monkeypatch, "172.18.0.9")
    assert http.get("/agenda").status_code == 503
    tick(rt)
    got = http.get("/agenda").json()
    assert PrimeAgendaV1.model_validate(got["agenda"]) == rt.agenda
    assert got["findings_error"] is None and got["wakes"] is True and (got["wakes_used_24h"], got["wakes_budget"]) == (0, 8)
    assert client(None, monkeypatch, "172.18.0.9").get("/agenda").status_code == 503
    assert client(made(PRIME_EXPLORER_URL=""), monkeypatch, "172.18.0.9").get("/agenda").status_code == 404


def test_only_juniper_answers_over_http(monkeypatch):
    rt = made([finding("a")])
    tick(rt)
    t = rt.agenda.threads[0].thread_id
    body = {"action": "keep", "reason": "mine"}
    for host in ("172.18.0.9", "172.17.0.1", "not-an-address"):
        assert client(rt, monkeypatch, host).post(f"/agenda/{t}/answer", json=body).status_code == 403, host
    assert rt.agenda.items[0].state == "open"
    hub = client(rt, monkeypatch, "172.18.0.1")
    assert hub.post("/agenda/nothing/answer", json=body).status_code == 404
    assert hub.post(f"/agenda/{t}/answer", json={"action": "love"}).status_code == 422
    refused = hub.post(f"/agenda/{t}/answer", json={"action": "set_aside"})
    assert refused.status_code == 409 and "needs a reason" in refused.json()["detail"]
    ok = hub.post(f"/agenda/{t}/answer", json=body)
    assert ok.status_code == 200 and ok.json()["saved"] is True and ok.json()["seq"] == saved(rt).seq
    i = saved(rt).items[0]
    assert (i.outcome, i.direction.by, i.prime_answer) == ("kept", "juniper", None)


def test_juniper_stops_a_look_prime_asked_for_by_its_request_id(monkeypatch):
    rt = made(TWO, answer=asks())
    shown_start(rt)
    tick(rt)
    rid = rt.agenda.looks[0].request_id
    got = client(rt, monkeypatch, "192.168.1.5").post(f"/agenda/{rid}/answer", json={"action": "stop", "reason": "enough"})
    assert got.status_code == 200 and saved(rt).directions[-1].applies_to == [f"prime_request:{rid}"]


def test_juniper_is_told_when_there_is_nothing_left_to_stop(monkeypatch):
    rt = made([finding("a")])
    tick(rt)
    t = rt.agenda.threads[0]
    stop = {"action": "stop", "reason": "enough"}
    hub = client(rt, monkeypatch, "172.18.0.1")
    rt._closed_chains = {i.chain_id for i in rt.agenda.items if i.chain_id}
    assert rt._closed_chains
    got = hub.post(f"/agenda/{t.thread_id}/answer", json=stop)
    assert got.status_code == 409 and "over already" in got.json()["detail"] and rt.agenda.directions == []
    rt._closed_chains = set()
    assert hub.post(f"/agenda/{t.thread_id}/answer", json=stop).status_code == 200 and rt.agenda.directions[-1].action == "stop"


def test_the_gateway_is_read_from_the_route_table(tmp_path):
    from app.caller import gateway
    f = tmp_path / "route"
    f.write_text("Iface Destination Gateway Flags\neth0 000012AC 00000000 0001\neth0 00000000 010012AC 0003\n")
    assert gateway(f) == "172.18.0.1"
    assert gateway(tmp_path / "none") is None


# --- D5: the section in the loop


def test_the_section_is_in_every_thought_and_a_read_that_crashes_does_not_lose_it():
    rt = made([finding("a")])
    rt.state = rt.state.model_copy(update={"last_thought_at": None})
    tick(rt)
    frame = rt.llm.calls[0]["user_prompt"]
    assert "WHAT YOUR PROCESSES ARE DOING:" in frame and "finding a" in frame and "UNDER WAY: could not be read (there is no database address)" in frame

    async def boom():
        raise RuntimeError("bad")
    rt = made([finding("a")])
    rt.state = rt.state.model_copy(update={"last_thought_at": None})
    tick(rt)
    rt._read_working_context = boom
    rt._read_held = lambda: asyncio.sleep(0, [])
    from orion.prime.wake import PrimeChangeV1
    rt.state = rt.state.model_copy(update={"pending_changes": [PrimeChangeV1(text="x", code="binding")]})
    tick(rt, 10)
    assert len(rt.llm.calls) == 2 and "This section could not be built (RuntimeError)" in rt.llm.calls[1]["user_prompt"]


def test_no_query_of_the_section_reads_the_mode_of_a_look():
    from app import process_reads
    assert "mode" not in process_reads.LOOKS_SQL and "*" not in process_reads.LOOKS_SQL


def test_agenda_wake_surfaces_waking_thread_in_what_changed_and_records_answer():
    """Live 2026-12-17..12-20 shape (issue #5158): two independent closed-chain findings ripen a thread,
    wake Prime on the agenda road, and Prime's prompt + frame make the wake and answer actions explicit."""
    closed_two = [finding("a", chain_closed=True), finding("b", chain_closed=True)]
    rt = made(closed_two)

    def answer_waking(system_prompt, user_prompt, **_):
        tid = rt.agenda.threads[0].thread_id
        return {
            "reading": f"Thread {tid} woke this thought; keeping it to watch for more.",
            "pick": "none",
            "concerns": {"keep": [], "add": [], "drop": []},
            "threads": [{"thread_id": tid, "action": "keep", "reason": "two independent sources worth following"}],
            "move": None,
        }, None, {}

    rt.llm.request_json = lambda **kw: (rt.llm.calls.append(kw), answer_waking(**kw))[1]
    tick(rt)

    assert len(rt.llm.calls) == 1
    call = rt.llm.calls[0]
    tid = rt.agenda.threads[0].thread_id
    what_changed = call["user_prompt"].split("WHAT CHANGED SINCE YOUR LAST THOUGHT:\n", 1)[1].split("\n\n", 1)[0]
    assert f"explorer thread {tid} became ready and started this thought" in what_changed
    assert "(nothing)" not in what_changed
    assert "its work closed before any answer" not in call["user_prompt"]
    assert "The one move you have today:" not in call["system_prompt"]
    assert "5. check WHAT YOUR PROCESSES ARE DOING:" in call["system_prompt"]
    assert '"action": "keep" | "set_aside" | "join" | "split"' in call["system_prompt"]
    assert '"split" | "accept"' not in call["system_prompt"]

    # The answer is stored on both open findings while preserving prime_answer='none_before_close'.
    after = saved(rt)
    assert all(i.direction is not None and i.direction.action == "keep" and i.outcome == "kept"
               and i.prime_answer == "none_before_close" for i in after.items)
    assert any("threads keep=1" in n for n in notes(rt))


def test_accept_is_advertised_only_when_a_region_finding_is_shown_and_refusals_land_in_act_note():
    """Round 1 review (PR #5548 Q3 & Q4): advertise accept only when a shown item has a region_id,
    and carry the refusal reason onto the durable thought act close note (grammar_acts.outcome_note)."""
    # 1. A region finding turns accept_threads=True in the system prompt.
    region_two = [finding("r1", kind="deviation", region_id="chronicle:chat", region_status="changed",
                          surprise_kind="surprisal", surprise_nats=4.0, independent=True, names_prime_act=False, acts_checked=1),
                  finding("r2", ["want:charger"], kind="connection", upstream="up2")]
    rt_region = made(region_two)
    rt_region.llm.answer = IDLE
    tick(rt_region)
    assert '"action": "keep" | "set_aside" | "join" | "split" | "accept"' in rt_region.llm.calls[0]["system_prompt"]

    # 2. A refused answer (e.g. accept on a non-region thread) records its reason in the durable act note.
    rt = made(TWO)

    def try_bad_accept(system_prompt, user_prompt, **_):
        tid = rt.agenda.threads[0].thread_id
        return {**IDLE, "threads": [{"thread_id": tid, "action": "accept", "reason": "looks normal"}]}, None, {}

    rt.llm.request_json = lambda **kw: (rt.llm.calls.append(kw), try_bad_accept(**kw))[1]
    tick(rt)
    tid = rt.agenda.threads[0].thread_id
    note = notes(rt)[0]
    assert "threads not_carried_out=1" in note
    assert f"accept {tid}: it names something that is not open there any more)" in note


def test_multiple_thread_refusals_each_get_a_capped_slot_in_durable_act_note():
    """Round 2 review (PR #5548 Q3): 3-5 refusals must each keep their own slot in grammar_acts.outcome_note
    (surviving PrimeRuntime._thought_close_note's base[:500] cut), and 6+ record a +N more suffix."""
    rt = made(TWO)

    def six_refusals(system_prompt, user_prompt, **_):
        tid = rt.agenda.threads[0].thread_id
        return {
            **IDLE,
            "threads": [
                {"thread_id": tid, "action": "accept", "reason": "looks normal"},
                {"thread_id": tid, "action": "bogus", "reason": "try"},
                {"thread_id": tid, "action": "stop", "reason": "halt"},
                {"thread_id": "missing000000000", "action": "keep", "reason": "x"},
                {"thread_id": tid, "action": "set_aside"},
                {"thread_id": tid, "action": "split", "item_ids": []},
            ],
        }, None, {}

    rt.llm.request_json = lambda **kw: (rt.llm.calls.append(kw), six_refusals(**kw))[1]
    tick(rt)
    tid = rt.agenda.threads[0].thread_id
    note = notes(rt)[0]
    assert "threads not_carried_out=6" in note
    assert f"bogus {tid}: the answers are keep, set_aside, join, split, accept" in note
    assert f"stop {tid}: it is a steer, which is a move of its own" in note
    assert f"accept {tid}: it names something that is not open there any more" in note
    assert "keep missing000000000: a thread it was not shown" in note
    assert f"set_aside {tid}: set_aside needs a reason" in note
    assert "+1 more)" in note
    told = rt.state.recent_outcomes[-1]
    assert "+1 more" in told and "set_aside needs a reason" in told


# --- Expecting: guesses that keep going wrong


def misses(rt, answer):
    """``answer``: what orion-durable-runs says at /expecting/findings (an exception: its failure)."""
    plain, asked = rt.get_json, []

    def get_json(url):
        if "/expecting/findings" not in url:
            return plain(url)
        asked.append(url)
        if isinstance(answer, BaseException):
            raise answer
        return answer
    rt.get_json = get_json
    return asked


def missed(n):
    return finding(f"miss-exp_{n}", ("guess_family:promise", f"expectation_result:exp_{n}"), kind="contradiction", chain_id="misses-1", domain="intention")


def test_three_misses_on_one_thing_reach_the_agenda_as_one_ripe_thread_once():
    rt = made()
    asked = misses(rt, {"findings": [missed(n) for n in range(3)]})
    tick(rt)
    agenda = saved(rt)
    [thread] = agenda.threads
    assert thread.support_count == 3 and thread.taken_up_at is not None  # it was ripe, and this very thought was shown it
    assert asked and "since=" in asked[0]
    tick(rt, 2)
    assert len(saved(rt).items) == 3 and len(saved(rt).threads) == 1


def test_a_miss_does_not_hide_a_finding_made_while_the_explorers_could_not_be_read():
    """Out for longer than the 72 h that are read again. The next read must start where the last good one ended."""
    rt = made([finding("a")])
    misses(rt, {"findings": []})
    tick(rt)
    read = saved(rt).read_up_to
    rt.page = RuntimeError("down")
    late = [{**missed(n), "found_at": (rt.clock_box["now"] + timedelta(hours=79)).isoformat()} for n in range(3)]
    misses(rt, {"findings": late})
    tick(rt, 80 * 60)
    assert len(saved(rt).items) >= 3 and saved(rt).read_up_to == read


@pytest.mark.parametrize("answer", [RuntimeError("down"), {"other": 1}, {"findings": [{"finding_id": "x"}]}])
def test_misses_that_cannot_be_read_cost_nothing_else(answer):
    rt = made([finding("a")])
    misses(rt, answer)
    tick(rt)
    assert [i.finding_id for i in saved(rt).items] == ["a"]
