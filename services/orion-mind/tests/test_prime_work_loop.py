"""Investigations and reviews in Prime's running loop (issue #5159, step 7b). orion-durable-runs is a dictionary here; the real one is in
tests/test_prime_investigation_loop_postgres.py."""

from __future__ import annotations

import asyncio
import urllib.parse
from datetime import timedelta

import pytest

from orion.core.bus.async_service import RpcPublishedToNobody
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.exploration import commission_work as cw
from orion.orion_day.whole_self import build_prime_day
from orion.schemas.agenda import PRIME_AGENDA_KEY
from test_prime_agenda_loop import IDLE, T0, TWO, CortexBus, acts, finding, made, notes, saved, shown_start, tick

ON = {"PRIME_INVESTIGATIONS_ENABLED": True, "PRIME_REVIEW_REQUESTS_ENABLED": True}
ANSWER = {"kind": "investigation", "verdict": "not_connected", "claim": "They only share a day.", "refs_for": [], "refs_against": ["rec:x"],
          "still_open": ["who moved it"], "would_be_false_if": "a record names both", "opened": 3}


class WorkBus(CortexBus):
    """Runs the real verb. ``runs``: what orion-durable-runs holds, by request_id. ``no``: why it refuses."""

    def __init__(self):
        super().__init__()
        self.runs, self.no, self.saved_first, self.nobody = {}, None, None, False

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec, require_listener=False):
        if not channel.startswith("orion:cortex:"):
            return await super().rpc_request(channel, envelope, reply_channel=reply_channel, timeout_sec=timeout_sec)
        if self.nobody:
            assert require_listener
            raise RpcPublishedToNobody("no listener on the channel: request published to nobody")
        self.verb_runs += 1
        self.sent.append(envelope)

        def post(url, body, timeout):
            assert url.endswith("/exploration/commissions")
            self.saved_first = body["request_id"] in self.redis.kv[PRIME_AGENDA_KEY]
            if self.no:
                return {"request_id": body["request_id"], "status": "refused", "reason": self.no}
            self.runs[body["request_id"]] = {"request_id": body["request_id"], "ask": body["ask"], "state": "running", "at": T0.isoformat()}
            return {"request_id": body["request_id"], "status": "accepted"}
        said = cw.forward(args=envelope.payload["context"]["skill_args"], origin={"trigger_source": envelope.payload["args"]["trigger_source"]},
                          runs_url="http://runs", timeout_sec=2, post=self.post or post)
        if self.break_reply:
            raise TimeoutError("no reply")
        reply = BaseEnvelope(kind="x", source=ServiceRef(name="cortex-exec"), payload={
            "ok": True, "result": {"steps": [{"result": {cw.SKILL: {"metadata": {"skill_result": said}}}}]}})
        return {"data": reply.model_dump(mode="json")}


def world(kind="investigate", **settings):
    rt = made(TWO, bus=WorkBus(), **{**ON, **settings})
    shown_start(rt)

    def answers():
        t = rt.agenda.threads[0]
        rt.llm.answer = {**IDLE, "move": {"kind": kind, "thread_id": t.thread_id, "question": "do they belong together?",
                                          **({"item_id": t.item_ids[0]} if kind == "request_review" else {})}}
    rt.llm.on_call = answers
    reads, plain = [], rt.get_json

    def get_json(url):
        if "/exploration/commissions" not in url:
            return plain(url)
        reads.append(url)
        if isinstance(rt.runs_down, Exception):
            raise rt.runs_down
        ids = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["request_id"]
        return {"reports": [rt.bus.runs[i] for i in ids if i in rt.bus.runs], "unknown": [i for i in ids if i not in rt.bus.runs]}
    rt.get_json, rt.work_reads, rt.runs_down = get_json, reads, None
    return rt


def then_quiet(rt):
    rt.llm.on_call, rt.llm.answer = None, IDLE


def day(rt):
    """What the day record says Prime did in the first thought, from the acts as the ledger would keep them."""
    rows = {}
    for kind, a in rt.bus.acts():
        row = rows.setdefault(a["act_id"], {**{k: a.get(k) for k in ("act_id", "verb", "object_ref", "parent_act_id")}, "outcome_note": None, "opened_at": T0, "closed_at": None})
        if kind == "act_closed" and row["closed_at"] is None:
            row |= {"outcome_note": a["outcome"]["note"], "closed_at": T0}
    return build_prime_day(list(rows.values()), []).thoughts[0].did


SAID = {"investigate": "I asked for one of my threads to be investigated.", "request_review": "I asked my replicant to review a finding."}


@pytest.mark.parametrize("kind", SAID)
def test_nobody_listening_is_a_plain_refusal(kind):
    rt = world(kind)
    rt.bus.nobody = True
    tick(rt)
    [w] = saved(rt).work
    assert (w.state, w.reason) == ("refused", "no cortex worker is listening, so nothing was sent")
    assert "move refused" in notes(rt)[0] and SAID[kind] not in (day(rt) or "")
    then_quiet(rt)
    rt.bus.nobody = False
    tick(rt, 30)
    assert rt.bus.verb_runs == 0 and rt.work_reads == [] and SAID[kind] not in (day(rt) or "")


@pytest.mark.parametrize("kind", SAID)
def test_a_refusal_in_the_gates_record_keeps_what_prime_asked(kind):
    rt = world(kind, PRIME_GATE_ENABLED=True)
    rt.bus.no, told = "another one is under way", []

    async def keep(request):
        told.append(request)
    rt._tell_gate = keep
    tick(rt)
    [got] = [r for r in told if r.what == "refused"]
    assert (got.kind, got.why) == (kind, "do they belong together?") and "another one is under way" in got.reason


@pytest.mark.parametrize("kind", SAID)
def test_the_day_record_says_it_was_asked_for_only_when_it_started(kind):
    rt = world(kind)
    tick(rt)
    assert day(rt) == SAID[kind]        # orion-durable-runs took it

    def lost(rt, **kw):
        for k, v in kw.items():
            setattr(rt.bus, k, v)
        tick(rt)
        assert "no answer that it started" in notes(rt)[0] and "move refused" not in notes(rt)[0] and day(rt) is None
        then_quiet(rt)
        return rt
    for rt in (lost(world(kind), break_reply=True, no="investigations are switched off"),
               lost(world(kind), post=lambda *a: (_ for _ in ()).throw(TimeoutError("slow")))):
        tick(rt, 60)
        assert saved(rt).work[0].reason == "it never started, and it is not tried again" and day(rt) is None
    rt = lost(world(kind), break_reply=True)
    [w] = saved(rt).work
    rt.bus.runs[w.request_id] |= {"state": "failed", "reason": "2 tries at one step gave no usable answer"}
    tick(rt, 2)
    assert day(rt) == SAID[kind]        # it did start, and that was heard later


def test_an_investigation_is_saved_sent_followed_and_its_end_starts_one_thought():
    rt = world()
    tick(rt)
    [w] = saved(rt).work
    assert (w.state, w.ask, set(w.finding_ids)) == ("asked", "investigate", {"a", "b"}) and rt.bus.verb_runs == 1 and rt.bus.saved_first
    assert "move investigate thread" in notes(rt)[0] and [k for k, _ in acts(rt)] == ["act_opened"]
    then_quiet(rt)
    tick(rt, 2)
    assert saved(rt).work[0].state == "running" and len(notes(rt)) == 1         # under way starts no thought
    tick(rt, 0)
    assert len(rt.work_reads) == 1      # once a minute
    rt.bus.runs[w.request_id] |= {"state": "done", "answer": ANSWER}
    tick(rt, 30)
    assert len(notes(rt)) == 2 and "thread:investigation_closed" in notes(rt)[1]
    assert "They only share a day." in rt.llm.calls[-1]["user_prompt"] and saved(rt).work[0].seen_at
    [close] = [a["outcome"] for k, a in acts(rt) if k == "act_closed"]
    assert close["value"] == 1.0 and "not connected" in close["note"]
    n = len(rt.work_reads)
    tick(rt, 30)
    assert len(notes(rt)) == 2 and len(rt.work_reads) == n      # it woke Prime once, and nothing is asked about it any more


def test_a_review_waits_for_the_next_thought():
    rt = world("request_review")
    tick(rt)
    [w] = saved(rt).work
    assert w.ask == "review" and len(w.finding_ids) == 1
    then_quiet(rt)
    rt.bus.runs[w.request_id] |= {"state": "done", "answer": {"kind": "review", "stance": "refuse", "reason": "no record says so"}}
    tick(rt, 30)
    assert (saved(rt).work[0].outcome, saved(rt).work[0].seen_at) == ("refuse", None) and len(notes(rt)) == 1


def test_a_refusal_is_kept_with_its_reason_told_and_closes_the_act():
    rt = world()
    rt.bus.no = "4 investigations were started in the last 24 hours"
    tick(rt)
    [w] = saved(rt).work
    assert (w.state, w.reason) == ("refused", rt.bus.no) and rt.bus.no in rt.state.recent_outcomes[-1] and "move refused" in notes(rt)[0]
    then_quiet(rt)
    tick(rt, 2)
    assert [a["outcome"]["value"] for k, a in acts(rt) if k == "act_closed"] == [0.0] and rt.work_reads == []


def test_a_refusal_is_told_once():
    rt = world()
    rt.bus.no = "4 investigations were started in the last 24 hours"
    tick(rt)
    assert saved(rt).work[0].seen_at == T0      # the thought that asked was told
    then_quiet(rt)
    rt.page["findings"] += [finding("c"), finding("d")]
    tick(rt, 60)
    assert len(rt.llm.calls) == 2
    frame = rt.llm.calls[-1]["user_prompt"]
    assert frame.count(rt.bus.no) == 1 and "WHAT YOU ASKED ABOUT A THREAD" not in frame


def test_the_records_of_the_answer_that_started_the_thought_are_opened_for_its_words():
    """Older ends wait too. The words of the refs are read before the frame is built, so that read must know which thread started the thought."""
    rt = world()
    tick(rt)
    then_quiet(rt)
    [w] = rt.agenda.work
    old = [w.model_copy(update={"request_id": f"x{n}", "thread_id": "another", "state": "failed", "reason": "no answer", "ended_at": T0}) for n in range(4)]
    rt.agenda = rt.agenda.model_copy(update={"work": [w, *old]})
    asked = []
    rt.query_processes = lambda dsn, sql, args: asked.extend(args.get("refs", [])) or []
    rt.s.PRIME_ATTENTION_SCHEMA_PG_DSN = "postgresql://never-opened"
    rt.bus.runs[w.request_id] |= {"state": "done", "answer": ANSWER}
    tick(rt, 30)
    assert len(notes(rt)) == 2 and "thread:investigation_closed" in notes(rt)[1] and "rec:x" in asked


def test_a_lost_reply_and_a_restart_find_the_run_and_start_no_second_one():
    rt = world()
    rt.bus.break_reply = True
    tick(rt)
    assert saved(rt).work[0].state == "asked" and rt.bus.verb_runs == 1
    again = world()
    again.bus.redis.kv[PRIME_AGENDA_KEY], again.bus.runs = rt.bus.redis.kv[PRIME_AGENDA_KEY], rt.bus.runs
    then_quiet(again)
    tick(again, 2)
    assert saved(again).work[0].state == "running" and again.bus.verb_runs == 0 and len(again.bus.runs) == 1


def test_work_that_never_started_says_so_and_a_service_that_is_down_ends_nothing():
    rt = world()
    rt.bus.post = lambda *a: (_ for _ in ()).throw(TimeoutError("slow"))
    tick(rt)
    then_quiet(rt)
    rt.runs_down = ConnectionError("down")
    tick(rt, 60)
    assert saved(rt).work[0].state == "asked"
    rt.runs_down = None
    tick(rt, 2)
    assert (saved(rt).work[0].state, saved(rt).work[0].reason) == ("failed", "it never started, and it is not tried again")


def test_more_open_work_than_one_read_may_name_is_read_in_parts():
    rt = world("request_review")
    tick(rt)
    then_quiet(rt)
    [w] = rt.agenda.work
    more = [w.model_copy(update={"request_id": f"x{n}"}) for n in range(20)]
    rt.agenda = rt.agenda.model_copy(update={"work": [w, *more]})
    for x in [w, *more]:
        rt.bus.runs[x.request_id] = {"request_id": x.request_id, "ask": "review", "state": "failed", "reason": "no answer", "at": T0.isoformat()}
    tick(rt, 2)
    assert [url.count("request_id=") for url in rt.work_reads] == [20, 1] and {x.state for x in rt.agenda.work} == {"failed"}


def test_nothing_is_sent_when_the_agenda_can_not_be_saved():
    rt = world()
    rt._save_agenda = lambda: asyncio.sleep(0, False)
    tick(rt)
    assert rt.bus.verb_runs == 0 and rt.agenda.work[0].state == "refused" and "could not be saved" in rt.state.recent_outcomes[-1]


@pytest.mark.parametrize("kind", ["investigate", "request_review"])
def test_off_the_move_does_not_exist_and_nothing_is_asked_or_read(kind):
    rt = world(kind, PRIME_INVESTIGATIONS_ENABLED=False, PRIME_REVIEW_REQUESTS_ENABLED=False)
    tick(rt)
    assert f"{kind!r} is not a move you have" in rt.state.recent_outcomes[-1] and rt.bus.verb_runs == 0 and not acts(rt)
    asked = rt.llm.calls[-1]
    assert not any(k in asked["system_prompt"] + asked["user_prompt"] for k in ('"kind": "investigate"', "request_review", "WHAT YOU ASKED ABOUT"))
    tick(rt, 30)
    assert rt.work_reads == [] and '"work"' not in rt.bus.redis.kv[PRIME_AGENDA_KEY]


def test_switched_off_while_one_runs_its_end_is_still_heard():
    rt = world()
    tick(rt)
    [w] = saved(rt).work
    then_quiet(rt)
    rt.s.PRIME_INVESTIGATIONS_ENABLED = False
    rt.bus.runs[w.request_id] |= {"state": "failed", "reason": "it was switched off"}
    tick(rt, 2)
    assert (saved(rt).work[0].state, saved(rt).work[0].ended_at) == ("failed", T0 + timedelta(minutes=2))
