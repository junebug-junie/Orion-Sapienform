"""A curiosity run Prime asks for now, from the resident loop (app/prime_run_now_side.py; design
2026-12-23-prime-gate-and-email-design.md). Fake bus, model and Hub. Hub's side: services/orion-hub/tests/test_prime_gate_run_now_pg.py."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from orion.prime import gate, run_now
from orion.prime.acts import INVESTIGATE_LINE
from orion.schemas.prime_gate import PrimeGateRequestV1
from test_prime_attention_win_loop import think
from test_prime_gate_loop import WORDS, Hub, asking, tick
from test_prime_loop import MOVE, PENDING_FOCUS_PATH, T0

CURIOSITY = "http://hub:8080/api/prime/gate/curiosity"
NOW_MOVE = {**MOVE, "move": {**MOVE["move"], "now": True}}
JUNIPERS = {"focus_id": "f-j", "question": "What does the closet do at night?", "origin": "juniper"}
RUNS = "/curiosity/api/runs"


class GateHub(Hub):
    """Hub's gate for a run now: ``states``: what it says became of each ask."""

    def __init__(self):
        super().__init__()
        self.said, self.ended = "waiting", "stopped"

    def __call__(self, url, body):
        out = super().__call__(url, body)
        if body.get("kind") == "curiosity_now" and out.get("status") == "stored":
            out["state"] = self.said if body["what"] == "start" else self.ended
        return out


def now_world(answer=None, *, holdback=0.0, info=None, focus=None):
    rt = asking()
    rt.hub = rt.post_json = GateHub()
    rt.s.PRIME_HOLDBACK_FRACTION = holdback
    rt.info = {"enabled": True, "per_day": 2, "started_today": 0, "asks": []} if info is None else info
    rt.waiting_focus, rt.runs = focus, []
    plain = rt.get_json

    def read(url, *a, **k):
        if url.endswith(PENDING_FOCUS_PATH):
            return {"available": True, "focus": rt.waiting_focus, "enabled": True}
        if url == CURIOSITY:
            if isinstance(rt.info, BaseException):
                raise rt.info
            return rt.info
        if RUNS in url:
            return {"available": True, "runs": rt.runs, "schedule": {"pending_focus": {"available": True, "focus": rt.waiting_focus}}}
        return plain(url, *a, **k)
    rt.get_json = rt.get_json_long = read
    rt.llm.answer = NOW_MOVE if answer is None else answer
    return rt


def starts(rt):
    return [r for r in rt.hub.asked if r.kind == "curiosity_now" and r.what == "start"]


def frame(rt, i=-1):
    return rt.llm.calls[i]["user_prompt"].split("CURIOSITY (whether")[1].split("\n\n")[0]


def hub_says(rt, state, reason=None, run_id=None):
    [ask] = [a for a in rt.run_now.asks]
    rt.info = {**rt.info, "asks": [{"gate_id": ask.gate_id, "focus_id": ask.focus_id, "state": state, "reason": reason, "run_id": run_id}]}


def test_the_ask_goes_to_the_gate_once_with_its_question_and_words_and_never_to_the_waiting_slot():
    rt = now_world({**NOW_MOVE, "to_juniper": WORDS})
    tick(rt)
    [req] = rt.hub.asked
    [nom] = rt.state.open_nominations
    assert (req.kind, req.what, req.gate_id, req.act_id) == ("curiosity_now", "start", nom.act_id, nom.act_id)
    assert (req.curiosity.question, req.why) == (nom.question, nom.why) and req.to_juniper.model_dump() == WORDS
    assert rt.bus.rpcs == [] and nom.queued is True and rt.run_now.asks[0].focus_id == nom.focus_id


def test_the_frame_and_the_reply_template_say_what_it_costs_and_what_is_left():
    rt = now_world({"reading": "x"}, info={"enabled": True, "per_day": 2, "started_today": 1, "hold": "Orion is in a conversation", "asks": []})
    tick(rt)
    said = frame(rt)
    assert "1 of 2 left today" in said and "would wait: Orion is in a conversation" in said and "queued the normal way" in said
    prompt = str(rt.llm.calls[0])
    assert '"now": false | true' in prompt and "email to Juniper" in prompt


def test_with_none_left_the_frame_says_it_starts_tomorrow():
    rt = now_world({"reading": "x"}, info={"enabled": True, "per_day": 2, "started_today": 2, "asks": []})
    tick(rt)
    assert "0 of 2 left today" in frame(rt) and "starts tomorrow" in frame(rt)


@pytest.mark.parametrize("info, why", [
    ({"enabled": False, "why_not": "curiosity is switched off", "per_day": 2, "started_today": 0, "asks": []}, "curiosity is switched off"),
    (OSError("HTTP Error 404: Not Found"), "404"),
])
def test_when_it_is_not_open_it_is_not_offered_the_frame_says_why_and_an_ask_is_refused_in_plain_words(info, why):
    rt = now_world(info=info)
    tick(rt)
    assert why in frame(rt) and '"now": false | true' not in str(rt.llm.calls[0])
    [req] = rt.hub.asked
    assert req.what == "refused" and why in req.reason and "queued the normal way" in req.reason
    assert rt.state.open_nominations == [] and rt.bus.rpcs == []


def test_with_the_gate_off_nothing_is_read_or_offered():
    rt = now_world()
    rt.s.PRIME_GATE_ENABLED = False
    tick(rt)
    assert rt.hub.asked == [] and rt.state.open_nominations == [] and '"now"' not in str(rt.llm.calls[0]) and "run of its own" not in frame(rt)


def test_junipers_waiting_question_does_not_block_it_and_is_not_touched():
    rt = now_world(focus=JUNIPERS)
    tick(rt)
    assert len(starts(rt)) == 1 and rt.bus.rpcs == [] and rt.waiting_focus == JUNIPERS
    assert "would leave that one where it is" in frame(rt)


def test_a_question_the_normal_way_is_still_refused_while_hers_waits():
    rt = now_world(MOVE, focus=JUNIPERS)
    tick(rt)
    assert rt.bus.rpcs == [] and rt.state.open_nominations == [] and rt.hub.asked[0].what == "refused"


@pytest.mark.parametrize("odd", [None, False, "false", "no", 1, {"x": 1}, []])
def test_only_true_asks_for_a_run_now_and_no_other_value_loses_the_move(odd):
    rt = now_world({**MOVE, "move": {**MOVE["move"], "now": odd}})
    tick(rt)
    assert starts(rt) == [] and len(rt.bus.rpcs) == 1


def test_a_held_back_question_is_not_sent_and_its_words_go_alone():
    rt = now_world({**NOW_MOVE, "to_juniper": WORDS}, holdback=1.0)
    tick(rt)
    [nom] = rt.state.open_nominations
    assert nom.arm == "control" and starts(rt) == [] and rt.run_now.asks == [] and rt.bus.rpcs == []
    assert [(r.kind, r.what) for r in rt.hub.asked] == [("tell_juniper", "start")]


def test_an_ask_hub_did_not_store_is_kept_and_sent_again_the_same():
    rt = now_world()
    rt.hub.gate = "unavailable"
    tick(rt)
    assert rt.hub.asked == [] and rt.state.open_nominations[0].queued is None
    saved = run_now.PrimeRunNowStateV1.model_validate_json(rt.bus.redis.kv[run_now.STATE_KEY])
    assert saved.asks[0].stored is False
    rt.hub.gate = "stored"
    asyncio.run(rt._run_now_upkeep(T0 + timedelta(minutes=2)))
    asyncio.run(rt._run_now_upkeep(T0 + timedelta(minutes=4)))
    [req] = starts(rt)
    assert req == saved.asks[0].request and rt.run_now.asks[0].stored


def test_a_waiting_ask_is_not_settled_as_gone_and_the_frame_says_what_it_waits_for():
    rt = now_world()
    tick(rt)
    hub_says(rt, "waiting", "Orion is tired")
    for m in (60, 120, 180):
        think(rt, T0 + timedelta(minutes=m), {"reading": "x"})
    assert len(rt.state.open_nominations) == 1
    said = frame(rt)
    assert "waits for a run of its own: Orion is tired" in said and "still queue a question the normal way" in said
    assert "a question of yours is still open" not in said


@pytest.mark.parametrize("state", ["did_not_work", "lost", "stopped"])
def test_an_ask_that_came_to_nothing_settles_its_question_with_hubs_reason(state):
    rt = now_world()
    tick(rt)
    act = rt.state.open_nominations[0].act_id
    hub_says(rt, state, "it never started: Orion is tired")
    rt.llm.answer = {"reading": "x"}
    tick(rt, 60)
    assert rt.state.open_nominations == [] and rt.run_now.asks == []
    assert any(act in str(p) and "came to nothing" in str(p) for p in rt.bus.published)


def finished(rt, run_id, minutes=70):
    [nom] = rt.state.open_nominations
    rt.runs = [{"run_id": run_id, "line": INVESTIGATE_LINE, "status": "completed", "started_at": (T0 + timedelta(minutes=minutes)).isoformat(),
                "outcome_kind": "finished", "journal_entry_id": "j", "focus": {"focus_id": nom.focus_id, "disposition": "explored", "status": "ran"}}]
    return nom


def test_a_question_is_settled_by_the_run_that_ran_and_not_by_one_that_was_lost():
    rt = now_world()
    tick(rt)
    hub_says(rt, "starting", "no receipt", "105710571057")
    rt.llm.answer = {"reading": "x"}
    tick(rt, 60)
    assert rt.state.open_nominations[0].run_id == "105710571057"
    hub_says(rt, "starting", "accepted", "4ea14ea14ea1")
    asyncio.run(rt._maybe_settle(T0 + timedelta(minutes=100)))
    assert rt.state.open_nominations[0].run_id == "4ea14ea14ea1"
    nom = finished(rt, "4ea14ea14ea1")
    asyncio.run(rt._maybe_settle(T0 + timedelta(minutes=140)))
    assert rt.state.open_nominations == [] and rt.run_now.asks == []
    said = rt.state.model_dump_json()
    assert "curiosity_run:4ea14ea14ea1" in said and "105710571057" not in said
    assert any(nom.act_id in str(p) and "came to nothing" not in str(p) for p in rt.bus.published)


def test_the_run_that_ran_is_named_also_when_hubs_list_can_not_be_read():
    rt = now_world()
    tick(rt)
    hub_says(rt, "starting", "no receipt", "105710571057")
    rt.llm.answer = {"reading": "x"}
    tick(rt, 60)
    rt.info = OSError("timed out")
    finished(rt, "4ea14ea14ea1")
    asyncio.run(rt._maybe_settle(T0 + timedelta(minutes=140)))
    assert "curiosity_run:4ea14ea14ea1" in rt.state.model_dump_json()


def test_an_ask_this_side_forgot_is_not_settled_as_gone():
    rt = now_world()
    tick(rt)
    hub_says(rt, "waiting", "Orion is tired")
    rt.run_now = run_now.PrimeRunNowStateV1()
    for m in (60, 120, 180):
        asyncio.run(rt._maybe_settle(T0 + timedelta(minutes=m)))
    assert len(rt.state.open_nominations) == 1 and rt.run_now.asks[0].state == "waiting"


def test_the_frame_is_the_same_for_a_question_that_runs_and_one_that_was_held_back():
    frames = []
    for holdback in (0.0, 1.0):
        rt = now_world(holdback=holdback)
        tick(rt)
        if holdback == 0.0:
            hub_says(rt, "starting", "accepted", "4ea14ea14ea1")
            rt.info["started_today"] = 1
        think(rt, T0 + timedelta(minutes=60), {"reading": "x"})
        frames.append(frame(rt))
    assert frames[0] == frames[1] and "left today" not in frames[0]


def test_the_frame_never_offers_the_normal_way_while_a_question_waits_in_the_slot():
    rt = now_world({"reading": "x"}, focus=JUNIPERS, info={"enabled": True, "per_day": 2, "started_today": 0, "hold": "Orion is tired", "asks": []})
    tick(rt)
    assert "would wait: Orion is tired" in frame(rt) and "can still be queued" not in frame(rt)
    rt = now_world(focus=JUNIPERS)
    tick(rt)
    hub_says(rt, "waiting", "Orion is tired")
    think(rt, T0 + timedelta(minutes=60), {"reading": "x"})
    assert "waits for a run of its own" in frame(rt) and "still queue" not in frame(rt)


@pytest.mark.parametrize("state, open_after", [("waiting", 1), ("starting", 1), ("did_not_work", 0)])
def test_prime_does_not_give_an_ask_up_while_hub_may_still_start_it(state, open_after):
    rt = now_world()
    tick(rt)
    hub_says(rt, state, "Orion is tired")
    think(rt, T0 + timedelta(hours=50), {"reading": "x"})
    assert len(rt.state.open_nominations) == open_after


def test_a_question_the_normal_way_takes_the_place_of_a_waiting_one():
    rt = now_world()
    tick(rt)
    first = rt.state.open_nominations[0]
    hub_says(rt, "waiting", "Orion is tired")
    think(rt, T0 + timedelta(minutes=200), MOVE)
    ended = [r for r in rt.hub.asked if r.what == "ended"]
    assert [(r.gate_id, r.let_go) for r in ended] == [(first.act_id, True)] and len(rt.bus.rpcs) == 1
    assert len(starts(rt)) == 1 and ended[0].reason == "I asked another question instead"


def test_a_question_that_is_held_back_leaves_the_waiting_one_where_it_is():
    rt = now_world()
    tick(rt)
    hub_says(rt, "waiting", "Orion is tired")
    rt.s.PRIME_HOLDBACK_FRACTION = 1.0
    think(rt, T0 + timedelta(minutes=200), MOVE)
    assert [r.what for r in rt.hub.asked] == ["start"] and rt.bus.rpcs == []
    assert [n.arm for n in rt.state.open_nominations] == ["treated", "control"] and rt.run_now.asks[0].waits


REFUSED = "one of my questions to curiosity is still open: "


@pytest.mark.parametrize("holdback", [0.0, 1.0])
@pytest.mark.parametrize("case, why", [
    ("slot", "my waiting question keeps its place: another question took the next run"),
    ("starting", REFUSED + "its run is starting"), ("trying", REFUSED + "Hub is trying to start it right now"),
    ("unread", "Hub did not say whether my waiting question could be taken back")])
def test_what_changed_while_the_model_thought_refuses_both_arms_alike_and_takes_nothing_back(case, why, holdback, monkeypatch):
    rt = now_world()
    tick(rt)
    hub_says(rt, "waiting", "Orion is tired")
    rt.s.PRIME_HOLDBACK_FRACTION = holdback
    real = rt._conclude

    async def later(*a, **k):
        if case == "slot":
            rt.waiting_focus = JUNIPERS
        elif case == "unread":
            rt.info = OSError("timed out")
        else:
            hub_says(rt, "starting" if case == "starting" else "waiting", "x", "4ea14ea14ea1")
        return await real(*a, **k)

    monkeypatch.setattr(rt, "_conclude", later)
    think(rt, T0 + timedelta(minutes=200), MOVE)
    assert [r.what for r in rt.hub.asked if r.what == "ended"] == [] and rt.bus.rpcs == [] and len(rt.state.open_nominations) == 1
    assert why in rt.state.model_dump_json()


@pytest.mark.parametrize("ended, why", [("starting", "its run is starting"), ("waiting", "Hub is trying to start it right now"),
                                        (None, "Hub did not say whether")])
def test_it_does_not_when_hub_can_not_let_the_waiting_one_go(ended, why):
    rt = now_world()
    tick(rt)
    hub_says(rt, "waiting", "Orion is tired")
    if ended:
        rt.hub.ended = ended
    else:
        rt.hub.gate = "unavailable"
    think(rt, T0 + timedelta(minutes=200), MOVE)
    assert rt.bus.rpcs == [] and len(rt.state.open_nominations) == 1 and why in rt.state.model_dump_json()
    assert rt.run_now.asks[0].reason == "Orion is tired" and rt.run_now.asks[0].waits is (ended != "starting")


def test_what_this_side_forgot_is_taken_up_again_from_hubs_list():
    rt = now_world()
    tick(rt)
    hub_says(rt, "waiting", "Orion is tired")
    want = rt.run_now.asks[0]
    rt.run_now = run_now.PrimeRunNowStateV1()
    asyncio.run(rt._read_run_now())
    [ask] = rt.run_now.asks
    assert (ask.gate_id, ask.focus_id, ask.state, ask.stored) == (want.gate_id, want.focus_id, "waiting", True)


def test_an_older_image_loads_everything_this_one_saves():
    rt = now_world()
    tick(rt)
    assert "run_now" not in gate.PrimeGateStateV1.model_validate_json(rt.bus.redis.kv[gate.STATE_KEY]).model_dump_json()
    assert '"now"' not in rt.state.open_nominations[0].model_dump_json()
    assert PrimeGateRequestV1.model_validate(rt.run_now.asks[0].request.model_dump(mode="json"))
