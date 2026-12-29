"""skills.body.place.v1 logic (docs/superpowers/specs/2026-12-29-body-house-map-design.md, part 8)."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from orion.core.bus.bus_schemas import ServiceRef
from orion.embodiment import body_place_verb as bp
from orion.schemas.physical_body_roam import BodyPlaceReplyV1, BodyPlaceRequestV1

NOW = datetime(2026, 12, 29, 9, 0, tzinfo=timezone.utc)
SOURCE = ServiceRef(name="orion-cortex-exec", version="t", node="athena")
CHAT = {"utterance_origin": "juniper", "policy_dispatch_only": False, "options_source": None,
        "capability_bridge": False, "workflow_subverb": False, "trigger_source": "cortex-orch"}
OWN_RUN = {**CHAT, "utterance_origin": "orion"}
ASK = {"op": "forget", "target_id": "place-aa"}
DO = {**ASK, "code": "c0de42"}
COUNTS = dict(looks=82, routes=9, pictures=1, bets=40, since=datetime(2026, 12, 27, 18, 5, tzinfo=timezone.utc))


def reply_to(req, **over):
    """A real reply as the planner sends it, so the test breaks if the contract moves."""
    base = dict(request_id=req["request_id"], op=req["op"], target_id=req["target_id"], ok=True)
    return BodyPlaceReplyV1(**{**base, **over}).model_dump(mode="json")


class PubSub:
    def __init__(self, bus):
        self.bus = bus

    async def get_message(self, ignore_subscribe_messages=True, timeout=0.0):
        if self.bus.read_error:
            raise self.bus.read_error
        if self.bus.inbox:
            return {"type": "message", "data": json.dumps(self.bus.inbox.pop(0))}
        self.bus.t += timeout
        return None


class Bus:
    def __init__(self, answer=None, *, subscribe_error=None, publish_error=None, read_error=None, leave_error=None):
        self.answer, self.t, self.published, self.inbox, self.open = answer, 0.0, [], [], None
        self.subscribe_error, self.publish_error = subscribe_error, publish_error
        self.read_error, self.leave_error = read_error, leave_error
        self.codec = SimpleNamespace(decode=lambda data: SimpleNamespace(
            ok=True, envelope=SimpleNamespace(payload=json.loads(data))))

    @asynccontextmanager
    async def subscribe(self, *channels):
        if self.subscribe_error:
            raise self.subscribe_error
        self.open = channels
        yield PubSub(self)
        if self.leave_error:
            raise self.leave_error

    async def publish(self, channel, envelope):
        assert self.open == (bp.REPLY_CHANNEL,), "the reply subscription must open before the request goes out"
        if self.publish_error:
            raise self.publish_error
        self.published.append((channel, envelope))
        if self.answer:
            self.inbox.extend(self.answer(envelope.payload))


def run(args=ASK, bus=None, origin=CHAT):
    bus = bus if bus is not None else Bus()
    return asyncio.run(bp.place(args=args, origin=origin, bus=bus, source=SOURCE, correlation_id="turn-1",
                                now=lambda: NOW, mono=lambda: bus.t, new_id=lambda: "x"))


def text(result):
    return " ".join(result["lines"])


@pytest.mark.parametrize("origin", [None, {**CHAT, "utterance_origin": "claude"}, {**OWN_RUN, "policy_dispatch_only": True},
                                    {**CHAT, "capability_bridge": True}, {**OWN_RUN, "trigger_source": "orion-actions"}])
def test_no_other_lane_may_send_it(origin):
    bus = Bus()
    got = run(bus=bus, origin=origin)
    assert (got["status"], got["why_code"], got["sent"]) == ("refused", "origin_not_allowed", False)
    assert bus.published == [] and bus.open is None


@pytest.mark.parametrize("args", [
    None, {}, {"op": "forget"}, {"op": "delete", "target_id": "p"}, {"op": "forget", "target_id": " "},
    {"op": "forget", "target_id": "the hallway"}, {"op": "forget", "target_id": "p" * 81}, {**ASK, "code": "c" * 41},
    {**ASK, "code": ""}, {**ASK, "code": 7}, {**ASK, "chooser": "juniper"}, {**ASK, "why": "x"}])
def test_bad_arguments_and_a_chooser_are_refused(args):
    bus = Bus()
    got = run(args=args, bus=bus)
    assert got["why_code"] == "bad_args" and got["sent"] is False and bus.published == []


@pytest.mark.parametrize("origin", [CHAT, OWN_RUN])
def test_the_first_step_says_what_would_go_what_stays_and_gives_the_code(origin):
    bus = Bus(lambda req: [reply_to(req, code="c0de42", other_routes=31, **COUNTS)])
    got = run(bus=bus, origin=origin)
    (channel, env), = bus.published
    sent = BodyPlaceRequestV1.model_validate(env.payload)
    assert channel == bp.REQUEST_CHANNEL and (sent.chooser, sent.op, sent.target_id, sent.code) == ("orion", "forget", "place-aa", None)
    assert got["status"] == "preview" and got["code"] == "c0de42" and got["looks"] == 82
    said = text(got)
    for words in ("Nothing has changed yet", "82 looks, 9 routes, 1 kept picture and 40 bets, since 2026-12-27 18:05 UTC",
                  "no undo", "30 minutes", "until the next roam", "motor and sensor traces", "backups", "timeline",
                  "a row that a place was forgotten", "dig body place forget place-aa --code c0de42", "use refuse instead",
                  "31 routes between other places stay, but are worked out again"):
        assert words in said, words


def test_refuse_says_how_much_it_would_catch_and_that_one_embedding_stays():
    # The numbers of 2026-12-29: the biggest place holds 82 looks, and seven more places are inside with 54.
    old = dict(looks_total=157, looks_caught=136, caught_by_middle=136, places_total=16, places_inside=7,
               places_inside_looks=54, cut_off=0.25)
    said = text(run({**ASK, "op": "refuse"}, Bus(lambda r: [reply_to(r, code="c1", reach=old, **COUNTS)])))
    for words in ("would catch 136 of all 157 stored looks", "One embedding of the place stays",
                  "Of the 16 other places the car knows, 7 would be inside the refusal. They hold 54 looks",
                  "136 caught looks are without an embedding", "caught looks are is not known", "up to 0.25 is caught", "That cut-off is a guess"):
        assert words in said, words
    new = dict(old, caught_by_middle=1, looks_not_compared=2, unlike_median=0.1234, unlike_max=0.2, cut_off_measured=True)
    said = text(run({**ASK, "op": "refuse"}, Bus(lambda r: [reply_to(r, code="c1", reach=new, **COUNTS)])))
    assert "0.12 in the middle, 0.20 at most" in said and "2 looks could not be compared" in said and "guess." not in said
    said = text(run({**ASK, "op": "refuse"}, Bus(lambda r: [reply_to(r, code="c1", reach={**new, "outside_by_middle": 5, "stand_in_places": ["place-x"]}, **COUNTS)])))
    assert "5 looks without numbers of their own were taken as outside" in said and "keep this refusal closed: place-x" in said
    assert "1 caught look is without an embedding" in said
    unknown = text(run({**ASK, "op": "refuse"}, Bus(lambda r: [reply_to(r, code="c1", **COUNTS)])))
    assert "could not be counted" in unknown and "None" not in unknown


def test_a_place_from_before_the_map_is_not_refused_yet_and_the_answer_says_why_and_how_far_it_would_reach():
    old = dict(looks_total=157, looks_caught=136, caught_by_middle=136, places_total=16, places_inside=7,
               places_inside_looks=54, cut_off=0.25)
    got = run({**ASK, "op": "refuse"}, Bus(lambda r: [reply_to(r, ok=False, reason="looks_without_numbers", looks=82, reach=old)]))
    assert (got["status"], got["why_code"], got["code"]) == ("refused", "looks_without_numbers", None)
    for words in ("Nothing changed, and there is no code", "You can forget the place now", "would catch 136 of all 157 stored looks",
                  "7 other places the car knows may look near enough", "it may take it for one of those"):
        assert words in text(got), words
    # A new place that can be refused is spoken of only when no other place is near, and never promised.
    assert "becomes a new place" not in text(got)
    alone = {**old, "places_inside": 0, "places_inside_looks": 0}
    got = run({**ASK, "op": "refuse"}, Bus(lambda r: [reply_to(r, ok=False, reason="looks_without_numbers", looks=82, reach=alone)]))
    assert "it probably becomes a new place" in text(got) and "That is not certain" in text(got)
    got = run({**ASK, "code": "c1"}, Bus(lambda r: [reply_to(r, ok=False, reason="picture_key")]))
    assert got["status"] == "refused" and "removed nothing" in text(got) and "BODY_ROAM_PERCEPT_KEEP_TOKEN" in text(got)


def test_unrefuse_talks_about_the_refusal_only():
    said = text(run({"op": "unrefuse", "target_id": "refusal-1"}, Bus(lambda r: [reply_to(r, code="c1")])))
    assert "delete refusal refusal-1" in said and "unknown number" not in said and "does not come back" in said


def test_a_count_the_planner_did_not_give_is_not_a_zero():
    assert "an unknown number of bets" in text(run(bus=Bus(lambda r: [reply_to(r, code="c1", looks=3, routes=0, pictures=0)])))


def test_a_preview_without_a_code_is_not_told_as_ready():
    assert "can not be done yet" in text(run(bus=Bus(lambda r: [reply_to(r, **COUNTS)])))


def test_the_second_step_sends_the_code_and_says_what_went():
    bus = Bus(lambda r: [reply_to(r, done=True, **COUNTS)])
    got = run(DO, bus)
    assert bus.published[0][1].payload["code"] == "c0de42" and got["status"] == "done"
    assert "is forgotten" in text(got) and "82 looks" in text(got) and got["code"] is None
    got = run({**DO, "op": "refuse"}, Bus(lambda r: [reply_to(r, done=True, refusal_id="refusal-9", **COUNTS)]))
    assert "dig body place unrefuse refusal-9" in text(got)


def test_only_the_answer_to_this_request_counts():
    def answer(req):
        return [reply_to({**req, "request_id": "orion-place-other"}, done=True), {**reply_to(req), "surprise": 1},
                reply_to({**req, "target_id": "place-bb"}, done=True), reply_to(req, ok=False, reason="bad_code")]

    got = run(DO, Bus(answer))
    assert (got["status"], got["why_code"]) == ("refused", "bad_code") and "Nothing changed" in text(got)


def test_silence_after_the_first_step_changed_nothing_and_after_the_second_may_have():
    bus = Bus()
    got = run(bus=bus)
    assert (got["status"], got["why_code"], got["sent"]) == ("no_answer", "no_answer", True) and bus.t == bp.PREVIEW_WAIT_S
    assert "changes nothing" in text(got)
    bus = Bus()
    got = run(DO, bus)
    assert got["status"] == "outcome_unknown" and bus.t == bp.DO_WAIT_S and len(bus.published) == 1
    assert "may or may not have happened" in text(got) and "dig body places" in text(got)


def test_a_bus_error_is_told_by_how_far_the_request_got():
    assert run(DO, Bus(subscribe_error=ConnectionError()))["why_code"] == "bus_unavailable"
    assert run(DO, Bus(publish_error=ValueError("catalog")))["status"] == "refused"
    assert run(DO, Bus(publish_error=ConnectionError()))["status"] == "outcome_unknown"
    assert run(DO, Bus(read_error=ConnectionError()))["status"] == "outcome_unknown"
    assert run(ASK, Bus(read_error=ConnectionError()))["status"] == "no_answer"
    assert run(DO, Bus(lambda r: [reply_to(r, done=True)], leave_error=ConnectionError()))["status"] == "done"
    assert asyncio.run(bp.place(args=ASK, origin=CHAT, bus=None, source=None, correlation_id="t"))["sent"] is False


@pytest.mark.parametrize("reason", ["unknown_place", "unknown_refusal", "roam_running", "roam_just_ended", "bad_code", "store_down"])
def test_every_refusal_the_planner_gives_says_nothing_changed(reason):
    got = run(DO, Bus(lambda r: [reply_to(r, ok=False, reason=reason)]))
    assert got["status"] == "refused" and got["why_code"] == reason and "Nothing changed" in text(got)


def test_a_half_done_deletion_is_not_told_as_refused():
    for reason in ("not_finished", "not_finished_picture_key"):
        got = run(DO, Bus(lambda r: [reply_to(r, ok=False, reason=reason)]))
        assert got["status"] == "outcome_unknown" and "did not finish" in text(got) and "same code" in text(got)
        assert "removed nothing" not in text(got) and "Nothing changed" not in text(got)
    assert "BODY_ROAM_PERCEPT_KEEP_TOKEN" in text(got)


def test_the_log_names_no_place_and_no_code(caplog):
    with caplog.at_level(logging.DEBUG):
        run(DO, Bus(lambda r: [{**reply_to(r), "surprise": 1}, reply_to(r, done=True)]))
    assert "body_place_ask" in caplog.text and "place-aa" not in caplog.text and "c0de42" not in caplog.text
