"""skills.body.roam.v1 logic (free roam spec 2026-12-25).

The verb takes a chat turn with Juniper or Orion's own run, needs a live roam window, finds the running
roam's id on the status stream for stop and set_intent, publishes exactly one request, and reports
outcome_unknown when the Pi does not answer.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.core.bus.bus_schemas import ServiceRef
from orion.embodiment import body_roam_verb as br
from orion.schemas.physical_body_roam import (
    ROAM_WINDOW_LEASE_PREFIX,
    PhysicalBodyRoamRequestV1,
    PhysicalBodyRoamStatusV1,
)

NOW = datetime(2026, 12, 25, 21, 0, 0, tzinfo=timezone.utc)
HUB = "http://hub.test:8080"
SOURCE = ServiceRef(name="orion-cortex-exec", version="t", node="athena")
CHAT = {"utterance_origin": "juniper", "policy_dispatch_only": False, "options_source": None,
        "capability_bridge": False, "workflow_subverb": False, "trigger_source": "cortex-orch"}
OWN_RUN = {**CHAT, "utterance_origin": "orion"}
START = {"op": "start", "intent": "find the kitchen door", "why": "I have not seen that side of the room."}
WINDOW = "window:juniper:abc123"
SESSION = "session:juniper:abc123"
ROAM_ID = "roam-77"


def projection(*, status="live", lease_id=WINDOW, lease_status="live", expires_in_s=600, ended_reason=None,
               lease=True):
    sess = None
    if lease:
        # No moves_used / moves_max: a window's budget is time.
        sess = {"lease_id": lease_id, "who": "juniper", "status": lease_status,
                "expires_at": (NOW + timedelta(seconds=expires_in_s)).isoformat(), "ended_reason": ended_reason}
    return {"status": status, "age_s": 1.0, "state": {"control_mode": "SAFE_IDLE", "orion_session": sess},
            "outcomes": []}


def status_payload(**kw):
    """A real PhysicalBodyRoamStatusV1 as the Pi sends it, so the test breaks if the contract moves."""
    base = {"event_id": "ev-1", "observed_at": NOW, "lease_id": WINDOW, "phase": "idle"}
    return PhysicalBodyRoamStatusV1(**{**base, **kw}).model_dump(mode="json")


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class FakePubSub:
    def __init__(self, bus):
        self.bus = bus

    async def get_message(self, ignore_subscribe_messages=True, timeout=0.0):
        self.bus.reads += 1
        if self.bus.read_error_after is not None and self.bus.reads > self.bus.read_error_after:
            raise ConnectionError("redis went away")
        if self.bus.inbox:
            return {"type": "message", "channel": br.STATUS_CHANNEL, "data": json.dumps(self.bus.inbox.pop(0))}
        self.bus.clock.t += timeout  # nothing arrived: the wait slice passes
        return None


class FakeBus:
    """Records publishes. stream is what the status channel already carries; answer(request payload)
    returns the statuses the Pi would publish in reply."""

    def __init__(self, clock=None, *, stream=(), answer=None, subscribe_error=None, publish_error=None,
                 unsubscribe_error=None, read_error_after=None):
        self.clock, self.answer = clock or Clock(), answer
        self.subscribe_error, self.publish_error = subscribe_error, publish_error
        self.unsubscribe_error, self.read_error_after, self.reads = unsubscribe_error, read_error_after, 0
        self.published, self.inbox, self.subscribed = [], list(stream), []
        self.codec = SimpleNamespace(decode=self._decode)

    @staticmethod
    def _decode(data):
        return SimpleNamespace(ok=True, envelope=SimpleNamespace(payload=json.loads(data)))

    @asynccontextmanager
    async def subscribe(self, *channels):
        if self.subscribe_error:
            raise self.subscribe_error
        self.subscribed.append(channels)
        yield FakePubSub(self)
        if self.unsubscribe_error:
            raise self.unsubscribe_error

    async def publish(self, channel, envelope):
        assert self.subscribed, "the status subscription must open before the request is published"
        if self.publish_error:
            raise self.publish_error
        self.published.append((channel, envelope))
        if self.answer:
            self.inbox.extend(self.answer(envelope.payload))


def run(*, args=START, origin=CHAT, proj=None, bus=None):
    clock = bus.clock if bus is not None else Clock()
    seen = []

    def fake_get(url, timeout):
        seen.append(url)
        if isinstance(proj, Exception):
            raise proj
        return proj if proj is not None else projection()

    result = asyncio.run(br.roam(args=args, origin=origin, bus=bus, source=SOURCE, correlation_id="turn-1",
                                 hub_base_url=HUB, get=fake_get, now=lambda: NOW, mono=clock,
                                 new_id=lambda: "fixedid"))
    return result, seen


def accept(req, **kw):
    return [status_payload(request_id=req["request_id"], accepted=True, roam_id=req.get("roam_id") or ROAM_ID,
                           phase="cruising", started_by="orion", **kw)]


def assert_refused_before_send(result, bus, why_code):
    assert (result["status"], result["why_code"], result["sent"]) == ("refused", why_code, False)
    assert result["detail"] and result["guidance"] and result["summary"]
    assert bus.published == []


# ---------------------------------------------------------------------- origin
@pytest.mark.parametrize("origin", [CHAT, OWN_RUN])
def test_a_chat_turn_with_juniper_and_orions_own_run_are_allowed(origin):
    assert br.origin_refusal(origin) is None
    bus = FakeBus(answer=accept)
    result, _ = run(origin=origin, bus=bus)
    assert result["status"] == "accepted" and len(bus.published) == 1


@pytest.mark.parametrize("origin", [
    None,
    {},
    {**CHAT, "utterance_origin": None},
    {**CHAT, "utterance_origin": "someone"},
    {**OWN_RUN, "policy_dispatch_only": True},            # orion-actions, workflows, durable runs
    {**OWN_RUN, "capability_bridge": True},
    {**CHAT, "capability_bridge": True},
    {**OWN_RUN, "workflow_subverb": True},
    {**CHAT, "workflow_subverb": True},
    {**OWN_RUN, "options_source": "orion-actions"},
    {**OWN_RUN, "trigger_source": "orion-harness-governor"},
    {**OWN_RUN, "trigger_source": "orion-actions"},
    {**CHAT, "trigger_source": None},
])
def test_other_origins_are_refused_before_any_read_or_send(origin):
    bus = FakeBus()
    result, seen = run(origin=origin, bus=bus)
    assert_refused_before_send(result, bus, "origin_not_allowed")
    assert seen == [] and bus.subscribed == []


# ------------------------------------------------------------------- arguments
@pytest.mark.parametrize("extra", ["left", "right", "speed", "bias", "pace", "lease_id", "roam_id", "steer_ttl_s",
                                   "body_id", "chooser"])
def test_speeds_steer_and_ids_are_not_accepted_from_the_model(extra):
    bus = FakeBus()
    result, seen = run(args={**START, extra: 1}, bus=bus)
    assert_refused_before_send(result, bus, "bad_args")
    assert extra in result["detail"] and seen == []


@pytest.mark.parametrize("args", [
    {},
    {"op": "steer", "intent": "x"},
    {"op": "start", "intent": "x"},                               # start needs why
    {"op": "start", "why": "x"},                                  # start needs intent
    {**START, "intent": "  "},
    {**START, "intent": "x" * 281},
    {**START, "why": "x" * 281},
    {**START, "max_seconds": 9},
    {**START, "max_seconds": 3601},
    {**START, "max_seconds": 1.5},
    {**START, "max_seconds": True},
    {"op": "set_intent"},
    {"op": "set_intent", "intent": "x", "max_seconds": 60},
    {"op": "stop", "intent": "x"},
    {"op": "stop", "max_seconds": 60},
    "start",
])
def test_bad_arguments_are_refused(args):
    bus = FakeBus()
    result, seen = run(args=args, bus=bus)
    assert_refused_before_send(result, bus, "bad_args")
    assert seen == []


def test_clean_arguments():
    assert br.parse_args({**START, "max_seconds": "120"})[0] == {**START, "max_seconds": 120}
    assert br.parse_args({"op": "stop", "why": None, "intent": None})[0] == {
        "op": "stop", "intent": None, "why": None, "max_seconds": None}
    assert br.parse_args({"op": "set_intent", "intent": " look for the cat "})[0]["intent"] == "look for the cat"


# ---------------------------------------------------------------- window lease
@pytest.mark.parametrize("proj,why_code", [
    (ConnectionError("down"), "body_state_unknown"),
    ("not a dict", "body_state_unknown"),
    (projection(status="stale"), "body_state_unknown"),
    (projection(lease=False), "no_window"),
    (projection(lease_id=""), "no_window"),
    (projection(lease_status="ended", ended_reason="closed_by_juniper"), "no_window"),
    (projection(lease_id=SESSION), "not_a_window"),
    (projection(expires_in_s=0), "window_expired"),
    (projection(expires_in_s=-5), "window_expired"),
])
def test_each_window_refusal_has_its_own_why_code_and_sends_nothing(proj, why_code):
    bus = FakeBus()
    result, seen = run(proj=proj, bus=bus)
    assert_refused_before_send(result, bus, why_code)
    assert seen == [HUB + "/api/physical-body/state"] and bus.subscribed == []


def test_the_window_prefix_is_the_contracts_and_a_window_needs_no_move_counters():
    assert WINDOW.startswith(ROAM_WINDOW_LEASE_PREFIX)
    facts = br.window_facts(projection(), now=NOW)
    assert facts == {"ok": True, "why_code": None, "detail": None, "lease_id": WINDOW}


def test_no_bus_is_bus_unavailable():
    result, _ = run(bus=None)
    assert (result["status"], result["why_code"], result["sent"]) == ("refused", "bus_unavailable", False)


def test_a_failed_subscription_or_a_catalog_refusal_sends_nothing():
    for bus in (FakeBus(subscribe_error=ConnectionError("down")), FakeBus(publish_error=ValueError("catalog"))):
        result, _ = run(bus=bus)
        assert_refused_before_send(result, bus, "bus_unavailable")


# ----------------------------------------------------------------------- start
def test_start_publishes_one_typed_request_and_reports_accepted():
    bus = FakeBus(answer=accept)
    result, _ = run(args={**START, "max_seconds": 300}, bus=bus)
    (channel, envelope), = bus.published
    assert channel == br.REQUEST_CHANNEL and bus.subscribed == [(br.STATUS_CHANNEL,)]
    request = PhysicalBodyRoamRequestV1.model_validate(envelope.payload)
    assert (request.op, request.chooser, request.source_controller) == ("start", "orion", "orion-cortex-exec")
    assert (request.lease_id, request.roam_id, request.max_seconds) == (WINDOW, None, 300)
    assert (request.intent, request.why) == (START["intent"], START["why"])
    assert request.request_id == "orion-roam-fixedid" and request.correlation_id == "turn-1"
    assert envelope.kind == "physical_body.roam_request.v1" and envelope.correlation_id is not None
    assert result == {
        "status": "accepted", "why_code": None, "detail": None, "sent": True, "request_id": "orion-roam-fixedid",
        "roam_id": ROAM_ID, "phase": "cruising", "op": "start", "intent": START["intent"],
        "guidance": br.GUIDANCE["accepted"], "summary": result["summary"]}
    assert result["summary"].startswith("roam start: accepted (roam roam-77, cruising)")
    assert START["intent"] not in result["summary"] and START["why"] not in result["summary"]


def test_statuses_for_other_requests_are_passed_over():
    def answer(req):
        return [status_payload(phase="idle"),
                status_payload(request_id="someone-else", accepted=False, refuse_reason="roam_running"),
                *accept(req)]

    result, _ = run(bus=FakeBus(answer=answer))
    assert result["status"] == "accepted"


def test_a_pi_refusal_carries_the_pis_reason_as_the_why_code():
    def answer(req):
        return [status_payload(request_id=req["request_id"], accepted=False, refuse_reason="roam_already_running")]

    bus = FakeBus(answer=answer)
    result, _ = run(bus=bus)
    assert (result["status"], result["why_code"], result["sent"]) == ("refused", "roam_already_running", True)
    assert result["detail"] == "the car refused: roam already running" and result["guidance"] == br.PI_REFUSAL_GUIDANCE
    assert len(bus.published) == 1


def test_no_answer_is_outcome_unknown_after_exactly_one_publish():
    bus = FakeBus(answer=lambda req: [status_payload(phase="idle")])
    start = bus.clock.t
    result, _ = run(bus=bus)
    assert (result["status"], result["why_code"], result["sent"]) == ("outcome_unknown", "no_answer", True)
    assert result["request_id"] == "orion-roam-fixedid" and "Unknown is not success" in result["guidance"]
    assert len(bus.published) == 1
    assert bus.clock.t - start == pytest.approx(br.ANSWER_WAIT_S, abs=0.3)


def test_a_bus_error_after_the_publish_is_outcome_unknown_not_a_refusal():
    for bus in (FakeBus(publish_error=ConnectionError("reset")), FakeBus(read_error_after=0)):
        result, _ = run(bus=bus)
        assert (result["status"], result["why_code"], result["sent"]) == ("outcome_unknown", "bus_error", True)
        assert len(bus.published) <= 1


def test_an_unsubscribe_error_does_not_undo_a_known_answer():
    result, _ = run(bus=FakeBus(answer=accept, unsubscribe_error=ConnectionError("late")))
    assert result["status"] == "accepted"


# --------------------------------------------------------- stop and set_intent
def test_stop_takes_the_roam_id_from_the_status_stream_before_it_publishes():
    stream = [status_payload(phase="idle"),                                             # no roam
              status_payload(phase="ended", roam_id="roam-old", ended_reason="time_up"),  # an old one
              status_payload(phase="avoiding", roam_id=ROAM_ID, started_by="orion")]
    bus = FakeBus(stream=stream, answer=lambda req: [status_payload(
        request_id=req["request_id"], accepted=True, roam_id=req["roam_id"], phase="ended",
        ended_reason="stopped_by_orion")])
    result, _ = run(args={"op": "stop", "why": "I have seen enough."}, bus=bus)
    (_, envelope), = bus.published
    request = PhysicalBodyRoamRequestV1.model_validate(envelope.payload)
    assert (request.op, request.roam_id, request.lease_id, request.why) == ("stop", ROAM_ID, None, "I have seen enough.")
    assert (result["status"], result["roam_id"], result["phase"], result["op"]) == ("accepted", ROAM_ID, "ended", "stop")


@pytest.mark.parametrize("proj", [ConnectionError("down"), "not a dict", projection(status="stale"),
                                  projection(lease=False), projection(lease_id=SESSION), projection(expires_in_s=-5)])
def test_stop_goes_out_whatever_the_hub_knows(proj):
    """A stop is never refused because the Hub cannot read the body. The car itself names the running roam."""
    bus = FakeBus(stream=[status_payload(phase="cruising", roam_id=ROAM_ID)], answer=accept)
    result, seen = run(args={"op": "stop"}, proj=proj, bus=bus)
    request = PhysicalBodyRoamRequestV1.model_validate(bus.published[0][1].payload)
    assert (request.op, request.roam_id) == ("stop", ROAM_ID) and result["status"] == "accepted"
    assert seen == [], "a stop does not wait on the Hub"


def test_a_stop_with_a_silent_car_does_not_say_no_roam_is_running():
    bus = FakeBus()
    result, _ = run(args={"op": "stop"}, bus=bus)
    assert_refused_before_send(result, bus, "roam_not_heard")
    assert "may still be roaming" in result["guidance"]


@pytest.mark.parametrize("proj,why", [(projection(lease=False), "no_window"), (projection(lease_id=SESSION), "not_a_window"),
                                      (projection(expires_in_s=-5), "window_expired"),
                                      (projection(status="stale"), "roam_not_heard"),
                                      (ConnectionError("down"), "roam_not_heard")])
def test_a_stop_with_a_silent_car_asks_the_hub_only_whether_a_window_is_open(proj, why):
    bus = FakeBus()
    result, seen = run(args={"op": "stop"}, proj=proj, bus=bus)
    assert_refused_before_send(result, bus, why)
    assert len(seen) == 1


def test_a_re_aim_with_a_silent_car_is_not_told_to_choose_stop():
    bus = FakeBus()
    result, _ = run(args={"op": "set_intent", "intent": "x"}, bus=bus)
    assert_refused_before_send(result, bus, "roam_not_heard")
    assert "Choose stop" not in result["guidance"]


def test_set_intent_still_needs_the_window():
    bus = FakeBus(stream=[status_payload(phase="cruising", roam_id=ROAM_ID)])
    result, _ = run(args={"op": "set_intent", "intent": "x"}, proj=projection(status="stale"), bus=bus)
    assert_refused_before_send(result, bus, "body_state_unknown")


def test_set_intent_sends_the_new_intent_for_the_running_roam():
    bus = FakeBus(stream=[status_payload(phase="cruising", roam_id="roam-other", lease_id="window:other"),
                          status_payload(phase="holding", roam_id=ROAM_ID)], answer=accept)
    result, _ = run(args={"op": "set_intent", "intent": "go back to the hallway"}, origin=OWN_RUN, bus=bus)
    request = PhysicalBodyRoamRequestV1.model_validate(bus.published[0][1].payload)
    assert (request.op, request.roam_id, request.intent) == ("set_intent", ROAM_ID, "go back to the hallway")
    assert result["status"] == "accepted" and result["intent"] == "go back to the hallway"


@pytest.mark.parametrize("op_args", [{"op": "stop"}, {"op": "set_intent", "intent": "x"}])
def test_no_running_roam_is_no_roam_and_nothing_is_published(op_args):
    bus = FakeBus(stream=[status_payload(phase="idle"),
                          status_payload(phase="ended", roam_id="roam-old", ended_reason="time_up")])
    start = bus.clock.t
    result, _ = run(args=op_args, bus=bus)
    assert_refused_before_send(result, bus, "no_roam")
    assert bus.clock.t - start == pytest.approx(br.FIND_ROAM_WAIT_S, abs=0.3)


def test_a_bus_error_while_looking_for_the_roam_sends_nothing():
    bus = FakeBus(read_error_after=0)
    result, _ = run(args={"op": "stop"}, bus=bus)
    assert_refused_before_send(result, bus, "bus_unavailable")


# --------------------------------------------------------------------- privacy
def test_the_log_carries_the_request_id_and_op_and_never_intent_or_why(caplog):
    with caplog.at_level(logging.DEBUG, logger="orion.embodiment.body_roam_verb"):
        run(bus=FakeBus(answer=accept))
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "request_id=orion-roam-fixedid" in text and "op=start" in text
    assert START["intent"] not in text and START["why"] not in text


def test_every_guidance_case_is_one_fixed_sentence_set():
    for code in ("origin_not_allowed", "bad_args", "no_window", "not_a_window", "window_expired",
                 "body_state_unknown", "bus_unavailable", "no_roam", "roam_not_heard", "accepted", "outcome_unknown"):
        assert br.GUIDANCE[code].strip()
