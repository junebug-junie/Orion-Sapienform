"""skills.body.traverse.v1 logic (body car Phase 6 spec 6.2, acceptance check 6).

The verb refuses non-chat origins, refuses no_session and effort_not_allowed before anything is sent,
passes retry_after_s to the model, never retries, reports outcome_unknown, and reads no now.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.core.bus.bus_schemas import ServiceRef
from orion.embodiment import body_traverse as bt
from orion.schemas.physical_body import PhysicalBodyActionRequestV1

NOW = datetime(2026, 12, 9, 21, 0, 0, tzinfo=timezone.utc)
HUB = "http://hub.test:8080"
SOURCE = ServiceRef(name="orion-cortex-exec", version="t", node="athena")
CHAT = {"utterance_origin": "juniper", "policy_dispatch_only": False, "options_source": None,
        "capability_bridge": False, "workflow_subverb": False, "trigger_source": "cortex-orch"}
ARGS = {"motion": "forward", "effort": "low", "duration_ms": 500, "why": "I want to see the door."}
LEASE = "session:juniper:abc123"


def projection(*, status="live", session="live", calibrated=False, moves_used=0, expires_in_s=600, ended_reason=None):
    sess = None
    if session is not None:
        sess = {"lease_id": LEASE, "who": "juniper", "status": session,
                "armed_at": (NOW - timedelta(minutes=1)).isoformat(),
                "live_at": NOW.isoformat() if session == "live" else None,
                "expires_at": (NOW + timedelta(seconds=expires_in_s)).isoformat(),
                "moves_used": moves_used, "moves_max": 10, "ended_reason": ended_reason}
    return {"status": status, "age_s": 1.0,
            "state": {"control_mode": "SAFE_IDLE", "orion_session": sess,
                      "camera": {"availability": "observed", "value": {"witness_calibrated": calibrated}}},
            "outcomes": []}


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
            return {"type": "message", "channel": bt.OUTCOME_CHANNEL, "data": json.dumps(self.bus.inbox.pop(0))}
        self.bus.clock.t += timeout  # nothing arrived: the wait slice passes
        return None


class FakeBus:
    """Records publishes. answer(request_payload) returns the outcome payloads the Pi would publish."""

    def __init__(self, clock, answer=None, subscribe_error=None, publish_error=None, unsubscribe_error=None,
                 read_error_after=None):
        self.clock, self.answer = clock, answer
        self.subscribe_error, self.publish_error = subscribe_error, publish_error
        self.unsubscribe_error, self.read_error_after, self.reads = unsubscribe_error, read_error_after, 0
        self.published, self.inbox, self.subscribed = [], [], []
        self.codec = SimpleNamespace(decode=self._decode)

    @staticmethod
    def _decode(data):
        payload = json.loads(data)
        return SimpleNamespace(ok=True, envelope=SimpleNamespace(payload=payload))

    @asynccontextmanager
    async def subscribe(self, *channels):
        if self.subscribe_error:
            raise self.subscribe_error
        self.subscribed.append(channels)
        yield FakePubSub(self)
        if self.unsubscribe_error:
            raise self.unsubscribe_error

    async def publish(self, channel, envelope):
        assert self.subscribed, "the outcome subscription must open before the request is published"
        if self.publish_error:
            raise self.publish_error
        self.published.append((channel, envelope))
        if self.answer:
            self.inbox.extend(self.answer(envelope.payload))


def run(*, args=ARGS, origin=CHAT, proj=None, bus=None, get=None):
    clock = bus.clock if bus is not None else Clock()
    seen = []

    def fake_get(url, timeout):
        seen.append(url)
        if isinstance(proj, Exception):
            raise proj
        return proj if proj is not None else projection()

    result = asyncio.run(bt.traverse(args=args, origin=origin, bus=bus, source=SOURCE, correlation_id="turn-1",
                                     hub_base_url=HUB, get=get or fake_get, now=lambda: NOW, mono=clock,
                                     new_id=lambda: "fixedid"))
    return result, seen


def oc(req, status, reason="r", **kw):
    return {"action_id": req["action_id"], "status": status, "reason": reason, **kw}


# ---------------------------------------------------------------------- origin
@pytest.mark.parametrize("origin", [
    None,
    {},
    {**CHAT, "utterance_origin": None},
    {**CHAT, "utterance_origin": "orion"},            # curiosity
    {**CHAT, "policy_dispatch_only": True},           # orion-actions, workflows, durable runs
    {**CHAT, "capability_bridge": True},
    {**CHAT, "workflow_subverb": True},
    {**CHAT, "options_source": "orion-actions"},
    {**CHAT, "trigger_source": "orion-harness-governor"},
    {**CHAT, "trigger_source": "orion-actions"},
    {**CHAT, "trigger_source": None},
])
def test_non_chat_origins_are_refused_before_any_read_or_send(origin):
    bus = FakeBus(Clock())
    result, seen = run(origin=origin, bus=bus)
    assert (result["status"], result["reason"], result["sent"]) == ("refused", "origin_not_allowed", False)
    assert seen == [] and bus.published == [] and bus.subscribed == []


def test_a_chat_turn_with_juniper_is_the_one_allowed_origin():
    assert bt.origin_refusal(CHAT) is None


# ------------------------------------------------------------------- arguments
@pytest.mark.parametrize("extra", ["left", "right", "speed", "ttl_ms", "orion_session_id", "action_id", "body_id"])
def test_speeds_ttl_lease_and_ids_are_not_accepted_from_the_model(extra):
    bus = FakeBus(Clock())
    result, seen = run(args={**ARGS, extra: 1}, bus=bus)
    assert (result["status"], result["reason"]) == ("refused", "bad_args") and extra in result["detail"]
    assert seen == [] and bus.published == []


@pytest.mark.parametrize("patch", [
    {"motion": "left"}, {"effort": "high"}, {"duration_ms": 199}, {"duration_ms": 1001}, {"duration_ms": True},
    {"duration_ms": "fast"}, {"why": "  "}, {"why": "x" * 281}, {"why": None},
])
def test_bad_argument_values_are_refused(patch):
    result, _ = run(args={**ARGS, **patch}, bus=FakeBus(Clock()))
    assert (result["status"], result["reason"], result["sent"]) == ("refused", "bad_args", False)


def test_missing_argument_is_refused():
    result, _ = run(args={k: v for k, v in ARGS.items() if k != "why"}, bus=FakeBus(Clock()))
    assert result["reason"] == "bad_args"


# ------------------------------------------------------------------ no_session
@pytest.mark.parametrize("proj, word", [
    (OSError("refused"), "hub unreachable"),
    (projection(status="stale"), "stale"),
    (projection(status="never_published"), "never published"),
    (projection(session=None), "no session is armed"),
    (projection(session="pending_rc_proof"), "RC proof"),
    (projection(session="ended", ended_reason="rc_takeover"), "rc_takeover"),
    (projection(expires_in_s=-1), "expired"),
    (projection(moves_used=10), "no moves left"),
])
def test_no_session_is_refused_before_sending(proj, word):
    bus = FakeBus(Clock())
    result, seen = run(proj=proj, bus=bus)
    assert (result["status"], result["reason"], result["sent"]) == ("refused", "no_session", False)
    assert word in result["detail"]
    assert bus.published == [] and bus.subscribed == []
    assert seen == [HUB + "/api/physical-body/state"]


def test_medium_effort_is_refused_before_sending_while_the_witness_is_uncalibrated():
    bus = FakeBus(Clock())
    result, _ = run(args={**ARGS, "effort": "medium"}, bus=bus)
    assert (result["status"], result["reason"], result["sent"]) == ("refused", "effort_not_allowed", False)
    assert bus.published == []


def test_medium_effort_is_sent_once_the_witness_is_calibrated():
    bus = FakeBus(Clock(), answer=lambda req: [oc(req, "completed", witness_reason="witnessed", motion_observed=True)])
    result, _ = run(args={**ARGS, "effort": "medium"}, proj=projection(calibrated=True), bus=bus)
    assert result["status"] == "completed" and result["motion_observed"] is True
    assert bus.published[0][1].payload["effort"] == "medium"


def test_a_stale_body_state_never_counts_as_calibrated():
    facts = bt.session_facts(projection(status="stale", calibrated=True), now=NOW)
    assert facts["ok"] is False and facts["witness_calibrated"] is False


# ------------------------------------------------------------------- the send
def test_one_typed_request_goes_out_and_the_outcome_with_its_witness_comes_back():
    def answer(req):
        return [oc(req, "accepted", "uno ack"), oc(req, "applied"),
                oc(req, "completed", "uno applied the output; ttl ran out"),
                oc(req, "completed", "uno applied the output; ttl ran out", witness_reason="uncalibrated",
                   witness={"before_sha256": "aa", "after_sha256": "bb", "peak_strength": 0.4})]

    bus = FakeBus(Clock(), answer=answer)
    result, seen = run(bus=bus)
    assert len(bus.published) == 1
    channel, env = bus.published[0]
    assert channel == "orion:physical_body:action_request" and env.kind == "physical_body.action_request.v1"
    req = PhysicalBodyActionRequestV1.model_validate(env.payload)
    assert (req.action_id, req.orion_session_id, req.correlation_id) == ("orion-fixedid", LEASE, "turn-1")
    assert (req.motion, req.effort, req.duration_ms, req.why) == ("forward", "low", 500, ARGS["why"])
    assert req.requested_at == NOW and req.source_controller == "orion-cortex-exec"
    assert bus.subscribed == [("orion:physical_body:outcome",)]
    assert (result["status"], result["sent"], result["action_id"]) == ("completed", True, "orion-fixedid")
    assert (result["witness_reason"], result["motion_observed"]) == ("uncalibrated", None)
    assert (result["before_sha256"], result["after_sha256"]) == ("aa", "bb")
    assert "Motion was not observed (witness uncalibrated)" in result["summary"]
    # The only read is the Hub body state: no now read, no record_use (spec 6.2 steps 3 and 6).
    assert seen == [HUB + "/api/physical-body/state"]


def test_the_module_never_reads_the_now_or_records_a_use():
    src = open(bt.__file__, encoding="utf-8").read()
    for word in ("/temporal-self", "record_use(", "temporal_self"):
        assert word not in src, word


def test_a_completed_move_without_a_witness_answer_is_returned_after_the_witness_wait():
    bus = FakeBus(Clock(), answer=lambda req: [oc(req, "completed")])
    start = bus.clock.t
    result, _ = run(bus=bus)
    assert result["status"] == "completed" and result["witness_reason"] is None
    assert bus.clock.t - start == pytest.approx(bt.WITNESS_WAIT_S, abs=0.3)


def test_outcomes_for_other_actions_are_ignored():
    def answer(req):
        return [{"action_id": "rc-other-1", "status": "completed", "reason": "rc_demonstration"},
                {"action_id": "orion-someone-else", "status": "failed", "reason": "x"},
                oc(req, "completed", witness_reason="uncalibrated")]

    result, _ = run(bus=FakeBus(Clock(), answer=answer))
    assert result["status"] == "completed"


@pytest.mark.parametrize("word, retry, phrase", [
    ("too_soon", 2.1, "Wait 2.1 s"),
    ("rc_proof_stale", 3.0, "move the RC sticks once"),
])
def test_retry_after_s_is_passed_to_the_model(word, retry, phrase):
    bus = FakeBus(Clock(), answer=lambda req: [oc(req, "rejected", f"admission:{word}", retry_after_s=retry,
                                                  witness_reason="gate_refused")])
    result, _ = run(bus=bus)
    assert (result["status"], result["reason"], result["retry_after_s"]) == ("rejected", f"admission:{word}", retry)
    assert phrase in result["guidance"] and phrase in result["summary"]
    assert len(bus.published) == 1


@pytest.mark.parametrize("word, who", [
    ("held_after_stopped_by_juniper", "Juniper pressed STOP"),
    ("held_after_rc_takeover", "Juniper took over with the remote"),
])
def test_a_hold_after_her_stop_or_takeover_says_what_lifts_it(word, who):
    """Free roam: the car refuses Orion's single moves after her STOP or a remote takeover."""
    bus = FakeBus(Clock(), answer=lambda req: [oc(req, "rejected", f"admission:{word}", witness_reason="gate_refused")])
    result, _ = run(bus=bus)
    assert (result["status"], result["reason"]) == ("rejected", f"admission:{word}")
    for text in (result["guidance"], result["summary"]):
        assert who in text and "starts a roam, jogs the car, or opens a new window" in text
        assert "Do not ask again until then" in text
    # Not the session-over sentence: the session is not over, the car is held.
    assert "arms a new one" not in result["guidance"]
    assert len(bus.published) == 1  # one ask, no retry


def test_a_refusal_without_witness_fields_returns_at_once():
    bus = FakeBus(Clock(), answer=lambda req: [oc(req, "rejected", "admission:lease_ended")])
    start = bus.clock.t
    result, _ = run(bus=bus)
    assert result["reason"] == "admission:lease_ended" and bus.clock.t == start
    assert "Juniper arms a new one" in result["guidance"]


def test_no_outcome_in_time_is_outcome_unknown_and_the_verb_never_retries():
    bus = FakeBus(Clock(), answer=lambda req: [oc(req, "accepted", "uno ack")])
    start = bus.clock.t
    result, _ = run(bus=bus)
    assert (result["status"], result["sent"], result["last_status_seen"]) == ("outcome_unknown", True, "accepted")
    assert "Unknown is not success" in result["summary"]
    assert len(bus.published) == 1, "one request, never a second"
    # duration_ms + 5 s, not longer.
    assert bus.clock.t - start == pytest.approx(0.5 + bt.OUTCOME_WAIT_EXTRA_S, abs=0.3)


def test_an_ask_the_pi_never_answers_still_leaves_one_log_line_with_its_action_id(caplog):
    """Orion's review of PR #4941, round 2: a request the Pi never hears makes no row anywhere. The line is
    written before the publish, so 'asked, nothing came back' can be told from 'never asked'. Never why."""
    import logging
    bus = FakeBus(Clock())
    with caplog.at_level(logging.INFO, logger="orion.embodiment.body_traverse"):
        result, _ = run(bus=bus)
    asks = [r.getMessage() for r in caplog.records if r.getMessage().startswith("body_traverse_ask ")]
    assert len(asks) == 1 and result["status"] == bt.OUTCOME_UNKNOWN
    assert f"action_id={result['action_id']}" in asks[0] and "motion=" in asks[0] and "lease=" in asks[0]
    assert ARGS["why"] not in " ".join(r.getMessage() for r in caplog.records), "why never reaches a log line"


def test_a_refused_ask_writes_no_ask_line_because_nothing_was_sent(caplog):
    import logging
    with caplog.at_level(logging.INFO, logger="orion.embodiment.body_traverse"):
        result, _ = run(bus=None)
    assert result["sent"] is False
    assert not [r for r in caplog.records if r.getMessage().startswith("body_traverse_ask ")]


def test_silence_is_outcome_unknown():
    bus = FakeBus(Clock())
    result, _ = run(bus=bus)
    assert (result["status"], result["last_status_seen"]) == ("outcome_unknown", None)
    assert len(bus.published) == 1


# ----------------------------------------------------------------- bus trouble
def test_no_bus_sends_nothing():
    result, _ = run(bus=None)
    assert (result["status"], result["reason"], result["sent"]) == ("refused", "bus_unavailable", False)


def test_a_failed_subscription_sends_nothing():
    bus = FakeBus(Clock(), subscribe_error=RuntimeError("Bus disabled"))
    result, _ = run(bus=bus)
    assert (result["status"], result["reason"], result["sent"]) == ("refused", "bus_unavailable", False)
    assert bus.published == []


def test_a_catalog_refusal_at_publish_sends_nothing():
    result, _ = run(bus=FakeBus(Clock(), publish_error=ValueError("Payload validation failed")))
    assert (result["status"], result["reason"], result["sent"]) == ("refused", "bus_unavailable", False)


def test_a_broken_connection_at_publish_is_unknown_not_refused():
    result, _ = run(bus=FakeBus(Clock(), publish_error=ConnectionError("reset")))
    assert (result["status"], result["sent"]) == ("outcome_unknown", True)


def test_why_is_not_in_the_result_or_the_summary():
    """Spec 6.2 'Where why goes': the request and the stored row carry it; the verb's answer does not echo it."""
    bus = FakeBus(Clock(), answer=lambda req: [oc(req, "completed", witness_reason="uncalibrated")])
    result, _ = run(bus=bus)
    assert ARGS["why"] not in json.dumps(result)


# ------------------------------------------------------------------ code review 2026-12-10
def test_a_bus_error_while_unsubscribing_does_not_turn_a_known_result_into_unknown():
    bus = FakeBus(Clock(), unsubscribe_error=ConnectionError("redis went away"),
                  answer=lambda req: [oc(req, "completed", witness_reason="uncalibrated")])
    result, _ = run(bus=bus)
    assert (result["status"], result["sent"], result["witness_reason"]) == ("completed", True, "uncalibrated")


def test_a_bus_error_after_the_terminal_outcome_keeps_the_outcome():
    """The Pi said completed; the connection drops while the verb waits for the witness follow-up."""
    bus = FakeBus(Clock(), read_error_after=1, answer=lambda req: [oc(req, "completed")])
    result, _ = run(bus=bus)
    assert result["status"] == "completed" and result["witness_reason"] is None
    assert "not reported yet" in result["summary"]


def test_a_bus_error_before_any_terminal_outcome_is_still_outcome_unknown():
    bus = FakeBus(Clock(), read_error_after=1, answer=lambda req: [oc(req, "accepted")])
    result, _ = run(bus=bus)
    assert (result["status"], result["sent"]) == (bt.OUTCOME_UNKNOWN, True)
    assert len(bus.published) == 1, "never a second request"


def test_the_witness_wait_covers_the_runtimes_worst_case():
    """Runtime: up to 1.5 s joining the pin thread plus a 2.0 s Retina timeout before the follow-up."""
    assert bt.WITNESS_WAIT_S >= 1.5 + 2.0
