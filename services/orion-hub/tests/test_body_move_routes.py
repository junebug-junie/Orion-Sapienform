"""POST /api/body/move (issue #4932): the Hub's live-turn check, and the Cortex request it sends."""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.embodiment import body_traverse as bt
from orion.hub import live_turns
from scripts import body_move_routes as mod

WORDS = {"motion": "forward", "effort": "low", "duration_ms": 400, "why": "to see the doorway"}


def _client_from(app, host: str) -> TestClient:
    """A TestClient whose requests arrive from `host` (older Starlette has no client= argument)."""
    async def asgi(scope, receive, send):
        if scope.get("type") == "http":
            scope = dict(scope, client=(host, 50000))
        await app(scope, receive, send)

    return TestClient(asgi)


class FakeCortex:
    def __init__(self, skill_result=None, error: BaseException | None = None, gate: asyncio.Event | None = None):
        self.skill_result, self.error, self.gate = skill_result, error, gate
        self.calls: list = []

    async def chat(self, request, correlation_id=None, *, rpc_timeout_sec=None):
        self.calls.append((request, correlation_id, rpc_timeout_sec))
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        # The live shape: the verb's answer sits in the step, never in cortex_result.metadata.
        return _real_chat_result(self.skill_result, ok=True)


@pytest.fixture
def client(monkeypatch):
    live_turns._reset_for_tests()
    holder = {"cortex": FakeCortex({"status": "completed", "reason": "applied", "sent": True,
                                    "action_id": "orion-abc", "summary": "completed: forward low 400 ms"})}
    monkeypatch.setattr(mod, "_cortex_client", lambda: holder["cortex"])
    app = FastAPI()
    app.include_router(mod.router)
    yield _client_from(app, "172.18.0.7"), holder  # the harness governor on app-net
    live_turns._reset_for_tests()


def _post(tc, turn_id="turn-1", **over):
    return tc.post("/api/body/move", json={"turn_id": turn_id, **WORDS, **over}).json()


def test_unknown_turn_is_refused_and_nothing_is_sent(client):
    tc, holder = client
    body = _post(tc, "no-such-turn")
    assert (body["status"], body["reason"], body["sent"]) == ("refused", "origin_not_allowed", False)
    assert holder["cortex"].calls == []


def test_a_turn_not_typed_by_juniper_in_a_browser_is_refused(client):
    tc, holder = client
    with live_turns.opened("turn-1", browser_turn_outside_docker=False):
        body = _post(tc)
    assert body["reason"] == "origin_not_allowed" and "did not come from Juniper's Hub chat" in body["detail"]
    assert holder["cortex"].calls == []


def test_a_finished_turn_is_refused(client):
    tc, holder = client
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        pass
    assert _post(tc)["reason"] == "origin_not_allowed"
    assert holder["cortex"].calls == []


def test_live_juniper_turn_sends_the_verb_with_the_words_where_the_adapter_reads_them(client):
    tc, holder = client
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        body = _post(tc)
    assert body["status"] == "completed" and body["action_id"] == "orion-abc"
    uuid.UUID(body["move_corr"])  # the bus envelope requires a UUID
    (req, corr, timeout), = holder["cortex"].calls
    assert req.verb == "skills.body.traverse.v1" and corr == body["move_corr"] and timeout == mod.RPC_TIMEOUT_SEC
    assert req.metadata["skill_args"] == WORDS          # verb_adapters._skill_args reads metadata.skill_args
    assert req.metadata["utterance_origin"] == "juniper"
    # Gate mark, not authorship. No unread chooser field: the Pi's row (source=orion) names who chose.
    assert "move_chooser" not in req.metadata
    assert req.metadata["body_move_turn_id"] == "turn-1"
    # No dispatch flag: the verb's origin gate would refuse it.
    assert not (req.options or {}).get("policy_dispatch_only") and not (req.options or {}).get("source")


def test_the_origin_cortex_exec_builds_from_this_request_passes_the_verbs_gate(client):
    """The same turn_origin keys cortex-exec reads (executor._turn_origin_from_ctx): metadata.utterance_origin,
    options.policy_dispatch_only/source, trigger_source from cortex-orch's _plan_args."""
    tc, holder = client
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        _post(tc)
    req = holder["cortex"].calls[0][0]
    opts = req.options or {}
    origin = {"utterance_origin": req.metadata.get("utterance_origin"),
              "policy_dispatch_only": bool(opts.get("policy_dispatch_only")),
              "options_source": opts.get("source"), "capability_bridge": bool(req.metadata.get("capability_bridge")),
              "workflow_subverb": bool(req.metadata.get("workflow_subverb")), "trigger_source": "cortex-orch"}
    assert bt.origin_refusal(origin) is None
    assert bt.parse_args(req.metadata["skill_args"])[1] is None


def test_move_cap_per_turn_counts_only_sent_moves(client):
    tc, holder = client
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        holder["cortex"].skill_result = {"status": "refused", "reason": "no_session", "sent": False}
        for _ in range(5):
            assert _post(tc)["reason"] == "no_session"
        holder["cortex"].skill_result = {"status": "completed", "reason": "ok", "sent": True,
                                          "action_id": "orion-cap"}
        for _ in range(live_turns.MAX_MOVES_PER_TURN):
            assert _post(tc)["status"] == "completed"
        body = _post(tc)
    assert (body["status"], body["reason"]) == ("refused", "move_limit")
    assert len(holder["cortex"].calls) == 5 + live_turns.MAX_MOVES_PER_TURN


def test_cortex_timeout_is_outcome_unknown_and_counts_as_sent(client):
    tc, holder = client
    holder["cortex"] = FakeCortex(error=TimeoutError())
    with live_turns.opened("turn-1", browser_turn_outside_docker=True) as turn:
        body = _post(tc)
        assert turn.moves_sent == 1 and not turn.move_in_flight
    assert (body["status"], body["sent"]) == ("outcome_unknown", True)


def test_a_cortex_error_after_the_call_started_counts_as_sent(client):
    tc, holder = client
    holder["cortex"] = FakeCortex(error=RuntimeError("bus dropped"))
    with live_turns.opened("turn-1", browser_turn_outside_docker=True) as turn:
        body = _post(tc)
        assert turn.moves_sent == 1
    assert (body["status"], body["reason"], body["sent"]) == ("outcome_unknown", "cortex_error", True)


def test_missing_skill_result_is_not_success(client):
    tc, holder = client
    holder["cortex"] = FakeCortex(skill_result=None)
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        body = _post(tc)
    assert body["status"] == "outcome_unknown" and body["reason"] == "no_skill_result"


def test_no_cortex_client_is_refused_and_frees_the_turn(client):
    tc, holder = client
    holder["cortex"] = None
    with live_turns.opened("turn-1", browser_turn_outside_docker=True) as turn:
        assert _post(tc)["reason"] == "bus_unavailable"
        assert not turn.move_in_flight and turn.moves_sent == 0


def test_extra_fields_are_rejected(client):
    tc, holder = client
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        resp = tc.post("/api/body/move", json={"turn_id": "turn-1", **WORDS, "lease_id": "x"})
    assert resp.status_code == 422 and holder["cortex"].calls == []


def test_one_move_at_a_time_per_turn():
    live_turns._reset_for_tests()
    with live_turns.opened("turn-1", browser_turn_outside_docker=True) as turn:
        assert live_turns.claim_move(turn) is None
        assert live_turns.claim_move(turn) == "one_move_at_a_time"
        live_turns.finish_move(turn, sent=True)
        assert live_turns.claim_move(turn) is None


def test_why_is_never_logged(client, caplog):
    tc, holder = client
    caplog.set_level("INFO")
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        _post(tc)
    assert "body_move_ask" in caplog.text and WORDS["why"] not in caplog.text


@pytest.mark.parametrize("host", ["127.0.0.1", "192.168.1.20", "100.64.1.2"])
def test_callers_outside_docker_are_refused(client, host):
    """dig runs only in the governor (app-net). LAN, Tailscale and host callers have no reason to call."""
    _, holder = client
    app = FastAPI()
    app.include_router(mod.router)
    tc = _client_from(app, host)
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        body = _post(tc)
    assert body["reason"] == "origin_not_allowed" and holder["cortex"].calls == []


def test_every_refusal_is_logged_with_the_turn_kind(client, caplog):
    tc, _ = client
    caplog.set_level("INFO")
    with live_turns.opened("turn-bg", browser_turn_outside_docker=False, origin="orion"):
        _post(tc, "turn-bg")
    _post(tc, "turn-gone")
    assert "body_move_refused turn=turn-bg reason=origin_not_allowed why_code=not_her_chat listed=True origin=orion" in caplog.text
    assert "body_move_refused turn=turn-gone reason=origin_not_allowed why_code=not_live listed=False" in caplog.text


def test_the_move_id_fits_the_bus_envelope(client):
    """Live 2026-12-10: a 'bodymove-' prefix failed BaseEnvelope's UUID correlation_id before anything was sent."""
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    tc, holder = client
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        body = _post(tc)
    corr = holder["cortex"].calls[0][1]
    assert corr == body["move_corr"]
    BaseEnvelope(kind="cortex.gateway.chat.request", source=ServiceRef(name="orion-hub"), correlation_id=corr,
                 payload=holder["cortex"].calls[0][0].model_dump())


def test_why_over_280_characters_is_rejected(client):
    tc, holder = client
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        resp = tc.post("/api/body/move", json={"turn_id": "turn-1", **{**WORDS, "why": "x" * 281}})
    assert resp.status_code == 422 and holder["cortex"].calls == []


@pytest.mark.parametrize("skill", [
    {"status": "completed", "skill_name": "skills.other.v1", "action_id": "orion-1", "sent": True},
])
def test_a_result_that_is_not_this_verb_is_unknown(client, skill):
    tc, holder = client
    holder["cortex"] = FakeCortex(skill)
    with live_turns.opened("turn-1", browser_turn_outside_docker=True) as turn:
        body = _post(tc)
        assert turn.moves_sent == 1
    assert (body["status"], body["reason"], body["sent"]) == ("outcome_unknown", "no_skill_result", True)


@pytest.mark.parametrize("skill", [
    {"status": "completed", "action_id": "rc-1", "sent": True},
    {"status": "completed", "sent": True},
    {"status": "outcome_unknown", "sent": True},
])
def test_a_non_refusal_without_a_prefix_action_id_is_not_finished(client, skill):
    """A completed or unknown answer with no orion- id must not leave the Hub as a joinable finish."""
    tc, holder = client
    holder["cortex"] = FakeCortex(skill)
    with live_turns.opened("turn-1", browser_turn_outside_docker=True) as turn:
        body = _post(tc)
        assert turn.moves_sent == 1
    assert (body["status"], body["reason"], body["action_id"]) == ("outcome_unknown", "action_id_missing", None)


def test_a_verb_refusal_with_no_action_id_is_still_the_verbs_answer(client):
    tc, holder = client
    holder["cortex"].skill_result = {"status": "refused", "reason": "no_session", "sent": False}
    with live_turns.opened("turn-1", browser_turn_outside_docker=True) as turn:
        body = _post(tc)
        assert turn.moves_sent == 0
    assert body["reason"] == "no_session" and body["sent"] is False


def test_a_move_posted_after_stop_is_refused_not_live(client, caplog):
    tc, holder = client
    caplog.set_level("INFO")
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        assert live_turns.stop("turn-1") is True
        body = _post(tc)
    assert body["status"] == "refused" and body["reason"] == "origin_not_allowed" and body["why_code"] == "stopped"
    assert "stopped" in body["detail"] and "not recalled" in body["detail"]
    assert "why_code=stopped" in caplog.text
    assert holder["cortex"].calls == []


def test_a_move_posted_after_the_stopped_turn_ends_is_still_stopped(client):
    tc, holder = client
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        assert live_turns.stop("turn-1") is True
    body = _post(tc)
    assert body["why_code"] == "stopped"
    assert holder["cortex"].calls == []


def test_every_refusal_names_its_why_code_in_the_body(client):
    # The ask file copies why_code, so a gone turn and a background turn read apart (Orion's review of PR #4967, q2).
    tc, holder = client
    assert _post(tc, "turn-gone")["why_code"] == "not_live"
    with live_turns.opened("turn-bg", browser_turn_outside_docker=False):
        assert _post(tc, "turn-bg")["why_code"] == "not_her_chat"
    assert holder["cortex"].calls == []


def test_the_route_and_the_verb_share_one_action_id_prefix():
    # If the verb's prefix moved alone, every answered move would read outcome_unknown (no_skill_result).
    assert mod.ACTION_ID_PREFIX == bt.ACTION_ID_PREFIX


def _real_chat_result(skill_result: dict | None, *, ok: bool, steps: int = 1, top_metadata: dict | None = None):
    """The reply shape cortex-exec and cortex-orch really send (orion/schemas/cortex)."""
    from orion.schemas.cortex.contracts import CortexChatResult, CortexClientResult
    from orion.schemas.cortex.types import StepExecutionResult

    out = {"ok": ok, "metadata": {"skill_name": mod.MOVE_VERB, "skill_result": skill_result}}
    step_list = [StepExecutionResult(status="success" if ok else "fail", verb_name=mod.MOVE_VERB,
                                     step_name=mod.MOVE_VERB, order=i, result={mod.MOVE_VERB: out})
                 for i in range(steps)]
    cr = CortexClientResult(ok=ok, mode="brain", verb=mod.MOVE_VERB, status="success" if ok else "fail",
                            final_text="", steps=step_list, metadata=top_metadata or {})
    return CortexChatResult(cortex_result=cr, final_text="")


def test_a_verb_refusal_reaches_orion_from_the_step_result(client):
    """Live 2026-12-10 08:37Z and 08:54Z: the verb said no_session, the Hub read only cortex_result.metadata and told
    Orion no_skill_result."""
    tc, holder = client

    class Real(FakeCortex):
        async def chat(self, request, correlation_id=None, *, rpc_timeout_sec=None):
            self.calls.append((request, correlation_id, rpc_timeout_sec))
            return _real_chat_result({"status": "refused", "reason": "no_session", "sent": False,
                                      "summary": "refused (no_session)"}, ok=False)

    holder["cortex"] = Real()
    with live_turns.opened("turn-1", browser_turn_outside_docker=True) as turn:
        body = _post(tc)
        assert turn.moves_sent == 0
    assert (body["status"], body["reason"]) == ("refused", "no_session")


def test_a_completed_move_reaches_orion_from_the_step_result(client):
    """Live 2026-12-10 09:08Z: the car moved (embodied_action orion-7908a632 completed), but cortex_result.metadata
    had no skill_result and the Hub told Orion no_skill_result. The step held it."""
    tc, holder = client

    class Real(FakeCortex):
        async def chat(self, request, correlation_id=None, *, rpc_timeout_sec=None):
            self.calls.append((request, correlation_id, rpc_timeout_sec))
            return _real_chat_result({"status": "completed", "reason": "applied_output_ttl_elapsed", "sent": True,
                                      "action_id": "orion-7908a6329de143c98399557a81b41f4f",
                                      "summary": "completed"}, ok=True)

    holder["cortex"] = Real()
    with live_turns.opened("turn-1", browser_turn_outside_docker=True) as turn:
        body = _post(tc)
        assert turn.moves_sent == 1
    assert (body["status"], body["action_id"]) == ("completed", "orion-7908a6329de143c98399557a81b41f4f")


def test_metadata_only_answer_is_not_read(client):
    """Nothing on this path writes cortex_result.metadata.skill_result; the route no longer falls back to it."""
    tc, holder = client

    class MetaOnly(FakeCortex):
        async def chat(self, request, correlation_id=None, *, rpc_timeout_sec=None):
            self.calls.append((request, correlation_id, rpc_timeout_sec))
            r = _real_chat_result(None, ok=True, top_metadata={"skill_result": {"status": "completed",
                                                                                "action_id": "orion-x"}})
            return r

    holder["cortex"] = MetaOnly()
    with live_turns.opened("turn-1", browser_turn_outside_docker=True):
        body = _post(tc)
    assert (body["status"], body["reason"]) == ("outcome_unknown", "no_skill_result")


def test_the_last_step_with_the_verb_wins():
    from orion.schemas.cortex.contracts import CortexClientResult
    from orion.schemas.cortex.types import StepExecutionResult

    def step(order, status):
        md = {"skill_name": mod.MOVE_VERB, "skill_result": {"status": status}}
        return StepExecutionResult(status="success", verb_name=mod.MOVE_VERB, step_name=mod.MOVE_VERB,
                                   order=order, result={mod.MOVE_VERB: {"metadata": md}})

    cr = CortexClientResult(ok=True, mode="brain", verb=mod.MOVE_VERB, status="success", final_text="",
                            steps=[step(2, "completed"), step(1, "refused")])
    skill, where = mod.skill_result_from(cr)
    assert (skill["status"], where) == ("completed", "step2")


def test_a_turn_from_the_car_can_not_move_it_and_is_told_the_true_reason(client, monkeypatch):
    """Speech from the car reaches Orion's full turn, whose sandbox can ask. It brings no right over the car, not even to stop it."""
    from scripts import body_roam_routes as roam

    tc, holder = client
    monkeypatch.setattr(roam, "_cortex_client", lambda: holder["cortex"])
    app = FastAPI()
    app.include_router(roam.router)
    sandbox = _client_from(app, "172.18.0.7")
    with live_turns.opened("turn-1", browser_turn_outside_docker=False, at_the_car=True, origin="juniper"):
        said = [_post(tc)] + [sandbox.post("/api/body/roam", json={"turn_id": "turn-1", "op": op, "why": "to see", **more}).json()
                              for op, more in (("start", {"intent": "look"}), ("set_intent", {"intent": "look"}))]
    for answer in said:
        assert (answer["status"], answer["reason"], answer["why_code"]) == ("refused", "origin_not_allowed", "said_at_the_car")
        assert "came from the car" in answer["detail"] and "game turn" not in answer["detail"]
    assert holder["cortex"].calls == []


@pytest.mark.parametrize("origin,mark", [("juniper", "juniper"), ("", "orion")])
def test_a_turn_from_the_car_can_stop_a_roam(monkeypatch, origin, mark):
    """A stop sets nothing moving. A clock line ("" here) is Orion's own turn at the car."""
    from scripts import body_roam_routes as roam

    asked: list = []

    async def chat(request, correlation_id=None, *, rpc_timeout_sec=None):
        asked.append(request)
        return SimpleNamespace(cortex_result=None)
    monkeypatch.setattr(roam, "_cortex_client", lambda: SimpleNamespace(chat=chat))
    app = FastAPI()
    app.include_router(roam.router)
    with live_turns.opened("turn-1", browser_turn_outside_docker=False, at_the_car=True, origin=origin):
        said = _client_from(app, "172.18.0.7").post("/api/body/roam", json={"turn_id": "turn-1", "op": "stop"}).json()
    assert said["sent"] is True
    [request] = asked
    assert request.metadata["skill_args"] == {"op": "stop"} and request.metadata["utterance_origin"] == mark


def test_unknown_outcomes_are_logged(client, caplog):
    tc, holder = client
    holder["cortex"] = FakeCortex(skill_result=None)
    with caplog.at_level("WARNING"), live_turns.opened("turn-1", browser_turn_outside_docker=True):
        _post(tc)
    assert any("body_move_unknown" in r.getMessage() and "no_skill_result" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("op,passes", [("start", False), ("set_intent", False), ("stop", True)])
def test_the_deeper_turn_behind_a_short_reply_can_stop_the_car_and_not_set_it_moving(client, monkeypatch, op, passes):
    from scripts import body_roam_routes as roam

    tc, holder = client
    asked: list = []

    async def chat(request, correlation_id=None, *, rpc_timeout_sec=None):
        asked.append(request)
        return SimpleNamespace(cortex_result=None)
    monkeypatch.setattr(roam, "_cortex_client", lambda: SimpleNamespace(chat=chat))
    app = FastAPI()
    app.include_router(roam.router)
    words = {"op": op, "why": "to see", **({} if op == "stop" else {"intent": "look around"})}
    with live_turns.opened("turn-1", browser_turn_outside_docker=False, deeper_turn=True, origin="juniper"):
        said = _client_from(app, "172.18.0.7").post("/api/body/roam", json={"turn_id": "turn-1", **words}).json()
        moved = _post(tc)
    assert len(asked) == int(passes)
    if passes:
        assert asked[0].metadata["utterance_origin"] == "juniper"
    else:
        assert said["why_code"] == "deeper_turn" and "behind a short reply" in said["detail"]
    assert (moved["reason"], moved["why_code"]) == ("origin_not_allowed", "deeper_turn") and holder["cortex"].calls == []
