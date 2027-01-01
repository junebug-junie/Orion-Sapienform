"""Every non-Claude-Code request that can land on hecate's lent lane, as the gateway would send it to Lapilli.

The agent, metacog, fast and operator classes in config/gpu_pool.yaml may all be placed on agent-deep, and so may
every call of a run whose hold sits there. Each case below runs the caller's REAL request builder with made-up
content, carries it through the real cortex-orch and cortex-exec code when the caller goes that way, and ends in the
real gateway code with backend "lapilli". Nothing here opens a socket: the bus and the HTTP client are stand-ins.

    cases = build_cases()                       # list[LaneCase]
    case.payload                                # the JSON body the gateway would POST to /v1/chat/completions
    case.check(text) / case.check(text, raw)    # what the caller's own parser says is wrong with a reply; [] = usable

For a live run (only with a yes, the lane is shared): POST each payload, then pass the reply's message.content and
the whole reply to check(). "logprobs" cases read the reply's token scores, so they need raw.

    python services/orion-lapilli-host/evals/lane_requests.py            # one line per case
    python services/orion-lapilli-host/evals/lane_requests.py --dump DIR # one JSON file per payload

A caller that is NOT here and why: memory distill, judge, prime, retro_watch, affect vision and the foveal look ride
classes that never list agent-deep. The two AI Town HTTP requests are written by hand from their TypeScript, because
Python cannot import it; HAND_WRITTEN names them.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import io
import json
import logging
import os
import socket
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Awaitable, Callable, Iterator, Mapping
from unittest.mock import MagicMock, patch

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CORR = "00000000-0000-4000-8000-000000000001"
LANE_URL = "http://lapilli.invalid:8021"
HAND_WRITTEN = ("aitown_npc_talk", "aitown_scene_writer")

# The values the services' .env_example files ship, where they shape the request. Set here so a shell or a stray .env
# cannot change what the cases prove. The bus is off: importing a service must never reach a live one.
ENV = {
    "ORION_BUS_ENABLED": "false",
    "ORION_BUS_URL": "redis://127.0.0.1:1/0",
    "ORION_BUS_ENFORCE_CATALOG": "false",
    "DATABASE_URL": "",
    "GPU_POOL_CONFIG_PATH": str(REPO / "config" / "gpu_pool.yaml"),
    "LLM_PROFILES_CONFIG_PATH": str(REPO / "config" / "llm_profiles.yaml"),
    "LLM_LOGPROB_SUMMARY_ENABLED": "true",
    "LLM_LOGPROB_NATIVE_COMPLETION_ENABLED": "true",
    "LLM_STRUCTURED_OUTPUT_METHOD": "none",
    "LLM_LANE_ROUTING_ENABLED": "true",
    "LLM_ROUTE_DEFAULT": "quick",
    "LLM_CHAT_QUICK_MAX_TOKENS": "8000",
    "LLM_CHAT_GENERAL_MAX_TOKENS": "8000",
    "LLM_CHAT_FALLBACK_MAX_TOKENS": "8000",
    "MIND_LLM_RETURN_LOGPROBS_SEMANTIC": "true",
    "MIND_LLM_LOGPROB_PROBE_MODE": "native_completion",
    "SERVICE_NAME": "lane-requests",
    "NODE_NAME": "test",
}


@dataclass(frozen=True)
class LaneCase:
    name: str
    route: str
    payload: dict[str, Any]
    check: Callable[..., list[str]]
    good: str                      # a made-up reply the caller can use
    good_raw: dict[str, Any] | None = None
    json_reply: bool = True        # the caller needs JSON
    needs_logprobs: bool = False   # check() needs the whole reply, not only its text


# --- one process, many services that all call their package "app" ----------------------------------------------------

_APPS: dict[str, dict[str, ModuleType]] = {}


def _take_app_modules() -> dict[str, ModuleType]:
    return {k: sys.modules.pop(k) for k in list(sys.modules) if k == "app" or k.startswith("app.")}


def _no_network(*_a: Any, **_kw: Any) -> Any:
    raise ConnectionRefusedError("lane_requests.py makes no connection")


@contextlib.contextmanager
def _no_database() -> Iterator[None]:
    """libpq opens its own sockets, below Python's."""
    with contextlib.ExitStack() as stack:
        for driver in ("psycopg2", "psycopg"):
            with contextlib.suppress(ModuleNotFoundError):
                stack.enter_context(patch.object(importlib.import_module(driver), "connect", _no_network))
        yield


@contextlib.contextmanager
def service(name: str) -> Iterator[Callable[[str], ModuleType]]:
    """Inside, "app" is this service's package. Yields its importer. What was there before comes back after."""
    root = str(REPO / "services" / name)
    before, path, cwd = _take_app_modules(), list(sys.path), os.getcwd()
    sys.modules.update(_APPS.get(name, {}))
    sys.path[:0] = [root]
    os.chdir(Path(__file__).resolve().parent)   # settings classes read ".env" from the working directory: there is none here
    try:
        # Some services reach for a store while they build a prompt and carry on without it. Refuse before a packet leaves.
        with patch.dict(os.environ, ENV), _no_database(), patch.object(socket, "getaddrinfo", _no_network), \
                patch.object(socket.socket, "connect", _no_network, create=True):
            yield _importer
    finally:
        os.chdir(cwd)
        _APPS[name] = _take_app_modules()
        sys.modules.update(before)
        sys.path[:] = path


def _importer(module: str) -> ModuleType:
    return importlib.import_module(module)


def _run(coro: Awaitable[Any]) -> Any:
    return asyncio.run(coro)


class LaneBus:
    """A bus that keeps the last request and answers it with one fixed reply."""

    enabled = True

    def __init__(self, text: str = "", raw: Mapping[str, Any] | None = None) -> None:
        self.sent: dict[str, Any] | None = None
        self.env: Any = None                    # the envelope of the last request
        self.waits_sec: float | None = None     # how long its caller waits for the reply
        self._text = text
        self._raw = dict(raw or reply_of(text))
        gateway = {"content": text, "text": text, "raw": self._raw, "model_used": "lane-test", "meta": {}}
        cortex = {"ok": True, "final_text": text, "metadata": {"model": "lane-test"},
                  "steps": [{"result": {"LLMGatewayService": {"content": text, "text": text, "raw": self._raw,
                                                              "model_used": "lane-test"}}}]}
        self._gateway = gateway
        self._cortex = cortex
        self.codec = SimpleNamespace(decode=lambda _d: SimpleNamespace(
            ok=True, error=None, envelope=SimpleNamespace(payload=self._reply, kind="llm.chat.result")))
        self._reply = gateway

    async def connect(self) -> None: ...

    async def close(self) -> None: ...

    async def rpc_request(self, _channel: str, env: Any, **kw: Any) -> dict[str, Any]:
        self.env, self.waits_sec = env, kw.get("timeout_sec")
        self.sent = env.payload if isinstance(env.payload, dict) else env.payload.model_dump(mode="json")
        self._reply = self._cortex if getattr(env, "kind", "") == "cortex.orch.request" else self._gateway
        return {"data": b"reply"}


def reply_of(text: str, *, finish: str = "stop", logprobs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    choice: dict[str, Any] = {"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text}}
    if logprobs is not None:
        choice["logprobs"] = {"content": logprobs}
    return {"choices": [choice], "usage": {}}


def token_scores(pieces: list[tuple[str, str | None]]) -> tuple[str, list[dict[str, Any]]]:
    """(text, OpenAI logprobs content). A pair is (token, the other likely token or None)."""
    rows = []
    for token, other in pieces:
        top = [{"token": token, "logprob": -0.2, "bytes": list(token.encode())}]
        if other is not None:
            top.append({"token": other, "logprob": -1.9, "bytes": list(other.encode())})
        rows.append({**top[0], "top_logprobs": top})
    return "".join(t for t, _ in pieces), rows


# --- the gateway ----------------------------------------------------------------------------------------------------

def gateway_payload(request: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """(route, body): what orion-llm-gateway POSTs for one llm.chat.request when the pool grants a Lapilli lane."""
    with service("orion-llm-gateway") as load:
        backend, models = load("app.llm_backend"), load("app.models")
        options = dict(request.get("options") or {})
        body = models.ChatBody(
            model=request.get("model"), messages=[{"role": m["role"], "content": m["content"]} for m in request["messages"]],
            raw_user_text=request.get("raw_user_text"), options=options, attachments=list(request.get("attachments") or []),
            profile_name=request.get("profile"), route=request.get("route"), trace_id=CORR,
            verb=str(options.get("verb") or "").strip() or None)
        plan = backend.plan_llm_chat(body)
        if plan.error is not None:
            raise AssertionError(f"the gateway refuses this request before any lane: {plan.error}")
        plan = replace(plan, route_target=backend.RouteTarget(url=LANE_URL, backend="lapilli", served_by="lane-test"))
        client = MagicMock()
        client.post.return_value.status_code = 200
        client.post.return_value.json.return_value = reply_of("{}")
        with patch.object(backend, "_common_http_client") as factory, contextlib.redirect_stdout(io.StringIO()):   # it prints a trace line
            factory.return_value.__enter__.return_value = client
            backend.run_llm_chat(plan.body, plan)
        if client.post.call_count != 1:
            raise AssertionError(f"the gateway made {client.post.call_count} calls, not one")
        url = str(client.post.call_args.args[0] if client.post.call_args.args else client.post.call_args.kwargs.get("url"))
        if not url.endswith("/v1/chat/completions"):
            raise AssertionError(f"the gateway called {url}, which Lapilli does not serve this way")
        return plan.route, json.loads(json.dumps(client.post.call_args.kwargs["json"]))


def http_payload(route: str, body: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """The OpenAI HTTP door (passthrough_proxy.proxy_on_pool) forwards the body with the fast and metacog defaults added.
    test_lane_requests.py fails if the line that adds them changes."""
    with service("orion-llm-gateway") as load:
        work_class = load("app.pool_placement").route_spec(route).work_class
        return route, json.loads(json.dumps(load("app.fast_thinking").with_gpu3_route_defaults(dict(body), work_class)))


# --- cortex ---------------------------------------------------------------------------------------------------------

def _first(text: str) -> Callable[..., Awaitable[Any]]:
    async def chat(_self: Any, **kw: Any) -> Any:
        from orion.core.bus.bus_schemas import ChatResponsePayload
        chat.sent = kw["req"].model_dump(mode="json")  # type: ignore[attr-defined]
        return ChatResponsePayload(content=text, raw=reply_of(text))
    chat.sent = None  # type: ignore[attr-defined]
    return chat


def _answering(reply: Any) -> Callable[..., Awaitable[Any]]:
    async def chat(_self: Any, **kw: Any) -> Any:
        chat.call = kw  # type: ignore[attr-defined]
        return reply
    chat.call = None  # type: ignore[attr-defined]
    return chat


def exec_step(plan_request: Any, reply: Any) -> tuple[dict[str, Any], Any, str | None]:
    """cortex-exec's own model step against one gateway reply: (what it passed to LLMGatewayClient.chat,
    the StepExecutionResult it made, the model name its router would report)."""
    from orion.core.bus.bus_schemas import ServiceRef

    with service("orion-cortex-exec") as load:
        executor, exec_ctx, router = load("app.executor"), load("app.exec_ctx"), load("app.router")
        ctx = exec_ctx.build_exec_ctx(payload_context=dict(plan_request.context or {}), req=plan_request, trace_id=CORR,
                                      parent_event_id=None, corr_id=CORR)
        ctx.setdefault("verb", plan_request.plan.verb_name)
        chat = _answering(reply)
        steps = [s for s in plan_request.plan.steps
                 if set(s.services) & {"LLMGatewayService", "MetacogDraftService"}]
        if not steps:
            raise AssertionError(f"{plan_request.plan.verb_name} has no model step")
        with patch.object(executor.LLMGatewayClient, "chat", chat):
            result = _run(executor.call_step_services(bus=MagicMock(), source=ServiceRef(name="lane-test"), step=steps[-1],
                                                      ctx=ctx, correlation_id=CORR))
        if chat.call is None:  # type: ignore[attr-defined]
            raise AssertionError(f"{plan_request.plan.verb_name} made no model call: {result.status} {result.error}")
        return chat.call, result, router._last_model_used([result])  # type: ignore[attr-defined]


def through_exec(plan_request: Any, text: str = "{}") -> dict[str, Any]:
    """The llm.chat.request cortex-exec sends for a plan's model step."""
    from orion.core.bus.bus_schemas import ChatResponsePayload

    call, _result, _model = exec_step(plan_request, ChatResponsePayload(content=text, raw=reply_of(text)))
    return call["req"].model_dump(mode="json")


def through_orch(client_request: Any, text: str = "{}") -> dict[str, Any]:
    """The same, for a caller that asks cortex-orch by verb."""
    from orion.schemas.cortex.contracts import CortexClientRequest

    request = client_request if isinstance(client_request, CortexClientRequest) else CortexClientRequest.model_validate(client_request)
    with service("orion-cortex-orch") as load:
        plan_request = load("app.orchestrator").build_plan_request(request, CORR)
    return through_exec(plan_request, text)


def cortex_round_trip(client_request: Any, reply: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """(exec's call to the gateway client, the CortexClientResult payload the caller gets back).

    The plan, the step result and the reply schema are the real ones, so a caller's reader is held to what
    cortex-exec writes and not to a reply shape a test made up. Only the last assembly in cortex-orch main is by hand."""
    from orion.schemas.cortex.contracts import CortexClientRequest, CortexClientResult

    request = CortexClientRequest.model_validate(client_request)
    with service("orion-cortex-orch") as load:
        plan_request = load("app.orchestrator").build_plan_request(request, CORR)
    call, step, model = exec_step(plan_request, reply)
    ok = step.status == "success"
    block = (step.result or {}).get("LLMGatewayService") or {}
    return call, CortexClientResult(
        ok=ok, mode=request.mode, verb=request.verb, status=step.status, final_text=block.get("content") or None,
        memory_used=False, recall_debug={}, steps=[step.model_dump(mode="json")],
        error=None if ok else {"message": step.error or "verb_failed"},
        correlation_id=CORR, metadata={"model": model} if model else {}).model_dump(mode="json")


# --- checks ---------------------------------------------------------------------------------------------------------

def problems(parse: Callable[[], Any]) -> list[str]:
    """[] when the caller's own code takes the reply. A string it returns, or an exception, is the problem."""
    try:
        got = parse()
    except Exception as exc:  # noqa: BLE001 -- every way the caller refuses a reply is the finding
        return [f"{type(exc).__name__}: {str(exc)[:200]}"]
    return [got] if isinstance(got, str) and got else []


def _cut_off(raw: Mapping[str, Any] | None) -> bool:
    choices = (raw or {}).get("choices") or [{}]
    return choices[0].get("finish_reason") == "length"


def _case(name: str, request: dict[str, Any], parse: Callable[[str, dict[str, Any]], Any], good: str,
          http_route: str | None = None, app: str | None = None, **kw: Any) -> LaneCase:
    """"app" names the service whose code parses the reply, for a parser that imports its own package while it runs."""
    route, payload = http_payload(http_route, request) if http_route else gateway_payload(request)

    def check(text: str | None, raw: Mapping[str, Any] | None = None) -> list[str]:
        whole = dict(raw) if raw else reply_of(text or "")
        with service(app) if app else contextlib.nullcontext():
            return problems(lambda: parse(text or "", whole))
    return LaneCase(name=name, route=route, payload=payload, check=check, good=good, **kw)


def _bus_case(name: str, call: Callable[[LaneBus], Awaitable[Any] | Any], good: str, *, good_raw: dict[str, Any] | None = None,
              **kw: Any) -> LaneCase:
    """A caller that talks to the gateway itself. Its own function sends the request and reads the reply."""
    def go(bus: LaneBus) -> Any:
        got = call(bus)
        return _run(got) if asyncio.iscoroutine(got) else got
    bus = LaneBus(good, good_raw)
    go(bus)
    if bus.sent is None:
        raise AssertionError(f"{name} sent nothing")
    return _case(name, bus.sent, lambda text, raw: go(LaneBus(text, raw)), good, good_raw=good_raw, **kw)


# --- the callers ----------------------------------------------------------------------------------------------------

MESSAGE = "Could you look at the seedling log and tell me what changed this week?"
LONG = ("The seedling log shows steady growth over the first four days, then a pause after the lamp timer was moved. "
        "Growth came back once the timer was reset, and the last two entries agree with each other.")


def _stance(self_prediction: bool) -> LaneCase:
    from orion.schemas.thought import HubAssociationBundleV1, StanceReactRequestV1
    from orion.thought.stance_react import parse_stance_react_payload

    request = StanceReactRequestV1(
        correlation_id=CORR, session_id="lane-test", user_message=MESSAGE,
        association=HubAssociationBundleV1(correlation_id=CORR, broadcast=None, broadcast_stale=True, read_source="felt_state_reader"),
        repair_bundle=None, stance_inputs={"user_message": MESSAGE}, llm_route="agent")
    with service("orion-thought") as load:
        listener = load("app.bus_listener")
        with patch.object(listener.settings, "stance_self_prediction_enabled", self_prediction):
            plan = listener.build_stance_react_plan_request(request)
    reply = {"imperative": "Read the seedling log, then say what changed.", "tone": "steady, curious", "strain_refs": [],
             "evidence_refs": ["hub:turn"], "stance_harness_slice": {
                 "task_mode": "direct_response", "conversation_frame": "mixed", "interaction_regime": "instrumental",
                 "needs_self_model_check": False, "invites_emergence": False, "response_priorities": ["answer_first"],
                 "response_hazards": [], "answer_strategy": "read_then_answer", "companion_closing_move": None}}
    if self_prediction:
        reply["self_prediction"] = {"asks_question_p": 0.2, "fetches_outside_p": 0.1, "more_steps_than_usual_p": 0.4,
                                    "longer_reply_than_usual_p": None}

    def parse(text: str, _raw: dict[str, Any]) -> str:
        thought = parse_stance_react_payload(text, correlation_id=CORR)
        if not thought.imperative.strip():
            return "imperative is blank: the turn would run with no stance"
        return "" if thought.evidence_refs else "evidence_refs is empty: the turn defers"
    return _case("stance_react" + ("_with_self_prediction" if self_prediction else ""), through_exec(plan), parse, json.dumps(reply))


def _held() -> Any:
    from orion.schemas.gpu_pool import GpuLeaseRefV1

    return GpuLeaseRefV1(lease_id="lane-test", generation=1, role="agent-deep", holder="lane-test")


def _finalize(deep: bool) -> LaneCase:
    from orion.harness import finalize
    from orion.harness.tests import fixtures

    # A turn held on agent-deep sends its judge to route "judge", which never lists that card; the deep case is the judge's
    # own switch to deep.thinker.v1, which also thinks. Both bodies are checked, since the placement rule has moved before.
    with patch.object(finalize, "resolve_finalize_judge_placement", return_value=("deep.thinker.v1", "agent", None)) if deep else contextlib.nullcontext():
        plan = finalize.build_finalize_reflect_plan_request(
            correlation_id=CORR, draft_text=LONG, thought=fixtures.make_thought(), substrate_appraisal=fixtures.make_appraisal(),
            repair_overlay=fixtures.make_repair_overlay(), user_message=MESSAGE, gpu_lease=_held())
    plan_example = _from_schema(finalize.finalize_reflect_json_schema(finalize.promise_ledger_enabled()))

    def graded(text: str, _raw: dict[str, Any]) -> str:   # run_finalize_reflect stamps the four identity fields before it validates
        finalize.parse_finalize_reflection_payload({**finalize.parse_json_object(text), "correlation_id": CORR, "thought_event_id": "t",
                                                    "substrate_appraisal_id": "s", "draft_hash": "h"})
        return ""
    return _case("harness_finalize_reflect" + ("_deep_thinking" if deep else ""), through_exec(plan),
                 graded, json.dumps(plan_example))


def _response_repair() -> LaneCase:
    from orion.harness import finalize
    from orion.harness.tests import fixtures

    plan = finalize.build_response_repair_plan_request(correlation_id=CORR, draft_text=LONG, reflection=fixtures.make_reflection(),
                                                       user_message=MESSAGE, gpu_lease=_held())

    def parse(text: str, raw: dict[str, Any]) -> str:
        result = {"ok": True, "status": "success", "final_text": text,
                  "steps": [{"result": {"LLMGatewayService": {"content": text, "raw": raw}}}]}
        finalize.extract_response_repair_text(result)
        return ""
    return _case("orion_response_repair", through_exec(plan), parse, LONG, json_reply=False)


def _repair_probe() -> LaneCase:
    from orion.schemas.pre_turn_appraisal import TurnWindowMessageV1
    from orion.substrate.appraisal.paradigms import repair_pressure_v2 as probe

    prompt = probe.build_repair_probe_prompt([TurnWindowMessageV1(role="user", content=MESSAGE)])
    kinds = list(probe._EVIDENCE_KINDS)
    pieces: list[tuple[str, str | None]] = []
    for kind in kinds:
        pieces += [(f"{kind}:", None), (" NO", " YES"), ("\n", None)]
    good, rows = token_scores(pieces)
    raw = reply_of(good, logprobs=rows)
    with service("orion-cortex-exec") as load:
        module = load("app.pre_turn_appraisal")

        async def ask(bus: LaneBus) -> dict[str, Any]:
            return await module._llm_probe_call(bus, prompt=prompt, route="agent", timeout_sec=5)

        def call(bus: LaneBus) -> str:
            got = _run(ask(bus))
            missing = [k for k in kinds if k not in probe.parse_probe_answers(got["text"])]
            if missing:
                return f"no answer for {missing[:3]}"
            if not probe._normalize_logprob_content(got):
                return "no token scores: the reading falls back to the bare YES/NO words"
            return ""
        return _bus_case("repair_pressure_probe", call, good, good_raw=raw, json_reply=False, needs_logprobs=True)


def _mind_cases() -> Iterator[LaneCase]:
    from orion.mind.synthesis_v1 import MindEvidenceItemV1, MindEvidencePackV1

    pack = MindEvidencePackV1(current_user_text=MESSAGE, items=[
        MindEvidenceItemV1(evidence_ref="current_turn:0", source_kind="current_turn", text=MESSAGE)])
    claims = json.dumps({"schema_version": "mind.semantic_synthesis.v1", "claims": [{
        "claim_id": "c1", "label": "seedling log question", "summary": "The user asks what changed in the seedling log.",
        "claim_kind": "task_claim", "evidence_refs": ["current_turn:0"], "source_kinds": ["current_turn"], "anchor": "current_turn",
        "confidence": 0.9, "salience_hint": 0.8, "recommended_effect": "answer_directly"}]})
    frontier = json.dumps({"schema_version": "mind.active_cognitive_frontier.v1", "selected": [{
        "matter_id": "m1", "source_claim_id": "c1", "label": "seedling log question",
        "summary": "The user asks what changed in the seedling log.", "matter_kind": "turn_anchor", "score": 0.9,
        "features": {"current_turn_relevance": 0.9, "confidence": 0.9}, "evidence_refs": ["current_turn:0"],
        "reason_selected": "it is the question", "recommended_effect": "answer_directly"}],
        "deferred": [], "suppressed": [], "hazards": [], "response_directives": []})
    stance = json.dumps({
        "conversation_frame": "mixed", "task_mode": "direct_response", "identity_salience": "low", "needs_self_model_check": False,
        "invites_emergence": False, "user_intent": "The user wants to know what changed.", "self_relevance": "A log worth reading.",
        "juniper_relevance": "Answer plainly.", "response_priorities": ["read the log"], "response_hazards": ["do not guess"],
        "answer_strategy": "ReadThenAnswer", "stance_summary": "A plain question about a log."})
    with service("orion-mind") as load:
        client_mod, synthesis, appraisal, handoff = (load(f"app.{m}") for m in ("llm_client", "synthesis", "appraisal", "stance_handoff"))

        def phase(run: Callable[[Any], Any]) -> Callable[[LaneBus], str]:
            def call(bus: LaneBus) -> str:
                with patch.object(client_mod, "OrionBusAsync", lambda **_kw: bus), \
                        patch.object(client_mod.MindLLMClient, "_bus_enabled", lambda _self: True):
                    got, error, _telemetry = run(client_mod.MindLLMClient())
                return str(error) if error else ("" if got else "nothing usable in the reply")
            return call

        def semantic(client: Any) -> Any:
            return synthesis.run_semantic_synthesis(pack, client=client, route="agent", model_id="lane-test", max_tokens=2048, timeout_sec=5)

        with patch.object(client_mod, "OrionBusAsync", lambda **_kw: LaneBus(claims)), \
                patch.object(client_mod.MindLLMClient, "_bus_enabled", lambda _self: True):
            made = semantic(client_mod.MindLLMClient())[0]
        with patch.object(client_mod, "OrionBusAsync", lambda **_kw: LaneBus(frontier)), \
                patch.object(client_mod.MindLLMClient, "_bus_enabled", lambda _self: True):
            chosen = appraisal.run_active_frontier_judge(made, pack, client=client_mod.MindLLMClient(), route="agent",
                                                         model_id="lane-test", max_tokens=3072, timeout_sec=5)[0]
        yield _bus_case("mind_semantic_synthesis", phase(semantic), claims, app="orion-mind")
        for thinking in (False, True):   # held turns judge without thinking, the others with
            yield _bus_case("mind_frontier_judge" + ("_thinking" if thinking else ""), phase(
                lambda c, thinking=thinking: appraisal.run_active_frontier_judge(
                    made, pack, client=c, route="agent", model_id="lane-test", max_tokens=3072, thinking=thinking, timeout_sec=5)), frontier, app="orion-mind")
        yield _bus_case("mind_stance_handoff", phase(lambda c: handoff.run_stance_handoff(
            chosen, made, pack, client=c, route="agent", model_id="lane-test", max_tokens=1536, timeout_sec=5)), stance, app="orion-mind")


def _digests() -> Iterator[LaneCase]:
    from orion.cognition.compactor import map_reduce

    for spec in map_reduce.SPECS.values():
        request = map_reduce.build_digest_request_payload(
            spec, {"window_label": "last week", "items": []}, workflow_id="lane-test", correlation_id=CORR, session_id="lane-test")
        yield _case(spec.verb, through_orch(request), lambda text, _raw, spec=spec: spec.parse_json(text) and "",
                    json.dumps(_example(spec.model_cls)))


def _curiosity() -> Iterator[LaneCase]:
    from orion.core.bus.bus_schemas import ServiceRef
    from orion.curiosity import compaction, supervisor
    from orion.curiosity.worldview import HopRecord, Prior

    batch = [{"ref": f"r{i}", "body": f"Recorded note {i}. {LONG}", "sources": [f"r{i}"], "first_at": "2026-01-01T00:00:00+00:00",
              "last_at": "2026-01-01T00:00:00+00:00"} for i in range(3)]
    window = {"status": "pending", "cadence": "weekly", "window_start": "2026-01-01", "window_end": "2026-01-08"}
    topics = {**window, "state": {
        "phase": "topics", "batches": [batch], "partials": [],
        "sources": [{"entry_id": f"r{i}", "run_ref": "run-1", "created_at": "2026-01-01T00:00:00+00:00"} for i in range(3)]}}
    overall = {**window, "state": {"phase": "overall", "batches": [batch], "partials": [], "topics": [
        {"topic": "Seedlings", "body": LONG, "first_at": "2026-01-01", "last_at": "2026-01-02"}]}}
    with service("orion-durable-runs") as load:
        graph, runner, pick = load("app.curiosity_compaction_graph"), load("app.runner"), load("app.exploration_pick")

        def verb(name: str, metadata: dict[str, Any], options: dict[str, Any], route: str) -> dict[str, Any]:
            sent: list[dict[str, Any]] = []

            async def rpc(payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
                sent.append(payload)
                return {"ok": True, "status": "success", "final_text": "x"}
            _run(runner.DurableRunner._verb_answer(SimpleNamespace(_cortex_orch_rpc=rpc), name, metadata, route, timeout_sec=5,
                                                   user_text="Do the task in the prompt.", options=options))
            return sent[0]

        requests = []
        for name, row in (("curiosity_compaction_topics", topics), ("curiosity_compaction_overall", overall)):
            requests.append((name, row, verb(graph.CURIOSITY_COMPACTION_VERB, {"curiosity_compaction_prompt": compaction.next_prompt(row)},
                                             graph.structured_output_options(row), "agent")))
        pick_request = verb(pick.VERB, {"start": {"kind": "page", "label": "seedling log"},
                                        "options": [{"kind": "page", "label": f"note {i}"} for i in range(3)]}, pick.answer_shape(3), pick.ROUTE)
        read_choice = pick.read_choice
        frozen = _frozen_evidence(runner)
    goods = {"curiosity_compaction_topics": {"record_topics": {"s0": 0, "s1": 0, "s2": 0}, "topics": [{"topic": "Seedlings", "body": LONG}]},
             "curiosity_compaction_overall": {"body": LONG}}
    for name, row, request in requests:
        yield _case(name, through_orch(request), lambda text, _raw, row=row: compaction.record_answer(row, text) and "", json.dumps(goods[name]))
    yield _case("explore_pick", through_orch(pick_request), lambda text, _raw: read_choice(text, 3) and "", json.dumps({"choice": 2}))
    yield frozen

    hops = [HopRecord(run_id="run-1", n=1, note="Read the log."), HopRecord(run_id="run-1", n=2, note="Compared two entries.")]
    priors = [Prior(prior_id="p1", claim="Seedlings pause when the timer moves.", confidence=0.6, status="live", times_tested=1)]
    bus = LaneBus('{"readings": []}')
    _run(supervisor.generate_readings_for_run(bus, run_id="run-1", hops=hops, priors=priors, cortex_request_channel="c", cortex_result_prefix="r",
                                              source=ServiceRef(name="lane-test"), llm_route="agent", max_attempts=1, timeout_sec=5))

    def readings(text: str, _raw: dict[str, Any]) -> str:
        got = supervisor.parse_reading_batch(text, run_id="run-1", hop_ns=[1, 2])
        return "" if len(got) == 2 else f"{len(got)} of 2 readings survived"
    yield _case("curiosity_hop_reading", through_orch(bus.sent), readings, json.dumps({"readings": [
        {"hop_run_id": "run-1", "hop_n": n, "about_prior_id": "p1", "kind": "probe", "moved_the_claim": None, "reading_confidence": 0.5,
         "reasoning": "It looked."} for n in (1, 2)]}))


def _frozen_evidence(runner: ModuleType) -> LaneCase:
    """Memory distill, supersede and reading resonance share this one call. Their own class never lists agent-deep; a run
    whose hold sits there carries its calls along, so the shape is checked."""
    from orion.core.bus.bus_schemas import ServiceRef

    brief = SimpleNamespace(timeout_sec=5.0, llm_route="agent", max_tokens=4096)

    async def call(bus: LaneBus) -> str:
        me = SimpleNamespace(_bus=bus, _source=lambda: ServiceRef(name="lane-test"),
                             _settings=SimpleNamespace(cortex_request_channel="c"))
        me._cortex_orch_rpc = runner.DurableRunner._cortex_orch_rpc.__get__(me, runner.DurableRunner)
        got = await runner.DurableRunner._call_frozen_evidence_llm(
            me, "Judge the evidence. Reply with one JSON object.", brief=brief, run_id="r", correlation_id=CORR, gpu_lease=_held(), purpose="lane_test")
        return "" if isinstance(json.loads(got["text"]), dict) else "not an object"
    bus = LaneBus('{"verdict": "keep"}')
    _run(call(bus))
    if bus.sent is None:
        raise AssertionError("frozen_evidence_judge sent nothing")
    return _case("frozen_evidence_judge", through_orch(bus.sent),
                 lambda text, _raw: "" if isinstance(json.loads(text), dict) else "not an object",
                 '{"verdict": "keep"}')


def _reveries() -> Iterator[LaneCase]:
    from orion.schemas.reverie import ReverieSeedV1

    seed = ReverieSeedV1(kind="lost_bet", material="Said the seedling log would be read again.", refs=["promise:p1"], thread_key="promise:p1")
    with service("orion-thought") as load:
        reverie, visual = load("app.reverie"), load("app.visual_chain")
        question = reverie.build_question_plan_request(seed, correlation_id=CORR)
        picture = visual.build_visual_interpretation_plan_request(source_label="note", source_text=LONG, prior_description=None, correlation_id=CORR)

        def asked(text: str, _raw: dict[str, Any]) -> str:
            answer = reverie.parse_model_answer(text)
            return "" if answer and (answer.get("question") or answer.get("none_reason")) else "no question and no reason for none"
    yield _case("reverie_question", through_exec(question), asked,
                json.dumps({"question": "What changed after the timer moved?", "why": "The promise is still open.", "refs": ["promise:p1"], "cites": []}))
    yield _case("visual_context_interpret", through_exec(picture), _needs_text, LONG, json_reply=False)


def _needs_text(text: str, raw: dict[str, Any]) -> str:
    """A caller that takes any prose. A cut reply is a fragment, and this repo counts blank text as a failure."""
    if not text.strip():
        return "empty reply"
    return "cut off at max_tokens" if _cut_off(raw) else ""


def _cortex_verbs() -> Iterator[LaneCase]:
    from orion.journaler import worker as journal
    from orion.memory_graph.dto import SuggestDraftV1
    from orion.memory_graph.suggest_runner import build_memory_graph_suggest_options
    from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective

    entry = json.dumps({"mode": "manual", "title": "Seedling log", "body": LONG})

    def draft(text: str, _raw: dict[str, Any]) -> str:
        got = journal.draft_from_cortex_result({"ok": True, "status": "success", "final_text": text})
        return "" if (got.body or "").strip() else "blank journal body"
    compose = journal.build_compose_request(journal.build_manual_trigger(summary="Seedling log"), session_id="lane-test", trace_id=CORR,
                                            recall_enabled=False, options={"llm_route": "metacog_background"})
    yield _case("journal.compose", through_orch(compose), draft, entry)

    def ask(verb: str, options: dict[str, Any], metadata: dict[str, Any], text: str = MESSAGE) -> dict[str, Any]:
        return through_orch(CortexClientRequest(
            mode="brain", route_intent="none", verb=verb, packs=[], options=options, recall=RecallDirective(enabled=False),
            context=CortexClientContext(messages=[{"role": "user", "content": text}], user_message=text, raw_user_text=text,
                                        session_id="lane-test", metadata=metadata)))
    # cortex-orch workflow_runtime._run_concept_induction_grounded_journal_synthesis writes these options inline.
    yield _case("concept_induction_journal", ask("concept_induction_journal_synthesize", {
        "workflow_execution": True, "structured_output_method": "json_object_only", "chat_template_kwargs": {"enable_thinking": False}},
        {"concept_induction_journal_grounding": {"profiles": []}}), draft, entry)
    suggest = build_memory_graph_suggest_options(llm_route="metacog", transcript=MESSAGE)
    yield _case("memory_graph_suggest", ask("memory_graph_suggest", suggest, {"transcript": MESSAGE}),
                lambda text, _raw: SuggestDraftV1.model_validate(json.loads(text)) and "",
                json.dumps({"ontology_version": "orionmem-2026-05", "utterance_ids": [], "entities": [], "situations": [], "edges": [], "dispositions": []}))
    yield _case("chat_quick", ask("chat_quick", {"llm_route": "quick"}, {}), _needs_text, LONG, json_reply=False)


def _metacog_draft() -> LaneCase:
    from orion.cognition.plan_loader import build_plan_for_verb
    from orion.core.bus.bus_schemas import ServiceRef

    def run(text: str) -> tuple[dict[str, Any], str]:
        with service("orion-cortex-exec") as load:
            executor = load("app.executor")
            plan = build_plan_for_verb("log_orion_metacognition", mode="brain")
            step = next(s for s in plan.steps if "MetacogDraftService" in s.services)
            ctx: dict[str, Any] = {
                "verb": "log_orion_metacognition", "mode": "brain", "trigger_kind": "baseline", "context_summary": "unit test",
                "trigger": {"trigger_kind": "baseline", "reason": "test", "pressure": 0.1, "zen_state": "zen"}, "spark_state_json": "{}",
                "turn_effect_json": "{}", "recent_turn_effect_alerts_json": "[]", "turn_effect_policy_json": "{}",
                "turn_effect_explanations_json": "{}", "biometrics_json": "{}", "metacog_biometrics_cue": '{"status":"fresh","constraint":"NONE"}'}
            chat = _first(text)
            with patch.object(executor.LLMGatewayClient, "chat", chat):
                _run(executor.call_step_services(bus=MagicMock(), source=ServiceRef(name="lane-test"), step=step, ctx=ctx, correlation_id=CORR))
            entry = ctx.get("collapse_entry") or {}
            mode = ((entry.get("state_snapshot") or {}).get("telemetry") or {}).get("metacog_draft_mode")
            return chat.sent, "" if mode == "llm" else f"the entry was written without the model ({mode})"  # type: ignore[attr-defined]
    good = json.dumps({"summary": "A steady hour.", "mantra": "Slow and even."})
    return _case("log_orion_metacognition", run(good)[0], lambda text, _raw: run(text)[1], good)


def _verbatim_verbs() -> Iterator[LaneCase]:
    with service("orion-topic-foundry") as load:
        foundry = load("app.services.llm_client")
        bus = LaneBus("{}")
        with patch.object(foundry, "OrionBusAsync", lambda **_kw: bus), contextlib.suppress(Exception):
            foundry.TopicFoundryLLMClient()._bus_chat_result(system_prompt="Return JSON only.", user_prompt=LONG, temperature=0.2, max_tokens=512)
        read = foundry._extract_json
    yield _case("topic_foundry_extract", through_orch(bus.sent), lambda text, _raw: "" if isinstance(read(text), dict) else "unparseable_reply",
                json.dumps({"title": "Seedlings", "aspects": ["growth"]}))

    pieces: list[tuple[str, str | None]] = [("NOVEL:", None), (" NO", " YES"), ("\n", None), ("SHIFT:", None), (" none", " topic"), ("\n", None),
                                            ("MEMORY:", None), (" NO", " YES"), ("\n", None), ("BOUNDARY:", None), (" NO", " YES")]
    good, rows = token_scores(pieces)
    with service("orion-memory-consolidation") as load:
        classify, boundary = load("app.classify"), load("app.boundary")
        prompt = classify.build_classify_prompt(prompt=MESSAGE, response=LONG, spark_meta={}, baseline_mode="prior_turn", baseline_text="User: hello\n")
        request = classify._classify_cortex_request(prompt=prompt, route="metacog_background", timeout_sec=8.0, trace_id=CORR)
        scores = boundary.scores_from_llm_result

    def scored(text: str, raw: dict[str, Any]) -> str:
        got = scores(text, raw)
        return "" if got.get("novelty_score") is not None else "classify_missing_novelty_score"
    yield _case("memory_turn_classify", through_orch(request), scored, good, good_raw=reply_of(good, logprobs=rows), json_reply=False, needs_logprobs=True)


def _town() -> Iterator[LaneCase]:
    from orion.core.bus.bus_schemas import ServiceRef
    from orion.embodiment import town_sim_bridge as town
    from orion.schemas.cortex.schemas import PlanExecutionRequest

    sent: list[Any] = []
    me = SimpleNamespace(
        bus=LaneBus('{"yes": 0.5, "no": 0.5}'), settings=SimpleNamespace(cortex_result_prefix="r", cortex_request_channel="c"),
        worker=SimpleNamespace(_service_ref=lambda: ServiceRef(name="lane-test")),
        _forecast_state_brief=lambda _request: {"question": "Will the market open?", "options": ["yes", "no"]})

    with patch.object(town.aitown_client, "convex_mutation", lambda *a: sent.append(a)):
        _run(town.TownSimBridge.forecast(me, {"targetId": "t1", "request": {}}))
    plan = PlanExecutionRequest.model_validate(me.bus.sent)

    def odds(text: str, _raw: dict[str, Any]) -> str:   # what forecast() does with the text: json.loads, nothing else
        got = json.loads(text)
        return "" if isinstance(got, dict) and all(isinstance(v, (int, float)) for v in got.values()) else "not a map of numbers"
    yield _case("town_forecast", through_exec(plan), odds, '{"yes": 0.5, "no": 0.5}')

    # Hand-written from TypeScript (HAND_WRITTEN): ai-town conversation.ts as patched here, and overlay sim/scenes.ts callSceneLlm.
    yield _case("aitown_npc_talk", {
        "model": "quick_background", "max_tokens": 120, "stream": False, "stop": ["Ada to Bo:", "ada to bo:"],
        "messages": [{"role": "system", "content": "You are Ada, a baker in a small town."}, {"role": "user", "content": "Bo says good morning."}]},
        _needs_text, "Good morning, Bo.", http_route="quick_background", json_reply=False)
    yield _case("aitown_scene_writer", {
        "model": "quick_background", "temperature": 0.7, "max_tokens": 900, "seed": 7,
        "messages": [{"role": "system", "content": "Write one short scene as JSON."}]},
        lambda text, _raw: "" if isinstance(json.loads(text), dict) else "not an object", '{"lines": [], "results": [], "why": "quiet"}',
        http_route="quick_background")


def _me() -> Any:
    from orion.core.bus.bus_schemas import ServiceRef

    return ServiceRef(name="lane-test")


def _recall() -> LaneCase:
    with service("orion-recall") as load:
        rewrite = load("app.lived_rewrite")

        async def recall(bus: LaneBus) -> str:
            got = await rewrite.BusRewriter(bus, channel="c", route="quick_turn", timeout_sec=5, source=_me())(MESSAGE, [])
            return "" if got else "no query in the reply"
        return _bus_case("recall_query_rewrite", recall, "seedling log this week\nlamp timer moved", json_reply=False)


def _dream() -> LaneCase:
    with service("orion-dream") as load:
        dream = load("app.llm")

        async def complete(bus: LaneBus) -> str:
            return "" if (await dream.complete(bus, "Join these two notes in one line.", route="metacog_background", timeout_sec=5)).strip() else "empty"
        bus = LaneBus(LONG)
        _run(complete(bus))
        if bus.sent is None:
            raise AssertionError("dream_recombine sent nothing")
        return _case("dream_recombine", through_orch(bus.sent),
                     lambda text, _raw: "" if (text or "").strip() else "empty", LONG, json_reply=False)


def _orch_callers() -> Iterator[LaneCase]:
    me = _me()
    with service("orion-cortex-orch") as load:
        extractor, router = load("app.memory_extractor"), load("app.decision_router")
        contracts = importlib.import_module("orion.schemas.cortex.contracts")

        async def annotate(bus: LaneBus) -> str:
            await extractor._rpc_annotation_llm(bus, prompt=extractor._build_annotation_prompt(LONG), turn_text=LONG, correlation_id=CORR, source=me, timeout_sec=5)
            return ""
        yield _bus_case("memory_card_annotation", annotate, json.dumps(_example(extractor.CardAnnotationV1)))

        async def depth(bus: LaneBus) -> str:   # AUTO_ROUTER_LLM_ENABLED ships false: this one is off today
            made = object.__new__(router.DecisionRouter)
            made.bus, made.settings = bus, router_settings
            req = contracts.CortexClientRequest(mode="auto", route_intent="auto", context=contracts.CortexClientContext(
                messages=[{"role": "user", "content": MESSAGE}], user_message=MESSAGE, raw_user_text=MESSAGE, session_id="lane-test"))
            await made.llm_router(req, correlation_id=CORR, source=me, shortlist=[])
            return ""
        router_settings = load("app.settings").get_settings()
        yield _bus_case("auto_depth_router", depth, json.dumps(_example(router.AutoDepthDecisionV1)))


def _hub_callers() -> Iterator[LaneCase]:
    with service("orion-hub"):
        register, planner = _importer("scripts.curiosity_finding_register"), _importer("scripts.retro_planner")

        async def judge(bus: LaneBus) -> str:
            with patch.object(register, "judge_model_passed", lambda _m: True):   # the model gate is a separate finding
                got = await register.judge_finding(bus, intake_channel="c", gateway_service="g", source_ref=_me(), route="agent", question="Why?", answer=LONG)
            return got.error or ""
        bus = LaneBus(json.dumps({"register": "operational", "reason": "It reports a log."}))
        _run(judge(bus))
        if bus.sent is None:
            raise AssertionError("curiosity_register_judge sent nothing")
        good = json.dumps({"register": "operational", "reason": "It reports a log."})
        yield _case("curiosity_register_judge", through_orch(bus.sent),
                    lambda text, _raw: "" if isinstance(json.loads(text), dict) else "unparseable_reply", good)

        async def goal(bus: LaneBus) -> str:
            with patch("orion.core.bus.async_service.OrionBusAsync", lambda *_a, **_kw: bus):
                await planner.choose(SimpleNamespace(ORION_BUS_URL="redis://127.0.0.1:1/0", LLM_GATEWAY_SERVICE_NAME="g", NODE_NAME="test", CHANNEL_LLM_INTAKE="c"),
                                     {"observation": {"status": "unknown"}})
            return ""
        yield _bus_case("retro_goal", goal, json.dumps({"goal": "wait", "rationale": "Nothing was observed."}))


def _concept_relation() -> LaneCase:
    from orion.memory.crystallization import concept_relation

    decision = concept_relation.ConceptRelationDecision   # resolve_concept_relation swallows every fault, so its two halves are used apart
    return _case("memory_concept_relation", through_orch(_concept_relation_request(concept_relation)),
                lambda text, _raw: decision.model_validate(concept_relation.parse_json_object(text)) and "",
                 json.dumps({"relation": "unrelated", "target_crystallization_id": None, "confidence": 0.4}))


def _vision_council() -> LaneCase:
    from orion.core.bus.bus_schemas import ChatRequestPayload, LLMMessage
    from orion.schemas.vision import VisionWindowPayload

    with service("orion-vision-council") as load:
        eyes = load("app.interpretation")
        window = VisionWindowPayload.model_validate(_example(VisionWindowPayload))
        request = ChatRequestPayload(   # app/main.py _call_llm_raw, with the .env_example's model, route and cap
            model="llama-3-8b-instruct-q4_k_m", route="metacog_perception",
            messages=[LLMMessage(role="system", content="You are a visual analysis AI. Output strict JSON."),
                      LLMMessage(role="user", content=eyes.build_interpretation_prompt(window))],
            options=eyes.build_interpretation_llm_options(max_tokens=2048))

        def seen(text: str, _raw: dict[str, Any]) -> str:
            got = eyes.parse_llm_content(text, window)
            return "" if got.interpretation is not None else got.parse_mode
        return _case("vision_council", request.model_dump(mode="json"), seen,
                    json.dumps({"schema_version": "1.0", "window_id": window.window_id, "stream_id": window.stream_id, "camera_id": window.camera_id,
                                "scene_summary": "A shelf with seedlings.", "entities": [], "observations": [], "relations": [],
                                "event_candidates": [], "uncertainties": []}))


def _example(model: Any) -> dict[str, Any]:
    """The smallest made-up object a pydantic model takes, from its own JSON schema."""
    made = _from_schema(model.model_json_schema())
    model.model_validate(made)
    return made


def _from_schema(schema: Mapping[str, Any], root: Mapping[str, Any] | None = None) -> Any:
    root = root or schema
    if "$ref" in schema:
        node: Any = root
        for part in schema["$ref"].lstrip("#/").split("/"):
            node = node[part]
        return _from_schema(node, root)
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            return _from_schema(schema[key][0], root)
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    kind = kind[0] if isinstance(kind, list) else kind
    if kind == "object":
        props = schema.get("properties") or {}
        return {k: _from_schema(props.get(k, {"type": "string"}), root) for k in schema.get("required") or []}
    if kind == "array":
        return [_from_schema(schema.get("items") or {"type": "string"}, root) for _ in range(int(schema.get("minItems") or 0))]
    if kind in ("integer", "number"):
        return max(schema.get("minimum", 0), 0)
    if kind == "boolean":
        return True
    if kind == "null":
        return None
    if schema.get("format") == "date-time":
        return "2026-01-01T00:00:00+00:00"
    text = "Seedlings grew this week. "
    return (text * (int(schema.get("minLength") or 1) // len(text) + 1)).strip()[: schema.get("maxLength")]


def _concept_relation_request(module: ModuleType) -> dict[str, Any]:
    from orion.memory.crystallization.schemas import MemoryCrystallizationV1

    made = MemoryCrystallizationV1.model_validate(_example(MemoryCrystallizationV1))
    bus = LaneBus("{}")
    _run(module.resolve_concept_relation(bus, candidate=made, similar_existing=[made], settings=SimpleNamespace(
        TURN_CHANGE_CLASSIFY_ROUTE="metacog_background", SERVICE_NAME="lane-test", SERVICE_VERSION="0", NODE_NAME="test", CHANNEL_LLM_INTAKE="c")))
    if bus.sent is None:
        raise AssertionError("resolve_concept_relation sent nothing")
    return bus.sent


GROUPS: tuple[Callable[[], Any], ...] = (
    lambda: _stance(False), lambda: _stance(True), lambda: _finalize(False), lambda: _finalize(True), _response_repair, _repair_probe,
    _mind_cases, _digests, _curiosity, _reveries, _cortex_verbs, _metacog_draft, _verbatim_verbs, _town, _recall, _dream, _orch_callers, _hub_callers,
    _concept_relation, _vision_council)


def build_cases(skipped: list[str] | None = None) -> list[LaneCase]:
    """Every case. A caller whose service needs a third-party package this Python lacks goes into "skipped" (without one, it raises)."""
    cases: list[LaneCase] = []
    for group in GROUPS:
        try:
            got = group()
            for case in [got] if isinstance(got, LaneCase) else got:
                cases.append(case)
        except ModuleNotFoundError as exc:
            ours = str(exc.name or "").split(".")[0] in {"app", "orion", "scripts"}   # a moved file is a fault, not a missing package
            if skipped is None or ours:
                raise
            skipped.append(f"{getattr(group, '__name__', 'case').strip('_')}: no {exc.name}")
    names = [c.name for c in cases]
    if len(set(names)) != len(names):
        raise AssertionError("two cases share a name")
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dump", type=Path, help="write each payload as <name>.json into this directory")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    skipped: list[str] = []
    cases = build_cases(skipped)
    for case in cases:
        p = case.payload
        shape = (p.get("response_format") or {}).get("type", "words only" if case.json_reply else "-")
        thinking = (p.get("chat_template_kwargs") or {}).get("enable_thinking", "engine default (on)")
        print(f"{case.name:38} {case.route:20} json={shape:12} thinking={thinking!s:20} max_tokens={p.get('max_tokens')} "
              f"top_logprobs={p.get('top_logprobs')}")
        if args.dump:
            args.dump.mkdir(parents=True, exist_ok=True)
            (args.dump / f"{case.name}.json").write_text(json.dumps(p, indent=1, ensure_ascii=False), encoding="utf-8")
    for line in skipped:
        print(f"SKIPPED {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
