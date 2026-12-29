"""Hub's pursuit routes: who may ask, what goes through cortex, and that an unknown answer is never a stored one."""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.hub import live_turns
from orion.pursuit import verb
from orion.schemas.orion_pursuit import PURSUIT_SKILL
from scripts import pursuit_routes as mod

PID = "pursuit_0123456789ab"
SANDBOX, PAGE = "172.18.0.7", "192.168.1.20"
STORED = {"status": "stored", "pursuit_id": PID, "state": "open", "summary": "Opened."}
OPEN = {"op": "open", "turn_id": "turn-1", "words": "find the leak", "about": "question", "because": "it drips"}
STEP = {"turn_id": "turn-1", "kind": "note", "words": "a step", "because": "x"}
EMPTY = {"live": [], "resting": [], "ended": [], "turns_start_by_themselves": False}


class Cortex:
    """Runs the real verb over the request Hub built, with a stand-in for orion-durable-runs."""

    def __init__(self):
        self.runs_says, self.error, self.sent, self.raw = STORED, None, [], None

    async def chat(self, request, correlation_id=None, *, rpc_timeout_sec=None):
        self.sent.append(request)
        if self.error:
            raise self.error
        opts, md = request.options or {}, request.metadata
        origin = {"utterance_origin": md.get("utterance_origin"), "policy_dispatch_only": bool(opts.get("policy_dispatch_only")),
                  "options_source": opts.get("source"), "capability_bridge": False, "workflow_subverb": False, "trigger_source": "cortex-orch"}

        def post(url, body, timeout):
            if isinstance(self.runs_says, BaseException):
                raise self.runs_says
            return self.runs_says

        said = self.raw or verb.forward(args=md["skill_args"], origin=origin, runs_url="http://runs", timeout_sec=1, post=post)
        step = SimpleNamespace(order=0, result={PURSUIT_SKILL: {"metadata": {"skill_result": said}}})
        return SimpleNamespace(cortex_result=SimpleNamespace(steps=[step]))


@pytest.fixture
def hub(monkeypatch):
    live_turns._reset_for_tests()
    cortex, runs = Cortex(), SimpleNamespace(sent=[], answer=httpx.Response(200, json=STORED))

    async def to_runs(method, path, *, body=None, params=None):
        runs.sent.append((method, path, body, params))
        if isinstance(runs.answer, BaseException):
            raise runs.answer
        return runs.answer

    monkeypatch.setattr(mod, "_cortex_client", lambda: cortex)
    monkeypatch.setattr(mod, "_runs", to_runs)
    app = FastAPI()
    app.include_router(mod.router)

    def caller(host):
        async def asgi(scope, receive, send):
            await app({**scope, "client": (host, 5000)} if scope["type"] == "http" else scope, receive, send)
        return TestClient(asgi)

    yield SimpleNamespace(orion=caller(SANDBOX), her=caller(PAGE), cortex=cortex, runs=runs)
    live_turns._reset_for_tests()


def turn(origin="orion", chat=False, **kw):
    return live_turns.opened("turn-1", browser_turn_outside_docker=chat, origin=origin, **kw)


@pytest.mark.parametrize("origin,chat,mark", [("orion", False, "orion"), ("juniper", True, "juniper")])
def test_a_running_turn_opens_one_through_cortex(hub, origin, chat, mark):
    with turn(origin, chat):
        got = hub.orion.post("/api/orion/pursuits/acts", json=OPEN)
    assert got.status_code == 200 and got.json()["status"] == "stored" and got.json()["pursuit_id"] == PID
    (sent,) = hub.cortex.sent
    assert sent.verb == PURSUIT_SKILL and sent.metadata["utterance_origin"] == mark and sent.options == {"skip_brain_reply_context": True}
    assert "leak" not in sent.prompt and not hub.runs.sent


def test_the_deeper_turn_behind_a_short_reply_has_the_pursuit_rights_of_her_chat(hub):
    with turn("juniper", False, deeper_turn=True):
        assert hub.orion.post("/api/orion/pursuits/acts", json=OPEN).json()["status"] == "stored"
        assert hub.orion.post("/api/orion/pursuits/steps", json=STEP).json()["status"] == "stored"
        hub.runs.answer = httpx.Response(200, json=EMPTY)
        assert hub.orion.get("/api/orion/pursuits?turn_id=turn-1").status_code == 200
    assert hub.cortex.sent[0].metadata["utterance_origin"] == "juniper"


def test_a_40_minute_old_turn_of_orions_may_still_say_what_is_next(hub, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(live_turns.lookup, "__kwdefaults__", {**live_turns.lookup.__kwdefaults__, "mono": lambda: clock[0]})
    with turn(mono=lambda: clock[0]):
        clock[0] += 40 * 60
        assert live_turns.lookup("turn-1") is None       # a chat turn's limit, which would have refused it
        body = {"op": "next", "turn_id": "turn-1", "next": "now", "because": "go on"}
        assert hub.orion.post("/api/orion/pursuits/acts", json=body).json()["status"] == "stored"
        assert hub.orion.post("/api/orion/pursuits/steps", json=STEP).json()["status"] == "stored"
        clock[0] += live_turns.LONGEST_TURN_S
        assert hub.orion.post("/api/orion/pursuits/acts", json=body).json()["status"] == "refused"


def test_a_turn_that_is_not_running_or_was_stopped_or_is_not_orions_is_refused(hub):
    def ask():
        got = [hub.orion.post("/api/orion/pursuits/acts", json=OPEN).json(), hub.orion.post("/api/orion/pursuits/steps", json=STEP).json()]
        assert all(g["status"] == "refused" for g in got)
        assert hub.orion.get("/api/orion/pursuits?turn_id=turn-1").status_code == 403
        assert hub.orion.post(f"/api/orion/pursuits/{PID}/read", json={"turn_id": "turn-1"}).status_code == 403
        return got[0]["reason"]

    assert "not running" in ask()
    with turn():
        live_turns.stop("turn-1")
        assert "stopped" in ask()
    with turn("", False):
        assert "API or game turn" in ask()
    with turn("juniper", False, at_the_car=True):
        assert "came from the car" in ask(), "the true reason: it is her turn, and no game or API one"
    assert not hub.cortex.sent and not hub.runs.sent


def test_each_side_answers_only_its_own_callers(hub):
    with turn():
        assert hub.her.post("/api/orion/pursuits/acts", json=OPEN).json()["status"] == "refused"
        for got in (hub.orion.get("/api/pursuits"), hub.orion.get(f"/api/pursuits/{PID}"), hub.orion.post(f"/api/pursuits/{PID}/stop", json={"because": "x"})):
            assert got.status_code == 403
    assert not hub.cortex.sent and not hub.runs.sent


def test_a_turn_cannot_send_a_stop(hub):
    with turn("juniper", True):
        got = hub.orion.post("/api/orion/pursuits/acts", json={"op": "stop", "pursuit_id": PID, "because": "x", "stopped_by": "juniper"}).json()
    assert got["status"] == "refused" and not hub.cortex.sent


def test_junipers_stop_goes_through_cortex_and_needs_no_turn(hub):
    hub.cortex.runs_says = {**STORED, "state": "stopped"}
    got = hub.her.post(f"/api/pursuits/{PID}/stop", json={"because": "enough"})
    assert got.json()["state"] == "stopped"
    act = hub.cortex.sent[0].metadata["skill_args"]["act"]
    assert (act["op"], act["stopped_by"], act["because"]) == ("stop", "juniper", "enough") and "turn_id" not in act
    assert hub.her.post(f"/api/pursuits/{PID}/stop", json={"because": "  "}).json()["status"] == "refused"
    assert hub.her.post("/api/pursuits/nope/stop", json={"because": "x"}).status_code == 422 and len(hub.cortex.sent) == 1


@pytest.mark.parametrize("break_it", [
    lambda c: setattr(c, "error", TimeoutError()), lambda c: setattr(c, "error", RuntimeError("bus")), lambda c: setattr(c, "runs_says", TimeoutError()),
    lambda c: setattr(c, "raw", {"status": "stored"}), lambda c: setattr(c, "raw", {"status": "stored", "answer": {"status": "refused", "reason": "r", "summary": "s"}}),
    lambda c: setattr(c, "raw", {"status": "success"})])
def test_an_act_nobody_can_vouch_for_is_503_unknown(hub, break_it):
    break_it(hub.cortex)
    with turn():
        got = hub.orion.post("/api/orion/pursuits/acts", json=OPEN)
    assert got.status_code == 503 and "unknown" in got.json()["detail"]
    assert hub.her.post(f"/api/pursuits/{PID}/stop", json={"because": "x"}).status_code == 503
    assert len(hub.cortex.sent) == 2     # one each: nothing was sent again


def test_a_refusal_keeps_its_reason_and_no_cortex_client_sent_nothing(hub, monkeypatch):
    hub.cortex.runs_says = {"status": "refused", "reason": "5 are open", "summary": "Refused"}
    with turn():
        assert hub.orion.post("/api/orion/pursuits/acts", json=OPEN).json()["reason"] == "5 are open"
        monkeypatch.setattr(mod, "_cortex_client", lambda: None)
        assert "nothing was sent" in hub.orion.post("/api/orion/pursuits/acts", json=OPEN).json()["reason"]


def test_steps_and_reads_go_to_durable_runs(hub):
    with turn():
        assert hub.orion.post("/api/orion/pursuits/steps", json=STEP).json()["status"] == "stored"
        hub.runs.answer = httpx.Response(503, json={"detail": "x"})
        assert hub.orion.post("/api/orion/pursuits/steps", json=STEP).status_code == 503
        hub.runs.answer = httpx.ConnectError("no")
        assert hub.orion.post("/api/orion/pursuits/steps", json=STEP).status_code == 503
        hub.runs.answer = httpx.Response(422, json={})
        assert hub.orion.post("/api/orion/pursuits/steps", json=STEP).json()["status"] == "refused"
        hub.runs.answer = httpx.Response(200, json=EMPTY)
        assert hub.orion.get("/api/orion/pursuits?turn_id=turn-1").json()["live"] == []
    assert hub.her.get("/api/pursuits?ended=3").status_code == 200 and hub.runs.sent[-1] == ("GET", "/pursuits", None, {"ended": 3})
    assert not hub.cortex.sent


def test_a_read_that_fails_is_not_an_empty_one(hub):
    hub.runs.answer = httpx.Response(404, json={"detail": "x"})
    assert hub.her.get(f"/api/pursuits/{PID}").status_code == 404
    assert hub.her.get("/api/pursuits").status_code == 503       # an older orion-durable-runs has no such route
    hub.runs.answer = httpx.ConnectError("no")
    assert hub.her.get("/api/pursuits").status_code == 503 and hub.her.get(f"/api/pursuits/{PID}").status_code == 503
    with turn():
        hub.orion.post(f"/api/orion/pursuits/{PID}/read?whole=true", json={"turn_id": "turn-1"})
    assert hub.runs.sent[-1] == ("POST", f"/pursuits/{PID}/read", {"turn_id": "turn-1"}, {"whole": True})


def test_hub_serves_the_routes():
    from pathlib import Path

    source = (Path(mod.__file__).parent / "main.py").read_text(encoding="utf-8")
    assert "app.include_router(pursuit_router)" in source
