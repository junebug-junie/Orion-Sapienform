"""Intent starts from what Orion already holds (Understanding Step 2, INTENT_HEAD_START_ENABLED). Ships OFF."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from jinja2 import Environment

import app.bus_listener as listener
import app.intent_head_start as hs
from app.bus_listener import build_stance_react_context, run_stance_react
from app.settings import ThoughtSettings, settings
from orion.cognition.prompt_render import prompt_environment
from orion.prime.block import PrimeBlockV1
from orion.schemas.thought import HubAssociationBundleV1, StanceReactRequestV1

REPO = Path(__file__).resolve().parents[3]
PROMPT = REPO / "orion/cognition/prompts/stance_react.j2"
PICTURE = "Your picture as of 2026-12-24 14:20 UTC, 3 h ago (not checked yet).\n- The fan still rattles. (1 event from 3 h ago)"
COLORING = {"attention_frontier": ["x"], "reflective_themes": ["continuity"]}


def picture(**kw):
    return {"schema_version": "understanding.picture.v1", "usable": True, "reason": None, "text": PICTURE, "version_id": "uv_1",
            "age_sec": 10800.0, **kw}


def none(reason):
    return picture(usable=False, reason=reason, text=None, version_id=None, age_sec=None)


class Turn:
    """run_stance_react with every other part faked; what Mind and the stance were given, and every request made."""

    def __init__(self, monkeypatch, *, on, answer=None, prime="ok", mind_on=True, mark=200):
        self.mind, self.stance, self.http, self.redis_reads, self.marks = 0, [], [], 0, []
        monkeypatch.setattr(settings, "intent_head_start_enabled", on)
        monkeypatch.setattr(settings, "mind_enrichment_enabled", mind_on)

        def handle(req):
            self.http.append(req)
            if req.url.path == hs.RECORD_ROUTE:
                return httpx.Response(200, json={"stored": True})
            if req.url.path == hs.LIVE_TURN_ROUTE:
                self.marks.append((req.url.host, json.loads(req.content)))
                if isinstance(mark, BaseException):
                    raise mark
                return httpx.Response(mark, json={"live": True})
            if isinstance(answer, BaseException):
                raise answer
            return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)

        monkeypatch.setattr(hs, "_transport", lambda: httpx.MockTransport(handle))

        async def block(redis, **kw):
            self.redis_reads += 1
            return PrimeBlockV1(text="PRIME: I hold two concerns.", status=prime)

        async def mind(req, *, bus):
            self.mind += 1
            return COLORING

        async def cue(*a, **k):
            return SimpleNamespace(text="")

        async def text(*a, **k):
            return ""

        async def stance(req, *, client, **kw):
            await asyncio.sleep(0)  # a real one waits for a model
            self.stance.append(kw)
            return {}, {}

        thought = SimpleNamespace(day_citations=None, stance_harness_slice=SimpleNamespace(
            invites_emergence=False, invites_emergence_supplied=False, needs_self_model_check=False))
        thought.model_copy = lambda update: SimpleNamespace(**{**vars(thought), **update})
        for name, fake in {"_start_stance_prepare": lambda *a: None, "build_stance_cue": cue, "build_self_readings_block": cue,
                           "build_personality_cue": cue, "build_self_track_record_cue": cue, "build_open_promises_cue": text,
                           "_maybe_build_mind_coloring": mind, "execute_stance_react": stance,
                           "parse_stance_react_payload": lambda *a, **k: None, "apply_stance_react_pipeline": lambda *a, **k: thought,
                           "schedule_arc_use": lambda *a, **k: None, "work_shape_from_coloring": lambda c: c}.items():
            monkeypatch.setattr(listener, name, fake)
        monkeypatch.setattr(hs, "fetch_prime_block", block)

    async def run(self, origin="juniper"):
        req = SimpleNamespace(correlation_id="corr-1", session_id="s", turn_workflow="chat", llm_route=None, listener=None,
                              stance_inputs={"user_message": "hi", "utterance_origin": origin})
        out = await run_stance_react(req, bus=SimpleNamespace(redis=object()), cortex_client=object())
        await asyncio.gather(*hs._RECORD_TASKS)
        return out

    @property
    def record(self):
        [rec] = [json.loads(r.content) for r in self.http if r.url.path == hs.RECORD_ROUTE]
        return rec


def test_it_ships_off():
    assert ThoughtSettings.model_fields["intent_head_start_enabled"].default is False
    assert "INTENT_HEAD_START_ENABLED=false" in (REPO / "services/orion-thought/.env_example").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("on, origin, mind_on", [(False, "juniper", True), (True, "orion", True), (True, None, True), (True, "juniper", False)])
async def test_off_or_not_her_turn_or_no_mind_nothing_is_read_and_nothing_stored(monkeypatch, on, origin, mind_on):
    turn = Turn(monkeypatch, on=on, answer=RuntimeError("never asked"), mind_on=mind_on)
    out = await turn.run(origin)
    assert turn.mind == 1 and turn.http == [] and turn.redis_reads == 0
    [given] = turn.stance
    assert given["mind_coloring"] == COLORING and given["head_start"] is None and out.mind_work_shape == COLORING


@pytest.mark.asyncio
async def test_a_fresh_picture_takes_the_place_of_the_mind_run(monkeypatch):
    turn = Turn(monkeypatch, on=True, answer=picture())
    await turn.run()
    [given] = turn.stance
    assert turn.mind == 0 and given["mind_coloring"] is None
    assert given["head_start"] == f"{PICTURE}\n\nPRIME: I hold two concerns."
    rec = turn.record
    assert (rec["outcome"], rec["reason"], rec["version_id"], rec["picture_age_sec"], rec["mind_ms"]) == ("used", None, "uv_1", 10800.0, None)
    assert rec["gather_ms"] >= 0
    # Prime learns of her turn from its Mind run, and there was none.
    host = httpx.URL(settings.mind_base_url).host
    marked = (host, {"correlation_id": "corr-1", "seconds": pytest.approx(hs.LIVE_TURN_MARK_SEC)})
    assert turn.marks == [marked, marked, (host, {"correlation_id": "corr-1", "seconds": 0})]  # before it is used, then while the stance runs


@pytest.mark.asyncio
@pytest.mark.parametrize("mark", [503, 404, httpx.ConnectError("refused"), httpx.ReadTimeout("slow")])
async def test_a_turn_that_orion_mind_did_not_mark_runs_mind(monkeypatch, caplog, mark):
    """Else Prime could think in the middle of Juniper's turn (Orion's second review, question 3)."""
    turn = Turn(monkeypatch, on=True, answer=picture(), mark=mark)
    await turn.run()
    [given] = turn.stance
    assert turn.mind == 1 and given["mind_coloring"] == COLORING and given["head_start"] is None
    assert [m["seconds"] for _, m in turn.marks] == [hs.LIVE_TURN_MARK_SEC, 0]  # a mark that was taken after all does not hold Prime back
    assert (turn.record["outcome"], turn.record["reason"], turn.record["version_id"]) == ("fallback", "turn_not_marked", "uv_1")
    assert "intent_head_start_turn_not_marked" in caplog.text


@pytest.mark.asyncio
async def test_a_long_stance_stays_marked_for_as_long_as_it_runs_and_a_lost_mark_is_sent_again(monkeypatch, caplog):
    """The marks are heard by orion-mind's own JuniperTurns, on one clock. orion-mind takes the first, misses the second, and restarts
    in the middle of the stance: what it holds is gone."""
    from orion.mindloop.turns import JuniperTurns

    turn = Turn(monkeypatch, on=True, answer=picture())
    monkeypatch.setattr(settings, "stance_react_timeout_sec", 900.0)
    monkeypatch.setattr(hs, "LIVE_TURN_MARK_SEC", 0.4)
    monkeypatch.setattr(hs, "LIVE_TURN_RENEW_SEC", 0.1)
    mind, told, heard = {"turns": JuniperTurns()}, [], []

    async def tell(correlation_id, seconds, timeout_sec=None):
        told.append(seconds)
        if len(told) == 2:
            return "err=ConnectError"
        mind["turns"].mark(correlation_id, seconds)
        return ""

    async def stance(req, *, client, **kw):
        for i in range(12):
            await asyncio.sleep(0.2)
            if i == 5:
                mind["turns"] = JuniperTurns()
                await asyncio.sleep(0.2)
            heard.append(mind["turns"].active())
        return {}, {}

    monkeypatch.setattr(hs, "_tell_mind", tell)
    monkeypatch.setattr(listener, "execute_stance_react", stance)
    await turn.run()
    assert all(heard) and len(heard) == 12, "longer than five marks, and through the restart"
    assert told[-1] == 0 and told.count(0) == 1 and not mind["turns"].active()
    assert caplog.text.count("intent_head_start_turn_mark_lost") == 1


@pytest.mark.asyncio
async def test_a_mark_never_outlives_the_stance_timeout_and_orion_mind_takes_it(monkeypatch):
    told = []

    async def tell(correlation_id, seconds):
        told.append(seconds)
        return ""

    monkeypatch.setattr(hs, "_tell_mind", tell)
    hs.hold_live_turn("c", 0.05)  # nobody says it is over
    await asyncio.wait_for(asyncio.gather(*hs._RECORD_TASKS), 2)
    assert 0 < told[0] <= 0.05 and told[-1] == 0
    limit = re.search(r"seconds: float = Field\(ge=0, le=(\d+)\)", (REPO / "services/orion-mind/app/main.py").read_text())
    assert float(limit.group(1)) >= hs.LIVE_TURN_MARK_SEC > 2 * hs.LIVE_TURN_RENEW_SEC


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, prime, reason", [
    (none("attention_test_open"), "ok", "attention_test_open"),
    (none("no_version"), "ok", "no_version"),
    (none("refused_share_high"), "ok", "refused_share_high"),
    (picture(age_sec=86401.0), "ok", "picture_too_old"),
    (picture(), "stale", "prime_stale"),
    (picture(), "absent", "prime_absent"),
    (httpx.Response(503), "ok", "picture_http_503"),
    (httpx.Response(200, text="<html>"), "ok", "picture_unreadable"),
    (picture(schema_version="understanding.picture.v9"), "ok", "picture_unreadable"),
    (httpx.ConnectError("refused"), "ok", "picture_unreachable"),
    (httpx.ReadTimeout("slow"), "ok", "picture_timeout"),
])
async def test_anything_else_runs_mind_as_before_and_names_why(monkeypatch, answer, prime, reason):
    turn = Turn(monkeypatch, on=True, answer=answer, prime=prime)
    out = await turn.run()
    [given] = turn.stance
    assert turn.mind == 1 and given["mind_coloring"] == COLORING and given["head_start"] is None and out.mind_work_shape == COLORING
    assert (turn.record["outcome"], turn.record["reason"]) == ("fallback", reason) and turn.record["mind_ms"] >= 0 and turn.marks == []


@pytest.mark.asyncio
async def test_a_slow_read_is_cut_off(monkeypatch):
    turn = Turn(monkeypatch, on=True, answer=picture())
    monkeypatch.setattr(settings, "intent_head_start_timeout_sec", 0.05)

    async def slow(req):
        await asyncio.sleep(5)

    monkeypatch.setattr(hs, "_transport", lambda: httpx.MockTransport(slow))
    start = await asyncio.wait_for(hs.build_head_start(object(), "c"), 2)
    assert start.reason == "picture_timeout" and turn.mind == 0


@pytest.mark.asyncio
async def test_a_row_that_cannot_be_stored_does_not_fail_the_turn(monkeypatch, caplog):
    turn = Turn(monkeypatch, on=True, answer=picture())
    monkeypatch.setattr(hs, "RECORD_ROUTE", "/gone")
    monkeypatch.setattr(hs, "_client", lambda t, base=None: (_ for _ in ()).throw(RuntimeError("no client")) if t == hs.RECORD_TIMEOUT_SEC else
                        httpx.AsyncClient(base_url="http://x", transport=hs._transport()))
    await turn.run()
    assert turn.stance and "intent_head_start_unrecorded" in caplog.text


# ------------------------------------------------------------------------------------------------ the prompt

BASE = {"user_message": "hi", "stance_inputs": {"user_message": "hi"}, "association": {}, "repair_bundle": None,
        "coalition_projection": None}
BLOCK = re.compile(r"{% if intent_head_start is defined.*?{{ intent_head_start }}\n{% endif %}", re.S)


@pytest.mark.parametrize("more", [{}, {"mind_coloring": COLORING}, {"temporal_self_cue": "On now: talking."},
                                  {"mind_coloring": COLORING, "temporal_self_cue": "x", "open_promises": "p", "personality_cue": "y"}])
def test_without_a_head_start_the_prompt_is_the_same_byte_for_byte(more):
    text = PROMPT.read_text()
    without, n = BLOCK.subn("", text)
    assert n == 1
    render = lambda t: Environment().from_string(t).render(**BASE, **more)  # noqa: E731
    assert render(text) == render(without)


def test_the_head_start_is_in_the_prompt_with_its_age_and_what_wins():
    out = Environment().from_string(PROMPT.read_text()).render(**BASE, intent_head_start=PICTURE)
    assert "WHAT YOU ALREADY HOLD" in out and PICTURE in out and "those WIN" in out


def test_the_context_has_the_key_only_with_a_head_start():
    req = StanceReactRequestV1(
        correlation_id="c-1", session_id="s-1", user_message="hi", repair_bundle=None, stance_inputs={"user_message": "hi"},
        association=HubAssociationBundleV1(correlation_id="c-1", broadcast=None, broadcast_stale=True, read_source="hub_sql_fallback"))
    off, on = build_stance_react_context(req), build_stance_react_context(req, head_start=PICTURE)
    assert "intent_head_start" not in off and on == {**off, "intent_head_start": PICTURE}


@pytest.mark.asyncio
async def test_the_head_start_reaches_the_request_that_cortex_exec_gets(monkeypatch):
    """The plan builder took the head start and dropped it: Mind was skipped and the stance got neither. Only the client is fake here."""
    sent = []
    monkeypatch.setattr(listener, "extract_stance_react_payload", lambda result: result)

    class Client:
        async def execute_plan(self, *, source, req, correlation_id, timeout_sec):
            sent.append(req)
            return {}

    req = StanceReactRequestV1(
        correlation_id="c-1", session_id="s-1", user_message="hi", repair_bundle=None, stance_inputs={"user_message": "hi"},
        association=HubAssociationBundleV1(correlation_id="c-1", broadcast=None, broadcast_stale=True, read_source="hub_sql_fallback"))
    await listener.execute_stance_react(req, client=Client(), head_start=PICTURE)
    await listener.execute_stance_react(req, client=Client())
    assert sent[0].context["intent_head_start"] == PICTURE
    assert "intent_head_start" not in sent[1].context
    # cortex-exec renders the template that travels in the request, not a copy of its own.
    render = lambda r: prompt_environment().from_string(r.plan.steps[0].prompt_template).render(**{**BASE, **r.context})  # noqa: E731
    assert PICTURE in render(sent[0]) and PICTURE not in render(sent[1])
