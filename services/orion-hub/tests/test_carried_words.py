"""Other people's words in a chat message: from the page, through the real websocket and the real turn, to what is stored.

Acceptance check 4 of docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md. The model is a stand-in; every word is invented."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from orion.hub import turn_orchestrator
from orion.schemas.carried import carried_of

from test_durable_chat_delivery import _SCRIPTS, _one_set_of_modules  # noqa: F401 -- a fixture for every test here
from test_quick_ack_socket import motor, small  # noqa: F401 -- fixtures
from test_turn_lanes import _msg, _quiet, _until, hub, wh  # noqa: F401 -- hub is the fixture

ASK = "What do you make of this?"
PEAR, FIG = "Pears rot from the inside.", "Figs are better anyway."
PAGE = {"parts": [{"platform": "reddit", "handle": "u/pear_fan", "words": "own", "text": PEAR},
                  {"platform": "reddit", "handle": "", "words": "not_said", "text": FIG}]}
STORED = {"carrier": "juniper", "parts": [
    {"n": 1, "speaker": "reddit:pear_fan", "speaker_basis": "carrier_said", "words": "own", "text": PEAR},
    {"n": 2, "speaker": "unknown", "speaker_basis": "none", "words": "not_said", "text": FIG}]}


def test_a_thread_is_one_message_with_a_part_per_speaker_and_the_next_turn_still_sees_it(hub):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg(ASK, carried=PAGE))
        await _until(lambda: model.started == [ASK])       # her words alone are her message
        assert page.frames[0]["carried_words"] is True
        assert model.asked[ASK]["client_meta"]["carried"] == STORED
        assert PEAR not in str(model.saw[ASK]), "this turn reads them once, from client_meta"
        model.finish(ASK, "I like pears.")
        await _until(lambda: page.closed() == [ASK])
        page.send(_msg("and now?"))
        await _until(lambda: model.started == [ASK, "and now?"])
        saw = model.saw["and now?"]
        at = next(i for i, m in enumerate(saw) if m["content"] == ASK)
        assert saw[at]["role"] == "user" and set(saw[at]) == {"role", "content", "ts"}
        assert saw[at + 1]["role"] == "brought" and f"> {PEAR}" in saw[at + 1]["content"] and "not hers" in saw[at + 1]["content"]
        assert saw[at + 2] == {**saw[at + 2], "role": "assistant", "content": "I like pears."}
        assert "carried" not in model.asked["and now?"]["client_meta"]
        model.finish("and now?", "ok")
    hub(scenario)


@pytest.fixture(autouse=True)
def _switched_on(monkeypatch):
    """It ships off."""
    assert type(wh.settings).model_fields["HUB_CARRIED_WORDS_ENABLED"].default is False
    monkeypatch.setattr(wh.settings, "HUB_CARRIED_WORDS_ENABLED", True, raising=False)


@pytest.fixture(autouse=True)
def _governor(monkeypatch):
    """What the running governor's /health says. No test asks the real one."""
    health = {"carried_words": True}

    class _Client:
        def __init__(self, **_kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *_exc): return None
        async def get(self, url):
            assert url.endswith(":7156/health")
            if health.get("down"):
                raise OSError("connection refused")
            return SimpleNamespace(status_code=health.get("status", 200), json=lambda: health)

    monkeypatch.setattr(wh.carried_words, "httpx", SimpleNamespace(AsyncClient=_Client))
    return health


@pytest.mark.parametrize("says", [{"carried_words": None}, {"carried_words": "yes"}, {"down": True}, {"status": 503}])
def test_no_button_and_no_message_while_the_governor_cannot_tell_her_line_apart(hub, _governor, says):  # noqa: F811
    _governor.update(says)

    async def scenario(page, model):
        page.send(_msg(ASK, carried=PAGE))
        await _until(lambda: page.closed() == [ASK])
        assert page.frames[0]["carried_words"] is False
        assert model.started == [] and [f for f in page.frames if "older than Hub" in str(f.get("error"))]
        page.send(_msg("plain"))                           # an ordinary message does not wait for that
        await _until(lambda: model.started == ["plain"])
        model.finish("plain", "ok")
    hub(scenario)


def test_with_the_switch_off_the_governor_is_not_asked(_governor, monkeypatch):
    monkeypatch.setattr(wh.carried_words, "governor_reads_them", AsyncMock(side_effect=AssertionError("asked")))
    off = SimpleNamespace(HUB_CARRIED_WORDS_ENABLED=False)
    assert asyncio.run(wh.carried_words.can_bring(off)) is False
    assert asyncio.run(wh.carried_words.bring({}, ASK, settings=off, to_orion=True)) == {}


@pytest.mark.parametrize("change, says", [
    (dict(mode="brain"), "Only a message to Orion"),
    (dict(surface_context={"surface": "retro"}), "Only a message to Orion"),
    (dict(carried={"parts": []}), "did not arrive whole"),
    (dict(off=True), "switched off"),
])
def test_what_cannot_be_kept_is_refused_whole_and_said(hub, monkeypatch, change, says):  # noqa: F811
    monkeypatch.setattr(wh.settings, "HUB_CARRIED_WORDS_ENABLED", not change.pop("off", False), raising=False)

    async def scenario(page, model):
        page.send(_msg(ASK, **{"carried": PAGE, **change}))
        await _until(lambda: page.closed() == [ASK])
        assert model.started == [] and [f["error"] for f in page.frames if says in str(f.get("error"))]
        page.send(_msg("plain"))                           # the refused words are in nobody's conversation
        await _until(lambda: model.started == ["plain"])
        assert ASK not in str(model.saw["plain"])
        model.finish("plain", "ok")
    hub(scenario)


def test_it_never_joins_a_running_turn_which_would_lose_the_words(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("one"))
        await _until(lambda: model.started == ["one"])
        page.send(_msg("plain"))
        await _until(lambda: motor.asked)                  # an ordinary one is offered to the running turn
        page.send(_msg(ASK, carried=PAGE))
        await _quiet()
        assert {r.message.text for r in motor.asked} == {"plain"}
        model.finish("one", "ok")
        await _until(lambda: "plain" in model.started)
        model.finish("plain", "ok")
        await _until(lambda: ASK in model.started)
    hub(scenario)


class _Stop(Exception):
    pass


def _turn(**kw):
    return turn_orchestrator.execute_unified_turn(
        bus=SimpleNamespace(redis=None), correlation_id="t-1", session_id="s-1", payload={"mode": "orion"},
        utterance_origin="juniper", **kw)


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [False, True])
async def test_only_her_own_words_are_heard_and_appraised_and_the_stance_reads_the_rest_apart(monkeypatch, retry):
    seen: dict = {}

    async def _appraise(**kw):
        seen["appraised"] = kw["user_message"]
        return None, {}

    def _stance(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(turn_orchestrator, "_run_pre_turn_appraisal", _appraise)
    monkeypatch.setattr(turn_orchestrator, "StanceReactRequestV1", _stance)
    with pytest.raises(_Stop):
        await _turn(user_message=f"You were cut short.\n{ASK}" if retry else ASK, stored_user_message=ASK if retry else None,
                    client_meta={"carried": STORED},
                    emit_observation_fn=lambda *, surface_text, source_id: seen.update(observed=surface_text))
    assert seen["observed"] == seen["appraised"] == seen["user_message"] == seen["stance_inputs"]["user_message"] == ASK
    assert f"> {PEAR}" in seen["stance_inputs"]["words_juniper_brought"]


@pytest.mark.asyncio
@pytest.mark.parametrize("carried", [True, False])
async def test_the_motor_reads_them_beside_her_message_and_her_row_holds_hers(monkeypatch, carried):
    """From the stance on, through the real request to the governor and the real row."""
    from test_durable_chat_turn_patch1 import _FakeBus, _make_run
    from orion.schemas.thought import ThoughtEventV1

    asked, saved = [], []

    async def _run(self, request, **_kw):
        asked.append(request)
        return _make_run("I like pears.")

    async def _history(_bus, envelopes, **_kw):
        saved.extend(envelopes)

    async def _react(self, request, **_kw):
        return SimpleNamespace(failure_reason=None, thought=ThoughtEventV1.model_validate(_THOUGHT))

    monkeypatch.setattr(turn_orchestrator, "_run_pre_turn_appraisal", AsyncMock(return_value=(None, {})))
    monkeypatch.setattr("scripts.thought_client.ThoughtClient.react", _react)
    monkeypatch.setattr("scripts.harness_governor_client.HarnessGovernorClient.run", _run)
    monkeypatch.setattr("scripts.chat_history.publish_chat_history", _history)
    monkeypatch.setattr("scripts.chat_history.publish_chat_turn", AsyncMock())
    meta = {"carried": STORED} if carried else None
    await turn_orchestrator.execute_unified_turn(
        bus=_FakeBus(), correlation_id="8f138a84-9520-4abc-8def-0123456789ab", session_id="s-1", payload={"mode": "orion"}, utterance_origin="juniper",
        user_message=ASK, client_meta=meta, emit_observation_fn=lambda **_kw: None)
    [request], user = asked, saved[0].payload
    user = user if isinstance(user, dict) else user.model_dump(mode="json")
    if not carried:
        assert request.user_message == ASK and request.heard_message is None and "carried" not in (user.get("client_meta") or {})
        return
    assert request.user_message.startswith(f"{ASK}\n\n") and f"> {PEAR}" in request.user_message
    assert request.user_message.endswith("(End of the words she brought.)") and request.heard_message == ASK
    assert user["content"] == ASK and user["client_meta"]["carried"] == STORED
    assert (user["said"]["speaker"], user["said"]["door"]) == ("juniper", "hub"), "she sent it: the clocks count it"
    assert "continued_from_cut_short" not in str(saved), "bringing words is not a retry"


def test_the_http_fallback_keeps_them_too_and_refuses_a_third_party(monkeypatch):
    import scripts.api_routes as api_routes
    import scripts.main as hub_main

    for name in ("ORION_UNIFIED_TURN_ENABLED", "ORION_HARNESS_GOVERNOR_ENABLED", "HUB_CARRIED_WORDS_ENABLED"):
        monkeypatch.setattr(api_routes.settings, name, True, raising=False)
    monkeypatch.setattr(hub_main, "bus", SimpleNamespace(enabled=True), raising=False)
    for name in ("harness_step_relay", "rpc_bus"):
        monkeypatch.setattr(hub_main, name, None, raising=False)
    turn = AsyncMock(return_value=[{"type": "final", "correlation_id": "c", "llm_response": "ok", "finalize_ran": True}])
    monkeypatch.setattr(turn_orchestrator, "execute_unified_turn", turn)

    def ask(**kw):
        payload = {"mode": "orion", "messages": [{"role": "user", "content": ASK}], "carried": PAGE, **kw}
        return asyncio.run(api_routes.handle_chat_request(object(), payload, "s-1", no_write=True))

    ask()
    assert turn.await_args.kwargs["client_meta"] == {"carried": STORED} and turn.await_args.kwargs["user_message"] == ASK
    ask(carried=None)
    assert turn.await_args.kwargs["client_meta"] is None
    turn.reset_mock()
    monkeypatch.setattr(api_routes, "is_third_party_room", lambda _p: True)
    assert "Only a message to Orion" in ask()["error"] and "Only a message to Orion" in ask(mode="brain")["error"]
    turn.assert_not_awaited()


def test_a_saved_message_comes_back_with_its_parts_beside_it():
    rows = [{"prompt": ASK, "response": "ok", "created_at": "2026-12-31T09:00:00+00:00", "carried": STORED, "correlation_id": "c"},
            {"prompt": "hi", "response": "hey", "created_at": "2026-12-31T09:01:00+00:00", "carried": None,
             "session_id": "11111111-1111-4111-8111-111111111111"}]
    history = _SCRIPTS["scripts.chat_history_rehydrate"].rows_to_history_messages(rows, max_turns=10)
    assert [carried_of(m) is not None for m in history] == [True, False, False, False] and history[0]["content"] == ASK
    build = _SCRIPTS["scripts.cortex_request_builder"].build_continuity_messages
    assert [m["role"] for m in build(history=history, latest_user_prompt="", keep_timestamps=True)] == [
        "user", "brought", "assistant", "user", "assistant"]
    # The older chat path takes role and content alone, and no other line in the middle. The reply says what is missing.
    older = build(history=history, latest_user_prompt="")
    assert [m["role"] for m in older] == ["user", "assistant", "user", "assistant"] and all(set(m) == {"role", "content"} for m in older)
    crossed = [{"role": "user", "content": "a", "turn_id": "A", "carried": STORED}, {"role": "user", "content": "b", "turn_id": "B"},
               {"role": "assistant", "content": "to a", "turn_id": "A"}, {"role": "assistant", "content": "to b", "turn_id": "B"}]
    assert [m["content"].startswith("(Juniper brought") for m in build(history=crossed, latest_user_prompt="")] == [False, False, True, False]
    assert older[1]["content"].startswith("(Juniper brought other people's words") and older[3]["content"] == "hey"
    other = _SCRIPTS["scripts.chat_history_rehydrate"].blend_other_chats(
        [], [{**rows[0], "session_id": "22222222-2222-4222-8222-222222222222"}], session_id="s", max_turns=5)
    [_hers, theirs, _reply] = build(history=other, latest_user_prompt="", keep_timestamps=True)
    assert theirs["other_chat"] is True and PEAR in theirs["content"]


_THOUGHT = dict(event_id="th-1", correlation_id="t-1", session_id="s-1", created_at="2026-12-31T09:00:00+00:00",
                imperative="Say what you think.", tone="plain", strain_refs=[], evidence_refs=[], disposition="proceed",
                disposition_reasons=[], boundary_register=False, stance_harness_slice={
                    "task_mode": "direct_response", "conversation_frame": "mixed", "answer_strategy": "direct",
                    "response_priorities": [], "response_hazards": []})


# ── Later turns (review of PR #6115, finding 7) ─────────────────────────────────────────────────────────────────────────

def test_a_later_turn_never_reads_the_parts_as_the_house_or_without_her_message():
    from orion.harness.prefix import format_recent_turns
    from orion.schemas.pre_turn_appraisal import TurnWindowMessageV1
    from orion.substrate.appraisal.turn_window import build_turn_window

    history = [{"role": "user", "content": ASK, "ts": "2026-12-31T09:00:00+00:00", "carried": STORED},
               {"role": "assistant", "content": "I like pears.", "ts": "2026-12-31T09:01:00+00:00"}]
    build = _SCRIPTS["scripts.cortex_request_builder"].build_continuity_messages
    whole = build(history=history, latest_user_prompt="", keep_timestamps=True)
    assert [m["role"] for m in whole] == ["user", "brought", "assistant"]
    text = "\n".join(format_recent_turns([TurnWindowMessageV1(role=m["role"], content=m["content"]) for m in whole]))
    assert "Other people's words, brought by Juniper" in text and "System" not in text
    # A cut takes the parts with her message, and they do not push a message out.
    assert [m.role for m in build_turn_window(whole, max_turns=1)] == ["assistant"]
    assert [m.role for m in build_turn_window(whole, max_turns=2)] == ["user", "brought", "assistant"]
    cut = build(history=history * 2, latest_user_prompt="", turns=1, keep_timestamps=True)
    assert [m["role"] for m in cut] == ["user", "brought", "assistant"]


def test_the_stance_reads_enough_of_a_brought_thread_and_is_told_where_it_is_cut():
    from orion.harness.prefix import format_recent_turns
    from orion.schemas.carried import carried_block, carried_from_page
    from orion.schemas.pre_turn_appraisal import TurnWindowMessageV1

    long = carried_block(carried_from_page({"parts": [{"platform": "reddit", "handle": "a", "words": "own", "text": "pear " * 900}]}, own_words=ASK))
    turns = [TurnWindowMessageV1(role="brought", content=long), TurnWindowMessageV1(role="assistant", content="x" * 900)]
    stance = format_recent_turns(turns, max_content_chars=400)
    assert 2000 < len(stance[1]) < 2200 and f"(cut here: {len(long) - 2000} more characters" in stance[1]
    assert len(stance[2]) < 500 and long in format_recent_turns(turns)[1]


@pytest.mark.parametrize("in_history", [False, True])
def test_the_prompt_of_the_turn_holds_her_line_and_the_parts_once(in_history):
    """The real prompt, also when the history already holds this message with its parts."""
    from orion.harness.prompt_build import build_harness_prompt
    from orion.schemas.carried import carried_block, carried_of
    from orion.schemas.harness_finalize import HarnessRepairOverlayV1
    from orion.schemas.thought import ThoughtEventV1

    build = _SCRIPTS["scripts.cortex_request_builder"].build_continuity_messages
    now = {"role": "user", "content": ASK, **({"carried": STORED} if in_history else {})}
    history = build(history=[{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hey"}, now], latest_user_prompt=ASK, keep_timestamps=True)
    recent = turn_orchestrator.recent_turns_before(ASK, history)
    assert [m.content for m in recent] == ["hello", "hey"]
    prompt = build_harness_prompt(
        thought=ThoughtEventV1.model_validate(_THOUGHT), user_message=f"{ASK}\n\n{carried_block(carried_of({'carried': STORED}))}",
        repair_overlay=HarnessRepairOverlayV1(), recent_turns=recent)
    assert prompt.count(ASK) == prompt.count(PEAR) == prompt.count(FIG) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("read, says", [(True, False), (None, True)])
async def test_a_governor_that_cannot_tell_her_line_from_the_thread_is_reported(monkeypatch, caplog, read, says):
    from test_durable_chat_turn_patch1 import _FakeBus, _make_run
    from orion.schemas.thought import ThoughtEventV1

    async def _run(self, request, **_kw):
        return _make_run("I like pears.").model_copy(update={"heard_message_read": read})

    async def _react(self, request, **_kw):
        return SimpleNamespace(failure_reason=None, thought=ThoughtEventV1.model_validate(_THOUGHT))

    monkeypatch.setattr(turn_orchestrator, "_run_pre_turn_appraisal", AsyncMock(return_value=(None, {})))
    monkeypatch.setattr("scripts.thought_client.ThoughtClient.react", _react)
    monkeypatch.setattr("scripts.harness_governor_client.HarnessGovernorClient.run", _run)
    monkeypatch.setattr("scripts.chat_history.publish_chat_history", AsyncMock())
    monkeypatch.setattr("scripts.chat_history.publish_chat_turn", AsyncMock())
    await turn_orchestrator.execute_unified_turn(
        bus=_FakeBus(), correlation_id="8f138a84-9520-4abc-8def-0123456789ab", session_id="s-1", payload={"mode": "orion"}, utterance_origin="juniper",
        user_message=ASK, client_meta={"carried": STORED}, emit_observation_fn=lambda **_kw: None)
    assert ("carried_words_governor_too_old" in caplog.text) is says


@pytest.mark.asyncio
@pytest.mark.parametrize("ready", [True, False])
async def test_an_earlier_thread_never_fails_a_plain_turn_when_the_governor_was_put_back(monkeypatch, _governor, ready):
    _governor["carried_words"] = ready
    seen = {}

    def _stance(**kw):
        seen.update(kw["stance_inputs"])
        raise _Stop

    monkeypatch.setattr(turn_orchestrator, "_run_pre_turn_appraisal", AsyncMock(return_value=(None, {})))
    monkeypatch.setattr(turn_orchestrator, "StanceReactRequestV1", _stance)
    build = _SCRIPTS["scripts.cortex_request_builder"].build_continuity_messages
    history = build(history=[{"role": "user", "content": ASK, "carried": STORED}, {"role": "assistant", "content": "I like pears."}],
                    latest_user_prompt="", keep_timestamps=True)
    with pytest.raises(_Stop):
        await _turn(user_message="and now?", continuity_messages=history, emit_observation_fn=lambda **_kw: None)
    text = "\n".join(seen["recent_conversation"])
    assert (PEAR in text) is ready and ("(Juniper brought other people's words" in text) is not ready and "I like pears." in text


@pytest.mark.asyncio
async def test_a_quarrel_in_the_thread_is_not_the_mood_between_the_two(monkeypatch):
    seen = {}

    def _window(messages, **_kw):
        seen["window"] = messages
        raise _Stop

    monkeypatch.setattr(turn_orchestrator, "build_turn_window", _window)
    build = _SCRIPTS["scripts.cortex_request_builder"].build_continuity_messages
    whole = build(history=[{"role": "user", "content": ASK, "carried": STORED}, {"role": "assistant", "content": "I like pears."}],
                  latest_user_prompt="", keep_timestamps=True)
    try:
        await turn_orchestrator._run_pre_turn_appraisal(
            bus=SimpleNamespace(enabled=True), correlation_id="c", session_id="s", user_message="hi", continuity_messages=whole,
            settings=SimpleNamespace(ENABLE_PRE_TURN_APPRAISAL=True), gpu_lease=None)
    except _Stop:
        pass
    assert [m["content"] for m in seen["window"]] == [ASK, "I like pears."] and len(whole) == 3


def test_a_reply_shown_without_the_parts_says_it_may_repeat_them():
    """The readers that show Orion's reply beside "Juniper:". Each selects client_meta->'carried'."""
    from orion.discussion_window import sql_fetch
    from orion.memory import dream_day
    from orion.memory_graph import consolidation_draft_hydrate as hydrate
    from orion.orion_day.juniper_chat import JUNIPER_CHAT_SQL
    from orion.prime.intention_sources.turn_promise import FETCH_SQL
    from orion.understanding.evidence import evidence_text
    from orion.understanding.sql import BODY_SQL
    import inspect

    note = "What this reply repeats from them is theirs, not hers."
    assert all("AS carried" in sql for sql in (JUNIPER_CHAT_SQL, FETCH_SQL, BODY_SQL["chat_turn"][1], inspect.getsource(sql_fetch), inspect.getsource(hydrate)))
    assert dream_day.RESOLVE_SQL["chat_turn"].count(note) == 2 and note in dream_day.RESOLVE_SQL["experience"]
    row = {"prompt": ASK, "response": "They say pears rot.", "carried": STORED}
    event = {"source_kind": "chat_turn", "label": ""}
    assert note in evidence_text(event, row).text and note not in evidence_text(event, {**row, "carried": None}).text


def test_all_earlier_threads_together_have_a_limit_and_the_newest_is_shown_most_fully():
    from orion.schemas.carried import CARRIED_WINDOW_MAX_CHARS, carried_from_page

    def said(i):
        thread = carried_from_page({"parts": [{"platform": "reddit", "handle": f"n{i}", "words": "own", "text": "pear " * 3900}]}, own_words="x")
        return {"role": "user", "content": f"look {i}", "carried": thread.model_dump(mode="json")}

    build = _SCRIPTS["scripts.cortex_request_builder"].build_continuity_messages
    turns = turn_orchestrator.recent_turns_before("now", build(history=[said(i) for i in range(12)], latest_user_prompt="now", turns=12, keep_timestamps=True))
    threads = [t.content for t in turns if t.role == "brought"]
    assert len(threads) == 12
    words = [len(t.partition("\n")[2]) for t in threads]
    assert sum(words) < CARRIED_WINDOW_MAX_CHARS + 12 * 60 and min(words[-2:]) > 5900
    assert "n11" in threads[-1] and all("Not shown here" in t for t in threads[:8])
