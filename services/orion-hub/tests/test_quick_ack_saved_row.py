"""What one reply that answers two messages leaves behind: the final frame, the saved row and the message log."""
from __future__ import annotations

import asyncio

import pytest

from orion.hub import turn_orchestrator as orch
from orion.hub.quick_ack import keep_ack
from orion.schemas.harness_finalize import HarnessInterjectionV1

from test_durable_chat_turn_patch1 import _FakeBus, _FakeRedis, _make_run

CHAT = "11111111-1111-4111-8111-111111111111"
LATER = HarnessInterjectionV1(id="22222222-2222-4222-8222-222222222222", text="and the blue one?",
                              said_at="2026-12-29T10:00:30+00:00", ack="Mm, blue.")


ANSWERED: list = []


def _run(*later: HarnessInterjectionV1, adds: bool | None = None, settles: bool | None = None):
    run = _make_run("Both are fine.")
    run.reflection.adds_to_first_reply = adds
    run.reflection.settles_first_reply = settles
    run.interjections = list(later)
    return run


def _save(monkeypatch, run, *, ack: str | None = "Mm, one sec.", durable: bool = True, **extra):
    import scripts.autopilot_lines as lines_of
    import scripts.settings as hub_settings

    monkeypatch.setattr(hub_settings.settings, "PUBLISH_CHAT_HISTORY_LOG", True)
    monkeypatch.setattr(lines_of.autopilot_lines, "answered", lambda ids, **kw: ANSWERED.append((ids, kw)))
    ANSWERED.clear()
    bus = _FakeBus(redis=_FakeRedis())
    bus.enabled = True

    async def _go() -> None:
        if ack:
            await keep_ack(bus, CHAT, ack)
        await orch._publish_unified_turn_chat_history(**{**dict(
            bus=bus, correlation_id="attempt-1" if durable else CHAT, session_id="sess-1", user_message="the red one?",
            response_text="Both are fine.", payload={"mode": "orion"}, run=run, client_meta={"kept": "yes"},
            conversation_phase={"phase_change": "same_breath"}, user_sent_at="2026-12-29T10:00:00+00:00",
            persist_correlation_id=CHAT if durable else None, persist_attempt=1 if durable else None), **extra})

    asyncio.run(_go())
    turns = [e.payload for _, e in bus.published if e.kind == "chat.history"]
    lines = [e.payload for _, e in bus.published if e.kind == "chat.history.message.v1"]
    assert len(turns) == 1
    assert {str(e.correlation_id) for _, e in bus.published} == {CHAT}, "no row without a reply is made for the second message"
    return turns[0], lines


@pytest.mark.parametrize("durable", [True, False])
def test_a_reply_that_answers_two_messages_is_one_row_with_both(monkeypatch, durable):
    turn, lines = _save(monkeypatch, _run(LATER), durable=durable)
    assert (turn.prompt, turn.response) == ("the red one?\n\nand the blue one?", "Both are fine.")
    assert [(m.role, m.content) for m in lines] == [
        ("user", "the red one?"), ("user", "and the blue one?"), ("assistant", "Both are fine.")]
    assert len({m.message_id for m in lines}) == 3
    assert lines[1].timestamp == LATER.said_at and lines[0].timestamp != LATER.said_at
    meta = lines[2].client_meta
    (item,) = meta["interjections"]
    assert item == {"id": LATER.id, "said_at": LATER.said_at, "prompt_start": 14, "prompt_chars": 17}
    assert turn.prompt[item["prompt_start"]:][:item["prompt_chars"]] == "and the blue one?"
    assert ANSWERED == [([CHAT, LATER.id], {"answered_in": CHAT, "session_id": "sess-1", "seen": [LATER.id], "settled": None, "told": 0, "told_settled": None})]
    assert "blue one" not in str(meta), "her words stand in the row, once"


@pytest.mark.parametrize("knew, ack, seen", [(True, "Mm, blue.", [CHAT, LATER.id]), (False, "Mm, blue.", [LATER.id]), (True, None, [CHAT])])
def test_only_a_line_the_turn_knew_of_can_be_settled_by_its_reply(monkeypatch, knew, ack, seen):
    _save(monkeypatch, _run(LATER.model_copy(update={"ack": ack}), settles=True), knew_first_reply=knew)
    assert [kw["seen"] for _, kw in ANSWERED] == [seen]


@pytest.mark.parametrize("told, told_settled", [(2, True), (2, False), (2, None), (None, None)])
def test_the_saved_reply_says_what_became_of_the_lines_from_before(monkeypatch, told, told_settled):
    run = _run()
    run.earlier_lines_told, run.reflection.settles_earlier_lines = told, told_settled
    _save(monkeypatch, run)
    assert [(kw["told"], kw["told_settled"]) for _, kw in ANSWERED] == [(told or 0, told_settled)]


def test_a_reply_without_its_attempts_record_counts_as_told_and_not_checked(monkeypatch):
    from orion.hub.durable_chat_reply import run_with_text

    _save(monkeypatch, run_with_text(None, turn_id=CHAT, text="Both are fine."))
    assert [(kw["told"], kw["told_settled"]) for _, kw in ANSWERED] == [(1, None)]


def test_a_retry_that_finds_the_reply_in_history_still_says_what_it_settled(monkeypatch):
    """The first attempt published the reply and died before it closed the lines."""
    import scripts.autopilot_lines as lines_of
    from unittest.mock import AsyncMock

    monkeypatch.setattr(lines_of.autopilot_lines, "answered", lambda ids, **kw: ANSWERED.append((ids, kw)))
    monkeypatch.setattr(orch, "_publish_reply_say_act", AsyncMock())
    run = _run(LATER, settles=True)
    run.earlier_lines_told, run.reflection.settles_earlier_lines = 1, True

    def again(run):
        ANSWERED.clear()
        asyncio.run(orch.settle_saved_reply(
            bus=_FakeBus(redis=_FakeRedis()), run=run, turn_id="attempt-1", persist_correlation_id=CHAT, in_history=True,
            session_id="sess-1", user_message="the red one?", payload={"mode": "orion"}, utterance_origin=None, client_meta=None,
            turn_origin=None, persist_attempt=1, user_sent_at=None, open_acts=False))
        return ANSWERED

    assert again(run) == [([CHAT, LATER.id], {"answered_in": CHAT, "session_id": "sess-1", "seen": [CHAT, LATER.id],
                                              "settled": True, "told": 1, "told_settled": True})]
    assert again(None) == [], "without the record nothing is known"


def test_a_third_message_is_found_in_the_prompt_too(monkeypatch):
    third = HarnessInterjectionV1(id="33333333-3333-4333-8333-333333333333", text="é, and the green?\n\nthat too", said_at=LATER.said_at)
    turn, lines = _save(monkeypatch, _run(LATER, third))
    found = [turn.prompt[i["prompt_start"]:][:i["prompt_chars"]] for i in lines[-1].client_meta["interjections"]]
    assert found == [LATER.text, third.text]


@pytest.mark.parametrize("settles", [True, False, None])
def test_the_judges_answer_goes_to_the_line_and_the_line_not_to_the_chat_row(monkeypatch, settles):
    _, lines = _save(monkeypatch, _run(settles=settles))
    assert lines[-1].client_meta == {"kept": "yes"}, "one copy of the quick line, in chat_autopilot_line"
    assert [kw["settled"] for _, kw in ANSWERED] == [settles]


@pytest.mark.parametrize("later, adds, marked", [([], False, True), ([], True, False), ([], None, False), ([LATER], False, False)])
def test_the_row_says_when_only_the_small_note_was_shown(monkeypatch, later, adds, marked):
    _, lines = _save(monkeypatch, _run(*later, adds=adds))
    assert lines[-1].client_meta.get("note_only", False) is marked


def test_a_turn_without_a_quick_line_is_saved_as_before(monkeypatch):
    turn, lines = _save(monkeypatch, _run(), ack=None)
    assert turn.prompt == "the red one?" and len(lines) == 2
    assert lines[-1].client_meta == {"kept": "yes"}


def test_a_clock_line_of_the_car_stores_no_words_of_hers(monkeypatch):
    turn, lines = _save(monkeypatch, _run(LATER), ack=None, turn_origin="car_clock")
    assert not turn.prompt and [m.role for m in lines] == ["assistant"]


@pytest.mark.parametrize("later, adds, on_the_frame", [
    ([LATER], None, {"interjections": [LATER.model_dump(mode="json")]}),
    # Two messages were answered: the reply is never folded, whatever the judge said about the first one's ack.
    ([LATER], False, {"interjections": [LATER.model_dump(mode="json")]}),
    ([], False, {"adds_to_first_reply": False}),
    ([], True, {}), ([], None, {}),
])
def test_the_final_frame_says_what_the_reply_answers(later, adds, on_the_frame):
    final = next(f for f in orch._success_frames(_run(*later, adds=adds), correlation_id=CHAT) if f["type"] == "final")
    assert {k: final[k] for k in ("interjections", "adds_to_first_reply") if k in final} == on_the_frame
