"""Acceptance check 2 at the quick ack: its prompt for Juniper has the thread and what Orion is doing, and for anybody else the message alone."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from orion.cognition.plan_loader import build_plan_for_verb
from orion.cognition.prompt_render import prompt_environment
from orion.hub import quick_ack
from orion.schemas.listener import ListenerV1, juniper_alone


@pytest.fixture
def prompts(monkeypatch):
    seen = []

    async def line(verb, context, **_kw):
        seen.append(prompt_environment().from_string(build_plan_for_verb(verb, mode="quick").steps[0].prompt_template).render(**context))
        return "Mm.", None

    monkeypatch.setattr(quick_ack, "_line", line)
    return seen


def ack(listener):
    return quick_ack.ack_line(user_message="THE MESSAGE", before="MARK-before", doing="MARK-doing", message_id="m", bus=None,
                              settings=SimpleNamespace(), listener=listener)


def mutter(listener):
    return quick_ack.mutter_line(user_message="THE MESSAGE", steps=["MARK-steps"], said=["MARK-said"], message_id="m", bus=None,
                                 settings=SimpleNamespace(), listener=listener)


@pytest.mark.asyncio
@pytest.mark.parametrize("listener", [None, juniper_alone()])
async def test_for_juniper_every_marker_arrives(prompts, listener):
    await ack(listener)
    assert await mutter(listener) == "Mm."
    assert "MARK-before" in prompts[0] and "MARK-doing" in prompts[0] and "JUNIPER SAYS\nTHE MESSAGE" in prompts[0]
    assert "MARK-steps" in prompts[1] and "MARK-said" in prompts[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["someone", "several", "unknown", "public"])
async def test_for_anybody_else_none_does_and_there_is_no_mutter(prompts, kind):
    listener = ListenerV1(kind=kind, people=["reddit:somebody"] if kind == "someone" else [])
    assert await ack(listener) == ("Mm.", None)
    assert await mutter(listener) is None
    (prompt,) = prompts
    assert "MARK" not in prompt and "THE MESSAGE" in prompt and "juniper" not in prompt.lower().replace("(not juniper)", "") and "reddit:somebody" not in prompt
