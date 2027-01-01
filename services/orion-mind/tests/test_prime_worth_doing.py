"""A thought is shown one past concern and may say if it was worth it (app/prime_worth_side.py, WAY_ROUND_ANSWERS_ENABLED)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.settings import Settings
from orion.prime import worth_doing as wd
from test_prime_loop import MOVE, runtime

URL = f"http://dr:8121{wd.PATH}"
PAGE = {"act": {"source_ref": "act:act_1", "when": "2026-12-01 10:00 UTC", "about": "Is the lemon tree alive?", "came": "It closed."}, "reason": ""}


def think(*, on, page=PAGE, says=None, take_on=True, store=None):
    """One thought. Returns (its prompts, the posts about the act, whether the act was read)."""
    rt = runtime(answer={**MOVE, **({wd.KEY: says} if says else {})}, extra_pages={URL: page} if page else None)
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": take_on, **({} if on is None else {"WAY_ROUND_ANSWERS_ENABLED": on})})
    posts = []

    def post(url, body):
        posts.append((url, dict(body)))
        if store:
            raise store
        return {"stored": True}

    rt._post_worth = post
    asyncio.run(rt.tick())
    [call] = rt.llm.calls
    assert rt.state.last_reading, "the thought concluded"
    return call["system_prompt"], call["user_prompt"], posts, URL in rt.urls


def test_it_ships_off_with_one_name_everywhere():
    root = Path(__file__).resolve().parents[1]
    assert Settings.model_fields["WAY_ROUND_ANSWERS_ENABLED"].default is False
    assert "\nWAY_ROUND_ANSWERS_ENABLED=false\n" in (root / ".env_example").read_text()
    assert "WAY_ROUND_ANSWERS_ENABLED: ${WAY_ROUND_ANSWERS_ENABLED:-false}" in (root / "docker-compose.yml").read_text()


def test_off_reads_and_stores_nothing_and_the_prompts_are_unchanged():
    before, off = think(on=None, says={"answer": "keep"}), think(on=False, says={"answer": "keep"})
    assert before == off and off[2:] == ([], False) and "worth_doing" not in off[0] + off[1]


@pytest.mark.parametrize("says, want", [({"answer": "change", "why": "sooner"}, ("change", "sooner")), (None, ("not_answered", ""))])
def test_on_an_answer_and_a_silence_are_both_stored(says, want):
    off = think(on=False)
    system, user, [(url, body)], _ = think(on=True, says=says)
    assert url == URL and (body["source_ref"], body["answer"], body["reason"]) == ("act:act_1", *want) and body["thought_id"]
    section = f"{wd.HEADER} (one concern you took up before):\n" + "\n".join(wd.frame_lines(wd.PastActV1(**PAGE["act"]))) + "\n\n"
    assert user.replace(section, "", 1) == off[1] and system.replace(wd.PROMPT, "", 1).replace(wd.REPLY, "", 1) == off[0]


@pytest.mark.parametrize("page", [None, {"act": None, "reason": "asked_today"}, {"act": {"source_ref": "act:act_1"}}])
def test_with_no_act_the_thought_is_as_before(page):
    off = think(on=False)
    system, user, posts, asked = think(on=True, page=page, says={"answer": "keep"})
    assert (system, user, posts, asked) == (off[0], off[1], [], True)


def test_only_a_thought_that_can_take_something_on_is_asked():
    assert think(on=True, take_on=False)[2:] == ([], False)


def test_an_answer_that_can_not_be_stored_does_not_cost_the_thought():
    assert len(think(on=True, says={"answer": "keep"}, store=RuntimeError("down"))[2]) == 1
