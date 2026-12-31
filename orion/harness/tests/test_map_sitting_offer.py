"""The weekly map sitting reaches Orion: due once a week, in a turn they already have, answered or not."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import pytest

from orion.harness.tests.test_ways_turn_end import _run, wiki  # noqa: F401 -- fixture
from orion.ways.sitting import (
    ask_sitting, build_sitting_offer, build_weekly_sitting, decline_sitting, load_sitting_state, record_sitting_offer,
    save_sitting_state, settle_sitting_offer, sitting_due, SITTING_FILE,
)

T0 = datetime(2026, 12, 31, 9, 0, tzinfo=timezone.utc)
PAGES = {"secret-name": {"slug": "secret-name", "kind": "page", "title": "Secret title", "links": [], "at": [], "shapes": [], "topic": None}}
ON = {"ORION_WAYS_ENABLED": "true", "ORION_MAP_REMINDER_ENABLED": "true"}


@pytest.fixture(autouse=True)
def pages(monkeypatch):
    monkeypatch.setattr("orion.dig.wiki.load_map_index", lambda *_a, **_k: (PAGES, set()))


def offer(root, workflow="intention_carry", now=T0, **env):
    return build_sitting_offer(root, workflow=workflow, turn_id="t", now=now, environ={**ON, **env})


def test_the_offer_is_counts_only_and_only_in_turns_that_do_not_write_to_juniper(tmp_path):
    said = offer(tmp_path)
    assert "1 with no link, 1 tied to nothing" in said and "wiki map sitting decline" in said
    assert "secret" not in said.lower()
    assert offer(tmp_path, "pursuit:pursuit_aaaaaaaaaaaa")
    for kind in ("chat", "endogenous_outreach", "session_roundup", "pursuit-marked", "orion_pr_fix", "world_pulse_read", "curiosity_self_inquiry", None):
        assert offer(tmp_path, kind) is None, kind
    assert offer(tmp_path, ORION_WAYS_ENABLED="0") is None and offer(tmp_path, ORION_MAP_REMINDER_ENABLED="0") is None


def test_once_a_week_and_no_answer_is_not_a_decline(tmp_path):
    record_sitting_offer(tmp_path, turn_id="a", now=T0)
    assert settle_sitting_offer(tmp_path, turn_id="a", could_answer=True) == "no_answer"
    assert not sitting_due(tmp_path, now=T0 + timedelta(days=6, hours=23))
    assert sitting_due(tmp_path, now=T0 + timedelta(days=7))
    assert load_sitting_state(tmp_path)["consecutive_declines"] == 0


def test_two_declined_offers_stop_it_until_orion_asks(tmp_path):
    decline_sitting(tmp_path, turn_id="a", now=T0)
    decline_sitting(tmp_path, turn_id="a", now=T0)   # said twice in one turn
    assert not load_sitting_state(tmp_path)["paused_until_asked"]
    decline_sitting(tmp_path, turn_id="b", now=T0 + timedelta(days=7))
    assert not sitting_due(tmp_path, now=T0 + timedelta(days=90))
    ask_sitting(tmp_path)
    assert sitting_due(tmp_path, now=T0 + timedelta(days=90))


def test_opening_the_list_between_two_declines_breaks_the_row(tmp_path):
    decline_sitting(tmp_path, turn_id="a", now=T0)
    build_weekly_sitting(tmp_path, pages_by_slug=PAGES, clean_slugs=set(), turn_id="b", now=T0, environ=ON)
    assert not decline_sitting(tmp_path, turn_id="c", now=T0)["paused_until_asked"]


def test_a_turn_that_could_not_answer_gives_the_offer_back_but_keeps_an_answer(tmp_path):
    record_sitting_offer(tmp_path, turn_id="a", now=T0)
    assert settle_sitting_offer(tmp_path, turn_id="a", could_answer=False) == "given_back"
    assert sitting_due(tmp_path, now=T0)
    record_sitting_offer(tmp_path, turn_id="b", now=T0)
    decline_sitting(tmp_path, turn_id="b", now=T0)
    assert settle_sitting_offer(tmp_path, turn_id="b", could_answer=False) == "answered"
    assert not sitting_due(tmp_path, now=T0)


def test_a_state_nobody_can_read_may_hold_a_pause_so_nothing_is_offered(tmp_path):
    (tmp_path / SITTING_FILE).write_text("{half", encoding="utf-8")
    assert not sitting_due(tmp_path, now=T0) and offer(tmp_path) is None


def test_quiet_and_an_empty_map_offer_nothing(tmp_path, monkeypatch):
    from orion.ways.record import set_map_quiet
    set_map_quiet(tmp_path, True)
    assert offer(tmp_path) is None
    set_map_quiet(tmp_path, False)
    monkeypatch.setattr("orion.dig.wiki.load_map_index", lambda *_a, **_k: ({}, set()))
    assert offer(tmp_path) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("event", "became", "due"), [
    ({"type": "final", "llm_response": "Done."}, "no_answer", False),
    ({"type": "error", "error": "synthetic stop", "error_code": "test"}, "given_back", True),
])
async def test_the_runner_puts_it_in_the_prompt_once_and_settles_it(wiki, caplog, event, became, due):  # noqa: F811
    prompts = []

    async def motor(**kwargs):
        prompts.append(str(kwargs))
        yield event

    with caplog.at_level(logging.INFO):
        await _run(motor, "carry-1", utterance_origin="orion", workflow="intention_carry:c1")
    assert "Your map, asked once a week" in prompts[0]
    assert f"sitting={became}" in caplog.text and "map_sitting_offer_failed" not in caplog.text
    assert sitting_due(wiki) is due
    if not due:
        await _run(motor, "carry-2", utterance_origin="orion", workflow="intention_carry:c2")
        assert "Your map, asked once a week" not in prompts[1]


def test_save_leaves_no_half_file(tmp_path):
    save_sitting_state(tmp_path, load_sitting_state(tmp_path))
    assert [x.name for x in tmp_path.iterdir()] == [SITTING_FILE]
