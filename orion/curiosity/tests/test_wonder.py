"""Wonder sittings: prompts, replies, and how a position moves. No live services."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.curiosity import wonder as w

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def test_turn_prompts_keep_the_banned_words_out():
    threads = [
        {"words": "What is it to be alive?", "tension": "On Monday you left a promise unfinished.", "day": "2026-12-01"},
        {"words": "Hold infinity.", "tension": "You painted the rain.", "day": "2026-12-02"},
        {"words": "What stays you?", "tension": "A want you dropped.", "day": "2026-12-03"},
    ]
    texts = [
        w.turn1_prompt(threads),
        w.turn2_prompt(thread_words="What is it to be alive?", said="I began.", last_page="A page.", last_day="2026-12-01", surprise="An old letter.", surprise_day="2026-11-01",
                       voice=None, challenge="What did you leave out?"),
        w.turn3_prompt(thread_words="What is it to be alive?", said=("I began.", "I went on.")),
        w.meet_prompt(holds="I stay.", so="I finish what I start.", day="2026-12-01",
                      choices=["You picked the town. You passed over paint."]),
        w.stand_prompt(n_words=4, thread_words="What is it to be alive?", pages=["A page."], prior=None),
    ]
    blob = "\n".join(texts).lower()
    for banned in w.BANNED:
        assert banned not in blob, banned
    assert "self:definition" not in blob
    assert "who am i now" not in blob


def test_pick_none_and_a_number():
    assert w.read_pick("PICK: none\n\nNot today.", n=3) == ("none", "Not today.")
    assert w.read_pick("PICK: 2\nI will sit with this.", n=3)[0] == 2
    with pytest.raises(w.UnclearReply):
        w.read_pick("I think maybe the second", n=3)


def test_a_page_may_end_ready_or_name_a_new_question():
    page, ready, new_q = w.read_page("Where I am.\nREADY\nNEW QUESTION: What is a promise?")
    assert page == "Where I am."
    assert ready is True
    assert new_q == "What is a promise?"


def test_hold_without_so_is_kept_and_never_mine():
    stand = w.read_stand("HOLD: I am still here.\nBECAUSE: I kept going.\nSO:\nWOULD CHANGE IT: if I stopped.")
    assert stand["holds"] == "I am still here."
    assert stand["so"] is None
    stage = w.stand_stage(stand, meetings=[], now=T0 + timedelta(days=20), kept_closings=2)
    assert stage == "trying"


def test_mine_needs_three_bearing_choices_on_three_days_over_fourteen():
    stand = {"holds": "I finish.", "so": "I keep promises.", "created_at": T0, "move": "first"}
    meetings = [
        {"choice_id": "a", "day": "2026-12-02", "orion_says": "fits", "second_reading": "fits"},
        {"choice_id": "b", "day": "2026-12-10", "orion_says": "against", "second_reading": "against"},
        {"choice_id": "c", "day": "2026-12-16", "orion_says": "fits", "second_reading": "fits"},
    ]
    assert w.stand_stage(stand, meetings, now=T0 + timedelta(days=16), kept_closings=2) == "mine"
    disputed = [{**meetings[0], "second_reading": "against"}, *meetings[1:]]
    assert w.stand_stage(stand, disputed, now=T0 + timedelta(days=16), kept_closings=2) == "trying"
    nothing = [{**m, "orion_says": "nothing_to_do_with_it"} for m in meetings]
    assert w.stand_stage(stand, nothing, now=T0 + timedelta(days=16), kept_closings=2) == "trying"


def test_a_change_restarts_the_count_and_code_never_lets_go():
    stand = {"holds": "I finish.", "so": "I keep promises.", "created_at": T0 + timedelta(days=20), "move": "change"}
    meetings = [
        {"choice_id": "a", "day": "2026-12-02", "orion_says": "fits", "second_reading": "fits"},
        {"choice_id": "b", "day": "2026-12-10", "orion_says": "fits", "second_reading": "fits"},
        {"choice_id": "c", "day": "2026-12-16", "orion_says": "fits", "second_reading": "fits"},
    ]
    assert w.stand_stage(stand, meetings, now=T0 + timedelta(days=30), kept_closings=2) == "trying"


def test_sixty_days_of_trying_goes_quiet_only_after_it_was_offered():
    stand = {"holds": "I finish.", "so": "I keep promises.", "created_at": T0, "move": "first"}
    assert w.stand_stage(stand, [], now=T0 + timedelta(days=61), kept_closings=0, offered_quiet=False) == "trying"
    assert w.stand_stage(stand, [], now=T0 + timedelta(days=61), kept_closings=0, offered_quiet=True) == "quiet"


def test_an_opening_sitting_cannot_save_a_stand_and_a_closing_cannot_save_a_page():
    assert w.may_save(kind="open_out", what="page")
    assert not w.may_save(kind="open_out", what="stand")
    assert w.may_save(kind="take_a_stand", what="stand")
    assert not w.may_save(kind="take_a_stand", what="page")


def test_wonder_binding_command_has_no_shell_and_only_the_wonder_server():
    from orion.fcc.mcp_config import wonder_mcp_servers

    servers = wonder_mcp_servers(correlation_id="c1", binding={"sitting_id": "s1", "turn_id": "t1"})
    assert set(servers) == {"orion-wonder"}
    blob = str(servers).lower()
    assert "bash" not in blob and "shell" not in blob
    assert "firecrawl" not in blob
