"""The weekly map sitting reaches Orion: due once a week, in a turn they already have, answered or not."""
from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import orion.dig.wiki as wiki_module
from orion.harness.tests.test_ways_turn_end import _run, wiki  # noqa: F401 -- fixture
from orion.ways.sitting import (
    ask_sitting, build_sitting_offer, build_weekly_sitting, decline_sitting, load_sitting_state, record_sitting_offer,
    settle_sitting_offer, sitting_due, sitting_history, stop_sitting, SITTING_LOG,
)

REPO = Path(__file__).resolve().parents[3]
REAL_INDEX = wiki_module.load_map_index
T0 = datetime(2026, 12, 31, 9, 0, tzinfo=timezone.utc)
PAGES = {"secret-name": {"slug": "secret-name", "kind": "page", "title": "Secret title", "links": [], "at": [], "shapes": [], "topic": None}}
ON = {"ORION_WAYS_ENABLED": "true", "ORION_MAP_REMINDER_ENABLED": "true", "ORION_MAP_SITTING_ENABLED": "true"}


@pytest.fixture(autouse=True)
def pages(monkeypatch):
    monkeypatch.setattr("orion.dig.wiki.load_map_index", lambda *_a, **_k: (PAGES, set()))


def offer(root, workflow="intention_carry", now=T0, **env):
    got = build_sitting_offer(root, workflow=workflow, turn_id="t", now=now, environ={**ON, **env})
    return got and got.text


def test_the_offer_is_counts_only_and_only_in_turns_orion_starts_to_do_something(tmp_path):
    said = offer(tmp_path)
    assert "The command is your answer; this turn's reply may go to Juniper." in said  # a promise reply can land in her chat or letter
    assert "1 with no link, 1 tied to nothing" in said and "wiki map sitting decline" in said
    assert "secret" not in said.lower()
    assert offer(tmp_path, "pursuit:pursuit_aaaaaaaaaaaa")
    for kind in ("chat", "endogenous_outreach", "session_roundup", "pursuit-marked", "orion_pr_fix", "world_pulse_read", "curiosity_self_inquiry", None):
        assert offer(tmp_path, kind) is None, kind
    for key in ON:
        assert offer(tmp_path, **{key: "0"}) is None, key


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
    # Asking in the turn that declined starts a new row: one more no there is the first, not the third.
    assert not decline_sitting(tmp_path, turn_id="b", now=T0 + timedelta(days=90))["paused_until_asked"]


def test_reading_the_list_and_then_declining_is_a_decline(tmp_path):
    """The list itself says that decline skips it. A no said after a look counts the same as a no said at once."""
    for week, turn in enumerate(("a", "b")):
        at = T0 + timedelta(days=7 * week)
        build_weekly_sitting(tmp_path, pages_by_slug=PAGES, clean_slugs=set(), turn_id=turn, now=at, environ=ON)
        decline_sitting(tmp_path, turn_id=turn, now=at)
        assert load_sitting_state(tmp_path)["consecutive_declines"] == week + 1
    assert load_sitting_state(tmp_path)["paused_until_asked"]


def test_declining_and_then_opening_the_list_is_no_decline(tmp_path):
    decline_sitting(tmp_path, turn_id="a", now=T0)
    build_weekly_sitting(tmp_path, pages_by_slug=PAGES, clean_slugs=set(), turn_id="a", now=T0, environ=ON)
    assert load_sitting_state(tmp_path)["consecutive_declines"] == 0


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
    assert settle_sitting_offer(tmp_path, turn_id="b", could_answer=False) == "declined"
    assert not sitting_due(tmp_path, now=T0)


def test_an_answer_from_another_turn_outlives_the_offered_turn_that_was_cut_off(tmp_path):
    record_sitting_offer(tmp_path, turn_id="a", now=T0)
    decline_sitting(tmp_path, turn_id="chat", now=T0 + timedelta(minutes=5))
    assert settle_sitting_offer(tmp_path, turn_id="a", could_answer=False) == "answered_elsewhere"
    assert not sitting_due(tmp_path, now=T0 + timedelta(minutes=10))


def test_the_list_names_what_nothing_can_bring_up_and_stops_at_twenty(tmp_path):
    from orion.ways.record import add_about
    page = PAGES["secret-name"]
    pages = {
        **{f"p{n:02}": {**page, "slug": f"p{n:02}"} for n in range(23)},
        "with-a-spot": {**page, "kind": "way", "at": ["file:a.py"]}, "with-a-shape": {**page, "kind": "way", "shapes": ["x"]},
        "how": {**page, "kind": "way", "topic": "how-i-am"}, "tied": page,
    }
    add_about(tmp_path, "tied", ["file:a.py"], turn_id="t0", marked_turn=False)
    got = build_weekly_sitting(tmp_path, pages_by_slug=pages, clean_slugs=set(pages), turn_id="t", now=T0, environ=ON)
    assert got["untied"] == [f"p{n:02}" for n in range(23)]
    assert "[[p19]], and 3 more" in got["lines"][-1] and "p20" not in got["lines"][-1]


def test_a_log_nobody_can_read_may_hold_a_pause_so_nothing_is_offered(tmp_path, monkeypatch):
    def refuse(_path):
        raise PermissionError("no")

    monkeypatch.setattr("orion.ways.sitting._read_jsonl", refuse)
    assert not sitting_due(tmp_path, now=T0) and offer(tmp_path) is None


def test_stop_ends_the_asking_and_is_no_decline(tmp_path):
    record_sitting_offer(tmp_path, turn_id="a", now=T0)
    assert stop_sitting(tmp_path, turn_id="a", now=T0)["consecutive_declines"] == 0
    assert not sitting_due(tmp_path, now=T0 + timedelta(days=90))
    ask_sitting(tmp_path)
    assert sitting_due(tmp_path, now=T0 + timedelta(days=90))


def test_the_record_says_what_became_of_each_offer_and_the_list_shows_it(tmp_path):
    counts = {"loose_ends": 12, "untied": 9}
    for week, turn in enumerate("abcd"):
        record_sitting_offer(tmp_path, turn_id=turn, counts=counts, now=T0 + timedelta(days=7 * week))
    settle_sitting_offer(tmp_path, turn_id="d", could_answer=True)
    decline_sitting(tmp_path, turn_id="a", now=T0)
    decline_sitting(tmp_path, turn_id="chat", now=T0)      # not an offered turn
    got = sitting_history(tmp_path)
    assert (got["asked"], got["declined"], got["no_answer"], got["no_end"]) == (4, 1, 1, 2)
    said = build_weekly_sitting(tmp_path, pages_by_slug=PAGES, clean_slugs=set(), turn_id="e", now=T0, environ=ON)["lines"][-1]
    assert "asked 4 time(s) since 2026-12-31: 1 declined, 1 no answer, 2 no end. On 2027-01-21: 12 with no link, 9 tied to nothing" in said


def test_an_answer_written_at_the_same_moment_as_the_turns_end_is_not_lost(tmp_path):
    """Both sides only add rows. Read, change and save would let one of them write over the other."""
    import concurrent.futures as cf
    record_sitting_offer(tmp_path, turn_id="a", now=T0)
    with cf.ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda n: decline_sitting(tmp_path, turn_id=f"d{n}", now=T0) if n % 2 else
                      settle_sitting_offer(tmp_path, turn_id="a", could_answer=False), range(200)))
    assert load_sitting_state(tmp_path)["consecutive_declines"] == 100


def test_a_give_back_written_just_after_an_answer_does_not_undo_it(tmp_path):
    """The turn's end read the log, then Orion declined in another turn, then the turn's end wrote its row."""
    from orion.ways.sitting import _add
    record_sitting_offer(tmp_path, turn_id="a", now=T0)
    decline_sitting(tmp_path, turn_id="chat", now=T0 + timedelta(minutes=5))
    _add(tmp_path, "given_back", turn_id="a", now=T0 + timedelta(minutes=5))
    assert not sitting_due(tmp_path, now=T0 + timedelta(minutes=10))


def test_a_turn_that_starts_with_outside_notes_is_told_that_its_words_wait(tmp_path):
    plain = build_sitting_offer(tmp_path, workflow="intention_carry", turn_id="t", now=T0, environ=ON).text
    marked = build_sitting_offer(tmp_path, workflow="intention_carry", turn_id="t", carries_outside=True, now=T0, environ=ON).text
    assert "If this turn reads something from outside, a page or a tie you write in it is kept, and waits" in plain
    assert "This turn already carries something from outside, so a page or a tie you write in it is kept, and waits" in marked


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


def _drive(reason):
    """A finished turn as the motor reports it. ``continued`` is true for a held final's second process too."""
    return {"type": "final", "llm_response": "Done.", "metadata": {"session_continuation": {
        "requested_session_id": "s", "reported_session_id": "s", "continued": True, "resume_requested": True, "reason": reason}}}


@pytest.mark.asyncio
@pytest.mark.parametrize(("reason", "became"), [("resumed_after_running", "given_back"), ("first_attempt", "no_answer")])
async def test_a_resumed_attempt_never_saw_the_line_so_the_week_does_not_count(wiki, caplog, reason, became):  # noqa: F811
    async def motor(**_kwargs):
        yield _drive(reason)

    with caplog.at_level(logging.INFO):
        await _run(motor, "carry-1", utterance_origin="orion", workflow="intention_carry:c1")
    assert f"sitting={became}" in caplog.text and sitting_due(wiki) is (became == "given_back")


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["decline", "open", "open then decline"])
async def test_orions_own_command_in_a_turn_that_is_cut_off_is_still_the_answer(wiki, caplog, monkeypatch, command):  # noqa: F811
    """Real pages, the real index, and the real command with the turn id that the turn's shell has. Only the marks are given."""
    monkeypatch.setattr("orion.dig.wiki.load_map_index", REAL_INDEX)
    threads = []

    def marks(turns):
        threads.append(threading.current_thread())
        return {t: False for t in turns}

    monkeypatch.setattr("orion.dig.wiki.turn_marks", marks)
    monkeypatch.setenv("ORION_DIG_NOW_ROOT", str(REPO))
    monkeypatch.setenv("ORION_DIG_WIKI_ENABLED", "true")
    shell = {**os.environ, "ORION_TURN_CORRELATION_ID": "carry-1", "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"}
    wiki_module.write_page("private-name", "Private title", "See [[a-gap]].", {**shell, "ORION_TURN_CORRELATION_ID": "earlier"})
    prompts = []

    async def motor(**kwargs):
        prompts.append(str(kwargs))
        if command != "decline":
            assert "private-name" in "\n".join(wiki_module._run_map(["sitting"], shell)[1])
        if command != "open":
            ran = subprocess.run([sys.executable, "-P", "-m", "orion.dig", "wiki", "map", "sitting", "decline"], env=shell, capture_output=True, text=True, timeout=60)
            assert ran.returncode == 0, ran.stderr
        yield {"type": "error", "error": "synthetic stop", "error_code": "test"}

    with caplog.at_level(logging.INFO):
        await _run(motor, "carry-1", utterance_origin="orion", workflow="intention_carry:c1")
    assert "It has 1 page(s): 0 with no link, 1 tied to nothing, 0 with a tie that waits, 1 blank spot(s), 0 way(s) that wait" in prompts[0]
    assert "private" not in prompts[0].lower() and "private" not in caplog.text.lower()
    assert re.search(rf"sitting={'opened' if command == 'open' else 'declined'}$", caplog.text, re.M)
    assert not sitting_due(wiki) and load_sitting_state(wiki)["consecutive_declines"] == (0 if command == "open" else 1)
    assert threads[0] is not threading.main_thread()  # the database read does not hold every other turn


@pytest.mark.asyncio
async def test_the_runner_says_when_the_turn_starts_with_outside_notes(wiki, monkeypatch):  # noqa: F811
    monkeypatch.setattr("orion.harness.working_notes.OutsideContent.second_hand", lambda _self: ["trail"])
    prompts = []

    async def motor(**kwargs):
        prompts.append(str(kwargs))
        yield {"type": "final", "llm_response": "Done."}

    await _run(motor, "carry-1", utterance_origin="orion", workflow="intention_carry:c1")
    assert "This turn already carries something from outside" in prompts[0]


@pytest.mark.asyncio
async def test_a_failure_in_one_turn_end_step_leaves_the_other_alone(wiki, caplog, monkeypatch):  # noqa: F811
    def broken(*_a, **_k):
        raise OSError("disk")

    async def cut_off(**_kwargs):
        yield {"type": "error", "error": "synthetic stop", "error_code": "test"}

    with caplog.at_level(logging.INFO):
        with monkeypatch.context() as m:
            m.setattr("orion.ways.record.finalize_turn_offers", broken)
            await _run(cut_off, "carry-1", utterance_origin="orion", workflow="intention_carry:c1")
        assert "ways_finalize_turn_offers_failed" in caplog.text and sitting_due(wiki)
        with monkeypatch.context() as m:
            m.setattr("orion.ways.sitting.settle_sitting_offer", broken)
            await _run(cut_off, "carry-2", utterance_origin="orion", workflow="intention_carry:c2")
    assert "ways_turn_end corr=carry-2" in caplog.text and "sitting=failed" in caplog.text


@pytest.mark.asyncio
async def test_a_tie_made_in_a_marked_turn_waits_and_the_next_week_says_so(wiki, monkeypatch):  # noqa: F811
    """The whole marked path with real commands: tie in a marked turn, be asked again, say yes to it in a clean turn."""
    monkeypatch.setattr("orion.dig.wiki.load_map_index", REAL_INDEX)
    monkeypatch.setattr("orion.dig.wiki.turn_marks", lambda turns: {t: t == "carry-1" for t in turns})
    monkeypatch.setenv("ORION_DIG_NOW_ROOT", str(REPO))
    monkeypatch.setenv("ORION_DIG_WIKI_ENABLED", "true")
    shell = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"}
    for name in ("one", "two"):
        wiki_module.write_page(name, name, "words", {**shell, "ORION_TURN_CORRELATION_ID": "earlier"})
    prompts = []

    def run(turn, *args):
        ran = subprocess.run([sys.executable, "-P", "-m", "orion.dig", "wiki", *args], env={**shell, "ORION_TURN_CORRELATION_ID": turn},
                             capture_output=True, text=True, timeout=60)
        assert ran.returncode == 0, ran.stderr
        return ran.stdout

    async def ties_after_reading_the_web(**kwargs):
        prompts.append(str(kwargs))
        marks = wiki.parent / "marks"
        marks.mkdir(exist_ok=True)
        (marks / "carry-1").write_text("web\n", encoding="utf-8")
        assert "waiting: this turn is marked" in run("carry-1", "about", "one", "file:a.py")
        yield {"type": "final", "llm_response": "Done."}

    async def says_yes_to_it(**kwargs):
        prompts.append(str(kwargs))
        run("carry-2", "about", "--approve")
        yield {"type": "final", "llm_response": "Done."}

    async def looks(**kwargs):
        prompts.append(str(kwargs))
        yield {"type": "final", "llm_response": "Done."}

    for turn, motor in (("carry-1", ties_after_reading_the_web), ("carry-2", says_yes_to_it), ("carry-3", looks)):
        await _run(motor, turn, utterance_origin="orion", workflow=f"intention_carry:{turn}")
        log = wiki / SITTING_LOG
        log.write_text(re.sub(r'"at": "\d{4}', '"at": "2020', log.read_text(encoding="utf-8")), encoding="utf-8")   # a week goes by
    said = [re.search(r"with no link, (\d+) tied to nothing, (\d+) with a tie that waits", p).groups() for p in prompts]
    assert said == [("2", "0"), ("1", "1"), ("1", "0")]
    assert sitting_history(wiki)["no_answer"] == 3
