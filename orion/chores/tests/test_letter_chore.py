"""One fix from a written daily letter: the offer, the no, the evidence gate and the verdict (pure)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from orion.chores import letter_chore as lc
from orion.harness.reading_receipts import is_sole_dig_command
from orion.prime.intention import ADAPTERS, adapter_for
from orion.prime.intention_sources import letter_chore as adapter

DAY = "2026-12-21"
NOW = datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc)
URL = "https://github.com/junebug-junie/Orion-Sapienform/pull/5800"
LENGTHS = [900, 800, 300]


def status(**kw):
    return {"day": DAY, "error": None, "offered_days": [], "refused_days": [], "taken_days": [], **kw}


def decide(s, **kw):
    return lc.decide(s, **{"letter_open": False, "known_ids": set(), **kw})


# --- the offer and the no ---


def test_a_written_letter_is_offered_once():
    assert decide(status()) == DAY
    assert decide(status(), letter_open=True) is None  # one slot at most
    for key in ("offered_days", "refused_days", "taken_days"):
        assert decide(status(**{key: [DAY]})) is None


@pytest.mark.parametrize("bad", [None, {}, {"day": DAY}, status(error="letter progress unread"), status(day=None),
                                 status(day="soon"), status(refused_days=None)])
def test_an_answer_that_is_not_a_clean_read_offers_nothing(bad):
    assert decide(bad) is None


def test_a_no_that_hub_never_stored_is_still_a_no():
    """Prime's own record of ended concerns holds the id, and the id depends only on the letter's date."""
    assert decide(status(), known_ids={lc.concern_id_for(DAY)}) is None
    assert lc.concern_for(DAY, NOW).concern_id == lc.concern_id_for(DAY)


def test_the_offer_names_the_day_and_says_a_no_is_a_no():
    text = lc.concern_for(DAY, NOW).text
    assert DAY in text and "a no is a no" in text and len(text) <= 300


def test_today_is_never_offered_and_the_window_is_two_days():
    assert [lc.in_offer_window(d, NOW) for d in ("2026-12-19", "2026-12-20", "2026-12-21", "2026-12-22", "nope")] == [
        False, True, True, False, False]
    # 05:00Z is still the evening before in Denver.
    assert not lc.in_offer_window(DAY, datetime(2026, 12, 22, 5, 0, tzinfo=timezone.utc))


def drop(concern, move=None):
    return NS(concerns=NS(drop=[NS(concern_id=concern.concern_id)]), move=move)


def test_only_a_drop_without_a_yes_is_a_refusal():
    c = lc.concern_for(DAY, NOW)
    state = NS(concerns=[c], waiting=[])
    assert lc.refusal_from_answer(state, NS(open=[], done=[]), drop(c)) == DAY
    assert lc.refusal_from_answer(state, NS(open=[], done=[]), NS(concerns=NS(drop=[]), move=None)) is None
    assert lc.refusal_from_answer(state, NS(open=[], done=[]), drop(c, NS(kind="take_on", concern_id=c.concern_id))) is None
    assert lc.refusal_from_answer(state, NS(open=[NS(concern_id=c.concern_id)], done=[]), drop(c)) is None
    # Its turn is over: dropping the concern then is tidying up, not a no.
    assert lc.refusal_from_answer(state, NS(open=[], done=[NS(concern_id=c.concern_id)]), drop(c)) is None


# --- the evidence gate ---


def receipt(part, *, chars=None, day=DAY, errors=0, kind="dig", args=None):
    url = f"python -P -m orion.dig {args or f'day-letter {day} {part}'}"
    row = {"url": url, "kind": kind, "tool_name": "Bash", "content_chars": 0, "result_error_lines": errors}
    return row if chars is None else {**row, "result_chars": chars}


def whole():
    return [receipt(k, chars=n) for k, n in enumerate(LENGTHS, start=1)]


def test_every_part_received_whole_counts():
    assert lc.parts_read(whole(), DAY, LENGTHS) == [1, 2, 3]


@pytest.mark.parametrize("rows", [
    whole()[:2],                                             # missing
    [*whole()[:2], receipt(9, chars=5000)],                  # a wrong part
    [*whole()[:2], receipt(3, chars=299)],                   # cut by one character
    [*whole()[:2], receipt(3)],                              # no result_chars: an older governor, or a shared call
    [*whole()[:2], receipt(3, chars=300, day="2026-12-20")],  # another day's letter
    [*whole()[:2], receipt(3, chars=300, kind="self_model")],
    [*whole()[:2], receipt(3, chars=300, args=f"day-letter {DAY} 3 extra")],
    [*whole()[:2], receipt(3, chars=300, args=f"--dig x day-letter {DAY} 3")],
])
def test_a_part_that_did_not_come_back_whole_fails_nothing_to_fix_closed(rows):
    read = lc.parts_read(rows, DAY, LENGTHS)
    assert read == [1, 2]
    verdict = lc.judge(lc.read_reply("NOTHING_TO_FIX: all quiet"), parts=3, read=read)
    assert verdict["kind"] == "unclear" and "2 of 3" in verdict["reason"]
    assert lc.close_from_detail(lc.delivery_detail(verdict)) == {"outcome": "not_carried", "produced": False}


def test_a_letter_that_quotes_an_error_line_still_counts_as_read():
    """The harness counts lines that look like an error. In a letter about bugs that line is the letter's own."""
    assert lc.parts_read([*whole()[:2], receipt(3, chars=300, errors=1)], DAY, LENGTHS) == [1, 2, 3]


def test_an_answer_is_sent_again_for_three_days_longer_than_an_offer():
    first_too_late = datetime(2026, 12, 24, 8, tzinfo=timezone.utc)  # 01:00 in Denver, three days after the letter's day
    day = "2026-12-21"
    assert not lc.worth_storing("offered", day, first_too_late) and lc.worth_storing("refused", day, first_too_late)
    # Offered late on the 23rd, taken on the 24th, ended on the 25th: the end is still worth storing on the 26th.
    assert lc.worth_storing("never_ran", day, first_too_late + timedelta(days=2))
    assert not lc.worth_storing("refused", day, first_too_late + timedelta(days=3))


def test_the_command_the_turn_is_told_to_run_is_the_one_that_counts():
    command = lc.dig_command(DAY, 1)
    assert is_sole_dig_command(command)
    assert lc.parts_read([{**receipt(1, chars=900), "url": command}], DAY, LENGTHS) == [1]


# --- the verdict ---


@pytest.mark.parametrize("last, kind", [
    (URL, "review"), (f"Pull request: {URL}", "review"),
    ("https://github.com/someone/else/pull/1", "unclear"),
    (f"BLOCKED: no rights to push, see {URL}", "blocked"),
    ("NOTHING_TO_FIX: the one bug it names is fixed", "nothing_to_fix"),
    ("NOTHING_TO_FIX:", "unclear"), ("BLOCKED:", "unclear"), ("I looked around.", "unclear"), ("", "unclear")])
def test_only_the_last_line_decides(last, kind):
    assert lc.read_reply(f"BLOCKED: an earlier line\n{URL}\nwork\n{last}\n\n" if last else "")["kind"] == kind


def pull(**kw):
    return {"user": {"login": lc.ORION_GITHUB_LOGIN}, "created_at": (NOW + timedelta(hours=1)).isoformat(), **kw}


@pytest.mark.parametrize("record, words", [
    (pull(), None), (pull(state="closed", draft=True), None), (pull(created_at=NOW.isoformat()), None),
    (None, "no pull request"), (pull(user={"login": "junebug-junie"}), "not opened by Orion"), (pull(user=None), "not opened by Orion"),
    (pull(created_at=(NOW - timedelta(minutes=1)).isoformat()), "during this run"), (pull(created_at=None), "during this run")])
def test_only_a_pull_request_orion_opened_in_this_run_is_its_fix(record, words):
    said = lc.pull_not_from_run(record, ordered_at=NOW)
    assert said is None if words is None else words in said


def test_a_run_with_no_order_time_cannot_claim_a_pull_request():
    assert lc.pull_not_from_run(pull(), ordered_at=None)


def test_orions_github_user_is_the_one_their_turns_are_started_with():
    from orion.fcc import claude_spawn

    assert f"GitHub user ``{lc.ORION_GITHUB_LOGIN}``" in Path(claude_spawn.__file__).read_text()


def test_the_notes_are_told_apart_by_their_first_words():
    cases = {
        "review": ("pull request ", True, "carried"), "nothing_to_fix": ("nothing to fix: ", True, "carried"),
        "blocked": ("blocked: ", False, "carried"), "unclear": ("unclear: ", False, "not_carried")}
    for kind, (start, produced, outcome) in cases.items():
        detail = lc.delivery_detail({"kind": kind, "url": URL, "reason": "pull request later"})
        assert detail.startswith(start)
        assert lc.close_from_detail(detail) == {"outcome": outcome, "produced": produced}


def test_a_run_that_never_got_a_gpu_says_why_and_one_that_did_is_not_never_ran():
    held = {"event": "run.economy_held", "detail": {"reason": "outbid", "binding_constraint": "agent"}}
    assert "outbid" in lc.never_ran_reason([held])
    assert lc.never_ran_reason([held, {"event": "run.waiting_resource", "detail": {}}]) == "queued at the pool"
    assert lc.never_ran_reason([]) == "no record of the run"
    assert lc.never_ran_reason([held, {"event": "run.resource_granted"}]) is None


# --- what Hub remembers ---


def test_progress_survives_a_round_trip_and_an_ended_letter_does_not_go_back():
    p = lc.note(lc.empty_progress(), DAY, verdict="offered")
    p = lc.note(p, DAY, now_shown_id="shown-1", shown_event_ids=["a:1", "b:2"], shown_labels=["x", "y"])
    p = lc.note(p, DAY, verdict="taken", act_id="act_1")
    p = lc.progress_from_raw(lc.dump_progress(p).encode())
    assert p["offered_days"] == p["taken_days"] == [DAY]
    card = lc.card_of(p, DAY)
    assert (card["state"], card["now_shown_id"], card["shown_event_ids"]) == ("taken", "shown-1", ["a:1", "b:2"])
    p = lc.note(lc.note(p, DAY, verdict="review", pr=URL), DAY, verdict="taken")
    assert lc.card_of(p, DAY)["state"] == "review"
    assert lc.progress_from_raw("not json") == lc.empty_progress()


def test_only_shown_experiences_can_be_cited():
    assert lc.cited("because [experience:a:1] and [experience:zz:9] and [experience:a:1]", ["a:1", "b:2"]) == ["a:1"]


def test_the_payload_keeps_the_counts_that_tell_an_empty_inspection_from_a_fix():
    body = lc.payload(day=DAY, verdict="nothing_to_fix", facts={
        "note_md_chars": 21097, "carry_forward_chars": 10, "letter_parts": 6, "letter_parts_read": 6, "reason": "quiet",
        "note_md": "the letter"})
    assert body == {"day": DAY, "verdict": "nothing_to_fix", "note_md_chars": 21097, "carry_forward_chars": 10,
                    "letter_parts": 6, "letter_parts_read": 6, "reason": "quiet"}


# --- the adapter ---


def row(**kw):
    return {"letter_date": DAY, "run_id": "orion-day-x", "note_md": "invented words. " * 900,
            "carry_forward_md": "- the gate thread", **kw}


def test_the_task_names_every_part_and_the_rules_and_not_the_letter():
    src = adapter.adapt(lc.event_ref(DAY), row(), why="I want to look", now=NOW)
    assert ADAPTERS[lc.PREFIX] is adapter_for(lc.event_ref(DAY)) is adapter
    assert (src.source, src.route, src.route_target) == ("letter_chore", "letter_chore_pr", DAY)
    assert src.horizon_at == NOW + timedelta(hours=24) and adapter.TIMEOUT_SEC == 7200
    parts = src.prompt.count("python -P -m orion.dig day-letter")
    assert parts == 4 and lc.dig_command(DAY, 4) in src.prompt
    for words in ("- the gate thread", "AT MOST ONE", "scripts/new_worktree.sh", "scripts/check_personal_terms.py",
                  "Never merge", "NOTHING_TO_FIX: <reason>", "BLOCKED: <reason>", "note_md_chars 14400"):
        assert words in src.prompt
    assert "invented words. invented words." not in src.prompt


def test_a_letter_that_was_not_written_is_no_order():
    assert "no written letter" in adapter.adapt(lc.event_ref(DAY), None, why="x", now=NOW)
    assert "no written letter" in adapter.adapt(lc.event_ref(DAY), row(note_md=" "), why="x", now=NOW)
    assert isinstance(adapter.adapt("letter_fix:someday", row(), why="x", now=NOW), str)


def test_the_largest_letter_still_fits_the_order_contract():
    src = adapter.adapt(lc.event_ref(DAY), row(note_md="w " * 30_000, carry_forward_md="c" * 9000), why="y" * 600, now=NOW)
    block = lc.now_block(["k:" + "i" * 200] * 3, ["l" * 300] * 3)
    assert len(src.prompt) + len(block) < 19_000


def test_the_experience_row_round_trips_and_a_bad_one_is_logged(caplog):
    from orion.temporal_self.sources import ADAPTERS as SOURCES

    read = SOURCES["letter_chore"]
    raw = {"event_id": lc.event_id(DAY, "refused"), "occurred_at": NOW,
           "payload_json": json.dumps(lc.payload(day=DAY, verdict="refused", facts={"concern_id": "c" * 16}))}
    event = read(raw)
    assert (event.event_id, event.source_kind, event.verdict) == (raw["event_id"], "letter_chore", "refused")
    with caplog.at_level("WARNING"):
        assert read({**raw, "event_id": "letter_chore:2026-12-20:refused"}) is None
        assert read({**raw, "payload_json": {"day": DAY, "verdict": "won"}}) is None
    assert sum("letter_chore_row_dropped" in r.getMessage() for r in caplog.records) == 2
