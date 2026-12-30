"""Orion sets what they are shown at the start of their own runs (orion/curiosity/shown.py, issue #3291).

What must hold: with no choice both prompts are the usual ones; with a choice exactly the named sections change; what is
Juniper's, promises, corrections, a consult result, a focus and the beliefs stay. All text here is made up."""
from __future__ import annotations

import importlib
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.curiosity import shown as S
from orion.schemas.temporal_self import NOW_MAX_ITEMS
from orion.curiosity.answer_check import StoredCheck
from orion.curiosity.focus import FocusRow
from orion.curiosity.kickoff_prompt import build_kickoff_prompt
from orion.curiosity.now_section import HEADER as NOW_HEADER, parse_now
from orion.curiosity.self_inquiry_prompt import PreviousLivedAnswer, build_self_inquiry_prompt
from orion.curiosity.self_question_pool import load_seed_questions
from orion.curiosity.study_material import StudyMaterial
from orion.curiosity.worldview import Prior, RecentRun, TurnOutcome, WorldviewSnapshot
from orion.orion_day.corrections import CORRECTIONS_HEADER

T = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
RUN = "aabbccddeeff"
FOLLOW_UP = "Next run: read the made-up table (2), then ask what the made-up words leave out. " + "made-up detail " * 30 + "end of the made-up note."
NOTE = "Two made-up things are settled. (1) The first is closed. (2) The second is closed too. " + FOLLOW_UP
ANSWER = "made-up answer " * 60
NOTES = ("previous_answer", "continue_note", "last_runs")
NOTES_OFF, FEED_OFF = {sid: "off" for sid in NOTES if sid != "continue_note"}, {"feed": "off"}     # the note is never off
NOTES_SHORT = {sid: "short" for sid in NOTES}
LIVED = next(q for q in load_seed_questions() if q.family == "lived" and not S.untouched_question(q.question_id))
NOW = parse_now({"shown_id": "s1", "reader_organ": "curiosity", "reader_run_ref": RUN, "since": T.isoformat(), "as_of": T.isoformat(),
                 "candidates": 1, "items": [{"event_id": "visual_run:p1", "organ": "painting", "source_kind": "visual_run",
                                             "label": "made-up painting", "occurred_at": T.isoformat(), "salience": 0.9,
                                             "surprise_nats": None, "related_refs": []}]})


def _view() -> WorldviewSnapshot:
    prior = Prior(prior_id="p1", claim="made-up belief", confidence=0.5, status="open", times_tested=0)
    return WorldviewSnapshot(live_priors=[prior], live_total=1, recent_runs=[RecentRun(f"r{i}", [f"made-up claim {i}"]) for i in range(5)],
                             continuation=TurnOutcome("r0", True, NOTE, False, ""))


def _shown(levels: dict[str, str]) -> S.RunShown:
    return S.run_shown({k: S.Choice(k, v, T, "made-up reason") for k, v in levels.items()}, {})


def _kickoff(shown=None, **over) -> str:
    now = None if shown is not None and shown.level("now") == S.OFF else NOW
    return build_kickoff_prompt(StudyMaterial(generated_at=T), **{"view": _view(), "run_id": RUN, "now": now, "shown": shown, **over})


def _self(shown=None, **over) -> str:
    now = None if shown is not None and shown.level("now") == S.OFF else NOW
    kw = {"view": _view(), "run_id": RUN, "now": now, "question": LIVED, "shown": shown,
          "previous_lived": PreviousLivedAnswer(content=ANSWER, evidence=["made-up cite"], run_id="bbccddeeff00")}
    return build_self_inquiry_prompt(**{**kw, **over})


def _without(text: str, shown: S.RunShown, line: str = "investigate", graph: bool = True) -> str:
    """The prompt with part A cut out: what is left must be the usual prompt but for the named sections."""
    block = "\n".join(shown.section(line, graph=graph)) + "\n"
    assert text.count(block) == 1
    return text.replace(block, "")


# --- the settings file ----------------------------------------------------------------------------


def test_every_section_names_a_function_that_exists():
    for ref in S.load_settings().sections.values():
        path, _, name = ref.at.partition(":")
        assert callable(getattr(importlib.import_module(path[:-3].replace("/", ".")), name)), ref


def test_the_settings_their_levels_and_what_is_never_one():
    s = S.load_settings()
    assert {k: v.sections for k, v in s.settings.items()} == {
        "previous_answer": ("previous_lived",), "continue_note": ("continuation",), "last_runs": ("thread",), "feed": ("now",)}
    assert {k: v.levels for k, v in s.settings.items()} == {     # more only where there is more to give
        "previous_answer": ("normal", "more", "short", "off"), "continue_note": ("normal", "short"),
        "last_runs": ("normal", "more", "short", "off"), "feed": ("normal", "short", "off")}
    stay = " ".join(s.always_stay)
    for word in ("Juniper", "note a run leaves for the next one", "promises", "corrections", "consult", "focus", "beliefs"):
        assert word in stay, word
    assert set(s.untouched_questions) == {"self.now", "anatomy.as_one", "anatomy.made_of"}
    assert "that warning is gone too" in " ".join(t.text for t in s.settings["last_runs"].text["off"])
    for way in ("Prime block", "situation block", "My day so far"):
        assert way in " ".join(t.text for t in s.settings["feed"].text["off"])


def test_a_settings_file_with_an_unknown_or_shared_section_is_refused():
    body = {"label": "x", "short": ["s"], "off": ["o"], "card": {"short": "s", "off": "o"}}
    base = {"sections": {"a": {"at": "f:g", "runs": ["investigate"]}}, "since": {"run_hours": 1, "before_days": 1, "own_days": 1}}
    assert S.parse_settings({**base, "settings": {"one": {**body, "sections": ["a"]}}}).settings["one"].levels == ("normal", "short", "off")
    for settings in ({"one": {**body, "sections": ["zz"]}}, {"one": {**body, "sections": ["a"]}, "two": {**body, "sections": ["a"]}},
                     {"one": {**body, "sections": ["a"], "limits": {"n": 0}}}, {"Bad id": {**body, "sections": ["a"]}},
                     {"one": {**body, "sections": ["a"], "more": ["a level its card does not have"]}},
                     {"one": {**body, "sections": ["a"], "off": [{"only": "sometimes", "say": "x"}]}}):
        with pytest.raises(ValueError):
            S.parse_settings({**base, "settings": settings})


# --- the prompts ----------------------------------------------------------------------------------


def test_nothing_ever_changed_is_the_usual_prompt_byte_for_byte():
    assert S.run_shown({}, {}) is None and S.section_lines({}, {}, line="investigate", graph=True) == [] and S.stance_line({}) == ""
    assert _kickoff(None) == build_kickoff_prompt(StudyMaterial(generated_at=T), view=_view(), run_id=RUN, now=NOW)
    assert S.HEADER not in _kickoff(None) and S.HEADER not in _self(None)
    view = _view()
    assert S.shown_view(view, None) is view


def test_everything_off_takes_out_exactly_the_list_of_runs_and_never_the_note():
    shown, usual = _shown(NOTES_OFF), _kickoff(None)
    text = _without(_kickoff(shown), shown)
    assert text == _kickoff(None, view=replace(_view(), recent_runs=[]))
    assert "WHERE YOU LEFT OFF" in text and NOTE in text
    assert "made-up claim 0" in usual and "made-up claim 0" not in text
    assert NOW_HEADER in text and "made-up belief" in text


def test_feed_off_takes_out_exactly_the_feed():
    shown = _shown(FEED_OFF)
    assert _without(_kickoff(shown), shown) == _kickoff(None, now=None)
    assert _without(_self(shown), shown, "self_inquiry") == _self(None, now=None)
    assert "WHERE YOU LEFT OFF" in _kickoff(shown) and NOW_HEADER not in _kickoff(shown)


def test_a_self_inquiry_run_with_notes_off_names_the_answer_it_does_not_show():
    text = _self(_shown(NOTES_OFF))
    assert "made-up answer" not in text and NOTE in text
    assert "You have answered this question before (run bbccddeeff00). That answer is not shown" in text
    assert "You have not written" not in text and LIVED.text in text and NOW_HEADER in text
    # an answer nobody could read, and one never written, say what they said before
    for previous in (None, PreviousLivedAnswer(content="", evidence=[], unreadable=True)):
        shown = _shown(NOTES_OFF)
        assert _without(_self(shown, previous_lived=previous), shown, "self_inquiry") == _self(
            None, previous_lived=previous, view=replace(_view(), recent_runs=[]))


def test_checks_left_on_an_answer_stay_when_the_answer_is_not_shown():
    check = StoredCheck(claim="made-up claim to check", query="SELECT 1", holds_text="= 1", run_id="000000000001")
    prev = PreviousLivedAnswer(content=ANSWER, evidence=[], run_id="bbccddeeff00", checks=(check,))
    text = _self(_shown(NOTES_OFF), previous_lived=prev)
    assert "made-up claim to check" in text and "not the last one" in text and "not the one above" not in text
    assert "not the one above" in _self(None, previous_lived=prev)


def test_short_cuts_to_the_lengths_in_the_file():
    kick, own = _kickoff(_shown(NOTES_SHORT)), _self(_shown(NOTES_SHORT))
    assert FOLLOW_UP in kick and FOLLOW_UP in own and "Two made-up things are settled" not in kick + own
    assert "made-up claim 1" in kick and "made-up claim 2" not in kick
    assert ANSWER.strip() not in own and "Cut short, because you set previous_answer to short" in own
    small = PreviousLivedAnswer(content="made-up small answer", evidence=[])
    assert "Cut short" not in _self(_shown(NOTES_SHORT), previous_lived=small)


def test_what_can_never_be_left_out_is_still_there_with_everything_off():
    from orion.orion_day.tests.test_corrections import _offered

    shown = _shown({**NOTES_OFF, **FEED_OFF})
    kw = {"focus": FocusRow(focus_id="f1", question="made-up queued focus", why="made up", origin="juniper", status="taken", created_at=T,
                            expires_at=T, offered_at=T, offered_run_id=RUN),
          "juniper_answers": [{"ask_id": "a1", "question": "made-up question?", "status": "answered", "answer": "made-up answer from her"}],
          "juniper_cards": [{"ask_id": "curiosity-question-1", "status": "answered", "created_at": T, "question": "", "answer": ""}],
          "consult_outcomes": [{"consult_id": "c1", "ending": "answered", "answer": "made-up consult result"}],
          "corrections": _offered(), "today_fact": "made-up today line", "personality_cue": "made-up cue", "ask_juniper_enabled": True}
    text = _kickoff(shown, **kw)
    for keep in ("made-up belief", "made-up queued focus", "made-up today line", "made-up cue", "made-up answer from her",
                 "curiosity-question-1", "made-up consult result", CORRECTIONS_HEADER):
        assert keep in text, keep
    # and nothing else moved: it is the usual prompt of a run with no list of runs and no feed
    assert _without(text, shown) == _kickoff(None, **kw, now=None, view=replace(_view(), recent_runs=[]))


def test_a_question_in_the_running_trial_is_refused():
    q = next(q for q in load_seed_questions() if q.question_id == "anatomy.as_one")
    for question in (q, None):                         # no question at all is the body question
        with pytest.raises(ValueError, match="never changed"):
            _self(_shown(FEED_OFF), question=question)


def test_which_questions_are_never_changed():
    assert all(S.untouched_question(q) for q in ("self.now", "anatomy.as_one", "anatomy.made_of"))
    assert S.untouched_question("showing.chat")
    assert any(S.untouched_question(q.question_id) for q in load_seed_questions() if "voice" in q.question_id)
    assert not S.untouched_question(None) and not S.untouched_question(LIVED.question_id)


def test_every_sentence_is_said_only_where_it_is_true():
    shown = _shown(NOTES_OFF)
    kick, own = _kickoff(shown), _self(shown)
    assert "repeating yourself" in kick and "repeating yourself" not in own     # only a curiosity run has that list
    assert "If you answered this run's question before" in own and "If you answered this run's question before" not in kick
    assert "The answers you wrote are still in your graph" in kick and "The answers you wrote are still in your graph" in own
    unread = WorldviewSnapshot(unavailable_reason="made up")
    for over in ({"graph_enabled": False}, {"view": unread}):
        for text in (_kickoff(shown, **over), _self(shown, **over)):
            assert S.HEADER in text and "still in your graph" not in text


def test_a_missing_reason_is_not_told_as_none_given():
    off = "\n".join(S.run_shown({"feed": S.Choice("feed", "off", T)}, {}).section("investigate", graph=True))
    assert "Your reason has not reached the table." in off and "You gave no reason" not in off


# --- the note always stays, and short keeps the follow-up -----------------------------------------


def test_short_never_cuts_the_follow_up_of_a_note():
    # made-up notes in the shapes Orion's real ones have
    assert S.follow_up(NOTE) == FOLLOW_UP                       # its end is far past any cut by length
    assert S.follow_up("A is closed; next step: does B hold. Then C.") == "next step: does B hold. Then C."
    assert S.follow_up("A is closed.\nNext: B. Also open: C.") == "Next: B. Also open: C."
    for marked in ("Next: B.", "- Next: B", "(2) Next run: B", "**Next**: B", "**Next:** B", '"Next:" B'):
        assert S.follow_up(marked) == marked and S.follow_up("A is closed. " + marked) == marked, marked
    for whole in ("Two open ends. (1) who writes A. (2) whether B is read at all.", "Still open: what I read next to A.", "", "A " * 400,
                  "Pull the heat, that is the follow-up. Next to orion:made_up the log is settled.", "Pull that. Next at 14:30 it runs.",
                  "A is closed; still open and next: read B. Next: C.",
                  "Follow the heat first. Next to that, the log is settled.", "Pull that thread again. Next time do not read B."):
        assert S.follow_up(whole) == whole, whole               # no such sentence: whole, never a guess


def test_the_whole_note_is_shown_when_it_names_no_follow_up():
    view = replace(_view(), continuation=TurnOutcome("r0", True, "made-up open end " * 60, False, ""))
    shown = _shown({"continue_note": "short"})
    assert _without(_kickoff(shown, view=view), shown) == _kickoff(None, view=view)


def test_a_stored_off_for_the_note_counts_for_nothing():
    assert S.choices_in_force([_row(1, "continue_note", "off")]) == {}


# --- an end date ----------------------------------------------------------------------------------
END = datetime(2027, 1, 21, 7, tzinfo=timezone.utc)      # --until 2027-01-20: when that day is over in Denver
END_TEXT = "the end of 2027-01-20 in Denver (2027-01-21 00:00 there, 2027-01-21 07:00 UTC)"


def test_an_end_date_is_a_last_day_in_denver_and_nothing_else_is_one():
    assert S.end_of("2027-01-20") == END
    for bad in ("2027-1-20", "2027-02-30", "9999-12-31", "20 January", "", "2027-01-20T10:00", None):
        with pytest.raises(ValueError):
            S.end_of(bad)


def test_a_choice_ends_by_itself_for_the_prompt_and_the_stance_line_alike():
    rows = [{**_row(1, "feed", "off"), "until_at": END}, _row(2, "last_runs", "short")]
    before = S.choices_in_force(rows, now=END - timedelta(seconds=1))
    assert before["feed"].level == "off" and before["feed"].until == END
    assert f"off since 2026-12-30 12:01Z, until {END_TEXT}." in "\n".join(S.run_shown(before, {}).section("investigate", graph=True))
    assert f"off since 2026-12-30, until {END_TEXT}" in S.stance_line(before)
    after = S.choices_in_force(rows, now=END)
    shown = S.run_shown(after, {})
    assert after["feed"] == S.Choice("feed", "normal", END, "made up", None, "off") and shown.levels == {"last_runs": "short"}
    assert f'normal since 2027-01-21 07:00Z. off reached the end date you gave: {END_TEXT}. Your reason for it: "made up"' in "\n".join(
        shown.section("investigate", graph=True))
    assert "feed" not in S.stance_line(after) and "last runs: short" in S.stance_line(after)
    assert after["last_runs"].until is None                     # no date: it stands
    only = S.run_shown(S.choices_in_force(rows[:1], now=END), {})
    assert _without(_kickoff(only), only) == _kickoff(None)


def test_the_newest_word_on_the_end_date_holds_and_a_choice_after_the_end_is_a_new_one():
    first = {**_row(1, "feed", "off"), "until_at": END}
    stands = S.choices_in_force([first, _row(2, "feed", "off", None)], now=END + timedelta(days=9))["feed"]
    assert stands == S.Choice("feed", "off", T + timedelta(minutes=1), "made up")
    late = END + timedelta(days=1)
    again = S.choices_in_force([first, _row(0, "feed", "off", "made up, later", late)], now=END + timedelta(days=9))["feed"]
    assert again == S.Choice("feed", "off", late, "made up, later")
    undone = S.choices_in_force([first, _row(0, "feed", "normal", None, late)], now=END + timedelta(days=9))["feed"]
    assert undone.ended == "off" and undone.since == END        # it was normal already


# --- choices --------------------------------------------------------------------------------------


def _row(i, setting, level, why="made up", at=T):
    return {"choice_id": f"act:{i}", "setting": setting, "level": level, "why": why, "set_at": at + timedelta(minutes=i)}


def test_the_newest_choice_holds_and_since_is_when_the_level_began():
    rows = [_row(3, "feed", "off", "made up, again"), _row(1, "feed", "short"), _row(2, "feed", "off", None), _row(4, "nope", "off"), _row(5, "feed", "loud")]
    got = S.choices_in_force(rows)
    assert list(got) == ["feed"] and got["feed"] == S.Choice("feed", "off", T + timedelta(minutes=2), "made up, again")


def test_back_to_normal_still_says_what_was_set_and_normal_from_the_start_says_nothing():
    assert S.choices_in_force([_row(1, "feed", "normal")]) == {}
    back = S.choices_in_force([_row(1, "feed", "off"), _row(2, "feed", "normal", None)])
    shown = S.run_shown(back, {})
    assert shown.levels == {} and shown.level("now") == S.NORMAL and S.stance_line(back) == ""
    text = "\n".join(shown.section("investigate", graph=True))
    assert "normal since 2026-12-30 12:02Z. You gave no reason." in text and "not read" not in text


def test_an_act_becomes_a_row_and_a_strange_act_does_not():
    act = {"act_id": "act_1", "object_ref": "shown:feed", "test_before": "shown:off", "outcome_note": "shown feed off: made-up: words",
           "session_id": "c1", "set_at": T}
    assert S.choice_from_act(act) == ("act:act_1", "feed", "off", "made-up: words", "act_1", "c1", T, None)
    assert S.choice_from_act({**act, "test_before": "shown:off until:2027-01-20"})[1:8:6] == ("feed", END)
    assert S.choice_from_act({**act, "outcome_note": None})[3] is None
    for bad in ({"object_ref": "watch:feed"}, {"test_before": "shown:loud"}, {"test_before": "shown:off until:soon"}, {"test_before": "shown:off until:2027-02-30"}, {"object_ref": "shown:a'; b"}, {"set_at": None}, {"act_id": None}):
        assert S.choice_from_act({**act, **bad}) is None, bad


def test_the_stance_line_is_one_line_and_names_no_test():
    line = S.stance_line({"feed": S.Choice("feed", "off", T, "made-up reason")})
    assert line == 'the feed of what the other organs lived: off since 2026-12-30 (their reason: "made-up reason")'
    more = S.stance_line({"previous_answer": S.Choice("previous_answer", "more", T, "made-up reason")})
    assert more == 'their earlier answer to the same question: more since 2026-12-30 (their reason: "made-up reason")'
    s = S.load_settings()
    everything = " ".join([*_shown({**NOTES_OFF, **FEED_OFF}).section("investigate", graph=True), line,
                           *(t.text for v in s.settings.values() for x in v.text.values() for t in x)])
    for word in ("trial", "experiment", "test", "arm", "hidden", "at random"):
        assert word not in everything.lower().split(), word


# --- what happened since --------------------------------------------------------------------------


def _scored(side, n, novelty, line="investigate", ref="self_question:lived.care", nearest="other", held=None):
    held = held or ("changed" if side == "after" else "at_normal")
    spread = (-0.04, 0.04)                             # about the live spread of a finding's novelty
    return [{"side": side, "line": line, "held": held, "recorded": 1, "question_ref": ref, "nearest": nearest,
             "novelty": None if novelty is None else novelty + spread[i % 2]} for i in range(n)]


def test_the_numbers_come_with_what_they_are_out_of_and_settle_nothing():
    rows = (_scored("after", 10, 0.4, nearest="own_recent") + _scored("after", 22, 0.4) + _scored("after", 6, 0.4, held="unchanged")
            + _scored("after", 2, 0.4, nearest=None) + [{**_scored("after", 1, None)[0], "recorded": 0, "nearest": None}]
            + _scored("before", 35, 0.6, nearest="own_recent") + _scored("before", 14, 0.6) + _scored("before", 1, None, nearest=None))
    lines = S.what_happened_since(rows)
    assert lines == [
        "Since then: 41 curiosity runs began with it in force. It changed something in 35 of them.",
        "Runs with a finding record: 40 since, and 50 in the 30 days before, with this at normal.",
        "Nearest earlier writing was an own finding or answer from the 14 days before the run: 10 of 38 since, 35 of 49 before. Going on with a "
        "question on purpose counts here the same as repeating it, so a rise or a fall settles nothing either way.",
        "Novelty, 0 to 1 (how far a finding is from all earlier writing that is stored): average 0.400, spread 0.041, over 40 runs since; "
        "average 0.599, spread 0.040, over 49 runs before. Here too, a rise or a fall settles nothing either way.",
        "Left out: 1 since with no finding record (not finished, or none was written); 2 since and 1 before with no nearest writing stored.",
        "Before and after does not show the cause: other things changed too."]
    # each number has that sentence beside it, however far apart the two sides are, and nothing says which way is good
    far = " ".join(S.what_happened_since(_scored("after", 90, 0.1, nearest="own_recent") + _scored("before", 90, 0.9)))
    assert far.count("settles nothing either way") == 2
    for word in ("better", "worse", "improved", "helped", "significant", "standard error", "too close", "difference"):
        assert word not in (" ".join(lines) + far).lower(), word


def test_a_few_runs_are_counts_without_a_spread():
    text = " ".join(S.what_happened_since(_scored("after", 1, 0.4) + _scored("before", 3, None)))
    assert "1 curiosity run began with it in force." in text and "0 of 1 since, 0 of 3 before" in text
    assert "1 score since (0.360); 0 scores before." in text and "average" not in text
    assert S.what_happened_since(_scored("before", 60, 0.6)) == ["Since then: no run has started with it yet."]


def test_no_word_for_a_run_in_the_read_has_two_meanings_or_is_printed():
    sql = S.since_sql(S.Choice("feed", "off", T, "x"))
    before = sql[sql.index("SELECT 'before'"):sql.index("SELECT runs.side")]
    after = sql[sql.index("SELECT 'after'"):sql.index("SELECT 'before'")]
    assert "'at_normal'" in before and "'at_normal'" not in after and "'changed'" in after and "changed'" not in before
    rows = _scored("after", 3, 0.4) + _scored("after", 3, 0.4, held="unchanged") + _scored("before", 3, 0.4)
    rows += [r for how in ("earlier", "late", "unread", "no_record") for r in _scored("after", 1, 0.4, held=how)] + _scored("before", 1, 0.4, held="no_record")
    text = " ".join(S.what_happened_since(rows))
    for word in ("applied", "unchanged", "at_normal", "as_usual", "no_record", "own_recent"):
        assert word not in text, word


def test_how_long_a_run_can_take_is_in_the_file_and_the_outcomes_have_one_name():
    raw = _raw()
    raw["since"]["run_hours"] = 11
    assert "interval '11 hours'" in S.since_sql(S.Choice("feed", "off", T), S.parse_settings(raw))
    raw["since"]["run_hours"] = 0
    with pytest.raises(ValueError, match="below 1"):
        S.parse_settings(raw)
    # Orion's reads and Hub's both go through the view that a later redaction would change
    text = Path(S.__file__).read_text(encoding="utf-8")
    assert text.count("orion_scope.curiosity_run_outcomes") == text.count("curiosity_run_outcomes") == 1


def test_each_kind_of_run_is_counted_on_its_own():
    text = "\n".join(S.what_happened_since(_scored("after", 2, 0.4) + _scored("after", 3, 0.4, "self_inquiry", nearest="own_recent")))
    assert "2 curiosity runs" in text and "0 of 2 since" in text and "3 self-inquiry runs" in text and "3 of 3 since" in text


def test_the_same_questions_are_left_out_on_both_sides():
    rows = _scored("after", 10, 0.4, "self_inquiry") + _scored("before", 10, 0.1, "self_inquiry", "self_question:anatomy.made_of")
    rows += _scored("before", 3, 0.1, "self_inquiry", None) + _scored("after", 1, 0.4, "self_inquiry", None)       # a naming sitting names no question
    text = " ".join(S.what_happened_since(rows))
    assert "0 of 10 since, 0 of 0 before" in text and "10 since, and 0 in the 30 days before" in text
    assert "1 since and 13 before whose question is never changed or not stored" in text
    # a trial's sitting never has a row, so it comes as no_record: left out and counted, and never as a missing finding record
    text = " ".join(S.what_happened_since(rows + _scored("after", 4, 0.4, "self_inquiry", "self_question:self.now", held="no_record")))
    assert "5 since and 13 before whose question is never changed" in text and "with no finding record" not in text and "no record either way" not in text


def test_in_force_is_never_told_as_changed_and_the_rest_is_said_with_its_reason():
    def held(how, n, **kw):
        return _scored("after", n, 0.9, nearest="own_recent", held=how, **kw)

    assert "2 still had an earlier choice for this, not this one" in " ".join(S.what_happened_since(held("earlier", 2)))
    gaps = held("no_record", 3) + held("unread", 2) + held("late", 1)
    lines = S.what_happened_since(gaps)
    assert lines[0] == "Since then: no curiosity run is known to have had it in force."
    assert "3 finished with no record either way" in lines[1] and "2 started while Hub could not read" in lines[1]
    assert "1 started before Hub had it" in lines[1]
    old = _scored("before", 2, 0.9, held="no_record")
    text = " ".join(S.what_happened_since(gaps + old + _scored("after", 30, 0.4) + _scored("before", 30, 0.6)))
    assert "30 curiosity runs began with it in force" in text and "0 of 30 since, 0 of 30 before" in text      # the gaps are in no count
    assert "in no count here" in text and "2 before that can have started while an earlier choice was in force, with no record of it" in text
    assert "changed something in 0 of them" in S.what_happened_since(held("unchanged", 1))[0]
    # one whose question is not stored is not known, and is never told as "no run has started"
    assert "1 finished with no record" in " ".join(S.what_happened_since(held("no_record", 1, line="self_inquiry", ref=None)))
    # a trial's sitting with no record is not a gap: no choice could change it
    assert S.what_happened_since(held("no_record", 2, line="self_inquiry", ref="self_question:anatomy.made_of")) == [
        "Since then: no run has started with it yet."]


# --- what always stays, and a choice that is not in force -----------------------------------------


def _raw():
    import yaml

    return yaml.safe_load(S.SETTINGS_PATH.read_text(encoding="utf-8"))


def test_a_setting_that_names_something_that_always_stays_is_refused():
    kept = [(at, item.get("may_be", [])) for item in _raw()["always_stay"] for at in item["at"]]
    assert len(kept) >= 8
    for at, may in kept:
        path, _, name = at.partition(":")
        assert callable(getattr(importlib.import_module(path[:-3].replace("/", ".")), name)), at
        for level in ("more", "short", "off"):
            raw = _raw()
            raw["sections"]["x"] = {"at": at, "runs": ["investigate"]}
            raw["settings"]["x"] = {"label": "x", "sections": ["x"], level: ["x"], "card": {level: "x"}}
            if level in may:
                assert S.parse_settings(raw).settings["x"].levels == ("normal", level)
            else:
                with pytest.raises(ValueError, match="always stays"):
                    S.parse_settings(raw)
    raw = _raw()
    raw["always_stay"][0]["may_be"] = ["short", "off"]
    with pytest.raises(ValueError, match="never be off"):
        S.parse_settings(raw)


def test_a_run_whose_choice_is_not_in_force_says_so_and_is_otherwise_the_usual_one():
    choices = {"feed": S.Choice("feed", "off", T, "made-up reason", END), "last_runs": S.Choice("last_runs", "normal", T)}
    shown = S.RunShown(choices=choices, not_in_force="this is switched off in Hub")
    text = _kickoff(shown)
    assert "Your choice is not in force in this run: this is switched off in Hub. This run is as usual." in text
    assert 'you set it to off on 2026-12-30 12:00Z, until ' + END_TEXT + '. Your reason: "made-up reason"' in text and "(last_runs)" not in text
    assert _without(text, shown) == _kickoff(None) and _without(_self(shown), shown, "self_inquiry") == _self(None)


def test_what_the_run_got_is_stored_and_not_what_was_asked_for():
    shown = replace(_shown({"last_runs": "more", "feed": "short", "previous_answer": "short", "continue_note": "short"}), runs=None, outcomes={})
    got = shown.really_changed(view=_view(), now=NOW, feed_on=True, graph_enabled=True, previous=PreviousLivedAnswer(content=ANSWER, evidence=[]))
    # the longer list could not be read: the usual five, not eight
    assert got.delivered == {"last_runs": 5, "feed": 1, "previous_answer": 400, "continue_note": len(FOLLOW_UP)}
    long = PreviousLivedAnswer(content="A made-up sentence of an answer. " * 100, evidence=[])
    more = replace(_shown({"previous_answer": "more"}), outcomes={}).really_changed(view=_view(), now=NOW, feed_on=True, graph_enabled=True, previous=long)
    assert 1000 < more.delivered["previous_answer"] <= 1200     # the prompt fits an answer to its reading budget
    back = _shown({"feed": "short"}).fell_back("now").really_changed(view=_view(), now=NOW, feed_on=True, graph_enabled=True)
    assert back.levels == {} and back.delivered == {"feed": 1}
    off = _shown(FEED_OFF).really_changed(view=_view(), now=None, feed_on=True, graph_enabled=True)
    assert off.delivered == {"feed": 0}


def test_taking_away_much_and_taking_away_nothing_do_not_look_the_same():
    """Orion's review 3 of PR #6081: a removal left no trace of its size."""
    long = PreviousLivedAnswer(content="A made-up sentence of an answer. " * 100, evidence=[])

    def less(levels, *, view=_view(), now=NOW, previous=long):
        return _shown(levels).really_changed(view=view, now=now, feed_on=True, graph_enabled=True, previous=previous).left_out

    assert less({"last_runs": "off"}) == {"last_runs": 5} and less({"last_runs": "short"}) == {"last_runs": 3}
    assert less({"last_runs": "off"}, view=replace(_view(), recent_runs=[])) == {"last_runs": 0}
    whole = less({"previous_answer": "off"})["previous_answer"]
    assert 1000 < whole <= 1200 and less({"previous_answer": "short"}) == {"previous_answer": whole - 400}
    assert less({"previous_answer": "off"}, previous=None) == {"previous_answer": 0}
    # a feed that is off is not read, so nobody knows what was in it: never a zero
    assert less({"feed": "off"}, now=None) == {"feed": None}
    # the same for a feed that did not answer, and for a graph that could not be read
    assert less({"feed": "short"}, now=None) == {"feed": None}
    assert _shown({"last_runs": "off"}).really_changed(view=_view(), now=NOW, feed_on=True, graph_enabled=False).left_out == {"last_runs": None}
    # a usual run has a most, too: what that would have cut is not this choice's doing
    assert less({"feed": "short"}, now=NOW.model_copy(update={"dropped_by_total_cap": 500})) == {"feed": NOW_MAX_ITEMS - len(NOW.items)}
    assert _shown({"last_runs": "more"}).really_changed(view=_view(), now=NOW, feed_on=True, graph_enabled=True).left_out == {"last_runs": 0}


def test_a_run_with_no_score_reads_the_same_from_psql_as_from_hub():
    blank = {"side": "after", "line": "investigate", "held": "changed", "recorded": "0", "question_ref": "", "novelty": "", "nearest": ""}     # psql gives "" for NULL
    assert S.what_happened_since([blank]) == S.what_happened_since([{**blank, "recorded": 0, "question_ref": None, "novelty": None, "nearest": None}])


def _changed(levels, *, view=None, now=NOW, feed_on=True, graph=True, previous=None, **more):
    shown = replace(_shown(levels), **more)
    return shown.really_changed(view=view or _view(), now=now, feed_on=feed_on, graph_enabled=graph, previous=previous).levels


def test_only_what_really_changed_the_run_is_applied():
    plain = replace(_view(), continuation=TurnOutcome("r0", True, "made-up note with no label", False, ""))
    note, unread = {"continue_note": "short"}, WorldviewSnapshot(unavailable_reason="made up")
    assert _changed(note) == note
    assert _changed(note, view=plain) == _changed(note, view=unread) == _changed(note, graph=False) == _changed(note, view=WorldviewSnapshot()) == {}
    runs, two = {"last_runs": "short"}, replace(_view(), recent_runs=_view().recent_runs[:2])
    assert _changed(runs) == runs and _changed(runs, view=two) == {}
    assert _changed({"last_runs": "off"}, view=two) == {"last_runs": "off"} and _changed({"last_runs": "off"}, view=WorldviewSnapshot()) == {}
    longer = {"last_runs": "more"}
    assert _changed(longer) == {} and _changed(longer, runs=tuple(_view().recent_runs), outcomes={}) == longer
    cut = NOW.model_copy(update={"dropped_by_total_cap": 3})
    assert _changed({"feed": "short"}, now=cut) == {"feed": "short"}
    assert _changed({"feed": "short"}) == _changed({"feed": "short"}, now=None) == _changed(FEED_OFF, now=None, feed_on=False) == {}
    assert _changed(FEED_OFF, now=None) == FEED_OFF
    long, small = PreviousLivedAnswer(content=ANSWER, evidence=[]), PreviousLivedAnswer(content="made-up small answer", evidence=[])
    for level, previous, applied in (("short", long, True), ("short", small, False), ("off", small, True), ("off", None, False), ("more", small, False)):
        assert bool(_changed({"previous_answer": level}, previous=previous)) is applied, (level, previous)
    assert _changed({"previous_answer": "more"}, previous=small, outcomes={}) == {"previous_answer": "more"}


# --- more -----------------------------------------------------------------------------------------


STORED = {"run_id": "r0", "focus_question": None, "question_ref": "self_question:lived.care", "self_question": "made-up question?", "register": "phenomenal",
          "turn_ok": True, "n_tested": 2, "n_moved": 1, "n_formed": 0, "bet": "placed", "bet_result": "not_happened"}


def test_what_came_of_a_run_is_only_what_is_stored():
    assert S.run_outcome(STORED) == ("made-up question?", "2 beliefs tested, 1 moved, 0 new; its bet missed")
    assert S.run_outcome({"run_id": "r1"}) == (S.NO_QUESTION, S.NO_OUTCOME)
    assert S.run_outcome({"question_ref": "prior:p1", "turn_ok": False, "register": "no_finding"}) == (
        "none stored; it was about the belief p1", "the run failed; no finding")
    focus = {"focus_question": "made-up focus?", "turn_ok": True, "bet": "placed"}
    assert S.run_outcome({**focus, "focus_end": "explored"}) == ("made-up focus?", "no belief tested or changed; its bet is not settled")
    # offered is not looked into
    assert S.run_outcome(focus)[0] == "offered: made-up focus?"
    assert S.run_outcome({**focus, "focus_end": "set_aside:made up"})[0] == "offered and set aside: made-up focus?"
    assert S.run_outcome({**focus, "focus_end": "set_aside:x", "question_ref": "prior:p1"})[0] == (
        "none stored; it was about the belief p1 (offered and set aside: made-up focus?)")
    # not known is never told as nothing
    for reason in ("no_start_snapshot", "covered_while_looking_back"):
        assert S.run_outcome({"turn_ok": True, "unknown_reason": reason})[1] == "what it changed in your beliefs is not known"
    assert S.run_outcome({"turn_ok": True, "n_moved_untested": 1})[1] == "0 beliefs tested, 0 moved, 0 new, 1 changed without a test"
    assert S.run_outcome({"register": "operational", "bet": "no_bet"})[1] == S.NO_OUTCOME


def test_more_runs_lists_each_with_its_question_and_what_came_of_it():
    limits = S.load_settings().settings["last_runs"].limits
    runs = tuple(RecentRun(f"r{i}", [f"made-up claim {i}"]) for i in range(limits["more_runs"]))
    shown = replace(_shown({"last_runs": "more"}), runs=runs, outcomes={"r0": S.run_outcome(STORED)})
    text = _kickoff(shown)
    assert all(f"made-up claim {i}\n       question: " in text for i in range(8))
    assert "question: made-up question?\n       what came of it: 2 beliefs tested" in text
    assert text.count(f"question: {S.NO_QUESTION}\n       what came of it: {S.NO_OUTCOME}") == 7
    # what is left when those lines and part A are gone is the usual prompt of a run with that longer list
    plain = "\n".join(t for t in _without(text, shown).split("\n") if not t.startswith(("       question: ", "       what came of it: ")))
    assert plain == _kickoff(None, view=replace(_view(), recent_runs=list(runs)))


def test_more_that_could_not_be_read_says_so_and_shows_the_usual_list():
    shown = _shown({"last_runs": "more"})
    text = _kickoff(shown)
    assert "The longer list could not be read, so it has its usual length." in text and "What came of these runs could not be read." in text
    assert "made-up claim 4" in text and "what came of it:" not in text


def test_more_of_the_earlier_answer_adds_what_came_of_that_run_and_nothing_else():
    shown = replace(_shown({"previous_answer": "more"}), outcomes={"bbccddeeff00": S.run_outcome(STORED)})
    came = "  What came of that run: 2 beliefs tested, 1 moved, 0 new; its bet missed."
    text = _self(shown)
    assert text.count("\n" + came + "\n") == 1
    block = "\n".join(shown.section("self_inquiry", graph=True)) + "\n"
    assert text.replace(block, "").replace("\n" + came + "\n", "") == _self(None)
    assert "What came of that run: could not be read this time." in _self(_shown({"previous_answer": "more"}))
    assert f"What came of that run: {S.NO_OUTCOME}." in _self(replace(shown, outcomes={}))
    assert "What came of that run" not in _self(None) + _self(_shown({"previous_answer": "short"}))
    assert "A curiosity run has no question yet" in _kickoff(shown)


def test_an_answer_whose_run_is_not_stored_says_that_and_not_no_outcome():
    text = _self(_shown({"previous_answer": "more"}), previous_lived=PreviousLivedAnswer(content=ANSWER, evidence=[], run_id=""))
    assert "Which run wrote it is not stored, so what came of that run is not known." in text and S.NO_OUTCOME not in text


def test_a_question_that_is_not_a_lived_one_says_the_earlier_answer_setting_changes_nothing():
    q = replace(LIVED, family="anatomy") if hasattr(LIVED, "__dataclass_fields__") else LIVED.model_copy(update={"family": "anatomy"})
    for level in ("more", "short", "off"):
        text = _self(_shown({"previous_answer": level}), question=q)
        assert "This run's question is not one, so it changes nothing here." in text and "If you answered this run's question" not in text


# --- a section that is empty ----------------------------------------------------------------------


def _missing(levels, line="investigate", view=None, now=NOW, graph_enabled=True, **kw):
    return replace(_shown(levels), **kw).what_is_missing(line, view=view or _view(), now=now, graph_enabled=graph_enabled)


def test_a_changed_section_that_is_empty_says_which_it_is():
    empty = WorldviewSnapshot(live_total=0)
    for sid in ("continue_note", "last_runs"):
        assert "stored" in _missing({sid: "short"}, view=empty)[sid][0] and _missing({sid: "short"}) == {}
        assert "could not be read" in _missing({sid: "short"}, view=WorldviewSnapshot(unavailable_reason="made up"))[sid][0]
        assert "has no graph" in _missing({sid: "short"}, graph_enabled=False)[sid][0]
        assert _missing({sid: "off"}, view=empty) == {}                  # nothing is asked for
    assert "was not read" in _missing({"feed": "short"}, now=None)["feed"][0]
    assert "Nothing is stored in the feed" in _missing({"feed": "short"}, now=NOW.model_copy(update={"items": []}))["feed"][0]
    assert _missing({"last_runs": "short"}, "self_inquiry", view=empty) == {}   # that kind of run has no such list
    text = _kickoff(_shown({"continue_note": "short"}), view=empty)
    assert "Nothing is stored: there is no note for this run to open on." in text
    assert "Nothing is stored" not in _kickoff(None, view=empty)


def test_an_earlier_answer_says_for_itself_when_there_is_none_or_it_was_not_read():
    shown = _shown({"previous_answer": "more"})
    assert "You have not written an answer to this question before." in _self(shown, previous_lived=None)
    assert "could not be read this time" in _self(shown, previous_lived=PreviousLivedAnswer(content="", evidence=[], unreadable=True))


def test_a_section_that_could_not_be_shortened_says_so_and_only_that():
    both = _shown({"last_runs": "short", "feed": "short"})
    back = both.fell_back("now")
    assert back.level("now") == S.NORMAL and back.level("thread") == S.SHORT and "feed" not in back.levels
    text = "\n".join(back.section("investigate", graph=True))
    assert text.count("could not be made shorter, so it is as usual") == 1 and "At most 5 moments" not in text and "At most 2 runs are listed" in text
    assert _shown(NOTES_OFF).fell_back("now") == _shown(NOTES_OFF)
