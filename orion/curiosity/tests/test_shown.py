"""Orion sets what they are shown at the start of their own runs (orion/curiosity/shown.py, issue #3291).

What must hold: with no choice both prompts are the usual ones; with a choice exactly the named sections change; what is
Juniper's, promises, corrections, a consult result, a focus and the beliefs stay. All text here is made up."""
from __future__ import annotations

import importlib
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from orion.curiosity import shown as S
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
NOTE = "made-up note " * 40
ANSWER = "made-up answer " * 60
NOTES_OFF, FEED_OFF = {"earlier_notes": "off"}, {"feed": "off"}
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


# What the usual prompt says about the next run -> what it says while the notes are off.
NEXT_RUN = {
    "the next run opens on it warm instead of cold.": "it is kept, but the next run does not open on it while your earlier notes are off.",
    "Leave yourself a note (below) and the next run opens there.":
        "Leave yourself a note (below). It is kept, but the next run does not open on it while your earlier notes are off.",
    "// open the next run on this instead of a cold menu": "// keep this note; the next run does not open on it while your earlier notes are off",
}


def _without(text: str, shown: S.RunShown, line: str = "investigate", graph: bool = True) -> str:
    """The prompt with part A cut out, and what it says about the next run put back: what is left must be the usual prompt
    but for the named sections."""
    block = "\n".join(shown.section(line, graph=graph)) + "\n"
    assert text.count(block) == 1
    for usual, off in NEXT_RUN.items():
        assert (off in text) == (graph and not shown.opens_on_note) and not (off in text and usual in text), off
        text = text.replace(off, usual)
    return text.replace(block, "")


# --- the settings file ----------------------------------------------------------------------------


def test_every_section_names_a_function_that_exists():
    for ref in S.load_settings().sections.values():
        path, _, name = ref.partition(":")
        assert callable(getattr(importlib.import_module(path[:-3].replace("/", ".")), name)), ref


def test_the_first_two_settings_and_what_is_never_one():
    s = S.load_settings()
    assert {k: v.sections for k, v in s.settings.items()} == {"earlier_notes": ("continuation", "thread", "previous_lived"), "feed": ("now",)}
    stay = " ".join(s.always_stay)
    for word in ("Juniper", "promises", "corrections", "consult", "focus", "beliefs"):
        assert word in stay, word
    assert set(s.untouched_questions) == {"self.now", "anatomy.as_one", "anatomy.made_of"}
    assert "That warning is gone too" in " ".join(t.text for t in s.settings["earlier_notes"].text["off"])
    for way in ("Prime block", "situation block", "My day so far"):
        assert way in " ".join(t.text for t in s.settings["feed"].text["off"])


def test_a_settings_file_with_an_unknown_or_shared_section_is_refused():
    body = {"label": "x", "short": ["s"], "off": ["o"], "card": {"short": "s", "off": "o"}}
    base = {"sections": {"a": "f:g"}, "since": {"min_scored_runs": 1, "before_days": 1}}
    for settings in ({"one": {**body, "sections": ["zz"]}}, {"one": {**body, "sections": ["a"]}, "two": {**body, "sections": ["a"]}},
                     {"one": {**body, "sections": ["a"], "limits": {"n": 0}}}, {"Bad id": {**body, "sections": ["a"]}},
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


def test_notes_off_takes_out_exactly_the_note_and_the_list_of_runs():
    shown, usual = _shown(NOTES_OFF), _kickoff(None)
    text = _without(_kickoff(shown), shown)
    assert text == _kickoff(None, view=replace(_view(), continuation=None, recent_runs=[]))
    assert "WHERE YOU LEFT OFF" in usual and "WHERE YOU LEFT OFF" not in text
    assert "made-up claim 0" in usual and "made-up claim 0" not in text
    assert NOW_HEADER in text and "made-up belief" in text


def test_feed_off_takes_out_exactly_the_feed():
    shown = _shown(FEED_OFF)
    assert _without(_kickoff(shown), shown) == _kickoff(None, now=None)
    assert _without(_self(shown), shown, "self_inquiry") == _self(None, now=None)
    assert "WHERE YOU LEFT OFF" in _kickoff(shown) and NOW_HEADER not in _kickoff(shown)


def test_a_self_inquiry_run_with_notes_off_names_the_answer_it_does_not_show():
    text = _self(_shown(NOTES_OFF))
    assert "made-up answer" not in text and "WHERE YOU LEFT OFF" not in text
    assert "You have answered this question before (run bbccddeeff00). That answer is not shown" in text
    assert "You have not written" not in text and LIVED.text in text and NOW_HEADER in text
    # an answer nobody could read, and one never written, say what they said before
    for previous in (None, PreviousLivedAnswer(content="", evidence=[], unreadable=True)):
        shown = _shown(NOTES_OFF)
        assert _without(_self(shown, previous_lived=previous), shown, "self_inquiry") == _self(
            None, previous_lived=previous, view=replace(_view(), continuation=None, recent_runs=[]))


def test_checks_left_on_an_answer_stay_when_the_answer_is_not_shown():
    check = StoredCheck(claim="made-up claim to check", query="SELECT 1", holds_text="= 1", run_id="000000000001")
    prev = PreviousLivedAnswer(content=ANSWER, evidence=[], run_id="bbccddeeff00", checks=(check,))
    text = _self(_shown(NOTES_OFF), previous_lived=prev)
    assert "made-up claim to check" in text and "not the last one" in text and "not the one above" not in text
    assert "not the one above" in _self(None, previous_lived=prev)


def test_short_cuts_to_the_lengths_in_the_file():
    limits = S.load_settings().settings["earlier_notes"].limits
    kick, own = _kickoff(_shown({"earlier_notes": "short"})), _self(_shown({"earlier_notes": "short"}))
    assert NOTE.strip() not in kick and NOTE[: limits["note_chars"] - 20] in kick
    assert "made-up claim 1" in kick and "made-up claim 2" not in kick
    assert ANSWER.strip() not in own and "Cut short, because you set your earlier notes to short" in own
    small = PreviousLivedAnswer(content="made-up small answer", evidence=[])
    assert "Cut short" not in _self(_shown({"earlier_notes": "short"}), previous_lived=small)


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
    # and nothing else moved: it is the usual prompt of a run with no note, no list of runs and no feed
    assert _without(text, shown) == _kickoff(None, **kw, now=None, view=replace(_view(), continuation=None, recent_runs=[]))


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
    assert "Your last answer to the question" in own and "Your last answer to the question" not in kick
    for text in (kick, own):
        assert "The notes are still in your graph" in text and not any(usual in text for usual in NEXT_RUN)
    unread = WorldviewSnapshot(unavailable_reason="made up")
    for over in ({"graph_enabled": False}, {"view": unread}):
        for text in (_kickoff(shown, **over), _self(shown, **over)):
            assert S.HEADER in text and "The notes are still in your graph" not in text and "is in your graph" not in text
            assert not any(off in text for off in NEXT_RUN.values())


def test_a_missing_reason_is_not_told_as_none_given():
    off = "\n".join(S.run_shown({"feed": S.Choice("feed", "off", T)}, {}).section("investigate", graph=True))
    assert "Your reason has not reached the table." in off and "You gave no reason" not in off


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
    assert S.choice_from_act(act) == ("act:act_1", "feed", "off", "made-up: words", "act_1", "c1", T)
    assert S.choice_from_act({**act, "outcome_note": None})[3] is None
    for bad in ({"object_ref": "watch:feed"}, {"test_before": "shown:loud"}, {"object_ref": "shown:a'; b"}, {"set_at": None}, {"act_id": None}):
        assert S.choice_from_act({**act, **bad}) is None, bad


def test_the_stance_line_is_one_line_and_names_no_test():
    line = S.stance_line({"feed": S.Choice("feed", "off", T, "made-up reason")})
    assert line == 'the feed of what the other organs lived off since 2026-12-30 (their reason: "made-up reason")'
    s = S.load_settings()
    everything = " ".join([*_shown({**NOTES_OFF, **FEED_OFF}).section("investigate", graph=True), line,
                           *(t.text for v in s.settings.values() for x in v.text.values() for t in x)])
    for word in ("trial", "experiment", "test", "arm", "hidden", "at random"):
        assert word not in everything.lower().split(), word


# --- what happened since --------------------------------------------------------------------------


def _scored(side, n, novelty, line="investigate", ref=None):
    return [{"side": side, "line": line, "question_ref": ref, "novelty": novelty} for _ in range(n)]


def test_too_few_scores_is_said_and_no_number_is_given():
    text = " ".join(S.what_happened_since(_scored("after", 9, 0.4) + _scored("before", 30, 0.6)))
    assert "9 curiosity runs, 9 with a novelty score. Too few to say" in text and "0.40" not in text and "cause" not in text
    assert S.what_happened_since(_scored("before", 30, 0.6)) == ["Since then: no run has started with it yet."]
    assert "1 curiosity run, 0 with" in " ".join(S.what_happened_since(_scored("after", 1, None)))


def test_enough_scores_gives_both_middles_and_says_it_is_not_the_cause():
    text = " ".join(S.what_happened_since(_scored("after", 10, 0.4) + _scored("before", 10, 0.6)))
    assert "0.40" in text and "0.60" in text and "does not show the cause" in text


def test_runs_no_choice_could_change_are_no_comparison():
    rows = _scored("after", 10, 0.4, "self_inquiry") + _scored("before", 10, 0.6, "self_inquiry", "self_question:anatomy.made_of")
    assert "0 with this at normal in the 30 days before" in " ".join(S.what_happened_since(rows))
    naming = _scored("after", 10, 0.4, "self_inquiry", "self_question:lived.care") + _scored("before", 10, 0.1, "self_inquiry", None)
    text = " ".join(S.what_happened_since(naming))     # a naming sitting names no question
    assert "10 since, 0 with this at normal" in text and "0.10" not in text


def test_a_section_that_could_not_be_shortened_says_so_and_only_that():
    both = _shown({"earlier_notes": "short", "feed": "short"})
    back = both.fell_back("now")
    assert back.level("now") == S.NORMAL and back.level("thread") == S.SHORT and "feed" not in back.levels
    text = "\n".join(back.section("investigate", graph=True))
    assert text.count("could not be made shorter, so it is as usual") == 1 and "At most 5 moments" not in text and "at most 2 in it" in text
    assert _shown(NOTES_OFF).fell_back("now") == _shown(NOTES_OFF)
