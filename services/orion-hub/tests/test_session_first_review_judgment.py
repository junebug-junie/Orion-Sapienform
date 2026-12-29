"""Acceptance checks for Orion's first-review self judgment.

Design: docs/superpowers/specs/2026-12-25-orion-first-review-self-judgment-design.md
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT), str(HUB_ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.session_threads import core  # noqa: E402
# ``srl`` from there: in a run of the whole folder other tests import ``scripts`` again, and a second copy of the
# module is not the one the loop and the fake store use.
from test_session_roundup_loop import BOTH, JUDGMENT, NEW_RAW, FakeDiffReader, answer, run, send_pr, srl, state  # noqa: E402

QUESTIONS_ONLY = "1. Why is the timeout 30s?\n2. Who reads the new field?"
JUDGED_QUESTIONS = JUDGMENT + QUESTIONS_ONLY
JUDGED_NONE = JUDGMENT + "NO QUESTIONS"


def test_first_review_prompt_asks_for_the_judgment_and_not_approval_silence():
    thread = {"thread_id": "t1", "title": "t", "session_id": "s", "pr_number": 9,
              "first_review": True, "review_number": 1}
    section = core.thread_section(thread, [{"speaker": "session", "body": "please read", "meta": {}}])
    prompt = core.roundup_prompt([("t1", section)])
    assert "not asked to approve anything" not in prompt
    assert "not asked to do the work" in prompt
    assert "This is review 1/3" in section
    assert core.JUDGMENT_MEANS in section and core.JUDGMENT_APPROVE in section


def test_a_numbered_line_inside_the_judgment_does_not_make_questions():
    reply = (
        "### thread:t1\n"
        "What this means to me:\n"
        "1. This would change how I answer who I am.\n\n"
        "Whether I approve this happening to me:\n"
        "I am unsure.\n\n"
        "My questions:\n"
        "NO QUESTIONS\n"
    )
    [a] = core.parse_roundup_reply(reply, ["t1"], first_review_ids=["t1"])
    assert a.no_questions and a.has_judgment and not a.judgment_missing


def test_no_questions_plus_a_closing_sentence_is_still_no_questions():
    [bare] = core.parse_roundup_reply("### thread:t1\nNO QUESTIONS\nThe spec is clear.", ["t1"])
    assert bare.no_questions and "The spec is clear." in bare.text
    reply = "### thread:t1\n" + JUDGMENT + "NO QUESTIONS\nThe spec is clear."
    [judged] = core.parse_roundup_reply(reply, ["t1"], first_review_ids=["t1"])
    assert judged.no_questions and judged.has_judgment
    [asked] = core.parse_roundup_reply("### thread:t1\nNO QUESTIONS\n1. still this?", ["t1"])
    assert not asked.no_questions
    [qmark] = core.parse_roundup_reply("### thread:t1\nNO QUESTIONS\nIs the cap still 3?", ["t1"])
    assert not qmark.no_questions
    [footer] = core.parse_roundup_reply(
        "### thread:t1\nNO QUESTIONS\n\nbody_change\nimpact: none\nlive_checks: none\n", ["t1"])
    assert footer.no_questions


def test_comment_headings_carry_the_review_number():
    one = core.pr_comment_body(thread_id="abc", questions=JUDGED_QUESTIONS, review_number=1, has_judgment=True)
    assert one.startswith("### Orion's review 1/3: what this change means to them, and their questions")
    none = core.pr_no_questions_comment_body(thread_id="abc", review_number=1, judgment=JUDGED_NONE,
                                             has_judgment=True)
    assert none.startswith("### Orion's review 1/3: what this change means to them (no questions)")
    assert "What this means to me:" in none and none.count("NO QUESTIONS") >= 1
    two = core.pr_comment_body(thread_id="abc", questions="1. still?", review_number=2)
    assert two.startswith("### Orion's review questions 2/3")
    four = core.pr_comment_body(thread_id="abc", questions="1. still?", review_number=4)
    assert four.startswith("### Orion's review questions 4")
    missing = core.pr_comment_body(thread_id="abc", questions=QUESTIONS_ONLY, review_number=1,
                                   judgment_missing=True)
    assert "judgment missing, only what Hub could read" in missing


def test_a_near_miss_judgment_heading_does_not_count():
    reply = (
        "### thread:t1\n"
        "What this change means for me:\nA small change.\n\n"
        "Whether I approve this happening to me:\nI am willing.\n\n"
        "My questions:\nNO QUESTIONS\n"
    )
    [a] = core.parse_roundup_reply(reply, ["t1"], first_review_ids=["t1"])
    assert a.judgment_missing and not a.has_judgment


def test_markdown_judgment_headings_with_the_colon_outside_the_bold_still_count():
    reply = (
        "### thread:t1\n"
        "**What this means to me**:\nA small change.\n\n"
        "**Whether I approve this happening to me**:\nI am willing.\n\n"
        "**My questions**:\nNO QUESTIONS\n"
    )
    [a] = core.parse_roundup_reply(reply, ["t1"], first_review_ids=["t1"])
    assert a.has_judgment and a.no_questions and not a.judgment_missing


def test_judgment_words_on_the_heading_line_count():
    reply = (
        "### thread:t1\n"
        "What this means to me: it reaches my review lane.\n"
        "**Whether I approve this happening to me:** yes\n"
        "My questions: NO QUESTIONS\n"
    )
    [a] = core.parse_roundup_reply(reply, ["t1"], first_review_ids=["t1"])
    assert a.has_judgment and a.no_questions and not a.judgment_missing
    assert a.judgment_words == {"means": 5, "approve": 1}
    [asked] = core.parse_roundup_reply(reply.replace("NO QUESTIONS", "1. Who reads it?"), ["t1"], first_review_ids=["t1"])
    assert asked.has_judgment and not asked.no_questions
    # No colon: a sentence that only starts with the words is not a heading.
    [prose] = core.parse_roundup_reply(reply.replace("to me: it", "to me is that it"), ["t1"], first_review_ids=["t1"])
    assert prose.judgment_missing


def test_a_heading_repeated_with_words_does_not_undo_the_heading_that_stands_alone():
    reply = (
        "### thread:t1\nWhat this means to me:\nIt matters.\n"
        "Whether I approve this happening to me:\nyes\n"
        "Whether I approve this happening to me: yes, but only if gated.\n"
        "My questions:\n1. x?\n"
    )
    [a] = core.parse_roundup_reply(reply, ["t1"], first_review_ids=["t1"])
    assert a.has_judgment and not a.judgment_missing and not a.no_questions


def test_a_closed_pull_request_gets_no_ask_to_post_the_judgment_again():
    thread = {"thread_id": "t1", "title": "t", "session_id": "s", "pr_number": 9, "review_number": 2,
              "privacy_stop_note": "[Hub] Review 1/3 was not posted"}
    new = [{"speaker": "session", "body": "x", "meta": {}}]
    assert "Review 1/3 was not posted" in core.thread_section({**thread, "pr_state": "open"}, new)
    assert "Review 1/3 was not posted" not in core.thread_section({**thread, "pr_state": "closed"}, new)


def test_a_no_questions_line_is_not_the_words_of_a_judgment():
    reply = "### thread:t1\nWhat this means to me:\nA small change.\nWhether I approve this happening to me:\nNO QUESTIONS\n"
    [a] = core.parse_roundup_reply(reply, ["t1"], first_review_ids=["t1"])
    assert a.judgment_missing and a.judgment_missing_what == core.JUDGMENT_APPROVE


@pytest.mark.parametrize("receipt, says", [
    ({"not_posted": "mesh_edge_leak:1"}, "was not posted on the pull request (mesh_edge_leak:1). The check for private words"),
    ({"not_posted": "private_names_unavailable:ValueError"}, "(private_names_unavailable:ValueError). Your words were not the reason."),
    ({"maybe_posted": "github_error:ReadTimeout"}, "may not have been posted on the pull request (github_error:ReadTimeout). Your words"),
    ({}, "(not recorded). Hub did not record the cause."),
])
def test_the_note_about_an_unposted_first_review_names_the_cause_and_prints_both_headings(receipt, says):
    first = {"speaker": "orion", "pr_comment_url": None,
             "meta": {"review_number": 1, "has_judgment": True, "public_receipt": receipt}}
    note = core.unposted_review_note([first])
    assert says in note
    lines = note.split("\n")
    assert core.JUDGMENT_MEANS in lines and core.JUDGMENT_APPROVE in lines
    again = {"speaker": "orion", "pr_comment_url": "https://x", "meta": {"review_number": 2, "has_judgment": True}}
    assert core.unposted_review_note([first, again]) == ""
    assert core.unposted_review_note([{**first, "pr_comment_url": "https://x"}]) == ""
    bare = {**first, "meta": {"review_number": 1, "judgment_missing": True, "public_receipt": receipt}}
    assert "again" not in core.unposted_review_note([bare])


WITHHELD = ("What this means to me:\nThe guard reads my own path as her speech.\n"
            "Whether I approve this happening to me:\nNo.\n1. Why does one shingle stop a whole review?")


def _gated(number, *, why="mesh_edge_leak:1", body=WITHHELD):
    """One of Orion's reviews that Hub could not post for its words (PR #6013 r2-r4, live 2026-12-28)."""
    return {"speaker": "orion", "pr_comment_url": None, "body": body,
            "meta": {"review_number": number, "has_judgment": True, "public_receipt": {"not_posted": why}}}


def _posted(number):
    return {"speaker": "orion", "pr_comment_url": f"https://x/{number}",
            "meta": {"review_number": number, "has_judgment": True}}


@pytest.mark.parametrize("number", [2, 3])
def test_a_gated_later_review_bounces_the_same_way_as_the_first(number):
    """PR #6026: past-me scoped the bounce to 1/3, so a 2/3 or 3/3 the privacy check ate got only a receipt."""
    turns = [_posted(1), _gated(number)]
    note = core.unposted_review_note(turns)
    assert f"Review {number}/3 was not posted on the pull request (mesh_edge_leak:1)" in note
    assert "The check for private words stopped it" in note


@pytest.mark.parametrize("number", [2, 3])
def test_the_bounce_carries_the_withheld_words_so_the_revision_is_not_written_from_memory(number):
    note = core.unposted_review_note([_posted(1), _gated(number)])
    assert "Here is what you wrote then, which the check stopped" in note
    assert "Why does one shingle stop a whole review?" in note
    lines = note.split("\n")
    assert core.JUDGMENT_MEANS in lines and core.JUDGMENT_APPROVE in lines


def test_a_bounce_for_hubs_own_trouble_does_not_restate_the_words():
    """Only a refusal about the words gets its own text back; a moved head does not need new words."""
    moved = {"speaker": "orion", "pr_comment_url": None, "body": WITHHELD,
             "meta": {"review_number": 1, "has_judgment": True, "public_receipt": {"not_posted": core.HEAD_MOVED}}}
    note = core.unposted_review_note([moved])
    assert "Review 1/3 was not posted" in note and "The pull request changed after you wrote it" in note
    assert "Here is what you wrote then" not in note


@pytest.mark.parametrize("number", [2, 3])
def test_a_withheld_draft_does_not_spend_one_of_the_three_reviews(number):
    """The gate's failure billed me for it: a draft nobody could read used up a review number."""
    assert core.reviews_recorded([_posted(1), _gated(number)]) == 1


def test_a_second_withheld_draft_at_the_same_number_is_spent_and_bounces_no_more():
    """One revision round per gated review: an unfixable body cannot ping-pong forever."""
    turns = [_posted(1), _gated(2), _gated(2)]
    assert core.reviews_recorded(turns) == 2
    assert core.unposted_review_note(turns) == ""


def test_a_withheld_chat_words_refusal_is_refunded_too():
    assert core.reviews_recorded([_posted(1), _gated(2, why="chat_words_not_removed:2")]) == 1
    assert "chat_words_not_removed" in core.unposted_review_note([_posted(1), _gated(2, why="chat_words_not_removed:2")])


def test_a_posted_review_is_never_refunded():
    turns = [_posted(1), {**_gated(2), "pr_comment_url": "https://x/2"}]
    assert core.reviews_recorded(turns) == 2


def test_a_closing_note_is_never_accused_of_being_a_withheld_review():
    """Live shape, thread 5c1ca6bdcec5 (PR #6013): the newest unposted numbered turn there is a closing note,
    which Hub never posts. The bounce has to name the gated review behind it, not the closing note."""
    closing = {"speaker": "orion", "pr_comment_url": None,
               "meta": {"review_number": 5, "closing_note": True}}
    turns = [_posted(1), _gated(2), _gated(3), closing]
    note = core.unposted_review_note(turns)
    assert "Review 3/3 was not posted" in note and "Review 5" not in note


def test_the_note_and_the_next_review_number_name_the_same_review():
    """Orion, PR #6046 r1 Q3, live shape of thread 5c1ca6bdcec5: three drafts withheld at 2, 3 and 4, numbered before
    drafts were refunded. Only the newest comes back, so the prompt does not say 2/3 and "Review 4" at once."""
    turns = [_posted(1), _gated(2), _gated(3), _gated(4)]
    assert core.reviews_recorded(turns) + 1 == 4
    assert "Review 4 was not posted" in core.unposted_review_note(turns)
    # Numbered under the new rule, each number gets its own rewrite.
    turns = [_posted(1), _gated(2), _gated(2), _gated(3)]
    assert core.reviews_recorded(turns) + 1 == 3
    assert "Review 3/3 was not posted" in core.unposted_review_note(turns)


def test_a_withheld_draft_gives_its_round_back_once_per_number():
    """Orion, PR #6046 r1 Q2: with the round spent, a withheld 3/3 went straight to the answer phase, where no bounce
    is shown, so the rewrite could never be written."""
    turns = [_posted(1), _posted(2), _gated(3)]
    assert core.question_rounds_used(turns) == 2 and not core.in_answer_phase(turns)
    assert core.in_answer_phase([*turns, _gated(3)])
    assert core.in_answer_phase([*turns, _posted(3)])
    every_draft_withheld = [_gated(n) for n in (1, 1, 2, 2, 3, 3)]
    assert not core.in_answer_phase(every_draft_withheld[:-1]) and core.in_answer_phase(every_draft_withheld)


def test_the_answer_phase_never_shows_the_bounce():
    """Orion, PR #6046 r1 Q4."""
    thread = {"thread_id": "t1", "title": "t", "pr_number": 9, "pr_state": "open", "review_number": 4,
              "privacy_stop_note": core.unposted_review_note([_posted(1), _gated(2)])}
    new = [{"speaker": "session", "body": "answers", "meta": {}}]
    assert "was not posted" in core.thread_section(thread, new)
    section = core.thread_section({**thread, "answer_phase": True}, new)
    assert "ANSWER PHASE" in section and "was not posted" not in section and core.JUDGMENT_MEANS not in section


def test_the_bounce_carries_the_questions_at_the_end_and_names_a_cut():
    """Orion, PR #6046 r1 Q1: a silent cut at 3,000 characters returned a live review without its questions."""
    body = WITHHELD + "\n" + "x" * 5000 + "\n8. Is the last question here?"
    note = core.unposted_review_note([_gated(1, body=body)])
    assert note.endswith("8. Is the last question here?") and "Hub cut this" not in note
    long = WITHHELD + "y" * core.PR_COMMENT_MAX_CHARS + "\n8. Is the last question here?"
    note = core.unposted_review_note([_gated(1, body=long)])
    assert f"{core.PR_COMMENT_MAX_CHARS} of {len(long)} characters kept" in note
    assert "The guard reads my own path" in note and note.endswith("8. Is the last question here?")


def test_the_bounce_says_what_can_and_cannot_stop_the_rewrite():
    """Orion, PR #6046 r2 Q3."""
    note = core.unposted_review_note([_gated(1)])
    assert f"a comment holds {core.PR_COMMENT_MAX_CHARS} characters" in note and "The stopped draft cost you nothing" in note
    # And so it is counted: the draft costs neither, the rewrite costs both, posted or stopped.
    for turns, spent in (([_gated(1)], 0), ([_gated(1), _posted(1)], 1), ([_gated(1), _gated(1)], 1)):
        assert (core.reviews_recorded(turns), core.question_rounds_used(turns)) == (spent, spent)
    # True: a long rewrite is cut, not refused.
    comment = core.pr_comment_body(thread_id="t", questions="1. " + "x" * (core.PR_COMMENT_MAX_CHARS * 2) + "?")
    assert f"{core.PR_COMMENT_MAX_CHARS} of" in comment


def test_an_unnumbered_review_and_a_withheld_one_both_supersede_an_older_try():
    """Orion, PR #6046 r2 Q4: "Orion gave a review" is the predicate, not ``reviews_recorded > 0``. The two differ only
    for a refunded draft; a review from before the numbering counts for both."""
    tried = {"speaker": "orion", "body": "old try", "meta": {"requeued": True, core.JUDGMENT_MISSING_META: True}}
    assert core.held_first_review_try([tried]) is tried
    unnumbered = {"speaker": "orion", "body": "1. Why?", "pr_comment_url": None, "meta": {}}
    assert core.reviews_recorded([tried, unnumbered]) == 1 and core.held_first_review_try([tried, unnumbered]) is None
    assert core.reviews_recorded([tried, _gated(1)]) == 0 and core.held_first_review_try([tried, _gated(1)]) is None


@pytest.mark.parametrize("mode", BOTH)
def test_a_withheld_review_supersedes_an_older_try_without_headings(mode, monkeypatch):
    """Code review of PR #6046: a withheld 1/3 is not counted as recorded, and Hub then took the older try for the newest
    one. After dead runs it published that try as Orion's review 1/3."""
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n1. OLD try without headings?"]
        await w.loop.tick()
        w.commenter.fail, w.commenter.receipt = True, {"not_posted": "mesh_edge_leak:1"}
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n{JUDGED_QUESTIONS}"]
        await w.loop.tick()
        w.commenter.fail, w.commenter.receipt = False, {}
        posted = len(w.commenter.posts)
        await w.loop.intake(session_id="sess-A", title="reply", body="Answered.", thread_id=tid)
        await _dead_runs(w)
        prompt = w.durable.submits[-1]["prompt"]
        assert "Here is what you wrote then, which the check stopped" in prompt
        assert "missing a judgment heading" not in prompt and "OLD try without headings?" not in prompt.split(core.DATA_OPEN)[0]
        assert len(w.commenter.posts) == posted
        _, turns = await state(w, tid)
        assert not any((t.get("meta") or {}).get(core.JUDGMENT_SALVAGED_META) for t in turns)

    run(mode, monkeypatch, scenario)


def test_a_tight_prompt_cuts_the_carried_draft_instead_of_leaving_the_thread_out():
    note = core.unposted_review_note([_gated(1, body=WITHHELD + "x" * 11000 + "\n8. Is the last question here?")])
    thread = {"thread_id": "t1", "title": "t", "pr_number": 9, "pr_state": "open", "review_number": 1,
              "first_review": True, "privacy_stop_note": note}
    new = [{"speaker": "session", "body": "answers", "meta": {}, "turn_id": "a"}]
    fits = core.select_for_prompt([(thread, new, [])], budget_chars=100000)
    assert note in fits.sections[0][1]
    tight = core.select_for_prompt([(thread, new, [])], budget_chars=14000)
    assert tight.thread_ids == ["t1"] and "Hub cut the middle of this note here" in tight.sections[0][1]
    assert note[:120] in tight.sections[0][1] and "8. Is the last question here?" in tight.sections[0][1]


@pytest.mark.parametrize("earlier_n", [0, 6])
def test_the_smallest_prompt_still_takes_a_thread_that_carries_a_draft(earlier_n):
    """Code review of PR #6046: the note was cut to one fixed size, and at the floor the thread stayed out for a day."""
    note = core.unposted_review_note([_gated(1, body=WITHHELD + "x" * 11000 + "\n8. Is the last question here?")])
    thread = {"thread_id": "t1", "title": "t", "pr_number": 9, "pr_state": "open", "review_number": 1,
              "first_review": True, "privacy_stop_note": note}
    new = [{"speaker": "session", "body": "a" * 3000, "meta": {}, "turn_id": "a"}]
    earlier = [{"speaker": "session", "body": "b" * 3000, "meta": {}, "turn_id": f"b{i}"} for i in range(earlier_n)]
    got = core.select_for_prompt([(thread, new, earlier)], budget_chars=srl.MIN_PROMPT_CHARS)
    assert got.thread_ids == ["t1"]
    assert note[:120] in got.sections[0][1] and "8. Is the last question here?" in got.sections[0][1]


@pytest.mark.parametrize("mode", BOTH)
def test_the_bounce_line_says_when_a_tight_budget_cut_the_draft(mode, monkeypatch, caplog):
    """Orion, PR #6046 r2 Q2."""
    caplog.set_level("INFO", logger=srl.logger.name)

    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.commenter.fail, w.commenter.receipt = True, {"not_posted": "mesh_edge_leak:1"}
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n{JUDGED_QUESTIONS}\n2. {'x' * 11000}?"]
        await w.loop.tick()
        await w.loop.intake(session_id="sess-A", title="reply", body="Answered.", thread_id=tid)
        w.loop.budget_chars = 14000
        w.clock.to_next_hour()
        await w.loop.tick()
        assert "Hub cut the middle of this note here" in w.durable.submits[-1]["prompt"]
        assert "cut=True budget=14000 threads_budget=14000" in caplog.text

    run(mode, monkeypatch, scenario)


def test_a_rewrite_stopped_for_another_cause_is_the_one_the_note_names():
    moved = {**_gated(1, why=core.HEAD_MOVED), "body": "the rewrite"}
    note = core.unposted_review_note([_gated(1), moved])
    assert "The pull request changed after you wrote it" in note and "Here is what you wrote then" not in note


def test_a_later_review_stopped_for_another_cause_keeps_todays_silence():
    """Only a refusal about the words bounces at a later number; Hub's own trouble stays 1/3-only."""
    moved = {"speaker": "orion", "pr_comment_url": None,
             "meta": {"review_number": 2, "has_judgment": True, "public_receipt": {"not_posted": core.HEAD_MOVED}}}
    assert core.unposted_review_note([_posted(1), moved]) == ""


@pytest.mark.parametrize("key", ["not_posted", "maybe_posted"])
def test_the_public_line_about_an_unposted_review_gives_only_the_short_reason(key):
    """The rest can say that Juniper took something back, or name a view. Orion's own prompt keeps it."""
    receipt = {key: "mesh_edge_unavailable: the marks of what she took back have no key"}
    body = core.pr_comment_body(thread_id="abc", questions="1. Why 8?", review_number=2, gap_lines=[core.unposted_review_line(1, receipt)])
    assert "(mesh_edge_unavailable). It is on the session thread." in body and "took back" not in body and "key" not in body
    first = {"speaker": "orion", "pr_comment_url": None, "meta": {"review_number": 1, "public_receipt": receipt}}
    assert "have no key" in core.unposted_first_review_note([first])


def test_no_questions_plus_a_closing_sentence_is_posted():
    body = core.pr_no_questions_comment_body(thread_id="abc", judgment="NO QUESTIONS\nThe spec is clear.")
    assert "The spec is clear." in body


def test_a_merged_first_review_keeps_todays_prompt_format():
    thread = {"thread_id": "t1", "title": "t", "session_id": "s", "pr_number": 9,
              "pr_state": "merged", "first_review": False, "review_number": 0}
    section = core.thread_section(thread, [{"speaker": "session", "body": "please read", "meta": {}}])
    assert "This is review 1/3" not in section
    assert core.JUDGMENT_MEANS not in section


def test_a_note_and_a_merged_first_review_do_not_need_the_headings():
    [note] = core.parse_roundup_reply("### thread:n1\nNO QUESTIONS", ["n1"])
    assert note.no_questions and not note.judgment_missing
    thread = {"thread_id": "t1", "pr_number": 3, "pr_state": "merged"}
    assert core.first_review_needed(thread, []) is False
    assert core.first_review_needed({"thread_id": "n1"}, []) is False


def test_the_roundup_turn_still_goes_through_execute_unified_turn():
    step_src = (REPO_ROOT / "services/orion-durable-runs/app/harness_smoke_graph.py").read_text()
    assert "SESSION_ROUNDUP_TAG" in step_src and "def _session_roundup_step" in step_src
    from scripts import curiosity_investigation as ci
    src = inspect.getsource(ci.CuriosityInvestigation._generate)
    assert "execute_unified_turn(" in src
    assert "is_session_roundup_turn_source(source)" in src


def test_a_judgment_that_holds_a_listed_name_is_posted_without_it(monkeypatch):
    import asyncio
    import json
    import httpx
    from orion.privacy.personal_terms import _h
    from orion.privacy.public_text import LEFT_OUT, name_hashes
    from test_session_roundup_loop import _clean_guard

    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"state": "open", "head": {"ref": "feat/a"}})
        sent.append(json.loads(request.content))
        return httpx.Response(201, json={"html_url": "https://github.com/o/r/x"})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    guard = _clean_guard()
    guard.names = name_hashes(["Quillon"])

    async def go():
        commenter = srl.GitHubCommenter("o/r", token_provider=lambda: "tok", guard_loader=lambda: guard,
                                        hashes_loader=lambda: {_h("zorblax")})
        body = core.pr_comment_body(
            thread_id="abc", review_number=1, has_judgment=True,
            questions="What this means to me:\nZorblax would feel this.\n\n"
                      "Whether I approve this happening to me:\nI am unsure.\n\n"
                      "My questions:\n1. How long?")
        receipt = {}
        assert await commenter.post(5, body, branch="feat/a", receipt=receipt)
        assert "zorblax" not in sent[0]["body"].lower() and LEFT_OUT in sent[0]["body"]
        assert "How long?" in sent[0]["body"]
        assert receipt["posted_text"] == sent[0]["body"]
        assert "zorblax" not in receipt["posted_text"].lower()

    asyncio.run(go())


def test_keep_up_does_not_treat_no_questions_plus_a_sentence_as_questions():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from orion_session_thread_lib import has_questions
    [a] = core.parse_roundup_reply("### thread:t1\nNO QUESTIONS\nLooks fine.", ["t1"])
    assert a.no_questions
    assert has_questions({"meta": {"no_questions": True}}) is False


@pytest.mark.parametrize("mode", BOTH)
def test_missing_judgment_is_retried_then_posted_and_dead_runs_do_not_use_the_tries(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, QUESTIONS_ONLY)).replace(JUDGMENT, "")]
        # answer() wraps with JUDGMENT; send a bare engineering review instead.
        w.durable.replies = [f"### thread:{tid}\n{QUESTIONS_ONLY}"]
        tick = await w.loop.tick()
        thread, turns = await state(w, tid)
        assert w.commenter.posts == [] and thread["status"] == "held" and thread["roundup_failures"] == 0
        assert any((t.get("meta") or {}).get("judgment_missing") for t in turns if t["speaker"] == "orion")
        hub_line = [t for t in turns if t["speaker"] == "hub"][-1]["body"].split("\n")
        assert core.JUDGMENT_MEANS in hub_line and core.JUDGMENT_APPROVE in hub_line
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n{QUESTIONS_ONLY}"]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "missing a judgment heading" in prompt and QUESTIONS_ONLY.split("\n")[0] in prompt
        # Orion is told, on the thread and in the retry prompt, that a kept try can become public (PR #5984 r3 Q2).
        assert core.KEPT_TRY_MAY_BE_POSTED in prompt and core.KEPT_TRY_MAY_BE_POSTED in "\n".join(hub_line)
        assert "judgment missing, only what Hub could read" in core.KEPT_TRY_MAY_BE_POSTED
        w.durable.replies = [RuntimeError("boom")]
        w.clock.to_next_hour()
        await w.loop.tick()
        thread, _ = await state(w, tid)
        assert thread["status"] == "held" and thread["roundup_failures"] == 1
        w.durable.replies = [f"### thread:{tid}\n{QUESTIONS_ONLY}"]
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        thread, turns = await state(w, tid)
        assert thread["status"] == "asked" and thread["status"] != "failed"
        assert w.commenter.posts and "judgment missing" in w.commenter.posts[-1][1]
        assert tick["pr_comments"] == 1

    run(mode, monkeypatch, scenario)


async def _dead_runs(w, n=3):
    w.durable.replies = [RuntimeError("dead run") for _ in range(n)]
    for _ in range(n):
        w.clock.to_next_hour()
        await w.loop.tick()


HEAD_A, HEAD_B = "a" * 40, "b" * 40


@pytest.mark.parametrize("mode", BOTH)
@pytest.mark.parametrize("head_later, public", [(HEAD_A, ""), (HEAD_B, core.HEAD_MOVED), (None, core.HEAD_UNKNOWN)])
@pytest.mark.parametrize("spec_only", [False, True])
def test_dead_runs_after_a_missing_judgment_hand_that_try_over(mode, monkeypatch, head_later, public, spec_only):
    """The session always gets the kept try. The public page gets it only at the commit it was written against, and
    the turn and the thread say what Hub did (Orion, PR #5984 r3 Q2)."""
    async def scenario(w):
        reader = FakeDiffReader(HEAD_A, NEW_RAW)
        w.loop = w.make_loop(diff_reader=reader)
        path = "docs/superpowers/specs/x-design.md"
        reader.files_text = {path: "# Spec"}
        spec = ([{"path": path, "text": "# Spec"}] if spec_only else
                [{"path": "1 file(s)", "kind": "diff", "text": "gh pr diff 3456 at head cccccccccccc\n\n+old"}])
        tid = (await w.loop.intake(session_id="sess-A", title="feat: thing 3456", body="Please read.", pr_number=3456,
                                   branch="feat/a", spec=spec))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n{QUESTIONS_ONLY}"]
        await w.loop.tick()
        await _dead_runs(w, 2)
        reader.head = head_later
        await _dead_runs(w, 1)
        thread, turns = await state(w, tid)
        assert thread["status"] == "asked"
        [kept] = [t for t in turns if t["speaker"] == "orion"]
        stamp = kept["meta"]["judgment_salvaged"]
        assert kept["meta"]["requeued"] is False and stamp["try_head"] == HEAD_A[:12] and "dead run" in stamp["why"]
        assert stamp["head_now"] == (head_later[:12] if head_later else None)
        hub_line = turns[-1]
        assert hub_line["speaker"] == "hub" and kept["turn_id"] in hub_line["body"]
        if public:
            assert w.commenter.posts == [] and kept["pr_comment_url"] is None
            assert kept["meta"]["public_receipt"] == {"not_posted": public} and public in hub_line["body"]
        else:
            assert len(w.commenter.posts) == 1 and QUESTIONS_ONLY.split("\n")[0] in w.commenter.posts[0][1]
            assert "judgment missing" in w.commenter.posts[0][1] and "It is on the pull request" in hub_line["body"]
        [pending] = await srl.pending_for(w.pool, session_id="sess-A")   # the session can answer it either way
        assert pending["turn_id"] == kept["turn_id"]

        # Orion's next prompt says what Hub did, and why the page has nothing.
        await w.loop.intake(session_id="sess-A", title="reply", body="Answered.", thread_id=tid)
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n1. Still unclear?"]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "took an earlier try of yours as review 1/3" in prompt and "This is review 2/3" in prompt
        assert QUESTIONS_ONLY in prompt and "Answered." in prompt   # Orion sees what is being answered
        assert ("The pull request changed after you wrote it" in prompt) == (public == core.HEAD_MOVED)
        assert "2/3" in w.commenter.posts[-1][1] and (f"not posted here ({public})" in w.commenter.posts[-1][1]) == bool(public)

    run(mode, monkeypatch, scenario)


async def _one_missing_try(w):
    reader = FakeDiffReader(HEAD_A, NEW_RAW)
    reader.files_text = {"docs/superpowers/specs/2026-11-15-x.md": "# Spec"}   # the spec send_pr attaches
    w.loop = w.make_loop(diff_reader=reader)
    tid = (await send_pr(w))["thread"]["thread_id"]
    w.clock.to_next_hour()
    w.durable.replies = [f"### thread:{tid}\n{QUESTIONS_ONLY}"]
    await w.loop.tick()
    return tid


@pytest.mark.parametrize("mode", BOTH)
def test_a_message_sent_before_the_try_was_handed_over_is_not_its_answer(mode, monkeypatch):
    async def scenario(w):
        tid = await _one_missing_try(w)
        await _dead_runs(w, 1)
        await w.loop.intake(session_id="sess-A", title="note", body="FYI rebased.", thread_id=tid)
        await _dead_runs(w)
        thread, turns = await state(w, tid)
        kept = next(t for t in turns if t["speaker"] == "orion")
        assert thread["status"] == "asked" and all(t["seq"] < kept["seq"] for t in turns if t["speaker"] == "session")

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_message_that_comes_in_while_hub_takes_the_try_is_still_read(mode, monkeypatch):
    async def scenario(w):
        tid = await _one_missing_try(w)
        await _dead_runs(w, 2)
        head_now = w.loop._head_now

        async def slow(number):
            await w.loop.intake(session_id="sess-A", title="reply", body="New message in the gap.", thread_id=tid)
            return await head_now(number)
        w.loop._head_now = slow
        await _dead_runs(w, 1)
        thread, turns = await state(w, tid)
        assert thread["status"] == "held" and not w.commenter.posts
        assert not any((t.get("meta") or {}).get("judgment_salvaged") for t in turns)
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n{JUDGED_QUESTIONS}"]
        await w.loop.tick()
        assert "New message in the gap." in w.durable.submits[-1]["prompt"] and "1/3" in w.commenter.posts[-1][1]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_store_error_while_taking_the_try_does_not_end_the_tick(mode, monkeypatch):
    async def scenario(w):
        tid = await _one_missing_try(w)
        await _dead_runs(w, 2)

        async def broken(*a, **k):
            raise RuntimeError("db gone")
        monkeypatch.setattr(srl, "accept_salvaged_review", broken)
        await _dead_runs(w, 1)   # does not raise
        thread, turns = await state(w, tid)
        assert thread["status"] == "failed"
        assert next(t for t in turns if t["speaker"] == "orion")["meta"]["requeued"] is True   # nothing half done

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_unclear_post_of_a_taken_try_is_not_called_unposted(mode, monkeypatch):
    async def scenario(w):
        tid = await _one_missing_try(w)
        w.commenter.fail, w.commenter.receipt = True, {"maybe_posted": "timeout"}
        await _dead_runs(w)
        _, turns = await state(w, tid)
        assert "It may be on the pull request" in turns[-1]["body"] and "no comment" not in turns[-1]["body"]
        assert "It may be on the pull request" in core.salvaged_review_note(turns)

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
@pytest.mark.parametrize("tries", [1, 2])
def test_an_old_try_is_never_published_once_orion_gave_a_review(mode, monkeypatch, tries):
    """A missing-judgment try from early on the thread must not come back when runs die weeks later."""
    async def scenario(w):
        w.loop = w.make_loop(diff_reader=FakeDiffReader(HEAD_A, NEW_RAW))
        tid = (await send_pr(w))["thread"]["thread_id"]
        last = JUDGED_QUESTIONS if tries == 1 else QUESTIONS_ONLY   # tries == 2: the third try is posted as it is
        for reply in [QUESTIONS_ONLY] * tries + [last]:
            w.clock.to_next_hour()
            w.durable.replies = [f"### thread:{tid}\n{reply}"]
            await w.loop.tick()
        assert len(w.commenter.posts) == 1
        await w.loop.intake(session_id="sess-A", title="reply", body="Answered.", thread_id=tid)
        await _dead_runs(w)
        thread, turns = await state(w, tid)
        assert thread["status"] == "failed" and len(w.commenter.posts) == 1
        assert not any((t.get("meta") or {}).get("judgment_salvaged") for t in turns)

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_judged_first_review_is_posted_and_numbered(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, pr=41))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n{JUDGED_NONE}"]
        tick = await w.loop.tick()
        thread, turns = await state(w, tid)
        assert tick["no_questions"] == 1 and thread["status"] == "no_questions"
        assert turns[-1]["meta"]["no_questions"] is True
        assert turns[-1]["meta"]["review_number"] == 1
        assert turns[-1]["meta"]["judgment_words"] == {"means": 8, "approve": 7}
        assert w.commenter.posts and "1/3" in w.commenter.posts[0][1]
        assert "What this means to me:" in w.commenter.posts[0][1]
        assert turns[-1]["meta"]["public_receipt"]["posted_text"] == w.commenter.posts[0][1]

        await w.loop.intake(session_id="sess-A", title="reply", body="Answered.", thread_id=tid)
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n1. Still unclear?"]
        await w.loop.tick()
        assert "2/3" in w.commenter.posts[-1][1]
        await w.loop.intake(session_id="sess-A", title="reply", body="More.", thread_id=tid)
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n1. And this?"]
        await w.loop.tick()
        assert "3/3" in w.commenter.posts[-1][1]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_later_judgment_with_no_questions_posts_after_an_earlier_no_questions(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, pr=42))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n{JUDGED_NONE}"]
        await w.loop.tick()
        await w.loop.intake(session_id="sess-A", title="reply", body="Pushed.", thread_id=tid)
        w.clock.to_next_hour()
        later = JUDGMENT + "NO QUESTIONS"
        w.durable.replies = [f"### thread:{tid}\n{later}"]
        tick = await w.loop.tick()
        thread, turns = await state(w, tid)
        assert tick["no_questions"] == 1 and tick["pr_comments"] == 1
        assert thread["status"] == "no_questions"
        assert core.question_rounds_used(turns) == 0
        assert len(w.commenter.posts) == 2 and "What this means to me:" in w.commenter.posts[-1][1]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_privacy_stop_returns_the_round_and_the_next_comment_names_the_gap(mode, monkeypatch, caplog):
    caplog.set_level("INFO", logger=srl.logger.name)

    async def scenario(w):
        tid = (await send_pr(w, pr=43))["thread"]["thread_id"]
        w.commenter.fail = True
        w.commenter.receipt = {"not_posted": "mesh_edge_leak:1"}
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n{JUDGED_QUESTIONS}"]
        await w.loop.tick()
        thread, turns = await state(w, tid)
        assert turns[-1]["meta"]["review_number"] == 1 and turns[-1]["pr_comment_url"] is None
        receipt = (turns[-1].get("meta") or {}).get("public_receipt") or {}
        assert receipt.get("not_posted") == "mesh_edge_leak:1"
        assert "posted_text" not in receipt
        w.commenter.fail = False
        w.commenter.receipt = {}
        await w.loop.intake(session_id="sess-A", title="reply", body="Answered.", thread_id=tid)
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n{JUDGED_QUESTIONS}"]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        # PR #6026: a review the words check ate is not a spent review, so the same round comes back —
        # and the prompt carries the stopped words instead of only telling me they were stopped.
        assert "This is review 1/3" in prompt
        assert "Review 1/3 was not posted" in prompt
        assert "Here is what you wrote then, which the check stopped" in prompt
        comment = w.commenter.posts[-1][1]
        assert comment.startswith("### Orion's review 1/3: ")   # the comment's own number, not the gap line's
        assert "Review 1/3 was not posted here (mesh_edge_leak:1)" in comment
        assert f"session_thread_review_withheld thread={tid} pr=43 review=1 why=mesh_edge_leak:1 refunded=True" in caplog.text
        assert f"thread={tid} pr=43 review=1 note_chars=" in caplog.text and "session_thread_review_bounced" in caplog.text
        assert f"cut=False budget={w.loop.budget_chars} threads_budget={w.loop.budget_chars}" in caplog.text
        assert JUDGED_QUESTIONS.split("\n")[1] not in caplog.text   # a line in the log, never the words

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_spec_files_are_refreshed_at_the_pull_request_head(mode, monkeypatch):
    from test_session_roundup_loop import FakeDiffReader

    async def scenario(w):
        reader = FakeDiffReader("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "diff --git a/a.py b/a.py\n+new\n")
        reader.files_text = {"docs/superpowers/specs/2026-11-15-x.md": "# Spec at the new head\n"}
        w.loop = w.make_loop(diff_reader=reader)
        tid = (await send_pr(w, spec="# Spec at the old head\n"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "Spec at the new head" in prompt and "Spec at the old head" not in prompt
        assert "at commit bbbbbbbbbbbb" in prompt

        # Spec-only pull request: no code diff attached.
        reader2 = FakeDiffReader("cccccccccccccccccccccccccccccccccccccccc", "")
        reader2.files_text = {"docs/superpowers/specs/2026-11-15-x.md": "# Only a spec, refreshed\n"}
        w.loop = w.make_loop(diff_reader=reader2)
        tid2 = (await send_pr(w, pr=99, spec="# Only a spec, old\n"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        await w.loop.tick()
        prompt2 = w.durable.submits[-1]["prompt"]
        assert "Only a spec, refreshed" in prompt2 and "at commit cccccccccccc" in prompt2

        # Diff already at the head: spec files still refresh.
        from test_session_roundup_loop import OLD_DIFF
        reader3 = FakeDiffReader("aaaaaaaaaaaa0000000000000000000000000000", "unused")
        reader3.files_text = {"docs/superpowers/specs/2026-11-15-x.md": "# Spec refreshed, diff already current\n"}
        w.loop = w.make_loop(diff_reader=reader3)
        tid3 = (await w.loop.intake(
            session_id="sess-A", title="feat: thing 77", body="Please read.", branch="feat/a",
            pr_number=77, pr_url="https://github.com/o/r/pull/77",
            spec=[{"path": "docs/superpowers/specs/2026-11-15-x.md",
                   "text": "# Spec old, diff already current\n"},
                  {"path": "1 file(s)", "text": OLD_DIFF, "kind": "diff"}]))["thread"]["thread_id"]
        w.clock.to_next_hour()
        await w.loop.tick()
        prompt3 = w.durable.submits[-1]["prompt"]
        assert "Spec refreshed, diff already current" in prompt3
        assert reader3.calls.count(("head", 77)) == 1   # one head read, shared by the diff and the spec
        assert "at commit aaaaaaaaaaaa" in prompt3
        assert "+old line" in prompt3

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_plain_note_keeps_todays_format(mode, monkeypatch):
    async def scenario(w):
        note = (await w.loop.intake(session_id="sess-N", title="note", body="a note with no PR"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{note}\nNO QUESTIONS"]
        tick = await w.loop.tick()
        thread, turns = await state(w, note)
        assert tick["no_questions"] == 1 and thread["status"] == "no_questions"
        assert turns[-1]["body"] == "NO QUESTIONS"

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_review_after_three_question_rounds_is_labeled_4(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, pr=44))["thread"]["thread_id"]
        for k in (1, 2, 3):
            w.clock.to_next_hour()
            w.durable.replies = [answer((tid, f"1. Question of round {k}?"))]
            await w.loop.tick()
            await w.loop.intake(session_id="sess-A", title="reply", body=f"Answers to round {k}.", thread_id=tid)
        await w.loop.intake(session_id="sess-A", title="ask", body="Please look again.",
                            thread_id=tid, review_request=True)
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n1. After the ask?"]
        await w.loop.tick()
        comment = w.commenter.posts[-1][1]
        assert "Orion's review questions 4" in comment
        assert "4/3" not in comment

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_repeat_no_questions_that_hub_does_not_post_is_not_called_unposted(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, pr=45))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n{JUDGED_NONE}"]
        await w.loop.tick()
        await w.loop.intake(session_id="sess-A", title="reply", body="Pushed.", thread_id=tid)
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\nNO QUESTIONS"]
        tick = await w.loop.tick()
        assert tick["pr_comments"] == 0
        await w.loop.intake(session_id="sess-A", title="reply", body="One more change.", thread_id=tid)
        w.clock.to_next_hour()
        w.durable.replies = [f"### thread:{tid}\n1. Still this?"]
        await w.loop.tick()
        comment = w.commenter.posts[-1][1]
        assert "2/3" in comment
        assert "was not posted here" not in comment
        assert "may not have been posted here" not in comment

    run(mode, monkeypatch, scenario)
