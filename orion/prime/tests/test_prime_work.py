"""Investigations and reviews on Prime's agenda (issue #5159, step 7b): the rules, the frame, the moves, and that nothing changes while they are off."""

from __future__ import annotations

import hashlib
import itertools
import json
from types import SimpleNamespace

import pytest

from orion.prime import agenda as ag
from orion.prime import agenda_acts as aa
from orion.prime import agenda_view as av
from orion.prime.answers import read_work
from orion.prime.processes import SECTION_MAX, process_lines, refs_to_open
from orion.prime.reads import prime_reads
from orion.prime.state import PrimeStateV1
from orion.prime.tests.test_prime_agenda import H, T0, admit, finding, item, say, thread
from orion.prime.tests.test_prime_processes import full, look, row
from orion.prime.thought import (WORK_MOVES, FrameInputs, InvestigateMoveV1, RequestReviewMoveV1, apply_answer, build_frame, parse_answer, summary_note,
                                 system_prompt, work_moves)
from orion.schemas.agenda import WORK_MAX, AgendaWorkV1, PrimeAgendaV1
from orion.schemas.exploration_commission import CommissionReportV1

BOTH = tuple(WORK_MOVES)
CLAIM = {"kind": "investigation", "verdict": "not_connected", "claim": "They only share a day.", "refs_for": ["m:1"], "refs_against": ["m:2"],
         "still_open": ["who moved it"], "would_be_false_if": "a record names both", "curiosity_question": "Where was it before?", "opened": 5}


def work(a, rid="w1", ask="investigate", fid="a", **kw):
    return AgendaWorkV1(**{**dict(request_id=rid, ask=ask, thread_id=thread(a, fid).thread_id, question="are they connected?", finding_ids=[fid],
                                  thought_id="th1", asked_at=T0), **kw})


def report(rid="w1", state="done", ask="investigate", **kw):
    return CommissionReportV1(**{**dict(request_id=rid, ask=ask, state=state, at=T0, answer=CLAIM if state == "done" and ask == "investigate" else None), **kw})


def asked(a=None, **kw):
    a = a or admit(finding("a"))
    a, why = ag.ask_work(a, work(a, **kw), T0)
    assert why is None
    return a


def taken(a, at, *, work_ids=("w1",)):
    return ag.take_up(a, [t.thread_id for t in a.threads], shown_at=at, now=at, work_ids=work_ids)


# --- the rules


def test_one_investigation_at_a_time_and_one_review_a_thread():
    a = asked(admit(finding("a"), finding("b", ["dock:1"], request_id="r")))
    assert ag.ask_work(a, work(a, "w1"), T0)[1] == "that request is on the agenda already"
    assert ag.ask_work(a, work(a, "w2", fid="b"), T0)[1] == "another investigation is under way"
    a = asked(a, rid="v1", ask="review")
    assert ag.ask_work(a, work(a, "v2", "review"), T0)[1] == "a review of that thread is under way"
    assert ag.ask_work(a, work(a, "v3", "review", "b"), T0)[1] is None
    assert ag.ask_work(a, work(a, "v4", "review", "b", thread_id="gone"), T0)[1] == "that thread is not open any more"


def test_a_finished_investigation_makes_its_thread_ripe_once():
    a = asked()
    assert thread(a, "a").state == "forming"
    a = ag.hear_work(a, [report()], [], T0 + H)
    t = thread(a, "a")
    assert (t.state, t.ripe_reason) == ("ripe", "thread:investigation_closed") and t.support_count == 1      # its answer is no support
    [w] = a.work
    assert (w.outcome, w.words, w.refs_against, w.curiosity_question) == ("not_connected", CLAIM["claim"], ["m:2"], CLAIM["curiosity_question"])
    a = taken(a, T0 + 2 * H)
    assert thread(a, "a").state == "taken_up"
    assert ag.hear_work(a, [report()], [], T0 + 3 * H).seq == a.seq     # an end is heard once


def test_an_end_that_came_after_the_frame_was_built_still_ripens():
    a = ag.hear_work(asked(), [report()], [], T0 + H)
    a = taken(a, T0)
    assert thread(a, "a").ripe_reason == "thread:investigation_closed" and a.work[0].seen_at is None
    assert taken(a, T0 + 2 * H, work_ids=()).work[0].seen_at is None    # and one the frame had no room for


@pytest.mark.parametrize("r", [report(ask="review", answer={"kind": "review", "stance": "refuse", "reason": "no record supports it"}),
                               report(ask="review", state="failed", reason="no answer in time")])
def test_a_review_and_a_failure_wait_for_the_next_thought(r):
    a = ag.hear_work(asked(ask="review"), [r], [], T0 + H)
    assert thread(a, "a").state == "forming" and a.work[0].state == r.state and a.work[0].ended_at == T0 + H


def test_the_thread_stays_open_until_the_answer_was_shown():
    a = asked()
    a, refused = say(a, "set_aside", thread(a, "a"), reason="old")
    assert not refused and thread(a, "a").state != "closed"
    a = ag.hear_work(a, [report()], [], T0 + H)
    assert thread(a, "a").state == "ripe"
    assert thread(taken(a, T0 + 2 * H), "a").state == "closed"


def test_the_work_follows_its_thread_when_two_are_joined():
    a = asked(admit(finding("a"), finding("b", ["dock:1"], request_id="r")), fid="b")
    mine, other = thread(a, "a"), thread(a, "b")
    a, refused = say(a, "join", mine, with_thread_id=other.thread_id)
    assert not refused and a.work[0].thread_id == mine.thread_id
    assert thread(ag.hear_work(a, [report()], [], T0 + H), "a").state == "ripe"


def test_the_next_investigation_of_a_thread_goes_on_from_the_last_answer():
    a = taken(ag.hear_work(asked(), [report()], [], T0 + H), T0 + 2 * H)
    a, why = ag.ask_work(a, work(a, "w2", asked_at=T0 + 3 * H), T0 + 3 * H)
    assert why is None and a.work[-1].parent_request_id == "w1"
    b, why = ag.ask_work(a, work(a, "v1", "review"), T0)
    assert why is None and next(w for w in b.work if w.request_id == "v1").parent_request_id is None


def test_what_nobody_knows_is_not_ended_by_a_read_that_failed_only_by_an_answer():
    a = asked()
    assert ag.hear_work(a, [], [], T0 + 100 * H).work[0].state == "asked"               # nobody answered for it
    assert ag.hear_work(a, [], ["w1"], T0 + ag.WORK_STARTS_IN / 2).work[0].state == "asked"     # the request can still be on its way
    [w] = ag.hear_work(a, [], ["w1"], T0 + ag.WORK_STARTS_IN).work
    assert (w.state, w.reason) == ("failed", "it never started, and it is not tried again")
    b = ag.hear_work(a, [report(state="running", waits_for="the lane is full")], [], T0)
    assert (b.work[0].state, b.work[0].waits_for) == ("running", "the lane is full")
    assert ag.hear_work(b, [], ["w1"], T0).work[0].reason == "its run is gone"


def test_a_report_about_other_work_is_not_an_answer():
    [w] = ag.hear_work(asked(ask="review"), [report()], [], T0).work
    assert w.state == "failed" and w.reason


def test_the_cap_never_drops_open_work_and_is_counted():
    a = asked()
    done = [work(a, f"d{n}", state="refused", reason="no", ended_at=T0, asked_at=T0 + n * H) for n in range(WORK_MAX)]
    a = ag.refresh(a.model_copy(update={"work": [*a.work, *done]}), regions={}, held=(), now=T0)
    assert len(a.work) == WORK_MAX and "w1" in {w.request_id for w in a.work} and a.dropped["work"] == 1


def test_the_answer_that_started_the_thought_is_shown_before_older_ends():
    a = admit(finding("a"), finding("b", ["dock:1"], request_id="r"))
    a = asked(a)
    old = [work(a, f"v{n}", "review", state="failed", reason="no", ended_at=T0, thread_id=thread(a, "b").thread_id) for n in range(4)]
    a = ag.hear_work(a.model_copy(update={"work": [*a.work, *old]}), [report()], [], T0 + H)
    _, shown = process_lines(full(agenda=a, woke_thread=thread(a, "a").thread_id), T0 + H)
    assert "w1" in shown.work and {"m:1", "m:2"} <= set(refs_to_open(a, thread(a, "a").thread_id))
    assert "w1" in process_lines(full(agenda=a), T0 + H)[1].work        # and before reviews when something else started it


def test_the_answer_that_started_the_thought_is_shown_before_older_investigations_too():
    a = asked(admit(finding("a"), finding("b", ["dock:1"], request_id="r")))
    old = [work(a, f"i{n}", state="failed", reason="no", ended_at=T0, thread_id=thread(a, "b").thread_id) for n in range(4)]
    a = ag.hear_work(a.model_copy(update={"work": [*a.work, *old]}), [report()], [], T0 + H)
    assert "w1" in process_lines(full(agenda=a, woke_thread=thread(a, "a").thread_id), T0 + H)[1].work
    assert "w1" not in process_lines(full(agenda=a), T0 + H)[1].work        # with another start, the longest wait goes first


# --- the frame, the view, the act


def test_the_frame_tells_the_answer_what_it_rests_on_and_what_speaks_against_it():
    a = ag.hear_work(asked(), [report()], [], T0 + H)
    assert {"m:1", "m:2"} <= set(refs_to_open(a))
    lines, shown = process_lines(full(agenda=a, labels={"m:1": "the walk", "m:2": "the note"}), T0 + H)
    got = "\n".join(lines)
    for part in ("not connected. It says: They only share a day.", "rests on: the walk [m:1]", "speaks against it: the note [m:2]", "still open: who moved it",
                 "what would make it false: a record names both", "for your curiosity: Where was it before?", "its investigation is over"):
        assert part in got, part
    assert shown.work == {"w1"} and {"m:1", "m:2"} <= shown.refs
    seen, _ = process_lines(full(agenda=taken(a, T0 + 2 * H)), T0 + 2 * H)
    assert "(you have seen this)" in "\n".join(seen) and "still open" not in "\n".join(seen)


def test_open_refused_and_reviewed_work_is_told_and_the_longest_still_fits():
    a = asked()
    got = lambda a: "\n".join(process_lines(full(agenda=a), T0)[0])  # noqa: E731
    assert "asked, no run has answered for it yet" in got(a)
    assert "under way, it waits: the hour is full" in got(ag.hear_work(a, [report(state="running", waits_for="the hour is full")], [], T0))
    assert "refused: 4 investigations were started" in got(ag.end_work(a, "w1", "refused", "4 investigations were started", T0))
    b = ag.hear_work(asked(ask="review"), [report(ask="review", answer={"kind": "review", "stance": "challenge", "reason": "the dates differ"})], [], T0)
    assert "a replicant's review" in got(b) and "it says challenge: the dates differ" in got(b)
    x = "x" * 300
    long = {**CLAIM, "claim": x * 2, "refs_for": [f"m:{n}{x}" for n in range(12)], "refs_against": [f"n:{n}{x}" for n in range(12)], "still_open": [x] * 4}
    a = admit(*(finding(f"f{n}", label=x) for n in range(4)))
    for n in range(3):
        a = ag.hear_work(asked(a, rid=f"w{n}", fid="f0", question=x), [report(f"w{n}", answer=long)], [], T0)
    lines, _ = process_lines(full(agenda=a), T0)
    assert len("\n".join(lines)) < 2 * SECTION_MAX


def test_juniper_sees_it_too():
    a = ag.hear_work(asked(), [report()], [], T0 + H)
    [w] = av.view(a, {"m:1": "the walk"})["work"]
    assert (w["became"], w["says"], w["rests_on"], w["question"]) == ("not connected", CLAIM["claim"], ["“the walk”"], "are they connected?")
    assert "work" not in av.view(admit(finding("a"))) and {"m:1", "m:2"} <= set(av.refs_of(a))


def test_the_act_closes_on_whether_an_answer_came():
    a = asked()
    act = aa.work_act(a.work[0], thought_act_id="t")
    assert (act.verb, act.object_ref) == ("look", "prime_request:w1") and aa.work_outcome(a.work[0]) is None
    assert aa.work_outcome(ag.hear_work(a, [report()], [], T0).work[0]) == (True, "the investigation says not connected: They only share a day.")
    assert aa.work_outcome(ag.end_work(a, "w1", "refused", "switched off", T0).work[0]) == (False, "the investigation was refused: switched off")


def test_the_close_note_says_whether_it_ever_ran():
    a = asked()
    ends = {True: [ag.hear_work(a, [report()], [], T0), ag.end_work(a, "w1", "failed", "2 tries at one step gave no usable answer", T0)],
            False: [ag.end_work(a, "w1", "refused", "switched off", T0), ag.hear_work(a, [], ["w1"], T0 + ag.WORK_STARTS_IN)]}
    for ran, agendas in ends.items():
        assert [aa.work_ran(aa.work_outcome(x.work[0])[1]) for x in agendas] == [ran, ran]
    assert aa.work_ran("no producer close within horizon + 120s grace") is None and aa.work_ran("the look from want:x found nothing") is None


# --- the moves


def test_the_moves_are_only_about_what_the_frame_showed():
    a = admit(finding("a"), finding("b"), finding("c", ["dock:1"], request_id="r"))
    _, shown = process_lines(full(agenda=a), T0)
    t = thread(a, "a").thread_id

    def read(kind=InvestigateMoveV1, **kw):
        name = "investigate" if kind is InvestigateMoveV1 else "request_review"
        return read_work(kind(kind=name, **{"thread_id": f"[{t}]", "question": " why? ", **kw}), shown, a, thought_id="th", at=T0)
    w, why = read()
    assert why is None and (w.ask, w.question, set(w.finding_ids)) == ("investigate", "why?", {"a", "b"})
    w, _ = read(RequestReviewMoveV1, item_id=item(a, "b").item_id)
    assert (w.ask, w.finding_ids) == ("review", ["b"])
    for kw, said in ((dict(thread_id="no"), "showed no thread"), (dict(thread_id=None), "names a thread"), (dict(question=3), "needs a question"),
                     (dict(kind=RequestReviewMoveV1, item_id=item(a, "c").item_id), "showed none with item_id"), (dict(kind=RequestReviewMoveV1), "showed none")):
        assert said in read(**kw)[1]


def test_a_guess_that_went_wrong_is_no_explorers_finding():
    """orion/expecting/unexplained.py puts misses on the same agenda (PR #5885). orion-explorer has no row of one, so a run about it could only fail."""
    from orion.expecting.tests.test_unexplained import miss, offered

    misses = offered([miss(n) for n in range(3)])
    a = admit(*misses, a=taken(admit(finding("a")), T0 + H), now=T0 + 2 * H)      # Prime saw what the explorer found, and then the guesses came
    _, shown = process_lines(full(agenda=a), T0)
    t, m = thread(a, "a").thread_id, item(a, misses[0].finding_id)
    for move in (InvestigateMoveV1(kind="investigate", thread_id=m.thread_id, question="why?"),
                 RequestReviewMoveV1(kind="request_review", thread_id=m.thread_id, item_id=m.item_id, question="why?")):
        got, why = read_work(move, shown, a, thought_id="th", at=T0)
        assert got is None and "no explorer found this" in why
    mixed = a.model_copy(update={"items": [i.model_copy(update={"thread_id": t}) for i in a.items]})
    got, why = read_work(InvestigateMoveV1(kind="investigate", thread_id=t, question="why?"), shown, mixed, thought_id="th", at=T0)
    assert why is None and got.finding_ids == ["a"]
    # Three guesses fill the frame's three lines, and what the explorer found is below them.
    joined = mixed.model_copy(update={"threads": [thread(a, "a").model_copy(update={"item_ids": [i.item_id for i in mixed.items]})]})
    _, shown = process_lines(full(agenda=joined), T0)
    assert shown.items == {i.item_id for i in joined.items if i.finding_id != "a"} and len(shown.items) == 3
    got, why = read_work(InvestigateMoveV1(kind="investigate", thread_id=t, question="why?"), shown, joined, thought_id="th", at=T0)
    assert why is None and got.finding_ids == ["a"]
    for move in BOTH:
        assert "went wrong" in system_prompt(None, processes=True, work_moves=(move,))
    assert "went wrong" not in system_prompt(None, processes=True)


def test_a_switched_on_move_is_offered_read_checked_and_noted():
    prompt = system_prompt(None, processes=True, work_moves=BOTH)
    assert "(curiosity_focus, commission_look, steer, investigate, request_review), or none;" in prompt and prompt.count('"kind": "investigate"') == 1
    assert '"kind": "request_review"' not in system_prompt(None, processes=True, work_moves=("investigate",))
    answer, err = parse_answer({"reading": "r", "move": {"kind": "investigate", "thread_id": "t1", "question": "why"}}, BOTH)
    assert err is None and isinstance(answer.move, InvestigateMoveV1)
    base = dict(now=T0, arc_ids=[], focus_pending=False)
    applied = apply_answer(PrimeStateV1(), answer, **base, agenda_move_check=lambda m: None)
    assert "move investigate thread t1: 'why'" in summary_note(applied)
    assert apply_answer(PrimeStateV1(), answer, **base, agenda_move_check=lambda m: "no").move_refusal == "no"
    assert "could not be read" in apply_answer(PrimeStateV1(), answer, **base).move_refusal


def test_the_switches_are_what_decides():
    off, on = SimpleNamespace(), SimpleNamespace(PRIME_INVESTIGATIONS_ENABLED=True, PRIME_REVIEW_REQUESTS_ENABLED=True)
    assert work_moves(off) == () and work_moves(on) == BOTH
    assert set(prime_reads(on, PrimeStateV1())) - set(prime_reads(off, PrimeStateV1())) == {"move: investigate", "move: request_review"}


# --- off: byte for byte what Prime got before


FLAGS = ("events", "organ_replies", "take_on", "experiences", "needs", "evidence_clock", "contest", "stretch", "processes", "accept_threads", "to_juniper",
         "run_now")
# Made with this same function on main at ec9ab727ee, before the moves existed. Every prompt there is, a frame, the saved agenda, and what Prime is told about
# a move it does not have. If you changed one of those on purpose, print ``before()`` and put the new value here.
BEFORE = "3ee2b6b643cf2fbc6dff1ece3797a8c70a61a6a70f0a09fd75b2c173fa1d253f"


def before(monkeypatch):
    names = itertools.count()
    monkeypatch.setattr(ag, "new_id", lambda: f"id{next(names)}")
    said = [system_prompt(rec, **dict(zip(FLAGS, on)), decide_in=d) for rec in (None, {"curiosity": ("slow", "quicken")})
            for on in itertools.product((False, True), repeat=len(FLAGS)) for d in ((None, "3 days") if on[2] else (None,))]
    a = admit(finding("a"), finding("b"), finding("c", ["dock:1"], request_id="r"))
    a, _ = ag.commission(a, look(thread_id=thread(a, "a").thread_id), T0)
    a = ag.take_up(a, [thread(a, "a").thread_id], shown_at=T0, now=T0 + H)
    a, _ = say(a, "keep", thread(a, "a"), now=T0 + H)
    a = ag.refresh(a, regions={}, held=(), now=T0 + 2 * H)
    lines, _ = process_lines(full(agenda=a, looks=[row("w1", "running"), row("w2", found=2)]), T0 + 2 * H)
    said += [build_frame(PrimeStateV1(), FrameInputs(now=T0, processes=lines)), a.model_dump_json(), json.dumps(av.view(a), default=str),
             PrimeAgendaV1.model_validate_json(a.model_dump_json()).model_dump_json()]
    for kind in ("investigate", "request_review", "nonsense"):
        said.append(parse_answer({"reading": "r", "move": {"kind": kind, "thread_id": "t", "question": "q"}})[0].model_dump_json())
    newer = {"WHAT YOU ARE PURSUING", "move: stop_pursuit"}      # no switch, so they are on every list since 2026-12-26 (orion/prime/pursuits.py)
    said += [n for n in prime_reads(SimpleNamespace(PRIME_EXPLORER_URL="http://x"), PrimeStateV1()) if n not in newer]
    return hashlib.sha256("\0".join(said).encode()).hexdigest()


def test_off_every_word_prime_gets_and_the_saved_agenda_are_what_they_were(monkeypatch):
    assert before(monkeypatch) == BEFORE
