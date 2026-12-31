"""The sections that open the letter's record. Every text here is invented."""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone

import pytest

from orion.orion_day import whole_self as ws
from orion.orion_day.budget import extract_refs, material_ref_records
from orion.orion_day.day_input import render_day_input
from orion.orion_day.gather import gather_orion_day
from orion.orion_day.tests import fixtures as fx
from orion.prime.readings import build_reading, parse_readings, test_in_view
from orion.schemas.orion_day import BuiltDayV1, BuiltPrV1

DAY = date(2026, 9, 29)
LEDGER = "reminiscence" + ".jsonl"  # joined here: the partition test lists every reader of the ledger by its name
AT = datetime(2026, 9, 29, 18, 0, tzinfo=timezone.utc)
HELD = {"aaaaaaaaaaaa1111": "why the garden sensor went quiet"}


def act(n, note, verb="infer", ref=None, minutes=0):
    at = AT + timedelta(minutes=minutes)
    return {"act_id": f"act_{n}", "verb": verb, "object_ref": ref or f"prime_thought:{n}", "outcome_note": note,
            "opened_at": at, "closed_at": at}


def reading(n, text, **kw):
    base = dict(before=HELD, after=HELD, added=[], dropped=[])
    return build_reading(thought_id=str(n), act_id=f"act_{n}", at=AT, reading=text, **{**base, **kw})


def prime_text(rows, readings=()):
    from zoneinfo import ZoneInfo

    return ws.prime_section(ws.build_prime_day(rows, readings), ZoneInfo("America/Denver"))


def test_primes_own_words_and_what_they_let_go_are_told_in_the_first_person():
    rec = reading(1, "The sensor is back, so I can stop worrying.", after={},
                  dropped=["aaaaaaaaaaaa1111 (it answered)"])
    text = prime_text([act(1, "woke: need:learning learning:x | concerns +0 -1 kept 0 | no move")], [rec])
    assert 'I thought: "The sensor is back, so I can stop worrying."' in text
    assert 'I let go of: "why the garden sensor went quiet" (why: it answered).' in text
    assert "[act:act_1]" in text and "Prime" not in text


def test_a_thought_with_no_kept_words_says_so_and_a_quiet_one_is_counted():
    text = prime_text([act(1, "woke: need:surprise x:1 | concerns +0 -0 kept 3 | no move"),
                       act(2, "woke: need:surprise x:1 | preempted: a Juniper turn started"),
                       act(3, "woke: need:surprise x:1 | failed: empty_llm_response"), act(4, None)])
    assert "1 more thought changed nothing: 12:00." in text
    assert "My own words were not kept for 1 of these 1 thoughts" in text
    assert "(1 more thought cut short, because a conversation with Juniper started.)" in text
    assert "(2 more thoughts failed before I could finish.)" in text


ARMS = {  # what a settled question or signal writes for each group (prime_loop.py, orion/prime/acts.py)
    "question": ("curiosity run 4724aedb2d4e explored the question and wrote a result", "held back as a control (it was never sent)"),
    "signal": ("treated slow curiosity: 3 bids, 1 held by my charge", "control slow curiosity: 3 bids, 1 would have been held")}


@pytest.mark.parametrize("kind", ARMS)
def test_both_groups_of_a_blind_test_give_the_same_text(kind):
    def day(seen, words, why):
        head = 'my question "What moved?" (act act_9)' if kind == "question" else "my slow signal to curiosity (act act_9)"
        rows = [act(1, f"woke: {head}: {seen} | concerns +0 -1 kept 3 | no move | dropped aaaaaaaaaaaa1111 ({why})"),
                act(2, "woke: need:learning x | concerns +0 -0 kept 3 | move curiosity_focus 'What moved?'", minutes=5)]
        return prime_text(rows, [reading(1, words, after={}, dropped=[f"aaaaaaaaaaaa1111 ({why})"], in_view=True)])

    sent, held = ARMS[kind]
    one = day(sent, "The run found it.", "Settled by curiosity run 4724.")
    assert one == day(held, "No run was started for it.", "It was withheld.")
    assert "a test I am part of was in view" in one and "What moved" not in one
    assert "I let go of:" not in one and "changed nothing" not in one


def test_what_was_released_while_a_test_was_in_view_is_not_told():
    row = act(1, "woke: my question \"What moved?\" (act act_9): x | concerns +0 -1 kept 3 | no move")
    released = reading(1, "x", after={}, dropped=["aaaaaaaaaaaa1111 (answered)"], in_view=True)
    assert prime_text([row], [released]) == prime_text([row], [reading(1, "y", in_view=True)])


def test_an_unknown_wake_is_never_quoted():
    text = prime_text([act(1, "woke: zebra control slow thing | concerns +0 -0 kept 3 | move take_on x: 'why it was held back'")])
    assert "something had changed" in text and "zebra" not in text and "held back" not in text


def test_prime_knows_a_test_is_in_view_for_either_group():
    from types import SimpleNamespace as NS

    def state(noms=(), regs=(), changes=()):
        return NS(open_nominations=list(noms), open_regulations=list(regs), pending_changes=list(changes))

    assert not test_in_view(state(changes=[NS(code="letter_written", text="my letter for x")]))
    assert test_in_view(state(noms=[NS(arm="control")])) and test_in_view(state(noms=[NS(arm="treated")]))
    assert test_in_view(state(changes=[NS(code="question_settled", text="my question")]))
    assert test_in_view(state(changes=[NS(code="act_settled", text="my slow signal to curiosity (act a): x")]))


def test_the_ledgers_words_for_a_resting_host_never_reach_the_letter():
    from orion.grammar.acts import RESTING_VOID_NOTE

    step = "project step closed: produced=0"
    plain, rested = (prime_text([act(1, note, verb="make", ref="intention:x")]) for note in (step, f"{RESTING_VOID_NOTE}: {step}"))
    assert plain == rested and "a step on my project made nothing" in rested


def test_the_new_records_read_back_with_words():
    from orion.orion_day.letter_parts import claim_check, record_text
    from orion.schemas.orion_day import PrimeThoughtDayV1

    thought = PrimeThoughtDayV1(act_id="act_1", at=AT, woke="x", reading="A plain thought.")
    assert record_text(thought.model_dump(mode="json")) == "A plain thought."
    m = asyncio.run(gather_orion_day(fx.FakeConn(), DAY)).model_copy(update={"built": BuiltDayV1(prs=[
        BuiltPrV1(number=12, title="Add a lamp", state="merged", opened_by="x", changed="It shines.")])})
    assert any("pr:12" in t.found_in for t in claim_check("I liked PR #12.", m))


def test_asks_regulates_and_arm_labels_are_never_read():
    for word in ("test_before", "prime_thought_attention", "attention_win"):
        assert word not in ws.PRIME_DAY_SQL
    # ``ask`` and ``regulate`` are only looked up to learn whether a question was about a held thing, for either group.
    assert ws.PRIME_DAY_SQL.count("'ask'") == 1 and "SELECT DISTINCT q.goal_ref FROM" in ws.PRIME_DAY_SQL
    text = prime_text([act(1, "woke: need:horizon attention_win:abc | concerns +0 -0 kept 3 | 1 cite(s) not shown: "
                              "attention_win:abc | move regulate down curiosity for 4 h: 'too much' | no move")])
    assert "attention_win" not in text and "regulate" not in text and "too much" not in text


def test_a_promise_is_told_in_its_own_sentence_and_never_by_the_text_every_turn_sees():
    said = 'a promise I made in a curiosity run at 2026-09-29 10:00Z: "I will look at the lamp again"'
    held = {"bbbbbbbbbbbb2222": "a promise I made in a curiosity run (1 promise, harness_turn_trace:x#promises_made[0])"}
    rec = reading(1, "Holding on.", before=held, after=held, added=["bbbbbbbbbbbb2222"], promises={"bbbbbbbbbbbb2222": said})
    assert rec.took_up[0].text == held["bbbbbbbbbbbb2222"]  # S-1.8: the short text stays free of the quote
    text = prime_text([act(1, "woke: need:learning x | no move")], [rec])
    assert text.count("I will look at the lamp again") == 2 and "harness_turn_trace" not in text
    assert "(a promise; still held at the last thought here whose words were kept)" in text


def test_a_promise_is_never_told_without_what_became_of_it():
    cid, lead = "bbbbbbbbbbbb2222", "a promise I made in a chat with Juniper"
    kw = dict(promises={cid: f'{lead}: "I will look at the lamp again"'})
    took = act(1, f"woke: need:learning x | concerns +1 -0 kept 0 | move take_on {cid}: 'now'")
    first = reading(1, "Yes.", before={}, after={cid: lead}, added=[cid], **kw)

    def told(*rows, recs=()):
        return prime_text([took, *rows], [first, *recs])

    later = act(2, "woke: need:learning x | no move", minutes=5)
    gone = reading(2, "Enough.", before={cid: lead}, after={}, dropped=[f"{cid} (done)"], **kw)
    assert "I let it go this day" in told(later, recs=[gone])
    assert "no record says how it ended" in told(later, recs=[reading(2, "Quiet.", before={}, after={})])
    assert "what became of it is not in this record" in told(
        later, act(3, "woke: need:learning x | no move", minutes=9),
        recs=[reading(2, "x", before={}, after={}, in_view=True), reading(3, "Quiet.", before={}, after={})])
    kept = told(act(3, "produced: commit: The lamp is on", verb="make", ref=f"intention:{cid}", minutes=9))
    assert "what came of it has its own line" in kept and kept.count("I will look at the lamp again") == 4
    assert 'look at the lamp again"", which I took on: ' in kept


def test_each_thing_one_thought_took_on_is_said_and_a_thing_left_undecided_is_not_told_as_a_fade():
    a, b = "aaaaaaaaaaaa1111", "bbbbbbbbbbbb2222"
    held = {a: "why the garden sensor went quiet", b: "the lamp"}
    rec = reading(1, "Both.", before=held, after=held)
    text = prime_text([act(1, f"woke: x | concerns +0 -0 kept 2 | move take_on {a}: 'yes' | move take_on {b} not before 18:00: 'later' | move curiosity_focus 'What moved?'"),
                       act(2, "faded: held 2 hours with no decision", verb="predict", ref=f"prime_concern:{b}", minutes=5),
                       act(3, "faded: held 2 hours and what I chose for it was refused", verb="predict", ref=f"prime_concern:{a}", minutes=6)], [rec])
    assert text.count("no record of this day shows it started") == 2 and "I asked my curiosity a question." in text
    assert 'I held "the lamp" and did not decide on it in time.' in text and "fade" not in text
    assert 'I decided about "why the garden sensor went quiet", and what I chose was refused' in text


ASKED = {"investigate": "I asked for one of my threads to be investigated.", "request_review": "I asked my replicant to review a finding."}


@pytest.mark.parametrize("kind", ASKED)
@pytest.mark.parametrize("answered, end, told", [
    (True, None, True),                                                     # accepted, and it is under way
    (True, "no producer close within horizon + 120s grace", True),          # accepted, and the ledger closed the act
    (True, ("failed", "it never started, and it is not tried again"), False),
    (False, None, False),                                                   # sent, and nobody has said that it started
    (False, ("failed", "it never started, and it is not tried again"), False),
    (False, ("refused", "investigations are switched off"), False),
    (False, ("failed", "2 tries at one step gave no usable answer"), True),     # it was reported later
    (False, ("done", None), True)])
def test_work_is_told_as_asked_for_only_when_a_stored_row_shows_that_it_started(kind, answered, end, told):
    from orion.prime.agenda_acts import work_outcome
    from orion.prime.state import UNCONFIRMED
    from orion.schemas.agenda import AgendaWorkV1

    note = end
    if isinstance(end, tuple):
        what = {"outcome": "unclear", "words": "nothing shows it"} if end[0] == "done" else {"reason": end[1]}
        note = work_outcome(AgendaWorkV1(request_id="w1", ask="investigate" if kind == "investigate" else "review", thread_id="t", question="q", finding_ids=["f"],
                                         thought_id="1", asked_at=AT, ended_at=AT, state=end[0], **what))[1]
    thought = act(1, f"woke: x | concerns +0 -0 kept 1 | move {kind}{'' if answered else UNCONFIRMED} thread t: 'why?'")
    asked = {**act(2, note, verb="look", ref="prime_request:w1", minutes=1), "parent_act_id": "act_1"}
    text = prime_text([thought, asked, {**asked, "act_id": "act_3", "parent_act_id": "act_9", "outcome_note": None}])     # and another thought's
    assert (ASKED[kind] in text) is told and "took on" not in text and "act:act_2" not in text
    if not told:
        assert "changed something this record cannot show" in text
    # A look the same thought asked for says nothing about the work, whichever of the two rows comes first (Orion's first review of PR #5927, 4).
    look = {**asked, "act_id": "act_4", "object_ref": "prime_request:l1", "outcome_note": "the look from thing:1 found nothing"}
    for rows in ([asked, look], [look, asked]):
        assert (ASKED[kind] in prime_text([thought, *rows])) is told


def test_a_held_back_thoughts_words_reach_no_other_line():
    """Orion's third review, 1: what a held-back thought took up was quoted by its own move and by a later closing."""
    cid = "cccccccccccc3333"
    rec = reading(1, "x", before={}, after={cid: "the violet zebra"}, added=[cid], in_view=True)
    text = prime_text([act(1, f"woke: need:learning x | concerns +1 -0 kept 0 | move take_on {cid}: 'the violet zebra'"),
                       act(2, "displaced: by x; score 1", verb="predict", ref=f"prime_concern:{cid}", minutes=5)], [rec])
    assert "zebra" not in text and "I took on" not in text and "act:act_1" not in text
    assert "(1 more thought of mine held back" in text and "They are not empty" in text
    assert "I set something I was holding aside" in text
    day = ws.build_prime_day([act(1, "woke: my question \"a\" (act x): y | no move")], [rec])
    assert day.thoughts == [] and day.withheld_thoughts == 1  # nothing to read back either


def test_a_question_s_concern_closes_the_same_way_in_both_groups():
    """Review of 8a8e312fd6: only a sent question can settle a concern, so a later ending was recorded, and counted, only
    for a held-back one."""
    from types import SimpleNamespace as NS

    from orion.prime.acts import settle_concern
    from orion.prime.state import PrimeConcernV1, PrimeStateV1, close_concern

    cid = "aaaaaaaaaaaa1111"
    for end in ("dropped", "lapsed", "faded", "displaced"):
        texts = {}
        for arm in ("treated", "control"):
            c = PrimeConcernV1(concern_id=cid, text="why the garden sensor went quiet", opened_at=AT, last_evidence_at=AT)
            state, _ = settle_concern(PrimeStateV1(concerns=[c]), cid, arm=arm, produced=True, now=AT, note="question act act_9: x")
            state = close_concern(state, state.concerns[0], end=end, now=AT, note=f"{end}: x")
            [r] = state.concern_record
            assert r.end == ("settled" if arm == "treated" else end)
            row = {**act(5, r.note, verb="predict", ref=f"prime_concern:{cid}"), "asked_refs": [f"prime_concern:{cid}"]}
            texts[arm] = prime_text([act(1, "woke: need:learning x | no move"), row], [reading(1, "Calm.")])
        assert texts["treated"] == texts["control"] and "that could show how a blind test went" in texts["control"]


@pytest.mark.parametrize("head, code", [("a chat with Juniper turn (t1) answered my concern: x", "concern_answered"),
                                        ("my concern ran out: x", "concern_lapsed")])
def test_a_thought_woken_by_something_a_question_was_about_is_held_back(head, code):
    """Review of 20340f564d: a sent question can settle the concern, so only a held-back one could wake Prime like this."""
    from orion.prime.wake import wake_fields, wake_note, change

    ref = "prime_concern:aaaaaaaaaaaa1111"
    changes = [change("my letter", code="letter_written", ref=None, at=AT), change(head, code=code, ref=ref, at=AT)]
    words = reading(1, "Juniper told me about the violet zebra.")
    for order in (changes, changes[::-1]):  # the first reason, or one of the others
        row = act(1, f"woke: {order[0].text} | concerns +0 -0 kept 1 | no move{wake_note(wake_fields(order))}")
        plain = prime_text([row], [words])
        assert "violet zebra" in plain and "answered" not in plain and "ran out" not in plain
        held = prime_text([{**row, "asked_refs": [ref]}], [words])
        assert "zebra" not in held and "(1 more thought of mine held back" in held and "act:act_1" not in held
        assert "What I was still holding at the end is not listed" in held


@pytest.mark.parametrize("said", [
    "It was the control.", "My question did not go out.", "My question about the lamp was withheld.", "It wasn't sent.",
    "They held it back.", "My question about the lamp went out.", "My signal was sent."])
def test_a_sentence_that_says_how_a_test_went_is_left_out(said):
    assert ws.unblinded(f"A calm day. {said}") == f"A calm day. {ws.ARM_MARK}"


@pytest.mark.parametrize("said", ["I feel in control.", "Juniper went out to the garden.", "I sent Juniper a note.", "One question stays open."])
def test_ordinary_sentences_are_kept(said):
    assert ws.unblinded(said) == said


def test_a_thought_that_changed_something_is_never_counted_as_quiet():
    text = prime_text([act(1, "woke: need:learning x | concerns +1 -1 kept 0 | no move"),
                       act(2, "woke: need:learning x | concerns +0 -0 kept 1 | move regulate slow curiosity for 4 h: 'x'", minutes=5),
                       act(3, "woke: need:learning x | concerns +0 -0 kept 1 | move refused: curiosity already has a focus", minutes=9)])
    assert "2 more thoughts changed something this record cannot show: 12:00, 12:05." in text
    assert "1 more thought changed nothing: 12:09." in text and "curiosity" not in text


def test_a_promise_that_closed_points_at_its_line_and_one_asked_about_says_nothing():
    cid, lead = "bbbbbbbbbbbb2222", "a promise I made in a chat with Juniper"
    first = reading(1, "Yes.", before={}, after={cid: lead}, added=[cid], promises={cid: f'{lead}: "I will look"'})
    took = act(1, f"woke: need:learning x | concerns +1 -0 kept 0 | move take_on {cid}: 'now'")
    ref = f"prime_concern:{cid}"
    shut = act(2, "settled: answered in a chat", verb="predict", ref=ref, minutes=5)
    text = prime_text([took, shut], [first])
    assert "(a promise; how it ended has its own line)" in text and "I answered " in text and "no record says" not in text
    assert "I chose to take on " in text and "no record of this day shows it started" in text  # the ledger refused the act
    silent = act(2, "no producer close within horizon", verb="predict", ref=ref, minutes=5)
    assert "it closed this day, and no line here says how" in prime_text([took, silent], [first])
    asked = [prime_text([{**r, "asked_refs": [ref]} for r in rows], [first]) for rows in ([took, shut], [took])]
    assert asked[0] == asked[1] and "what became of it is not told" in asked[0]


def test_commits_that_could_not_be_read_are_said():
    m = asyncio.run(gather_orion_day(fx.FakeConn(), DAY))
    pr = BuiltPrV1(number=12, title="Add a lamp", state="merged", opened_by="x", made_with_unread=True)
    assert "who the commits were made with could not be read" in ws.built_section(BuiltDayV1(prs=[pr]), m)


def test_what_is_still_held_is_named_by_the_thought_it_belongs_to():
    rows = [act(1, "woke: need:learning x | no move"), act(2, "woke: need:learning x | no move", minutes=5)]
    assert "still holding after the last of these" in prime_text(rows, [reading(1, "a"), reading(2, "b")])
    assert "after my 12:00 thought, the last one whose words were kept" in prime_text(rows, [reading(1, "a")])
    assert "is not listed" in prime_text(rows, [reading(1, "a"), reading(2, "b", in_view=True)])
    assert "the last of these: nothing." in prime_text(rows, [reading(1, "a"), reading(2, "b", after={})])


def test_no_reason_is_not_told_as_a_reason_and_arm_words_leave_reasons_and_promises():
    cid = "aaaaaaaaaaaa1111"
    row = [act(1, "woke: need:learning x | no move")]
    assert "why:" not in prime_text(row, [reading(1, "a", after={}, dropped=[f"{cid} (no reason given)"])])
    text = prime_text(row, [reading(1, "a", after={}, dropped=[f"{cid} (It was held back as a control.)"],
                                    promises={cid: "I will look. It was never sent."})])
    assert "control" not in text and "never sent" not in text and text.count(ws.ARM_MARK) == 2


def test_a_thing_let_go_after_the_day_is_still_counted_on_the_day_it_closed():
    rows = [act(1, "woke: need:learning x | no move"),
            act(5, "no producer close within horizon", verb="predict", ref="prime_concern:aaaaaaaaaaaa1111")]
    tomorrow = reading(9, "b", after={}, dropped=["aaaaaaaaaaaa1111 (done)"])
    assert "(1 more thing I was holding closed" in prime_text(rows, [reading(1, "a"), tomorrow])


@pytest.mark.parametrize("reason", [
    'ref {"kind": "act", "id": "turn_2e43"} is not usable (kinds: arc, act): Value error, act id must look like act_ + 24 hex',
    "the question cites 4724aedb2d4e outside refs; a curiosity run cannot open an id written in the text",
    "that promise was made in a day letter, not in a chat with Juniper: there is no chat thread to carry a reply back to",
    "some new refusal nobody has listed: held back as a control"])
def test_a_refused_move_is_told_in_fixed_words(reason):
    text = prime_text([act(1, f"woke: need:learning x | concerns +0 -0 kept 1 | move refused: {reason}")])
    assert "I wanted to act and could not: " in text
    for harness in ("Value error", "hex", "4724", "so Hub", "control", "refs"):
        assert harness not in text


def test_the_refusals_of_an_attention_win_reach_the_letter_in_words():
    """The refusals come from the code that writes them, so a reworded one fails here."""
    from datetime import datetime, timezone

    from orion.prime import intention as it
    from orion.prime.state import PrimeConcernV1, PrimeStateV1

    now = datetime(2026, 12, 20, 9, tzinfo=timezone.utc)

    def concern(cid, ref):
        return PrimeConcernV1(concern_id=cid * 16, text="t", event_ref=ref, opened_at=now, last_evidence_at=now)

    first, second = (concern(c, f"attention_win:{n * 8}-0000-0000-0000-000000000000") for c, n in (("a", "1"), ("b", "2")))
    state = PrimeStateV1(concerns=[first, second, concern("c", None)])
    act = it.make_act(first.concern_id, source="attention_win", horizon_sec=3600)
    busy = it.take_on(it.PrimeIntentionsStateV1(), first, why="w", thought_id="t", act=act, horizon_sec=3600,
                      not_before=None, now=now)
    said = ws.refused_words(it.take_on_refusal("b" * 16, state, busy, now, enabled=True))
    assert "I carry one at a time" in said and "a" * 16 not in said
    # The general take-on, a carry turn's promise, and a question that was only an id (2026-12-23).
    own, own2 = concern("c", None), concern("d", "dream_day:2026-12-19#new0")
    carry = concern("e", "turn:x").model_copy(update={"turn_who": "intention"})
    state = PrimeStateV1(concerns=[own, own2, carry])
    act = it.make_act(own.concern_id, source="own_choice", horizon_sec=3600)
    busy = it.take_on(it.PrimeIntentionsStateV1(), own, why="w", thought_id="t", act=act, horizon_sec=3600,
                      not_before=None, now=now)
    from orion.prime.thought import NO_WORDS_LEFT

    twin = own2.model_copy(update={"concern_id": "f" * 16})
    act = it.make_act(twin.concern_id, source="own_choice", horizon_sec=3600)
    ended = it.take_on(it.PrimeIntentionsStateV1(), twin, why="w", thought_id="t", act=act, horizon_sec=3600, not_before=None, now=now)
    stuck = it.finish(ended, ended.open[0].model_copy(update={"event_ref": "dream_day:2026-12-18#new0"}), outcome="let_go", note="x",
                      now=now, cancel_until=now + timedelta(hours=1))
    ended = it.finish(ended, ended.open[0], outcome="let_go", note="x", now=now)
    # A second general take-on waits for its turn since 2026-12-24, so nothing about it is refused. Two about the same thing are.
    alone = state.model_copy(update={"concerns": [own2]})
    assert it.take_on_refusal("d" * 16, state, busy, now, enabled=True) is None
    assert it.take_on_refusal("d" * 16, alone, stuck, now, enabled=True) is None
    same = own2.model_copy(update={"concern_id": "9" * 16})
    for reason, words in ((it.take_on_refusal("9" * 16, state.model_copy(update={"concerns": [own2, same]}),
                                              it.take_on(it.PrimeIntentionsStateV1(), own2, why="w", thought_id="t", act=act, horizon_sec=3600,
                                                         not_before=None, now=now), now, enabled=True), "carrying something about the same thing"),
                          (it.take_on_refusal("e" * 16, state, busy, now, enabled=True), "already doing something I took on"),
                          (it.take_on_refusal("d" * 16, alone, ended, now, enabled=True),
                           "the same thing a short while before"),
                          (NO_WORDS_LEFT, "no words left")):
        assert words in ws.refused_words(reason), reason
    # Older days' records still read.
    assert "following up something else I held" in ws.refused_words("I am already carrying something I chose to follow up (concern x)")
    assert "was not known to have stopped yet" in ws.refused_words("the run was told to stop and that is not confirmed yet")
    assert "not a kind of concern" in ws.refused_words("nothing can carry that concern out: ...")
    assert "none could be asked for" in ws.refused_words("a curiosity run now is not open: curiosity is switched off. The question can still be queued")
    assert "could be taken back" in ws.refused_words("Hub did not say whether my waiting question could be taken back")


def test_closings_with_no_line_are_counted_but_never_a_test_questions():
    rows = [act(i, note, verb="predict", ref=f"prime_concern:{i}") for i, note in enumerate((
        "dropped unresolved: it is quiet", "no producer close within horizon + 120s grace",
        "settled: question act act_9: treated run 4724 wrote a result"))]
    text = prime_text(rows)
    assert "(2 more things I was holding closed this day with no line here." in text and "treated" not in text
    gone = reading(7, "Enough.", before={"0": "the lamp"}, after={}, dropped=["0 (it is quiet)"])
    assert "(1 more thing I was holding closed" in prime_text([*rows, act(7, "woke: x | no move")], [gone])


def test_an_empty_list_of_words_is_not_told_as_words_that_were_never_kept():
    async def empty():
        return []

    m = asyncio.run(gather_orion_day(fx.FakeConn(prime_acts=[act(1, "woke: x | no move")]), DAY, prime_readings=empty))
    text = render_day_input(m).digest_md
    assert "the list that keeps them was empty" in text and "were not kept for" not in text


def test_every_new_ref_resolves_and_the_day_opens_the_record(tmp_path):
    hop = ('{"schema_version":"reminiscence_hop.v1","hop_id":"rm:2026-09-29:what_it_was:abcdef0123","episode":"2026-09-29",'
           '"hop":"what_it_was","period_start":"2026-03-03","period_end":"2026-03-09","note":"[memory] A small week.",'
           '"claims":[],"written_at":"2026-09-29T10:00:00Z"}')
    (tmp_path / LEDGER).write_text(hop + "\n", encoding="utf-8")
    conn = fx.FakeConn(prime_acts=[act(1, "woke: nothing pending | concerns +0 -0 kept 1 | no move")],
                       self_versions=[{"version": 8, "created_at": AT, "content": "I am eight."},
                                      {"version": 7, "created_at": AT - timedelta(days=2), "content": "I am seven."}])

    async def readings():
        return [reading(1, "A plain thought.").model_dump_json(), "not json"]

    async def built(start, end):
        return BuiltDayV1(prs=[BuiltPrV1(number=12, title="Add a lamp", state="merged", opened_by="a Claude session",
                                         made_with=["Cursor"], changed="The lamp turns on.")])

    m = asyncio.run(gather_orion_day(conn, DAY, prime_readings=readings, built_reader=built, self_dir=str(tmp_path)))
    text = render_day_input(m).digest_md
    heads = [text.index(h) for h in (ws.PRIME_HEADING, ws.WAS_AND_IS_HEADING, ws.BUILT_HEADING)]
    assert heads == sorted(heads) and heads[-1] < text.index("## Curiosity")
    for want in ("A plain thought.", "I am eight.", "I am seven.", "A small week.", "made with Cursor", "The lamp turns on."):
        assert want in text
    assert set(extract_refs(text)) <= set(material_ref_records(m))
    assert {"pr:12", "self_definition:8", "rm:2026-09-29:what_it_was:abcdef0123", "act:act_1"} <= set(extract_refs(text))


def test_failed_reads_name_the_gap():
    async def down(*_):
        raise ConnectionError("down")

    m = asyncio.run(gather_orion_day(fx.FakeConn(prime_acts=[act(1, "woke: x | no move")]), DAY, prime_readings=down,
                                     built_reader=down, self_dir="/nonexistent"))
    text = render_day_input(m).digest_md
    assert m.sources["built"].status == m.sources["reminiscence"].status == "error"
    assert "built (" in text and "reminiscence (" in text and "could not be read: ConnectionError" in text


def test_a_bad_line_never_hides_the_others():
    good = reading(1, "ok").model_dump_json()
    records, bad = parse_readings([b"{", good.encode(), good])
    assert len(records) == 2 and bad == 1
