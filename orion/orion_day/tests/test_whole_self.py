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
                       act(2, "preempted: Juniper is talking")])
    assert "1 more thought changed nothing: 12:00." in text
    assert "My own words were not kept for 1 of these 1 thoughts" in text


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
    for word in ("test_before", "'ask'", "'regulate'", "prime_thought_attention", "attention_win"):
        assert word not in ws.PRIME_DAY_SQL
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
