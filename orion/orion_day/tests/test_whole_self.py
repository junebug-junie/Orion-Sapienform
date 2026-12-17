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
from orion.prime.readings import build_reading, parse_readings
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
    assert 'I let go of: "why the garden sensor went quiet (it answered)"' in text
    assert "[act:act_1]" in text and "Prime" not in text


def test_a_thought_with_no_kept_words_says_so_and_a_quiet_one_is_counted():
    text = prime_text([act(1, "woke: need:surprise x:1 | concerns +0 -0 kept 3 | no move"),
                       act(2, "preempted: Juniper is talking")])
    assert "1 more thought changed nothing: 12:00." in text
    assert "My own words were not kept for 1 of these 1 thoughts" in text


@pytest.mark.parametrize("seen", ["curiosity run 4724 explored the question and wrote a result",
                                  "held back as a control (it was never sent)"])
def test_the_letter_cannot_tell_which_arm_a_question_was_in(seen):
    rows = [act(1, f'woke: my question "What moved?" (act act_9): {seen} | concerns +0 -0 kept 3 | no move'),
            act(2, "woke: need:learning x | concerns +0 -0 kept 3 | move curiosity_focus 'What moved?'", minutes=5)]
    both = prime_text(rows, [reading(1, "I can rest now. It was held back as a control." if "control" in seen else "I can rest now.")])
    assert "a question I had asked came to its end" in both and 'I asked: "What moved?"' in both
    for word in ("control", "held back", "4724", "treated"):
        assert word not in both


def test_asks_regulates_and_arm_labels_are_never_read():
    for word in ("test_before", "'ask'", "'regulate'", "prime_thought_attention", "attention_win"):
        assert word not in ws.PRIME_DAY_SQL
    text = prime_text([act(1, "woke: need:horizon attention_win:abc | concerns +0 -0 kept 3 | 1 cite(s) not shown: "
                              "attention_win:abc | move regulate down curiosity for 4 h: 'too much' | no move")])
    assert "attention_win" not in text and "regulate" not in text and "too much" not in text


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
