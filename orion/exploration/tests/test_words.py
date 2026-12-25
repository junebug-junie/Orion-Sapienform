"""A stored ref says what its row says, or why it says nothing (issues #5717 and #5744)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from orion.exploration import words as w
from orion.exploration.words import FINDING_WORDS_MAX, Words, finding_words, read_finding_words, read_words
from orion.understanding.sql import BODY_SQL, EVENTS_BY_ID_SQL

AT = datetime(2026, 12, 20, 9, tzinfo=timezone.utc)
M = "memory_episode:"


def event(ref, label="", **more):
    kind, _, ident = ref.partition(":")
    return {"event_id": ref, "source_kind": kind, "source_ref": ident, "occurred_at": AT, "label": label, "verdict": None, "payload_json": {},
            "correlation_id": None, "source_table": None, "subject_ref": None, "related_refs": [], **more}


def memory(ident, statement, status="active", invalid_at=None):
    return {"id": ident, "statement": statement, "status": status, "invalid_at": invalid_at}


def database(tables, *, broken=()):
    """Rows by statement, as the reader asks for them."""
    asked = []

    async def rows(sql, params):
        asked.append(sql)
        if sql in broken:
            raise PermissionError("denied")
        wanted = set(params.get("ids") or params.get("refs") or ())
        got = tables.get(sql, [])
        return [r for r in got if sql == w.ENERGY_SQL or str(r.get("id") or r.get("event_id") or r.get("ref")) in wanted]
    rows.asked = asked
    return rows


def read(tables, *refs, broken=(), **kw):
    return asyncio.run(read_words(database(tables, broken=broken), refs, **kw))


def test_each_thing_says_what_its_own_row_says():
    got = read({
        w.MEMORY_SQL: [memory("a", "The fan rattles\n at night."), memory("b", "The fan is quiet.", "superseded")],
        w.REFERENT_SQL: [{"id": "node-1", "name": "place:the garage"}],
        w.WANT_SQL: [{"id": "w1", "words": "I want to hear the fan", "status": "active"}, {"id": "w2", "words": "I want a garden", "status": "let_go"}],
        w.PROJECT_SQL: [{"id": "p1", "title": "A guessing game", "status": "active"}],
        w.ENERGY_SQL: [{"id": "hecate:20261220T09", "host": "hecate", "hour_start": AT, "rest_wh": 80.4, "above_rest_wh": 12.6}],
        w.ORGAN_SQL: [{"id": "reading_turn", "n": 12, "at": AT}],
        w.SCOUT_SQL: [{"id": "s1", "region_id": "chronicle:retro_look", "status": "changed", "surprise_nats": 4.21, "reason": None}],
        EVENTS_BY_ID_SQL: [event("finding_bet:f", "The fan will fail this week")],
    }, M + "a", M + "b", "referent:node-1", "want:w1", "want:w2", "project:p1", "energy_hour:hecate:20261220T09", "organ:reading_turn",
        "scout_look:s1", "finding_bet:f", "prior:self:sleeps-badly", "reading_concept:tidal-power")
    assert {r: x.text for r, x in got.items()} == {
        M + "a": "The fan rattles at night.",
        M + "b": "(replaced) The fan is quiet.",
        "referent:node-1": "place:the garage",
        "want:w1": "I want to hear the fan", "want:w2": "(let_go) I want a garden",
        "project:p1": "A guessing game",
        "energy_hour:hecate:20261220T09": "hecate in the hour from 2026-12-20 09:00 UTC: 80 Wh at rest and 13 Wh above it",
        "organ:reading_turn": "reading turn: 12 records in the last 7 days, the newest from 2026-12-20 09:00 UTC",
        "scout_look:s1": "retro look was changed, 4.2 nats against its own forecast",
        "finding_bet:f": "The fan will fail this week",
        "prior:self:sleeps-badly": "self sleeps badly", "reading_concept:tidal-power": "tidal power"}
    assert [r for r, x in got.items() if x.replaced] == [M + "b"] and all(x.ref == r for r, x in got.items())


def test_a_record_with_no_words_says_why_and_never_its_id():
    got = read({w.MEMORY_SQL: [memory("num", "12 / 31")],
                w.ENERGY_SQL: [{"id": "hecate:20261220T09", "host": "hecate", "hour_start": AT, "rest_wh": None, "above_rest_wh": 1.0}],
                EVENTS_BY_ID_SQL: [event("gpu_wait:g"), event("visual_run:v"), event("chat_turn:t")]},
               M + "num", M + "gone", "energy_hour:hecate:20261220T09", "energy_hour:not-an-hour", "gpu_wait:g", "visual_run:v", "chat_turn:t",
               "prior:9f3a2b7c", "graph_node:4", "made_up:1", "dream_hypothesis:h", "feeling_transition:i", "act:none")
    assert {r: x.why for r, x in got.items()} == {
        M + "num": "no_content", M + "gone": "not_found", "energy_hour:hecate:20261220T09": "fields_missing", "energy_hour:not-an-hour": "not_found",
        "gpu_wait:g": "bookkeeping", "visual_run:v": "no_content", "chat_turn:t": "body_missing", "prior:9f3a2b7c": "no_name",
        "graph_node:4": "only_in_the_graph", "made_up:1": "unknown_kind", "dream_hypothesis:h": "held", "feeling_transition:i": "held",
        "act:none": "no_content"}
    assert not any(x.text for x in got.values())


def test_a_name_leaves_its_hash_and_its_date_out():
    got = read({}, "prior:0cc1db4157a3-compaction-downstream-of-dream", "prior:self:my-body-map-records-writes-20261224", "prior:decade-facade")
    assert [got[r].text for r in sorted(got)] == ["compaction downstream of dream", "decade facade", "self my body map records writes"]


def test_a_year_is_part_of_a_name():
    """468 of the 12,861 names on stored links hold one (2026-12-25), such as these. Without it "refugee convention" is another thing."""
    got = read({}, "reading_concept:1951-refugee-convention", "prior:self:my_2025_origin_corpus_is_readable_20261125")
    assert [got[r].text for r in sorted(got)] == ["self my 2025 origin corpus is readable", "1951 refugee convention"]


def test_words_made_from_an_id_say_so():
    ref = "prior:self:my-body-map-records-writes-20261224"
    got = read({w.MEMORY_SQL: [memory("a", "The fan rattles")]}, ref, M + "a")
    assert got[ref].named and not got[M + "a"].named and not read({}, "prior:9f3a2b7c")["prior:9f3a2b7c"].named
    said = finding_words(finding("connection", ref, "m:b", "m:c"), ABC | {ref: got[ref]}).text
    assert said.startswith('the belief named "self my body map records writes" and the memory "The house')


def test_a_held_kind_is_held_by_any_name():
    got = read({w.ORGAN_SQL: [{"id": "feeling_transition", "n": 9, "at": AT}],
                w.SCOUT_SQL: [{"id": "s", "region_id": "chronicle:feeling_transition", "status": "changed", "surprise_nats": 4.0, "reason": None}]},
               "organ:feeling_transition", "scout_look:s", "feeling_transition:x")
    assert {x.why for x in got.values()} == {"held"}


def test_words_or_a_reason_and_never_both_or_neither():
    for text, why in (("", None), ("words", "not_found")):
        with pytest.raises(ValueError):
            Words("a:1", "a", text, why)


def test_a_chat_is_said_with_its_speaker_and_stays_in_the_database_when_asked():
    tables = {EVENTS_BY_ID_SQL: [event("chat_turn:t", payload_json={"speaker": "juniper"})],
              BODY_SQL["chat_turn"][1]: [{"ref": "t", "id": "t", "prompt": "Is the car charged?", "response": "Not yet."}]}
    said = read(tables, "chat_turn:t")["chat_turn:t"]
    assert "Is the car charged?" in said.text and "Not yet." in said.text and said.kind == "chat turn" and not said.text.startswith("chat turn:")
    rows = database(tables)
    kept = asyncio.run(read_words(rows, ["chat_turn:t"], private=False))["chat_turn:t"]
    assert (kept.text, kept.why) == ("", "private_chat") and rows.asked == []


def test_a_memory_statement_stays_in_the_database_when_asked():
    rows = database({w.MEMORY_SQL: [memory("a", "Juniper said the car is not charged yet")]})
    kept = asyncio.run(read_words(rows, [M + "a"], private=False))[M + "a"]
    assert (kept.text, kept.why) == ("", "private_memory") and rows.asked == []


def test_a_persons_name_stays_in_the_database_when_asked_and_a_place_does_not():
    rows = database({w.REFERENT_SQL: [{"id": "n1", "name": "person:ada"}, {"id": "n2", "name": "place:garage"}]})
    kept = asyncio.run(read_words(rows, ["referent:n1", "referent:n2"], private=False))
    assert {r: (x.text, x.why) for r, x in kept.items()} == {"referent:n1": ("", "private_name"), "referent:n2": ("place:garage", None)}
    assert asyncio.run(read_words(rows, ["referent:n1"]))["referent:n1"].text == "person:ada"


def test_an_act_says_what_its_event_says():
    got = read({EVENTS_BY_ID_SQL: [event("prime_thought:act_1", "The garage was cold again"), event("reading_turn:act_2", "completed: https://e.org")]},
               "act:act_1", "act:act_2")
    assert (got["act:act_1"].kind, got["act:act_1"].text) == ("prime thought", "The garage was cold again")
    assert got["act:act_2"].why == "body_missing" and set(got) == {"act:act_1", "act:act_2"}


def test_a_kind_that_can_not_be_read_costs_only_itself():
    got = read({w.REFERENT_SQL: [{"id": "n", "name": "place:garage"}]}, M + "a", "referent:n", "finding_bet:f", broken=(w.MEMORY_SQL, EVENTS_BY_ID_SQL))
    assert got[M + "a"].why == got["finding_bet:f"].why == "unread: PermissionError" and got["referent:n"].text == "place:garage"
    got = read({EVENTS_BY_ID_SQL: [event("chat_turn:t"), event("finding_bet:f", "A bet")]}, "chat_turn:t", "finding_bet:f",
               broken=(BODY_SQL["chat_turn"][1],))
    assert got["chat_turn:t"].why == "unread: PermissionError" and got["finding_bet:f"].text == "A bet"


def test_words_are_bounded_and_carry_no_null_byte():
    got = read({w.MEMORY_SQL: [memory("a", "x\x00y " * 400)]}, M + "a")[M + "a"]
    assert len(got.text) == w.WORDS_MAX and got.text.endswith("…") and "\x00" not in got.text


def test_the_reader_never_asks_for_what_is_hidden_of_a_sentinels_look():
    assert "picked_by" not in w.SCOUT_SQL and "reach" not in w.SCOUT_SQL


# --- findings --------------------------------------------------------------------------------------------------------------


def finding(kind, *things, measure=1.0, evidence=(), **detail):
    return {"finding_id": "f", "kind": kind, "things": list(things), "evidence_refs": list(evidence), "measure": measure, "measure_json": detail}


def told(**said):
    return {r.replace("_", ":", 1): Words(r.replace("_", ":", 1), "memory", t, replaced=t.startswith("(replaced)")) for r, t in said.items()}


ABC = told(m_a="The fan rattles", m_b="Juniper oiled the fan", m_c="The house was quiet")


def test_each_kind_of_finding_is_one_sentence_without_ids():
    def text(f, words=ABC):
        got = finding_words(f, words)
        assert got.why is None and [p.ref for p in got.parts] == w.finding_refs(f)
        assert not any(r in got.text for r in words)
        return got.text
    assert text(finding("connection", "m:a", "m:b", "m:c")) == (
        'the memory "The fan rattles" and the memory "The house was quiet" are joined through the memory "Juniper oiled the fan", by 1 separate stored link')
    assert text(finding("connection", "m:a", "m:b", "m:c", measure=2.0)).endswith(", by 2 separate stored links")
    assert text(finding("bridge", "m:a", "m:b", "m:c")).endswith("and no record joined them when this was found")
    # As stored: a revised memory keeps the time of the one it replaces, so the measure is 0 and says nothing.
    assert text(finding("contradiction", "m:a", "m:c", measure=0.0, stood_days=0.0)) == (
        'the memory "The fan rattles" replaced the memory "The house was quiet"')
    assert text(finding("gap", "m:a", silent_days=9.5, usual_days=3.0, usual_from="own")).endswith(
        "had been silent for 9.5 days when this was found, and up to 3.0 days is usual for it")
    assert text(finding("gap", "m:a", silent_days=9, usual_days=3, usual_from="kind")).endswith("usual for its kind")
    assert text(finding("convergence", "m:a", measure=3, organs=["dream", "memory", "reading"])).startswith("3 organs wrote about the memory")
    look = {"scout_look:s": Words("scout_look:s", "sentinel look", "retro look was changed")}
    assert text(finding("deviation", "chronicle:retro_look", evidence=["scout_look:s", "x:1"]), look) == (
        'something changed: the sentinel look "retro look was changed"')


@pytest.mark.parametrize("f, why", [
    (finding("connection", "m:gone", "m:b", "m:c"), "no_words: m:gone: not_found"),
    (finding("connection", "m:a", "m:gone", "m:c"), "no_words: nothing that joins them has words"),
    (finding("connection", "m:a", "m:same", "m:c"), "same_record: what joins them is one of them"),
    (finding("connection", "m:old", "m:b", "m:c"), "replaced: m:old"),
    (finding("contradiction", "m:old", "m:c"), "replaced: m:old"),
    (finding("gap", "m:a"), "fields_missing"),
    (finding("something_new", "m:a"), "unknown_kind"),
    (finding("gap", "m:unasked", silent_days=1, usual_days=1), "no_words: m:unasked: not_read")])
def test_a_finding_that_can_not_be_said_says_why(f, why):
    words = ABC | told(m_old="(replaced) The fan is quiet", m_same="The fan rattles") | {"m:gone": Words("m:gone", "memory", why="not_found")}
    got = finding_words(f, words)
    assert (got.text, got.why) == ("", why) and got.parts


def test_a_correction_may_be_of_a_memory_that_was_replaced():
    got = finding_words(finding("contradiction", "m:a", "m:old"), ABC | told(m_old="(replaced) The fan is quiet"))
    assert "(replaced) The fan is quiet" in got.text


def test_a_long_path_counts_what_it_does_not_say_and_stays_bounded():
    words = {f"m:{i}": Words(f"m:{i}", "memory", f"{i} " + "word " * 80) for i in range(5)} | {"m:5": Words("m:5", "memory", why="not_found")}
    got = finding_words(finding("connection", "m:0", "m:1", "m:5", "m:2", "m:3", "m:4"), words)
    assert "and 2 more, by " in got.text and len(got.text) <= FINDING_WORDS_MAX


def test_findings_are_read_with_one_statement_for_each_kind_of_thing():
    rows = database({w.MEMORY_SQL: [memory(x, f"Memory {x} of the fan") for x in "abc"]})
    fs = [{**finding("connection", M + "a", M + "b", M + "c"), "finding_id": "f1"}, {**finding("contradiction", M + "a", M + "c"), "finding_id": "f2"}]
    got = asyncio.run(read_finding_words(rows, fs))
    assert set(got) == {"f1", "f2"} and all(x.text for x in got.values()) and rows.asked == [w.MEMORY_SQL]
    assert asyncio.run(read_finding_words(rows, [])) == {} and len(rows.asked) == 1
