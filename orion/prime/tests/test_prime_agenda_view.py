"""The agenda in plain words (orion/prime/agenda_view.py, issue #5158): what the Hub panel and ``dig`` print."""

from __future__ import annotations

import re
from typing import get_args

import pytest

from orion.prime import agenda as ag
from orion.prime import agenda_view as av
from orion.prime import processes as pr
from orion.prime.tests.agenda_world import CHARGER, DOCK, H, NIGHT, REGION, T0, TALK, WORDS, busy, finding, long_one
from orion.schemas.agenda import AgendaAnswerV1, AgendaItemV1, AgendaSupportV1, AgendaThreadV1, CommissionedLookV1


def names(model, field):
    out = []
    for a in (model.model_fields[field].annotation, *get_args(model.model_fields[field].annotation)):
        out += [x for x in get_args(a) if isinstance(x, str)] if not isinstance(a, str) else []
    return set(out)


@pytest.mark.parametrize("model, field, words", [
    (AgendaSupportV1, "no_support", av.NOT_COUNTED), (AgendaThreadV1, "ripe_reason", av.READY), (AgendaAnswerV1, "action", av.ANSWERED),
    (AgendaItemV1, "outcome", av.OUTCOME), (CommissionedLookV1, "state", av.LOOK),
    (AgendaSupportV1, "no_support", pr.NO_SUPPORT_WORDS), (AgendaThreadV1, "ripe_reason", pr.RIPE_WORDS)])
def test_every_name_the_schema_allows_has_words(model, field, words):
    assert names(model, field) == set(words)


def test_every_cap_that_counts_what_it_drops_has_words():
    source = open(ag.__file__, encoding="utf-8").read()
    assert set(re.findall(r'(?:\bcut\(|dropped\[)"(\w+)"', source)) == set(av.DROPPED)


def rows(v):
    return {f["finding_id"]: f for t in v["threads"] for f in t["findings"]}


def test_a_thread_says_why_it_is_ready_and_which_findings_count_once():
    v = av.view(busy(), WORDS)
    ready, seen = v["threads"]
    assert (ready["ready"], ready["why"]) == (True, "Ready: findings from 2 separate sources point at it.")
    f = rows(v)
    assert f["f1"]["source"] == f["f4"]["source"] != f["f2"]["source"]
    assert f["f1"]["same_source_as"] == [f["f4"]["label"]] and f["f2"]["same_source_as"] == []
    assert f["f3"]["source"] is None and f["f3"]["not_counted"] == "it comes from a look Prime asked for"
    assert seen["why"].startswith("Prime has seen it. It waits for something new") and not seen["ready"]
    assert f["f5"]["answer"]["by"] == "Prime" and f["f5"]["answer"]["reason"] == "the runs stopped after the update"


def test_a_forming_thread_says_what_it_waits_for():
    a = ag.admit(ag.new_agenda(T0), [finding("x", [DOCK], "x")], held={DOCK}, now=T0)
    assert av.view(a)["threads"][0]["why"] == "It waits for findings from 2 separate sources. It has 1."


def test_the_answers_a_thread_takes_are_the_ones_the_rules_take():
    """Each action that is offered is accepted by orion/prime/agenda.py, and accept and split are offered only where they can be."""
    a = busy()
    ready, changed = av.view(a)["threads"]
    assert "accept" in changed["can"] and "accept" not in ready["can"] and "split" in ready["can"] and "split" not in changed["can"]
    for t, other in ((ready, changed), (changed, ready)):
        open_ = [f["item_id"] for f in t["findings"] if f["can_answer"]]
        for action in t["can"]:
            extra = {"join": {"with_thread_id": other["thread_id"]}, "split": {"item_ids": open_[:1]},
                     "narrow": {"domains": ["memory"]}}.get(action, {})
            said = AgendaAnswerV1(action=action, at=T0 + 2 * H, by="juniper", thread_id=t["thread_id"], reason="because", **extra)
            _, refused = ag.answer(a, [said], shown_threads=None, shown_items=None, now=T0 + 2 * H)
            assert not refused, (action, refused[0].why)
    for k in av.view(a)["looks"]:
        for action in ("narrow", "widen", "stop"):
            said = AgendaAnswerV1(action=action, at=T0 + 2 * H, by="juniper", reason="because", domains=["memory"] if action == "narrow" else [],
                                  applies_to=[f"prime_request:{k['request_id']}"])
            assert (not ag.answer(a, [said], shown_threads=None, shown_items=None, now=T0 + 2 * H)[1]) == (action in k["can"])


def test_looks_refusals_ends_and_drops_are_told():
    v = av.view(busy(), WORDS)
    assert {k["request_id"]: k["became"] for k in v["looks"]} == {"look-asked": "no explorer has taken it yet", "look-done": "ended", "look-no": "refused"}
    done = next(k for k in v["looks"] if k["request_id"] == "look-done")
    assert done["findings"] == ["“the dock” and “the charger” are joined through “chat: did the car charge?”"] and done["can"] == []
    assert next(k for k in v["looks"] if k["request_id"] == "look-asked")["can"] == ["narrow", "widen", "stop"]
    assert [r["why"] for r in v["refused"]] == ["the thread to join it with is not open"]
    assert v["over"][0]["ended"]["outcome"] == "set_aside" and v["over"][0]["answer"]["by"] == "Juniper"
    assert {"what": "open findings", "n": 7} in v["dropped"]


def test_a_label_gets_words_also_for_the_record_that_joins_and_for_a_ref_that_was_cut():
    assert av.say(f"{DOCK} and {NIGHT} are joined through {CHARGER}, {TALK}", [DOCK, NIGHT], WORDS) == (
        "“the dock” and “The car did not charge on Saturday night” are joined through “the charger”, “chat: did the car charge?”")
    assert av.say(f"{REGION} changed: 4.2 nats", [REGION]) == "the “curiosity run” records changed: 4.2 nats"
    assert av.say(f"{DOCK} and {NIGHT[:30]}", [DOCK, NIGHT], WORDS).endswith("“The car did not charge on Saturday night” ...")
    assert av.say(f"{DOCK} has been silent", []) == "referent 11111111 has been silent"
    assert av.say("4 organs wrote about it: chat_turn", []) == "4 organs wrote about it: chat_turn"


def test_every_ref_the_view_prints_is_asked_for():
    joins = "curiosity_run:only-in-the-label"     # a hub: it is in no finding's own refs
    a = ag.admit(ag.new_agenda(T0), [finding("x", [DOCK], f"{DOCK} and want:a are joined through {joins}")], held={DOCK}, now=T0)
    assert joins in av.refs_of(a)
    assert av.refs_of(a, a.threads[0].thread_id) == av.refs_of(a) and av.refs_of(a, "another") == []
    asked = av.refs_of(busy())
    assert {DOCK, NIGHT, TALK, CHARGER, REGION} <= set(asked) and len(asked) == len(set(asked))
    assert all("0123456789abcdef0" not in f["label"] for f in rows(av.view(long_one())).values())


def test_the_words_query_keeps_a_hostile_ref_inside_its_quotes():
    sql = av.words_sql(["referent:x'); DROP TABLE a; --", "memory_episode:not-a-uuid", "chat_turn:a" + chr(92), "want:b" + chr(10)])
    assert "regexp_replace(words, '[[:space:]]+'" in sql, "a line break in a memory would break the reader of psql's output"
    assert "'referent:x''); DROP TABLE a; --'" in sql and chr(92) not in sql and "want:b" not in sql
    assert "FROM episode_memory WHERE" not in sql, "a bad uuid would fail the whole read"
    assert av.words_sql([]) is None


def test_the_rows_become_words():
    got = av.words_of([{"ref": DOCK, "words": "topic:car-dock"}, {"ref": "referent:b", "words": "pr:4192"}, {"ref": "referent:c", "words": "file:a/b.py"},
                       {"ref": NIGHT, "words": "a\n b" + "x" * 300}, {"ref": TALK, "words": ""}])
    assert got[DOCK] == "car dock" and got["referent:b"] == "PR #4192" and got["referent:c"] == "a/b.py"
    assert got[NIGHT].startswith("a bx") and len(got[NIGHT]) == av.WORDS_CAP and TALK not in got
