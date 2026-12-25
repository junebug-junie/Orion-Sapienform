from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.expecting.misses import Miss
from orion.schemas.understanding import UnderstandingCitationV1, UnderstandingClaimV1
from orion.understanding.gather import GatheredEvent
from orion.understanding.prompt import Concern, UnderstandingReplyError, build_prompt, parse_reply
from orion.understanding.verify import as_candidate, verify

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
TEXT = "Juniper is waiting on the cabinet fan before the next run."


def shown_event(event_id, text="prime thought: the fan is late", hours=2):
    return GatheredEvent(event_id, "prime_thought", "prime", NOW - timedelta(hours=hours), text)


def old_claim(claim_id, event_id, text=TEXT, concern=None):
    cite = UnderstandingCitationV1(event_id=event_id, source_kind="prime_thought", occurred_at=NOW - timedelta(days=3), label="an older thought")
    return UnderstandingClaimV1(claim_id=claim_id, claim_text=text, citations=[cite], concern_id=concern)


SHOWN = build_prompt([shown_event("ev-a"), shown_event("ev-b", "dream day: a quiet workshop", 30)], as_of=NOW,
                     concerns=[Concern("k1", "is the fan\nlate?")], previous=[old_claim("uc_1", "ev-a", concern="k1"), old_claim("uc_2", "ev-old")],
                     standing={"ev-old": "an older\nthought, as it reads today"}, situation=["Juniper is at work"])
NEW = "The fan is late, so the run waits for me too."
ITEM = {"text": NEW, "evidence": ["E1", "E2"], "concern": "C1", "replaces": None}


def parse(reply):
    return parse_reply(reply if isinstance(reply, str) else json.dumps(reply), SHOWN)


def test_the_prompt_shows_handles_and_never_a_stored_id():
    for stored in ("ev-a", "ev-b", "ev-old", "k1", "uc_1", "uc_2"):
        assert stored not in SHOWN.prompt
    assert SHOWN.events == {"E1": "ev-a", "E2": "ev-b", "E3": "ev-old"}
    for line in ("E1 (2 h ago) prime thought: the fan is late", "C1 is the fan late?", f"P1 [from E1; about C1] {TEXT}",
                 "E3 (3 days ago) an older thought, as it reads today", f"P2 [from E3] {TEXT}", "Juniper is at work"):
        assert line in SHOWN.prompt.splitlines()


def rows_for(*event_ids):
    return {i: {"event_id": i, "source_kind": "prime_thought", "occurred_at": NOW - timedelta(days=3), "label": "the fan is late",
                "verdict": None, "payload_json": {}} for i in event_ids}


def test_an_older_event_shows_the_words_it_has_today_or_is_not_shown():
    """The label stored with a citation is what the event said then. A memory invalidated since must not come back."""
    both = old_claim("uc_both", "ev-a").model_copy(update={"citations": [*old_claim("x", "ev-a").citations, *old_claim("x", "ev-gone").citations]})
    got = build_prompt([shown_event("ev-a")], as_of=NOW, standing={"ev-old": "x" * 400},
                       previous=[old_claim("uc_old", "ev-old"), both, old_claim("uc_lost", "ev-gone")])
    lines = got.prompt.splitlines()
    assert "an older thought" not in got.prompt  # the stored label is never shown
    assert "E2 (3 days ago) " + "x" * 279 + "…" in lines  # cut at 280
    assert f"P2 [from E1] {TEXT}" in lines  # the link to the event that is gone is left out
    assert got.events == {"E1": "ev-a", "E2": "ev-old"}
    assert [c.claim_id for c in got.previous.values()] == ["uc_old", "uc_both"]  # no handle for a claim with nothing to show
    # the claim that was not shown still leaves the picture, for its lost evidence and not for the model's silence
    kept = parse_reply(json.dumps({"keep": ["P1", "P2"]}), got)
    done = verify(kept.candidates, version_id="v", events=rows_for("ev-a", "ev-old"), bodies={}, concern_ids=[],
                  previous=[old_claim("uc_old", "ev-old"), both, old_claim("uc_lost", "ev-gone")], as_of=NOW)
    assert done.outcome == "version"
    assert [(d.claim_id, d.reason) for d in done.dropped] == [("uc_lost", "evidence_expired")]


def test_a_picture_cannot_be_shown_without_todays_words():
    with pytest.raises(ValueError):
        build_prompt([], as_of=NOW, previous=[old_claim("uc_1", "ev-old")])


def test_an_empty_run_says_none_and_not_a_blank():
    assert build_prompt([], as_of=NOW).prompt.count(":\nnone") == 5


@pytest.mark.parametrize("reply", [
    {"claims": [ITEM]}, {"semantic_synthesis": [ITEM]}, {"semantic_synthesis": {"claims": [ITEM]}},
    {"mind": {"semantic_synthesis": [ITEM]}}, {"claims": [], "semantic_synthesis": [ITEM]}, [ITEM], ITEM,
    "Here it is:\n```json\n" + json.dumps({"claims": [ITEM]}) + "\n```",
    "The shape:\n```\n{\"note\": \"an example\"}\n```\nMy answer:\n```json\n" + json.dumps({"claims": [ITEM]}) + "\n```",
    "```\nnot json at all\n```\n```json\n" + json.dumps({"claims": [ITEM]}) + "\n```",
])
def test_every_known_shape_gives_the_same_claim(reply):
    (claim,) = parse(reply).candidates
    assert (claim.text, claim.event_ids, claim.concern_id, claim.carried_from_claim_id) == (NEW, ("ev-a", "ev-b"), "k1", None)


@pytest.mark.parametrize("reply", ["", "I see no change.", {}, {"diagnostics": {"notes": ["x"]}}, {"mind": {}}, [], ["text"],
                                   {"thoughts": "x"}, {"claims": "none"},
                                   '{"claims": [{"text": "cut off', '[{"text": "a", "evidence": ["E1"]}, {"text"',
                                   # it keeps, writes and drops nothing, and does not say that nothing changed
                                   {"claims": []}, {"nothing_changed": False}, {"keep": []}, {"keep": ["P9"]},
                                   {"dropped": [{"claim": "P7", "reason": "resolved"}]}, {"nothing_changed": "no"},
                                   pytest.param("[" * 100_000, id="deep-list"), pytest.param('{"a":' * 100_000, id="deep-object")])
def test_a_reply_with_no_answer_is_an_error(reply):
    with pytest.raises(UnderstandingReplyError):
        parse(reply)


def test_nothing_changed_is_not_the_same_as_no_claims():
    assert parse({"nothing_changed": True}).candidates is None
    assert parse({"nothing_changed": True, "keep": ["P1"], "claims": []}).candidates is None
    assert parse({"nothing_changed": "true"}).candidates is None  # the 9B writes the word as often as the value
    # "nothing changed" with a new claim beside it: every shown claim stands and the new one is added
    assert [c.carried_from_claim_id for c in parse({"nothing_changed": True, "claims": [ITEM]}).candidates] == ["uc_1", "uc_2", None]
    # ... and a claim it replaces is not also kept as it stood
    rewrite = parse({"nothing_changed": True, "claims": [{**ITEM, "replaces": "P2"}]}).candidates
    assert [(c.carried_from_claim_id, c.event_ids) for c in rewrite] == [("uc_1", ("ev-a",)), ("uc_2", ("ev-a", "ev-b"))]


def test_a_drop_can_come_alone_or_with_nothing_changed():
    drop = {"claim": "P1", "reason": "resolved", "detail": "the fan came"}
    alone = parse({"dropped": [drop]})
    assert (alone.candidates, [d.claim_id for d in alone.drops]) == ((), ["uc_1"])
    # "nothing changed, but drop P1": every other shown claim stands as it was
    rest = parse({"nothing_changed": True, "dropped": [drop]})
    assert rest.candidates == (as_candidate(SHOWN.previous["P2"]),) and [d.claim_id for d in rest.drops] == ["uc_1"]


def test_kept_claims_come_back_word_for_word_and_a_replacement_wins():
    got = parse({"keep": ["P1", "P2", "P9"], "claims": [{**ITEM, "text": "The fan came and the run can start.", "replaces": "P1"}]})
    assert [(c.carried_from_claim_id, c.text) for c in got.candidates] == [
        ("uc_2", TEXT), ("uc_1", "The fan came and the run can start.")]
    assert got.candidates[0].event_ids == ("ev-old",)


def test_drops_keep_the_reason_the_model_gave():
    got = parse({"keep": ["P2"], "dropped": [{"claim": "P1", "reason": "Resolved", "detail": "the fan came"}, {"claim": "P7"}, "P2",
                                             {"claim": "P1", "reason": "contradicted"}]})
    # the first word on a claim stands; a handle alone is a drop with no reason; a claim nobody was shown is no drop
    assert [(d.claim_id, d.reason, d.detail) for d in got.drops] == [("uc_1", "resolved", "the fan came"), ("uc_2", "", None)]
    assert got.candidates == ()  # the drop of P2 wins over its keep


def test_a_drop_is_read_however_it_is_written_and_wins_over_a_keep():
    bare = parse({"nothing_changed": True, "dropped": ["P2"]})
    assert bare.candidates == (as_candidate(SHOWN.previous["P1"]),)
    assert [(d.claim_id, d.reason, d.detail) for d in bare.drops] == [("uc_2", "", None)]
    assert [d.claim_id for d in parse({"dropped": "P1, P2"}).drops] == ["uc_1", "uc_2"]
    both = parse({"keep": ["P1", "P2"], "dropped": [{"claim": "P2", "reason": "resolved"}]})
    assert both.candidates == (as_candidate(SHOWN.previous["P1"]),) and [d.reason for d in both.drops] == ["resolved"]


def test_a_claim_can_replace_several_and_none_of_them_is_kept_too():
    got = parse({"keep": ["P1", "P2"], "claims": [{**ITEM, "replaces": "P1, P2"}]})
    assert [(c.carried_from_claim_id, c.also_replaces) for c in got.candidates] == [("uc_1", ("uc_2",))]


@pytest.mark.parametrize("extra, unread", [
    ({"dropped": [{"claim": "P1-P2", "reason": "resolved"}]}, 1), ({"dropped": ["P1: resolved, the fan came"]}, 1),
    ({"dropped": [{"reason": "resolved"}]}, 1), ({"dropped": ["P2 resolved", "none"], "keep": ["P1", None]}, 0),
    ({"keep": ["P1", "P9"]}, 1), ({"claims": [{**ITEM, "replaces": "P1, P9"}]}, 1),
])
def test_a_name_that_leads_to_no_shown_claim_is_counted(extra, unread):
    assert parse({"claims": [ITEM], **extra}).unread == unread


def test_a_later_drop_with_a_reason_beats_an_earlier_one_without():
    assert [d.reason for d in parse({"dropped": ["P1", {"claim": "P1", "reason": "resolved"}]}).drops] == ["resolved"]


@pytest.mark.parametrize("concern, unread", [
    ("C1", 0), (["C1", "c1"], 0), ("C1 the late fan", 0), (None, 0), ("C1, C2", 1), (["C1", "C2", "C3"], 2),
    ("C1 (E1)", 0), ("C1 from E1, E2", 0), (["C1", {"id": "C2"}], 1)])
def test_a_second_concern_on_one_claim_is_counted(concern, unread):
    got = parse({"claims": [{**ITEM, "concern": concern}]})
    assert (got.candidates[0].concern_id, got.unread) == (None if concern is None else "k1", unread)


def test_the_picture_line_says_when_its_concern_was_let_go():
    for claim in (old_claim("uc", "ev-a", concern="k_gone"), old_claim("uc", "ev-a").model_copy(update={"released_concern_id": "k_gone"})):
        got = build_prompt([shown_event("ev-a")], as_of=NOW, previous=[claim], standing={})
        assert f"P1 [from E1; the concern it was about was let go] {TEXT}" in got.prompt.splitlines()


def test_the_prompt_asks_for_orions_first_person():
    assert '"I" and "me" are always Orion' in SHOWN.prompt


EXAMPLE = ('{"keep": ["P1"], "claims": [{"text": "...", "evidence": ["E1", "E4"], "concern": null, "replaces": null, "expects": "...", '
           '"within_hours": 24, "ends_when": "..."}], "dropped": [{"claim": "P2", "reason": "resolved", "detail": "..."}]}')


def test_the_prompts_example_is_never_an_answer():
    """Taken as an answer, the example would drop P2 as resolved."""
    assert EXAMPLE in SHOWN.prompt  # this test follows the prompt's own text
    with pytest.raises(UnderstandingReplyError, match="example"):
        parse(EXAMPLE)
    answer = json.dumps({"claims": [ITEM]})
    got = parse(f"The shape:\n```json\n{EXAMPLE}\n```\nMy answer:\n```json\n{answer}\n```")
    assert [c.text for c in got.candidates] == [NEW] and got.drops == ()
    assert len(parse(f"```json\n{answer}\n```\nAgain:\n```json\n{answer}\n```").candidates) == 1  # the same answer twice
    with pytest.raises(UnderstandingReplyError, match="more than one"):
        parse(f"```json\n{answer}\n```\n```json\n" + json.dumps({"nothing_changed": True}) + "\n```")


@pytest.mark.parametrize("field, value, reason", [
    ("evidence", ["E1", "E77"], "unresolved_ref"), ("evidence", ["P1"], "unresolved_ref"), ("evidence", ["ev-b"], "bad_handle"),
    ("evidence", None, "unresolved_ref"), ("evidence", ["none"], "unresolved_ref"), ("concern", "C9", "unknown_concern"), ("text", None, "empty_claim"),
    # a handle is a whole token: one found inside other text would turn an invented id into real citations
    ("evidence", ["E1", "chat_turn:7e2e1"], "bad_handle"), ("evidence", "E1-E2", "bad_handle"),
    ("evidence", "[E1] and [e2]", "bad_handle"), ("evidence", ["E1", {"id": "E2"}], "bad_handle"),
    ("concern", "k1", "unknown_concern"),  # the stored id, written out: the model was never shown it
])
def test_what_the_model_invents_is_refused_and_counted(field, value, reason):
    rows = {i: {"event_id": i, "source_kind": "prime_thought", "occurred_at": NOW, "label": "the fan is late", "verdict": None,
                "payload_json": {}} for i in ("ev-a", "ev-b")}
    got = verify(parse({"claims": [{**ITEM, field: value}]}).candidates, version_id="v", events=rows, bodies={},
                 concern_ids=["k1"], as_of=NOW)
    assert (got.outcome, got.refused_claims_by_reason) == ("no_valid_claims", {reason: 1})


def test_a_claim_that_is_not_an_object_is_counted_too():
    assert [c.text for c in parse({"claims": ["just words", ITEM]}).candidates] == ["", NEW]


@pytest.mark.parametrize("value", ["E1, E2", "[E1]; [e2]", ["[E1]", "E2", "E1"], "(E1) 'e2'.", [["E1", "E2"]]])
def test_handles_are_read_however_they_are_written(value):
    assert parse({"claims": [{**ITEM, "evidence": value}]}).candidates[0].event_ids == ("ev-a", "ev-b")


def test_with_no_picture_nothing_changed_is_not_offered_and_no_claims_is_an_answer():
    first = build_prompt([shown_event("ev-a")], as_of=NOW)
    assert "nothing_changed" not in first.prompt and '"keep"' not in first.prompt and "nothing_changed" in SHOWN.prompt
    assert parse_reply('{"claims": []}', first).candidates == ()
    for bad in ({"keep": []}, {"claims": [], "nothing_changed": False}):
        if "claims" in bad:
            assert parse_reply(json.dumps(bad), first).candidates == ()
        else:
            with pytest.raises(UnderstandingReplyError):
                parse_reply(json.dumps(bad), first)


def test_a_shown_claim_written_again_word_for_word_is_that_claim():
    def of(reply):
        got = parse(reply)
        return [(c.carried_from_claim_id, c.event_ids, c.concern_id) for c in got.candidates or ()], got.copied
    p1, again = ("uc_1", ("ev-a",), "k1"), {"text": f" {TEXT.upper()} ", "evidence": ["E1"], "concern": "C1"}
    assert of({"keep": ["P1"], "claims": [again]}) == ([p1], 1)
    assert of({"claims": [again, {**again, "evidence": [], "concern": None}]}) == ([p1], 2)
    assert parse({"nothing_changed": True, "claims": [again]}).candidates is None
    # an event it did not have: the same claim, resting on both
    assert of({"keep": ["P1", "P2"], "claims": [{**again, "evidence": ["E2"]}]}) == ([("uc_2", ("ev-old",), None), ("uc_1", ("ev-a", "ev-b"), "k1")], 1)
    # a concern it did not have
    assert of({"keep": ["P2"], "claims": [{**again, "evidence": ["E3"]}]}) == ([("uc_2", ("ev-old",), "k1")], 1)
    # dropped as well: the drop wins, also over a copy with a new event; a drop with no usable reason does not
    assert of({"claims": [again], "dropped": [{"claim": "P1", "reason": "resolved"}]}) == ([], 1)
    linked = {**again, "evidence": ["E2"]}
    assert of({"claims": [linked], "dropped": [{"claim": "P1", "reason": "resolved"}]}) == ([], 1)
    assert of({"claims": [linked], "dropped": ["P1"]}) == ([("uc_1", ("ev-a", "ev-b"), "k1")], 1)
    # what the dropped copy was to replace stands
    assert of({"claims": [{**linked, "replaces": ["P1", "P2"]}], "dropped": [{"claim": "P1", "reason": "resolved"}]}) == ([("uc_2", ("ev-old",), None)], 1)


def test_two_copies_with_different_new_events_are_one_claim_with_both():
    shown = build_prompt([shown_event(e) for e in ("ev-a", "ev-b", "ev-c")], as_of=NOW, previous=[old_claim("uc_1", "ev-a")], standing={})
    got = parse_reply(json.dumps({"claims": [{"text": TEXT, "evidence": [e]} for e in ("E2", "E3")]}), shown)
    assert [(c.carried_from_claim_id, c.event_ids) for c in got.candidates] == [("uc_1", ("ev-a", "ev-b", "ev-c"))]


def test_an_invented_link_in_one_copy_does_not_cost_the_other_copy_its_link():
    shown = build_prompt([shown_event(e) for e in ("ev-a", "ev-b")], as_of=NOW, previous=[old_claim("uc_1", "ev-a")], standing={},
                         concerns=[Concern("k1", "is the fan late?")])
    good = {"text": TEXT, "evidence": ["E2"], "concern": "C1"}
    for bad, reason in (({"evidence": ["E99"]}, "unresolved_ref"), ({"evidence": "E1-E3"}, "bad_handle"), ({"concern": "C9"}, "unknown_concern")):
        for order in ([good, {**good, **bad}], [{**good, **bad}, good]):
            got = verify(parse_reply(json.dumps({"claims": order}), shown).candidates, version_id="v", events=rows_for("ev-a", "ev-b"), bodies={},
                         concern_ids=["k1"], previous=[old_claim("uc_1", "ev-a")], as_of=NOW)
            assert [(c.concern_id, [x.event_id for x in c.citations]) for c in got.claims] == [("k1", ["ev-a", "ev-b"])]
            assert got.refused_claims_by_reason == {reason: 1}


def test_a_copy_with_a_new_link_keeps_its_place_before_a_claim_that_replaces_it():
    got = parse({"claims": [{"text": TEXT, "evidence": ["E1", "E2"], "concern": "C1"}, {**ITEM, "replaces": "P1"}]})
    assert [c.text for c in got.candidates] == [TEXT, NEW]


@pytest.mark.parametrize("text, stored", [
    ("P40 GPUs are what Juniper asked me about.", "P40 GPUs are what Juniper asked me about."), ("P1 is still open for me.", "P1 is still open for me."),
    ("P1 - the fan is late.", "the fan is late."), ("P1) The fan is late.", "The fan is late."), ("P1, The fan is late.", "The fan is late.")])
def test_only_a_shown_handle_is_cut_from_the_front(text, stored):
    assert parse({"claims": [{**ITEM, "text": text}]}).candidates[0].text == stored


@pytest.mark.parametrize("text", [
    "P1-P2 both rest on the fan being late.", "P1, P2 and the run all wait for the fan.", "P1: P2 and the run wait for the fan.",
    "P1.5 volts is what the fan reads.", "P1-level incidents wait for the fan.", "P1 GPUs are what Juniper asked me about."])
def test_a_shown_handle_that_is_a_word_of_the_claim_stays(text):
    assert parse({"claims": [{**ITEM, "text": text}]}).candidates[0].text == text


@pytest.mark.parametrize("lead", ["P1 — ", "P1 – ", "P1 - ", "P1: ", "P1 = ", "**P1** ", "**P1:** ", "(P1) ", "P1 [from E1] ", "P1 -> ", "P1 "])
def test_a_handle_before_a_shown_claims_words_is_that_claim(lead):
    got = parse({"claims": [{"text": lead + TEXT, "evidence": ["E1"]}]})
    assert got.copied == 1 and [(c.text, c.carried_from_claim_id) for c in got.candidates] == [(TEXT, "uc_1")]


def test_a_claim_in_its_own_words_keeps_its_identity_in_either_order():
    previous = [old_claim("uc_1", "ev-a")]
    shown = build_prompt([shown_event(e) for e in ("ev-a", "ev-b", "ev-c")], as_of=NOW, previous=previous, standing={},
                         concerns=[Concern("k1", "is the fan late?")])
    copy = {"text": TEXT, "evidence": ["E1", "E2"], "concern": "C1"}
    new = {"text": NEW, "evidence": ["E3"], "replaces": "P1"}
    for order in ([copy, new], [new, copy]):
        got = verify(parse_reply(json.dumps({"claims": order}), shown).candidates, version_id="v", events=rows_for("ev-a", "ev-b", "ev-c"),
                     bodies={}, concern_ids=["k1"], previous=previous, as_of=NOW)
        assert {c.claim_text: c.carried_from_claim_id for c in got.claims} == {TEXT: "uc_1", NEW: None}


def test_two_copies_with_two_new_concerns_keep_the_first_and_count_the_other():
    shown = build_prompt([shown_event("ev-a")], as_of=NOW, previous=[old_claim("uc_1", "ev-a")], standing={},
                         concerns=[Concern("k1", "is the fan late?"), Concern("k2", "is the room hot?")])
    got = parse_reply(json.dumps({"claims": [{"text": TEXT, "evidence": ["E1"], "concern": c} for c in ("C1", None, "C2")]}), shown)
    assert [(c.concern_id, c.event_ids) for c in got.candidates] == [("k1", ("ev-a",))] and (got.unread, got.copied) == (1, 3)


def test_every_line_of_the_picture_copied_back_is_its_claim():
    """The model has copied a line's note into a claim. Whatever ``picture_line`` writes must be cut again."""
    let_go = old_claim("uc_gone", "ev-a", "The fan was the reason.", concern="k-gone")
    both = old_claim("uc_both", "ev-a", "The fan and the workshop belong together.", concern="k1").model_copy(
        update={"citations": [*old_claim("x", "ev-a").citations, *old_claim("x", "ev-b").citations]})
    claims = [old_claim("uc_1", "ev-a"), both, let_go]
    shown = build_prompt([shown_event("ev-a"), shown_event("ev-b")], as_of=NOW, concerns=[Concern("k1", "is the fan late?")], previous=claims, standing={})
    lines = [line for line in shown.prompt.splitlines() if line.startswith(("P1 [", "P2 [", "P3 ["))]
    assert len(lines) == 3 and "was let go]" in lines[2]
    for line, old in zip(lines, claims):
        for text in (line, line.split(" ", 1)[1], f"{line[:2]}: {old.claim_text}", f"{line[:2]} {old.claim_text}"):
            got = parse_reply(json.dumps({"claims": [{"text": text, "evidence": ["E1"]}]}), shown)
            assert got.copied == 1 and got.candidates == (as_candidate(old),), text


@pytest.mark.parametrize("note", ["(from E1)", "[from E1, E2; about C1]", "(E1 and E2)", "[E1]"])
def test_a_note_of_handles_is_cut_from_a_claim(note):
    assert parse({"claims": [{**ITEM, "text": f"The fan is late {note}, so the run waits for me too."}]}).candidates[0].text == NEW


def test_what_came_of_replies_and_a_guess_that_went_wrong_do_not_mix():
    """``situation`` (UNDERSTANDING_REPLY_OUTCOMES_ENABLED) fills its own section. Everything else of the prompt, and what can be cited or answered, is the same."""
    miss = Miss(claim_id="uc_1", root_claim_id="uc_1", expectation_id="exp_a", shown_count=1, item_text="Juniper writes to me within 3 hours", word="more", usual=0.3,
                usual_n=28, stated=0.6, happened=False, why="She said so.", record=-0.9, counted=1, better=0, thin=0, came_true=(), event_id="ev-result",
                settled_at=NOW.isoformat(), size=1.0)
    line = "Recorded since the last picture: 3 of Orion's chat replies."
    head = "How things stand now (context only, not evidence):\n"
    for misses in ([], [miss]):
        same = dict(as_of=NOW, concerns=[Concern("k1", "is the fan\nlate?")], previous=[old_claim("uc_1", "ev-a", concern="k1"), old_claim("uc_2", "ev-old")],
                    standing={"ev-old": "an older\nthought, as it reads today"}, misses=misses)
        plain, off, told = (build_prompt([shown_event("ev-a")], **same, **more) for more in ({}, {"situation": []}, {"situation": [line]}))
        assert off == plain and plain.prompt.count(head + "none\n") == 1 and ("Guesses that went wrong:\n" in plain.prompt) is bool(misses)
        assert told.prompt == plain.prompt.replace(head + "none\n", head + line + "\n")
        assert (told.events, told.misses, told.previous, told.due) == (plain.events, plain.misses, plain.previous, plain.due)
