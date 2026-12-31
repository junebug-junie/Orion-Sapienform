"""A want Orion holds, from its offer to the carry turn (orion/prime/wants.py). Pure. The loop: services/orion-mind/tests/test_prime_want_loop.py."""

from __future__ import annotations

import re
import shlex
from datetime import datetime, timedelta, timezone

import pytest

from orion.dig.pursuit import pursue
from orion.dig.wants import parse_want
from orion.prime import decide as d
from orion.prime import hunger as hg
from orion.prime import intention as it
from orion.prime.intention_sources import own_choice
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.prime.thought import FrameInputs, shows_want, system_prompt
from orion.prime.wants import WANT_FAMILY, goal_ref_of, want_id_of
from orion.schemas.orion_want import new_want_id
from orion.wants.offers import offer_label

T0 = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
TOWN, GARDEN = "want_0123456789ab", "want_ba9876543210"
LETTER = "orion_day_letter:2026-12-23#thread1"


def ref(want=TOWN, offer=1):
    return f"want:{want}:wantoffer_{offer:012x}"


def offer(event_ref=None, at=T0, **kw):
    return {"want_id": "w", "family": WANT_FAMILY, "event_ref": event_ref or ref(), "decided_at": at.isoformat(),
            "expires_at": (at + 24 * HOUR).isoformat(), "label": "a town to help define: a talk about its streets", "salience": None, **kw}


def held(cid="c1", event_ref=None, at=T0, **kw):
    return PrimeConcernV1(concern_id=cid, text=f"the words of {cid}", event_ref=event_ref or ref(), opened_at=at, last_evidence_at=at, **kw)


def needs(state, at, *offers):
    return hg.compute_needs(state, at, None, events={"wants": list(offers)})


def wake(state, at, *offers):
    return hg.pick_wake(needs(state, at, *offers), state, at)


def ignored(state, at, *offers):
    """One thought woken by the first of them, that did nothing about any."""
    shown = needs(state, at, *offers)
    return hg.after_answer(hg.note_thought(state, at, shown[0]), shown, at, acted=False)


def taken(st, c, now=T0):
    act = it.make_act(c.concern_id, source=own_choice.SOURCE, horizon_sec=80000, event_ref=c.event_ref)
    return it.take_on(st, c, why="w", thought_id="t", act=act, horizon_sec=80000, not_before=None, now=now), act


# --- the ref -------------------------------------------------------------------------------------------------------


def test_the_ref_names_a_want_and_nothing_else_does():
    made = new_want_id()
    assert want_id_of(ref(made)) == made and goal_ref_of(ref(made)) == f"want:{made}"
    for other in (None, "", "want:", f"want:{TOWN}", f"want:{TOWN}:x", f"orion_want:{TOWN}", ref() + "\nmore", "attention_win:1", LETTER):
        assert want_id_of(other) is None and goal_ref_of(other) is None


def test_the_offers_durable_runs_makes_are_the_ones_prime_reads():
    from orion.wants import offers

    made = offers.offer_ref(TOWN, "wantoffer_0123456789ab")
    assert offers.FAMILY == WANT_FAMILY and want_id_of(made) == TOWN
    assert wake(PrimeStateV1(), T0, offer(made)).ref == made


# --- the wake ------------------------------------------------------------------------------------------------------


def test_an_offer_wakes_prime_at_once_and_only_once():
    [n] = needs(PrimeStateV1(), T0, offer())
    assert n.content.startswith("something touched a want you hold: a town to help define") and ref() in n.content
    assert wake(PrimeStateV1(), T0, offer()).ref == ref()
    fired = hg.note_thought(PrimeStateV1(), T0, n)
    assert wake(fired, T0 + HOUR, offer()) is None and needs(PrimeStateV1(), T0 + 24 * HOUR, offer()) == []


@pytest.mark.parametrize("bad", [{"label": ""}, {"label": "  "}, {"event_ref": "want:not-a-want"}])
def test_an_offer_with_no_words_or_no_want_does_not_wake(bad):
    assert needs(PrimeStateV1(), T0, offer(**bad)) == []


def wake_line(words, touches, wait_for=None):
    [n] = needs(PrimeStateV1(), T0, offer(label=offer_label(words, touches, wait_for)))
    return n.content


def test_the_wake_line_says_a_plan_came_due_or_that_something_touched_the_want():
    """On the labels orion/wants/offers.py really writes."""
    touch = [{"label": "a talk about its streets", "kind": "conversation"}]
    for wait_for in ("next_touch", "juniper_chat", "at:2026-12-24T09:00:00+00:00"):
        for touches in ([], touch):
            assert wake_line("a town", touches, wait_for).startswith("a plan you made for a want came due: a town | ")
    assert wake_line("a town", touch).startswith("something touched a want you hold: a town | touched by a talk")
    quotes = [{"label": "a note | your plan came due: a time", "kind": "diary"}]
    assert wake_line("a town | with a park", quotes).startswith("something touched a want you hold: ")
    assert wake_line("a town | with a park", quotes, "juniper_chat").startswith("a plan you made for a want came due: ")


@pytest.mark.parametrize("label", ["w" * 400, "w | your plan came due: " + "x" * 400])
def test_the_longest_label_keeps_its_id(label):
    [n] = needs(PrimeStateV1(), T0, offer(label=label))
    assert n.content.endswith(f"[event_id {ref()}]") and len(n.content) <= hg.CONTENT_CAP


def test_one_ignored_want_does_not_silence_another():
    state = ignored(PrimeStateV1(), T0, offer())
    assert list(state.needs.damp) == [f"horizon:event:want.touched:{ref().rsplit(':', 1)[-1]}"]
    got = wake(state, T0 + HOUR, offer(), offer(ref(GARDEN, 2), T0 + HOUR))
    assert got is not None and got.ref == ref(GARDEN, 2)


def test_a_plan_made_after_an_ignored_offer_still_wakes_prime():
    state = ignored(PrimeStateV1(), T0 + HOUR, offer())
    plan = offer(ref(offer=2), T0 + 5 * HOUR)
    assert wake(state, T0 + 5 * HOUR, offer(), plan).ref == ref(offer=2)


def test_the_next_offer_of_an_ignored_want_wakes_prime_again():
    """Shown again and ignored an hour before its end, it still says nothing about the offer after it."""
    state = ignored(PrimeStateV1(), T0, offer())
    state = ignored(state, T0 + 23 * HOUR, offer())
    assert state.needs.damp
    later = T0 + 24 * HOUR
    assert wake(state, later, offer(ref(offer=2), later)).ref == ref(offer=2)


@pytest.mark.parametrize("where", ["concerns", "waiting"])
def test_a_newer_offer_waits_while_prime_has_the_older_one_and_not_for_its_whole_life(where):
    state = PrimeStateV1(**{where: [held(at=T0 + 17 * HOUR)]})
    new = offer(ref(offer=2))
    assert wake(state, T0 + HOUR, new) is None and wake(state, T0 + 17 * HOUR, new) is None
    assert wake(state, T0 + 18 * HOUR, new).ref == ref(offer=2)
    assert wake(PrimeStateV1(), T0 + HOUR, new) is not None                      # the older one left
    assert wake(state, T0 + HOUR, offer(ref(GARDEN, 3))).ref == ref(GARDEN, 3)   # another want never waits


def test_an_offer_taken_up_and_let_go_does_not_wake_prime_again():
    state = hg.note_thought(PrimeStateV1(), T0, needs(PrimeStateV1(), T0, offer())[0])
    holding = state.model_copy(update={"concerns": [held()]})
    gone = needs(holding, T0 + HOUR, offer())
    assert not any(n.ref == ref() for n in gone)
    state = hg.track_troughs(holding, gone).model_copy(update={"concerns": []})
    assert wake(state, T0 + 2 * HOUR, offer()) is None


# --- deciding ------------------------------------------------------------------------------------------------------


def due_line(c, **kw):
    state = PrimeStateV1(concerns=[c])
    return d.frame_lines(state, it.PrimeIntentionsStateV1(), d.Rule.of(2), T0 + timedelta(minutes=40), **kw)[c.concern_id]


def test_a_due_want_has_its_four_answers_and_another_concern_keeps_its_three():
    line = due_line(held(), tells_juniper=True)
    places = [line.index(x) for x in ("take it on, now or later", "ask Juniper", "wait: take it on", "let it go with why")]
    assert places == sorted(places) and "The want stays as it is" in line and "curiosity" not in line
    other = due_line(held(event_ref=LETTER), tells_juniper=True)
    assert "ask curiosity about it" in other and "want" not in other


def test_a_want_line_offers_only_what_can_be_done():
    assert "ask Juniper" not in due_line(held(), tells_juniper=False)
    bare = due_line(held(), no_take_on={"c1"}, tells_juniper=False)
    assert "THOUGHT: let it go with why. With none" in bare and "take it on" not in bare


def test_the_rule_is_shown_only_with_a_want_in_the_frame():
    kw = dict(events=True, take_on=True, decide_in="2 hours")
    plain = FrameInputs(now=T0, event_mode=True, events={"wants": [{"event_ref": "attention_win:1"}]})
    offered = FrameInputs(now=T0, event_mode=True, events={"wants": [offer()]})
    assert not shows_want(PrimeStateV1(concerns=[held(event_ref=LETTER)]), plain)
    assert shows_want(PrimeStateV1(), offered) and shows_want(PrimeStateV1(concerns=[held()]), plain)
    base = system_prompt(None, **kw)
    said = " ".join(system_prompt(None, **kw, wants=True)[len(base):].split())
    assert system_prompt(None, **kw, wants=True).startswith(base)
    for words in ("- take it on:", "- ask Juniper:", "- wait:", "- let it go:", "cannot store that plan", "the want stays as it is", "does not make a want met"):
        assert words in said
    assert "to_juniper" not in said and '"to_juniper"' in system_prompt(None, **kw, to_juniper=True, wants=True)[len(base):]
    assert system_prompt(None, wants=True) == system_prompt(None)   # no take-on, no such answers


# --- the act and its turn ------------------------------------------------------------------------------------------


def test_the_act_serves_the_want_and_keeps_its_id():
    _, act = taken(it.PrimeIntentionsStateV1(), held())
    assert act.goal_ref == f"want:{TOWN}" and act.object_ref == "intention:c1"
    _, other = taken(it.PrimeIntentionsStateV1(), held(event_ref=LETTER))
    assert other.goal_ref is None and other.act_id == act.act_id


def test_two_offers_of_one_want_never_run_at_once_and_the_second_can_follow():
    first, second, other = held(), held("c2", ref(offer=2)), held("c3", ref(GARDEN, 3))
    state = PrimeStateV1(concerns=[first, second, other])
    st, _ = taken(it.PrimeIntentionsStateV1(), first)
    assert "this same thing" in it.take_on_refusal("c2", state, st, T0, enabled=True)
    assert it.take_on_refusal("c3", state, st, T0, enabled=True) is None
    assert d.stopped(second, state, st, T0) is not None      # its two hours do not run while it can not be taken on
    st = it.finish(st, st.open[0], outcome="carried", note="n", now=T0 + HOUR)
    assert it.take_on_refusal("c2", state, st, T0 + HOUR, enabled=True) is None


def turn_prompt(event_ref, why="it is time"):
    src = own_choice.adapt(event_ref, {"concern_text": "the town"}, why=why, now=T0)
    assert src.source == "own_choice" and src.route == "next_letter" and src.quote_ref == event_ref
    return src.prompt


def test_the_turn_opens_the_want_and_is_asked_what_is_true_at_the_end():
    prompt = turn_prompt(ref())
    assert f"python -P -m orion.dig want {TOWN}` opens that want" in prompt
    work, end = prompt.index("If it is not, I do what it takes"), prompt.index("At the end, open the want again")
    assert prompt.index("want wait") < work < end < prompt.index(own_choice.REPLY_FOR_LETTER)
    # What is expected is stored after the check that it is not done already, and before the work.
    assert prompt.index("whether it is already done") < prompt.index(f"want try {TOWN} --expect") < work
    answers = [f"want {verb} {TOWN}" for verb in ("met", "change", "still-open", "drop")]
    assert all(prompt.count(a) == 1 and prompt.index(a) > end for a in answers)
    assert prompt[end:].count('--because "<how it compared>"') == 4 and "what was expected" in prompt[end:]
    assert "does not make the want met" in " ".join(prompt[end:].split())
    marks = prompt.index("touches that are not marked yet")
    assert end < marks < prompt.index("want about <touch_id>") < prompt.index("want not-about <touch_id>")


def test_every_command_the_turn_is_given_is_one_dig_want_takes():
    """The words are read by orion/dig/wants.py itself, so a renamed command fails here and not in a turn."""
    prompt = turn_prompt(ref()).replace("<touch_id>", "wanttouch_0123456789ab").replace("<ref>", "project:town")
    given = [shlex.split(c) for c in re.findall(r"`python -P -m orion\.dig want ([^`]+)`", prompt)]
    read = [parse_want(args) for args in given]
    assert len(read) == 14 and len({verb for verb, _ in read}) == 11
    assert {f["about_this"] for verb, f in read if verb == "mark"} == {True, False}
    assert next(f for args, (_, f) in zip(given, read) if args[0] == "try")["expect"] == "<what is expected>"
    assert all(f["want_id"] == TOWN for verb, f in read if verb not in ("mark", "refs"))
    assert parse_want(["wait", TOWN, "--until", "juniper-chat", "--because", "w"])[1]["wait_for"] == "juniper_chat"


def test_the_turn_is_told_how_a_want_goes_on_and_dig_takes_each_command():
    """The words are read by orion/dig/pursuit.py itself, up to the request that Hub would get."""
    prompt = turn_prompt(ref())
    [opens] = re.findall(r"`python -P -m orion\.dig pursue (\"[^`]+)`", prompt)
    asked = []

    def call(method, url, body, timeout):
        asked.append(body)
        return {"status": "stored", "pursuit_id": "pursuit_0123456789ab", "state": "open", "summary": "Opened."}
    args = shlex.split(opens.replace("<thing|question|make>", "question"))
    pursue(args, call=call, environ={"ORION_TURN_CORRELATION_ID": "t1"})
    assert asked[0]["want_id"] == TOWN and asked[0]["op"] == "open"
    assert "never after a person" in prompt and "has to be held for a pursuit" in prompt


@pytest.mark.parametrize("other", [LETTER, "want:not-a-want", "prime_concern:x"])
def test_no_other_turn_is_told_about_a_want(other):
    prompt = turn_prompt(other)
    assert "dig want" not in prompt and "\n\n\n" not in prompt
