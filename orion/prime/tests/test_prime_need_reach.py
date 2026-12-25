"""A need that reaches for a want, as Prime meets it (orion/prime/wants.py, guard 6 in orion/prime/hunger.py). Pure. When one is
offered: orion/wants/tests/test_needs.py. In the loop, and with the switch off: services/orion-mind/tests/test_prime_need_reach_loop.py."""

from __future__ import annotations

import re
import shlex
from datetime import datetime, timedelta, timezone

import pytest

from orion.dig.wants import parse_want
from orion.prime import decide as d
from orion.prime import hunger as hg
from orion.prime import intention as it
from orion.prime.intention_sources import own_choice
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.prime.thought import FrameInputs, shows_needs, shows_want, system_prompt
from orion.prime.wants import NEED_FAMILY, WANT_FAMILY, goal_ref_of, need_of, want_id_of
from orion.wants.needs import due_reach, reach_label, risen
from orion.wants.story import HeldWant

T0 = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
H, M = timedelta(hours=1), timedelta(minutes=1)
TOWN = "want_0123456789ab"
HELD = HeldWant(want_id=TOWN, node_ref="n", words="a town to help define", about=(), held_at=T0 - 90 * H, serves=("connection", "surprise", "learning"))
SURPRISE = {"event_id": "prediction_surprise:x", "organ": "prediction", "source_kind": "prediction_surprise", "label": "a cold night",
            "surprise_nats": 3.0}


def inputs(hours=30, *surprises, last="m1"):
    """Juniper last wrote so many hours before T0; her usual gap is 12 hours."""
    return {"surprises": list(surprises), "juniper": {"message_times": [T0 - (hours + 12 * k) * H for k in range(41)], "last_chat_id": last,
                                                      "last_prompt": "p", "last_event_id": None}}


def made(read, held=(HELD,), learning=None, at=T0):
    """The event Prime's list holds for the first offer the real rules make."""
    r = due_reach(risen(read, learning, at), held=list(held), reaches=[], now=at)
    return {"want_id": "w", "family": r.family, "event_ref": r.event_ref, "decided_at": at.isoformat(), "salience": 0.5,
            "expires_at": (at + 24 * H).isoformat(), "label": reach_label(r.line, HELD.words if r.want_id else None)}


def tick(state, at, read, *events, risen_at=None, learning=None):
    """(needs, offers, what woke, since when each is up), as the loop does it."""
    menu = {"wants": list(events)}
    needs = hg.compute_needs(state, at, read, events=menu, learning=learning)
    offers = hg.offers_of_needs(needs, menu)
    held, up = hg.held_back(needs, offers, risen_at or {}, at)
    return needs, offers, hg.pick_wake(needs, state, at, held=held), up


# --- one rise, one thought -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("held", [(HELD,), ()])
@pytest.mark.parametrize("read,learning", [(inputs(30), None), (inputs(1, SURPRISE), None), (inputs(1), {"series": [
    {"series_id": "a.b", "direction": "better", "p_value": 0.01, "recent": {"mean_skill": 0.4}, "prior": {"mean_skill": 0.1}}]})])
def test_prime_knows_the_offer_of_each_need_and_only_the_offer_wakes_it(held, read, learning):
    event = made(read, held, learning)
    needs, offers, woke, _ = tick(PrimeStateV1(), T0, read, event, learning=learning)
    assert list(offers.values()) == [event["event_ref"]] and woke.ref == event["event_ref"] and woke.name == "horizon"
    assert woke.content.startswith("a need of yours rose, and you named a want for it: a town" if held else "a need of yours rose: ")
    [twin] = [n for n in needs if n.key in offers]
    state = hg.note_thought(PrimeStateV1(), T0, woke, with_it=[twin])
    assert set(state.needs.fired) == {woke.key, twin.key}
    # The offer ends after a day and the need still stands: the same rise wakes nobody again, though it has waited long enough.
    _, offers, woke, _ = tick(state, T0 + 25 * H if learning else T0 + H, read, learning=learning, risen_at={twin.key: T0})
    assert offers == {} and woke is None


def test_a_need_waits_a_few_minutes_for_its_offer_and_then_wakes_prime_by_itself():
    read = inputs(30)
    needs, _, woke, up = tick(PrimeStateV1(), T0, read)
    assert woke is None and [n.name for n in needs] == ["connection"]            # shown, and not yet a wake
    assert tick(PrimeStateV1(), T0 + 5 * M, read, risen_at=up)[2] is None
    assert tick(PrimeStateV1(), T0 + 6 * M, read, risen_at=up)[2].name == "connection"
    assert tick(PrimeStateV1(), T0 + 5 * M, read, made(read), risen_at=up)[2].ref == made(read)["event_ref"]


def test_another_surprise_still_wakes_prime_while_an_offer_is_open():
    other = {**SURPRISE, "event_id": "prediction_surprise:y", "surprise_nats": 5.0}
    event = made(inputs(1, SURPRISE))
    key = "surprise:experience:prediction_surprise:y"
    _, offers, woke, _ = tick(PrimeStateV1(), T0, inputs(1, SURPRISE, other), event, risen_at={key: T0 - H})
    assert list(offers) == ["surprise:experience:prediction_surprise:x"] and woke.key == key


def test_a_held_concern_near_its_end_waits_for_nothing():
    old = PrimeConcernV1(concern_id="c", text="t", opened_at=T0 - 20 * H, last_evidence_at=T0 - 20 * H)
    assert tick(PrimeStateV1(concerns=[old]), T0, None)[2].ref == "prime_concern:c"


@pytest.mark.parametrize("bad", [{"label": ""}, {"event_ref": "need:hunger:needreach_000000000001"}, {"event_ref": "need:connection:x"},
                                 {"expires_at": T0.isoformat()}])
def test_an_open_need_with_no_words_or_no_id_or_no_time_left_does_not_wake(bad):
    needs, *_ = tick(PrimeStateV1(), T0, None, {**made(inputs(30), ()), **bad})
    assert needs == []


def test_an_open_need_taken_up_and_let_go_does_not_wake_prime_again():
    event = made(inputs(30), ())
    needs, offers, woke, _ = tick(PrimeStateV1(), T0, None, event)
    state = hg.note_thought(PrimeStateV1(), T0, woke)
    holding = state.model_copy(update={"concerns": [concern(event["event_ref"])]})
    gone, *_ = tick(holding, T0 + H, None, event)
    assert event["event_ref"] not in {n.ref for n in gone}
    state = hg.track_troughs(holding, gone).model_copy(update={"concerns": []})
    assert tick(state, T0 + 2 * H, None, event)[2] is None


# --- the words ------------------------------------------------------------------------------------------------------


def concern(ref):
    return PrimeConcernV1(concern_id="c1", text="Juniper has been quiet", event_ref=ref, opened_at=T0, last_evidence_at=T0)


def test_the_prompt_says_more_only_while_such_an_event_is_in_the_frame():
    kw = dict(events=True, take_on=True, decide_in="2 hours")
    frame = lambda *e: FrameInputs(now=T0, event_mode=True, events={"wants": list(e)})  # noqa: E731
    touched = {"event_ref": f"want:{TOWN}:wantoffer_000000000001", "label": "a town | touched by a talk"}
    brought, open_ = made(inputs(30)), made(inputs(30), ())
    none = {"open_need": False, "need_wants": False}
    assert shows_needs(PrimeStateV1(), frame(touched)) == shows_needs(PrimeStateV1(), FrameInputs(now=T0)) == none
    base = system_prompt(None, **kw, wants=True)
    assert system_prompt(None, **kw, wants=True, **none) == base
    assert shows_needs(PrimeStateV1(), frame(brought)) == {**none, "need_wants": True} and shows_want(PrimeStateV1(), frame(brought))
    more = system_prompt(None, **kw, wants=True, need_wants=True)
    assert more.startswith(base) and "not an order. The same four answers hold." in " ".join(more[len(base):].split())
    assert shows_needs(PrimeStateV1(), frame(open_)) == shows_needs(PrimeStateV1(concerns=[concern(open_["event_ref"])]), frame()) == {**none, "open_need": True}
    assert not shows_want(PrimeStateV1(), frame(open_))
    plain = system_prompt(None, **kw)
    said = " ".join(system_prompt(None, **kw, open_need=True)[len(plain):].split())
    for words in ("- take it on:", "- let it go:", "hold one for this need, say a new one, or say that nothing is wanted. The three are equal.",
                  "no order to write to Juniper"):
        assert words in said
    assert system_prompt(None, open_need=True, need_wants=True, wants=True) == system_prompt(None)   # no take-on, no such answers


def test_an_open_need_is_carried_by_the_general_take_on_and_names_no_goal():
    ref = made(inputs(30), ())["event_ref"]
    assert it.adapter_for(ref) is own_choice and goal_ref_of(ref) is None and want_id_of(ref) is None
    act = it.make_act("c1", source=own_choice.SOURCE, horizon_sec=80000, event_ref=ref)
    st = it.PrimeIntentionsStateV1()
    state = PrimeStateV1(concerns=[concern(ref)])
    assert act.goal_ref is None and it.take_on_refusal("c1", state, st, T0, enabled=True) is None
    line = d.frame_lines(state, st, d.Rule.of(2), T0 + 40 * M)["c1"]
    assert "take it on" in line and "let it go with why" in line


def test_the_turn_of_an_open_need_has_three_equal_answers_and_dig_takes_every_command():
    ref = made(inputs(30), ())["event_ref"]
    need, reach_id = need_of(ref)
    src = own_choice.adapt(ref, {"concern_text": "Juniper has been quiet"}, why="I wonder", now=T0)
    prompt = src.prompt
    assert "They are equal, and each is complete" in prompt and "nothing is wanted. The reply says so" in prompt
    assert "no order to write to anyone" in prompt and "I do what it takes" not in prompt and "Taking this on grants nothing new" in prompt
    assert prompt.endswith(own_choice.REPLY_FOR_LETTER) and "\n\n\n" not in prompt
    filled = prompt.replace("<want_id>", TOWN).replace("<ref>", "place:garden").replace('"<words>"', '"a boat"').replace("<why>", "w")
    given = [shlex.split(c) for c in re.findall(r"`python -P -m orion\.dig want ([^`]+)`", filled)]
    read = [parse_want(a) for a in given]
    assert [verb for verb, _ in read] == ["show", "hold", "refs", "write"]
    assert all((f["serves"], f["from_need"]) == ([need], reach_id) for verb, f in read if verb in ("hold", "write"))
    assert f"`python -P -m orion.dig wants --for {need}`" in prompt


def test_the_families_are_the_ones_the_market_knows():
    from pathlib import Path

    from orion.physiology.families import load_families

    families, _ = load_families(Path(__file__).resolve().parents[3] / "config/physiology/families.yaml")
    assert all(families.get(f) is not None for f in (NEED_FAMILY, WANT_FAMILY))
