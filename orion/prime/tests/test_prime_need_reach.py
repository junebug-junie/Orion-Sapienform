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
from orion.prime.state import PrimeConcernV1, PrimeNeedReachV1, PrimeStateV1
from orion.prime.thought import FrameInputs, PrimeAnswerV1, shows_needs, shows_want, system_prompt
from orion.prime.wants import NEED_FAMILY, WANT_FAMILY, goal_ref_of, need_brought, need_of, offer_of, want_id_of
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
            "expires_at": (at + 24 * H).isoformat(), "label": reach_label(r, HELD.words if r.want_id else None, at)}


def tick(state, at, read, *events, risen_at=None, learning=None):
    """(needs, offers, what woke, since when each is up), as the loop does it."""
    menu = {"wants": list(events)}
    needs = hg.compute_needs(state, at, read, events=menu, learning=learning)
    offers = hg.offers_of_needs(needs, menu, at)
    held, up = hg.held_back(needs, offers, risen_at or {}, at, hg.track_rises(state, needs, offers, at).needs.reached)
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
    state = hg.note_offers_shown(hg.note_thought(PrimeStateV1(), T0, woke, with_it=[twin]), offers, T0)
    assert set(state.needs.fired) == {woke.key, twin.key} and set(state.needs.reached) == {twin.key, woke.key}
    # The offer is off the list and the need still stands: the same rise wakes nobody again, though it has waited long enough.
    _, offers, woke, _ = tick(state, T0 + H, read, learning=learning, risen_at={twin.key: T0})
    assert offers == {} and woke is None


# Her gaps between conversations are 5 to 44 hours, so the drive of a silence passes 0.5 after 24 hours and reaches 1.0 after 44.
GAPS = [timedelta(hours=5 + (7 * k) % 40) for k in range(40)]


def silence(at, last="m1"):
    """What a read says at ``at``, when Juniper last wrote at T0."""
    times = [T0]
    for gap in GAPS:
        times.append(times[-1] - gap)
    return {"surprises": [], "juniper": {"message_times": times, "last_chat_id": last, "last_prompt": "p", "last_event_id": None}}


def thoughts_of_a_silence(*, offer_after=2, answered=None, change_at=None, restart_every=None, unread=(), until=60):
    """The thoughts Prime has over one silence, a tick each 5 minutes: [(hours of silence, what woke it)]. The offer is what orion-durable-runs'
    own rule makes, ``offer_after`` minutes after the need passed the bar (None: never)."""
    state, risen_at, offers, event, passed, out = PrimeStateV1(), {}, {}, None, None, []
    for k in range(until * 12):
        at = T0 + k * 5 * M
        hours, read = k / 12, silence(at)
        if passed is None and risen(read, None, at):
            passed = at
        if event is None and passed is not None and offer_after is not None and at >= passed + offer_after * M:
            event = made(read, at=at)
        listed = event is not None and at < event_end(event) and not (answered is not None and out and at >= T0 + (out[-1][0] + answered) * H)
        menu = None if any(a <= hours < b for a, b in unread) else {"wants": [event] if listed else []}
        needs = hg.compute_needs(state, at, read, events=menu)
        state = hg.track_troughs(state, needs, events_read=menu is not None)
        if menu is not None:
            offers = hg.offers_of_needs(needs, menu, at)
        state = hg.track_rises(state, needs, offers, at)
        held, risen_at = hg.held_back(needs, offers, risen_at, at, state.needs.reached)
        woke = hg.pick_wake(needs, state, at, held=held)
        if woke is not None or hours == change_at:
            if menu is not None:
                state = hg.note_offers_shown(state, offers, at)
            state = hg.note_thought(state, at, woke)
            out.append((hours, woke.name if woke else "a change"))
        if restart_every and k % (restart_every * 12) == 0:
            state, risen_at, offers = saved_and_read(state), {}, {}
    return out


def saved_and_read(state):
    """As orion-mind saves it: the state, and guard 6's memory beside it."""
    return PrimeNeedReachV1.model_validate_json(PrimeNeedReachV1.of(state).model_dump_json()).into(PrimeStateV1.model_validate_json(state.model_dump_json()))


def event_end(event):
    return datetime.fromisoformat(event["expires_at"])


@pytest.mark.parametrize("case,by", [
    ({}, "horizon"),                                      # the offer is ignored, and leaves the list after its day
    ({"answered": 0.5}, "horizon"), ({"restart_every": 3}, "horizon"), ({"answered": 0.5, "restart_every": 3}, "horizon"),
    ({"offer_after": None}, "connection"),                # no offer at all: the need wakes Prime by itself, once
    ({"offer_after": 60}, "connection"),                  # an offer after that thought is shown and wakes nobody
    ({"unread": ((26, 58),)}, "horizon"), ({"unread": ((26, 58),), "answered": 0.5}, "horizon"),
])
def test_one_silence_from_the_bar_to_the_top_is_one_thought(case, by):
    assert hg.connection_drive(silence(T0)["juniper"]["message_times"], T0 + 25 * H) == 0.5
    assert hg.connection_drive(silence(T0)["juniper"]["message_times"], T0 + 45 * H) == 1.0
    [(hours, woke)] = thoughts_of_a_silence(**case)
    assert woke == by and 24 < hours < 25.5


def test_an_offer_seen_in_a_thought_something_else_woke_had_its_thought():
    """The change comes in the same tick as the offer, and the event list goes unread before the offer is over."""
    [first] = thoughts_of_a_silence(offer_after=0)
    assert thoughts_of_a_silence(offer_after=0, change_at=first[0])[0][0] == first[0]
    read, event = inputs(30), made(inputs(30))
    _, offers, woke, _ = tick(PrimeStateV1(), T0, read, event)
    state = hg.note_offers_shown(hg.note_thought(PrimeStateV1(), T0, None), offers, T0)      # woken by a change
    assert woke is not None and state.needs.fired == {}
    for events in ((event,), ()):
        assert tick(state, T0 + H, read, *events, risen_at={"connection:chat_history_log:m1": T0 - H})[2] is None


def test_the_next_silence_and_the_next_move_of_a_series_are_new_rises():
    key = "connection:chat_history_log:m1"
    state = hg.note_offers_shown(PrimeStateV1(), {key: "want:x", "learning:learning:a.b:better": "want:y", "surprise:experience:s": "want:z"}, T0)
    # The offers' own keys stay for a day, whatever happens to their needs.
    had = lambda st, needs, at=T0 + H, **kw: {k for k in hg.track_rises(st, needs, {}, at, **kw).needs.reached if not k.startswith("horizon:")}  # noqa: E731
    assert {k for k in hg.track_rises(state, [], {}, T0 + H).needs.reached if k.startswith("horizon:")} == {"horizon:want:x", "horizon:want:y", "horizon:want:z"}
    assert hg.track_rises(state, [], {}, T0 + 24 * H).needs.reached == {}
    assert had(state, [], hunger_read=False, learning_read=False) == {k for k in state.needs.reached if not k.startswith("horizon:")}               # unread is unknown
    assert had(state, []) == {"surprise:experience:s"}                                                      # may only be crowded out
    assert had(state, [], T0 + 24 * H) == set()
    series = lambda p: {"series": [{"series_id": "a.b", "direction": "better", "p_value": p, "recent": {"mean_skill": 0.4}, "prior": {"mean_skill": 0.1}}]}  # noqa: E731
    up, low = (hg.compute_needs(PrimeStateV1(), T0, None, learning=series(p)) for p in (0.01, 0.9))
    assert up[0].drive >= hg.THRESHOLD and (not low or low[0].drive < hg.THRESHOLD)
    ref = up[0].key
    state = hg.note_offers_shown(PrimeStateV1(), {ref: "want:y"}, T0)
    assert had(state, up) == {ref} and had(state, low) == set()
    fired = hg.note_thought(PrimeStateV1(), T0, up[0])
    assert had(fired, up) == {ref} and had(hg.track_troughs(fired, []), up) == set()                       # it read flat in between
    unnamed = hg.compute_needs(PrimeStateV1(), T0, inputs(30, last=None))                                  # two silences, one ref
    fired = hg.note_thought(PrimeStateV1(), T0, unnamed[0])
    assert had(fired, unnamed) == {"connection:chat_history_log:unknown"} and had(hg.track_troughs(fired, []), unnamed) == set()


def test_the_rises_of_a_series_have_no_end():
    learning = {"series": [{"series_id": "a.b", "direction": "better", "p_value": 0.01, "recent": {"mean_skill": 0.4}, "prior": {"mean_skill": 0.1}}]}
    at = T0 + timedelta(days=400)
    [(need, ref, line, drive)] = risen(None, learning, at)
    for rises in (1, 21, 700):
        rows = [{"reach_id": f"r{i}", "need": need, "need_ref": ref, "line": line, "want_id": None, "reached_at": at - timedelta(days=30), "quiet_at": at}
                for i in range(rises - 1)]
        r = due_reach([(need, ref, line, drive)], held=[HELD], reaches=rows, now=at)
        event = {"family": r.family, "event_ref": r.event_ref, "label": reach_label(r, HELD.words, at)}
        assert offer_of(need, ref, [event], at) == r.event_ref, rises
        assert offer_of(need, ref + "x", [event], at) is None


# --- one silence, one message -----------------------------------------------------------------------------------------


def test_what_a_silence_brought_is_known_and_acting_on_it_is_told_from_holding_it():
    brought, open_, surprise = made(inputs(30)), made(inputs(30, last="m2"), ()), made(inputs(1, SURPRISE))
    assert [need_brought(e) for e in (brought, open_, surprise, {"event_ref": f"want:{TOWN}:wantoffer_000000000001", "label": "a town | touched by a talk"})] == [
        "connection", "connection", "surprise", None]
    state = hg.note_silence_offers(PrimeStateV1(), {"wants": [brought, open_, surprise]})
    ref = brought["event_ref"]
    assert state.needs.silence_offers == {ref: None, open_["event_ref"]: None} and hg.note_silence_offers(state, None) is state
    holding = state.model_copy(update={"concerns": [concern(ref)]})
    did = lambda woke=None, **a: hg.silences_acted_on(holding, PrimeAnswerV1.model_validate(a), woke)  # noqa: E731
    assert did() == did(concerns={"keep": ["c1"]}, pick="none") == did(move={"kind": "take_on", "concern_id": "c2", "why": "w"}) == []
    assert did(ref) == did(pick="c1") == did(move={"kind": "take_on", "concern_id": "c1", "why": "w"}) == did(
        concerns={"drop": [{"concern_id": "c1", "why": "w"}]}) == did(concerns={"add": [{"text": "t", "event_id": ref}]}) == [ref]
    # The words are about what was picked or acted on. A drop or an add beside that says nothing of them, nor one among others.
    two = holding.model_copy(update={"concerns": [*holding.concerns, concern(None).model_copy(update={"concern_id": "c2"})]})
    also = lambda woke=None, **a: hg.silences_acted_on(two, PrimeAnswerV1.model_validate(a), woke)  # noqa: E731
    drops, adds = {"drop": [{"concern_id": "c1", "why": "w"}]}, {"add": [{"text": "t", "event_id": ref}]}
    for edits in (drops, adds):
        assert also(pick="c2", concerns=edits) == also(ref, move={"kind": "take_on", "concern_id": "c2", "why": "w"}, concerns=edits) == []
        assert also(pick="none", concerns=edits) == [ref]
    assert also(concerns={"drop": [*drops["drop"], {"concern_id": "c2", "why": "w"}]}) == [] and also(ref, pick="none") == [ref]
    assert also(move={"kind": "take_on", "concern_id": "new", "why": "w"}, concerns=adds) == [ref]
    # Taking up a want no silence brought: the words are about that want, also when the silence woke Prime.
    assert also(ref, move={"kind": "take_up_want", "want_id": TOWN, "why": "w"}) == []
    m1, m2 = inputs(30), inputs(1, last="m2")
    assert hg.silence_goes_on(ref, m1) and not hg.silence_goes_on(ref, m2) and hg.silence_goes_on(open_["event_ref"], m2)
    assert not hg.silence_goes_on(ref, None) and not hg.silence_goes_on(ref, inputs(30, last=None))
    assert hg.note_message(state, [ref], T0).needs.silence_offers == {ref: T0, open_["event_ref"]: None}
    many = {"wants": [{**open_, "event_ref": f"need:connection:needreach_{i:012x}"} for i in range(30)]}
    assert len(hg.note_silence_offers(state, many).needs.silence_offers) == hg.MAX_SILENCE_OFFERS


def test_the_saved_state_never_holds_a_key_an_older_reader_refuses():
    old = '{"thoughts_at":["2026-12-24T12:00:00Z"],"damp":{},"fired":{}}'
    state = PrimeStateV1.model_validate_json('{"needs":' + old + "}")
    assert state.needs.reached == {} and state.needs.silence_offers == {}
    assert set(state.model_dump()["needs"]) == set(state.model_dump(mode="json")["needs"]) == {"damp", "fired", "thoughts_at"}
    on = hg.note_silence_offers(hg.note_offers_shown(state, {"connection:x": "want:y"}, T0), {"wants": [made(inputs(30))]})
    assert on.needs.reached and on.needs.silence_offers and on.model_dump_json() == state.model_dump_json()
    assert saved_and_read(on) == on and hg.without_reaches(on) == state and hg.without_reaches(state) is state
    [ref] = on.needs.silence_offers
    sent, unsent = hg.note_message(on, [ref], T0), PrimeNeedReachV1.of(on)
    assert unsent.into(sent) == sent and PrimeNeedReachV1.of(sent).into(on) == sent                         # a message that went is never forgotten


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
    # A want a silence brought is still that when its event is off the list and it is a concern.
    held = PrimeStateV1(concerns=[concern(brought["event_ref"])])
    assert shows_needs(held, frame()) == none
    assert shows_needs(hg.note_silence_offers(held, {"wants": [brought]}), frame()) == {**none, "need_wants": True}
    assert "no order to write to Juniper" in more and "One silence of hers" not in more
    assert 'at most one "to_juniper" message' in system_prompt(None, **kw, wants=True, need_wants=True, to_juniper=True)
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


def test_the_turn_of_a_want_a_silence_brought_is_told_it_is_no_order_to_write():
    ref, row = made(inputs(30))["event_ref"], {"concern_text": "a town"}
    plain, brought = (own_choice.adapt(ref, {**row, **more}, why="w", now=T0).prompt for more in ({}, {"for_need": "connection"}))
    assert "it is no order to write to anyone" in brought and "a need rose, connection" in brought and "no order to write" not in plain
    assert plain == own_choice.adapt(ref, {**row, "for_need": None}, why="w", now=T0).prompt


def test_the_families_are_the_ones_the_market_knows():
    from pathlib import Path

    from orion.physiology.families import load_families

    families, _ = load_families(Path(__file__).resolve().parents[3] / "config/physiology/families.yaml")
    assert all(families.get(f) is not None for f in (NEED_FAMILY, WANT_FAMILY))
