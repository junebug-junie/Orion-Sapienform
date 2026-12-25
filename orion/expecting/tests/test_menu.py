"""What may be guessed about, and how code decides what became of it (orion/expecting/menu.py)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.expecting import menu as m
from orion.expecting.ids import expectation_id

T = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)
D = timedelta(days=1)


def past(**kw) -> m.Past:
    base = dict(messages=[], streams={}, streams_began=T - 40 * D, topics={}, acts=[], act_words={})
    return m.Past(**{**base, **kw})


def act(signal="promise_kept", actor="hub.promise", opened=T - H, horizon=72.0, closed=None, value=None, act_id="a", source="producer",
        note=None) -> dict:
    return {"act_id": act_id, "signal_id": signal, "actor": actor, "object_ref": "", "test_before": "", "opened_at": opened,
            "horizon_at": opened + horizon * H, "closed_at": closed, "outcome_value": value, "outcome_source": source, "outcome_note": note}


def often(days=range(2, 28, 2)) -> list:
    return sorted((T - k * D + H, T - k * D + H) for k in days)


def test_the_id_comes_from_the_run_the_thing_and_the_arm():
    a = expectation_id("run-1", "juniper_3h", True)
    assert a.startswith("exp_") and len(a) == 28 and a == expectation_id("run-1", "juniper_3h", True)
    assert len({a, expectation_id("run-1", "juniper_3h", False), expectation_id("run-2", "juniper_3h", True)}) == 3


def test_an_act_rate_counts_only_acts_as_old_as_this_one_with_their_horizon_over():
    old = [act(opened=T - k * D, closed=T - k * D + 30 * H, value=1.0) for k in range(5, 13)]
    quick = [act(opened=T - k * D, closed=T - k * D + H, value=1.0) for k in range(5, 13)]
    lost = [act(opened=T - k * D, closed=T - k * D + 72 * H, value=0.0) for k in range(5, 13)]
    running = [act(opened=T - 2 * D, closed=T - D, value=1.0)]
    rate = m.act_rate([*old, *quick, *lost, *running], act(opened=T - 10 * H), T)
    assert (rate.n, round(rate.rate, 2), rate.kind) == (16, 0.5, "act_kind")


def test_she_just_wrote_and_the_row_says_which_rate_that_is():
    talks = [T - k * D for k in range(1, 29)]
    again = [t + H for t in talks[::2]]
    menu = m.build_menu(past(messages=sorted([*talks, *again, T - timedelta(minutes=5)])), T, open_until={})
    assert [(i.key, i.usual_kind) for i in menu] == [("juniper_3h", "just_wrote"), ("juniper_12h", "just_wrote")]
    assert menu[0].usual == pytest.approx(0.5, abs=0.05) and menu[0].deadline == T + 3 * H


def test_a_thing_is_not_offered_again_while_a_guess_about_it_runs():
    p = past(streams={"street_event": often()})
    (item,) = m.build_menu(p, T, open_until={})
    assert (item.key, item.usual_kind, item.orion_can_cause) == ("street_24h", "clock", False)
    assert m.build_menu(p, T, open_until={"street_24h": T + H}) == []
    assert len(m.build_menu(p, T, open_until={"street_24h": T})) == 1


def test_the_usual_rate_waits_for_a_late_row_as_long_as_the_result_does():
    """An event stored after its window, but within the wait, happened. Leaving it out of the usual rate only would make every "more" look right."""
    late = sorted((T - k * D + 23.8 * H, T - k * D + 25 * H) for k in range(2, 28, 2))
    (item,) = m.build_menu(past(streams={"street_event": late}), T, open_until={})
    assert (item.usual_n, item.usual) == (27, pytest.approx(13.5 / 28))
    assert m.seen_in_past(past(streams={"street_event": [(T + 23.8 * H, T + 25 * H)]}), item).happened is True


def test_an_open_act_keeps_its_id_and_its_own_deadline():
    history = [act(opened=T - k * D, closed=T - k * D + 72 * H, value=float(k % 2), act_id=f"h{k}") for k in range(4, 24)]
    now = act(act_id="open")
    (item,) = m.build_menu(past(acts=[*reversed(history), now], act_words={"open": "to send the drawing"}), T, open_until={})
    assert (item.act_id, item.deadline, item.orion_can_cause) == ("open", now["horizon_at"], True)
    assert m.build_menu(past(acts=[*reversed(history), now]), T, open_until={}) == []  # nobody knows what it was about


def test_a_forecast_keeps_its_own_chance_and_only_one_that_says_something_is_offered():
    held = [m.Forecast("forecast:finding:r1", "a bet comes true: the kettle is slow", 0.95, 40, T + 9 * H),
            m.Forecast("forecast:finding:r2", "a bet comes true: the kettle is loud", 0.6, 40, T + 9 * H),
            m.Forecast("forecast:street:e1", "a van is seen", 0.2, 20, T + 9 * H),
            m.Forecast("forecast:finding:r3", "a bet comes true: late", 0.5, 40, T + 80 * H)]
    (item,) = m.build_menu(past(forecasts=held), T, open_until={})
    assert (item.key, item.usual, item.usual_kind, item.usual_n, item.act_id) == ("forecast:finding:r2", 0.6, "forecast", 40, None)


def test_a_full_menu_keeps_room_for_a_forecast_and_what_orion_can_cause():
    topics = {f"place:room-{i}": often(range(2, 28, 5)) for i in range(6)}
    p = past(messages=sorted(T - k * D + H for k in range(1, 29, 2)), topics=topics,
             streams={"street_event": often(), "office_session": often(), "project_step": often()},
             forecasts=[m.Forecast("forecast:finding:r", "a bet comes true: tea", 0.5, 9, T + H)])
    menu = m.build_menu(p, T, open_until={}, picture_words="I like Room 5 best")
    assert len(menu) == 8 and len({i.key for i in menu}) == 8
    assert menu[-1].key == "step_24h" and menu[-2].key == "forecast:finding:r"
    assert [i.key for i in menu if i.key.startswith("topic:")][0] == "topic:place:room-5"
    assert len(m.build_menu(p, T, open_until={}, limit=3)) == 3


def test_a_name_that_code_made_up_is_not_offered():
    assert m.street_words("cat #1a2b3c", T, T + H) is None and m.street_words("", T, T + H) is None
    assert m.street_words("milk float", T, T + H) == "milk float is seen on the street between Thursday 11:00 and 12:00"


def test_a_quiet_window_did_not_happen_and_needs_separate_proof_to_be_unknown():
    window = dict(opened=T, deadline=T + 24 * H, wait=2 * H)
    assert m.settle_window([], **window).happened is False
    dark = m.settle_window([], **window, not_seen_because="the camera was down")
    assert (dark.happened, dark.why) == (None, "the camera was down")
    row = (T + H, T + 2 * H, "street_event:1")
    seen = m.settle_window([row], **window, not_seen_because="the camera was down")
    assert (seen.happened, seen.ref, seen.at) == (True, "street_event:1", T + H)


@pytest.mark.parametrize("happened, stored, counts", [(-1, 1, False), (0, 0, False), (24, 24, True), (24, 26, True), (24, 27, False), (25, 25, False)])
def test_only_what_happened_after_the_guess_and_was_stored_in_time_settles_it(happened, stored, counts):
    got = m.settle_window([(T + happened * H, T + stored * H)], opened=T, deadline=T + 24 * H, wait=2 * H)
    assert got.happened is counts


def test_a_zero_that_nobody_saw_is_not_a_no():
    """The ledger stores 0 for a real no and for "nobody can tell"; only the source and the note say which."""
    zero = lambda **kw: m.act_answer(act(closed=T, value=0.0, **kw))  # noqa: E731
    assert zero(source="resolver") is False
    assert zero(source="expired", note="no keep within horizon (juniper wrote, no reply delivered it)") is False
    assert zero(source="expired", note="void:not_due condition never met") is None
    assert zero(source="expired", note="void: no juniper chat turn started") is None
    assert zero(signal="juniper_answered", source="expired", note="withdrawn") is None
    old = [act(opened=T - k * D, closed=T - k * D + 72 * H, value=float(k % 2), source="producer" if k % 2 else "expired",
               note=None if k % 2 else "void:not_chat") for k in range(4, 24)]
    rate = m.act_rate(old, act(), T)
    assert rate.n == 10 and rate.rate > 0.9, "a void act is no miss in the usual rate either"


def test_an_act_is_settled_by_the_ledger_and_waits_until_somebody_closes_it():
    end = T + 71 * H
    ask = lambda a, now: m.settle_act(a, deadline=end, now=now)  # noqa: E731
    assert ask(act(closed=T, value=1.0), end).happened is True and ask(act(closed=T, value=0.0), end).happened is False
    void = ask(act(closed=T), end)
    assert (void.happened, void.ref) == (None, "act:a")
    assert ask(act(), end + 27 * H) is None
    assert ask(act(), end + 8 * D).happened is None
    assert ask(None, end).happened is None


def test_a_forecast_is_settled_by_its_own_grader():
    end = T + 5 * H
    ask = lambda s, now=end: m.settle_forecast(s, deadline=end, now=now)  # noqa: E731
    assert [ask(s).happened for s in ("happened", "not_happened", "void", "met", "missed", "unscorable")] == [True, False, None, True, False, None]
    assert ask("open") is None and ask(None) is None and ask(None, end + 8 * D).happened is None


def test_the_share_of_a_window_a_service_was_up():
    assert m.share_up([], T, T + 10 * H) == 1.0
    assert m.share_up([(T - D, False)], T, T + 10 * H) == 0.0
    assert m.share_up([(T - D, False), (T + H, True)], T, T + 10 * H) == pytest.approx(0.9)
    assert m.share_up([(T + 4 * H, False)], T, T + 10 * H) == pytest.approx(0.4)


def test_every_thing_on_a_menu_has_a_way_to_check_it():
    for key in (*m.JUNIPER_HOURS, *m.STREAM_KINDS, "topic:place:garden", "act:promise_kept", "forecast:street:e"):
        assert m.wait_for(key) > timedelta(0)
    with pytest.raises(ValueError):
        m.wait_for("faculty:naps")
