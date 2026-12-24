"""The menu, the words and the guess call. Pure."""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import pytest

from orion.expecting.guess import GuessReplyError, guess_prompt, read_guesses
from orion.expecting.menu import MENU_MAX, Past, act_result, build_menu, daily_rate
from orion.expecting.words import WORDS, stated_chance, surprise, weight
from orion.schemas.expecting import ExpectationClaimRefV1

NOW = datetime(2026, 12, 24, 20, 0, tzinfo=timezone.utc)
H, D = timedelta(hours=1), timedelta(days=1)


def every_other_day(offset=H, days=30):
    return [(NOW - k * D + offset, NOW - k * D + offset) for k in range(1, days) if k % 2]


def act(act_id, signal, actor, opened, *, horizon=12 * H, closed=None, value=None, source=None, note=None):
    return dict(act_id=act_id, signal_id=signal, actor=actor, object_ref=None, test_before=None, opened_at=opened, horizon_at=opened + horizon,
                closed_at=closed, outcome_value=value, outcome_source=source, outcome_note=note)


def a_past(**changes):
    times = every_other_day()
    base = dict(messages=sorted(t for t, _ in times), streams={"office_session": times, "project_step": times},
                streams_began={"office_session": NOW - 40 * D, "street_event": NOW - 40 * D, "project_step": NOW - 40 * D},
                topics={f"topic:thing_{i}": [(t, t) for k in range(1, 30) if k % 4 == 0 for t in [NOW - k * D + H]] for i in range(5)})
    return Past(**{**base, **changes})


def test_a_word_moves_the_usual_odds_and_the_weight_is_against_the_usual_rate():
    assert stated_chance(0.5, "more") == pytest.approx(2 / 3) and stated_chance(0.5, "none") == 0.5
    assert stated_chance(0.2, "much less") == pytest.approx(0.0588, abs=1e-3)
    assert weight(0.5, stated_chance(0.5, "more"), True) == pytest.approx(math.log(4 / 3))
    assert weight(0.5, stated_chance(0.5, "more"), False) == pytest.approx(math.log(2 / 3))
    assert weight(0.3, 0.3, True) == 0 and surprise(0.25, True) == pytest.approx(math.log(4))


def test_the_menu_holds_only_uncertain_things_and_at_most_eight():
    items = build_menu(a_past(), NOW, picture_words="the thing 3 on the bench")
    keys = [i.key for i in items]
    assert len(items) <= MENU_MAX and len(set(keys)) == len(keys) and all(0.1 <= i.usual <= 0.9 for i in items)
    assert "street_event_24h" not in keys, "it never happened, so its usual rate is under 10 in 100"
    assert [k for k in keys if k.startswith("topic:")][0] == "topic:topic:thing_3", "a topic the picture names comes first"
    assert [i.key for i in items if i.orion_can_cause] == ["project_step_24h"]
    assert "juniper_3h" in keys and "juniper_3h" not in [i.key for i in build_menu(a_past(), NOW, open_keys={"juniper_3h"})]


def test_a_window_counts_only_what_was_stored_in_time():
    late = [(t, t + 3 * D) for t, _ in every_other_day()]
    assert daily_rate(late, at=NOW, length=D, began=NOW - 40 * D, wait=2 * H)[0] < 0.05
    assert daily_rate(every_other_day(), at=NOW, length=D, began=NOW - 5 * D) is None, "under 7 windows there is no usual rate"


def test_an_open_act_uses_how_often_acts_like_it_came_true_and_never_an_expired_one():
    acts = [act(f"o{i}", "juniper_answered", "vision.ask", NOW - (i + 2) * D, closed=NOW - (i + 2) * D + 6 * H, value=float(i % 2)) for i in range(10)]
    acts += [act(f"e{i}", "juniper_answered", "vision.ask", NOW - (i + 2) * D, closed=NOW - D, value=0.0, source="expired") for i in range(10)]
    acts.append(act("open", "juniper_answered", "vision.ask", NOW - H))
    [item] = [i for i in build_menu(a_past(acts=acts, act_words={"open": "is the fan loud?"}), NOW) if i.act_id]
    assert item.key == "act:open" and item.usual == pytest.approx(0.5) and item.usual_n == 10 and "is the fan loud?" in item.text
    assert not [i for i in build_menu(a_past(acts=acts), NOW) if i.act_id], "an act nobody can put in words is not offered"


def test_expired_and_void_acts_are_unknown_and_an_open_one_has_no_result():
    assert act_result(act("a", "s", "x", NOW)) is None
    for source, note in (("expired", None), ("resolver", "void: the hub was down")):
        assert act_result(act("a", "s", "x", NOW, closed=NOW, value=0.0, source=source, note=note))[0] == "unknown"
    assert act_result(act("a", "s", "x", NOW, closed=NOW, value=0.0, source="resolver")) == ("did_not_happen", None)


def test_the_two_prompts_differ_only_by_the_picture():
    items = build_menu(a_past(), NOW)
    shown = guess_prompt(items, NOW, NOW - 3 * H, ["The fan is loud.", "Juniper rests."])
    plain = guess_prompt(items, NOW, NOW - 3 * H, None)
    section = "\n\nWhat I understand about how things stand now:\nP1 The fan is loud.\nP2 Juniper rests."
    assert section in shown and shown.replace(section, "") == plain and "3 hours ago" in plain


def test_a_reply_becomes_one_guess_per_thing_and_no_number_is_read():
    refs = [ExpectationClaimRefV1(claim_id="uc_1", root_claim_id="uc_0")]
    got, unread = read_guesses(json.dumps({"guesses": [
        {"thing": "X1", "word": "More", "claims": ["P1", "P9"], "why": "It is loud."}, {"thing": "X2", "word": "80%"},
        {"thing": "X3", "word": "as usual"}, {"thing": "X9", "word": "less"}]}), 4, refs)
    assert [g.word for g in got] == ["more", "none", "none", "none"] and got[0].claims == refs and unread == 2
    for bad in ("no idea", '{"guesses": []}', '{"guesses": [{"thing": "X1", "word": "maybe"}]}'):
        with pytest.raises(GuessReplyError):
            read_guesses(bad, 2)
    assert set(WORDS) == {"much less", "less", "none", "more", "much more"}
