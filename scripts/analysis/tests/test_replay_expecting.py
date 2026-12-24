"""The rules of the Expecting replay: what may be offered, how it is settled, and what counts."""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_expecting as rx  # noqa: E402

T = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)
D = timedelta(days=1)


def item(key="k", family=None, usual=0.5, happened=True, opened=T, hours=3.0, can_cause=False) -> rx.Item:
    return rx.Item(key, family or key, "words", usual, 28, opened, opened + hours * H, can_cause, happened, opened + hours * H)


def past(**kw) -> rx.Past:
    base = dict(messages=[], streams={}, streams_began=T - 40 * D, faculties={}, topics={}, acts=[], act_words={})
    return rx.Past(**{**base, **kw})


def act(signal="promise_kept", actor="hub.promise", opened=T - H, horizon=72.0, closed=None, value=None, act_id="a") -> dict:
    return {"act_id": act_id, "signal_id": signal, "actor": actor, "object_ref": "", "test_before": "", "opened_at": opened,
            "horizon_at": opened + horizon * H, "closed_at": closed, "outcome_value": value}


def test_the_word_moves_the_usual_odds():
    assert rx.stated(0.5, "more") == pytest.approx(2 / 3)
    assert rx.stated(0.5, "much more") == pytest.approx(0.8)
    assert rx.weight(0.5, "much more", True) == pytest.approx(0.47, abs=0.005)
    assert rx.weight(0.5, "much more", False) == pytest.approx(-0.916, abs=0.005)
    assert rx.weight(0.3, "none", True) == 0


def test_moments_are_spread_and_quiet_hours_make_one():
    turns = [T, T + 0.2 * H, T + 3.5 * H, T + 20 * H]
    got = rx.pick_moments(turns, T, T + 24 * H)
    assert got[:2] == [("turn", T), ("turn", T + 3.5 * H)]
    assert ("away", T + 9.5 * H) in got
    assert all(b - a >= rx.MOMENT_GAP for (_, a), (_, b) in zip(got, got[1:]))
    assert all(b - a <= rx.AWAY_AFTER for (_, a), (_, b) in zip(got, got[1:]))


def test_a_usual_rate_uses_nothing_from_after_the_moment():
    future = [(T + 2 * H, T + 2 * H)]
    assert rx.daily_rate(future, at=T, length=24 * H, began=T - 40 * D)[0] == pytest.approx(0.5 / 29)
    # Happened before, stored after the wait: the outcome would not count it either.
    late = [(T - 3 * D + H, T - H)]
    assert rx.daily_rate(late, at=T, length=24 * H, began=T - 40 * D)[0] == pytest.approx(0.5 / 29)
    assert rx.daily_rate([], at=T, length=24 * H, began=T - 5 * D) is None


def test_an_act_rate_counts_only_acts_as_old_as_this_one_with_their_horizon_over():
    old = [act(opened=T - k * D, closed=T - k * D + 30 * H, value=1.0) for k in range(5, 13)]
    quick = [act(opened=T - k * D, closed=T - k * D + H, value=1.0) for k in range(5, 13)]
    lost = [act(opened=T - k * D, closed=T - k * D + 72 * H, value=0.0) for k in range(5, 13)]
    running = [act(opened=T - 2 * D, closed=T - D, value=1.0)]
    now = act(opened=T - 10 * H)
    rate, n = rx.act_rate([*old, *quick, *lost, *running], now, T)
    assert (n, round(rate, 2)) == (16, 0.5)


def test_an_act_is_not_offered_before_its_horizon_is_over_even_when_it_already_closed():
    history = [act(opened=T - k * D, closed=T - k * D + 72 * H, value=float(k % 2)) for k in range(4, 24)]
    now = act(opened=T - H, closed=T + H, value=1.0, act_id="open")
    p = past(acts=[*reversed(history), now], act_words={"open": "to send the drawing"})
    assert rx.build_menu(p, T, T + 10 * H, {}) == []
    menu = rx.build_menu(p, T, T + 100 * H, {})
    assert [(i.family, i.can_cause, i.happened) for i in menu] == [("promise", True, True)]


def test_a_quiet_stream_did_not_happen_and_is_not_offered_again_while_open():
    seen = [(T - k * D + H, T - k * D + H) for k in range(2, 28, 2)]
    p = past(streams={"street_event": seen})
    running: dict = {}
    (first,) = rx.build_menu(p, T, T + 9 * D, running)
    assert first.happened is False and first.settled_at == T + 24 * H
    assert rx.build_menu(p, T + 3 * H, T + 9 * D, running) == []
    assert len(rx.build_menu(p, T + 25 * H, T + 9 * D, running)) == 1


def test_a_memory_about_something_older_does_not_settle_a_topic():
    base = [(T - k * D + H, T - k * D + 2 * H) for k in range(4, 28, 4)]
    before = (T - H, T + H)  # happened before the guess, stored after it
    menu = rx.build_menu(past(topics={"place:garden": [*base, before]}), T, T + 9 * D, {})
    assert [i.happened for i in menu] == [False]
    menu = rx.build_menu(past(topics={"place:garden": [*base, (T + H, T + 8 * H)]}), T, T + 9 * D, {})
    assert [i.happened for i in menu] == [True]


def test_only_things_that_are_neither_rare_nor_sure_are_offered():
    always = [(T - k * D + H, T - k * D + H) for k in range(1, 30)]
    assert rx.build_menu(past(streams={"street_event": always}), T, T + 9 * D, {}) == []


def test_the_two_prompts_differ_only_by_the_picture():
    menu = [item()]
    bare = rx.guess_prompt(menu, T, T - H, None)
    full = rx.guess_prompt(menu, T, T - H, ["I am waiting for a parcel."])
    block = "\n\nWhat I understand about how things stand now:\nP1 I am waiting for a parcel."
    assert full.replace(block, "") == bare and "60 minutes ago" in bare
    other = rx.guess_prompt(menu, T, T - H, None, word_first=True)
    assert bare.index('"why": "..."') < bare.index('"word": "..."') and other.index('"word": "..."') < other.index('"why": "..."')
    assert "<" not in bare + other


def test_reading_an_answer():
    text = json.dumps({"guesses": [{"thing": "X1", "word": "much_more", "claims": ["P1"], "why": "w"}, {"thing": "X2", "word": "maybe"},
                                   {"thing": "X9", "word": "less"}]})
    got, unread = rx.read_guesses(text, 3)
    assert got[1]["word"] == "much more" and list(got) == [1] and unread == 2
    assert rx.read_guesses('{"guesses": [{"thing": "X2", "word": "as usual"}]}', 3)[0][2]["word"] == "none"
    with pytest.raises(ValueError):
        rx.read_guesses('{"guesses": []}', 3)


def test_overlapping_windows_of_one_family_count_once():
    pairs = [rx.Pair(T, item("a", "f", opened=T, hours=12), "more", "none"),
             rx.Pair(T, item("b", "f", opened=T + 3 * H), "more", "none"),
             rx.Pair(T, item("a", "f", opened=T + 12 * H), "more", "none"),
             rx.Pair(T, item("c", "g", opened=T), "more", "none")]
    assert sorted(len(g) for g in rx.groups_of(pairs)) == [1, 1, 2]


def _world(right: bool, days: int = 40, per_day: int = 4) -> list[rx.Pair]:
    import random
    rng = random.Random(3)
    out = []
    for d in range(days):
        for k in range(per_day):
            y = rng.random() < 0.5
            word = ("more" if y else "less") if right and rng.random() < 0.8 else rng.choice(["more", "less"])
            out.append(rx.Pair(T, item(f"k{k}", happened=y, opened=T + d * D), word, rng.choice(["more", "less", "none"])))
    return out


def test_the_verdict_sees_a_picture_that_knows_and_one_that_does_not():
    assert rx.score(_world(True))["verdict"].startswith("yes")
    assert not rx.score(_world(False))["verdict"].startswith("yes")
    assert rx.score(_world(True, days=10))["verdict"].startswith("unclear")


def test_a_picture_that_only_makes_the_model_say_less_is_not_a_yes():
    import random
    first_alone = yes = 0
    for seed in range(40):
        rng = random.Random(seed)
        pairs = [rx.Pair(T, item(f"k{k}", happened=rng.random() < 0.5, opened=T + d * D),
                         "more" if rng.random() < 0.03 else "none", rng.choice(["much more", "much less", "none"]))
                 for d in range(40) for k in range(4)]
        got = rx.score(pairs)
        first_alone += got["main"]["test1_picture_against_no_picture"]["p"] <= rx.ALPHA
        yes += got["verdict"].startswith("yes")
    assert first_alone > 30 and yes <= 3  # chance alone gives about 1 in 20


@pytest.mark.parametrize("first, second, says", [
    ((0.01, 0.05), (0.01, 0.05), "yes"), ((0.01, 0.05), (0.30, 0.05), "unclear"), ((0.30, 0.05), (0.01, 0.05), "unclear"),
    ((0.60, 0.01), (0.30, 0.05), "no"), ((0.01, 0.05), (0.70, 0.01), "no")])
def test_a_weak_test_is_unclear_and_only_a_ruled_out_gain_is_a_no(first, second, says):
    block = lambda x: {"p": x[0], "gain_at_most": x[1]}  # noqa: E731
    main = {"counted": 300, "test1_picture_against_no_picture": block(first), "test2_picture_against_usual": block(second)}
    assert rx.verdict(main).startswith(says)


def test_a_saved_run_scores_the_same_again(tmp_path):
    pairs = _world(True)
    path = tmp_path / "run.json"
    moments = [{"at": at, "claims": ["a claim"], "menu": [], "answers": {}} for at in sorted({p.moment for p in pairs})]
    path.write_text(json.dumps({"pairs": [rx.asdict(p) for p in pairs], "moments": moments}, default=str))
    got = rx.rescore(str(path))
    got.pop("checks")
    assert got == rx.score(pairs)


def test_a_redacted_run_scores_the_same_and_says_nothing_private(tmp_path):
    pairs = _world(True) + [rx.Pair(T + 2 * H, item("topic:person:Zebulon", family="k0", opened=T + 2 * H, happened=False), "more", "less", ["P1"], "Zebulon said so"),
                            rx.Pair(T, item("promise", can_cause=True), "less", "more"), rx.Pair(T, item("z"), None, "more")]
    pairs[0] = rx.replace(pairs[0], item=rx.replace(pairs[0].item, key="faculty:sleepy"))
    moments = [{"at": at, "claims": ["Zebulon came by"], "menu": [], "answers": {}} for at in sorted({p.moment for p in pairs})]
    private, public = tmp_path / "run.json", tmp_path / "redacted.json"
    private.write_text(json.dumps({"pairs": [rx.asdict(p) for p in pairs], "moments": moments}, default=str))
    public.write_text(json.dumps(rx.redact(str(private))))
    whole = rx.score(pairs)
    got = rx.rescore(str(public))
    whole.pop("by_kind"), got.pop("by_kind")  # the kinds are hidden on purpose
    assert got == whole
    text = public.read_text()
    assert not any(word in text for word in ("Zebulon", "sleepy", "promise", "2026", "P1"))
    assert set(rx.redact(str(private))["redacted"][0]) == {"day", "group", "kind", "usual", "windows", "with_picture", "without", "happened", "claims"}


def test_the_checks_count_what_was_left_out_named_and_too_thin(tmp_path):
    thin = rx.replace(item("b"), usual_n=7)
    later = T + 5 * D
    pairs = [rx.Pair(T, item("a"), "more", "none", ["P2", "P9"]), rx.Pair(T, thin, "less", "less", []),
             rx.Pair(later, item("a", opened=later, happened=False), "none", "more", ["P1"])]
    reply = json.dumps({"guesses": [{"thing": "X1", "word": "more"}]})
    row = lambda at, n, *items: {"at": at, "claims": [f"c{i}" for i in range(n)], "menu": [rx.asdict(i) for i in items],  # noqa: E731
                                 "answers": {"with_picture": {"reply": reply}, "without": {"reply": reply}}}
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"pairs": [rx.asdict(p) for p in pairs], "moments": [row(T, 2, item("a"), thin), row(later, 20, item("a"))]}, default=str))
    got = rx.rescore(str(path))
    assert got["checks"]["left_out_by_the_model"] == {"asked": 3, "with_picture": 1, "without": 1, "replies_unreadable": 0}
    assert got["checks"]["arms"] == {"counted": 3, "same_answer": 1, "both_as_usual_not_counted": 0}
    used = got["checks"]["claims_used"]  # P9 names nothing; a claim named with "as usual" is counted apart
    assert (used["guesses_with_a_word"], used["naming_a_claim"], used["distinct_claims_named"], used["named_with_as_usual"]) == (2, 1, 1, 1)
    assert rx.rescore(str(path), min_windows=14)["asked"] == 2
    assert rx.rescore(str(path), max_claims=12)["asked"] == 2


def test_usual_rates_that_run_low_are_corrected_before_a_word_gets_credit():
    pairs = [rx.Pair(T, item(f"k{k}", usual=0.5, happened=k > 0, opened=T + d * D), "more", "none") for d in range(20) for k in range(4)]
    fixed = rx.checks(pairs, [{"at": T.isoformat(), "claims": [], "menu": [], "answers": {}}])["with_usual_rates_corrected"]
    assert fixed["shift_in_log_odds"] == pytest.approx(math.log(3), abs=0.01)
    assert rx.score(pairs)["main"]["test2_picture_against_usual"]["gain_per_result"] > 0 > fixed["test2_picture_against_usual"]["gain_per_result"]


def test_concerns_are_read_from_the_block_a_turn_was_shown():
    prompt = ("PRIME block: keep the line's [prime_concern:...] ref.\n- Holding (55 min): Find out why the fan… [prime_concern:ab12]\n"
              "- Holding (2 h): Write (soon) to a friend [prime_concern:cd34] [arc:x:1]\n- Last thought: quiet [thought:t1]")
    assert rx.held_lines(prompt) == [("ab12", "Find out why the fan", []), ("cd34", "Write (soon) to a friend", ["arc:x:1"])]


def test_a_failed_call_and_an_unknown_result_never_count():
    pairs = [rx.Pair(T, item(), None, "more"), rx.Pair(T, item(happened=None), "more", "more"), rx.Pair(T, item(), "none", "none")]
    got = rx.score(pairs)
    assert (got["a_call_failed"], got["unknown"], got["both_said_none"], got["results"]) == (1, 1, 1, 0)


def test_things_orion_can_cause_stay_out_of_the_main_test():
    got = rx.score([rx.Pair(T, item(can_cause=True), "more", "none"), rx.Pair(T, item("z"), "less", "none")])
    assert got["main"]["counted"] == 1 and got["things_orion_can_cause"]["counted"] == 1


def test_the_picture_after_a_run_that_stored_nothing_is_the_one_before_it():
    claim = lambda i: {"claim_id": i, "claim_text": i.upper()}  # noqa: E731
    runs = [{"outcome": "version", "picture": [claim("a"), claim("b")], "dropped": []},
            {"outcome": "no_valid_claims", "picture": [], "dropped": [{"claim_id": "a"}]},
            {"outcome": "call_failed", "picture": [], "dropped": []}]
    assert rx.pictures(runs) == [["A", "B"], ["B"], ["B"]]
