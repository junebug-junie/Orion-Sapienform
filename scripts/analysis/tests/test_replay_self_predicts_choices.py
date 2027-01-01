"""The 9c replay: what a model may see of a choice, and that the score finds a real signal and no false one."""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_self_predicts_choices as m  # noqa: E402

T0 = datetime(2026, 11, 1, 18, tzinfo=timezone.utc)


def row(i, picked, options=("a", "b"), at=None, **extra):
    all_ = {k: {"key": k, "text": f"thing {k}", "market_rank": 7} for k in options}
    return {"choice_id": f"c{i}", "occurred_at": at or T0 + timedelta(days=i), "declined_all": picked is None, "chosen": all_.get(picked),
            "alternatives": [o for k, o in all_.items() if k != picked], "situation": {"binding": "SECRET"}, **extra}


def word(i, at, now=False):
    return {"entry_id": f"w{i}", "content": f"words {i}", "created_at": at, "is_now": now, "is_story": False}


def test_the_docstring_states_the_numbers_the_code_uses():
    assert f"last {m.RECORD} choices" in m.__doc__ and f"first {m.BURN_IN} days" in m.__doc__


def test_a_model_sees_only_what_was_there_before_the_choice():
    rows = [row(0, "a"), row(1, None), row(2, "b", ("b", "c"))]
    words = [word(1, T0 - timedelta(days=1)), word(2, T0 + timedelta(days=1, hours=1)), word(3, T0 + timedelta(days=2, seconds=1))]
    got = m.prepare(m.read_choices(rows), words)
    assert [c.words_id for c in got] == ["w1", "w1", "w2"]
    assert got[2].record == [m._past_line(m.read_choices(rows)[0]), m._past_line(m.read_choices(rows)[1])]
    assert got[0].record == [] and got[1].record[0].startswith("took: thing a | passed over: thing b")
    seen = "".join(m.prompt_for(c, a) for c in got for a in m.ARMS)
    assert "SECRET" not in seen and "market" not in seen and "words 3" not in seen
    # The four prompts differ only by the blocks about Orion.
    last = got[2]
    assert m.prompt_for(last, "words").replace("Who Orion is, in Orion's own words:\nwords 2\n\n", "") == m.prompt_for(last, "nothing")
    assert "words 2" not in m.prompt_for(last, "record") and "took:" not in m.prompt_for(last, "words")


def test_an_answer_to_who_am_i_now_goes_before_an_older_kind_of_answer():
    words = [word(1, T0 - timedelta(days=3), now=True), word(2, T0 - timedelta(days=1))]
    assert m.prepare(m.read_choices([row(0, "a")]), words)[0].words_id == "w1"


def test_the_same_menu_on_one_day_counts_once_and_place_says_nothing():
    same = [row(i, None if i % 2 else "a", at=T0 + timedelta(minutes=i)) for i in range(5)]
    assert [c.choice_id for c in m.once_a_day(m.read_choices(same))] == ["c0"]
    many = m.read_choices([row(i, "a") for i in range(400)])
    assert 0.4 < sum(c.options[0]["key"] == "a" for c in many) / 400 < 0.6


@pytest.mark.parametrize("text", ["", "{}", '{"chances": {"A": 50, "B": 50}}', '{"chances": {"A": 0, "B": 0, "C": 0}}', '{"chances": {"A": -5, "B": 50, "C": 5}}'])
def test_a_reply_without_a_chance_for_every_answer_is_a_failed_call(text):
    [c] = m.read_choices([row(0, "a")])
    with pytest.raises(ValueError):
        m.read_chances(text, c)


def test_chances_are_read_with_or_without_the_wrapper_and_none_is_impossible():
    [c] = m.read_choices([row(0, "a")])
    for text in ('{"chances": {"A": "100%", "B": 0, "C": 0}}', '```json\n{"A": 100, "B": 0, "C": 0}\n```'):
        got = m.read_chances(text, c)
        assert sum(got.values()) == pytest.approx(1) and min(got.values()) == pytest.approx(m.FLOOR)


def world(knows, days=40, per_day=6, seed=3):
    """Choices whose pick is random. An arm in ``knows`` leans to the right answer, the others lean anywhere."""
    rng = random.Random(seed)
    rows = [row(f"{d}-{j}", rng.choice(["a", "b", None]), at=T0 + timedelta(days=d, minutes=j)) | {"choice_id": f"{d}-{j}"} for d in range(days) for j in range(per_day)]
    for i, r in enumerate(rows):  # a menu of its own each time, so all count
        for o in [*([r["chosen"]] if r["chosen"] else []), *r["alternatives"]]:
            o["key"] += str(i)
    choices = m.prepare(m.read_choices(rows), [word(1, T0 - timedelta(days=1))])
    for c in choices:
        for arm in m.ARMS:
            lean = c.picked if arm in knows and rng.random() < 0.75 else rng.choice(c.answers)
            c.said[arm] = m.read_chances(json.dumps({chr(65 + i): 70 if k == lean else 15 for i, k in enumerate(c.answers)}), c)
    return choices


def test_words_that_know_win_and_words_that_do_not_are_ruled_out():
    yes = m.score(world({"words", "both"}))
    assert yes["verdict"].startswith("yes") and yes["loss"]["words"] < yes["loss"]["usual"] and yes["last_size"]["words"] > 0.3
    assert m.score(world({"record", "both"}))["verdict"].startswith("no")
    assert not m.score(world(set()))["verdict"].startswith("yes")
    assert m.score(world({"words", "both"}, days=12))["verdict"].startswith("unclear: 24 counted")


def test_words_as_good_as_the_record_are_not_a_yes():
    assert not m.score(world({"words", "record", "both"}))["verdict"].startswith("yes")


def test_a_size_is_never_fitted_on_the_day_it_scores():
    choices = world({"words"}, days=m.BURN_IN + 2)
    before = m.score(choices)
    for c in choices:
        if c.day == max(x.day for x in choices):
            c.picked = next(k for k in c.answers if k != c.picked)
    after = m.score(choices)
    assert before["last_size"] == after["last_size"] and before["loss"] != after["loss"]


def test_a_failed_call_takes_its_choice_with_it_and_a_run_goes_on():
    choices = m.prepare(m.read_choices([row(0, "a"), row(1, "b")]), [word(1, T0 - timedelta(days=1))])
    calls = []

    def ask(prompt, corr):
        calls.append(prompt)
        if len(calls) == 2:
            raise RuntimeError("seat lost")
        return {"text": '{"chances": {"A": 40, "B": 30, "C": 30}}', "model": "m", "latency_ms": 1}

    said, notes = [], []
    m.ask_all(choices, ask, notes, say=said.append)
    assert len(calls) == 8 and m.score(choices)["a_call_failed"] == 1 and said == ["2 of 2 choices, 1 failed calls"]


def test_a_menu_of_one_is_no_choice_and_still_part_of_the_record():
    rows = [row(0, None, ("a",)), row(1, "b", ("b", "c"))]
    [c] = m.prepare(m.read_choices(rows), [word(1, T0 - timedelta(days=1))])
    assert c.choice_id == "c1" and c.record == ["took none of: thing a"] and c.usual[m.NONE] == 0.5


def test_the_verdict_says_which_words_it_is_about():
    choices = world({"words", "both"})
    assert m.score(choices)["verdict"].endswith("before the story)")
    for c in choices:
        c.is_story = True
    got = m.score(choices)
    assert got["from_before_the_story"] == 0 and got["verdict"].endswith("the record (fit, not cause)")


def test_a_yes_must_hold_without_the_menus_that_quote_the_words():
    choices = world({"words", "both"})
    assert m.score(choices)["menus_that_quote_the_words"] == 0
    quote = "a thing that says word for word what the answer of that day said"
    for c in choices[: len(choices) * 9 // 10]:
        c.words = f"I am {quote}."
        c.options[0]["text"] = quote
    got = m.score(choices)
    assert got["menus_that_quote_the_words"] > 200 and got["verdict"].startswith("unclear: yes only with") and got["verdict"].endswith("before the story)")


def test_a_no_needs_the_stricter_limit():
    near = {"p": 0.6, "gain_per_result": 0.0, "se": 0.0161, "days": 35, "gain_at_most": 0.0272}  # ruled out at 5 in 100, not at 5 in 300
    got = {"counted": 200, "from_before_the_story": 0, "from_a_story": 200, "words_against": {r: near for r in m.RIVALS}}
    assert m.gain_at_most(near, m.ALPHA) < m.MIN_USEFUL_GAIN and m.verdict(got).startswith("unclear")


def test_an_earlier_answer_is_kept_only_for_the_same_prompt_and_route():
    ready = lambda text="thing": m.prepare(m.read_choices([row(0, "a")]), [word(1, T0 - timedelta(days=1)) | {"content": text}])  # noqa: E731
    first = ready()
    m.ask_all(first, lambda p, c: {"text": '{"A": 40, "B": 30, "C": 30}', "model": "m", "latency_ms": 1}, [], "r1", say=lambda s: None)
    earlier = {"choices": [m.asdict(first[0])]}
    assert m.take_up(ready(), earlier, "r1") == 4 and m.take_up(ready(), earlier, "r2") == 0
    assert m.take_up(ready("other words"), earlier, "r1") == 2  # the two arms that show no words


class Python310(datetime):
    """There a fraction of a second must have three or six digits, and Postgres leaves out the zeros at the end."""

    @classmethod
    def fromisoformat(cls, text):
        assert len(text.partition(".")[2].partition("+")[0]) in (0, 3, 6), text
        return datetime.fromisoformat(text)


def test_a_count_needs_only_what_orions_container_has(monkeypatch, capsys):
    """2026-12-31: --no-model could not connect there. It asked for a service .env and for psycopg; that container has the read-only
    DSN and psycopg2."""
    def no_host(*_):
        raise SystemExit("no DSN: set ORION_PAGES_DSN")

    asked = []

    def over_dsn(query, dsn):
        asked.append(dsn)
        assert "::text FROM" in query  # psycopg2 turns json into a list, and the reader would then print it as Python
        rows = [row(0, "a", at=T0), row(1, None)] if m.CHOICES_SQL in query else [word(1, T0 - timedelta(days=1))]
        return json.dumps(rows, default=datetime.isoformat).replace("18:00:00+", "18:00:00.12345+")

    monkeypatch.setattr(m.bench, "_live_tools", no_host)
    monkeypatch.setattr(m.bench, "connect", no_host)
    monkeypatch.setattr(m, "datetime", Python310)
    monkeypatch.setattr(m.gate, "_read_over_dsn", over_dsn)
    monkeypatch.setenv("ORION_READONLY_PG_DSN", "postgresql://orion_readonly:CHANGE_ME@h/d")
    monkeypatch.setenv("ORION_CURIOSITY_PG_DSN", "postgresql://orion_readonly:x@db/d")
    assert m.main(["--no-model"]) == 0
    assert asked == ["postgresql://orion_readonly:x@db/d"] * 2
    got = json.loads(capsys.readouterr().out)
    assert (got["asked_about"], got["took_none"], got["different_words"]) == (2, 1, 1)
