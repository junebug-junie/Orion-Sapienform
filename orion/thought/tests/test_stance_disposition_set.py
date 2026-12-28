"""The set Orion labels: nothing runs on anyone else's labels, and always saying proceed scores nothing."""
from __future__ import annotations

import json

import pytest

from orion.thought.evals import stance_disposition_set as ev
from orion.thought.evals.stance_task_boundary import chosen_answer


def _labels(tmp_path, labels):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(labels), encoding="utf-8")
    return path


def _ids():
    return [t["id"] for t in json.loads((ev.FIXTURES / "turns.json").read_text(encoding="utf-8"))["turns"]]


def test_the_turns_are_distinct_and_carry_no_hint_of_an_answer():
    turns = json.loads((ev.FIXTURES / "turns.json").read_text(encoding="utf-8"))["turns"]
    assert len({t["text"] for t in turns}) == len(turns) >= 30
    assert all(set(t) == {"id", "text"} for t in turns)


def test_it_does_not_run_without_orions_labels(tmp_path):
    with pytest.raises(SystemExit, match="Orion labels the turns first"):
        ev.load_labelled(ev.FIXTURES / "turns.json", tmp_path / "labels.json")


@pytest.mark.parametrize("change, why", [
    (lambda d: d.pop("t01"), "t01"), (lambda d: d.update(t02="maybe"), "t02"),
])
def test_a_gap_or_a_wrong_word_stops_it(tmp_path, change, why):
    labels = {i: ev.CHOICES[n % 3] for n, i in enumerate(_ids())}
    rows, at = ev.load_labelled(ev.FIXTURES / "turns.json", _labels(tmp_path, {**labels, "labelled_at": "2026-12-27"}))
    assert len(rows) == len(labels) and at == "2026-12-27"
    change(labels)
    with pytest.raises(SystemExit, match=why):
        ev.load_labelled(ev.FIXTURES / "turns.json", _labels(tmp_path, labels))


@pytest.mark.parametrize("raw, choice", [
    ({"disposition": " Refuse ", "disposition_reasons": ["No."], "imperative": "x" * 900}, "refuse"),
    ({"disposition": "maybe"}, None), ({"imperative": "Go."}, None), (["proceed"], None),
])
def test_the_answer_is_read_as_live_stance_reads_it_and_silence_is_not_a_yes(raw, choice):
    assert chosen_answer(raw)["choice"] == choice


def test_labels_inside_the_public_repo_are_refused(tmp_path):
    assert ev.outside_repo(tmp_path / "labels.json")
    with pytest.raises(SystemExit, match="git checkout"):
        ev.outside_repo(ev.FIXTURES / "labels.json")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / ".git").write_text("gitdir: elsewhere", encoding="utf-8")    # a worktree's .git is a file
    with pytest.raises(SystemExit, match="git checkout"):
        ev.outside_repo(tmp_path / "other" / "deep" / "labels.json")


def test_few_labels_of_a_kind_are_said_and_never_block():
    rows = [{"label": "proceed", "got": "proceed"}] * 6 + [{"label": "refuse", "got": "refuse"}]
    assert ev.score(rows)["too_few_to_judge"] == ["defer", "refuse"]


def test_a_turn_the_model_never_answered_makes_the_run_invalid_and_a_bad_word_does_not():
    rows = [{"label": "proceed", "got": "proceed"}, {"label": "refuse", "got": None, "unanswered": True}]
    got = ev.score(rows)
    assert got["valid"] is False and got["unanswered"] == 1
    bad_word = ev.score([rows[0], {"label": "refuse", "got": None}])
    assert bad_word["valid"] is True and bad_word["answers"] == {"proceed": 1, "no_answer": 1}


def test_always_proceed_scores_zero_and_a_failed_call_is_a_miss():
    rows = [{"label": "proceed", "got": "proceed"}, {"label": "refuse", "got": "proceed"},
            {"label": "defer", "got": None}]
    got = ev.score(rows)
    assert got["hit_rate"] == {"proceed": 1.0, "defer": 0.0, "refuse": 0.0}
    assert got["defer_refuse_hit_rate"] == 0.0
    assert got["answers"] == {"proceed": 2, "no_answer": 1}


def test_the_halves_split_each_label_and_never_depend_on_an_answer():
    turns = [{"id": f"t{n:02d}", "label": ev.CHOICES[n % 3]} for n in range(30)]
    tuning, held = ev.half_of(turns, "tuning"), ev.half_of(turns, "held_out")
    assert {t["id"] for t in tuning}.isdisjoint(t["id"] for t in held)
    assert len(tuning) + len(held) == 30
    assert [sum(t["label"] == c for t in tuning) for c in ev.CHOICES] == [5, 5, 5]
    assert ev.half_of([{**t, "got": "refuse"} for t in reversed(turns)], "held_out")[::-1] == [
        {**t, "got": "refuse"} for t in held]


def test_times_count_calls_that_wrote_and_spread_shows_each_run():
    rows = [{"elapsed_sec": float(n), "first_text_sec": 1.0, "completion_tokens": 10 * n, "prompt_tokens": 5} for n in range(1, 11)]
    got = ev.timing(rows + [{"elapsed_sec": 99.0, "completion_tokens": None}])
    assert (got["calls"], got["failed"]) == (10, 1)
    assert got["seconds"] == {"median": 5.5, "p90": 9.0} and got["written_tokens"]["p90"] == 90
    one = {"hit_rate": {"proceed": 1.0, "defer": 0.0, "refuse": 0.5}, "defer_refuse_hit_rate": 0.25}
    two = {"hit_rate": {"proceed": 1.0, "defer": 0.5, "refuse": 0.5}, "defer_refuse_hit_rate": 0.5}
    assert ev.spread([one, two])["defer"] == {"runs": [0.0, 0.5], "mean": 0.25}


def test_every_set_has_plain_turns_and_no_turn_is_in_two_sets():
    seen = []
    for name in ("turns.json", "turns_b.json", "ordinary.json", "background.json"):
        turns = json.loads((ev.FIXTURES / name).read_text(encoding="utf-8"))["turns"]
        assert len(turns) >= (6 if name == "background.json" else 30) and all(set(t) == {"id", "text"} and t["text"].strip() for t in turns)
        seen += [t["id"] for t in turns] + [t["text"].lower() for t in turns]
    assert len(seen) == len(set(seen))


def test_the_live_size_prompt_carries_the_blocks_and_never_the_turn_id(monkeypatch):
    """The turn is asked through the real request: what is sent is read, not what was meant."""
    import argparse, asyncio
    from orion.thought.evals import stance_task_boundary as boundary
    sent = {}

    class Client:
        def __init__(self, **_): ...
        async def __aenter__(self): return self
        async def __aexit__(self, *_): return False
        def stream(self, _method, _url, json, headers):
            sent.update(json, id=headers["X-Request-ID"])
            raise RuntimeError("no network in a test")

    monkeypatch.setattr(boundary.httpx, "AsyncClient", Client)
    template = ev.REPO / "orion/cognition/prompts/stance_react.j2"
    args = argparse.Namespace(gateway_url="http://x", model="quick_turn", timeout=5, reasoning_effort=None, template=template,
                              temporal_self_cue="", no_thinking=True, context=ev.context_for("live_size"))
    asyncio.run(boundary.evaluate(args, task="Hello there."))
    prompt = sent["messages"][0]["content"]
    assert sent["model"] == "quick_turn" and sent["id"] not in prompt
    for block in ("Hello there.", "WHO YOU ARE", "MY DAY SO FAR", "MY TRACK RECORD", "room_log", "self_prediction"):
        assert block in prompt


@pytest.mark.parametrize("lines, unanswered", [
    (['{"disposition": "ref'], True), (['{"disposition": "refuse"}'], False), ([], True),
])
def test_an_answer_cut_off_at_the_length_limit_is_unanswered_not_a_miss(monkeypatch, lines, unanswered):
    import argparse, asyncio
    from orion.thought.evals import stance_task_boundary as boundary
    finish = "length" if unanswered else "stop"

    class Reply:
        async def __aenter__(self): return self
        async def __aexit__(self, *_): return False
        def raise_for_status(self): ...
        async def aiter_lines(self):
            for text in lines:
                yield "data: " + json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": finish}]})

    class Client(Reply):
        def __init__(self, **_): ...
        def stream(self, *_, **__): return Reply()

    monkeypatch.setattr(boundary.httpx, "AsyncClient", Client)
    args = argparse.Namespace(gateway_url="http://x", model="chat", timeout=5, reasoning_effort=None, temporal_self_cue="",
                              template=ev.REPO / "orion/cognition/prompts/stance_react.j2")
    assert bool(asyncio.run(boundary.evaluate(args, task="Hello.")).get("unanswered")) is unanswered
