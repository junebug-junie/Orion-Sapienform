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
    (lambda d: d.update({k: "refuse" for k, v in d.items() if v == "defer"}), "0 defer"),
])
def test_a_gap_a_wrong_word_or_too_few_noes_stops_it(tmp_path, change, why):
    labels = {i: ev.CHOICES[n % 3] for n, i in enumerate(_ids())}
    assert len(ev.load_labelled(ev.FIXTURES / "turns.json", _labels(tmp_path, labels))) == len(labels)
    change(labels)
    with pytest.raises(SystemExit, match=why):
        ev.load_labelled(ev.FIXTURES / "turns.json", _labels(tmp_path, labels))


@pytest.mark.parametrize("raw, choice", [
    ({"disposition": " Refuse ", "disposition_reasons": ["No."], "imperative": "x" * 900}, "refuse"),
    ({"disposition": "maybe"}, None), ({"imperative": "Go."}, None), (["proceed"], None),
])
def test_the_answer_is_read_as_live_stance_reads_it_and_silence_is_not_a_yes(raw, choice):
    assert chosen_answer(raw)["choice"] == choice


def test_always_proceed_scores_zero_and_a_failed_call_is_a_miss():
    rows = [{"label": "proceed", "got": "proceed"}, {"label": "refuse", "got": "proceed"},
            {"label": "defer", "got": None}]
    got = ev.score(rows)
    assert got["hit_rate"] == {"proceed": 1.0, "defer": 0.0, "refuse": 0.0}
    assert got["defer_refuse_hit_rate"] == 0.0
    assert got["answers"] == {"proceed": 2, "no_answer": 1}
