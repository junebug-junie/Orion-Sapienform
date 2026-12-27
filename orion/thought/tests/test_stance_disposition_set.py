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
    with pytest.raises(SystemExit, match="public repo"):
        ev.outside_repo(ev.FIXTURES / "labels.json")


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
