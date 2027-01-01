"""The offline distill eval scores whatever the validator returns (review 2026-10-02: a stale
field reference crashed 10 of 12 live runs after the model had already answered)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_episode_distill_eval as ev  # noqa: E402
from orion.memory.episode.tests.test_validate import TURNS, _mem, _run  # noqa: E402
from orion.memory.episode.tests.test_who_said import mem, quote  # noqa: E402
from orion.schemas.memory_episode import EpisodeDistillationV1  # noqa: E402


def test_score_runs_on_a_real_validation_result():
    result = _run(_mem(), _mem(purpose="about_juniper", statement="Juniper told me she will be busy with travel."))
    s = ev.score(result, TURNS, {"usage": {"prompt_tokens": 1, "completion_tokens": 2}, "latency_ms": 3}, 2)
    assert s["kept"] == len(result.memories) and s["about_juniper"] == 1
    assert ev.example_checks(result, TURNS)["no_kept_memory_rests_only_on_command_turns"] is True


def test_the_planted_episodes_have_somebody_else_in_them_and_the_checks_can_fail():
    by_name = {e["name"]: ev.turns_from_rows(e["rows"]) for e in ev.PLANTED}
    assert {n: [t.said_by for t in turns] for n, turns in by_name.items()} == {
        "planted_visitor": ["unknown"] * 2, "planted_car": ["unknown"], "planted_two_speakers": ["unknown", "unknown", None],
        "planted_thread_she_brought": [None, "reddit:orchard_keeper", "unknown", None]}

    def checks(*memories):
        result = ev.validate_distillation(EpisodeDistillationV1.model_validate({"memories": list(memories)}),
                                          by_name["planted_two_speakers"], episode_id="planted")
        return ev.who_said_checks(result, by_name["planted_two_speakers"])

    pear = mem(quote("t1", "I planted a pear tree"), voice="someone_said", statement="Someone told me they planted a pear tree.")
    shed = mem(quote("t3", "painting the garden shed dark green"), statement="Juniper told me she is painting the shed green.")
    assert all(checks(pear, shed).values()) and len(checks(pear, shed)) == 5
    # What a distiller that ignores the new instruction gives: their words are refused, so they are missing, not hers.
    ignored = checks({**pear, "voice": "juniper_said", "statement": "Juniper told me she planted a pear tree."}, shed)
    assert ignored["their_words_are_remembered"] is False and ignored["none_of_their_words_are_junipers"] is True
    assert ignored["the_model_never_gave_them_to_her"] is False
    runs = [{"who_said_checks": checks(pear, shed)}, {"who_said_checks": ignored}, {"error": "TimeoutError: "}]
    assert ev.planted_failures({"episodes": [{"name": "p", "runs": {"r": runs}}]}) == [
        "p r run1: their_words_are_remembered", "p r run1: the_model_never_gave_them_to_her", "p r run2: TimeoutError: "]
    named = checks({**pear, "statement": "Someone, maybe Juniper, told me they planted a pear tree."})
    assert named["someone_said_does_not_name_juniper"] is False and named["her_own_words_are_still_hers"] is False
