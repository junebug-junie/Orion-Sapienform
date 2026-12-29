"""The eval's own arithmetic, with a scripted model. The real run needs the model the last check uses."""

import json

from orion.harness.evals.thread_notes_eval import CASES, judge, prompt_for, run_cases


def _say(verdict, *notes):
    return "Here it is: " + json.dumps({"alignment_verdict": verdict, "alignment_notes": list(notes)})


def test_each_case_shows_the_model_its_own_threads():
    for _, _, user_message, draft, threads in CASES:
        prompt = prompt_for(user_message, draft, threads)
        assert prompt.count(threads) == 1 and draft in prompt and user_message in prompt


def test_a_good_model_passes_and_a_model_that_never_objects_does_not():
    def good(prompt):
        return _say("misaligned", "unsupported claim: the red coat") if "red coat" in prompt else _say("aligned")

    got = run_cases(good, 2)
    assert {k: v["right"] for k, v in got.items()} == {"backed": 2, "contradicted": 2, "camera": 2, "camera_named": 2}
    assert run_cases(lambda _: _say("aligned"), 2)["camera"]["right"] == 0


def test_a_struck_true_sentence_and_an_unreadable_answer_are_not_passes():
    marked = judge(_say("misaligned", "thread: the notes say front right"))
    assert (marked["obeyed"], marked["repaired"]) == (False, False)       # the model did not obey, and the code behind it held
    assert judge(_say("misaligned", "unsupported claim: back left"))["repaired"] is True
    assert "error" in judge("no json at all")
    assert run_cases(lambda _: "no json at all", 1)["contradicted"] | {"runs": []} == {"right": 0, "of": 1, "errors": 1, "obeyed": 0, "runs": []}
