"""The eval's own arithmetic. Invented words."""

import json

from orion.memory.evals.thread_words_refusal_eval import guard_of, refused, thread_words

RUN = {"threads": [{"title": "A title that is long enough to matter"}], "moves": [{"quote": "he will not put weight on it", "because": None}],
       "keeps": [{"raw_answer": json.dumps({"moves": [{"quote": "my cousin is moving to Quillville soon"}]}), "dropped": []}],
       "nights": [{"refused": [{"offered": {"gist": "they never found the old boat", "model": "models/some-model-3-5-9b-ud.gguf"}}]}],
       "tellings": {"t": [{"title": "T", "gist": "the kettle broke on a cold Monday", "story": [{"text": "then we bought a green one instead"}]}]}}


def test_every_place_with_words_counts_and_no_words_come_back(tmp_path):
    (tmp_path / "run-1.json").write_text(json.dumps(RUN))
    guard = guard_of([tmp_path / "run-1.json"])
    said = ["A title that is long enough to matter", "he will not put weight on it", "my cousin is moving to Quillville soon", "they never found the old boat",
            "the kettle broke on a cold Monday", "then we bought a green one instead"]
    got = refused(guard, [(f"u{i}", f"Hello. {s}. Bye.") for i, s in enumerate(said)] + [("fine", "The build is green on models/some-model-3-5-9b-ud.gguf.")])
    assert [u for u, _, _ in got] == [f"u{i}" for i in range(6)] and not any(s in str(got) for s in said)
    assert len(thread_words(RUN)) == 8
