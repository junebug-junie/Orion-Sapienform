"""The eval's own arithmetic. Invented words."""

import json
from datetime import datetime, timedelta, timezone

from orion.memory.evals.thread_words_refusal_eval import guard_of, refused, run_live, thread_words
from orion.memory.mesh_edge import THREAD_WORDS_SQL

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


def test_it_measures_again_when_the_words_doubled_and_says_so_once(tmp_path, capsys):
    kept, cards, asked, taken = [], [], [], [True]
    state = tmp_path / "refusal-rate.json"
    day = [datetime(2027, 1, 1, tzinfo=timezone.utc)]
    comments = [(f"u{i}", f"Comment {i} says that the kettle number 3 is green") for i in range(100)]

    def go():
        day[0] += timedelta(days=1)
        return run_live(if_grown=True, state_file=state, now=day[0], comments=lambda: asked.append(1) or comments, card=lambda m: cards.append(m) or taken[0],
                        fetch=lambda sql: [{"text": k} for k in kept] if sql == THREAD_WORDS_SQL else [])

    assert go() == 0 and not asked      # nothing is guarded yet
    kept.append("somebody left the garden door wide open")
    assert go() == 0 and len(asked) == 1
    assert go() == 0 and len(asked) == 1      # measured, and nothing grew
    kept.append("the kettle number 3 is green")
    taken[0] = False
    assert go() == 1 and len(cards) == 1 and "100 of 100" in cards[0] and "kettle" not in cards[0]
    taken[0] = True
    assert go() == 1 and len(cards) == 2      # the card was not taken, so it is measured and sent again
    assert go() == 0 and len(cards) == 2 and len(asked) == 3
    day[0] += timedelta(days=30)
    assert go() == 1 and len(cards) == 3

    day[0] += timedelta(days=30)
    assert run_live(if_grown=False, state_file=state, now=day[0], comments=lambda: comments, fetch=lambda sql: [{"text": k} for k in kept]) == 1      # by hand, no card
    assert go() == 1 and len(cards) == 4      # so the daily run still tells her
    good, comments[:] = list(comments), []      # GitHub gave nothing
    day[0] += timedelta(days=30)
    assert [go(), go()] == [2, 2] and len(cards) == 5 and "could not be measured" in cards[4]
    day[0] += timedelta(days=30)
    assert go() == 2 and len(cards) == 6      # still broken a month later, and she hears it again
    comments[:] = good[:1] + [("fine", "All is well")] * 400
    assert go() == 0 and "failure_told_at" not in json.loads(state.read_text()) and "kettle" not in capsys.readouterr().out + state.read_text()
