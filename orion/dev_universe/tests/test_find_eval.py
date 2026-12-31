"""The find eval's ground truth: which session committed."""

import json

from orion.dev_universe.evals.run_find_eval import committers, ts


def test_two_commits_with_the_same_first_words_both_keep_their_committer(tmp_path):
    headline = "docs(pr-report): link the pull request"
    times = {"a": "2026-12-24T01:00:00Z", "b": "2026-12-24T05:00:00Z"}
    paths = {}
    for sid, at in times.items():
        paths[sid] = str(tmp_path / f"{sid}.jsonl")
        row = {"type": "assistant", "timestamp": at, "message": {"content": [
            {"type": "tool_use", "input": {"command": f'git commit -m "{headline}"'}}]}}
        (tmp_path / f"{sid}.jsonl").write_text(json.dumps(row) + "\n")
    got = committers(paths, {1: [(ts(times["a"]) + 5, headline)], 2: [(ts(times["b"]) + 5, headline)]})
    assert {pr: [s for _, s in who] for pr, who in got.items()} == {1: ["a"], 2: ["b"]}
