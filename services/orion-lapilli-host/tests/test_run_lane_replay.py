"""The live replay marks an answer good only when its caller could use it. No model, no pool."""
from __future__ import annotations

import contextlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "evals/run_lane_replay.py"


@pytest.fixture(scope="module")
def replay():
    spec = importlib.util.spec_from_file_location("lapilli_run_lane_replay", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(replay, tmp_path, monkeypatch, answer):
    case = replay.lane_requests.LaneCase(
        name="one", route="agent", payload={"messages": [], "chat_template_kwargs": {"enable_thinking": False}}, good="{}",
        check=lambda text, raw=None: [] if text.startswith("{") else ["not JSON"])
    monkeypatch.setattr(replay.lane_requests, "build_cases", lambda skipped=None: [case])

    @contextlib.contextmanager
    def seat(lane, *, holder, http_transport):
        assert lane == "agent-deep"
        yield SimpleNamespace(post=lambda path, body: answer(), lease=SimpleNamespace(grant=SimpleNamespace(profile_name="m")))
    out = tmp_path / "rows.jsonl"
    code = replay.main(["--out", str(out), "--repeat", "2"], lane_factory=seat)
    return code, [json.loads(line) for line in out.read_text().splitlines()]


def reply(text, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": text}}], "usage": {"completion_tokens": 3}}


def test_usable_answers_pass(replay, tmp_path, monkeypatch):
    code, rows = run(replay, tmp_path, monkeypatch, lambda: reply("{}"))
    assert code == 0 and len(rows) == 2 and all(r["problems"] == [] and r["model"] == "m" for r in rows)


def test_unusable_cut_and_refused_answers_fail(replay, tmp_path, monkeypatch):
    def refused():
        raise replay.LaneCallError("http 400 no", 400)
    for answer, words in ((lambda: reply("hello"), "not JSON"), (lambda: reply("{}", "length"), "cut off"), (refused, "http 400")):
        code, rows = run(replay, tmp_path, monkeypatch, answer)
        assert code == 1 and all(words in " ".join(r["problems"]) for r in rows)


def test_a_thought_where_thinking_was_off_is_a_problem(replay, tmp_path, monkeypatch):
    thinking = reply("{}")
    thinking["choices"][0]["message"]["reasoning_content"] = "hmm"
    code, rows = run(replay, tmp_path, monkeypatch, lambda: thinking)
    assert code == 1 and "thinking was off" in rows[0]["problems"][0]
