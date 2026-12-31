"""Swing B gate eval (PR #4603): the prompt-logprob probe is honest, and the report math is right."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "page_help_gate", Path(__file__).resolve().parents[1] / "evals" / "run_page_help_gate_eval.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def test_probe_finds_a_prompt_side_parameter_only_where_one_is_set(tmp_path):
    for rel in gate.ROUTE_FILES.values():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text('payload["logprobs"] = True\n')
    ok, ev = gate.probe(tmp_path)
    assert not ok and any("completion-side logprobs only" in e for e in ev)
    (tmp_path / gate.ROUTE_FILES["gateway backend payload"]).write_text('payload["prompt_logprobs"] = 1\n')
    ok, ev = gate.probe(tmp_path)
    assert ok and any("prompt-side parameter" in e for e in ev)


def test_the_repo_today_is_blocked_and_says_so(capsys):
    assert gate.main([]) == 2
    assert capsys.readouterr().out.startswith("BLOCKED: no prompt logprobs")


def test_summarize_reports_the_gate_numbers():
    s = gate.summarize([0.2, -0.1, 0.4, 0.3], [10, 40, 20, 30], weekly_news=[0, 2])
    assert s["median_gain"] == pytest.approx(0.25) and s["share_gain_le_0"] == 0.25
    assert s["passes"] and s["quiet_week_reads_calm"] and -1 <= s["corr_gain_length"] <= 1
    assert gate.summarize([], []) == {"n": 0}
