"""The arithmetic of measure_full_turn_latency: overlap counts once, stages add up, a re-read is counted right."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure_full_turn_latency as m  # noqa: E402

T0 = m.epoch("2026-12-28T12:00:00+00:00")


def at(sec: float) -> str:
    return m.dt.datetime.fromtimestamp(T0 + sec, m.dt.timezone.utc).isoformat()


def call(end: float, dur: float, prompt: int = 0, cached: int = 0, wait: float = 0, holder: str = "http:anthropic",
         verb: str | None = None) -> dict:
    return {"at": at(end), "duration_ms": dur * 1000, "wait_ms": wait * 1000, "prompt_tokens": prompt,
            "cached_prompt_tokens": cached, "completion_tokens": 10, "holder": holder, "verb": verb,
            "outcome": "served"}


def step(sec: float, kind: str, *content: dict) -> dict:
    return {"at": at(sec), "raw": {"type": kind, "message": {"content": list(content)}}}


def test_a_stored_time_without_a_zone_is_utc():
    assert m.epoch("2026-12-28 12:00:00") == T0


def test_overlap_counts_once():
    assert m.union([(0, 10), (5, 12), (6, 7), (20, 21), (30, 30)]) == 13


def test_quantile_interpolates_like_postgres():
    assert m.quantile([1, 2, 3, 4], 0.5) == 2.5
    assert m.quantile([], 0.5) is None


def test_stages_add_up_to_the_wall_time_even_when_two_clocks_disagree():
    marks = {"ingress": 10, "appraisal_done": 13, "thought_done": 60, "motor_start": 59.9, "final": 300}
    got = m.stage_bounds(5, marks, 301, 280)
    assert sum(got.values()) == pytest.approx(296)
    assert got["prepare"] == 0 and got["queue"] == 5


def test_a_missing_mark_leaves_the_turn_out():
    marks = {"ingress": 10, "appraisal_done": 13, "thought_done": 60, "motor_start": 61}
    assert m.stage_bounds(5, marks, 301, 280) is None


def test_reread_counts_a_miss_and_not_a_hit_or_a_sub_agent():
    calls = [call(10, 5, prompt=60_000, cached=0),
             call(40, 25, prompt=61_000, cached=16_384),   # miss: 60,000 were read before, 16,384 reused
             call(50, 5, prompt=62_000, cached=61_000),    # full reuse
             call(52, 6, prompt=63_000, cached=0)]         # started before the last one ended: a sub-agent
    assert m.reread_tokens(calls) == 60_000 - 16_384


def test_one_turn_row():
    marks = {"ingress": T0, "appraisal_done": T0 + 2, "thought_done": T0 + 50, "motor_start": T0 + 51,
             "final": T0 + 230}
    steps = [step(60, "assistant", {"type": "tool_use", "id": "a", "name": "Read"},
                  {"type": "tool_use", "id": "b", "name": "Bash"}),
             step(64, "user", {"type": "tool_result", "tool_use_id": "a"}),
             step(70, "user", {"type": "tool_result", "tool_use_id": "b"}),
             step(120, "user", {"type": "text", "text": "Stop hook feedback: Turn-end review: check it"}),
             step(200, "assistant", {"type": "text", "text": "done"})]
    calls = [call(30, 20, holder="orion-mind"), call(48, 10, wait=5, holder="cortex-exec", verb="stance_react"),
             call(60, 9), call(118, 40), call(228, 20, holder="cortex-exec", verb="harness_finalize_reflect")]
    row = m.turn_row({"turn_id": "t", "claimed_at": None, "shown_at": None, "stored_at": at(231)}, marks, steps, calls)
    assert row["wall"] == 231 and sum(row[s] for s in m.STAGES) == pytest.approx(231)
    assert row["mind"] == 20 and row["stance"] == 10 and row["judge"] == 20 and row["gpu_wait"] == 5
    assert row["motor_tools"] == 10 and row["tool_calls"] == 2  # two tools at once: 10 s, not 14
    assert row["review"] == 80 and row["tools_before_review"] == 2
    assert row["accounted"] == pytest.approx(20 + 10 + 5 + 9 + 40 + 10 + 20)


def test_a_push_text_quoted_later_by_orion_is_not_the_review():
    assert m.review_start([step(1, "assistant", {"type": "text", "text": "Turn-end review: x"})]) is None
