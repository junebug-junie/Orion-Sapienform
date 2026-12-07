"""Issue #4152: every scheduled episode_memory writer records supersede or is exempt."""

from __future__ import annotations

from pathlib import Path

from orion.memory.episode import store

REPO = Path(__file__).resolve().parents[4]


def test_scheduled_writers_are_declared_without_exemptions():
    actors = {actor for actor, _ in store.EPISODE_MEMORY_SCHEDULED_WRITERS}
    assert actors == {"memory.episode_distill", "dream.day"}
    assert not store.WRITER_SUPERSEDE_EXEMPT


def test_dream_day_and_distill_wire_supersede_in_durable_runs():
    dream_graph = (REPO / "services/orion-durable-runs/app/dream_day_graph.py").read_text(encoding="utf-8")
    distill_graph = (REPO / "services/orion-durable-runs/app/episode_distill_graph.py").read_text(encoding="utf-8")
    admission = (REPO / "services/orion-durable-runs/app/admission_runtime.py").read_text(encoding="utf-8")
    assert "supersede_check" in dream_graph and "supersede_plan" in dream_graph
    assert "supersede_check" in distill_graph
    assert admission.count("_plan_supersede") >= 2