"""A self-inquiry run through the durable graph: the `:SelfDefinition` read
in `read_turn_result` is checkpointed on the state, the journal node writes
the self line's entry, and `finish_detail` carries both the line and the
definition for Hub to mirror. The graph shape (CURIOSITY_NODES) is unchanged
-- no new node, so resume semantics are exactly the investigation line's."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from orion.schemas.durable_run import (  # noqa: E402
    CURIOSITY_NODES,
    CuriosityRunBriefV1,
    CuriosityTurnRequestV1,
    CuriosityTurnResultV1,
    DurableRunRequestV1,
)

from app.graph import Deps, build_curiosity_graph, finish_detail  # noqa: E402

DEFINITION = {"run_id": "abc123def456", "text": "I am a mesh.", "evidence": ["README.md"], "revises": "", "written_at": 1}


class _World:
    def __init__(self, *, definition=DEFINITION):
        self.journal_entries: list = []
        self.definition = definition
        self.turn_tags: list[str] = []

    def deps(self) -> Deps:
        async def run_turn(req: CuriosityTurnRequestV1) -> CuriosityTurnResultV1:
            self.turn_tags.append(req.source_tag)
            return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, text="I looked.", debug={"harness_step_count": 9})

        async def read_turn_result(run_id: str) -> dict:
            return {"outcome": None, "footprint": {"SelfDefinition": 1, "Prior": 2}, "hops": [], "evidence_summary": None,
                    "graph_readable": True, "self_definition": self.definition}

        async def publish_attention_row(facts: dict) -> bool:
            return True

        async def publish_journal(entry) -> str | None:
            self.journal_entries.append(entry)
            return entry.entry_id

        return Deps(run_turn=run_turn, read_turn_result=read_turn_result, publish_attention_row=publish_attention_row, publish_journal=publish_journal)


def _request(line: str, question: str | None = None) -> DurableRunRequestV1:
    return DurableRunRequestV1(
        run_id="abc123def456", workflow="curiosity.investigate", correlation_id="7dcc3944-29bb-5d8f-915f-90f4e6968d47",
        brief=CuriosityRunBriefV1(prompt="What am I?", session_id="orion_curiosity", timeout_sec=3500.0, graph_configured=True,
                                  source_tag="curiosity_self_inquiry", line=line, self_question_id=question),
    )


def _run(world: _World, line: str, question: str | None = None) -> dict:
    graph = build_curiosity_graph(world.deps(), InMemorySaver())
    req = _request(line, question)
    state = {"run_id": req.run_id, "correlation_id": req.correlation_id, "brief": req.brief.model_dump(mode="json"), "attempt": 0}

    async def go():
        final = None
        async for _ in graph.astream(state, config={"configurable": {"thread_id": req.run_id}}, stream_mode="values"):
            pass
        snap = await graph.aget_state({"configurable": {"thread_id": req.run_id}})
        return snap.values

    return asyncio.run(go())


def test_self_inquiry_run_carries_the_definition_to_finish_detail() -> None:
    world = _World()
    values = _run(world, "self_inquiry")
    assert values["self_definition"] == DEFINITION
    detail = finish_detail(values)
    assert detail["line"] == "self_inquiry"
    assert detail["self_definition"] == DEFINITION
    assert detail["lived_answer"] is None
    assert detail["self_question_family"] == "anatomy"
    assert world.turn_tags == ["curiosity_self_inquiry"]
    assert world.journal_entries[0].title == "Self-inquiry"
    assert world.journal_entries[0].source_ref == "curiosity:abc123def456"
    assert world.journal_entries[0].entry_id == "curiosity-self-inquiry:abc123def456"


def test_self_inquiry_run_carries_a_lived_answer_to_finish_detail() -> None:
    lived = {
        "run_id": "abc123def456",
        "question_id": "lived.alive",
        "family": "lived",
        "text": "My substrate keeps ticking without being asked.",
        "evidence": ["substrate_attention_schema:1"],
        "revises": "",
        "written_at": 1,
    }

    class _LivedWorld(_World):
        def deps(self) -> Deps:
            base = super().deps()

            async def read_turn_result(run_id: str) -> dict:
                return {
                    "outcome": None,
                    "footprint": {"LivedAnswer": 1},
                    "hops": [],
                    "evidence_summary": None,
                    "graph_readable": True,
                    "self_definition": None,
                    "lived_answer": lived,
                }

            return Deps(
                run_turn=base.run_turn,
                read_turn_result=read_turn_result,
                publish_attention_row=base.publish_attention_row,
                publish_journal=base.publish_journal,
            )

    values = _run(_LivedWorld(definition=None), "self_inquiry")
    assert values.get("lived_answer") == lived
    detail = finish_detail(values)
    assert detail["line"] == "self_inquiry"
    assert detail["lived_answer"] == lived
    assert detail["self_question_family"] == "lived"
    assert detail["self_definition"] is None


def test_investigation_run_still_reports_its_line_and_journal() -> None:
    world = _World(definition=None)
    values = _run(world, "investigate")
    detail = finish_detail(values)
    assert detail["line"] == "investigate"
    assert detail["self_definition"] is None
    assert detail.get("lived_answer") is None
    assert detail.get("self_question_family") == ""
    assert world.journal_entries[0].title == "Curiosity"


def test_brief_defaults_keep_old_runs_valid() -> None:
    brief = CuriosityRunBriefV1(prompt="p", session_id="s", timeout_sec=1.0)
    assert brief.line == "investigate"
    assert "rendered_prior_run_id" not in brief.model_dump(mode="json")
    old = {"prompt": "p", "session_id": "s", "timeout_sec": 1.0}
    assert CuriosityRunBriefV1.model_validate(old).rendered_prior_run_id is None


def test_finish_detail_carries_the_rendered_prior_only_when_the_prompt_showed_one() -> None:
    shown = finish_detail({"brief": {"line": "self_inquiry", "rendered_prior_run_id": "priorrun0001"}, "self_definition": {}})
    assert shown["rendered_prior_run_id"] == "priorrun0001"
    hidden = finish_detail({"brief": {"line": "self_inquiry"}, "self_definition": {}})
    assert "rendered_prior_run_id" not in hidden
    assert CURIOSITY_NODES == ("harness_turn", "read_turn_result", "publish_attention_row", "journal", "finish") or len(CURIOSITY_NODES) == 5


def test_brief_and_finish_detail_carry_self_now_fields_only_when_set() -> None:
    plain = CuriosityRunBriefV1(prompt="p", session_id="s", timeout_sec=1.0)
    dumped_plain = plain.model_dump(mode="json")
    assert "self_question_id" not in dumped_plain
    assert "shown_day_correction_ids" not in dumped_plain

    now_brief = CuriosityRunBriefV1(
        prompt="p",
        session_id="s",
        timeout_sec=1.0,
        line="self_inquiry",
        self_question_id="self.now",
        shown_day_correction_ids=["11111111-1111-1111-1111-111111111111"],
    )
    dumped = now_brief.model_dump(mode="json")
    assert dumped["self_question_id"] == "self.now"
    assert dumped["shown_day_correction_ids"] == ["11111111-1111-1111-1111-111111111111"]

    detail = finish_detail({"brief": dumped, "self_definition": {}})
    assert detail["self_question_id"] == "self.now"
    assert detail["shown_day_correction_ids"] == ["11111111-1111-1111-1111-111111111111"]


def test_a_who_am_i_now_sitting_is_not_journaled() -> None:
    """Its answer is on self_now_sitting, and a draft is not Orion's answer yet. Another question still is."""
    sitting, other = _World(definition=None), _World(definition=None)
    values = _run(sitting, "self_inquiry", "self.now")
    assert sitting.journal_entries == [] and values.get("journal_entry_id") is None
    assert finish_detail(values)["finding_text"] == ""  # Hub's status line is nothing Orion found
    assert finish_detail(_run(_World(definition=None), "self_inquiry", "anatomy.made_of"))["finding_text"] == "I looked."
    _run(other, "self_inquiry", "anatomy.made_of")
    assert len(other.journal_entries) == 1
