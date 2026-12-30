"""Positions that are *mine* on the path of a unified chat turn: stance inputs, the capsule, WHO YOU ARE. Closed: nothing changes.
Same path as test_lived_answers_reach_motor_prompt.py. All words are invented."""
from __future__ import annotations

import copy

import pytest

from app.executor import ensure_chat_stance_pipeline_ctx
from app.grounding_capsule import build_grounding_capsule
from orion.curiosity import wonder_mine
from orion.curiosity.tests.test_wonder_mine import KEPT, LIVED, NOW
from orion.curiosity.wonder_mine import mine_from_rows
from orion.curiosity.wonder_shown import CHAT_HEADER, POSITIONS_CTX_KEY, READ_FAILED_LINE, chat_payload, read_failed_payload
from orion.harness.prefix import _format_grounding_self_block, compile_harness_prefix
from orion.harness.tests.fixtures import make_repair_overlay, make_thought
from orion.schemas.thought import GroundingCapsuleV1
from orion.substrate.relational.adapters.self_definition_ctx import LIVED_GISTS_HEADER, lived_block_report
from test_lived_answers_reach_motor_prompt import STANCE_NS, _PINNED_ORDER, _answers, _ctx, _gist, _identity_yaml_beliefs, _render_stance

KEPT_WORDS = "I keep a promise after it stops being easy."
STAY = [q for q in _PINNED_ORDER if q not in ("lived.alive", "lived.becoming")]


async def _turn(monkeypatch, payload=None, answers=None):
    """(ctx, capsule, the motor's self block). ``payload`` is what the reader puts in ctx when positions are asked for."""
    import app.substrate_felt_state_reader as reader

    asked = []

    def hydrate(ctx, lanes=None):
        asked.extend(lanes or ())
        if payload is not None and POSITIONS_CTX_KEY in (lanes or ()):
            ctx[POSITIONS_CTX_KEY] = copy.deepcopy(payload)

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", hydrate)
    monkeypatch.setitem(STANCE_NS, "_unified_beliefs_for_stance", lambda ctx: _identity_yaml_beliefs())
    ctx = _ctx(answers)
    ctx["asked_lanes"] = asked
    await ensure_chat_stance_pipeline_ctx(ctx)
    capsule = build_grounding_capsule(ctx, pcr_ran=False)
    # Over the bus and back, as orion-thought and the governor get it.
    capsule = GroundingCapsuleV1.model_validate_json(capsule.model_dump_json())
    return ctx, capsule, "\n".join(_format_grounding_self_block(capsule))


def _mine():
    return chat_payload(mine_from_rows(KEPT, LIVED, now=NOW))


@pytest.mark.asyncio
async def test_closed_nothing_is_read_and_nothing_changes(monkeypatch) -> None:
    ctx, capsule, block = await _turn(monkeypatch, _mine())
    assert POSITIONS_CTX_KEY not in ctx["asked_lanes"] and POSITIONS_CTX_KEY not in ctx
    assert "positions" not in capsule.model_dump() and "positions" not in capsule.model_dump(mode="json")
    assert "positions" not in capsule.provenance["lived"] and "positions_in_prompt" not in lived_block_report(capsule, block)
    assert [g.question_id for g in capsule.lived_gists] == _PINNED_ORDER
    assert ctx["chat_stance_inputs"]["lived_gists"] == [LIVED_GISTS_HEADER] + [
        f"- {q.split('.', 1)[1]} (2026-11-29): {_gist(q)}" for q in _PINNED_ORDER]


@pytest.mark.asyncio
async def test_open_a_position_takes_the_place_of_two_answers(monkeypatch) -> None:
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)
    stored = _answers()
    before = copy.deepcopy(stored)
    ctx, capsule, block = await _turn(monkeypatch, _mine(), stored)
    assert f'"{KEPT_WORDS}"' in block and block.index(LIVED_GISTS_HEADER) < block.index(CHAT_HEADER) < block.index("- authored line 0")
    assert [g.question_id for g in capsule.lived_gists] == STAY and "lived.sentience_track" in STAY
    assert {a["question_id"] for a in ctx["orion_lived_answers"]} == set(STAY), "the relevance pick can not bring one back"
    assert stored == before, "the reader's cached rows are not touched"
    prompt = _render_stance(ctx)
    assert f'"{KEPT_WORDS}"' in prompt and "My short version for alive" not in prompt and "My short version for becoming" not in prompt
    trace = capsule.provenance["lived"]["positions"]
    assert trace == {"status": "ok", "shown": ["s1:v3"], "left_out": 0, "stepped_back": ["lived.alive", "lived.becoming"]}
    assert KEPT_WORDS not in str(trace)
    report = lived_block_report(capsule, block)
    assert report["positions_in_prompt"] is True and report["skew"] is False
    assert report["rendered_gists"] == report["sent_gists"] == len(STAY)
    assert lived_block_report(capsule, block.replace(KEPT_WORDS, ""))["skew"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [read_failed_payload("ProgrammingError"), None], ids=["refused", "reader_off"])
async def test_open_a_failed_read_is_said_and_no_answer_is_lost(monkeypatch, payload) -> None:
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)
    ctx, capsule, block = await _turn(monkeypatch, payload)
    assert READ_FAILED_LINE in block and READ_FAILED_LINE in _render_stance(ctx)
    assert [g.question_id for g in capsule.lived_gists] == _PINNED_ORDER
    assert capsule.provenance["lived"]["positions"]["status"] == "read_failed"
    assert capsule.provenance["lived"]["positions"]["read_error"] in ("ProgrammingError", "not_read")


@pytest.mark.asyncio
async def test_open_with_nothing_lived_by_chat_is_what_it_was(monkeypatch) -> None:
    _, closed, before = await _turn(monkeypatch)
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)
    _, capsule, block = await _turn(monkeypatch, chat_payload([]))
    # The line that names what was read names the read. Nothing else moves.
    assert block.replace("orion_positions, ", "") == before and capsule.lived_gists == closed.lived_gists
    assert capsule.provenance["lived"]["positions"]["shown"] == []


@pytest.mark.asyncio
async def test_a_wonder_sitting_never_holds_them(monkeypatch) -> None:
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)
    _, capsule, _ = await _turn(monkeypatch, _mine())
    thought = make_thought(grounding_capsule=capsule)
    assert KEPT_WORDS in compile_harness_prefix(thought, repair_overlay=make_repair_overlay(), user_message="hello")
    sitting = compile_harness_prefix(thought, repair_overlay=make_repair_overlay(), user_message="hello", wonder_binding={"holding": "a quiet hour"})
    assert "a quiet hour" in sitting and KEPT_WORDS not in sitting and CHAT_HEADER not in sitting


def test_a_capsule_with_only_positions_still_reaches_the_prompt() -> None:
    thought = make_thought(grounding_capsule=GroundingCapsuleV1(positions=[READ_FAILED_LINE]))
    assert READ_FAILED_LINE in compile_harness_prefix(thought, repair_overlay=make_repair_overlay(), user_message="hello")
