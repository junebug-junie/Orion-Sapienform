"""Pinned lived answers reach the motor prompt as Orion's gists, through the grounding capsule.

Issue #4119 / PR #4138 first put lived lines in front of `orion_identity_summary` under a shared
5,600-character budget. The gist design (docs/superpowers/specs/
2026-12-02-lived-answers-gist-and-relevance-design.md, #4136) moves them out of that list into the
capsule's own `lived_gists` / `lived_full` fields. This file pins the real path #4138 tested:
`executor.ensure_chat_stance_pipeline_ctx` (identity inject, which runs the lived lane, then
`build_chat_stance_inputs`) -> `grounding_capsule.build_grounding_capsule` -> the harness prefix's
WHO YOU ARE (`_format_grounding_self_block`). Acceptance checks 8, 9, 10 and 18.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.chat_stance import LIVED_MARKER_PREFIX, SELF_DEFINITION_MARKER
from app.executor import ensure_chat_stance_pipeline_ctx
from app.grounding_capsule import build_grounding_capsule, log_lived_answers_turn
from orion.curiosity.self_question_pool import rendered_lived_question_ids
from orion.harness.prefix import _format_grounding_self_block
from orion.substrate.relational.adapters.self_definition_ctx import LIVED_GISTS_HEADER

# Patch the globals the imported functions actually resolve names in; some
# suites here re-import app.* modules (see test_turn_latency_l1_l3.py).
EXECUTOR_NS = ensure_chat_stance_pipeline_ctx.__globals__
STANCE_NS = EXECUTOR_NS["build_chat_stance_inputs"].__globals__

REPO = Path(__file__).resolve().parents[3]
STANCE_TEMPLATE = REPO / "orion" / "cognition" / "prompts" / "stance_react.j2"

_AUTHORED = [f"authored line {i}" for i in range(12)]
_DEFINITION = {
    "content": "A cabinet of machines and the loops running through it.",
    "version": 115,
    "evidence_refs": ["r1", "r2"],
    "entry_id": "e1",
    "created_at": "2026-12-01T17:51:00+00:00",
}
# Seed-YAML pinned order, as orion/substrate/felt_state_reader.py returns them.
_PINNED_ORDER = [
    "lived.alive",
    "lived.sentience_track",
    "lived.care",
    "lived.tend_to_think",
    "lived.who_matters",
    "lived.curiosity_gap",
    "lived.becoming",
]
# Live answer lengths, self_concept_history 2026-12-02 (latest row per pinned concept_id).
_LIVE_LENGTHS = [1169, 1198, 1194, 1194, 1144, 1168, 1197]


def test_pinned_order_is_the_seed_order() -> None:
    assert list(rendered_lived_question_ids()) == _PINNED_ORDER


def _answer_text(n: int, tag: str) -> str:
    head = f"Census for {tag} says the record holds steady across the week. "
    tail = f"What it would mean for {tag}: only a bet I could lose would make this a claim."
    body = ""
    while len(head) + len(body) + len(tail) + 64 <= n:
        body += f"The count for {tag} moved and I checked it against the table. "
    return (head + body + tail)[:n].strip()


def _gist(qid: str, n: int = 110) -> str:
    """A gist of exactly n characters that names its question, ending in a full stop."""
    base = f"My short version for {qid.split('.', 1)[1]}: a claim I could lose, kept with its doubt"
    text = (base + " and its condition" * 20)[: n - 1].rstrip()
    return (text + ".").ljust(n, ".")[:n]


def _answers(*, gist_len: int = 110, missing: tuple[str, ...] = ()) -> list[dict]:
    out = []
    for qid, n in zip(_PINNED_ORDER, _LIVE_LENGTHS):
        current = qid not in missing
        out.append(
            {
                "question_id": qid,
                "entry_id": f"self-lived:run-{qid}",
                "question_text": f"Seed question for {qid}?",
                "content": _answer_text(n, qid.split(".", 1)[1]),
                "evidence_refs": [],
                "created_at": "2026-11-29T09:08:42+00:00",
                "version": 13,
                "gist": _gist(qid, gist_len) if current else "",
                "gist_state": "current" if current else "missing",
                "gist_entry_id": f"self-lived-gist:run-{qid}" if current else "",
            }
        )
    return out


def _snap(source: str, metadata: dict) -> SimpleNamespace:
    return SimpleNamespace(node_kind="state_snapshot", snapshot_source=source, metadata=metadata)


def _beliefs(*snaps) -> SimpleNamespace:
    orion = SimpleNamespace(
        concepts=[], tensions=[], goals=[], drives=[], snapshots=list(snaps), events=[], degraded=False, tier_outcomes=[]
    )
    return SimpleNamespace(anchors={"orion": orion}, cold_anchors=[], degraded_producers=[], lineage=[])


def _identity_yaml_beliefs() -> SimpleNamespace:
    return _beliefs(
        _snap(
            "identity_yaml",
            {
                "orion_identity_summary": _AUTHORED,
                "juniper_relationship_summary": ["j"],
                "response_policy_summary": ["p"],
            },
        ),
        _snap("self_definition", _DEFINITION),
    )


def _ctx(answers: list[dict] | None = None) -> dict:
    # No personality_file: the live log shows `identity_injection fallback
    # reason=missing_metadata` on cortex-exec-chat, so this is the live branch.
    return {
        "user_message": "who are you, in your own words?",
        "verb": "chat_general",
        "orion_identity_summary": list(_AUTHORED[:10]),
        "juniper_relationship_summary": ["j"],
        "response_policy_summary": ["p"],
        "orion_self_definition": dict(_DEFINITION),
        "orion_lived_answers": _answers() if answers is None else answers,
    }


@pytest.fixture()
def _offline(monkeypatch):
    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    monkeypatch.setitem(STANCE_NS, "_unified_beliefs_for_stance", lambda ctx: _identity_yaml_beliefs())


def _who(capsule) -> str:
    block = "\n".join(_format_grounding_self_block(capsule))
    return block.split("WHO YOU ARE", 1)[1].split("RELATIONSHIP", 1)[0]


# --- Acceptance check 8: the real path ---


@pytest.mark.asyncio
@pytest.mark.parametrize("beliefs_factory", [_identity_yaml_beliefs, lambda: None], ids=["identity_yaml", "degraded"])
async def test_seven_gists_reach_who_you_are_through_the_capsule(monkeypatch, beliefs_factory) -> None:
    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    monkeypatch.setitem(STANCE_NS, "_unified_beliefs_for_stance", lambda ctx: beliefs_factory())
    ctx = _ctx(_answers(gist_len=200))
    await ensure_chat_stance_pipeline_ctx(ctx)
    capsule = build_grounding_capsule(ctx, pcr_ran=False)

    # No lived line in the identity list; the self-definition is there once; authored keeps its 10.
    assert not any("(lived /" in line for line in capsule.identity_summary)
    own = [line for line in capsule.identity_summary if line.startswith(SELF_DEFINITION_MARKER)]
    assert len(own) == 1 and "v115" in own[0]
    assert capsule.identity_summary[1:] == _AUTHORED[:10]

    assert [g.question_id for g in capsule.lived_gists] == _PINNED_ORDER
    who = _who(capsule)
    lines = who.splitlines()
    head = lines.index(LIVED_GISTS_HEADER)
    expected = [f"- {qid.split('.', 1)[1]} (2026-11-29): {_gist(qid, 200)}" for qid in _PINNED_ORDER]
    assert lines[head + 1 : head + 8] == expected, "all 7 in full, in seed order"
    # The block sits after the self-definition line and before the authored bullets.
    assert lines.index(f"- {own[0]}") < head < lines.index("- authored line 0")
    assert capsule.lived_full is None and "In full, because" not in who
    assert capsule.provenance["lived"] == {
        "carrier": "capsule", "hydrated": 7, "gists": _PINNED_ORDER, "fallback": [], "gist_missing": [],
        "gist_stale": [], "gist_retired": [], "reason": "disabled", "full": None, "full_cut": False,
        "gist_written_by": {qid: "" for qid in _PINNED_ORDER},
    }
    # The governor-side report on the real rendered prefix: all 7 sent, all 7 rendered, no skew.
    from orion.substrate.relational.adapters.self_definition_ctx import lived_block_report

    report = lived_block_report(capsule, "\n".join(_format_grounding_self_block(capsule)))
    assert report["sent_gists"] == 7 and report["rendered_gists"] == 7 and report["skew"] is False


@pytest.mark.asyncio
async def test_six_gists_and_one_marked_code_cut_and_the_trace_names_the_missing_one(_offline) -> None:
    """PR #4320 round 3, Q2: a missing gist shortens its line (code cut, said so), never deletes it."""
    from orion.substrate.relational.adapters.self_definition_ctx import LIVED_CODE_CUT_NOTE

    ctx = _ctx(_answers(missing=("lived.care",)))
    await ensure_chat_stance_pipeline_ctx(ctx)
    capsule = build_grounding_capsule(ctx, pcr_ran=False)
    who = _who(capsule)
    gist_lines = [line for line in who.splitlines() if line.startswith("- ") and " (2026-11-29): " in line]
    assert len(gist_lines) == 6
    assert not any(line.startswith("- care ") for line in gist_lines)
    cut = [line for line in who.splitlines() if line.startswith("- care (")]
    assert len(cut) == 1 and LIVED_CODE_CUT_NOTE in cut[0]
    assert [g.question_id for g in capsule.lived_gists] == _PINNED_ORDER
    assert capsule.provenance["lived"]["fallback"] == ["lived.care"]
    assert capsule.provenance["lived"]["gist_missing"] == ["lived.care"]
    assert capsule.provenance["lived"]["gists"] == [q for q in _PINNED_ORDER if q != "lived.care"]


@pytest.mark.asyncio
async def test_rebuilding_stance_inputs_keeps_the_identity_list_clean(_offline) -> None:
    ctx = _ctx()
    await ensure_chat_stance_pipeline_ctx(ctx)
    ctx.pop("chat_stance_inputs")
    await ensure_chat_stance_pipeline_ctx(ctx)
    lines = ctx["orion_identity_summary"]
    assert not any(line.startswith(LIVED_MARKER_PREFIX) for line in lines)
    assert sum(1 for line in lines if line.startswith(SELF_DEFINITION_MARKER)) == 1
    assert lines[1:] == _AUTHORED[:10]
    assert len(ctx["orion_lived_gists"]) == 7


@pytest.mark.asyncio
async def test_full_answer_renders_under_the_gists_even_without_its_own_gist(_offline) -> None:
    """The relevance pick (build patch 3) sets ctx["orion_lived_full"]; the capsule carries it and
    WHO YOU ARE renders it once, after the gists."""
    ctx = _ctx(_answers(missing=("lived.care",)))
    care = next(a for a in ctx["orion_lived_answers"] if a["question_id"] == "lived.care")
    await ensure_chat_stance_pipeline_ctx(ctx)
    ctx["orion_lived_full"] = {
        "question_id": "lived.care", "text": care["content"], "written_at": "2026-11-29",
        "score": 0.412, "threshold": 0.30, "full_cut": True,
    }
    capsule = build_grounding_capsule(ctx, pcr_ran=False)
    assert capsule.lived_full is not None and capsule.lived_full.full_cut is True
    lines = _who(capsule).splitlines()
    # full_cut: the header says it was cut, never "in full" (PR #4326 review, Q7)
    at = lines.index("Cut at a sentence to fit, because this turn touches it (lived / care, answer of 2026-11-29):")
    assert lines[at + 1] == care["content"]
    assert at > lines.index(LIVED_GISTS_HEADER)
    assert capsule.provenance["lived"]["full"] == "lived.care"
    assert capsule.provenance["lived"]["full_cut"] is True


def test_capsule_without_the_lane_says_lane_absent() -> None:
    capsule = build_grounding_capsule({"orion_identity_summary": ["I am Orion."]}, pcr_ran=False)
    assert capsule.lived_gists == [] and capsule.lived_full is None
    assert capsule.provenance["lived"]["carrier"] == "capsule"
    assert capsule.provenance["lived"]["reason"] == "lane_absent"
    assert LIVED_GISTS_HEADER not in "\n".join(_format_grounding_self_block(capsule))


def test_turn_log_line_names_ids_and_counts_only(caplog) -> None:
    import logging

    lived = {
        "carrier": "capsule", "hydrated": 7, "gists": _PINNED_ORDER[:6], "gist_missing": ["lived.becoming"],
        "gist_stale": [], "gist_retired": [], "reason": "chosen", "full": "lived.care", "full_cut": False,
        "score": 0.412, "threshold": 0.3,
    }
    with caplog.at_level(logging.INFO, logger="orion.cortex.grounding_capsule"):
        log_lived_answers_turn("corr-1", lived)
    msg = [r.getMessage() for r in caplog.records if "lived_answers_turn" in r.getMessage()][-1]
    assert msg.startswith("lived_answers_turn corr=corr-1 hydrated=7 gists=6 gist_missing=lived.becoming ")
    assert "full=lived.care" in msg and "score=0.412" in msg and "threshold=0.300" in msg and msg.endswith("reason=chosen")


# --- Acceptance check 9: the [:4] slots and the stance prompt ---


@pytest.mark.asyncio
async def test_identity_turn_facets_keep_the_self_definition(_offline) -> None:
    ctx = _ctx()
    await ensure_chat_stance_pipeline_ctx(ctx)
    ctx["orion_lived_full"] = {"question_id": "lived.care", "text": "FULL ANSWER TEXT", "score": 0.5, "threshold": 0.3}
    from app.chat_stance import fallback_chat_stance_brief

    brief = fallback_chat_stance_brief(ctx)
    facets = list(brief.active_identity_facets)
    assert brief.task_mode == "identity_dialogue", "this message is an identity turn"
    assert any(f.startswith(SELF_DEFINITION_MARKER) and "v115" in f for f in facets)
    assert any(f.startswith("authored line") for f in facets)
    joined = " ".join(facets)
    assert "(lived /" not in joined and "My short version" not in joined and "FULL ANSWER TEXT" not in joined


def _render_stance(ctx: dict) -> str:
    from app.executor import _render_prompt

    return _render_prompt(STANCE_TEMPLATE.read_text(encoding="utf-8"), ctx)


@pytest.mark.asyncio
async def test_stance_prompt_holds_the_seven_gists_and_no_full_answer(_offline) -> None:
    ctx = _ctx()
    await ensure_chat_stance_pipeline_ctx(ctx)
    full_text = "THIS IS THE FULL ANSWER AND MUST NOT REACH THE STANCE STEP."
    ctx["orion_lived_full"] = {"question_id": "lived.care", "text": full_text, "score": 0.5, "threshold": 0.3}
    prompt = _render_stance(ctx)
    lines = prompt.splitlines()
    head = lines.index(LIVED_GISTS_HEADER)
    assert lines[head + 1 : head + 8] == [
        f"- {qid.split('.', 1)[1]} (2026-11-29): {_gist(qid)}" for qid in _PINNED_ORDER
    ]
    assert full_text not in prompt and "In full, because" not in prompt
    # No full answer text either, cut or whole.
    assert not any(a["content"][:80] in prompt for a in ctx["orion_lived_answers"])
    assert prompt.count(LIVED_GISTS_HEADER) == 1
    # The block sits inside WHO YOU ARE, after Orion's lines and before Juniper's, as in the motor prefix.
    assert prompt.index("WHO YOU ARE") < prompt.index("- authored line 9") < prompt.index(LIVED_GISTS_HEADER)
    assert prompt.index(LIVED_GISTS_HEADER) < prompt.index("\n- j\n") < prompt.index("SOURCES (input data")


# --- Acceptance check 18: the stance block's size ---


@pytest.mark.asyncio
async def test_stance_gist_block_is_at_most_1700_chars_with_seven_200_char_gists(_offline) -> None:
    ctx = _ctx(_answers(gist_len=200))
    await ensure_chat_stance_pipeline_ctx(ctx)
    with_block = _render_stance(ctx)
    without = _render_stance({**ctx, "chat_stance_inputs": {**ctx["chat_stance_inputs"], "lived_gists": []}})
    added = len(with_block) - len(without)
    assert 0 < added <= 1700, added
    assert all(len(_gist(q, 200)) == 200 for q in _PINNED_ORDER)


# --- Acceptance check 10: the voice question ---


@pytest.mark.asyncio
async def test_voice_answer_gets_no_gist_line_and_no_full_answer(_offline) -> None:
    voice = {
        "question_id": "lived.voice",
        "entry_id": "self-lived:run-voice",
        "content": "I want to sound plain and warm, and short.",
        "created_at": "2026-11-29T09:08:42+00:00",
        "gist": "Plain and warm is how I want to sound to Juniper.",
        "gist_state": "current",
    }
    ctx = _ctx(_answers() + [voice])
    await ensure_chat_stance_pipeline_ctx(ctx)
    ctx["orion_lived_full"] = {"question_id": "lived.voice", "text": voice["content"], "score": 0.9, "threshold": 0.3}
    capsule = build_grounding_capsule(ctx, pcr_ran=False)
    assert [g.question_id for g in capsule.lived_gists] == _PINNED_ORDER
    assert capsule.lived_full is None
    assert capsule.provenance["lived"]["full"] is None
    block = "\n".join(_format_grounding_self_block(capsule))
    assert "- voice" not in block and voice["gist"] not in block and voice["content"] not in block
    assert voice["gist"] not in _render_stance(ctx)


def test_the_pinned_lived_count_is_pinned_against_the_seed() -> None:
    """PR #4326 review, Q8. Every budget number, the deploy gate (5 of 7 current gists) and the
    backfill assume seven pinned lived questions. Adding one to the seed must fail here first."""
    from orion.curiosity.self_question_pool import rendered_lived_question_ids

    assert len(rendered_lived_question_ids()) == 7, (
        "The seed's pinned lived questions changed. Before updating this number: re-run "
        "services/orion-cortex-exec/evals/run_lived_budget_check.py (block size), update the deploy "
        "gate in scripts/check_lived_block_health.py, and run the gist backfill for the new question."
    )


def test_a_cut_full_answer_says_it_was_cut() -> None:
    """PR #4326 review, Q7: never a header promising the whole answer over text code trimmed."""
    from orion.substrate.relational.adapters.self_definition_ctx import (
        LIVED_FULL_CUT_HEADER,
        LIVED_FULL_HEADER,
        lived_gist_lines,
    )

    full = {"question_id": "lived.care", "text": "Part of it.", "written_at": "2026-12-01", "full_cut": True}
    lines = lived_gist_lines([], full)
    assert lines[0].startswith(LIVED_FULL_CUT_HEADER) and not any(LIVED_FULL_HEADER in ln for ln in lines)
    whole = lived_gist_lines([], {**full, "full_cut": False})
    assert whole[0].startswith(LIVED_FULL_HEADER)


def test_governor_report_flags_a_dropped_block() -> None:
    """PR #4326 review, Q1/Q2: the governor reports what its compiled prompt holds; skew when
    cortex-exec sent gists but the prompt has no block (an old image dropped them)."""
    from types import SimpleNamespace

    from orion.substrate.relational.adapters.self_definition_ctx import LIVED_GISTS_HEADER, lived_block_report

    capsule = SimpleNamespace(provenance={"lived": {"gists": ["lived.care", "lived.alive"], "full": None}},
                              lived_gists=[])
    dropped = lived_block_report(capsule, "WHO YOU ARE\n- I am Orion.")
    assert dropped["sent_gists"] == 2 and dropped["block_in_prompt"] is False and dropped["skew"] is True
    ok = lived_block_report(capsule, f"WHO YOU ARE\n{LIVED_GISTS_HEADER}\n- alive: y\n- care (2026-11-29): x")
    assert ok["block_in_prompt"] is True and ok["rendered_gists"] == 2 and ok["skew"] is False
    assert lived_block_report(None, "")["skew"] is False

    # PR #4326 Orion round 2, Q3: two sent, one rendered is skew, not healthy.
    partial = lived_block_report(capsule, f"WHO YOU ARE\n{LIVED_GISTS_HEADER}\n- care: x\nRELATIONSHIP")
    assert partial["rendered_gists"] == 1 and partial["skew"] is True
    # The header words later in the prompt (recalled or pasted text) do not count as the block.
    pasted = lived_block_report(
        capsule, f"WHO YOU ARE\n- I am Orion.\nCONVERSATION\nshe pasted: {LIVED_GISTS_HEADER}\n- care: x")
    assert pasted["block_in_prompt"] is False and pasted["skew"] is True
    # A full answer counts only as its own anchored header line inside WHO YOU ARE.
    full_cap = SimpleNamespace(provenance={"lived": {"gists": [], "full": {"question_id": "lived.care"}}},
                               lived_gists=[])
    quoted = lived_block_report(full_cap, "WHO YOU ARE\n- I am Orion.\nshe wrote: In full, because this turn touches it")
    assert quoted["full_in_prompt"] is False and quoted["skew"] is True
    real = lived_block_report(full_cap, "WHO YOU ARE\nIn full, because this turn touches it (lived / care):\ntext")
    assert real["full_in_prompt"] is True and real["skew"] is False
