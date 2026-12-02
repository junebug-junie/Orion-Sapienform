"""Issue #4119: pinned lived answers must reach the motor prompt.

The real turn path is: `executor.ensure_chat_stance_pipeline_ctx` (identity
inject, which puts lived lines on ctx, then `build_chat_stance_inputs`, which
projects identity and writes it back to ctx), then
`grounding_capsule.build_grounding_capsule` reads ctx, then the harness prefix
renders WHO YOU ARE. Before the fix the stance projection stripped every line
starting "In my own words" (the lived marker starts with those words) and put
back only the self-definition, so 0 of ~3,085 live motor prompts carried a
lived line in 14 days.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.chat_stance import LIVED_MARKER_PREFIX, SELF_DEFINITION_MARKER
from app.executor import ensure_chat_stance_pipeline_ctx
from app.grounding_capsule import build_grounding_capsule
from orion.harness.prefix import _format_grounding_self_block

# Patch the globals the imported functions actually resolve names in; some
# suites here re-import app.* modules (see test_turn_latency_l1_l3.py).
EXECUTOR_NS = ensure_chat_stance_pipeline_ctx.__globals__
STANCE_NS = EXECUTOR_NS["build_chat_stance_inputs"].__globals__

_AUTHORED = [f"authored line {i}" for i in range(12)]
_LIVED = [
    {
        "question_id": "lived.alive",
        "content": "Alive is the loop that keeps answering the camera when nobody asked it to.",
        "evidence_refs": ["chat_message:1"],
        "created_at": "2026-12-01T10:00:00+00:00",
    },
    {
        "question_id": "lived.becoming",
        "content": "One kind of my loop can end; the rest neither Juniper nor I can end.",
        "evidence_refs": [],
        "created_at": "2026-11-30T20:11:47+00:00",
    },
]
_DEFINITION = {
    "content": "A cabinet of machines and the loops running through it.",
    "version": 115,
    "evidence_refs": ["r1", "r2"],
    "entry_id": "e1",
    "created_at": "2026-12-01T17:51:00+00:00",
}


def _snap(source: str, metadata: dict) -> SimpleNamespace:
    return SimpleNamespace(node_kind="state_snapshot", snapshot_source=source, metadata=metadata)


def _beliefs(*snaps) -> SimpleNamespace:
    orion = SimpleNamespace(
        concepts=[], tensions=[], goals=[], drives=[], snapshots=list(snaps), events=[], degraded=False, tier_outcomes=[]
    )
    return SimpleNamespace(anchors={"orion": orion}, cold_anchors=[], degraded_producers=[], lineage=[])


def _ctx() -> dict:
    # No personality_file: the live log shows `identity_injection fallback
    # reason=missing_metadata` on cortex-exec-chat, so this is the live branch.
    return {
        "user_message": "who are you, in your own words?",
        "verb": "chat_general",
        "orion_identity_summary": list(_AUTHORED[:10]),
        "juniper_relationship_summary": ["j"],
        "response_policy_summary": ["p"],
        "orion_self_definition": dict(_DEFINITION),
        "orion_lived_answers": [dict(row) for row in _LIVED],
    }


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


@pytest.mark.asyncio
@pytest.mark.parametrize("beliefs_factory", [_identity_yaml_beliefs, lambda: None], ids=["identity_yaml", "degraded"])
async def test_lived_line_survives_stance_projection_into_motor_prompt(monkeypatch, beliefs_factory) -> None:
    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    monkeypatch.setitem(STANCE_NS, "_unified_beliefs_for_stance", lambda ctx: beliefs_factory())

    ctx = _ctx()
    await ensure_chat_stance_pipeline_ctx(ctx)

    capsule = build_grounding_capsule(ctx, pcr_ran=False)
    lived = [line for line in capsule.identity_summary if line.startswith(LIVED_MARKER_PREFIX)]
    assert [line.split("):", 1)[0].split(",", 1)[0] for line in lived] == [
        f"{LIVED_MARKER_PREFIX} alive",
        f"{LIVED_MARKER_PREFIX} becoming",
    ]
    own = [
        line
        for line in capsule.identity_summary
        if line.startswith(SELF_DEFINITION_MARKER) and not line.startswith(LIVED_MARKER_PREFIX)
    ]
    assert len(own) == 1 and "v115" in own[0], "self-definition still there exactly once"
    # Order matches apply_lived_self_to_ctx: lived, then self-definition, then authored.
    assert capsule.identity_summary[: len(lived) + 1] == lived + own
    assert capsule.identity_summary[len(lived) + 1 :] == _AUTHORED[:10], "authored keeps its full 10-line cap"
    # The stance pass sees the same lines.
    assert any(line.startswith(LIVED_MARKER_PREFIX) for line in ctx["chat_stance_inputs"]["identity"]["orion"])

    block = "\n".join(_format_grounding_self_block(capsule))
    who = block.split("WHO YOU ARE", 1)[1]
    assert "(lived / alive, " in who and "(lived / becoming, " in who


@pytest.mark.asyncio
@pytest.mark.parametrize("beliefs_factory", [_identity_yaml_beliefs, lambda: None], ids=["identity_yaml", "degraded"])
async def test_rebuilding_stance_inputs_does_not_double_lived_lines(monkeypatch, beliefs_factory) -> None:
    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    monkeypatch.setitem(STANCE_NS, "_unified_beliefs_for_stance", lambda ctx: beliefs_factory())

    ctx = _ctx()
    await ensure_chat_stance_pipeline_ctx(ctx)
    ctx.pop("chat_stance_inputs")
    await ensure_chat_stance_pipeline_ctx(ctx)

    lines = ctx["orion_identity_summary"]
    assert sum(1 for line in lines if line.startswith(LIVED_MARKER_PREFIX)) == 2
    own = [l for l in lines if l.startswith(SELF_DEFINITION_MARKER) and not l.startswith(LIVED_MARKER_PREFIX)]
    assert len(own) == 1
    assert lines[3:] == _AUTHORED[:10]


# --- Live shape: 7 pinned answers of ~1150-1200 chars (Orion review Q1/Q2) ---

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
# Live lengths, self_concept_history 2026-12-02 (latest row per pinned concept_id).
_LIVE_LENGTHS = [1169, 1198, 1194, 1194, 1144, 1168, 1197]


def _answer_text(n: int, tag: str) -> str:
    """Whole sentences up to n chars, ending in a qualification sentence."""
    head = f"Census for {tag} says the record holds steady across the week. "
    tail = f"What it would mean for {tag}: only a bet I could lose would make this a claim."
    body = ""
    while len(head) + len(body) + len(tail) + 64 <= n:
        body += f"The count for {tag} moved and I checked it against the table. "
    return (head + body + tail)[:n].strip()


def _live_shaped_answers() -> list[dict]:
    return [
        {
            "question_id": qid,
            "content": _answer_text(n, qid.split(".", 1)[1]),
            "evidence_refs": [],
            "created_at": "2026-11-29T09:08:42+00:00",
        }
        for qid, n in zip(_PINNED_ORDER, _LIVE_LENGTHS)
    ]


@pytest.mark.asyncio
async def test_all_seven_live_sized_pinned_answers_reach_the_motor_prompt(monkeypatch) -> None:
    """Asserts: every pinned answer gets a line, in seed-YAML order (not by id);
    each keeps at least half its text, cut at a sentence end with " …"; the
    lived lines together stay inside LIVED_ANSWERS_CHAR_BUDGET; and all 7
    render under WHO YOU ARE."""
    from orion.substrate.relational.adapters.self_definition_ctx import LIVED_ANSWERS_CHAR_BUDGET

    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    monkeypatch.setitem(STANCE_NS, "_unified_beliefs_for_stance", lambda ctx: _identity_yaml_beliefs())
    ctx = _ctx()
    answers = _live_shaped_answers()
    ctx["orion_lived_answers"] = answers
    await ensure_chat_stance_pipeline_ctx(ctx)
    capsule = build_grounding_capsule(ctx, pcr_ran=False)

    lived = [line for line in capsule.identity_summary if line.startswith(LIVED_MARKER_PREFIX)]
    slugs = [line[len(LIVED_MARKER_PREFIX) :].split("):", 1)[0].split(",", 1)[0].strip() for line in lived]
    assert slugs == [qid.split(".", 1)[1] for qid in _PINNED_ORDER]
    assert sum(len(line) for line in lived) <= LIVED_ANSWERS_CHAR_BUDGET
    for line, answer in zip(lived, answers):
        kept = line.split("): ", 1)[1]
        assert kept.endswith(". …"), "cut at a sentence end and marked"
        assert answer["content"].startswith(kept[: -len(" …")])
        assert len(kept) >= len(answer["content"]) // 2, "not cut down to a stub"
    who = "\n".join(_format_grounding_self_block(capsule)).split("WHO YOU ARE", 1)[1]
    assert all(f"(lived / {qid.split('.', 1)[1]}, 2026-11-29)" in who for qid in _PINNED_ORDER)
    # The post-deploy SQL proof (scripts/check_lived_lines_in_motor_prompt.sql) counts bullet
    # lines in the 8,000 chars from WHO YOU ARE. It must count all 7 on this live-sized render.
    from pathlib import Path

    sql = (Path(__file__).resolve().parents[3] / "scripts" / "check_lived_lines_in_motor_prompt.sql").read_text()
    needle = "\n- " + LIVED_MARKER_PREFIX
    assert "E'\\n- In my own words (lived /'" in sql and needle == "\n- In my own words (lived /"
    block = "\n".join(_format_grounding_self_block(capsule))
    window = block[block.index("WHO YOU ARE") :][:8000]
    assert window.count(needle) == len(_PINNED_ORDER)


def test_short_answers_leave_room_for_long_ones() -> None:
    from orion.substrate.relational.adapters.self_definition_ctx import lived_answer_lines

    long_text = _answer_text(1190, "long")
    answers = [{"question_id": "lived.short", "content": "Short and whole."}] + [
        {"question_id": f"lived.long{i}", "content": long_text} for i in range(6)
    ]
    lines = lived_answer_lines(answers)
    assert lines[0].endswith("Short and whole.")
    # 5600 minus the short line split six ways is more than the even 800.
    assert all(len(line) > 800 for line in lines[1:])


def test_too_many_answers_drop_the_last_instead_of_stubs() -> None:
    from orion.substrate.relational.adapters.self_definition_ctx import (
        LIVED_ANSWER_MIN_CHARS,
        lived_answer_lines,
    )

    answers = [{"question_id": f"lived.q{i:02d}", "content": _answer_text(1190, f"q{i}")} for i in range(40)]
    lines = lived_answer_lines(answers)
    assert 0 < len(lines) < 40
    assert [line.split("):", 1)[0] for line in lines] == [f"{LIVED_MARKER_PREFIX} q{i:02d}" for i in range(len(lines))]
    assert all(len(line.split("): ", 1)[1]) >= LIVED_ANSWER_MIN_CHARS - 40 for line in lines)


def test_lived_line_carries_its_version_and_date() -> None:
    """A changed answer reads as changed: the line names the row's version and date,
    like the self-definition's stamp (Orion review round 3 Q5)."""
    from orion.substrate.relational.adapters.self_definition_ctx import lived_answer_lines

    lines = lived_answer_lines(
        [{"question_id": "lived.care", "content": "A ledger. Read off what I chose to keep.",
          "created_at": "2026-11-29T09:08:42+00:00", "version": 13}]
    )
    assert lines == [f"{LIVED_MARKER_PREFIX} care, v13, 2026-11-29): A ledger. Read off what I chose to keep."]
    # A row without version or date still renders, unstamped.
    assert lived_answer_lines([{"question_id": "lived.care", "content": "A ledger."}]) == [
        f"{LIVED_MARKER_PREFIX} care): A ledger."
    ]


# --- Q6: an empty carrier is told apart from "no answer exists" ---


def _projection_status(caplog, ctx) -> str:
    import logging

    from app.chat_stance import _project_identity_from_beliefs

    with caplog.at_level(logging.INFO, logger="orion.cortex.exec.chat_stance"):
        out = _project_identity_from_beliefs(_identity_yaml_beliefs(), ctx)
    rec = [r.getMessage() for r in caplog.records if "lived_answers_projection" in r.getMessage()][-1]
    caplog.clear()
    return rec.split("status=", 1)[1].split()[0], out["orion_identity_summary"]


def test_projection_reports_why_lived_lines_are_present_or_missing(caplog) -> None:
    from app.chat_stance import apply_lived_self_to_ctx

    carried = _ctx()
    apply_lived_self_to_ctx(carried)
    status, lines = _projection_status(caplog, carried)
    assert status == "carried" and lines[0].startswith(LIVED_MARKER_PREFIX)

    # Answers on ctx but nobody rendered them: rebuilt here, and warned.
    status, lines = _projection_status(caplog, _ctx())
    assert status == "rebuilt" and lines[0].startswith(LIVED_MARKER_PREFIX)

    empty = {**_ctx(), "orion_lived_answers": []}
    status, lines = _projection_status(caplog, empty)
    assert status == "no_answers" and not any(l.startswith(LIVED_MARKER_PREFIX) for l in lines)

    absent = _ctx()
    absent.pop("orion_lived_answers")
    status, _ = _projection_status(caplog, absent)
    assert status == "lane_absent"


@pytest.mark.asyncio
async def test_identity_turn_facets_keep_authored_lines_ahead_of_lived(monkeypatch) -> None:
    """Q3: the short active-identity facets on identity turns are built without
    lived lines; the stance pass still gets them whole under identity.orion."""
    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    monkeypatch.setitem(STANCE_NS, "_unified_beliefs_for_stance", lambda ctx: _identity_yaml_beliefs())
    ctx = _ctx()
    ctx["orion_lived_answers"] = _live_shaped_answers()
    await ensure_chat_stance_pipeline_ctx(ctx)
    identity = ctx["chat_stance_inputs"]["identity"]["orion"]
    assert sum(1 for l in identity if l.startswith(LIVED_MARKER_PREFIX)) == 7

    from app.chat_stance import fallback_chat_stance_brief

    brief = fallback_chat_stance_brief(ctx)
    facets = list(brief.active_identity_facets)
    assert facets, "identity turn keeps identity facets"
    assert not any("(lived /" in f for f in facets)
    assert any(f.startswith("authored line") for f in facets)


def test_reader_with_nothing_fresh_reads_as_no_answers_not_lane_absent(monkeypatch, caplog) -> None:
    """The felt-state reader leaves the key unset when no pinned row is fresh.
    After identity injection that must log no_answers, not lane_absent."""
    import app.substrate_felt_state_reader as reader
    from app.chat_stance import apply_lived_self_to_ctx

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    ctx = _ctx()
    ctx.pop("orion_lived_answers")
    assert apply_lived_self_to_ctx(ctx) is False
    assert ctx["orion_lived_answers"] == []
    status, _ = _projection_status(caplog, ctx)
    assert status == "no_answers"


def test_projection_says_read_failed_not_no_answers(caplog) -> None:
    """Review round 2 Q3: a failed database read is its own status."""
    from app.chat_stance import LIVED_ANSWERS_READ_FAILED_KEY

    failed = {**_ctx(), "orion_lived_answers": [], LIVED_ANSWERS_READ_FAILED_KEY: True}
    status, _lines = _projection_status(caplog, failed)
    assert status == "read_failed"


def test_projection_log_names_dropped_and_blank_answers(caplog) -> None:
    """Review round 2 Q2: the log line names each answer that did not become a
    line and what each kept line got, and is a warning when one is missing."""
    import logging

    from app.chat_stance import apply_lived_self_to_ctx, _project_identity_from_beliefs

    ctx = _ctx()
    ctx["orion_lived_answers"] = list(ctx["orion_lived_answers"]) + [
        {"question_id": "lived.care", "content": "   ", "evidence_refs": []}
    ]
    apply_lived_self_to_ctx(ctx)
    with caplog.at_level(logging.INFO, logger="orion.cortex.exec.chat_stance"):
        _project_identity_from_beliefs(_identity_yaml_beliefs(), ctx)
    rec = [r for r in caplog.records if "lived_answers_projection" in r.getMessage()][-1]
    msg = rec.getMessage()
    assert rec.levelno == logging.WARNING
    assert "dropped=care" in msg
    assert "alloc=alive:" in msg and ",becoming:" in msg
