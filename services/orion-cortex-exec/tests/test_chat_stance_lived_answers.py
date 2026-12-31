"""Lived gists on the shared identity inject path (chat_stance.apply_lived_self_to_ctx).

Spec: docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md, section 5.
Lived text no longer rides on `orion_identity_summary`; the lane sets `orion_lived_gists` and
`orion_lived_trace` for the grounding capsule.
"""

from __future__ import annotations

from app.chat_stance import (
    LIVED_MARKER_PREFIX,
    apply_lived_self_to_ctx,
    apply_self_definition_to_ctx,
)
from orion.substrate.relational.adapters.self_definition_ctx import SELF_DEFINITION_MARKER


def _answer(qid: str, content: str, *, gist: str = "", state: str = "current", created: str = "2026-11-29T09:00:00+00:00") -> dict:
    return {
        "question_id": qid,
        "entry_id": f"self-lived:run-{qid}",
        "question_text": f"Question text for {qid}?",
        "content": content,
        "evidence_refs": [],
        "created_at": created,
        "gist": gist if state == "current" else "",
        "gist_state": state,
        "gist_entry_id": f"self-lived-gist:run-{qid}" if state == "current" else "",
    }


def test_gists_go_to_their_own_key_not_the_identity_list() -> None:
    ctx = {
        "orion_lived_answers": [
            _answer("lived.who_matters", "Juniper matters most, and the work.", gist="Juniper matters most to me."),
        ],
        "orion_identity_summary": ["authored line"],
    }
    assert apply_lived_self_to_ctx(ctx) is True
    assert ctx["orion_identity_summary"] == ["authored line"]
    assert ctx["orion_lived_gists"] == [
        {"question_id": "lived.who_matters", "gist": "Juniper matters most to me.",
         "written_at": "2026-11-29T09:00:00+00:00"}
    ]
    assert ctx["orion_lived_trace"] == {
        "hydrated": 1, "gists": ["lived.who_matters"], "fallback": [], "gist_missing": [], "gist_stale": [],
        "gist_retired": [], "reason": "disabled",
        "gist_written_by": {"lived.who_matters": ""},
    }


def test_stale_lived_marker_line_is_stripped_and_self_definition_kept() -> None:
    ctx = {
        "orion_lived_answers": [],
        "orion_identity_summary": [f"{LIVED_MARKER_PREFIX} care): an old cached line", "authored line"],
        "orion_self_definition": {
            "content": "I am a mind with memory.",
            "version": 2,
            "evidence_refs": ["worldview:SelfDefinition:r1"],
            "created_at": "2026-09-08",
        },
    }
    apply_self_definition_to_ctx(ctx)
    apply_lived_self_to_ctx(ctx)
    lines = ctx["orion_identity_summary"]
    assert not any(line.startswith(LIVED_MARKER_PREFIX) for line in lines)
    assert lines[0].startswith(SELF_DEFINITION_MARKER) and "I am a mind with memory" in lines[0]
    assert lines[-1] == "authored line"


def test_missing_and_stale_gists_fall_back_to_a_marked_code_cut_retired_stays_out() -> None:
    """PR #4320 round 3, Q2: with no current gist an answer shortens (code cut, marked), it does
    not vanish. A retire is Orion's own withdrawal, so a retired answer stays out."""
    ctx = {
        "orion_lived_answers": [
            _answer("lived.alive", "Alive in a narrow sense.", gist="Alive, narrowly, in the loops I run."),
            _answer("lived.care", "A ledger.", state="missing"),
            _answer("lived.becoming", "One loop can end.", state="stale"),
            _answer("lived.who_matters", "Juniper.", state="retired"),
            # An answer from an old cached reader payload, before gist fields existed.
            {"question_id": "lived.tend_to_think", "content": "In counts.", "created_at": "2026-11-29"},
        ],
    }
    assert apply_lived_self_to_ctx(ctx) is True
    shown = ctx["orion_lived_gists"]
    # Seed (reader) order kept across both kinds; retired left out.
    assert [g["question_id"] for g in shown] == [
        "lived.alive", "lived.care", "lived.becoming", "lived.tend_to_think",
    ]
    assert [bool(g.get("code_cut")) for g in shown] == [False, True, True, True]
    assert shown[1]["gist"] == "A ledger."
    trace = ctx["orion_lived_trace"]
    assert trace["gists"] == ["lived.alive"]
    assert trace["fallback"] == ["lived.care", "lived.becoming", "lived.tend_to_think"]
    assert trace["gist_missing"] == ["lived.care", "lived.tend_to_think"]
    assert trace["gist_stale"] == ["lived.becoming"]
    assert trace["gist_retired"] == ["lived.who_matters"]
    assert trace["hydrated"] == 5


def test_lived_hydrates_from_felt_state_when_missing(monkeypatch) -> None:
    import app.substrate_felt_state_reader as reader

    def fake_hydrate(ctx, lanes=None):
        assert lanes == ("orion_lived_answers",)
        ctx["orion_lived_answers"] = [_answer("lived.care", "I care about continuity.", gist="Continuity is what I care for.")]

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", fake_hydrate)
    ctx = {"orion_identity_summary": ["authored"]}
    assert apply_lived_self_to_ctx(ctx) is True
    assert ctx["orion_lived_gists"][0]["gist"] == "Continuity is what I care for."
    assert ctx["orion_identity_summary"] == ["authored"]


def test_trace_reason_when_nothing_hydrated(monkeypatch) -> None:
    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    ctx: dict = {}
    assert apply_lived_self_to_ctx(ctx) is False
    assert ctx["orion_lived_answers"] == []
    assert ctx["orion_lived_gists"] == []
    assert ctx["orion_lived_trace"]["reason"] == "no_answers"

    failed = {"orion_lived_answers": [], "orion_lived_answers_read_failed": True}
    apply_lived_self_to_ctx(failed)
    assert failed["orion_lived_trace"]["reason"] == "read_failed"


def test_voice_answer_never_becomes_a_gist() -> None:
    """lived.voice renders whole as the voice note (#4096): no gist, not listed as missing."""
    ctx = {
        "orion_lived_answers": [
            _answer("lived.voice", "I want to sound plain and warm.", gist="Plain and warm is how I want to sound."),
            _answer("lived.care", "A ledger.", gist="I care in a ledger I keep on purpose."),
        ],
    }
    apply_lived_self_to_ctx(ctx)
    assert [g["question_id"] for g in ctx["orion_lived_gists"]] == ["lived.care"]
    trace = ctx["orion_lived_trace"]
    assert "lived.voice" not in trace["gists"] + trace["gist_missing"] + trace["gist_stale"] + trace["gist_retired"]


def test_a_reader_failure_is_named_not_folded_into_no_answers() -> None:
    """PR #4326 review, Q5: a grant wall or a missing seed reads as read_failed with its error type."""
    ctx = {
        "orion_lived_answers": [],
        "orion_lived_answers_read_failed": True,
        "orion_lived_answers_read_error": "InsufficientPrivilege",
    }
    apply_lived_self_to_ctx(ctx)
    assert ctx["orion_lived_trace"]["reason"] == "read_failed"
    assert ctx["orion_lived_trace"]["read_error"] == "InsufficientPrivilege"


def test_a_seed_that_cannot_load_fails_the_read_loudly(monkeypatch) -> None:
    """The reader no longer swallows a seed failure into an empty lane (it used to read as no_answers)."""
    import orion.curiosity.self_question_pool as pool
    import orion.substrate.felt_state_reader as fsr

    def boom(*_a, **_k):
        raise FileNotFoundError("seed")

    monkeypatch.setattr(pool, "rendered_lived_concept_ids", boom)
    reader = fsr.SubstrateFeltStateReader.__new__(fsr.SubstrateFeltStateReader)
    reader._engine = object()
    reader._cache = {}
    reader._lived_read_failed_at = None
    reader._lived_read_error = ""
    ctx: dict = {}
    reader._hydrate_lived_answers(ctx)
    assert ctx[fsr.LIVED_ANSWERS_READ_FAILED_KEY] is True
    assert ctx[fsr.LIVED_ANSWERS_READ_ERROR_KEY] == "FileNotFoundError"


def test_zero_current_gists_still_shows_every_answer_and_warns(caplog) -> None:
    """The day this ships there are 0 gist rows live: every answer must still reach the prompt."""
    import logging

    ctx = {"orion_lived_answers": [
        _answer(f"lived.q{i}", "First sentence here. " * 60, state="missing") for i in range(7)
    ]}
    with caplog.at_level(logging.WARNING, logger="orion.cortex.exec.chat_stance"):
        assert apply_lived_self_to_ctx(ctx) is False
    shown = ctx["orion_lived_gists"]
    assert len(shown) == 7 and all(g["code_cut"] for g in shown)
    assert sum(len(g["gist"]) for g in shown) <= 5600
    assert any("lived_gists_none_current hydrated=7 fallback=7" in r.getMessage() for r in caplog.records)
