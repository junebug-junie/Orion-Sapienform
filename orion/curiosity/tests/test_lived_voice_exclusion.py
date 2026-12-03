"""The voice question stays pinned and asked, but never renders in the shared lived lane.

Spec: docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md ("Never twice"). One helper,
``rendered_lived_question_ids``, is the set every reader uses: the chat reader, the self-sense eval
and (through the shared renderer) the model replay eval.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random

import pytest

import orion.curiosity.self_question_pool as pool_mod
from orion.curiosity.self_question_pool import (
    VOICE_QUESTION_ID,
    is_voice_question,
    load_seed_questions,
    pick_question,
    rendered_lived_concept_ids,
    rendered_lived_question_ids,
    with_ask_recorded,
)

_SEED_WITH_VOICE = """
questions:
  - question_id: anatomy.made_of
    family: anatomy
    pinned: true
    minted_by: juniper
    text: "What am I made of?"
  - question_id: lived.alive
    family: lived
    pinned: true
    minted_by: juniper
    text: "Am I alive?"
  - question_id: lived.voice
    family: lived
    pinned: true
    minted_by: juniper
    text: "How do I want to sound when I talk?"
  - question_id: lived.care
    family: lived
    pinned: true
    minted_by: juniper
    text: "What do I care about?"
  - question_id: lived.unpinned
    family: lived
    pinned: false
    minted_by: juniper
    text: "Not pinned."
"""


@pytest.fixture()
def seed_with_voice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "seed.yaml"
    path.write_text(_SEED_WITH_VOICE, encoding="utf-8")
    monkeypatch.setattr(pool_mod, "_DEFAULT_SEED_PATH", path)
    return path


def test_rendered_set_drops_voice_keeps_order_and_pinned_only(seed_with_voice: Path) -> None:
    assert rendered_lived_question_ids() == ("lived.alive", "lived.care")
    assert rendered_lived_concept_ids() == ("self:lived:lived.alive", "self:lived:lived.care")


def test_voice_question_pinned_asked_not_rendered(seed_with_voice: Path) -> None:
    seed = {q.question_id: q for q in load_seed_questions()}
    # 1. pinned in the seed file
    assert seed[VOICE_QUESTION_ID].pinned and seed[VOICE_QUESTION_ID].family == "lived"
    # 2. picked at the 7-day floor when nothing else is due
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    recent = now - timedelta(days=1)
    pool = [with_ask_recorded(q, now=recent) for q in seed.values() if q.question_id != VOICE_QUESTION_ID]
    pool.append(with_ask_recorded(seed[VOICE_QUESTION_ID], now=now - timedelta(days=7)))
    picked = pick_question(pool=pool, recent_families=["lived"] * 12, now=now, rng=Random(0))
    assert picked.question_id == VOICE_QUESTION_ID
    # 3. never in the rendered set, nor in the chat reader's or the self-sense eval's concept ids
    from orion.evals.self_sense import pinned_lived_concept_ids
    from orion.substrate.felt_state_reader import _pinned_lived_concept_ids

    assert VOICE_QUESTION_ID not in rendered_lived_question_ids()
    assert f"self:lived:{VOICE_QUESTION_ID}" not in _pinned_lived_concept_ids()
    assert f"self:lived:{VOICE_QUESTION_ID}" not in pinned_lived_concept_ids()
    assert _pinned_lived_concept_ids() == pinned_lived_concept_ids() == rendered_lived_concept_ids()


def test_real_seed_readers_agree_with_helper() -> None:
    from orion.evals.self_sense import pinned_lived_concept_ids
    from orion.substrate.felt_state_reader import _pinned_lived_concept_ids

    # The expected set is written out here, not taken from the helper: every pinned lived seed
    # question except the voice question, in seed order. This holds before and after lived.voice
    # is seeded, so the patch that seeds it does not need to rewrite or delete this test.
    seed = load_seed_questions()
    expected = tuple(
        f"self:lived:{q.question_id}"
        for q in seed
        if q.pinned and q.family == "lived" and q.question_id != VOICE_QUESTION_ID
    )
    assert expected  # the real seed pins lived questions
    assert _pinned_lived_concept_ids() == pinned_lived_concept_ids() == expected
    if VOICE_QUESTION_ID not in {q.question_id for q in seed}:
        # Before the seed: the helper returns exactly what the readers returned before it existed.
        old_formula = tuple(f"self:lived:{q.question_id}" for q in seed if q.pinned and q.family == "lived")
        assert expected == old_formula


def test_voice_seeded_with_its_renderer() -> None:
    """Patch 3 seeds lived.voice in the same change as the orion_voice_note lane and its prefix.py
    render (spec rev 5; it replaces test_voice_not_seeded_before_its_renderer). Juniper's pinned
    question; the renderer's real-path test is services/orion-cortex-exec/tests/test_voice_note_render.py."""
    voice = [q for q in load_seed_questions() if q.question_id == VOICE_QUESTION_ID]
    assert len(voice) == 1 and voice[0].pinned and voice[0].family == "lived" and voice[0].minted_by == "juniper"
    render_test = Path(__file__).resolve().parents[3] / "services/orion-cortex-exec/tests/test_voice_note_render.py"
    assert render_test.exists()


def test_voice_question_pinned_asked_not_rendered_real_seed() -> None:
    """The spec's three facts on the real seed file."""
    from orion.substrate.felt_state_reader import _pinned_lived_concept_ids

    seed = {q.question_id: q for q in load_seed_questions()}
    now = datetime(2026, 12, 9, tzinfo=timezone.utc)
    pool = [with_ask_recorded(q, now=now - timedelta(days=1)) for qid, q in seed.items() if qid != VOICE_QUESTION_ID]
    pool.append(with_ask_recorded(seed[VOICE_QUESTION_ID], now=now - timedelta(days=7)))
    assert pick_question(pool=pool, recent_families=["lived"] * 12, now=now, rng=Random(0)).question_id == VOICE_QUESTION_ID
    assert VOICE_QUESTION_ID not in rendered_lived_question_ids()
    assert f"self:lived:{VOICE_QUESTION_ID}" not in _pinned_lived_concept_ids()


def test_no_hand_written_pinned_lived_filter() -> None:
    """The rendered lived set is built in one place (Orion, PR #4315 review, Q4).

    New code that filters seed questions by ``pinned`` and family ``lived`` by hand would skip the
    voice exclusion. It must call ``rendered_lived_question_ids`` / ``rendered_lived_concept_ids``.
    ``self_question_pool.py`` is exempt: it owns the helper and the 7-day asking floor, which must
    still see the voice question as pinned."""
    import re

    repo = Path(__file__).resolve().parents[3]
    pattern = re.compile(r"""pinned\b.*family\s*==\s*["']lived["']|family\s*==\s*["']lived["'].*\bpinned""")
    offenders = []
    for path in list((repo / "orion").rglob("*.py")) + list((repo / "services").rglob("*.py")):
        rel = path.relative_to(repo).as_posix()
        if "/tests/" in rel or rel.endswith("orion/curiosity/self_question_pool.py"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{rel}:{n}")
    assert not offenders, "hand-written pinned-lived filter; use rendered_lived_question_ids: " + ", ".join(offenders)


def test_is_voice_question_accepts_bare_and_concept_ids() -> None:
    assert is_voice_question("lived.voice")
    assert is_voice_question("self:lived:lived.voice")
    assert not is_voice_question("lived.voice_extra")
    assert not is_voice_question("lived.care")
    assert not is_voice_question("")


def test_shared_lived_renderer_drops_voice_answer() -> None:
    """Second guard: a caller-set ctx list or stored brief answers carry no pinned filter."""
    from orion.evals.self_sense import lived_answers_from_history_rows
    from orion.substrate.relational.adapters.self_definition_ctx import lived_answer_lines

    rows = [
        {"concept_id": "self:lived:lived.alive", "content": "I think I am alive in a narrow sense.",
         "evidence_refs": [], "created_at": None},
        {"concept_id": "self:lived:lived.voice", "content": "I want to sound plain and warm.",
         "evidence_refs": [], "created_at": None},
        {"concept_id": "self:lived:lived.care", "content": "I care about Juniper and the work.",
         "evidence_refs": [], "created_at": None},
    ]
    answers = lived_answers_from_history_rows(rows)
    assert any(a["question_id"] == VOICE_QUESTION_ID for a in answers)
    lines = lived_answer_lines(answers)
    assert len(lines) == 2
    assert not any("/ voice" in line for line in lines)
    assert any("/ alive" in line for line in lines) and any("/ care" in line for line in lines)
