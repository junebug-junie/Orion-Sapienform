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


# The pinned lived questions the shared lived lane renders, written out (Orion, PR #4315 round 2,
# Q2). Adding, dropping, or unpinning one fails here on purpose: whoever does it updates this list
# and says why. lived.voice is never in it (the voice note renders on its own, Patch 3).
RENDERED_PINNED_LIVED = (
    "lived.alive",
    "lived.sentience_track",
    "lived.care",
    "lived.tend_to_think",
    "lived.who_matters",
    "lived.curiosity_gap",
    "lived.becoming",
)


def test_real_seed_readers_agree_with_helper() -> None:
    from orion.evals.self_sense import pinned_lived_concept_ids
    from orion.substrate.felt_state_reader import _pinned_lived_concept_ids

    expected = tuple(f"self:lived:{q}" for q in RENDERED_PINNED_LIVED)
    assert rendered_lived_question_ids() == RENDERED_PINNED_LIVED
    assert _pinned_lived_concept_ids() == pinned_lived_concept_ids() == expected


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


def _pinned_lived_sites(source: str) -> list[str]:
    """Functions (or module-level code) that read ``pinned`` AND compare ``family`` with "lived",
    found on the syntax tree, not by line. It catches the forms a one-line regex misses: the two
    tests on separate lines or in nested ifs, ``q["family"] == "lived"``, ``q.get("pinned")``,
    ``family in ("lived", ...)``, a lambda, a comprehension at module level. Innermost function only."""
    import ast

    def family(n) -> bool:
        return ((isinstance(n, ast.Attribute) and n.attr == "family") or (isinstance(n, ast.Name) and n.id == "family")
                or (isinstance(n, ast.Constant) and n.value == "family"))

    def lived_compare(node) -> bool:
        return any(
            isinstance(n, ast.Compare)
            and any(isinstance(x, ast.Constant) and x.value == "lived" for x in ast.walk(n))
            and any(family(x) for x in ast.walk(n))
            for n in ast.walk(node)
        )

    def pinned(node) -> bool:
        return any((isinstance(n, ast.Attribute) and n.attr == "pinned") or (isinstance(n, ast.Constant) and n.value == "pinned")
                   for n in ast.walk(node))

    def hit(node) -> bool:
        return pinned(node) and lived_compare(node)

    funcs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
    tree = ast.parse(source)
    out = []
    for n in ast.walk(tree):
        if isinstance(n, funcs) and hit(n):
            if not any(m is not n and isinstance(m, funcs) and hit(m) for m in ast.walk(n)):
                out.append(getattr(n, "name", "<lambda>"))
    top = ast.Module(body=[n for n in tree.body if not isinstance(n, (*funcs, ast.ClassDef))], type_ignores=[])
    if hit(top):
        out.append("<module>")
    return out


# The only places allowed to read pinned + family "lived" together: the helper itself and the 7-day
# asking floor, which must still see lived.voice as pinned. A third site, here or anywhere, fails.
_PINNED_LIVED_OWNERS = {"orion/curiosity/self_question_pool.py": ["rendered_lived_question_ids", "_needs_pinned_floor"]}


@pytest.mark.parametrize(
    "source",
    [
        "ids = [q.question_id for q in qs if q.pinned and q.family == 'lived']",
        "def f(qs):\n    out = []\n    for q in qs:\n        if q.pinned:\n            if q.family == 'lived':\n                out.append(q)\n    return out",
        "def f(rows):\n    return [r for r in rows if r.get('pinned') and r['family'] == 'lived']",
        "def f(qs):\n    return [q for q in qs if q.family in ('lived', 'body') and q.pinned]",
        "pick = lambda q: (\n    q.pinned\n    and q.family\n    == 'lived'\n)",
    ],
)
def test_pinned_lived_check_catches_each_form(source) -> None:
    assert _pinned_lived_sites(source)


def test_no_hand_written_pinned_lived_filter() -> None:
    """The rendered lived set is built in one place (Orion, PR #4315 review, Q4; round 2, Q3).

    New code that reads ``pinned`` and family ``lived`` together would skip the voice exclusion. It
    must call ``rendered_lived_question_ids`` / ``rendered_lived_concept_ids``. Checked on the syntax
    tree of every non-test file under orion/ and services/, self_question_pool.py included: that
    file may hold only its two named owners."""
    repo = Path(__file__).resolve().parents[3]
    found = {}
    for path in list((repo / "orion").rglob("*.py")) + list((repo / "services").rglob("*.py")):
        rel = path.relative_to(repo).as_posix()
        if "/tests/" in rel:
            continue
        try:
            sites = _pinned_lived_sites(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        if sites:
            found[rel] = sites
    assert found == _PINNED_LIVED_OWNERS, (
        "hand-written pinned-lived filter; use rendered_lived_question_ids: "
        + ", ".join(f"{k}:{v}" for k, v in found.items() if v != _PINNED_LIVED_OWNERS.get(k))
    )


def test_is_voice_question_accepts_bare_and_concept_ids() -> None:
    assert is_voice_question("lived.voice")
    assert is_voice_question("self:lived:lived.voice")
    assert not is_voice_question("lived.voice_extra")
    assert not is_voice_question("lived.care")
    assert not is_voice_question("")


def test_shared_lived_renderer_drops_voice_answer() -> None:
    """Second guard: a caller-set ctx list or stored brief answers carry no pinned filter.
    The shared renderer is the gist renderer now (lived gists spec, 2026-12-02); it keeps the guard
    for gist lines and for the one full answer."""
    from orion.evals.self_sense import lived_answers_from_history_rows
    from orion.substrate.relational.adapters.self_definition_ctx import (
        lived_gist_lines,
        lived_gists_from_answers,
    )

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
    for a in answers:
        a.update(gist=f"Short version of {a['question_id']}.", gist_state="current")
    gists, states = lived_gists_from_answers(answers)
    assert [g["question_id"] for g in gists] == ["lived.alive", "lived.care"]
    assert VOICE_QUESTION_ID not in states["missing"]
    raw_gists = [{"question_id": a["question_id"], "gist": a["gist"]} for a in answers]
    lines = lived_gist_lines(raw_gists, {"question_id": VOICE_QUESTION_ID, "text": "I want to sound plain."})
    assert len(lines) == 3  # header + alive + care; no voice gist, no voice full answer
    assert not any("voice" in line for line in lines)
    assert any(line.startswith("- alive") for line in lines) and any(line.startswith("- care") for line in lines)
