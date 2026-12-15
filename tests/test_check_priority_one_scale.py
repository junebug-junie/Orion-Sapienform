"""GPU priority one-scale gate (scripts/check_priority_one_scale.py)."""
from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "check_priority_one_scale", REPO / "scripts" / "check_priority_one_scale.py",
)
gate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gate
assert _spec.loader is not None
_spec.loader.exec_module(gate)


def _families(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "families.yaml"
    path.write_text(textwrap.dedent(body).lstrip("\n"), encoding="utf-8")
    return path


def _empty_verbs(tmp_path: Path) -> Path:
    """Fixture trees that override families.yaml must not scan the real verb tree."""
    verbs = tmp_path / "verbs"
    verbs.mkdir(exist_ok=True)
    return verbs


def test_real_repo_passes() -> None:
    assert gate.check(REPO) == []
    assert gate.main([]) == 0


def test_missing_priority_fails(tmp_path: Path) -> None:
    families = _families(tmp_path, """
        version: 1
        families:
          hub.chat_reply:
            tier: 0
    """)
    errors = gate.check(
        REPO,
        families_path=families,
        verbs_dir=_empty_verbs(tmp_path),
        disagreement_allowlist={},
        bids_exception_list={},
    )
    assert any("hub.chat_reply" in err and "missing priority" in err for err in errors)


def test_illegal_pair_fails(tmp_path: Path) -> None:
    families = _families(tmp_path, """
        version: 1
        families:
          example.work:
            tier: 2
            priority: system
            bids: open
    """)
    errors = gate.check(
        REPO,
        families_path=families,
        verbs_dir=_empty_verbs(tmp_path),
        disagreement_allowlist={},
        bids_exception_list={"example.work": {"juniper": "2026-10-23", "ref": "#4253"}},
    )
    assert any("example.work" in err and "not a legal pair" in err for err in errors)


def test_stale_allowlist_fails(tmp_path: Path) -> None:
    families = _families(tmp_path, """
        version: 1
        families:
          dream.cycle:
            tier: 1
            priority: system
    """)
    errors = gate.check(
        REPO,
        families_path=families,
        verbs_dir=_empty_verbs(tmp_path),
        disagreement_allowlist={"dream.cycle": {"issue": 4414}},
        bids_exception_list={},
    )
    assert any("dream.cycle" in err and "stale disagreement allowlist" in err for err in errors)


def test_bids_on_non_exception_fails(tmp_path: Path) -> None:
    families = _families(tmp_path, """
        version: 1
        families:
          example.work:
            tier: 2
            priority: background
            bids: open
    """)
    errors = gate.check(
        REPO,
        families_path=families,
        verbs_dir=_empty_verbs(tmp_path),
        disagreement_allowlist={},
        bids_exception_list={},
    )
    assert any("example.work" in err and "BIDS_EXCEPTION_LIST" in err for err in errors)


def test_rule7_flags_hand_copied_priority_tuple(tmp_path: Path) -> None:
    """Orion r1 Q9 on PR #4415: the multi-word literal scan must have a failing fixture."""
    planted = tmp_path / "plant.py"
    planted.write_text('HAND = ("background", "system", "starved")\n', encoding="utf-8")
    errors = gate._scan_file(planted, tmp_path)
    assert len(errors) == 1
    assert "priority words" in errors[0]
    assert "background" in errors[0] and "system" in errors[0]


def test_rule7_skips_typing_literal(tmp_path: Path) -> None:
    planted = tmp_path / "schema.py"
    planted.write_text(
        'from typing import Literal\nPriority = Literal["background", "system", "urgent"]\n',
        encoding="utf-8",
    )
    assert gate._scan_file(planted, tmp_path) == []


def test_orphan_allowlist_entry_fails(tmp_path: Path) -> None:
    families = _families(tmp_path, """
        version: 1
        families:
          hub.chat_reply:
            tier: 0
            priority: interactive
    """)
    errors = gate.check(
        REPO,
        families_path=families,
        verbs_dir=_empty_verbs(tmp_path),
        disagreement_allowlist={"ghost.family": {"issue": 4414}},
        bids_exception_list={},
    )
    assert any("ghost.family" in err and "no family row" in err for err in errors)


def test_priorities_order_mismatch_fails(tmp_path: Path) -> None:
    families = _families(tmp_path, """
        version: 1
        families:
          hub.chat_reply:
            tier: 0
            priority: interactive
    """)
    pool = tmp_path / "gpu_pool.yaml"
    pool.write_text(
        "priorities: [background, urgent, interactive, perception, starved, system]\n",
        encoding="utf-8",
    )
    errors = gate.check(
        REPO,
        families_path=families,
        pool_path=pool,
        verbs_dir=_empty_verbs(tmp_path),
        disagreement_allowlist={},
        bids_exception_list={},
    )
    assert any("priorities" in err and "!=" in err for err in errors)


def test_verb_unknown_family_fails(tmp_path: Path) -> None:
    """Orion r3 Q2: every verb physiology.family must exist in families.yaml."""
    families = _families(tmp_path, """
        version: 1
        families:
          hub.chat_reply:
            tier: 0
            priority: interactive
    """)
    verbs = tmp_path / "verbs"
    verbs.mkdir()
    (verbs / "ghost.yaml").write_text(
        "physiology:\n  family: missing.family\n  tier: 1\n",
        encoding="utf-8",
    )
    errors = gate.check(
        REPO,
        families_path=families,
        verbs_dir=verbs,
        disagreement_allowlist={},
        bids_exception_list={},
    )
    assert any("missing.family" in err and "not in families.yaml" in err for err in errors)


def test_verb_tier_mismatch_fails(tmp_path: Path) -> None:
    """Orion r3 Q3: verb physiology.tier must match the family's tier."""
    families = _families(tmp_path, """
        version: 1
        families:
          compactor.digest:
            tier: 2
            priority: background
    """)
    verbs = tmp_path / "verbs"
    verbs.mkdir()
    (verbs / "digest.yaml").write_text(
        "physiology:\n  family: compactor.digest\n  tier: 1\n",
        encoding="utf-8",
    )
    errors = gate.check(
        REPO,
        families_path=families,
        verbs_dir=verbs,
        disagreement_allowlist={},
        bids_exception_list={},
    )
    assert any("digest.yaml" in err and "!=" in err and "compactor.digest" in err for err in errors)


def test_growth_check_flags_new_allowlist_name(monkeypatch) -> None:
    """Orion r3 Q4: plant a disagreement vs a fake origin/main and prove the gate goes red."""
    fake_main = "DISAGREEMENT_ALLOWLIST = {}\n"
    monkeypatch.setattr(gate, "_origin_main_source", lambda _repo: (fake_main, []))
    monkeypatch.setattr(
        gate,
        "DISAGREEMENT_ALLOWLIST",
        {"planted.family": {"issue": 4414}},
    )
    errors = gate._growth_errors(REPO)
    assert any("gained entries" in err and "planted.family" in err for err in errors)
