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
        disagreement_allowlist={},
        bids_exception_list={},
    )
    assert any("priorities" in err and "!=" in err for err in errors)
