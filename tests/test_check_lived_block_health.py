"""scripts/check_lived_block_health.py counting rules (PR #4326 review, Q2 and Q4). No database."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "check_lived_block_health.py"
_spec = importlib.util.spec_from_file_location("check_lived_block_health", _PATH)
health = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(health)


def _gist(entry: str, answer: str) -> dict:
    return {"entry_id": entry, "evidence_refs": [f"self_concept_history:{answer}"]}


def test_current_gists_below_five_of_seven_fail() -> None:
    qids = [f"lived.q{i}" for i in range(7)]
    newest = {f"self:lived:{q}": {"entry_id": f"a-{q}"} for q in qids}
    for q in qids[:5]:
        newest[f"self:lived_gist:{q}"] = _gist(f"g-{q}", f"a-{q}")
    ok = health.count_current(qids, newest)
    assert ok["current"] == 5 and ok["pass"]
    newest[f"self:lived:{qids[0]}"] = {"entry_id": "a-newer"}  # a re-answer makes its gist stale
    decayed = health.count_current(qids, newest)
    assert decayed["current"] == 4 and not decayed["pass"]
    assert decayed["not_current"][qids[0]] == "stale" and decayed["not_current"][qids[6]] == "missing"


def test_skew_and_an_unreporting_governor_fail() -> None:
    healthy = health.tally_turns([(7, {"block_in_prompt": True, "skew": False}), (0, {"block_in_prompt": False})])
    assert healthy["pass"] and healthy["block_in_prompt"] == 1
    skewed = health.tally_turns([(7, {"block_in_prompt": False, "skew": True})])
    assert skewed["skew"] == 1 and not skewed["pass"]
    # A run record without lived_block is an old governor image: fails.
    old_image = health.tally_turns([(7, None, True)])
    assert old_image["unreported"] == 1 and not old_image["pass"]
    assert health.tally_turns([(0, None)])["pass"]  # nothing sent, nothing to report


def test_untraced_turns_are_a_join_gap_with_a_tolerance() -> None:
    """PR #4326 Orion round 2, Q2: a turn with no run record at all is not counted as a drop
    (issue #4373). It fails only above MAX_UNTRACED_SHARE."""
    ok = {"block_in_prompt": True, "skew": False}
    rows = [(7, ok, True)] * 94 + [(7, None, False)] * 6
    report = health.tally_turns(rows)
    assert report["untraced"] == 6 and report["unreported"] == 0 and report["pass"]
    many = health.tally_turns([(7, ok, True)] * 5 + [(7, None, False)] * 5)
    assert many["untraced_share"] == 0.5 and not many["pass"]
