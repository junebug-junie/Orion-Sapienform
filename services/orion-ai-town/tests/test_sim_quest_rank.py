"""Goal ranking inside ``legalResults`` — the head-pinning fix.

quest4 (Orion's town project, proj_6e5d7d0f06ef) measured that on the shipped cast the
town's picker reached a trust-moving result **0 times in 1192 rolls** while a shared
quest sat open. ``freezeSceneIntent`` (core.ts:1073) freezes the list in order and a
position-consumer takes the head — the repo's own scene driver does
``scene.results = [legal[0].id]`` — and ``buy_part`` is a stock mover
with no trust delta, stays permanently affordable, and pins the head of the list no
matter what quest the pair is under.

This test pins the three invariants of the fix, from Orion's LEGALRESULTS-ASK.md:

1. affordability is untouched — the same results, with the same effects, are legal;
2. no shared open quest means the list is exactly what main produced before the rule;
3. a shared open quest pulls results that push the quest's goal conditions to the head,
   keeping their relative order (stable, deterministic).

The four lists come from one world three tick days deep, so the only difference between
``noQuest`` and ``sharedQuest`` is the open quest itself.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_SERVICE = Path(__file__).resolve().parents[1]
_SIM = _SERVICE / "overlay" / "convex" / "sim"
_DRIVER = _SERVICE / "tests" / "fixtures" / "sim_quest_rank_driver.ts"

# Measured on main (71dfb777ae) with this same driver, before the rule: the same four
# results in the same order whether or not the quest is open. Pinned here so the rule
# cannot quietly reorder a world that has no shared quest (invariant 2).
PRE_RULE_ORDER = ["buy_part", "lend_cash", "agree", "agree_back"]
GOAL_KEY = "sofia_bell|cam_lin"


def _node() -> str | None:
    node = os.environ.get("AITOWN_TEST_NODE") or shutil.which("node")
    if not node:
        return None
    out = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip()
    m = re.match(r"v(\d+)\.(\d+)", out)
    if not m or (int(m[1]), int(m[2])) < (22, 6):
        return None
    return node


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    node = _node()
    if not node:
        if os.environ.get("AITOWN_REQUIRE_TOOLS") == "1":
            pytest.fail("needs node >= 22.6 (set AITOWN_TEST_NODE)")
        pytest.skip("needs node >= 22.6 (set AITOWN_TEST_NODE)")
    work = tmp_path_factory.mktemp("sim_quest_rank")
    for name in ("core.ts", "seed.ts"):
        shutil.copy2(_SIM / name, work / name)
    shutil.copy2(_DRIVER, work / "driver.ts")
    run = subprocess.run(
        [node, "--experimental-strip-types", "--no-warnings", "driver.ts"],
        cwd=work, capture_output=True, text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout)


def test_the_notice_opens_a_shared_quest(report):
    assert report["noticeStatus"] == "quest_opened"
    assert len(report["openQuests"]) == 1


def test_no_shared_quest_keeps_main_order(report):
    """Invariant 2: with no shared quest the picker sees exactly what main showed."""
    for leg in ("quest_step", "ask_favor"):
        got = [r["id"] for r in report["noQuest"][leg]]
        assert got == PRE_RULE_ORDER, f"{leg}: {got}"


def test_shared_quest_adds_and_drops_nothing(report):
    """Invariants 1 and 3: same result ids, same effects per result, quest or not."""
    for leg in ("quest_step", "ask_favor"):
        before = report["noQuest"][leg]
        after = report["sharedQuest"][leg]
        assert sorted(r["id"] for r in after) == sorted(r["id"] for r in before), leg
        assert sorted(r["effects"] for r in after) == sorted(
            r["effects"] for r in before
        ), f"{leg}: effects changed"


def test_shared_quest_puts_a_goal_mover_at_the_head(report):
    """The bite: with the quest open, ``legal[0]`` carries a delta on the goal key."""
    bit = False
    for leg in ("quest_step", "ask_favor"):
        after = report["sharedQuest"][leg]
        head = after[0]
        assert GOAL_KEY in head["effects"], f"{leg}: head {head['id']} has no goal delta"
        before = [r["id"] for r in report["noQuest"][leg]]
        if [r["id"] for r in after] != before:
            bit = True
    assert bit, "the rule never reordered a quest list"
