"""Goal ranking inside ``legalResults``: an open shared quest changes the list order.

The order reaches the model that picks scene results, and the one that forecasts them, as
part of the prompt; no town code applies the head of the list. So these tests pin the order and nothing about the choice.

1. the same results stay legal, with the same effects;
2. with no shared open quest the list is in the order it is built;
3. a result moves up when it brings an unmet goal condition closer and sets none back.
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

# The order legalResults builds a list in. No seed or tick count can change it.
BUILD_ORDER = ["lend_parts", "buy_part", "lend_cash", "repair_generator", "agree", "agree_back"]
PLAIN = ["lend_parts", "buy_part", "lend_cash", "agree", "agree_back"]

# Worked out by hand from the effects in legalResults, for Cam (first) and Sofia (second).
EXPECTED = {
    "no_quest": PLAIN,
    "not_shared": PLAIN,
    "quest_closed": PLAIN,
    # A malformed saved quest must not stop the scene.
    "broken_null": PLAIN,
    "broken_no_participants": PLAIN,
    "broken_no_goal": PLAIN,
    "broken_condition": PLAIN,
    # Sofia's trust in Cam: lend_parts +0.1, lend_cash +0.06, agree_back +0.05.
    "trust_up": ["lend_parts", "lend_cash", "agree_back", "buy_part", "agree"],
    "trust_up_strict_at_value": ["lend_parts", "lend_cash", "agree_back", "buy_part", "agree"],
    "trust_already_holds": PLAIN,
    # Trust stops at 1.0, so nothing brings a goal of 1.5 any closer from there.
    "trust_at_ceiling": PLAIN,
    # The same results raise a trust the goal wants lowered: none may move up.
    "trust_down": PLAIN,
    # Sofia's cash: lend_cash +2, buy_part -2. Opposite signs on one goal key.
    "stock_up": ["lend_cash", "lend_parts", "buy_part", "agree", "agree_back"],
    "stock_down": ["buy_part", "lend_parts", "lend_cash", "agree", "agree_back"],
    # Cam's cash is 6 and lend_cash makes it 4: reaches 4, steps over 5, leaves 6.
    "stock_equal": ["lend_cash", "lend_parts", "buy_part", "agree", "agree_back"],
    "stock_equal_overshoot": PLAIN,
    "stock_not_equal": ["lend_cash", "lend_parts", "buy_part", "agree", "agree_back"],
    # Money need follows cash: 0.85 at six cash, 0.9 at four.
    "need_money": ["lend_cash", "lend_parts", "buy_part", "agree", "agree_back"],
    "fact_equal": ["repair_generator", "lend_parts", "buy_part", "lend_cash", "agree", "agree_back"],
    "fact_not_equal": ["repair_generator", "lend_parts", "buy_part", "lend_cash", "agree", "agree_back"],
    # Sofia's trust already holds; only Cam's trust in Sofia (agree) is left.
    "one_condition_left": ["agree", "lend_parts", "buy_part", "lend_cash", "agree_back"],
    "two_quests_agree": ["lend_parts", "lend_cash", "agree", "agree_back", "buy_part"],
    # lend_cash helps the trust quest and breaks the cash quest: it keeps its place.
    "two_quests_clash": ["lend_parts", "agree_back", "buy_part", "lend_cash", "agree"],
    "two_quests_clash_other_order": ["lend_parts", "agree_back", "buy_part", "lend_cash", "agree"],
}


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


@pytest.mark.parametrize("case", sorted(EXPECTED))
def test_order(report, case):
    assert report["cases"][case] == EXPECTED[case]


def test_every_case_is_checked(report):
    assert set(report["cases"]) == set(EXPECTED)


def test_ticked_world_without_a_quest_keeps_build_order(report):
    got = [r["id"] for r in report["ticked"]["before"]]
    assert len(got) >= 2
    assert got == [x for x in BUILD_ORDER if x in got]


def test_ticked_world_same_results_same_effects(report):
    t = report["ticked"]
    by_id = lambda rows: sorted(rows, key=lambda r: r["id"])  # noqa: E731
    assert by_id(t["after"]) == by_id(t["before"])
    assert t["again"] == t["after"], "same state, different order"
    assert t["stateUntouched"], "ranking changed the world"


def test_ticked_world_quest_puts_a_result_that_raises_the_goal_first(report):
    t = report["ticked"]
    goal = lambda r: sum(  # noqa: E731
        e["value"] for e in r["effects"]
        if e["op"] == "trust_delta" and e["target"] == report["goalKey"]
    )
    assert goal(t["before"][0]) == 0, "fixture: the first result already raised the goal"
    raises = [goal(r) > 0 for r in t["after"]]
    assert raises[0]
    assert raises == sorted(raises, reverse=True)


def test_forecast_baseline_ignores_list_order(report):
    """predict.ts groups past scenes by legal list; a quest only reorders that list."""
    assert report["sameLegalSet"] == {
        "reordered": True, "different": False, "longer": False, "missing": False,
    }
    predict = (_SIM / "predict.ts").read_text()
    assert "sameLegalSet(x.request?.legal, ids)" in predict
