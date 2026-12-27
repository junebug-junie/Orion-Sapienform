from __future__ import annotations

import re
from pathlib import Path

import pytest

from orion.living_memory.hand_read import make_files, score
from orion.living_memory.sql import CURRENT_MARK

REPO = Path(__file__).resolve().parents[3]
A, B, C = (f"episode_memory:{x}" for x in "abc")


def said(reply, used, claimed=0):
    return {"reply": reply, "output_ref": f"chat_history_log:{reply}", "offered": [f"episode_memory:{n}" for n in "abcd"], "used": used, "decoys": 4, "decoys_claimed": claimed}


def test_the_sheet_does_not_show_what_the_reader_said():
    row = {"output_ref": "chat_history_log:1", "offered": [A, B], "used": [B], "decoys": [C], "decoys_claimed": [C], "prompt": "hi", "response": "yes"}
    sheet, answers, reader = make_files([row], {A: "The kiln.", B: "The canal.", C: "The bakery."})
    assert "2. The canal." in sheet and "bakery" not in sheet and answers == [{"reply": 1, "used": None, "unsure": []}]
    assert reader[0]["used"] == [2] and reader[0]["decoys_claimed"] == 1


def test_both_ways_to_be_wrong_are_counted_beside_the_decoys():
    got = score([{"reply": 1, "used": [1, 2, 3], "unsure": [4]}, {"reply": 2, "used": []}, {"reply": 3, "used": None}],
                [said(1, [1, 2, 4]), said(2, [1], claimed=1), said(3, [1])])
    assert (got["used_by_hand"], got["named_by_reader"], got["missed"], got["wrong"], got["unsure"], got["not_read"]) == (3, 3, 1, 1, 1, 1)
    assert got["per_reply"][0] == {"output_ref": "chat_history_log:1", "both": [A, B], "missed": [C], "wrong": [], "unsure": ["episode_memory:d"]}
    assert got["per_reply"][1]["wrong"] == [A] and len(got["per_reply"]) == 2
    assert got["verdict"] == "go" and got["decoy_rate_same_replies"] == 0.125


@pytest.mark.parametrize("hand, model, verdict", [([1, 2, 3], [1], "no-go"), ([1], [1, 2, 3], "no-go"), ([1, 2], [1], "go"), ([], [1], None)])
def test_the_rule_is_more_than_half_either_way(hand, model, verdict):
    assert score([{"reply": 1, "used": hand}], [said(1, model)])["verdict"] == verdict


def test_every_reader_of_marks_takes_the_newest_reading_only():
    for path in ("services/orion-recall/app/lived_marks.py", "orion/dig/holding.py"):
        assert CURRENT_MARK in re.sub(r"\s+", " ", (REPO / path).read_text(encoding="utf-8")), path
    not_voided = CURRENT_MARK.split(" LIMIT 1) AND ")[1]
    assert not_voided in re.sub(r"\s+", " ", (REPO / "orion/living_memory/report.py").read_text(encoding="utf-8"))
