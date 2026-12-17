"""scripts/check_attention_test_reads.py (issue #5334): changing what Prime reads under an open test fails the pull request."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts import check_attention_test_reads as chk  # noqa: E402

FILE = {"test_id": "a", "open": True, "prime_reads": ["ONE", "TWO"]}


def test_the_repo_itself_is_in_order():
    here = json.loads((REPO_ROOT / chk.FILE).read_text())
    assert chk.problems(here, None, chk.reads_now()) == []
    assert here["prime_reads"] and here["test_id"]


def test_a_new_section_fails_until_the_test_id_is_new_too():
    three = ["ONE", "THREE", "TWO"]
    [p] = chk.problems(FILE, FILE, three)
    assert "added ['THREE'], removed nothing" in p
    edited = {**FILE, "prime_reads": three}
    [p] = chk.problems(edited, FILE, three)  # the file was brought up to date, but it is still the same test
    assert "same test id 'a'" in p
    assert chk.problems({**edited, "test_id": "b"}, FILE, three) == []


def test_a_list_near_the_cap_fails_before_a_thought_can_lose_its_record():
    many = [f"N{i:02d}" for i in range(71)]
    assert any("goes blind" in p for p in chk.problems({**FILE, "prime_reads": many}, None, many))


def test_closing_the_test_is_no_way_round_the_check():
    closed = {**FILE, "open": False}
    [p] = chk.problems(closed, FILE, ["ONE"])
    assert "at once" in p
    assert chk.problems(closed, FILE, FILE["prime_reads"]) == []


def test_after_the_test_has_ended_prime_may_change():
    closed = {**FILE, "open": False}
    assert chk.problems(closed, closed, ["ONE"]) == []
