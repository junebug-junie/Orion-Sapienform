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


def test_a_pull_request_that_closes_the_test_may_change_prime_too():
    """Closing stops the reader itself (services/orion-durable-runs/tests/test_attention_win_offers.py), so no result can mix two Primes."""
    assert chk.problems({**FILE, "open": False}, FILE, ["ONE"]) == []


def test_after_the_test_has_ended_prime_may_change():
    closed = {**FILE, "open": False}
    assert chk.problems(closed, closed, ["ONE"]) == []
