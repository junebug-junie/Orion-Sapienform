"""scripts/check_attention_test_reads.py (issue #5334): changing what Prime reads under an open test fails the pull request."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts import check_attention_test_reads as chk  # noqa: E402

FILE = {"test_id": "a", "open": True, "prime_reads": ["ONE", "TWO"]}
IDS = {"env": "a", "report": "a"}


def test_the_repo_itself_is_in_order():
    here = json.loads((REPO_ROOT / chk.FILE).read_text())
    assert chk.problems(here, None, chk.reads_now(), chk.ids_now()) == []
    assert here["prime_reads"] and (REPO_ROOT / "services/orion-durable-runs/app/settings.py").read_text().count(f'"{here["test_id"]}"') == 1


def test_a_new_section_fails_until_the_test_id_is_new_too():
    three = ["ONE", "THREE", "TWO"]
    [p] = chk.problems(FILE, FILE, three, IDS)
    assert "added ['THREE'], removed nothing" in p
    edited = {**FILE, "prime_reads": three}
    [p] = chk.problems(edited, FILE, three, IDS)  # the file was brought up to date, but it is still the same test
    assert "same test id 'a'" in p
    assert chk.problems({**edited, "test_id": "b"}, FILE, three, {"env": "b", "report": "b"}) == []


def test_a_list_near_the_cap_fails_before_a_thought_can_lose_its_record():
    many = [f"N{i:02d}" for i in range(71)]
    assert any("goes blind" in p for p in chk.problems({**FILE, "prime_reads": many}, None, many, IDS))


def test_a_test_id_set_in_one_place_only_fails():
    [p] = chk.problems({**FILE, "test_id": "b"}, FILE, FILE["prime_reads"], {"env": "a", "report": "b"})
    assert p.startswith("env is 'a'")


def test_closing_the_test_is_no_way_round_the_check():
    closed = {**FILE, "open": False}
    [p] = chk.problems(closed, FILE, ["ONE"], IDS)
    assert "at once" in p
    assert chk.problems(closed, FILE, FILE["prime_reads"], IDS) == []


def test_after_the_test_has_ended_prime_may_change():
    closed = {**FILE, "open": False}
    assert chk.problems(closed, closed, ["ONE"], IDS) == []
