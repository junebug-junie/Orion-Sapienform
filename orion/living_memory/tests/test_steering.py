from __future__ import annotations

from pathlib import Path

import pytest

from orion.living_memory import steering

ROOT = Path(__file__).resolve().parents[3]


def test_a_filled_line_names_a_file_that_exists():
    for where in steering.EVIDENCE.values():
        if where.startswith("docs/"):
            assert (ROOT / where.split(" (")[0]).is_file(), where


@pytest.mark.parametrize("where,ok", [("yes", False), ("", False), ("docs/a.md", False), ("docs/a.md (2027-01-09)", True), ("PR #6000 (2027-02-20)", True)])
def test_words_without_a_place_and_a_date_are_no_evidence(monkeypatch, where, ok):
    monkeypatch.setattr(steering, "EVIDENCE", {"x": where})
    assert steering.missing() == ([] if ok else ["x"])
